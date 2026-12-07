"""MedSparse: Mixtral-inspired decoder LM with GQA attention and sparse MoE FFNs.

v2 architecture options (all opt-in through ModelConfig; defaults reproduce v1
exactly, so v1 checkpoints load with strict=True and give identical logits):

Attention
  * Native grouped-query attention through SDPA ``enable_gqa`` (no K/V
    repeat_interleave copies), decoupled ``head_dim`` and QK-RMSNorm.
  * Hybrid local/global attention: interleaved sliding-window layers with a
    periodic full-attention layer (Gemma-3 / gpt-oss pattern), separate RoPE
    base for local layers, rolling KV cache only for sliding layers.
  * Learned attention sinks (gpt-oss / StreamingLLM) so sliding-window heads
    can "attend to nothing" instead of being forced onto in-window tokens.

Mixture of experts
  * Fine-grained routed experts + always-on shared expert (DeepSeek-MoE).
  * Sigmoid router with auxiliary-loss-free load-balancing bias (DeepSeek-V3);
    the bias only affects expert *selection*, never the mixing weights.
  * Router z-loss (ST-MoE) and sort-based token dispatch.

This is NOT a reproduction of Mistral's pretrained weights or an optimized
expert-parallel implementation.
"""
from __future__ import annotations
import math
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight


def rotary(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    """x shape [B,H,T,D]; RoPE works at arbitrary explicit nonnegative offsets."""
    d = x.shape[-1]
    inv = theta ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    phase = torch.outer(positions.to(torch.float32), inv)
    c = torch.cos(phase).to(x.dtype)[None, None, :, :]
    s = torch.sin(phase).to(x.dtype)[None, None, :, :]
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * c - odd * s, even * s + odd * c), -1).flatten(-2)


def _sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs) -> torch.Tensor:
    """SDPA with grouped-query attention. Native `enable_gqa` on CPU/GPU; explicit K/V
    head repetition on XLA (TPU), whose SDPA lowering does not take enable_gqa."""
    if k.shape[1] != q.shape[1] and q.device.type == "xla":
        rep = q.shape[1] // k.shape[1]
        return F.scaled_dot_product_attention(q, k.repeat_interleave(rep, dim=1),
                                              v.repeat_interleave(rep, dim=1), **kwargs)
    return F.scaled_dot_product_attention(q, k, v, enable_gqa=True, **kwargs)


def _attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
            qpos: torch.Tensor, kpos: torch.Tensor, window: Optional[int],
            sinks: Optional[torch.Tensor]) -> torch.Tensor:
    """Masked causal (optionally banded) attention with native GQA and optional sinks.

    q [B,H,Tq,D]; k,v [B,Hk,Tk,D]; qpos [Tq], kpos [Tk] are absolute positions.
    """
    allowed = kpos[None, :] <= qpos[:, None]
    if window is not None:
        allowed &= (qpos[:, None] - kpos[None, :]) < window
    if sinks is None:
        return _sdpa(q, k, v, attn_mask=allowed, dropout_p=0.0)
    # A sink is a virtual key with K=0, V=0 whose logit is the learned per-head
    # scalar: q.0 + sink_h = sink_h. It only enlarges the softmax denominator.
    b, h, tq, d = q.shape
    hk = k.shape[1]
    bias = torch.zeros(allowed.shape, dtype=q.dtype, device=q.device)
    bias = bias.masked_fill(~allowed, float("-inf"))[None, None].expand(1, h, tq, -1)
    sink_col = sinks.to(q.dtype).view(1, h, 1, 1).expand(1, h, tq, 1)
    mask = torch.cat((bias, sink_col), dim=-1)
    zeros = k.new_zeros(b, hk, 1, d)
    k = torch.cat((k, zeros), dim=2)
    v = torch.cat((v, zeros), dim=2)
    return _sdpa(q, k, v, attn_mask=mask, dropout_p=0.0)


class GQAAttention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int = 0):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.head_dim = cfg.resolved_head_dim
        self.is_sliding = cfg.layer_is_sliding(layer_idx)
        self.window = cfg.sliding_window if self.is_sliding else None
        self.rope_theta = cfg.layer_rope_theta(layer_idx)
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.num_heads * self.head_dim, cfg.hidden_size, bias=False)
        if cfg.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, cfg.norm_eps)
            self.k_norm = RMSNorm(self.head_dim, cfg.norm_eps)
        if cfg.attention_sinks:
            self.sinks = nn.Parameter(torch.zeros(cfg.num_heads))

    def forward(self, x: torch.Tensor, *, offset: int = 0,
                past: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
                use_cache: bool = False):
        b, t, _ = x.shape
        h, hk, d = self.cfg.num_heads, self.cfg.num_kv_heads, self.head_dim
        q = self.q_proj(x).view(b, t, h, d).transpose(1, 2)
        k = self.k_proj(x).view(b, t, hk, d).transpose(1, 2)
        v = self.v_proj(x).view(b, t, hk, d).transpose(1, 2)
        if self.cfg.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        positions = torch.arange(offset, offset + t, device=x.device)
        q, k = rotary(q, positions, self.rope_theta), rotary(k, positions, self.rope_theta)
        old_len = 0
        if past is not None:
            old_len = past[0].shape[-2]
            k = torch.cat([past[0], k], dim=-2)
            v = torch.cat([past[1], v], dim=-2)
        sinks = self.sinks if self.cfg.attention_sinks else None
        w = self.window

        if past is None and sinks is None and (w is None or t <= w):
            # Fast path: pure causal -> FlashAttention-capable SDPA kernel, native GQA.
            out = _sdpa(q, k, v, is_causal=True, dropout_p=0.0)
        elif past is not None:
            # Absolute positions avoid incorrectly masking cached KV when q_len != k_len.
            qpos = torch.arange(offset, offset + t, device=x.device)
            kpos = torch.arange(offset - old_len, offset + t, device=x.device)
            out = _attend(q, k, v, qpos, kpos, w, sinks)
        else:
            # Query-chunked attention. Sliding layers: O(T * (window + chunk)) score
            # work; global layers with sinks: bounded mask memory per chunk.
            pieces = []
            for qs in range(0, t, self.cfg.attention_chunk):
                qe = min(qs + self.cfg.attention_chunk, t)
                ks = 0 if w is None else max(0, qs - w + 1)
                qpos = torch.arange(qs, qe, device=x.device)
                kpos = torch.arange(ks, qe, device=x.device)
                pieces.append(_attend(q[:, :, qs:qe, :], k[:, :, ks:qe, :], v[:, :, ks:qe, :],
                                      qpos, kpos, w, sinks))
            out = torch.cat(pieces, dim=2)
        out = self.o_proj(out.transpose(1, 2).contiguous().view(b, t, -1))
        cache = None
        if use_cache:
            if w is not None:
                keep = max(1, w - 1)  # rolling window: memory is O(window), not O(context)
                cache = (k[:, :, -keep:, :].detach(), v[:, :, -keep:, :].detach())
            else:
                cache = (k.detach(), v.detach())  # Global KV grows linearly with context.
        return out, cache


class SwiGLUExpert(nn.Module):
    def __init__(self, cfg: ModelConfig, intermediate_size: Optional[int] = None):
        super().__init__()
        inner = intermediate_size or cfg.intermediate_size
        self.w1 = nn.Linear(cfg.hidden_size, inner, bias=False)
        self.w3 = nn.Linear(cfg.hidden_size, inner, bias=False)
        self.w2 = nn.Linear(inner, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class SparseMoE(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.num_experts = cfg.num_experts
        self.top_k = cfg.top_k
        self.gate = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLUExpert(cfg) for _ in range(cfg.num_experts)])
        if cfg.num_shared_experts:
            shared = (cfg.shared_intermediate_size or cfg.intermediate_size) * cfg.num_shared_experts
            self.shared_expert = SwiGLUExpert(cfg, shared)
        if cfg.router_bias_update_rate > 0:
            # Selection-only bias (DeepSeek-V3). Persistent: inference must route the same way.
            self.register_buffer("expert_bias", torch.zeros(cfg.num_experts), persistent=True)
        # Running per-expert token counts since the last bias update. Deliberately a
        # plain attribute (not a buffer) so DDP does not overwrite it from rank 0.
        self._load_counts: Optional[torch.Tensor] = None

    def forward(self, x):
        b, t, d = x.shape
        flat = x.reshape(-1, d)
        logits = self.gate(flat).float()
        if self.cfg.router == "softmax":
            affinity = F.softmax(logits, dim=-1)
            balance_probs = affinity
        else:
            affinity = torch.sigmoid(logits)
            balance_probs = affinity / affinity.sum(dim=-1, keepdim=True)
        if self.training:   # router health (read by trainers for logging; detached, no sync)
            self.last_router_entropy = -(balance_probs * balance_probs.clamp_min(1e-9).log()).sum(-1).mean().detach()
        select = affinity
        bias = getattr(self, "expert_bias", None)
        if bias is not None:
            select = affinity + bias.float()
        _, indices = torch.topk(select, self.top_k, dim=-1)
        weights = affinity.gather(-1, indices)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        if self.cfg.routed_scaling_factor != 1.0:
            weights = weights * self.cfg.routed_scaling_factor
        weights = weights.to(flat.dtype)

        flat_idx = indices.reshape(-1)
        n_tok, k, n_exp = flat.shape[0], self.top_k, self.num_experts
        if self.cfg.moe_dispatch == "capacity":
            # Static-shape sparse dispatch (TPU/XLA): each expert gets `cap` slots; a token's
            # slot is its arrival order among tokens routed to that expert. Only routed tokens
            # are computed; assignments past capacity are dropped (counted in moe_drop_frac).
            cap = max(1, math.ceil(self.cfg.moe_capacity_factor * n_tok * k / n_exp))
            onehot = F.one_hot(flat_idx, n_exp)                      # [N*k, E]
            counts = onehot.sum(0)
            pos = (onehot.cumsum(0) * onehot).sum(-1) - 1            # slot within its expert
            keep = pos < cap
            dummy = n_exp * cap                                       # overflow row, discarded
            slot = torch.where(keep, flat_idx * cap + pos, torch.full_like(pos, dummy))
            token_of = torch.arange(n_tok, device=flat.device).repeat_interleave(k)
            buf = flat.new_zeros(dummy + 1, flat.shape[1]).index_copy(0, slot, flat.index_select(0, token_of))
            xs = buf[:dummy].view(n_exp, cap, -1)
            w1 = torch.stack([e.w1.weight for e in self.experts])   # [E, I, D]
            w3 = torch.stack([e.w3.weight for e in self.experts])
            w2 = torch.stack([e.w2.weight for e in self.experts])   # [E, D, I]
            h = F.silu(torch.bmm(xs, w1.transpose(1, 2))) * torch.bmm(xs, w3.transpose(1, 2))
            ys = torch.bmm(h, w2.transpose(1, 2)).reshape(dummy, -1)
            ys = torch.cat([ys, ys.new_zeros(1, ys.shape[1])], dim=0)
            routed = ys.index_select(0, slot) * (weights.reshape(-1) * keep.to(weights.dtype)).unsqueeze(-1)
            output = routed.view(n_tok, k, -1).sum(1)
            self.last_drop_frac = (~keep).float().mean().detach()
        elif self.cfg.moe_dispatch == "dense":
            # Reference path (tests): evaluate every expert, weight by the router (0 if unselected).
            counts = F.one_hot(flat_idx, n_exp).sum(0)
            gates = torch.zeros(n_tok, n_exp, dtype=weights.dtype,
                                device=flat.device).scatter(1, indices, weights)
            w1 = torch.cat([e.w1.weight for e in self.experts], dim=0)
            w3 = torch.cat([e.w3.weight for e in self.experts], dim=0)
            w2 = torch.cat([e.w2.weight for e in self.experts], dim=1)
            hidden = F.silu(F.linear(flat, w1)) * F.linear(flat, w3)
            hidden = hidden * gates.repeat_interleave(self.cfg.intermediate_size, dim=1)
            output = F.linear(hidden, w2)
        else:
            # Sort-based sparse dispatch: each token computed only by its top-k experts.
            order = torch.argsort(flat_idx, stable=True)
            token_of = order // k
            counts = torch.bincount(flat_idx, minlength=n_exp)
            xs = flat.index_select(0, token_of)
            ws = weights.reshape(-1).index_select(0, order)
            outs, start = [], 0
            for eid, c in enumerate(counts.tolist()):
                if c:
                    outs.append(self.experts[eid](xs[start:start + c]))
                    start += c
            output = torch.zeros_like(flat)
            output.index_add_(0, token_of, torch.cat(outs, dim=0) * ws.unsqueeze(-1))
        if self.cfg.num_shared_experts:
            output = output + self.shared_expert(flat)

        if self.training and bias is not None:
            with torch.no_grad():
                c = counts.detach().float()
                self._load_counts = c if self._load_counts is None else self._load_counts.to(c.device) + c
        # Switch-style auxiliary load balance regularizer with mean top-k routing.
        with torch.no_grad():
            fraction = counts.float() / flat_idx.numel()
        aux = self.num_experts * (balance_probs.mean(0) * fraction).sum()
        z = torch.logsumexp(logits, dim=-1).square().mean() if self.cfg.router_z_loss_coef > 0 \
            else logits.new_zeros(())
        return output.view(b, t, d), aux, z

    @torch.no_grad()
    def update_bias(self, reduce_fn=None) -> None:
        """Auxiliary-loss-free balancing step: nudge under-loaded experts up, overloaded down.

        reduce_fn: optional cross-replica sum (e.g. torch_xla all_reduce); defaults to
        torch.distributed when initialised.
        """
        bias = getattr(self, "expert_bias", None)
        if bias is None or self._load_counts is None:
            return
        load = self._load_counts.to(bias.device)
        if reduce_fn is not None:
            load = reduce_fn(load)
        elif dist.is_available() and dist.is_initialized():
            dist.all_reduce(load, op=dist.ReduceOp.SUM)
        bias.add_(self.cfg.router_bias_update_rate * torch.sign(load.mean() - load).to(bias.dtype))
        self._load_counts = None


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int = 0):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.hidden_size, cfg.norm_eps)
        self.attn = GQAAttention(cfg, layer_idx)
        self.ffn_norm = RMSNorm(cfg.hidden_size, cfg.norm_eps)
        self.moe = SparseMoE(cfg)

    def forward(self, x, offset=0, past=None, use_cache=False):
        att, cache = self.attn(self.attn_norm(x), offset=offset, past=past, use_cache=use_cache)
        x = x + att
        ffn, aux, z = self.moe(self.ffn_norm(x))
        return x + ffn, aux, z, cache


class MixtralLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([TransformerBlock(cfg, i) for i in range(cfg.num_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        self.apply(self._initialize)

    @staticmethod
    def _initialize(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, RMSNorm):
            nn.init.ones_(m.weight)
        if isinstance(m, GQAAttention) and hasattr(m, "sinks"):
            nn.init.zeros_(m.sinks)
        if isinstance(m, SparseMoE):
            if hasattr(m, "expert_bias"):
                m.expert_bias.zero_()
            m._load_counts = None

    def reset_all_parameters(self):
        """Use after FSDP2 meta initialization and to_empty."""
        self.apply(self._initialize)

    def update_router_biases(self, reduce_fn=None) -> None:
        """Call once after every optimizer.step(); no-op unless router_bias_update_rate > 0."""
        for layer in self.layers:
            layer.moe.update_bias(reduce_fn)

    def layer_types(self) -> list[str]:
        return ["sliding" if layer.attn.is_sliding else "global" for layer in self.layers]

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None,
                *, offset: int = 0,
                past_key_values: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
                use_cache: bool = False):
        if input_ids.ndim != 2:
            raise ValueError("input_ids must be [batch, time]")
        b, t = input_ids.shape
        if t < 1 or offset < 0 or offset + t > self.cfg.max_seq_len:
            raise ValueError("input length/position exceeds configured max_seq_len")
        if past_key_values is not None and len(past_key_values) != len(self.layers):
            raise ValueError("cache must contain one entry per layer")
        if labels is not None and labels.shape != input_ids.shape:
            raise ValueError("labels must be aligned with input_ids")
        x = self.embed(input_ids)
        total_aux = x.new_zeros((), dtype=torch.float32)
        total_z = x.new_zeros((), dtype=torch.float32)
        new_caches = []
        for i, layer in enumerate(self.layers):
            past = None if past_key_values is None else past_key_values[i]
            if self.cfg.gradient_checkpointing and self.training and not use_cache:
                def wrapped(z, layer=layer):
                    y, aux, zl, _ = layer(z, offset=offset)
                    return y, aux, zl
                x, aux, zl = checkpoint(wrapped, x, use_reentrant=False)
                cache = None
            else:
                x, aux, zl, cache = layer(x, offset=offset, past=past, use_cache=use_cache)
            total_aux = total_aux + aux
            total_z = total_z + zl
            if use_cache:
                new_caches.append(cache)
        logits = self.lm_head(self.norm(x))
        aux = total_aux / len(self.layers)
        z_loss = total_z / len(self.layers)
        ce = None
        loss = None
        if labels is not None:
            ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                 labels.reshape(-1), ignore_index=-100)
            loss = ce + self.cfg.aux_loss_coef * aux
            if self.cfg.router_z_loss_coef > 0:
                loss = loss + self.cfg.router_z_loss_coef * z_loss
        return {"logits": logits, "loss": loss, "ce_loss": ce, "aux_loss": aux,
                "router_z_loss": z_loss,
                "past_key_values": new_caches if use_cache else None}

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def active_parameter_estimate(self):
        # Structural approximation: all non-routed weights (incl. shared expert) + top-k experts/layer.
        non_expert = sum(p.numel() for name, p in self.named_parameters() if ".experts." not in name)
        expert_size = sum(p.numel() for p in self.layers[0].moe.experts[0].parameters())
        return non_expert + self.cfg.num_layers * self.cfg.top_k * expert_size
