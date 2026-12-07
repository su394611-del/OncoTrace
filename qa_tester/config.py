"""Model architecture and validation.

Every v2 option defaults to the original (v1) MedSparse behaviour, so existing
config JSON files and checkpoints load unchanged (strict state_dict load).
See configs/medsparse_38m_v2.json for the upgraded ~38.8M architecture.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Optional


@dataclass
class ModelConfig:
    vocab_size: int = 32000
    hidden_size: int = 4096
    num_layers: int = 32
    num_heads: int = 32
    num_kv_heads: int = 8
    intermediate_size: int = 14336
    num_experts: int = 8
    top_k: int = 2
    max_seq_len: int = 32768
    rope_theta: float = 1_000_000.0
    norm_eps: float = 1e-5
    # "global"  : full causal attention in every layer (v1 default)
    # "sliding" : sliding-window attention in every layer (v1 Mistral-style)
    # "hybrid"  : interleaved local sliding-window layers + periodic global layers
    #             (Gemma-3 / gpt-oss style); every `global_every`-th layer is global.
    attention_mode: str = "global"
    sliding_window: int = 4096
    attention_chunk: int = 256
    aux_loss_coef: float = 0.02
    tie_embeddings: bool = False
    gradient_checkpointing: bool = False

    # ---- v2: attention / GQA -------------------------------------------------
    head_dim: Optional[int] = None          # decoupled head size (Qwen3/Gemma); None = hidden/heads
    qk_norm: bool = False                   # per-head RMSNorm on Q and K before RoPE (Qwen3/OLMo2/Gemma3)
    attention_sinks: bool = False           # learned per-head softmax sink logits (gpt-oss / StreamingLLM)
    global_every: int = 4                   # hybrid mode: layers global_every, 2*global_every, ... are global
    rope_local_theta: Optional[float] = None  # RoPE base for sliding layers (Gemma-3 uses 10k local / 1M global)

    # ---- v2: mixture of experts ---------------------------------------------
    router: str = "softmax"                 # "softmax" (Mixtral, v1) or "sigmoid" (DeepSeek-V3)
    num_shared_experts: int = 0             # always-on shared expert(s) (DeepSeek-MoE / Qwen-MoE)
    shared_intermediate_size: Optional[int] = None  # per shared expert; None = intermediate_size
    router_bias_update_rate: float = 0.0    # >0 enables auxiliary-loss-free load balancing bias (DeepSeek-V3)
    router_z_loss_coef: float = 0.0         # router logit z-loss (ST-MoE) for numerical stability
    routed_scaling_factor: float = 1.0      # scale applied to routed expert output
    # How routed tokens reach their experts (the model is a sparse top-k MoE in every mode):
    #   "sparse"   : sort-based dispatch, each token computed only by its top-k experts (GPU/CPU)
    #   "capacity" : sparse dispatch into fixed-size per-expert buffers (GShard/Switch style) so
    #                shapes are static for TPU/XLA; tokens beyond capacity skip that expert
    #   "dense"    : reference implementation that evaluates all experts (tests only)
    moe_dispatch: str = "sparse"
    moe_capacity_factor: float = 1.5        # capacity mode: slots per expert = factor * tokens * k / E

    def __post_init__(self):
        positive = ("vocab_size", "hidden_size", "num_layers", "num_heads", "num_kv_heads",
                    "intermediate_size", "num_experts", "top_k", "max_seq_len",
                    "sliding_window", "attention_chunk", "global_every")
        for field in positive:
            if getattr(self, field) < 1:
                raise ValueError(f"{field} must be positive")
        if self.head_dim is None and self.hidden_size % self.num_heads:
            raise ValueError("hidden_size must be divisible by num_heads (or set head_dim)")
        if self.head_dim is not None and self.head_dim < 2:
            raise ValueError("head_dim must be >= 2")
        if self.resolved_head_dim % 2:
            raise ValueError("head_dim must be even for rotary embeddings")
        if self.num_heads % self.num_kv_heads:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if self.top_k > self.num_experts:
            raise ValueError("top_k cannot exceed num_experts")
        if self.attention_mode not in {"global", "sliding", "hybrid"}:
            raise ValueError("attention_mode must be global, sliding or hybrid")
        if self.rope_theta <= 1 or self.aux_loss_coef < 0:
            raise ValueError("invalid rope_theta or aux_loss_coef")
        if self.rope_local_theta is not None and self.rope_local_theta <= 1:
            raise ValueError("rope_local_theta must be > 1")
        if self.router not in {"softmax", "sigmoid"}:
            raise ValueError("router must be softmax or sigmoid")
        if self.num_shared_experts < 0:
            raise ValueError("num_shared_experts cannot be negative")
        if self.shared_intermediate_size is not None and self.shared_intermediate_size < 1:
            raise ValueError("shared_intermediate_size must be positive")
        if self.router_bias_update_rate < 0 or self.router_z_loss_coef < 0:
            raise ValueError("router_bias_update_rate and router_z_loss_coef must be >= 0")
        if self.routed_scaling_factor <= 0:
            raise ValueError("routed_scaling_factor must be positive")
        if self.moe_dispatch not in {"sparse", "capacity", "dense"}:
            raise ValueError("moe_dispatch must be sparse, capacity or dense")
        if self.moe_capacity_factor <= 0:
            raise ValueError("moe_capacity_factor must be positive")

    @property
    def resolved_head_dim(self) -> int:
        return self.head_dim if self.head_dim is not None else self.hidden_size // self.num_heads

    def layer_is_sliding(self, index: int) -> bool:
        """True if layer `index` (0-based) uses sliding-window attention."""
        if self.attention_mode == "global":
            return False
        if self.attention_mode == "sliding":
            return True
        return (index + 1) % self.global_every != 0

    def layer_rope_theta(self, index: int) -> float:
        if self.layer_is_sliding(index) and self.rope_local_theta is not None:
            return self.rope_local_theta
        return self.rope_theta

    @classmethod
    def from_json(cls, path: str | Path) -> ModelConfig:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self) -> dict:
        return asdict(self)
