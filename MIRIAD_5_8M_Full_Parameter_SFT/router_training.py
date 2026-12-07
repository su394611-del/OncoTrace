"""Router (MoE gate) training for the wrapped MedSparse models, shared by both trainers.

The upcycled model starts with copied gate rows (each of the 16 fine-grained experts
inherits its parent expert's router row), so it reproduces the MIRIAD model exactly but
its experts are not yet specialised. Training runs in two stages:

  1. router stage  (--router-only-steps): only the routers (layers.*.moe.gate) learn, at
     --router-lr-mult x peak LR; every other weight gets LR 0 (still an ordinary trainable
     tensor: nothing frozen, no LoRA, DDP/XLA graphs unchanged). The aux-loss-free balancing
     bias and router z-loss stay active. Capped at a quarter of the run.
  2. full stage: every parameter trains (fresh warm-up + cosine); routers use
     --router-lr-mult-after x the LR.

router_stats() reports per-step router health: expert-load coefficient of variation
(0 = perfectly balanced), routing entropy, capacity drop rate (TPU) and bias spread.
"""
from __future__ import annotations

import math


def is_router(name: str) -> bool:
    return ".moe.gate." in name


def build_optimizer(model, lr: float, weight_decay: float, betas=(0.9, 0.95)):
    import torch
    router, decay, no_decay = [], [], []
    for n, p in model.named_parameters():
        (router if is_router(n) else decay if p.ndim >= 2 else no_decay).append(p)
    groups = [{"params": router, "weight_decay": 0.0, "kind": "router"},
              {"params": decay, "weight_decay": weight_decay, "kind": "decay"},
              {"params": no_decay, "weight_decay": 0.0, "kind": "no_decay"}]
    groups = [g for g in groups if g["params"]]
    return torch.optim.AdamW(groups, lr=lr, betas=betas)


def router_stage_steps(requested: int, total: int) -> int:
    return max(0, min(int(requested), int(total) // 4))


def _cosine(step, total, warmup, peak, min_ratio):
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


def set_learning_rates(opt, step: int, total: int, *, peak: float, warmup: int, min_ratio: float,
                       router_only_steps: int, router_lr_mult: float, router_lr_mult_after: float):
    """Sets every group's LR for this step; returns (stage, base_lr)."""
    r = router_stage_steps(router_only_steps, total)
    if step < r:
        base = _cosine(step, r, max(1, min(warmup, r // 5)), peak, 1.0)          # short ramp, then flat
        for g in opt.param_groups:
            g["lr"] = base * router_lr_mult if g.get("kind") == "router" else 0.0
        return "router", base
    rest = max(1, total - r)
    base = _cosine(step - r, rest, min(warmup, max(1, rest // 5)), peak, min_ratio)
    for g in opt.param_groups:
        g["lr"] = base * (router_lr_mult_after if g.get("kind") == "router" else 1.0)
    return "full", base


def router_stats(core) -> dict:
    """Device tensors (no host sync); call before update_router_biases() consumes the counts."""
    import torch
    cvs, ents, drops, spreads = [], [], [], []
    for layer in core.layers:
        moe = getattr(layer, "moe", None)
        if moe is None:
            continue
        c = getattr(moe, "_load_counts", None)
        if c is not None:
            c = c.float()
            cvs.append(c.std() / c.mean().clamp_min(1e-6))
        if getattr(moe, "last_router_entropy", None) is not None:
            ents.append(moe.last_router_entropy)
        if getattr(moe, "last_drop_frac", None) is not None:
            drops.append(moe.last_drop_frac)
        b = getattr(moe, "expert_bias", None)
        if b is not None:
            spreads.append(b.max() - b.min())
    out = {}
    for key, vals in (("load_cv", cvs), ("router_entropy", ents), ("drop_frac", drops), ("bias_spread", spreads)):
        if vals:
            out[key] = torch.stack([v.float() for v in vals])
    return out


def stats_to_json(stats: dict) -> dict:
    return {k: [round(float(x), 4) for x in v.detach().cpu().tolist()] for k, v in stats.items()}
