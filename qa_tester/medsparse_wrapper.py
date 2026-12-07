"""MedSparse wrappers around the MIRIAD-trained model: GQA + sliding window + MoE (full-parameter, no LoRA).

Classes
  MedSparseGQASlidingMoEWrapper  combined wrapper: GQA + sliding window + MoE
  MedSparseMoEWrapper            preset: MoE + sliding window (trained GQA layout kept)
  MedSparsePubMedWrapper         preset for continued pre-training of the MIRIAD model on
                                 the 70 GB MedRAG/PubMed corpus (see PRESETS["pubmed"])

Configurations are plain JSON (WrapperSpec): `PRESETS`, `WrapperSpec.from_json(path)`,
`spec.to_json(path)`; CLI: `--preset pubmed` or `--spec my_spec.json`.

Each component is also a standalone transform on (config, state_dict):
  apply_gqa(...), apply_sliding_window(...), apply_moe(...)

The wrapper loads the trained MIRIAD SFT checkpoint and wraps it at load time:

  Grouped-query attention
    * Native SDPA GQA kernel (no K/V repeat copies), trained 6 query / 2 KV heads kept by default.
    * `num_kv_heads` can be changed. A multiple of the trained count duplicates
      trained K/V heads (exact; MIRIAD 2 -> 6 = full MHA capacity for further
      training). Any other value mean-pools K/V heads per group (GQA uptraining,
      Ainslie et al. 2023): smaller KV cache but NOT exact (MIRIAD 2 -> 1 gives
      held-out perplexity ~400 until retrained), so continue full SFT first.

  Mixture of experts (full-weight experts, no adapters)
    * Fine-grained experts: each trained SwiGLU expert (width 768) is segmented
      into `granularity` full-weight sub-experts (default 4 x 192). The gate rows
      are copied, top_k is multiplied by the same factor and routed_scaling_factor
      compensates, so the wrapped model starts with the exact MIRIAD function.
    * DeepSeek-V3 auxiliary-loss-free balancing bias plus router z-loss.
    * Optional always-on shared expert (full weights, output projection zero-init).

  Sliding window
    * Hybrid attention: sliding-window layers alternating with global layers
      (`global_every=2`), bounded O(window) KV cache on the sliding layers.
    * Learned attention sinks (init -3: no measurable change on MIRIAD held-out).
    * The trained RoPE base (1e6) and native GQA are kept on every layer.

Every parameter is an ordinary trainable tensor; nothing is frozen and there are no
LoRA/adapter modules. Continue full-parameter SFT with full_sft_miriad.py.

  python -m qa_tester.medsparse_wrapper build --src hf_release/medsparse-healthcare-miriad-sft \
         --out models/medsparse_miriad_gqa_swa_moe
  python -m qa_tester.medsparse_wrapper build --wrapper moe-swa --src ... --out models/medsparse_miriad_moe_swa
  python -m qa_tester.medsparse_wrapper build --preset pubmed --src hf_release/medsparse-healthcare-miriad-sft \
         --out models/medsparse_pubmed_init
  python -m qa_tester.medsparse_wrapper spec --preset pubmed --out my_spec.json   # edit, then --spec my_spec.json
  python -m qa_tester.medsparse_wrapper ask --src hf_release/medsparse-healthcare-miriad-sft \
         --question "What are the symptoms of hypothyroidism?"
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import shutil
from pathlib import Path
from typing import Optional

import torch
from torch import nn

from .config import ModelConfig
from .model import MixtralLM

_ADAPTER_MARKERS = ("lora", "adapter", "peft")


# ----------------------------------------------------------------------------- options
@dataclass
class GQAOptions:
    num_kv_heads: Optional[int] = None      # None = keep the trained layout (MIRIAD: 2 KV heads for 6 Q heads)


@dataclass
class SlidingWindowOptions:
    sliding_window: int = 512
    global_every: int = 2                   # 2 = alternate sliding/global (gpt-oss); 0 = every layer sliding
    sinks: bool = True
    sink_init: float = -3.0                 # MIRIAD held-out perplexity 12.938 -> 12.939, still trainable


@dataclass
class MoEOptions:
    granularity: int = 4                    # 4 trained experts x 768 -> 16 full-weight experts x 192
    shared_expert_size: int = 0             # >0 adds an always-on full-weight shared expert (zero-init output)
    bias_rate: float = 1e-3                 # DeepSeek-V3 aux-loss-free balancing bias
    z_loss: float = 1e-3                    # ST-MoE router z-loss


@dataclass
class WrapperSpec:
    """Complete wrapper configuration (JSON round-trippable). None disables a component."""
    gqa: Optional[GQAOptions] = None
    sliding: Optional[SlidingWindowOptions] = None
    moe: Optional[MoEOptions] = None
    max_seq_len: Optional[int] = None       # None = keep the source model's limit
    moe_capacity_factor: float = 1.5        # TPU capacity dispatch (sparse MoE with static shapes)
    description: str = ""

    def components(self) -> dict:
        return {"gqa": self.gqa, "sliding": self.sliding, "moe": self.moe}

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "WrapperSpec":
        d = dict(d)
        known = {"gqa": GQAOptions, "sliding": SlidingWindowOptions, "moe": MoEOptions}
        for key, typ in known.items():
            if d.get(key) is not None:
                d[key] = typ(**d[key])
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown wrapper spec keys: {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def from_json(cls, path: str | Path) -> "WrapperSpec":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path


PRESETS = {
    # What the MIRIAD Q&A wrappers use (38.8M parameters, exact at init).
    "miriad": WrapperSpec(GQAOptions(), SlidingWindowOptions(), MoEOptions(),
                          description="MIRIAD Q&A: native GQA 6q/2kv, hybrid SWA 512, 16x192 experts top-8"),
    # Continued pre-training on MedRAG/PubMed (23.9M abstracts, ~7.1B tokens): the
    # trained 2 KV heads (exact), hybrid sliding/global attention for 1k-4k documents,
    # fine-grained experts plus a shared expert that learns the common biomedical
    # register while routed experts specialise (DeepSeekMoE), and a longer context.
    "pubmed": WrapperSpec(
        GQAOptions(num_kv_heads=None),
        SlidingWindowOptions(sliding_window=512, global_every=2, sinks=True, sink_init=-3.0),
        MoEOptions(granularity=4, shared_expert_size=384, bias_rate=1e-3, z_loss=1e-3),
        max_seq_len=4096, moe_capacity_factor=1.5,
        description="PubMed continued pre-training: GQA 6q/2kv, hybrid SWA 512 + global, "
                    "16x192 routed experts top-8 + 1x384 shared expert, 4k context"),
}


# ----------------------------------------------------------------------------- loading
def _read_state(folder: Path) -> dict:
    st = folder / "model.safetensors"
    if st.is_file():
        from safetensors.torch import load_file
        state = load_file(str(st), device="cpu")
    elif (folder / "model.pt").is_file():
        payload = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
        state = payload.get("model", payload)
    else:
        raise FileNotFoundError(f"No model.safetensors or model.pt in {folder}")
    state = {k.removeprefix("_orig_mod.").removeprefix("module."): v for k, v in state.items()}
    bad = [k for k in state if any(m in k.lower() for m in _ADAPTER_MARKERS)]
    if bad:
        raise ValueError(f"Source contains LoRA/adapter tensors ({bad[:3]}...); merge them first. "
                         "These wrappers work on full weights only.")
    return state


def load_base(src: str | Path) -> MixtralLM:
    src = Path(src)
    cfg = ModelConfig.from_json(src / "config.json")
    cfg.gradient_checkpointing = False
    base = MixtralLM(cfg)
    base.load_state_dict(_read_state(src), strict=True)
    if (cfg.attention_mode == "hybrid" or cfg.attention_sinks or cfg.num_shared_experts
            or cfg.router != "softmax" or cfg.routed_scaling_factor != 1.0 or cfg.qk_norm):
        raise ValueError("Source model is already wrapped/v2; pass the original MIRIAD model")
    return base


# ----------------------------------------------------------------------------- component transforms
def apply_gqa(cfg: dict, state: dict, opt: GQAOptions) -> tuple[dict, dict, bool]:
    """Re-group K/V heads. Returns (cfg, state, exact). Query head h uses KV head h // (H / Hk)."""
    old_hk, h = cfg["num_kv_heads"], cfg["num_heads"]
    new_hk = opt.num_kv_heads or old_hk
    if h % new_hk:
        raise ValueError(f"num_kv_heads={new_hk} must divide num_heads={h}")
    cfg = dict(cfg, num_kv_heads=new_hk)
    if new_hk == old_hk:
        return cfg, state, True                      # native GQA kernel only, weights unchanged
    d = cfg["head_dim"] or cfg["hidden_size"] // h
    old_group, new_group = h // old_hk, h // new_hk
    exact = True
    state = dict(state)
    for li in range(cfg["num_layers"]):
        for name in ("k_proj", "v_proj"):
            key = f"layers.{li}.attn.{name}.weight"
            w = state[key].view(old_hk, d, -1)
            heads = []
            for j in range(new_hk):
                q_heads = range(j * new_group, (j + 1) * new_group)
                sources = sorted({q // old_group for q in q_heads})
                exact &= len(sources) == 1
                heads.append(w[sources].mean(0))     # copy (expand) or mean-pool (shrink)
            state[key] = torch.stack(heads).reshape(new_hk * d, -1).clone()
    return cfg, state, exact


def apply_sliding_window(cfg: dict, state: dict, opt: SlidingWindowOptions) -> tuple[dict, dict]:
    hybrid = opt.global_every > 0
    cfg = dict(cfg, attention_mode="hybrid" if hybrid else "sliding",
               global_every=opt.global_every if hybrid else cfg.get("global_every", 4),
               sliding_window=opt.sliding_window, attention_sinks=opt.sinks,
               rope_local_theta=None)             # keep the trained RoPE base on every layer
    state = dict(state)
    if opt.sinks:
        for li in range(cfg["num_layers"]):
            state[f"layers.{li}.attn.sinks"] = torch.full((cfg["num_heads"],), float(opt.sink_init))
    return cfg, state


def apply_moe(cfg: dict, state: dict, opt: MoEOptions) -> tuple[dict, dict]:
    g = opt.granularity
    if g < 1 or cfg["intermediate_size"] % g:
        raise ValueError(f"granularity must divide intermediate_size={cfg['intermediate_size']}")
    old_e, sub, hidden = cfg["num_experts"], cfg["intermediate_size"] // g, cfg["hidden_size"]
    cfg = dict(cfg, num_experts=old_e * g, intermediate_size=sub, top_k=cfg["top_k"] * g,
               routed_scaling_factor=float(g), router="softmax",
               router_bias_update_rate=opt.bias_rate, router_z_loss_coef=opt.z_loss,
               num_shared_experts=1 if opt.shared_expert_size else 0,
               shared_intermediate_size=opt.shared_expert_size or None)
    new = {k: v for k, v in state.items() if ".moe.experts." not in k and not k.endswith(".moe.gate.weight")}
    for li in range(cfg["num_layers"]):
        p = f"layers.{li}.moe."
        new[p + "gate.weight"] = state[p + "gate.weight"].repeat_interleave(g, dim=0).clone()
        for e in range(old_e):
            w1, w3, w2 = (state[f"{p}experts.{e}.{n}.weight"] for n in ("w1", "w3", "w2"))
            for s in range(g):
                rows, dst = slice(s * sub, (s + 1) * sub), f"{p}experts.{e * g + s}."
                new[dst + "w1.weight"] = w1[rows].clone()
                new[dst + "w3.weight"] = w3[rows].clone()
                new[dst + "w2.weight"] = w2[:, rows].clone()
        if opt.shared_expert_size:
            gen = torch.Generator().manual_seed(1000 + li)
            new[p + "shared_expert.w1.weight"] = torch.randn(opt.shared_expert_size, hidden, generator=gen) * 0.02
            new[p + "shared_expert.w3.weight"] = torch.randn(opt.shared_expert_size, hidden, generator=gen) * 0.02
            new[p + "shared_expert.w2.weight"] = torch.zeros(hidden, opt.shared_expert_size)  # adds 0 at start
        if opt.bias_rate > 0:
            new[p + "expert_bias"] = torch.zeros(cfg["num_experts"])
    return cfg, new


# ----------------------------------------------------------------------------- wrapper classes
class MedSparseGQASlidingMoEWrapper(nn.Module):
    """Combined GQA + sliding-window + MoE wrapper around a trained MedSparse (MIRIAD) model.

    Pass None for a component to leave that part of the trained model untouched.
    All weights are ordinary trainable tensors: no LoRA, no adapters, nothing frozen.
    """

    def __init__(self, base_model: MixtralLM, *, gqa: Optional[GQAOptions] = GQAOptions(),
                 sliding: Optional[SlidingWindowOptions] = SlidingWindowOptions(),
                 moe: Optional[MoEOptions] = MoEOptions(), max_seq_len: Optional[int] = None,
                 moe_capacity_factor: Optional[float] = None):
        super().__init__()
        self.base_config = base_model.cfg
        self.components = {"gqa": gqa, "sliding_window": sliding, "moe": moe}
        cfg = base_model.cfg.to_dict()
        state = {k: v.detach().cpu() for k, v in base_model.state_dict().items()}
        self.function_preserving = True
        if gqa is not None:
            cfg, state, exact = apply_gqa(cfg, state, gqa)
            self.function_preserving &= exact
        if sliding is not None:
            cfg, state = apply_sliding_window(cfg, state, sliding)
        if moe is not None:
            cfg, state = apply_moe(cfg, state, moe)
        if max_seq_len:
            cfg["max_seq_len"] = int(max_seq_len)
        if moe_capacity_factor:
            cfg["moe_capacity_factor"] = float(moe_capacity_factor)
        self.max_seq_len_override = max_seq_len
        self.model = MixtralLM(ModelConfig(**cfg))
        self.model.load_state_dict(state, strict=True)
        self.assert_full_parameter()

    # -- same interface as MixtralLM, so qa_tester engine / SFT code can use it directly --
    @property
    def cfg(self) -> ModelConfig:
        return self.model.cfg

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def update_router_biases(self) -> None:
        self.model.update_router_biases()

    def count_parameters(self) -> int:
        return self.model.count_parameters()

    @classmethod
    def from_pretrained(cls, src: str | Path, **components):
        wrapper = cls(load_base(src), **components)
        wrapper.source = str(src)
        return wrapper

    @classmethod
    def from_spec(cls, base_or_src, spec: WrapperSpec | str | Path):
        """Build from a WrapperSpec, a preset name ("miriad", "pubmed") or a spec JSON path."""
        if isinstance(spec, str) and spec in PRESETS:
            spec = PRESETS[spec]
        elif not isinstance(spec, WrapperSpec):
            spec = WrapperSpec.from_json(spec)
        base = base_or_src if isinstance(base_or_src, MixtralLM) else load_base(base_or_src)
        wrapper = MedSparseGQASlidingMoEWrapper(base, **spec.components(), max_seq_len=spec.max_seq_len,
                                                moe_capacity_factor=spec.moe_capacity_factor)
        wrapper.spec = spec
        if not isinstance(base_or_src, MixtralLM):
            wrapper.source = str(base_or_src)
        return wrapper

    def save_pretrained(self, out: str | Path, tokenizer_src: Optional[str | Path] = None) -> Path:
        """Write a folder that qa_tester, check_miriad_outputs.py and full_sft_miriad.py load directly."""
        from safetensors.torch import save_file
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        cfg = self.cfg.to_dict()
        cfg["gradient_checkpointing"] = bool(self.base_config.gradient_checkpointing)
        save_file({k: v.detach().cpu().contiguous() for k, v in self.model.state_dict().items()},
                  str(out / "model.safetensors"))
        (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        src = tokenizer_src or getattr(self, "source", None)
        for name in ("tokenizer.json", "LICENSE", "NOTICE.md"):
            if src and (Path(src) / name).is_file():
                shutil.copy2(Path(src) / name, out / name)
        (out / "wrapper.json").write_text(json.dumps(self.report(), indent=2), encoding="utf-8")
        return out

    def assert_full_parameter(self) -> None:
        if any(any(m in n.lower() for m in _ADAPTER_MARKERS) for n, _ in self.model.named_parameters()):
            raise AssertionError("adapter/LoRA parameters found; wrapper must be full-parameter")
        if not all(p.requires_grad for p in self.model.parameters()):
            raise AssertionError("some parameters are frozen; wrapper trains all weights")

    @torch.no_grad()
    def max_logit_difference(self, base_model: MixtralLM, input_ids: torch.Tensor) -> float:
        """Exactness check vs. the unwrapped model (sinks neutralised for the check)."""
        self.model.eval()
        base_model.eval()
        layers = [l for l in self.model.layers if hasattr(l.attn, "sinks")]
        saved = [l.attn.sinks.clone() for l in layers]
        for l in layers:
            l.attn.sinks.fill_(-1e4)
        try:
            return (self.model(input_ids)["logits"] - base_model(input_ids)["logits"]).abs().max().item()
        finally:
            for l, s in zip(layers, saved):
                l.attn.sinks.copy_(s)

    def kv_cache_bytes(self, context: int, bytes_per_value: int = 2) -> int:
        c, d = self.cfg, self.cfg.resolved_head_dim
        per_tok = 2 * c.num_kv_heads * d * bytes_per_value
        return sum(per_tok * (min(context, c.sliding_window - 1) if l.attn.is_sliding else context)
                   for l in self.model.layers)

    def report(self) -> dict:
        m, c = self.model, self.cfg
        b = self.base_config
        base_kv = 2 * b.num_kv_heads * (b.hidden_size // b.num_heads) * 2 * b.num_layers * 2048
        return {"wrapper": type(self).__name__, "lora_or_adapters": False, "all_parameters_trainable": True,
                "function_preserving_at_init": self.function_preserving,
                "source": getattr(self, "source", None),
                "components": {k: (asdict(v) if v is not None else None) for k, v in self.components.items()},
                "parameters": m.count_parameters(), "active_parameters": m.active_parameter_estimate(),
                "query_heads": c.num_heads, "kv_heads": c.num_kv_heads,
                "experts_per_layer": c.num_experts, "experts_per_token": c.top_k,
                "shared_experts": c.num_shared_experts, "layer_types": m.layer_types(),
                "sliding_window": c.sliding_window, "rope_theta": c.rope_theta,
                "max_seq_len": c.max_seq_len,
                "spec": getattr(self, "spec", None) and self.spec.to_dict(),
                "kv_cache_mib_at_2048_fp16": round(self.kv_cache_bytes(2048) / 2**20, 3),
                "source_kv_cache_mib_at_2048_fp16": round(base_kv / 2**20, 3)}


class MedSparseMoEWrapper(MedSparseGQASlidingMoEWrapper):
    """Preset: MoE + sliding window; the trained GQA layout is kept (native GQA kernel)."""

    def __init__(self, base_model: MixtralLM, *, sliding: Optional[SlidingWindowOptions] = SlidingWindowOptions(),
                 moe: Optional[MoEOptions] = MoEOptions()):
        super().__init__(base_model, gqa=GQAOptions(), sliding=sliding, moe=moe)


class MedSparsePubMedWrapper(MedSparseGQASlidingMoEWrapper):
    """Preset for continued pre-training on MedRAG/PubMed (PRESETS["pubmed"]); exact at init."""

    def __init__(self, base_model: MixtralLM, spec: WrapperSpec = PRESETS["pubmed"]):
        super().__init__(base_model, **spec.components(), max_seq_len=spec.max_seq_len,
                         moe_capacity_factor=spec.moe_capacity_factor)
        self.spec = spec


# ----------------------------------------------------------------------------- CLI
def _components(a) -> dict:
    sliding = None if a.no_sliding else SlidingWindowOptions(a.sliding_window, a.global_every,
                                                            not a.no_sinks, a.sink_init)
    moe = None if a.no_moe else MoEOptions(a.granularity, a.shared_expert_size, a.bias_update_rate,
                                           a.router_z_loss)
    if a.wrapper == "moe-swa":
        return {"sliding": sliding, "moe": moe}
    return {"gqa": GQAOptions(a.num_kv_heads), "sliding": sliding, "moe": moe}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="MedSparse GQA + sliding-window + MoE wrappers (full-parameter, no LoRA)")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("build", "ask"):
        s = sub.add_parser(name)
        s.add_argument("--src", required=True, type=Path, help="trained MIRIAD model folder")
        s.add_argument("--wrapper", choices=["combined", "moe-swa"], default="combined")
        s.add_argument("--preset", choices=sorted(PRESETS), default=None,
                       help="use a complete preset (individual component flags are then ignored)")
        s.add_argument("--spec", type=Path, default=None, help="wrapper spec JSON (overrides --preset)")
        s.add_argument("--num-kv-heads", type=int, default=None, help="GQA KV heads (default: keep trained 2)")
        s.add_argument("--no-sliding", action="store_true")
        s.add_argument("--sliding-window", type=int, default=512)
        s.add_argument("--global-every", type=int, default=2, help="0 = all layers sliding")
        s.add_argument("--no-sinks", action="store_true")
        s.add_argument("--sink-init", type=float, default=-3.0)
        s.add_argument("--no-moe", action="store_true")
        s.add_argument("--granularity", type=int, default=4)
        s.add_argument("--shared-expert-size", type=int, default=0,
                       help="0 keeps 38.8M params; e.g. 384 adds a full-weight shared expert per layer")
        s.add_argument("--bias-update-rate", type=float, default=1e-3)
        s.add_argument("--router-z-loss", type=float, default=1e-3)
    sub.choices["build"].add_argument("--out", required=True, type=Path)
    dump = sub.add_parser("spec", help="print or write a preset as JSON, to edit and pass with --spec")
    dump.add_argument("--preset", choices=sorted(PRESETS), default="pubmed")
    dump.add_argument("--out", type=Path, default=None)
    ask = sub.choices["ask"]
    ask.add_argument("--question", required=True)
    ask.add_argument("--max-new-tokens", type=int, default=96)
    ask.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    a = p.parse_args(argv)
    if a.command == "spec":
        spec = PRESETS[a.preset]
        if a.out:
            print(spec.to_json(a.out))
        else:
            print(json.dumps(spec.to_dict(), indent=2))
        return

    base = load_base(a.src)
    if a.spec or a.preset:
        wrapper = MedSparseGQASlidingMoEWrapper.from_spec(base, a.spec or a.preset)
    else:
        cls = MedSparseMoEWrapper if a.wrapper == "moe-swa" else MedSparseGQASlidingMoEWrapper
        wrapper = cls(base, **_components(a))
    wrapper.source = str(a.src)
    if a.command == "build":
        if a.out.exists() and any(a.out.iterdir()):
            p.error(f"{a.out} is not empty")
        torch.manual_seed(0)
        window = wrapper.cfg.sliding_window if wrapper.cfg.attention_mode != "global" else 192
        ids = torch.randint(0, base.cfg.vocab_size, (2, min(192, window)))
        diff = wrapper.max_logit_difference(base, ids)
        wrapper.save_pretrained(a.out)
        print(json.dumps({**wrapper.report(), "max_abs_logit_diff_vs_source": diff}, indent=2))
        if wrapper.function_preserving and diff > 1e-3:
            raise SystemExit(f"Wrapped model deviates from source (max |dlogit| {diff:.3g})")
        if not wrapper.function_preserving:
            print("NOTE: KV heads were mean-pooled (GQA uptraining); continue full SFT before use.")
    else:
        from tokenizers import Tokenizer
        from .engine import MedicalQAEngine
        device = torch.device(a.device)
        tok = Tokenizer.from_file(str(a.src / "tokenizer.json"))
        result = MedicalQAEngine(wrapper.model.to(device).eval(), tok, device).answer(
            a.question, max_new_tokens=a.max_new_tokens)
        print(result.answer)


if __name__ == "__main__":
    main()
