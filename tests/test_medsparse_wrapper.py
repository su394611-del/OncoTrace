"""GQA + sliding-window + MoE wrappers around a trained (v1) MedSparse model; no LoRA."""
import pytest
import torch
from qa_tester.config import ModelConfig
from qa_tester.model import MixtralLM
from qa_tester.medsparse_wrapper import (GQAOptions, MedSparseGQASlidingMoEWrapper, MedSparseMoEWrapper,
                                         MoEOptions, SlidingWindowOptions)


def trained_like_base():
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=120, hidden_size=48, num_layers=2, num_heads=6, num_kv_heads=2,
                      intermediate_size=64, num_experts=4, top_k=2, max_seq_len=256)
    m = MixtralLM(cfg).eval()
    for p in m.parameters():
        p.data.normal_(0, 0.2)
    return m


@pytest.mark.parametrize("kv", [None, 2, 6])
@pytest.mark.parametrize("shared", [0, 32])
def test_combined_wrapper_is_function_preserving(kv, shared):
    base = trained_like_base()
    w = MedSparseGQASlidingMoEWrapper(base, gqa=GQAOptions(kv), sliding=SlidingWindowOptions(64, 2),
                                      moe=MoEOptions(4, shared))
    assert w.function_preserving
    ids = torch.randint(0, 120, (2, 40))
    assert w.max_logit_difference(base, ids) < 1e-4
    assert w.model.layer_types() == ["sliding", "global"]
    assert w.cfg.num_experts == 16 and w.cfg.top_k == 8 and w.cfg.num_kv_heads == (kv or 2)


@pytest.mark.parametrize("kv", [1, 3])
def test_non_multiple_kv_heads_are_flagged_not_exact(kv):
    # Exact only when the new KV-head count is a multiple of the trained one (2 -> 2, 6).
    w = MedSparseGQASlidingMoEWrapper(trained_like_base(), gqa=GQAOptions(kv))
    assert not w.function_preserving and w.cfg.num_kv_heads == kv


def test_components_can_be_disabled_and_preset():
    base = trained_like_base()
    only_moe = MedSparseGQASlidingMoEWrapper(base, gqa=None, sliding=None, moe=MoEOptions(2))
    assert only_moe.cfg.attention_mode == "global" and only_moe.cfg.num_experts == 8
    preset = MedSparseMoEWrapper(base)
    assert preset.cfg.num_kv_heads == 2 and preset.cfg.attention_mode == "hybrid"


def test_full_parameter_no_lora_and_trainable(tmp_path):
    base = trained_like_base()
    w = MedSparseGQASlidingMoEWrapper(base).train()
    assert not any("lora" in n or "adapter" in n for n, _ in w.named_parameters())
    ids = torch.randint(0, 120, (2, 30))
    w(ids, labels=ids)["loss"].backward()
    assert all(p.grad is not None for p in w.parameters())
    w.update_router_biases()
    out = w.save_pretrained(tmp_path / "wrapped")
    cfg = ModelConfig.from_json(out / "config.json")
    reloaded = MixtralLM(cfg)
    from safetensors.torch import load_file
    reloaded.load_state_dict(load_file(str(out / "model.safetensors")), strict=True)


def test_sliding_window_cache_equivalence_after_wrapping():
    base = trained_like_base()
    w = MedSparseGQASlidingMoEWrapper(base, sliding=SlidingWindowOptions(8, 2)).eval()
    ids = torch.randint(0, 120, (1, 30))
    with torch.no_grad():
        full = w(ids)["logits"]
        past, parts = None, []
        for s, e in ((0, 7), (7, 8), (8, 20), (20, 30)):
            o = w(ids[:, s:e], offset=s, past_key_values=past, use_cache=True)
            parts.append(o["logits"]); past = o["past_key_values"]
    torch.testing.assert_close(full, torch.cat(parts, 1), rtol=1e-4, atol=1e-4)
    assert past[0][0].shape[-2] <= 7
