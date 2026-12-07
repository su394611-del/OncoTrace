# MedSparse v2 architecture

MedSparse v2 upgrades the base `medsparse` model in three areas: the mixture of experts, sliding-window attention and grouped-query attention (GQA). Every option is off by default. Any v1 config or checkpoint (including the 38.8M MIRIAD model) still loads with `strict=True` and gives bit-identical logits.

## What changed

| Area | v1 | v2 option (config key) | Used by |
|---|---|---|---|
| GQA | K/V copied with `repeat_interleave` | Native SDPA `enable_gqa` (always on, no copies) | Llama 3, Qwen3 |
| | head_dim = hidden / heads | `head_dim` (decoupled) | Qwen3, Gemma 3 |
| | none | `qk_norm` per-head RMSNorm on Q and K | Qwen3, OLMo 2, Gemma 3 |
| Sliding window | all-global or all-sliding | `attention_mode: "hybrid"` with `global_every`: local sliding layers plus periodic global layers | Gemma 3 (5:1), gpt-oss (1:1) |
| | one RoPE base | `rope_local_theta` (e.g. 10k local / 1M global) | Gemma 3 |
| | none | `attention_sinks`: learned per-head sink logits | gpt-oss, StreamingLLM |
| | KV cache | rolling O(window) cache on sliding layers, full cache on global layers | |
| MoE | 4–8 coarse experts, top-2 | fine-grained experts (`num_experts`, `intermediate_size`, `top_k`) | DeepSeek-MoE / V3 |
| | none | `num_shared_experts`, `shared_intermediate_size` | DeepSeek-V3, Qwen-MoE |
| | softmax router | `router: "sigmoid"` | DeepSeek-V3 |
| | aux loss only | `router_bias_update_rate`: auxiliary-loss-free balancing bias (selection only) | DeepSeek-V3 |
| | none | `router_z_loss_coef` | ST-MoE |
| | per-expert `torch.where` scan | sort-based dispatch | |

Training scripts call `after_optimizer_step(model)` (or `model.update_router_biases()`) after each `optimizer.step()`. This applies the balancing-bias update, all-reduced under DDP or FSDP. It does nothing for v1 configs.

## Path A: upgrade the MIRIAD-trained 38.8M model (recommended)

`scripts/upcycle_miriad_v2.py` converts the trained checkpoint without losing what it learned:

* Each of the 4 trained experts (width 768) becomes 4 sub-experts of width 192, giving 16 experts at top-8 with `routed_scaling_factor` 4. SwiGLU is a sum over hidden units, so the output is mathematically identical.
* Layers alternate sliding (window 512) and global attention. Native GQA is used, with an aux-free bias, z-loss, and attention sinks initialised at -3.
* QK-norm and a separate local RoPE base are left off, because neither can be added without changing what the model learned.

Result on the real `medsparse-healthcare-miriad-sft` weights (38,797,464 parameters vs 38,779,008):

| 20 held-out MIRIAD Q&As (miriad_outputs.md) | v1 released | v2 upcycled |
|---|---|---|
| answer perplexity, seq 192 | 12.938 | 12.939 |
| answer perplexity, seq 512 | 13.893 | 13.894 |

Continue MIRIAD SFT from the upcycled folder so the sub-experts, sinks and router bias can specialise:

```
python MIRIAD_5_8M_Full_Parameter_SFT/full_sft_miriad.py train --project . \
    --model-dir models/medsparse_miriad_v2_upcycled --data-dir <miriad parquet dir> \
    --out models/miriad_v2_sft_run1 --device cuda
```

## Path B: train a v2 from scratch at the same size

`configs/medsparse_38m_v2.json` (38.61M total parameters, 22.7M active) has:

* 8 layers, hybrid 3:1 local:global attention, window 512, local RoPE base 10k
* sinks, QK-norm, GQA 6:2 with head_dim 64
* 16 experts × 144 at top-4, plus 1 shared expert × 288
* sigmoid router with aux-free bias (0.003) and z-loss
* tied embeddings

## Tests

`tests/test_v2_architecture.py` covers: v1 key compatibility, the hybrid layer pattern, gradients reaching every new parameter, causality, window locality, chunked KV-cache equivalence (with and without sinks), sink neutrality, bias balancing, gradient checkpointing, MQA and softmax variants, the 38M config budget and function-preserving upcycling.
