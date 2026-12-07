# MedSparse wrappers for the MIRIAD-trained model (full-parameter, no LoRA)

`qa_tester/medsparse_wrapper.py` wraps the trained MIRIAD model (`hf_release/medsparse-healthcare-miriad-sft`) at load time.

| Class | GQA | Sliding window | MoE |
|---|---|---|---|
| `MedSparseGQASlidingMoEWrapper` (combined) | native kernel; KV heads configurable | hybrid sliding/global + sinks | 16 full-weight experts, top-8, aux-free bias |
| `MedSparseMoEWrapper` (preset) | trained 6Q/2KV kept | yes | yes |

Each part is also a standalone transform (`apply_gqa`, `apply_sliding_window`, `apply_moe`), and passing `None` turns that part off. Every expert is a real SwiGLU weight block. There are no LoRA or adapter modules, and all 38.8M parameters train.

## Results on the 20 held-out MIRIAD questions (answer perplexity, seq 192)

| Model | Parameters | KV cache @2048 (fp16) | Perplexity |
|---|---|---|---|
| MIRIAD v1 (released) | 38,779,008 | 4.0 MiB | 12.938 |
| Combined (default, 2 KV heads) | 38,797,464 | 2.5 MiB | 12.939 |
| Combined, `--num-kv-heads 6` (exact expansion) | 39,583,896 | 7.5 MiB | 12.939 |
| Combined, `--num-kv-heads 1` (mean-pooled) | 38,600,856 | 1.25 MiB | 400 (needs retraining) |
| MoE + SWA preset | 38,797,464 | 2.5 MiB | 12.939 |

## Usage (from `Healthcare_MoE_QA_Tester`)

```
python -m qa_tester.medsparse_wrapper build --src hf_release\medsparse-healthcare-miriad-sft --out models\medsparse_miriad_gqa_swa_moe
python -m qa_tester.medsparse_wrapper ask   --src hf_release\medsparse-healthcare-miriad-sft --question "What are the common symptoms of hypothyroidism?"
python MIRIAD_5_8M_Full_Parameter_SFT\full_sft_miriad.py train --project . --model-dir models\medsparse_miriad_gqa_swa_moe --data-dir <miriad dir> --out models\miriad_gqa_swa_moe_sft --device cuda
```

```python
from qa_tester.medsparse_wrapper import (MedSparseGQASlidingMoEWrapper, GQAOptions,
                                         SlidingWindowOptions, MoEOptions)
w = MedSparseGQASlidingMoEWrapper.from_pretrained(
        "hf_release/medsparse-healthcare-miriad-sft",
        gqa=GQAOptions(num_kv_heads=None),                      # keep trained 2 KV heads
        sliding=SlidingWindowOptions(sliding_window=512, global_every=2),
        moe=MoEOptions(granularity=4, shared_expert_size=0))
w.save_pretrained("models/medsparse_miriad_gqa_swa_moe")
```

The wrapped model starts out identical to MIRIAD v1. Gains come only after continued full SFT, which lets the 16 experts, the sinks and the router bias specialise. `full_sft_miriad.py` already calls `update_router_biases()` after each optimizer step.
