# MedSparse on MedRAG/PubMed: GQA + sliding-window + MoE wrapper, continued pre-training

Start point: the MIRIAD-trained 38.8M model (`hf_release/medsparse-healthcare-miriad-sft`).
Data: MedRAG/PubMed, 1,166 JSONL files, 70 GB, about 23.9M abstracts and about 7.1B tokens.
Everything is full-parameter: no LoRA, no adapters, nothing frozen.

## 1. Wrapper preset `pubmed` (`qa_tester/medsparse_wrapper.py`)

| Component | Setting | At init |
|---|---|---|
| GQA | 6 query heads / 2 KV heads (trained layout), native SDPA GQA kernel | exact |
| Sliding window | hybrid: layers 0, 2 sliding (window 512), layers 1, 3 global; learned attention sinks (init -3) | exact (sinks neutral) |
| MoE | 4 x 768 experts split into 16 x 192 routed experts, top-8, scaling 4; plus 1 shared expert (384, output zero-init) | exact |
| Router | softmax gates, DeepSeek-V3 aux-loss-free bias (1e-3), router z-loss 1e-3 | — |
| Context | max_seq_len 4096 (RoPE base 1e6 kept) | — |

Result: 40.57M parameters (about 33.5M active per token). Measured on the real checkpoint, the largest logit difference from the MIRIAD model is 1.8e-5.

```
python -m qa_tester.medsparse_wrapper build --preset pubmed --src hf_release\medsparse-healthcare-miriad-sft --out models\medsparse_pubmed_init
python -m qa_tester.medsparse_wrapper spec --preset pubmed --out my_spec.json     # edit, then --spec my_spec.json
```

In Python: `MedSparseGQASlidingMoEWrapper.from_spec(src, "pubmed")`, `MedSparsePubMedWrapper(base)`, or `WrapperSpec.from_json(...)`.

## 2. MoE execution: always sparse

| Mode | Where | What runs |
|---|---|---|
| `sparse` | GPU, CPU, saved checkpoints | sort-based dispatch; each token only through its top-k experts |
| `capacity` | TPU | sparse dispatch into fixed-size per-expert buffers (GShard/Switch), static shapes so XLA doesn't recompile; `--capacity-factor 1.5`; overflow drops are logged as `drop_frac` |
| `dense` | tests only | reference implementation; not used for training |

With enough capacity, `capacity` gives identical outputs and gradients to `sparse` (test `test_capacity_dispatch_is_sparse_and_exact_without_drops`).

## 3. Router training (`MIRIAD_5_8M_Full_Parameter_SFT/router_training.py`, both trainers)

Upcycled experts start with copied gate rows, so the routers must learn to tell them apart:

1. **Router stage** (`--router-only-steps 500`, capped at 1/4 of the run). Only `layers.*.moe.gate` learns, at 5x LR. All other weights get LR 0: they stay ordinary trainable tensors, so the DDP/XLA graphs don't change. The balancing bias and z-loss stay active.
2. **Full stage.** All parameters train, with a fresh warm-up and cosine schedule. The router LR multiplier after the router stage is `--router-lr-mult-after`, default 1.
3. **Log, per layer:** `load_cv` (0 means perfectly balanced), `router_entropy`, `drop_frac` (TPU) and `bias_spread`.

## 4. Tokenise (parallel, resumable): `pubmed/prepare_pubmed.py`

On the laptop, from the offline copy (about 14 GB of output):
```
python pubmed\prepare_pubmed.py --src E:\PUbMed\medrag-pubmed\chunk ^
    --tokenizer hf_release\medsparse-healthcare-miriad-sft\tokenizer.json --out E:\PUbMed\tokens --workers 6
```
- **Output format:** uint16 shards per split and tier.
- **Tiers:** `cancer_vaccine`, `cancer_immunology`, `oncology`, `vaccinology`, `general`. They use the curriculum regexes, applied to the title plus the first 1,500 characters.
- **Validation:** 0.5% of PMIDs are held out.
- **Speed:** about 350k tokens/s per worker, measured. A single file takes about 6–15 s.
- **Resume:** rerunning skips finished files. Rerunning with a different split or tokenizer is refused.

On cloud machines, `--hf-repo MedRAG/pubmed` downloads each file, tokenises it and deletes the JSONL.

## 5. Train data-parallel on 8 TPU chips or 1–8 GPUs: `pubmed/train_pubmed.py`

| Target | Command |
|---|---|
| TPU v6e-8 / v5e-8 | `.\tpu\launch_tpu.ps1 -Job pubmed -Zone <zone> -MaxHours 2.5` (uploads only code plus the 150 MB checkpoint; the VM downloads PubMed and MIRIAD) |
| 8 GPUs (Linux) | `bash pubmed/run_gpu.sh 2.5 8` |
| 1 local GPU | `python pubmed\train_pubmed.py --wrap-from hf_release\medsparse-healthcare-miriad-sft --tokens-dir E:\PUbMed\tokens --out models\pubmed_local --device cuda --per-device-batch 4 --seq-len 1024 --max-hours 2` |

How each target runs:
- **TPU:** one process per chip.
- **GPU:** `--num-devices N` starts N processes itself, using DDP over NCCL (gloo on Windows). It also runs under `torchrun`. T4s use fp16 with loss scaling; A100/L4/H100 use bf16.

Defaults:
- **Batches:** windows of 1,024 tokens, 16 per device; 8 devices give 131k tokens/step.
- **Schedule:** LR 2e-4, 500 warm-up steps, cosine decay.
- **Tier sampling:** cancer_vaccine x4, cancer_immunology x3, oncology x2, vaccinology x2, general x1. Override with `--tier-mult`.
- **MIRIAD Q&A replay:** every 5th step.
- **Best checkpoint:** lowest oncology CE, as long as Q&A CE stays within 5% of the step-0 baseline.
- **Time budget:** the step count is fitted to `--max-hours`.
- **Resume:** `--resume <out>/last`.

## 6. Verified (CPU in this workspace)

- **Tests:** 30 passed in `tests/` and 23 model tests.
  - Tokenisation, tiers, the split guard and resume.
  - Reads that cross file boundaries.
  - Router-stage learning rates.
  - Gate rows that start as copies and diverge after training.
  - 1-replica and 2-replica (gloo) training, and resume.
- **Real checkpoint and real PubMed tokens, CPU:** 30 steps took PubMed CE from 6.39 to 5.96 and oncology CE from 6.57 to 6.14. Q&A CE stayed within tolerance.
- **TPU code path (torch_xla 2.9 on CPU):** ran with capacity dispatch; drop rates were 0–12% at small batches.

Throughput on real TPUs and GPUs hasn't been measured yet. The trainer measures it in the first minutes and prints `tokens_per_sec` and `train_tokens_covered`.
