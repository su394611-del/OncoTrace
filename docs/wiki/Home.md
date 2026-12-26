# MedSparse OncoTrace Wiki

MedSparse OncoTrace is a research prototype for reviewing published evidence on **cancer vaccines and oncology**. It trains,
aligns and evaluates **MedSparse**, a small sparse Mixture-of-Experts language model built from scratch in native
PyTorch (custom Mixtral-inspired architecture, not official Mistral/Mixtral weights).

> **Research only. Not medical advice.** MedSparse writes fluent text that can be wrong, including statements that
> invert a paper's findings. Never use it for diagnosis, treatment or any clinical decision.

## Pages

| Page | What it covers |
|---|---|
| [Architecture Flow](Architecture-Flow.md) | End-to-end flow from raw data to released model, with the checkpoint lineage |
| [High-Level Design](High-Level-Design.md) | System context, components, deployment across PC / AWS / Google Cloud / Hugging Face / GitHub, key design decisions |
| [Low-Level Design](Low-Level-Design.md) | Model internals: class structure, attention with sinks and sliding windows, MoE routing and dispatch, KV cache, function-preserving upcycling, DPO loop, checkpoint format |
| [Training Pipeline](Training-Pipeline.md) | Every training stage with data, hyperparameters, commands and what each run actually produced |
| [Evaluation and Results](Evaluation-and-Results.md) | Benchmarks, metrics, results for all checkpoints and how to read them |
| [Infrastructure and Operations](Infrastructure-and-Operations.md) | AWS L40S and Cloud TPU runbooks, monitoring, costs and teardown |

## The model in one table

| | Released model: `medsparse-oncotrace-dpo-v2` |
|---|---|
| Parameters | 40,566,936 total, 33,489,048 active per token |
| Layers | 4 decoder blocks, hidden size 384, vocabulary 30,001 (BPE) |
| Attention | Grouped-query (6 query / 2 KV heads); layers alternate sliding-window (512) and global; learned attention sinks |
| Feed-forward | Sparse MoE: 16 routed SwiGLU experts (width 192, top-8, scaling 4) + 1 shared expert (width 384) |
| Router | Softmax gates, auxiliary-loss-free balancing bias (DeepSeek-V3 style), z-loss |
| Context | 4,096 tokens, RoPE base 1,000,000 |
| Training | MIRIAD SFT → architecture upcycling → PubMed continued pre-training → DPO |
| Weights | [huggingface.co/sudhanshu42844/medsparse-oncotrace-dpo-v2](https://huggingface.co/sudhanshu42844/medsparse-oncotrace-dpo-v2) |

## Source documents

This wiki is built from the repository's design and training documents and its code:
[README](../../README.md), [ARCHITECTURE_V2](../../ARCHITECTURE_V2.md), [WRAPPERS](../../WRAPPERS.md),
[PUBMED_TRAINING](../../PUBMED_TRAINING.md), [CANCER_VACCINE_TRAINING](../../CANCER_VACCINE_TRAINING.md),
[TPU_TRAINING](../../TPU_TRAINING.md), [DPO_TRAINING](../../DPO_TRAINING.md),
[MIRIAD README](../../MIRIAD_5_8M_Full_Parameter_SFT/README.md) and the run records in
[`runs/aws-2026-12-07/`](../../runs/aws-2026-12-07/).
