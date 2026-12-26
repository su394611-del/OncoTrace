# MedSparse OncoTrace

MedSparse OncoTrace is a research prototype from [Sudhanshu Shukla's AI Lab](https://su394611-del.github.io) for reviewing
published evidence on **cancer vaccines and oncology**. It trains and evaluates **MedSparse**, a small custom sparse
Mixture-of-Experts language model built from scratch, through continued pre-training on PubMed, supervised fine-tuning
on MIRIAD medical Q&A, and preference optimization (DPO).

> **Research only. Not medical advice.** The models in this project write fluent text that can be wrong. They can state
> the opposite of what a paper found. Never use them for diagnosis, treatment or any clinical decision.

MedSparse is a custom Mixtral-inspired architecture trained from scratch. It is **not** official Mistral or Mixtral weights.

## Documentation

Architecture flow, high-level and low-level design (with diagrams), training pipeline, results and operations: the [project wiki](https://github.com/su394611-del/OncoTrace/wiki), also in [`docs/wiki/`](docs/wiki/Home.md).

## Pipeline

| Stage | Code | Docs |
|---|---|---|
| 1. MIRIAD full-parameter SFT (38.8M v1) | `MIRIAD_5_8M_Full_Parameter_SFT/full_sft_miriad.py` | [README](MIRIAD_5_8M_Full_Parameter_SFT/README.md) |
| 2. Architecture upgrade: GQA, hybrid sliding-window attention with sinks, fine-grained MoE (function-preserving) | `qa_tester/medsparse_wrapper.py` | [WRAPPERS.md](WRAPPERS.md), [ARCHITECTURE_V2.md](ARCHITECTURE_V2.md) |
| 3. Continued pre-training on MedRAG/PubMed (23.9M abstracts) | `pubmed/prepare_pubmed.py`, `pubmed/train_pubmed.py` | [PUBMED_TRAINING.md](PUBMED_TRAINING.md) |
| 4. Cancer-vaccine curriculum SFT | `MIRIAD_5_8M_Full_Parameter_SFT/build_cancer_vaccine_miriad.py` | [CANCER_VACCINE_TRAINING.md](CANCER_VACCINE_TRAINING.md) |
| 5. DPO alignment | `dpo/dpo_medsparse.py` (`dpo/dpo_medsparse_fixed.py`: variant with a frozen router and a DPOP anchor) | [DPO_TRAINING.md](DPO_TRAINING.md) |
| 6. Benchmarks | `dpo/bench_medsparse.py`, `MIRIAD_5_8M_Full_Parameter_SFT/cancer_vaccine_eval.py` | below |

**Infrastructure:**
- **AWS:** `Launch-MedSparse-G6e.ps1` starts one NVIDIA L40S instance with a data disk; `Launch-MedSparse-G6.ps1` is the NVIDIA L4 version.
- **GPU training:** `pubmed/run_gpu.sh` runs PubMed pre-training on 1–8 GPUs.
- **Google Cloud TPU:** `tpu/` launches and fetches TPU jobs.

## Layout

```
qa_tester/                        MedSparse model, config, inference engine, GQA/SWA/MoE wrapper
MIRIAD_5_8M_Full_Parameter_SFT/   MIRIAD download, full SFT, curriculum builder, evaluation, TPU trainer
pubmed/                           PubMed tokenisation and continued pre-training
dpo/                              DPO pair building and training, benchmark suite
medical_grounded_gpu/, knowledge/ grounded-answer engine and reference Q&A
tests/                            unit tests (71 passed, 1 skipped)
tpu/                              Cloud TPU launch and run scripts
runs/aws-2026-12-07/              logs, configs, trainer states and reports from the AWS L40S runs (no weights)
```

## Quick start

```bash
pip install torch numpy datasets pyarrow safetensors tokenizers huggingface_hub
python -m pytest -q tests MIRIAD_5_8M_Full_Parameter_SFT/tests
```

The training commands for each stage are in the linked docs. Model weights are not stored in this repository.

## Results (AWS run, 7 December 2026)

Zero-shot, greedy decoding. Held-out MIRIAD questions come from papers never used in training.

| Checkpoint | MIRIAD perplexity ↓ | Answer F1 ↑ | Ends answer itself ↑ | Repeated 4-grams ↓ | MedMCQA | PubMedQA | MMLU-med |
|---|---|---|---|---|---|---|---|
| v1 MIRIAD SFT | 11.53 | 0.350 | 100% | 0.132 | 27.6% | 39.5% | 26.6% |
| PubMed continued pre-training | **9.10** | 0.354 | 93% | 0.226 | 28.0% | 33.7% | 26.8% |
| + cancer-vaccine SFT (final) | 10.26 | **0.361** | 96% | 0.134 | 26.7% | 33.9% | 27.7% |
| DPO v1 | 12.30 | 0.272 | 62% | 0.290 | 27.8% | 34.2% | 27.6% |
| **DPO v2** | 9.28 | 0.353 | 91.5% | 0.194 | 28.1% | 33.8% | 26.7% |

**What the results show:**
- **DPO v1 made answers worse:** they stopped ending and the reference answers became less likely.
- **DPO v2 avoided those failures** and cut phrase repetition by about 14%, with no change in accuracy. It was trained with
  `<eos>` never penalised, a strong NLL anchor, and checkpoint selection by answer quality.
- **The exam scores are at chance** (MedMCQA and MMLU 25%; PubMedQA's always-"yes" baseline is 55.2%). A model with
  40M parameters cannot hold enough knowledge for medical licensing exams.

Full results: [`runs/aws-2026-12-07/reports/bench_medsparse/`](runs/aws-2026-12-07/reports/bench_medsparse/).

## Models

- **[sudhanshu42844/medsparse-oncotrace-dpo-v2](https://huggingface.co/sudhanshu42844/medsparse-oncotrace-dpo-v2):**
  DPO v2 (40.6M parameters), with the model card and loading code.

## Data

- **MIRIAD:** [miriad/miriad-5.8M](https://huggingface.co/datasets/miriad/miriad-5.8M), medical Q&A grounded in papers.
- **PubMed:** [MedRAG/pubmed](https://huggingface.co/datasets/MedRAG/pubmed), 23.9M abstracts.

Datasets are downloaded by the scripts and are not stored here. Each dataset keeps its own license.

## Technical report

Shukla, S. (2026). *MedSparse OncoTrace: A 40.6M-Parameter Sparse Mixture-of-Experts Language Model for Cancer-Vaccine Literature, Built from Scratch*. Zenodo. [zenodo.org/records/24949583](https://zenodo.org/records/24949583) · DOI [10.5281/zenodo.24949583](https://doi.org/10.5281/zenodo.24949583) · ORCID [0009-0008-1660-1544](https://orcid.org/0009-0008-1660-1544)

## License

Apache License 2.0. See [LICENSE](LICENSE).
