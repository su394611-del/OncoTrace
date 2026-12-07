# Training Pipeline

Every stage is full-parameter training of the same native PyTorch model. Each one reads a standard model folder and
writes another (see [Low-Level Design §8](Low-Level-Design.md#8-files-and-formats)).

```mermaid
flowchart LR
    A["Stage 1<br/>MIRIAD SFT"] --> B["Stage 2<br/>Upcycle"] --> C["Stage 3<br/>PubMed<br/>pre-training"] --> D["Stage 4<br/>Curriculum SFT"]
    C --> E["Stage 5<br/>DPO v2"]
    D -.-> F["DPO v1<br/>(superseded)"]
```

## Data

### MIRIAD and the paper-level split

| | |
|---|---|
| Source | [miriad/miriad-5.8M](https://huggingface.co/datasets/miriad/miriad-5.8M): 5,821,948 Q&A rows grounded in biomedical papers, 64 Parquet shards (about 7.6 GB) |
| Fields used | `question`, `answer`, `paper_id`, `qa_id` (no passages in the prompt) |
| Split | Paper-level hash split (seed 42, 2%): every Q&A from a held-out paper is held out |
| Download | `full_sft_miriad.py download --data-dir datasets/miriad-5.8M`; `verify` checks 64 shards and the row count from Parquet metadata |
| Terms | ODC-By attribution; the answers are partly machine-generated; research and educational use only |

### Cancer-vaccine curriculum (`build_cancer_vaccine_miriad.py`)

Each row is sorted into the first tier whose regexes match its question and paper title. Oncology is also matched by
MIRIAD's `specialty` field.

| Tier | Content | Kept | Passes in SFT |
|---|---|---|---|
| `cancer_vaccine` | oncolytic viruses, neoantigen / peptide / dendritic-cell vaccines, adjuvants in tumour models | all | 3 |
| `cancer_immunology` | checkpoint inhibitors, CAR-T, TILs, tumour microenvironment | all | 2 |
| `vaccinology` | vaccine immunology outside cancer | all | 1 |
| `oncology` | other cancer research | 35% | 1 |
| `replay` | general medicine, to prevent forgetting | 3% | 1 |

The result is 617,303 rows in 8 shards plus `subset_manifest.json`. The passes are stored as repeated rows, so DPO
de-duplicates by `qa_id`: 557,789 unique rows.

### PubMed (`pubmed/prepare_pubmed.py`)

| | |
|---|---|
| Source | [MedRAG/pubmed](https://huggingface.co/datasets/MedRAG/pubmed): 1,166 JSONL files, 70 GB, about 23.9M abstracts |
| Document | `title + "\n" + content + <eos>`, encoded with the model's own byte-level BPE (30,001 tokens, fits uint16) |
| Tiers | Same regexes as the curriculum, on the title plus the first 1,500 characters. Training tokens: general 5.74B, oncology 1.04B, vaccinology 104M, cancer immunology 45M, cancer vaccine 26M (6.96B total) |
| Held out | 0.5% of PMIDs |
| Throughput | About 350k tokens/s per worker. Resumable, and refuses to resume with a different tokenizer or split. |
| Cloud mode | `--hf-repo MedRAG/pubmed` downloads, tokenises and deletes one file at a time |

## Stage 1: MIRIAD SFT (v1)

The base model, released as `medsparse-healthcare-miriad-sft`. It has 4 layers, hidden size 384, 4 experts of width
768 with top-2 routing, global attention and 38,779,008 parameters, and was trained with `full_sft_miriad.py` on MIRIAD.

## Stage 2: Upcycle to the v2 architecture

```bash
python -m qa_tester.medsparse_wrapper build --preset pubmed --src <v1 folder> --out models/medsparse_pubmed_init
```

The `pubmed` preset applies all three transforms (details in [Low-Level Design §6](Low-Level-Design.md#6-function-preserving-upcycling-qa_testermedsparse_wrapperpy)):
- **GQA:** keeps the trained 6 query / 2 KV heads.
- **Hybrid sliding-window attention:** window 512, with sinks.
- **MoE:** 16 × 192 routed experts at top-8 with scaling 4, plus a shared expert of width 384.

The result has 40,566,936 parameters (33,489,048 active per token), and its largest logit difference from v1 is 1.8e-5.
`train_pubmed.py --wrap-from` runs this step automatically.

## Stage 3: PubMed continued pre-training

```bash
TOKENS_DIR=/data/pubmed_tokens bash pubmed/run_gpu.sh 14      # 14 = --max-hours
```

| Setting | Value |
|---|---|
| Batch | 16 × 1,024 tokens per GPU (16,384 tokens/step on one GPU) |
| Optimiser | AdamW, LR 2e-4, 500 warm-up steps, cosine decay; bf16 |
| Router stage | First 500 steps: only the gates learn, at 5× LR |
| Tier sampling | cancer_vaccine ×4, cancer_immunology ×3, oncology ×2, vaccinology ×2, general ×1, then normalised by tier size (effective shares 1.2%, 1.6%, 25.1%, 2.5%, 69.5%) |
| Q&A replay | Every 5th step is a MIRIAD curriculum batch (32 × 256), to keep question-answering |
| Selection | `best/` = lowest oncology CE, as long as Q&A CE stays within 5% of step 0 |
| Budget | Measures seconds per step after warm-up, then fits the total step count into `--max-hours` |

**AWS run (1× L40S):**
- **Speed:** 0.171 s/step, 95,900 tokens/s.
- **Length:** 142,513 steps, 2.10B tokens (34% of one epoch), 7.1 hours.
- **Held-out PubMed CE:** 6.57 → 2.80 (oncology tier 6.45 → 2.66).
- **MIRIAD Q&A CE:** 2.47 → 2.23. It improved, so the replay did its job.

## Stage 4: Curriculum SFT

```bash
python MIRIAD_5_8M_Full_Parameter_SFT/full_sft_miriad.py train --project . \
  --model-dir <stage-3 best> --data-dir datasets/miriad-cancer-vaccine --out models/pubmed_miriad_sft \
  --device cuda --seq-len 512 --batch-size 32 --grad-accum 1 --lr 1e-4 --warmup-steps 500 \
  --eval-every 2000 --save-every 500
```

**AWS run:** 18,896 steps over 604,643 examples (1 epoch), with the LR held constant at 1e-4. The held-out completion
CE was **2.311 at step 1** and settled at about 2.33, so `best/` stayed at step 1.

**What this means:**
- **`best/` isn't the trained SFT model.** The final model is `step_000018896`.
- **The validation sample is too small.** Picking `best` from only 64 examples isn't reliable.
- **For the next SFT run:** use a decaying LR and a larger validation set (for example `--eval-samples 1000`).

The same stage can run on 8 TPU chips with `tpu_train_cancer_vaccine.py` (fixed `[32, 256]` batches per chip, dense
MoE for static shapes, time-budgeted schedule, early stopping). See [Infrastructure and Operations](Infrastructure-and-Operations.md).

## Stage 5: DPO

```bash
START=models/pubmed_gpu_20261206_1315/best
python dpo/dpo_medsparse.py build-pairs --model-dir $START --data-dir datasets/miriad-cancer-vaccine --out datasets/dpo_pairs_v2
python dpo/dpo_medsparse.py train --model-dir $START --pairs datasets/dpo_pairs_v2 --out models/oncotrace_dpo_v2
```

| | DPO v1 (superseded) | DPO v2 (released) |
|---|---|---|
| Start model | SFT `best` (step 1) | PubMed pre-trained |
| β / LR / NLL weight α / epochs | 0.1 / 2e-6 / 0.1 / 2 | 0.3 / 1e-6 / 1.0 / 1 |
| `<eos>` in rejected answers | scored (penalised) | never scored |
| Unfinished rejected answers | kept, with `<eos>` appended | dropped |
| Checkpoint selection | lowest validation DPO loss | best answer F1 that still ends answers and doesn't repeat more |
| Pairs / steps | 59,129 / 3,696 | 58,872 / 1,840 (best at step 1,000) |
| Validation preference accuracy | 96.6% | 92.9% |
| Outcome | Answers stopped ending (62%), F1 0.272, MIRIAD ppl 12.30 | Same accuracy as the start (F1 0.353), 14% less repetition, ppl 9.28 |

**Why DPO v2 adds so little:**
- **The pairs teach something the model already knows.** They say "prefer the published answer over your own guess",
  and the model already learned the published answers through replay and SFT.
- **Bigger gains need pairs with new information,** such as expert or LLM-judge labels on factual correctness, or
  rejected answers made by flipping a fact in the reference.

**`dpo_medsparse_fixed.py`** is an alternative approach with every change behind a flag:
- **Frozen router:** no bias updates, and no gradient into the gates.
- **DPOP anchor:** penalises any drop in the chosen answer's log-prob.
- **Perplexity guard:** a checkpoint only counts if validation NLL rises by at most 0.02 nats/token.
- **Truncated answers:** rejected answers that were cut off are dropped.
