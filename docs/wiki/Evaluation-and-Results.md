# Evaluation and Results

## Benchmarks

```mermaid
flowchart LR
    CK["Checkpoint folder"] --> B["dpo/bench_medsparse.py"]
    subgraph HO["Held-out MIRIAD (papers never trained on)"]
        PPL["Reference-answer perplexity<br/>about 1,000 questions, per tier"]
        GEN["Greedy answers to 200 questions<br/>token F1, ROUGE-L, EOS rate,<br/>repeated 4-grams, length"]
    end
    subgraph EX["Exams (zero-shot, option log-likelihood)"]
        MCQ["MedMCQA validation<br/>4,160 Qs + oncology subset (208)"]
        PQA["PubMedQA labeled<br/>1,000 yes / no / maybe"]
        MMLU["MMLU medical<br/>6 subjects, 1,089 Qs"]
    end
    B --> PPL & GEN & MCQ & PQA & MMLU
    PPL & GEN & MCQ & PQA & MMLU --> R[("report.md, results.json,<br/>miriad_answers.jsonl")]
```

**How the exam questions are scored:** each option is scored by its mean token log-likelihood as the assistant's
answer, and the highest-scoring option counts as the model's choice. This matches `cancer_vaccine_eval.py`: the
batched implementation gives identical accuracy on test models.

**Text that can't be encoded:** questions or options the tokenizer can't encode are skipped. The counts are in
`results.json`.

```bash
python dpo/bench_medsparse.py --pairs datasets/dpo_pairs_v2 --out reports/bench_medsparse
```

It needs a GPU and access to the Hugging Face Hub, and takes about 25 minutes for 6 checkpoints on one L40S.

## Results (7 December 2026, NVIDIA L40S, greedy)

| Checkpoint | MIRIAD ppl ↓ | F1 ↑ | ROUGE-L ↑ | Ends answer ↑ | Repeat ↓ | MedMCQA | MedMCQA onc | PubMedQA | MMLU-med |
|---|---|---|---|---|---|---|---|---|---|
| v1 MIRIAD SFT (38.8M) | 11.53 | 0.350 | 0.274 | **100%** | **0.132** | 27.6 | 23.6 | **39.5** | 26.6 |
| PubMed pre-trained | **9.10** | 0.354 | **0.279** | 93% | 0.226 | 28.0 | **29.8** | 33.7 | 26.8 |
| SFT `best` (step 1) | **9.10** | 0.351 | 0.272 | 93% | 0.231 | 27.9 | 29.8 | 33.8 | 27.0 |
| SFT final (step 18,896) | 10.26 | **0.361** | 0.274 | 96% | 0.134 | 26.7 | 24.5 | 33.9 | **27.7** |
| DPO v1 | 12.30 | 0.272 | 0.204 | 62% | 0.290 | 27.8 | 26.0 | 34.2 | 27.6 |
| **DPO v2 (released)** | 9.28 | 0.353 | 0.275 | 91.5% | 0.194 | **28.1** | 27.4 | 33.8 | 26.7 |
| *Reference point* | | | | | | *25 (chance)* | *25* | *55.2 (always "yes")* | *25* |

Raw data: [`runs/aws-2026-12-07/reports/bench_medsparse/`](../../runs/aws-2026-12-07/reports/bench_medsparse/).

## How to read the results

```mermaid
quadrantChart
    title Held-out MIRIAD: answer accuracy vs repetition
    x-axis "More repetition" --> "Less repetition"
    y-axis "Lower F1" --> "Higher F1"
    quadrant-1 "Accurate and clean"
    quadrant-2 "Accurate but repetitive"
    quadrant-3 "Weak and repetitive"
    quadrant-4 "Clean but weak"
    "v1": [0.936, 0.802]
    "PubMed": [0.411, 0.842]
    "SFT final": [0.922, 0.907]
    "DPO v1": [0.057, 0.021]
    "DPO v2": [0.588, 0.828]
```

*Axes are rescaled: F1 runs from 0.27 (bottom) to 0.37 (top) and repetition from 0.30 (left) to 0.12 (right).*

**Held-out MIRIAD** is where the checkpoints differ:
- **PubMed pre-training made the published answers much more likely.** Perplexity fell from 11.53 to 9.10, and the
  stage kept answer quality while doing it.
- **Answer F1 between 0.350 and 0.361 is a tie.** With 200 questions, a difference of about 0.01 is within noise.
- **DPO v2 kept the PubMed model's accuracy and reduced repetition by 14%.** That's its only clear effect.
- **DPO v1 failed** on every held-out measure, mainly because answers stopped ending (62%).

**The exams don't separate the checkpoints:**
- **MedMCQA and MMLU-medical are at chance** (about 27–28% against 25%).
- **PubMedQA is below the trivial always-"yes" baseline,** so the model isn't using the abstract to decide.
- **This is expected at 40M parameters.** Licensing-exam knowledge and reasoning need models orders of magnitude
  larger, so don't cite these scores as medical QA ability.

**What the model is good for:** fluent summaries in the style of the literature, useful as leads for an expert to
check. Known factual failures include:
- **Inverted findings:** stating that a treatment *reduces* dendritic cells when the paper reports an *increase*.
- **Confused terms:** describing neoantigen vaccines as targeting "tumor-associated antigens". Neoantigens are
  tumour-*specific* mutation products.

## Earlier checks

| Check | Result |
|---|---|
| Upcycling (20 held-out Q&As, seq 192) | v1 12.938 → wrapped 12.939 answer perplexity; max logit difference 1.8e-5 |
| GQA variants | Keeping 2 KV heads or expanding to 6 is exact. Shrinking to 1 KV head by mean-pooling raises perplexity to about 400 without retraining. |
| 50-question CPU evaluation (`reports/dpo_eval_50q/`) | Same ranking as the full benchmark; DPO v1 ended only 22% of answers within 120 tokens |
| Unit tests | `pytest tests MIRIAD_5_8M_Full_Parameter_SFT/tests`: 71 passed, 1 skipped |
