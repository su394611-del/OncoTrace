# OncoTrace alignment: DPO on the MedSparse SFT model (full-parameter, no LoRA)

`dpo/dpo_medsparse.py` is the RLHF stage after PubMed continued pre-training and MIRIAD SFT.
It uses Direct Preference Optimization (DPO), so it needs no separate reward model and no PPO.

| Stage | Script | Output |
|---|---|---|
| 1. PubMed continued pre-training (GQA + sliding window + MoE) | `pubmed/run_gpu.sh` | `models/pubmed_gpu_<time>/best` |
| 2. SFT on the cancer-vaccine curriculum | `full_sft_miriad.py train` | `models/pubmed_miriad_sft/best` |
| **3. DPO** | `dpo/dpo_medsparse.py` | `models/oncotrace_dpo/best` |

## Preference pairs (`build-pairs`)

- **Prompts:** questions from `datasets/miriad-cancer-vaccine`, training papers only. By default it takes all
  cancer_vaccine and cancer_immunology questions, 30% of vaccinology, 10% of oncology and 3% of replay, capped at 60k.
- **Chosen:** the MIRIAD reference answer, grounded in the source paper.
- **Rejected:** the SFT model's own sampled answer (temperature 0.9, top-p 0.95, up to 192 tokens).
- **Filter:** a rejected answer with word-F1 above 0.5 against the reference is dropped, because it is already
  close to correct and would make a noisy pair.
- **Validation:** 1,000 pairs from held-out papers. It uses the same paper-level split as SFT (seed 42, 2%), so no
  validation paper is ever trained on.

This teaches the model to prefer the grounded answer over its own guesses. It is a self-play preference signal,
not human feedback. For true RLHF, replace `pairs_train.jsonl` with pairs labelled by oncology experts, using the
same JSON fields.

## Training (`train`)

- **Loss:** DPO with beta 0.1 against a frozen copy of the SFT model, plus 0.1 x NLL on the chosen answer (RPO, which
  stops the chosen likelihood from falling) and the model's MoE aux/z losses. The router bias updates after each step.
- **Schedule:** LR 2e-6 with warm-up and cosine decay, 2 epochs, 32 pairs per step, bf16.
- **Checkpoints:** `best` has the lowest validation DPO loss; `last` is saved every 500 steps.
- **Logs:** `acc` (share of pairs where the model prefers chosen), `margin`, chosen and rejected rewards, `chosen_nll`.

## Commands (AWS, from the project root)

```bash
python dpo/dpo_medsparse.py build-pairs --model-dir models/pubmed_miriad_sft/best \
    --data-dir datasets/miriad-cancer-vaccine --out datasets/dpo_pairs
python dpo/dpo_medsparse.py train --model-dir models/pubmed_miriad_sft/best \
    --pairs datasets/dpo_pairs --out models/oncotrace_dpo
python MIRIAD_5_8M_Full_Parameter_SFT/cancer_vaccine_eval.py --project . --data-dir datasets/miriad-cancer-vaccine \
    --model sft=models/pubmed_miriad_sft/best --model dpo=models/oncotrace_dpo/best --medmcqa --out reports/oncotrace_dpo
```

## Reading the results

- **Validation `acc`** should rise from 0 (step 0, where policy equals reference) toward 0.8 or more.
- **`chosen_nll`** should stay flat or fall. A large rise means DPO is pushing both answers down, so raise `--sft-alpha`.
- **In the evaluation report,** `ppl_cancer_vaccine` should not get worse than SFT, and the generated held-out answers
  should contradict their source papers less often. Check them against the cited papers, as with SFT.
- **If `acc` barely moves after about 500 steps,** use `--lr 5e-6`. If the answers get shorter or repetitive, lower the LR
  or use `--beta 0.2`.

## Verified (CPU, random 2-layer models)

Tested on a v1 model and on a GQA + sliding-window (window 16) + 16-expert MoE wrapped model:

- Batched generation equals single-sequence and no-cache greedy decoding token for token, including past the window.
- No paper appears in both the validation and training pairs.
- Validation DPO loss falls from 0.693; every weight, including the router biases, updates.
- The saved checkpoint loads in `MedicalQAEngine` and answers.
