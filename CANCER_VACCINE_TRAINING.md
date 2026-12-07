# Training MedSparse on cancer-vaccine research (full-parameter, no LoRA)

This guide turns the MIRIAD-trained MedSparse model into a cancer-vaccine research specialist. It uses the GQA + sliding-window + MoE wrapper (`WRAPPERS.md`), a MIRIAD curriculum focused on cancer vaccines, full-parameter SFT and an evaluation on held-out papers.

## What the model learns

`build_cancer_vaccine_miriad.py` sorts every MIRIAD Q&A into a tier. The table shows per-tier counts, extrapolated to all 64 shards from shard 0.

| Tier | Example content | Approx. rows | Training passes |
|---|---|---|---|
| cancer_vaccine | oncolytic viruses, neoantigen and peptide vaccines, dendritic-cell vaccines, sipuleucel-T, telomerase (GV1001), vaccine adjuvants in tumour models | ~11.6k | 3 |
| cancer_immunology | checkpoint inhibitors, CAR-T, TILs, tumour microenvironment, immune evasion | ~27k | 2 |
| vaccinology | vaccine immunology outside cancer: adjuvants, immunogenicity, T-cell priming | ~58k | 1 |
| oncology | other cancer research (35% sample) | ~300k | 1 |
| replay | general medicine (3% sample), prevents forgetting | ~150k | 1 |

That's about 590k training examples. The curriculum ends on the cancer-vaccine core. MIRIAD's paper-level validation split (seed 42, 2%) is preserved, so held-out papers are never trained on.

## Steps (from `Healthcare_MoE_QA_Tester`)

```
:: 1. Wrap the MIRIAD model (GQA + sliding window + MoE, exact copy of its knowledge)
python -m qa_tester.medsparse_wrapper build --src hf_release\medsparse-healthcare-miriad-sft --out models\medsparse_miriad_gqa_swa_moe

:: 2. Build the cancer-vaccine curriculum from your local MIRIAD copy (single pass over 64 shards)
python MIRIAD_5_8M_Full_Parameter_SFT\build_cancer_vaccine_miriad.py --data-dir datasets\miriad-5.8M --out datasets\miriad-cancer-vaccine

:: 3. Baseline evaluation (before training)
python MIRIAD_5_8M_Full_Parameter_SFT\cancer_vaccine_eval.py --project . --data-dir datasets\miriad-cancer-vaccine ^
    --model v1=hf_release\medsparse-healthcare-miriad-sft --model wrapped=models\medsparse_miriad_gqa_swa_moe ^
    --medmcqa --out reports\cancer_vaccine_baseline

:: 4. Full-parameter SFT on the curriculum (~148k optimizer steps at batch 1 x grad-accum 4)
python MIRIAD_5_8M_Full_Parameter_SFT\full_sft_miriad.py train --project . ^
    --model-dir models\medsparse_miriad_gqa_swa_moe --data-dir datasets\miriad-cancer-vaccine ^
    --out models\miriad_cancer_vaccine_sft --device cuda --seq-len 512 --lr 3e-5 ^
    --warmup-steps 500 --eval-every 2000 --save-every 5000

:: 5. Evaluate the trained model against the baseline
python MIRIAD_5_8M_Full_Parameter_SFT\cancer_vaccine_eval.py --project . --data-dir datasets\miriad-cancer-vaccine ^
    --model v1=hf_release\medsparse-healthcare-miriad-sft --model vaccine_sft=models\miriad_cancer_vaccine_sft\best ^
    --medmcqa --out reports\cancer_vaccine_after
```

* `--seq-len 512` matches the sliding window. At 192, many research answers were truncated.
* The trainer detects `subset_manifest.json` and verifies the curated subset in place of the full 5.8M dataset.
* `full_sft_miriad.py` updates the MoE load-balancing bias after every optimizer step.

## Reading the evaluation

* `ppl_cancer_vaccine` and `ppl_cancer_immunology` should fall after training. These are the target.
* `ppl_replay` (general medicine) should stay roughly flat. A large rise means forgetting, so raise `--replay-fraction`.
* `report.md` lists each held-out cancer-vaccine question with the model's answer, the reference answer and the source paper URL, for expert review.
* For MedMCQA (cancer, immunology and vaccine questions; zero-shot), chance is 25%.

## What this model can and cannot do

It learns to explain and connect published cancer-vaccine research. It is suited to literature review: surfacing mechanisms, trial designs and open questions, with every claim checked against the cited paper.

It cannot discover or validate a cure. A 38.8M-parameter model reproduces patterns in its training text and can confidently invert findings. In testing, it said DAC treatment *reduces* dendritic cells when the paper reports an *increase*. Treat its output as leads for experts, never as medical evidence. Any candidate therapy still requires laboratory and clinical validation.
