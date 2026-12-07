# MIRIAD 5.8M — native Healthcare MoE FULL SFT on CUDA

This is **full-parameter supervised fine-tuning**, not LoRA or PEFT. The project integrates with the existing `Healthcare_MoE_QA_Tester/qa_tester` native PyTorch `MixtralLM`, loads its existing `medical_sft` weights and original tokenizer, trains **every parameter**, and saves independent model checkpoints that can be read by `python -m qa_tester ask`.

## Dataset and rights

- Dataset: https://huggingface.co/datasets/miriad/miriad-5.8M
- Official rows: **5,821,948** in **64** Parquet shards (approx **7.58 GB compressed**, ≈31.6 GB reported in-memory dataset size). The downloader verifies shard count and total rows from Parquet metadata.
- Fields: `qa_id`, `paper_id`, `question`, `answer`, `paper_url`, `paper_title`, `passage_text`, etc. For **SFT**, the trainer reads `question`, `answer`, `paper_id`, `qa_id` only; no passage is used in the model prompt.
- The dataset derives from biomedical literature and includes machine-generated answers. The card describes ODC-By attribution requirements, additional OpenAI usage restrictions, and **research/educational use, not clinical decision making**. Keep provenance and the downloaded README.
- Paper-level held-out validation means **a subset of records is NOT trained on**. With `--val-percent 2`, roughly 98% are training records and 2% are validation records. To count your actual train/validation numbers use the counters, not the source dataset size alone. No deduplication/factual review is implemented; don't claim 5.8M unique expert-validated answers.

## Windows folder structure

Extract the ZIP so the following directory is directly inside your **existing** project:

```text
Healthcare_MoE_QA_Tester/
  .venv/
  qa_tester/
  models/medical_sft/
  MIRIAD_5_8M_Full_Parameter_SFT/
    Run-MIRIAD-Full-SFT.ps1
    full_sft_miriad.py
    requirements_miriad.txt
    README.md
```

Use your **already working** `.venv` Python with CUDA, not an imaginary `..\.venv` location relative to a nested folder.

## PowerShell: prepare paths

```powershell
$Project = 'C:\HF_Projects\1\2\6\Healthcare_MoE_Medical_QA_Tester_Python_Project\Healthcare_MoE_QA_Tester'
$Python  = "$Project\.venv\Scripts\python.exe"
$Addon   = "$Project\MIRIAD_5_8M_Full_Parameter_SFT"
$Script  = "$Addon\full_sft_miriad.py"
$Data    = "$Project\datasets\miriad-5.8M"
$Model   = "$Project\models\medical_sft"
$Out     = "$Project\models\miriad_full_sft_run1"
Set-Location $Project
& $Python -m pip install -r "$Addon\requirements_miriad.txt"
& $Python -c "import torch; print('CUDA:',torch.cuda.is_available())"
```

`CUDA: True` is required for `--device cuda`. Leave your existing CUDA-enabled PyTorch installed.

## Step 1. Download **ALL** 5.8M records locally

```powershell
& $Python $Script download --data-dir $Data
```

This downloads all raw source Parquet data to `datasets\miriad-5.8M\data\train-*.parquet`, supports Hugging Face's existing local download/cache mechanism and can be rerun if interrupted. Internet and enough disk are required. Allow substantially more free disk than 7.58 GB for caches/checkpoints; avoid duplicate copies if disk is tight.

## Step 2. Verify **5,821,948** records, 64 files

```powershell
& $Python $Script verify --data-dir $Data
```

Training refuses to call an incomplete dataset "full". The count comes directly from Parquet metadata without loading all 5.8M rows into RAM.

## Step 3. Test FULL SFT for 100 CUDA optimizer steps

```powershell
& $Python $Script train `
  --project $Project --model-dir $Model --data-dir $Data --out $Out `
  --device cuda --epochs 1 --max-steps 100 `
  --seq-len 192 --grad-accum 4 --lr 0.00002 `
  --eval-every 50 --save-every 100 --log-every 20
```

This updates **every original model weight** on approximately 400 examples and saves a checkpoint such as `models\miriad_full_sft_run1\step_000000100\`. It is only a GPU compatibility/smoke test, **not full-dataset training**.

## Step 4. Resume the SAME training run and process the entire dataset

```powershell
$Latest = Get-ChildItem $Out -Directory -Filter 'step_*' |
  Where-Object { Test-Path (Join-Path $_.FullName 'optimizer.pt') } |
  Sort-Object Name -Descending | Select-Object -First 1 -ExpandProperty FullName

& $Python $Script train `
  --project $Project --model-dir $Model --data-dir $Data --out $Out `
  --device cuda --epochs 1 --max-steps 0 `
  --seq-len 192 --grad-accum 4 --lr 0.00002 `
  --eval-every 500 --save-every 2000 --log-every 100 `
  --resume $Latest
```

`--max-steps 0` means **no optimizer-step limit**. The trainer iterates until the **entire 5.8M-row source** has been examined for the epoch; the training portion (≈98%, minus invalid/tokenization-error rows) receives full-parameter SFT. The training sampler saves the Parquet source cursor, pending shuffle buffer and sampler RNG at each resumable checkpoint. Resume restores that state alongside the model, optimizer and Python/PyTorch RNG state. Keep the original local shards and sampling settings unchanged. The `unique_train_examples_seen` counter counts distinct source rows that contributed to training across all epochs. Duplicate content in different source rows is counted separately, while validation, invalid and tokenizer-error rows are excluded.

Checkpoints created before sampler state was saved cannot resume exactly. To train from those weights, pass the checkpoint as `--model-dir`, choose a fresh `--out`, and omit `--resume`. Historical training coverage remains unverified.

Step checkpoints are pruned to the last two by default, while `best/` keeps the lowest observed validation CE among the sampled held-out set.

**If you have not run the 100-step smoke test**, you may start a fresh full run from scratch by omitting `--resume` and keeping `--max-steps 0`; use an empty `--out` directory.

### How many steps for one epoch?

With roughly 98% training rows and gradient accumulation 4, expect about **1.43 million optimizer steps** for one epoch (exact count depends on paper-level split, invalid data and tokenizer errors). This is a very large workload for one consumer GPU. Data downloading and reading are feasible; completing the full training pass is a separate, potentially much more costly compute requirement. The scripts do not accelerate the hardware or promise model accuracy.

## Step 5. Test resulting checkpoint

```powershell
& $Python -m qa_tester ask `
  --model-dir "$Out\best" `
  --question 'What is the role of insulin in blood glucose regulation?' `
  --device cuda --temperature 0 --max-new-tokens 96
```

**Best validation loss is not a guarantee of clinically correct answers.** Evaluate held-out generated answers across many topics; keep your original checkpoint unchanged.

## Optional simplified PowerShell entry point

Instead of manually maintaining paths, from the existing `Healthcare_MoE_QA_Tester` directory run:

```powershell
& "$Addon\Run-MIRIAD-Full-SFT.ps1" -Mode doctor
& "$Addon\Run-MIRIAD-Full-SFT.ps1" -Mode download
& "$Addon\Run-MIRIAD-Full-SFT.ps1" -Mode verify
& "$Addon\Run-MIRIAD-Full-SFT.ps1" -Mode smoke
& "$Addon\Run-MIRIAD-Full-SFT.ps1" -Mode resume
& "$Addon\Run-MIRIAD-Full-SFT.ps1" -Mode ask -Question 'What does insulin do?'
```

If execution-policy restrictions block a `.ps1` file, use the direct `& $Python $Script ...` commands above. Avoid disabling PowerShell security system-wide.

## Engineering notes and limitations

- A **single local CUDA GPU** is used. This is full SFT of 38.8M params, not multi-GPU DDP/FSDP and not PEFT.
- One Q&A record is processed per microbatch. `--grad-accum 4` combines four examples per optimizer step; the optimizer updates **all** parameters.
- SFT objective masks the system/question prefix, trains on response tokens and EOS, uses the original tokenizer and native architecture. Long answers beyond `--seq-len` are truncated and counted in logs. For more complete answers use a larger sequence length if memory permits.
- Validation is paper-disjoint, but the fixed 64-example sample is only a monitoring signal; it is not a comprehensive clinical benchmark. Increase `--eval-samples` when practical.
- `--amp` enables experimental FP16 mixed precision; **default FP32** prioritizes numerical stability. If CUDA OOM, reduce `--seq-len` to 128 **in a new run**, not mid-resume.
- Saving large full-optimizer checkpoints uses additional disk and CPU memory. Two latest resumable snapshots plus `best` are retained by default.
- Original Hugging Face dataset remains unchanged; your initial `models/medical_sft` is never overwritten.
- PyTorch tensors and optimizer state are saved locally. Only load optimizer state from checkpoints you created and trust.
- **No clinical diagnosis/treatment**. This dataset contains model-generated answers, potential artifacts and licensing requirements; medical quality requires human review.

## Verification performed here

Python syntax compilation and local unit tests for label masking, long-answer handling, validation grouping, optimizer-state copying and invalid rows. **Hugging Face network download, all 64 Parquet files, and CUDA training are not executable in this environment**; run `verify` and 100-step `smoke` on your own machine before full training.
