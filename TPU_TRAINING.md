# Cancer-vaccine SFT on Cloud TPU v6e-8 / v5e-8 (8 chips, 2–3 hours)

This trains the wrapped MedSparse model (GQA + sliding window + MoE, 38.8M parameters, full-parameter, no LoRA) on the MIRIAD cancer-vaccine curriculum. It runs on one TPU VM with 8 chips: a v6e-8 (runtime `v2-alpha-tpuv6e`) or a v5litepod-8 (runtime `v2-alpha-tpuv5-lite`). Each chip runs one data-parallel replica.

## Data

| | Rows | On disk | Tokens |
|---|---|---|---|
| MIRIAD 5.8M (downloaded on the VM) | 5,821,948 | ~7.6 GB | — |
| Cancer-vaccine curriculum (built on the VM) | ~590k | ~166 MB | ~81M per pass |

Examples average 138 tokens (95th percentile 195), so the trainer uses `--seq-len 256`.

## Run (from `Healthcare_MoE_QA_Tester` on the laptop)

```powershell
# once: wrap the MIRIAD model
python -m qa_tester.medsparse_wrapper build --src hf_release\medsparse-healthcare-miriad-sft --out models\medsparse_miriad_gqa_swa_moe

# your Google Cloud project (or pass -Project <project-id> to each script)
$env:GOOGLE_CLOUD_PROJECT = "<project-id>"

# launch (use the zone where your v6e-8 / v5e quota is)
.\tpu\launch_tpu.ps1 -Zone <zone> -MaxHours 2.5                              # v6e-8
.\tpu\launch_tpu.ps1 -Zone <zone> -Accelerator v5litepod-8 -MaxHours 3       # v5e-8

# watch
gcloud compute tpus tpu-vm ssh medsparse-cv --zone=<zone> --project=<project-id> --command='tail -f ~/medsparse/run.out'

# when the log shows "[tpu] DONE": download results and delete the TPU
.\tpu\fetch_results.ps1 -Zone <zone> -Delete
```

The VM script, `tpu/tpu_vm_run.sh`, works through five steps in order:
1. Installs PyTorch/XLA 2.9.
2. Downloads MIRIAD (fast inside Google Cloud).
3. Builds the curriculum.
4. Trains.
5. Evaluates the baseline against the trained model on the VM's CPUs, then packs everything into `~/medsparse_results.tgz`.

Pass `-Bucket <gcs-bucket>` to also copy the results to Cloud Storage.

`-MaxHours` covers training only. Setup (installing packages, downloading and building the data) adds about 15–25 minutes of TPU time before training starts.

## What the trainer does (`MIRIAD_5_8M_Full_Parameter_SFT/tpu_train_cancer_vaccine.py`)

* **Static shapes for XLA:**
  * fixed `[32, 256]` batches per chip, 256 sequences per step in total
  * MoE in `moe_dispatch="dense"` mode, so outputs and gradients are identical to sparse dispatch (verified by tests)
  * GQA K/V heads repeated explicitly on XLA

  A PyTorch/XLA test run compiled 6 graphs for 35 executions, so there's no per-step recompilation.
* **Time budget:** after warm-up, every chip measures its step time and they agree on the slowest. The trainer then fixes the total step count so that training, evaluations and the final export fit into `--max-hours`. The learning rate does a 200-step warm-up to 6e-5, then cosine decay over that count. It stops early if the held-out cancer-vaccine and immunology loss doesn't improve for 4 evaluations, and at most after 3 curriculum epochs.
* **Curriculum order is preserved:** chip r takes rows r, r+8, r+16, … in file order, so every epoch ends on the cancer-vaccine core. Held-out papers are skipped.
* **Evaluation:** every 1,000 steps it measures held-out loss for cancer vaccines, cancer immunology and general medicine (to catch forgetting), summed across chips. The best checkpoint goes to `<run>/best`, saved in the normal sparse format. `qa_tester`, `cancer_vaccine_eval.py` and `full_sft_miriad.py` load it directly.
* **Preemption:** `<run>/last` holds the model and optimizer state. Resume with `TRAIN_ARGS="--resume <run>/last"`. The resumed run re-measures its speed and fits the remaining time.

## How long it will really take

The curriculum is about 81M tokens per pass, and this is a 38.8M-parameter model. A v6e-8 will likely get through the default 3 epochs well inside 2–3 hours. The log line `measured_sec_per_step … epochs_covered` shows the real figure after about 80 steps. When the run stops early, the TPU sits idle until you fetch and delete it, so use `fetch_results.ps1 -Delete` promptly.

To use the full budget on more data rather than more repeats, rebuild with a broader mix. For example, `CURRICULUM_ARGS="--oncology-fraction 1.0 --replay-fraction 0.25"` gives about 2.25M rows. If the log then shows `epochs_covered` below 1, the run won't reach the cancer-vaccine passes at the end of the curriculum, so use a smaller mix.
