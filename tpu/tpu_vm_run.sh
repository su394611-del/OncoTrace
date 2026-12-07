#!/usr/bin/env bash
# Runs ON the TPU VM (v6e-8 or v5litepod-8: 8 chips, one host). Started by launch_tpu.ps1.
#   bash tpu/tpu_vm_run.sh [MAX_HOURS] [GCS_BUCKET]
# Optional env: CURRICULUM_ARGS (extra args for build_cancer_vaccine_miriad.py),
#               TRAIN_ARGS (extra args for tpu_train_cancer_vaccine.py)
set -euo pipefail
MAX_HOURS="${1:-2.5}"
BUCKET="${2:-}"
cd "$(dirname "$0")/.."
RUN="models/cv_tpu_$(date +%Y%m%d_%H%M)"
echo "[tpu] $(date -u) run=$RUN max_hours=$MAX_HOURS"

# 1. Python environment (PyTorch/XLA 2.9 for TPU)
python3 -m venv ~/medsparse-venv
source ~/medsparse-venv/bin/activate
pip install -q --upgrade pip
pip install -q torch==2.9.0 'torch_xla[tpu]==2.9.0' safetensors tokenizers pyarrow datasets huggingface_hub
PJRT_DEVICE=TPU python -c "import torch_xla, torch_xla.runtime as xr; print('[tpu] torch_xla', torch_xla.__version__, 'chips', xr.global_runtime_device_count())"

# 2. MIRIAD 5.8M (~7.6 GB, downloaded inside Google Cloud) -> cancer-vaccine curriculum
if [ ! -f datasets/miriad-5.8M/data/train-00063-of-00064.parquet ]; then
  python MIRIAD_5_8M_Full_Parameter_SFT/full_sft_miriad.py download --data-dir datasets/miriad-5.8M
fi
if [ ! -f datasets/miriad-cancer-vaccine/subset_manifest.json ]; then
  python MIRIAD_5_8M_Full_Parameter_SFT/build_cancer_vaccine_miriad.py \
      --data-dir datasets/miriad-5.8M --out datasets/miriad-cancer-vaccine ${CURRICULUM_ARGS:-}
fi

# 3. Full-parameter SFT on 8 chips, fitted to the time budget
PJRT_DEVICE=TPU python MIRIAD_5_8M_Full_Parameter_SFT/tpu_train_cancer_vaccine.py --project . \
    --model-dir models/medsparse_miriad_gqa_swa_moe --data-dir datasets/miriad-cancer-vaccine \
    --out "$RUN" --max-hours "$MAX_HOURS" ${TRAIN_ARGS:-} 2>&1 | tee "$RUN.log"

# 4. Held-out evaluation on the VM's CPUs (baseline vs trained), MedMCQA included
python MIRIAD_5_8M_Full_Parameter_SFT/cancer_vaccine_eval.py --project . \
    --data-dir datasets/miriad-cancer-vaccine --device cpu --per-tier 200 --generate 20 --medmcqa \
    --model wrapped_baseline=models/medsparse_miriad_gqa_swa_moe --model tpu_best="$RUN/best" \
    --out "$RUN/eval" 2>&1 | tee -a "$RUN.log" || echo "[tpu] evaluation failed; training results kept"

# 5. Package results (best model, last checkpoint without optimizer, logs, eval report)
tar -czf ~/medsparse_results.tgz --exclude='*/last/optimizer.pt' "$RUN" "$RUN.log"
if [ -n "$BUCKET" ]; then
  gcloud storage cp ~/medsparse_results.tgz "gs://$BUCKET/medsparse/$(basename "$RUN").tgz"
fi
echo "[tpu] DONE $(date -u) -> ~/medsparse_results.tgz"
