#!/usr/bin/env bash
# Runs ON the TPU VM (v6e-8 or v5litepod-8: 8 chips, one host). Started by: launch_tpu.ps1 -Job pubmed
#   bash tpu/tpu_vm_run_pubmed.sh [MAX_HOURS] [GCS_BUCKET]
# Optional env: PREP_ARGS  (prepare_pubmed.py, e.g. "--limit-files 200" for a shorter trial)
#               TRAIN_ARGS (train_pubmed.py, e.g. "--seq-len 2048 --per-device-batch 8")
#               QA_REPLAY=0 to skip the MIRIAD Q&A replay/guard (saves the 7.6 GB download)
set -euo pipefail
MAX_HOURS="${1:-2.5}"
BUCKET="${2:-}"
cd "$(dirname "$0")/.."
RUN="models/pubmed_tpu_$(date +%Y%m%d_%H%M)"
SRC=models/medsparse-healthcare-miriad-sft
echo "[tpu] $(date -u) run=$RUN max_hours=$MAX_HOURS cpus=$(nproc) disk_free=$(df -h --output=avail . | tail -1)"

# 1. Python environment (PyTorch/XLA 2.9)
python3 -m venv ~/medsparse-venv
source ~/medsparse-venv/bin/activate
pip install -q --upgrade pip
pip install -q torch==2.9.0 'torch_xla[tpu]==2.9.0' safetensors tokenizers pyarrow numpy datasets huggingface_hub hf_transfer
export HF_HUB_ENABLE_HF_TRANSFER=1
PJRT_DEVICE=TPU python -c "import torch_xla, torch_xla.runtime as xr; print('[tpu] torch_xla', torch_xla.__version__, 'chips', xr.global_runtime_device_count())"

# 2. MedRAG/PubMed (70 GB JSONL) -> ~14 GB uint16 tokens. Downloaded inside Google Cloud one
#    file per worker, tokenised in parallel on all host CPUs, JSONL deleted right after.
python pubmed/prepare_pubmed.py --hf-repo MedRAG/pubmed --tokenizer "$SRC/tokenizer.json" \
    --out datasets/pubmed_tokens --workers "$(( $(nproc) < 48 ? $(nproc) : 48 ))" ${PREP_ARGS:-} 2>&1 | tail -n 40

# 3. MIRIAD Q&A replay + forgetting guard (cancer-vaccine curriculum)
QA=()
if [ "${QA_REPLAY:-1}" = "1" ]; then
  if [ ! -f datasets/miriad-5.8M/data/train-00063-of-00064.parquet ]; then
    python MIRIAD_5_8M_Full_Parameter_SFT/full_sft_miriad.py download --data-dir datasets/miriad-5.8M
  fi
  if [ ! -f datasets/miriad-cancer-vaccine/subset_manifest.json ]; then
    python MIRIAD_5_8M_Full_Parameter_SFT/build_cancer_vaccine_miriad.py \
        --data-dir datasets/miriad-5.8M --out datasets/miriad-cancer-vaccine
  fi
  QA=(--qa-data-dir datasets/miriad-cancer-vaccine)
fi

# 4. Wrap (GQA + sliding window + MoE, pubmed preset, exact) and train data-parallel on all 8 chips
PJRT_DEVICE=TPU python pubmed/train_pubmed.py --wrap-from "$SRC" --tokens-dir datasets/pubmed_tokens \
    "${QA[@]}" --out "$RUN" --device tpu --max-hours "$MAX_HOURS" ${TRAIN_ARGS:-} 2>&1 | tee "$RUN.log"

# 5. Package (best + last model without optimizer state, logs)
tar -czf ~/medsparse_results.tgz --exclude='*/last/optimizer.pt' "$RUN" "$RUN.log"
if [ -n "$BUCKET" ]; then
  gcloud storage cp ~/medsparse_results.tgz "gs://$BUCKET/medsparse/$(basename "$RUN").tgz"
fi
echo "[tpu] DONE $(date -u) -> ~/medsparse_results.tgz"
