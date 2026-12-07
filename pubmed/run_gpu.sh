#!/usr/bin/env bash
# PubMed continued pre-training on one Linux GPU machine with 1-8 GPUs (AWS p4d/g6/g4dn, Modal, ...).
# One process per GPU (DDP over NCCL), started by train_pubmed.py itself.
#   bash pubmed/run_gpu.sh [MAX_HOURS] [NUM_GPUS]        (NUM_GPUS default: all visible)
# Env: PREP_ARGS, TRAIN_ARGS, QA_REPLAY (as in tpu/tpu_vm_run_pubmed.sh), TOKENS_DIR (reuse tokens)
set -euo pipefail
MAX_HOURS="${1:-2.5}"
NUM_GPUS="${2:-0}"
cd "$(dirname "$0")/.."
RUN="models/pubmed_gpu_$(date +%Y%m%d_%H%M)"
SRC=models/medsparse-healthcare-miriad-sft
TOKENS_DIR="${TOKENS_DIR:-datasets/pubmed_tokens}"
nvidia-smi --query-gpu=name,memory.total --format=csv
pip install -q safetensors tokenizers pyarrow numpy huggingface_hub hf_transfer
export HF_HUB_ENABLE_HF_TRANSFER=1

python pubmed/prepare_pubmed.py --hf-repo MedRAG/pubmed --tokenizer "$SRC/tokenizer.json" \
    --out "$TOKENS_DIR" --workers "$(( $(nproc) < 48 ? $(nproc) : 48 ))" ${PREP_ARGS:-} 2>&1 | tail -n 40

QA=()
if [ "${QA_REPLAY:-1}" = "1" ]; then
  [ -f datasets/miriad-5.8M/data/train-00063-of-00064.parquet ] || \
    python MIRIAD_5_8M_Full_Parameter_SFT/full_sft_miriad.py download --data-dir datasets/miriad-5.8M
  [ -f datasets/miriad-cancer-vaccine/subset_manifest.json ] || \
    python MIRIAD_5_8M_Full_Parameter_SFT/build_cancer_vaccine_miriad.py \
        --data-dir datasets/miriad-5.8M --out datasets/miriad-cancer-vaccine
  QA=(--qa-data-dir datasets/miriad-cancer-vaccine)
fi

# T4 (no bf16) automatically uses fp16 + loss scaling; A100/L4/H100 use bf16.
python pubmed/train_pubmed.py --wrap-from "$SRC" --tokens-dir "$TOKENS_DIR" "${QA[@]}" --out "$RUN" \
    --device cuda --num-devices "$NUM_GPUS" --max-hours "$MAX_HOURS" ${TRAIN_ARGS:-} 2>&1 | tee "$RUN.log"
echo "[gpu] DONE -> $RUN"
