#!/bin/bash
# Shared settings for sbatch/nnssl/*_sbatch.sh (MAE pre-training with nnssl -> nnU-Net fine-tuning).
# Source AFTER `cd "${REPO_ROOT}"`:
#   REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the repo root}"; cd "${REPO_ROOT}"
#   source sbatch/nnssl/nnssl_common.sh
# Everything here is overridable from the environment (sbatch --export=ALL,VAR=...).
# Guide: md_guides/nnssl/nnssl_fisbe.md

SIF="${SIF:-/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif}"
NNSSL_OVERLAY="${NNSSL_OVERLAY:-${REPO_ROOT}/env/nnssl.ext3}"   # py3.12, torch 2.8.0, nnssl + nnU-Net master (both editable)
EVAL_OVERLAY="${EVAL_OVERLAY:-${REPO_ROOT}/env/evaluate.ext3}"  # conda env evalinstseg (decode + FISBe scoring)
NNSSL_ENV_PREFIX=/ext3/miniforge3/envs/nnssl

# ---- nnssl (pre-training) ----
SSL_DATASET_ID="${SSL_DATASET_ID:-601}"
SSL_DATASET_NAME="${SSL_DATASET_NAME:-Dataset601_FISBeCompletelyMAE}"
SSL_PLANS="${SSL_PLANS:-nnsslPlans}"
SSL_CONFIG="${SSL_CONFIG:-noresample}"   # NOT the nnssl default `onemmiso`: that would shrink 0.44 um data 2.27x per axis
SSL_FOLD="${SSL_FOLD:-all}"
export nnssl_raw="${nnssl_raw:-${REPO_ROOT}/datasets/derived/nnssl_raw}"
export nnssl_preprocessed="${nnssl_preprocessed:-${REPO_ROOT}/datasets/derived/nnssl_preprocessed}"
export nnssl_results="${nnssl_results:-${REPO_ROOT}/metrics/nnssl/nnssl_results}"
SSL_RESULTS_PERSIST="${nnssl_results}"

# ---- nnU-Net (fine-tuning) on Dataset501 with its own preprocessed copy and results root ----
DATASET_ID="${DATASET_ID:-501}"
DATASET_NAME="${DATASET_NAME:-Dataset501_FISBeCompletely}"
BASE_PLANS="${BASE_PLANS:-nnUNetResEncUNetLPlans}"
PT_NAME="${PT_NAME:-FISBeMAE}"
FT_PLANS="ptPlans_dynamic__${PT_NAME}"
CONFIG=3d_fullres
FOLD="${FOLD:-0}"
export nnUNet_raw="${nnUNet_raw:-${REPO_ROOT}/datasets/derived/nnUNet_raw}"
# Separate copy of datasets/derived/nnUNet_preprocessed/Dataset501 (made by nnssl_prep_sbatch.sh): nnU-Net 2.9 adds a
# sampling-location store to the preprocessed folder, and the original is re-staged by the 2.8.1 baseline chain.
export nnUNet_preprocessed="${nnUNet_preprocessed:-${REPO_ROOT}/datasets/derived/nnUNet_preprocessed_ssl}"
export nnUNet_results="${nnUNet_results:-${REPO_ROOT}/metrics/nnssl/nnUNet_results}"
export nnUNet_extTrainer="${nnUNet_extTrainer:-${REPO_ROOT}/nnssl_work_folder/nnunet_trainers}"
PP_PERSIST="${nnUNet_preprocessed}"

# ---- threads / caches ----
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# torch.compile: 8 compile workers (was 1: MAE run 2 lost 23 min of its 5 h compiling on 4 ranks) and a
# persistent per-env cache on /scratch so later jobs reuse compiled kernels (was per-job $SLURM_TMPDIR).
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-8}"
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
NN_TMP="${SLURM_TMPDIR:-/tmp/nnssl_${USER}_${SLURM_JOB_ID:-$$}}"
mkdir -p "${NN_TMP}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/scratch/wmz2007/.cache/triton_nnssl}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/scratch/wmz2007/.cache/torchinductor_nnssl}"
export MPLCONFIGDIR="${NN_TMP}/mpl"
mkdir -p "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}"
export TORCH_HOME="/scratch/wmz2007/.cache/torch"   # lpips/torchvision downloads, off /home

# nnssl only finds trainers inside its own package. FISBeMAETrainer is committed in the nnssl clone
# (fork NovaBro/nnssl-novabro, branch fisbe-mae), which the overlay installs editable.
SSL_TRAINER="${REPO_ROOT}/nnssl-novabro/src/nnssl/training/nnsslTrainer/masked_image_modeling/FISBeMAETrainer.py"
[[ -f "${SSL_TRAINER}" ]] || echo "WARNING: ${SSL_TRAINER} missing: run git submodule update --init nnssl-novabro" >&2

# nnssl_exec "<shell command>": run inside the nnssl overlay (GPU passthrough if present).
NV_FLAG=()
command -v nvidia-smi >/dev/null 2>&1 && NV_FLAG=(--nv)
nnssl_exec() {
  singularity exec "${NV_FLAG[@]}" --overlay "${NNSSL_OVERLAY}:ro" --bind "${NN_TMP}" "${SIF}" /bin/bash -c \
    "source /ext3/env.sh; conda activate ${NNSSL_ENV_PREFIX}; set -eo pipefail; $1"
}

# eval_exec "<shell command>": run inside the evaluate overlay (evalinstseg, zarr 2, skimage, scipy).
eval_exec() {
  singularity exec --overlay "${EVAL_OVERLAY}:ro" --bind "${NN_TMP}" "${SIF}" /bin/bash -c \
    "source /ext3/env.sh; conda activate evalinstseg; set -eo pipefail; $1"
}

# start_gpu_logger <tag>: background nvidia-smi CSV (public GPU partitions cancel low-util jobs; keep it).
GPU_LOGGER_PID=
start_gpu_logger() {
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  mkdir -p gpu_log/nnssl
  local q="timestamp,name,temperature.gpu,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw"
  nvidia-smi --query-gpu="${q}" --format=csv -l 3 > "gpu_log/nnssl/gpu_usage_log_${1}_${SLURM_JOB_ID:-local}.csv" &
  GPU_LOGGER_PID=$!
  trap 'kill ${GPU_LOGGER_PID} 2>/dev/null || true' EXIT
}

# stage_ssl_preprocessed: copy the nnssl preprocessed dataset to node-local SSD. Image paths in
# pretrain_data__<config>.json are relative to the dataset folder, so re-pointing nnssl_preprocessed is enough.
stage_ssl_preprocessed() {
  local src="${nnssl_preprocessed}/${SSL_DATASET_NAME}"
  [[ -f "${src}/${SSL_PLANS}.json" ]] || { echo "Error: ${src} not preprocessed (run nnssl_prep_sbatch.sh)" >&2; exit 1; }
  if [[ -n "${SLURM_TMPDIR:-}" ]]; then
    mkdir -p "${SLURM_TMPDIR}/nnssl_preprocessed"
    local t0=$SECONDS
    rsync -a "${src}" "${SLURM_TMPDIR}/nnssl_preprocessed/"
    export nnssl_preprocessed="${SLURM_TMPDIR}/nnssl_preprocessed"
    echo "staged ${src} -> ${nnssl_preprocessed} in $((SECONDS - t0)) s ($(du -sh "${nnssl_preprocessed}" | cut -f1))"
  fi
}

# stage_nnunet_preprocessed: same for the nnU-Net (fine-tuning) copy of Dataset501.
stage_nnunet_preprocessed() {
  local src="${PP_PERSIST}/${DATASET_NAME}"
  [[ -d "${src}" ]] || { echo "Error: ${src} missing (run nnssl_prep_sbatch.sh)" >&2; exit 1; }
  if [[ -n "${SLURM_TMPDIR:-}" ]]; then
    mkdir -p "${SLURM_TMPDIR}/nnUNet_preprocessed"
    local t0=$SECONDS
    rsync -a "${src}" "${SLURM_TMPDIR}/nnUNet_preprocessed/"
    export nnUNet_preprocessed="${SLURM_TMPDIR}/nnUNet_preprocessed"
    echo "staged ${src} -> ${nnUNet_preprocessed} in $((SECONDS - t0)) s ($(du -sh "${nnUNet_preprocessed}" | cut -f1))"
  fi
}

# ft_ckpt_exists <dir>/checkpoint_<name>: nnU-Net 2.9 writes .safetensors, older versions .pth.
ft_ckpt_exists() { [[ -f "${1}.safetensors" || -f "${1}.pth" ]]; }

# ssl_run_dir <trainer>: nnssl output folder of an MAE trainer.
ssl_run_dir() { echo "${SSL_RESULTS_PERSIST}/${SSL_DATASET_NAME}/${1}__${SSL_PLANS}__${SSL_CONFIG}/fold_${SSL_FOLD}"; }
# ft_run_dir <trainer> <pretrained|scratch>: nnU-Net output folder of a fine-tuning run.
ft_run_dir() {
  local plans="${FT_PLANS}"; [[ "${2}" == scratch ]] && plans="${FT_PLANS}__from_scratch"
  echo "${nnUNet_results}/${DATASET_NAME}/${1}__${plans}__${CONFIG}/fold_${FOLD}"
}

echo "[nnssl_common] job=${SLURM_JOB_ID:-local} host=$(hostname) ssl=${SSL_DATASET_NAME}/${SSL_CONFIG} ft=${DATASET_NAME}/${FT_PLANS} fold=${FOLD}"
