#!/bin/bash
# Shared settings for sbatch/nnunet/*_sbatch.sh. Source AFTER `cd "${REPO_ROOT}"`:
#   REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the repo root}"; cd "${REPO_ROOT}"
#   source sbatch/nnunet/nnunet_common.sh
# Everything here is overridable from the environment (sbatch --export=ALL,VAR=...).
#
# NNUNET_FLAVOR picks the nnU-Net code base:
#   2.8.1  (default) ./nnUNet v2.8.1 in env/nnunet.ext3, datasets/derived/nnUNet_preprocessed, metrics/nnunet/nnUNet_results
#   master           ./nnUNet_ssl (master ced6fd7, 2.9 dev) in env/nnssl.ext3, datasets/derived/nnUNet_preprocessed_ssl (same
#                    plans/splits + master's fg_sampling store), metrics/nnunet/nnUNet_results_master.
#                    Master writes checkpoint_*.safetensors; use ckpt_file to find a checkpoint.
NNUNET_FLAVOR="${NNUNET_FLAVOR:-2.8.1}"

SIF="${SIF:-/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif}"
EVAL_OVERLAY="${EVAL_OVERLAY:-${REPO_ROOT}/env/evaluate.ext3}"       # conda env evalinstseg (decode + FISBe scoring)
case "${NNUNET_FLAVOR}" in
  2.8.1)
    NNUNET_OVERLAY="${NNUNET_OVERLAY:-${REPO_ROOT}/env/nnunet.ext3}"   # conda env nnunet (py3.11, torch 2.8.0, nnunetv2 2.8.1)
    NNUNET_ENV_PREFIX="${NNUNET_ENV_PREFIX:-/ext3/miniforge3/envs/nnunet}"
    _NN_PP_DEFAULT="${REPO_ROOT}/datasets/derived/nnUNet_preprocessed"
    _NN_RESULTS_DEFAULT="${REPO_ROOT}/metrics/nnunet/nnUNet_results"
    _NN_CACHE_TAG=nnunet ;;
  master)
    NNUNET_OVERLAY="${NNUNET_OVERLAY:-${REPO_ROOT}/env/nnssl.ext3}"    # conda env nnssl (py3.12, torch 2.8.0, nnunetv2 master)
    NNUNET_ENV_PREFIX="${NNUNET_ENV_PREFIX:-/ext3/miniforge3/envs/nnssl}"
    _NN_PP_DEFAULT="${REPO_ROOT}/datasets/derived/nnUNet_preprocessed_ssl"
    _NN_RESULTS_DEFAULT="${REPO_ROOT}/metrics/nnunet/nnUNet_results_master"
    _NN_CACHE_TAG=nnunet_master ;;
  *) echo "Error: NNUNET_FLAVOR must be 2.8.1 or master (got '${NNUNET_FLAVOR}')" >&2; exit 1 ;;
esac

# ---- dataset / model identity ----
DATASET_ID="${DATASET_ID:-501}"
DATASET_NAME="${DATASET_NAME:-Dataset501_FISBeCompletely}"
PLANNER="${PLANNER:-nnUNetPlannerResEncL}"
PLANS="${PLANS:-nnUNetResEncUNetLPlans}"
CONFIG="${CONFIG:-3d_fullres}"
TRAINER="${TRAINER:-nnUNetTrainer_ckpt10}"    # stock nnUNetTrainer + checkpoint_latest every 10 epochs
FOLD="${FOLD:-0}"                             # fold 0 = FISBe completely train(18)/val(5), splits_final.json

# ---- nnU-Net paths (all gitignored) ----
export nnUNet_raw="${nnUNet_raw:-${REPO_ROOT}/datasets/derived/nnUNet_raw}"
export nnUNet_preprocessed="${nnUNet_preprocessed:-${_NN_PP_DEFAULT}}"
export nnUNet_results="${nnUNet_results:-${_NN_RESULTS_DEFAULT}}"
export nnUNet_extTrainer="${nnUNet_extTrainer:-${REPO_ROOT}/nnunet_work_folder/trainers}"
RUN_DIR="${nnUNet_results}/${DATASET_NAME}/${TRAINER}__${PLANS}__${CONFIG}/fold_${FOLD}"

# ckpt_file <final|best|latest>: path of ${RUN_DIR}/checkpoint_<name>.safetensors (master) or .pth (2.8.1 and
# older), whichever exists; prints nothing and returns 1 if neither does.
ckpt_file() {
  local f
  for f in "${RUN_DIR}/checkpoint_${1}.safetensors" "${RUN_DIR}/checkpoint_${1}.pth"; do
    [[ -f "${f}" ]] && { echo "${f}"; return 0; }
  done
  return 1
}

# ---- threads / caches ----
# nnU-Net's CLI does NOT set these (only run_training.py's __main__ does); one thread per DA worker.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# torch.compile: 8 compile workers (was 1: MAE run 2 lost 23 min of its 5 h compiling on 4 ranks) and a
# persistent per-env cache on /scratch so later jobs reuse compiled kernels (was per-job $SLURM_TMPDIR).
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-8}"
export PYTHONUNBUFFERED=1
NN_TMP="${SLURM_TMPDIR:-/tmp/nnunet_${USER}_${SLURM_JOB_ID:-$$}}"
mkdir -p "${NN_TMP}"
# Keep triton/inductor/matplotlib caches off /home (30k-file quota).
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/scratch/wmz2007/.cache/triton_${_NN_CACHE_TAG}}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/scratch/wmz2007/.cache/torchinductor_${_NN_CACHE_TAG}}"
export MPLCONFIGDIR="${NN_TMP}/mpl"
mkdir -p "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}"

# nnunet_exec "<shell command>": run inside the nnunet overlay (GPU passthrough if present).
NV_FLAG=()
command -v nvidia-smi >/dev/null 2>&1 && NV_FLAG=(--nv)
nnunet_exec() {
  singularity exec "${NV_FLAG[@]}" --overlay "${NNUNET_OVERLAY}:ro" --bind "${NN_TMP}" "${SIF}" /bin/bash -c \
    "source /ext3/env.sh; conda activate ${NNUNET_ENV_PREFIX}; set -eo pipefail; $1"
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
  mkdir -p gpu_log/nnunet
  local q="timestamp,name,temperature.gpu,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw"
  nvidia-smi --query-gpu="${q}" --format=csv -l 3 > "gpu_log/nnunet/gpu_usage_log_${1}_${SLURM_JOB_ID:-local}.csv" &
  GPU_LOGGER_PID=$!
  trap 'kill ${GPU_LOGGER_PID} 2>/dev/null || true' EXIT
}

# stage_preprocessed: copy this dataset's preprocessed folder to node-local SSD and point nnU-Net at it.
stage_preprocessed() {
  local src="${nnUNet_preprocessed}/${DATASET_NAME}"
  [[ -d "${src}" ]] || { echo "Error: ${src} missing (run nnunet_prep_sbatch.sh)" >&2; exit 1; }
  if [[ -n "${SLURM_TMPDIR:-}" ]]; then
    mkdir -p "${SLURM_TMPDIR}/nnUNet_preprocessed"
    local t0=$SECONDS
    rsync -a "${src}" "${SLURM_TMPDIR}/nnUNet_preprocessed/"
    export nnUNet_preprocessed="${SLURM_TMPDIR}/nnUNet_preprocessed"
    echo "staged ${src} -> ${nnUNet_preprocessed} in $((SECONDS - t0)) s ($(du -sh "${nnUNet_preprocessed}" | cut -f1))"
  fi
}

echo "[nnunet_common] job=${SLURM_JOB_ID:-local} host=$(hostname) flavor=${NNUNET_FLAVOR} dataset=${DATASET_NAME} plans=${PLANS} trainer=${TRAINER} fold=${FOLD} results=${nnUNet_results}"
