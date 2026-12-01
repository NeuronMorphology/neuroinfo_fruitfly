#!/bin/bash
#SBATCH --job-name=pytest
#SBATCH --account=torch_pr_61_tandon_priority
#SBATCH --partition=cs
#SBATCH --cpus-per-task=4
#SBATCH --mem=16g
#SBATCH --time=00:30:00
#SBATCH --output=sbatch/tests/logs/%x-%j.out
#SBATCH --error=sbatch/tests/logs/%x-%j.err
# No --gres=gpu by default; pass it (and a GPU partition) on the command line for gpu tests.

# Run the repo test suite (tests/, see tests/README.md) in one env: the host `basic` conda env or a
# project overlay env/<ENV>.ext3 inside the CUDA image.
#
# Submit from repo root (sbatch/tests/logs/ must already exist, else SLURM drops the log):
#   sbatch sbatch/tests/pytest_sbatch.sh                                      # all of tests/, host basic env
#   ENV=webdev TESTS=tests/web_server sbatch sbatch/tests/pytest_sbatch.sh
#   ENV=nnssl  TESTS=tests/nnssl      sbatch sbatch/tests/pytest_sbatch.sh
#   ENV=ppp PYTEST_ARGS="-m gpu" sbatch --partition=l40s_public --gres=gpu:1 sbatch/tests/pytest_sbatch.sh
# Env: ENV     basic (default, no container) | ppp | BiaPy_env | evaluate | nnunet | nnssl | mcfo | webdev
#      TESTS   paths/node ids passed to pytest (default: tests)
#      PYTEST_ARGS extra pytest args (e.g. "-m 'not data'", "-x -q")
# Exit 2 = pytest is not installed in that overlay (nothing is installed by this script).

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the repo root}"
cd "${REPO_ROOT}"
mkdir -p sbatch/tests/logs gpu_log/tests
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
BASIC_PY=/scratch/wmz2007/miniforge3/envs/basic/bin/python
ENV="${ENV:-basic}"
TESTS="${TESTS:-tests}"
PYTEST_ARGS="${PYTEST_ARGS:-}"
GPU_ALLOCATED=0
[[ -n "${CUDA_VISIBLE_DEVICES:-}" && "${CUDA_VISIBLE_DEVICES}" != "NoDevFiles" ]] && GPU_ALLOCATED=1

echo "pytest job on $(hostname -s): ENV=${ENV} TESTS=${TESTS} PYTEST_ARGS=${PYTEST_ARGS} GPU=${GPU_ALLOCATED}"

# Background nvidia-smi CSV for GPU-utilization audits (as in sbatch/ppp/ppp_job.sh); stopped on exit.
GPU_LOGGER_PID=
cleanup() {
  if [[ -n "${GPU_LOGGER_PID}" ]]; then
    kill "${GPU_LOGGER_PID}" 2>/dev/null || true
    wait "${GPU_LOGGER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT
if [[ "${GPU_ALLOCATED}" -eq 1 ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=timestamp,name,utilization.gpu,utilization.memory,memory.used,memory.total \
    --format=csv -l 1 > "gpu_log/tests/gpu_usage_log_${SLURM_JOB_ID:-local}.csv" &
  GPU_LOGGER_PID=$!
fi

INSTALL_HINT="pytest is missing in env/${ENV}.ext3. Install it from a compute node with the overlay mounted
:rw --fakeroot (no --writable-tmpfs; see CLAUDE.md), e.g. pip install 'pytest<9' for the py3.9 ppp env."

rc=0
if [[ "${ENV}" == "basic" ]]; then
  # bash -c so quoted PYTEST_ARGS (-m 'not data') parse the same way as in the container branch.
  PYTHONNOUSERSITE=1 bash -c "'${BASIC_PY}' -m pytest ${TESTS} ${PYTEST_ARGS}" || rc=$?
else
  OVERLAY="env/${ENV}.ext3"
  [[ -f "${OVERLAY}" ]] || { echo "no overlay ${OVERLAY}" >&2; exit 1; }
  case "${ENV}" in
    evaluate) CONDA_ENV=evalinstseg ;;
    webdev)   CONDA_ENV= ;;                              # base env of the overlay
    nnunet)   CONDA_ENV=/ext3/miniforge3/envs/nnunet ;;
    nnssl)    CONDA_ENV=/ext3/miniforge3/envs/nnssl ;;
    *)        CONDA_ENV="${ENV}" ;;                      # ppp, BiaPy_env, mcfo
  esac
  NV=
  [[ "${GPU_ALLOCATED}" -eq 1 ]] && NV=--nv
  singularity exec ${NV} --overlay "${OVERLAY}:ro" "${SIF}" /bin/bash -c "
    source /ext3/env.sh
    ${CONDA_ENV:+conda activate ${CONDA_ENV}}
    export PYTHONNOUSERSITE=1
    cd '${REPO_ROOT}'
    python -c 'import pytest' 2>/dev/null || { echo \"${INSTALL_HINT}\" >&2; exit 2; }
    python -m pytest ${TESTS} ${PYTEST_ARGS}
  " || rc=$?
fi
echo "pytest exit code: ${rc}"
exit "${rc}"
