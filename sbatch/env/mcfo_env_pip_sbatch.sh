#!/bin/bash
#SBATCH --job-name=mcfo-env-pip
#SBATCH --account=torch_pr_61_general
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=8g
#SBATCH --time=00:30:00
#SBATCH --output=sbatch/env/logs/%x-%j.out
#SBATCH --error=sbatch/env/logs/%x-%j.err
# No --gres=gpu

# pip install into env/mcfo.ext3 (conda env mcfo), ignoring the host ~/.local user site
# (under --fakeroot it shows up as /root/.local and pip would skip packages found there).
# One writer: nothing else may mount env/mcfo.ext3 while this runs.
#
# Submit from repo root:
#   PKGS="boto3" sbatch sbatch/env/mcfo_env_pip_sbatch.sh
#   PKGS="--force-reinstall --no-deps boto3 botocore s3transfer jmespath" sbatch ...

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the repo root}"
cd "${REPO_ROOT}"
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY="${REPO_ROOT}/env/mcfo.ext3"
PKGS="${PKGS:?set PKGS=<pip install arguments>}"
[[ -f "${OVERLAY}" ]] || { echo "Error: no ${OVERLAY}" >&2; exit 1; }

singularity exec --fakeroot --overlay "${OVERLAY}:rw" "${SIF}" /bin/bash -c "
  set -eo pipefail
  source /ext3/env.sh; conda activate mcfo; export PYTHONNOUSERSITE=1
  pip install --no-cache-dir ${PKGS}
"
singularity exec --overlay "${OVERLAY}:ro" "${SIF}" /bin/bash -c "
  set -eo pipefail
  source /ext3/env.sh; conda activate mcfo; export PYTHONNOUSERSITE=1
  python -c 'import boto3, botocore, flylight_mcfo; print(\"boto3\", boto3.__version__, boto3.__file__)'
"
