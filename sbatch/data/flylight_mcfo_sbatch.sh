#!/bin/bash
#SBATCH --job-name=flylight-mcfo
#SBATCH --account=torch_pr_61_general
#SBATCH --partition=cs
#SBATCH --cpus-per-task=8
#SBATCH --mem=64g
#SBATCH --time=24:00:00
#SBATCH --output=sbatch/data/logs/%x-%j.out
#SBATCH --error=sbatch/data/logs/%x-%j.err
# No --gres=gpu (CPU + network only)

# Run one stage of the flylight-mcfo pipeline (submodule flylight-mcfo/) from a YAML config, inside
# env/mcfo.ext3 (built by sbatch/env/mcfo_env_create_sbatch.sh). Receipts go to the config's receipts_dir
# (data_download_methods/receipts/{choosing,downloaded,converted}/). Guide: md_guides/dataset/data_download_pipeline.md.
#
# Submit from repo root:
#   CONFIG=data_download_methods/configs/himanshu_20x.yaml STAGE=select   sbatch sbatch/data/flylight_mcfo_sbatch.sh
#   CONFIG=... STAGE=download sbatch sbatch/data/flylight_mcfo_sbatch.sh
#   CONFIG=... STAGE=convert  sbatch --cpus-per-task=16 --mem=96g sbatch/data/flylight_mcfo_sbatch.sh
#   CONFIG=... STAGE=all      sbatch ...
# A version config (source: <set name>, e.g. data_download_methods/configs/mcfo40x_z8_5k.yaml) builds from its
# source's newest choosing receipt, so it needs no RECEIPT; for it STAGE=all = download + convert (no select):
#   CONFIG=data_download_methods/configs/mcfo40x_z8_5k.yaml STAGE=all sbatch --cpus-per-task=16 --mem=128g ...
# Env: CONFIG (required) STAGE (select|download|convert|all|show, default all)
#      SET ("key=value key=value", passed as --set each) RECEIPT (choosing receipt for download/convert;
#      overrides the newest one of the config's source / name)
# Memory: convert needs about 5 GB per worker for a 20x stack (convert.workers in the config).

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the repo root}"
cd "${REPO_ROOT}"
mkdir -p sbatch/data/logs
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY="${REPO_ROOT}/env/mcfo.ext3"
CONFIG="${CONFIG:?set CONFIG=<path to the run config>}"
STAGE="${STAGE:-all}"
SET="${SET:-}"
RECEIPT="${RECEIPT:-}"

[[ -f "${OVERLAY}" ]] || { echo "Error: no ${OVERLAY} (sbatch sbatch/env/mcfo_env_create_sbatch.sh)" >&2; exit 1; }
[[ -f "${CONFIG}" ]] || { echo "Error: no config ${CONFIG}" >&2; exit 1; }

ARGS=("${STAGE}" "${CONFIG}")
for kv in ${SET}; do ARGS+=(--set "${kv}"); done
[[ -n "${RECEIPT}" ]] && ARGS+=(--receipt "${RECEIPT}")

echo "=== $(date) job ${SLURM_JOB_ID:-unset} host $(hostname) cpus ${SLURM_CPUS_PER_TASK:-?}"
echo "flylight-mcfo ${ARGS[*]}"
singularity exec --overlay "${OVERLAY}:ro" "${SIF}" /bin/bash -c "
  set -eo pipefail
  source /ext3/env.sh; conda activate mcfo; export PYTHONNOUSERSITE=1
  flylight-mcfo $(printf '%q ' "${ARGS[@]}")
"
echo "=== done $(date)"
