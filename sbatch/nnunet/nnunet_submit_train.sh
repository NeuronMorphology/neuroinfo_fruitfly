#!/bin/bash
# Submit the nnU-Net fold-0 training as a chain of N 12 h jobs (each resumes with --c; a job that finds
# training + validation exports already finished exits immediately). Run from the repo root:
#   bash sbatch/nnunet/nnunet_submit_train.sh [N_JOBS=5] [AFTER_JOBID]
# AFTER_JOBID (optional): first job waits for it (afterok, or afterany with AFTER_MODE=afterany).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
N="${1:-5}"
AFTER="${2:-}"
dep=()
[[ -n "${AFTER}" ]] && dep=(--dependency="${AFTER_MODE:-afterok}:${AFTER}")
prev=""
for i in $(seq 1 "${N}"); do
  jid=$(sbatch --parsable --export=ALL "${dep[@]}" sbatch/nnunet/nnunet_train_sbatch.sh)
  echo "train job ${i}/${N}: ${jid} ${dep[*]:-}"
  dep=(--dependency="afterany:${jid}")
  prev="${jid}"
done
echo "last job: ${prev}"
