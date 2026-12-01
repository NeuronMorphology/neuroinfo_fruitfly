#!/bin/bash
# Submit the nnU-Net fold-0 training as a chain of N 12 h jobs (each resumes with --c; a job that finds
# training + validation exports already finished exits immediately). Run from the repo root:
#   bash sbatch/nnunet/nnunet_submit_train.sh [N_JOBS=5] [AFTER_JOBID]
# AFTER_JOBID (optional): first job waits for it (afterok, or afterany with AFTER_MODE=afterany).
# SBATCH_ARGS (optional): extra sbatch flags for every job in the chain, e.g.
#   SBATCH_ARGS="--account=torch_pr_61_tandon_priority --gres=gpu:2 --cpus-per-task=48"
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
N="${1:-5}"
AFTER="${2:-}"
read -r -a extra <<< "${SBATCH_ARGS:-}"
dep=()
[[ -n "${AFTER}" ]] && dep=(--dependency="${AFTER_MODE:-afterok}:${AFTER}")
prev=""
for i in $(seq 1 "${N}"); do
  jid=$(sbatch --parsable --export=ALL "${extra[@]}" "${dep[@]}" sbatch/nnunet/nnunet_train_sbatch.sh)
  echo "train job ${i}/${N}: ${jid} ${extra[*]:-} ${dep[*]:-}"
  dep=(--dependency="afterany:${jid}")
  prev="${jid}"
done
echo "last job: ${prev}"
