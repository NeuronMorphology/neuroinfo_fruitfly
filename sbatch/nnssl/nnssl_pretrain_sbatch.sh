#!/bin/bash
#SBATCH --job-name=nnssl-mae
#SBATCH --account=torch_pr_61_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=250g
#SBATCH --time=5:00:00
#SBATCH --output=sbatch/nnssl/logs/%x-%j.out
#SBATCH --error=sbatch/nnssl/logs/%x-%j.err

# MAE pre-training with nnssl on Dataset601_FISBeCompletelyMAE (FISBe completely train+val, 69 single-channel
# images, config noresample = 0.44 um) in ONE <= 5 h L40S job. MAE_TR sets the epoch count, sized from the smoke
# test (nnssl_work_folder/trainers/FISBeMAETrainer.py). Runs with --c, so a resubmit resumes from
# checkpoint_latest (every 10 epochs). Afterwards: recon check on the val images.
# Output: metrics/nnssl/nnssl_results/Dataset601_FISBeCompletelyMAE/<MAE_TR>__nnsslPlans__noresample/fold_all/
# Submit from repo root:
#   MAE_TR=FISBeMAETrainer_<N>ep sbatch --export=ALL sbatch/nnssl/nnssl_pretrain_sbatch.sh
# Other datasets / DDP (e.g. Dataset602, 4 GPUs = one whole L40S node, no staging of the ~300 GB set):
#   SSL_DATASET_ID=602 SSL_DATASET_NAME=Dataset602_FISBeMAE20x MAE_TR=FISBeMAE20xTrainer_<N>ep NUM_GPUS=4 \
#   NPROC_DA=20 STAGE_SSL=0 RECON_PATCH="96 192 192" \
#     sbatch --export=ALL --gres=gpu:4 --cpus-per-task=96 --mem=480g sbatch/nnssl/nnssl_pretrain_sbatch.sh
# Env: NUM_GPUS (1; >1 = nnssl single-node DDP, nnUNet_n_proc_DA workers PER GPU), STAGE_SSL (1),
#      RECON_PATCH ("160 160 160" = the trainer's patch, Z Y X).

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the repo root}"
cd "${REPO_ROOT}"
source sbatch/nnssl/nnssl_common.sh
export nnUNet_n_proc_DA="${NPROC_DA:-24}"   # nnssl reads the same variable

MAE_TR="${MAE_TR:?set MAE_TR=FISBeMAETrainer_<N>ep}"
NUM_GPUS="${NUM_GPUS:-1}"
RECON_PATCH="${RECON_PATCH:-160 160 160}"
MAE_DIR=$(ssl_run_dir "${MAE_TR}")
CKPT="${MAE_DIR}/checkpoint_final.pth"

start_gpu_logger "mae_${MAE_TR}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
[[ -n "${SLURM_TMPDIR:-}" ]] && df -h "${SLURM_TMPDIR}" | tail -1
if [[ "${STAGE_SSL:-1}" == 1 ]]; then stage_ssl_preprocessed; else echo "no staging: reading ${nnssl_preprocessed}"; fi

if [[ ! -f "${CKPT}" ]]; then
  echo "=== MAE pre-train ${MAE_TR} on ${NUM_GPUS} GPU(s) (--c) $(date) nnUNet_n_proc_DA=${nnUNet_n_proc_DA} ==="
  nnssl_exec "nnssl_train ${SSL_DATASET_ID} ${SSL_CONFIG} -tr ${MAE_TR} -p ${SSL_PLANS} -num_gpus ${NUM_GPUS} --c"
fi
[[ -f "${CKPT}" ]] || { echo "Error: no ${CKPT} after training" >&2; exit 1; }
grep -h -i -E "epoch time|train_loss|val_loss" "${MAE_DIR}"/training_log_*.txt | tail -n 9 || true

echo "=== recon check $(date) ==="
nnssl_exec "python -u nnssl_work_folder/mae_recon_check.py --ckpt '${CKPT}' \
  --data-dir '${nnssl_preprocessed}/${SSL_DATASET_NAME}/${SSL_PLANS}_${SSL_CONFIG}' \
  --splits '${nnssl_preprocessed}/${SSL_DATASET_NAME}/splits_final.json' --out '${MAE_DIR}/recon_check' --patch ${RECON_PATCH}"
echo "=== done $(date) ==="
