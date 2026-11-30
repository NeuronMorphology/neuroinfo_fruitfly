#!/bin/bash
#SBATCH --job-name=nnssl-smoke
#SBATCH --account=torch_pr_61_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=250g
#SBATCH --time=1:30:00
#SBATCH --output=sbatch/nnssl/logs/%x-%j.out
#SBATCH --error=sbatch/nnssl/logs/%x-%j.err

# End-to-end smoke test + timing for the 5 h budget (L40S):
#  1) MAE pre-training, 3 epochs (FISBeMAETrainer_smoke)       -> s/epoch for sizing FISBeMAETrainer_<N>ep
#  2) recon check on the 3-epoch checkpoint                     -> validates nnssl_work_folder/mae_recon_check.py
#  3) nnUNetv2_plan_like_dynamic from that checkpoint as ptPlans_dynamic__FISBeMAE
#     (architecture check, adds nnU-Net 2.9's sampling store to the private preprocessed copy; the pretrained
#      finetune job re-runs it with the real checkpoint, the --from_scratch arm ignores the checkpoint)
#  4) fine-tuning, 3 epochs + final --npz validation (FISBeFT_smoke, MAE weights loaded)
#                                                                -> s/epoch + validation time for FISBeFT_<N>ep
# Submit from repo root:  sbatch sbatch/nnssl/nnssl_smoke_sbatch.sh

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the repo root}"
cd "${REPO_ROOT}"
source sbatch/nnssl/nnssl_common.sh
export nnUNet_n_proc_DA="${NPROC_DA:-24}"

start_gpu_logger "smoke"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

MAE_TR=FISBeMAETrainer_smoke
MAE_DIR=$(ssl_run_dir ${MAE_TR})
FT_TR=FISBeFT_smoke
FT_DIR=$(ft_run_dir ${FT_TR} pretrained)
rm -rf "${MAE_DIR}" "${FT_DIR}"   # smoke outputs only

T0=$SECONDS
echo "=== 1) MAE smoke $(date) ==="
stage_ssl_preprocessed
nnssl_exec "nnssl_train ${SSL_DATASET_ID} ${SSL_CONFIG} -tr ${MAE_TR} -p ${SSL_PLANS}"
T1=$SECONDS
grep -h -i -E "epoch time|train_loss|val_loss" "${MAE_DIR}"/training_log_*.txt | tail -n 12 || true
CKPT="${MAE_DIR}/checkpoint_final.pth"
[[ -f "${CKPT}" ]] || { echo "Error: ${CKPT} missing" >&2; exit 1; }

echo "=== 2) recon check $(date) ==="
nnssl_exec "python -u nnssl_work_folder/mae_recon_check.py --ckpt '${CKPT}' \
  --data-dir '${nnssl_preprocessed}/${SSL_DATASET_NAME}/${SSL_PLANS}_${SSL_CONFIG}' \
  --splits '${nnssl_preprocessed}/${SSL_DATASET_NAME}/splits_final.json' --out '${MAE_DIR}/recon_check' --max-images 3"
T2=$SECONDS

echo "=== 3) plan_like_dynamic $(date) ==="
nnssl_exec "nnUNetv2_plan_like_dynamic -d ${DATASET_ID} -n ${PT_NAME} -pc '${CKPT}' -pl ${BASE_PLANS}"
T3=$SECONDS

echo "=== 4) finetune smoke (pretrained) $(date) ==="
stage_nnunet_preprocessed
nnssl_exec "nnUNetv2_train_pretrained ${DATASET_ID} ${CONFIG} ${FOLD} -p ${FT_PLANS} -tr ${FT_TR} --npz"
T4=$SECONDS
grep -h -i -E "pretrain|loaded|encoder|mismatch|epoch time|pseudo dice" "${FT_DIR}"/training_log_*.txt | head -n 40 || true
ls "${FT_DIR}" "${FT_DIR}/validation" | head -n 30

echo "=== timing (s): mae=$((T1 - T0)) recon=$((T2 - T1)) plan=$((T3 - T2)) finetune+val=$((T4 - T3)) ==="
echo "=== done $(date) ==="
