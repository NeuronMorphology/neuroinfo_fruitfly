#!/bin/bash
#SBATCH --job-name=nnssl-ft
#SBATCH --account=torch_pr_61_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=250g
#SBATCH --time=5:00:00
#SBATCH --output=sbatch/nnssl/logs/%x-%j.out
#SBATCH --error=sbatch/nnssl/logs/%x-%j.err

# nnU-Net fine-tuning (master @ ced6fd7, env/nnssl.ext3) of Dataset501 fold 0 with region labels, ResEnc-L,
# in ONE <= 5 h L40S job, then the final validation with --npz (inputs for decode tuning).
#   ARM=pretrained : encoder (+stem, repeated to 3 channels) from the MAE checkpoint MAE_CKPT. Re-runs
#                    nnUNetv2_plan_like_dynamic first so ptPlans_dynamic__FISBeMAE points at that checkpoint.
#   ARM=scratch    : same trainer and plan, --from_scratch (random init; lr 3e-4 instead of 1e-4). Does not
#                    need the real MAE checkpoint (the plan made by the smoke test is enough).
# FT_TR sets the epoch count (nnssl_work_folder/nnunet_trainers/FISBeFinetuneTrainer.py). Resumes with --c only
# if checkpoint_latest exists (a fresh --c start would skip the MAE weights).
# Output: metrics/nnssl/nnUNet_results/Dataset501_FISBeCompletely/<FT_TR>__ptPlans_dynamic__FISBeMAE[__from_scratch]__3d_fullres/fold_0/
#         .../validation/*.npz (checkpoint_final), copied to validation_final/
# Submit from repo root:
#   ARM=pretrained FT_TR=FISBeFT_<N>ep MAE_CKPT=<.../checkpoint_final.pth> sbatch --export=ALL sbatch/nnssl/nnssl_finetune_sbatch.sh
#   ARM=scratch    FT_TR=FISBeFT_<N>ep sbatch --export=ALL sbatch/nnssl/nnssl_finetune_sbatch.sh
# Multi-GPU (Fix A/B 2026-11-28): NUM_GPUS=2 FT_TR=FISBeFT_sgdds_<N>ep ... sbatch --gres=gpu:2 ...
# Other labels: DATASET_ID=502 DATASET_NAME=Dataset502_FISBeContactR2 (needs its nnUNetResEncUNetLPlans preprocessed
#   in datasets/derived/nnUNet_preprocessed_ssl first; plan_like_dynamic / --from_scratch then work as for 501).

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the repo root}"
cd "${REPO_ROOT}"
source sbatch/nnssl/nnssl_common.sh
export nnUNet_n_proc_DA="${NPROC_DA:-24}"

ARM="${ARM:?set ARM=pretrained|scratch}"
FT_TR="${FT_TR:?set FT_TR=FISBeFT_<N>ep}"
NUM_GPUS="${NUM_GPUS:-1}"   # >1: nnU-Net single-node DDP for the training run (plan batch split across GPUs)
RUN_DIR=$(ft_run_dir "${FT_TR}" "${ARM}")
TRAIN_CMD="nnUNetv2_train_pretrained ${DATASET_ID} ${CONFIG} ${FOLD} -p ${FT_PLANS} -tr ${FT_TR}"
case "${ARM}" in
  pretrained)
    MAE_CKPT="${MAE_CKPT:?set MAE_CKPT=<nnssl checkpoint_final.pth>}"
    [[ -f "${MAE_CKPT}" ]] || { echo "Error: ${MAE_CKPT} missing" >&2; exit 1; } ;;
  scratch) TRAIN_CMD+=" --from_scratch" ;;
  *) echo "Error: ARM must be pretrained or scratch" >&2; exit 1 ;;
esac

if [[ -f "${RUN_DIR}/validation_final/summary.json" ]]; then
  echo "Training and validation export already done in ${RUN_DIR}; nothing to do."
  exit 0
fi

start_gpu_logger "ft_${ARM}_${FT_TR}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

PLAN_JSON="${PP_PERSIST}/${DATASET_NAME}/${FT_PLANS}.json"
plan_ckpt() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['pretrain_info']['checkpoint_path'])" "$1" 2>/dev/null || true; }
if [[ "${ARM}" == pretrained ]] && ! ft_ckpt_exists "${RUN_DIR}/checkpoint_latest" && ! ft_ckpt_exists "${RUN_DIR}/checkpoint_final"; then
  # Skip the rewrite when the plan already points at this checkpoint: concurrent jobs read the same plan file.
  if [[ -f "${PLAN_JSON}" && "$(plan_ckpt "${PLAN_JSON}")" == "${MAE_CKPT}" ]]; then
    echo "plan ${FT_PLANS} already points at ${MAE_CKPT}; not rewriting"
  else
    echo "=== plan_like_dynamic from ${MAE_CKPT} $(date) ==="
    nnssl_exec "nnUNetv2_plan_like_dynamic -d ${DATASET_ID} -n ${PT_NAME} -pc '${MAE_CKPT}' -pl ${BASE_PLANS}"
  fi
fi
python3 -c "import json,sys; p=json.load(open('${PP_PERSIST}/${DATASET_NAME}/${FT_PLANS}.json')); print('plan checkpoint_path:', p['pretrain_info']['checkpoint_path'])"
stage_nnunet_preprocessed

if ! ft_ckpt_exists "${RUN_DIR}/checkpoint_final"; then
  # --c ONLY for a real resume: nnUNetv2_train_pretrained sets use_pretrained_weights = not (--c or --from_scratch),
  # so a fresh start with --c silently skips the MAE weights (bug in 23982742). FISBeFT.initialize also guards this.
  RESUME=""
  ft_ckpt_exists "${RUN_DIR}/checkpoint_latest" && RESUME="--c"
  echo "=== finetune ${ARM} ${FT_TR} on ${NUM_GPUS} GPU(s) (--npz ${RESUME:-fresh start}) $(date) ==="
  # DDP + batch 1/GPU + deep supervision + compile can crash in the in-process final validation (nnU-Net warns:
  # just rerun --val). So a non-zero exit is tolerated when checkpoint_final exists; the --val step below redoes it.
  nnssl_exec "${TRAIN_CMD} -num_gpus ${NUM_GPUS} --npz ${RESUME}" || echo "WARNING: training process exited non-zero"
fi
ft_ckpt_exists "${RUN_DIR}/checkpoint_final" || { echo "Error: no checkpoint_final after training" >&2; exit 1; }

if [[ ! -f "${RUN_DIR}/validation/summary.json" ]] || ! ls "${RUN_DIR}"/validation/*.npz >/dev/null 2>&1; then
  echo "=== validation (checkpoint_final, --npz) $(date) ==="
  nnssl_exec "${TRAIN_CMD} --val --npz"
fi
rsync -a --delete "${RUN_DIR}/validation/" "${RUN_DIR}/validation_final/"
grep -h -i -E "loaded|mismatch|from scratch|pretrained" "${RUN_DIR}"/training_log_*.txt | head -n 20 || true
ls "${RUN_DIR}"
echo "=== done $(date) ==="
