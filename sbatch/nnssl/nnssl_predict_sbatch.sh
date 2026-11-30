#!/bin/bash
#SBATCH --job-name=nnssl-predict
#SBATCH --account=torch_pr_61_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=250g
#SBATCH --time=3:00:00
#SBATCH --output=sbatch/nnssl/logs/%x-%j.out
#SBATCH --error=sbatch/nnssl/logs/%x-%j.err

# Test-set inference (imagesTs, 7 volumes) for a fine-tuned MAE / scratch model, in env/nnssl.ext3
# (the trainer class and plan only exist in nnU-Net master). Saves region probabilities for decoding:
#   metrics/nnunet/${EXP}/test/nnunet_out_final/<case>.{tif,json,npz,pkl}
# Then decode + score with the baseline job (it only needs NPZ files):
#   SPLIT=test EXP=<EXP> NAME=.. CKPT=final MODE=.. T_FG=.. T_C=.. MIN_CORE=.. RM_LIST="1500 500 800" \
#     sbatch --export=ALL sbatch/nnunet/nnunet_decode_eval_sbatch.sh
# Submit from repo root:
#   ARM=pretrained FT_TR=FISBeFT_<N>ep EXP=fisbe501_mae_ft sbatch --export=ALL sbatch/nnssl/nnssl_predict_sbatch.sh

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the repo root}"
cd "${REPO_ROOT}"
source sbatch/nnssl/nnssl_common.sh

ARM="${ARM:?set ARM=pretrained|scratch}"
FT_TR="${FT_TR:?set FT_TR=FISBeFT_<N>ep}"
EXP="${EXP:?set EXP (output name under metrics/nnunet/)}"
PLANS="${FT_PLANS}"; [[ "${ARM}" == scratch ]] && PLANS="${FT_PLANS}__from_scratch"
RUN_DIR=$(ft_run_dir "${FT_TR}" "${ARM}")
INPUT_DIR="${INPUT_DIR:-${nnUNet_raw}/${DATASET_NAME}/imagesTs}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/metrics/nnunet/${EXP}/test/nnunet_out_final}"
ft_ckpt_exists "${RUN_DIR}/checkpoint_final" || { echo "Error: ${RUN_DIR}/checkpoint_final.* missing" >&2; exit 1; }

# nnUNetv2_predict reads <plans>.json from the model folder (written there by training), so the
# __from_scratch plan name resolves without a matching file in nnUNet_preprocessed.
n_img=$(ls "${INPUT_DIR}"/*_0000.tif | wc -l)
n_json=$(ls "${INPUT_DIR}"/*.json | wc -l)
[[ "${n_img}" -gt 0 && "${n_img}" -eq "${n_json}" ]] || { echo "Error: ${n_img} cases but ${n_json} spacing sidecars in ${INPUT_DIR}" >&2; exit 1; }

mkdir -p "${OUT_DIR}"
start_gpu_logger "predict_${ARM}_${FT_TR}"
echo "=== predict ${n_img} cases ${ARM} ${FT_TR} -> ${OUT_DIR} $(date) ==="
nnssl_exec "nnUNetv2_predict -i '${INPUT_DIR}' -o '${OUT_DIR}' -d ${DATASET_ID} -c ${CONFIG} -p ${PLANS} \
  -tr ${FT_TR} -f ${FOLD} -chk checkpoint_final.safetensors --save_probabilities -npp 4 -nps 4"
n_npz=$(ls "${OUT_DIR}"/*.npz | wc -l)
[[ "${n_npz}" -eq "${n_img}" ]] || { echo "Error: ${n_npz} npz for ${n_img} cases" >&2; exit 1; }
echo "=== done $(date) ==="
