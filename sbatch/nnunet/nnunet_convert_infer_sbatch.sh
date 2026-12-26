#!/bin/bash
#SBATCH --job-name=nnunet-convert-infer
#SBATCH --account=torch_pr_61_general
#SBATCH --partition=cs
#SBATCH --cpus-per-task=8
#SBATCH --mem=96g
#SBATCH --time=04:00:00
#SBATCH --output=sbatch/nnunet/logs/%x-%j.out
#SBATCH --error=sbatch/nnunet/logs/%x-%j.err

# CPU job: a GT-less zarr set (datasets/<category>/<DS>/test) -> nnU-Net prediction input folder
#   ${nnUNet_raw}/infer_<DS>/imagesTs/<case>_000{0,1,2}.tif + <case>.json (spacing ZYX)
# Then predict with nnunet_predict_sbatch.sh (INPUT_DIR=that folder) and decode with
# nnunet_decode_eval_sbatch.sh (SPLIT=<DS> GT_DIR=none). Re-running skips converted cases (OVERWRITE=1 to redo).
# Submit from repo root:
#   DS=himanshu_r044 SPACING="0.44 0.44 0.44"   sbatch --export=ALL sbatch/nnunet/nnunet_convert_infer_sbatch.sh
#   DS=himanshu_20x  SPACING_ATTR=voxel_size_um sbatch --export=ALL sbatch/nnunet/nnunet_convert_infer_sbatch.sh
# Env: DS (required), SPACING "Z Y X" or SPACING_ATTR (zarr attr, X Y Z), ZARR_DIR (<dataset_dir DS>/test),
#      OUT (infer folder), CONVERT_WORKERS (8), OVERWRITE=1,
#      CASES (comma-separated case names; default every zarr in ZARR_DIR),
#      ARRAY (image array in each zarr, default volumes/raw; volumes/raw_normalized for standardized-only sets
#      such as mcfo40x_z8_5k).

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the repo root}"
cd "${REPO_ROOT}"
source sbatch/nnunet/nnunet_common.sh

source sbatch/datasets.sh
: "${DS:?set DS=<dataset name under datasets/{fisbe,synthetic,flylight}/>}"
if [[ -z "${ZARR_DIR:-}" ]]; then
  DS_DIR="$(dataset_dir "${DS}")" || exit 1
  ZARR_DIR="${DS_DIR}/test"
fi
OUT="${OUT:-${nnUNet_raw}/infer_${DS}/imagesTs}"
CONVERT_WORKERS="${CONVERT_WORKERS:-8}"
if [[ -n "${SPACING:-}" ]]; then
  SP_ARG="--spacing ${SPACING}"
elif [[ -n "${SPACING_ATTR:-}" ]]; then
  SP_ARG="--spacing-attr ${SPACING_ATTR}"
else
  echo "Error: set SPACING=\"Z Y X\" or SPACING_ATTR=<attr>" >&2; exit 1
fi

echo "=== convert ${ZARR_DIR}:${ARRAY:-volumes/raw} -> ${OUT} (${SP_ARG}${CASES:+, $(tr , "\n" <<< "${CASES}" | wc -l) listed cases}) $(date) ==="
nnunet_exec "python -u nnunet_work_folder/zarr_to_nnunet_infer.py --zarr-dir '${ZARR_DIR}' --out '${OUT}' \
  ${SP_ARG} --workers ${CONVERT_WORKERS} ${OVERWRITE:+--overwrite} ${CASES:+--cases '${CASES}'} \
  ${ARRAY:+--array '${ARRAY}'}"
du -sh "${OUT}"
echo "=== done $(date) ==="
