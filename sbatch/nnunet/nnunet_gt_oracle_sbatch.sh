#!/bin/bash
#SBATCH --job-name=nnunet-gt-oracle
#SBATCH --account=torch_pr_61_tandon_priority
#SBATCH --partition=cs
#SBATCH --cpus-per-task=8
#SBATCH --mem=200g
#SBATCH --time=06:00:00
#SBATCH --output=sbatch/nnunet/logs/%x-%j.out
#SBATCH --error=sbatch/nnunet/logs/%x-%j.err

# CPU job (env/evaluate.ext3): GT ceilings of the FISBe score, per sample. For each split in SPLITS
# (datasets/fisbe/completely/<split>) it writes <OUT_ROOT>/<split>/<variant>/{pred,eval_rm<rm>} and scores at each RM:
#   gt          the GT itself (one channel per instance, overlaps kept)         -> sanity, expect S = 1
#   flat        GT collapsed to one label per voxel (smallest instance wins)    -> ceiling of single-label-map output
#   r1_cc       Dataset501 targets (contact r1) as 0/1 probs -> decode cc
#   r1_contact  same targets -> decode contact (t_fg 0.5, t_c 0.5, min_core 20)
#   r2_contact  Dataset502 targets (contact r2) -> decode contact
# Then collect_scores.py ranks the variants per split (<OUT_ROOT>/<split>/ranking_rm<rm>.csv).
# Submit from the repo root:
#   sbatch sbatch/nnunet/nnunet_gt_oracle_sbatch.sh
#   SPLITS="train" RM_LIST="1500 800" sbatch --export=ALL sbatch/nnunet/nnunet_gt_oracle_sbatch.sh

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the repo root}"
cd "${REPO_ROOT}"
source sbatch/nnunet/nnunet_common.sh

SPLITS="${SPLITS:-val test}"
RM_LIST="${RM_LIST:-1500}"
WORKERS="${WORKERS:-4}"
OUT_ROOT="${OUT_ROOT:-metrics/oracle}"
DECODES=("r1_cc npz_r1 cc" "r1_contact npz_r1 contact" "r2_contact npz_r2 contact")

for SPLIT in ${SPLITS}; do
  GT_DIR="datasets/fisbe/completely/${SPLIT}"
  BASE="${OUT_ROOT}/${SPLIT}"
  ls -d "${GT_DIR}"/*.zarr >/dev/null
  echo "=== ${SPLIT}: oracle inputs $(date) ==="
  eval_exec "python -u nnunet_work_folder/gt_oracle.py --gt-dir '${GT_DIR}' --flat-out '${BASE}/flat/pred' \
    --npz-out '${BASE}/npz_r1' --contact-radius 1 --workers ${WORKERS}"
  eval_exec "python -u nnunet_work_folder/gt_oracle.py --gt-dir '${GT_DIR}' \
    --npz-out '${BASE}/npz_r2' --contact-radius 2 --workers ${WORKERS}"
  for spec in "${DECODES[@]}"; do
    read -r NAME NPZ MODE <<< "${spec}"
    echo "=== ${SPLIT}: decode ${NAME} $(date) ==="
    eval_exec "python -u nnunet_work_folder/decode_instances.py --npz-dir '${BASE}/${NPZ}' --out '${BASE}/${NAME}/pred' \
      --mode ${MODE} --t-fg 0.5 --t-c 0.5 --min-core 20 --gt-dir '${GT_DIR}' --workers ${WORKERS} --overwrite"
  done
  for RM in ${RM_LIST}; do
    echo "=== ${SPLIT}: score gt rm${RM} $(date) ==="
    eval_exec "python -u nnunet_work_folder/score_fisbe.py --pred-dir '${GT_DIR}' --pred-key volumes/gt_instances \
      --gt-dir '${GT_DIR}' --rm ${RM} --out-dir '${BASE}/gt/eval_rm${RM}' --workers ${WORKERS}"
    for NAME in flat r1_cc r1_contact r2_contact; do
      echo "=== ${SPLIT}: score ${NAME} rm${RM} $(date) ==="
      eval_exec "python -u nnunet_work_folder/score_fisbe.py --pred-dir '${BASE}/${NAME}/pred' --gt-dir '${GT_DIR}' \
        --rm ${RM} --out-dir '${BASE}/${NAME}/eval_rm${RM}' --workers ${WORKERS}"
    done
    eval_exec "python nnunet_work_folder/collect_scores.py '${BASE}' --rm ${RM}"
  done
done
echo "=== done $(date) ==="
