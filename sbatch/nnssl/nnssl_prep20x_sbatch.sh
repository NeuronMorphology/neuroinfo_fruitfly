#!/bin/bash
#SBATCH --job-name=nnssl-prep20x
#SBATCH --account=torch_pr_61_general
#SBATCH --partition=cs
#SBATCH --cpus-per-task=32
#SBATCH --mem=160g
#SBATCH --time=12:00:00
#SBATCH --output=sbatch/nnssl/logs/%x-%j.out
#SBATCH --error=sbatch/nnssl/logs/%x-%j.err

# CPU job: nnssl Dataset602_FISBeMAE20x = FISBe completely train+val (69 images of Dataset601, 0.44 um iso)
# + 500 himanshu_20x_2k volumes x 3 channels (1500 images, native 0.52 x 0.52 x 1.0 um grid).
#  1) nnssl_work_folder/mcfo20x_to_nnssl.py: stratified (brain/VNC) seed-0 pick, nii.gz per channel,
#     pretrain_data.json, selected_20x_volumes.tsv, splits_final.json (5 FISBe val + 10 20x val subjects)
#  2) nnssl_plan_and_preprocess -c noresample (native grids, per-image z-score, blosc2)
# Prereq: Dataset601 prepared (nnssl_prep_sbatch.sh). Idempotent (existing nii.gz are kept).
# Submit from repo root:  sbatch sbatch/nnssl/nnssl_prep20x_sbatch.sh

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the repo root}"
cd "${REPO_ROOT}"
export SSL_DATASET_ID=602 SSL_DATASET_NAME=Dataset602_FISBeMAE20x
source sbatch/nnssl/nnssl_common.sh
NP="${NP:-16}"
N20X="${N20X:-500}"
# Near-blank 20x volumes to drop (replaced by same-area draws; see mcfo20x_to_nnssl.py --exclude).
EXCLUDE="${EXCLUDE:-SS65692-20210122_20_E1-m-20x-ventral_nerve_cord-Split_GAL4-unaligned}"

SSL_RAW="${nnssl_raw}/${SSL_DATASET_NAME}"
SSL_PP="${nnssl_preprocessed}/${SSL_DATASET_NAME}"

echo "=== 1) select + convert ${N20X} 20x volumes (exclude: ${EXCLUDE:-none}) $(date) ==="
for v in ${EXCLUDE}; do   # stale files of dropped volumes from an earlier run
  rm -f "${SSL_RAW}"/imagesTr/"${v}"_c*.nii.gz
  rm -rf "${SSL_PP}/${SSL_PLANS}_${SSL_CONFIG}/${SSL_DATASET_NAME}/himanshu_20x_2k/${v}"
done
nnssl_exec "python -u nnssl_work_folder/mcfo20x_to_nnssl.py --n ${N20X} --dataset ${SSL_DATASET_NAME} --workers ${NP} --exclude ${EXCLUDE}"
n_img=$(ls "${SSL_RAW}"/imagesTr/*.nii.gz | grep -vc partial || true)
[[ "${n_img}" -eq $((3 * N20X)) ]] || { echo "Error: expected $((3 * N20X)) 20x images, found ${n_img}" >&2; exit 1; }
du -sh "${SSL_RAW}"

echo "=== 2) nnssl plan + preprocess (${SSL_CONFIG}) $(date) ==="
nnssl_exec "nnssl_plan_and_preprocess -d ${SSL_DATASET_ID} -c ${SSL_CONFIG} -npfp ${NP} -np ${NP}"
[[ -f "${SSL_PP}/splits_final.json" ]] || { echo "Error: ${SSL_PP}/splits_final.json missing" >&2; exit 1; }
n_b2nd=$(find "${SSL_PP}" -name '*.b2nd' | wc -l)
echo "preprocessed: ${n_b2nd} .b2nd files (expected $((3 * N20X + 69)))"
[[ "${n_b2nd}" -eq $((3 * N20X + 69)) ]] || { echo "Error: wrong number of preprocessed images" >&2; exit 1; }
ls "${SSL_PP}"; du -sh "${SSL_PP}"
nnssl_exec "python - <<'PY'
import json
p = json.load(open('${SSL_PP}/${SSL_PLANS}.json'))
c = p['configurations']['${SSL_CONFIG}']
print('reader', p['image_reader_writer'], 'transpose', p['transpose_forward'], 'median spacing', p['original_median_spacing_after_transp'])
print('${SSL_CONFIG}:', {k: c.get(k) for k in ('spacing', 'spacing_style', 'normalization_schemes', 'data_identifier')})
PY"
echo "=== done $(date) ==="
