#!/bin/bash
#SBATCH --job-name=nnssl-prep
#SBATCH --account=torch_pr_61_general
#SBATCH --partition=cs
#SBATCH --cpus-per-task=16
#SBATCH --mem=110g
#SBATCH --time=3:00:00
#SBATCH --output=sbatch/nnssl/logs/%x-%j.out
#SBATCH --error=sbatch/nnssl/logs/%x-%j.err

# CPU job: data for the MAE experiment.
#  1) nnssl raw: FISBe completely train+val (23 cases x 3 MCFO channels = 69 single-channel .nii.gz images)
#     + pretrain_data.json + splits_final.json (fold-0 split by subject)   [nnssl_work_folder/fisbe_to_nnssl.py]
#  2) nnssl_plan_and_preprocess -c noresample (fingerprint, plans, z-score, blosc2)
#  3) a private copy of datasets/derived/nnUNet_preprocessed/Dataset501_FISBeCompletely -> datasets/derived/nnUNet_preprocessed_ssl/
#     (nnU-Net 2.9 adds files to the preprocessed folder; the 2.8.1 baseline chain re-stages the original)
# Idempotent: finished steps are skipped. Submit from repo root:
#   sbatch sbatch/nnssl/nnssl_prep_sbatch.sh

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the repo root}"
cd "${REPO_ROOT}"
source sbatch/nnssl/nnssl_common.sh
NP="${NP:-8}"

SSL_RAW="${nnssl_raw}/${SSL_DATASET_NAME}"
SSL_PP="${nnssl_preprocessed}/${SSL_DATASET_NAME}"
SRC_PP="${REPO_ROOT}/datasets/derived/nnUNet_preprocessed/${DATASET_NAME}"

echo "=== 1) convert $(date) ==="
nnssl_exec "python -u nnssl_work_folder/fisbe_to_nnssl.py --dataset ${SSL_DATASET_NAME} --workers ${NP}"
n_img=$(ls "${SSL_RAW}"/imagesTr/*.nii.gz | grep -vc partial || true)
[[ "${n_img}" -eq 69 ]] || { echo "Error: expected 69 images, found ${n_img}" >&2; exit 1; }
du -sh "${SSL_RAW}"

echo "=== 2) nnssl plan + preprocess (${SSL_CONFIG}) $(date) ==="
nnssl_exec "nnssl_plan_and_preprocess -d ${SSL_DATASET_ID} -c ${SSL_CONFIG} -npfp ${NP} -np ${NP}"
[[ -f "${SSL_PP}/splits_final.json" ]] || { echo "Error: ${SSL_PP}/splits_final.json missing" >&2; exit 1; }
n_b2nd=$(find "${SSL_PP}" -name '*.b2nd' | wc -l)
echo "preprocessed: ${n_b2nd} .b2nd files"; ls "${SSL_PP}"; du -sh "${SSL_PP}"
nnssl_exec "python - <<'PY'
import json
p = json.load(open('${SSL_PP}/${SSL_PLANS}.json'))
c = p['configurations']['${SSL_CONFIG}']
print('reader', p['image_reader_writer'], 'transpose', p['transpose_forward'], 'median spacing', p['original_median_spacing_after_transp'])
print('${SSL_CONFIG}:', {k: c.get(k) for k in ('spacing', 'spacing_style', 'normalization_schemes', 'data_identifier')})
PY"

echo "=== 3) private nnU-Net preprocessed copy $(date) ==="
# Copy once only: nnU-Net 2.9 later adds its sampling-location store to the copy; re-syncing would mix states.
if [[ -d "${PP_PERSIST}/${DATASET_NAME}" ]]; then
  echo "exists, not touched: ${PP_PERSIST}/${DATASET_NAME}"
else
  mkdir -p "${PP_PERSIST}/.partial"
  rsync -a "${SRC_PP}" "${PP_PERSIST}/.partial/"
  mv "${PP_PERSIST}/.partial/${DATASET_NAME}" "${PP_PERSIST}/${DATASET_NAME}"
  rmdir "${PP_PERSIST}/.partial"
fi
du -sh "${PP_PERSIST}/${DATASET_NAME}"
echo "=== done $(date) ==="
