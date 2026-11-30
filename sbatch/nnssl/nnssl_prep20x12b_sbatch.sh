#!/bin/bash
#SBATCH --job-name=nnssl-prep20x12b
#SBATCH --account=torch_pr_61_general
#SBATCH --partition=cs
#SBATCH --cpus-per-task=32
#SBATCH --mem=200g
#SBATCH --time=24:00:00
#SBATCH --output=sbatch/nnssl/logs/%x-%j.out
#SBATCH --error=sbatch/nnssl/logs/%x-%j.err

# Option 1 (2026-11-29) data: nnssl Dataset603_FISBeMAE20x12b = FISBe completely train+val (69 images, 0.44 um)
# + the same 500 himanshu_20x_2k volumes as MAE run 2, re-decoded from .h5j at 12 bit (uint16), resampled by nnssl to
# 0.44 um isotropic (configuration `median` with its spacing overridden to 0.44 and linear interpolation).
#  1) nnssl_work_folder/mcfo20x_12bit_to_nnssl.py  (h5j -> uint16 nii.gz at native spacing; check vs stored uint8)
#  2) nnssl_extract_fingerprint + nnssl_plan_experiment
#  3) edit nnsslPlans.json: configurations.median.spacing = [0.44]*3, resampling order 1 (as himanshu_r044)
#  4) nnssl_preprocess -c median
# Disk guard: stops unless /scratch usage (myquota) <= 3.5 TB before steps 1 and 4 (needs ~0.2 TB nii.gz + ~1 TB).
# Submit from repo root:  sbatch sbatch/nnssl/nnssl_prep20x12b_sbatch.sh

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the repo root}"
cd "${REPO_ROOT}"
export SSL_DATASET_ID=603 SSL_DATASET_NAME=Dataset603_FISBeMAE20x12b SSL_CONFIG=median
source sbatch/nnssl/nnssl_common.sh
NP="${NP:-16}"
NP_CONV="${NP_CONV:-12}"
MAX_USED_TB="${MAX_USED_TB:-3.5}"
SSL_RAW="${nnssl_raw}/${SSL_DATASET_NAME}"
SSL_PP="${nnssl_preprocessed}/${SSL_DATASET_NAME}"

disk_guard() {
  local used
  used=$(myquota 2>/dev/null | grep -m1 '/scratch' | grep -oE '[0-9.]+TB\([0-9.]+%\)' | head -1 | sed 's/TB.*//' || true)
  echo "disk guard ($1): /scratch used ${used:-unknown} TB (limit ${MAX_USED_TB})"
  if [[ -n "${used}" ]] && python3 -c "import sys; sys.exit(0 if float('${used}') <= ${MAX_USED_TB} else 1)"; then
    return 0
  fi
  [[ -z "${used}" ]] && { echo "WARNING: myquota unavailable, continuing"; return 0; }
  echo "Error: /scratch usage above ${MAX_USED_TB} TB, stopping" >&2; exit 1
}

disk_guard "before convert"
echo "=== 1) re-decode 500 x 3 channels at 12 bit $(date) ==="
nnssl_exec "python -u nnssl_work_folder/mcfo20x_12bit_to_nnssl.py --dataset ${SSL_DATASET_NAME} --workers ${NP_CONV}"
n_img=$(ls "${SSL_RAW}"/imagesTr/*.nii.gz | grep -vc partial || true)
[[ "${n_img}" -eq 1500 ]] || { echo "Error: expected 1500 20x images, found ${n_img}" >&2; exit 1; }
du -sh "${SSL_RAW}"

echo "=== 2) fingerprint + plan $(date) ==="
nnssl_exec "nnssl_extract_fingerprint -d ${SSL_DATASET_ID} -np ${NP} && nnssl_plan_experiment -d ${SSL_DATASET_ID}"

echo "=== 3) plan override: median -> 0.44 um isotropic, linear $(date) ==="
python3 - "${SSL_PP}/${SSL_PLANS}.json" <<'PY'
import json, sys
p = sys.argv[1]
plans = json.load(open(p))
c = plans['configurations']['median']
c['spacing'] = [0.44, 0.44, 0.44]
c['resampling_fn_data_kwargs']['order'] = 1
json.dump(plans, open(p, 'w'), indent=4)
print('transpose', plans['transpose_forward'], '| median config:', {k: c[k] for k in ('spacing', 'spacing_style', 'data_identifier')},
      '| resampling', c['resampling_fn_data_kwargs'])
PY

disk_guard "before preprocess"
echo "=== 4) nnssl_preprocess -c ${SSL_CONFIG} $(date) ==="
nnssl_exec "nnssl_preprocess -d ${SSL_DATASET_ID} -c ${SSL_CONFIG} -np ${NP}"
[[ -f "${SSL_PP}/splits_final.json" ]] || { echo "Error: splits_final.json missing" >&2; exit 1; }
n_b2nd=$(find "${SSL_PP}" -name '*.b2nd' | wc -l)
echo "preprocessed: ${n_b2nd} .b2nd files (expected 1569)"
[[ "${n_b2nd}" -eq 1569 ]] || { echo "Error: wrong number of preprocessed images" >&2; exit 1; }
ls "${SSL_PP}"; du -sh "${SSL_PP}"
nnssl_exec "python - <<'PY'
import blosc2, glob, statistics as st
fs = sorted(glob.glob('${SSL_PP}/${SSL_PLANS}_${SSL_CONFIG}/**/*.b2nd', recursive=True))
for tag in ('fisbe_completely', 'himanshu_20x_2k_12bit'):
    sh = [blosc2.open(f, mode='r').shape for f in fs if tag in f]
    Z = [s[1] for s in sh]; Y = [s[2] for s in sh]; X = [s[3] for s in sh]
    print(tag, len(sh), 'images; Z', min(Z), '-', max(Z), 'median', st.median(Z), '; Y', min(Y), '-', max(Y), '; X', min(X), '-', max(X))
PY"
echo "=== done $(date) ==="
