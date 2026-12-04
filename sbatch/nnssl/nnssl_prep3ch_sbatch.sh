#!/bin/bash
#SBATCH --job-name=nnssl-prep3ch
#SBATCH --account=torch_pr_61_tandon_priority
#SBATCH --partition=cs
#SBATCH --cpus-per-task=16
#SBATCH --mem=150g
#SBATCH --time=2:00:00
#SBATCH --output=sbatch/nnssl/logs/%x-%j.out
#SBATCH --error=sbatch/nnssl/logs/%x-%j.err

# CPU job: data for the 3-channel MAE pilot, nnssl Dataset604_FISBeCompletelyMAE3ch (2026-12-03).
#  1) nnssl_work_folder/fisbe_to_nnssl_3ch.py: pretrain_data.json with ONE image per FISBe case (its 3 channel
#     files from Dataset601, read together) + Dataset601's split. No new raw files.
#  2) nnssl_extract_fingerprint + nnssl_plan_experiment
#  3) plan override: per-channel lists normalization_schemes / use_mask_for_norm x 3 (the planner writes 1 entry)
#  4) nnssl_preprocess -c noresample (fork reads image_info.channel_paths; normalize_arr shares the nonzero mask)
#  5) checks: 23 images of shape (3, Z, Y, X); every channel equals Dataset601's single-channel array where the crop
#     boxes agree (same z-scoring), else only the shapes are reported
# Submit from repo root:  sbatch sbatch/nnssl/nnssl_prep3ch_sbatch.sh

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the repo root}"
cd "${REPO_ROOT}"
export SSL_DATASET_ID=604 SSL_DATASET_NAME=Dataset604_FISBeCompletelyMAE3ch SSL_CONFIG=noresample
source sbatch/nnssl/nnssl_common.sh
NP="${NP:-8}"
SRC_NAME=Dataset601_FISBeCompletelyMAE
SSL_PP="${nnssl_preprocessed}/${SSL_DATASET_NAME}"

echo "=== 1) pretrain_data.json + split $(date) ==="
nnssl_exec "python -u nnssl_work_folder/fisbe_to_nnssl_3ch.py --source ${SRC_NAME} --dataset ${SSL_DATASET_NAME}"

echo "=== 2) fingerprint + plan $(date) ==="
nnssl_exec "nnssl_extract_fingerprint -d ${SSL_DATASET_ID} -np ${NP} && nnssl_plan_experiment -d ${SSL_DATASET_ID}"

echo "=== 3) plan override: 3 channels $(date) ==="
python3 - "${SSL_PP}/${SSL_PLANS}.json" <<'PY'
import json, sys
p = sys.argv[1]
plans = json.load(open(p))
for name, c in plans['configurations'].items():
    assert len(c['normalization_schemes']) == 1 and len(c['use_mask_for_norm']) == 1, (name, c)
    c['normalization_schemes'] = c['normalization_schemes'] * 3
    c['use_mask_for_norm'] = c['use_mask_for_norm'] * 3
json.dump(plans, open(p, 'w'), indent=4)
c = plans['configurations']['noresample']
print('noresample:', {k: c[k] for k in ('spacing_style', 'data_identifier', 'normalization_schemes', 'use_mask_for_norm')})
PY

echo "=== 4) nnssl_preprocess -c ${SSL_CONFIG} $(date) ==="
nnssl_exec "nnssl_preprocess -d ${SSL_DATASET_ID} -c ${SSL_CONFIG} -np ${NP}"
n_b2nd=$(find "${SSL_PP}" -name '*.b2nd' | wc -l)
echo "preprocessed: ${n_b2nd} .b2nd files (expected 23)"
[[ "${n_b2nd}" -eq 23 ]] || { echo "Error: wrong number of preprocessed images" >&2; exit 1; }
ls "${SSL_PP}"; du -sh "${SSL_PP}"

echo "=== 5) checks vs ${SRC_NAME} $(date) ==="
nnssl_exec "python - <<'PY'
import glob, pickle
import blosc2, numpy as np
new = sorted(glob.glob('${SSL_PP}/${SSL_PLANS}_${SSL_CONFIG}/**/*.b2nd', recursive=True))
old_root = '${nnssl_preprocessed}/${SRC_NAME}/${SSL_PLANS}_${SSL_CONFIG}'
n_same = 0
for f in new:
    case = f.split('/')[-1][:-len('.b2nd')]
    a = blosc2.open(f, mode='r')
    assert a.shape[0] == 3, (f, a.shape)
    bb = pickle.load(open(f[:-5] + '.pkl', 'rb'))['bbox_used_for_cropping']
    olds = [glob.glob(f'{old_root}/**/{case}_c{k}.b2nd', recursive=True)[0] for k in range(3)]
    obbs = [pickle.load(open(o[:-5] + '.pkl', 'rb'))['bbox_used_for_cropping'] for o in olds]
    if all(list(map(list, o)) == list(map(list, bb)) for o in obbs):
        x = a[:]
        d = max(float(np.abs(x[k] - blosc2.open(o, mode='r')[:][0]).max()) for k, o in enumerate(olds))
        assert d < 1e-4, f'{case}: max |3ch - 1ch| = {d}'
        n_same += 1
        print(f'{case}: {a.shape} chunks {a.chunks} == Dataset601 channels (max diff {d:.1e})')
    else:
        print(f'{case}: {a.shape} crop box differs from per-channel crops {obbs} vs {bb}: shapes only')
print(f'{len(new)} images, {n_same} identical to Dataset601 per channel')
PY"
echo "=== done $(date) ==="
