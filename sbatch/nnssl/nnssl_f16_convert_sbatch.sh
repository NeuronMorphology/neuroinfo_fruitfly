#!/bin/bash
#SBATCH --job-name=nnssl-f16conv
#SBATCH --account=torch_pr_61_tandon_priority
#SBATCH --partition=cs
#SBATCH --cpus-per-task=32
#SBATCH --mem=240g
#SBATCH --time=6:00:00
#SBATCH --output=sbatch/nnssl/logs/%x-%j.out
#SBATCH --error=sbatch/nnssl/logs/%x-%j.err

# CPU job (2026-12-03): re-store a preprocessed nnssl configuration as float16 with
# nnssl_work_folder/b2nd_to_float16.py. Default: Dataset603_FISBeMAE20x12b `median` (float32, 1.3 TB) ->
# `median_f16` (float16, ~0.6 TB; new folder nnsslPlans_median_f16, plans entry with storage_dtype "float16",
# pretrain_data__median_f16.json). Train on it with `nnssl_train 603 median_f16 ...` (SSL_CONFIG=median_f16).
# The float32 folder is kept: delete it by hand once a run on the float16 configuration checks out.
# Peak memory ~6 GB per worker (largest 603 image: 402 x 1373 x 1373). Reruns skip finished images.
# Submit from repo root:  sbatch sbatch/nnssl/nnssl_f16_convert_sbatch.sh
# Env: SSL_DATASET_ID / SSL_DATASET_NAME (603 / Dataset603_FISBeMAE20x12b), SRC_CONFIG (median),
#      NEW_CONFIG (<SRC_CONFIG>_f16), WORKERS (= cpus-per-task), MAX_USED_TB (4.3: needs ~0.65 TB of the 5 TB quota)

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the repo root}"
cd "${REPO_ROOT}"
export SSL_DATASET_ID="${SSL_DATASET_ID:-603}" SSL_DATASET_NAME="${SSL_DATASET_NAME:-Dataset603_FISBeMAE20x12b}"
SRC_CONFIG="${SRC_CONFIG:-median}"
NEW_CONFIG="${NEW_CONFIG:-${SRC_CONFIG}_f16}"
export SSL_CONFIG="${NEW_CONFIG}"
source sbatch/nnssl/nnssl_common.sh
WORKERS="${WORKERS:-${SLURM_CPUS_PER_TASK:-8}}"
MAX_USED_TB="${MAX_USED_TB:-4.3}"
SSL_PP="${nnssl_preprocessed}/${SSL_DATASET_NAME}"
SRC_DIR="${SSL_PP}/${SSL_PLANS}_${SRC_CONFIG}"
NEW_DIR="${SSL_PP}/${SSL_PLANS}_${NEW_CONFIG}"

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
echo "=== 1) ${SRC_CONFIG} -> ${NEW_CONFIG} (float16), ${WORKERS} workers $(date) ==="
nnssl_exec "python -u nnssl_work_folder/b2nd_to_float16.py --dataset ${SSL_DATASET_NAME} --plans ${SSL_PLANS} \
  --config ${SRC_CONFIG} --new-config ${NEW_CONFIG} --workers ${WORKERS}"

echo "=== 2) checks $(date) ==="
n_src=$(find "${SRC_DIR}" -name '*.b2nd' | wc -l)
n_new=$(find "${NEW_DIR}" -name '*.b2nd' -not -name '*.tmp.b2nd' | wc -l)
n_tmp=$(find "${NEW_DIR}" -name '*.tmp.*' | wc -l)
echo "${SRC_CONFIG}: ${n_src} .b2nd   ${NEW_CONFIG}: ${n_new} .b2nd, ${n_tmp} leftover .tmp files"
[[ "${n_new}" -eq "${n_src}" && "${n_tmp}" -eq 0 ]] || { echo "Error: incomplete conversion" >&2; exit 1; }
du -sh "${SRC_DIR}" "${NEW_DIR}"
nnssl_exec "python - <<'PY'
import json, os, random
import blosc2, numpy as np
from nnssl.data.raw_dataset import Collection
from nnssl.experiment_planning.experiment_planners.plan import Plan

pp = '${SSL_PP}'
cfg = Plan.load_from_file(f'{pp}/${SSL_PLANS}.json').configurations['${NEW_CONFIG}']
print('plan ${NEW_CONFIG}:', cfg.data_identifier, cfg.storage_dtype, cfg.spacing_style, cfg.spacing)
assert cfg.storage_dtype == 'float16' and cfg.data_identifier == '${SSL_PLANS}_${NEW_CONFIG}'
col = Collection.from_dict(json.load(open(f'{pp}/pretrain_data__${NEW_CONFIG}.json')))
imgs = col.to_independent_images()
paths = [i.image_path.replace('\$nnssl_preprocessed', '${nnssl_preprocessed}') for i in imgs]
missing = [p for p in paths if not os.path.isfile(p + '.b2nd')]
print(len(imgs), 'images in pretrain_data__${NEW_CONFIG}.json,', len(missing), 'missing')
assert not missing, missing[:3]
for p in random.Random(0).sample(paths, 5):   # spot check against the float32 source, one slab each
    new = blosc2.open(p + '.b2nd', mode='r')
    old = blosc2.open(p.replace('/${SSL_PLANS}_${NEW_CONFIG}/', '/${SSL_PLANS}_${SRC_CONFIG}/') + '.b2nd', mode='r')
    z = new.shape[1] // 2
    assert new.dtype == np.float16 and new.shape == old.shape
    assert np.array_equal(new[:, z:z + 8], old[:, z:z + 8].astype(np.float16))
    print('  ok', os.path.basename(p), new.shape, 'chunks', new.chunks)
PY"
echo "=== done $(date) ==="
