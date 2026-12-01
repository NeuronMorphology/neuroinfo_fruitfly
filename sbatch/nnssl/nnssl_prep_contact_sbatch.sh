#!/bin/bash
#SBATCH --job-name=nnssl-prep-contact
#SBATCH --account=torch_pr_61_general
#SBATCH --partition=cs
#SBATCH --cpus-per-task=16
#SBATCH --mem=96g
#SBATCH --time=4:00:00
#SBATCH --output=sbatch/nnssl/logs/%x-%j.out
#SBATCH --error=sbatch/nnssl/logs/%x-%j.err

# Fix B step 1 (CPU): wider "contact" band labels for nnU-Net region training.
#   contact = neuron voxel within r voxels (26-dilation x r) of a DIFFERENT instance; r = 1 is Dataset501.
#  0) regression: --contact-radius 1 reproduces Dataset501 labelsTr exactly on one val case
#  1) per r in RADII: nnU-Net raw Dataset50<r>_FISBeContactR<r> (labels only; images symlinked from Dataset501)
#  2) oracle probabilities for the 5 val volumes (make_oracle_npz.py) -> metrics/nnunet/oracle_r<r>/val_npz
#     (decode + score them with nnunet_decode_eval_sbatch.sh, EXP=oracle_r<r>, MODE=contact)
#  3) contact / overlap voxel fractions of the foreground (train+val) per r
# Preprocessing of the chosen r is a separate job (nnssl_preprocess_contact_sbatch.sh).
# Submit from repo root:  sbatch sbatch/nnssl/nnssl_prep_contact_sbatch.sh   (env RADII, default "2 3")

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the repo root}"
cd "${REPO_ROOT}"
source sbatch/nnssl/nnssl_common.sh
RADII="${RADII:-2 3}"
SRC="${nnUNet_raw}/Dataset501_FISBeCompletely"
WORKERS="${WORKERS:-8}"

echo "=== 0) regression: r=1 == Dataset501 labels $(date) ==="
nnssl_exec "cd nnunet_work_folder && python - <<'PY'
import glob, os, numpy as np, tifffile, zarr
from fisbe_to_nnunet import build_label
z = sorted(glob.glob('../datasets/fisbe/completely/val/*.zarr'))[0]
name = os.path.basename(z)[:-5]
g = zarr.open(z, mode='r')
lab = build_label(g['volumes/gt_instances'], (slice(None),) * 3, contact_radius=1)
ref = tifffile.imread('${SRC}/labelsTr/' + name + '.tif')
assert lab.shape == ref.shape and np.array_equal(lab, ref), 'r=1 does not reproduce Dataset501 labels'
print('r=1 regression OK on', name, 'counts', np.bincount(lab.ravel(), minlength=4).tolist())
PY"

for r in ${RADII}; do
  OUT="${nnUNet_raw}/Dataset50${r}_FISBeContactR${r}"
  echo "=== 1) r=${r} -> ${OUT} $(date) ==="
  nnssl_exec "python -u nnunet_work_folder/fisbe_to_nnunet.py --fisbe datasets/fisbe/completely --out '${OUT}' \
    --contact-radius ${r} --link-images-from '${SRC}' --workers ${WORKERS}"
  echo "=== 2) oracle npz r=${r} $(date) ==="
  nnssl_exec "python -u nnunet_work_folder/make_oracle_npz.py --labels '${OUT}/labelsTr' \
    --cases-from datasets/fisbe/completely/val --out metrics/nnunet/oracle_r${r}/val_npz"
done

echo "=== 3) contact / overlap share of foreground (train+val) $(date) ==="
python3 - "${nnUNet_raw}" ${RADII} <<'PY'
import json, sys
raw, radii = sys.argv[1], ['1'] + sys.argv[2:]
for r in radii:
    d = f'{raw}/Dataset501_FISBeCompletely' if r == '1' else f'{raw}/Dataset50{r}_FISBeContactR{r}'
    c = json.load(open(f'{d}/conversion_label_counts.json'))
    tot = [sum(v[i] for v in c.values()) for i in range(4)]
    fg = sum(tot[1:])
    print(f'r={r}: contact+overlap {100 * (tot[2] + tot[3]) / fg:.2f} % of fg, overlap {100 * tot[3] / fg:.2f} %')
PY
echo "=== done $(date) ==="
