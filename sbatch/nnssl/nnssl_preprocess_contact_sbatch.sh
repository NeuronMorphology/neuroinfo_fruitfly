#!/bin/bash
#SBATCH --job-name=nnssl-pp-contact
#SBATCH --account=torch_pr_61_general
#SBATCH --partition=cs
#SBATCH --cpus-per-task=16
#SBATCH --mem=96g
#SBATCH --time=3:00:00
#SBATCH --output=sbatch/nnssl/logs/%x-%j.out
#SBATCH --error=sbatch/nnssl/logs/%x-%j.err

# Fix B step 2 (CPU): preprocess the chosen wide-contact dataset for nnU-Net 2.9 (env/nnssl.ext3) into the private
# datasets/derived/nnUNet_preprocessed_ssl tree, reusing Dataset501's ResEnc-L plan unchanged (same images, spacing, patch).
#   plans:        nnUNetv2_move_plans_between_datasets 501 -> 50<r> (nnUNetResEncUNetLPlans)
#   fingerprint:  copied from 501 (identical images and identical neuron foreground; only the contact label differs)
#   splits:       raw splits_final.json (FISBe fold 0)
#   preprocess:   nnUNetv2_preprocess -c 3d_fullres
# Submit from repo root:  R=2 sbatch --export=ALL sbatch/nnssl/nnssl_preprocess_contact_sbatch.sh

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the repo root}"
cd "${REPO_ROOT}"
source sbatch/nnssl/nnssl_common.sh
R="${R:?set R=<contact radius>}"
DID="50${R}"
DNAME="Dataset${DID}_FISBeContactR${R}"
NP="${NP:-8}"
SRC_PP="${nnUNet_preprocessed}/Dataset501_FISBeCompletely"
DST_PP="${nnUNet_preprocessed}/${DNAME}"
[[ -f "${nnUNet_raw}/${DNAME}/dataset.json" ]] || { echo "Error: run nnssl_prep_contact_sbatch.sh first" >&2; exit 1; }

echo "=== plans 501 -> ${DID} $(date) ==="
mkdir -p "${DST_PP}"   # move_plans_between_datasets does not create the target folder
nnssl_exec "nnUNetv2_move_plans_between_datasets -s 501 -t ${DID} -sp ${BASE_PLANS} -tp ${BASE_PLANS}"
cp "${SRC_PP}/dataset_fingerprint.json" "${DST_PP}/"
cp "${nnUNet_raw}/${DNAME}/splits_final.json" "${DST_PP}/"
cp "${nnUNet_raw}/${DNAME}/dataset.json" "${DST_PP}/"

echo "=== preprocess ${DNAME} 3d_fullres $(date) ==="
nnssl_exec "nnUNetv2_preprocess -d ${DID} -plans_name ${BASE_PLANS} -c ${CONFIG} -np ${NP}"
ls "${DST_PP}"; du -sh "${DST_PP}"
n=$(ls "${DST_PP}/nnUNetPlans_3d_fullres/"*.b2nd 2>/dev/null | grep -vc _seg || true)
echo "preprocessed image arrays: ${n} (expected 23)"
echo "=== done $(date) ==="
