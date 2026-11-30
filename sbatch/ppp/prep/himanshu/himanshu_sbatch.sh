#!/bin/bash
# Himanshu split-line MCFO -> PPP inference zarrs, in one job:
#   1. download (host python3 + aws CLI): data_download_methods/download_mcfo.py
#      -> downloads/mcfo_manifest_${OBJECTIVE}.tsv + .h5j stacks under downloads/<release>/<SS>/
#   2. convert (ppp container): data_download_methods/prepare_himanshu_for_ppp.py
#      -> fisbe/${NAME}/test/*.zarr at the native voxel size (no resampling)
#
# From repo root:
#   DRY_RUN=1 sbatch sbatch/ppp/prep/himanshu/himanshu_sbatch.sh   # manifest only, no stacks/zarrs
#   LIMIT=1   sbatch sbatch/ppp/prep/himanshu/himanshu_sbatch.sh   # smoke: convert 1 stack
#   sbatch sbatch/ppp/prep/himanshu/himanshu_sbatch.sh             # 20x -> fisbe/himanshu_20x/test
#   OBJECTIVE=63x NAME=himanshu sbatch ...                         # rebuild the 63x set
#   2k set (md_guides/dataset/himanshu.md §7): FROM_MANIFEST=1 MANIFEST=downloads/mcfo_manifest_20x_2k.tsv
#     NAME=himanshu_20x_2k CHUNK=128 RAW_U8_SHIFT=4 WORKERS=12
#     sbatch --cpus-per-task=16 --mem=96g --time=24:00:00 sbatch/ppp/prep/himanshu/himanshu_sbatch.sh
#
# Env: OBJECTIVE (20x) NAME (himanshu_${OBJECTIVE}) LINES (data_download_methods/himanshu_lines.tsv)
#      STACK (unaligned|gendered|unisex) STAGE (all|download|prep) DRY_RUN LIMIT
#      CLEAN=1 (delete existing zarrs in fisbe/${NAME}/test first) OVERWRITE=1 RAW_DTYPE (float16) CLIPMAX (1500)
#      MANIFEST (downloads/mcfo_manifest_${OBJECTIVE}.tsv) MAX_SELECTED (first N matching lines) PARALLEL (8, S3 threads)
#      CHUNK (64, zarr chunk edge) WORKERS (1, stacks converted at once; ~5 GB RAM each)
#      RAW_U8_SHIFT (unset = uint16 volumes/raw; 4 = uint8 min(raw >> 4, 255))
#      FROM_MANIFEST=1 (download the selected rows of MANIFEST, no S3 scan; LIMIT also limits downloads)
#      AREA (any|brain|vnc: default area for lines without one) CHUNK also takes Z,Y,X (e.g. 128,256,256)
#      OFFLINE=1 (select from metadata cached under downloads/, check only the picks on S3)
#      BALANCE_AREA=1 (lines with area 'any': alternate brain/vnc by running count)
# Needs PyAV in the ppp overlay (sbatch/ppp/env/ppp_env_install_av_sbatch.sh, once).
# New dataset names must be in KNOWN_DATASETS (PatchPerPix-novabro/experiments/run_ppp.py) for inference.
# Optional later step: resample_himanshu_sbatch.sh (e.g. to the FISBe 0.44 um grid).
#
#SBATCH --job-name=himanshu_prep
#SBATCH --account=torch_pr_61_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=64g
#SBATCH --time=12:00:00
#SBATCH --partition=cs
#SBATCH --output=sbatch/ppp/logs/%x-%j.out
#SBATCH --error=sbatch/ppp/logs/%x-%j.err

set -euo pipefail
module purge

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
cd "${REPO_ROOT}"
mkdir -p sbatch/ppp/logs

OBJECTIVE="${OBJECTIVE:-20x}"
NAME="${NAME:-himanshu_${OBJECTIVE}}"
LINES="${LINES:-data_download_methods/himanshu_lines.tsv}"
AREA="${AREA:-any}"
STACK="${STACK:-unaligned}"
STAGE="${STAGE:-all}"
DRY_RUN="${DRY_RUN:-0}"
LIMIT="${LIMIT:-}"
CLEAN="${CLEAN:-0}"
OVERWRITE="${OVERWRITE:-0}"
RAW_DTYPE="${RAW_DTYPE:-float16}"
CLIPMAX="${CLIPMAX:-1500}"
MANIFEST="${MANIFEST:-downloads/mcfo_manifest_${OBJECTIVE}.tsv}"
MAX_SELECTED="${MAX_SELECTED:-}"
PARALLEL="${PARALLEL:-8}"
CHUNK="${CHUNK:-64}"
WORKERS="${WORKERS:-1}"
RAW_U8_SHIFT="${RAW_U8_SHIFT:-}"
FROM_MANIFEST="${FROM_MANIFEST:-0}"
OFFLINE="${OFFLINE:-0}"
BALANCE_AREA="${BALANCE_AREA:-0}"
OUT="fisbe/${NAME}/test"

echo "============================================================"
echo "himanshu prep  SLURM_JOB_ID=${SLURM_JOB_ID:-unset}  host=$(hostname)"
echo "OBJECTIVE=${OBJECTIVE} STACK=${STACK} LINES=${LINES} STAGE=${STAGE} DRY_RUN=${DRY_RUN}"
echo "MANIFEST=${MANIFEST} OUT=${OUT} LIMIT=${LIMIT:-all} CLEAN=${CLEAN} OVERWRITE=${OVERWRITE} RAW_DTYPE=${RAW_DTYPE}"
echo "AREA=${AREA} FROM_MANIFEST=${FROM_MANIFEST} OFFLINE=${OFFLINE} BALANCE_AREA=${BALANCE_AREA} MAX_SELECTED=${MAX_SELECTED:-all} PARALLEL=${PARALLEL} CHUNK=${CHUNK} WORKERS=${WORKERS} RAW_U8_SHIFT=${RAW_U8_SHIFT:-none (uint16)}"
echo "============================================================"

if [[ "${STAGE}" == "all" || "${STAGE}" == "download" || "${DRY_RUN}" == "1" ]]; then
  export PATH="${HOME}/.local/bin:/scratch/wmz2007/.local/bin:${PATH}"
  command -v aws >/dev/null || { echo "Error: aws CLI not on PATH" >&2; exit 1; }
  if [[ "${FROM_MANIFEST}" == "1" && "${DRY_RUN}" != "1" ]]; then
    DL_ARGS=(--from-manifest "${MANIFEST}" --out downloads --parallel "${PARALLEL}")
    [[ -n "${LIMIT}" ]] && DL_ARGS+=(--limit "${LIMIT}")
    python3 -u data_download_methods/download_mcfo.py "${DL_ARGS[@]}"
  else
    DL_ARGS=(--lines "${LINES}" --out downloads --manifest "${MANIFEST}"
             --objective "${OBJECTIVE}" --stack "${STACK}" --parallel "${PARALLEL}" --area "${AREA}")
    [[ -n "${MAX_SELECTED}" ]] && DL_ARGS+=(--max-selected "${MAX_SELECTED}")
    [[ "${DRY_RUN}" == "1" ]] && DL_ARGS+=(--dry-run)
    [[ "${OFFLINE}" == "1" ]] && DL_ARGS+=(--offline)
    [[ "${BALANCE_AREA}" == "1" ]] && DL_ARGS+=(--balance-area)
    python3 -u data_download_methods/download_mcfo.py "${DL_ARGS[@]}"
  fi
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "DRY_RUN=1: manifest written, nothing downloaded or converted."
    exit 0
  fi
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "prep" ]]; then
  PREP_ARGS="--manifest '${MANIFEST}' --downloads downloads --out '${OUT}' --clipmax ${CLIPMAX} --raw-dtype ${RAW_DTYPE}"
  PREP_ARGS+=" --chunk ${CHUNK} --workers ${WORKERS}"
  [[ -n "${RAW_U8_SHIFT}" ]] && PREP_ARGS+=" --raw-u8-shift ${RAW_U8_SHIFT}"
  [[ "${CLEAN}" == "1" ]] && PREP_ARGS+=" --clean"
  [[ "${OVERWRITE}" == "1" ]] && PREP_ARGS+=" --overwrite"
  [[ -n "${LIMIT}" ]] && PREP_ARGS+=" --limit ${LIMIT}"
  singularity exec --overlay "${REPO_ROOT}/env/ppp.ext3:ro" \
    /share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif \
    /bin/bash -c "
      set -eo pipefail
      source /ext3/env.sh
      conda activate ppp
      python -c 'import av; print(\"av\", av.__version__)' || {
        echo 'Error: PyAV missing in ppp overlay; run sbatch/ppp/env/ppp_env_install_av_sbatch.sh' >&2; exit 1; }
      python -u data_download_methods/prepare_himanshu_for_ppp.py ${PREP_ARGS}
    "
fi
