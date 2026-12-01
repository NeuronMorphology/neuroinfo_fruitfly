#!/bin/bash
#SBATCH --job-name=rechunk-zarr
#SBATCH --account=torch_pr_61_general
#SBATCH --partition=cs
#SBATCH --cpus-per-task=16
#SBATCH --mem=96g
#SBATCH --time=24:00:00
#SBATCH --output=sbatch/data/logs/%x-%j.out
#SBATCH --error=sbatch/data/logs/%x-%j.err

# Lossless in-place re-chunk of zarr v2 arrays (file-quota compaction, 2026-11-29), in env/evaluate.ext3.
# Resumable: arrays already at the target chunks are skipped; each array is verified before the swap.
# Submit from repo root, e.g.
#   GLOB='metrics/nnunet/*/*/*/pred/*.zarr' ARRAYS='volumes/pred_instance' CHUNKS='128 512 512' \
#     sbatch --export=ALL sbatch/data/rechunk_zarr_sbatch.sh
#   GLOB='datasets/flylight/himanshu_20x_2k/test/*.zarr' ARRAYS='volumes/raw volumes/raw_normalized' CHUNKS='1 128 512 512' \
#     sbatch --export=ALL sbatch/data/rechunk_zarr_sbatch.sh

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the repo root}"
cd "${REPO_ROOT}"
: "${GLOB:?}" "${ARRAYS:?}" "${CHUNKS:?}"
WORKERS="${WORKERS:-12}"
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
echo "rechunk glob=${GLOB} arrays=${ARRAYS} chunks=${CHUNKS} workers=${WORKERS} host=$(hostname) $(date)"
singularity exec --overlay env/evaluate.ext3:ro "${SIF}" /bin/bash -c \
  "source /ext3/env.sh; conda activate evalinstseg; set -eo pipefail; export OMP_NUM_THREADS=1; \
   python -u data_download_methods/rechunk_zarr.py --glob '${GLOB}' --arrays ${ARRAYS} --chunks ${CHUNKS} \
     --workers ${WORKERS}"
echo "=== done $(date) ==="
