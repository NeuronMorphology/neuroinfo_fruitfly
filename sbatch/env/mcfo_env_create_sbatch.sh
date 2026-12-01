#!/bin/bash
#SBATCH --job-name=mcfo-env-create
#SBATCH --account=torch_pr_61_general
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16g
#SBATCH --time=01:00:00
#SBATCH --output=sbatch/env/logs/%x-%j.out
#SBATCH --error=sbatch/env/logs/%x-%j.err
# No --gres=gpu

# Build env/mcfo.ext3 (conda env mcfo, Python 3.11) for the flylight-mcfo submodule, from scratch:
#   1. copy the 5 GB / 200K-file NYU overlay template to env/mcfo.ext3 (refuses if it already exists);
#   2. install Miniforge into /ext3/miniforge3 and write /ext3/env.sh (same layout as the other overlays);
#   3. conda create -n mcfo python=3.11; pip install -e flylight-mcfo[test] (all deps from PyPI, incl. PyAV);
#   4. check the imports and the CLI from a fresh read-only mount.
# One writer: nothing else may mount env/mcfo.ext3 while this runs. apptainer 1.5.x: `:rw --fakeroot`,
# no --writable-tmpfs. Later code changes need no reinstall (editable); a moved folder needs
# sbatch/env/reinstall_editable_sbatch.sh (TARGETS includes mcfo:mcfo:flylight-mcfo).
#
# Submit from repo root:
#   sbatch sbatch/env/mcfo_env_create_sbatch.sh

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the repo root}"
cd "${REPO_ROOT}"
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
TEMPLATE=/share/apps/overlay-fs-ext3/overlay-5GB-200K.ext3.gz
OVERLAY="${REPO_ROOT}/env/mcfo.ext3"
PKG="${REPO_ROOT}/flylight-mcfo"
MINIFORGE_URL=https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh

[[ -f "${PKG}/pyproject.toml" ]] || { echo "Error: ${PKG} is not a package" >&2; exit 1; }
if [[ -e "${OVERLAY}" ]]; then
  echo "Error: ${OVERLAY} exists; delete it by hand to rebuild" >&2
  exit 1
fi

echo "=== $(date) job ${SLURM_JOB_ID:-unset} host $(hostname)"
INSTALLER="${REPO_ROOT}/env/.Miniforge3-mcfo.sh"   # under /scratch, so the container sees it
gunzip -c "${TEMPLATE}" > "${OVERLAY}.partial"
curl -fsSL -o "${INSTALLER}" "${MINIFORGE_URL}"

singularity exec --fakeroot --overlay "${OVERLAY}.partial:rw" "${SIF}" /bin/bash -c "
  set -eo pipefail
  bash '${INSTALLER}' -b -p /ext3/miniforge3
  cat > /ext3/env.sh <<'EOF'
#!/bin/bash

unset -f which

source /ext3/miniforge3/etc/profile.d/conda.sh
export PATH=/ext3/miniforge3/bin:\$PATH
export PYTHONPATH=/ext3/miniforge3/bin:\$PATH
EOF
  source /ext3/env.sh
  conda create -y -n mcfo python=3.11 pip
  conda activate mcfo
  export PYTHONNOUSERSITE=1   # else pip counts packages in the host ~/.local as installed
  pip install --no-cache-dir -e '${PKG}[test]'
  conda clean -afy
"
mv "${OVERLAY}.partial" "${OVERLAY}"
rm -f "${INSTALLER}"

singularity exec --overlay "${OVERLAY}:ro" "${SIF}" /bin/bash -c "
  set -eo pipefail
  source /ext3/env.sh; conda activate mcfo; export PYTHONNOUSERSITE=1
  python -c 'import sys, av, h5py, zarr, tifffile, nibabel, skimage, boto3, yaml, flylight_mcfo; print(sys.version.split()[0], \"av\", av.__version__, \"zarr\", zarr.__version__, \"flylight_mcfo\", flylight_mcfo.__file__)'
  flylight-mcfo --help | head -5
"
echo "=== done $(date)"
