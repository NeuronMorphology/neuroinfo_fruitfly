#!/bin/bash
#SBATCH --job-name=reinstall-editable
#SBATCH --account=torch_pr_61_general
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=8g
#SBATCH --time=00:30:00
#SBATCH --output=sbatch/env/logs/%x-%j.out
#SBATCH --error=sbatch/env/logs/%x-%j.err
# No --gres=gpu

# Re-point the editable installs of the fork submodules at their current folders (e.g. after a rename):
#   env/ppp.ext3   (conda env ppp)   -> PatchPerPix-novabro   (setuptools editable finder)
#   env/nnssl.ext3 (conda env nnssl) -> nnssl-novabro         (hatchling _editable_impl_nnssl.pth)
#   env/mcfo.ext3  (conda env mcfo)  -> flylight-mcfo         (setuptools editable finder)
#   env/BiaPy_env.ext3 (conda env BiaPy_env) -> BiaPy-novabro (setuptools editable finder)
# `pip install --no-deps -e <dir>` rewrites only the editable records (finder / .pth, direct_url.json).
#
# One writer per overlay: do NOT mount any overlay in TARGETS from any other job while this runs
# (check: squeue -u "$USER"; BiaPy_env.ext3 is often held read-only by Ray Tune / BiaPy jobs).
# apptainer 1.5.x: overlay writes need `:rw --fakeroot` WITHOUT --writable-tmpfs.
#
# Submit from repo root:
#   sbatch sbatch/env/reinstall_editable_sbatch.sh
# Env: TARGETS (default "ppp:ppp:PatchPerPix-novabro nnssl:nnssl:nnssl-novabro mcfo:mcfo:flylight-mcfo
#      BiaPy_env:BiaPy_env:BiaPy-novabro", each overlay:env:folder)

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the repo root}"   # never BASH_SOURCE (Slurm spool copy)
cd "${REPO_ROOT}"
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
TARGETS="${TARGETS:-ppp:ppp:PatchPerPix-novabro nnssl:nnssl:nnssl-novabro mcfo:mcfo:flylight-mcfo BiaPy_env:BiaPy_env:BiaPy-novabro}"

# Prints the editable records and where the package (and, for nnssl, our trainer) imports from.
CHECK='
sp=$(python -c "import sysconfig; print(sysconfig.get_paths()[\"purelib\"])")
grep -h "\"url\"" "$sp"/patchperpix-*.dist-info/direct_url.json "$sp"/nnssl-*.dist-info/direct_url.json "$sp"/flylight_mcfo-*.dist-info/direct_url.json "$sp"/biapy-*.dist-info/direct_url.json 2>/dev/null || true
awk 1 "$sp"/_editable_impl_nnssl.pth 2>/dev/null || true
grep -h "^MAPPING" "$sp"/__editable___patchperpix_*_finder.py "$sp"/__editable___flylight_mcfo_*_finder.py "$sp"/__editable___biapy_*_finder.py 2>/dev/null || true
case "${CONDA_DEFAULT_ENV}" in
  ppp)   python -c "import PatchPerPix; print(\"import PatchPerPix ->\", PatchPerPix.__file__)" ;;
  mcfo)  python -c "import flylight_mcfo; print(\"import flylight_mcfo ->\", flylight_mcfo.__file__)" ;;
  BiaPy_env) python -c "import biapy; print(\"import biapy ->\", biapy.__file__)" ;;
  nnssl) python -c "import nnssl.training.nnsslTrainer.masked_image_modeling.FISBeMAETrainer as m; print(\"import FISBeMAETrainer ->\", m.__file__)" 2>&1 | grep -v "is not defined" ;;
esac
'

for t in ${TARGETS}; do
  IFS=: read -r ov env dir <<< "${t}"
  overlay="${REPO_ROOT}/env/${ov}.ext3"
  pkg_dir="${REPO_ROOT}/${dir}"
  [[ -f "${overlay}" ]] || { echo "Error: no overlay ${overlay}" >&2; exit 1; }
  [[ -f "${pkg_dir}/setup.py" || -f "${pkg_dir}/pyproject.toml" ]] || {
    echo "Error: ${pkg_dir} is not a package (git submodule update --init ${dir}?)" >&2; exit 1; }
  echo "=== ${overlay} (env ${env}) -> ${pkg_dir}  $(date)"
  singularity exec --fakeroot --overlay "${overlay}:rw" "${SIF}" /bin/bash -c "
    set -eo pipefail
    source /ext3/env.sh; conda activate ${env}
    echo '--- before'; ( ${CHECK} ) || echo '(old location no longer imports, expected after a move)'
    pip install --no-deps -e '${pkg_dir}'
  "
  # Verify from a fresh read-only mount, the way jobs see it.
  singularity exec --overlay "${overlay}:ro" "${SIF}" /bin/bash -c "
    set -eo pipefail
    source /ext3/env.sh; conda activate ${env}
    echo '--- after'; ( ${CHECK} )
  "
done
echo "=== done $(date)"
