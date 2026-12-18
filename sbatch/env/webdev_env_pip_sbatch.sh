#!/bin/bash
#SBATCH --job-name=webdev-env-pip
#SBATCH --account=torch_pr_61_general
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=8g
#SBATCH --time=00:30:00
#SBATCH --output=sbatch/env/logs/%x-%j.out
#SBATCH --error=sbatch/env/logs/%x-%j.err
# No --gres=gpu

# pip install into env/webdev.ext3 (the web viewer's base conda env; web.sh runs `source /ext3/env.sh`
# with no `conda activate`), ignoring the host ~/.local user site (under --fakeroot it shows up as
# /root/.local and pip would skip packages found there).
# One writer and no readers: stop every web job (sbatch/web/*.sh) that mounts env/webdev.ext3 first.
#
# Submit from repo root:
#   PKGS="av" sbatch sbatch/env/webdev_env_pip_sbatch.sh     # PyAV: the h5j decoder (services/h5j_source.py)

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the repo root}"
cd "${REPO_ROOT}"
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY="${REPO_ROOT}/env/webdev.ext3"
PKGS="${PKGS:?set PKGS=<pip install arguments>}"
[[ -f "${OVERLAY}" ]] || { echo "Error: no ${OVERLAY}" >&2; exit 1; }

singularity exec --fakeroot --overlay "${OVERLAY}:rw" "${SIF}" /bin/bash -c "
  set -eo pipefail
  source /ext3/env.sh; export PYTHONNOUSERSITE=1
  pip install --no-cache-dir ${PKGS}
"

# Check: versions, then decode the first frame of one downloaded h5j channel (if any).
H5J=$(find downloads -name '*.h5j' -size -20M 2>/dev/null | sort | head -1 || true)
singularity exec --overlay "${OVERLAY}:ro" "${SIF}" /bin/bash -c "
  set -eo pipefail
  source /ext3/env.sh; export PYTHONNOUSERSITE=1
  python - \"${H5J}\" <<'PY'
import io, sys
import av, h5py, numpy, zarr
print('av', av.__version__, '| h5py', h5py.__version__, '| numpy', numpy.__version__, '| zarr', zarr.__version__)
path = sys.argv[1]
if path:
    with h5py.File(path, 'r') as f:
        data = f['Channels/Channel_0'][()].tobytes()
    with av.open(io.BytesIO(data)) as c:
        frame = next(c.decode(video=0))
        a = frame.to_ndarray()
        print('decoded', path, frame.format.name, a.shape, a.dtype, 'max', int(a.max()))
else:
    print('no h5j under downloads/: decode check skipped')
PY
"
