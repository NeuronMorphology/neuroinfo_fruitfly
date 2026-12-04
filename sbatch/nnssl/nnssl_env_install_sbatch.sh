#!/bin/bash
#SBATCH --job-name=nnssl-env-install
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --time=2:00:00
#SBATCH --mem=16g
#SBATCH --account=torch_pr_61_general
#SBATCH --output=sbatch/nnssl/logs/%x-%j.out
#SBATCH --error=sbatch/nnssl/logs/%x-%j.err

# One-writer install of conda env `nnssl` into env/nnssl.ext3:
#   Python 3.12 (nnssl requires >= 3.12), torch 2.8.0+cu128 / torchvision 0.23.0,
#   nnssl (editable, ./nnssl @ 3d774e94) for MAE pre-training and
#   nnU-Net master (editable, ./nnUNet_ssl @ ced6fd7, v2.9.0 dev) for nnUNetv2_train_pretrained.
# Since 2026-12-02 this is the only nnU-Net env (the v2.8.1 env/nnunet.ext3 + ./nnUNet were retired).
# Creates the overlay from the NYU 25 GB template and Miniforge in /ext3 if missing. Idempotent.
#
# Do NOT mount env/nnssl.ext3 from any other job while this runs.
# apptainer 1.5.x: overlay writes need `:rw --fakeroot` WITHOUT --writable-tmpfs.
#
# Prereq (once, from the repo root):
#   git submodule update --init nnssl-novabro   # fork NovaBro/nnssl-novabro @ fisbe-mae = MIC-DKFZ/nnssl 3d774e94 + FISBeMAETrainer
#   git clone https://github.com/MIC-DKFZ/nnUNet.git nnUNet_ssl && git -C nnUNet_ssl checkout ced6fd7
# Submit from repo root:
#   sbatch sbatch/nnssl/nnssl_env_install_sbatch.sh

set -euo pipefail
module purge

REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the repo root}"   # never BASH_SOURCE (Slurm spool copy)
cd "${REPO_ROOT}"

SIF="/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif"
OVERLAY="${REPO_ROOT}/env/nnssl.ext3"
TEMPLATE="/share/apps/overlay-fs-ext3/overlay-25GB-500K.ext3.gz"
export NNSSL_DIR="${REPO_ROOT}/nnssl-novabro"
export NNUNET_SSL_DIR="${REPO_ROOT}/nnUNet_ssl"
export PIP_CACHE_DIR="/scratch/wmz2007/.cache/pip"   # keep pip cache off /home (30k-file quota)

[[ -f "${NNSSL_DIR}/pyproject.toml" ]] || { echo "Error: run git submodule update --init nnssl-novabro first" >&2; exit 1; }
[[ -f "${NNUNET_SSL_DIR}/pyproject.toml" ]] || { echo "Error: clone nnUNet master into ${NNUNET_SSL_DIR} first" >&2; exit 1; }
mkdir -p "${REPO_ROOT}/env" "${PIP_CACHE_DIR}"

if [[ ! -f "${OVERLAY}" ]]; then
  echo "Creating ${OVERLAY} from ${TEMPLATE}"
  gunzip -c "${TEMPLATE}" > "${OVERLAY}.partial"
  mv "${OVERLAY}.partial" "${OVERLAY}"
fi

echo "Installing into ${OVERLAY}  (SLURM_JOB_ID=${SLURM_JOB_ID:-unset}, host=$(hostname))"
echo "nnssl $(git -C "${NNSSL_DIR}" rev-parse --short HEAD)   nnUNet_ssl $(git -C "${NNUNET_SSL_DIR}" rev-parse --short HEAD)"

singularity exec --fakeroot --overlay "${OVERLAY}:rw" "${SIF}" /bin/bash -s <<'INNER'
set -eo pipefail   # no -u: conda activate.d scripts reference unset vars

if [[ ! -x /ext3/miniforge3/bin/conda ]]; then
  echo "Installing Miniforge into /ext3/miniforge3"
  wget -q -O /tmp/Miniforge3.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash /tmp/Miniforge3.sh -b -p /ext3/miniforge3
  rm -f /tmp/Miniforge3.sh
  # Same env.sh as the other overlays in env/ (NYU apptainer-with-conda recipe).
  printf '%s\n' '#!/bin/bash' 'unset -f which' 'source /ext3/miniforge3/etc/profile.d/conda.sh' \
    'export PATH=/ext3/miniforge3/bin:$PATH' 'export PYTHONPATH=/ext3/miniforge3/bin:$PATH' > /ext3/env.sh
fi

source /ext3/env.sh
if [[ ! -d /ext3/miniforge3/envs/nnssl ]]; then
  conda create -y -p /ext3/miniforge3/envs/nnssl python=3.12
fi
conda activate /ext3/miniforge3/envs/nnssl
echo "python=$(which python) $(python --version)"

# 1) torch + torchvision as a matched pair from the cu128 index (same pair as the retired env/nnunet.ext3;
#    nnU-Net excludes torch 2.9.*). Constraints keep every later install from moving them.
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
CONS=/tmp/nnssl_constraints.txt
printf '%s\n' 'torch==2.8.0' 'torchvision==0.23.0' 'timm<=1.0.16' 'zarr<3' > "${CONS}"

# 2) nnssl (MAE pre-training) and nnU-Net master (fine-tuning from nnssl checkpoints), both editable.
#    Compatible pins: both want dynamic-network-architectures <0.5; timm >=1.0 (nnU-Net) and <=1.0.16 (nnssl).
pip install -e "${NNSSL_DIR}" -c "${CONS}"
pip install -e "${NNUNET_SSL_DIR}" -c "${CONS}"

# 3) Extras for the converter / decoder / recon check.
pip install 'zarr>=2.18.3,<3' tifffile imagecodecs scikit-image scipy -c "${CONS}"
# 4) .h5j decoding (Janelia HDF5 + one H.265 stream per channel) for the 12-bit 20x re-decode (Option 1, 2026-11-29).
pip install av h5py -c "${CONS}"

pip check || true
cd /
python - <<'PY'
import os, torch, torchvision, timm, blosc2, SimpleITK, nnssl, nnunetv2, av, h5py
from importlib.metadata import version
print("torch", torch.__version__, "cuda", torch.version.cuda, "torchvision", torchvision.__version__, "timm", timm.__version__)
print("nnssl", os.path.dirname(nnssl.__file__))
print("nnunetv2", version("nnunetv2"), os.path.dirname(nnunetv2.__file__))
print("dynamic-network-architectures", version("dynamic-network-architectures"), "blosc2", blosc2.__version__)
from nnunetv2.utilities.find_objects import recursive_find_trainer_class_by_name as f
print("nnU-Net trainer lookup:", f("DynamicPretrainedTrainer_adam_150ep"))
from nnssl.utilities.find_class_by_name import recursive_find_python_class
from os.path import join
print("nnssl trainer lookup:", recursive_find_python_class(
    join(nnssl.__path__[0], "training", "nnsslTrainer"), "BaseMAETrainer", "nnssl.training.nnsslTrainer"))
PY
which nnssl_plan_and_preprocess nnssl_train nnUNetv2_plan_like_dynamic nnUNetv2_train_pretrained nnUNetv2_predict
df -h /ext3 | tail -1
echo "install done"
INNER
