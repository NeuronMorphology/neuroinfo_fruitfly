#!/bin/bash
#SBATCH --job-name=nnssl-f16check
#SBATCH --account=torch_pr_61_tandon_priority
#SBATCH --partition=cs
#SBATCH --cpus-per-task=32
#SBATCH --mem=200g
#SBATCH --time=2:00:00
#SBATCH --output=sbatch/nnssl/logs/%x-%j.out
#SBATCH --error=sbatch/nnssl/logs/%x-%j.err

# CPU check of the float16 copy of Dataset603 (`median_f16`, made by nnssl_f16_convert_sbatch.sh), 2026-12-03.
# No GPU needed: loaders hand the network float32 either way, so autocast / torch.compile do not see the change.
#  1) recon check of the Option 1 MAE (FISBeMAE20xCurTrainer_160ep, trained on float32 `median`) on the float32 and
#     the float16 copy of the same val images, same seed: the metrics must agree
#  2) nnsslDataLoader3D on both copies with the same seeds: identical crops, float16 batch == float32 batch rounded
#  3) FISBeMAETrainer on median_f16 (CPU): on_train_start, one augmented train batch + train_step, one val_step,
#     save_checkpoint, its adaptation plan reloads (storage_dtype inside). Output in node-local tmp, discarded.
# Submit from repo root (after the conversion):  sbatch sbatch/nnssl/nnssl_f16_check_sbatch.sh
# RECON=0 skips 1) (~13 min; 2+3 take ~2 min).

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the repo root}"
cd "${REPO_ROOT}"
export SSL_DATASET_ID=603 SSL_DATASET_NAME=Dataset603_FISBeMAE20x12b SSL_CONFIG="${SSL_CONFIG:-median_f16}"
REF_CONFIG="${REF_CONFIG:-median}"
source sbatch/nnssl/nnssl_common.sh
NT="${SLURM_CPUS_PER_TASK:-8}"
SSL_PP="${nnssl_preprocessed}/${SSL_DATASET_NAME}"
REF_TR=FISBeMAE20xCurTrainer_160ep
REF_CKPT="${SSL_RESULTS_PERSIST}/${SSL_DATASET_NAME}/${REF_TR}__${SSL_PLANS}__${REF_CONFIG}/fold_all/checkpoint_final.pth"
CHECK_DIR="${SSL_RESULTS_PERSIST}/${SSL_DATASET_NAME}/f16_storage_check"
[[ -f "${REF_CKPT}" ]] || { echo "Error: ${REF_CKPT} missing" >&2; exit 1; }
[[ -f "${SSL_PP}/pretrain_data__${SSL_CONFIG}.json" ]] || { echo "Error: ${SSL_CONFIG} not converted" >&2; exit 1; }

if [[ "${RECON:-1}" == 1 ]]; then
echo "=== 1) recon check ${REF_TR} on ${REF_CONFIG} vs ${SSL_CONFIG} (CPU, ${NT} threads) $(date) ==="
for cfg in "${REF_CONFIG}" "${SSL_CONFIG}"; do
  nnssl_exec "OMP_NUM_THREADS=${NT} python -u nnssl_work_folder/mae_recon_check.py --ckpt '${REF_CKPT}' \
    --data-dir '${SSL_PP}/${SSL_PLANS}_${cfg}' --splits '${SSL_PP}/splits_final.json' \
    --out '${CHECK_DIR}/recon_${cfg}' --max-images 6 --seed 0"
done
nnssl_exec "python - <<'PY'
import csv
rows = {c: list(csv.DictReader(open(f'${CHECK_DIR}/recon_{c}/recon_metrics.csv'))) for c in ('${REF_CONFIG}', '${SSL_CONFIG}')}
a, b = rows['${REF_CONFIG}'], rows['${SSL_CONFIG}']
assert len(a) == len(b) and a, (len(a), len(b))
assert [(r['image'], r['crop'], r['lo']) for r in a] == [(r['image'], r['crop'], r['lo']) for r in b], 'different crops'
def isnum(s):
    try:
        return float(s) == float(s)   # False for nan
    except ValueError:
        return False
for k in [k for k in a[0] if all(isnum(r[k]) for r in a + b)]:
    x = [float(r[k]) for r in a]; y = [float(r[k]) for r in b]
    print(f'{k:12s} float32 mean {sum(x) / len(x):.5f}  float16 mean {sum(y) / len(y):.5f}  '
          f'max |diff| {max(abs(p - q) for p, q in zip(x, y)):.2e}')
ra = [float(r['mse_fg']) / float(r['zero_fg']) for r in a if isnum(r['zero_fg'])]
rb = [float(r['mse_fg']) / float(r['zero_fg']) for r in b if isnum(r['zero_fg'])]
print(f'mean mse_fg/zero_fg over {len(ra)} crops: float32 {sum(ra) / len(ra):.4f}  float16 {sum(rb) / len(rb):.4f}')
PY"
fi

echo "=== 2+3) loaders + trainer on ${SSL_CONFIG} (CPU) $(date) ==="
export nnssl_results="${NN_TMP}/nnssl_results"   # throwaway trainer output
nnssl_exec "OMP_NUM_THREADS=${NT} nnUNet_n_proc_DA=0 python - <<'PY'
import os
import numpy as np
import torch
from nnssl.adaptation_planning.adaptation_plan import AdaptationPlan
from nnssl.run.run_training import get_trainer_from_args

REF, NEW = '${REF_CONFIG}', '${SSL_CONFIG}'
def trainer(cfg):
    return get_trainer_from_args('${SSL_DATASET_ID}', cfg, 'all', 'FISBeMAETrainer', '${SSL_PLANS}', device=torch.device('cpu'))

# 2) same seeds -> same images and crops from both copies
batches = {}
for cfg in (REF, NEW):
    t = trainer(cfg)
    t._set_batch_size()
    dl_tr, dl_val = t.get_plain_dataloaders(tuple(t.config_plan.patch_size))
    out = []
    for dl in (dl_tr, dl_val):
        np.random.seed(0)
        out += [dl.generate_train_batch() for _ in range(3)]
    batches[cfg] = out
for b32, b16 in zip(batches[REF], batches[NEW]):
    assert list(b32['keys']) == list(b16['keys']), (b32['keys'], b16['keys'])
    x32, x16 = b32['data'], b16['data']
    assert x32.dtype == np.float32 and x16.dtype == np.float32, (x32.dtype, x16.dtype)
    assert np.array_equal(x16, x32.astype(np.float16).astype(np.float32)), 'float16 batch != rounded float32 batch'
    err = np.abs(x16 - x32)
    print(f'  {list(b16[\"keys\"])} {x16.shape} max |err| {err.max():.4f} z, RMS {np.sqrt((err ** 2).mean()):.1e} z, '
          f'max |z| {np.abs(x32).max():.1f}')
print('loader batches: float32, identical crops, float16 = rounded float32: OK')

# 3) trainer end to end on the float16 copy
t = trainer(NEW)
t.on_train_start()
print('trainer:', type(t).__name__, 'config', t.configuration_name, t.config_plan.data_identifier, t.config_plan.storage_dtype,
      'batch', t.batch_size, 'patch', t.config_plan.patch_size)
b = next(t.dataloader_train)
x = b['data']
print('augmented train batch:', type(x).__name__, x.dtype, tuple(x.shape), f'mean {x.mean():.3f} std {x.std():.3f}')
assert x.dtype == torch.float32
l_tr = float(t.train_step(b)['loss'])
l_val = float(t.validation_step(next(t.dataloader_val))['loss'])
print(f'train_step loss {l_tr:.4f}  validation_step loss {l_val:.4f}')
assert np.isfinite(l_tr) and np.isfinite(l_val)
# what on_train_end saves; on_train_end itself then calls dataloader._finish(), which the SingleThreadedAugmenter
# of nnUNet_n_proc_DA=0 does not have (stock nnssl, unrelated to the dtype)
t.save_checkpoint(os.path.join(t.output_folder, 'checkpoint_final.pth'))
ck = torch.load(os.path.join(t.output_folder, 'checkpoint_final.pth'), map_location='cpu', weights_only=False)
ap = AdaptationPlan.from_dict(ck['nnssl_adaptation_plan'])
print('checkpoint adaptation plan:', {k: (v.data_identifier, v.storage_dtype) for k, v in ap.pretrain_plan.configurations.items()})
PY"
echo "=== done $(date) ==="
