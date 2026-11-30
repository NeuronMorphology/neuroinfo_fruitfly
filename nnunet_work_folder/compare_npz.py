#!/usr/bin/env python
"""Compare nnU-Net region probabilities of two prediction folders case by case.

Use: check that two nnU-Net builds (e.g. v2.8.1 vs master) give the same predictions for the same checkpoint.
Reads <dir>/<case>.npz 'probabilities' = [p_neuron, p_contact, p_overlap] (see decode_instances.py) from both
folders and reports per case and region:
  max_abs / mean_abs : |a - b| over all voxels
  flip@t             : share of voxels where (p > t) differs, for each --thresholds t (0.3 = the frozen cc decode)
  fg_a@t             : share of voxels with p > t in folder A (for scale)
Writes --out CSV (one row per case x region) and prints a summary. Runs in env/evaluate.ext3 (numpy only).

  python nnunet_work_folder/compare_npz.py --a metrics/nnunet/fisbe501_resencL_f0/test/nnunet_out_final \
      --b metrics/nnunet/fisbe501_resencL_f0_masterpred/test/nnunet_out_final --out <dir>/compare_npz.csv
"""
import argparse
import csv
import glob
import os

import numpy as np

REGIONS = ('neuron', 'contact', 'overlap')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True, help='reference folder of <case>.npz')
    ap.add_argument('--b', required=True, help='folder to compare against --a')
    ap.add_argument('--out', required=True, help='output CSV')
    ap.add_argument('--thresholds', type=float, nargs='+', default=[0.3, 0.5])
    a = ap.parse_args()

    cases = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(a.a, '*.npz')))
    missing = [c for c in cases if not os.path.isfile(os.path.join(a.b, c + '.npz'))]
    assert cases and not missing, f'cases in A: {len(cases)}, missing in B: {missing}'
    rows = []
    for c in cases:
        pa = np.load(os.path.join(a.a, c + '.npz'))['probabilities']
        pb = np.load(os.path.join(a.b, c + '.npz'))['probabilities']
        assert pa.shape == pb.shape, f'{c}: shape {pa.shape} vs {pb.shape}'
        for r in range(pa.shape[0]):
            xa, xb = pa[r].astype(np.float32), pb[r].astype(np.float32)
            d = np.abs(xa - xb)
            row = {'case': c, 'region': REGIONS[r] if r < len(REGIONS) else str(r),
                   'max_abs': float(d.max()), 'mean_abs': float(d.mean())}
            for t in a.thresholds:
                ma, mb = xa > t, xb > t
                row[f'flip@{t:g}'] = float(np.mean(ma != mb))
                row[f'fg_a@{t:g}'] = float(np.mean(ma))
            rows.append(row)
            print(' '.join(f'{k}={v:.3g}' if isinstance(v, float) else f'{k}={v}' for k, v in row.items()),
                  flush=True)
        del pa, pb
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'\n{len(cases)} cases -> {a.out}')
    for reg in REGIONS:
        rr = [r for r in rows if r['region'] == reg]
        if rr:
            flips = ' '.join(f"flip@{t:g} max {max(r[f'flip@{t:g}'] for r in rr):.2e}" for t in a.thresholds)
            print(f"{reg:8s} max_abs {max(r['max_abs'] for r in rr):.3e}  "
                  f"mean_abs {np.mean([r['mean_abs'] for r in rr]):.3e}  {flips}")


if __name__ == '__main__':
    main()
