#!/usr/bin/env python
"""GT ceilings of the FISBe score: oracle "predictions" built from the GT itself, scored with score_fisbe.py.

For every <case>.zarr in --gt-dir (volumes/gt_instances [N,Z,Y,X], one instance per channel):
  --flat-out DIR : DIR/<case>.zarr  volumes/pred_instance  uint32 [Z,Y,X], the GT collapsed to one label per voxel
                   (channel i -> label i+1; a voxel in >= 2 instances goes to the smallest of them). Ceiling of any
                   method that writes a single label map (nnU-Net / BiaPy decoders, PPP vote_instances).
  --npz-out DIR  : DIR/<case>.npz  'probabilities' = 0/1 float16 [neuron, contact, overlap], the region targets of
                   fisbe_to_nnunet.build_label(--contact-radius r), i.e. what a perfect nnU-Net would output.
                   decode_instances.py on these gives the decode ceiling. Same as make_oracle_npz.py on labelsTr, but
                   straight from the GT, so it also works for test (no labelsTr there).
The GT itself needs no file: score_fisbe.py --pred-dir <gt-dir> --pred-key volumes/gt_instances.
Driver: sbatch/nnunet/nnunet_gt_oracle_sbatch.sh. Runs in env/evaluate.ext3 (numpy, scipy, zarr 2):
  python nnunet_work_folder/gt_oracle.py --gt-dir datasets/fisbe/completely/val \
      --flat-out metrics/oracle/val/flat/pred --npz-out metrics/oracle/val/npz_r1 --contact-radius 1 --workers 4
"""
import argparse
import glob
import os
from multiprocessing import Pool

import numpy as np
import zarr

from fisbe_to_nnunet import build_label

GT_KEY = 'volumes/gt_instances'


def flatten_instances(gt):
    """[N,Z,Y,X] instance stack (nonzero = member) -> uint32 [Z,Y,X], channel i -> label i+1.
    A voxel in several instances gets the smallest one (fewest voxels; ties -> lower channel)."""
    fg = [np.asarray(gt[i]) > 0 for i in range(gt.shape[0])]
    sizes = [int(m.sum()) for m in fg]
    out = np.zeros(gt.shape[1:], np.uint32)
    for i in sorted(range(len(fg)), key=lambda i: (-sizes[i], -i)):  # largest first; smaller ones paint over
        out[fg[i]] = i + 1
    return out


def oracle_probs(lab):
    """Region label map (0 bg, 1 neuron, 2 contact, 3 overlap) -> 0/1 float16 [neuron, contact, overlap]."""
    return np.stack([lab >= 1, lab >= 2, lab == 3]).astype(np.float16)


def write_labels(out_z, lab, attrs):
    """Same layout and chunks as decode_instances.py: <out_z>/volumes/pred_instance."""
    g = zarr.open_group(out_z, mode='w')
    chunks = tuple(min(c, s) for c, s in zip((128, 512, 512), lab.shape))
    ds = g.require_group('volumes').create_dataset('pred_instance', data=lab, chunks=chunks, overwrite=True)
    ds.attrs.update(attrs)


def run_case(job):
    z, a = job
    case = os.path.basename(z)[:-len('.zarr')]
    gt = zarr.open(z, mode='r')[GT_KEY]
    msg = [case, f'n_inst={gt.shape[0]}']
    if a.flat_out:
        flat = flatten_instances(gt)
        write_labels(os.path.join(a.flat_out, case + '.zarr'), flat,
                     {'oracle': 'flat_gt', 'overlap_rule': 'smallest instance wins',
                      'source_gt': os.path.abspath(z)})
        msg.append(f'flat_labels={len(np.unique(flat)) - 1}')
    if a.npz_out:
        p = oracle_probs(build_label(gt, (slice(None),) * 3, a.contact_radius))
        np.savez_compressed(os.path.join(a.npz_out, case + '.npz'), probabilities=p)
        msg.append(f'r{a.contact_radius} voxels neuron/contact/overlap={[int(x.sum()) for x in p.astype(bool)]}')
    return ' '.join(msg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gt-dir', required=True, help='folder of <case>.zarr with volumes/gt_instances')
    ap.add_argument('--flat-out', default=None)
    ap.add_argument('--npz-out', default=None)
    ap.add_argument('--contact-radius', type=int, default=1, help='as fisbe_to_nnunet.py (501: 1, 502: 2)')
    ap.add_argument('--workers', type=int, default=1)
    a = ap.parse_args()
    assert a.flat_out or a.npz_out, 'nothing to do: give --flat-out and/or --npz-out'
    assert a.contact_radius >= 1
    cases = sorted(glob.glob(os.path.join(a.gt_dir, '*.zarr')))
    assert cases, f'no .zarr in {a.gt_dir}'
    for d in (a.flat_out, a.npz_out):
        if d:
            os.makedirs(d, exist_ok=True)
    with Pool(min(a.workers, len(cases))) as pool:
        for line in pool.imap_unordered(run_case, [(z, a) for z in cases]):
            print(line, flush=True)


if __name__ == '__main__':
    main()
