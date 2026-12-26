#!/usr/bin/env python
"""Prediction-only zarr -> nnU-Net input folder (Tiff3DIO), for datasets without GT (e.g. Himanshu MCFO).

Writes <out>/<case>_000{0,1,2}.tif (the channels of --array, default volumes/raw, in the array's dtype, zlib)
+ <case>.json with the spacing in image-axis order (ZYX). nnU-Net reads that spacing, resamples to the model's 0.44 um grid internally and
writes probabilities back on the input grid, so native (non-0.44) volumes need no separate resampling.

Spacing (pick one):
  --spacing Z Y X        fixed for every case, e.g. 0.44 0.44 0.44 for FISBe-grid sets (himanshu_r044)
  --spacing-attr NAME    per case from the zarr root attr NAME, stored X Y Z (e.g. voxel_size_um of the
                         himanshu / himanshu_20x zarrs) and reversed here to Z Y X
A missing sidecar makes Tiff3DIO assume spacing (1,1,1), so every case gets one, written last as the
done-marker.

Array: --array volumes/raw_normalized for sets stored standardized only (flylight-mcfo write_raw: false, e.g. the
uint8 z-score of mcfo40x_z8_5k). Models that z-score each image themselves (nnU-Net ZScoreNormalization) see the
same input from any linear encoding of it. Unlike fisbe_to_nnunet.py this writes no dataset.json / labels / splits.

Usage (inside env/nnssl.ext3, see sbatch/nnunet/nnunet_convert_infer_sbatch.sh):
  python nnunet_work_folder/zarr_to_nnunet_infer.py --zarr-dir datasets/flylight/himanshu_20x/test \
      --out datasets/derived/nnUNet_raw/infer_himanshu_20x/imagesTs --spacing-attr voxel_size_um --workers 8
"""
import argparse
import glob
import json
import os
from multiprocessing import Pool

import tifffile
import zarr


def case_spacing(g, a):
    if a.spacing:
        return [float(s) for s in a.spacing]
    xyz = g.attrs.get(a.spacing_attr)
    assert xyz is not None and len(xyz) == 3 and all(float(v) > 0 for v in xyz), \
        f'bad/missing attr {a.spacing_attr}={xyz}'
    return [float(v) for v in xyz[::-1]]  # XYZ -> ZYX


def convert_case(job):
    zpath, a = job
    name = os.path.basename(zpath)[:-len('.zarr')]
    sidecar = os.path.join(a.out, f'{name}.json')
    if not a.overwrite and os.path.isfile(sidecar):
        return name, 'skipped', None, None
    g = zarr.open(zpath, mode='r')
    raw = g[a.array]
    assert raw.ndim == 4 and raw.shape[0] == 3, (name, raw.shape)
    spacing = case_spacing(g, a)
    for ch in range(3):  # one channel at a time: 63x volumes are up to 1.8 Gvox per channel
        r = raw[ch]
        tifffile.imwrite(os.path.join(a.out, f'{name}_{ch:04d}.tif'), r, compression='zlib',
                         photometric='minisblack', bigtiff=r.nbytes > 2 ** 31)  # Z pages, never RGB
        del r
    with open(sidecar, 'w') as fh:
        json.dump({'spacing': spacing}, fh)
    return name, 'written', tuple(raw.shape[1:]), spacing


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--zarr-dir', required=True, help='folder of <case>.zarr with a [3,Z,Y,X] image array')
    p.add_argument('--array', default='volumes/raw',
                   help='image array inside each zarr (default volumes/raw; e.g. volumes/raw_normalized)')
    p.add_argument('--out', required=True, help='nnU-Net input folder (e.g. $nnUNet_raw/infer_<name>/imagesTs)')
    sp = p.add_mutually_exclusive_group(required=True)
    sp.add_argument('--spacing', type=float, nargs=3, metavar=('Z', 'Y', 'X'))
    sp.add_argument('--spacing-attr', help='zarr root attr holding X Y Z voxel size in um')
    p.add_argument('--cases', default=None, help='comma-separated case names (default: all)')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args()

    zs = sorted(glob.glob(os.path.join(a.zarr_dir, '*.zarr')))
    if a.cases:
        keep = set(a.cases.split(','))
        zs = [z for z in zs if os.path.basename(z)[:-5] in keep]
    assert zs, f'no zarrs selected under {a.zarr_dir}'
    os.makedirs(a.out, exist_ok=True)
    with Pool(a.workers) as pool:
        for name, status, shape, spacing in pool.imap_unordered(convert_case, [(z, a) for z in zs]):
            print(f'{name}: {status} shape={shape} spacing_zyx={spacing}', flush=True)

    # Pre-flight: every case has 3 channel tifs + a sidecar.
    names = [os.path.basename(z)[:-5] for z in zs]
    for n in names:
        for ch in range(3):
            assert os.path.isfile(os.path.join(a.out, f'{n}_{ch:04d}.tif')), f'missing {n}_{ch:04d}.tif'
        assert os.path.isfile(os.path.join(a.out, f'{n}.json')), f'missing sidecar {n}.json'
    print(f'OK: {len(names)} cases in {a.out}')


if __name__ == '__main__':
    main()
