#!/usr/bin/env python3
"""Rewrite zarr v2 arrays with larger chunks, in place and lossless, to cut the file count (quota).

For every <zarr>/<array> (e.g. volumes/raw):
  1. arrays already at the target chunks are skipped (so the tool is resumable);
  2. read the array, write <array>.rechunk_tmp with the new chunks (same dtype, compressor, filters, fill value,
     order, attrs), read it back and require exact equality;
  3. swap: <array> -> <array>.rechunk_old, tmp -> <array>, then delete the old copy.
Leftovers from an interrupted run are repaired first: a stale .rechunk_tmp is deleted; if <array> is missing but
.rechunk_old exists, the old copy is moved back; if both exist, the swap had finished and the old copy is deleted.
Target chunks are clipped to the array shape. Prints the file count before/after per zarr.

  python rechunk_zarr.py --glob 'datasets/flylight/himanshu_20x_2k/test/*.zarr' \
      --arrays volumes/raw volumes/raw_normalized --chunks 1 128 512 512 --workers 12
  python rechunk_zarr.py --glob 'metrics/nnunet/*/*/*/pred/*.zarr' --arrays volumes/pred_instance \
      --chunks 128 512 512 --workers 12
Needs zarr 2 + numcodecs (env/evaluate.ext3 or env/nnssl.ext3).
"""
import argparse
import glob
import os
import shutil
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import zarr


def n_files(path):
    return sum(len(fs) for _, _, fs in os.walk(path))


def repair(arr_dir):
    tmp, old = arr_dir + '.rechunk_tmp', arr_dir + '.rechunk_old'
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
    if os.path.isdir(old):
        if os.path.isdir(arr_dir):
            shutil.rmtree(old)            # swap had completed
        else:
            os.rename(old, arr_dir)       # roll back, then redo


def rechunk_array(arr_dir, chunks):
    repair(arr_dir)
    src = zarr.open_array(arr_dir, mode='r')
    if len(chunks) != src.ndim:
        raise ValueError(f'{arr_dir}: {src.ndim}-D array but {len(chunks)} chunk dims given')
    target = tuple(min(int(c), int(s)) for c, s in zip(chunks, src.shape))
    if tuple(src.chunks) == target:
        return 'skip'
    data = src[...]
    tmp, old = arr_dir + '.rechunk_tmp', arr_dir + '.rechunk_old'
    dst = zarr.open_array(tmp, mode='w', shape=src.shape, chunks=target, dtype=src.dtype,
                          compressor=src.compressor, filters=src.filters, fill_value=src.fill_value,
                          order=src.order)
    dst[...] = data
    dst.attrs.update(src.attrs.asdict())
    if not np.array_equal(zarr.open_array(tmp, mode='r')[...], data):
        shutil.rmtree(tmp)
        raise RuntimeError(f'{arr_dir}: verification failed, original kept')
    os.rename(arr_dir, old)
    os.rename(tmp, arr_dir)
    shutil.rmtree(old)
    return f'{tuple(src.chunks)}->{target}'


def do_zarr(job):
    zpath, arrays, chunks = job
    before = n_files(zpath)
    msgs = []
    for a in arrays:
        arr_dir = os.path.join(zpath, a)
        if not os.path.isdir(arr_dir) and not os.path.isdir(arr_dir + '.rechunk_old'):
            msgs.append(f'{a}: missing')
            continue
        msgs.append(f'{a}: {rechunk_array(arr_dir, chunks)}')
    return zpath, before, n_files(zpath), '; '.join(msgs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--glob', required=True, help='zarr roots (quoted glob)')
    p.add_argument('--arrays', nargs='+', required=True, help='array paths inside each zarr, e.g. volumes/raw')
    p.add_argument('--chunks', type=int, nargs='+', required=True)
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    zs = sorted(z for z in glob.glob(a.glob) if os.path.isdir(z))
    print(f'{len(zs)} zarrs, arrays {a.arrays}, target chunks {a.chunks}', flush=True)
    tot_b = tot_a = 0
    errors = 0
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(do_zarr, (z, a.arrays, a.chunks)): z for z in zs}
        for i, f in enumerate(futs, 1):
            try:
                z, b, af, msg = f.result()
                tot_b += b
                tot_a += af
                if i <= 5 or i % 100 == 0 or i == len(zs):
                    print(f'[{i}/{len(zs)}] {z}: files {b} -> {af} | {msg}', flush=True)
            except Exception as e:  # keep going; report at the end
                errors += 1
                print(f'ERROR {futs[f]}: {e}', flush=True)
    print(f'done: files {tot_b} -> {tot_a} ({tot_b - tot_a} fewer), errors {errors}', flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
