#!/usr/bin/env python3
"""Sanity check of an nnssl MAE checkpoint on FISBe val images (nnssl's own img_log is not wired up).

For each val image (single MCFO channel, z-scored by nnssl preprocessing) it takes two crops of the training patch (--patch, default 160^3):
`bright` (centred on the brightest 32^3 block = neurons) and `center` (volume centre), masks 75 % of 16^3
blocks exactly like BaseMAETrainer, reconstructs, and reports MSE on the masked voxels against the trivial
predictor 0 (= the image mean after z-scoring):
  all  : every masked voxel (what the training loss sees; mostly background)
  fg   : masked voxels with intensity > --fg-z (neurite signal). A model that only learned the background
         has mse_fg ~ zero_fg there; a useful one is clearly below.
Writes <out>/recon_metrics.csv and <out>/<image>_<crop>.png (Z-MIPs: input / masked input / reconstruction).
"""
import argparse
import csv
import json
from pathlib import Path

import blosc2
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nnssl.architectures.architecture_registry import get_res_enc_l
from nnssl.training.nnsslTrainer.masked_image_modeling.BaseMAETrainer import BaseMAETrainer

def crop_at(vol, center, ps):
    lo = [int(np.clip(c - p // 2, 0, s - p)) for c, p, s in zip(center, ps, vol.shape)]
    return vol[lo[0]:lo[0] + ps[0], lo[1]:lo[1] + ps[1], lo[2]:lo[2] + ps[2]], lo


def brightest_center(vol, block=32):
    t = torch.from_numpy(np.ascontiguousarray(vol))[None, None].float()
    m = F.avg_pool3d(t, block, stride=block // 2)[0, 0]
    idx = np.unravel_index(int(torch.argmax(m)), m.shape)
    return [i * (block // 2) + block // 2 for i in idx]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data-dir", required=True, help="nnssl preprocessed config folder, e.g. .../nnsslPlans_noresample")
    p.add_argument("--splits", required=True, help="nnssl splits_final.json (val subjects are used)")
    p.add_argument("--out", required=True)
    p.add_argument("--max-images", type=int, default=6)
    p.add_argument("--fg-z", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--patch", type=int, nargs=3, default=[160, 160, 160], help="Z Y X crop = the MAE training patch")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    ps = tuple(a.patch)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    net = get_res_enc_l(1, 1, deep_supervision=False)
    net.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in ck["network_weights"].items()})
    net.to(dev).eval()
    print(f"ckpt {a.ckpt}: trainer {ck.get('trainer_name')} epoch {ck.get('current_epoch')}")

    val_cases = [s.split("__")[-1] for s in json.load(open(a.splits))["val"]]
    files = sorted(f for f in Path(a.data_dir).rglob("*.b2nd") if any(c in f.name for c in val_cases))
    files = files[: a.max_images]
    assert files, f"no val .b2nd under {a.data_dir} for {val_cases}"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for f in files:
        vol = np.asarray(blosc2.open(urlpath=str(f), mode="r")[:]).astype(np.float32)
        vol = vol[0] if vol.ndim == 4 else vol   # (C=1, Z, Y, X) -> (Z, Y, X)
        if any(s < p for s, p in zip(vol.shape, ps)):
            print(f'skip {f.stem}: shape {vol.shape} smaller than patch {ps}')
            continue
        for tag, c in (("bright", brightest_center(vol)), ("center", [s // 2 for s in vol.shape])):
            x, lo = crop_at(vol, c, ps)
            xt = torch.from_numpy(np.ascontiguousarray(x))[None, None].to(dev)
            m = BaseMAETrainer.mask_creation(1, ps, 0.75).to(dev)
            m = m.repeat_interleave(16, 2).repeat_interleave(16, 3).repeat_interleave(16, 4)
            with torch.no_grad(), torch.autocast(dev.type, enabled=dev.type == "cuda"):
                y = net(xt * m).float()
            hid = m == 0
            fg = hid & (xt > a.fg_z)
            r = dict(image=f.stem, crop=tag, lo=" ".join(map(str, lo)),
                     mse_all=float(((y - xt) ** 2)[hid].mean()), zero_all=float((xt ** 2)[hid].mean()),
                     n_fg=int(fg.sum()),
                     mse_fg=float(((y - xt) ** 2)[fg].mean()) if fg.any() else float("nan"),
                     zero_fg=float((xt ** 2)[fg].mean()) if fg.any() else float("nan"))
            rows.append(r)
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()), flush=True)

            ims = [x, (xt * m)[0, 0].cpu().numpy(), y[0, 0].cpu().numpy()]
            vmax = float(np.percentile(x.max(0), 99.5))
            fig, ax = plt.subplots(1, 3, figsize=(12, 4.3))
            for axi, im, t in zip(ax, ims, ("input", "masked input (75%)", "reconstruction")):
                axi.imshow(im.max(0), cmap="gray", vmin=0, vmax=vmax)
                axi.set_title(t)
                axi.axis("off")
            fig.suptitle(f"{f.stem} {tag} crop @ {lo}  mse_fg {r['mse_fg']:.3g} vs zero {r['zero_fg']:.3g}")
            fig.tight_layout()
            fig.savefig(out / f"{f.stem}_{tag}.png", dpi=80)
            plt.close(fig)

    with open(out / "recon_metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fgr = [r["mse_fg"] / r["zero_fg"] for r in rows if r["n_fg"] > 0]
    print(f"mean mse_fg/zero_fg over {len(fgr)} crops: {np.mean(fgr):.3f}  (1.0 = no better than predicting 0)")


if __name__ == "__main__":
    main()
