#!/usr/bin/env python3
"""Sanity check of an nnssl MAE checkpoint on FISBe val images (nnssl's own img_log is not wired up).

For each val image (z-scored by nnssl preprocessing; 1 MCFO channel, or all 3 for a 3-channel checkpoint such as
FISBeMAE3chTrainer: the channel count is read from the checkpoint's stem) it takes two crops of the training patch (--patch, default 160^3):
`bright` (centred on the brightest 32^3 block = neurons) and `center` (volume centre), masks 75 % of 16^3
blocks exactly like BaseMAETrainer, reconstructs, and reports MSE on the masked voxels against the trivial
predictor 0 (= the image mean after z-scoring):
  all  : every masked voxel (what the training loss sees; mostly background)
  fg   : masked voxels with intensity > --fg-z (neurite signal). A model that only learned the background
         has mse_fg ~ zero_fg there; a useful one is clearly below.
The mask hides the same blocks in every channel (as in training). For C > 1 the metrics pool all channels, the CSV
adds mse_fg / zero_fg per channel and the PNGs are RGB composites (channel k -> R, G, B, each scaled to its own
99.5th percentile of the input MIP).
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

STEM_KEY = "encoder.stem.convs.0.conv.weight"   # ResEnc-L first conv: (32, C_in, 3, 3, 3)


def crop_at(vol, center, ps):
    """vol (C, Z, Y, X) -> (C, *ps) crop around center (clipped to the volume), and its lower corner."""
    lo = [int(np.clip(c - p // 2, 0, s - p)) for c, p, s in zip(center, ps, vol.shape[1:])]
    return vol[:, lo[0]:lo[0] + ps[0], lo[1]:lo[1] + ps[1], lo[2]:lo[2] + ps[2]], lo


def mip_image(mip, vmax):
    """(C, Y, X) Z-MIP -> what imshow gets: (Y, X) for C = 1, RGB (Y, X, 3) in [0, 1] for C = 3."""
    if mip.shape[0] == 1:
        return mip[0]
    return np.clip(np.moveaxis(mip / np.asarray(vmax)[:, None, None], 0, -1), 0, 1)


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
    sd = {k.replace("_orig_mod.", ""): v for k, v in ck["network_weights"].items()}
    n_ch = int(sd[STEM_KEY].shape[1])
    assert n_ch in (1, 3), f"unexpected input channel count {n_ch}"
    net = get_res_enc_l(n_ch, n_ch, deep_supervision=False)
    net.load_state_dict(sd)
    net.to(dev).eval()
    print(f"ckpt {a.ckpt}: trainer {ck.get('trainer_name')} epoch {ck.get('current_epoch')} channels {n_ch}")

    val_cases = [s.split("__")[-1] for s in json.load(open(a.splits))["val"]]
    files = sorted(f for f in Path(a.data_dir).rglob("*.b2nd") if any(c in f.name for c in val_cases))
    files = files[: a.max_images]
    assert files, f"no val .b2nd under {a.data_dir} for {val_cases}"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for f in files:
        vol = np.asarray(blosc2.open(urlpath=str(f), mode="r")[:]).astype(np.float32)
        vol = vol[None] if vol.ndim == 3 else vol   # -> (C, Z, Y, X)
        assert vol.shape[0] == n_ch, f"{f.name}: {vol.shape[0]} channels, checkpoint expects {n_ch}"
        if any(s < p for s, p in zip(vol.shape[1:], ps)):
            print(f'skip {f.stem}: shape {vol.shape[1:]} smaller than patch {ps}')
            continue
        for tag, c in (("bright", brightest_center(vol.max(0))), ("center", [s // 2 for s in vol.shape[1:]])):
            x, lo = crop_at(vol, c, ps)
            xt = torch.from_numpy(np.ascontiguousarray(x))[None].to(dev)   # (1, C, Z, Y, X)
            m = BaseMAETrainer.mask_creation(1, ps, 0.75).to(dev)          # (1, 1, ...): same blocks in every channel
            m = m.repeat_interleave(16, 2).repeat_interleave(16, 3).repeat_interleave(16, 4)
            with torch.no_grad(), torch.autocast(dev.type, enabled=dev.type == "cuda"):
                y = net(xt * m).float()
            hid = (m == 0).expand_as(xt)
            fg = hid & (xt > a.fg_z)
            r = dict(image=f.stem, crop=tag, lo=" ".join(map(str, lo)),
                     mse_all=float(((y - xt) ** 2)[hid].mean()), zero_all=float((xt ** 2)[hid].mean()),
                     n_fg=int(fg.sum()),
                     mse_fg=float(((y - xt) ** 2)[fg].mean()) if fg.any() else float("nan"),
                     zero_fg=float((xt ** 2)[fg].mean()) if fg.any() else float("nan"))
            if n_ch > 1:
                for k in range(n_ch):
                    fk = fg[:, k]
                    r[f"mse_fg_c{k}"] = float(((y - xt)[:, k] ** 2)[fk].mean()) if fk.any() else float("nan")
                    r[f"zero_fg_c{k}"] = float((xt[:, k] ** 2)[fk].mean()) if fk.any() else float("nan")
            rows.append(r)
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()), flush=True)

            ims = [x, (xt * m)[0].cpu().numpy(), y[0].cpu().numpy()]          # each (C, Z, Y, X)
            vmax = [float(np.percentile(x[k].max(0), 99.5)) for k in range(n_ch)]
            fig, ax = plt.subplots(1, 3, figsize=(12, 4.3))
            for axi, im, t in zip(ax, ims, ("input", "masked input (75%)", "reconstruction")):
                if n_ch == 1:
                    axi.imshow(mip_image(im.max(1), vmax), cmap="gray", vmin=0, vmax=vmax[0])
                else:
                    axi.imshow(mip_image(im.max(1), vmax))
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
