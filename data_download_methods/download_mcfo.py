#!/usr/bin/env python3
"""Download split lines' own MCFO .h5j stacks from the public FlyLight S3 bucket.

For each line in ``--lines`` the script:
  1. finds every release folder that holds the line (a line sits in 3-4 releases);
  2. syncs the folders' ``*metadata.json`` to ``<out>/<release>/<SS>/``;
  3. picks merged MCFO images matching objective / sex / area / slide_code with at
     least ``--min-signal-channels`` (3) signal channels whose requested stack file
     exists on S3, sorted by (release, slide_code, image id), first ``--per-line`` per line;
  4. writes ``--manifest`` (TSV, one row per line; ``status`` = selected | over_limit |
     no_match | no_mcfo | not_found) and downloads the selected stacks to ``<out>/<s3 key>``.
     Files already on disk with the S3 size are kept. ``--max-selected N`` keeps the first
     N lines with a match (in ``--lines`` order); later matching lines are ``over_limit``.

Other modes:
  * ``--balance-area``: for lines whose area is ``any``, pick from the area (brain / vnc) with
    fewer selected lines so far (ties: brain), else from the other area. Without it, the first
    image by (release, slide_code, id) wins, which is nearly always the brain image.
  * ``--offline``: no metadata download. Read the metadata a previous run left under ``--out``
    and list on S3 only the folders that hold a candidate (objective + signal channels match),
    so stack keys and sizes are exactly what an online scan would see.
  * ``--from-manifest M``: no selection. Download the ``selected`` rows of manifest M
    (``--limit N``: only the first N), e.g. after a ``--dry-run``.

``--lines`` format (``#`` comments; optional header ``ss sex area slide_code``)::

    SS00043  f  brain  20130412_19_F3     # sex/area/slide_code per line; blank = any
    SS31997                               # bare line name: the --sex/--area defaults

Stacks (``--stack``): ``unaligned`` (native sampling, default), ``gendered``
(JRC2018_FEMALE/MALE aligned), ``unisex`` (JRC2018_Unisex_20x_HR aligned).

S3 metadata facts this relies on:
  * releases with ``<SS>.metadata.json`` list all images; others only have
    per-image ``*-metadata.json`` (no ``imaging_project``/``id``: MCFO is detected
    by the effector ``hsPESTOPT...``, the id comes from the file name);
  * a merged sample record has the stack keys; 63x tile records (LSM only) do not;
  * some Omnibus Broad folders hold metadata only (no stacks) -> no_match.

Runs on the host (python3 + aws CLI, anonymous access). Example (repo root)::

    python3 data_download_methods/download_mcfo.py --objective 20x --dry-run \\
        --lines data_download_methods/himanshu_lines.tsv \\
        --manifest downloads/mcfo_manifest_20x.tsv
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import unquote

BUCKET = "janelia-flylight-imagery"
STACK_KEYS = {
    "unaligned": "unaligned_stack",
    "gendered": "aligned_jrc2018_gender_stack",
    "unisex": "aligned_jrc2018_unisex_hr_stack",
}
MCFO_EFFECTOR = re.compile(r"hsPESTOPT|MCFO", re.I)
MANIFEST_COLS = [
    "ss", "status", "release", "image_id", "slide_code", "sex", "objective",
    "area", "tile", "effector", "channel_spec", "dimensions", "voxel_size",
    "stack", "s3_keys", "bytes", "note",
]

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


def aws(*args: str) -> str:
    return subprocess.run(["aws", *args, "--no-sign-request"], check=True,
                          capture_output=True, text=True).stdout


def s3_ls(prefix: str) -> tuple[list[str], dict[str, int]]:
    """(sub-folder names, {file name: bytes}) directly under ``prefix``."""
    dirs, files = [], {}
    for line in aws("s3", "ls", f"s3://{BUCKET}/{prefix}").splitlines():
        line = line.rstrip("\r")
        if line.strip().startswith("PRE "):
            dirs.append(line.strip()[4:].rstrip("/"))
            continue
        parts = line.split(None, 3)
        if len(parts) == 4 and parts[2].isdigit():
            files[parts[3]] = int(parts[2])
    return dirs, files


def hr(n: int) -> str:
    for unit, div in (("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)):
        if n >= div:
            return f"{n / div:.1f} {unit}"
    return f"{n} B"


def fname(value) -> str:
    """File name from a full https URL (line-level JSON) or bare name (per-image JSON)."""
    return unquote(str(value).rsplit("/", 1)[-1]) if value else ""


def read_lines(path: Path, sex: str, area: str) -> list[dict]:
    wanted = []
    for raw in path.read_text().splitlines():
        cols = raw.split("#", 1)[0].split()
        if not cols or cols[0].lower() == "ss":
            continue
        cols += [""] * (4 - len(cols))
        wanted.append({"ss": cols[0], "sex": (cols[1] or sex).lower(),
                       "area": (cols[2] or area).lower(), "slide_code": cols[3]})
    seen = set()
    return [w for w in wanted if not (w["ss"] in seen or seen.add(w["ss"]))]


def load_images(folder: Path, ss: str) -> list[dict]:
    """Image records of one release folder: line-level JSON if present, else per-image JSONs."""
    line_json = folder / f"{ss}.metadata.json"
    if line_json.is_file():
        return [dict(im) for imgs in json.loads(line_json.read_text()).values() for im in (imgs or [])]
    images = []
    for p in sorted(folder.glob("*-metadata.json")):
        try:
            im = json.loads(p.read_text())
        except ValueError as e:
            print(f"  warn: skip {p}: {e}", file=sys.stderr)
            continue
        m = re.search(r"-(\d+)-metadata\.json$", p.name)
        if m:
            im.setdefault("id", int(m.group(1)))
        images.append(im)
    return images


def is_mcfo(im: dict) -> bool:
    proj = str(im.get("imaging_project") or "").strip().lower()
    return proj == "mcfo" if proj else bool(MCFO_EFFECTOR.search(str(im.get("effector") or "")))


def fetch_metadata(prefix: str, ss: str, listing: dict[str, int], out: Path) -> None:
    """Copy the folder's metadata to ``out/prefix``: only ``<SS>.metadata.json`` when the
    release has one (it lists every image), else every per-image ``*-metadata.json``."""
    line_json = f"{ss}.metadata.json"
    if line_json in listing:
        dest = out / prefix / line_json
        if not (dest.is_file() and dest.stat().st_size == listing[line_json]):
            dest.parent.mkdir(parents=True, exist_ok=True)
            aws("s3", "cp", f"s3://{BUCKET}/{prefix}{line_json}", str(dest), "--only-show-errors")
        return
    aws("s3", "sync", f"s3://{BUCKET}/{prefix}", str(out / prefix),
        "--exclude", "*", "--include", "*metadata.json", "--only-show-errors")


def scan_folder(release: str, ss: str, out: Path, stack_key: str,
                offline: bool = False) -> list[dict]:
    """List one release/SS folder, fetch its metadata, return merged MCFO candidate records.

    ``offline``: use the metadata already under ``out`` and do not list S3; ``key``/``bytes``
    are left empty and filled by ``apply_listings`` for the folders that need it.
    """
    prefix = f"{release}/{ss}/"
    if offline:
        listing = None
    else:
        _, listing = s3_ls(prefix)
        fetch_metadata(prefix, ss, listing, out)
    recs = []
    for im in load_images(out / prefix, ss):
        if not is_mcfo(im) or not any(k in im for k in STACK_KEYS.values()):
            continue  # not MCFO, or a 63x tile record (LSM only)
        name = fname(im.get(stack_key))
        recs.append({
            "ss": ss, "release": release, "image_id": str(im.get("id", "")),
            "slide_code": str(im.get("slide_code") or ""), "sex": str(im.get("gender") or ""),
            "objective": str(im.get("objective") or ""), "area": str(im.get("area") or ""),
            "tile": str(im.get("tile") or ""), "effector": str(im.get("effector") or ""),
            "channel_spec": str(im.get("channel_spec") or ""),
            "dimensions": str(im.get("dimensions") or ""), "voxel_size": str(im.get("voxel_size") or ""),
            "key": prefix + name if listing is not None and name in listing else "",
            "bytes": listing.get(name, 0) if listing is not None else 0,
            "_prefix": prefix, "_name": name,
        })
    return recs


def s3_listing(prefix: str, tries: int = 3) -> dict[str, int] | None:
    """{file: bytes} directly under ``prefix``, retried; None if every try failed."""
    for attempt in range(tries):
        try:
            return s3_ls(prefix)[1]
        except subprocess.CalledProcessError:
            if attempt < tries - 1:
                time.sleep(5 * (attempt + 1))
    return None


def apply_listings(recs: dict[str, list[dict]], objective: str, min_signal: int,
                   parallel: int, failed: dict[str, list[str]]) -> None:
    """Offline: list the S3 folders holding a candidate record, then set ``key``/``bytes`` of
    every record in them exactly as ``scan_folder`` does online."""
    need = sorted({r["_prefix"] for rs in recs.values() for r in rs
                   if r["_name"] and n_signal(r) >= min_signal
                   and (objective == "any" or r["objective"].lower() == objective)})
    print(f"Offline: listing {len(need)} candidate folder(s) on S3")
    with ThreadPoolExecutor(parallel) as ex:
        listings = dict(zip(need, ex.map(s3_listing, need)))
    for ss, rs in recs.items():
        for r in rs:
            listing = listings.get(r["_prefix"])
            if listing is None:
                if r["_prefix"] in listings:  # listing failed after retries
                    rel = r["_prefix"].split("/", 1)[0]
                    if rel not in failed.get(ss, []):
                        failed.setdefault(ss, []).append(rel)
                continue
            if r["_name"] in listing:
                r["key"], r["bytes"] = r["_prefix"] + r["_name"], listing[r["_name"]]


def offline_folders(out: Path, wanted: list[dict]) -> list[tuple[str, str]]:
    """(release, SS) folders under ``out`` that hold cached metadata for a wanted line."""
    children = {d.name: {c.name for c in d.iterdir() if c.is_dir()}
                for d in sorted(out.iterdir()) if d.is_dir()}
    return [(rel, w["ss"]) for w in wanted for rel, kids in children.items()
            if w["ss"] in kids and any((out / rel / w["ss"]).glob("*metadata.json"))]


def read_manifest(path: Path) -> list[dict]:
    """Rows of a manifest written by this script (``#`` comment lines skipped)."""
    with path.open(newline="") as f:
        return list(csv.DictReader((ln for ln in f if not ln.startswith("#")), delimiter="\t"))


def sort_key(r: dict):
    iid = r["image_id"]
    return (r["release"], r["slide_code"], int(iid) if iid.isdigit() else 0, iid)


def n_signal(r: dict) -> int:
    """Signal channels from metadata ``channel_spec`` (``sssr`` -> 3). Blank counts as 0: the
    2013 20x MCFO screen images have no channel_spec and are 1 signal + reference (``sr``)."""
    return r["channel_spec"].lower().count("s")


def select(want: dict, recs: list[dict], objective: str, per_line: int,
           min_signal: int) -> tuple[list[dict], str, str]:
    """(picked records, status, note) for one requested line."""
    if not recs:
        return [], "no_mcfo", "no merged MCFO images"

    def ok(r, check_channels=True):
        return ((objective == "any" or r["objective"].lower() == objective)
                and (want["sex"] == "any" or r["sex"].lower() == want["sex"])
                and (want["area"] == "any" or r["area"].lower() == want["area"])
                and (not want["slide_code"] or r["slide_code"] == want["slide_code"])
                and (not check_channels or n_signal(r) >= min_signal))

    hits, ids = [], set()
    for r in sorted(filter(ok, recs), key=sort_key):
        if r["key"] and r["image_id"] not in ids:  # same image can sit in several releases
            ids.add(r["image_id"])
            hits.append(r)
    if not hits:
        avail = Counter(f"{r['objective']}/{r['sex']}/{r['area']}" for r in recs)
        note = "available: " + ", ".join(f"{k}x{v}" for k, v in sorted(avail.items()))
        lacking = sum(1 for r in recs if ok(r) and not r["key"])
        if lacking:
            note += f"; {lacking} match but the stack file is not on S3"
        few = sum(1 for r in recs if ok(r, check_channels=False) and not ok(r))
        if few:
            note += f"; {few} match but have < {min_signal} signal channels"
        return [], "no_match", note
    return hits[:per_line], "selected", f"{len(hits)} match(es), picked {min(per_line, len(hits))}"


def download(key: str, size: int, out: Path) -> str:
    dest = out / key
    if dest.is_file() and dest.stat().st_size == size:
        return "exists"
    dest.parent.mkdir(parents=True, exist_ok=True)
    aws("s3", "cp", f"s3://{BUCKET}/{key}", str(dest), "--only-show-errors")
    return "ok"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lines", type=Path, default=Path("data_download_methods/himanshu_lines.tsv"))
    ap.add_argument("--out", type=Path, default=Path("downloads"), help="download root (mirrors S3 keys)")
    ap.add_argument("--manifest", type=Path, default=None,
                    help="manifest TSV (default <out>/mcfo_manifest_<objective>.tsv)")
    ap.add_argument("--objective", default="20x", help="20x | 40x | 63x | any (default 20x)")
    ap.add_argument("--stack", default="unaligned", choices=sorted(STACK_KEYS))
    ap.add_argument("--sex", default="any", choices=["f", "m", "any"], help="default for lines without one")
    ap.add_argument("--area", default="any", choices=["brain", "vnc", "any"], help="default for lines without one")
    ap.add_argument("--per-line", type=int, default=1)
    ap.add_argument("--min-signal-channels", type=int, default=3,
                    help="skip images with fewer signal channels in metadata channel_spec "
                         "(default 3 = MCFO colours; 0 disables)")
    ap.add_argument("--max-selected", type=int, default=None,
                    help="keep only the first N lines with a match (--lines order); later "
                         "matching lines are written as status over_limit and not downloaded")
    ap.add_argument("--balance-area", action="store_true",
                    help="lines with area 'any': pick from the area with fewer selected lines so far")
    ap.add_argument("--offline", action="store_true",
                    help="reuse the metadata under --out (no S3 scan); only the picks are checked on S3")
    ap.add_argument("--from-manifest", type=Path, default=None,
                    help="skip selection; download the 'selected' rows of this manifest")
    ap.add_argument("--limit", type=int, default=None, help="download only the first N picks")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", help="sync metadata + write manifest, no stacks")
    args = ap.parse_args()
    objective = args.objective.lower()
    manifest = args.manifest or args.out / f"mcfo_manifest_{objective}.tsv"

    if args.from_manifest:
        rows = [r for r in read_manifest(args.from_manifest) if r.get("status") == "selected"]
        picked = [{"key": r["s3_keys"], "bytes": int(r["bytes"] or 0)} for r in rows]
        print(f"From manifest {args.from_manifest}: {len(picked)} selected stack(s), "
              f"{hr(sum(r['bytes'] for r in picked))}")
        download_all(picked, args)
        return

    wanted = read_lines(args.lines, args.sex, args.area)
    print(f"Lines: {len(wanted)} from {args.lines}  objective={objective} stack={args.stack} "
          f"per_line={args.per_line} max_selected={args.max_selected} "
          f"balance_area={args.balance_area} offline={args.offline} dry_run={args.dry_run}")

    if args.offline:
        folders = offline_folders(args.out, wanted)
        print(f"Offline: {len(folders)} cached release folder(s) under {args.out} hold the requested lines")
    else:
        releases, _ = s3_ls("")
        with ThreadPoolExecutor(args.parallel) as ex:
            children = dict(zip(releases, ex.map(lambda r: set(s3_ls(r + "/")[0]), releases)))
        folders = [(rel, w["ss"]) for w in wanted for rel in releases if w["ss"] in children[rel]]
        print(f"Indexed {sum(map(len, children.values()))} line folders in {len(releases)} releases; "
              f"{len(folders)} release folder(s) hold the requested lines")

    def scan(folder):
        try:
            return folder, scan_folder(*folder, args.out, STACK_KEYS[args.stack], args.offline), None
        except subprocess.CalledProcessError as e:
            return folder, [], (e.stderr or "").strip() or f"exit {e.returncode}"

    recs, failed = {w["ss"]: [] for w in wanted}, {}
    with ThreadPoolExecutor(args.parallel) as ex:
        for (rel, ss), found, err in ex.map(scan, folders):
            recs[ss] += found
            if err:
                failed.setdefault(ss, []).append(rel)
                print(f"  warn: {rel}/{ss}: {err}", file=sys.stderr)

    if args.offline:
        apply_listings(recs, objective, args.min_signal_channels, args.parallel, failed)
        for ss, rels in failed.items():
            print(f"  warn: {ss}: listing failed: {', '.join(rels)}", file=sys.stderr)

    def areas_for(w):
        return ("brain", "vnc") if args.balance_area and w["area"] == "any" else (w["area"],)

    rows, picked, n_lines = [], [], 0
    area_count = Counter()
    for w in wanted:
        ss = w["ss"]
        if not any(f[1] == ss for f in folders):
            hits, status, note = [], "not_found", "line not on S3"
        else:
            hits, status, note = select(w, recs[ss], objective, args.per_line,
                                        args.min_signal_channels)
            order = sorted(areas_for(w), key=lambda a: (area_count[a], a != "brain"))
            if hits and len(order) > 1:  # balance: first area (fewest so far) with a match
                by_area = (select({**w, "area": a}, recs[ss], objective, args.per_line,
                                  args.min_signal_channels)[0] for a in order)
                hits = next((h for h in by_area if h), hits)
                note += f"; area {hits[0]['area']} (balance: brain {area_count['brain']}, vnc {area_count['vnc']})"
        if hits:
            if args.max_selected is not None and n_lines >= args.max_selected:
                status, note = "over_limit", note + f"; beyond --max-selected {args.max_selected}"
            else:
                n_lines += 1
                area_count[hits[0]["area"].lower()] += 1
        if failed.get(ss):
            note += f"; listing failed: {', '.join(failed[ss])}"
        if not hits:
            rows.append({"ss": ss, "status": status, "note": note})
            print(f"  -- {ss:9s} {status:9s} ({note})")
        for r in hits:
            rows.append({**r, "status": status, "stack": args.stack, "s3_keys": r["key"],
                         "bytes": r["bytes"], "note": note})
            if status == "selected":
                picked.append(r)
            print(f"  {'ok' if status == 'selected' else '..'} {ss:9s} {r['release']:26s} {r['image_id']:>8s} "
                  f"{r['objective']}/{r['sex']}/{r['area']:5s} {r['slide_code']:15s} "
                  f"{r['voxel_size']:15s} {hr(r['bytes'])}")

    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="") as f:
        f.write(f"# mcfo_manifest lines={args.lines} objective={objective} stack={args.stack} "
                f"per_line={args.per_line} min_signal_channels={args.min_signal_channels}"
                + (f" max_selected={args.max_selected}" if args.max_selected is not None else "")
                + (" balance_area=1" if args.balance_area else "")
                + (" offline=1" if args.offline else "")
                + "\n")
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLS, delimiter="\t", extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(rows)
    total = sum(r["bytes"] for r in picked)
    status = Counter(r["status"] for r in rows)
    print(f"Selected {len({r['ss'] for r in picked})}/{len(wanted)} lines, {len(picked)} stack(s), "
          f"{hr(total)}  {dict(status)}")
    if args.balance_area:
        print(f"Areas of selected lines: {dict(area_count)}")
    print(f"Manifest: {manifest}")
    if not picked:
        sys.exit("nothing selected")
    if args.dry_run:
        return
    download_all(picked, args)


def download_all(picked: list[dict], args) -> None:
    """Download ``picked`` stacks (``--limit``: first N) to ``args.out``; exit 1 on failures."""
    if args.limit is not None:
        picked = picked[: args.limit]

    def fetch(r):
        try:
            return r["key"], download(r["key"], r["bytes"], args.out)
        except subprocess.CalledProcessError as e:
            return r["key"], f"FAILED {(e.stderr or '').strip()}"

    with ThreadPoolExecutor(min(4, args.parallel)) as ex:
        results = list(ex.map(fetch, picked))
    for key, res in results:
        print(f"  {res:8s} {key}")
    n_fail = sum(1 for _, res in results if res.startswith("FAILED"))
    print(f"Downloaded to {args.out}/<release>/<SS>/: "
          f"{Counter(res.split()[0] for _, res in results)}")
    if n_fail:
        sys.exit(f"{n_fail} download(s) failed")


if __name__ == "__main__":
    main()
