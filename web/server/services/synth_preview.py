"""Synthetic tab: generate simple_tubes samples from knob settings and serve them as previews.

- ``schema()``: the knobs, i.e. every field of GeometryParams / RenderParams / NoiseParams
  (``synthetic/simple_tubes``) with a section, label, help text and bounds from FIELD_META.
  A field the generator gains later and FIELD_META does not know lands under "Advanced".
- ``start_preview(body)`` / ``job_status(id)``: one generation at a time, in a spawned worker
  process (``services/synth_worker.py``) so the API stays responsive. The worker calls the
  real generator, so a preview is exactly what ``generate.py render`` writes for the same
  seed, index and parameters.
- Previews are ``<SYNTH_PREVIEW_DIR>/<id>.zarr`` (+ ``_mip.png``, ``.json``), served by the
  normal sample endpoints as dataset ``synth_preview`` (``sample_list.find_sample``). Only
  the newest ``SYNTH_PREVIEW_KEEP`` stay on disk.
- Presets: built-in (``generate.PRESETS``) or saved JSON in ``SYNTH_PRESET_DIR``, which
  ``generate.py render --params-json`` and ``PARAMS_JSON=`` of the build sbatch read.
- ``sample_params(...)``: the seed + parameters stored with a simple_v1/v2 sample.
"""

from __future__ import annotations

import json
import logging
import math
import multiprocessing
import re
import shutil
import sys
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, fields
from datetime import datetime
from pathlib import Path

from config import (
    REPO_ROOT,
    SYNTH_PREVIEW_DATASET,
    SYNTH_PREVIEW_DIR,
    SYNTH_PREVIEW_KEEP,
    SYNTH_PRESET_DIR,
)

_logger = logging.getLogger("uvicorn.error")

PREVIEW_ID_RE = re.compile(r"^syn-[0-9]{8}-[0-9]{6}-[0-9a-f]{4}$")
PRESET_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
MAX_VOXELS = 300_000_000          # ~2x a full 400x600x600 volume
MAX_SEED = 2**31 - 1
MAX_INDEX = 999_999               # sample seed = base_seed * 1e6 + index

SECTIONS = ("Volume", "Neurons", "Paths", "Branching", "Thickness", "Brightness",
            "Haze", "Blobs", "Confetti", "Advanced")

# (group, field) -> UI metadata. kind: shape | bool | choice | int | float | range |
# int_range | list | optional_range. Bounds are enforced on the server too.
FIELD_META: dict[tuple[str, str], dict] = {
    # Volume
    ("geometry", "shape"): dict(section="Volume", kind="shape", label="Volume shape (Z, Y, X)",
                                min=16, max=1024, step=1,
                                help="Training data is 400 × 600 × 600. Smaller volumes are "
                                     "faster but denser: the neuron count does not scale with "
                                     "the volume and branches leave it sooner."),
    ("render", "noise"): dict(section="Volume", kind="bool", label="Noise layers",
                              help="Haze, distractor blobs and confetti. Off = tubes only "
                                   "(generate.py --no-noise)."),
    ("render", "confetti"): dict(section="Volume", kind="bool", label="Bake confetti",
                                 help="Preview only: on = as val/test. Train volumes get confetti "
                                      "on the GPU during training instead; builds set this per "
                                      "split (--confetti-splits)."),
    # Neurons
    ("render", "neurons"): dict(section="Neurons", kind="int_range", label="Neurons per volume",
                                min=1, max=200, step=1),
    ("render", "min_voxels"): dict(section="Neurons", kind="int", label="Min voxels per neuron",
                                   min=0, max=100000, step=50,
                                   help="A neuron with fewer voxels inside the volume is redrawn."),
    ("geometry", "face_start_prob"): dict(section="Neurons", kind="float",
                                          label="Start on a face (probability)",
                                          min=0, max=1, step=0.05,
                                          help="Else the root starts at a random interior point."),
    # Paths
    ("geometry", "root_points"): dict(section="Paths", kind="int_range",
                                      label="Control points per root", min=2, max=300, step=1,
                                      help="Root length ≈ points × spacing."),
    ("geometry", "step_len"): dict(section="Paths", kind="range",
                                   label="Control-point spacing (voxels)", min=1, max=100,
                                   step=0.5),
    ("geometry", "turn_sigma_deg"): dict(section="Paths", kind="float",
                                         label="Turn per step, σ (degrees)", min=0, max=90,
                                         step=1, help="Turn ~ |N(0, σ)| at each control point."),
    ("geometry", "turn_max_deg"): dict(section="Paths", kind="float",
                                       label="Max turn per step (degrees)", min=0, max=180,
                                       step=1),
    ("geometry", "spline"): dict(section="Paths", kind="choice", label="Centreline spline",
                                 choices=["catmull-rom", "bspline"],
                                 help="Catmull-Rom passes through every control point; the "
                                      "B-spline smooths them."),
    # Branching
    ("geometry", "child_lambda"): dict(section="Branching", kind="list",
                                       label="Children per branch, by order",
                                       min=0, max=20, step=0.1, max_len=8,
                                       help="Poisson mean for a branch of order 0 (root), 1, 2, … "
                                            "The number of entries is the deepest branch order."),
    ("geometry", "branchiness"): dict(section="Branching", kind="optional_range",
                                      label="Per-neuron branchiness factor", min=0.01, max=20,
                                      step=0.05,
                                      help="Log-uniform factor on the child counts, per neuron "
                                           "(simple_v2: 0.1–3). Off = factor 1."),
    ("geometry", "branch_angle_deg"): dict(section="Branching", kind="range",
                                           label="Branch angle (degrees)", min=0, max=180,
                                           step=1),
    ("geometry", "branch_t"): dict(section="Branching", kind="range",
                                   label="Attach point on parent (fraction)", min=0, max=1,
                                   step=0.01),
    ("geometry", "branch_min_sep"): dict(section="Branching", kind="float",
                                         label="Min spacing of attach points (voxels)",
                                         min=0, max=200, step=1),
    ("geometry", "child_points_frac"): dict(section="Branching", kind="range",
                                            label="Child length (× parent control points)",
                                            min=0.01, max=3, step=0.05),
    # Thickness
    ("geometry", "root_radius"): dict(section="Thickness", kind="range",
                                      label="Root radius (voxels)", min=0.25, max=15, step=0.05),
    ("geometry", "root_radius_log"): dict(section="Thickness", kind="bool",
                                          label="Draw root radius log-uniformly"),
    ("geometry", "taper"): dict(section="Thickness", kind="range",
                                label="Taper (radius lost along a branch)", min=0, max=0.95,
                                step=0.01),
    ("geometry", "child_radius_frac"): dict(section="Thickness", kind="range",
                                            label="Child radius (× parent at attach)",
                                            min=0.05, max=2, step=0.01),
    ("geometry", "radius_floor"): dict(section="Thickness", kind="float",
                                       label="Radius floor (voxels)", min=0.25, max=10,
                                       step=0.05,
                                       help="PPP prep opens the foreground with ball(1); tubes "
                                            "thinner than ~1.5 mostly vanish from gt_fg_rm_5."),
    # Brightness
    ("render", "level"): dict(section="Brightness", kind="int_range",
                              label="Neuron level (0–15)", min=0, max=15, step=1,
                              help="One base level per neuron on its 'on' channels."),
    ("render", "branch_level_offset"): dict(section="Brightness", kind="int",
                                            label="Per-branch offset (± levels)", min=0,
                                            max=15, step=1),
    ("render", "drift_levels"): dict(section="Brightness", kind="range",
                                     label="Drift along the cable (levels)", min=0, max=15,
                                     step=0.1, help="Sinusoidal amplitude, drawn per branch."),
    ("render", "drift_period"): dict(section="Brightness", kind="range",
                                     label="Drift wavelength (voxels)", min=1, max=5000,
                                     step=5),
    ("render", "level_floor"): dict(section="Brightness", kind="int",
                                    label="Level floor (varied levels)", min=0, max=15, step=1),
    # Haze
    ("noise", "haze_max"): dict(section="Haze", kind="int_range", label="Top haze level",
                                min=0, max=15, step=1),
    ("noise", "haze_threshold"): dict(section="Haze", kind="range",
                                      label="Threshold (field below → 0)", min=0, max=0.99,
                                      step=0.01, help="Higher = less of the volume is hazy."),
    ("noise", "haze_period"): dict(section="Haze", kind="range",
                                   label="Scale, largest octave (voxels)", min=8, max=2000,
                                   step=5),
    ("noise", "haze_octaves"): dict(section="Haze", kind="int", label="Octaves", min=1, max=6,
                                    step=1),
    # Blobs
    ("noise", "blobs"): dict(section="Blobs", kind="int_range", label="Blobs per volume",
                             min=0, max=30, step=1),
    ("noise", "blob_radius"): dict(section="Blobs", kind="range", label="Radius (voxels)",
                                   min=2, max=400, step=1),
    ("noise", "blob_axis_scale"): dict(section="Blobs", kind="range", label="Per-axis stretch",
                                       min=0.1, max=4, step=0.05),
    ("noise", "blob_wobble"): dict(section="Blobs", kind="float", label="Edge wobble", min=0,
                                   max=1, step=0.01),
    ("noise", "blob_level_max"): dict(section="Blobs", kind="int_range",
                                      label="Max texture level", min=1, max=15, step=1),
    ("noise", "blob_texture_period"): dict(section="Blobs", kind="range",
                                           label="Texture scale (voxels)", min=3, max=200,
                                           step=0.5),
    # Confetti
    ("noise", "bright_density"): dict(section="Confetti", kind="range",
                                      label="Bright spots per voxel", min=0, max=0.05,
                                      step=1e-5, log=True,
                                      help="Log-uniform per volume."),
    ("noise", "dark_density"): dict(section="Confetti", kind="range",
                                    label="Dark spots per voxel", min=0, max=0.05, step=1e-5,
                                    log=True,
                                    help="Dark spots clamp all channels down, also inside "
                                         "neurons."),
    ("noise", "bright_level"): dict(section="Confetti", kind="int_range",
                                    label="Bright spot level", min=0, max=15, step=1),
    ("noise", "dark_level"): dict(section="Confetti", kind="int_range",
                                  label="Dark spot level", min=0, max=15, step=1),
    ("noise", "spot_radius"): dict(section="Confetti", kind="range",
                                   label="Spot radius (voxels)", min=0.1, max=5, step=0.05),
    ("noise", "density_period"): dict(section="Confetti", kind="range",
                                      label="Density field scale (voxels)", min=8, max=2000,
                                      step=5),
    ("noise", "density_gamma"): dict(section="Confetti", kind="range",
                                     label="Density contrast (γ)", min=0.1, max=10, step=0.1),
    # Advanced
    ("render", "max_tries"): dict(section="Advanced", kind="int",
                                  label="Draws per neuron before skipping", min=1, max=200,
                                  step=1),
    ("geometry", "branch_tries"): dict(section="Advanced", kind="int",
                                       label="Attempts to place a child", min=1, max=200, step=1),
    ("geometry", "bspline_smoothing"): dict(section="Advanced", kind="float",
                                            label="B-spline smoothing per point", min=0,
                                            max=100, step=0.5),
    ("geometry", "dense_step"): dict(section="Advanced", kind="float",
                                     label="Spline evaluation step", min=0.01, max=1,
                                     step=0.01),
    ("geometry", "resample_step"): dict(section="Advanced", kind="float",
                                        label="Centreline resample step", min=0.05, max=2,
                                        step=0.05),
    ("geometry", "deep_margin"): dict(section="Advanced", kind="float",
                                      label="Inside margin for truncation", min=0, max=20,
                                      step=0.5),
    ("noise", "coarse"): dict(section="Advanced", kind="int",
                              label="Perlin grid coarsening", min=1, max=16, step=1),
}


class Busy(RuntimeError):
    """A generation is already running."""


class GeneratorMissing(RuntimeError):
    """``synthetic/simple_tubes`` is not under REPO_ROOT, so the Synthetic tab cannot work."""


# ---------------------------------------------------------------- generator access

def _generate_module():
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    try:
        from synthetic.simple_tubes import generate
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] != "synthetic":
            raise
        raise GeneratorMissing(
            f"no synthetic/simple_tubes under {REPO_ROOT}; point FISBE_REPO_ROOT at a "
            "neuroinfo_fruitfly checkout"
        ) from exc

    return generate


def _infer_kind(default) -> str:
    if isinstance(default, bool):
        return "bool"
    if isinstance(default, int):
        return "int"
    if isinstance(default, float):
        return "float"
    if isinstance(default, str):
        return "choice"
    if isinstance(default, tuple) and len(default) == 2:
        return "int_range" if all(isinstance(v, int) for v in default) else "range"
    if isinstance(default, tuple):
        return "list"
    return "json"


def _field_specs() -> list[dict]:
    gen = _generate_module()
    specs = []
    known = set()
    for (group, name), meta in FIELD_META.items():
        specs.append({"group": group, "name": name, **meta})
        known.add((group, name))
    for group, cls in gen.param_classes().items():
        for f in fields(cls):
            if (group, f.name) not in known:
                default = f.default if f.default is not None else None
                specs.append({"group": group, "name": f.name, "section": "Advanced",
                              "kind": _infer_kind(default), "label": f.name})
    return specs


def _full_params(gen, preset: str, overrides: dict | None) -> dict:
    gp, rp, npar = gen.make_params(preset, overrides)
    return json.loads(json.dumps({"geometry": asdict(gp), "render": asdict(rp),
                                  "noise": asdict(npar)}))


def schema() -> dict:
    gen = _generate_module()
    return {
        "sections": list(SECTIONS),
        "fields": _field_specs(),
        "builtin_presets": sorted(gen.PRESETS),
        "saved_presets": list_saved_presets(),
        "default_preset": "simple_v1",
        "preset_dir": _display_path(SYNTH_PRESET_DIR),
        "max_voxels": MAX_VOXELS,
    }


# ---------------------------------------------------------------- validation

def _num(v, what: str, integer: bool) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"{what}: expected a number, got {v!r}")
    if integer and int(v) != v:
        raise ValueError(f"{what}: expected an integer, got {v!r}")
    return int(v) if integer else float(v)


def _bounded(v, spec: dict, what: str, integer: bool):
    v = _num(v, what, integer)
    lo, hi = spec.get("min"), spec.get("max")
    if lo is not None and v < lo or hi is not None and v > hi:
        raise ValueError(f"{what}: {v} is outside [{lo}, {hi}]")
    return v


def _check_field(spec: dict, value):
    what = f"{spec['label']} ({spec['group']}.{spec['name']})"
    kind = spec["kind"]
    if kind == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"{what}: expected true/false")
        return value
    if kind == "choice":
        if value not in spec.get("choices", [value]):
            raise ValueError(f"{what}: {value!r} is not one of {spec.get('choices')}")
        return value
    if kind in ("int", "float"):
        return _bounded(value, spec, what, kind == "int")
    if kind == "shape":
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            raise ValueError(f"{what}: expected [Z, Y, X]")
        shape = [_bounded(v, spec, what, True) for v in value]
        if math.prod(shape) > MAX_VOXELS:
            raise ValueError(f"{what}: {math.prod(shape):,} voxels is over the "
                             f"{MAX_VOXELS:,} limit")
        return shape
    if kind == "optional_range" and value is None:
        return None
    if kind in ("range", "int_range", "optional_range"):
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError(f"{what}: expected [low, high]")
        lo, hi = (_bounded(v, spec, what, kind == "int_range") for v in value)
        if lo > hi:
            raise ValueError(f"{what}: low {lo} is above high {hi}")
        return [lo, hi]
    if kind == "list":
        if not isinstance(value, (list, tuple)) or not value:
            raise ValueError(f"{what}: expected a non-empty list")
        if len(value) > spec.get("max_len", 8):
            raise ValueError(f"{what}: at most {spec.get('max_len', 8)} entries")
        return [_bounded(v, spec, what, False) for v in value]
    return value   # unknown generator field: make_params validates the name


def validate_params(body: dict) -> tuple[str, dict]:
    """(preset, {"geometry", "render", "noise"}) after bounds checks; raises ValueError."""
    gen = _generate_module()
    preset = body.get("preset") or "simple_v1"
    if preset not in gen.PRESETS:
        preset = "simple_v1"   # saved presets carry every field; the base does not matter
    groups = {}
    specs = {(s["group"], s["name"]): s for s in _field_specs()}
    for group in gen.PARAM_GROUPS:
        given = body.get(group) or {}
        if not isinstance(given, dict):
            raise ValueError(f"{group}: expected an object")
        groups[group] = {k: (_check_field(specs[(group, k)], v) if (group, k) in specs else v)
                         for k, v in given.items()}
    gp, rp, npar = gen.make_params(preset, groups)   # unknown names -> ValueError
    if rp.neurons[0] < 1:
        raise ValueError("Neurons per volume: at least 1")
    if gp.turn_sigma_deg > 0 and gp.turn_max_deg <= 0:
        raise ValueError("Max turn per step must be > 0 when σ > 0")
    return preset, groups


# ---------------------------------------------------------------- jobs

_executor: ProcessPoolExecutor | None = None
_jobs: OrderedDict[str, dict] = OrderedDict()
_lock = threading.Lock()
_MAX_JOBS = 50


def _get_executor() -> ProcessPoolExecutor:
    global _executor
    if _executor is None:
        # spawn: never fork the threaded uvicorn process.
        _executor = ProcessPoolExecutor(max_workers=1,
                                        mp_context=multiprocessing.get_context("spawn"))
    return _executor


def _reset_executor() -> None:
    global _executor
    if _executor is not None:
        _executor.shutdown(wait=False, cancel_futures=True)
    _executor = None


def shutdown() -> None:
    """Stop the worker (server shutdown); a running generation is killed."""
    global _executor
    ex = _executor
    _executor = None
    if ex is None:
        return
    procs = list(getattr(ex, "_processes", {}).values())
    ex.shutdown(wait=False, cancel_futures=True)
    for p in procs:
        if p.is_alive():
            p.terminate()


def _new_id() -> str:
    return f"syn-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"


def start_preview(body: dict) -> dict:
    preset, groups = validate_params(body)
    seed = int(_bounded(body.get("seed", 0), {"min": 0, "max": MAX_SEED}, "Seed", True))
    index = int(_bounded(body.get("index", 0), {"min": 0, "max": MAX_INDEX}, "Index", True))
    with _lock:
        running = [j for j in _jobs.values() if not j["future"].done()]
        if running:
            raise Busy(f"a preview is still generating ({running[0]['id']})")
        pid = _new_id()
        job = {"id": pid, "out_dir": str(SYNTH_PREVIEW_DIR), "dataset": SYNTH_PREVIEW_DATASET,
               "preset": preset, "seed": seed, "index": index, **groups}
        try:
            future = _get_executor().submit(_run_job, job)
        except BrokenProcessPool:
            _reset_executor()
            future = _get_executor().submit(_run_job, job)
        _jobs[pid] = {"id": pid, "future": future, "started": time.monotonic(),
                      "finished": None, "seed": seed, "index": index}
        future.add_done_callback(lambda f, pid=pid: _on_done(pid, f))
        while len(_jobs) > _MAX_JOBS:
            old_id, old = next(iter(_jobs.items()))
            if not old["future"].done():
                break
            _jobs.pop(old_id)
    _logger.info("synth preview %s started (seed=%s index=%s)", pid, seed, index)
    return {"job_id": pid, "status": "running"}


def _run_job(job: dict) -> dict:
    # Module-level and importable so the spawned worker can unpickle it.
    from services.synth_worker import generate_preview

    return generate_preview(job)


def _on_done(pid: str, future: Future) -> None:
    job = _jobs.get(pid)
    if job is not None:
        job["finished"] = time.monotonic()
    if future.cancelled():
        return
    exc = future.exception()
    if exc is None:
        _logger.info("synth preview %s done in %.1f s", pid,
                     (job["finished"] - job["started"]) if job else -1)
        _prune_previews()
    else:
        _logger.warning("synth preview %s failed: %s", pid, exc)
        if isinstance(exc, BrokenProcessPool):
            with _lock:
                _reset_executor()


def job_status(job_id: str) -> dict:
    job = _jobs.get(job_id)
    if job is None:
        raise KeyError(job_id)
    future: Future = job["future"]
    end = job["finished"] or time.monotonic()
    out = {"job_id": job_id, "elapsed_s": round(end - job["started"], 1)}
    if not future.done():
        return {**out, "status": "running"}
    if future.cancelled():
        return {**out, "status": "error", "error": "cancelled"}
    exc = future.exception()
    if exc is not None:
        msg = ("the generator process died (out of memory?)"
               if isinstance(exc, BrokenProcessPool) else f"{type(exc).__name__}: {exc}")
        return {**out, "status": "error", "error": msg}
    return {**out, "status": "done", "result": future.result()}


def _prune_previews() -> None:
    try:
        zarrs = sorted(SYNTH_PREVIEW_DIR.glob("syn-*.zarr"), key=lambda p: p.stat().st_mtime,
                       reverse=True)
    except OSError:
        return
    for old in zarrs[SYNTH_PREVIEW_KEEP:]:
        stem = old.name[: -len(".zarr")]
        shutil.rmtree(old, ignore_errors=True)
        for extra in (f"{stem}_mip.png", f"{stem}.json"):
            (SYNTH_PREVIEW_DIR / extra).unlink(missing_ok=True)
    cutoff = time.time() - 3600
    for partial in SYNTH_PREVIEW_DIR.glob("syn-*.zarr.partial"):
        try:
            if partial.stat().st_mtime < cutoff:
                shutil.rmtree(partial, ignore_errors=True)
        except OSError:
            pass


def preview_zarr_path(name: str) -> Path | None:
    """Zarr of preview ``name`` (dataset synth_preview), or None for an unknown name."""
    if not PREVIEW_ID_RE.match(name):
        return None
    return SYNTH_PREVIEW_DIR / f"{name}.zarr"


def preview_mip_path(name: str) -> Path:
    if not PREVIEW_ID_RE.match(name):
        raise FileNotFoundError(name)
    return SYNTH_PREVIEW_DIR / f"{name}_mip.png"


# ---------------------------------------------------------------- presets

def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def list_saved_presets() -> list[str]:
    try:
        return sorted(p.stem for p in SYNTH_PRESET_DIR.glob("*.json")
                      if PRESET_NAME_RE.match(p.stem))
    except OSError:
        return []


def get_preset(name: str) -> dict:
    gen = _generate_module()
    if name in gen.PRESETS:
        return {"name": name, "builtin": True, "preset": name,
                **_full_params(gen, name, None)}
    if not PRESET_NAME_RE.match(name):
        raise KeyError(name)
    path = SYNTH_PRESET_DIR / f"{name}.json"
    if not path.is_file():
        raise KeyError(name)
    data = gen.load_params_json(str(path))
    base = data.get("preset") if data.get("preset") in gen.PRESETS else "simple_v1"
    return {"name": name, "builtin": False, "preset": base, "note": data.get("note"),
            "preview": data.get("preview"), "path": _display_path(path),
            **_full_params(gen, base, data)}


def save_preset(body: dict) -> dict:
    gen = _generate_module()
    name = str(body.get("name") or "")
    if not PRESET_NAME_RE.match(name):
        raise ValueError("Preset name: letters, digits, _ . - (up to 64 characters)")
    if name in gen.PRESETS:
        raise ValueError(f"{name} is a built-in preset name")
    preset, groups = validate_params(body)
    path = SYNTH_PRESET_DIR / f"{name}.json"
    if path.exists() and not body.get("overwrite"):
        raise FileExistsError(name)
    full = _full_params(gen, preset, groups)
    full["render"].pop("confetti", None)   # per split in builds (--confetti-splits)
    data = {
        "name": name,
        "note": str(body.get("note") or ""),
        "created": datetime.now().isoformat(timespec="seconds"),
        "preset": preset,
        "preview": {"seed": body.get("seed"), "index": body.get("index")},
        **full,
    }
    SYNTH_PRESET_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    tmp.replace(path)
    rel = _display_path(path)
    _logger.info("synth preset saved: %s", path)
    return {
        "name": name,
        "path": rel,
        "commands": {
            "render": f"python -m synthetic.simple_tubes.generate render --params-json {rel} "
                      f"--dataset {name} --out <dir> --count 1",
            "build": f"DATASET={name} PARAMS_JSON={rel} "
                     "sbatch sbatch/ppp/prep/simple/generate_simple_sbatch.sh",
        },
    }


# ---------------------------------------------------------------- existing samples

def sample_params(name: str, dataset: str, zarr_path: Path) -> dict:
    """Seed, index and parameters stored with a generated sample (simple_v1 / simple_v2).

    Train zarrs carry them in the root attrs; the loose val/test skeletons do not, so fall
    back to ``datasets/<category>/<dataset>/meta/<name>.json``. Raises KeyError when neither exists.
    """
    info = None
    try:
        import zarr

        info = dict(zarr.open_group(str(zarr_path), mode="r").attrs).get("simple_tubes")
    except Exception:
        info = None
    if not info:
        meta = zarr_path.parent.parent / "meta" / f"{name}.json"
        if meta.is_file():
            with open(meta) as f:
                info = json.load(f)
    if not info or "params" not in info:
        raise KeyError(f"{dataset}/{name} has no simple_tubes parameters")
    gen = _generate_module()
    stored = info["params"]
    overrides = {"geometry": stored.get("geometry") or {},
                 "render": stored.get("render") or {},
                 "noise": stored.get("noise") or {}}
    if not stored.get("noise"):
        overrides["render"] = {**overrides["render"], "noise": False}
    return {
        "source": f"{dataset}/{name}",
        "preset": None,
        "seed": int(info.get("base_seed", 0)),
        "index": int(info["index"]),
        **_full_params(gen, "simple_v1", overrides),
    }
