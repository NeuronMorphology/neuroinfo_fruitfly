"""FastAPI server for FISBe 3D volume visualization."""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, Response

from config import CORS_ORIGINS, FISBE_ROOT, H5J_DATASET
from services import biapy_loader, h5j_source, nnunet_loader, ppp_loader, synth_preview
from services.local_stage import ensure_local
from services.predictions import (
    get_predicted_instances_meta,
    list_prediction_sets,
    predicted_instances_to_bytes,
    sample_has_prediction,
)
from services.aggregate_metrics import get_aggregate_metrics
from services.fisbe_mip import fisbe_mip_png
from services.instance_sizes import get_instance_size_histograms
from services.metrics import get_sample_metrics
from services.sample_list import (
    SampleEntry,
    find_sample,
    get_samples,
    h5j_source_path,
    namespaced_stem,
    paired_samples,
    refresh_samples,
    sample_zarr_path,
)
from services.volume_pipeline import AUTO_DISPLAY, DisplayMode, RawDisplay
from services.zarr_reader import (
    AxisKind,
    VolumeKind,
    get_volume_meta,
    mip_to_png,
    resolve_voxel_size_um,
    root_attrs,
    slice_to_png,
    volume_to_bytes,
)

logger = logging.getLogger("uvicorn.error")

app = FastAPI(title="FISBe Volume Viewer API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[
        "X-Volume-Shape",
        "X-Original-Shape",
        "X-Downsample-Factor",
        "X-Volume-Components",
        "X-Volume-Compute-Ms",
        "X-Volume-Cache",
        "X-Voxel-Size-Um",
    ],
)
# volume.bin payloads (esp. RGB label overlays) are mostly zeros and compress
# many-fold; level 1 keeps encode time small relative to the SSH-tunnel transfer.
app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=1)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "fisbe_root": str(FISBE_ROOT),
        "fisbe_root_exists": FISBE_ROOT.is_dir(),
    }


@app.on_event("shutdown")
def _stop_synth_worker():
    synth_preview.shutdown()


@app.get("/api/prediction-sets")
def prediction_sets():
    """List prediction sets (BiaPy runs + PatchPerPix + nnU-Net overlays) to overlay."""
    return list_prediction_sets()


@app.get("/api/samples")
def list_samples(prediction_set: str | None = Query(None)):
    """List samples; ``has_predicted`` is scoped to ``prediction_set`` when set."""
    entries = get_samples()
    return [
        {
            "split": e.split,
            "name": e.name,
            "dataset": e.dataset,
            "path_exists": e.path_exists,
            "has_predicted": sample_has_prediction(
                e.name, e.dataset, prediction_set
            ),
        }
        for e in entries
    ]


@app.post("/api/samples/refresh")
def refresh_sample_list():
    """Rescan the data root for datasets/samples (sidebar Refresh button)."""
    t0 = time.perf_counter()
    entries = refresh_samples()
    # Caches derived from the sample list.
    ppp_loader._stem_to_fisbe_split.cache_clear()
    get_instance_size_histograms.cache_clear()
    counts: dict[str, int] = {}
    for e in entries:
        counts[e.dataset] = counts.get(e.dataset, 0) + 1
    return {
        "n_samples": len(entries),
        "datasets": counts,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000),
    }


def _require_sample(name: str, dataset: str) -> SampleEntry:
    entry = find_sample(name, get_samples(), dataset=dataset)
    if entry is None:
        raise HTTPException(
            status_code=404,
            detail=f"Sample not found: {dataset}/{name}",
        )
    return entry


def _readable_zarr(entry: SampleEntry, *, stage: bool) -> Path:
    """The zarr to read for ``entry``; 404 when missing.

    ``h5j`` samples: decode the stack into its cache zarr on first open (blocks ~5-20 s; already on local
    disk, so never staged). Other samples: the dataset zarr, copied onto $SLURM_TMPDIR on first open when
    ``stage`` and WEB_STAGE_DIR is set.
    """
    if entry.dataset == H5J_DATASET:
        src = h5j_source_path(entry.name)
        if src is None or not src.is_file():
            raise HTTPException(status_code=404, detail=f"h5j not found: {entry.name}")
        try:
            return h5j_source.ensure_decoded(src)
        except ImportError as exc:
            raise HTTPException(
                status_code=500,
                detail=f"cannot decode h5j ({exc}); install PyAV in the webdev overlay: "
                "PKGS=av sbatch sbatch/env/webdev_env_pip_sbatch.sh",
            ) from exc
    zarr_path = sample_zarr_path(entry)
    if not zarr_path.is_dir():
        raise HTTPException(
            status_code=404,
            detail=f"Zarr data not found on disk: {zarr_path}",
        )
    # Copy-on-first-open onto $SLURM_TMPDIR when WEB_STAGE_DIR is configured.
    return ensure_local(zarr_path) if stage else zarr_path


@app.get("/api/samples/{name}/meta")
def sample_meta(
    name: str,
    dataset: str = Query(...),
    prediction_set: str | None = Query(None),
):
    entry = _require_sample(name, dataset)
    zarr_path = _readable_zarr(entry, stage=False)

    meta = get_volume_meta(zarr_path, dataset=entry.dataset)
    pred_stem = namespaced_stem(entry)
    predicted = get_predicted_instances_meta(pred_stem, prediction_set)
    paired = paired_samples(entry, root_attrs(zarr_path).get("source_s3_key"))
    return {
        "name": name,
        "split": entry.split,
        "dataset": entry.dataset,
        "zarr_path": str(zarr_path),
        "prediction_set": prediction_set,
        "predicted_instances": predicted,
        # The same image in other datasets (an h5j and the zarrs converted from it).
        "paired": [{"dataset": e.dataset, "name": e.name, "split": e.split} for e in paired],
        **meta,
    }


@app.get("/api/samples/{name}/metrics")
def sample_metrics(
    name: str,
    dataset: str = Query(...),
    prediction_set: str | None = Query(None),
):
    """Scoring metrics for ``name`` from the given prediction set.

    Returns raw ``toml`` / ``csv`` plus a curated ``leaderboard`` list using
    FISBe website names (S · avF1 · C · clDiceTP · tp · FS · FM). Either raw
    source may be ``null`` when absent for the sample/set.
    """
    entry = _require_sample(name, dataset)
    return {
        "name": name,
        "dataset": entry.dataset,
        "prediction_set": prediction_set,
        **get_sample_metrics(namespaced_stem(entry), prediction_set),
    }


@app.get("/api/aggregate-metrics")
def aggregate_metrics(
    prediction_set: str | None = Query(None),
    threshold: str | None = Query(None),
):
    """Samples x metrics matrix for the given prediction set.

    Columns are the FISBe website leaderboard metrics (S · avF1 · C ·
    clDiceTP · tp · FS · FM; see ``services.fisbe_metrics``). ``threshold``
    is accepted for API compatibility; current columns are threshold-free.
    """
    return get_aggregate_metrics(prediction_set, threshold)


@app.get("/api/instance-size-histograms")
async def instance_size_histograms(
    prediction_set: str | None = Query(None),
):
    """Per-sample predicted-instance size histograms (log bins), by split×dataset.

    Scans full-resolution label volumes for the selected set. First call per
    set may be slow; results are cached in-process. Numinst sets return
    ``applicable: false``.
    """
    return await asyncio.to_thread(get_instance_size_histograms, prediction_set)


def _resolve_zarr_or_404(name: str, dataset: str) -> tuple[SampleEntry, Path]:
    entry = _require_sample(name, dataset)
    return entry, _readable_zarr(entry, stage=True)


def _raw_display(display: DisplayMode, vmin: float, vmax: float) -> RawDisplay:
    """Display spec from the query; ``auto`` ignores the window so it shares one cache entry."""
    if display == "auto":
        return AUTO_DISPLAY
    if not vmax > vmin:
        raise HTTPException(status_code=400, detail=f"vmax must be > vmin, got {vmin}..{vmax}")
    return RawDisplay("linear", float(vmin), float(vmax))


def _validate_channel_param(channel: str) -> str:
    if channel == "all":
        return channel
    if not channel.isdigit():
        raise ValueError(f"channel must be a non-negative integer or 'all', got {channel!r}")
    return str(int(channel))


@app.get("/api/samples/{name}/slice.png")
def sample_slice(
    name: str,
    dataset: str = Query(...),
    volume: VolumeKind = Query("raw"),
    channel: str = Query("0"),
    axis: AxisKind = Query("z"),
    index: int = Query(0, ge=0),
    display: DisplayMode = Query("auto"),
    vmin: float = Query(0.0),
    vmax: float = Query(4095.0),
):
    raw_display = _raw_display(display, vmin, vmax)
    _, zarr_path = _resolve_zarr_or_404(name, dataset)
    try:
        png = slice_to_png(
            str(zarr_path),
            volume=volume,
            channel=_validate_channel_param(channel),
            axis=axis,
            index=index,
            display=raw_display if volume == "raw" else AUTO_DISPLAY,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return Response(content=png, media_type="image/png")


@app.get("/api/samples/{name}/mip.png")
def sample_mip(
    name: str,
    dataset: str = Query(...),
    volume: VolumeKind = Query("raw"),
    channel: str = Query("0"),
    display: DisplayMode = Query("auto"),
    vmin: float = Query(0.0),
    vmax: float = Query(4095.0),
):
    raw_display = _raw_display(display, vmin, vmax)
    _, zarr_path = _resolve_zarr_or_404(name, dataset)
    try:
        png = mip_to_png(
            str(zarr_path),
            volume=volume,
            channel=_validate_channel_param(channel),
            display=raw_display if volume == "raw" else AUTO_DISPLAY,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return Response(content=png, media_type="image/png")


@app.get("/api/samples/{name}/fisbe_mip.png")
def sample_fisbe_mip(
    name: str,
    dataset: str = Query(...),
    half: str = Query("full", pattern="^(full|raw|gt)$"),
):
    """Serve the pre-generated FISBe MIP PNG (raw half, GT half, or both)."""
    entry = _require_sample(name, dataset)
    try:
        png = fisbe_mip_png(entry, half=half)  # type: ignore[arg-type]
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return Response(content=png, media_type="image/png")


@app.get("/api/samples/{name}/volume.bin")
async def sample_volume(
    name: str,
    dataset: str = Query(...),
    volume: VolumeKind = Query("raw"),
    channel: str = Query("0"),
    max_size: int = Query(256, ge=64, le=1500),
    prediction_set: str | None = Query(None),
    min_size: int = Query(0, ge=0, le=3000),
    display: DisplayMode = Query("auto"),
    vmin: float = Query(0.0),
    vmax: float = Query(4095.0),
):
    channel_param = channel
    raw_display = _raw_display(display, vmin, vmax)
    entry = _require_sample(name, dataset)
    pred_stem = namespaced_stem(entry)
    try:
        if volume == "predicted":
            cached_fn = (
                ppp_loader.predicted_instances_to_bytes
                if ppp_loader.is_ppp_set(prediction_set)
                else nnunet_loader.predicted_instances_to_bytes
                if nnunet_loader.is_nnunet_set(prediction_set)
                else biapy_loader.predicted_instances_to_bytes
            )
            hits_before = cached_fn.cache_info().hits
            t0 = time.perf_counter()
            result = await asyncio.to_thread(
                predicted_instances_to_bytes,
                pred_stem,
                max_size,
                prediction_set,
                min_size,
            )
        else:
            channel_param = _validate_channel_param(channel)
            # First open may copytree the sample onto $SLURM_TMPDIR (or decode an
            # h5j into its cache zarr); keep that
            # off the event loop so other requests are not stalled.
            _, zarr_path = await asyncio.to_thread(
                _resolve_zarr_or_404, name, dataset
            )
            cached_fn = volume_to_bytes
            hits_before = cached_fn.cache_info().hits
            t0 = time.perf_counter()
            result = await asyncio.to_thread(
                volume_to_bytes,
                str(zarr_path),
                volume,
                channel_param,
                max_size,
                raw_display if volume == "raw" else AUTO_DISPLAY,
            )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    compute_ms = round((time.perf_counter() - t0) * 1000)
    cache = "hit" if cached_fn.cache_info().hits > hits_before else "miss"

    z, y, x = result.shape
    oz, oy, ox = result.original_shape
    nbytes = len(result.data)
    # Voxel size from the sample zarr (predictions share the raw grid).
    sample_zarr = sample_zarr_path(entry)
    vx, vy, vz = resolve_voxel_size_um(sample_zarr, entry.dataset)
    logger.info(
        "volume.bin name=%s dataset=%s volume=%s channel=%s max_size=%s "
        "cache=%s compute_ms=%s shape=%s,%s,%s bytes=%s voxel_um=%s,%s,%s",
        name,
        dataset,
        volume,
        channel_param if volume != "predicted" else "-",
        max_size,
        cache,
        compute_ms,
        z,
        y,
        x,
        nbytes,
        vx,
        vy,
        vz,
    )
    headers = {
        "X-Volume-Shape": f"{z},{y},{x}",
        "X-Original-Shape": f"{oz},{oy},{ox}",
        "X-Downsample-Factor": str(result.downsample_factor),
        "X-Volume-Components": str(result.components),
        "X-Volume-Compute-Ms": str(compute_ms),
        "X-Volume-Cache": cache,
        "X-Voxel-Size-Um": f"{vx},{vy},{vz}",
    }
    return Response(
        content=result.data,
        media_type="application/octet-stream",
        headers=headers,
    )


# ---------------------------------------------------------------- Synthetic tab
# Knobs -> one simple_tubes sample (services/synth_preview.py). The preview is served as
# dataset ``synth_preview`` by the sample endpoints above (meta, slice, MIP, volume.bin).


@app.exception_handler(synth_preview.GeneratorMissing)
def _generator_missing(_request: Request, exc: synth_preview.GeneratorMissing):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/api/synth/schema")
def synth_schema():
    """Knob definitions (sections, fields, bounds, help) and preset names."""
    return synth_preview.schema()


@app.get("/api/synth/presets/{name}")
def synth_preset(name: str):
    """Full parameter values of a built-in or saved preset."""
    try:
        return synth_preview.get_preset(name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"No preset {name}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/synth/presets")
def synth_save_preset(body: dict = Body(...)):
    """Save knob values to SYNTH_PRESET_DIR/<name>.json (generate.py --params-json)."""
    try:
        return synth_preview.save_preset(body)
    except FileExistsError as exc:
        raise HTTPException(
            status_code=409, detail=f"Preset {exc} exists; set overwrite to replace it"
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/synth/preview", status_code=202)
def synth_start_preview(body: dict = Body(...)):
    """Start generating one sample; poll ``GET /api/synth/preview/{job_id}``."""
    try:
        return synth_preview.start_preview(body)
    except synth_preview.Busy as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/synth/preview/{job_id}")
def synth_preview_status(job_id: str):
    """``running`` (with elapsed_s), ``done`` (with the summary) or ``error``."""
    try:
        return synth_preview.job_status(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"No preview job {job_id}") from exc


@app.get("/api/samples/{name}/synth_params")
def sample_synth_params(name: str, dataset: str = Query(...)):
    """Seed, index and generator parameters stored with a simple_v1/v2 sample."""
    entry = _require_sample(name, dataset)
    try:
        return synth_preview.sample_params(name, entry.dataset, sample_zarr_path(entry))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc).strip("'")) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
