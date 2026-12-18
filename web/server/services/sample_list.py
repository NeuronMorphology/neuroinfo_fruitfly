"""Discover sample zarrs by scanning the data root (``datasets/``).

Every folder ``datasets/<category>/<dataset>/`` (category in ``DATASET_CATEGORIES``: fisbe,
synthetic, flylight) holding ``{train,val,test}/<name>.zarr`` directories is a dataset; the
dataset name is the leaf folder name, unique across categories, and ``completely`` resolves to
``FISBE_ROOT``. ``datasets/derived/`` (``nnUNet_*``, ``nnssl_*``, ``biapy-*``) is not scanned.
Folders without ``<split>/*.zarr`` (``mips``) are skipped, and so are half-built
``*.zarr.partial`` outputs. A split that is a symlink into an unmounted SquashFS (e.g.
``simple_v2/train``) is skipped too.

Raw FlyLight stacks ``H5J_ROOT/**/*.h5j`` (``downloads/``) are dataset ``h5j``, split ``test``, named like
their converted zarrs (services/h5j_source.py); their sample path is the decode cache zarr, which
``h5j_source.ensure_decoded`` creates on first open. A ``datasets/<category>/h5j`` folder would take the name.

The scan runs on first use and again on ``refresh_samples()`` (the sidebar Refresh button,
``POST /api/samples/refresh``); there is no periodic rescan.

Metrics of old runs can outlive their volumes (e.g. BiaPy on 1k_v1). To keep grouping those by
split × dataset, ``get_split_records()`` adds entries from the legacy sample list file
(``SAMPLE_LIST_PATH``) for every (dataset, split) with no volumes on disk. Those entries never
reach the sidebar (``get_samples()``).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from config import (
    DATASET_CATEGORIES,
    DATASETS_ROOT,
    FISBE_ROOT,
    H5J_DATASET,
    H5J_ROOT,
    SAMPLE_LIST_PATH,
    SYNTH_PREVIEW_DATASET,
)
from services import h5j_source

_logger = logging.getLogger("uvicorn.error")

# Display order for datasets the viewer has known about. Datasets found on disk that are not
# listed here follow, alphabetically. PatchPerPix outputs nest HDFs/zarrs under these names, so
# they also stay valid prediction subdir names after their volumes leave datasets/.
KNOWN_DATASETS = (
    "completely",
    "partly",
    "synth_vh",
    "synth_vh_u8",
    "1k_v1",
    "1k_v1_u8",
    "himanshu",
    "himanshu_r044",
    "simple_v1",
    "simple_v2",
)

SPLITS = ("train", "val", "test")

# Legacy sample list section headers → dataset folder name.
_LEGACY_SECTION_HEADERS = (
    ("(1) samples for FlyLight completely:", "completely"),
    ("(2) samples for FlyLight partly:", "partly"),
    ("(3) samples for synth_vh:", "synth_vh"),
    ("(4) samples for synth_vh_u8:", "synth_vh_u8"),
    ("(5) samples for himanshu:", "himanshu"),
    ("(8) samples for himanshu_r044:", "himanshu_r044"),
    ("(6) samples for 1k_v1:", "1k_v1"),
    ("(7) samples for 1k_v1_u8:", "1k_v1_u8"),
    ("(9) samples for simple_v1:", "simple_v1"),
    ("(10) samples for simple_v2:", "simple_v2"),
)


@dataclass(frozen=True)
class SampleEntry:
    split: str
    name: str
    dataset: str
    path_exists: bool


@dataclass(frozen=True)
class _Scan:
    # Samples on disk (sidebar).
    entries: tuple[SampleEntry, ...]
    # Datasets with at least one sample on disk, in display order.
    datasets: tuple[str, ...]
    # ``entries`` + legacy-list entries for (dataset, split) pairs absent from disk.
    split_records: tuple[SampleEntry, ...]
    # Datasets of ``split_records``, in display order.
    record_datasets: tuple[str, ...]
    # KNOWN_DATASETS plus every dataset found on disk (PPP nested-dir names).
    dir_names: frozenset[str]
    # Dataset name -> its folder, for every candidate dataset under DATASETS_ROOT.
    dataset_dirs: dict[str, Path]
    # Dataset ``h5j``: sample name -> .h5j path under H5J_ROOT (empty when a datasets/ folder is named h5j).
    h5j_paths: dict[str, Path]


_scan: _Scan | None = None
_scan_lock = threading.Lock()


def _dataset_root(dataset: str) -> Path:
    if dataset == "completely":
        return FISBE_ROOT
    return _current_scan().dataset_dirs.get(dataset, DATASETS_ROOT / dataset)


def _resolve_zarr_path(split: str, name: str, dataset: str) -> Path:
    if dataset == H5J_DATASET:
        src = _current_scan().h5j_paths.get(name)
        if src is not None:
            # Decode cache path; it exists only after h5j_source.ensure_decoded(src).
            return h5j_source.cache_path(src)
    if dataset == SYNTH_PREVIEW_DATASET:
        from services.synth_preview import preview_zarr_path

        path = preview_zarr_path(name)
        if path is not None:
            return path
    return _dataset_root(dataset) / split / f"{name}.zarr"


def _dataset_sort_key(dataset: str) -> tuple[int, int, str]:
    if dataset in KNOWN_DATASETS:
        return (0, KNOWN_DATASETS.index(dataset), dataset)
    return (1, 0, dataset)


def _candidate_datasets() -> dict[str, Path]:
    """``completely`` plus every folder under ``DATASETS_ROOT/<category>/``, name -> path."""
    dirs = {"completely": FISBE_ROOT}
    for category in DATASET_CATEGORIES:
        cat_dir = DATASETS_ROOT / category
        try:
            with os.scandir(cat_dir) as it:
                found = sorted(it, key=lambda e: e.name)
        except OSError:
            _logger.warning("cannot list data dir %s", cat_dir, exc_info=True)
            continue
        for entry in found:
            if entry.name.startswith(".") or entry.name == "completely":
                continue
            if not entry.is_dir():
                continue
            if Path(entry.path).resolve() == FISBE_ROOT:
                continue
            if entry.name in dirs:
                _logger.warning(
                    "dataset name %r in %s duplicates %s; ignoring it",
                    entry.name, cat_dir, dirs[entry.name],
                )
                continue
            dirs[entry.name] = Path(entry.path)
    return dirs


def _scan_split(split_dir: Path) -> list[str]:
    """Sorted sample names of the ``*.zarr`` dirs in ``split_dir`` (empty when unreadable)."""
    try:
        with os.scandir(split_dir) as it:
            return sorted(
                e.name[: -len(".zarr")]
                for e in it
                if e.name.endswith(".zarr") and e.is_dir()
            )
    except OSError:
        return []


def _parse_legacy_list(list_path: Path) -> list[SampleEntry]:
    """Entries of the legacy ``sample_list_per_split.txt`` (``path_exists=False``)."""
    entries: list[SampleEntry] = []
    current_split: str | None = None
    current_dataset = "completely"
    try:
        f = open(list_path, encoding="utf-8")
    except OSError:
        return entries
    with f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            header = next(
                (ds for text, ds in _LEGACY_SECTION_HEADERS if text in line), None
            )
            if header is not None:
                current_dataset = header
                current_split = None
                continue
            if line in ("train:", "val:", "test:"):
                current_split = line[:-1]
                continue
            if current_split is not None:
                entries.append(SampleEntry(current_split, line, current_dataset, False))
    return entries


def _scan_data_root() -> _Scan:
    t0 = time.perf_counter()
    entries: list[SampleEntry] = []
    found: list[str] = []
    candidates = _candidate_datasets()
    if H5J_DATASET in candidates:
        _logger.warning(
            "dataset folder %s takes the name %r; the .h5j stacks under %s are not listed",
            candidates[H5J_DATASET], H5J_DATASET, H5J_ROOT,
        )
        h5j_paths: dict[str, Path] = {}
    else:
        h5j_paths = h5j_source.scan(H5J_ROOT)
    names = set(candidates) | ({H5J_DATASET} if h5j_paths else set())
    for dataset in sorted(names, key=_dataset_sort_key):
        n_before = len(entries)
        if dataset == H5J_DATASET and dataset not in candidates:
            for name in sorted(h5j_paths):
                entries.append(SampleEntry(h5j_source.H5J_SPLIT, name, dataset, True))
        else:
            root = candidates[dataset]
            for split in SPLITS:
                for name in _scan_split(root / split):
                    entries.append(SampleEntry(split, name, dataset, True))
        if len(entries) > n_before:
            found.append(dataset)
    on_disk = {(e.dataset, e.split) for e in entries}
    legacy = [
        e
        for e in _parse_legacy_list(SAMPLE_LIST_PATH)
        if (e.dataset, e.split) not in on_disk
    ]
    records = entries + legacy
    scan = _Scan(
        entries=tuple(entries),
        datasets=tuple(found),
        split_records=tuple(records),
        record_datasets=tuple(
            sorted({e.dataset for e in records}, key=_dataset_sort_key)
        ),
        dir_names=frozenset(KNOWN_DATASETS) | frozenset(found),
        dataset_dirs=candidates,
        h5j_paths=h5j_paths,
    )
    counts = {d: sum(1 for e in entries if e.dataset == d) for d in found}
    _logger.info(
        "sample scan of %s: %d samples in %.2f s %s",
        DATASETS_ROOT,
        len(entries),
        time.perf_counter() - t0,
        counts,
    )
    return scan


def _current_scan() -> _Scan:
    global _scan
    scan = _scan
    if scan is None:
        with _scan_lock:
            if _scan is None:
                _scan = _scan_data_root()
            scan = _scan
    return scan


def refresh_samples() -> tuple[SampleEntry, ...]:
    """Rescan the data root and replace the cached sample list."""
    global _scan
    with _scan_lock:
        _scan = _scan_data_root()
        return _scan.entries


def get_samples() -> tuple[SampleEntry, ...]:
    """All discovered samples, ordered by dataset, split, then name."""
    return _current_scan().entries


def dataset_names() -> tuple[str, ...]:
    """Datasets that have at least one sample on disk, in display order."""
    return _current_scan().datasets


def get_split_records() -> tuple[SampleEntry, ...]:
    """Samples on disk plus legacy-list entries whose volumes are gone (metrics grouping)."""
    return _current_scan().split_records


def record_dataset_names() -> tuple[str, ...]:
    """Datasets of ``get_split_records()``, in display order."""
    return _current_scan().record_datasets


def dataset_dir_names() -> frozenset[str]:
    """Names that mark a ``{dataset}/`` subdir in prediction outputs."""
    return _current_scan().dir_names


def find_sample(
    name: str,
    entries: tuple[SampleEntry, ...] | list[SampleEntry] | None = None,
    *,
    dataset: str | None = None,
) -> SampleEntry | None:
    """Return the matching sample entry by ``(dataset, name)`` when dataset is set."""
    if dataset == SYNTH_PREVIEW_DATASET:
        return _synth_preview_entry(name)
    entries = entries if entries is not None else get_samples()
    if dataset is not None:
        for entry in entries:
            if entry.name == name and entry.dataset == dataset:
                return entry
        return None
    for entry in entries:
        if entry.name == name:
            return entry
    return None


def _synth_preview_entry(name: str) -> SampleEntry | None:
    """Synthetic-tab previews (services/synth_preview.py): resolvable by name, never listed."""
    from services.synth_preview import preview_zarr_path

    path = preview_zarr_path(name)
    if path is None or not path.is_dir():
        return None
    return SampleEntry(split="preview", name=name, dataset=SYNTH_PREVIEW_DATASET,
                       path_exists=True)


def sample_zarr_path(entry: SampleEntry) -> Path:
    return _resolve_zarr_path(entry.split, entry.name, entry.dataset)


def h5j_source_path(name: str) -> Path | None:
    """The ``.h5j`` file of sample ``name`` of dataset ``h5j`` (None when not listed)."""
    return _current_scan().h5j_paths.get(name)


def paired_samples(entry: SampleEntry, source_s3_key: str | None = None) -> list[SampleEntry]:
    """Other samples of the same image: same name in another dataset (an h5j and the zarrs converted from
    it share the name), plus the h5j whose path is ``H5J_ROOT/<source_s3_key>`` (zarr root attr written by
    ``flylight-mcfo convert``). Display order of the datasets.
    """
    scan = _current_scan()
    out = [e for e in scan.entries if e.name == entry.name and e.dataset != entry.dataset]
    if source_s3_key and entry.dataset != H5J_DATASET:
        name = h5j_source.stem_from_h5j(Path(str(source_s3_key)).name)
        if scan.h5j_paths.get(name) == H5J_ROOT / str(source_s3_key) and not any(
            e.dataset == H5J_DATASET and e.name == name for e in out
        ):
            out.insert(0, SampleEntry(h5j_source.H5J_SPLIT, name, H5J_DATASET, True))
    return out


def namespaced_stem(entry: SampleEntry) -> str:
    """``{dataset}/{name}`` for prediction / metrics matching."""
    return f"{entry.dataset}/{entry.name}"
