import { useEffect, useMemo, useState } from "react";
import { Dataset, SampleInfo, SampleRef, Split } from "../api/client";
import "./SampleBrowser.css";

const SPLITS: Split[] = ["train", "val", "test"];
/** Samples shown per sidebar page. */
const PAGE_SIZE = 10;

/** Sidebar filter on `has_predicted` (scoped to the selected prediction set). */
type PredFilter = "all" | "with" | "without";

interface SampleBrowserProps {
  samples: SampleInfo[];
  selected: SampleRef | null;
  onSelect: (ref: SampleRef) => void;
  loading?: boolean;
  /** Ask the server to rescan datasets/ for datasets, then reload the list. */
  onRefresh?: () => void;
  refreshing?: boolean;
  refreshError?: string | null;
}

export function SampleBrowser({
  samples,
  selected,
  onSelect,
  loading,
  onRefresh,
  refreshing,
  refreshError,
}: SampleBrowserProps) {
  const [activeSplit, setActiveSplit] = useState<Split>("train");
  const [activeDataset, setActiveDataset] = useState<Dataset>("completely");
  const [query, setQuery] = useState("");
  const [predFilter, setPredFilter] = useState<PredFilter>("all");
  const [page, setPage] = useState(0);

  // Datasets in server order (known datasets first, then new ones A–Z).
  const datasets = useMemo<Dataset[]>(() => {
    const seen = new Set<Dataset>();
    for (const s of samples) seen.add(s.dataset);
    return [...seen];
  }, [samples]);

  // Keep activeDataset on a tab that exists once samples load.
  useEffect(() => {
    if (datasets.length > 0 && !datasets.includes(activeDataset)) {
      setActiveDataset(datasets[0]);
    }
  }, [datasets, activeDataset]);

  // Follow the selection into its dataset and split (e.g. the h5j <-> converted zarr switch above
  // the viewers). Runs only when the selection changes, so browsing another dataset is not undone.
  useEffect(() => {
    if (!selected) return;
    const entry = samples.find(
      (s) => s.name === selected.name && s.dataset === selected.dataset,
    );
    if (!entry) return;
    setActiveDataset(entry.dataset);
    setActiveSplit(entry.split);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selected?.dataset, selected?.name]);

  // Picking a dataset shows a split that has samples (FlyLight sets and h5j only have test).
  const changeDataset = (dataset: Dataset) => {
    setActiveDataset(dataset);
    const splits = SPLITS.filter((sp) =>
      samples.some((s) => s.dataset === dataset && s.split === sp),
    );
    if (splits.length > 0 && !splits.includes(activeSplit)) {
      setActiveSplit(splits[0]);
    }
  };

  // Dataset + split + search, before the prediction filter (its counts label the filter options).
  const searched = useMemo(() => {
    const q = query.trim().toLowerCase();
    return samples
      .filter((s) => s.dataset === activeDataset)
      .filter((s) => s.split === activeSplit)
      .filter((s) => !q || s.name.toLowerCase().includes(q));
  }, [samples, activeDataset, activeSplit, query]);

  const nWithPred = useMemo(
    () => searched.filter((s) => s.has_predicted).length,
    [searched],
  );

  const filtered = useMemo(
    () =>
      predFilter === "all"
        ? searched
        : searched.filter(
            (s) => Boolean(s.has_predicted) === (predFilter === "with"),
          ),
    [searched, predFilter],
  );

  // When the list changes (dataset, split, search, reload), show the page that
  // holds the selected sample, else the first page. Prev/Next do not reset it.
  useEffect(() => {
    const idx = selected
      ? filtered.findIndex(
          (s) => s.name === selected.name && s.dataset === selected.dataset,
        )
      : -1;
    setPage(idx >= 0 ? Math.floor(idx / PAGE_SIZE) : 0);
  }, [filtered, selected]);

  const pageCount = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const currentPage = Math.min(page, pageCount - 1);
  const pageStart = currentPage * PAGE_SIZE;
  const pageItems = filtered.slice(pageStart, pageStart + PAGE_SIZE);

  return (
    <div className="sample-browser">
      <div className="sample-browser__toolbar">
        {datasets.length > 1 ? (
          <label className="sample-browser__dataset">
            <span className="sample-browser__dataset-label">Dataset</span>
            <select
              value={activeDataset}
              onChange={(e) => changeDataset(e.target.value)}
            >
              {datasets.map((dataset) => (
                <option key={dataset} value={dataset}>
                  {dataset}
                </option>
              ))}
            </select>
          </label>
        ) : (
          <span className="sample-browser__toolbar-spacer" />
        )}
        {onRefresh && (
          <button
            type="button"
            className="sample-browser__refresh"
            onClick={onRefresh}
            disabled={refreshing || loading}
            title="Rescan datasets/ for new or removed datasets"
          >
            {refreshing ? "Scanning…" : "Refresh"}
          </button>
        )}
      </div>
      {refreshError && (
        <p className="sample-browser__error" title={refreshError}>
          Refresh failed: {refreshError}
        </p>
      )}

      <div className="sample-browser__tabs">
        {SPLITS.map((split) => (
          <button
            key={split}
            type="button"
            className={
              activeSplit === split
                ? "sample-browser__tab sample-browser__tab--active"
                : "sample-browser__tab"
            }
            onClick={() => setActiveSplit(split)}
          >
            {split}
          </button>
        ))}
      </div>

      <div className="sample-browser__filters">
        <input
          className="sample-browser__search"
          type="search"
          placeholder="Search samples…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <select
          className="sample-browser__pred-filter"
          value={predFilter}
          onChange={(e) => setPredFilter(e.target.value as PredFilter)}
          title="Filter by whether the selected prediction set has output for the sample"
          aria-label="Prediction filter"
        >
          <option value="all">All ({searched.length})</option>
          <option value="with">With prediction ({nWithPred})</option>
          <option value="without">
            Without prediction ({searched.length - nWithPred})
          </option>
        </select>
      </div>

      {!loading && (
        <p className="sample-browser__count">
          {filtered.length} {activeDataset} / {activeSplit} sample
          {filtered.length === 1 ? "" : "s"}
          {predFilter === "with" && " with a prediction"}
          {predFilter === "without" && " without a prediction"}
        </p>
      )}

      {loading ? (
        <p className="sample-browser__status">Loading samples…</p>
      ) : (
        <ul className="sample-browser__list">
          {pageItems.map((sample) => {
            const hasPred = Boolean(sample.has_predicted);
            const isSelected =
              selected?.name === sample.name &&
              selected?.dataset === sample.dataset;
            const titleParts = [
              sample.name,
              hasPred ? "Prediction available" : "No prediction",
              !sample.path_exists ? "Data not on disk" : null,
            ].filter(Boolean);
            return (
              <li key={`${sample.dataset}/${sample.name}`}>
                <button
                  type="button"
                  className={
                    isSelected
                      ? "sample-browser__item sample-browser__item--selected"
                      : "sample-browser__item"
                  }
                  onClick={() =>
                    onSelect({ dataset: sample.dataset, name: sample.name })
                  }
                  title={titleParts.join(" · ")}
                >
                  <span
                    className={
                      hasPred
                        ? "sample-browser__pred-dot sample-browser__pred-dot--on"
                        : "sample-browser__pred-dot sample-browser__pred-dot--off"
                    }
                    aria-hidden
                  />
                  <span className="sample-browser__name">{sample.name}</span>
                  {!sample.path_exists && (
                    <span className="sample-browser__badge">missing</span>
                  )}
                </button>
              </li>
            );
          })}
          {filtered.length === 0 && (
            <li className="sample-browser__status">
              {predFilter === "all" || searched.length === 0
                ? "No samples in this split."
                : predFilter === "with"
                  ? "No samples with a prediction here. Try another split, dataset or prediction set."
                  : "Every sample here has a prediction."}
            </li>
          )}
        </ul>
      )}

      {!loading && filtered.length > PAGE_SIZE && (
        <nav className="sample-browser__pager" aria-label="Sample pages">
          <button
            type="button"
            className="sample-browser__page-btn"
            onClick={() => setPage(currentPage - 1)}
            disabled={currentPage === 0}
          >
            ‹ Previous
          </button>
          <span className="sample-browser__page-info">
            {pageStart + 1}–{pageStart + pageItems.length} of {filtered.length}
          </span>
          <button
            type="button"
            className="sample-browser__page-btn"
            onClick={() => setPage(currentPage + 1)}
            disabled={currentPage >= pageCount - 1}
          >
            Next ›
          </button>
        </nav>
      )}
    </div>
  );
}
