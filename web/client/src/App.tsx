import { useEffect, useState } from "react";
import {
  AUTO_RAW_DISPLAY,
  checkHealth,
  listPredictionSets,
  listSamples,
  PredictionSet,
  RawDisplay,
  refreshSamples,
  SampleInfo,
  SampleMeta,
  SampleRef,
} from "./api/client";
import { AggregateHeatmap } from "./components/AggregateHeatmap";
import { Layout } from "./components/Layout";
import { MetricsPanel } from "./components/MetricsPanel";
import { OrthoSliceViewer } from "./components/OrthoSliceViewer";
import { PairSwitch } from "./components/PairSwitch";
import { PredictionSetPicker } from "./components/PredictionSetPicker";
import { SampleBrowser } from "./components/SampleBrowser";
import { SizeHistograms } from "./components/SizeHistograms";
import { SyntheticGenerator } from "./components/SyntheticGenerator";
import { VolumeViewer3D } from "./components/VolumeViewer3D";
import { useSampleMeta, useSampleMetrics } from "./hooks/useSample";
import "./App.css";

type Tab = "slices" | "3d" | "aggregate" | "sizes" | "synthetic";

function sameSample(a: SampleRef | null, b: SampleInfo): boolean {
  return a != null && a.name === b.name && a.dataset === b.dataset;
}

function App() {
  const [samples, setSamples] = useState<SampleInfo[]>([]);
  const [samplesLoading, setSamplesLoading] = useState(true);
  // Bumped after a server rescan so the sample list refetches.
  const [samplesVersion, setSamplesVersion] = useState(0);
  const [refreshing, setRefreshing] = useState(false);
  const [refreshError, setRefreshError] = useState<string | null>(null);
  const [selected, setSelected] = useState<SampleRef | null>(null);
  const [activeTab, setActiveTab] = useState<Tab>("3d");
  // Cross-sample tabs mount on first visit only: their requests scan every
  // sample in the set and would otherwise compete with the 3D view on load.
  const [visitedTabs, setVisitedTabs] = useState<ReadonlySet<Tab>>(
    () => new Set([activeTab]),
  );
  const [apiOk, setApiOk] = useState<boolean | null>(null);
  const [fisbeRootExists, setFisbeRootExists] = useState(false);
  const [predictionSets, setPredictionSets] = useState<PredictionSet[]>([]);
  const [predictionSet, setPredictionSet] = useState<string | null>(null);
  // Raw intensity mapping (auto stretch / linear window in raw units), shared by the
  // slice and 3D viewers and kept across samples so an h5j and its zarr compare alike.
  const [rawDisplay, setRawDisplay] = useState<RawDisplay>(AUTO_RAW_DISPLAY);
  // Last meta the viewers showed. While the same image loads from another dataset
  // (h5j <-> converted zarr) the viewers stay mounted on it, so they keep their state.
  const [shownMeta, setShownMeta] = useState<SampleMeta | null>(null);

  const { meta, loading: metaLoading, error: metaError } = useSampleMeta(
    selected,
    predictionSet,
  );

  const {
    metrics,
    loading: metricsLoading,
    error: metricsError,
  } = useSampleMetrics(selected, predictionSet);

  useEffect(() => {
    checkHealth()
      .then((h) => {
        setApiOk(true);
        setFisbeRootExists(h.fisbe_root_exists);
      })
      .catch(() => setApiOk(false));
  }, []);

  useEffect(() => {
    listPredictionSets()
      .then((sets) => {
        setPredictionSets(sets);
        const def = sets.find((s) => s.default) ?? sets[0];
        if (def) setPredictionSet(def.id);
      })
      .catch(() => setPredictionSets([]));
  }, []);

  // Refetch sample flags scoped to the selected prediction set; jump to a
  // sample that actually has an overlay when the current one does not.
  useEffect(() => {
    let cancelled = false;
    setSamplesLoading(true);
    listSamples(predictionSet)
      .then((data) => {
        if (cancelled) return;
        setSamples(data);
        const stillOk =
          selected != null &&
          data.some((s) => sameSample(selected, s) && s.path_exists);
        const stillHasPred =
          stillOk &&
          data.some((s) => sameSample(selected, s) && s.has_predicted);
        if (stillHasPred) return;
        const firstWithPredicted = data.find(
          (s) => s.path_exists && s.has_predicted,
        );
        const stillEntry =
          stillOk && selected
            ? data.find((s) => sameSample(selected, s))
            : null;
        const firstAvailable = data.find((s) => s.path_exists);
        const nextEntry = firstWithPredicted ?? stillEntry ?? firstAvailable;
        setSelected(
          nextEntry
            ? { dataset: nextEntry.dataset, name: nextEntry.name }
            : null,
        );
      })
      .catch(() => {
        if (!cancelled) setSamples([]);
      })
      .finally(() => {
        if (!cancelled) setSamplesLoading(false);
      });
    return () => {
      cancelled = true;
    };
    // Intentionally omit `selected` so changing the sample does not refetch;
    // only prediction-set changes, a rescan, and the initial null drive this effect.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [predictionSet, samplesVersion]);

  const handleRefreshSamples = () => {
    setRefreshing(true);
    setRefreshError(null);
    refreshSamples()
      .then(() => setSamplesVersion((v) => v + 1))
      .catch((err: unknown) =>
        setRefreshError(err instanceof Error ? err.message : String(err)),
      )
      .finally(() => setRefreshing(false));
  };

  useEffect(() => {
    setVisitedTabs((prev) =>
      prev.has(activeTab) ? prev : new Set(prev).add(activeTab),
    );
  }, [activeTab]);

  const metaMatches =
    selected != null &&
    meta != null &&
    meta.name === selected.name &&
    meta.dataset === selected.dataset;

  useEffect(() => {
    if (metaMatches && meta) setShownMeta(meta);
  }, [metaMatches, meta]);

  const pairPending =
    !metaMatches &&
    !metaError &&
    selected != null &&
    shownMeta != null &&
    shownMeta.name === selected.name &&
    shownMeta.dataset !== selected.dataset;
  const viewMeta: SampleMeta | null = metaMatches
    ? meta
    : pairPending
      ? shownMeta
      : null;

  const header = (
    <div className="app-header">
      <div>
        <h1 className="app-header__title">FISBe 3D Volume Viewer</h1>
        <p className="app-header__subtitle">
          Browse FlyLight instance-segmentation volumes (Zarr, CZYX)
        </p>
      </div>
      <div className="app-header__status">
        <span
          className={
            apiOk === true
              ? "app-header__dot app-header__dot--ok"
              : apiOk === false
                ? "app-header__dot app-header__dot--err"
                : "app-header__dot"
          }
        />
        API {apiOk === null ? "…" : apiOk ? "connected" : "offline"}
        {apiOk && !fisbeRootExists && (
          <span className="app-header__warn"> · FISBE_ROOT not found</span>
        )}
      </div>
    </div>
  );

  const main = (
    <div className="app-main">
      <div className="app-main__toolbar">
        <div className="app-main__tabs">
          <button
            type="button"
            className={
              activeTab === "slices"
                ? "app-main__tab app-main__tab--active"
                : "app-main__tab"
            }
            onClick={() => setActiveTab("slices")}
          >
            Slice / MIP Viewer
          </button>
          <button
            type="button"
            className={
              activeTab === "3d"
                ? "app-main__tab app-main__tab--active"
                : "app-main__tab"
            }
            onClick={() => setActiveTab("3d")}
          >
            3D Viewer
          </button>
          <button
            type="button"
            className={
              activeTab === "aggregate"
                ? "app-main__tab app-main__tab--active"
                : "app-main__tab"
            }
            onClick={() => setActiveTab("aggregate")}
          >
            Aggregate
          </button>
          <button
            type="button"
            className={
              activeTab === "sizes"
                ? "app-main__tab app-main__tab--active"
                : "app-main__tab"
            }
            onClick={() => setActiveTab("sizes")}
          >
            Instance sizes
          </button>
          <button
            type="button"
            className={
              activeTab === "synthetic"
                ? "app-main__tab app-main__tab--active"
                : "app-main__tab"
            }
            onClick={() => setActiveTab("synthetic")}
            title="Generate a synthetic tube sample from adjustable generator knobs"
          >
            Synthetic
          </button>
        </div>

        {predictionSets.length > 0 && activeTab !== "synthetic" && (
          <PredictionSetPicker
            sets={predictionSets}
            value={predictionSet}
            onChange={setPredictionSet}
          />
        )}
      </div>

      {/* Aggregate / Instance sizes span all samples — mounted on first visit,
          then kept mounted (hidden on other tabs) so per-prediction caches
          survive tab switches. */}
      {visitedTabs.has("aggregate") && (
        <div hidden={activeTab !== "aggregate"}>
          <AggregateHeatmap predictionSet={predictionSet} />
        </div>
      )}
      {visitedTabs.has("sizes") && (
        <div hidden={activeTab !== "sizes"}>
          <SizeHistograms predictionSet={predictionSet} />
        </div>
      )}
      {/* Synthetic keeps its knobs across tab switches; its viewers unmount when hidden. */}
      {visitedTabs.has("synthetic") && (
        <div hidden={activeTab !== "synthetic"}>
          <SyntheticGenerator
            selected={selected}
            active={activeTab === "synthetic"}
          />
        </div>
      )}
      {(activeTab === "slices" || activeTab === "3d") && (
        <>
          {!selected && (
            <p className="app-main__placeholder">
              Select a sample from the sidebar.
            </p>
          )}

          {selected && metaLoading && (
            <p className="app-main__placeholder">
              {selected.dataset === "h5j"
                ? "Loading volume metadata… (an h5j is decoded on first open, about 5–20 s)"
                : "Loading volume metadata…"}
            </p>
          )}

          {selected && metaError && (
            <p className="app-main__error">{metaError}</p>
          )}

          {viewMeta && <PairSwitch meta={viewMeta} onSelect={setSelected} />}

          {viewMeta && activeTab === "slices" && (
            <OrthoSliceViewer
              sampleName={viewMeta.name}
              dataset={viewMeta.dataset}
              meta={viewMeta}
              rawDisplay={rawDisplay}
              onRawDisplayChange={setRawDisplay}
            />
          )}

          {viewMeta && activeTab === "3d" && (
            <VolumeViewer3D
              sampleName={viewMeta.name}
              dataset={viewMeta.dataset}
              meta={viewMeta}
              rawDisplay={rawDisplay}
              onRawDisplayChange={setRawDisplay}
              predictionSet={predictionSet}
              predictedLabel={
                (() => {
                  const set = predictionSets.find((s) => s.id === predictionSet);
                  if (!set) return "Predicted instances";
                  if (set.kind === "numinst") return "Predicted numinst";
                  if (set.source === "ppp") return "Predicted instances (PatchPerPix)";
                  if (set.source === "nnunet") return "Predicted instances (nnU-Net)";
                  if (set.source === "oracle") return "Oracle instances (from GT)";
                  return "Predicted instances";
                })()
              }
              bodyFilterEnabled={
                !!predictionSet &&
                !(
                  predictionSets.find((s) => s.id === predictionSet)?.kind ===
                    "numinst" ||
                  predictionSet.startsWith("ppp-numinst:")
                )
              }
            />
          )}
        </>
      )}
    </div>
  );

  return (
    <Layout
      header={header}
      sidebar={
        <SampleBrowser
          samples={samples}
          selected={selected}
          onSelect={setSelected}
          loading={samplesLoading}
          onRefresh={handleRefreshSamples}
          refreshing={refreshing}
          refreshError={refreshError}
        />
      }
      main={main}
      rightPanel={
        // Aggregate / Instance sizes already cover all samples and Synthetic has
        // its own stats; hide the per-sample metrics column beside those tabs.
        activeTab === "aggregate" ||
        activeTab === "sizes" ||
        activeTab === "synthetic" ? undefined : (
          <MetricsPanel
            sampleName={
              selected ? `${selected.dataset}/${selected.name}` : null
            }
            toml={metrics?.toml ?? null}
            csv={metrics?.csv ?? null}
            leaderboard={metrics?.leaderboard ?? null}
            loading={metricsLoading}
            error={metricsError}
          />
        )
      }
    />
  );
}

export default App;
