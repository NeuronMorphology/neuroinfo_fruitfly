import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  getSampleSynthParams,
  getSynthJob,
  getSynthPreset,
  getSynthSchema,
  AUTO_RAW_DISPLAY,
  RawDisplay,
  saveSynthPreset,
  SampleRef,
  startSynthPreview,
  SYNTH_PREVIEW_DATASET,
  SynthField,
  SynthParams,
  SynthRequest,
  SynthSaveResult,
  SynthSchema,
  SynthSummary,
} from "../api/client";
import { useSampleMeta } from "../hooks/useSample";
import { OrthoSliceViewer } from "./OrthoSliceViewer";
import { SynthKnobs, fieldProblem, fieldValue } from "./SynthKnobs";
import { SynthStats } from "./SynthStats";
import { VolumeViewer3D } from "./VolumeViewer3D";
import "./SyntheticGenerator.css";

/**
 * Synthetic tab: knobs for the simple_tubes generator (synthetic/simple_tubes), a Generate
 * button that renders one sample on the server with the real generator, and the result in
 * the normal 3D / slice viewers plus stats for judging whether it suits training.
 */

interface SyntheticGeneratorProps {
  /** Sidebar selection, for "Load from selected sample". */
  selected: SampleRef | null;
  /** False while another tab is shown: knob state stays, the viewers unmount. */
  active: boolean;
}

interface HistoryEntry {
  summary: SynthSummary;
  request: SynthRequest;
  label: string;
}

/** Matches SYNTH_PREVIEW_KEEP on the server: older previews are deleted there. */
const HISTORY_MAX = 5;
const POLL_MS = 1000;

function cloneParams(p: SynthParams): SynthParams {
  return JSON.parse(JSON.stringify(p)) as SynthParams;
}

function pickParams(src: SynthParams): SynthParams {
  return {
    geometry: { ...src.geometry },
    render: { ...src.render },
    noise: { ...src.noise },
  };
}

export function SyntheticGenerator({ selected, active }: SyntheticGeneratorProps) {
  const [schema, setSchema] = useState<SynthSchema | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [params, setParams] = useState<SynthParams | null>(null);
  const [baseline, setBaseline] = useState<SynthParams | null>(null);
  const [basePreset, setBasePreset] = useState("simple_v1");
  const [loadedFrom, setLoadedFrom] = useState("");
  const [presetChoice, setPresetChoice] = useState("");
  const [seed, setSeed] = useState(0);
  const [index, setIndex] = useState(0);
  const [jobId, setJobId] = useState<string | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const [genError, setGenError] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [currentId, setCurrentId] = useState<string | null>(null);
  const [view, setView] = useState<"3d" | "slices">("3d");
  const [rawDisplay, setRawDisplay] = useState<RawDisplay>(AUTO_RAW_DISPLAY);
  const [saveName, setSaveName] = useState("");
  const [saveNote, setSaveNote] = useState("");
  const [saveConflict, setSaveConflict] = useState(false);
  const [saveResult, setSaveResult] = useState<SynthSaveResult | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [copied, setCopied] = useState<string | null>(null);
  // Request of the running job, recorded with its result (for "knobs" restore / dirty check).
  const pendingRequest = useRef<SynthRequest | null>(null);

  const current = history.find((h) => h.summary.id === currentId) ?? null;
  const previewRef = useMemo(
    () => (currentId ? { dataset: SYNTH_PREVIEW_DATASET, name: currentId } : null),
    [currentId],
  );
  const { meta, error: metaError } = useSampleMeta(previewRef, null);
  const metaMatches = meta != null && meta.name === currentId;

  const refreshSchema = useCallback(() => {
    return getSynthSchema().then((s) => {
      setSchema(s);
      return s;
    });
  }, []);

  const applyValues = useCallback(
    (values: SynthParams, from: string, base: string) => {
      const p = pickParams(values);
      setParams(p);
      setBaseline(cloneParams(p));
      setBasePreset(base);
      setLoadedFrom(from);
    },
    [],
  );

  const loadPreset = useCallback(
    (name: string) => {
      setLoadError(null);
      getSynthPreset(name)
        .then((p) => {
          applyValues(p, name, p.preset);
          setPresetChoice(name);
          if (p.preview?.seed != null) setSeed(p.preview.seed);
          if (p.preview?.index != null) setIndex(p.preview.index);
        })
        .catch((err: unknown) =>
          setLoadError(err instanceof Error ? err.message : String(err)),
        );
    },
    [applyValues],
  );

  useEffect(() => {
    refreshSchema()
      .then((s) => loadPreset(s.default_preset))
      .catch((err: unknown) =>
        setLoadError(err instanceof Error ? err.message : String(err)),
      );
  }, [refreshSchema, loadPreset]);

  // Poll the running job.
  useEffect(() => {
    if (!jobId) return;
    let cancelled = false;
    const tick = () => {
      getSynthJob(jobId)
        .then((st) => {
          if (cancelled) return;
          setElapsed(st.elapsed_s);
          if (st.status === "running") return;
          setJobId(null);
          if (st.status === "error" || !st.result) {
            setGenError(st.error ?? "generation failed");
            return;
          }
          const result = st.result;
          setHistory((prev) => {
            const req = pendingRequest.current;
            const entry: HistoryEntry = {
              summary: result,
              request: req ?? {
                preset: result.params.preset,
                seed: result.seed,
                index: result.index,
                ...pickParams(result.params),
              },
              label: `seed ${result.seed} · idx ${result.index}`,
            };
            return [entry, ...prev].slice(0, HISTORY_MAX);
          });
          setCurrentId(result.id);
        })
        .catch((err: unknown) => {
          if (cancelled) return;
          setJobId(null);
          setGenError(err instanceof Error ? err.message : String(err));
        });
    };
    tick();
    const timer = window.setInterval(tick, POLL_MS);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [jobId]);

  const request: SynthRequest | null = params
    ? { preset: basePreset, seed, index, ...params }
    : null;

  const problems = useMemo(() => {
    if (!schema || !params) return [];
    return schema.fields
      .map((f) => {
        const p = fieldProblem(f, fieldValue(params, f));
        return p ? `${f.label}: ${p}` : null;
      })
      .filter((p): p is string => p != null);
  }, [schema, params]);

  const voxels = useMemo(() => {
    const shape = params?.geometry.shape;
    return Array.isArray(shape) ? (shape as number[]).reduce((a, b) => a * b, 1) : 0;
  }, [params]);

  const dirty =
    current != null && request != null && JSON.stringify(current.request) !== JSON.stringify(request);

  const generate = () => {
    if (!request) return;
    setGenError(null);
    setElapsed(0);
    pendingRequest.current = JSON.parse(JSON.stringify(request)) as SynthRequest;
    startSynthPreview(request)
      .then((r) => setJobId(r.job_id))
      .catch((err: unknown) =>
        setGenError(err instanceof Error ? err.message : String(err)),
      );
  };

  const onFieldChange = (f: SynthField, value: unknown) => {
    setParams((prev) => {
      if (!prev) return prev;
      return { ...prev, [f.group]: { ...prev[f.group], [f.name]: value } };
    });
  };

  const loadFromSample = () => {
    if (!selected) return;
    setLoadError(null);
    getSampleSynthParams(selected.name, selected.dataset)
      .then((p) => {
        applyValues(p, p.source, "simple_v1");
        setPresetChoice("");
        setSeed(p.seed);
        setIndex(p.index);
      })
      .catch((err: unknown) =>
        setLoadError(err instanceof Error ? err.message : String(err)),
      );
  };

  const restore = (entry: HistoryEntry) => {
    const r = entry.request;
    setParams(pickParams(r));
    setBasePreset(r.preset);
    setSeed(r.seed);
    setIndex(r.index);
  };

  const exportJson = (): string => {
    if (!params) return "{}";
    const render = { ...params.render };
    delete render.confetti; // per split in builds (--confetti-splits)
    return JSON.stringify(
      { preset: basePreset, geometry: params.geometry, render, noise: params.noise },
      null,
      2,
    );
  };

  const copy = (text: string, what: string) => {
    navigator.clipboard
      .writeText(text)
      .then(() => {
        setCopied(what);
        window.setTimeout(() => setCopied(null), 1500);
      })
      .catch(() => setCopied("copy failed (select the text instead)"));
  };

  const savePreset = (overwrite: boolean) => {
    if (!request) return;
    setSaveError(null);
    setSaveResult(null);
    saveSynthPreset({ ...request, name: saveName.trim(), note: saveNote, overwrite })
      .then((res) => {
        setSaveResult(res);
        setSaveConflict(false);
        setPresetChoice(res.name);
        setLoadedFrom(res.name);
        if (params) setBaseline(cloneParams(params));
        refreshSchema().catch(() => undefined);
      })
      .catch((err: unknown) => {
        const msg = err instanceof Error ? err.message : String(err);
        if (msg.includes("exists")) setSaveConflict(true);
        else setSaveError(msg);
      });
  };

  const busy = jobId != null;
  const lastTime = history[0]?.summary.timings.total_s;

  if (loadError && !schema) {
    return <p className="app-main__error">Synthetic generator unavailable: {loadError}</p>;
  }
  if (!schema || !params) {
    return <p className="app-main__placeholder">Loading generator parameters…</p>;
  }

  return (
    <div className="synth">
      <aside className="synth__panel">
        <div className="synth__panel-top">
          <label className="synth__row">
            <span className="synth__row-label">Preset</span>
            <select
              className="synth-select"
              value={presetChoice}
              disabled={busy}
              onChange={(e) => e.target.value && loadPreset(e.target.value)}
            >
              <option value="" disabled>
                {presetChoice ? "" : loadedFrom || "choose…"}
              </option>
              <optgroup label="Built-in">
                {schema.builtin_presets.map((p) => (
                  <option key={p} value={p}>
                    {p}
                  </option>
                ))}
              </optgroup>
              {schema.saved_presets.length > 0 && (
                <optgroup label={`Saved (${schema.preset_dir})`}>
                  {schema.saved_presets.map((p) => (
                    <option key={p} value={p}>
                      {p}
                    </option>
                  ))}
                </optgroup>
              )}
            </select>
          </label>
          <button
            type="button"
            className="synth-btn"
            disabled={busy || !selected}
            onClick={loadFromSample}
            title={
              selected
                ? `Seed, index and parameters stored with ${selected.dataset}/${selected.name}`
                : "Select a simple_v1 / simple_v2 sample in the sidebar"
            }
          >
            Load from selected sample
          </button>
          <p className="synth__hint">
            Knobs start from <b>{loadedFrom || "—"}</b>
            {basePreset !== loadedFrom ? ` (base ${basePreset})` : ""}. Changed knobs are
            marked; “reset” goes back to the loaded value.
          </p>
          {loadError && <p className="synth__error">{loadError}</p>}

          <div className="synth__seed">
            <label className="synth__row">
              <span className="synth__row-label">Seed</span>
              <input
                type="number"
                className="synth-num"
                min={0}
                step={1}
                value={seed}
                disabled={busy}
                onChange={(e) => setSeed(Math.max(0, Math.round(Number(e.target.value) || 0)))}
              />
            </label>
            <label className="synth__row">
              <span className="synth__row-label" title="Sample seed = seed × 1,000,000 + index">
                Index
              </span>
              <input
                type="number"
                className="synth-num"
                min={0}
                step={1}
                value={index}
                disabled={busy}
                onChange={(e) => setIndex(Math.max(0, Math.round(Number(e.target.value) || 0)))}
              />
            </label>
            <button
              type="button"
              className="synth-btn"
              disabled={busy}
              title="Random index (same seed): a new sample with the same knobs"
              onClick={() => setIndex(Math.floor(Math.random() * 1_000_000))}
            >
              Random
            </button>
          </div>
          <p className="synth__hint">
            Same seed and index with a changed knob = the same sample with only that change
            (geometry and noise use separate random streams).
          </p>

          <button
            type="button"
            className={dirty || !current ? "synth-generate synth-generate--ready" : "synth-generate"}
            disabled={busy || problems.length > 0}
            onClick={generate}
          >
            {busy ? `Generating… ${elapsed.toFixed(0)} s` : "Generate"}
          </button>
          <p className="synth__hint">
            {busy
              ? lastTime
                ? `Last one took ${lastTime.toFixed(0)} s.`
                : "A full 400 × 600 × 600 volume takes about 15–25 s."
              : `${voxels.toLocaleString("en-US")} voxels${
                  voxels > schema.max_voxels ? " (over the limit)" : ""
                }${current && !dirty ? " · matches the preview shown" : ""}`}
          </p>
          {problems.length > 0 && (
            <ul className="synth__problems">
              {problems.map((p) => (
                <li key={p}>{p}</li>
              ))}
            </ul>
          )}
          {genError && <p className="synth__error">{genError}</p>}
        </div>

        <SynthKnobs
          schema={schema}
          params={params}
          baseline={baseline}
          disabled={busy}
          onChange={onFieldChange}
        />

        <details className="synth-section synth-export">
          <summary className="synth-section__title">Save / export</summary>
          <div className="synth-section__body">
            <label className="synth__row">
              <span className="synth__row-label">Name</span>
              <input
                className="synth-num synth-text"
                value={saveName}
                placeholder="e.g. simple_v3"
                onChange={(e) => {
                  setSaveName(e.target.value);
                  setSaveConflict(false);
                }}
              />
            </label>
            <label className="synth__row">
              <span className="synth__row-label">Note</span>
              <input
                className="synth-num synth-text"
                value={saveNote}
                placeholder="optional"
                onChange={(e) => setSaveNote(e.target.value)}
              />
            </label>
            <div className="synth__buttons">
              <button
                type="button"
                className="synth-btn"
                disabled={!saveName.trim() || problems.length > 0}
                onClick={() => savePreset(false)}
              >
                Save preset
              </button>
              {saveConflict && (
                <button type="button" className="synth-btn synth-btn--warn" onClick={() => savePreset(true)}>
                  Overwrite {saveName.trim()}
                </button>
              )}
              <button type="button" className="synth-btn" onClick={() => copy(exportJson(), "JSON")}>
                Copy JSON
              </button>
            </div>
            <p className="synth__hint">
              Saves to <code>{schema.preset_dir}/&lt;name&gt;.json</code> (all knobs except
              confetti, which builds set per split).
            </p>
            {saveConflict && <p className="synth__error">A preset with that name exists.</p>}
            {saveError && <p className="synth__error">{saveError}</p>}
            {saveResult && (
              <div className="synth__saved">
                <p>
                  Saved <code>{saveResult.path}</code>. Build a dataset with it:
                </p>
                {Object.entries(saveResult.commands).map(([k, cmd]) => (
                  <div key={k} className="synth__cmd">
                    <code>{cmd}</code>
                    <button type="button" className="synth-mini-btn" onClick={() => copy(cmd, k)}>
                      copy
                    </button>
                  </div>
                ))}
              </div>
            )}
            {copied && <p className="synth__hint">Copied {copied}.</p>}
          </div>
        </details>
      </aside>

      <section className="synth__result">
        {history.length > 0 && (
          <div className="synth__history" aria-label="Recent previews">
            <span className="synth__row-label">Previews</span>
            {history.map((h) => (
              <span
                key={h.summary.id}
                className={
                  h.summary.id === currentId
                    ? "synth-chip synth-chip--active"
                    : "synth-chip"
                }
              >
                <button
                  type="button"
                  className="synth-chip__main"
                  title={`${h.summary.id} · ${h.summary.created}`}
                  onClick={() => setCurrentId(h.summary.id)}
                >
                  {h.summary.created.slice(11, 19)} · {h.label}
                </button>
                <button
                  type="button"
                  className="synth-chip__restore"
                  disabled={busy}
                  title="Put this preview's knobs back into the panel"
                  onClick={() => restore(h)}
                >
                  knobs
                </button>
              </span>
            ))}
          </div>
        )}

        {!current && (
          <p className="app-main__placeholder">
            Set the knobs and press <b>Generate</b>. The sample opens here in the 3D and
            slice viewers, with stats below.
          </p>
        )}

        {current && (
          <>
            <div className="synth__view-toggle">
              <div className="app-main__tabs">
                <button
                  type="button"
                  className={view === "3d" ? "app-main__tab app-main__tab--active" : "app-main__tab"}
                  onClick={() => setView("3d")}
                >
                  3D
                </button>
                <button
                  type="button"
                  className={view === "slices" ? "app-main__tab app-main__tab--active" : "app-main__tab"}
                  onClick={() => setView("slices")}
                >
                  Slices / MIP
                </button>
              </div>
              <span className="synth__hint">
                {current.summary.id} · seed {current.summary.seed} · index {current.summary.index} ·{" "}
                {current.summary.shape.join(" × ")}
                {dirty ? " · knobs changed since this preview" : ""}
              </span>
            </div>
            {metaError && <p className="app-main__error">{metaError}</p>}
            {active && metaMatches && meta && currentId && (
              view === "3d" ? (
                <VolumeViewer3D
                  sampleName={currentId}
                  dataset={SYNTH_PREVIEW_DATASET}
                  meta={meta}
                  predictionSet={null}
                  rawDisplay={rawDisplay}
                  onRawDisplayChange={setRawDisplay}
                />
              ) : (
                <OrthoSliceViewer
                  sampleName={currentId}
                  dataset={SYNTH_PREVIEW_DATASET}
                  meta={meta}
                  rawDisplay={rawDisplay}
                  onRawDisplayChange={setRawDisplay}
                />
              )
            )}
            <SynthStats summary={current.summary} />
          </>
        )}
      </section>
    </div>
  );
}

