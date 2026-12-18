import { useEffect, useRef, useState } from "react";
import { AUTO_RAW_DISPLAY, RawDisplay, SampleMeta } from "../api/client";
import { useDebouncedValue } from "../hooks/useDebouncedValue";
import { h5jSignalP999 } from "../utils/sampleInfo";
import "./RawDisplayControl.css";

interface RawDisplayControlProps {
  value: RawDisplay;
  onChange: (value: RawDisplay) => void;
  meta: SampleMeta;
  /** BEM block of the host panel, for its group / label / button styles. */
  classPrefix: "ortho-viewer" | "volume-viewer-3d";
}

/** The default window, used until the user moves it (then Linear on an h5j starts at its p99.9). */
function isDefaultWindow(d: RawDisplay): boolean {
  return d.vmin === AUTO_RAW_DISPLAY.vmin && d.vmax === AUTO_RAW_DISPLAY.vmax;
}

/**
 * Raw intensity display: **Auto** (per-image percentile stretch, the default) or **Linear** with a min/max
 * window in raw units (12-bit for FlyLight). In Linear, an h5j and the uint8 zarr converted from it (shown ×16)
 * map one voxel to the same brightness, so bit-depth loss and clipping show. The window state lives in the
 * App, shared by both viewer tabs and kept across samples; slider moves are committed after 250 ms.
 */
export function RawDisplayControl({
  value,
  onChange,
  meta,
  classPrefix: p,
}: RawDisplayControlProps) {
  const units = meta.raw_units ?? { scale: 1, label: "stored", max: 4095 };
  const unitsName = units.label === "stored" ? "stored values" : `${units.label} units`;
  const p999 = h5jSignalP999(meta);

  // Sliders edit a local draft; the debounced draft is committed to the App.
  const [draft, setDraft] = useState(value);
  const committed = useRef(value);
  useEffect(() => {
    committed.current = value;
    setDraft(value);
  }, [value]);
  const debounced = useDebouncedValue(draft, 250);
  useEffect(() => {
    const c = committed.current;
    if (
      debounced.mode === c.mode &&
      (debounced.vmin !== c.vmin || debounced.vmax !== c.vmax) &&
      debounced.vmax > debounced.vmin
    ) {
      onChange(debounced);
    }
  }, [debounced, onChange]);

  const setMode = (mode: RawDisplay["mode"]) => {
    let next: RawDisplay = { ...draft, mode };
    if (mode === "linear" && isDefaultWindow(draft) && p999 != null) {
      next = { mode, vmin: 0, vmax: Math.max(1, p999) };
    }
    setDraft(next);
    onChange(next);
  };

  const setWindow = (vmin: number, vmax: number) => {
    const lo = Math.max(0, Math.min(vmin, units.max - 1));
    const hi = Math.max(lo + 1, Math.min(vmax, units.max));
    setDraft({ ...draft, vmin: lo, vmax: hi });
  };

  const linear = draft.mode === "linear";
  const btn = (active: boolean) =>
    active ? `${p}__btn ${p}__btn--active` : `${p}__btn`;

  return (
    <>
      <div className={`${p}__group`}>
        <span className={`${p}__label`}>Intensity</span>
        <div className={`${p}__btn-row`}>
          <button
            type="button"
            className={btn(!linear)}
            onClick={() => setMode("auto")}
            title="Per-image contrast stretch (1st–99.5th percentile + gamma)"
          >
            Auto
          </button>
          <button
            type="button"
            className={btn(linear)}
            onClick={() => setMode("linear")}
            title={`Linear window in ${unitsName}; same scale for an h5j and its converted zarrs`}
          >
            Linear ({unitsName})
          </button>
        </div>
      </div>

      {linear && (
        <div className={`${p}__group ${p}__group--slider raw-display`}>
          <span className={`${p}__label`}>
            Window {draft.vmin}–{draft.vmax} ({unitsName})
          </span>
          <div className="raw-display__row">
            <span className="raw-display__tag">min</span>
            <input
              type="range"
              min={0}
              max={units.max}
              value={Math.min(draft.vmin, units.max)}
              onChange={(e) => setWindow(Number(e.target.value), draft.vmax)}
            />
            <input
              className="raw-display__num"
              type="number"
              min={0}
              max={units.max}
              value={draft.vmin}
              onChange={(e) => setWindow(Number(e.target.value), draft.vmax)}
            />
          </div>
          <div className="raw-display__row">
            <span className="raw-display__tag">max</span>
            <input
              type="range"
              min={1}
              max={units.max}
              value={Math.min(draft.vmax, units.max)}
              onChange={(e) => setWindow(draft.vmin, Number(e.target.value))}
            />
            <input
              className="raw-display__num"
              type="number"
              min={1}
              max={units.max}
              value={draft.vmax}
              onChange={(e) => setWindow(draft.vmin, Number(e.target.value))}
            />
          </div>
          <span className="raw-display__hint">
            {units.scale !== 1
              ? `Stored ${meta.raw.dtype} × ${units.scale} = ${unitsName}. `
              : ""}
            {p999 != null && (
              <button
                type="button"
                className="raw-display__link"
                onClick={() => setWindow(0, Math.max(1, p999))}
              >
                Fit to p99.9 ({p999})
              </button>
            )}
          </span>
        </div>
      )}
    </>
  );
}
