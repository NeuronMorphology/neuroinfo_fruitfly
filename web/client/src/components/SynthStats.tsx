import { useState } from "react";
import { SynthSummary } from "../api/client";

/** Stats of one generated preview: counts, foreground, PPP opening, noise, raw histogram. */

const CHANNEL_NAMES = ["ch0 (R)", "ch1 (G)", "ch2 (B)"];
const BAR_FILL = "#338ced";
const BAR_FILL_HOVER = "#84b9f3";
/** Below this share of a neuron's voxels surviving the PPP opening, flag it. */
const KEPT_WARN = 0.5;
const KEPT_WARN_TOTAL = 0.8;

const fmtInt = (v: number) => v.toLocaleString("en-US");

function fmtPct(v: number): string {
  const p = v * 100;
  if (p === 0) return "0 %";
  if (p < 0.01) return `${p.toExponential(1)} %`;
  if (p < 1) return `${p.toFixed(3)} %`;
  return `${p.toFixed(1)} %`;
}

function fmtCount(v: number): string {
  if (v >= 1e9) return `${v / 1e9}B`;
  if (v >= 1e6) return `${v / 1e6}M`;
  if (v >= 1e3) return `${v / 1e3}k`;
  return String(v);
}

function colourName(colour: number[]): string {
  return ["R", "G", "B"].filter((_, i) => colour[i]).join("+");
}

function colourCss(colour: number[]): string {
  return `rgb(${colour.map((c) => (c ? 235 : 40)).join(",")})`;
}

interface Hover {
  ch: number;
  level: number;
}

const W = 240;
const H = 120;
const PAD = { left: 30, right: 4, top: 6, bottom: 18 };

function barPath(x: number, y: number, w: number, base: number): string {
  const r = Math.min(4, w / 2, base - y);
  return `M${x},${base}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${base}Z`;
}

function RawHistogram({
  counts,
  ch,
  logMax,
  hover,
  onHover,
}: {
  counts: number[];
  ch: number;
  logMax: number;
  hover: Hover | null;
  onHover: (h: Hover | null) => void;
}) {
  const plotW = W - PAD.left - PAD.right;
  const plotH = H - PAD.top - PAD.bottom;
  const base = PAD.top + plotH;
  const band = plotW / counts.length;
  const barW = Math.min(24, band - 2);
  const yOf = (c: number) => base - (Math.log10(c + 1) / logMax) * plotH;
  const ticks = [0, 3, 6, 9].filter((k) => k <= logMax);
  return (
    <figure className="synth-hist">
      <figcaption className="synth-hist__title">{CHANNEL_NAMES[ch] ?? `ch${ch}`}</figcaption>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="synth-hist__svg"
        role="img"
        aria-label={`Voxel count per raw level, ${CHANNEL_NAMES[ch]}, log scale`}
        onMouseLeave={() => onHover(null)}
      >
        {ticks.map((k) => {
          const y = yOf(10 ** k);
          return (
            <g key={k}>
              <line x1={PAD.left} x2={W - PAD.right} y1={y} y2={y} className="synth-hist__grid" />
              <text x={PAD.left - 4} y={y + 3} className="synth-hist__tick" textAnchor="end">
                {fmtCount(10 ** k)}
              </text>
            </g>
          );
        })}
        {counts.map((c, level) => {
          const x = PAD.left + level * band + (band - barW) / 2;
          const y = yOf(c);
          const active = hover?.ch === ch && hover.level === level;
          return (
            <g key={level}>
              {c > 0 && (
                <path d={barPath(x, y, barW, base)} fill={active ? BAR_FILL_HOVER : BAR_FILL} />
              )}
              <rect
                x={PAD.left + level * band}
                y={PAD.top}
                width={band}
                height={plotH}
                fill="transparent"
                onMouseEnter={() => onHover({ ch, level })}
              />
            </g>
          );
        })}
        {[0, 5, 10, 15].filter((l) => l < counts.length).map((l) => (
          <text
            key={l}
            x={PAD.left + (l + 0.5) * band}
            y={H - 5}
            className="synth-hist__tick"
            textAnchor="middle"
          >
            {l}
          </text>
        ))}
      </svg>
    </figure>
  );
}

function Tile({
  label,
  value,
  sub,
  warn,
}: {
  label: string;
  value: string;
  sub?: string;
  warn?: string | null;
}) {
  return (
    <div className="synth-tile">
      <div className="synth-tile__label">{label}</div>
      <div className="synth-tile__value">{value}</div>
      {sub && <div className="synth-tile__sub">{sub}</div>}
      {warn && <div className="synth-tile__warn">⚠ {warn}</div>}
    </div>
  );
}

export function SynthStats({ summary }: { summary: SynthSummary }) {
  const [hover, setHover] = useState<Hover | null>(null);
  const { counts, volume, noise, timings } = summary;
  const logMax = Math.max(
    1,
    Math.ceil(Math.log10(Math.max(1, ...summary.raw_hist.flat()) + 1)),
  );
  const kept = volume.fg_kept_after_opening;
  const lowKept = summary.instances.filter((i) => i.kept_after_opening < KEPT_WARN).length;
  const haze = noise?.haze;
  const conf = noise?.confetti;
  const hoverCount = hover ? summary.raw_hist[hover.ch][hover.level] : 0;

  return (
    <div className="synth-stats">
      <div className="synth-tiles">
        <Tile
          label="Neurons placed"
          value={`${counts.n_instances} / ${counts.n_target}`}
          sub={`redraws ${counts.redraws} · skipped ${counts.skipped}`}
          warn={counts.skipped > 0 ? `${counts.skipped} neuron(s) never reached the min voxels` : null}
        />
        <Tile
          label="Foreground"
          value={fmtPct(volume.fg_fraction)}
          sub={`${fmtInt(volume.fg_voxels)} voxels of ${fmtInt(volume.voxels)}`}
        />
        <Tile
          label="Overlap"
          value={fmtPct(volume.overlap_fraction_of_fg)}
          sub={`of foreground (${fmtInt(volume.overlap_voxels)} voxels in ≥ 2 neurons)`}
        />
        <Tile
          label="Kept by PPP opening"
          value={fmtPct(kept)}
          sub="foreground left in gt_fg_rm_5 (ball(1) opening)"
          warn={
            kept < KEPT_WARN_TOTAL || lowKept > 0
              ? `${lowKept} neuron(s) keep < ${KEPT_WARN * 100} %; thin tubes are under-sampled as crop centres`
              : null
          }
        />
        <Tile
          label="Time"
          value={`${timings.total_s?.toFixed(1)} s`}
          sub={`generate ${timings.generate_s?.toFixed(1)} · write ${timings.write_s?.toFixed(1)} · stats ${timings.stats_s?.toFixed(1)}`}
        />
      </div>

      <div className="synth-noise">
        {noise ? (
          <>
            <span>
              <b>Haze</b>{" "}
              {haze
                ? `top level ${haze.haze_max}, threshold ${haze.haze_threshold}, scale ${haze.haze_period} vx, covers ${fmtPct(haze.haze_fraction)}`
                : "—"}
            </span>
            <span>
              <b>Blobs</b>{" "}
              {noise.blobs
                ? `${noise.blobs.count}, ${fmtPct(noise.blobs.voxels / volume.voxels)} of the volume`
                : "—"}
            </span>
            <span>
              <b>Confetti</b>{" "}
              {conf
                ? `bright ${fmtInt(conf.bright.spots)} spots (${conf.bright.density.toExponential(1)}/vx), dark ${fmtInt(conf.dark.spots)} spots (${conf.dark.density.toExponential(1)}/vx)`
                : "not baked (train volumes get it on the GPU)"}
            </span>
          </>
        ) : (
          <span>No noise layers (tubes only).</span>
        )}
      </div>

      <div className="synth-hists">
        {summary.raw_hist.map((h, ch) => (
          <RawHistogram
            key={ch}
            counts={h}
            ch={ch}
            logMax={logMax}
            hover={hover}
            onHover={setHover}
          />
        ))}
      </div>
      <p className="synth-hist__readout">
        {hover
          ? `${CHANNEL_NAMES[hover.ch]} · level ${hover.level} · ${fmtInt(hoverCount)} voxels (${fmtPct(hoverCount / volume.voxels)} of the volume)`
          : "Voxels per raw level (0–15), log scale. Hover a bar for its count."}
      </p>
      <details className="synth-details">
        <summary>Histogram values</summary>
        <div className="synth-table-wrap">
          <table className="synth-table">
            <thead>
              <tr>
                <th>Level</th>
                {summary.raw_hist.map((_, ch) => (
                  <th key={ch}>{CHANNEL_NAMES[ch]}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {summary.raw_hist[0].map((_, level) => (
                <tr key={level}>
                  <td>{level}</td>
                  {summary.raw_hist.map((h, ch) => (
                    <td key={ch}>{fmtInt(h[level])}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>

      <h4 className="synth-stats__heading">Neurons</h4>
      <div className="synth-table-wrap">
        <table className="synth-table synth-table--neurons">
          <thead>
            <tr>
              <th>#</th>
              <th>Colour</th>
              <th title="Base level (min–max over the voxels)">Level</th>
              <th>Voxels</th>
              <th title="Share of the neuron's voxels left by the PPP ball(1) opening">Kept</th>
              <th>Branches</th>
              <th title="Deepest branch order">Depth</th>
              <th>Root r</th>
              <th title="Centreline length inside the volume (voxels)">Cable</th>
              <th title="Branches cut where they leave the volume">Cut</th>
              <th>Start</th>
            </tr>
          </thead>
          <tbody>
            {summary.instances.map((i) => {
              const low = i.kept_after_opening < KEPT_WARN;
              return (
                <tr key={i.label}>
                  <td>{i.label}</td>
                  <td>
                    <span className="synth-swatch" style={{ background: colourCss(i.colour) }} />
                    {colourName(i.colour)}
                  </td>
                  <td>
                    {i.level_min === i.level_max
                      ? i.level
                      : `${i.level} (${i.level_min}–${i.level_max})`}
                  </td>
                  <td>{fmtInt(i.voxels)}</td>
                  <td className={low ? "synth-table__warn" : undefined}>
                    {low ? "⚠ " : ""}
                    {fmtPct(i.kept_after_opening)}
                  </td>
                  <td>{i.branches}</td>
                  <td>{i.max_order}</td>
                  <td>{i.root_radius.toFixed(2)}</td>
                  <td>{fmtInt(Math.round(i.cable_length))}</td>
                  <td>{i.truncated_branches}</td>
                  <td>{i.start_kind}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
