import { useEffect, useMemo, useRef, useState } from "react";
import {
  AxisKind,
  ChannelParam,
  Dataset,
  mipUrl,
  RawDisplay,
  rawChannelChoices,
  SampleMeta,
  sliceUrl,
} from "../api/client";
import { useDebouncedValue } from "../hooks/useDebouncedValue";
import {
  CHANNEL_GAIN_MAX,
  CHANNEL_GAIN_MIN,
  ChannelGains,
  DEFAULT_BRIGHTNESS,
  DEFAULT_CHANNEL_GAINS,
  DEFAULT_CONTRAST,
  DISPLAY_MAX,
  DISPLAY_MIN,
} from "../utils/displayAdjust";
import {
  h5jValuesLine,
  mapSliceIndex,
  sampleAcquisitionLine,
} from "../utils/sampleInfo";
import { RawDisplayControl } from "./RawDisplayControl";
import { SliceImage } from "./SliceImage";
import "./OrthoSliceViewer.css";

const AXES: AxisKind[] = ["z", "y", "x"];

interface OrthoSliceViewerProps {
  sampleName: string;
  dataset: Dataset;
  meta: SampleMeta;
  /** Raw intensity mapping, shared with the 3D viewer (App state). */
  rawDisplay: RawDisplay;
  onRawDisplayChange: (value: RawDisplay) => void;
}

function axisSize(meta: SampleMeta, axis: AxisKind): number {
  const [, z, y, x] = meta.raw.shape;
  if (axis === "z") return z;
  if (axis === "y") return y;
  return x;
}

/**
 * CSS aspect-ratio (width/height) for a 2D plane in physical µm.
 * Slice PNGs are index-space; the browser stretches them into this box.
 * - XY (axis z) / Z-MIP: image is Y×X → (Nx·vx) / (Ny·vy)
 * - XZ (axis y): image is Z×X → (Nx·vx) / (Nz·vz)
 * - YZ (axis x): image is Z×Y → (Ny·vy) / (Nz·vz)
 */
function physicalPlaneAspect(
  meta: SampleMeta,
  axis: AxisKind,
): number {
  const [, nz, ny, nx] = meta.raw.shape;
  const [vx, vy, vz] = meta.voxel_size_um ?? [0.44, 0.44, 0.44];
  if (axis === "z") {
    return (nx * vx) / (ny * vy);
  }
  if (axis === "y") {
    return (nx * vx) / (nz * vz);
  }
  return (ny * vy) / (nz * vz);
}

export function OrthoSliceViewer({
  sampleName,
  dataset,
  meta,
  rawDisplay,
  onRawDisplayChange,
}: OrthoSliceViewerProps) {
  const [channel, setChannel] = useState<ChannelParam>("all");
  const [channelGains, setChannelGains] = useState<ChannelGains>(
    DEFAULT_CHANNEL_GAINS,
  );
  const [brightness, setBrightness] = useState(DEFAULT_BRIGHTNESS);
  const [contrast, setContrast] = useState(DEFAULT_CONTRAST);
  const [axis, setAxis] = useState<AxisKind>("z");
  const [index, setIndex] = useState(0);
  const [showGt, setShowGt] = useState(false);
  // "all" merges every gt_instances channel into one colored MIP; it is only
  // valid in MIP mode (slice_to_png can't project channel=all), so it is coerced
  // back to a single channel when leaving MIP mode.
  const [gtChannel, setGtChannel] = useState<number | "all">(0);
  const [gtOpacity, setGtOpacity] = useState(55);
  const [viewMode, setViewMode] = useState<"slice" | "mip">("slice");
  const hasGt = meta.gt_instances != null;

  const maxIndex = useMemo(
    () => Math.max(0, axisSize(meta, axis) - 1),
    [meta, axis],
  );

  // MIP is a Z-projection (XY plane); slices use the selected axis.
  const planeAspect = useMemo(
    () => physicalPlaneAspect(meta, viewMode === "mip" ? "z" : axis),
    [meta, viewMode, axis],
  );

  const debouncedIndex = useDebouncedValue(index, 200);

  const setAxisAndCenter = (nextAxis: AxisKind) => {
    const nextMax = Math.max(0, axisSize(meta, nextAxis) - 1);
    setAxis(nextAxis);
    setIndex(Math.floor(nextMax / 2));
  };

  // Meta of the previous sample, to tell a pair switch (same name, other dataset) from a new sample.
  const prevMetaRef = useRef<SampleMeta | null>(null);
  useEffect(() => {
    const prev = prevMetaRef.current;
    prevMetaRef.current = meta;
    if (prev != null && prev.name === meta.name && prev.dataset !== meta.dataset) {
      // Same image in another dataset (h5j <-> converted zarr): keep view mode, axis, channel and display
      // settings, and move to the same physical plane (grids differ for resampled sets such as r044).
      setIndex((i) => mapSliceIndex(i, prev, meta, axis));
      setChannel((c) =>
        typeof c === "number" && c >= meta.raw.shape[0] ? "all" : c,
      );
      if (meta.gt_instances == null) setShowGt(false);
      return;
    }
    setIndex(Math.floor(maxIndex / 2));
    setChannelGains(DEFAULT_CHANNEL_GAINS);
    setBrightness(DEFAULT_BRIGHTNESS);
    setContrast(DEFAULT_CONTRAST);
    setShowGt(false);
    // meta/axis/maxIndex are read for the new sample only.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sampleName, dataset]);

  const gtChannelCount = meta.gt_instances?.shape[0] ?? 0;

  const channelChoices = rawChannelChoices(meta);

  const rawImageUrl = useMemo(() => {
    if (channel === "off") return null;
    if (viewMode === "mip") {
      return mipUrl(sampleName, {
        dataset,
        volume: "raw",
        channel,
        display: rawDisplay,
      });
    }
    return sliceUrl(sampleName, {
      dataset,
      volume: "raw",
      channel,
      axis,
      index: debouncedIndex,
      display: rawDisplay,
    });
  }, [sampleName, dataset, channel, axis, debouncedIndex, viewMode, rawDisplay]);

  const gtImageUrl = useMemo(() => {
    if (!hasGt || !showGt) return null;
    if (viewMode === "mip") {
      return mipUrl(sampleName, { dataset, volume: "gt", channel: gtChannel });
    }
    // Slices are per-channel; "all" has no slice equivalent, fall back to ch 0.
    const sliceChannel = gtChannel === "all" ? 0 : gtChannel;
    return sliceUrl(sampleName, {
      dataset,
      volume: "gt",
      channel: sliceChannel,
      axis,
      index: debouncedIndex,
    });
  }, [
    sampleName,
    dataset,
    hasGt,
    showGt,
    gtChannel,
    axis,
    debouncedIndex,
    viewMode,
  ]);

  // "all" is MIP-only; drop back to a single channel when switching to slices.
  useEffect(() => {
    if (viewMode !== "mip" && gtChannel === "all") setGtChannel(0);
  }, [viewMode, gtChannel]);

  return (
    <div className="ortho-viewer">
      <div className="ortho-viewer__controls">
        <div className="ortho-viewer__group">
          <span className="ortho-viewer__label">View</span>
          <div className="ortho-viewer__btn-row">
            <button
              type="button"
              className={
                viewMode === "slice"
                  ? "ortho-viewer__btn ortho-viewer__btn--active"
                  : "ortho-viewer__btn"
              }
              onClick={() => setViewMode("slice")}
            >
              Slice
            </button>
            <button
              type="button"
              className={
                viewMode === "mip"
                  ? "ortho-viewer__btn ortho-viewer__btn--active"
                  : "ortho-viewer__btn"
              }
              onClick={() => setViewMode("mip")}
            >
              MIP
            </button>
          </div>
        </div>

        <div className="ortho-viewer__group">
          <span className="ortho-viewer__label">Channel</span>
          <div className="ortho-viewer__btn-row">
            {channelChoices.map(({ id, label }) => (
              <button
                key={label}
                type="button"
                className={
                  channel === id
                    ? "ortho-viewer__btn ortho-viewer__btn--active"
                    : "ortho-viewer__btn"
                }
                onClick={() => setChannel(id)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <RawDisplayControl
          value={rawDisplay}
          onChange={onRawDisplayChange}
          meta={meta}
          classPrefix="ortho-viewer"
        />

        {channel === "all" && (
          <>
            <div className="ortho-viewer__group ortho-viewer__group--slider">
              <span className="ortho-viewer__label">
                Red intensity ({channelGains.r}%)
              </span>
              <input
                type="range"
                min={CHANNEL_GAIN_MIN}
                max={CHANNEL_GAIN_MAX}
                value={channelGains.r}
                onChange={(e) =>
                  setChannelGains({
                    ...channelGains,
                    r: Number(e.target.value),
                  })
                }
              />
            </div>
            <div className="ortho-viewer__group ortho-viewer__group--slider">
              <span className="ortho-viewer__label">
                Green intensity ({channelGains.g}%)
              </span>
              <input
                type="range"
                min={CHANNEL_GAIN_MIN}
                max={CHANNEL_GAIN_MAX}
                value={channelGains.g}
                onChange={(e) =>
                  setChannelGains({
                    ...channelGains,
                    g: Number(e.target.value),
                  })
                }
              />
            </div>
            <div className="ortho-viewer__group ortho-viewer__group--slider">
              <span className="ortho-viewer__label">
                Blue intensity ({channelGains.b}%)
              </span>
              <input
                type="range"
                min={CHANNEL_GAIN_MIN}
                max={CHANNEL_GAIN_MAX}
                value={channelGains.b}
                onChange={(e) =>
                  setChannelGains({
                    ...channelGains,
                    b: Number(e.target.value),
                  })
                }
              />
            </div>
          </>
        )}

        <div className="ortho-viewer__group ortho-viewer__group--slider">
          <span className="ortho-viewer__label">Brightness ({brightness}%)</span>
          <input
            type="range"
            min={DISPLAY_MIN}
            max={DISPLAY_MAX}
            value={brightness}
            onChange={(e) => setBrightness(Number(e.target.value))}
          />
        </div>

        <div className="ortho-viewer__group ortho-viewer__group--slider">
          <span className="ortho-viewer__label">Contrast ({contrast}%)</span>
          <input
            type="range"
            min={DISPLAY_MIN}
            max={DISPLAY_MAX}
            value={contrast}
            onChange={(e) => setContrast(Number(e.target.value))}
          />
        </div>

        {viewMode === "slice" && (
          <div className="ortho-viewer__group">
            <span className="ortho-viewer__label">Axis</span>
            <div className="ortho-viewer__btn-row">
              {AXES.map((a) => (
                <button
                  key={a}
                  type="button"
                  className={
                    axis === a
                      ? "ortho-viewer__btn ortho-viewer__btn--active"
                      : "ortho-viewer__btn"
                  }
                  onClick={() => setAxisAndCenter(a)}
                >
                  {a.toUpperCase()}
                </button>
              ))}
            </div>
          </div>
        )}

        {viewMode === "slice" && (
          <div className="ortho-viewer__group ortho-viewer__group--slider">
            <span className="ortho-viewer__label">
              {axis.toUpperCase()} = {index} / {maxIndex}
            </span>
            <input
              type="range"
              min={0}
              max={maxIndex}
              value={index}
              onChange={(e) => setIndex(Number(e.target.value))}
            />
          </div>
        )}

        {hasGt && (
          <div className="ortho-viewer__group">
            <label className="ortho-viewer__checkbox">
              <input
                type="checkbox"
                checked={showGt}
                onChange={(e) => setShowGt(e.target.checked)}
              />
              Show GT overlay
            </label>
            {showGt && (
              <div className="ortho-viewer__btn-row">
                {viewMode === "mip" && (
                  <button
                    type="button"
                    className={
                      gtChannel === "all"
                        ? "ortho-viewer__btn ortho-viewer__btn--active"
                        : "ortho-viewer__btn"
                    }
                    onClick={() => setGtChannel("all")}
                  >
                    All
                  </button>
                )}
                {Array.from({ length: gtChannelCount }, (_, i) => (
                  <button
                    key={i}
                    type="button"
                    className={
                      gtChannel === i
                        ? "ortho-viewer__btn ortho-viewer__btn--active"
                        : "ortho-viewer__btn"
                    }
                    onClick={() => setGtChannel(i)}
                  >
                    GT {i}
                  </button>
                ))}
              </div>
            )}
            {showGt && (
              <div className="ortho-viewer__group ortho-viewer__group--slider">
                <span className="ortho-viewer__label">
                  GT opacity ({gtOpacity}%)
                </span>
                <input
                  type="range"
                  min={0}
                  max={100}
                  value={gtOpacity}
                  onChange={(e) => setGtOpacity(Number(e.target.value))}
                />
              </div>
            )}
          </div>
        )}
      </div>

      <div className="ortho-viewer__canvas">
        {rawImageUrl ? (
          <SliceImage
            key={rawImageUrl}
            className="ortho-viewer__img"
            url={rawImageUrl}
            alt={`${sampleName} raw ${viewMode}`}
            brightness={brightness}
            contrast={contrast}
            channelGains={channel === "all" ? channelGains : undefined}
            aspectRatio={planeAspect}
          />
        ) : (
          <p className="ortho-viewer__placeholder">Raw channel off</p>
        )}
        {gtImageUrl && (
          <SliceImage
            key={gtImageUrl}
            className="ortho-viewer__img ortho-viewer__img--overlay"
            url={gtImageUrl}
            alt={`${sampleName} gt overlay`}
            brightness={brightness}
            contrast={contrast}
            opacity={gtOpacity / 100}
            aspectRatio={planeAspect}
          />
        )}
      </div>

      <p className="ortho-viewer__meta">
        Raw shape (C,Z,Y,X): {meta.raw.shape.join(" × ")}
        {hasGt && meta.gt_instances
          ? ` · GT instances: ${meta.gt_instances.shape[0]} channel${
              meta.gt_instances.shape[0] !== 1 ? "s" : ""
            }`
          : " · no GT"}
      </p>
      <p className="ortho-viewer__meta">{sampleAcquisitionLine(meta)}</p>
      {meta.h5j && (
        <p className="ortho-viewer__meta">
          {h5jValuesLine(meta)} · Source: {meta.h5j.source}
        </p>
      )}
    </div>
  );
}
