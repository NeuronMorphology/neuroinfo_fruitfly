import { AxisKind, rawChannelChoices, SampleMeta } from "../api/client";

/** Up to 3 decimals without trailing zeros: 0.52, 1, 0.461. */
function trimNumber(v: number): string {
  return String(Number(v.toFixed(3)));
}

/** "0.52 × 0.52 × 1 µm" in X × Y × Z order. */
export function formatVoxelSize(meta: SampleMeta): string {
  const [vx, vy, vz] = meta.voxel_size_um ?? [0.44, 0.44, 0.44];
  return `${[vx, vy, vz].map(trimNumber).join(" × ")} µm`;
}

/**
 * "h5j 13.4 MB, HEVC gray12le, 3 signal + 1 ref → uint16 12-bit, decoded as is" for an h5j sample, else
 * "Zarr v2, uint8 (raw >> 4), chunks 1×128×256×256, blosc/zstd".
 */
export function formatRawFormat(meta: SampleMeta): string | null {
  const h = meta.h5j;
  if (h) {
    const kinds = meta.channel_kinds ?? [];
    const nRef = kinds.filter((k) => k === "reference").length;
    const nSignal = kinds.length - nRef;
    const fmts = [...new Set(h.pix_fmt ?? [])].join("/");
    return [
      `h5j ${(h.file_bytes / 1e6).toFixed(1)} MB`,
      `HEVC ${fmts}`,
      `${nSignal} signal${nRef ? ` + ${nRef} ref` : ""} → ${meta.raw.dtype} ${h.bits ?? "?"}-bit, decoded as is`,
    ].join(", ");
  }
  const f = meta.raw_format;
  if (!f) return null;
  const dtype =
    f.u8_shift != null && f.dtype === "uint8"
      ? `uint8 (raw >> ${f.u8_shift})`
      : f.dtype;
  return [
    `Zarr v${f.zarr_format}`,
    dtype,
    `chunks ${f.chunks.join("×")}`,
    f.compressor,
  ]
    .filter(Boolean)
    .join(", ");
}

/** Footer line: voxel size · magnification · raw storage format. */
export function sampleAcquisitionLine(meta: SampleMeta): string {
  const format = formatRawFormat(meta);
  return [
    `Voxel (X,Y,Z): ${formatVoxelSize(meta)}`,
    `Magnification: ${meta.magnification ?? "unknown"}`,
    format ? `Format: ${format}` : null,
  ]
    .filter(Boolean)
    .join(" · ");
}

/** "Values (min–max, p99.9): R 0–4094 (130) · G … · Ref 0–4095 (1292)" from the h5j decode; null otherwise. */
export function h5jValuesLine(meta: SampleMeta): string | null {
  const stats = meta.h5j?.channel_stats;
  if (!stats || stats.length === 0) return null;
  const labels = rawChannelChoices(meta)
    .filter((c) => typeof c.id === "number")
    .map((c) => c.label);
  const parts = stats.map(
    (st, i) => `${labels[i] ?? `C${i}`} ${st.min}–${st.max} (${st["p99.9"]})`,
  );
  return `${meta.h5j?.bits ?? 12}-bit values per channel, min–max (p99.9): ${parts.join(" · ")}`;
}

/** Highest p99.9 over the signal channels of an h5j (a starting linear window); null otherwise. */
export function h5jSignalP999(meta: SampleMeta): number | null {
  const stats = meta.h5j?.channel_stats;
  if (!stats) return null;
  const vals = stats
    .filter((_, i) => meta.channel_kinds?.[i] !== "reference")
    .map((st) => st["p99.9"]);
  return vals.length ? Math.max(...vals) : null;
}

function axisVoxel(meta: SampleMeta, axis: AxisKind): number {
  const [vx, vy, vz] = meta.voxel_size_um ?? [0.44, 0.44, 0.44];
  return axis === "z" ? vz : axis === "y" ? vy : vx;
}

function axisLength(meta: SampleMeta, axis: AxisKind): number {
  const [, z, y, x] = meta.raw.shape;
  return axis === "z" ? z : axis === "y" ? y : x;
}

/**
 * Slice ``index`` along ``axis`` of ``from`` -> the index of the same physical plane in ``to`` (the same image on
 * another grid, e.g. an h5j and its 0.44 µm resampled zarr): voxel centres in µm, rounded and clamped.
 */
export function mapSliceIndex(
  index: number,
  from: SampleMeta,
  to: SampleMeta,
  axis: AxisKind,
): number {
  const um = (index + 0.5) * axisVoxel(from, axis);
  const mapped = Math.round(um / axisVoxel(to, axis) - 0.5);
  return Math.max(0, Math.min(axisLength(to, axis) - 1, mapped));
}
