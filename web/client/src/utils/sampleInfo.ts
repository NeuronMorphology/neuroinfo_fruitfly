import { SampleMeta } from "../api/client";

/** Up to 3 decimals without trailing zeros: 0.52, 1, 0.461. */
function trimNumber(v: number): string {
  return String(Number(v.toFixed(3)));
}

/** "0.52 × 0.52 × 1 µm" in X × Y × Z order. */
export function formatVoxelSize(meta: SampleMeta): string {
  const [vx, vy, vz] = meta.voxel_size_um ?? [0.44, 0.44, 0.44];
  return `${[vx, vy, vz].map(trimNumber).join(" × ")} µm`;
}

/** "Zarr v2, uint8 (raw >> 4), chunks 1×128×256×256, blosc/zstd". */
export function formatRawFormat(meta: SampleMeta): string | null {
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
