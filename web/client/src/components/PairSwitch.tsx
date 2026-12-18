import { SampleMeta, SampleRef } from "../api/client";
import "./PairSwitch.css";

interface PairSwitchProps {
  meta: SampleMeta;
  onSelect: (ref: SampleRef) => void;
}

const H5J_DATASET = "h5j";

function label(dataset: string): string {
  return dataset === H5J_DATASET ? "h5j (source, 12-bit)" : dataset;
}

/**
 * "Same image: [h5j (source)] [mcfo20x_5k]": switch between a raw .h5j and the zarrs converted from it
 * (server `meta.paired`). The viewers keep axis, slice (mapped by µm), channel and display settings across
 * the switch because the samples share a name. Hidden when the sample has no pair.
 */
export function PairSwitch({ meta, onSelect }: PairSwitchProps) {
  const paired = meta.paired ?? [];
  if (paired.length === 0) return null;
  const all = [{ dataset: meta.dataset, name: meta.name }, ...paired];
  // Source first, then datasets in server (display) order.
  all.sort((a, b) =>
    a.dataset === H5J_DATASET ? -1 : b.dataset === H5J_DATASET ? 1 : 0,
  );
  return (
    <div className="pair-switch" role="group" aria-label="Same image in other datasets">
      <span className="pair-switch__label">Same image:</span>
      {all.map((s) => {
        const current = s.dataset === meta.dataset && s.name === meta.name;
        return (
          <button
            key={`${s.dataset}/${s.name}`}
            type="button"
            className={current ? "pair-switch__btn pair-switch__btn--active" : "pair-switch__btn"}
            disabled={current}
            onClick={() => onSelect({ dataset: s.dataset, name: s.name })}
            title={
              s.dataset === H5J_DATASET
                ? `Raw .h5j as decoded: all channels incl. reference, 12-bit values, native grid\n${s.name}`
                : `Converted zarr in ${s.dataset}\n${s.name}`
            }
          >
            {label(s.dataset)}
          </button>
        );
      })}
    </div>
  );
}
