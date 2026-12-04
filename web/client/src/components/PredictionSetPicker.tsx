import { useMemo } from "react";
import { PredictionSet } from "../api/client";

/** Picker groups in display order; a set without `source` counts as BiaPy. */
const SOURCE_GROUPS: { source: NonNullable<PredictionSet["source"]>; label: string }[] = [
  { source: "biapy", label: "BiaPy" },
  { source: "ppp", label: "PatchPerPix" },
  { source: "nnunet", label: "nnU-Net" },
  { source: "oracle", label: "Oracle (from GT)" },
];

interface Folder {
  key: string;
  label: string;
  source: NonNullable<PredictionSet["source"]>;
  sets: PredictionSet[];
}

const folderKey = (s: PredictionSet) => s.folder ?? s.id;
const settingOf = (s: PredictionSet) => s.setting ?? s.name;

function settingLabel(s: PredictionSet): string {
  const splits = s.splits?.length ? ` (${s.splits.join("+")})` : "";
  return `${settingOf(s)}${splits}${s.best_val ? " · best val" : ""}`;
}

/** Results folders in server order, each with its sets in server order. */
function groupFolders(sets: PredictionSet[]): Folder[] {
  const byKey = new Map<string, Folder>();
  for (const s of sets) {
    const key = folderKey(s);
    let f = byKey.get(key);
    if (!f) {
      f = { key, label: s.folder_name ?? s.name, source: s.source ?? "biapy", sets: [] };
      byKey.set(key, f);
    }
    f.sets.push(s);
  }
  return [...byKey.values()];
}

interface PredictionSetPickerProps {
  sets: PredictionSet[];
  value: string | null;
  onChange: (id: string) => void;
}

/**
 * Two-level prediction picker: a results folder (one row per folder under metrics/), then a
 * decode setting inside it. Switching folders keeps the same setting name when the new folder
 * has it, so e.g. rep1/rep2/rep3 can be flipped at one decode setting.
 */
export function PredictionSetPicker({ sets, value, onChange }: PredictionSetPickerProps) {
  const folders = useMemo(() => groupFolders(sets), [sets]);
  const current = sets.find((s) => s.id === value) ?? null;
  const folder = current ? folders.find((f) => f.key === folderKey(current)) ?? null : null;

  const pickFolder = (key: string) => {
    const next = folders.find((f) => f.key === key);
    if (!next) return;
    const same = current
      ? next.sets.find((s) => settingOf(s) === settingOf(current))
      : undefined;
    onChange((same ?? next.sets[0]).id);
  };

  return (
    <div className="app-main__pred-set">
      <label className="app-main__pred-set-field">
        <span className="app-main__pred-set-label">Predictions</span>
        <select
          value={folder?.key ?? ""}
          onChange={(e) => pickFolder(e.target.value)}
          title={folder?.key ?? ""}
        >
          {!folder && <option value="">—</option>}
          {SOURCE_GROUPS.map(({ source, label }) => {
            const group = folders.filter((f) => f.source === source);
            if (group.length === 0) return null;
            return (
              <optgroup key={source} label={label}>
                {group.map((f) => (
                  <option key={f.key} value={f.key} title={f.key}>
                    {f.label}
                  </option>
                ))}
              </optgroup>
            );
          })}
        </select>
      </label>
      <label className="app-main__pred-set-field">
        <span className="app-main__pred-set-label">Decode</span>
        <select
          value={current?.id ?? ""}
          onChange={(e) => onChange(e.target.value)}
          disabled={!folder || folder.sets.length < 2}
          title={current?.path ?? ""}
        >
          {!folder && <option value="">—</option>}
          {folder?.sets.map((s) => (
            <option key={s.id} value={s.id} title={s.path}>
              {settingLabel(s)}
              {s.default ? " (default)" : ""}
            </option>
          ))}
        </select>
      </label>
    </div>
  );
}
