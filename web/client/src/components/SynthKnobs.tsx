import { useEffect, useState } from "react";
import { SynthField, SynthParams, SynthSchema } from "../api/client";

/** Knob panel of the Synthetic tab: one collapsible section per schema section. */

interface SynthKnobsProps {
  schema: SynthSchema;
  params: SynthParams;
  /** Values of the preset / sample last loaded; differing knobs are marked. */
  baseline: SynthParams | null;
  onChange: (field: SynthField, value: unknown) => void;
  disabled?: boolean;
}

const OPEN_BY_DEFAULT = new Set([
  "Volume",
  "Neurons",
  "Paths",
  "Branching",
  "Thickness",
  "Brightness",
]);

export function fieldValue(params: SynthParams, f: SynthField): unknown {
  return params[f.group]?.[f.name];
}

function same(a: unknown, b: unknown): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

function isNum(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

/** Client-side copy of the server's bounds checks (the server re-checks). */
export function fieldProblem(f: SynthField, value: unknown): string | null {
  const bound = (v: unknown): string | null => {
    if (!isNum(v)) return "not a number";
    if ((f.kind === "int" || f.kind === "int_range" || f.kind === "shape") && !Number.isInteger(v))
      return "must be an integer";
    if (f.min != null && v < f.min) return `below ${f.min}`;
    if (f.max != null && v > f.max) return `above ${f.max}`;
    return null;
  };
  switch (f.kind) {
    case "int":
    case "float":
      return bound(value);
    case "shape": {
      if (!Array.isArray(value) || value.length !== 3) return "needs Z, Y, X";
      return value.map(bound).find(Boolean) ?? null;
    }
    case "optional_range":
    case "range":
    case "int_range": {
      if (f.kind === "optional_range" && value == null) return null;
      if (!Array.isArray(value) || value.length !== 2) return "needs low and high";
      const p = value.map(bound).find(Boolean);
      if (p) return p;
      return (value[0] as number) > (value[1] as number) ? "low is above high" : null;
    }
    case "list": {
      if (!Array.isArray(value) || value.length === 0) return "needs at least one entry";
      return value.map(bound).find(Boolean) ?? null;
    }
    default:
      return null;
  }
}

function formatNumber(v: number): string {
  if (!Number.isFinite(v)) return "";
  if (v !== 0 && Math.abs(v) < 1e-3) return v.toExponential();
  return String(Number(v.toPrecision(8)));
}

interface NumberFieldProps {
  value: number;
  onChange: (v: number) => void;
  min?: number;
  max?: number;
  step?: number | "any";
  integer?: boolean;
  invalid?: boolean;
  disabled?: boolean;
  ariaLabel: string;
}

/** Number input that keeps the typed text while it is not (yet) a valid number. */
function NumberField({
  value,
  onChange,
  min,
  max,
  step,
  integer,
  invalid,
  disabled,
  ariaLabel,
}: NumberFieldProps) {
  const [text, setText] = useState(formatNumber(value));
  useEffect(() => {
    setText((prev) => (Number(prev) === value && prev !== "" ? prev : formatNumber(value)));
  }, [value]);
  return (
    <input
      type="number"
      className={invalid ? "synth-num synth-num--invalid" : "synth-num"}
      value={text}
      min={min}
      max={max}
      step={step ?? (integer ? 1 : "any")}
      disabled={disabled}
      aria-label={ariaLabel}
      onChange={(e) => {
        setText(e.target.value);
        const v = Number(e.target.value);
        if (e.target.value.trim() !== "" && Number.isFinite(v)) {
          onChange(integer ? Math.round(v) : v);
        }
      }}
    />
  );
}

interface WidgetProps {
  field: SynthField;
  value: unknown;
  onChange: (value: unknown) => void;
  invalid: boolean;
  disabled?: boolean;
}

function RangeInputs({ field, value, onChange, invalid, disabled }: WidgetProps) {
  const pair = Array.isArray(value) ? (value as number[]) : [0, 0];
  const integer = field.kind === "int_range";
  const step = field.log ? "any" : field.step;
  return (
    <div className="synth-range">
      {[0, 1].map((i) => (
        <span key={i} className="synth-range__end">
          {i === 1 && <span className="synth-range__dash">–</span>}
          <NumberField
            value={pair[i]}
            min={field.min}
            max={field.max}
            step={step}
            integer={integer}
            invalid={invalid}
            disabled={disabled}
            ariaLabel={`${field.label} ${i === 0 ? "low" : "high"}`}
            onChange={(v) => {
              const next = [...pair];
              next[i] = v;
              onChange(next);
            }}
          />
        </span>
      ))}
    </div>
  );
}

function Widget(props: WidgetProps) {
  const { field, value, onChange, invalid, disabled } = props;
  switch (field.kind) {
    case "bool":
      return (
        <label className="synth-check">
          <input
            type="checkbox"
            checked={Boolean(value)}
            disabled={disabled}
            onChange={(e) => onChange(e.target.checked)}
          />
          {value ? "on" : "off"}
        </label>
      );
    case "choice":
      return (
        <select
          className="synth-select"
          value={String(value)}
          disabled={disabled}
          aria-label={field.label}
          onChange={(e) => onChange(e.target.value)}
        >
          {(field.choices ?? [String(value)]).map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
      );
    case "int":
    case "float": {
      const v = isNum(value) ? value : 0;
      const slider = field.min != null && field.max != null && !field.log;
      return (
        <div className="synth-scalar">
          {slider && (
            <input
              type="range"
              min={field.min}
              max={field.max}
              step={field.step ?? (field.kind === "int" ? 1 : "any")}
              value={v}
              disabled={disabled}
              aria-label={`${field.label} slider`}
              onChange={(e) => onChange(Number(e.target.value))}
            />
          )}
          <NumberField
            value={v}
            min={field.min}
            max={field.max}
            step={field.step}
            integer={field.kind === "int"}
            invalid={invalid}
            disabled={disabled}
            ariaLabel={field.label}
            onChange={onChange}
          />
        </div>
      );
    }
    case "range":
    case "int_range":
      return <RangeInputs {...props} />;
    case "optional_range": {
      const on = value != null;
      return (
        <div className="synth-optional">
          <label className="synth-check">
            <input
              type="checkbox"
              checked={on}
              disabled={disabled}
              onChange={(e) => onChange(e.target.checked ? [0.1, 3] : null)}
            />
            {on ? "on" : "off"}
          </label>
          {on && <RangeInputs {...props} />}
        </div>
      );
    }
    case "shape": {
      const dims = Array.isArray(value) ? (value as number[]) : [0, 0, 0];
      return (
        <div className="synth-shape">
          {["Z", "Y", "X"].map((axis, i) => (
            <label key={axis} className="synth-shape__dim">
              <span>{axis}</span>
              <NumberField
                value={dims[i]}
                min={field.min}
                max={field.max}
                integer
                invalid={invalid}
                disabled={disabled}
                ariaLabel={`${field.label} ${axis}`}
                onChange={(v) => {
                  const next = [...dims];
                  next[i] = v;
                  onChange(next);
                }}
              />
            </label>
          ))}
        </div>
      );
    }
    case "list": {
      const items = Array.isArray(value) ? (value as number[]) : [];
      const maxLen = field.max_len ?? 8;
      return (
        <div className="synth-list">
          {items.map((item, i) => (
            <label key={i} className="synth-list__item" title={`order ${i}`}>
              <span>{i}</span>
              <NumberField
                value={item}
                min={field.min}
                max={field.max}
                step={field.step}
                invalid={invalid}
                disabled={disabled}
                ariaLabel={`${field.label}, order ${i}`}
                onChange={(v) => {
                  const next = [...items];
                  next[i] = v;
                  onChange(next);
                }}
              />
            </label>
          ))}
          <span className="synth-list__buttons">
            <button
              type="button"
              className="synth-mini-btn"
              disabled={disabled || items.length >= maxLen}
              title="Add a deeper branch order"
              onClick={() => onChange([...items, 0.2])}
            >
              +
            </button>
            <button
              type="button"
              className="synth-mini-btn"
              disabled={disabled || items.length <= 1}
              title="Remove the deepest branch order"
              onClick={() => onChange(items.slice(0, -1))}
            >
              −
            </button>
          </span>
        </div>
      );
    }
    default:
      return <JsonWidget {...props} />;
  }
}

/** Fallback for generator fields the schema has no widget for. */
function JsonWidget({ field, value, onChange, disabled }: WidgetProps) {
  const [text, setText] = useState(JSON.stringify(value));
  const [bad, setBad] = useState(false);
  useEffect(() => setText(JSON.stringify(value)), [value]);
  return (
    <input
      className={bad ? "synth-num synth-num--invalid synth-json" : "synth-num synth-json"}
      value={text}
      disabled={disabled}
      aria-label={field.label}
      onChange={(e) => {
        setText(e.target.value);
        try {
          onChange(JSON.parse(e.target.value));
          setBad(false);
        } catch {
          setBad(true);
        }
      }}
    />
  );
}

export function SynthKnobs({
  schema,
  params,
  baseline,
  onChange,
  disabled,
}: SynthKnobsProps) {
  return (
    <div className="synth-knobs">
      {schema.sections.map((section) => {
        const fields = schema.fields.filter((f) => f.section === section);
        if (fields.length === 0) return null;
        const changed = baseline
          ? fields.filter((f) => !same(fieldValue(params, f), fieldValue(baseline, f))).length
          : 0;
        return (
          <details
            key={section}
            className="synth-section"
            open={OPEN_BY_DEFAULT.has(section)}
          >
            <summary className="synth-section__title">
              {section}
              {changed > 0 && (
                <span className="synth-section__changed">{changed} changed</span>
              )}
            </summary>
            <div className="synth-section__body">
              {fields.map((f) => {
                const value = fieldValue(params, f);
                const problem = fieldProblem(f, value);
                const base = baseline ? fieldValue(baseline, f) : undefined;
                const modified = baseline != null && !same(value, base);
                return (
                  <div
                    key={`${f.group}.${f.name}`}
                    className={modified ? "synth-field synth-field--modified" : "synth-field"}
                  >
                    <div className="synth-field__head">
                      <span className="synth-field__label" title={`${f.group}.${f.name}`}>
                        {f.label}
                      </span>
                      {modified && (
                        <button
                          type="button"
                          className="synth-mini-btn synth-field__reset"
                          disabled={disabled}
                          title={`Back to ${JSON.stringify(base)}`}
                          onClick={() => onChange(f, base)}
                        >
                          reset
                        </button>
                      )}
                    </div>
                    <Widget
                      field={f}
                      value={value}
                      invalid={problem != null}
                      disabled={disabled}
                      onChange={(v) => onChange(f, v)}
                    />
                    {problem && <div className="synth-field__problem">{problem}</div>}
                    {f.help && <div className="synth-field__help">{f.help}</div>}
                  </div>
                );
              })}
            </div>
          </details>
        );
      })}
    </div>
  );
}
