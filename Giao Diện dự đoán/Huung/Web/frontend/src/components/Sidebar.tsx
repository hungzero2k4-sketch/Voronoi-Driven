import { useCallback, type KeyboardEvent } from "react";
import type { ParamName, ParamSpec } from "../api";
import { CameraAxes, IconCollapse } from "./Icons";
import { CAMERA_VIEWS, type CameraView } from "./viewHandle";

export type FormValues = Record<ParamName, string>;
export type FormErrors = Partial<Record<ParamName, string>>;

/** Validate the raw text of every field against the server-provided domain. */
export function validateForm(values: FormValues, specs: ParamSpec[]): FormErrors {
  const errors: FormErrors = {};
  const parsed: Partial<Record<ParamName, number>> = {};
  for (const spec of specs) {
    const raw = values[spec.name].trim();
    const v = Number(raw);
    // Plain decimal notation only (rejects "0x10", "0b11", "Infinity", ...).
    if (!/^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(raw) || !Number.isFinite(v)) {
      errors[spec.name] = "Enter a number";
      continue;
    }
    if (spec.integer && !Number.isInteger(v)) errors[spec.name] = "Must be an integer";
    else if (v < spec.min || v > spec.max) errors[spec.name] = `Allowed range ${spec.min}–${spec.max}`;
    parsed[spec.name] = v;
  }
  if (!errors.kz && !errors.ky && parsed.kz! > parsed.ky!) errors.kz = "kz must be ≤ ky";
  return errors;
}

function decimals(spec: ParamSpec): number {
  return spec.integer ? 0 : 2;
}

export function formatParam(spec: ParamSpec, v: number): string {
  return v.toFixed(decimals(spec));
}

interface Props {
  width: number;
  specs: ParamSpec[] | null;
  values: FormValues;
  errors: FormErrors;
  touched: Partial<Record<ParamName, boolean>>;
  canRun: boolean;
  running: boolean;
  onChange: (name: ParamName, value: string) => void;
  onBlur: (name: ParamName) => void;
  onRun: () => void;
  onCollapse: () => void;
  onCameraView: (view: CameraView) => void;
}

const GROUPS: { key: ParamSpec["group"]; title: string }[] = [
  { key: "voronoi", title: "Voronoi geometry" },
  { key: "structural", title: "Structural dimensions" },
];

export default function Sidebar(props: Props) {
  const { width, specs, values, errors, touched, canRun, running, onChange, onBlur, onRun, onCollapse, onCameraView } = props;
  const invalidCount = specs ? specs.filter((s) => errors[s.name]).length : 0;

  const step = useCallback(
    (spec: ParamSpec, direction: 1 | -1, coarse: boolean) => {
      const current = Number(values[spec.name]);
      if (!Number.isFinite(current)) return;
      const inc = (spec.integer ? 1 : spec.max - spec.min > 2 ? 0.1 : 0.01) * (coarse ? 10 : 1);
      const next = Math.min(spec.max, Math.max(spec.min, current + direction * inc));
      onChange(spec.name, formatParam(spec, next));
    },
    [values, onChange],
  );

  const onKeyDown = (spec: ParamSpec) => (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter") {
      e.preventDefault();
      if (canRun) onRun();
    } else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault();
      step(spec, e.key === "ArrowUp" ? 1 : -1, e.shiftKey);
    }
  };

  return (
    <aside className="sidebar" style={{ width }}>
      <div className="sidebar-header">
        <span>DESIGN PARAMETERS</span>
        <button className="icon-button" title="Collapse panel" onClick={onCollapse}>
          <IconCollapse />
        </button>
      </div>
      <div className="sidebar-body">
        {GROUPS.map((group) => (
          <section key={group.key}>
            <div className="group-title">{group.title}</div>
            {(specs ?? [])
              .filter((s) => s.group === group.key)
              .map((spec) => {
                const error = touched[spec.name] ? errors[spec.name] : undefined;
                const range = `${spec.min}–${spec.max}${spec.integer ? ", integer" : ""}${spec.name === "kz" ? ", ≤ ky" : ""}`;
                return (
                  <div className="param" key={spec.name}>
                    <label className="param-label" htmlFor={`p-${spec.name}`}>
                      <div className="param-name">{spec.name}</div>
                      <div className="param-range" title={range}>{range}</div>
                    </label>
                    <div className={`param-input${error ? " invalid" : ""}`}>
                      <input
                        id={`p-${spec.name}`}
                        type="text"
                        inputMode={spec.integer ? "numeric" : "decimal"}
                        autoComplete="off"
                        spellCheck={false}
                        value={values[spec.name]}
                        aria-invalid={Boolean(error)}
                        onChange={(e) => onChange(spec.name, e.target.value)}
                        onBlur={() => onBlur(spec.name)}
                        onKeyDown={onKeyDown(spec)}
                      />
                      {spec.unit && <span className="param-unit">{spec.unit}</span>}
                    </div>
                    {error && <div className="param-error">{error}</div>}
                  </div>
                );
              })}
          </section>
        ))}

        <button className="run-button" disabled={!canRun} onClick={onRun}>
          {running ? "Running…" : "Run prediction"}
        </button>
        <div className="validity">
          <span className={`dot ${!specs ? "" : invalidCount ? "err" : "ok"}`} />
          {!specs ? "Waiting for models" : invalidCount ? `${invalidCount} invalid parameter${invalidCount > 1 ? "s" : ""}` : "Valid parameters"}
        </div>
        <section className="camera-views" aria-labelledby="camera-views-heading">
          <h2 id="camera-views-heading" className="group-title">3D Views</h2>
          <div className="camera-view-grid">
            {Object.entries(CAMERA_VIEWS).map(([id, { label, direction }]) => (
              <button key={id} type="button" className={id === "iso" ? "camera-iso" : undefined} onClick={() => onCameraView(id as CameraView)}>
                <CameraAxes direction={direction} />
                {label}
              </button>
            ))}
          </div>
        </section>
      </div>
    </aside>
  );
}
