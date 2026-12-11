import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent as RPointerEvent } from "react";
import {
  fetchConfig, fetchInpModel, fetchStatus, predict, ApiError,
  type Config, type InpModel, type ParamName, type Params, type Prediction,
} from "./api";
import { cssGradient, formatValue, legendTicks } from "./colormap";
import {
  IconContour, IconExitFullscreen, IconExpand, IconFit, IconFullscreen, IconGeometry, IconReset, IconSolid,
} from "./components/Icons";
import Sidebar, { formatParam, validateForm, type FormValues } from "./components/Sidebar";
import type { CameraView, ModelViewHandle, ViewHandle } from "./components/viewHandle";
import { ContourView, GeometryView } from "./components/Views2D";
import InpView, { SECTION_COLORS, type VoronoiRibs } from "./components/InpView";

type Mode = "geometry" | "contour" | "model";

const SIDEBAR_MIN = 210;
const SIDEBAR_MAX = 460;
const SIDEBAR_DEFAULT = 248;
const EMPTY_FORM: FormValues = { nx: "", kx: "", ky: "", kz: "", T_STIFF: "", STIFF_H: "", T_SKIN: "" };

function stored<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    return raw === null ? fallback : (JSON.parse(raw) as T);
  } catch {
    return fallback;
  }
}

function Colorbar({ min, max, side = "right" }: { min: number; max: number; side?: "left" | "right" }) {
  const ticks = legendTicks(min, max);
  const gradient = useMemo(() => cssGradient(), []);
  return (
    <div className={`overlay colorbar${side === "left" ? " left" : ""}`}>
      <div className="cb-title">U3 (normalised)</div>
      <div className="cb-body">
        <div className="cb-bar" style={{ background: gradient }} />
        <div className="cb-ticks">
          {ticks.map((v, i) => (
            <div key={i} className="cb-tick" style={{ top: `${(i / (ticks.length - 1)) * 100}%` }}>
              <span className="cb-mark" />
              <span className="cb-label">{formatValue(v)}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

export default function App() {
  // ---- backend / models -----------------------------------------------------
  const [config, setConfig] = useState<Config | null>(null);
  const [backendError, setBackendError] = useState<string | null>(null);

  // ---- form -----------------------------------------------------------------
  const [values, setValues] = useState<FormValues>(EMPTY_FORM);
  const [touched, setTouched] = useState<Partial<Record<ParamName, boolean>>>({});
  const specs = config?.parameters ?? null;
  const errors = useMemo(() => (specs ? validateForm(values, specs) : {}), [values, specs]);
  const formValid = Boolean(specs) && Object.keys(errors).length === 0;

  // ---- prediction -----------------------------------------------------------
  const [result, setResult] = useState<Prediction | null>(null);
  const [running, setRunning] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  // ---- view state (display only, never triggers inference) -------------------
  const [mode, setMode] = useState<Mode>("geometry");
  const [showRibs, setShowRibs] = useState(false);
  const [showSkin, setShowSkin] = useState(true);
  const [showBorders, setShowBorders] = useState(true);
  const [showInpMesh, setShowInpMesh] = useState(true);
  const [showBc, setShowBc] = useState(false);
  const [showContour, setShowContour] = useState(true);
  const [ribSource, setRibSource] = useState<"voronoi" | "inp">("voronoi");
  const [ribStats, setRibStats] = useState<{ ribElements: number; edgeElements: number } | null>(null);
  // Abaqus input model, fetched once the first time its view is opened.
  const [inpModel, setInpModel] = useState<InpModel | null>(null);
  const [inpError, setInpError] = useState<string | null>(null);
  const inpRequested = useRef(false);
  const [hover, setHover] = useState<{ x: number; y: number; u3?: number } | null>(null);
  const [fullscreen, setFullscreen] = useState(false);
  const [sidebarWidth, setSidebarWidth] = useState(() => {
    const w = Number(stored("sidebar.width", SIDEBAR_DEFAULT));
    return Number.isFinite(w) ? Math.min(SIDEBAR_MAX, Math.max(SIDEBAR_MIN, w)) : SIDEBAR_DEFAULT;
  });
  const [collapsed, setCollapsed] = useState(() => stored("sidebar.collapsed", false));
  const [dragging, setDragging] = useState(false);
  const [windowWidth, setWindowWidth] = useState(() => window.innerWidth);
  useEffect(() => {
    const onResize = () => setWindowWidth(window.innerWidth);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);
  const sidebarMax = Math.max(SIDEBAR_MIN, Math.min(SIDEBAR_MAX, Math.round(windowWidth * 0.45)));
  const effectiveSidebarWidth = Math.min(sidebarWidth, sidebarMax);

  const viewportRef = useRef<HTMLDivElement>(null);
  const viewContour = useRef<ViewHandle>(null);
  const viewGeometry = useRef<ViewHandle>(null);
  const viewModel = useRef<ModelViewHandle>(null);
  const activeView = () =>
    ({ geometry: viewGeometry, contour: viewContour, model: viewModel })[mode].current;
  const onCameraView = (view: CameraView) => {
    viewModel.current?.setView(view);
    setMode("model");
  };

  useEffect(() => localStorage.setItem("sidebar.width", JSON.stringify(sidebarWidth)), [sidebarWidth]);
  useEffect(() => localStorage.setItem("sidebar.collapsed", JSON.stringify(collapsed)), [collapsed]);

  const run = useCallback(
    async (formValues: FormValues, cfg: Config) => {
      const errs = validateForm(formValues, cfg.parameters);
      if (Object.keys(errs).length) {
        setTouched(Object.fromEntries(cfg.parameters.map((p) => [p.name, true])));
        return;
      }
      const params = Object.fromEntries(cfg.parameters.map((p) => [p.name, Number(formValues[p.name])])) as Params;
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;
      setRunning(true);
      setRunError(null);
      try {
        const prediction = await predict(params, controller.signal);
        setResult(prediction);
      } catch (e) {
        if ((e as Error).name === "AbortError") return;
        if (e instanceof ApiError && e.fields) setTouched(Object.fromEntries(Object.keys(e.fields).map((k) => [k, true])));
        setRunError((e as Error).message || "Inference failed");
      } finally {
        if (abortRef.current === controller) {
          abortRef.current = null;
          setRunning(false);
        }
      }
    },
    [],
  );

  // Wait for the backend to load the checkpoints, then run the default design once.
  useEffect(() => {
    let cancelled = false;
    let timer = 0;
    const poll = async () => {
      try {
        const status = await fetchStatus();
        if (cancelled) return;
        if (status.error) return setBackendError(status.error);
        if (!status.ready) {
          timer = window.setTimeout(poll, 800);
          return;
        }
        const cfg = await fetchConfig();
        if (cancelled) return;
        const defaults = Object.fromEntries(cfg.parameters.map((p) => [p.name, formatParam(p, p.default)])) as FormValues;
        setBackendError(null);
        setConfig(cfg);
        setValues(defaults);
        run(defaults, cfg);
      } catch {
        if (cancelled) return;
        setBackendError("Inference server not reachable — retrying");
        timer = window.setTimeout(poll, 1500);
      }
    };
    poll();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [run]);

  useEffect(() => {
    if (mode !== "model" || inpRequested.current) return;
    inpRequested.current = true;
    fetchInpModel()
      .then(setInpModel)
      .catch((e: Error) => {
        inpRequested.current = false; // allow a retry on the next visit
        setInpError(e.message || "Could not load the .inp model");
      });
  }, [mode]);

  const onChange = useCallback((name: ParamName, value: string) => {
    setValues((v) => ({ ...v, [name]: value }));
    setTouched((t) => ({ ...t, [name]: true }));
  }, []);
  const onBlur = useCallback((name: ParamName) => setTouched((t) => ({ ...t, [name]: true })), []);
  const onRun = useCallback(() => {
    if (config) run(values, config);
  }, [config, run, values]);

  // Result shown is for different parameters than the form currently holds?
  const stale = useMemo(() => {
    if (!result || !specs) return false;
    return specs.some((p) => Number(values[p.name]) !== result.params[p.name]);
  }, [result, specs, values]);

  // ---- sidebar resize -------------------------------------------------------
  const startResize = (e: RPointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    const startX = e.clientX;
    const startW = effectiveSidebarWidth;
    const target = e.currentTarget;
    target.setPointerCapture(e.pointerId);
    setDragging(true);
    document.body.classList.add("col-resizing");
    const move = (ev: PointerEvent) => {
      setSidebarWidth(Math.round(Math.min(sidebarMax, Math.max(SIDEBAR_MIN, startW + ev.clientX - startX))));
    };
    const end = () => {
      setDragging(false);
      document.body.classList.remove("col-resizing");
      target.removeEventListener("pointermove", move);
      target.removeEventListener("pointerup", end);
      target.removeEventListener("pointercancel", end);
    };
    target.addEventListener("pointermove", move);
    target.addEventListener("pointerup", end);
    target.addEventListener("pointercancel", end);
  };

  // ---- fullscreen -----------------------------------------------------------
  useEffect(() => {
    const onChange = () => setFullscreen(document.fullscreenElement === viewportRef.current);
    document.addEventListener("fullscreenchange", onChange);
    return () => document.removeEventListener("fullscreenchange", onChange);
  }, []);
  const toggleFullscreen = () => {
    if (document.fullscreenElement) document.exitFullscreen();
    else viewportRef.current?.requestFullscreen().catch(() => undefined);
  };

  const onFieldHover = useCallback(
    (pt: { x: number; y: number } | null) => {
      const f = result?.mode;
      if (!pt || !f) return setHover(null);
      const col = Math.round((pt.x - f.x0) / f.dx);
      const row = Math.round((pt.y - f.y0) / f.dy);
      setHover({ ...pt, u3: f.u3[row * f.nx + col] });
    },
    [result],
  );
  const onGeometryHover = useCallback((pt: { x: number; y: number } | null) => setHover(pt), []);
  useEffect(() => setHover(null), [mode]);

  const field = result?.mode ?? null;
  const geometry = result?.geometry ?? null;
  // Stiffeners of the current design, generated by LHS_case.collect_interior_stiffener_segments (backend).
  const voronoiRibs = useMemo<VoronoiRibs | null>(
    () => (geometry && result && config
      ? { segments: geometry.segments, stiffH: result.params.STIFF_H, W: config.plate.W, H: config.plate.H }
      : null),
    [geometry, result, config],
  );
  const ready = Boolean(config);

  let statusDot = "busy";
  let statusText = "Loading models…";
  if (backendError) {
    statusDot = "err";
    statusText = backendError;
  } else if (running) {
    statusText = "Running inference…";
  } else if (runError) {
    statusDot = "err";
    statusText = runError;
  } else if (ready) {
    statusDot = "ok";
    statusText = `Models ready | ${config!.models.load.name} + ${config!.models.mode.name}`;
  }

  return (
    <div className="app">
      <header className="titlebar">
        VORONOI&nbsp;<span className="muted">/</span>&nbsp;Structural Analysis
      </header>

      <div className="workspace">
        {!collapsed && (
          <>
            <Sidebar
              width={effectiveSidebarWidth}
              specs={specs}
              values={values}
              errors={errors}
              touched={touched}
              canRun={ready && formValid && !running}
              running={running}
              onChange={onChange}
              onBlur={onBlur}
              onRun={onRun}
              onCollapse={() => setCollapsed(true)}
              onCameraView={onCameraView}
            />
            <div
              className={`resizer${dragging ? " dragging" : ""}`}
              onPointerDown={startResize}
              onDoubleClick={() => setSidebarWidth(SIDEBAR_DEFAULT)}
              title="Drag to resize · double-click to restore"
            />
          </>
        )}

        <main className="main">
          <div className="toolbar">
            {collapsed && (
              <>
                <button className="tb-button icon-only" title="Show design parameters" onClick={() => setCollapsed(false)}>
                  <IconExpand />
                </button>
                <div className="sep" />
              </>
            )}
            <button className={`tb-button${mode === "geometry" ? " active" : ""}`} onClick={() => setMode("geometry")} title="Plate and Voronoi stiffener layout">
              <IconGeometry /><span className="label">Geometry</span>
            </button>
            <button className={`tb-button${mode === "contour" ? " active" : ""}`} onClick={() => setMode("contour")} title="U3 contour on the XY plane">
              <IconContour /><span className="label">2D Contour</span>
            </button>
            <button className={`tb-button${mode === "model" ? " active" : ""}`} onClick={() => setMode("model")} title="Panel assembly with the predicted buckling shape">
              <IconSolid /><span className="label">3D Model</span>
            </button>
            <div className="spacer" />
            <button className="tb-button" disabled={!result} onClick={() => activeView()?.fit()} title="Fit model to view">
              <IconFit /><span className="label">Fit view</span>
            </button>
            <button className="tb-button" disabled={!result} onClick={() => activeView()?.reset()} title="Reset view">
              <IconReset /><span className="label">Reset</span>
            </button>
            <button className="tb-button" onClick={toggleFullscreen} title={fullscreen ? "Exit full screen (Esc)" : "Full screen viewport"}>
              {fullscreen ? <IconExitFullscreen /> : <IconFullscreen />}<span className="label">{fullscreen ? "Exit" : "Fullscreen"}</span>
            </button>
          </div>

          <div className="viewport" ref={viewportRef}>
            {running && <div className="busy-indicator" />}

            <div className={`view-layer${mode === "geometry" ? "" : " hidden"}`}>
              <GeometryView
                ref={viewGeometry}
                geometry={geometry}
                params={result?.params ?? null}
                plate={config?.plate ?? null}
                onHover={onGeometryHover}
              />
            </div>
            <div className={`view-layer${mode === "contour" ? "" : " hidden"}`}>
              <ContourView ref={viewContour} field={field} geometry={geometry} showRibs={showRibs} onHover={onFieldHover} />
            </div>

            <div className={`view-layer${mode === "model" ? "" : " hidden"}`}>
              <InpView
                ref={viewModel}
                model={inpModel}
                showSkin={showSkin}
                showBorders={showBorders}
                showMesh={showInpMesh}
                showBc={showBc}
                field={field}
                showContour={showContour}
                ribSource={ribSource}
                voronoi={voronoiRibs}
                onVoronoiStats={setRibStats}
              />
            </div>

            {mode === "model" && !inpModel && (
              <div className="empty-message">{inpError ? `Cannot load the .inp model: ${inpError}` : "Loading CS_Orthogrid_Buckle.inp…"}</div>
            )}
            {mode !== "model" && !result && (
              <div className="empty-message">
                {backendError ? "Inference server unavailable" : ready ? (running ? "Computing…" : "Run a prediction to display results") : "Loading models…"}
              </div>
            )}

            <div className="overlay result-label">
              <div className="kicker">
                {mode === "model" ? (ribSource === "voronoi" ? "Abaqus model / Voronoi stiffeners (template: CS_Orthogrid_Buckle.inp)" : `Abaqus input / ${inpModel?.file ?? "CS_Orthogrid_Buckle.inp"}`) : mode === "geometry" ? "Linear buckling / Initial geometry" : "Linear buckling / Mode shape"}
              </div>
              <div className="value">
                Critical load: {result ? result.critical_load_kN.toFixed(2) : "—"} <span className="unit">kN</span>
              </div>
              {stale && <div className="note">Parameters edited — showing last computed design</div>}
              {mode === "model" && ribSource === "inp" && (
                <div className="note muted">
                  Voronoi skin prediction projected onto the orthogrid reference assembly for comparison.
                </div>
              )}
            </div>

            {field && mode === "contour" && <Colorbar min={field.min} max={field.max} />}
            {field && mode === "model" && showContour && inpModel && <Colorbar min={field.min} max={field.max} side="left" />}

            {mode === "geometry" && geometry && result && config && (
              <div className="overlay info-panel geometry-info">
                <table>
                  <tbody>
                    <tr><td>Panel (W × H)</td><td>{config.plate.W} × {config.plate.H} mm</td></tr>
                    <tr><td>End borders</td><td>2 × {config.plate.BORDER_H} mm</td></tr>
                    <tr><td>Voronoi rib segments</td><td>{geometry.segments.length}</td></tr>
                    <tr><td>Voronoi rib length</td><td>{geometry.rib_length_mm.toFixed(0)} mm</td></tr>
                    <tr><td>T_STIFF / STIFF_H</td><td>{result.params.T_STIFF.toFixed(2)} / {result.params.STIFF_H.toFixed(2)} mm</td></tr>
                    <tr><td>T_SKIN</td><td>{result.params.T_SKIN.toFixed(2)} mm</td></tr>
                    <tr><td>Rib mass (incl. side ribs)</td><td>{geometry.rib_mass_kg.toFixed(3)} kg</td></tr>
                    <tr><td>Skin mass</td><td>{geometry.skin_mass_kg.toFixed(3)} kg</td></tr>
                    <tr><td><span className="legend-swatch" style={{ borderColor: "#b8c4d1" }} />Voronoi rib</td><td>T_STIFF</td></tr>
                    <tr><td><span className="legend-swatch" style={{ borderColor: "#5d9ee0" }} />Side rib</td><td>T_EDGE {config.plate.T_EDGE} mm</td></tr>
                  </tbody>
                </table>
              </div>
            )}

            {mode === "model" && inpModel && (
              <div className={`overlay info-panel solid-legend${field && showContour ? " contoured" : ""}`}>
                <table>
                  <tbody>
                    {ribSource === "voronoi" && result && ribStats ? (
                      <>
                        <tr><td><span className="legend-box" style={{ background: SECTION_COLORS.Skin_Mid }} />MidSkin</td><td>S4R × {inpModel.parts.find((p) => p.name === "MidSkin")?.element_count} · t {result.params.T_SKIN.toFixed(2)} (SNEG)</td></tr>
                        <tr><td><span className="legend-box" style={{ background: SECTION_COLORS.Stiffener_Sec }} />Stiffeners · Voronoi (code)</td><td>S4R × {ribStats.ribElements} · t {result.params.T_STIFF.toFixed(2)}</td></tr>
                        <tr><td><span className="legend-box" style={{ background: SECTION_COLORS.Stiffener_Edge_Sec }} />Stiffeners · side ribs</td><td>S4R × {ribStats.edgeElements} · t {config?.plate.T_EDGE}</td></tr>
                        <tr><td><span className="legend-box" style={{ background: SECTION_COLORS.Border_Solid }} />Top/BottomBorder</td><td>C3D8R · h {result.params.STIFF_H.toFixed(2)}</td></tr>
                      </>
                    ) : inpModel.parts.flatMap((part) => {
                      // One row per section; a section assigned to several element sets is summed.
                      const rows = new Map<string, { g: (typeof part.groups)[number]; elements: number }>();
                      for (const g of part.groups) {
                        const key = g.section ?? "";
                        const row = rows.get(key);
                        if (row) row.elements += g.elements;
                        else rows.set(key, { g, elements: g.elements });
                      }
                      return [...rows.values()].map(({ g, elements }) => (
                        <tr key={`${part.name}-${g.section}`}>
                          <td>
                            <span className="legend-box" style={{ background: SECTION_COLORS[g.section ?? ""] ?? "#a0a8b0" }} />
                            {part.name}{rows.size > 1 ? ` · ${g.section}` : ""}
                          </td>
                          <td>
                            {part.element_type} × {elements}
                            {g.thickness !== null ? ` · t ${g.thickness}${g.offset ? ` (${g.offset})` : ""}` : " · solid"}
                          </td>
                        </tr>
                      ));
                    })}
                    <tr><td>Material {inpModel.material.name}</td><td>E {inpModel.material.E} · ν {inpModel.material.nu}</td></tr>
                    <tr><td>Step {inpModel.step.name}</td><td>{inpModel.step.procedure} ({inpModel.step.eigensolver})</td></tr>
                    <tr><td>Constraints</td><td>{Object.entries(inpModel.constraints).map(([k, v]) => `${k} × ${v}`).join(" · ")}</td></tr>
                  </tbody>
                </table>
              </div>
            )}
            {mode === "model" && inpModel && (
              <div className="overlay display-panel model-controls interactive">
                <label title="Stiffener layout: Voronoi walls generated from the design parameters (LHS_case code), or the orthogrid stiffeners written in the .inp">
                  Stiffeners
                  <select value={ribSource} onChange={(e) => setRibSource(e.target.value as "voronoi" | "inp")}>
                    <option value="voronoi">Voronoi (code)</option>
                    <option value="inp">Orthogrid (.inp)</option>
                  </select>
                </label>
                <label title="Apply the skin U3 contour to the skin, ribs and end borders.">
                  <input type="checkbox" checked={showContour} disabled={!field} onChange={(e) => setShowContour(e.target.checked)} /> U3 contour
                </label>
                <label title="Show the MidSkin shell">
                  <input type="checkbox" checked={showSkin} onChange={(e) => setShowSkin(e.target.checked)} /> Skin
                </label>
                <label title="Show the solid Top/Bottom borders">
                  <input type="checkbox" checked={showBorders} onChange={(e) => setShowBorders(e.target.checked)} /> Borders
                </label>
                <label title="Show element edges">
                  <input type="checkbox" checked={showInpMesh} onChange={(e) => setShowInpMesh(e.target.checked)} /> Mesh
                </label>
                <label title="Reference points, clamp node sets, boundary conditions and load">
                  <input type="checkbox" checked={showBc} onChange={(e) => setShowBc(e.target.checked)} /> RP / BC / Load
                </label>
              </div>
            )}
            {field && mode === "contour" && (
              <div className="overlay display-panel interactive">
                <label title="Overlay the Voronoi stiffener centre-lines">
                  <input type="checkbox" checked={showRibs} onChange={(e) => setShowRibs(e.target.checked)} /> Stiffener overlay
                </label>
              </div>
            )}
          </div>
        </main>
      </div>

      <footer className="statusbar">
        <span className={`dot ${statusDot}`} />
        <span className={`msg${statusDot === "err" ? " err" : ""}`} title={statusText}>{statusText}</span>
        {result && !running && (
          <>
            <span className="divider">|</span>
            <span className="mono">Inference {(result.timing_ms.total / 1000).toFixed(2)} s</span>
          </>
        )}
        <span className="spacer" />
        {hover && (
          <>
            <span className="mono">
              x {hover.x.toFixed(1)}  y {hover.y.toFixed(1)} mm{hover.u3 !== undefined && mode !== "geometry" ? `  U3 ${hover.u3.toFixed(4)}` : ""}
            </span>
            <span className="divider">|</span>
          </>
        )}
        <span>
          {config ? `${config.grid.nx} × ${config.grid.ny} grid` : "—"} | U3 relative (mode shape, not mm)
        </span>
      </footer>
    </div>
  );
}
