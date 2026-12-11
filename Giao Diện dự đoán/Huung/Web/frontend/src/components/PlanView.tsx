import { forwardRef, useCallback, useEffect, useImperativeHandle, useRef } from "react";
import type { ViewHandle } from "./viewHandle";

export interface Rect { x0: number; y0: number; x1: number; y1: number }

/** World (mm, y up) → screen (CSS px, y down) mapping with equal x/y scale. */
export interface Projection {
  s: number; // px per mm
  sx: (x: number) => number;
  sy: (y: number) => number;
}

export interface Margins { left: number; right: number; top: number; bottom: number }

interface Props {
  bounds: Rect | null; // region fitted by Fit/Reset
  axisBounds?: Rect | null; // frame the axis ticks follow (defaults to bounds)
  /** Screen space kept free for overlays; may depend on the viewport size. */
  margins: Margins | ((width: number, height: number) => Margins);
  draw: (ctx: CanvasRenderingContext2D, p: Projection) => void;
  version: unknown; // redraw whenever this changes
  onHover?: (pt: { x: number; y: number } | null) => void;
}

function niceStep(minWorld: number): number {
  const p = Math.pow(10, Math.floor(Math.log10(minWorld)));
  for (const m of [1, 2, 5, 10]) if (m * p >= minWorld) return m * p;
  return 10 * p;
}

const PlanView = forwardRef<ViewHandle, Props>(function PlanView(
  { bounds, axisBounds, margins, draw, version, onHover },
  ref,
) {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const view = useRef<{ cx: number; cy: number; s: number } | null>(null);
  const frame = useRef(0);
  const userMoved = useRef(false); // user panned/zoomed: keep their view on resize
  const props = useRef({ bounds, axisBounds, margins, draw, onHover });
  props.current = { bounds, axisBounds, margins, draw, onHover };

  const fitView = useCallback(() => {
    const el = containerRef.current;
    const b = props.current.bounds;
    if (!el || !b) return;
    const mm = props.current.margins;
    const m = typeof mm === "function" ? mm(el.clientWidth, el.clientHeight) : mm;
    const w = Math.max(40, el.clientWidth - m.left - m.right);
    const h = Math.max(40, el.clientHeight - m.top - m.bottom);
    const s = Math.min(w / (b.x1 - b.x0), h / (b.y1 - b.y0));
    view.current = {
      s,
      cx: (b.x0 + b.x1) / 2 - (m.left - m.right) / 2 / s,
      cy: (b.y0 + b.y1) / 2 + (m.top - m.bottom) / 2 / s,
    };
    userMoved.current = false;
  }, []);

  const paint = useCallback(() => {
    frame.current = 0;
    const el = containerRef.current;
    const canvas = canvasRef.current;
    if (!el || !canvas) return;
    const w = el.clientWidth, h = el.clientHeight;
    if (w === 0 || h === 0) return;
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
    }
    const ctx = canvas.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    if (!props.current.bounds) return;
    if (!view.current) fitView();
    const v = view.current!;
    const p: Projection = {
      s: v.s,
      sx: (x) => w / 2 + (x - v.cx) * v.s,
      sy: (y) => h / 2 - (y - v.cy) * v.s,
    };
    ctx.save();
    props.current.draw(ctx, p);
    ctx.restore();
    drawAxes(ctx, p, props.current.axisBounds ?? props.current.bounds);
  }, [fitView]);

  const requestPaint = useCallback(() => {
    if (!frame.current) frame.current = requestAnimationFrame(paint);
  }, [paint]);

  useImperativeHandle(ref, () => ({
    fit() { fitView(); requestPaint(); },
    reset() { fitView(); requestPaint(); },
  }));

  useEffect(() => {
    const el = containerRef.current!;
    // Paint synchronously: resizing the canvas clears it, and ResizeObserver
    // callbacks run before the browser paints, so this avoids a blank frame.
    const observer = new ResizeObserver(() => {
      if (!userMoved.current && view.current) fitView();
      cancelAnimationFrame(frame.current);
      paint();
    });
    observer.observe(el);
    return () => {
      observer.disconnect();
      cancelAnimationFrame(frame.current);
      frame.current = 0; // otherwise a stale id blocks every later requestPaint
    };
  }, [paint, fitView]);

  // First fit when bounds first become available; later results keep the view.
  const hasBounds = Boolean(bounds);
  useEffect(() => {
    if (hasBounds && !view.current) fitView();
  }, [hasBounds, fitView]);

  useEffect(requestPaint, [version, requestPaint]);

  // ---- interaction: drag = pan, wheel = zoom about cursor, double-click = fit
  useEffect(() => {
    const canvas = canvasRef.current!;
    let drag: { x: number; y: number } | null = null;
    const toWorld = (e: MouseEvent) => {
      const v = view.current;
      if (!v) return null;
      const r = canvas.getBoundingClientRect();
      return {
        x: v.cx + (e.clientX - r.left - r.width / 2) / v.s,
        y: v.cy - (e.clientY - r.top - r.height / 2) / v.s,
      };
    };
    const down = (e: PointerEvent) => {
      if (!view.current) return;
      drag = { x: e.clientX, y: e.clientY };
      canvas.setPointerCapture(e.pointerId);
      canvas.style.cursor = "grabbing";
    };
    const move = (e: PointerEvent) => {
      if (drag && view.current) {
        userMoved.current = true;
        view.current.cx -= (e.clientX - drag.x) / view.current.s;
        view.current.cy += (e.clientY - drag.y) / view.current.s;
        drag = { x: e.clientX, y: e.clientY };
        requestPaint();
        return;
      }
      props.current.onHover?.(toWorld(e));
    };
    const up = (e: PointerEvent) => {
      drag = null;
      if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
      canvas.style.cursor = "";
    };
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      const v = view.current;
      const before = toWorld(e);
      if (!v || !before) return;
      const factor = Math.exp(-e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.0015));
      userMoved.current = true;
      v.s = Math.min(200, Math.max(0.05, v.s * factor));
      const after = toWorld(e)!;
      v.cx += before.x - after.x;
      v.cy += before.y - after.y;
      requestPaint();
    };
    const leave = () => props.current.onHover?.(null);
    const dbl = () => { fitView(); requestPaint(); };
    const menu = (e: Event) => e.preventDefault();
    canvas.addEventListener("pointerdown", down);
    canvas.addEventListener("pointermove", move);
    canvas.addEventListener("pointerup", up);
    canvas.addEventListener("pointercancel", up);
    canvas.addEventListener("pointerleave", leave);
    canvas.addEventListener("wheel", wheel, { passive: false });
    canvas.addEventListener("dblclick", dbl);
    canvas.addEventListener("contextmenu", menu);
    return () => {
      canvas.removeEventListener("pointerdown", down);
      canvas.removeEventListener("pointermove", move);
      canvas.removeEventListener("pointerup", up);
      canvas.removeEventListener("pointercancel", up);
      canvas.removeEventListener("pointerleave", leave);
      canvas.removeEventListener("wheel", wheel);
      canvas.removeEventListener("dblclick", dbl);
      canvas.removeEventListener("contextmenu", menu);
    };
  }, [fitView, requestPaint]);

  return (
    <div ref={containerRef} className="fill">
      <canvas ref={canvasRef} />
    </div>
  );
});

/** mm tick marks along the bottom and left edges of the drawing frame. */
function drawAxes(ctx: CanvasRenderingContext2D, p: Projection, b: Rect | null) {
  if (!b) return;
  const step = niceStep(70 / p.s);
  const left = p.sx(b.x0), right = p.sx(b.x1), top = p.sy(b.y1), bottom = p.sy(b.y0);
  const gap = 8;
  ctx.save();
  ctx.strokeStyle = "#5b6672";
  ctx.fillStyle = "#93a0af";
  ctx.lineWidth = 1;
  ctx.font = "10px 'IBM Plex Mono', ui-monospace, monospace";
  ctx.beginPath();
  ctx.moveTo(left, bottom + gap + 0.5);
  ctx.lineTo(right, bottom + gap + 0.5);
  ctx.moveTo(left - gap - 0.5, bottom);
  ctx.lineTo(left - gap - 0.5, top);
  ctx.stroke();

  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.beginPath();
  for (let x = Math.ceil(b.x0 / step) * step; x <= b.x1 + 1e-9; x += step) {
    const X = Math.round(p.sx(x)) + 0.5;
    ctx.moveTo(X, bottom + gap);
    ctx.lineTo(X, bottom + gap + 4);
    ctx.fillText(String(Math.round(x * 100) / 100), X, bottom + gap + 6);
  }
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let y = Math.ceil(b.y0 / step) * step; y <= b.y1 + 1e-9; y += step) {
    const Y = Math.round(p.sy(y)) + 0.5;
    ctx.moveTo(left - gap, Y);
    ctx.lineTo(left - gap - 4, Y);
    ctx.fillText(String(Math.round(y * 100) / 100), left - gap - 6, Y);
  }
  ctx.stroke();

  ctx.font = "10.5px Inter, system-ui, sans-serif";
  ctx.textAlign = "right";
  ctx.textBaseline = "top";
  ctx.fillText("x (mm)", right, bottom + gap + 20);
  ctx.save();
  ctx.translate(left - gap - 42, top);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "right";
  ctx.textBaseline = "bottom";
  ctx.fillText("y (mm)", 0, 0);
  ctx.restore();
  ctx.restore();
}

export default PlanView;
