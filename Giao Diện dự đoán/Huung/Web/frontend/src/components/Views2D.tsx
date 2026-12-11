import { forwardRef, useCallback, useMemo } from "react";
import type { Config, Geometry, ModeField, Params } from "../api";
import { contourColor } from "../colormap";
import PlanView, { type Margins, type Projection, type Rect } from "./PlanView";
import type { ViewHandle } from "./viewHandle";

type Hover = (pt: { x: number; y: number } | null) => void;

// Space kept free for overlays (result label, colorbar, info panel, display panel).
const CONTOUR_MARGINS = (w: number): Margins => ({ left: 70, right: w > 640 ? 120 : 96, top: 78, bottom: 50 });
// Wide viewports: info panel on the right. Narrow (≤ 820 px, see styles.css): it
// moves to the bottom-right, so reserve height there instead.
const GEOMETRY_MARGINS = (w: number): Margins =>
  w > 820 ? { left: 70, right: 250, top: 78, bottom: 50 } : { left: 70, right: 24, top: 78, bottom: 230 };

function fieldRect(f: ModeField): Rect {
  return { x0: f.x0, y0: f.y0, x1: f.x0 + (f.nx - 1) * f.dx, y1: f.y0 + (f.ny - 1) * f.dy };
}

/** Bilinear up-sampling of the nodal field into a colour image (row 0 = max y). */
function renderFieldImage(f: ModeField, k: number): HTMLCanvasElement {
  const W = (f.nx - 1) * k + 1, H = (f.ny - 1) * k + 1;
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d")!;
  const img = ctx.createImageData(W, H);
  for (let py = 0; py < H; py++) {
    const gy = (H - 1 - py) / k; // grid row coordinate (y up)
    const r0 = Math.min(f.ny - 2, Math.floor(gy)), ty = gy - r0;
    for (let px = 0; px < W; px++) {
      const gx = px / k;
      const c0 = Math.min(f.nx - 2, Math.floor(gx)), tx = gx - c0;
      const i = r0 * f.nx + c0;
      const v =
        (f.u3[i] * (1 - tx) + f.u3[i + 1] * tx) * (1 - ty) +
        (f.u3[i + f.nx] * (1 - tx) + f.u3[i + f.nx + 1] * tx) * ty;
      const [r, g, b] = contourColor(v, f.min, f.max);
      const o = 4 * (py * W + px);
      img.data[o] = r * 255;
      img.data[o + 1] = g * 255;
      img.data[o + 2] = b * 255;
      img.data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return canvas;
}

function strokeSegments(ctx: CanvasRenderingContext2D, p: Projection, segs: ArrayLike<number>) {
  ctx.beginPath();
  for (let i = 0; i + 3 < segs.length; i += 4) {
    ctx.moveTo(p.sx(segs[i]), p.sy(segs[i + 1]));
    ctx.lineTo(p.sx(segs[i + 2]), p.sy(segs[i + 3]));
  }
  ctx.stroke();
}

function flatSegments(g: Geometry): Float64Array {
  return Float64Array.from(g.segments.flat());
}

// ---------------------------------------------------------------------------
interface ContourProps {
  field: ModeField | null;
  geometry: Geometry | null;
  showRibs: boolean;
  onHover: Hover;
}

export const ContourView = forwardRef<ViewHandle, ContourProps>(function ContourView(
  { field, geometry, showRibs, onHover },
  ref,
) {
  const k = 4;
  const image = useMemo(() => (field ? renderFieldImage(field, k) : null), [field]);
  const ribs = useMemo(() => (geometry ? flatSegments(geometry) : null), [geometry]);
  const rect = useMemo(() => (field ? fieldRect(field) : null), [field]);

  const draw = useCallback(
    (ctx: CanvasRenderingContext2D, p: Projection) => {
      if (!field || !image || !rect) return;
      // Image pixels are centred on the sampled points → extend by half a pixel.
      const hx = field.dx / k / 2, hy = field.dy / k / 2;
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      const left = p.sx(rect.x0 - hx), top = p.sy(rect.y1 + hy);
      ctx.drawImage(image, left, top, p.sx(rect.x1 + hx) - left, p.sy(rect.y0 - hy) - top);

      if (showRibs && ribs) {
        ctx.strokeStyle = "rgba(240, 244, 248, 0.55)";
        ctx.lineWidth = 1;
        strokeSegments(ctx, p, ribs);
        ctx.beginPath();
        ctx.moveTo(p.sx(rect.x0), p.sy(rect.y0));
        ctx.lineTo(p.sx(rect.x0), p.sy(rect.y1));
        ctx.moveTo(p.sx(rect.x1), p.sy(rect.y0));
        ctx.lineTo(p.sx(rect.x1), p.sy(rect.y1));
        ctx.stroke();
      }
      ctx.strokeStyle = "#8a96a4";
      ctx.lineWidth = 1;
      ctx.strokeRect(p.sx(rect.x0), p.sy(rect.y1), (rect.x1 - rect.x0) * p.s, (rect.y1 - rect.y0) * p.s);
    },
    [field, image, ribs, showRibs, rect],
  );

  const hover = useCallback(
    (pt: { x: number; y: number } | null) => {
      if (!pt || !field) return onHover(null);
      const col = Math.round((pt.x - field.x0) / field.dx);
      const row = Math.round((pt.y - field.y0) / field.dy);
      if (col < 0 || col >= field.nx || row < 0 || row >= field.ny) return onHover(null);
      onHover({ ...pt, x: field.x0 + col * field.dx, y: field.y0 + row * field.dy });
    },
    [field, onHover],
  );

  return (
    <PlanView
      ref={ref}
      bounds={rect}
      margins={CONTOUR_MARGINS}
      draw={draw}
      version={draw}
      onHover={hover}
    />
  );
});

// ---------------------------------------------------------------------------
interface GeometryProps {
  geometry: Geometry | null;
  params: Params | null;
  plate: Config["plate"] | null;
  onHover: Hover;
}

export const GeometryView = forwardRef<ViewHandle, GeometryProps>(function GeometryView(
  { geometry, params, plate, onHover },
  ref,
) {
  const ribs = useMemo(() => (geometry ? flatSegments(geometry) : null), [geometry]);
  const domain = useMemo<Rect | null>(
    () => (plate ? { x0: -plate.W / 2, y0: -plate.H / 2, x1: plate.W / 2, y1: plate.H / 2 } : null),
    [plate],
  );
  const full = useMemo<Rect | null>(
    () => (domain && plate ? { ...domain, y0: domain.y0 - plate.BORDER_H, y1: domain.y1 + plate.BORDER_H } : null),
    [domain, plate],
  );

  const draw = useCallback(
    (ctx: CanvasRenderingContext2D, p: Projection) => {
      if (!geometry || !params || !plate || !domain || !ribs) return;
      const { x0, x1, y0, y1 } = domain;
      const W = (x1 - x0) * p.s;

      // End borders (solid blocks, BORDER_H each) with hatching.
      for (const [ya, yb] of [[y1, y1 + plate.BORDER_H], [y0 - plate.BORDER_H, y0]]) {
        const top = p.sy(yb), h = (yb - ya) * p.s, left = p.sx(x0);
        ctx.fillStyle = "#2a3139";
        ctx.fillRect(left, top, W, h);
        ctx.save();
        ctx.beginPath();
        ctx.rect(left, top, W, h);
        ctx.clip();
        ctx.strokeStyle = "#3b444e";
        ctx.lineWidth = 1;
        ctx.beginPath();
        const spacing = 9;
        for (let d = -h; d < W; d += spacing) {
          ctx.moveTo(left + d, top + h);
          ctx.lineTo(left + d + h, top);
        }
        ctx.stroke();
        ctx.restore();
        ctx.strokeStyle = "#6f7b89";
        ctx.strokeRect(left, top, W, h);
      }

      // Skin (Voronoi domain).
      ctx.fillStyle = "#222932";
      ctx.fillRect(p.sx(x0), p.sy(y1), W, (y1 - y0) * p.s);

      // Voronoi stiffeners drawn at their true thickness (min. 1 px).
      ctx.lineCap = "round";
      ctx.strokeStyle = "#b8c4d1";
      ctx.lineWidth = Math.max(1, params.T_STIFF * p.s);
      strokeSegments(ctx, p, ribs);

      // Side ribs (T_EDGE) on the two long edges.
      ctx.lineCap = "butt";
      ctx.strokeStyle = "#5d9ee0";
      ctx.lineWidth = Math.max(1.5, plate.T_EDGE * p.s);
      ctx.beginPath();
      ctx.moveTo(p.sx(x0), p.sy(y0));
      ctx.lineTo(p.sx(x0), p.sy(y1));
      ctx.moveTo(p.sx(x1), p.sy(y0));
      ctx.lineTo(p.sx(x1), p.sy(y1));
      ctx.stroke();

      ctx.lineWidth = 1;
      ctx.strokeStyle = "#8a96a4";
      ctx.strokeRect(p.sx(x0), p.sy(y1), W, (y1 - y0) * p.s);
    },
    [geometry, params, plate, domain, ribs],
  );

  return (
    <PlanView
      ref={ref}
      bounds={full}
      axisBounds={full}
      margins={GEOMETRY_MARGINS}
      draw={draw}
      version={draw}
      onHover={onHover}
    />
  );
});
