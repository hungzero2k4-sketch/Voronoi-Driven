import type { ModeField } from "./api";

export function deformationReference(field: ModeField): number {
  return 0.1 * Math.max((field.nx - 1) * field.dx, (field.ny - 1) * field.dy);
}

/** Sample the skin field at a rib or skin vertex, or extend it across an end border. */
export function sampleSkinU3(field: ModeField, x: number, y: number, borderDepth = 0): number {
  const xIndex = (x - field.x0) / field.dx;
  const yIndex = (y - field.y0) / field.dy;
  const col = Math.max(0, Math.min(field.nx - 1, xIndex));
  const row = Math.max(0, Math.min(field.ny - 1, yIndex));
  const left = Math.floor(col);
  const lower = Math.floor(row);
  const right = Math.min(left + 1, field.nx - 1);
  const upper = Math.min(lower + 1, field.ny - 1);
  const tx = col - left;
  const ty = row - lower;
  const bottomU3 = field.u3[lower * field.nx + left] * (1 - tx) + field.u3[lower * field.nx + right] * tx;
  const topU3 = field.u3[upper * field.nx + left] * (1 - tx) + field.u3[upper * field.nx + right] * tx;
  const skinU3 = bottomU3 * (1 - ty) + topU3 * ty;
  // The CNN covers only the skin. Fade the projected displacement to zero at the outer end.
  const outside = Math.abs(yIndex - row) * field.dy;
  const weight = borderDepth > 0 ? Math.max(0, 1 - outside / borderDepth) : 1;
  return skinU3 * weight;
}
