const CONTOUR_STOPS = [
  [25, 59, 114],
  [34, 125, 156],
  [97, 189, 175],
  [225, 227, 158],
  [243, 164, 91],
] as const;

/** Contour color in sRGB, with channels in [0, 1] (mid-scale for a flat field). */
export function contourColor(value: number, min: number, max: number): [number, number, number] {
  const t = max > min ? (value - min) / (max - min) : 0.5;
  const position = Math.max(0, Math.min(1, t)) * (CONTOUR_STOPS.length - 1);
  const index = Math.min(Math.floor(position), CONTOUR_STOPS.length - 2);
  const start = CONTOUR_STOPS[index];
  const end = CONTOUR_STOPS[index + 1];
  const weight = position - index;
  return [
    (start[0] + (end[0] - start[0]) * weight) / 255,
    (start[1] + (end[1] - start[1]) * weight) / 255,
    (start[2] + (end[2] - start[2]) * weight) / 255,
  ];
}

/** Evenly spaced legend values from max (first) to min (last). */
export function legendTicks(min: number, max: number, count = 9): number[] {
  return Array.from({ length: count }, (_, i) => max - ((max - min) * i) / (count - 1));
}

export function cssGradient(): string {
  const stops = [...CONTOUR_STOPS].reverse().map(([r, g, b]) => `rgb(${r}, ${g}, ${b})`);
  return `linear-gradient(to bottom in srgb, ${stops.join(", ")})`;
}

export function formatValue(v: number): string {
  const s = v.toFixed(3);
  if (s === "-0.000") return "0.000";
  return s.startsWith("-") ? `\u2212${s.slice(1)}` : s; // typographic minus
}
