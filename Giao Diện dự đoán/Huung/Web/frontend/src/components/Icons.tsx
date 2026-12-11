import { Vector3 } from "three";

// Minimal 14 px line icons (stroke = currentColor).
const base = {
  width: 14,
  height: 14,
  viewBox: "0 0 16 16",
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 1.3,
  strokeLinecap: "round" as const,
  strokeLinejoin: "round" as const,
};

export const IconContour = () => (
  <svg {...base}>
    <rect x="1.8" y="2.3" width="12.4" height="11.4" rx="0.8" />
    <path d="M1.8 10.2c2.6-.4 3.6-3.8 6.2-3.8s3.4 2.4 6.2 2.2M4.6 13.7c.6-1.6 1.8-3 3.4-3s2.6 1.3 3.4 3" />
  </svg>
);

export const IconGeometry = () => (
  <svg {...base}>
    <rect x="1.8" y="1.8" width="12.4" height="12.4" rx="0.8" />
    <path d="M1.8 6.2 5.4 5l2.4 2.6-1 3.8-5-1M5.4 5l1-3.2M7.8 7.6 12 6l2.2 1.2M12 6l-.8-4.2M6.8 11.4l1.4 2.8M6.8 11.4l4.2.2 3.2 1M11 11.6 12 6" />
  </svg>
);

export const IconFit = () => (
  <svg {...base}>
    <path d="M1.8 5.2V1.8h3.4M10.8 1.8h3.4v3.4M14.2 10.8v3.4h-3.4M5.2 14.2H1.8v-3.4" />
    <rect x="5" y="5" width="6" height="6" rx="0.6" />
  </svg>
);

export const IconReset = () => (
  <svg {...base}>
    <path d="M2.6 8a5.4 5.4 0 1 0 1.6-3.8" />
    <path d="M2.4 1.9v3h3" />
  </svg>
);

export const IconFullscreen = () => (
  <svg {...base}>
    <path d="M1.8 5.6V1.8h3.8M10.4 1.8h3.8v3.8M14.2 10.4v3.8h-3.8M5.6 14.2H1.8v-3.8" />
  </svg>
);

export const IconExitFullscreen = () => (
  <svg {...base}>
    <path d="M5.6 1.8v3.8H1.8M14.2 5.6h-3.8V1.8M10.4 14.2v-3.8h3.8M1.8 10.4h3.8v3.8" />
  </svg>
);

export const IconCollapse = () => (
  <svg {...base}>
    <path d="M9.5 3.5 5 8l4.5 4.5M13 3.5 8.5 8l4.5 4.5" />
  </svg>
);

export const IconExpand = () => (
  <svg {...base}>
    <path d="M6.5 3.5 11 8l-4.5 4.5M3 3.5 7.5 8 3 12.5" />
  </svg>
);

export const IconSolid = () => (
  <svg {...base}>
    <path d="M1.8 10.6 8 13.8l6.2-3.2M1.8 10.6 8 7.4l6.2 3.2" />
    <path d="M4.2 9.4V5.2M8 7.4V3.2M11.8 9.4V5.2M4.2 5.2 8 3.2l3.8 2" />
  </svg>
);

const coordinateAxes = [
  { label: "X", direction: new Vector3(1, 0, 0), color: "#f18c8a" },
  { label: "Y", direction: new Vector3(0, 1, 0), color: "#8cd9a0" },
  { label: "Z", direction: new Vector3(0, 0, 1), color: "#8dbeef" },
];

export function CameraAxes({ direction }: { direction: readonly [number, number, number] }) {
  const back = new Vector3(...direction).normalize();
  const right = new Vector3(0, 0, 1).cross(back).normalize();
  const up = back.clone().cross(right);
  const cx = 16;
  const cy = 14;
  return (
    <svg width="32" height="28" viewBox="0 0 32 28" aria-hidden="true">
      {coordinateAxes.map(({ label, direction: axis, color }) => {
        const dx = axis.dot(right);
        const dy = -axis.dot(up);
        const length = Math.hypot(dx, dy);
        if (length < 0.02) {
          const towardViewer = axis.dot(back) > 0;
          return (
            <g key={label} fill={color}>
              <circle cx={cx} cy={cy} r="2" fill={towardViewer ? color : "none"} stroke={color} />
              <text x={cx} y={cy + 9} textAnchor="middle" fontSize="7">{label}</text>
            </g>
          );
        }
        const ux = dx / length;
        const uy = dy / length;
        const x = cx + dx * 8;
        const y = cy + dy * 8;
        const tailX = x - ux * 2.6;
        const tailY = y - uy * 2.6;
        return (
          <g key={label}>
            <path
              d={`M${cx} ${cy}L${x} ${y}M${tailX + uy * 1.5} ${tailY - ux * 1.5}L${x} ${y}L${tailX - uy * 1.5} ${tailY + ux * 1.5}`}
              fill="none"
              stroke={color}
              strokeWidth="1.2"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
            <text x={x + ux * 4} y={y + uy * 4 + 2.3} textAnchor="middle" fontSize="7" fill={color}>{label}</text>
          </g>
        );
      })}
    </svg>
  );
}
