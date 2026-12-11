export interface ViewHandle {
  fit(): void;
  reset(): void;
}

export const CAMERA_VIEWS = {
  front: { label: "Front", direction: [0, -1, 0] },
  back: { label: "Back", direction: [0, 1, 0] },
  // Keep a small horizontal component so the top and bottom views have a stable screen up.
  top: { label: "Top", direction: [0, -0.001, 1] },
  left: { label: "Left", direction: [-1, 0, 0] },
  right: { label: "Right", direction: [1, 0, 0] },
  bottom: { label: "Bottom", direction: [0, 0.001, -1] },
  iso: { label: "Isometric", direction: [-0.62, -1.25, 0.95] },
} as const;

export type CameraView = keyof typeof CAMERA_VIEWS;
export const DEFAULT_CAMERA_VIEW: CameraView = "top";

export interface ModelViewHandle extends ViewHandle {
  setView(view: CameraView): void;
}
