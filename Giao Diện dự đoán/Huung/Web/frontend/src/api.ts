export type ParamName = "nx" | "kx" | "ky" | "kz" | "T_STIFF" | "STIFF_H" | "T_SKIN";

export interface ParamSpec {
  name: ParamName;
  group: "voronoi" | "structural";
  min: number;
  max: number;
  integer: boolean;
  unit: string | null;
  default: number;
}

export interface Config {
  parameters: ParamSpec[];
  grid: { nx: number; ny: number; x0: number; y0: number; dx: number; dy: number };
  plate: { W: number; H: number; T_EDGE: number; BORDER_H: number };
  models: {
    load: { name: string; file: string };
    mode: { name: string; file: string };
  };
}

export type Params = Record<ParamName, number>;

export interface ModeField {
  x0: number;
  y0: number;
  dx: number;
  dy: number;
  nx: number; // columns, x direction
  ny: number; // rows, y direction
  u3: Float32Array; // row-major, index = row * nx + col
  min: number;
  max: number;
}

export interface Geometry {
  segments: [number, number, number, number][];
  rib_length_mm: number;
  rib_mass_kg: number;
  skin_mass_kg: number;
  border_mass_kg: number;
}

export interface Prediction {
  params: Params;
  critical_load_kN: number;
  mode: ModeField;
  geometry: Geometry;
  timing_ms: { ann: number; cnn: number; geometry: number; total: number };
}

export class ApiError extends Error {
  fields?: Record<string, string>;
  constructor(message: string, fields?: Record<string, string>) {
    super(message);
    this.fields = fields;
  }
}

async function errorFrom(res: Response): Promise<ApiError> {
  try {
    const body = await res.json();
    const detail = body?.detail;
    if (detail && typeof detail === "object") return new ApiError(detail.message ?? res.statusText, detail.fields);
    if (typeof detail === "string") return new ApiError(detail);
  } catch {
    /* non-JSON body */
  }
  return new ApiError(`HTTP ${res.status} ${res.statusText}`);
}

export async function fetchStatus(): Promise<{ ready: boolean; error: string | null }> {
  const res = await fetch("/api/status");
  if (!res.ok) throw await errorFrom(res);
  return res.json();
}

export async function fetchConfig(): Promise<Config> {
  const res = await fetch("/api/config");
  if (!res.ok) throw await errorFrom(res);
  return res.json();
}

export async function predict(params: Params, signal?: AbortSignal): Promise<Prediction> {
  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
    signal,
  });
  if (!res.ok) throw await errorFrom(res);
  const body = await res.json();
  const u3 = Float32Array.from(body.mode.u3 as number[]);
  if (u3.length !== body.mode.nx * body.mode.ny) throw new ApiError("Mode field size does not match its grid");
  return { ...body, mode: { ...body.mode, u3 } };
}

// ---- Abaqus input model (CS_Orthogrid_Buckle.inp) ---------------------------
export interface InpGroup {
  section: string | null;
  kind: "shell" | "solid";
  thickness: number | null;
  offset: string | null;
  material: string | null;
  elements: number;
  quads: number[]; // 4 local node indices per face
}

export interface InpPart {
  name: string;
  element_type: string;
  element_count: number;
  node_count: number;
  nodes: number[]; // x, y, z per node
  groups: InpGroup[];
}

export interface InpModel {
  file: string;
  parts: InpPart[];
  reference_points: { name: string; xyz: [number, number, number] }[];
  clamp_sets: { name: string; xyz: number[] }[];
  boundaries: string[];
  loads: string[];
  material: { name?: string; E?: number; nu?: number; density?: number };
  step: { name?: string; procedure?: string; eigensolver?: string };
  constraints: Record<string, number>;
}

export async function fetchInpModel(): Promise<InpModel> {
  const res = await fetch("/api/inp-model");
  if (!res.ok) throw await errorFrom(res);
  return res.json();
}
