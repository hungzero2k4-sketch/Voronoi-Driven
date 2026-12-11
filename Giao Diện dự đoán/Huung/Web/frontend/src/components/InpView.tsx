// 3D view of the Abaqus input model (CS_Orthogrid_Buckle.inp) drawn the way
// Abaqus/CAE shows a meshed assembly: shell mid-surfaces (S4R) and the exterior
// faces of solid parts (C3D8R), coloured by section, with element edges,
// reference points, clamp node sets and the buckling load.
import { forwardRef, useEffect, useImperativeHandle, useRef } from "react";
import * as THREE from "three";
import type { InpModel, ModeField } from "../api";
import { contourColor } from "../colormap";
import { deformationReference, sampleSkinU3 } from "../modeField";
import { createStage, disposeObject, type Stage } from "./stage3d";
import { DEFAULT_CAMERA_VIEW, type CameraView, type ModelViewHandle } from "./viewHandle";

export const SECTION_COLORS: Record<string, string> = {
  Skin_Mid: "#7fa6c8",
  Stiffener_Sec: "#d8b56a",
  Stiffener_Edge_Sec: "#c97f5d",
  Border_Solid: "#8f9ba8",
};
const FALLBACK_COLOR = "#a0a8b0";
const MARKER_COLOR = "#f0c93c";
const LOAD_COLOR = "#ff7a45";

interface Props {
  model: InpModel | null;
  showSkin: boolean;
  showBorders: boolean;
  showMesh: boolean;
  showBc: boolean;
  /** Latest CNN skin field, also projected onto the ribs and end borders for display. */
  field: ModeField | null;
  showContour: boolean;
  /** "voronoi": stiffeners generated from the design (LHS_case code); "inp": orthogrid from the file. */
  ribSource: "voronoi" | "inp";
  voronoi: VoronoiRibs | null;
  onVoronoiStats?: (stats: { ribElements: number; edgeElements: number }) => void;
}

export interface VoronoiRibs {
  segments: [number, number, number, number][]; // interior Voronoi walls (collect_interior_stiffener_segments)
  stiffH: number; // STIFF_H
  W: number;
  H: number;
}

// Mesh density of the .inp stiffeners: ~5 mm along the wall, 2 elements through the height.
const RIB_ELEMENT_SIZE = 5;
const RIB_LAYERS = 2;

/** S4R-style quad mesh of vertical walls standing on z = 0 with height h. */
function wallMesh(segments: [number, number, number, number][], h: number) {
  const positions: number[] = [];
  const quads: number[] = [];
  const crests: number[] = [];
  for (const [xa, ya, xb, yb] of segments) {
    const n = Math.max(1, Math.ceil(Math.hypot(xb - xa, yb - ya) / RIB_ELEMENT_SIZE));
    const base = positions.length / 3;
    for (let i = 0; i <= n; i++) {
      const t = i / n;
      for (let k = 0; k <= RIB_LAYERS; k++) positions.push(xa + t * (xb - xa), ya + t * (yb - ya), (h * k) / RIB_LAYERS);
    }
    const stride = RIB_LAYERS + 1;
    for (let i = 0; i < n; i++) {
      const top = base + i * stride + RIB_LAYERS;
      crests.push(top, top + stride);
      for (let k = 0; k < RIB_LAYERS; k++) {
        const a = base + i * stride + k;
        quads.push(a, a + stride, a + stride + 1, a + 1);
      }
    }
  }
  return { positions: Float32Array.from(positions), quads, crests, elements: quads.length / 4 };
}

interface PartFace {
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshLambertMaterial>;
  edges: THREE.LineSegments;
  crest?: THREE.LineSegments;
  color: string;
}

interface PartGeometry {
  rest: ArrayLike<number>;
  position: THREE.BufferAttribute;
  faces: PartFace[];
  borderDepth: number;
  u3: Float32Array | null;
  colors: THREE.BufferAttribute | null;
}

function partGeometry(rest: ArrayLike<number>, borderDepth = 0): PartGeometry {
  return {
    rest, borderDepth, faces: [], u3: null, colors: null,
    position: new THREE.BufferAttribute(Float32Array.from(rest), 3).setUsage(THREE.DynamicDrawUsage),
  };
}

interface Layers {
  root: THREE.Group;
  skin: THREE.Object3D[];
  borders: THREE.Object3D[];
  edges: THREE.Object3D[];
  bc: THREE.Group;
  parts: PartGeometry[];
  inpRibs: THREE.Object3D[]; // orthogrid stiffeners of the file (faces + edges)
  clamps: THREE.Points[];
  solidHeight: number; // border height in the file (12 mm)
  voronoi: THREE.Group; // generated stiffeners, rebuilt per design
  ribParts: PartGeometry[];
}

function textSprite(text: string, color: string, height: number): THREE.Sprite {
  const pad = 8, fontPx = 34;
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d")!;
  ctx.font = `600 ${fontPx}px Inter, system-ui, sans-serif`;
  canvas.width = Math.ceil(ctx.measureText(text).width) + 2 * pad;
  canvas.height = fontPx + 2 * pad;
  ctx.font = `600 ${fontPx}px Inter, system-ui, sans-serif`;
  ctx.fillStyle = "rgba(23, 28, 34, 0.78)";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = color;
  ctx.textBaseline = "middle";
  ctx.fillText(text, pad, canvas.height / 2 + 1);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, depthTest: false }));
  sprite.scale.set((height * canvas.width) / canvas.height, height, 1);
  sprite.center.set(0, 0.5);
  sprite.renderOrder = 10;
  return sprite;
}

const DOF_NAMES = ["", "U1", "U2", "U3", "UR1", "UR2", "UR3"];

/** Summarise the *Boundary lines of one node set, e.g. "ENCASTRE" or "U1, U3, UR1-3 = 0". */
function boundaryText(lines: string[], nset: string): string {
  const dofs = new Set<number>();
  for (const line of lines) {
    const [set, first, last] = line.split(",").map((v) => v.trim());
    if (set !== nset) continue;
    if (/^ENCASTRE$/i.test(first)) return "ENCASTRE";
    const a = Number(first), b = Number(last || first);
    for (let d = a; d <= b; d++) if (d >= 1 && d <= 6) dofs.add(d);
  }
  if (!dofs.size) return "";
  const names = [...dofs].sort().map((d) => DOF_NAMES[d]);
  return `${names.join(", ")} = 0`;
}

/** Use undeformed skin coordinates for the pivot and include the end borders in the frame. */
function plateFrame(model: InpModel) {
  const skin = new THREE.Box3();
  const panel = new THREE.Box3();
  const point = new THREE.Vector3();
  for (const part of model.parts) {
    const isSkin = part.name === "MidSkin";
    if (!isSkin && !part.groups.some((group) => group.kind === "solid")) continue;
    for (let i = 0; i < part.nodes.length; i += 3) {
      point.fromArray(part.nodes, i);
      panel.expandByPoint(point);
      if (isSkin) skin.expandByPoint(point);
    }
  }
  const center = (skin.isEmpty() ? panel : skin).getCenter(new THREE.Vector3());
  const radius = panel.isEmpty() ? 1 : panel.max.clone().sub(center).max(center.clone().sub(panel.min)).length();
  return { center, radius };
}

function buildModel(model: InpModel): Layers {
  const root = new THREE.Group();
  const layers: Layers = {
    root, skin: [], borders: [], edges: [], bc: new THREE.Group(), parts: [],
    inpRibs: [], clamps: [], solidHeight: 0, voronoi: new THREE.Group(), ribParts: [],
  };
  const edgeMaterial = new THREE.LineBasicMaterial({ color: 0x161a1f, transparent: true, opacity: 0.55 });

  for (const part of model.parts) {
    let borderDepth = 0;
    if (part.groups.some((group) => group.kind === "solid")) {
      let yMin = Infinity, yMax = -Infinity;
      for (let i = 1; i < part.nodes.length; i += 3) {
        yMin = Math.min(yMin, part.nodes[i]);
        yMax = Math.max(yMax, part.nodes[i]);
        layers.solidHeight = Math.max(layers.solidHeight, part.nodes[i + 1]);
      }
      borderDepth = yMax - yMin;
    }
    const display = partGeometry(part.nodes, borderDepth);
    layers.parts.push(display);
    for (const group of part.groups) {
      const q = group.quads;
      const tris = new Uint32Array((q.length / 4) * 6);
      for (let i = 0, t = 0; i < q.length; i += 4) {
        tris.set([q[i], q[i + 1], q[i + 2], q[i], q[i + 2], q[i + 3]], t);
        t += 6;
      }
      const faceGeometry = new THREE.BufferGeometry();
      faceGeometry.setAttribute("position", display.position);
      faceGeometry.setIndex(new THREE.BufferAttribute(tris, 1));
      faceGeometry.computeVertexNormals();
      const sectionColor = SECTION_COLORS[group.section ?? ""] ?? FALLBACK_COLOR;
      const mesh = new THREE.Mesh(
        faceGeometry,
        new THREE.MeshLambertMaterial({
          color: new THREE.Color(sectionColor),
          side: THREE.DoubleSide,
          polygonOffset: true, // keep element edges visible on top
          polygonOffsetFactor: 1,
          polygonOffsetUnits: 1,
        }),
      );

      // Element edges, each drawn once.
      const seen = new Set<number>();
      const lines: number[] = [];
      const n = part.node_count;
      for (let i = 0; i < q.length; i += 4) {
        for (let k = 0; k < 4; k++) {
          const a = q[i + k], b = q[i + ((k + 1) & 3)];
          const key = a < b ? a * n + b : b * n + a;
          if (!seen.has(key)) {
            seen.add(key);
            lines.push(a, b);
          }
        }
      }
      const edgeGeometry = new THREE.BufferGeometry();
      edgeGeometry.setAttribute("position", display.position);
      edgeGeometry.setIndex(lines);
      const edges = new THREE.LineSegments(edgeGeometry, edgeMaterial.clone());

      root.add(mesh, edges);
      display.faces.push({ mesh, edges, color: sectionColor });
      layers.edges.push(edges);
      if (part.name === "MidSkin") layers.skin.push(mesh, edges);
      if (group.kind === "solid") {
        layers.borders.push(mesh, edges);
      }
      if (part.name === "Stiffeners") layers.inpRibs.push(mesh, edges);
    }
  }

  // Reference points, rigid-body clamp node sets, boundary condition and load.
  const bc = layers.bc;
  for (const rp of model.reference_points) {
    const [x, y, z] = rp.xyz;
    const marker = new THREE.Mesh(new THREE.OctahedronGeometry(5), new THREE.MeshBasicMaterial({ color: MARKER_COLOR }));
    marker.position.set(x, y, z);
    bc.add(marker);
    const isTop = rp.name.startsWith("TOP");
    const bcText = boundaryText(model.boundaries, rp.name);
    const label = textSprite(`${isTop ? "RP-Top" : "RP-Bottom"}${bcText ? ` · ${bcText}` : ""}`, MARKER_COLOR, 13);
    label.position.set(x + 10, y, z + 22);
    bc.add(label);
    const load = model.loads.find((l) => l.startsWith(rp.name));
    if (load) {
      const [, dofText, valueText] = load.split(",").map((s) => s.trim());
      const dof = Number(dofText), value = Number(valueText);
      if (dof >= 1 && dof <= 3 && value) {
        const dir = new THREE.Vector3(dof === 1 ? 1 : 0, dof === 2 ? 1 : 0, dof === 3 ? 1 : 0).multiplyScalar(Math.sign(value));
        const length = 110;
        const arrow = new THREE.ArrowHelper(dir, new THREE.Vector3(x, y, z).addScaledVector(dir, -length), length, LOAD_COLOR, 30, 16);
        bc.add(arrow);
        const loadLabel = textSprite(`CF${dof} = ${value}`, LOAD_COLOR, 13);
        loadLabel.position.set(x + 10, y - dir.y * length, z + 6);
        bc.add(loadLabel);
      }
    }
  }
  for (const set of model.clamp_sets) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(Float32Array.from(set.xyz), 3));
    const points = new THREE.Points(geometry, new THREE.PointsMaterial({ color: MARKER_COLOR, size: 3, sizeAttenuation: false }));
    bc.add(points);
    layers.clamps.push(points);
  }
  root.add(bc, layers.voronoi);
  return layers;
}

/** Replace the generated stiffeners (Voronoi walls + two side walls) for a new design. */
function buildVoronoi(layers: Layers, ribs: VoronoiRibs | null): { ribElements: number; edgeElements: number } | null {
  disposeObject(layers.voronoi);
  layers.voronoi.clear();
  layers.ribParts = [];
  if (!ribs) return null;
  const { W, H, stiffH } = ribs;
  const side: [number, number, number, number][] = [[-W / 2, -H / 2, -W / 2, H / 2], [W / 2, -H / 2, W / 2, H / 2]];
  const out = { ribElements: 0, edgeElements: 0 };
  for (const [segs, section] of [[ribs.segments, "Stiffener_Sec"], [side, "Stiffener_Edge_Sec"]] as const) {
    const m = wallMesh(segs as [number, number, number, number][], stiffH);
    const part = partGeometry(m.positions);
    const tris: number[] = [];
    const lines: number[] = [];
    for (let i = 0; i < m.quads.length; i += 4) {
      const [a, b, c, d] = m.quads.slice(i, i + 4);
      tris.push(a, b, c, a, c, d);
      lines.push(a, b, b, c, c, d, d, a);
    }
    const faceGeometry = new THREE.BufferGeometry();
    faceGeometry.setAttribute("position", part.position);
    faceGeometry.setIndex(tris);
    faceGeometry.computeVertexNormals();
    const mesh = new THREE.Mesh(
      faceGeometry,
      new THREE.MeshLambertMaterial({
        color: new THREE.Color(SECTION_COLORS[section]), side: THREE.DoubleSide,
        polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
      }),
    );
    const edgeGeometry = new THREE.BufferGeometry();
    edgeGeometry.setAttribute("position", part.position);
    edgeGeometry.setIndex(lines);
    const edges = new THREE.LineSegments(edgeGeometry, new THREE.LineBasicMaterial({ color: 0x161a1f, transparent: true, opacity: 0.55 }));
    edges.userData.isEdges = true;
    // Keep the wall outlines readable over the contour with the element mesh off.
    const crestGeometry = new THREE.BufferGeometry();
    crestGeometry.setAttribute("position", part.position);
    crestGeometry.setIndex(m.crests);
    const crest = new THREE.LineSegments(crestGeometry, new THREE.LineBasicMaterial({ color: 0x172a3b, transparent: true, opacity: 0.55 }));
    crest.userData.isRibCrest = true;
    part.faces.push({ mesh, edges, crest, color: SECTION_COLORS[section] });
    layers.ribParts.push(part);
    layers.voronoi.add(mesh, edges, crest);
    if (section === "Stiffener_Sec") out.ribElements = m.elements;
    else out.edgeElements = m.elements;
  }
  return out;
}

function projectField(part: PartGeometry, field: ModeField | null) {
  if (!field) {
    part.u3 = null;
    part.colors = null;
    return;
  }
  const { rest, borderDepth } = part;
  const values = part.u3 ?? new Float32Array(part.position.count);
  const colors = part.colors ?? new THREE.BufferAttribute(new Float32Array(rest.length), 3).setUsage(THREE.DynamicDrawUsage);
  const color = new THREE.Color();
  for (let i = 0; i < values.length; i++) {
    const u3 = sampleSkinU3(field, rest[3 * i], rest[3 * i + 1], borderDepth);
    values[i] = u3;
    color.setRGB(...contourColor(u3, field.min, field.max), THREE.SRGBColorSpace);
    colors.setXYZ(i, color.r, color.g, color.b);
  }
  part.u3 = values;
  part.colors = colors;
  colors.needsUpdate = true;
}

function applyContour(part: PartGeometry, on: boolean) {
  const colored = on && part.colors !== null;
  for (const { mesh, color } of part.faces) {
    if (colored && part.colors) mesh.geometry.setAttribute("color", part.colors);
    else mesh.geometry.deleteAttribute("color");
    mesh.material.color.set(colored ? 0xffffff : color);
    if (mesh.material.vertexColors !== colored) {
      mesh.material.vertexColors = colored;
      mesh.material.needsUpdate = true;
    }
  }
}

function applyDeformation(part: PartGeometry, amplitude: number, borderHeightScale: number) {
  const heightScale = part.borderDepth > 0 ? borderHeightScale : 1;
  const { rest, position, u3 } = part;
  for (let i = 0; i < position.count; i++) {
    position.setZ(i, rest[3 * i + 2] * heightScale + amplitude * (u3?.[i] ?? 0));
  }
  position.needsUpdate = true; // shared by faces and their element edges
  for (const { mesh, edges, crest } of part.faces) {
    mesh.geometry.computeVertexNormals();
    mesh.geometry.computeBoundingBox();
    mesh.geometry.computeBoundingSphere();
    edges.geometry.computeBoundingBox();
    edges.geometry.computeBoundingSphere();
    crest?.geometry.computeBoundingBox();
    crest?.geometry.computeBoundingSphere();
  }
}

const InpView = forwardRef<ModelViewHandle, Props>(function InpView(
  { model, showSkin, showBorders, showMesh, showBc, field, showContour, ribSource, voronoi, onVoronoiStats },
  ref,
) {
  const containerRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<Stage | null>(null);
  const layersRef = useRef<Layers | null>(null);
  const cameraView = useRef<CameraView>(DEFAULT_CAMERA_VIEW);

  useEffect(() => {
    const stage = createStage(containerRef.current!, { ambient: 0.45, headlight: 0.75 });
    stageRef.current = stage;
    return () => {
      stage.dispose(); // label textures are released by the model effect's cleanup
      stageRef.current = null;
      layersRef.current = null;
    };
  }, []);

  function setView(view: CameraView) {
    cameraView.current = view;
    if (layersRef.current) stageRef.current?.setView(view);
  }

  useImperativeHandle(ref, () => ({
    fit: () => stageRef.current?.fit(),
    reset: () => {
      cameraView.current = DEFAULT_CAMERA_VIEW;
      stageRef.current?.reset();
    },
    setView,
  }));

  useEffect(() => {
    const stage = stageRef.current;
    if (!stage || !model) return;
    const layers = buildModel(model);
    const { center, radius } = plateFrame(model);
    stage.setFrame(center, radius);
    stage.group.add(layers.root);
    layersRef.current = layers;
    return () => {
      stage.group.remove(layers.root);
      layers.bc.traverse((s) => (s as THREE.Sprite).isSprite && (s as THREE.Sprite).material.map?.dispose());
      disposeObject(layers.root);
      layersRef.current = null;
    };
  }, [model]);

  useEffect(() => {
    const layers = layersRef.current;
    if (!layers) return;
    const stats = buildVoronoi(layers, voronoi);
    if (stats) onVoronoiStats?.(stats);
  }, [model, voronoi, onVoronoiStats]);

  useEffect(() => {
    const layers = layersRef.current;
    if (!layers) return;
    for (const part of [...layers.parts, ...layers.ribParts]) projectField(part, field);
  }, [model, voronoi, field]);

  useEffect(() => {
    const layers = layersRef.current;
    if (!layers) return;
    for (const part of [...layers.parts, ...layers.ribParts]) applyContour(part, showContour);
    stageRef.current?.requestRender();
  }, [model, voronoi, field, showContour]);

  useEffect(() => {
    const layers = layersRef.current;
    if (!layers) return;
    const borderHeightScale = ribSource === "voronoi" && voronoi && layers.solidHeight > 0
      ? voronoi.stiffH / layers.solidHeight
      : 1;
    const amplitude = field ? deformationReference(field) : 0;
    for (const part of [...layers.parts, ...layers.ribParts]) applyDeformation(part, amplitude, borderHeightScale);
    for (const clamp of layers.clamps) clamp.scale.z = borderHeightScale;
    stageRef.current?.requestRender();
  }, [model, voronoi, field, ribSource]);

  useEffect(() => {
    const layers = layersRef.current;
    if (!layers) return;
    const useVoronoi = ribSource === "voronoi" && voronoi !== null;
    for (const o of layers.edges) o.visible = showMesh;
    for (const o of layers.borders) o.visible = showBorders && (o.type !== "LineSegments" || showMesh);
    for (const o of layers.skin) o.visible = showSkin && (o.type !== "LineSegments" || showMesh);
    for (const o of layers.inpRibs) o.visible = !useVoronoi && (o.type !== "LineSegments" || showMesh);
    layers.voronoi.visible = useVoronoi;
    layers.voronoi.traverse((o) => {
      if (o.userData.isEdges) o.visible = showMesh;
      if (o.userData.isRibCrest) o.visible = !showMesh;
    });
    layers.bc.visible = showBc;
    stageRef.current?.requestRender();
  }, [model, voronoi, showSkin, showBorders, showMesh, showBc, ribSource]);

  useEffect(() => {
    if (model) setView(cameraView.current);
  }, [model]);

  return <div ref={containerRef} className="fill" />;
});

export default InpView;
