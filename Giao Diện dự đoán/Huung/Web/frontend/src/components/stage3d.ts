// Orthographic 3D stage with Z-up orbit controls and a fixed plate-centered frame.
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { CAMERA_VIEWS, DEFAULT_CAMERA_VIEW, type CameraView } from "./viewHandle";

const DEFAULT_DIRECTION = new THREE.Vector3(...CAMERA_VIEWS[DEFAULT_CAMERA_VIEW].direction).normalize();
const TRIAD_SIZE = 120; // px

export interface Stage {
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.OrthographicCamera;
  controls: OrbitControls;
  group: THREE.Group;
  requestRender(): void;
  setFrame(center: THREE.Vector3, radius: number): void;
  setView(view: CameraView): void;
  fit(): void;
  reset(): void;
  dispose(): void;
}

interface Options {
  ambient: number; // ambient light intensity (× π)
  headlight: number; // camera-mounted directional light (× π)
}

function makeLabel(text: string, color: string): THREE.Sprite {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 64;
  const ctx = canvas.getContext("2d")!;
  ctx.font = "600 40px Inter, system-ui, sans-serif";
  ctx.fillStyle = color;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, 32, 34);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, depthTest: false }));
  sprite.scale.setScalar(0.5);
  return sprite;
}

function buildTriad(): THREE.Scene {
  const scene = new THREE.Scene();
  const axes: [THREE.Vector3, string, string][] = [
    [new THREE.Vector3(1, 0, 0), "#e0605e", "X"],
    [new THREE.Vector3(0, 1, 0), "#6cc070", "Y"],
    [new THREE.Vector3(0, 0, 1), "#5d9ee0", "Z"],
  ];
  for (const [dir, color, name] of axes) {
    const arrow = new THREE.ArrowHelper(dir, new THREE.Vector3(), 1, color, 0.22, 0.11);
    (arrow.line.material as THREE.LineBasicMaterial).depthTest = false;
    scene.add(arrow);
    const label = makeLabel(name, color);
    label.position.copy(dir).multiplyScalar(1.32);
    scene.add(label);
  }
  return scene;
}

export function disposeObject(root: THREE.Object3D) {
  root.traverse((o) => {
    const m = o as THREE.Mesh;
    m.geometry?.dispose();
    const mat = m.material as THREE.Material | THREE.Material[] | undefined;
    if (Array.isArray(mat)) mat.forEach((x) => x.dispose());
    else mat?.dispose();
  });
}

export function createStage(container: HTMLElement, options: Options): Stage {
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setClearColor(0x171c22, 1);
  renderer.autoClear = false;
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 10000);
  camera.up.set(0, 0, 1);
  scene.add(camera);
  scene.add(new THREE.AmbientLight(0xffffff, options.ambient * Math.PI));
  const headlight = new THREE.DirectionalLight(0xffffff, options.headlight * Math.PI);
  headlight.position.set(0.3, 0.4, 1);
  camera.add(headlight);

  const group = new THREE.Group();
  scene.add(group);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.18;
  controls.rotateSpeed = 0.8;
  controls.screenSpacePanning = true;
  controls.mouseButtons = { LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.PAN, RIGHT: THREE.MOUSE.PAN };

  const triadScene = buildTriad();
  const triadCamera = new THREE.OrthographicCamera(-1.75, 1.75, 1.75, -1.75, 0.1, 10);

  let frame = 0;
  const plateCenter = new THREE.Vector3();
  let plateRadius = 0;
  const render = () => {
    frame = 0;
    controls.update();
    const { clientWidth: w, clientHeight: h } = container;
    if (w === 0 || h === 0) return;
    renderer.setScissorTest(false);
    renderer.setViewport(0, 0, w, h);
    renderer.clear();
    renderer.render(scene, camera);
    // Orientation triad in the lower-left corner, following the camera rotation.
    triadCamera.position.copy(camera.position).sub(controls.target).normalize().multiplyScalar(5);
    triadCamera.up.copy(camera.up);
    triadCamera.lookAt(0, 0, 0);
    renderer.setScissorTest(true);
    renderer.setScissor(12, 10, TRIAD_SIZE, TRIAD_SIZE);
    renderer.setViewport(12, 10, TRIAD_SIZE, TRIAD_SIZE);
    renderer.clearDepth();
    renderer.render(triadScene, triadCamera);
  };
  const requestRender = () => {
    if (!frame) frame = requestAnimationFrame(render);
  };
  controls.addEventListener("change", requestRender);
  const updateFrustum = () => {
    const { clientWidth: w, clientHeight: h } = container;
    const aspect = w > 0 && h > 0 ? w / h : 1;
    // One framing radius for all views keeps the plate the same scale when rotating.
    const halfHeight = Math.max(1, plateRadius) * 1.08 / Math.min(1, aspect);
    camera.left = -halfHeight * aspect;
    camera.right = halfHeight * aspect;
    camera.top = halfHeight;
    camera.bottom = -halfHeight;
    camera.far = Math.max(10, plateRadius * 8);
    camera.updateProjectionMatrix();
  };

  const orient = (back: THREE.Vector3, resetZoom = false) => {
    if (plateRadius <= 0) return;
    const damping = controls.enableDamping;
    controls.enableDamping = false;
    controls.update(); // consume pending orbit/pan movement
    controls.target.copy(plateCenter);
    camera.position.copy(plateCenter).addScaledVector(back, plateRadius * 3);
    if (resetZoom) camera.zoom = 1;
    camera.updateProjectionMatrix();
    controls.update();
    controls.enableDamping = damping;
    requestRender();
  };

  const resize = () => {
    const { clientWidth: w, clientHeight: h } = container;
    if (w === 0 || h === 0) return;
    renderer.setSize(w, h);
    updateFrustum();
    // setSize() clears the drawing buffer; draw again right now (ResizeObserver
    // runs before paint) instead of next frame, otherwise one blank frame flickers.
    cancelAnimationFrame(frame);
    render();
  };
  const observer = new ResizeObserver(resize);
  observer.observe(container);
  resize();

  return {
    renderer, scene, camera, controls, group, requestRender,
    setFrame(center, radius) {
      plateCenter.copy(center);
      plateRadius = Math.max(1, radius);
      updateFrustum();
    },
    setView: (view) => orient(new THREE.Vector3(...CAMERA_VIEWS[view].direction).normalize()),
    fit: () => orient(camera.position.clone().sub(controls.target).normalize(), true),
    reset: () => orient(DEFAULT_DIRECTION, true),
    dispose() {
      cancelAnimationFrame(frame);
      observer.disconnect();
      controls.dispose();
      disposeObject(scene);
      triadScene.traverse((o) => {
        if (o instanceof THREE.ArrowHelper) o.dispose();
        if (o instanceof THREE.Sprite) {
          o.material.map?.dispose();
          o.material.dispose();
        }
      });
      renderer.forceContextLoss();
      renderer.dispose();
      container.removeChild(renderer.domElement);
    },
  };
}
