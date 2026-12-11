"""Inference engine: loads the trained ANN and CNN once and serves predictions.

Everything model-related is reused from the original project code in
``ML/Dự đoán modeshape`` (network class, spatial-feature builder, Voronoi
geometry, mass routines).  Nothing in ``ML/`` is modified or written to.
"""

from __future__ import annotations

import functools
import sys
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WEB_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = WEB_DIR.parent
ML_DIR = PROJECT_DIR / "ML"
MODESHAPE_DIR = ML_DIR / "Dự đoán modeshape"
LOAD_DIR = ML_DIR / "Dự đoán tải"
ANN_PATH = LOAD_DIR / "best_ann_critical_load_model.joblib"
CNN_PATH = MODESHAPE_DIR / "best_cnn_mode_shape_model.pt"

# Make the original modules importable (LHS_case, mode_shape_data_utils, ...).
if str(MODESHAPE_DIR) not in sys.path:
    sys.path.insert(0, str(MODESHAPE_DIR))

import joblib  # noqa: E402
import torch  # noqa: E402

import LHS_case  # noqa: E402
import mode_shape_data_utils  # noqa: E402
from train_cnn_mode_shape import ConditionalCNN, upsample_modes  # noqa: E402

# ---------------------------------------------------------------------------
# Design bounds; the Voronoi sampler also requires kz <= ky.
# Order here is the UI order; each model gets its own explicit order below.
# ---------------------------------------------------------------------------
PARAMETERS = (
    {"name": "nx", "group": "voronoi", "min": 5, "max": 30, "integer": True, "unit": None, "default": 15},
    {"name": "kx", "group": "voronoi", "min": 0.0, "max": 1.0, "integer": False, "unit": None, "default": 0.5},
    {"name": "ky", "group": "voronoi", "min": 0.2, "max": 5.0, "integer": False, "unit": None, "default": 2.0},
    {"name": "kz", "group": "voronoi", "min": 0.0, "max": 5.0, "integer": False, "unit": None, "default": 1.0},
    {"name": "T_STIFF", "group": "structural", "min": 1.0, "max": 3.0, "integer": False, "unit": "mm", "default": 2.0},
    {"name": "STIFF_H", "group": "structural", "min": 8.0, "max": 16.0, "integer": False, "unit": "mm", "default": 12.0},
    {"name": "T_SKIN", "group": "structural", "min": 2.0, "max": 3.0, "integer": False, "unit": "mm", "default": 2.5},
)

ANN_FEATURES = ("nx", "kx", "ky", "kz", "T_STIFF", "STIFF_H", "T_SKIN")
CNN_FEATURES = ("nx", "kx", "ky", "kz", "T_STIFF", "T_SKIN", "STIFF_H")


def validate(params: dict) -> dict[str, str]:
    """Return {field: message} for every invalid parameter (empty if valid)."""
    errors: dict[str, str] = {}
    for spec in PARAMETERS:
        name = spec["name"]
        value = params.get(name)
        if value is None:
            errors[name] = "Required"
            continue
        if not np.isfinite(value):
            errors[name] = "Must be a finite number"
            continue
        if spec["integer"] and float(value) != int(value):
            errors[name] = "Must be an integer"
        elif not spec["min"] <= value <= spec["max"]:
            errors[name] = f"Range {spec['min']}–{spec['max']}"
    if "ky" not in errors and "kz" not in errors and params["kz"] > params["ky"]:
        errors["kz"] = "kz must be ≤ ky"
    return errors


# ---------------------------------------------------------------------------
# Geometry cache.  spatial_inputs() and calculate_stiffener_mass() both call
# collect_interior_stiffener_segments(); the Voronoi construction is the
# slowest step (up to ~2 s for nx=30), so the original function is wrapped
# with a cache and the wrapper is installed in both modules' namespaces.
# The wrapper returns a fresh list because spatial_inputs() appends to it.
# ---------------------------------------------------------------------------
_original_segments = LHS_case.collect_interior_stiffener_segments


@functools.lru_cache(maxsize=64)
def _cached_segments(nx, kx, ky, kz, x0, y0, x1, y1):
    return tuple(_original_segments(nx, kx, ky, kz, x0, y0, x1, y1))


def _segments(nx, kx, ky, kz, x0, y0, x1, y1):
    key = tuple(float(v) for v in (nx, kx, ky, kz, x0, y0, x1, y1))
    return list(_cached_segments(*key))


LHS_case.collect_interior_stiffener_segments = _segments
mode_shape_data_utils.collect_interior_stiffener_segments = _segments


@dataclass
class Grid:
    x0: float
    y0: float
    dx: float
    dy: float
    nx: int  # columns (x direction)
    ny: int  # rows (y direction)


class Engine:
    def __init__(self) -> None:
        self.ready = False
        self.error: str | None = None
        self._lock = threading.Lock()

    # -- loading ------------------------------------------------------------
    def load(self) -> None:
        t0 = time.perf_counter()
        torch.set_num_threads(4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # sklearn pickle-version notice
            bundle = joblib.load(ANN_PATH)
        self.ann = bundle["model"]
        if tuple(bundle["features"]) != ANN_FEATURES:
            raise RuntimeError(f"Unexpected ANN feature order: {bundle['features']}")
        self.ann_meta = {k: bundle[k] for k in ("model_name", "target", "metrics")}

        ckpt = torch.load(CNN_PATH, map_location="cpu", weights_only=False)
        if tuple(ckpt["feature_names"]) != CNN_FEATURES:
            raise RuntimeError(f"Unexpected CNN feature order: {ckpt['feature_names']}")
        if ckpt.get("model_class") != "ConditionalCNN":
            raise RuntimeError(f"Unexpected CNN class: {ckpt.get('model_class')}")
        model = ConditionalCNN(base_channels=int(ckpt["base_channels"]))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        self.cnn = model
        self.feature_mean = ckpt["feature_mean"].numpy()
        self.feature_std = ckpt["feature_std"].numpy()
        self.mean_mode = ckpt["mean_mode"].numpy()  # (1, ny, nx)
        self.residual_scale = float(ckpt["residual_scale"])
        self.stride = int(ckpt["grid_stride"])
        self.x_mm = ckpt["x_mm"].numpy()  # (ny, nx), x varies along columns
        self.y_mm = ckpt["y_mm"].numpy()  # (ny, nx), y varies along rows
        self.cnn_meta = {
            "best_epoch": int(ckpt["best_epoch"]),
            "validation_mae": float(ckpt["validation_mae"]),
            "training_grid": list(ckpt["training_grid_shape"]),
        }

        xs, ys = self.x_mm[0, :], self.y_mm[:, 0]
        if not (np.allclose(self.x_mm, xs[None, :]) and np.allclose(self.y_mm, ys[:, None])):
            raise RuntimeError("CNN grid is not a regular x/y meshgrid")
        dx, dy = np.diff(xs), np.diff(ys)
        if not (np.allclose(dx, dx[0]) and np.allclose(dy, dy[0])):
            raise RuntimeError("CNN grid spacing is not uniform")
        self.grid = Grid(float(xs[0]), float(ys[0]), float(dx[0]), float(dy[0]), len(xs), len(ys))
        g = LHS_case.GEOMETRY_RANGES
        self.plate = {
            "W": float(g["W"][0]),
            "H": float(g["H"][0]),
            "T_EDGE": float(g["T_EDGE"][0]),
            "BORDER_H": float(g["BORDER_H"][0]),
        }
        if not (np.isclose(xs[-1] - xs[0], self.plate["W"]) and np.isclose(ys[-1] - ys[0], self.plate["H"])):
            raise RuntimeError("CNN grid does not span the Voronoi domain W x H")

        # Warm-up: the first torch/scipy call pays one-off initialisation costs
        # (~5 s); do it here so the user's first prediction is fast.
        self.predict({p["name"]: p["default"] for p in PARAMETERS})
        _cached_segments.cache_clear()

        self.load_seconds = time.perf_counter() - t0
        self.ready = True

    # -- inference ----------------------------------------------------------
    def critical_load(self, p: dict) -> float:
        import pandas as pd

        frame = pd.DataFrame([[float(p[k]) for k in ANN_FEATURES]], columns=list(ANN_FEATURES))
        return float(self.ann.predict(frame)[0])

    def mode_shape(self, p: dict) -> np.ndarray:
        """Replicates the evaluation path of train_cnn_mode_shape.train()."""
        design = np.array([[float(p[k]) for k in CNN_FEATURES]])
        spatial = mode_shape_data_utils.spatial_inputs(design, self.x_mm, self.y_mm)
        s = self.stride
        spatial_t = torch.as_tensor(spatial[:, :, ::s, ::s], dtype=torch.float32)
        design_t = torch.as_tensor((design - self.feature_mean) / self.feature_std, dtype=torch.float32)
        with torch.inference_mode():
            normalized = self.cnn(spatial_t, design_t).numpy()
        low = normalized * self.residual_scale + self.mean_mode[:, ::s, ::s]
        full = upsample_modes(low.astype(np.float32), self.x_mm.shape)
        return full[0, 0]  # (ny, nx)

    def geometry(self, p: dict) -> dict:
        W, H = self.plate["W"], self.plate["H"]
        geom = {key: float(bounds[0]) for key, bounds in LHS_case.GEOMETRY_RANGES.items()}
        geom.update(T_STIFF=float(p["T_STIFF"]), T_SKIN=float(p["T_SKIN"]), STIFF_H=float(p["STIFF_H"]))
        geom.update(X0=-W / 2.0, X1=W / 2.0, Y0=-H / 2.0, Y1=H / 2.0)
        rib_mass, segments, length = LHS_case.calculate_stiffener_mass(
            float(p["nx"]), float(p["kx"]), float(p["ky"]), float(p["kz"]), geom
        )
        skin_mass, border_mass = LHS_case.calculate_skin_border_mass(geom)
        return {
            "segments": [[round(v, 4) for v in seg] for seg in segments],
            "rib_length_mm": length,
            "rib_mass_kg": rib_mass,
            "skin_mass_kg": skin_mass,
            "border_mass_kg": border_mass,
        }

    def predict(self, p: dict) -> dict:
        with self._lock:  # torch already uses intra-op threads
            t0 = time.perf_counter()
            load = self.critical_load(p)
            t1 = time.perf_counter()
            u3 = self.mode_shape(p)
            t2 = time.perf_counter()
            geometry = self.geometry(p)  # reuses the cached Voronoi segments
            t3 = time.perf_counter()
        if not (np.isfinite(load) and np.isfinite(u3).all()):
            raise RuntimeError("Model returned non-finite values")
        g = self.grid
        return {
            "params": {k: p[k] for k in ANN_FEATURES},
            "critical_load_kN": load,
            "mode": {
                "x0": g.x0, "y0": g.y0, "dx": g.dx, "dy": g.dy, "nx": g.nx, "ny": g.ny,
                # Row-major: index = row * nx + col, row along y, col along x.
                "u3": np.round(u3.astype(np.float64), 6).ravel().tolist(),
                "min": float(u3.min()),
                "max": float(u3.max()),
            },
            "geometry": geometry,
            "timing_ms": {
                "ann": (t1 - t0) * 1e3,
                "cnn": (t2 - t1) * 1e3,
                "geometry": (t3 - t2) * 1e3,
                "total": (t3 - t0) * 1e3,
            },
        }

    def config(self) -> dict:
        g = self.grid
        return {
            "parameters": PARAMETERS,
            "ann_features": ANN_FEATURES,
            "cnn_features": CNN_FEATURES,
            "grid": {"nx": g.nx, "ny": g.ny, "x0": g.x0, "y0": g.y0, "dx": g.dx, "dy": g.dy},
            "plate": self.plate,
            "models": {
                "load": {"name": "ANN", "file": ANN_PATH.name, **self.ann_meta},
                "mode": {"name": "CNN", "file": CNN_PATH.name, **self.cnn_meta},
            },
            "load_seconds": self.load_seconds,
        }
