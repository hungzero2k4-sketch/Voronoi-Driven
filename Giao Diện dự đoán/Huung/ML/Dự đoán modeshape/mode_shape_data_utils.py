"""Utilities for loading Voronoi skin mode data for the CNN workflow."""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from LHS_case import collect_interior_stiffener_segments


FEATURES = ("nx", "kx", "ky", "kz", "T_STIFF", "T_SKIN", "STIFF_H")
GRID_FIELDS = tuple(
    f"SkinGrid_{name}"
    for name in ("X0_mm", "Y0_mm", "Z0_mm", "DX_mm", "DY_mm", "NX", "NY")
)


def read_skin_modes(path: Path):
    """Read design variables and signed SkinNode*_U3 fields from one CSV."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        columns = next(reader)
        u3_columns = sorted(
            (int(match[1]), i)
            for i, name in enumerate(columns)
            if (match := re.fullmatch(r"SkinNode(\d+)_U3", name))
        )
        if not u3_columns or [n for n, _ in u3_columns] != list(range(1, len(u3_columns) + 1)):
            raise ValueError("Expected a continuous range of signed SkinNode*_U3 columns")
        mode_index = columns.index("Mode_ID")
        id_index = columns.index("Case_ID")
        feature_indices = [columns.index(name) for name in FEATURES]
        grid_indices = [columns.index(name) for name in GRID_FIELDS]
        cases = {}
        shared_grid = None
        for row in reader:
            case_id = int(row[id_index])
            if case_id in cases:
                raise ValueError(f"Duplicate Case_ID {case_id}")
            grid = tuple(float(row[i]) for i in grid_indices)
            shared_grid = grid if shared_grid is None else shared_grid
            if grid != shared_grid or int(row[mode_index]) != 1:
                raise ValueError(f"Case {case_id} does not share the skin grid or mode number")
            _, _, _, dx, dy, nx, ny = grid
            if nx != int(nx) or ny != int(ny) or dx <= 0 or dy <= 0 or nx * ny != len(u3_columns):
                raise ValueError(f"Invalid skin grid for Case {case_id}")
            design = np.array([float(row[i]) for i in feature_indices])
            mode = np.array([float(row[i]) for _, i in u3_columns], dtype=np.float32)
            if not np.isfinite(design).all() or not np.isfinite(mode).all() or not np.any(mode):
                raise ValueError(f"Case {case_id} has invalid design values or an invalid mode")
            # The sign of an eigenvector is arbitrary; keep its dominant U3 positive.
            mode *= np.sign(mode[np.argmax(np.abs(mode))])
            cases[case_id] = (design, mode.reshape(int(ny), int(nx)))

    ids = np.array(sorted(cases))
    if len(ids) < 20:
        raise ValueError("At least 20 complete cases are required for train/validation/test")
    x0, y0, _, dx, dy, nx, ny = shared_grid
    x, y = np.meshgrid(x0 + dx * np.arange(int(nx)), y0 + dy * np.arange(int(ny)))
    designs, modes = zip(*(cases[case_id] for case_id in ids))
    return ids, np.stack(designs), np.stack(modes)[:, None], x, y


def spatial_inputs(designs: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Create normalized x/y and Voronoi-rib-distance channels."""
    x0, x1 = x.min(), x.max()
    y0, y1 = y.min(), y.max()
    queries = np.column_stack((x.ravel(), y.ravel()))
    sampling = min(x[0, 1] - x[0, 0], y[1, 0] - y[0, 0]) / 3
    ribs = []
    for design in designs:
        nx, kx, ky, kz = map(float, design[:4])
        segments = collect_interior_stiffener_segments(nx, kx, ky, kz, x0, y0, x1, y1)
        segments += [(x0, y0, x0, y1), (x1, y0, x1, y1)]
        points = []
        for xa, ya, xb, yb in segments:
            count = int(np.ceil(np.hypot(xb - xa, yb - ya) / sampling)) + 1
            points.append(np.column_stack((np.linspace(xa, xb, count), np.linspace(ya, yb, count))))
        distance, _ = cKDTree(np.concatenate(points)).query(queries)
        ribs.append(np.exp(-distance.reshape(x.shape) / (3 * sampling)))
    coordinates = np.stack(
        (2 * (x - x0) / (x1 - x0) - 1, 2 * (y - y0) / (y1 - y0) - 1)
    )
    return np.concatenate(
        (np.broadcast_to(coordinates, (len(designs), *coordinates.shape)), np.stack(ribs)[:, None]),
        axis=1,
    ).astype(np.float32)
