# -*- coding: utf-8 -*-
"""
Latin Hypercube Sampling (LHS) cho tam co gan Voronoi.

Tham so Voronoi nx/kx/ky/kz va T_STIFF su dung khoang tham khao bai bao.
T_SKIN (2-3 mm) va STIFF_H (8-16 mm) la khoang KHAO SAT DE XUAT,
khong phai khoang thiet ke do bai bao cong bo.

Muc tieu nghien cuu: giam khoi luong GAN + SKIN, khong ap gioi han 3.89 kg.
  - M_gan: gan Voronoi va hai gan doc bien (T_EDGE=3 mm co dinh).
  - M_skin: W * H * T_SKIN * density.
  - M_border: 2 * W * BORDER_H * STIFF_H * density (bien thien theo STIFF_H).
  - RibSkinMass_kg = M_gan + M_skin la HAM MUC TIEU DE GIAM THIEU.
  - TotalMass_kg = RibSkinMass_kg + M_border chi dung DE THEO DOI, KHONG LOC.
  - LHS lay mau da dang; KHONG chi giu case nhe nhat de tranh lech tap ML.
  - Danh gia toi uu can ket hop ket qua Buckling/Eigenvalue sau Abaqus.
  - T_EDGE va cac thong so co dinh khong xuat ra CSV.
"""

import os
import math
import io
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import qmc


# ======================================================================
# KHOANG LHS: THAM SO VORONOI (THEO BAI BAO)
# ======================================================================
NX_RANGE = (5, 30)  # Integer design variable, inclusive.
KX_RANGE = (0.0, 1.0)
KY_RANGE = (0.2, 5.0)
# kz = ky * u, u duoc lay mau LHS trong [0, 1].


# ======================================================================
# THAM SO HINH HOC (don vi: mm)
# (min, max): 2 dau bang nhau => giu co dinh, khong chiem chieu LHS.
# ======================================================================
GEOMETRY_RANGES = {
    # Bang 7: day la KHOANG TOI UU HOA duoc bai bao cong bo.
    'T_STIFF': (1.0, 3.0),

    # Cac khoang T_SKIN, STIFF_H la de xuat khao sat, khong phai khoang
    # duoc cong bo trong bai bao. Mau CS goc: T_SKIN=2.5, STIFF_H=12.
    'T_SKIN': (2.0, 3.0),
    'STIFF_H': (8.0, 16.0),
    'T_EDGE': (3.0, 3.0),
    'BORDER_H': (40.0, 40.0),
    'CLAMP_HALF_W': (45.0, 45.0),  # vung kep rong 90 mm
    'CLAMP_OFFSET': (10.0, 10.0),  # dai kep 30 mm trong border 40 mm
    'W': (480.0, 480.0),          # chieu rong mien Voronoi
    'H': (500.0, 500.0),          # chieu dai mien Voronoi
}


# ======================================================================
# CAC COT XUAT RA CSV (khong xuat T_EDGE va 9 cot hinh hoc co dinh)
# Cac gia tri co dinh van ton tai trong GEOMETRY_RANGES va duoc dung
# khi tao gian Voronoi, tinh chieu dai va khoi luong gan.
# ======================================================================
LHS_OUTPUT_COLUMNS = (
    'Case_ID', 'nx', 'kx', 'ky', 'kz',
    'T_STIFF', 'T_SKIN', 'STIFF_H',
    'StiffenerMass_kg', 'SkinMass_kg', 'RibSkinMass_kg',
    'BorderMass_kg', 'TotalMass_kg'
)
HIDDEN_FIXED_GEOMETRY = (
    'T_EDGE', 'BORDER_H', 'CLAMP_HALF_W', 'CLAMP_OFFSET', 'W', 'H'
)

# ======================================================================
# DUONG DAN / SO CASE
# ======================================================================
WORK_DIR = r"C:\Users\AD\Downloads\Voronoi_Panel"
NUM_CASES = 1000
DEFAULT_OUTPUT_CSV = os.path.join(WORK_DIR, 'LHS_cases.csv')

# None: moi lan chay sinh mau moi. Neu can tai lap co the dat 1 so nguyen.
RANDOM_SEED = 20261102

ALSI10MG_DENSITY_KG_MM3 = 2.65e-6
MAX_CANDIDATE_MULTIPLIER = 250


def _check_range(name, bounds, positive=False):
    if len(bounds) != 2:
        raise ValueError('%s phai co dang (min, max)' % name)
    low, high = float(bounds[0]), float(bounds[1])
    if not (np.isfinite(low) and np.isfinite(high) and low <= high):
        raise ValueError('Khoang %s khong hop le: %s' % (name, str(bounds)))
    if positive and low <= 0:
        raise ValueError('%s phai lon hon 0' % name)
    return low, high


def nx_integer_bounds():
    """Admissible integer nx values inside the declared range."""
    low, high = _check_range('nx', NX_RANGE, positive=True)
    first, last = int(math.ceil(low)), int(math.floor(high))
    if first > last:
        raise ValueError('NX_RANGE contains no integer values')
    return first, last


def nx_from_unit(values):
    """Map [0,1] into equal-width bins for nx=first,...,last.

    Discretizing the LHS coordinate this way avoids half-width endpoint bins
    produced by rounding a continuous nx. The other coordinates stay continuous.
    """
    first, last = nx_integer_bounds()
    unit = np.asarray(values, dtype=float)
    if not np.isfinite(unit).all():
        raise ValueError('Non-finite nx sampling coordinate')
    levels = last - first + 1
    return np.minimum(first + np.floor(np.clip(unit, 0.0, 1.0) * levels).astype(np.int64), last)


# The Voronoi clipping code below matches the Abaqus generator deliberately.
# It calculates the rib geometry and mass BEFORE costly Abaqus meshing/solving.
def generate_points(nx, kx, ky, kz, x0, y0, x1, y1):
    if ky <= 0: raise ValueError('ky phải > 0')
    if nx <= 0: raise ValueError('nx phải > 0')
    gamma = math.sqrt(ky)
    nx_real = nx * gamma
    d = (x1 - x0) / nx_real
    delta_x = kx * d
    delta_y = ky * d
    delta_z = kz * d

    num_cols = int(math.floor(nx_real)) + 3
    num_rows = int(math.floor((y1 - y0) / abs(delta_y))) + 3
    grid_width = (num_cols - 1) * d
    grid_height = (num_rows - 1) * abs(delta_y)
    start_x = (x0 + x1) / 2.0 - grid_width / 2.0
    start_y = (y0 + y1) / 2.0 - grid_height / 2.0

    pts = []
    for j in range(num_rows):
        for i in range(num_cols):
            px = start_x + i * d
            py = start_y + j * abs(delta_y)
            if i % 2 == 1: py += delta_z
            if j % 2 == 1: px += delta_x
            pts.append((px, py))
    return pts


def _clip_halfplane(poly, a, b, c):
    out = []
    if not poly: return out
    prev = poly[-1]
    fprev = a * prev[0] + b * prev[1] - c
    for cur in poly:
        fcur = a * cur[0] + b * cur[1] - c
        if fcur <= 0.0:
            if fprev > 0.0:
                t = min(1.0, max(0.0, fprev / (fprev - fcur)))
                out.append((prev[0] + t * (cur[0] - prev[0]), prev[1] + t * (cur[1] - prev[1])))
            out.append(cur)
        elif fprev <= 0.0:
            t = min(1.0, max(0.0, fprev / (fprev - fcur)))
            out.append((prev[0] + t * (cur[0] - prev[0]), prev[1] + t * (cur[1] - prev[1])))
        prev, fprev = cur, fcur
    return out


def voronoi_segments(pts, bx0, by0, bx1, by1):
    n = len(pts)
    segs = []
    for i in range(n):
        xi, yi = pts[i]
        poly = [(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)]
        r2 = max((px - xi) ** 2 + (py - yi) ** 2 for px, py in poly)

        order = sorted(range(n), key=lambda j: (pts[j][0] - xi) ** 2 + (pts[j][1] - yi) ** 2)
        for j in order:
            if j == i: continue
            dx = pts[j][0] - xi
            dy = pts[j][1] - yi
            d2 = dx * dx + dy * dy
            if d2 < 1e-18: continue
            if d2 > 4.0 * r2: break
            dl = math.sqrt(d2)
            a = dx / dl
            b = dy / dl
            c = a * xi + b * yi + 0.5 * dl
            poly = _clip_halfplane(poly, a, b, c)
            if not poly: break
            r2 = max((px - xi) ** 2 + (py - yi) ** 2 for px, py in poly)

        m = len(poly)
        if m >= 3:
            for k in range(m):
                p, q = poly[k], poly[(k + 1) % m]
                segs.append((p[0], p[1], q[0], q[1]))
    return segs


def clean_and_clip(segs, x0, y0, x1, y1, decimals=4, min_len=1e-4):
    seen = set()
    for xa, ya, xb, yb in segs:
        xa, ya = round(xa, decimals), round(ya, decimals)
        xb, yb = round(xb, decimals), round(yb, decimals)
        if (xa, ya) > (xb, yb): xa, ya, xb, yb = xb, yb, xa, ya
        seen.add((xa, ya, xb, yb))

    out = []
    for xs, ys, xe, ye in sorted(seen):
        dx, dy = xe - xs, ye - ys
        p = (-dx, dx, -dy, dy)
        q = (xs - x0, x1 - xs, ys - y0, y1 - ys)
        u1, u2, valid = 0.0, 1.0, True
        for pk, qk in zip(p, q):
            if pk == 0:
                if qk < 0: valid = False; break
            else:
                t = qk / pk
                if pk < 0:
                    u1 = max(u1, t)
                else:
                    u2 = min(u2, t)
        if valid and u1 <= u2:
            ax, ay = xs + u1 * dx, ys + u1 * dy
            bx, by = xs + u2 * dx, ys + u2 * dy
            if math.hypot(bx - ax, by - ay) > min_len:
                out.append((round(ax, decimals), round(ay, decimals), round(bx, decimals), round(by, decimals)))
    return out


def generate_voronoi_stiffener(nx, kx, ky, kz, x0, y0, x1, y1):
    pts = generate_points(nx, kx, ky, kz, x0, y0, x1, y1)
    m = 0.01 * max(x1 - x0, y1 - y0)
    segs = voronoi_segments(pts, x0 - m, y0 - m, x1 + m, y1 + m)
    return clean_and_clip(segs, x0, y0, x1, y1)



def collect_interior_stiffener_segments(nx, kx, ky, kz, x0, y0, x1, y1):
    """Return exactly the Voronoi rib segments added to the Abaqus sketch.

    The top/bottom rectangle boundary edges are not stiffeners; the left/right
    boundary ribs are modeled separately with T_EDGE thickness.
    """
    clipped_segments = generate_voronoi_stiffener(nx, kx, ky, kz,
                                                   x0, y0, x1, y1)
    interior = []
    for xa, ya, xb, yb in clipped_segments:
        if ((abs(ya - y1) < 1e-3 and abs(yb - y1) < 1e-3) or
                (abs(ya - y0) < 1e-3 and abs(yb - y0) < 1e-3) or
                (abs(xa - x0) < 1e-3 and abs(xb - x0) < 1e-3) or
                (abs(xa - x1) < 1e-3 and abs(xb - x1) < 1e-3)):
            continue
        interior.append((xa, ya, xb, yb))
    return interior


def calculate_stiffener_mass(nx, kx, ky, kz, geom):
    """Return (rib mass in kg, internal rib segments, total internal length mm).

    Shell mass = density * thickness * shell area.
    Stiffeners: internal Voronoi walls T_STIFF, and two side walls T_EDGE.
    NOT included: skin, top/bottom solid clamp/diffusion blocks.
    Aluminum AlSi10Mg density = 2.65 g/cm^3 = 2.65e-6 kg/mm^3
    (Liu et al., Thin-Walled Structures 2026, Table 6).
    """
    x0, y0, x1, y1 = (geom[key] for key in ('X0', 'Y0', 'X1', 'Y1'))
    segments = collect_interior_stiffener_segments(nx, kx, ky, kz,
                                                   x0, y0, x1, y1)
    internal_length = sum(math.hypot(xb - xa, yb - ya)
                          for xa, ya, xb, yb in segments)
    side_length = 2.0 * (y1 - y0)
    volume_mm3 = geom['STIFF_H'] * (
        geom['T_STIFF'] * internal_length + geom['T_EDGE'] * side_length)
    return (volume_mm3 * ALSI10MG_DENSITY_KG_MM3,
            segments, internal_length)


def calculate_skin_border_mass(geom):
    """Geometry-based mass, consistent with Abaqus BaseSolidExtrude(depth=STIFF_H)."""
    skin_volume = geom['W'] * geom['H'] * geom['T_SKIN']
    border_volume = 2.0 * geom['W'] * geom['BORDER_H'] * geom['STIFF_H']
    return (skin_volume * ALSI10MG_DENSITY_KG_MM3,
            border_volume * ALSI10MG_DENSITY_KG_MM3)


def _candidate_batch(n, rng, active_geom, nx_range=None, geometry_ranges=None):
    """Generate a new independent LHS candidate block in the full input range."""
    sampler = qmc.LatinHypercube(d=4 + len(active_geom),
                                 seed=int(rng.integers(0, 2**32 - 1)))
    lhs_mat = sampler.random(n=n)

    def scale(arr, bounds):
        low, high = bounds
        return np.round(low + (high - low) * arr, 2)

    geom_samples = {}
    active_dim = 4
    geometry_ranges = GEOMETRY_RANGES if geometry_ranges is None else geometry_ranges
    for key, bounds in geometry_ranges.items():
        if key in active_geom:
            geom_samples[key] = scale(lhs_mat[:, active_dim], bounds)
            active_dim += 1
        else:
            geom_samples[key] = np.full(n, round(float(bounds[0]), 2))

    if nx_range is None:
        nx_vals = nx_from_unit(lhs_mat[:, 0])
    else:
        first, last = nx_range
        nx_vals = np.minimum(first + np.floor(lhs_mat[:, 0] * (last - first + 1)).astype(np.int64), last)
    kx_vals = scale(lhs_mat[:, 1], KX_RANGE)
    ky_vals = scale(lhs_mat[:, 2], KY_RANGE)
    kz_vals = np.minimum(ky_vals, np.round(ky_vals * lhs_mat[:, 3], 2))

    for idx in range(n):
        geom = dict((key, float(values[idx]))
                    for key, values in geom_samples.items())
        geom.update({
            'X0': -geom['W'] / 2.0, 'X1': geom['W'] / 2.0,
            'Y0': -geom['H'] / 2.0, 'Y1': geom['H'] / 2.0
        })
        yield (int(nx_vals[idx]), float(kx_vals[idx]),
               float(ky_vals[idx]), float(kz_vals[idx]), geom)


def generate_voronoi_parameters(num_samples=200, seed=None, nx_range=None, geometry_overrides=None,
                                exclude_designs=None):
    """Lay mau LHS tren toan khoang tham so, khong loc theo khoi luong.

    Moi mau deu tinh M_gan, M_skin, M_border va ham muc tieu M_gan+M_skin.
    Khong phai bo toi uu: chi tim best trong cac mau da lay.
    """
    if int(num_samples) != num_samples or num_samples < 1:
        raise ValueError('num_samples phai la so nguyen duong')
    num_samples = int(num_samples)
    nx_integer_bounds()
    for name, bounds in [('nx', NX_RANGE), ('kx', KX_RANGE), ('ky', KY_RANGE)]:
        _check_range(name, bounds)
    for name in ('W', 'H', 'T_STIFF', 'T_SKIN', 'STIFF_H', 'T_EDGE',
                 'BORDER_H', 'CLAMP_HALF_W'):
        _check_range(name, GEOMETRY_RANGES[name], positive=True)
    _check_range('CLAMP_OFFSET', GEOMETRY_RANGES['CLAMP_OFFSET'])

    geometry_ranges = GEOMETRY_RANGES.copy()
    for key, bounds in (geometry_overrides or {}).items():
        low, high = _check_range(key, bounds, positive=True)
        domain_low, domain_high = GEOMETRY_RANGES[key]
        if key not in ('T_STIFF', 'T_SKIN', 'STIFF_H') or not domain_low <= low <= high <= domain_high:
            raise ValueError('Sampling range outside the original geometry domain: %s' % key)
        geometry_ranges[key] = bounds
    if nx_range is not None:
        first, last = nx_range
        low, high = nx_integer_bounds()
        if not (int(first) == first and int(last) == last and low <= first <= last <= high):
            raise ValueError('Sampling range outside the original nx domain')
    active_geom = [key for key, bounds in geometry_ranges.items()
                   if float(bounds[0]) < float(bounds[1])]
    hidden_varying = [key for key in HIDDEN_FIXED_GEOMETRY
                      if key in active_geom]
    if hidden_varying:
        raise ValueError('Khong the thay doi cac bien hinh hoc da an khoi CSV: %s. '
                         'Neu muon thay doi, can xuat lai cot va cap nhat Abaqus.'
                         % ', '.join(hidden_varying))
    rng = np.random.default_rng(seed)
    accepted = []
    seen = set(exclude_designs or ())
    trials = 0
    rejected_invalid = 0
    trial_limit = max(200, MAX_CANDIDATE_MULTIPLIER * num_samples)

    while len(accepted) < num_samples and trials < trial_limit:
        remaining = num_samples - len(accepted)
        # Lay dung so mau con thieu de giu tinh phan tang LHS tot nhat.
        batch_size = min(trial_limit - trials, remaining)
        for nx, kx, ky, kz, geom in _candidate_batch(batch_size, rng, active_geom, nx_range, geometry_ranges):
            trials += 1
            if (2.0 * geom['CLAMP_HALF_W'] > geom['W'] or
                    geom['CLAMP_OFFSET'] < 0.0 or
                    geom['CLAMP_OFFSET'] >= geom['BORDER_H']):
                rejected_invalid += 1
                continue
            design = (nx, kx, ky, kz, geom['T_STIFF'], geom['T_SKIN'], geom['STIFF_H'])
            if design in seen:
                continue
            try:
                mass_kg, _, _ = calculate_stiffener_mass(nx, kx, ky, kz, geom)
                skin_mass_kg, border_mass_kg = calculate_skin_border_mass(geom)
                rib_skin_mass_kg = mass_kg + skin_mass_kg
                total_mass_kg = rib_skin_mass_kg + border_mass_kg
            except Exception:
                rejected_invalid += 1
                continue
            if not (np.isfinite(mass_kg) and np.isfinite(skin_mass_kg)
                    and np.isfinite(border_mass_kg) and np.isfinite(total_mass_kg)
                    and np.isfinite(rib_skin_mass_kg)):
                rejected_invalid += 1
                continue

            row = {
                'Case_ID': len(accepted) + 1,
                'nx': nx, 'kx': kx, 'ky': ky, 'kz': kz
            }
            row.update(geom)
            row['StiffenerMass_kg'] = round(mass_kg, 8)
            row['SkinMass_kg'] = round(skin_mass_kg, 8)
            row['RibSkinMass_kg'] = round(rib_skin_mass_kg, 8)
            row['BorderMass_kg'] = round(border_mass_kg, 8)
            row['TotalMass_kg'] = round(total_mass_kg, 8)
            accepted.append(row)
            seen.add(design)
            if len(accepted) == num_samples:
                break

        print('[LHS MASS] Accepted %d/%d | tried %d | invalid %d (no mass limit)' %
              (len(accepted), num_samples, trials, rejected_invalid))

    if len(accepted) != num_samples:
        raise RuntimeError('Only %d/%d valid samples found after %d trials. '
                           'Adjust search ranges or geometry validity checks.' %
                           (len(accepted), num_samples, trials))

    # Chi xuat cac tham so giai phap va khoi luong can theo doi.
    # T_EDGE/BORDER_H/CLAMP_*/W/H/X0/Y0/X1/Y1 van su dung trong tinh toan,
    # nhung khong duoc ghi thanh cot trong LHS_cases.csv.
    result = pd.DataFrame(accepted, columns=list(LHS_OUTPUT_COLUMNS))
    result['nx'] = result['nx'].astype(np.int64)
    result.attrs['num_tried'] = trials
    result.attrs['num_invalid'] = rejected_invalid
    return result


EXTENSION_FEATURES = ('nx', 'kx', 'ky', 'kz', 'T_STIFF', 'T_SKIN', 'STIFF_H')
# Bands guided by earlier high loads. The transition band includes thinner,
# shorter or fewer ribs, so the enrichment does not screen by mass alone.
EXTENSION_BANDS = {
    'high': ((23, 30), {'T_STIFF': (2.2, 3.0), 'STIFF_H': (14.0, 16.0)}),
    'transition': ((18, 30), {'T_STIFF': (1.5, 3.0), 'STIFF_H': (12.6, 16.0)}),
    'full': (None, {}),
}
EXTENSION_GROUPS = (
    ('train', 'high', 450), ('train', 'transition', 250), ('train', 'full', 200),
    ('test', 'high', 40), ('test', 'transition', 20), ('test', 'full', 40),
)


def extend_to_2000(csv_path, seed):
    """Append reproducible, disjoint LHS bands while preserving the original file bytes."""
    path = Path(csv_path)
    original = path.read_bytes()
    existing = pd.read_csv(io.BytesIO(original))
    if tuple(existing.columns) != LHS_OUTPUT_COLUMNS:
        raise ValueError('LHS CSV header differs from the expected schema')
    if existing['Case_ID'].tolist() != list(range(1, 1001)):
        raise ValueError('Extension expects original Case_ID 1 through 1000 exactly once')
    seen = set(existing[list(EXTENSION_FEATURES)].itertuples(index=False, name=None))
    if len(seen) != 1000:
        raise ValueError('Original LHS designs are not unique')
    next_id = 1001
    groups = []
    seeds = np.random.SeedSequence([seed, 2000]).spawn(len(EXTENSION_GROUPS))
    for (role, band, count), group_seed in zip(EXTENSION_GROUPS, seeds):
        nx_range, geometry = EXTENSION_BANDS[band]
        new = generate_voronoi_parameters(count, seed=group_seed, nx_range=nx_range,
                                          geometry_overrides=geometry, exclude_designs=seen)
        new['Case_ID'] = np.arange(next_id, next_id + count)
        seen.update(new[list(EXTENSION_FEATURES)].itertuples(index=False, name=None))
        groups.append(new)
        print('[%s] Cases %d-%d: %s (%d designs)' %
              (role.upper(), next_id, next_id + count - 1, band, count))
        next_id += count
    if next_id != 2001 or len(seen) != 2000:
        raise RuntimeError('Extension must produce 2,000 unique designs')
    new_rows = pd.concat(groups, ignore_index=True)
    newline = '\r\n' if b'\r\n' in original else '\n'
    encoded = new_rows.to_csv(index=False, header=False, float_format='%.2f',
                              lineterminator=newline).encode('ascii')
    separator = b'' if original.endswith(b'\n') else newline.encode('ascii')
    pending = path.with_suffix(path.suffix + '.pending')
    with pending.open('xb') as stream:
        stream.write(original + separator + encoded)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        if path.read_bytes() != original:
            raise RuntimeError('LHS_cases.csv changed while generating the extension')
        os.replace(pending, path)
    finally:
        if pending.exists():
            pending.unlink()
    print('[SUCCESS] 2,000 designs saved to %s. Holdout: Case_ID 1901-2000.' % path)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Generate reproducible Voronoi LHS designs.')
    parser.add_argument('--num-cases', type=int, default=NUM_CASES)
    parser.add_argument('--seed', type=int, default=RANDOM_SEED)
    parser.add_argument('--output', default=DEFAULT_OUTPUT_CSV)
    parser.add_argument('--overwrite', action='store_true',
                        help='Explicitly allow replacing a completed 2,000-case table.')
    parser.add_argument('--extend-2000', action='store_true',
                        help='Append cases 1001-2000 while preserving cases 1-1000.')
    args = parser.parse_args()
    csv_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    if args.extend_2000:
        extend_to_2000(csv_path, args.seed)
        raise SystemExit(0)
    if os.path.isfile(csv_path) and not args.overwrite:
        existing_ids = pd.read_csv(csv_path, usecols=['Case_ID'])['Case_ID']
        if existing_ids.gt(1000).any():
            parser.error('This file contains the 2,000-case study. Use --overwrite or a different --output.')

    df_voronoi_samples = generate_voronoi_parameters(args.num_cases, seed=args.seed)
    # Chi lam tron khi GHI CSV: moi bien so thuc hien thi 2 chu so thap phan.
    # Tinh toan khoi luong van dung so do chinh xac cao truoc khi xuat.
    df_voronoi_samples.to_csv(csv_path, index=False, float_format='%.2f')

    active_geom = [name for name, bounds in GEOMETRY_RANGES.items()
                   if float(bounds[0]) < float(bounds[1])]
    print('[INFO] Bien hinh hoc dang thay doi: %s' % ', '.join(active_geom))
    print('\n[THANH CONG] Da luu %d mau vao:\n%s' % (args.num_cases, csv_path))
    # Xep theo ham muc tieu M_gan + M_skin (KHONG sap xep lai CSV / Case_ID).
    best = df_voronoi_samples.loc[df_voronoi_samples['RibSkinMass_kg'].idxmin()]
    print('[OBJECTIVE] Min rib+skin trong %d mau: Case %d | Rib=%.4f + Skin=%.4f = %.4f kg' %
          (len(df_voronoi_samples), int(best['Case_ID']), best['StiffenerMass_kg'],
           best['SkinMass_kg'], best['RibSkinMass_kg']))
    print('[MASS] Min/max total mass: %.4f / %.4f kg (khong gioi han 3.89 kg)' %
          (df_voronoi_samples['TotalMass_kg'].min(), df_voronoi_samples['TotalMass_kg'].max()))
    print('[FILTER] Da thu %d case, loai %d case loi hinh hoc; khong loc khoi luong.' %
          (df_voronoi_samples.attrs.get('num_tried', 0),
           df_voronoi_samples.attrs.get('num_invalid', 0)))
    print('[LUU Y] Case nhe nhat chi nhe nhat TRONG TAP MAU, chua phai toi uu buckling.')
