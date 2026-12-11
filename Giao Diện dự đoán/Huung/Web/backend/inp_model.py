"""Reader for the Abaqus input file shown in the "3D Model" view.

Parses CS_Orthogrid_Buckle.inp (read-only): part nodes and elements, section
assignments (via element sets), assembly reference points, clamp node sets,
boundary conditions, loads, material and step.  Solid (C3D8R) parts are
reduced to their exterior faces for display; shell (S4R) elements are sent as
their mid-surface quads, exactly as Abaqus/CAE draws them by default.
"""

from __future__ import annotations

import functools
import re
from collections import Counter
from pathlib import Path

INP_PATH = Path(__file__).resolve().parents[2] / "CS_Orthogrid_Buckle.inp"

# Abaqus C3D8 face definitions (1-based local node numbers S1..S6).
_HEX_FACES = ((0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0))


def _params(line: str) -> dict[str, str]:
    out = {}
    for item in line.split(",")[1:]:
        if "=" in item:
            k, v = item.split("=", 1)
            out[k.strip().lower()] = v.strip()
        elif item.strip():
            out[item.strip().lower()] = ""
    return out


def _ids(lines: list[str], generate: bool) -> list[int]:
    values = [int(float(v)) for ln in lines for v in ln.split(",") if v.strip()]
    if generate:
        out = []
        for a, b, step in zip(values[0::3], values[1::3], values[2::3]):
            out.extend(range(a, b + 1, step))
        return out
    return values


def _blocks(path: Path):
    """Yield (keyword_line, data_lines) for every keyword in the file."""
    keyword, data = None, []
    with path.open(encoding="utf-8", errors="replace") as stream:
        for raw in stream:
            line = raw.rstrip("\n")
            if line.startswith("** Section:"):
                # Section names only exist as CAE comments; surface them as a pseudo-keyword.
                if keyword is not None:
                    yield keyword, data
                keyword, data = "*__section_name", [line.split(":", 1)[1].strip()]
                continue
            if line.startswith("**"):
                continue
            if line.startswith("*"):
                if keyword is not None:
                    yield keyword, data
                keyword, data = line, []
            elif keyword is not None and line.strip():
                data.append(line)
    if keyword is not None:
        yield keyword, data


@functools.lru_cache(maxsize=1)
def load_model(path: Path = INP_PATH) -> dict:
    parts: dict[str, dict] = {}
    part = None
    in_assembly = False
    rp_nodes: dict[int, list[float]] = {}
    nsets: dict[str, dict] = {}
    boundaries: list[str] = []
    loads: list[str] = []
    material: dict = {}
    step: dict = {}
    constraints: Counter = Counter()
    section_name = None

    for keyword, data in _blocks(path):
        name = keyword.split(",")[0].strip().lower()
        p = _params(keyword)
        if name == "*part":
            part = {"name": p["name"], "nodes": {}, "elements": {}, "type": None, "elsets": {}, "sections": []}
            parts[p["name"]] = part
        elif name == "*end part":
            part = None
        elif name == "*assembly":
            in_assembly = True
        elif name == "*end assembly":
            in_assembly = False
        elif name == "*node" and part is not None:
            for ln in data:
                v = ln.split(",")
                part["nodes"][int(v[0])] = [float(x) for x in v[1:4]]
        elif name == "*node" and in_assembly:
            for ln in data:
                v = ln.split(",")
                rp_nodes[int(v[0])] = [float(x) for x in v[1:4]]
        elif name == "*element" and part is not None:
            part["type"] = p["type"]
            for ln in data:
                v = [int(x) for x in ln.split(",") if x.strip()]
                part["elements"][v[0]] = v[1:]
        elif name == "*elset" and part is not None:
            part["elsets"][p["elset"]] = set(_ids(data, "generate" in p))
        elif name == "*__section_name":
            section_name = data[0]
        elif name in ("*shell section", "*solid section") and part is not None:
            thickness = float(data[0].split(",")[0]) if name == "*shell section" and data and data[0].split(",")[0].strip() else None
            part["sections"].append({
                "elset": p["elset"], "material": p.get("material"), "offset": p.get("offset"),
                "kind": "shell" if name == "*shell section" else "solid", "thickness": thickness,
                "name": section_name,
            })
            section_name = None
        elif name == "*nset" and in_assembly:
            entry = nsets.setdefault(p["nset"], {"instance": p.get("instance"), "ids": []})
            entry["ids"] += _ids(data, "generate" in p)
            if p.get("instance"):
                entry["instance"] = p["instance"]
        elif name in ("*tie", "*rigid body"):
            constraints[name[1:].title()] += 1
        elif name == "*material":
            material["name"] = p["name"]
        elif name == "*elastic":
            e, nu = (float(x) for x in data[0].split(",")[:2])
            material.update(E=e, nu=nu)
        elif name == "*density":
            material["density"] = float(data[0].split(",")[0])
        elif name == "*step":
            step["name"] = p.get("name")
        elif name == "*buckle":
            step["procedure"] = "Buckle"
            step["eigensolver"] = p.get("eigensolver")
        elif name == "*boundary":
            boundaries += [ln.strip() for ln in data]
        elif name == "*cload":
            loads += [ln.strip() for ln in data]

    out_parts = []
    for pname, part in parts.items():
        ids = sorted(part["nodes"])
        index = {nid: i for i, nid in enumerate(ids)}
        nodes = [round(c, 4) for nid in ids for c in part["nodes"][nid]]
        groups = []
        assigned: set[int] = set()
        for sec in part["sections"]:
            members = part["elsets"].get(sec["elset"], set()) - assigned
            assigned |= members
            quads: list[int] = []
            if part["type"].startswith("C3D8"):
                # Exterior faces only: a face shared by two hexes is interior.
                faces = [tuple(part["elements"][e][i] for i in f) for e in sorted(members) for f in _HEX_FACES]
                count = Counter(tuple(sorted(f)) for f in faces)
                for f in faces:
                    if count[tuple(sorted(f))] == 1:
                        quads += [index[n] for n in f]
            else:
                for e in sorted(members):
                    quads += [index[n] for n in part["elements"][e][:4]]
            groups.append({
                "section": sec["name"], "kind": sec["kind"], "thickness": sec["thickness"], "offset": sec["offset"],
                "material": sec["material"], "elements": len(members), "quads": quads,
            })
        out_parts.append({
            "name": pname, "element_type": part["type"], "element_count": len(part["elements"]),
            "node_count": len(ids), "nodes": nodes, "groups": groups,
        })

    instance_part = {f"{p}_Inst": p for p in parts}
    instance_part["Stiff_Inst"] = "Stiffeners"
    points = []
    for set_name in ("BOTTOM_CLAMP_SET", "TOP_CLAMP_SET"):
        entry = nsets.get(set_name)
        if entry and entry["instance"]:
            src = parts[instance_part.get(entry["instance"], entry["instance"].removesuffix("_Inst"))]["nodes"]
            points.append({"name": set_name, "xyz": [round(c, 4) for nid in entry["ids"] for c in src[nid]]})
    rps = []
    for set_name in ("BOT_RP_MASTER", "TOP_RP_MASTER"):
        entry = nsets.get(set_name)
        if entry and not entry["instance"]:
            rps.append({"name": set_name, "xyz": rp_nodes[entry["ids"][0]]})

    return {
        "file": path.name,
        "parts": out_parts,
        "reference_points": rps,
        "clamp_sets": points,
        "boundaries": boundaries,
        "loads": loads,
        "material": material,
        "step": step,
        "constraints": dict(constraints),
    }
