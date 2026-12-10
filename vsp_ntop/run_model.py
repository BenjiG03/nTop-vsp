"""Build an OpenVSP model from nTop implicit bodies, driven from nTop.

    python -m vsp_ntop.run_model SETTINGS_FILE
"""
from __future__ import annotations

import os

import numpy as np

from . import duct as D
from . import fit as F
from . import geometry_params as GP
from . import slices as S
from . import vspmodel as M
from .common import openvsp_dir, DriverError, Log, Settings, main_wrapper, run_vspscript, vsp_path, write_csv
from .geometry import polygon_distance

X, Y, Z = np.eye(3)


PER_BODY = ("file", "ox", "oy", "oz", "sx", "sy", "sz", "bx0", "bx1")

CARRY_COLS = ["Name", "Copy", "Body", "Sx", "Sy", "Sz", "Nx", "Ny", "Nz", "Qx", "Qy", "Qz", "Root", "Semispan",
              "Root_Chord", "Tip_Chord", "LE_Slope", "Planform", "Body_Width", "Body_Length"]


def carryover_fins(name, frame, z0, stations, symmetry, fuse_fits):
    """The geometry TR 1307's carry-over needs for each copy of a wing (``carryover.py``), from its exposed stations
    (before any extension into the body) and the fuselage it sits on: root and tip distances from the plane through
    the origin normal to the span axis, root and tip chords, the cotangent of the leading-edge sweep, the planform
    area, the body's width across the span direction at the root and its length aft of the root leading edge."""
    if not fuse_fits:
        raise DriverError(f"{name}: Force Accounting with carry-over needs the body it sits on as an OpenVSP Fuselage "
                          "in the model (in any Set, None included)")
    root, tip = stations[0], stations[-1]
    r, semispan = root.z - z0, tip.z - z0
    x_le = frame.origin[0] + root.le[1]
    x_tip = frame.origin[0] + tip.le[1]
    slope = (semispan - r) / max(x_tip - x_le, 1e-3 * (semispan - r))
    planform = np.trapezoid([st.chord for st in stations], [st.z for st in stations])
    bodies = []  # per fuselage: section stations (x), their contours in the world, its aft end
    for body, ff in fuse_fits.items():
        secs = [sec for sec in ff.sections if len(sec.loop)]
        bodies.append((body, np.array([ff.frame.origin[0] + sec.x for sec in secs]),
                       [ff.frame.point(sec.loop[:, 0], sec.loop[:, 1], sec.x) for sec in secs],
                       max(ff.frame.origin[0] + sec.x for sec in ff.sections)))
    rows = []
    for copy, m in enumerate(M.MIRRORS[symmetry], start=1):
        s, n = m * frame.ez, m * frame.ex
        q = m * frame.point(root.le[0], root.le[1], root.z)
        mid = m * frame.point(root.le[0], root.le[1] + 0.5 * root.chord, root.z)
        best = None
        for body, xs, pts, end in bodies:
            near = int(np.argmin(np.abs(xs - mid[0])))
            gap = np.linalg.norm(pts[near] - mid, axis=1).min()
            if best is None or gap < best[0]:
                over = [pts[i] for i in np.flatnonzero((x_le <= xs) & (xs <= x_le + root.chord))] or [pts[near]]
                over = np.vstack(over)
                band = over[np.abs((over - q) @ n) <= 0.2 * r] @ s  # across the body in the fin's plane
                best = (gap, body, (band if len(band) else over @ s).min(), end)
        _, body, low, end = best
        rows.append({"Name": name, "Copy": copy, "Body": body, **{f"S{a}": v for a, v in zip("xyz", s)},
                     **{f"N{a}": v for a, v in zip("xyz", n)}, **{f"Q{a}": v for a, v in zip("xyz", q)},
                     "Root": r, "Semispan": semispan, "Root_Chord": root.chord, "Tip_Chord": tip.chord,
                     "LE_Slope": slope, "Planform": planform, "Body_Width": r - low, "Body_Length": end - x_le})
    return rows


def parse_components(path):
    """``component = key: value; key: value; ...`` lines, in order."""
    out = []
    for line in open(path, encoding="utf-8"):
        key, _, value = line.partition("=")
        if key.strip() != "component" or not value.strip():
            continue
        c = {}
        for item in value.split(";"):
            k, sep, v = item.partition(":")
            if sep:
                c[k.strip()] = v.strip()
        if c.get("kind") == "duct":  # one body, per-section lists
            for need in ("name", "cuts"):
                if need not in c:
                    raise DriverError(f"duct line without '{need}': {line.strip()}")
            out.append(c)
            continue
        if "files" in c:
            files = [x.strip() for x in c.pop("files").split("|") if x.strip()]
            names = [x.strip() for x in c.pop("names", "").split("|") if x.strip()] or [c.get("kind", "Component").capitalize()]
            if len(names) == 1 and len(files) > 1:
                names = [f"{names[0]}_{i + 1}" for i in range(len(files))]
            if len(names) != len(files):
                raise DriverError(f"{len(names)} names for {len(files)} bodies: give one name per body, or one for all")
            lists = {k: [x.strip() for x in c.pop(k).split("|")] for k in PER_BODY[1:] if k in c}
            for k, v in lists.items():
                if len(v) != len(files):
                    raise DriverError(f"component {names[0]}: {len(v)} values of {k} for {len(files)} bodies")
            for i, (n, f) in enumerate(zip(names, files)):
                out.append(dict(c, name=n, file=f, **{k: v[i] for k, v in lists.items()}))
            continue
        for need in ("kind", "name", "file"):
            if need not in c:
                raise DriverError(f"component line without '{need}': {line.strip()}")
        out.append(c)
    return out


def num(c, key, default=None):
    if key not in c:
        if default is None:
            raise DriverError(f"component {c.get('name')}: '{key}' missing")
        return default
    try:
        return float(c[key])
    except ValueError:
        raise DriverError(f"component {c.get('name')}: {key} = '{c[key]}' is not a number")


SLICER_AXES = {(0, 1): (Y, 0), (0, -1): (Y, 1), (1, 1): (X, 1), (1, -1): (X, 0), (2, 1): (X, 0), (2, -1): (X, 1)}


def slicer_basis(d):
    """The in-plane axes (u, v), u x v = d, that nTop's Slice Body writes contours in, whatever frame it is given
    (measured, nTop 6.3.3): by the largest component of d (x first on ties) and its sign, one of u, v is the world y
    (x dominant) or x (y or z dominant) projected on the plane."""
    d = np.asarray(d, float)
    k = int(np.argmax(np.abs(d)))
    ref, slot = SLICER_AXES[(k, 1 if d[k] > 0 else -1)]
    p = ref - (ref @ d) * d
    p /= np.linalg.norm(p)
    return (p, np.cross(d, p)) if slot == 0 else (np.cross(p, d), p)


def contours(c, frame: F.Frame):
    """The component's layers, in the coordinates of ``frame`` (whose origin and slicing direction the block
    used)."""
    path = c["file"]
    if not os.path.isfile(path):
        raise DriverError(f"component {c['name']}: section file {path} not found")
    layers = S.read_cli(path)
    m = np.vstack(slicer_basis(frame.ez)) @ np.column_stack([frame.ex, frame.ey])
    if not (abs(m[0, 0] - 1) < 1e-9 and abs(m[1, 1] - 1) < 1e-9):  # (u, v) in the slicer's basis to the frame's
        for l in layers:
            l.loops = [loop @ m for loop in l.loops]
    return [l for l in layers if l.loops]


def _vec(c, key):
    v = [x.strip() for x in c[key].split(",")]
    if len(v) != 3:
        raise DriverError(f"component {c.get('name')}: {key} = '{c[key]}' is not x, y, z")
    return np.array(v, float)


def duct_cuts(c):
    """The chosen contour of each cut of a duct, in world coordinates, with its cutting plane. Each cut is a CLI
    file sliced in its own frame (origin p, x axis u, y axis v, normal u x v); the layer nearest the frame origin is
    the cut."""
    files = [x.strip() for x in c["cuts"].split("|") if x.strip()]
    per = {k: [float(x) for x in c[k].split("|")] for k in ("px", "py", "pz", "ux", "uy", "uz", "vx", "vy", "vz")}
    for k, v in per.items():
        if len(v) != len(files):
            raise DriverError(f"duct {c['name']}: {len(v)} values of {k} for {len(files)} cuts")
    wall = c.get("wall", "outer")
    cuts = []
    for i, path in enumerate(files):
        if not os.path.isfile(path):
            raise DriverError(f"duct {c['name']}: section file {path} not found")
        o, ex, ey = (np.array([per[k + c][i] for c in "xyz"]) for k in "puv")
        ex, ey = D.unit(ex), D.unit(ey)
        n = np.cross(ex, ey)
        bu, bv = slicer_basis(n)
        layers = [l for l in S.read_cli(path) if l.loops]
        if not layers:
            raise DriverError(f"duct {c['name']}: cut {i + 1} of {len(files)} is empty (the cutting plane misses the "
                              "body: do the inlet and outlet planes lie on its ends?)")
        layer = min(layers, key=lambda l: abs(l.z))
        try:
            loop = D.pick_loop(layer.loops, wall)
        except F.FitError as e:
            raise DriverError(f"duct {c['name']}, cut {i + 1}: {e}")
        cuts.append((o + loop @ np.vstack([bu, bv]) + layer.z * n, (o, n)))
    return cuts


def duct_deviation(points, f):
    """Distance from OpenVSP's surface at each section (grid rows at the section parameters) to that section's nTop
    contour, in 3D."""
    n_u = max((a for a, *_ in points), default=0)
    per = n_u // max(1, len(f.sections) - 1) if n_u else 1
    out = []
    for a, b, x, y, z in points:
        if a % per:
            continue
        loop = f.sections[a // per].loop3d
        out.append(polygon_distance((x, y, z), loop[::max(1, len(loop) // 720)]))  # at most ~720 points
    if not out:
        return float("nan"), float("nan"), 0
    return float(np.mean(out)), max(out), len(out)


def frame_of(c):
    o = np.array([num(c, "ox"), num(c, "oy"), num(c, "oz")])
    if c["kind"] == "fuselage":
        return F.fuselage_frame(o)
    return F.wing_frame(o, (num(c, "sx"), num(c, "sy"), num(c, "sz")))


def deviation(points, layers, frame: F.Frame, skip_ends):
    """Mean and largest distance from OpenVSP surface points to the nTop contours (interpolated between the two
    nearest slices), over points between the first and last slice."""
    loops = []
    for l in layers:
        loop = S.outer_loops(l)[0]
        loops.append((l.z, S.resample(loop, min(len(loop), 240), closed=True)))
    if len(loops) < 2:
        return float("nan"), float("nan"), 0
    zs = np.array([z for z, _ in loops])
    n_u = max(a for a, *_ in points) or 1
    pts = np.array([p for p in points if skip_ends * n_u - 1e-9 <= p[0] <= (1 - skip_ends) * n_u + 1e-9])
    if not len(pts):
        return float("nan"), float("nan"), 0
    uvh = (pts[:, 2:] - frame.origin) @ np.column_stack([frame.ex, frame.ey, frame.ez])
    uvh = uvh[(uvh[:, 2] > zs[0] + 1e-7) & (uvh[:, 2] < zs[-1] - 1e-7)]  # between the first and last slice
    out = []
    for u, v, h in uvh:
        j = min(max(int(np.searchsorted(zs, h)) - 1, 0), len(zs) - 2)
        t = (h - zs[j]) / (zs[j + 1] - zs[j]) if zs[j + 1] > zs[j] else 0.0
        out.append((1 - t) * polygon_distance((u, v), loops[j][1]) + t * polygon_distance((u, v), loops[j + 1][1]))
    if not out:
        return float("nan"), float("nan"), 0
    return float(np.mean(out)), max(out), len(out)


def main(settings_path):
    s = Settings(settings_path)
    work = os.path.abspath(s.text("work_dir"))
    case = s.text("case")
    vsp_dir = openvsp_dir(s)
    timeout = s.real("timeout_s", 7200)
    os.makedirs(work, exist_ok=True)
    log = Log(os.path.join(work, case + ".ntvsp.log"))
    comps = parse_components(settings_path)
    if not comps:
        raise DriverError("no components: connect OpenVSP Fuselage or OpenVSP Wing blocks to Components")
    seen = {}
    for c in comps:  # names must differ in OpenVSP
        n = M.clean_name(c["name"])
        seen[n] = seen.get(n, 0) + 1
        if seen[n] > 1:
            log(f"note: a second component named {n} is called {n}_{seen[n]}")
            c["name"] = f"{n}_{seen[n]}"

    lines, fuse_fits, fuse_tess, checks, rows, wings, carry = [], {}, {}, [], [], [], []
    duct_fits, duct_checks, params = {}, [], {}
    for k, c in enumerate(comps):
        name, kind = M.clean_name(c["name"]), c["kind"]
        set_name = c.get("set", "thick")
        if set_name not in ("thick", "thin", "none"):
            raise DriverError(f"{name}: set '{set_name}': expected thick, thin or none")
        if kind == "duct":
            try:
                ends = ((_vec(c, "inlet_p"), _vec(c, "inlet_n")), (_vec(c, "outlet_p"), _vec(c, "outlet_n")))
                cuts = duct_cuts(c)
                f = D.fit_duct(cuts, ends, int(num(c, "per_quarter", 24)))
            except F.FitError as e:
                raise DriverError(f"{name}: {e}")
            tess_w = int(num(c, "tess_w", 33))
            lines += D.duct_lines(k, name, f, set_name, tess_w, M._sets)
            duct_fits[name] = (f, tess_w, num(c, "panel_aspect", 1.5))
            duct_checks.append(name)
            length = np.linalg.norm(np.diff([sec.centre for sec in f.sections], axis=0), axis=1).sum()
            rows.append({"Name": name, "Type": "Duct", "Set": set_name.capitalize(), "Sections": len(f.sections),
                         "Slices": len(cuts), "Size": length})
            log(f"{name}: duct of {len(f.sections)} sections ({c.get('wall', 'outer')} wall), centre line "
                f"{length * 1000:.1f} mm, open at both ends")
            continue
        frame = frame_of(c)
        layers = contours(c, frame)
        try:
            if kind == "fuselage":
                if abs(frame.ez @ X - 1.0) > 1e-9:
                    raise DriverError(f"{name}: a fuselage is sliced along +x")
                bounds = None
                if "bx0" in c and "bx1" in c:  # the bounding box's x range
                    bounds = (num(c, "bx0") - frame.origin[0], num(c, "bx1") - frame.origin[0])
                f = F.fit_fuselage(layers, frame, int(num(c, "sections", 24)), num(c, "nose_cluster", 0.5),
                                   num(c, "tail_cluster", 0.5), bounds=bounds)
                lines += M.fuselage_lines(k, name, f, set_name, int(num(c, "tess_w", 33)))
                fuse_fits[name] = f
                fuse_tess[name] = (int(num(c, "tess_w", 33)), num(c, "panel_aspect", 1.5),
                                   num(c, "fwd_tess_cluster", 1.0), num(c, "aft_tess_cluster", 1.0))
                params[name] = GP.fuselage(layers)
                n_sec = len(f.sections)
                checks.append((name, layers, frame, 0.0, 6 * n_sec, 32))
                size = f.sections[-1].x - f.sections[0].x
            elif kind == "wing":
                symmetry = c.get("symmetry", "xz" if int(num(c, "symmetric", 0)) else "none")
                if symmetry not in M.SYMMETRY_FLAGS:
                    raise DriverError(f"{name}: symmetry '{symmetry}': expected none, xz, xy or xzxy")
                if symmetry != "none":
                    o_s = frame.origin @ frame.ez
                    layers = [l for l in layers if o_s + l.z >= -1e-6]
                f = F.fit_wing(layers, frame, int(num(c, "sections", 8)), int(num(c, "airfoil_points", 41)),
                               num(c, "section_tolerance", 0.01), num(c, "min_section_span", 0.04))
                z0 = -frame.origin @ frame.ez  # the plane through the origin normal to the span axis
                root_span = f.stations[0].z - z0  # from that plane to where the wing body starts
                exposed_stations = list(f.stations)
                extension = num(c, "extend", 0.0)
                if extension < 0.0:
                    raise DriverError(f"{name}: Extension {extension:g} m is negative")
                if extension > 0.0:
                    if extension >= root_span - 1e-9:
                        raise DriverError(
                            f"{name}: an Extension of {extension * 1000:.2f} mm reaches the plane through the origin "
                            f"normal to the span axis (the root is {root_span * 1000:.2f} mm from it): stop short of it "
                            "(wings that meet or cross there make VSPAERO fail)")
                    F.extend_wing(f, f.stations[0].z - extension)
                accounting = c.get("accounting", "whole")
                if accounting not in ("whole", "exposed", "carryover"):
                    raise DriverError(f"{name}: accounting '{accounting}': expected whole, exposed or carryover")
                if accounting == "carryover":
                    carry.append((name, frame, z0, exposed_stations, symmetry))
                params[name] = GP.wing(exposed_stations, frame)
                st0 = f.stations[0]
                wings.append({"Name": name, "Accounting": accounting, "Extended": num(c, "extend", 0.0),
                              "Symmetry": symmetry, "Root_Span": root_span,
                              **{f"S{a}": v for a, v in zip("xyz", frame.ez)},
                              **{f"N{a}": v for a, v in zip("xyz", frame.ex)},
                              **{f"Q{a}": v for a, v in zip("xyz", frame.point(st0.le[0], st0.le[1], st0.z))}})
                lines += M.wing_lines(k, name, f, set_name, symmetry, int(num(c, "tess_u", 20)),
                                      int(num(c, "tess_w", 33)), num(c, "le_cluster", 0.25), num(c, "te_cluster", 0.25),
                                      num(c, "root_cluster", 1.0), num(c, "tip_cluster", 1.0),
                                      bool(int(num(c, "sharp_te", 1))))
                n_sec = len(f.stations) - 1
                checks.append((name, layers, frame, 1.0 / (n_sec + 2), 8 * (n_sec + 2), 32))
                size = max(st.chord for st in f.stations)
            else:
                raise DriverError(f"{name}: unknown kind '{kind}'")
        except F.FitError as e:
            raise DriverError(f"{name}: {e}")
        for note in f.notes:
            log(f"{name}: {note}")
        rows.append({"Name": name, "Type": kind.capitalize(), "Set": set_name.capitalize(),
                     "Sections": n_sec, "Slices": len(layers), "Size": size})

    log(f"OpenVSP: build {len(comps)} components")
    stage1 = os.path.join(work, case + ".build.vsp3")
    run_vspscript(vsp_dir, M.build_script(lines, vsp_path(stage1)), work, case + ".build", log, timeout)
    stage2 = os.path.join(work, case + ".sections.vsp3")
    try:
        M.set_fuselage_sections(stage1, stage2, fuse_fits, fuse_tess)
        if duct_fits:
            M.set_duct_sections(stage2, stage2, duct_fits)
    except (ValueError, OSError) as e:
        raise DriverError(str(e))
    model = os.path.join(work, case + ".vsp3")
    stl = os.path.join(work, case + ".stl")
    for p in (model, stl):
        if os.path.exists(p):
            os.remove(p)
    text = run_vspscript(vsp_dir, M.finish_script(vsp_path(stage2), vsp_path(model), vsp_path(stl),
                                                  [(n, nu, nw) for n, _, _, _, nu, nw in checks]
                                                  + [(n, (len(duct_fits[n][0].sections) - 1) * 4, 48)
                                                     for n in duct_checks]),
                         work, case + ".finish", log, timeout)
    if not os.path.isfile(model):
        raise DriverError("OpenVSP wrote no model file")
    pts = {}
    for line in text.splitlines():
        v = line.split()
        if len(v) == 7 and v[0] == "NTVSP_PT":
            pts.setdefault(v[1], []).append((int(v[2]), int(v[3]), float(v[4]), float(v[5]), float(v[6])))
    by_name = {r["Name"]: r for r in rows}
    for name in duct_checks:
        mean, worst, n = duct_deviation(pts.get(name, []), duct_fits[name][0])
        by_name[name].update({"Mean_Deviation": mean, "Max_Deviation": worst, "Check_Points": n,
                              "Max_Deviation_Fraction": worst / by_name[name]["Size"]})
        log(f"{name}: OpenVSP section outlines vs nTop cuts: mean {mean * 1000:.3f} mm, largest {worst * 1000:.3f} mm "
            f"over {n} points")
    for row, (name, layers, frame, skip, _, _) in zip([r for r in rows if r["Type"] != "Duct"], checks):
        mean, worst, n = deviation(pts.get(name, []), layers, frame, skip)
        row.update({"Mean_Deviation": mean, "Max_Deviation": worst, "Max_Deviation_Fraction": worst / row["Size"],
                    "Check_Points": n})
        log(f"{name}: OpenVSP surface vs nTop contours: mean {mean * 1000:.2f} mm, largest {worst * 1000:.2f} mm "
            f"({100 * worst / row['Size']:.2f}% of {'length' if row['Type'] == 'Fuselage' else 'root chord'}) over {n} points")
    cols = ["Name", "Type", "Set", "Sections", "Slices", "Size", "Mean_Deviation", "Max_Deviation",
            "Max_Deviation_Fraction", "Check_Points"]
    write_csv(os.path.join(work, case + ".ntvsp.model.csv"), cols, [[r[c] for c in cols] for r in rows])
    wing_cols = ["Name", "Accounting", "Extended", "Symmetry", "Root_Span", "Sx", "Sy", "Sz", "Nx", "Ny", "Nz", "Qx",
                 "Qy", "Qz"]
    write_csv(os.path.join(work, case + ".ntvsp.wings.csv"), wing_cols, [[w[c] for c in wing_cols] for w in wings])
    fins = [row for item in carry for row in carryover_fins(*item, fuse_fits)]
    for r in fins:
        log(f"{r['Name']} copy {r['Copy']} (TR 1307 carry-over): root {r['Root'] * 1000:.1f} mm and tip "
            f"{r['Semispan'] * 1000:.1f} mm from the origin plane, chords {r['Root_Chord'] * 1000:.1f} / "
            f"{r['Tip_Chord'] * 1000:.1f} mm, body {r['Body_Width'] * 1000:.1f} mm across, running "
            f"{r['Body_Length'] * 1000:.1f} mm aft of the root leading edge ({r['Body']})")
    write_csv(os.path.join(work, case + ".ntvsp.carryover.csv"), CARRY_COLS, [[r[c] for c in CARRY_COLS] for r in fins])
    from .run_local_inclination import read_stl
    params["Model"] = GP.whole(read_stl(stl))
    n = GP.write(os.path.join(work, case), params)
    log(f"{n} geometry parameters of {', '.join(params) or 'no fuselage or wing'}: {case}.ntvsp.geometry.csv")
    for p in (stage1, stage2):
        os.remove(p)
    log("done")
    log.close()


if __name__ == "__main__":
    main_wrapper(main)
