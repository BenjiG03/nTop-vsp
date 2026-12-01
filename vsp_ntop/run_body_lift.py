"""Body (nose) lift of an OpenVSP model's fuselages from their section-area distribution, driven from nTop.

    python -m vsp_ntop.run_body_lift SETTINGS_FILE
"""
from __future__ import annotations

import os

import numba as nb
import numpy as np
import pandas as pd

from .common import DriverError, Log, Settings, main_wrapper, openvsp_dir, run_vspscript, vsp_path, write_csv, write_table
from .flight import Flight, table
from .geometry import shoelace

# NASA TR R-474 (Jorgensen, 1977), read from its figures (the tables of hypanel's body_lift module).
CDN_MACH = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0, 1.1, 1.2, 1.4, 1.6, 2.0, 2.4, 2.8, 3.2, 4.0,
            5.0, 8.0)
CDN_VALUE = (1.20, 1.20, 1.22, 1.27, 1.36, 1.50, 1.57, 1.50, 1.42, 1.55, 2.08, 1.96, 1.79, 1.67, 1.55, 1.47, 1.40, 1.34,
             1.32, 1.31, 1.29, 1.27, 1.27)
ETA_LENGTH = (1.0, 2.0, 4.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 36.0, 40.0)
ETA_VALUE = (0.53, 0.57, 0.62, 0.66, 0.68, 0.70, 0.73, 0.76, 0.78, 0.80, 0.82, 0.83, 0.84)
ETA_MACH = (0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 2.0)
ETA_MACH_VALUE = (0.69, 0.70, 0.72, 0.78, 0.82, 0.88, 0.99, 0.98, 0.77, 0.91, 0.94, 0.98, 0.98, 1.0)
HEADER = ("Mach", "AoA", "Beta", "CA", "CY", "CN", "Cl", "Cm", "Cn", "Sref", "Bref", "Cref", "Xref", "Yref", "Zref")


def crossflow_drag(mn):
    return np.interp(mn, CDN_MACH, CDN_VALUE)


def crossflow_factor(fineness, mn):
    """Allen and Perkins' eta: Figure 4 against fineness, its rise with crossflow Mach (Figure 6, for fineness 10 to
    12) rescaled to start from the Figure 4 value (hypanel's assumption)."""
    low = np.interp(fineness, ETA_LENGTH, ETA_VALUE)
    measured = np.interp(mn, ETA_MACH, ETA_MACH_VALUE)
    return low + (measured - ETA_MACH_VALUE[0]) * (1.0 - low) / (1.0 - ETA_MACH_VALUE[0])


def ring_script(model, names, n_u, n_w):
    """Rings of points on each chosen fuselage's OpenVSP surface at n_u + 1 values of u (OpenVSP's fuselage
    cross-sections are planes normal to x), printed as ``NTVSP_RING component a x y z ...``."""
    pick = ([f'    {{ array<string> @ids = FindGeomsWithName( "{nm}" ); if ( ids.size() == 0 ) '
             f'{{ Print( "ERR no component named {nm}" ); return; }} chosen.insertLast( ids[0] ); }}' for nm in names]
            if names else
            ['    array<string> @all = FindGeoms();',
             '    for ( int i = 0; i < int( all.size() ); i++ ) { if ( GetGeomTypeName( all[i] ) == "Fuselage" ) '
             'chosen.insertLast( all[i] ); }'])
    return "\n".join([
        "void main()", "{", f'    ReadVSPFile( "{vsp_path(model)}" );', "    Update();", "    array<string> chosen;"]
        + pick + [
        '    if ( chosen.size() == 0 ) { Print( "ERR the model has no fuselage" ); return; }',
        "    for ( int g = 0; g < int( chosen.size() ); g++ ) {",
        f"      for ( int a = 0; a <= {int(n_u)}; a++ ) {{",
        '        string line = "NTVSP_RING " + g + " " + a;',
        f"        for ( int b = 0; b < {int(n_w)}; b++ ) {{",
        f"          vec3d q = CompPnt01( chosen[g], 0, a / {float(n_u)!r}, b / {float(n_w)!r} );",
        '          line += " " + formatFloat( q.x(), "", 0, 8 ) + " " + formatFloat( q.y(), "", 0, 8 ) + " " + '
        'formatFloat( q.z(), "", 0, 8 ); }',
        "        Print( line ); } }",
        '    Print( "NTVSP_OK" );', "}"]) + "\n"


def apparent_mass(rings):
    """Apparent-mass tensors (r, 2, 2) of closed sections ``rings`` (r, n, 2) (``_panel_mass``), Richardson-extrapolated
    from each ring's own edges and each edge split in two: the constant-source panels converge to first order (a
    64-point circle: +2.2% on 64 panels, +1.1% on 128, -0.02% extrapolated)."""
    pts = np.asarray(rings, float)
    fine = np.stack([pts, pts + 0.5 * (np.roll(pts, -1, axis=1) - pts)], axis=2).reshape(len(pts), -1, 2)
    return _apparent_masses(pts, fine)


@nb.njit(parallel=True, cache=True)
def _apparent_masses(pts, fine):
    out = np.empty((pts.shape[0], 2, 2))
    for r in nb.prange(pts.shape[0]):
        out[r] = 2.0 * _panel_mass(fine[r]) - _panel_mass(pts[r])
    return out


@nb.njit(cache=True)
def _panel_mass(ring):
    """The 2D apparent-mass tensor of a closed section per unit fluid density, [[m_yy, m_yz], [m_zy, m_zz]] (m^2),
    from ``ring`` (y, z) around it: the exterior potential flow of the section moving with unit velocity along y and
    along z (constant-strength source panels, ``d phi / d n = n . e`` on the contour), m_jk = -(contour integral of
    phi_j n_k ds), n out of the body."""
    n0 = ring.shape[0]
    area = 0.0
    for k in range(n0):
        k1 = (k + 1) % n0
        area += ring[k, 0] * ring[k1, 1] - ring[k1, 0] * ring[k, 1]
    keep = []  # counter-clockwise, without zero-length edges
    for i in range(n0):
        k = i if area >= 0.0 else n0 - 1 - i
        k1 = (k + 1) % n0 if area >= 0.0 else (k - 1) % n0
        if np.hypot(ring[k1, 0] - ring[k, 0], ring[k1, 1] - ring[k, 1]) > 1e-15:
            keep.append(k)
    n = len(keep)
    if n < 3:
        return np.zeros((2, 2))
    a = np.empty((n, 2))
    for i in range(n):
        a[i] = ring[keep[i]]
    L, t, nr, c = np.empty(n), np.empty((n, 2)), np.empty((n, 2)), np.empty((n, 2))
    for k in range(n):
        dx, dy = a[(k + 1) % n, 0] - a[k, 0], a[(k + 1) % n, 1] - a[k, 1]
        L[k] = np.hypot(dx, dy)
        t[k, 0], t[k, 1] = dx / L[k], dy / L[k]
        nr[k, 0], nr[k, 1] = t[k, 1], -t[k, 0]  # out of a counter-clockwise loop
        c[k, 0], c[k, 1] = a[k, 0] + 0.5 * dx, a[k, 1] + 0.5 * dy
    A, P = np.empty((n, n)), np.empty((n, n))
    for i in range(n):
        for k in range(n):
            if i == k:
                A[i, k] = 0.5
                P[i, k] = (L[k] * np.log(0.25 * L[k] * L[k]) - 2.0 * L[k]) / (4.0 * np.pi)
                continue
            rx, ry = c[i, 0] - a[k, 0], c[i, 1] - a[k, 1]
            x, z = rx * t[k, 0] + ry * t[k, 1], rx * nr[k, 0] + ry * nr[k, 1]
            r0, r1 = x * x + z * z, (x - L[k]) ** 2 + z * z
            ux = (np.log(r0) - np.log(r1)) / (4.0 * np.pi)  # normal velocity at i of panel k's unit source
            w = (np.arctan((L[k] - x) / z) + np.arctan(x / z)) / (2.0 * np.pi) if abs(z) > 1e-15 else 0.0
            A[i, k] = ux * (nr[i, 0] * t[k, 0] + nr[i, 1] * t[k, 1]) + w * (nr[i, 0] * nr[k, 0] + nr[i, 1] * nr[k, 1])
            P[i, k] = (_potential(L[k] - x, z) - _potential(-x, z)) / (4.0 * np.pi)
    phi = P @ np.linalg.solve(A, nr)  # columns: motion along y, along z
    m = np.zeros((2, 2))
    for i in range(n):
        for j in range(2):
            for k in range(2):
                m[j, k] -= phi[i, j] * L[i] * nr[i, k]
    off = 0.5 * (m[0, 1] + m[1, 0])
    m[0, 1], m[1, 0] = off, off
    return m


@nb.njit(cache=True)
def _potential(u, z):
    r2 = u * u + z * z
    return (u * np.log(r2) if r2 > 0.0 else 0.0) - 2.0 * u + (2.0 * z * np.arctan(u / z) if z != 0.0 else 0.0)


def rings(text, shape=False):
    """Per component: [(x, area, (y, z) centroid, apparent mass)] along the body, caps (rings at the same x) dropped;
    the apparent-mass tensor (``apparent_mass``) only with ``shape``, else the area times the identity."""
    raw = {}
    for line in text.splitlines():
        p = line.split()
        if len(p) < 9 or p[0] != "NTVSP_RING":
            continue
        v = np.array(p[3:3 + 3 * ((len(p) - 3) // 3)], float).reshape(-1, 3)
        raw.setdefault(p[1], []).append((v[:, 0].mean(), v[:, 1:]))
    comps, sections = [], []
    for rl in raw.values():
        # OpenVSP's end caps are several rings in one plane, sweeping across the cap
        groups = []
        for x, yz in rl:
            if groups and abs(x - groups[-1][0][0]) <= 1e-9:
                groups[-1].append((x, yz))
            else:
                groups.append([(x, yz)])
        out = []
        for gi, grp in enumerate(groups):
            if len(grp) > 1:
                if gi == 0:
                    out.append([grp[0][0], 0.0, np.vstack([yz for _, yz in grp]).mean(axis=0), np.zeros((2, 2))])
                continue
            x, yz = grp[0]
            a, c = shoelace(yz)
            area = abs(a)
            if area <= 1e-30:
                c = yz.mean(axis=0)
            out.append([x, area, c, area * np.eye(2)])
            if shape and area > 1e-30:
                sections.append((out[-1], yz))
        comps.append(out)
    if sections:
        for (sec, _), m in zip(sections, apparent_mass(np.stack([yz for _, yz in sections]))):
            sec[3] = m
    return [[tuple(sec) for sec in out] for out in comps]


def combine(parts, n):
    """Several fuselages on one x grid: areas and apparent-mass tensors add (no interference between fuselages),
    centroids are area-weighted."""
    x0, x1 = min(p[0][0] for p in parts), max(p[-1][0] for p in parts)
    xs = x0 + (x1 - x0) * np.arange(n + 1) / n
    areas, first = np.zeros(n + 1), np.zeros((n + 1, 2))
    masses = np.zeros((n + 1, 2, 2))
    for p in parts:
        px = np.array([q[0] for q in p])
        on = (px[0] <= xs) & (xs <= px[-1])
        a = np.interp(xs, px, [q[1] for q in p])
        areas += np.where(on, a, 0.0)
        for k in range(2):
            first[:, k] += np.where(on, a * np.interp(xs, px, [q[2][k] for q in p]), 0.0)
        for r, c in ((0, 0), (0, 1), (1, 1)):
            masses[:, r, c] += np.where(on, np.interp(xs, px, [q[3][r][c] for q in p]), 0.0)
    masses[:, 1, 0] = masses[:, 0, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        centres = np.where(areas[:, None] > 0, first / areas[:, None], 0.0)
    return xs, areas, centres, masses


def body_loads(xs, areas, centres, conds, ref, potential, crossflow, masses=None):
    """(DataFrame of HEADER, one row per condition (``conds``: Mach, AoA, Beta), fineness)."""
    sref, bref, cref, xyz_ref = ref
    xs, areas, centres = np.asarray(xs), np.asarray(areas), np.asarray(centres)
    radius = np.sqrt(np.maximum(areas, 0.0) / np.pi)
    fineness = (xs[-1] - xs[0]) / max(2.0 * radius.max(), 1e-12)
    dx = np.diff(xs)
    ok = dx > 0.0
    arm = np.column_stack([0.5 * (xs[1:] + xs[:-1]), 0.5 * (centres[1:] + centres[:-1])]) - xyz_ref
    mach = conds["Mach"].to_numpy(float)
    a, b = np.radians(conds["AoA"].to_numpy(float)), np.radians(conds["Beta"].to_numpy(float))
    vy, vz = -np.sin(b), np.sin(a) * np.cos(b)
    s = np.hypot(vy, vz)
    at = np.arctan2(s, np.cos(a) * np.cos(b))
    # the crossflow direction in (y, z)
    e = np.where(s[:, None] > 1e-12, np.column_stack([vy, vz]) / np.where(s > 1e-12, s, 1.0)[:, None], 0.0)
    mn = mach * np.sin(at)
    fyz = np.zeros((len(mach), len(dx), 2))  # each condition's section forces (y, z)
    if potential:
        k_p = np.sin(2.0 * at) * np.cos(0.5 * at) / sref
        if masses is None:
            fyz += (k_p[:, None, None] * np.diff(areas)[None, :, None]) * e[:, None, :]
        else:
            fyz += np.einsum("sjk,ck->csj", np.diff(masses, axis=0), e) * k_p[:, None, None]
    if crossflow:
        k_v = crossflow_factor(fineness, mn) * crossflow_drag(mn) * np.sin(at) ** 2 / sref
        fyz += (k_v[:, None, None] * ((radius[:-1] + radius[1:]) * dx)[None, :, None]) * e[:, None, :]
    fyz[:, ~ok] = 0.0
    force = np.concatenate([np.zeros(fyz.shape[:2] + (1,)), fyz], axis=2)
    mom = np.cross(arm[None], force).sum(axis=1)
    f_t = fyz.sum(axis=1)
    if masses is None:
        f_t = (f_t * e).sum(axis=1)[:, None] * e
    out = pd.DataFrame({"Mach": mach, "AoA": conds["AoA"].to_numpy(float), "Beta": conds["Beta"].to_numpy(float),
                        "CA": 0.0, "CY": f_t[:, 0], "CN": f_t[:, 1], "Cl": mom[:, 0] / bref, "Cm": mom[:, 1] / cref,
                        "Cn": mom[:, 2] / bref, "Sref": sref, "Bref": bref, "Cref": cref, "Xref": xyz_ref[0],
                        "Yref": xyz_ref[1], "Zref": xyz_ref[2]})
    return out, fineness


def main(settings_path):
    s = Settings(settings_path)
    work = os.path.abspath(s.text("work_dir"))
    case = s.text("case")
    vsp_dir = openvsp_dir(s)
    os.makedirs(work, exist_ok=True)
    log = Log(os.path.join(work, case + ".ntvsp.log"))
    model = s.text("model")
    if not model.lower().endswith(".vsp3"):
        model += ".vsp3"
    if not os.path.isfile(model):
        raise DriverError(f"OpenVSP model {model} not found")
    names = [n.strip() for n in s.text("components", "").split("|") if n.strip()]
    mode = s.text("potential", "slender")
    if mode not in ("slender", "shape", "off"):
        raise DriverError(f"potential '{mode}': expected slender, shape or off")
    potential, shape = mode != "off", mode == "shape"
    crossflow = s.text("crossflow", "jorgensen") == "jorgensen"
    if not (potential or crossflow):
        raise DriverError("both the potential lift and the viscous crossflow are off")
    flight = Flight(s.text("flight"))
    rows = table(s.text("flight").strip() + ".ntvsp.inviscid.csv")
    lo, hi = s.real("mach_min", 0.0), s.real("mach_max", 1e9)
    conds = rows[(rows["Mach"] >= lo) & (rows["Mach"] < hi)]
    n = s.integer("slices", 200)
    text = run_vspscript(vsp_dir, ring_script(model, names, n, 64), work, case + ".rings", log, s.real("timeout_s", 3600))
    parts = rings(text, shape)
    if not parts or max(max(q[1] for q in p) for p in parts) <= 0.0:
        raise DriverError("the chosen fuselages have no section area")
    xs, areas, centres, masses = combine(parts, n)
    ends = (xs[0], xs[-1])
    out, fineness = body_loads(xs, areas, centres, conds, flight.ref, potential, crossflow, masses if shape else None)
    write_csv(os.path.join(work, case + ".ntvsp.body_sections.csv"), ["x", "Area", "Yc", "Zc", "M_yy", "M_yz", "M_zz"],
              [[x, a, c[0], c[1], m[0][0], m[0][1], m[1][1]] for x, a, c, m in zip(xs, areas, centres, masses)])
    if shape:
        big = int(np.argmax(areas))
        log(f"section apparent mass at the largest section (x = {xs[big]:.4f} m): M_yy {masses[big][0][0]:.6g}, M_zz "
            f"{masses[big][1][1]:.6g}, M_yz {masses[big][0][1]:.3g} m^2 against its area {areas[big]:.6g} m^2")
    write_table(os.path.join(work, case + ".ntvsp.coefficients.csv"), out)
    log(f"body lift of {', '.join(names) or 'every fuselage'}: {len(xs)} sections from x = {ends[0]:.4f} to "
        f"{ends[1]:.4f} m, largest area {max(areas):.6g} m^2, fineness {fineness:.2f}; "
        f"{('slender-body potential lift' + (' (section apparent mass)' if shape else '')) if potential else ''}{' + ' if potential and crossflow else ''}"
        f"{'viscous crossflow (Jorgensen)' if crossflow else ''}; {len(conds)} conditions")
    log("done")
    log.close()


if __name__ == "__main__":
    main_wrapper(main)
