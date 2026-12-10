"""Geometry DoE: finned bodies varying fin size and sweep, nose fineness, diameter, length and section shape.

    sh build/py.sh validation/geometry_doe/vehicles.py      # write results/vehicles.json and print the design
    GEOMETRY_DOE_SET=2 sh build/py.sh ...                   # set 2: results/vehicles_2.{json,png}

Each vehicle: a tangent-ogive nose of length f d scaling the body section (zero at the tip, full size from the nose
shoulder), a constant section to the base at L, and four fins (hexagonal 4 mm section, trailing edge flush with the
base) at +y, +z, -y, -z with their roots on the body surface. Sections are circle, trapezoid (the noncircular study's
shape) or rounded rectangle (1.5:1, wide), each scaled to the area of a circle of diameter d, so Sref = pi d^2 / 4 is
the maximum cross-section. Fin size s scales the baseline fin (160 mm root, 70 mm span); leading-edge sweep sets the
tip chord, root - span tan(sweep).

Design: 12 vehicles, a Latin hypercube (centred discrepancy optimised, seed 7) over the five continuous factors plus
one binned into the three sections (4 each). Each vehicle gets 8 SU2 conditions from Mach 2-6 x alpha 0-12, spread
so every grid point is used about equally often across the vehicles.

Set 2 adds a rounded square section, fin layouts (+4, x4, 3 with one fin up, 6) and all-moving fin deflections hinged
at mid root chord: fin k at phi_k (from +y towards +z) turns by delta_k = delta_pitch sign(cos phi_k) + delta_roll
about its span axis; positive delta pushes the fin along its local +z, (-sin phi, cos phi), so delta_pitch > 0 adds
normal force and delta_roll > 0 rolls positive about +x; both shrink together where a deflected root
would leave the body. 6 conditions per vehicle, Mach 2-6 x alpha -4 to 12.
"""
from __future__ import annotations

import functools
import json
import os
import sys
from dataclasses import asdict, dataclass, replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "rasaero"))
import rocket as rk  # noqa: E402

SET = int(os.environ.get("GEOMETRY_DOE_SET", "1"))
SUFFIX = "" if SET == 1 else f"_{SET}"
OUT = os.path.join(HERE, "results", f"vehicles{SUFFIX}.json")
SECTIONS = ("circle", "trapezoid", "rectangle", "square")
LAYOUTS = {"+4": (4, 0.0), "x4": (4, 45.0), "3": (3, 90.0), "6": (6, 0.0)}  # fin count, first fin's angle
FACTORS = {"fin_scale": (0.7, 1.4), "sweep_deg": (35.0, 62.0), "nose_fineness": (3.0, 7.0), "diameter": (40.0, 75.0),
           "length": (900.0, 1500.0)}
MACHS = (2.0, 3.0, 4.0, 5.0, 6.0)
ALPHAS = (0.0, 2.0, 4.0, 8.0, 12.0)
ALPHAS2 = (-4.0, 0.0, 4.0, 8.0, 12.0)
COUNT, PER_VEHICLE, SEED = 12, 8, 7
# Unit sections (n_y, n_z, c, corner) for d = 54 mm before scaling to equal area: inside where n . (y, z) <= c.
TRAP = (70.0, 30.0, 48.0, 6.0)  # bottom, top, height, corner radius
RECT = (66.0, 44.0, 6.0)  # width, height, corner radius
SQUARE = (50.0, 12.0)  # side, corner radius


@dataclass(frozen=True)
class Vehicle:
    name: str
    section: str
    fin_scale: float
    sweep_deg: float
    nose_fineness: float
    diameter: float
    length: float
    conditions: tuple = ()
    fin_count: int = 4
    fin_roll_deg: float = 0.0
    delta_pitch: float = 0.0
    delta_roll: float = 0.0

    @property
    def nose_length(self):
        return self.nose_fineness * self.diameter

    @property
    def radius(self):
        return 0.5 * self.diameter

    @property
    def sref_mm2(self):
        return np.pi * self.radius**2

    @property
    def fin_root(self):
        return 160.0 * self.fin_scale

    @property
    def fin_span(self):
        return 70.0 * self.fin_scale

    @property
    def fin_sweep(self):
        return self.fin_span * np.tan(np.radians(self.sweep_deg))

    @property
    def cfd_tail(self):
        """The CFD body runs on past the base to a closed tail (no base wake), as hypanel's SU2 rocket."""
        k = self.diameter / 54.0
        return self.length + 40.0 * k, self.length + 240.0 * k

    @property
    def hinge_x(self):
        return self.length - 0.5 * self.fin_root

    def fin_angles(self):
        """(phi_k, delta_k) per fin, degrees."""
        phi = self.fin_roll_deg + 360.0 * np.arange(self.fin_count) / self.fin_count
        c = np.cos(np.radians(phi))
        pitch = np.where(np.abs(c) > 0.2, np.sign(c), 0.0) * self.delta_pitch
        return [(float(p), float(d)) for p, d in zip(phi, pitch + self.delta_roll)]

    def fin_points(self, phi, delta, inner_fraction, n=60):
        """Inner-edge corners of the deflected fin at ``phi`` (mm): where its root plate starts inside the body."""
        direction = (np.cos(np.radians(phi)), np.sin(np.radians(phi)))
        root = self.root(direction)
        inner = inner_fraction * root
        x = np.linspace(self.length - self.fin_root - self.fin_sweep / self.fin_span * (root - inner), self.length, n)
        t = np.radians(delta)
        pts = []
        for zl in (-4.0, 4.0):  # fin thickness, doubled as margin
            dx = x - self.hinge_x
            xr, zr = self.hinge_x + dx * np.cos(t) + zl * np.sin(t), -dx * np.sin(t) + zl * np.cos(t)
            pts.append(np.column_stack([xr, inner * direction[0] - zr * direction[1],
                                        inner * direction[1] + zr * direction[0]]))
        return np.concatenate(pts)

    def inner_fraction(self, phi, delta):
        """The largest root-plate start (fraction of the root distance) keeping the deflected root inside the body."""
        for f in (0.75, 0.6, 0.45, 0.3, 0.15, 0.05):
            if self.body_field(self.fin_points(phi, delta, f), cfd=True).max() < -1.0:
                return f
        raise ValueError(f"{self.name}: fin at {phi:g} deg, delta {delta:g}, leaves the body")

    def fins_fit(self):
        try:
            [self.inner_fraction(phi, delta) for phi, delta in self.fin_angles()]
            return True
        except ValueError:
            return False

    def edges(self):
        """Full-size section edges (n_y, n_z, c) and corner radius; circle: [] and its radius."""
        if self.section == "circle":
            return [], self.radius
        unit = _unit_edges(self.section)
        k = self.section_scale()
        return [(ny, nz, k * c) for ny, nz, c in unit[0]], k * unit[1]

    def section_scale(self):
        return float(np.sqrt(self.sref_mm2 / _area(self.section)))

    def root(self, direction):
        """Distance from the axis to the full-size section along unit vectors ``direction`` (y, z) or (2, n)."""
        cy, cz = (np.atleast_1d(np.asarray(c, float)) for c in direction)
        lo, hi = np.zeros_like(cy), np.full_like(cy, 2.0 * self.diameter)
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            inside = self.section_field(mid * cy, mid * cz) < 0.0
            lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
        r = 0.5 * (lo + hi)
        return float(r[0]) if np.ndim(direction[0]) == 0 else r

    def section_field(self, y, z, s=1.0):
        """s F(y / s, z / s): the section scaled by ``s`` (arrays, mm; negative inside)."""
        edges, corner = self.edges()
        if not edges:
            return np.hypot(y, z) - s * corner
        d = np.stack([ny * y + nz * z - s * (c - corner) for ny, nz, c in edges])
        return np.sqrt((np.maximum(d, 0.0) ** 2).sum(axis=0)) + np.minimum(d.max(axis=0), 0.0) - s * corner

    def scale(self, x, cfd=False):
        """The ogive radius over the full radius at x (arrays, mm); with ``cfd``, falling to 0 over the closed tail."""
        r, ln = self.radius, self.nose_length
        rho = (r**2 + ln**2) / (2.0 * r)
        xc = np.clip(x, 0.0, ln)
        s = (np.sqrt(rho**2 - (ln - xc) ** 2) + r - rho) / r
        if cfd:
            t0, t1 = self.cfd_tail
            s = np.minimum(s, (t1 - x) / (t1 - t0))
        return s

    def body_field(self, p, cfd=False):
        """The body's field at points ``p`` (n x 3, mm), as the nTop expression."""
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        s = np.maximum(self.scale(x, cfd), 1e-4)
        end = self.cfd_tail[1] if cfd else self.length
        return np.maximum(np.maximum(self.section_field(y, z, s), -x), x - end)

    def rocket(self, root):
        """rasaero.rocket's Rocket for one fin whose root is ``root`` mm from the axis."""
        return replace(rk.R, diameter=2.0 * root, nose_length=self.nose_length, total_length=self.length,
                       fin_root=self.fin_root, fin_tip=self.fin_root - self.fin_sweep, fin_span=self.fin_span,
                       fin_sweep=self.fin_sweep)


def _unit_edges(section):
    if section == "square":
        side, corner = SQUARE
        return [(0.0, 1.0, 0.5 * side), (0.0, -1.0, 0.5 * side), (1.0, 0.0, 0.5 * side), (-1.0, 0.0, 0.5 * side)], corner
    if section == "trapezoid":
        bottom, top, height, corner = TRAP
        run, rise = 0.5 * (bottom - top), height
        k = np.hypot(run, rise)
        ny, nz = rise / k, run / k
        c = ny * 0.5 * bottom - nz * 0.5 * height
        return [(0.0, 1.0, 0.5 * height), (0.0, -1.0, 0.5 * height), (ny, nz, c), (-ny, nz, c)], corner
    width, height, corner = RECT
    return [(0.0, 1.0, 0.5 * height), (0.0, -1.0, 0.5 * height), (1.0, 0.0, 0.5 * width),
            (-1.0, 0.0, 0.5 * width)], corner


@functools.lru_cache
def _area(section, n=1200):
    """Area of a unit section, mm^2 (grid count)."""
    edges, corner = _unit_edges(section)
    h = 100.0 / n
    y, z = np.meshgrid(np.linspace(-50 + h / 2, 50 - h / 2, n), np.linspace(-50 + h / 2, 50 - h / 2, n))
    d = np.stack([ny * y + nz * z - (c - corner) for ny, nz, c in edges])
    f = np.sqrt((np.maximum(d, 0.0) ** 2).sum(axis=0)) + np.minimum(d.max(axis=0), 0.0) - corner
    return float((f < 0).sum() * h * h)


def expression(v, cfd=False):
    """nTop expression of the body field, in millimetres (nTop's x, y, z carry metres)."""
    def n(x):  # plain float text: a numpy scalar's repr is np.float64(...), which nTop misreads
        return repr(float(x))
    r, ln = v.radius, v.nose_length
    rho = (r**2 + ln**2) / (2.0 * r)
    s = f"(sqrt({n(rho**2)} - ({n(ln)} - min(max(X, 0), {n(ln)}))^2) + {n(r - rho)}) / {n(r)}"
    if cfd:
        t0, t1 = v.cfd_tail
        s = f"min({s}, ({n(t1)} - X) / {n(t1 - t0)})"
    s = f"max({s}, 0.0001)"
    edges, corner = v.edges()
    if edges:
        terms = [f"({n(ny)} * Y + {n(nz)} * Z - S * {n(c - corner)})" for ny, nz, c in edges]
        pos = " + ".join(f"max({t}, 0)^2" for t in terms)
        big = f"max(max({terms[0]}, {terms[1]}), max({terms[2]}, {terms[3]}))"
        field = f"sqrt({pos}) + min({big}, 0) - S * {n(corner)}"
    else:
        field = f"sqrt(Y^2 + Z^2) - S * {n(corner)}"
    end = v.cfd_tail[1] if cfd else v.length
    expr = f"max(max({field}, -X), X - {n(end)})".replace("S", f"({s})")
    for k, val in (("X", "(x/1mm)"), ("Y", "(y/1mm)"), ("Z", "(z/1mm)")):
        expr = expr.replace(k, val)
    return expr


def body(g, v, cfd=False, name="Body"):
    """The body as an nTop implicit (metres)."""
    end = v.cfd_tail[1] if cfd else v.length
    field = g.leaf("real_field", {"expression": expression(v, cfd), "units": {}})
    scaled = g.block("multiply<real_field,real_field>", "real_field", [field, g.real(1e-3, rk.LENGTH)], top=False)
    pad, half = 5.0, v.diameter
    bounds = g.block("create_bounding_box<point,point>", "bounding_box",
                     [g.point(-pad, -half - pad, -half - pad), g.point(end + pad, half + pad, half + pad)], top=False)
    return g.block("set_bounding_box<real_field,bounding_box>[1.1.0]", "implicit", [scaled, bounds], name)




def fins(g, v, inner_fraction=None):
    """The fins: each a +y fin at its root distance, turned by delta_k about +y through the hinge, then by phi_k about
    x. The plate starts at ``inner_fraction`` of the root distance (None: the largest, at most 0.75, that keeps a
    deflected root inside the body)."""
    out = []
    for phi, delta in v.fin_angles():
        direction = (np.cos(np.radians(phi)), np.sin(np.radians(phi)))
        f = inner_fraction if inner_fraction is not None else v.inner_fraction(phi, delta)
        fin = rk.fin(g, v.rocket(v.root(direction)), f)
        if delta:
            fin = g.block("rotate<spatial3d,point,vector,real>[1.1.0]", "implicit",
                          [fin, g.point(v.hinge_x, 0, 0), g.vector(0, 1, 0), g.real(float(np.radians(delta)), rk.ANGLE)],
                          f"Fin {phi:g} Deflected", top=False)
        if phi % 360.0:
            fin = g.block("rotate<spatial3d,point,vector,real>[1.1.0]", "implicit",
                          [fin, g.point(0, 0, 0), g.vector(1, 0, 0), g.real(float(np.radians(phi)), rk.ANGLE)],
                          f"Fin {phi:g}", top=False)
        out.append(fin)
    return out


def fillet(g, a, b, v, k_mm):
    """Smooth union of implicits ``a`` and ``b``: min(a, b) - max(k - |a - b|, 0)^2 / 4k, a fillet at most k / 4 deep
    where they meet (built from field arithmetic; exact min farther than k from the junction)."""
    def blk(func, args, name=None):
        return g.block(func, "real_field", args, name, top=False)
    k = k_mm * 1e-3
    gap = blk("abs<real_field>", [blk("add<real_field,real_field>", [a, blk("multiply<real_field,real_field>",
                                                                           [g.real(-1.0), b])])])
    q = blk("add<real_field,real_field>", [g.real(k, rk.LENGTH), blk("multiply<real_field,real_field>", [g.real(-1.0), gap])])
    pos = blk("multiply<real_field,real_field>", [g.real(0.5), blk("add<real_field,real_field>", [q, blk("abs<real_field>", [q])])])
    cut = blk("multiply<real_field,real_field>", [pos, blk("multiply<real_field,real_field>", [pos, g.real(-0.25 / k, {"length": -1})])])
    field = blk("add<real_field,real_field>", [blk("min<real_field,real_field>", [a, b]), cut])
    end, reach = v.cfd_tail[1] + 5.0, 2.0 * v.diameter + v.fin_span + 10.0
    box = g.block("create_bounding_box<point,point>", "bounding_box",
                  [g.point(-5.0, -reach, -reach), g.point(end, reach, reach)], top=False)
    return g.block("set_bounding_box<real_field,bounding_box>[1.1.0]", "implicit", [field, box], "Vehicle")


def quantities(v):
    """Dimensionless geometry for the meta model (Sref = pi d^2 / 4, d the equal-area diameter)."""
    edges, _ = v.edges()
    n = 2000
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    radii = v.root((np.cos(t), np.sin(t)))
    perimeter = float(np.sum(np.hypot(*np.diff(np.stack([radii * np.cos(t), radii * np.sin(t)]),
                                                 axis=1, append=np.stack([[radii[0]], [0.0]])))))
    width, height = 2.0 * v.root((1.0, 0.0)), v.root((0.0, 1.0)) + v.root((0.0, -1.0))
    x = np.linspace(0.0, v.length, 2001)
    s = v.scale(x)
    wet_body = float(np.trapezoid(perimeter * s * np.sqrt(1.0 + np.gradient(s * v.radius, x) ** 2), x))
    fin_area = 0.5 * (v.fin_root + v.fin_root - v.fin_sweep) * v.fin_span * v.fin_count / 4.0  # one side, x n/4
    volume = float(np.trapezoid(v.sref_mm2 * s**2, x))
    return {"S_wet/Sref": wet_body / v.sref_mm2, "S_fin/Sref": 4.0 * fin_area / v.sref_mm2,
            "L/d": v.length / v.diameter, "L_nose/d": v.nose_fineness, "V^(2/3)/Sref": volume ** (2 / 3) / v.sref_mm2,
            "width/height": width / height, "perimeter/(pi d)": perimeter / (np.pi * v.diameter),
            "fin_span/d": v.fin_span / v.diameter, "sweep_deg": v.sweep_deg,
            "fin_taper": (v.fin_root - v.fin_sweep) / v.fin_root, "fin_count": v.fin_count,
            "fin_roll_deg": v.fin_roll_deg, "delta_pitch": v.delta_pitch, "delta_roll": v.delta_roll}


def conditions(count=COUNT, per=PER_VEHICLE, seed=SEED, alphas=ALPHAS):
    """Per vehicle, ``per`` (Mach, alpha) grid points: the least used so far, then the farthest from those taken."""
    grid = np.array([(m, a) for m in MACHS for a in alphas])
    unit = (grid - grid.min(axis=0)) / np.ptp(grid, axis=0)
    used = np.zeros(len(grid))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        take = [int(rng.choice(np.flatnonzero(used == used.min())))]
        while len(take) < per:
            gap = np.min(np.linalg.norm(unit[:, None] - unit[take][None], axis=2), axis=1)
            score = np.where(np.isin(np.arange(len(grid)), take), -np.inf, gap - 10.0 * used)
            take.append(int(np.argmax(score)))
        used[take] += 1
        out.append(tuple(sorted((float(grid[i, 0]), float(grid[i, 1])) for i in take)))
    return out


def design(count=COUNT, seed=SEED):
    from scipy.stats import qmc
    u = qmc.LatinHypercube(d=len(FACTORS) + 1, optimization="random-cd", seed=seed).random(count)
    conds = conditions(count, seed=seed)
    out = []
    for i, row in enumerate(u):
        vals = {k: round(lo + (hi - lo) * x, 2) for (k, (lo, hi)), x in zip(FACTORS.items(), row)}
        out.append(Vehicle(f"v{i + 1:02d}", SECTIONS[min(int(row[-1] * 3), 2)], **vals, conditions=conds[i]))
    return out


def design2(count=18, seed=11):
    """Set 2: LHS over the continuous factors and deflections, plus binned section and fin layout."""
    from scipy.stats import qmc
    factors = {**FACTORS, "fin_scale": (0.7, 1.3), "delta_pitch": (-10.0, 10.0), "delta_roll": (-4.0, 4.0)}
    u = qmc.LatinHypercube(d=len(factors) + 2, optimization="random-cd", seed=seed).random(count)
    conds = conditions(count, per=6, seed=seed, alphas=ALPHAS2)
    out = []
    for i, row in enumerate(u):
        vals = {k: round(lo + (hi - lo) * x, 2) for (k, (lo, hi)), x in zip(factors.items(), row)}
        n, roll = list(LAYOUTS.values())[min(int(row[-1] * 4), 3)]
        v = Vehicle(f"w{i + 1:02d}", SECTIONS[min(int(row[-2] * 4), 3)], **vals, conditions=conds[i], fin_count=n,
                    fin_roll_deg=roll)
        while not v.fins_fit():  # a long root on a small body: scale the deflections until the root stays inside
            v = replace(v, delta_pitch=round(0.9 * v.delta_pitch, 2), delta_roll=round(0.9 * v.delta_roll, 2))
        out.append(v)
    return out


def load():
    return [Vehicle(**{**d, "conditions": tuple(tuple(c) for c in d["conditions"])}) for d in json.load(open(OUT))]


def plot(vs, path=os.path.join(HERE, "results", f"vehicles{SUFFIX}.png")):
    """Side view (body outline, +y fin planform) and section of each vehicle, to scale within a row."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted = "#1f2328", "#8c959f"
    fig, axes = plt.subplots(len(vs), 2, figsize=(11, 1.05 * len(vs)), gridspec_kw={"width_ratios": [9, 1]})
    span = max(v.length for v in vs)
    for (side, sec), v in zip(axes, vs):
        x = np.linspace(0.0, v.length, 400)
        top = v.root((0.0, 1.0)) * v.scale(x)
        side.fill_between(x, -top, top, color="#d0d7de", lw=0)
        r = v.root((1.0, 0.0))
        xr = v.length - v.fin_root
        side.fill([xr, xr + v.fin_sweep, v.length, v.length], [r, r + v.fin_span, r + v.fin_span, r], color=muted,
                  lw=0)
        side.set_xlim(-10, span + 10)
        side.set_ylim(-110, 175)
        side.set_aspect("equal")
        side.axis("off")
        side.text(-10, 172, f"{v.name}  {v.section}, d {v.diameter:g} mm, L {v.length:g}, nose {v.nose_fineness:g} d, "
                  f"fins x{v.fin_scale:g} at {v.sweep_deg:g} deg"
                  + (f", {v.fin_count} fins, deflections " + " ".join(f"{d:+.1f}" for _, d in v.fin_angles())
                     if SET > 1 else ""), fontsize=7, color=ink, va="top")
        t = np.linspace(0.0, 2.0 * np.pi, 361)
        rr = v.root((np.cos(t), np.sin(t)))
        sec.fill(rr * np.cos(t), rr * np.sin(t), color="#d0d7de", lw=0)
        for phi, _ in v.fin_angles():  # fins drawn at half span to fit
            c, s_ = np.cos(np.radians(phi)), np.sin(np.radians(phi))
            r0 = v.root((c, s_))
            sec.plot([r0 * c, (r0 + 0.5 * v.fin_span) * c], [r0 * s_, (r0 + 0.5 * v.fin_span) * s_], color=muted, lw=1.5)
        sec.set_xlim(-75, 75)
        sec.set_ylim(-75, 75)
        sec.set_aspect("equal")
        sec.axis("off")
    fig.tight_layout(h_pad=0.2)
    fig.savefig(path, dpi=140)
    return path


if __name__ == "__main__":
    vs = design() if SET == 1 else design2()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump([asdict(v) for v in vs], open(OUT, "w"), indent=1)
    for v in vs:
        q = quantities(v)
        print(f"{v.name} {v.section:9s} {v.fin_count} fins at {v.fin_roll_deg:g}, d_p {v.delta_pitch:5.1f} d_r {v.delta_roll:4.1f} "
              f"fins x{v.fin_scale:.2f} sweep {v.sweep_deg:4.1f} tip {v.fin_root - v.fin_sweep:5.1f} "
              f"nose {v.nose_fineness:.2f} d {v.diameter:5.1f} L {v.length:6.1f} | L/d {q['L/d']:4.1f} "
              f"Swet {q['S_wet/Sref']:5.1f} Sfin {q['S_fin/Sref']:5.1f} w/h {q['width/height']:.2f} | "
              + " ".join(f"{m:g}/{a:g}" for m, a in v.conditions))
    print(plot(vs))
