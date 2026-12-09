"""OpenVSP's structured surface grids: each component surface's tessellation nodes in (u, w) (``GetUWTess01``), and
the exposed (CompGeom) faces on them."""
from __future__ import annotations

import os
from typing import NamedTuple

import numpy as np

from . import vspgeom
from .common import DriverError, find_openvsp, run_vspscript, vsp_path

COMPONENTS = ("all", "wings", "bodies")


class Surface(NamedTuple):
    kind: str  # OpenVSP geom type ("Wing", "Fuselage", ...)
    name: str
    gid: str
    index: int  # surface of the geom (symmetric copies are surfaces)
    u: np.ndarray  # (nu,) GetUWTess01 parameters of the rows
    w: np.ndarray  # (nw,) of the columns
    nodes: np.ndarray  # (nu, nw, 3)


def _floats(name, values):
    return (f'          {{ string line = "{name}"; for ( int b = 0; b < int( {values}.size() ); b++ ) '
            f'line += " " + formatFloat( {values}[b], "", 0, 10 ); Print( line ); }}')


def grid_script(model, vspgeom_path=None):
    """Print every surface's tessellation grid (``NTVSP_GRID|type|name|id|surface``, its u and w, then one row of
    points per u); with ``vspgeom_path``, then intersect the components (CompGeom) and write the exposed faces."""
    lines = [
        "void main()", "{", f'    ReadVSPFile( "{vsp_path(model)}" );', "    Update();",
        "    array< string > @ids = FindGeoms();",
        '    if ( ids.size() == 0 ) { Print( "ERR the model has no components" ); return; }',
        "    for ( int g = 0; g < int( ids.size() ); g++ ) {",
        "      for ( int s = 0; s < GetTotalNumSurfs( ids[g] ); s++ ) {",
        "        array< double > ut, wt;",
        "        GetUWTess01( ids[g], s, ut, wt );",
        '        Print( "NTVSP_GRID|" + GetGeomTypeName( ids[g] ) + "|" + GetGeomName( ids[g] ) + "|" + ids[g] + "|" + s );',
        _floats("NTVSP_U", "ut"), _floats("NTVSP_W", "wt"),
        "        for ( int a = 0; a < int( ut.size() ); a++ ) {",
        "          array< double > us( wt.size(), ut[a] );",
        "          array< vec3d > @p = CompVecPnt01( ids[g], s, us, wt );",
        '          string line = "NTVSP_ROW";',
        "          for ( int b = 0; b < int( p.size() ); b++ ) {",
        '            line += " " + formatFloat( p[b].x(), "", 0, 10 ) + " " + formatFloat( p[b].y(), "", 0, 10 ) + " " + '
        'formatFloat( p[b].z(), "", 0, 10 ); }',
        "          Print( line ); } } }"]
    if vspgeom_path:
        lines += ["    string mesh = ComputeCompGeom( SET_ALL, false, 0 );",
                  '    if ( mesh == "" ) { Print( "ERR CompGeom made no mesh" ); return; }',
                  f'    ExportFile( "{vsp_path(vspgeom_path)}", SET_SHOWN, EXPORT_VSPGEOM );']
    return "\n".join(lines + ['    Print( "NTVSP_OK" );', "}", ""])


def read_grids(text):
    """[Surface] from ``grid_script``'s output."""
    out, head = [], None

    def close():
        if head:
            out.append(Surface(*head, np.array(rows).reshape(len(rows), -1, 3)))
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("NTVSP_GRID|"):
            close()
            v = line.split("|")
            head, rows = [v[1], "|".join(v[2:-2]), v[-2], int(v[-1])], []
            continue
        tag, _, rest = line.partition(" ")
        if tag in ("NTVSP_U", "NTVSP_W"):
            head.append(np.array(rest.split(), float))
        elif tag == "NTVSP_ROW":
            rows.append(np.array(rest.split(), float))
    close()
    return out


def model_grids(model, components="all", vsp_dir="", work=None, log=print, vspgeom_path=None, stem=None,
                timeout=None):
    """Structured grids (``read_grids``) of a ``.vsp3`` model's chosen components (all, wings or bodies); with
    ``vspgeom_path``, the model's exposed faces are written there too (``exposed_faces`` reads them)."""
    if components not in COMPONENTS:
        raise DriverError(f"components = {components}: expected one of {', '.join(COMPONENTS)}")
    if not os.path.isfile(model):
        raise DriverError(f"OpenVSP model {model} not found")
    work = work or os.path.dirname(os.path.abspath(model))
    stem = stem or os.path.splitext(os.path.basename(model))[0] + ".grid"
    text = run_vspscript(find_openvsp(vsp_dir), grid_script(model, vspgeom_path), work, stem, log, timeout)
    grids = read_grids(text)
    keep = [g for g in grids if components == "all" or (g.kind == "Wing") == (components == "wings")]
    if not keep:
        raise DriverError(f"the OpenVSP model has no {components} (components: "
                          f"{', '.join(sorted({f'{g.name} ({g.kind})' for g in grids}))})")
    if vspgeom_path and not os.path.isfile(vspgeom_path):
        raise DriverError(f"OpenVSP wrote no exposed faces ({vspgeom_path}); see its log")
    log(f"{len(keep)} structured surfaces, {sum((g.nodes.shape[0] - 1) * g.nodes.shape[1] for g in keep)} cells")
    return keep


def exposed_faces(vspgeom_path, surfaces):
    """CompGeom's exposed triangles on ``surfaces``: (triangles (k, 3, 3), index into ``surfaces`` of each)."""
    geo = vspgeom.read(vspgeom_path)
    key = vspgeom.surfaces(os.path.splitext(vspgeom_path)[0] + ".vkey")
    index = {(s.gid, s.index): k for k, s in enumerate(surfaces)}
    surf = np.array([index.get(key.get(p), -1) if len(f) == 3 else -1 for f, p in zip(geo.faces, geo.parts)])
    keep = np.nonzero(surf >= 0)[0]
    if not len(keep):
        raise DriverError(f"{vspgeom_path} has no exposed faces on the chosen components")
    return geo.nodes[np.array([geo.faces[f] for f in keep])], surf[keep]
