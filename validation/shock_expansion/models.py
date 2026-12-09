"""OpenVSP models of the analytic cases, as vspscript lines (metres)."""
from __future__ import annotations

import numpy as np


def wing(name, airfoil, tc, chord=1.0, span=4.0, n_span=24, n_w=97, sweep=0.0):
    """A straight, untapered wing (root at y = 0, LE at x = 0) of ``airfoil`` (wedge = diamond, biconvex)."""
    shape = {"wedge": "XS_WEDGE", "biconvex": "XS_BICONVEX"}[airfoil]
    lines = [f'    string w = AddGeom( "WING", "" );', f'    SetGeomName( w, "{name}" );',
             '    SetParmVal( w, "Sym_Planar_Flag", "Sym", 0 );',
             "    SetDriverGroup( w, 1, SPAN_WSECT_DRIVER, ROOTC_WSECT_DRIVER, TIPC_WSECT_DRIVER );",
             f'    SetParmVal( w, "Root_Chord", "XSec_1", {chord} );', f'    SetParmVal( w, "Tip_Chord", "XSec_1", {chord} );',
             f'    SetParmVal( w, "Span", "XSec_1", {span} );', f'    SetParmVal( w, "Sweep", "XSec_1", {sweep} );',
             f'    SetParmVal( w, "SectTess_U", "XSec_1", {n_span} );', f'    SetParmVal( w, "Tess_W", "Shape", {n_w} );',
             '    SetParmVal( w, "LECluster", "WingGeom", 1.0 ); SetParmVal( w, "TECluster", "WingGeom", 1.0 );',
             "    Update();", "    string ws = GetXSecSurf( w, 0 );",
             f"    for ( int i = 0; i < 2; i++ ) {{ ChangeXSecShape( ws, i, {shape} ); string x = GetXSec( ws, i );",
             f'      SetParmVal( GetXSecParm( x, "ThickChord" ), {tc} ); }}', "    Update();"]
    return lines


def body(name, stations, n_u, n_w=64, angles=None):
    """A body of revolution about x through ``stations`` [(x, r)] (r = 0 first: a point), with ``n_u`` points per
    segment and a flat base. Skinning angles are each segment's own slope (straight segments), or ``angles`` (deg,
    one per station) on both sides (a smooth profile)."""
    x, r = np.asarray(stations, float).T
    length = x[-1] - x[0]
    slope = np.degrees(np.arctan2(np.diff(r), np.diff(x)))
    lines = [f'    string f = AddGeom( "FUSELAGE", "" );', f'    SetGeomName( f, "{name}" );',
             f'    SetParmVal( f, "X_Rel_Location", "XForm", {x[0]} );',
             f'    SetParmVal( f, "Length", "Design", {length} );', "    string fs = GetXSecSurf( f, 0 );",
             f"    while ( GetNumXSec( fs ) > {len(x)} ) {{ CutXSec( f, 1 ); }}",
             f"    while ( GetNumXSec( fs ) < {len(x)} ) {{ InsertXSec( f, 1, XS_CIRCLE ); }}",
             "    ChangeXSecShape( fs, 0, XS_POINT );"]
    for k in range(1, len(x)):
        lines.append(f"    ChangeXSecShape( fs, {k}, XS_CIRCLE );")
    for k in range(len(x) - 1, -1, -1):  # last first: each XLocPercent is bounded by its neighbours
        lines.append(f"    {{ string s = GetXSec( fs, {k} ); "
                     f'SetParmVal( GetXSecParm( s, "XLocPercent" ), {(x[k] - x[0]) / length} ); }}')
    for k in range(len(x)):
        left, right = (slope[max(k - 1, 0)], slope[min(k, len(slope) - 1)]) if angles is None else (angles[k],) * 2
        sets = [f"    {{ string s = GetXSec( fs, {k} );"]
        if k > 0:
            sets.append(f'      SetParmVal( GetXSecParm( s, "Circle_Diameter" ), {2.0 * r[k]} );')
            sets.append(f'      SetParmVal( GetXSecParm( s, "SectTess_U" ), {n_u[k - 1]} );')
        sets += ['      SetParmVal( GetXSecParm( s, "AllSym" ), 1 );', '      SetParmVal( GetXSecParm( s, "TopLRAngleEq" ), 0 );',
                 f'      SetParmVal( GetXSecParm( s, "TopLAngleSet" ), 1 ); SetParmVal( GetXSecParm( s, "TopLAngle" ), {left} );',
                 f'      SetParmVal( GetXSecParm( s, "TopRAngleSet" ), 1 ); SetParmVal( GetXSecParm( s, "TopRAngle" ), {right} );',
                 *(f'      SetParmVal( GetXSecParm( s, "Top{lr}{w}Set" ), 0 );' for lr in "LR" for w in ("Strength", "Slew", "Curve")),
                 "    }"]
        lines += sets
    lines += ['    SetParmVal( f, "CapUMaxOption", "EndCap", 1 );', f'    SetParmVal( f, "Tess_W", "Shape", {n_w} );',
              "    Update();"]
    return lines


def script(lines, path):
    return "void main()\n{\n" + "\n".join(lines) + f'\n    WriteVSPFile( "{path}", SET_ALL );\n    Print( "NTVSP_OK" );\n}}\n'
