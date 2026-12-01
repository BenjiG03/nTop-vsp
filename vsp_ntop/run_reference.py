"""Reference aero table (CFD, test data) to a coefficient table, with column aliases.

    python -m vsp_ntop.run_reference SETTINGS_FILE
"""
from __future__ import annotations

import os

from . import reference as rf
from .common import Log, Settings, main_wrapper


def main(settings_path):
    s = Settings(settings_path)
    work, case = os.path.abspath(s.text("work_dir")), s.text("case")
    os.makedirs(work, exist_ok=True)
    log = Log(os.path.join(work, case + ".ntvsp.log"))
    table = os.path.abspath(s.text("table").strip().strip('"'))
    aliases = rf.parse_aliases([s.text("aliases", "")])
    ref = (s.real("sref"), s.real("bref"), s.real("cref"), (s.real("xref"), s.real("yref"), s.real("zref")))
    data, given = rf.canonical(table, aliases)
    base = os.path.join(work, case)
    rf.write(base, data, given, ref, table)
    for name, (col, factor) in aliases.items():
        log(f"alias {name} = {col}" + (f" x {factor:g}" if factor != 1.0 else ""))
    log(rf.Reference(base).describe())
    log(f"Sref {ref[0]:g} m^2, bref {ref[1]:g} m, cref {ref[2]:g} m, moments about ({ref[3][0]:g}, {ref[3][1]:g}, "
        f"{ref[3][2]:g}) m")
    log("done")
    log.close()


if __name__ == "__main__":
    main_wrapper(main)
