#!/usr/bin/env python
"""Stand-in for vasp_std that writes VASP-shaped OSZICAR / OUTCAR / CONTCAR.

Lets the whole pipeline (prepare -> Slurm -> restarts -> collect -> plot) be
exercised without a VASP license:   VASP_CMD="python /path/to/mock_vasp.py"

Each calc gets a deterministic fake trajectory (seeded by its folder name),
stored in ../mock_plan.json so restarts continue the same curve. Faults are
injected deterministically so the restart logic is exercised:
  * ~1 in 4 structures: ZBRENT crash part-way through the first launch (IBRION=2)
  * ~1 in 6 structures: EDDDAV crash before the first ionic step while ALGO=Fast
  * plans longer than NSW end as "not converged"
Set MOCK_SLEEP=<seconds per ionic step> to test the STOPCAR / wall-time path.
"""

import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

cwd = Path.cwd()
calc = cwd.parent
incar = {}
for line in Path("INCAR").read_text().splitlines():
    if "=" in line:
        k, v = line.split("=", 1)
        incar[k.strip().upper()] = v.strip().upper()
lines = Path("POSCAR").read_text().splitlines()
natoms = sum(int(x) for x in lines[6].split())
nsw = int(incar.get("NSW", 0))
nelm = int(incar.get("NELM", 60))
seed = int(hashlib.md5(calc.name.encode()).hexdigest()[:8], 16)
rng = random.Random(seed)

plan_f = calc / "mock_plan.json"
if plan_f.exists():
    plan = json.loads(plan_f.read_text())
else:
    label = calc.parent.name
    scale = {"uflow_S1": 2.4, "uflow_S5": 0.35, "crystalflow_S100": 0.5}.get(label, 0.02)
    de0 = rng.lognormvariate(math.log(scale), 0.6)
    n = max(3, int(rng.gauss(40 + 25 * math.log1p(de0), 25)))
    e_fin = -7.93 + abs(rng.gauss(0, 0.03)) + (0 if label == "reference" else abs(rng.gauss(0, 0.05)))
    tau = n / 4
    plan = {"E": [natoms * (e_fin + de0 * math.exp(-i / tau)) for i in range(n)], "used": 0,
            "zbrent": seed % 4 == 0, "edddav": seed % 6 == 1}
    plan_f.write_text(json.dumps(plan))


def outcar(steps_written, reached, finished=True):
    with open("OUTCAR", "w") as fh:
        fh.write(f" mock VASP\n   NELM   =     {nelm};    NELMIN=  2\n")
        fh.write(f"   number of dos      NEDOS =    301   number of ions     NIONS =      {natoms}\n")
        fh.write(f"   k-points           NKPTS =     10   k-points in BZ     NKDIM =     10   "
                 f"number of bands    NBANDS=     32\n")
        for i in range(steps_written):
            fh.write(" POSITION                                       TOTAL-FORCE (eV/Angst)\n")
            fh.write(" " + "-" * 83 + "\n")
            f = 2.0 * math.exp(-i / 10) + 0.01
            for _ in range(natoms):
                fh.write(f"      0.00000      0.00000      0.00000        {f:.6f}      0.000000      0.000000\n")
            fh.write(" " + "-" * 83 + "\n")
        if reached:
            fh.write(" reached required accuracy - stopping structural energy minimisation\n")
        if finished:
            fh.write(" General timing and accounting informations for this job:\n")


def oszicar_line(i, e):
    return (f"DAV:   1    {e:.8E}   {e:.5E}   -0.1E+00  100   0.1E+00\n"
            f"   {i} F= {e:.8E} E0= {e:.8E}  d E =0.0E+00  mag=     0.0000\n")


if plan["edddav"] and incar.get("ALGO") == "FAST" and nsw > 0:
    Path("OSZICAR").write_text("")
    outcar(0, False, finished=False)
    print("Error EDDDAV: Call to ZHEGV failed. Returncode =   7 2  16")
    sys.exit(1)

shutil.copy("POSCAR", "CONTCAR")
if nsw == 0:  # static
    Path("OSZICAR").write_text(oszicar_line(1, plan["E"][-1] - 0.002 * natoms))
    outcar(1, False)
    sys.exit(0)

remaining = plan["E"][plan["used"]:]
crash_at = None
if plan["zbrent"] and incar.get("IBRION", "2") == "2" and plan["used"] == 0:
    crash_at = max(1, len(plan["E"]) // 3)
written = []
with open("OSZICAR", "w") as osz:
    for i, e in enumerate(remaining[:nsw], start=1):
        if crash_at and i > crash_at:
            break
        if os.environ.get("MOCK_SLEEP"):
            time.sleep(float(os.environ["MOCK_SLEEP"]))
        osz.write(oszicar_line(i, e))
        osz.flush()
        written.append(e)
        if Path("STOPCAR").exists():
            break
plan["used"] += len(written)
plan_f.write_text(json.dumps(plan))

if crash_at and len(written) == crash_at and plan["used"] < len(plan["E"]):
    outcar(len(written), False, finished=False)
    print(" ZBRENT: fatal error in bracketing\n     please rerun with smaller EDIFF, or copy CONTCAR\n     to POSCAR and continue")
    sys.exit(1)
reached = plan["used"] >= len(plan["E"])
outcar(len(written), reached)
