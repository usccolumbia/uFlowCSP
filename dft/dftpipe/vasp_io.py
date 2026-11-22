"""Minimal, truncation-tolerant parsers for VASP output, POTCAR assembly and error detection.

Written against plain text (OSZICAR / OUTCAR / stdout) rather than vasprun.xml
because a job killed at the wall-time limit leaves vasprun.xml unparseable but
OSZICAR and OUTCAR readable up to the last finished ionic step.
"""

from __future__ import annotations

import gzip
import os
import re
from pathlib import Path

import numpy as np

_IONIC_RE = re.compile(r"^\s*(\d+)\s+F=\s*([-+.\dEe]+)\s+E0=\s*([-+.\dEe]+)")
_ELEC_RE = re.compile(r"^\s*(DAV|RMM|CG|SDA|DIA|ORT|DOS|NUM):\s*(\d+)")


def parse_oszicar(path: str | os.PathLike) -> list[dict]:
    """One dict per *completed* ionic step: F, E0 (total, eV) and the SCF iteration count."""
    path = Path(path)
    if not path.exists():
        return []
    steps, n_elec = [], 0
    with open(path, errors="replace") as fh:
        for line in fh:
            if _ELEC_RE.match(line):
                n_elec += 1
                continue
            m = _IONIC_RE.match(line)
            if m:
                try:
                    steps.append({"F": float(m.group(2)), "E0": float(m.group(3)), "n_scf": n_elec})
                except ValueError:  # "*****" overflow for absurd structures
                    steps.append({"F": float("nan"), "E0": float("nan"), "n_scf": n_elec})
                n_elec = 0
    return steps


def parse_outcar(path: str | os.PathLike, natoms: int) -> dict:
    """Convergence flag, normal-termination flag, NBANDS/NELM and the max force per ionic step."""
    out = {"reached_accuracy": False, "finished": False, "nbands": None, "nelm": None, "fmax": []}
    path = Path(path)
    if not path.exists():
        return out
    with open(path, errors="replace") as fh:
        lines = fh.readlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if "TOTAL-FORCE (eV/Angst)" in line:
            block = lines[i + 2 : i + 2 + natoms]
            try:
                f = np.array([[float(x) for x in b.split()[3:6]] for b in block])
                if f.shape == (natoms, 3):
                    out["fmax"].append(float(np.linalg.norm(f, axis=1).max()))
            except (ValueError, IndexError):
                pass
            i += 2 + natoms
            continue
        if "reached required accuracy" in line:
            out["reached_accuracy"] = True
        elif "General timing and accounting" in line:
            out["finished"] = True
        elif out["nbands"] is None and "NBANDS=" in line:
            m = re.search(r"NBANDS=\s*(\d+)", line)
            if m:
                out["nbands"] = int(m.group(1))
        elif out["nelm"] is None and re.match(r"^\s*NELM\s*=", line):
            m = re.search(r"NELM\s*=\s*(\d+)", line)
            if m:
                out["nelm"] = int(m.group(1))
        i += 1
    return out


# --------------------------------------------------------------------------
# Error detection: message fragments as printed by VASP 5.4 / 6.x (same set
# custodian's VaspErrorHandler keys on), grouped by the fix we apply.
# --------------------------------------------------------------------------
ERROR_PATTERNS = {
    "symmetry": [
        "inverse of rotation matrix was not found", "rotation matrix was not found",
        "Found some non-integer element in rotation matrix", "SGRCON",
        "internal error in subroutine PRICEL", "PRICELV", "RHOSYG", "POSMAP",
        "group operation missing", "Inconsistent Bravais lattice",
        "Could not get correct shifts", "IBZKPT", "HNFORM: k-point generating",
        "determination of the symmetry of your systems shows a strong",
        "not all point group operations associated with the symmetry",
    ],
    "tetrahedron": [
        "Tetrahedron method fails", "tetrahedron method fails", "Routine TETIRR needs special values",
        "DENTET", "BZINTS", "Fatal error detecting k-mesh", "Fatal error: unable to match k-point",
    ],
    "scf": [
        "Error EDDDAV: Call to ZHEGV failed", "WARNING in EDDRMM: call to ZHEGV failed",
        "Sub-Space-Matrix is not hermitian", "ERROR EDDIAG: Call to routine ZHEEV failed",
        "LAPACK: Routine ZPOTRF failed", "Routine ZPOTRF ZTRTRI", "ERROR in subspace rotation PSSYEVX",
        "EDWAV: internal error, the gradient is not orthogonal", "BRMIX: very serious problems",
        "SBESSELITER : nicht konvergent", "ALGO=A and IALGO=5X tend to fail",
    ],
    "real_space": ["REAL_OPTLAY: internal error", "REAL_OPT: internal ERROR", "ERROR RSPHER"],
    "ionic": ["ZBRENT: fatal internal in", "ZBRENT: fatal error in bracketing",
              "BRIONS problems: POTIM should be increased"],
    "bands": ["TOO FEW BANDS", "TOO FEW BAND"],
    "lattice": ["the triple product of the basis vectors",
                "One of the lattice vectors is very long (>50 A), but AMIN"],
    "memory": ["Out Of Memory", "oom-kill", "OOM Killed", "cannot allocate memory",
               "Killed signal", "forrtl: severe (41)"],
}


def detect_errors(*paths: str | os.PathLike, tail_bytes: int = 2_000_000) -> list[str]:
    """Error groups whose messages appear in any of the given text files (tail only)."""
    found = set()
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        with open(p, "rb") as fh:
            fh.seek(max(0, p.stat().st_size - tail_bytes))
            text = fh.read().decode(errors="replace")
        for group, msgs in ERROR_PATTERNS.items():
            if any(m in text for m in msgs):
                found.add(group)
    return sorted(found)


# --------------------------------------------------------------------------
# POTCAR
# --------------------------------------------------------------------------
def _read_potcar_file(potcar_dir: Path, sym: str) -> str | None:
    """Find the POTCAR for ``sym`` in either library layout:
    nested  <dir>/Si/POTCAR[.gz]   (potpaw_PBE.54 as distributed)
    flat    <dir>/POTCAR.Si[.gz]   (e.g. POT_GGA_PAW_PBE)
    """
    for f in (potcar_dir / sym / "POTCAR", potcar_dir / sym / "POTCAR.gz",
              potcar_dir / f"POTCAR.{sym}", potcar_dir / f"POTCAR.{sym}.gz"):
        if f.exists():
            if f.suffix == ".gz":
                with gzip.open(f, "rt") as fh:
                    return fh.read()
            return f.read_text()
    return None


def build_potcar(symbols: list[str], potcar_dir: str | os.PathLike, dest: str | os.PathLike) -> list[str]:
    """Concatenate the POTCAR of each symbol (nested or flat library layout); return the TITEL lines.

    ``potcar_dir`` is a VASP PAW library such as potpaw_PBE.54 (Si/, O/, Fe_pv/ ...
    sub-directories) or a flat folder of POTCAR.<symbol>.gz files.
    """
    potcar_dir = Path(potcar_dir)
    parts, titels = [], []
    for sym in symbols:
        text = _read_potcar_file(potcar_dir, sym)
        if text is None:
            raise FileNotFoundError(f"No POTCAR for '{sym}' in {potcar_dir} ({sym}/POTCAR or POTCAR.{sym}[.gz])")
        m = re.search(r"TITEL\s*=\s*(.+)", text)
        titel = m.group(1).strip() if m else "?"
        # TITEL looks like "PAW_PBE Si 05Jan2001"; its second token must be the symbol.
        if m and titel.split()[1] != sym:
            raise ValueError(f"POTCAR for {sym} in {potcar_dir} has TITEL '{titel}', expected '{sym}'")
        parts.append(text if text.endswith("\n") else text + "\n")
        titels.append(titel)
    Path(dest).write_text("".join(parts))
    return titels
