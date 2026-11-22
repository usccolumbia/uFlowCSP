#!/usr/bin/env python
"""Turn directories of generated CIFs into ready-to-run VASP relaxation folders.

    python prepare.py --config configs/sio2.yaml \
        --input uflow_S1=/path/to/S1_cifs \
        --input uflow_S5=/path/to/S5_cifs \
        --input crystalflow_S100=/path/to/crystalflow_cifs \
        --with-reference

Creates <run_root>/ (default runs/<name>) holding a frozen copy of the config,
manifest.csv (one row per structure) and calcs/<label>/<name>/ with POSCAR,
INCAR, input.cif and meta.json. No POTCAR is written here -- it is assembled at
run time from $VASP_POTCAR_DIR on the cluster, so this step needs no VASP
license and can run anywhere pymatgen is installed.

Re-running with new inputs adds to an existing run root; folders that already
exist are left alone unless --overwrite is given (and never once started).
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dftpipe.common import DFT_ROOT, load_config, read_manifest, write_json, write_manifest  # noqa: E402

warnings.filterwarnings("ignore", module="pymatgen")


def natural_key(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def min_distance(structure) -> float:
    if len(structure) < 2:
        # Single atom: nearest neighbour is its own periodic image.
        return float(min(structure.lattice.abc))
    dm = structure.distance_matrix.copy()
    np.fill_diagonal(dm, np.inf)
    return float(dm.min())


def make_right_handed(structure):
    """VASP refuses a left-handed cell (negative triple product). Inverting the
    lattice vectors keeps every fractional coordinate and cell length/angle and
    turns the crystal into its mirror image, which has the same energy."""
    from pymatgen.core import Lattice, Structure

    if np.linalg.det(structure.lattice.matrix) > 0:
        return structure, False
    lat = Lattice(-structure.lattice.matrix)
    return Structure(lat, structure.species, structure.frac_coords, site_properties=structure.site_properties), True


def build_incar(structure, cfg: dict):
    from importlib.metadata import version

    from pymatgen.io.vasp import Incar
    from pymatgen.io.vasp import sets as vasp_sets

    set_cls = getattr(vasp_sets, cfg["input_set"])
    vis = set_cls(structure)
    incar = dict(vis.incar)
    for k, v in (cfg.get("relax_incar") or {}).items():
        if v is None:
            incar.pop(k, None)
        else:
            incar[k] = v
    meta = {
        "input_set": cfg["input_set"],
        "potcar_symbols": list(vis.potcar_symbols),
        "potcar_functional": getattr(vis, "potcar_functional", None) or vis.CONFIG.get("POTCAR_FUNCTIONAL"),
        "pymatgen_version": version("pymatgen"),
    }
    return vis.poscar, Incar(incar), meta


def parse_inputs(items: list[str], cfg: dict) -> list[tuple[str, Path]]:
    out = []
    for item in items:
        if "=" not in item:
            sys.exit(f"--input expects LABEL=DIR, got '{item}'")
        label, d = item.split("=", 1)
        if label not in cfg["labels"]:
            sys.exit(f"label '{label}' is not in the config's labels: {list(cfg['labels'])}")
        d = Path(d).expanduser().resolve()
        if not d.is_dir():
            sys.exit(f"{d} is not a directory")
        out.append((label, d))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--input", action="append", default=[], metavar="LABEL=DIR",
                    help="Directory of CIFs for one generator (repeatable). Searched recursively.")
    ap.add_argument("--with-reference", action="store_true",
                    help="Also add the config's reference_dir under the label 'reference'.")
    ap.add_argument("--run-root", default=None, help="Default: dft/runs/<config name>")
    ap.add_argument("--glob", default="*.cif")
    ap.add_argument("--limit", type=int, default=0, help="Take at most N CIFs per label (0 = all).")
    ap.add_argument("--overwrite", action="store_true", help="Rewrite folders that exist but have not started.")
    args = ap.parse_args()

    from pymatgen.core import Structure

    cfg = load_config(args.config)
    inputs = parse_inputs(args.input, cfg)
    if args.with_reference:
        if "reference" not in cfg["labels"] or not cfg.get("reference_dir"):
            sys.exit("--with-reference needs a 'reference' label and reference_dir in the config")
        inputs.append(("reference", (DFT_ROOT / cfg["reference_dir"]).resolve()))
    if not inputs:
        sys.exit("nothing to do: give at least one --input LABEL=DIR or --with-reference")

    run_root = Path(args.run_root or DFT_ROOT / "runs" / cfg["name"]).resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    frozen = run_root / "config.yaml"
    if frozen.exists() and frozen.read_text() != Path(args.config).read_text():
        sys.exit(f"{frozen} differs from {args.config}. A run root holds one protocol; "
                 "use a new --run-root, or delete the frozen copy if nothing has run yet.")
    shutil.copy(args.config, frozen)

    rows = {r["calc_id"]: r for r in read_manifest(run_root)} if (run_root / "manifest.csv").exists() else {}
    target = cfg["target_formula"]
    want_n = cfg.get("expected_natoms")
    warn_d = float(cfg["runtime"].get("min_dist_warn", 0.6))
    n_new = n_skip = n_bad = 0

    for label, src in inputs:
        cifs = sorted(src.rglob(args.glob), key=lambda p: natural_key(str(p.relative_to(src))))
        if args.limit:
            cifs = cifs[: args.limit]
        if not cifs:
            print(f"[warn] {label}: no files matching {args.glob} under {src}")
        for cif in cifs:
            # Nested layouts (out/SiO2/sample_0.cif) keep their sub-path in the name.
            name = "__".join(cif.relative_to(src).with_suffix("").parts)
            calc_id = f"{label}/{name}"
            calc_dir = run_root / "calcs" / label / name
            if calc_dir.exists():
                started = (calc_dir / "state.json").exists() or (calc_dir / "result.json").exists()
                if started or not args.overwrite:
                    n_skip += 1
                    continue
                shutil.rmtree(calc_dir)
            try:
                s = Structure.from_file(cif)
            except Exception as exc:  # noqa: BLE001
                print(f"[skip] {calc_id}: unreadable CIF ({exc})")
                n_bad += 1
                continue
            if s.composition.reduced_formula != target:
                print(f"[skip] {calc_id}: formula {s.composition.reduced_formula} != {target}")
                n_bad += 1
                continue
            flags = []
            if want_n and len(s) != int(want_n) and label != "reference":
                flags.append(f"natoms={len(s)}")
            s, flipped = make_right_handed(s)
            if flipped:
                flags.append("left_handed_cell_inverted")
            dmin = min_distance(s)
            if dmin < warn_d:
                flags.append("short_contact")

            poscar, incar, meta = build_incar(s, cfg)
            calc_dir.mkdir(parents=True)
            shutil.copy(cif, calc_dir / "input.cif")
            poscar.write_file(calc_dir / "POSCAR")
            incar.write_file(calc_dir / "INCAR")
            meta.update({
                "calc_id": calc_id, "label": label, "name": name, "source_cif": str(cif),
                "natoms": len(s), "formula": s.composition.formula.replace(" ", ""),
                "min_dist": dmin, "volume_per_atom": s.volume / len(s), "flags": flags,
                "relax_incar": dict(incar),
            })
            write_json(calc_dir / "meta.json", meta)
            rows[calc_id] = {
                "calc_id": calc_id, "label": label, "name": name, "natoms": len(s),
                "formula": meta["formula"], "min_dist": f"{dmin:.3f}", "flags": ";".join(flags),
                "calc_dir": str(calc_dir.relative_to(run_root)),
            }
            n_new += 1

    write_manifest(run_root, list(rows.values()))
    by_label = {}
    for r in rows.values():
        by_label[r["label"]] = by_label.get(r["label"], 0) + 1
    print(f"run root : {run_root}")
    print(f"prepared : {n_new} new, {n_skip} already present, {n_bad} rejected")
    for k, v in by_label.items():
        print(f"  {k:<20s} {v}")
    flagged = [r for r in rows.values() if r["flags"]]
    if flagged:
        print(f"flagged  : {len(flagged)} structures (see manifest.csv 'flags'); they still run")


if __name__ == "__main__":
    main()
