"""Config, manifest and file helpers shared by prepare / run_relax / collect / plot."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import yaml

DFT_ROOT = Path(__file__).resolve().parents[1]

MANIFEST_FIELDS = ["calc_id", "label", "name", "natoms", "formula", "min_dist", "flags", "calc_dir"]


def load_config(path: str | os.PathLike) -> dict:
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    for key in ("name", "target_formula", "relax_incar", "labels"):
        if key not in cfg:
            raise ValueError(f"{path}: missing required key '{key}'")
    cfg.setdefault("runtime", {})
    cfg.setdefault("static", {"enabled": False})
    cfg.setdefault("input_set", "MPRelaxSet")
    return cfg


def run_config(run_root: str | os.PathLike) -> dict:
    """The frozen copy of the config written by prepare.py into the run root."""
    return load_config(Path(run_root) / "config.yaml")


def read_manifest(run_root: str | os.PathLike) -> list[dict]:
    path = Path(run_root) / "manifest.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found -- run prepare.py first")
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def write_manifest(run_root: str | os.PathLike, rows: list[dict]) -> None:
    path = Path(run_root) / "manifest.csv"
    rows = sorted(rows, key=lambda r: r["calc_id"])
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in MANIFEST_FIELDS})


def read_json(path: str | os.PathLike, default=None):
    path = Path(path)
    if not path.exists():
        return default
    with open(path) as fh:
        return json.load(fh)


def write_json(path: str | os.PathLike, obj) -> None:
    """Atomic write so a job killed mid-write never leaves a truncated file."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2)
    os.replace(tmp, path)


def plotted_labels(cfg: dict) -> list[str]:
    return [k for k, v in cfg["labels"].items() if v.get("plot", True)]
