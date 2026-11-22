#!/usr/bin/env python
"""Write rattled copies of the reference polymorphs as stand-in 'generator' CIFs.

Only for exercising the pipeline before real generated structures are copied
to the cluster:  python tests/make_fake_inputs.py OUT_DIR --n 12
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
from pymatgen.core import Structure

warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--n", type=int, default=12)
args = ap.parse_args()

ref = Path(__file__).resolve().parents[1] / "reference" / "SiO2" / "mp-7000.cif"
base = Structure.from_file(ref)
rng = np.random.default_rng(0)
for label, sigma in (("uflow_S1", 0.35), ("uflow_S5", 0.12), ("crystalflow_S100", 0.15)):
    d = Path(args.out) / label
    d.mkdir(parents=True, exist_ok=True)
    for i in range(args.n):
        s = base.copy()
        s.perturb(distance=float(abs(rng.normal(sigma, sigma / 3))))
        s.apply_strain(rng.normal(0, 0.03, 3))
        s.to(filename=str(d / f"sample_{i}.cif"))
print(f"wrote fake inputs under {args.out}")
