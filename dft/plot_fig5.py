#!/usr/bin/env python
"""DFT version of manuscript Fig. 5 (relaxation behaviour), from collect.py output.

    python plot_fig5.py --run-root runs/SiO2               # E(after) = last relaxation step
    python plot_fig5.py --run-root runs/SiO2 --after static  # E(after) = single point on relaxed cell

Panels mirror the ORB figure so the two can be swapped one for one:
  (a) histogram of dE = E(before) - E(after) per structure, legend = median dE
  (b) mean +/- std of E(step) - E(final) vs ionic step, legend = mean steps and
      DFT convergence rate (VASP "reached required accuracy")
  (c) E(before) (dashed) and E(after) (filled) distributions
All energies are VASP PBE total energies per atom (eV/atom). Failed calculations
are excluded from the panels and reported in the printed counts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dftpipe.common import plotted_labels, run_config  # noqa: E402

INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8, width=0.8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--after", choices=["relax", "static"], default="relax",
                    help="E(after) source for panels a and c (b always uses the relaxation trajectory).")
    ap.add_argument("--out", default=None, help="Output path without extension (default results/fig5_dft)")
    ap.add_argument("--bins", type=int, default=40)
    args = ap.parse_args()

    run_root = Path(args.run_root).resolve()
    cfg = run_config(run_root)
    res_dir = run_root / "results"
    df = pd.read_csv(res_dir / "results.csv")
    traj = json.loads((res_dir / "trajectories.json").read_text())
    nsw = int(cfg["relax_incar"].get("NSW", 150))

    # Convergence rate counts failed runs as not converged (CrystalFlow: "% successfully optimized").
    attempted = df[df.status.isin(["converged", "not_converged", "failed"])]
    conv_rate = attempted.groupby("label").status.apply(lambda s: 100 * (s == "converged").mean()).to_dict()
    n_failed = attempted.groupby("label").status.apply(lambda s: int((s == "failed").sum())).to_dict()
    df = df[df.status.isin(["converged", "not_converged"])].copy()
    if args.after == "static":
        df = df[df.e_static.notna()].copy()
        df["e_after"] = df["e_static"]
        df["delta_e"] = df["e_before"] - df["e_static"]
    labels = [lab for lab in plotted_labels(cfg) if (df.label == lab).any()]
    if not labels:
        sys.exit("no finished calculations to plot yet")

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlesize": 9, "axes.labelsize": 8.5,
                         "legend.fontsize": 7, "axes.titleweight": "regular"})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.6), constrained_layout=True)
    name = cfg["name"]

    # (a) energy drop ---------------------------------------------------------
    ax = axes[0]
    allde = df[df.label.isin(labels)].delta_e
    edges = np.linspace(min(0.0, allde.min()), allde.max(), args.bins + 1)
    for lab in labels:
        c, d = cfg["labels"][lab]["color"], df[df.label == lab]
        ax.hist(d.delta_e, bins=edges, color=c, alpha=0.30, linewidth=0)
        ax.hist(d.delta_e, bins=edges, histtype="step", color=c, linewidth=1.4,
                label=f"{cfg['labels'][lab]['display']} (med {d.delta_e.median():.3f}, n={len(d)})")
    ax.set_xlabel(r"$\Delta E$ = E(before) $-$ E(after)  (eV/atom)")
    ax.set_ylabel("Count")
    ax.set_title("(a) DFT energy drop on relaxation", color=INK)
    ax.legend(frameon=False, labelcolor=INK)

    # (b) relaxation curve ----------------------------------------------------
    ax = axes[1]
    for lab in labels:
        c, d = cfg["labels"][lab]["color"], df[df.label == lab]
        curves = []
        for cid in d.calc_id:
            e = np.asarray(traj[cid]["E0"], dtype=float)
            if len(e) == 0:
                continue
            de = e - e[-1]
            # After a structure stops, it sits at its final energy (dE = 0), as in the ORB figure.
            curves.append(np.pad(de[:nsw], (0, max(0, nsw - len(de))), constant_values=0.0))
        m = np.vstack(curves)
        mu, sd = m.mean(0), m.std(0)
        x = np.arange(nsw)
        conv = conv_rate[lab]
        ax.plot(x, mu, color=c, linewidth=1.6,
                label=f"{cfg['labels'][lab]['display']} ({d.n_ionic_steps.mean():.0f} steps, {conv:.0f}% conv)")
        ax.fill_between(x, mu - sd, mu + sd, color=c, alpha=0.15, linewidth=0)
    ax.set_xlabel("Ionic step")
    ax.set_ylabel(r"avg. $\pm$ std of $\Delta E$ (eV/atom)")
    ax.set_title("(b) DFT relaxation energy curve", color=INK)
    ax.set_xlim(0, nsw)
    ax.legend(frameon=False, labelcolor=INK)

    # (c) before vs after -----------------------------------------------------
    ax = axes[2]
    sub = df[df.label.isin(labels)]
    lo = min(sub.e_before.min(), sub.e_after.min())
    hi = max(sub.e_before.max(), sub.e_after.max())
    edges = np.linspace(lo, hi, 2 * args.bins + 1)
    for lab in labels:
        c, d = cfg["labels"][lab]["color"], df[df.label == lab]
        disp = cfg["labels"][lab]["display"]
        ax.hist(d.e_before, bins=edges, histtype="step", linestyle="--", color=c, linewidth=1.3,
                label=f"{disp} before")
        ax.hist(d.e_after, bins=edges, color=c, alpha=0.35, linewidth=0, label=f"{disp} after")
    ref = df[df.label == "reference"]
    if len(ref):
        e_ref = ref.e_after.min()
        ax.axvline(e_ref, color=INK, linewidth=0.9, linestyle=":")
        ax.annotate(f"MP ref {e_ref:.3f}", (e_ref, ax.get_ylim()[1] * 0.97), xytext=(4, 0),
                    textcoords="offset points", fontsize=7, color=MUTED, va="top")
    ax.set_xlabel("Energy (eV/atom)")
    ax.set_ylabel("Count")
    ax.set_title(f"(c) DFT energy before vs after — {name}", color=INK)
    ax.legend(frameon=False, labelcolor=INK)

    for ax in axes:
        style_axes(ax)
    for ax in (axes[0], axes[2]):
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))

    out = Path(args.out) if args.out else res_dir / f"fig5_dft{'_static' if args.after == 'static' else ''}"
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300)
    print(f"wrote {out}.png / .pdf")
    for lab in labels:
        d = df[df.label == lab]
        print(f"  {cfg['labels'][lab]['display']:<20s} n={len(d):4d} (+{n_failed.get(lab, 0)} failed)  "
              f"median dE={d.delta_e.median():.3f}  mean steps={d.n_ionic_steps.mean():.1f}  "
              f"conv={conv_rate[lab]:.1f}%")


if __name__ == "__main__":
    main()
