#!/usr/bin/env python
"""Gather every result.json of a run into tables.

    python collect.py --run-root runs/SiO2

Writes <run_root>/results/
    results.csv        one row per structure (energies in eV/atom)
    trajectories.json  per-structure E0/atom at every ionic step (for Fig. 5b)
    summary.csv        per label: counts, median dE, mean ionic steps, convergence rate
and prints the summary. Structures without a result yet are counted as pending.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dftpipe.common import read_json, read_manifest, run_config, write_json  # noqa: E402

TABLE_COLS = ["calc_id", "label", "name", "natoms", "formula", "min_dist", "flags", "status", "failure_reason",
              "n_ionic_steps", "n_launches", "fixes", "e_before", "e_after", "delta_e", "e_static",
              "static_status", "final_scf_converged", "n_scf_unconverged_steps", "wall_s"]


def summarize(df: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    rows = []
    for lab in labels:
        d = df[df.label == lab]
        ok = d[d.status.isin(["converged", "not_converged"])]
        rows.append({
            "label": lab,
            "n_total": len(d),
            "n_pending": int((d.status == "pending").sum()),
            "n_failed": int((d.status == "failed").sum()),
            "n_finished": len(ok),
            # Convergence rate over finished + failed (a failed run did not converge).
            "conv_rate_pct": 100 * (ok.status == "converged").sum() / max(1, len(ok) + (d.status == "failed").sum()),
            "mean_ionic_steps": ok.n_ionic_steps.mean() if len(ok) else np.nan,
            "median_delta_e": ok.delta_e.median() if len(ok) else np.nan,
            "mean_delta_e": ok.delta_e.mean() if len(ok) else np.nan,
            "median_e_before": ok.e_before.median() if len(ok) else np.nan,
            "median_e_after": ok.e_after.median() if len(ok) else np.nan,
            "min_e_after": ok.e_after.min() if len(ok) else np.nan,
            "min_e_static": ok.e_static.min() if len(ok) else np.nan,
            "wall_hours": float(d.wall_s.fillna(0).sum()) / 3600,  # x ntasks = core-hours
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-root", required=True)
    args = ap.parse_args()

    run_root = Path(args.run_root).resolve()
    cfg = run_config(run_root)
    rows, traj = [], {}
    for m in read_manifest(run_root):
        res = read_json(run_root / m["calc_dir"] / "result.json")
        if res is None:
            started = (run_root / m["calc_dir"] / "state.json").exists()
            rows.append({**m, "status": "pending", "failure_reason": "running/interrupted" if started else None})
            continue
        rows.append({k: res.get(k) for k in TABLE_COLS} | {"fixes": "; ".join(res["fixes"]),
                                                          "flags": ";".join(res["flags"])})
        traj[res["calc_id"]] = {"label": res["label"], "status": res["status"], "E0": res["traj_E0"]}

    df = pd.DataFrame(rows, columns=TABLE_COLS)
    for c in ("natoms", "min_dist", "n_ionic_steps", "e_before", "e_after", "delta_e", "e_static", "wall_s"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    out = run_root / "results"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "results.csv", index=False)
    write_json(out / "trajectories.json", traj)
    labels = [lab for lab in cfg["labels"] if (df.label == lab).any()]
    summ = summarize(df, labels)
    summ.to_csv(out / "summary.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(summ.drop(columns=["min_e_static", "median_e_before", "median_e_after"]).to_string(index=False))
    failed = df[df.status == "failed"]
    if len(failed):
        print(f"\n{len(failed)} failed (see failure_reason in results.csv), e.g.:")
        print(failed[["calc_id", "failure_reason"]].head(5).to_string(index=False))
    print(f"\nwrote {out}/results.csv, summary.csv, trajectories.json")


if __name__ == "__main__":
    main()
