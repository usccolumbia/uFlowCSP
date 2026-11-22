#!/usr/bin/env python
"""Run (or resume) the VASP relaxation + single point for prepared structures.

Normally launched by slurm/relax_array.sbatch, one array task per chunk of a
pending list. Each structure lives in calcs/<label>/<name>/ and is processed as

    relax_01/  relax_02/ ...   successive VASP launches of ONE relaxation
    static/                    single point on the relaxed structure
    state.json                 progress; makes every step resumable
    result.json                final record read by collect.py

A relaxation launch that crashes is diagnosed from its output, the INCAR is
patched (symmetry off, Gaussian smearing, safer ALGO, IBRION switch, ...) and
VASP is restarted from the last CONTCAR with the remaining ionic-step budget.
The ionic steps of all launches are concatenated, so the trajectory, step
count and E(before) = first step are those of one continuous relaxation, with
the patch history recorded next to them.

When the Slurm time limit approaches a STOPCAR is written, VASP stops cleanly
after its current ionic step, and the next submission resumes from there.

Environment (set in cluster.env / cluster.local.env):
    VASP_CMD          command that runs VASP in the current directory, e.g. "srun vasp_std"
    VASP_POTCAR_DIR   PAW library: Si/POTCAR, O/POTCAR, ... or POTCAR.Si.gz, ...

Examples
    python run_relax.py --run-root runs/SiO2 --list-pending > pending.txt
    python run_relax.py --run-root runs/SiO2 --task-list pending.txt --task-index 0 --chunk 2
    python run_relax.py --run-root runs/SiO2 --calc reference/mp-7000
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dftpipe.common import read_json, read_manifest, run_config, write_json  # noqa: E402
from dftpipe.vasp_io import build_potcar, detect_errors, parse_oszicar, parse_outcar  # noqa: E402

FINAL = ("converged", "not_converged", "failed")


class Interrupted(Exception):
    """Slurm (or the user) asked us to stop."""


_STOP_REQUESTED = False


def _on_signal(signum, _frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"[signal] received {signal.Signals(signum).name}; stopping after the current ionic step", flush=True)


# --------------------------------------------------------------------------
# Wall-time handling
# --------------------------------------------------------------------------
def _parse_slurm_left(s: str) -> float | None:
    s = s.strip()
    if not s or s.upper() in ("UNLIMITED", "INVALID", "NOT_SET"):
        return None
    days = 0
    if "-" in s:
        d, s = s.split("-", 1)
        days = int(d)
    parts = [int(x) for x in s.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, sec = parts
    return days * 86400 + h * 3600 + m * 60 + sec


def job_deadline() -> float | None:
    """Unix time at which this Slurm job will be killed (None outside Slurm)."""
    if os.environ.get("DFT_DEADLINE_EPOCH"):
        return float(os.environ["DFT_DEADLINE_EPOCH"])
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        return None
    try:
        out = subprocess.run(["squeue", "-h", "-j", job, "-o", "%L"], capture_output=True, text=True, timeout=30)
        left = _parse_slurm_left(out.stdout.splitlines()[0]) if out.stdout.strip() else None
    except Exception:  # noqa: BLE001
        left = None
    return time.time() + left if left is not None else None


def time_left(deadline: float | None) -> float:
    return math.inf if deadline is None else deadline - time.time()


# --------------------------------------------------------------------------
# INCAR helpers (plain dict <-> file, so the cluster run does not depend on
# pymatgen's Incar formatting staying identical across versions)
# --------------------------------------------------------------------------
def read_incar(path: Path) -> dict:
    tags = {}
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].split("!", 1)[0].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        tags[k.strip().upper()] = v.strip()
    return tags


def write_incar(path: Path, tags: dict) -> None:
    def fmt(v):
        if isinstance(v, bool):
            return ".TRUE." if v else ".FALSE."
        return str(v)

    path.write_text("".join(f"{k} = {fmt(v)}\n" for k, v in tags.items() if v is not None))


def _tag(tags: dict, key: str, default=None):
    """Tag value as an upper-case string, whether it came from the file (str) or a patch (int/float)."""
    v = tags.get(key, default)
    return None if v is None else str(v).strip().upper()


# --------------------------------------------------------------------------
# Error -> INCAR patch
# --------------------------------------------------------------------------
ALGO_LADDER = ["FAST", "NORMAL", "ALL"]


def propose_fix(errors: list[str], tags: dict, n_steps: int, nbands: int | None, state: dict) -> tuple[dict, str] | None:
    """Return (INCAR changes, reason) for the next launch, or None if we should give up."""
    ch, why = {}, []
    if "memory" in errors:
        return None  # needs more memory per task (cluster.env), not an INCAR change
    if "lattice" in errors and "AMIN" not in tags:
        ch["AMIN"] = 0.01
        why.append("lattice->AMIN")
    if "symmetry" in errors and _tag(tags, "ISYM") != "0":
        ch["ISYM"] = 0
        why.append("symmetry->ISYM=0")
    if "tetrahedron" in errors and _tag(tags, "ISMEAR") == "-5":
        ch.update(ISMEAR=0, SIGMA=0.05)
        why.append("tetrahedron->ISMEAR=0")
    if "real_space" in errors and _tag(tags, "LREAL", "FALSE") not in (".FALSE.", "FALSE", "F", ".F."):
        ch["LREAL"] = ".FALSE."
        why.append("real_space->LREAL=F")
    if "bands" in errors and nbands:
        ch["NBANDS"] = int(math.ceil(nbands * 1.2))
        why.append("bands->NBANDS+20%")
    if "ionic" in errors:
        ib = _tag(tags, "IBRION", "2")
        if ib == "2":
            ch["IBRION"] = 1
            why.append("ionic->IBRION=1")
        elif ib == "1":
            ch.update(IBRION=2, POTIM=0.2)
            why.append("ionic->IBRION=2,POTIM=0.2")
    # SCF trouble, or a crash with no ionic step done and no recognised cause:
    # walk the ALGO ladder, then give the SCF more room.
    if "scf" in errors or (n_steps == 0 and not ch):
        algo = _tag(tags, "ALGO", "NORMAL")
        nxt = ALGO_LADDER[ALGO_LADDER.index(algo) + 1] if algo in ALGO_LADDER[:-1] else None
        if nxt:
            ch["ALGO"] = nxt.capitalize()
            why.append(f"scf->ALGO={nxt.capitalize()}")
        elif int(_tag(tags, "NELM", "60")) < 200:
            ch.update(NELM=200, AMIX=0.1, BMIX=0.01, LREAL=".FALSE.")
            why.append("scf->NELM=200,AMIX/BMIX")
    if not ch and n_steps > 0 and state.get("plain_restarts", 0) < 1:
        state["plain_restarts"] = state.get("plain_restarts", 0) + 1
        return {}, "unrecognised crash after progress -> restart from CONTCAR"
    if not ch:
        return None
    return ch, "; ".join(why)


# --------------------------------------------------------------------------
# One VASP launch
# --------------------------------------------------------------------------
def run_vasp(workdir: Path, deadline: float | None, margin_s: float) -> dict:
    cmd = os.environ.get("VASP_CMD")
    if not cmd:
        raise SystemExit("VASP_CMD is not set (see cluster.env)")
    t0 = time.time()
    poll = float(os.environ.get("DFT_POLL_SECONDS", 10))
    stop_sent = killed = False
    with open(workdir / "vasp.out", "w") as out:
        p = subprocess.Popen(cmd, shell=True, cwd=workdir, stdout=out, stderr=subprocess.STDOUT,
                             start_new_session=True, executable="/bin/bash")
        while p.poll() is None:
            try:
                p.wait(timeout=poll)
            except subprocess.TimeoutExpired:
                pass
            left = time_left(deadline)
            if (left < margin_s or _STOP_REQUESTED) and not stop_sent:
                (workdir / "STOPCAR").write_text("LSTOP = .TRUE.\n")
                stop_sent = True
                print(f"  [walltime] STOPCAR written in {workdir.name} ({left / 60:.0f} min left)", flush=True)
            # Hard stop if VASP ignores STOPCAR (stuck in an SCF loop).
            if stop_sent and not killed and left < 0.25 * margin_s:
                print("  [walltime] VASP did not stop in time -> terminating", flush=True)
                os.killpg(p.pid, signal.SIGTERM)
                killed = True
                try:
                    p.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
    return {"exit_code": p.returncode, "stopped": stop_sent, "killed": killed, "wall_s": round(time.time() - t0, 1)}


class SetupError(Exception):
    """VASP could not even start: an environment problem, not a property of the structure."""


def check_launcher(run: dict, workdir: Path) -> None:
    """Exit codes 126/127 come from the shell (binary missing / not executable).
    Retrying with other INCAR settings cannot help, so abort without touching
    the structure's state: the launch folder is removed and nothing is recorded."""
    if run["exit_code"] in (126, 127) and not (workdir / "OSZICAR").exists():
        tail = (workdir / "vasp.out").read_text(errors="replace")[-500:].strip()
        shutil.rmtree(workdir, ignore_errors=True)
        raise SetupError(f"VASP_CMD failed to start (exit {run['exit_code']}): {tail}")


def _valid_contcar(d: Path, natoms: int) -> bool:
    f = d / "CONTCAR"
    return f.exists() and len(f.read_text().splitlines()) >= 8 + natoms


# --------------------------------------------------------------------------
# One structure
# --------------------------------------------------------------------------
def _static_pending(state: dict, cfg: dict) -> bool:
    return (bool(cfg["static"].get("enabled"))
            and state["relax_status"] in ("converged", "not_converged")
            and (state.get("static") or {}).get("status") not in ("done", "failed"))


def process(calc_dir: Path, cfg: dict, deadline: float | None) -> str:
    meta = read_json(calc_dir / "meta.json")
    natoms = int(meta["natoms"])
    rt = cfg["runtime"]
    margin = 60 * float(rt.get("walltime_margin_min", 20))
    min_start = 60 * float(rt.get("min_minutes_to_start", 30))
    max_attempts = int(rt.get("max_attempts", 6))

    state = read_json(calc_dir / "state.json") or {
        "calc_id": meta["calc_id"], "relax_status": "pending", "attempts": [], "overrides": {},
        "static": None, "host": [],
    }
    if state["relax_status"] in FINAL and not _static_pending(state, cfg):
        write_result(calc_dir, meta, state, cfg)
        return state["relax_status"]

    potcar_dir = os.environ.get("VASP_POTCAR_DIR")
    if not (calc_dir / "POTCAR").exists():
        if not potcar_dir:
            raise SystemExit("VASP_POTCAR_DIR is not set (see cluster.local.env)")
        state["potcar_titels"] = build_potcar(meta["potcar_symbols"], potcar_dir, calc_dir / "POTCAR")
    state["host"] = sorted(set(state.get("host", [])) | {socket.gethostname()})

    base = read_incar(calc_dir / "INCAR")
    nsw_total = int(base.get("NSW", 150))

    def save():
        write_json(calc_dir / "state.json", state)

    # ---------------- relaxation ----------------
    while state["relax_status"] not in FINAL:
        done_steps = sum(a["n_steps"] for a in state["attempts"])
        counted = [a for a in state["attempts"] if a["outcome"] != "interrupted"]
        if done_steps >= nsw_total:
            state["relax_status"] = "not_converged"
            break
        if len(counted) >= max_attempts:
            state["relax_status"] = "failed"
            state["failure_reason"] = f"gave up after {max_attempts} launches"
            break
        if time_left(deadline) < min_start or _STOP_REQUESTED:
            save()
            raise Interrupted

        k = len(state["attempts"]) + 1
        d = calc_dir / f"relax_{k:02d}"
        if d.exists():
            shutil.rmtree(d)
        d.mkdir()
        # Start from the newest launch that has a usable CONTCAR, else the input.
        src = calc_dir / "POSCAR"
        for a in reversed(state["attempts"]):
            ad = calc_dir / a["dir"]
            if a["n_steps"] > 0 and _valid_contcar(ad, natoms):
                src = ad / "CONTCAR"
                break
        shutil.copy(src, d / "POSCAR")
        shutil.copy(calc_dir / "POTCAR", d / "POTCAR")
        tags = {**base, **state["overrides"], "NSW": nsw_total - done_steps}
        write_incar(d / "INCAR", tags)

        print(f"  launch {d.name}: NSW={tags['NSW']} overrides={state['overrides'] or '{}'}", flush=True)
        run = run_vasp(d, deadline, margin)
        check_launcher(run, d)
        steps = parse_oszicar(d / "OSZICAR")
        oc = parse_outcar(d / "OUTCAR", natoms)
        att = {"dir": d.name, "start_from": str(src.relative_to(calc_dir)), "overrides": dict(state["overrides"]),
               "nsw": tags["NSW"], "n_steps": len(steps), "steps": steps, "fmax": oc["fmax"][: len(steps)],
               "nelm": oc["nelm"] or int(tags.get("NELM", 60)), **run}

        if oc["reached_accuracy"]:
            att["outcome"] = "converged"
            state["relax_status"] = "converged"
        elif run["stopped"] or run["killed"]:
            att["outcome"] = "interrupted"
        elif oc["finished"] and len(steps) >= tags["NSW"]:
            att["outcome"] = "nsw_exhausted"
            state["relax_status"] = "not_converged"
        else:
            att["errors"] = detect_errors(d / "vasp.out", d / "OUTCAR")
            att["outcome"] = "error"
            fix = propose_fix(att["errors"], tags, len(steps), oc["nbands"], state)
            if fix is None:
                state["relax_status"] = "failed"
                state["failure_reason"] = f"unrecoverable: {att['errors'] or 'unknown crash'} (see {d.name}/vasp.out)"
            else:
                changes, why = fix
                att["fix"] = why
                state["overrides"].update(changes)
                print(f"  {d.name} crashed {att['errors']} -> {why}", flush=True)
        state["attempts"].append(att)
        save()
        if att["outcome"] == "interrupted":
            raise Interrupted

    # ---------------- single point ----------------
    if _static_pending(state, cfg):
        st = state.get("static") or {"tries": 0}
        while st.get("status") not in ("done", "failed"):
            if time_left(deadline) < min_start or _STOP_REQUESTED:
                state["static"] = st
                save()
                raise Interrupted
            last = calc_dir / state["attempts"][-1]["dir"]
            src = last / "CONTCAR" if _valid_contcar(last, natoms) else last / "POSCAR"
            d = calc_dir / "static"
            if d.exists():
                shutil.rmtree(d)
            d.mkdir()
            shutil.copy(src, d / "POSCAR")
            shutil.copy(calc_dir / "POTCAR", d / "POTCAR")
            # Keep the electronic fixes the relaxation needed, drop ionic ones.
            keep = {k: v for k, v in state["overrides"].items() if k not in ("IBRION", "POTIM", "AMIN")}
            tags = {**base, **keep, **{k.upper(): v for k, v in (cfg["static"].get("incar") or {}).items()}}
            tags.pop("EDIFFG", None)
            if st["tries"] >= 1:  # second try: the most forgiving electronic settings
                tags.update(ALGO="All", ISMEAR=0, SIGMA=0.05, ISYM=0, NELM=200)
            write_incar(d / "INCAR", tags)
            print(f"  static (try {st['tries'] + 1})", flush=True)
            run = run_vasp(d, deadline, margin)
            check_launcher(run, d)
            steps = parse_oszicar(d / "OSZICAR")
            oc = parse_outcar(d / "OUTCAR", natoms)
            if run["stopped"] or run["killed"]:
                state["static"] = st
                save()
                raise Interrupted
            st["tries"] += 1
            if steps and oc["finished"]:
                nelm = oc["nelm"] or int(tags.get("NELM", 60))
                st.update(status="done", F=steps[-1]["F"], E0=steps[-1]["E0"], n_scf=steps[-1]["n_scf"],
                          scf_converged=steps[-1]["n_scf"] < nelm, wall_s=run["wall_s"])
            elif st["tries"] >= 2:
                st.update(status="failed", errors=detect_errors(d / "vasp.out", d / "OUTCAR"))
            state["static"] = st
            save()

    save()
    write_result(calc_dir, meta, state, cfg)
    return state["relax_status"]


def write_result(calc_dir: Path, meta: dict, state: dict, cfg: dict) -> None:
    natoms = int(meta["natoms"])
    steps, fmax, scf_unconv = [], [], 0
    for a in state["attempts"]:
        steps += a["steps"]
        fmax += a["fmax"] + [None] * (a["n_steps"] - len(a["fmax"]))
        scf_unconv += sum(1 for s in a["steps"] if s["n_scf"] >= a["nelm"])
    e0 = [s["E0"] / natoms for s in steps]
    f = [s["F"] / natoms for s in steps]
    last_nelm = state["attempts"][-1]["nelm"] if state["attempts"] else None
    st = state.get("static") or {}
    res = {
        "calc_id": meta["calc_id"], "label": meta["label"], "name": meta["name"], "natoms": natoms,
        "formula": meta["formula"], "min_dist": meta["min_dist"], "flags": meta["flags"],
        "status": state["relax_status"], "failure_reason": state.get("failure_reason"),
        "n_ionic_steps": len(steps), "n_launches": len(state["attempts"]),
        "fixes": [a["fix"] for a in state["attempts"] if a.get("fix")],
        "e_before": e0[0] if e0 else None,          # eV/atom, energy(sigma->0) of the raw structure
        "e_after": e0[-1] if e0 else None,          # eV/atom, last ionic step of the relaxation
        "delta_e": (e0[0] - e0[-1]) if e0 else None,
        "e_static": st["E0"] / natoms if st.get("status") == "done" else None,
        "static_status": st.get("status"),
        "static_scf_converged": st.get("scf_converged"),
        "final_scf_converged": (steps[-1]["n_scf"] < last_nelm) if steps and last_nelm else None,
        "n_scf_unconverged_steps": scf_unconv,
        "traj_E0": e0, "traj_F": f, "traj_fmax": fmax,
        "potcar_titels": state.get("potcar_titels"), "host": state.get("host"),
        "wall_s": round(sum(a["wall_s"] for a in state["attempts"]) + (st.get("wall_s") or 0), 1),
    }
    write_json(calc_dir / "result.json", res)
    # Relaxed structure as CIF for downstream matching / plotting.
    if state["attempts"]:
        last = calc_dir / state["attempts"][-1]["dir"]
        if _valid_contcar(last, natoms):
            try:
                from pymatgen.core import Structure

                Structure.from_file(last / "CONTCAR").to(filename=str(calc_dir / "relaxed.cif"))
            except Exception:  # noqa: BLE001
                pass


# --------------------------------------------------------------------------
def is_done(calc_dir: Path, retry_failed: bool) -> bool:
    res = read_json(calc_dir / "result.json")
    if not res:
        return False
    return not (retry_failed and res["status"] == "failed")


def archive_failed(calc_dir: Path) -> None:
    """Move a failed attempt aside so --retry-failed starts it from scratch."""
    n = 1
    while (calc_dir / f"failed_{n}").exists():
        n += 1
    arc = calc_dir / f"failed_{n}"
    arc.mkdir()
    for p in list(calc_dir.iterdir()):
        if p.name.startswith(("relax_", "static")) or p.name in ("state.json", "result.json", "relaxed.cif"):
            shutil.move(str(p), arc / p.name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-root", required=True)
    sel = ap.add_mutually_exclusive_group(required=True)
    sel.add_argument("--list-pending", action="store_true", help="Print calc_ids that still need work, then exit.")
    sel.add_argument("--calc", action="append", help="calc_id (label/name) to run; repeatable.")
    sel.add_argument("--task-list", help="File of calc_ids (from --list-pending).")
    sel.add_argument("--all", action="store_true", help="Run every pending calc sequentially.")
    ap.add_argument("--task-index", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--chunk", type=int, default=1, help="Calcs per array task.")
    ap.add_argument("--label", action="append", help="Restrict to these labels.")
    ap.add_argument("--retry-failed", action="store_true", help="Treat failed calcs as pending (fresh start).")
    args = ap.parse_args()

    run_root = Path(args.run_root).resolve()
    cfg = run_config(run_root)
    manifest = {r["calc_id"]: r for r in read_manifest(run_root)}

    def wanted(cid):
        return not args.label or manifest[cid]["label"] in args.label

    if args.list_pending:
        for cid, r in manifest.items():
            if wanted(cid) and not is_done(run_root / r["calc_dir"], args.retry_failed):
                print(cid)
        return

    if args.calc:
        ids = args.calc
    elif args.task_list:
        all_ids = [x.strip() for x in Path(args.task_list).read_text().splitlines() if x.strip()]
        ids = all_ids[args.task_index * args.chunk: (args.task_index + 1) * args.chunk]
    else:
        ids = [c for c in manifest if wanted(c)]
    unknown = [c for c in ids if c not in manifest]
    if unknown:
        raise SystemExit(f"not in manifest: {unknown}")

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGUSR1, _on_signal)
    deadline = job_deadline()
    print(f"host={socket.gethostname()} job={os.environ.get('SLURM_JOB_ID', '-')} "
          f"calcs={len(ids)} time_left={'inf' if deadline is None else f'{time_left(deadline) / 3600:.2f} h'}",
          flush=True)

    for cid in ids:
        calc_dir = run_root / manifest[cid]["calc_dir"]
        res = read_json(calc_dir / "result.json")
        if res and res["status"] == "failed" and args.retry_failed:
            archive_failed(calc_dir)
        elif is_done(calc_dir, args.retry_failed):
            print(f"[skip] {cid}: {res['status']}")
            continue
        print(f"[run ] {cid}", flush=True)
        try:
            status = process(calc_dir, cfg, deadline)
        except Interrupted:
            print(f"[stop] {cid}: out of time; resubmit to continue", flush=True)
            sys.exit(3)
        except SetupError as exc:
            print(f"[abort] {exc}\n        fix VASP_CMD / VASP_MODULES in cluster.env, then resubmit", flush=True)
            sys.exit(4)
        print(f"[done] {cid}: {status}", flush=True)


if __name__ == "__main__":
    main()
