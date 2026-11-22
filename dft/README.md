# DFT relaxation pipeline (manuscript Fig. 5)

Recomputes the Fig. 5 relaxation study with VASP instead of the ORB-v3
potential: every generated structure is relaxed with DFT, and the figure is
redrawn from the DFT trajectory. Built for SiO2 first. Other compositions need
only a new config.

| Fig. 5 quantity | DFT definition here |
|---|---|
| E(before) | energy of the first ionic step = single point on the raw generated structure |
| E(after) | energy of the last ionic step (`--after static`: a single point on the relaxed cell instead) |
| ΔE | E(before) − E(after), eV/atom |
| ionic steps | ionic steps of one relaxation, summed over restarts |
| convergence rate | % of structures where VASP printed "reached required accuracy" within NSW; failed runs count as not converged |

Energies are VASP `energy(sigma→0)` per atom.

## Protocol

Taken from the CrystalFlow SiO2 study (arXiv:2412.11693, Supp. S4) so the
numbers are comparable to its Table 2: PBE/PAW, pymatgen `MPRelaxSet`
defaults (ISIF = 3, IBRION = 2, EDIFF = 5e-5 eV/atom, ISMEAR = −5, ISPIN = 2,
plus MP's Hubbard U and MAGMOM where they apply), ENCUT = 520 eV,
KSPACING = 0.25 Å⁻¹, NSW = 150, 200 structures of Si3O6 (9 atoms) per
generator. All of it lives in [configs/sio2.yaml](configs/sio2.yaml); the
exact INCAR used for each structure is saved in its `meta.json`. Note that
`MPRelaxSet` sets no EDIFFG, so VASP stops when the energy changes by less
than 10 × EDIFF between ionic steps; ORB in the manuscript stopped at
fmax = 0.1 eV/Å (max 200 steps). DFT step counts and convergence rates are
therefore not one-to-one with the ORB panel.

## Layout

```
dft/
├── configs/sio2.yaml        protocol + generator labels/colours (copy per composition)
├── cluster.env              Slurm + Python + VASP settings (per-user paths: cluster.local.env)
├── check_cluster.sh         survey a cluster: partitions, VASP access, POTCARs (bash run_job.sh bash check_cluster.sh)
├── setup_env.sh             creates dft/.venv (pymatgen, pandas, matplotlib)
├── run_job.sh               runs any other step as a small compute-node job (never on the login node)
├── prepare.py               CIF folders -> runs/<name>/calcs/<label>/<name>/{POSCAR,INCAR,meta.json}
├── submit.sh                submits all pending structures as a Slurm job array
├── slurm/relax_array.sbatch one array task = CHUNK structures
├── slurm/generate.sbatch    optional: generate inputs with uFlowCSP on a GPU
├── run_relax.py             per-structure driver: relax -> restarts -> single point
├── collect.py               result.json files -> results/{results,summary}.csv
├── plot_fig5.py             results -> results/fig5_dft.{png,pdf}
├── reference/SiO2/          MP polymorphs (mp-7000, mp-6930, mp-546794) for validation; CIFs not in git, see below
└── tests/                   fake VASP + end-to-end test (no license needed)
```

## Setup on a Slurm cluster

1. Copy `cluster.local.env.example` to `cluster.local.env` (not committed) and
   fill in your Slurm account and partition, the modules your Python and
   VASP need, the VASP binary and the POTCAR folder. `bash check_cluster.sh`
   lists what the cluster offers. Everything else in `cluster.env` has
   generic defaults that `cluster.local.env` can override.
2. Build the Python environment and run the end-to-end test with a fake VASP
   (no license needed):

```bash
cd dft
WAIT=1 bash run_job.sh bash setup_env.sh
WAIT=1 bash run_job.sh bash tests/run_mock_test.sh .venv/bin/python
```

**Nothing runs on the login node.** Relaxations go through `submit.sh`, a
job array. Every other step (setup, prepare, collect, plot, tests) goes
through `run_job.sh`, which wraps the command in a small compute-node job.
Add `WAIT=1` to block until that job finishes and print its log.

### VASP and POTCARs

VASP may only be run by users registered under a valid VASP license. Set in
`cluster.local.env`:

```bash
export VASP_MODULES="..."                      # runtime modules of your VASP build (compiler, MKL, MPI)
export VASP_BIN=/path/to/vasp.6.x/bin/vasp_std
export VASP_POTCAR_DIR=/path/to/potpaw_PBE.54
```

`VASP_POTCAR_DIR` can be either a nested PAW library (`Si/POTCAR`,
`O/POTCAR`, ...), as in `potpaw_PBE.54`, or a flat folder of
`POTCAR.Si.gz`, `POTCAR.O.gz`, ... The builder checks each TITEL against its
symbol and records the TITELs in `result.json`. By default VASP is launched
as `mpirun -np $SLURM_NTASKS $VASP_BIN`; set `VASP_CMD` to change that, for
example to `srun`.

## Running

```bash
# 0. CIF files are not committed (repo .gitignore). Put them in place first:
#    - reference/SiO2/mp-7000.cif, mp-6930.cif, mp-546794.cif  (download from materialsproject.org)
#    - the generated samples, one folder per generator, e.g. inputs/SiO2/raw/<arm>/sample_<i>.cif
# 1. prepare the calculations
WAIT=1 bash run_job.sh python prepare.py --config configs/sio2.yaml \
    --input uflow_S1=inputs/SiO2/raw/pecross_s1 \
    --input uflow_S5=inputs/SiO2/raw/pecross_s5 \
    --input crystalflow_S100=inputs/SiO2/raw/crystalflow_s100 \
    --with-reference

# 2. validate the setup on the three MP polymorphs first
bash submit.sh runs/SiO2 --label reference
#    after they finish: WAIT=1 bash run_job.sh python collect.py --run-root runs/SiO2
#    expected (PBE): mp-7000 -7.9057, mp-6930 -7.9058, mp-546794 -7.9163 eV/atom,
#    each in ~30 s on 16 cores; a generated 9-atom structure takes ~3-6 min

# 3. everything else; re-run the same command after any timeout/crash to resume
bash submit.sh runs/SiO2
squeue -u $USER

# 4. results
WAIT=1 bash run_job.sh python collect.py  --run-root runs/SiO2
WAIT=1 bash run_job.sh python plot_fig5.py --run-root runs/SiO2      # and --after static
```

`submit.sh` refuses to submit until the Python env, `VASP_POTCAR_DIR` and the
VASP binary are all in place, so a missing setting shows up as one clear
message instead of 600 failed jobs. It decides what is pending from plain
file checks, without starting Python.

## What happens to one structure

`run_relax.py` launches VASP in `relax_01/`. If the run crashes, it reads the
error from `vasp.out` and `OUTCAR` and patches the INCAR:

| Error | Fix |
|---|---|
| symmetry (PRICEL, SGRCON, …) | ISYM = 0 |
| tetrahedron (TETIRR, …) | ISMEAR = 0 |
| SCF (EDDDAV, ZPOTRF, …) | ALGO Fast → Normal → All, then NELM/mixing |
| ionic (ZBRENT, BRIONS) | IBRION 2 → 1 |
| too few bands | NBANDS + 20 % |

It then continues in `relax_02/` from the last CONTCAR, with the ionic steps
not yet used. Fixes are listed in `results.csv`. Near the Slurm limit it
writes a STOPCAR, so VASP stops after its current ionic step, and the next
`submit.sh` resumes from there. After at most `max_attempts` launches a
structure is marked failed. To give failed structures a fresh start, run
`bash submit.sh runs/SiO2 --retry-failed`.

## Another composition

```bash
cp configs/sio2.yaml configs/ticl4.yaml    # edit name, target_formula, expected_natoms, reference_dir
WAIT=1 bash run_job.sh python prepare.py --config configs/ticl4.yaml --input uflow_S1=... --input uflow_S5=...
bash submit.sh runs/TiCl4
```

`MPRelaxSet` supplies the POTCAR symbols, +U and MAGMOM for each new
chemistry automatically, so make sure `VASP_POTCAR_DIR` contains those
POTCARs (for example `Ti_pv`).
