# pyntaz — transition states in zeolite pores, from reaction graph to DFT

A Pynta-style workflow adapted to Brønsted-acid zeolites. From an IZA
framework and a set of reactions written as RMG adjacency lists, pyntaz

1. builds the bare framework with one or two Al and finds the acid-site oxygens,
2. builds transition-state guesses straight from each reaction's graph,
   seated on pairs of framework oxygens, and deduplicates them,
3. pre-relaxes every guess with MACE plus harmonic springs on the reacting
   bonds, toward the TS and toward its initial and final states,
4. searches for the saddle point with Sella and checks it with frequencies,
5. collects initial state, TS and final state of every guess for NEB.

Two side stages close the loop: `dft/` runs VASP single points on frames
from the Sella searches, and `mace_ft/` fine-tunes the MACE foundation model
on them; the pipeline then reruns steps 3–4 with the fine-tuned model.

The pipeline and the DFT single points run on CPU nodes; MACE fine-tuning
runs on a GPU. All jobs are submitted through SLURM.

---

## Installation

Tested on Hive (UC Davis), Python 3.9. All commands run from the repo root.

### 1. Code and environment

```bash
git clone https://github.com/yhiwang/pynta-zeolite.git
cd pynta-zeolite

module load conda                        # on Hive
conda env create -f environment.yml      # creates pyntaz-slim
conda activate pyntaz-slim
pip install -e .                         # pyntaz itself, editable
```

The versions in `environment.yml` are pinned on purpose:

| package | pin | why |
|---|---|---|
| numpy | 1.26.4 | rmgmolecule breaks on numpy 2 |
| cython | 0.29 | rmgmolecule needs cython < 3 |
| ase | 3.26.0 | the version maze, MACE and Sella were tested with |
| torch | 2.8.0+cpu | CPU build; the default PyPI torch is the multi-GB CUDA build |
| matscipy | 1.1.1 | 1.2.0 requires numpy >= 2 |
| sella | 2.5.0 | 2.6.0 has no Python 3.9 wheel |
| setuptools | < 81 | maze imports `pkg_resources`, which setuptools 81 removes |

Don't `pip install` into this environment without pinning versions. An
unpinned install can quietly upgrade numpy or ASE and break rmgmolecule or
maze. Run `pip install --dry-run ...` first and read the "Would install" line.

### 2. MACE model

Compute nodes have no internet, so the model has to be a local file in
`models/` (gitignored). Start from the foundation model:

```bash
mkdir -p models
wget -P models https://github.com/ACEsuit/mace-foundations/releases/download/mace_mpa_0/mace-mpa-0-medium.model
export PYNTAZ_MODEL=$PWD/models/mace-mpa-0-medium.model
```

`scripts/settings.py` currently defaults to the fine-tuned model
`models/mace-mpa0-ft-MOR_T4-e1f10.model` (mpa-0 fine-tuned on MOR_T4
RPBE-D3(BJ) single points, see [MACE fine-tuning](#mace-fine-tuning-mace_ft)).
That file is not in the repo, so on a fresh clone set `PYNTAZ_MODEL` as
above, or produce your own with `dft/` and `mace_ft/`.

### 3. Check

```bash
python -c "import importlib.metadata, sella, ase, numpy, torch; from mace.calculators import mace_mp; print('sella', importlib.metadata.version('sella'), '| ase', ase.__version__, '| numpy', numpy.__version__, '| torch', torch.__version__)"
python -c "from molecule.molecule import Molecule; print('rmgmolecule ok')"
python -c "from maze.zeolite import Zeolite; print('maze ok,', len(Zeolite.make('MOR')), 'atoms in MOR')"
```

Expected: `sella 2.5.0 | ase 3.26.0 | numpy 1.26.4 | torch 2.8.0+cpu`,
`rmgmolecule ok`, `maze ok, 144 atoms in MOR`. Two warnings are harmless:
`pkg_resources is deprecated` (from maze) and `crystal system 'orthorhombic'
is not interpreted ...` (from ASE reading the cif).

### 4. Optional: DFT and fine-tuning

- **VASP** (`dft/`): `dft/dft_settings.py` sets `VASP_MODULE`
  (`vasp/6.5.1%nvhpc@24.9` on Hive, run on CPU nodes with `vasp_gam`) and
  `VASP_PP_PATH` (default `~/vasp_pp`, which must hold `potpaw_PBE/`).
- **MACE fine-tuning** (`mace_ft/`): a separate GPU environment, `mace-ft`
  (tested with PyTorch 2.11 cu128 and mace-torch 0.3.16).
  `ft_settings.FT_MACE_RUN_TRAIN` points to its `mace_run_train`. The
  Materials Project replay file is read from `~/.cache/mace/`; download it
  once on the login node.

### Troubleshooting

- **Imports pick up the wrong versions.** Check `echo $PYTHONPATH`. A
  leftover entry from an old environment or a pynta checkout wins over the
  env; `unset PYTHONPATH` before activating.
- **`conda activate` does nothing in a SLURM job.** Jobs call the env's
  python directly: `settings.PYTHON`, default
  `~/.conda/envs/pyntaz-slim/bin/python`, override with `PYNTAZ_PYTHON`.
- **MACE tries to download a model on a compute node.** It was given a model
  name instead of a file path; see step 2.
- **`FileNotFoundError` for the model.** The default fine-tuned model is not
  in the repo; set `PYNTAZ_MODEL` (step 2).
- **A job was submitted but never finished.** Steps 3, 4 and `dft/` write
  `job.id` and skip folders that have one. Check `job.err`, then delete
  `job.id` (or the folder) to resubmit. The job keeps its `job_settings.py`
  (see [Settings](#settings)).
- **`no job_settings.py in ...` in `job.err`.** The job was submitted before
  the `job_settings.py` rule, or the file was deleted. Submit the job again
  with the submit script of its step.
- **`import openmm` fails.** Only `archive/openmm/02_openmm_restrain.py` needs it.

---

## Repository layout

```
pynta-zeolite/
├── README.md, environment.yml, pyproject.toml
├── reaction.yaml         the reaction set (RMG adjacency lists, X = framework oxygen site)
├── data/                 MOR.cif, MFI.cif; maze reads ./data/<CODE>.cif, else downloads from IZA
├── models/               MACE model files (gitignored)
├── pyntaz/               the library: chemistry only, no paths, nothing reads sys.argv
│   ├── framework.py      build_framework(): supercell, Al substitution, sites and site pairs
│   ├── adjlist.py        3D geometry from an adjacency list: rings, torsions, X sites
│   ├── reactions.py      reaction.yaml -> RMG molecules
│   ├── pynta_mol.py      get_adsorbate / get_name, vendored from pynta
│   ├── filtering.py      RMSD clustering of the TS guesses             (step 2)
│   ├── ts_graph.py       TS guesses from the merged reaction graph     (step 1)
│   ├── harmonic_relax.py staged MACE relax with springs; TS, initial, final  (step 3)
│   ├── ts_sella.py       Sella saddle search, frequency check, verdict (step 4)
│   ├── quasi_irc.py      push along the first mode, relax, end check, verdict (step 12)
│   └── geometry.py       neighbor lists, framework/adsorbate split, clashes, RMSD
├── scripts/              one script per step, run in order
│   ├── settings.py       EVERY setting for a run: framework, sites, thresholds, model, SLURM
│   ├── layout.py         the only file that knows the run-directory layout
│   ├── 00_build_framework.py ... 12_submit_dft_irc.py
│   └── workers and helpers: relax_cell_one.py, harmonic_one.py, ts_sella_one.py,
│                neb_one.py, dft_sella_one.py, dft_vib_one.py, dft_irc_one.py (run inside
│                SLURM jobs),
│                machine.py, archive_round.py
├── analysis/             plots and tables from a run; read-only, safe to rerun
│   ├── plot_pair_counts.py       site x site TS guess counts after step 2
│   ├── summarize_endpoints.py    endpoint_summary.csv + .png from step 3
│   ├── summarize_ts.py           ts_summary.csv + .png from step 4
│   ├── plot_mace_dft_energy.py   MACE vs DFT energies for DFT_sp/
│   ├── dft_irc_table.py          dft_irc_table.csv + one .png per reaction from step 12: energy and verdict of IS, TS, FS; Ea, dE_rxn
│   ├── compare_runs.py           diff two run dirs after a code change
│   └── plotting.py, ts_summary.py, endpoint_summary.py   code the scripts above use
├── dft/                  VASP single points -> MACE training set; settings in dft_settings.py
├── mace_ft/              MACE fine-tuning on that set; settings in ft_settings.py
├── demo/                 demo_framework.py, rotate_chain.py: small tours of the API
├── tests/                standalone checks, print PASS/FAIL
└── archive/              kept for reference, not run:
    ├── adsorbates/       the adsorbate branch (old steps 1-3): placement, MACE relax, filter
    ├── openmm/           the test bed steps 3-4 grew out of
    └── endpoint_pairs/   the old endpoint-pair TS route
```

---

## Running the main workflow

Edit `scripts/settings.py`, then run the steps in order from the repo root.
The scripts take no command-line flags; `settings.py` is the one place a
run is defined (`dft/` and `mace_ft/` read `CODE`, `SITES` and the run
directory from it too).

The key settings are `CODE`, `SITES`, `SITE_RULE`, `MACE_MODEL` and
`SUBMIT`; see [Settings](#settings) for all of them.

Output goes to `runs/<CODE>_<SITES>/`.

```bash
# framework
python scripts/00_build_framework.py     # bare framework + sites (a "relaxed" framework: run it
                                         # once to submit the cell relax, again when the job is done)

# transition states
python scripts/01_build_ts_guesses.py    # TS guesses from reaction.yaml, needs only step 0
python scripts/02_filter_ts_guesses.py   # distinct TS guesses
python analysis/plot_pair_counts.py      # optional: site x site guess-count table
python scripts/03_submit_harmonic.py     # harmonic MACE relax: ts, initial, final per guess
python analysis/summarize_endpoints.py   # which initial/final states survived (--reasons: why not)
python scripts/04_submit_ts_sella.py     # Sella from the harmonic and the raw start
python analysis/summarize_ts.py          # which searches found the TS (--reasons: why not)
python scripts/05_collect_neb.py         # IS / TS / FS per guess into NEB/, barrier table
```

TS guesses are built from the reaction graph and the framework alone.

- **Step 0** builds every site on the cell that `FRAMEWORK_CELL` gives for the
  framework. `"iza"` uses the cell and the positions of `data/<CODE>.cif` and
  submits nothing. `"relaxed"` uses a DFT relax of the pure-silica supercell
  (positions, cell shape and cell volume, before the Al swap): one VASP job
  for each framework, in `runs/DFT_cell/<FRAMEWORK>/`, shared by every model,
  round and site. Run step 0 once to submit the job
  (`scripts/relax_cell_one.py`), and again when the job is done: it prints the
  cell before and after, then builds the sites on the relaxed structure. Look
  at the change before you go on to step 1. The relax values are
  `CELL_RELAX_VASP_CHANGES` (PBE-D3(BJ), 600 eV, forces below 0.01 eV/Å, as
  in the PoTS paper, arXiv 2504.08986) on top of `SP_VASP`; `CELL_RELAX_RUNS`
  VASP runs follow each other, because VASP keeps the plane-wave basis of its
  start cell during a run.

Steps 3 and 4 submit one job per guess (and per state or start). Rerun them
once jobs finish: finished folders are skipped, folders with a running job
(`job.id`) are left alone, and step 4 picks up harmonic starts that were
still waiting.

- **Step 3** starts every state from the same raw step 1 guess, with springs
  toward (r_i + r_j) × `mult` (`TS_HARMONIC_MODES`): `ts` pulls every forming
  and breaking bond; `initial` holds only the breaking bonds at bonded
  length, then relaxes spring-free and checks the bonds (`endpoint.json`);
  `final` does the reverse. The relax alternates framework, spectator and
  reacting-atom stages until the energy settles.
- **Step 4** runs Sella (order 1) from each start in `TS_SELLA_STARTS`, then a
  finite-difference frequency check. `result.json` gives one verdict: `ts`,
  `not_converged`, `minimum`, `higher_order` or `wrong_mode` (the one
  imaginary mode does not stretch a reacting bond).
- **Step 5** collects a guess only when both endpoints are ok and at least one
  start gave `ts` (the lower-energy one if both did). The barriers in
  `barriers.csv` are MACE numbers, guesses until NEB / DFT confirm the TS.

### Step numbers before November 2026

The steps were renumbered when the adsorbate branch (old steps 1-3) moved to
`archive/`. Older notes and commit messages use the old numbers:

| script | old | new |
|---|---|---|
| `build_framework` | 00 | 00 |
| `build_ts_guesses` | 05 | 01 |
| `filter_ts_guesses` | 06 | 02 |
| `submit_harmonic` | 07 | 03 |
| `submit_ts_sella` | 08 | 04 |
| `collect_neb` | 09 | 05 |
| `submit_neb` | 10 | 06 |
| `collect_ts` | 11 | 07 |
| `submit_dft_sella` | 12 | 08 |
| `collect_quasi_irc` | 13 | 09 |
| `submit_dft_vib` | 14 | 10 |
| `dft/isolated_atoms` | 04 | 03 |
| `dft/build_training_set` | 03 | 04 |

### Run directory

```
runs/<CODE>_<SITES>/
├── bare.xyz, framework.json, <CODE>_pairs.json                    step 0
├── TS_guesses/<i>_rxn/pair_<k>/<stem>/<stem>_init.xyz             step 1  (+ info.json, sweep.traj)
├── TS_unique/<i>_rxn/pair_<k>/<stem>/<stem>_init.xyz              step 2  (+ info.json, pair_counts.png)
├── TS_harmonic/<i>_rxn/pair_<k>/<stem>/                           step 3
│   ├── ts_bonds.json, ts_harmonic.{xyz,traj,log}                          ts state
│   ├── initial/initial.{xyz,traj,log}, endpoint.json                      initial state
│   └── final/final.{xyz,traj,log}, endpoint.json                          final state
├── TS_sella/<i>_rxn/pair_<k>/<stem>/<start>/                      step 4  (<start> = harmonic, raw)
│   └── start.xyz, ts_sella.xyz, sella.{traj,log}, vib.0.traj, result.json
├── NEB/<i>_rxn/pair_<k>/<stem>/{initial,ts,final}.xyz, neb.json   step 5  (+ barriers.csv, .png)
├── DFT_sp/<i>_rxn/pair_<k>/<stem>/<start>/f<frame>/               dft/ 01-02
├── DFT_atoms/<element>/                                           dft/ 03
├── DFT_sp/training/{train,valid,test}.extxyz, split.csv           dft/ 04
└── MACE_ft/<FT_NAME>/                                             mace_ft/ 01
```

`<stem>` names the TS guess, e.g. `flip0_tor045-120_ax1_roll090`. The
summaries land next to the data they describe:
`TS_harmonic/endpoint_summary.{csv,png}`, `TS_sella/ts_summary.{csv,png}`.

---

## Settings

A run is defined by three settings files. The scripts take no flags, so
every choice lives in one of these:

| file | covers | read by |
|---|---|---|
| `scripts/settings.py` | the run (framework, Al sites, reactions), the round, every step's thresholds, MACE model, SLURM | `scripts/`, `analysis/`, `dft/`, `mace_ft/` |
| `dft/dft_settings.py` | frame selection, VASP parameters, train/valid/test split | `dft/` |
| `mace_ft/ft_settings.py` | fine-tuning name, loss weights, epochs, GPU job | `mace_ft/` |

`dft/` and `mace_ft/` take `CODE`, `SITES`, the run directory and
`MACE_MODEL` from `scripts/settings.py`, so all three always work on the
same run. Every value has a comment next to it in the file; the tables below
are the ones you will actually change.

### The run

| setting | what it does |
|---|---|
| `CODE` | IZA framework code, e.g. `"MOR"`, `"MFI"`; read from `data/<CODE>.cif` if present |
| `SITES` | one T label (`"T4"`) for one Al, or a pair name from step 0's table (`"T2-T4_5.65"`) for two |
| `RUN_DIR` | `runs/<CODE>_<SITES>`; a new `CODE` or `SITES` means a new run directory |
| `REACTIONS` | the reaction file, `reaction.yaml` |
| `SITE_RULE` | two Al only: `"cross"` (O pairs bridging the two Al) or `"all"` (every first-shell O and pair). Saved in `framework.json` at step 0; never change it inside an existing run |
| `MACE_MODEL` | model file for steps 3, 4 and 6 (env `PYNTAZ_MODEL`) |
| `SUBMIT` | `False` writes every job folder and `job.sh` without submitting (dry run); used by steps 3, 4, 6, 8 and 10 |

`SLURM_MEMORY` is shared by steps 3, 4 and 6, which set their own core
count and wall time. The account, partition and env Python come from
`scripts/machine.py`.

### The settings of a submitted job: `job_settings.py`

A submit script writes `job_settings.py` into the job folder, next to
`job.sh`, just before `sbatch`. The file holds the values that the worker of
the job reads, as they are in the settings files at that time. The worker
reads only this file. So an edit of `scripts/settings.py` or
`dft/dft_settings.py` does not change a job that waits in the queue
(`scripts/frozen_settings.py` has the list of names for each worker).

| job | file |
|---|---|
| step 0 cell relax, steps 3, 4, 6, 9, 11, `mace_ft/03` | `job_settings.py` in the job folder |
| step 5 as a job (`05_submit_collect_neb.py`) | `runs/<MODEL>/<ROUND>/<FRAMEWORK>/job_settings.py` |
| step 8, `dft/03`, `dft/04` | none: VASP reads the `INCAR`, `KPOINTS`, `POSCAR` in the job folder |
| `mace_ft/01` | none: MACE reads the `config.yaml` in the job folder |

- A script never writes over a `job_settings.py`. A job that is submitted
  again (`--resume`, or after you deleted `job.id`) keeps its file.
- To run one job again with another value, change the value in its
  `job_settings.py`. To get the values of the settings files as they are now,
  delete the file.
- When a script keeps a file that is not equal to the settings files now, it
  prints a line with the names.
- A stopped job of step 0, 9 or 11 with no `job_settings.py` gets a new one
  only after you answer `yes` to a question.
- A dry run (`SUBMIT = False`) writes `job.sh` but no `job_settings.py`.
- A job with no `job_settings.py` stops at once with an error.
- The SLURM values, the modules and the paths of `scripts/machine.py` are in
  `job.sh`, not in `job_settings.py`. A script writes `job.sh` again at each
  submit.
- The file freezes the values, not the code: a job runs the worker,
  `scripts/layout.py` and `pyntaz/` of the checkout as they are when it starts.

### Per step

| step | settings | notes |
|---|---|---|
| 0 framework | `FRAMEWORK_CELL`, `SUPERCELL_MIN_LENGTH`, `BIDENTATE_MAX_SPAN`, `CELL_RELAX_VASP_CHANGES`, `CELL_RELAX_RUNS`, `CELL_RELAX_SLURM_TIME` | `"iza"` or `"relaxed"` cell for each framework; supercell edge (Å); longest O–O that counts as a site pair; the relax job of a `"relaxed"` framework |
| 1 TS guesses | `TS_MAX_SPAN`, `TS_TORSION_STEPS`, `TS_ROLL_STEPS`, `TS_SPAN_TOLERANCE`, `TS_SITE_SCALE_RANGE`, `TS_BOND_STRETCH`, `TS_CLEARANCE_MIN` | sweep size and how strictly a guess must fit its O–O pair |
| 2 dedup | `TS_RMSD_THRESHOLD`, `TS_KEEP_PER_DIRECTION` | ~0.8 Å merges a 60° tail rotation, ~2 Å also merges C=C swaps; `1` keeps one guess per pair and direction |
| 3 harmonic | `TS_HARMONIC_REACTIONS`, `TS_HARMONIC_STATES`, `TS_HARMONIC_MODES`, `TS_HARMONIC_K`, `TS_HARMONIC_FRAMEWORK_RADIUS`, `TS_HARMONIC_STEPS`, `TS_HARMONIC_MAX_CYCLES`, `TS_HARMONIC_FREE_STEPS`, `TS_HARMONIC_BOND_CUTOFF` | `TS_HARMONIC_MODES` sets, per state, which bonds get springs and their target (r_i + r_j) × `mult` |
| 4 Sella | `TS_SELLA_REACTIONS`, `TS_SELLA_STARTS`, `TS_SELLA_FMAX`, `TS_SELLA_STEPS`, `TS_SELLA_INTERNAL`, `TS_SELLA_FREE_RADIUS`, `TS_SELLA_IMAG_CUTOFF`, `TS_SELLA_MODE_MIN` | the last two decide the verdict: imaginary modes below the cutoff are noise; the one real mode must stretch a reacting bond by at least `MODE_MIN` |

The step 1 values are passed explicitly and some differ from the keyword
defaults in `pyntaz/ts_graph.py`, so change them here, not there.

### Common adjustments

| situation | change |
|---|---|
| run only some reactions in steps 3–4 | `TS_HARMONIC_REACTIONS` / `TS_SELLA_REACTIONS`, e.g. `[0, 3]` |
| too many TS guesses | two Al: `SITE_RULE = "cross"` (new run dir); raise `TS_RMSD_THRESHOLD`; `TS_KEEP_PER_DIRECTION = 1`; lower `TS_TORSION_STEPS` |
| a reaction gives zero guesses | raise `TS_SPAN_TOLERANCE`, lower `TS_BOND_STRETCH` (long stretched bonds make the X–X span too wide), or widen `TS_SITE_SCALE_RANGE` |
| endpoints end `not_converged` | raise `TS_HARMONIC_FREE_STEPS` |
| Sella ends `not_converged` | raise `TS_SELLA_STEPS`, or try `TS_SELLA_INTERNAL = True` |
| only one Sella start | `TS_SELLA_STARTS = ("harmonic",)` |
| switch to a new MACE model | `MACE_MODEL`; rename `TS_harmonic/` and `TS_sella/` first to keep the old results |

Steps 3 and 4 skip anything that already has a result. To redo them with
new settings, rename or delete `TS_harmonic/` / `TS_sella/` (or the
affected guess folders) and rerun.

### DFT and fine-tuning

| file | settings to know |
|---|---|
| `dft/dft_settings.py` | `COLLECT_STARTS`, `COLLECT_VERDICTS`, `COLLECT_MAX_FRAMES`, `COLLECT_MIN_DISP` (which Sella frames go to DFT); `SP_VASP` (RPBE-D3(BJ), 400 eV, Γ-point); `SP_LANES` (jobs running at once); `ATOM_ELEMENTS` (isolated atoms for E0s); `TRAIN_SPLIT_BY`, `TRAIN_VALID_FRACTION`, `TRAIN_TEST_FRACTION`, `TRAIN_HOLDOUT_REACTIONS`, `TRAIN_SEED` |
| `mace_ft/ft_settings.py` | `FT_NAME` (output folder; a new name gives a second run side by side); `FT_ENERGY_WEIGHT`, `FT_FORCES_WEIGHT`; `FT_STAGE_TWO` and its weights; `FT_EPOCHS`; `FT_NUM_SAMPLES_PT` (Materials Project replay size); `FT_SLURM_PARTITION` |

Each has its own dry-run switch: `COLLECT_WRITE`, `SP_SUBMIT`,
`ATOM_SUBMIT`, `FT_SUBMIT`.

---

## DFT single points (`dft/`)

Settings live in `dft/dft_settings.py`: RPBE-D3(BJ), 400 eV, Γ-point, with
PBE POTCARs. Every script has a dry-run switch (`COLLECT_WRITE`,
`SP_SUBMIT`, `ATOM_SUBMIT`).

```bash
python dft/01_collect_configs.py       # frames from every finished Sella run -> DFT_sp/
python dft/02_submit_sp.py             # one VASP single point per frame (SP_LANES running at once)
python dft/03_isolated_atoms.py        # isolated-atom energies, the E0s MACE needs
python dft/04_build_training_set.py    # finished OUTCARs -> train / valid / test extxyz
python analysis/plot_mace_dft_energy.py   # optional: how far MACE is from DFT
```

- `01` keeps the end points of each `sella.traj` plus frames that moved at
  least `COLLECT_MIN_DISP` (at most `COLLECT_MAX_FRAMES` per run), from every
  verdict: failed searches are training data too. MACE energies and forces
  are stored as `mace_energy` / `mace_forces`, never as the reference labels.
- `02` and `03` report each folder as done, in the queue, failed or
  submitted; rerun them to check progress.
- `04` writes `REF_energy` / `REF_forces`, drops unconverged SCFs and
  broken geometries, and splits by config or by whole Sella run
  (`TRAIN_SPLIT_BY`), within each reaction. Run it after `03` has finished
  so the isolated atoms go into `train.extxyz`; it is safe to rerun as more
  single points finish.

---

## MACE fine-tuning (`mace_ft/`)

```bash
python mace_ft/01_train.py             # FT_SUBMIT = False: config.yaml + job.sh only
```

Multihead replay fine-tuning of `FT_FOUNDATION` (the original
`mace-mpa-0-medium`, every round) on `DFT_sp/training/`, which `dft/04` builds
from every round's DFT data: the DFT data becomes its own head and
`FT_NUM_SAMPLES_PT` Materials Project structures are replayed alongside, so
the model keeps its general chemistry. One GPU job on
`FT_SLURM_PARTITION`; everything lands in `runs/<run>/MACE_ft/<FT_NAME>/`
(`ft_<ROUND>_e1f10`), including `*_cpu.model` files for the CPU pipeline.

### Rounds

Sampling (steps 3–6) → DFT (`dft/`) → fine-tune (`mace_ft/`) repeats, each
round with the model the previous round produced. `ROUND` in
`scripts/settings.py` names the round everywhere: `dft/01` writes configs to
`DFT_sp/<ROUND>/<source>/`, `scripts/archive_round.py` moves `TS_harmonic/`,
`TS_sella/` and `NEB/` to `runs/<run>/<ROUND>/`, and `mace_ft` trains into
`MACE_ft/ft_<ROUND>_e1f10/`. `DFT_sp/` is never moved: every round's single
points stay there and go into the next training set.

To close a round and start the next one:

```bash
python dft/01_collect_configs.py       # all sources; already-collected folders are skipped
python dft/02_submit_sp.py             # ... wait for the single points
python dft/04_build_training_set.py
python mace_ft/01_train.py             # ... wait for the GPU job
cp runs/<run>/MACE_ft/ft_<ROUND>_e1f10/ft_<ROUND>_e1f10_cpu.model models/<new name>.model
python scripts/archive_round.py        # dry run, then MOVE = True
```

then in `scripts/settings.py` set `ROUND` to the next name and `MACE_MODEL`
to the new file, and rerun steps 3–6. `TS_unique/` (steps 1–2) stays: the
guesses do not depend on the model.

---

## reaction.yaml

Each reaction gives reactant and product as RMG adjacency lists over the
same labelled atoms. `X` atoms are framework oxygen sites, bonded to
whatever sits on that oxygen (the acid proton, an alkoxide carbon). Starred labels
(`*1`, `*2`, ...) mark the atoms that change bonds.

```yaml
- index: 0
  reactant: |
    1 *1 C u0 p0 c0 {2,D} {3,S} {4,S}
    ...
    7 *3 H u0 p0 c0 {8,S}
    8 *4 X u0 p0 c0 {7,S}
    9 *5 X u0 p0 c0
  product: |
    ...
  reaction: C=C + [H][Pt] <=> CC[Pt]
  reaction_family: Surface_Protonation
```

The current set follows ethylene through dimerization, β-H elimination,
reprotonation and methyl shift (reactions 0–6).

---

## `archive/openmm/` (reference)

The self-contained test bed where the TS refinement was developed before it
moved into steps 3–4 (`pyntaz/harmonic_relax.py`, `pyntaz/ts_sella.py`).
It builds one guess per reaction on one O pair and runs the staged MACE
relax and Sella on it, with settings at the top of each script.
`02_openmm_restrain.py` is the earlier spring-only relax in OpenMM. Use the
main pipeline for real runs.

---

## Tests

Each test runs as a plain script and prints PASS/FAIL:

```bash
python tests/test_adjlist.py
python tests/test_framework_sites.py
python tests/test_beta_h_elim.py
python tests/test_methyl_shift.py
```

To check that a code change didn't alter any numbers, run the old and new
code into two run directories and compare them file by file:

```bash
python analysis/compare_runs.py runs/old runs/new
```

---

## Machine settings

Machine-specific values in `scripts/settings.py` can be overridden without
editing, through environment variables:

| variable | default |
|---|---|
| `PYNTAZ_PYTHON` | `~/.conda/envs/pyntaz-slim/bin/python` |
| `PYNTAZ_MODEL` | `models/mace-mpa0-ft-MOR_T4-e1f10.model` |
| `PYNTAZ_SLURM_ACCOUNT` | `ark245grp` |
| `PYNTAZ_SLURM_PARTITION` | `high` |

The DFT and fine-tuning stages keep their machine values (VASP module,
POTCAR path, GPU partition, `mace_run_train` path) in `dft/dft_settings.py`
and `mace_ft/ft_settings.py`.