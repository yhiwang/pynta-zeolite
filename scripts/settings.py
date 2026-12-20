"""What this run is and how every step is tuned. Edit here, not in the
step scripts: which model, framework and Al sites, which reactions, the
sweep sizes and thresholds, and the machine the jobs run on.

The values below equal the defaults inside ``pyntaz``; the scripts pass
them explicitly so a change here always takes effect.
"""

import os
import sys

from _common import REPO
import layout

# --------------------------------------------------------------------------
# the machine: the name of a block in scripts/machine.py
# --------------------------------------------------------------------------

MACHINE = "perlmutter"

# --------------------------------------------------------------------------
# the run: every site gets its own run directory,
# runs/<MODEL>/<ROUND>/<FRAMEWORK>/<site> (layout.run_dirs), and steps 0-6
# loop over every site of FRAMEWORK. Change MODEL or FRAMEWORK for the next
# submission; the results land in a new folder and nothing has to be moved.
# --------------------------------------------------------------------------

# every model: its file in models/ for each round (a *file*: a bare model
# name makes MACE try to download it, which fails on a compute node without
# internet), the head of a multi-head model (None = the model's own), and
# whether D3 dispersion is added on top. D3 is for foundation models only: a
# model fine-tuned on the RPBE-D3 data already holds the dispersion.
MODELS = {
    "mpa0": {"round0": {"file": "mace-mpa-0-medium.model", "head": None, "d3": True}},
    "omat0": {"round0": {"file": "mace-omat-0-medium.model", "head": None, "d3": True}},
    "mh1": {"round0": {"file": "mace-mh-1.model", "head": "omat_pbe", "d3": True}},
    "FT2_MOR_mpa0": {"round0": {"file": "FT2_MOR_mpa0.model", "head": None, "d3": False}},
}
MODEL = "mpa0"         # the current model: edit this line per submission

# every framework and its sites: T labels ("T4") for a single Al, or pair
# names from the table step 0 prints ("T2-T4_5.65") for two Al
FRAMEWORKS = {
    "MOR": ["T1", "T2", "T3", "T4"],
    "MFI": ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10", "T11", "T12"],
}
FRAMEWORK = "MOR"      # the current framework: edit this line per submission

# the cell of every framework, used by step 0:
#   "iza"      the cell and the positions of data/<CODE>.cif, as they are
#   "relaxed"  the cell and the positions of a DFT relax of the pure-silica
#              supercell: one job for each framework, in runs/DFT_cell/<FRAMEWORK>/,
#              for every model, round and site. Step 0 submits the job; run
#              step 0 again when the job is done (CELL_RELAX_* below)
FRAMEWORK_CELL = {
    "MOR": "iza",          # the MOR runs are on the IZA cell: do not change
    "MFI": "relaxed",
}

ROUND = "round2"       # the sampling -> DFT -> fine-tune round
PIPELINE_MODEL = 1     # round1 and later: the model that runs the steps (models/model_<k>.model in the round folder)
REACTIONS = "reaction.yaml"


# the run for one command, with no edit of this file:
#   PYNTAZ_JOB_FRAMEWORK=MFI python scripts/03_submit_harmonic.py
# (a submitted job does not use these: it reads the job_settings.py of its job folder)
MODEL = os.environ.get("PYNTAZ_JOB_MODEL_NAME", MODEL)
ROUND = os.environ.get("PYNTAZ_JOB_ROUND", ROUND)
FRAMEWORK = os.environ.get("PYNTAZ_JOB_FRAMEWORK", FRAMEWORK)

if MODEL not in MODELS:
    sys.exit("settings.py: no MODELS entry for MODEL = %r" % MODEL)
if not (ROUND.startswith("round") and ROUND[5:].isdigit()):
    sys.exit("settings.py: ROUND = %r is not round0, round1, ..." % ROUND)
ROUNDS = ["round%d" % number for number in range(int(ROUND[5:]) + 1)]   # this round and the earlier ones
if FRAMEWORK not in FRAMEWORKS:
    sys.exit("settings.py: no FRAMEWORKS entry for FRAMEWORK = %r" % FRAMEWORK)
if FRAMEWORK_CELL.get(FRAMEWORK) not in ("iza", "relaxed"):
    sys.exit('settings.py: FRAMEWORK_CELL[%r] must be "iza" or "relaxed"' % FRAMEWORK)
CODE = FRAMEWORK                # the zeolite code, as the step scripts call it
SITES = FRAMEWORKS[FRAMEWORK]
CELL = FRAMEWORK_CELL[FRAMEWORK]

# --------------------------------------------------------------------------
# step 0: framework and sites
# --------------------------------------------------------------------------

SUPERCELL_MIN_LENGTH = 12.0     # A, repeat the unit cell until every edge is at least this
BIDENTATE_MAX_SPAN = 3.5        # A, longest O-O distance that counts as a site pair

# which oxygens are sites when the framework has two Al (a single Al is the
# same either way). Recorded in framework.json, so every later step follows it.
#   "cross"  only pairs with one O on each Al (the O-Si-O bridges) and their
#            oxygens -- the same-Al chemistry is left to that Al's single run
#   "all"    every first-shell O of both Al and every pair within the span,
#            for single-T reactions followed by double-T ones in one framework
SITE_RULE = "all"

# the relax job of a "relaxed" framework (FRAMEWORK_CELL): VASP's own relax of
# the pure-silica supercell, started by step 0 (scripts/relax_cell_one.py; the
# SUBMIT switch below; DFT_DEVICE, module, POTCARs, account, partition, cores
# and memory as in step 9). The values follow the PoTS paper (arXiv 2504.08986):
# PBE with D3, 600 eV, Gamma only, 1e-6 eV, forces below 0.01 eV/A, and the
# positions, the cell shape and the cell volume all move
CELL_RELAX_VASP_CHANGES = dict(   # on top of SP_VASP in dft/dft_settings.py
    xc="pbe",                   # PBE as in PoTS; remove this line for the RPBE of SP_VASP.
                                # ivdw = 12 of SP_VASP stays: D3(BJ) (PoTS does not give the damping)
    encut=600,                  # eV. A volume change needs more than the 400 eV of SP_VASP
                                # (Pulay stress); the VASP wiki asks for 1.3 x ENMAX = 520 at least
    prec="Accurate",            # a finer FFT grid, for the stress
    isif=3,                     # the positions, the cell shape and the cell volume move
    ibrion=2,                   # conjugate gradient
    nsw=200,                    # ionic steps at most in one VASP run
    ediffg=-0.01,               # eV/A, a VASP run stops when every force is below this
    isym=2,                     # VASP keeps the symmetry of the cell (SP_VASP has 0), so the
                                # angles that the space group fixes do not move
)
CELL_RELAX_RUNS = 3             # VASP runs in sequence, each from the structure of the run
                                # before: VASP keeps the plane-wave basis of its start cell
                                # during a run, so one run alone does not give the final cell
CELL_RELAX_SLURM_TIME = "24:00:00"   # a job that runs out continues: see scripts/00_build_framework.py

# --------------------------------------------------------------------------
# shared by the job steps: the dry-run switch (steps 0, 3, 4, 6, 9 and 11),
# the MACE model and the memory of a MACE job (steps 3, 4 and 6)
# --------------------------------------------------------------------------

SUBMIT = True                   # False: write job dirs + job.sh only (dry run)

D3_DAMPING = "bj"               # D3(BJ), as ivdw = 12 in the VASP runs
D3_XC = "pbe"                   # D3 parameters of the functional the model reproduces

# the model of MODEL and ROUND. A submit script writes these three values into
# the job_settings.py of each job (scripts/frozen_settings.py), so a queued job
# keeps the model it was submitted with even after MODEL is changed for the
# next submission. The PYNTAZ_JOB_* variables can still be set by hand
if ROUND == "round0":
    _model = dict(MODELS[MODEL]["round0"])
    _model["file"] = os.path.join(REPO, "models", _model["file"])
else:
    _model = {"file": os.path.join(REPO, layout.round_model(MODEL, ROUND, FRAMEWORK, PIPELINE_MODEL)),
              "head": None, "d3": False}
MACE_MODEL = os.environ.get("PYNTAZ_JOB_MODEL", _model["file"])
MACE_HEAD = os.environ.get("PYNTAZ_JOB_HEAD", _model["head"] or "") or None
MACE_D3 = os.environ.get("PYNTAZ_JOB_D3", "1" if _model["d3"] else "0") == "1"

SLURM_MEMORY = "16G"

# --------------------------------------------------------------------------
# step 1: TS guesses from the reaction graph
# --------------------------------------------------------------------------

TS_MAX_SPAN = 3.5               # A, O-O pairs further apart than this are not tried
                                # (which pairs: the SITE_RULE saved with the framework)
TS_TORSION_STEPS = 6           # steps over 360 deg for every free torsion
TS_ROLL_STEPS = 24              # steps over 360 deg about the O-O axis
TS_SPAN_TOLERANCE = 0.4         # A, |fitted X-X span - d(O-O)| allowed
TS_SITE_SCALE_RANGE = (1.0, 1.2, 0.1)   # X-atom bond scale tried: start, stop, step
TS_BOND_STRETCH = {"form": 1.2, "break": 1.2}   # length factors for changing bonds
TS_CLEARANCE_MIN = 1.5          # A, a guess whose best roll clears less is not written

# --------------------------------------------------------------------------
# step 2: filtering the TS guesses
# --------------------------------------------------------------------------

TS_RMSD_THRESHOLD = 2.0         # A, guesses closer than this (adsorbate RMSD, same
                                # pair and direction) are one guess; the roomiest
                                # member stands for the cluster. ~0.8 merges a 60 deg
                                # tail rotation, ~2 would also merge the C=C swaps
TS_KEEP_PER_DIRECTION = None    # cap on clusters kept per pair and direction, or
                                # None for no cap; 1 keeps only the roomiest guess
                                # of flip0 and of flip1

# --------------------------------------------------------------------------
# step 3: harmonic pre-relax of the TS guesses (one SLURM job per guess;
# SUBMIT, MACE_MODEL and memory from the shared block above; PYTHON, account
# and partition from machine.py)
# --------------------------------------------------------------------------

TS_HARMONIC_REACTIONS = None    # None: every reaction in TS_unique; or e.g. [0, 3]
TS_HARMONIC_STATES = ("ts", "initial", "final")   # one job per guess and state; drop any
TS_HARMONIC_MODES = {           # per state: which bonds get springs, spring target
                                # (r_i + r_j) x mult (r = covalent radius), and whether
                                # a spring-free relax follows; "order" bonds never get one
    "ts":      {"springs": ("form", "break"), "mult": {"form": 1.2, "break": 1.2},
                "free_relax": False},
    "initial": {"springs": ("break",), "mult": {"form": 1.0, "break": 1.0},
                "free_relax": True},
    "final":   {"springs": ("form",), "mult": {"form": 1.0, "break": 1.0},
                "free_relax": True},
}
TS_HARMONIC_FREE_STEPS = 300    # BFGS cap of the spring-free relax (initial / final)
TS_HARMONIC_BOND_CUTOFF = 1.25  # bonded if r < (r_i + r_j) x this, for the endpoint check
TS_HARMONIC_K = 30.0            # eV/A^2, spring constant
TS_HARMONIC_FRAMEWORK_RADIUS = 4.0   # A, framework atoms this close to the adsorbate
                                # relax in the framework stage; use the same free
                                # region in the saddle search after this
TS_HARMONIC_STEPS = {"framework": 100, "spectators": 20, "reacting": 100}  # BFGS cap per stage
TS_HARMONIC_MAX_CYCLES = 3      # framework -> spectators -> reacting cycles at most
TS_HARMONIC_E_TOL = 0.01        # eV, stop cycling when a cycle changes E by less
TS_HARMONIC_FMAX = 0.05         # eV/A, per stage
TS_HARMONIC_SLURM_CORES = 4
TS_HARMONIC_SLURM_TIME = "01:00:00"

# --------------------------------------------------------------------------
# step 4: Sella saddle search on the TS guesses (one SLURM job per guess and
# start; SUBMIT, MACE_MODEL and memory from the shared block above; PYTHON,
# account and partition from machine.py)
# --------------------------------------------------------------------------

TS_SELLA_REACTIONS = None       # None: every reaction in TS_harmonic; or e.g. [0, 3]
TS_SELLA_STARTS = ("harmonic",)   # "harmonic": step 3's ts_harmonic.xyz,
                                # "raw": the unrelaxed step 1 guess; drop one to skip it
TS_SELLA_FMAX = 0.05            # eV/A, converged when every free atom is below this
TS_SELLA_STEPS = 300            # Sella steps at most
TS_SELLA_INTERNAL = False       # Sella internal coordinates; try True if Cartesian stalls
TS_SELLA_FREE_RADIUS = TS_HARMONIC_FRAMEWORK_RADIUS   # A, the same region step 3 relaxed
TS_SELLA_VIB_DELTA = 0.01       # A, finite-difference step of the frequency check
TS_SELLA_IMAG_CUTOFF = 50.0     # cm-1, smaller imaginary modes count as noise
TS_SELLA_MODE_MIN = 0.2         # the one imaginary mode must stretch a reacting bond by
                                # at least this (unit mode) for the verdict "ts"
TS_SELLA_SLURM_CORES = 4
TS_SELLA_SLURM_TIME = "03:00:00"

# --------------------------------------------------------------------------
# step 5: the starting band for the NEB (built on the login node, next to
# initial.xyz / ts.xyz / final.xyz in NEB/.../<stem>/)
# --------------------------------------------------------------------------

NEB_IMAGES_BEFORE = 10           # images between the initial state and the TS
NEB_IMAGES_AFTER = 10            # images between the TS and the final state
                                # (band = IS + before + TS + after + FS)
NEB_INTERPOLATION = "idpp"      # "idpp" or "linear", for each half-band
NEB_FREE_RADIUS = TS_HARMONIC_FRAMEWORK_RADIUS   # A, framework atoms this close to
                                # the adsorbate in IS, TS or FS move in the NEB
# changing any of the four above rebuilds the band of every guess whose NEB
# has not been submitted yet; bands with a job.id or a result are left alone

# step 5 as a job (scripts/05_submit_collect_neb.py): one job per MODEL and FRAMEWORK
NEB_COLLECT_SLURM_CORES = 1
NEB_COLLECT_SLURM_MEMORY = "8G"
NEB_COLLECT_SLURM_TIME = "02:00:00"

# --------------------------------------------------------------------------
# step 6: climbing-image NEB with MACE (one SLURM job per guess; SUBMIT,
# MACE_MODEL and memory from the shared block above; PYTHON, account and
# partition from machine.py)
# --------------------------------------------------------------------------

NEB_REACTIONS = None            # None: every reaction in NEB/; or e.g. [0, 3]
NEB_MAX_PER_REACTION = None     # submit only the N lowest-barrier guesses of each
                                # reaction (Ea_fwd from step 5), or None for all
NEB_RELAX_ENDPOINTS = True      # relax IS and FS once more with the band's free atoms
                                # and this model before the NEB (to NEB_FMAX)
NEB_SPRING = 0.1                # eV/A^2, spring constant between images
NEB_METHOD = "improvedtangent"  # ASE NEB tangent
NEB_FMAX_ROUGH = 0.25            # eV/A, first stage: band without climbing
NEB_STEPS_ROUGH = 300
NEB_CLIMB = True                # second stage: climbing image
NEB_FMAX = 0.05                 # eV/A, converged when the climbing band is below this
NEB_STEPS = 1000
NEB_TS_RMSD = 0.25               # A, adsorbate RMSD below which the highest image
                                # counts as the Sella TS (verdict "connected")
NEB_TS_BOND = 0.25              # A, every reacting bond at the top must also be this close
                                # to its Sella TS length (verdict "connected")
NEB_MIN_DEPTH = 0.05            # eV, an interior image this far below both
                                # neighbours is an intermediate minimum
NEB_SLURM_CORES = 4
NEB_SLURM_TIME = "48:00:00"

# --------------------------------------------------------------------------
# step 7: collect the NEB TSs (with their initial and final state) of every
# site of FRAMEWORK for DFT, into runs/<MODEL>/<ROUND>/<FRAMEWORK>/DFT_TS/
# (login node, submits nothing)
# --------------------------------------------------------------------------

TS_COLLECT_VERDICTS = ("connected", "different_ts")   # neb_result.json verdicts of a good band
TS_COLLECT_SELECT = "best_each_site"   # which good bands are collected:
                                #   "all"                every good band
                                #   "best_each_site"     the best band of each reaction on each
                                #                        site: the lowest TS energy (E_TS)
                                #   "best_of_all_sites"  the best band of each reaction from all
                                #                        the sites: of the best_each_site bands, the
                                #                        lowest Ea_fwd (E_TS - E_IS of the same band)
TS_COLLECT_REACTIONS = None     # None: every reaction in NEB/; or e.g. [0, 3]
TS_DUPLICATE_RMSD = 0.1         # A, adsorbate RMSD below which two TSs of a reaction ...
TS_DUPLICATE_ENERGY = 0.02      # eV, ... and energy gap below which they are the same TS

# --------------------------------------------------------------------------
# step 8: DFT single points on the structures step 7 collected, at the MACE
# geometries (one SLURM job per structure, in <TS folder>/sp/<state>/). The
# VASP values, DFT_DEVICE, SP_SUBMIT, SP_LIMIT, SP_LANES and the SLURM values
# are those of dft/03 in dft/dft_settings.py, so the energies match the
# training data
# --------------------------------------------------------------------------

TS_SP_STATES = ("initial", "ts", "final")   # which structures of each collected TS

# --------------------------------------------------------------------------
# step 9: DFT Sella on the TSs step 7 collected (one SLURM job per TS, in
# <TS folder>/dft_sella/; VASP settings, DFT_DEVICE, module, POTCARs, account,
# partition, cores and memory from dft/dft_settings.py and machine.py, so the
# energies match the training data)
# --------------------------------------------------------------------------

DFT_SELLA_FMAX = 0.05           # eV/A, converged when every free atom is below this
DFT_SELLA_STEPS = 200           # Sella steps at most, all resumed parts together
DFT_SELLA_INTERNAL = TS_SELLA_INTERNAL
DFT_SELLA_OPTIONS = dict(       # Sella keywords for the DFT search only; {}: Sella's defaults
    rho_inc=1.5,                # the trust radius grows when the real energy change is within a
                                # factor 1.5 of the predicted one. Sella's default 1.035 (within
                                # 3.5 %) is almost never met with DFT noise, so the radius only shrinks
    eta=5e-3,                   # A, the length of the move for Sella's finite-difference Hessian.
                                # With the default 1e-4 the force change is below the DFT force noise
)
DFT_SELLA_VASP_CHANGES = dict(lwave=True)   # on top of SP_VASP: reuse WAVECAR each step
DFT_SELLA_KEEP_WAVECAR = False  # delete WAVECAR and other bulky VASP files once converged
DFT_SELLA_LANES = 8             # at most this many running at once (None: no limit)
DFT_SELLA_SLURM_TIME = "24:00:00"   # a job that runs out continues with --resume

# --------------------------------------------------------------------------
# step 10: copy the MACE NEB TSs step 7 collected into quasi_irc/ (login node,
# submits nothing; no settings). Step 9 is not used by steps 10 and 11
# step 11: DFT vibrations at those TSs: the atoms in "vib" of ts_info.json
# vibrate, the adsorbate and the seated oxygens (one SLURM job per TS;
# DFT_DEVICE, module, POTCARs, account, partition, cores and memory as in
# step 9)
# --------------------------------------------------------------------------

DFT_VIB_DELTA = 0.02            # A, finite-difference step (as in the lab's IBRION=5 runs)
DFT_VIB_IMAG_CUTOFF = TS_SELLA_IMAG_CUTOFF   # cm-1, smaller imaginary modes count as noise
DFT_VIB_VASP_CHANGES = dict(lwave=True)   # on top of SP_VASP: each displacement starts
                                # from the last WAVECAR
DFT_VIB_KEEP_WAVECAR = False    # False: job.sh deletes WAVECAR and the other big VASP files
                                # after every job, finished or failed (not after a time-out)
DFT_VIB_LANES = None            # at most this many running at once (None: no limit)
DFT_VIB_SLURM_TIME = "06:00:00"   # a job that runs out continues with --resume

# --------------------------------------------------------------------------
# step 12: DFT quasi-IRC of the TSs with a step 11 result. The TS is pushed
# along the first mode of step 11 to both sides and each side is relaxed
# (two SLURM jobs per TS, in quasi_irc/irc/forward/ and quasi_irc/irc/reverse/;
# DFT_DEVICE, module, POTCARs, account, partition, cores and memory as in
# step 9)
# --------------------------------------------------------------------------

DFT_IRC_VERDICTS = ("first_order", "higher_order")   # step 11 verdicts that get an IRC
                                # (a "minimum" has no mode to push along)
DFT_IRC_MODE_MIN = TS_SELLA_MODE_MIN   # the first mode must stretch a reacting bond by at
                                # least this (mode of unit length), as in step 4; a TS
                                # below it gets no IRC
DFT_IRC_PUSH = 0.2              # A, the push along the mode: the atom that moves most moves
                                # this far, every other atom less, in proportion
DFT_IRC_FMAX = 0.05             # eV/A, converged when every free atom is below this
DFT_IRC_STEPS = 300             # BFGS steps at most, all resumed parts together
DFT_IRC_VASP_CHANGES = dict(lwave=True)   # on top of SP_VASP: reuse WAVECAR each step
DFT_IRC_KEEP_WAVECAR = False    # False: job.sh deletes WAVECAR and the other big VASP files
                                # after every job, finished or failed (not after a time-out)
DFT_IRC_LANES = 8               # at most this many running at once (None: no limit)
DFT_IRC_SLURM_TIME = "12:00:00"   # a job that runs out continues with --resume
