#!/usr/bin/env python
"""Step 9 -- one DFT Sella saddle search per TS that step 7 collected,
starting from the MACE TS (see scripts/dft_sella_one.py).

    python scripts/09_submit_dft_sella.py            # submit new ones, report the rest
    python scripts/09_submit_dft_sella.py --resume   # ... and resubmit the stopped ones

Which TSs: every row of DFT_TS/ts_collected.csv (step 7 does the choosing),
all sites of the framework. Rerun step 7 first if new NEBs finished. With
F = runs/<MODEL>/<ROUND>/<FRAMEWORK> and T = F/DFT_TS/<site>/<i>_rxn/pair_<k>/<stem>:

    T/job.id                      the SLURM id; step 7 never rewrites this folder
    T/dft_sella/start.xyz         copy of ts.xyz
    T/dft_sella/ts_info.json      copy
    T/dft_sella/job.sh            runs dft_sella_one.py
    T/dft_sella/job_settings.py   the settings of this job: the worker reads them
                                  from here, not from the settings files
    ... and the worker's sella.traj, sella.log, ts_dft.xyz, vasp/, result.json there

The search runs in dft_sella/ and the single points of step 8 in sp/, so the
two steps can run at the same time.

Every selected TS reports one of:

    done          result.json written (converged or not_converged, steps, energies)
    in the queue  job.id present, the job is in squeue
    stopped       job.id present, job gone, no result.json: usually the time limit
                  -> --resume submits it again and it continues from sella.traj
                     (look at job.err first if it stopped after a few minutes)
    submitted     new, sbatch accepted it (would submit: settings.SUBMIT = False)

A search that ended not_converged (DFT_SELLA_STEPS used up) has a result;
to continue it, raise DFT_SELLA_STEPS in the job_settings.py of that job,
delete dft_sella/result.json and rerun with --resume.

job_settings.py (scripts/frozen_settings.py) holds what the worker reads:
DFT_SELLA_FMAX, DFT_SELLA_STEPS, DFT_SELLA_INTERNAL, DFT_SELLA_OPTIONS,
DFT_SELLA_VASP_CHANGES, DFT_SELLA_KEEP_WAVECAR, SP_VASP, DFT_DEVICE and
GPU_VASP_CHANGES, as they are in scripts/settings.py and dft/dft_settings.py
when a new job is submitted. After that an edit of the settings files does
not change the job. This script never writes over a job_settings.py: --resume
keeps it, so a search continues with the values it started with. To run a
stopped job again with another value, change the value in its
job_settings.py, then --resume. A line under the job tells when a kept file
is not equal to the settings files now. A stopped job with no job_settings.py
(submitted before this rule, or the file was deleted) gets a new one from the
settings files, but only after you answer yes to a question; with no, nothing
is submitted.

SP_VASP is the one dft/03 uses, so the DFT TS energies are on the same footing
as the training data. VASP binary, ranks and memory come from
dft/dft_settings.py, and the module, launch, POTCARs, account and partition
from scripts/machine.py; they go into job.sh, which is written again at every
submit. DFT_DEVICE picks the CPU or the GPU build of VASP, as in dft/03: with
"gpu" the job is a one-GPU job (GPU_CPUS, GPU_MEMORY, VASP_GPU_* of
machine.py) and GPU_VASP_CHANGES is added to the VASP settings; job.sh takes
DFT_DEVICE from the job_settings.py of the job, so the job script and the
worker agree. Disk: each running
job keeps a WAVECAR (a few hundred MB) in vasp/ until it converges, so with
DFT_SELLA_LANES = N the jobs share N names and carry --dependency=singleton:
all can be queued at once while at most N run (None: no limit).

settings.SUBMIT = False writes job.sh but no job_settings.py, and submits
nothing (dry run). Each job runs scripts/dft_sella_one.py from this checkout,
so keep it where it is until the jobs have started.
"""

import csv
import json
import os
import shutil
import subprocess
import sys
from collections import Counter, defaultdict

import _common  # noqa: F401
import frozen_settings
import layout
import machine
import settings

sys.path.insert(0, os.path.join(_common.REPO, "dft"))
import dft_settings as ds  # noqa: E402

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dft_sella_one.py")
WORKER_NAME = os.path.basename(WORKER)
SOURCES = {"settings": settings, "dft_settings": ds}     # what job_settings.py is written from
SCRIPT = "scripts/" + os.path.basename(__file__)
RESUME_FLAG = "--resume"
REQUIRED_SETTINGS = ("DFT_SELLA_FMAX", "DFT_SELLA_STEPS", "DFT_SELLA_INTERNAL",
                     "DFT_SELLA_OPTIONS", "DFT_SELLA_VASP_CHANGES", "DFT_SELLA_KEEP_WAVECAR",
                     "DFT_SELLA_LANES", "DFT_SELLA_SLURM_TIME")
REQUIRED_LAYOUT = ("DFT_TS", "DFT_SELLA_DIR", "DFT_SELLA_STRUCTURE", "DFT_SELLA_VASP",
                   "TS_COLLECT_CSV", "TS_COLLECT_INFO", "TS_COLLECT_STATES")

JOB_TEMPLATE = """#!/bin/bash
%(header)s
#SBATCH --no-requeue
%(dependency)s
%(setup)s
%(threads)s
export PYTHONPATH=%(repo)s:$PYTHONPATH
export VASP_PP_PATH=%(pp)s
export ASE_VASP_COMMAND="%(launch)s %(binary)s"
cd "$SLURM_SUBMIT_DIR"

# the env python directly: `conda activate` fails silently in batch jobs
%(python)s %(worker)s %(start)s
"""


def check_setup():
    """Stop before touching anything when a setting, layout name or path is missing."""
    missing = ["settings." + n for n in REQUIRED_SETTINGS if not hasattr(settings, n)]
    missing += ["layout." + n for n in REQUIRED_LAYOUT if not hasattr(layout, n)]
    if missing:
        sys.exit("missing: %s\nadd them first (see the docstring of dft_sella_one.py "
                 "and this script)" % ", ".join(missing))
    for name, path in (("PYTHON", machine.PYTHON), ("WORKER", WORKER),
                       ("VASP_PP_PATH/potpaw_PBE",
                        os.path.join(machine.VASP_PP_PATH, "potpaw_PBE"))):
        if not os.path.exists(path):
            sys.exit("%s does not exist: %s" % (name, path))
    frozen_settings.current(WORKER_NAME, SOURCES)     # stops when the worker would miss a setting
    check_sella_options()


def check_sella_options():
    """Stop when DFT_SELLA_OPTIONS has a keyword that the installed Sella does
    not take: such a job would wait in the queue and then stop at once."""
    if not settings.DFT_SELLA_OPTIONS:
        return
    try:
        import inspect
        from sella import Sella
    except ImportError:
        print("note: sella cannot be imported here, DFT_SELLA_OPTIONS is not checked")
        return
    known = inspect.signature(Sella.__init__).parameters
    unknown = [key for key in settings.DFT_SELLA_OPTIONS if key not in known]
    if unknown:
        sys.exit("settings.DFT_SELLA_OPTIONS: this Sella does not take %s"
                 % ", ".join(unknown))


def parse_args(argv):
    unknown = [a for a in argv if a != RESUME_FLAG]
    if unknown:
        sys.exit("unknown argument(s): %s   (the only option is %s)"
                 % (" ".join(unknown), RESUME_FLAG))
    return RESUME_FLAG in argv


def job_script(name, job, lane=None):
    """``job`` holds DFT_DEVICE of this job (its job_settings.py), so job.sh
    and the worker use the same build of VASP. With a ``lane`` the job is named
    ds_lane<NN> and waits for the previous
    job of that name (--dependency=singleton): at most DFT_SELLA_LANES run at
    once, which caps the WAVECARs on disk."""
    if lane is not None:
        name = "ds_lane%02d" % lane
    if job.DFT_DEVICE == "gpu":     # one GPU, one MPI rank, threads on the CPUs of the job
        header = machine.sbatch_header(machine.GPU_CPUS, machine.GPU_MEMORY,
                                       settings.DFT_SELLA_SLURM_TIME, name=name, gpu=True)
        setup, launch = machine.VASP_GPU_SETUP, machine.VASP_GPU_LAUNCH
        threads = "export OMP_NUM_THREADS=%s" % machine.VASP_GPU_THREADS
    else:
        header = machine.sbatch_header(machine.VASP_CPUS_PER_RANK, ds.SP_SLURM_MEMORY,
                                       settings.DFT_SELLA_SLURM_TIME, name=name,
                                       tasks=ds.SP_SLURM_TASKS)
        setup, launch = machine.VASP_SETUP, machine.VASP_LAUNCH
        threads = "export OMP_NUM_THREADS=1\nexport MKL_NUM_THREADS=1"
    return JOB_TEMPLATE % {"header": header,
                           "dependency": "" if lane is None
                           else "#SBATCH --dependency=singleton\n",
                           "setup": "\n".join(setup), "threads": threads,
                           "launch": launch, "binary": ds.VASP_BINARY,
                           "pp": machine.VASP_PP_PATH, "repo": _common.REPO,
                           "python": machine.PYTHON, "worker": WORKER,
                           "start": layout.TS_START}


def job_name(row):
    """ds_R1_T2_p02 -- short enough for squeue."""
    return "ds_R%s_%s_p%s" % (row["reaction"], row["site"], row["pair"].split("_")[-1])


def queued_ids():
    """SLURM ids of this user's jobs, or None when squeue is unavailable."""
    try:
        out = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return {line.strip() for line in out.splitlines() if line.strip()}


def job_state(ts_dir, job_dir, in_queue):
    """(state, SLURM id) of one TS: "done" (result.json), "new" (no job.id),
    "in the queue", or "stopped" (job.id, the job is gone, no result.json).
    Without squeue (in_queue None) a job with an id counts as in the queue."""
    if os.path.isfile(os.path.join(job_dir, layout.TS_SELLA_RESULT)):
        return "done", None
    id_path = os.path.join(ts_dir, layout.JOB_ID)
    if not os.path.isfile(id_path):
        return "new", None
    with open(id_path) as handle:
        job_id = handle.read().strip()
    if in_queue is None or job_id in in_queue:
        return "in the queue", job_id
    return "stopped", job_id


def prepare(ts_dir, job_dir, row, lane=None):
    """start.xyz, ts_info.json, job_settings.py and job.sh in job_dir; an
    existing start.xyz is kept, so a resumed job never gets a new start. A
    job_settings.py that is there is kept too; a new one is written only when
    this run submits (not in a dry run). Returns the names in which a kept
    file is not equal to the settings files now (None: no kept file)."""
    os.makedirs(job_dir, exist_ok=True)
    start = os.path.join(job_dir, layout.TS_START)
    if not os.path.isfile(start):
        shutil.copy2(os.path.join(ts_dir, layout.TS_COLLECT_STATES["ts"]), start)
    shutil.copy2(os.path.join(ts_dir, layout.TS_COLLECT_INFO),
                 os.path.join(job_dir, layout.TS_COLLECT_INFO))
    kept = frozen_settings.prepare(job_dir, WORKER_NAME, SOURCES, SCRIPT, settings.SUBMIT)
    job = frozen_settings.values_for(job_dir, WORKER_NAME, SOURCES)
    with open(os.path.join(job_dir, layout.JOB_SCRIPT), "w") as handle:
        handle.write(job_script(job_name(row), job, lane))
    return kept


def submit(ts_dir, job_dir):
    out = subprocess.run(["sbatch", layout.JOB_SCRIPT], cwd=job_dir,
                         capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit("sbatch failed in %s:\n%s" % (job_dir, out.stderr))
    job_id = out.stdout.strip().split()[-1]
    with open(os.path.join(ts_dir, layout.JOB_ID), "w") as handle:
        handle.write(job_id + "\n")
    return job_id


def describe(result):
    return "%-13s %3d steps  fmax %.3f  E %.4f  moved %.2f A" % (
        result["verdict"], result["n_steps"], result["fmax"], result["energy"],
        result["max_displacement"])


def main():
    resume = parse_args(sys.argv[1:])
    check_setup()
    dft_ts = os.path.join(layout.framework_dir(settings.MODEL, settings.ROUND,
                                               settings.FRAMEWORK), layout.DFT_TS)
    table = os.path.join(dft_ts, layout.TS_COLLECT_CSV)
    if not os.path.isfile(table):
        sys.exit("%s not found -- run scripts/07_collect_ts.py first" % table)
    with open(table) as handle:
        rows = list(csv.DictReader(handle))
    in_queue = queued_ids()
    if resume and in_queue is None:
        print("squeue unavailable: cannot tell stopped from queued, nothing is resumed")

    status = Counter()
    lanes = settings.DFT_SELLA_LANES
    n_new = 0
    n_other = 0                     # jobs that keep a job_settings.py with other values
    by_reaction = defaultdict(list)
    for row in rows:
        by_reaction[int(row["reaction"])].append(row)

    def folders(row):
        ts_dir = os.path.join(dft_ts, row["id"])
        return ts_dir, os.path.join(ts_dir, layout.DFT_SELLA_DIR)

    # a stopped search continues from its last step: it gets a new
    # job_settings.py only after a yes, asked once, before anything is submitted
    if resume and settings.SUBMIT:
        no_file = [row["id"] for index in sorted(by_reaction) for row in by_reaction[index]
                   if job_state(*folders(row), in_queue)[0] == "stopped"
                   and not frozen_settings.exists(folders(row)[1])]
        if no_file and not frozen_settings.confirm_new(no_file, WORKER_NAME):
            sys.exit("nothing submitted")

    for index in sorted(by_reaction):
        print("R%-3d %s" % (index, by_reaction[index][0]["reaction_name"]))
        for row in by_reaction[index]:
            ts_dir, job_dir = folders(row)
            label = "%-58s dE %.2f" % (row["id"], float(row["dE_ts_min"]))
            state, job_id = job_state(ts_dir, job_dir, in_queue)
            if state == "done":
                with open(os.path.join(job_dir, layout.TS_SELLA_RESULT)) as handle:
                    result = json.load(handle)
                status["done"] += 1
                print("  done          %s  %s" % (label, describe(result)))
                continue
            if state == "in the queue":
                status["in the queue"] += 1
                print("  in the queue  %s  job %s" % (label, job_id))
                continue
            if state == "stopped" and not resume:
                status["stopped"] += 1
                print("  stopped       %s  job %s (rerun with %s)"
                      % (label, job_id, RESUME_FLAG))
                continue
            again = state == "stopped"
            kept = prepare(ts_dir, job_dir, row, None if not lanes else n_new % lanes)
            n_new += 1
            word = "resubmitted" if again else "submitted"
            if settings.SUBMIT:
                job_id = submit(ts_dir, job_dir)
                status[word] += 1
                print("  %-13s %s  job %s" % (word, label, job_id))
            else:
                plain = word.replace("ted", "")          # submit / resubmit
                status["would " + plain] += 1
                print("  would %-8s %s" % (plain, label))
            if kept:
                n_other += 1
                print("  %-13s %s" % ("", frozen_settings.kept_note(kept)))

    print("\n%d TSs picked" % len(rows))
    print(", ".join("%s %d" % item for item in sorted(status.items())))
    if status["stopped"]:
        print("%d stopped: check one job.err, then rerun with %s" % (status["stopped"], RESUME_FLAG))
    if n_other:
        print("%d job(s) keep a %s that is not equal to the settings files now: "
              "see the lines above" % (n_other, frozen_settings.FILENAME))
    if not settings.SUBMIT:
        print("dry run: job.sh written, no %s, nothing submitted (settings.SUBMIT = False)"
              % frozen_settings.FILENAME)


if __name__ == "__main__":
    main()