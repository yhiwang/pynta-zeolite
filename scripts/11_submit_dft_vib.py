#!/usr/bin/env python
"""Step 11 -- one DFT vibration job per TS that step 10 collected: the atoms
in "vib" of ts_info.json vibrate, the adsorbate and the seated oxygens (see
scripts/dft_vib_one.py).

    python scripts/11_submit_dft_vib.py            # submit new ones, report the rest
    python scripts/11_submit_dft_vib.py --resume   # ... and resubmit the stopped ones

Which TSs: every row of DFT_TS/ts_collected.csv (all sites of the framework)
with a quasi_irc/start.xyz (step 10 writes it: the MACE NEB TS). Rerun step
10 first if step 7 collected new TSs. With F = runs/<MODEL>/<ROUND>/<FRAMEWORK>
and T = F/DFT_TS/<site>/<i>_rxn/pair_<k>/<stem>:

    T/quasi_irc/vib/job.sh            runs dft_vib_one.py
    T/quasi_irc/vib/job_settings.py   the settings of this job: the worker reads
                                      them from here, not from the settings files
    T/quasi_irc/vib/job.id            the SLURM id; step 10 never rewrites a TS with it
    ... and the worker's displacements/, displacements.0.traj, mode.xyz, vasp/,
    result.json there

Every collected TS reports one of:

    done          result.json written (verdict, frequencies)
    in the queue  job.id present, the job is in squeue
    stopped       job.id present, job gone, no result.json: the time limit, a
                  single point that did not reach EDIFF, or a node failure
                  (look at job.err and sacct)
                  -> --resume submits it again and it continues from the
                     displacements it finished
    submitted     new, sbatch accepted it (would submit: settings.SUBMIT = False)

job_settings.py (scripts/frozen_settings.py) holds what the worker reads:
DFT_VIB_DELTA, DFT_VIB_IMAG_CUTOFF, DFT_VIB_VASP_CHANGES, DFT_VIB_KEEP_WAVECAR,
SP_VASP, DFT_DEVICE and GPU_VASP_CHANGES, as they are in scripts/settings.py and
dft/dft_settings.py when a new job is submitted. After that an edit of the
settings files does not change the job. This script never writes over a
job_settings.py: --resume keeps it, so a job continues with the values it
started with. To run a stopped job again with another value (nelm, for
example), change the value in its job_settings.py, then --resume. A line under
the job tells when a kept file is not equal to the settings files now. A
stopped job with no job_settings.py (submitted before this rule, or the file
was deleted) gets a new one from the settings files, but only after you answer
yes to a question; with no, nothing is submitted.

VASP binary, ranks and memory come from dft/dft_settings.py, and the module,
launch, POTCARs, account and partition from scripts/machine.py, as in step 9;
they go into job.sh, which is written again at every submit. DFT_DEVICE picks
the CPU or the GPU build of VASP in the same way (a one-GPU job, with
GPU_VASP_CHANGES added); job.sh takes it from the job_settings.py of the job,
so the job script and the worker agree. Disk: each running job
keeps a WAVECAR in vasp/. job.sh deletes the big VASP files
(layout.DFT_VIB_BULKY) after every exit, finished or failed, unless
DFT_VIB_KEEP_WAVECAR; a job killed at the time limit keeps them for --resume.
With DFT_VIB_LANES = N the jobs share N names and carry
--dependency=singleton: all can be queued at once while at most N run (None:
no limit). Jobs carry --no-requeue: after a node failure SLURM does not start
a job again by itself (the first copy can still be running in the same
folder); --resume submits it again.

settings.SUBMIT = False writes job.sh but no job_settings.py, and submits
nothing (dry run). Each job runs scripts/dft_vib_one.py from this checkout, so
keep it where it is until the jobs have started.
"""

import csv
import json
import os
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

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dft_vib_one.py")
WORKER_NAME = os.path.basename(WORKER)
SOURCES = {"settings": settings, "dft_settings": ds}     # what job_settings.py is written from
SCRIPT = "scripts/" + os.path.basename(__file__)
RESUME_FLAG = "--resume"
REQUIRED_SETTINGS = ("DFT_VIB_DELTA", "DFT_VIB_IMAG_CUTOFF", "DFT_VIB_VASP_CHANGES",
                     "DFT_VIB_KEEP_WAVECAR", "DFT_VIB_LANES", "DFT_VIB_SLURM_TIME")
REQUIRED_LAYOUT = ("DFT_TS", "QUASI_IRC_DIR", "DFT_VIB_DIR", "DFT_VIB_CACHE", "DFT_VIB_VASP",
                   "DFT_VIB_MODE", "DFT_VIB_BULKY", "TS_COLLECT_CSV", "TS_COLLECT_INFO")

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
status=$?
%(cleanup)s
exit $status
"""


def check_setup():
    """Stop before touching anything when a setting, layout name or path is missing."""
    missing = ["settings." + n for n in REQUIRED_SETTINGS if not hasattr(settings, n)]
    missing += ["layout." + n for n in REQUIRED_LAYOUT if not hasattr(layout, n)]
    if missing:
        sys.exit("missing: %s\nadd them first (see the docstring of dft_vib_one.py "
                 "and this script)" % ", ".join(missing))
    for name, path in (("PYTHON", machine.PYTHON), ("WORKER", WORKER),
                       ("VASP_PP_PATH/potpaw_PBE",
                        os.path.join(machine.VASP_PP_PATH, "potpaw_PBE"))):
        if not os.path.exists(path):
            sys.exit("%s does not exist: %s" % (name, path))
    frozen_settings.current(WORKER_NAME, SOURCES)     # stops when the worker would miss a setting


def parse_args(argv):
    unknown = [a for a in argv if a != RESUME_FLAG]
    if unknown:
        sys.exit("unknown argument(s): %s   (the only option is %s)"
                 % (" ".join(unknown), RESUME_FLAG))
    return RESUME_FLAG in argv


def job_script(name, job, lane=None):
    """``job`` holds DFT_DEVICE and DFT_VIB_KEEP_WAVECAR of this job (its
    job_settings.py), so job.sh and the worker use the same two values. With a
    ``lane`` the job is named dv_lane<NN> and waits for the previous
    job of that name (--dependency=singleton): at most DFT_VIB_LANES run at
    once. Unless DFT_VIB_KEEP_WAVECAR, the job deletes the big VASP files when
    the worker exits, finished or failed."""
    if lane is not None:
        name = "dv_lane%02d" % lane
    if job.DFT_DEVICE == "gpu":     # one GPU, one MPI rank, threads on the CPUs of the job
        header = machine.sbatch_header(machine.GPU_CPUS, machine.GPU_MEMORY,
                                       settings.DFT_VIB_SLURM_TIME, name=name, gpu=True)
        setup, launch = machine.VASP_GPU_SETUP, machine.VASP_GPU_LAUNCH
        threads = "export OMP_NUM_THREADS=%s" % machine.VASP_GPU_THREADS
    else:
        header = machine.sbatch_header(machine.VASP_CPUS_PER_RANK, ds.SP_SLURM_MEMORY,
                                       settings.DFT_VIB_SLURM_TIME, name=name,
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
                           "start": os.path.join(os.pardir, layout.TS_START),
                           "cleanup": "" if job.DFT_VIB_KEEP_WAVECAR else
                           "# the big VASP files, after every exit\nrm -f %s" % " ".join(
                               os.path.join(layout.DFT_VIB_VASP, n)
                               for n in layout.DFT_VIB_BULKY)}


def job_name(row):
    """dv_R1_T2_p02 -- short enough for squeue."""
    return "dv_R%s_%s_p%s" % (row["reaction"], row["site"], row["pair"].split("_")[-1])


def queued_ids():
    """SLURM ids of this user's jobs, or None when squeue is unavailable."""
    try:
        out = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return {line.strip() for line in out.splitlines() if line.strip()}


def job_state(job_dir, in_queue):
    """(state, SLURM id) of one job folder: "done" (result.json), "new" (no
    job.id), "in the queue", or "stopped" (job.id, the job is gone, no
    result.json). Without squeue (in_queue None) a job with an id counts as in
    the queue."""
    if os.path.isfile(os.path.join(job_dir, layout.TS_SELLA_RESULT)):
        return "done", None
    id_path = os.path.join(job_dir, layout.JOB_ID)
    if not os.path.isfile(id_path):
        return "new", None
    with open(id_path) as handle:
        job_id = handle.read().strip()
    if in_queue is None or job_id in in_queue:
        return "in the queue", job_id
    return "stopped", job_id


def prepare(job_dir, row, lane=None):
    """job_settings.py and job.sh in job_dir; the start (../start.xyz) is step
    10's and never changes here. A job_settings.py that is there is kept; a
    new one is written only when this run submits (not in a dry run). Returns
    the names in which a kept file is not equal to the settings files now
    (None: no kept file)."""
    os.makedirs(job_dir, exist_ok=True)
    kept = frozen_settings.prepare(job_dir, WORKER_NAME, SOURCES, SCRIPT, settings.SUBMIT)
    job = frozen_settings.values_for(job_dir, WORKER_NAME, SOURCES)
    with open(os.path.join(job_dir, layout.JOB_SCRIPT), "w") as handle:
        handle.write(job_script(job_name(row), job, lane))
    return kept


def submit(job_dir):
    out = subprocess.run(["sbatch", layout.JOB_SCRIPT], cwd=job_dir,
                         capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit("sbatch failed in %s:\n%s" % (job_dir, out.stderr))
    job_id = out.stdout.strip().split()[-1]
    with open(os.path.join(job_dir, layout.JOB_ID), "w") as handle:
        handle.write(job_id + "\n")
    return job_id


def describe(result):
    return "%-13s imaginary %s  (%d atoms vibrate)" % (
        result["verdict"], "  ".join("%.0fi" % f for f in result["imaginary"]) or "none",
        result["n_vibrating"])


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
    lanes = settings.DFT_VIB_LANES
    n_new = 0
    n_other = 0                     # jobs that keep a job_settings.py with other values
    n_collected = 0
    by_reaction = defaultdict(list)
    for row in rows:
        start = os.path.join(dft_ts, row["id"], layout.QUASI_IRC_DIR, layout.TS_START)
        if os.path.isfile(start):
            by_reaction[int(row["reaction"])].append(row)
            n_collected += 1

    def folder(row):
        return os.path.join(dft_ts, row["id"], layout.QUASI_IRC_DIR, layout.DFT_VIB_DIR)

    # a stopped job continues from its displacements: it gets a new
    # job_settings.py only after a yes, asked once, before anything is submitted
    if resume and settings.SUBMIT:
        no_file = [row["id"] for index in sorted(by_reaction) for row in by_reaction[index]
                   if job_state(folder(row), in_queue)[0] == "stopped"
                   and not frozen_settings.exists(folder(row))]
        if no_file and not frozen_settings.confirm_new(no_file, WORKER_NAME):
            sys.exit("nothing submitted")

    for index in sorted(by_reaction):
        print("R%-3d %s" % (index, by_reaction[index][0]["reaction_name"]))
        for row in by_reaction[index]:
            job_dir = folder(row)
            label = "%-58s" % row["id"]
            state, job_id = job_state(job_dir, in_queue)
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
            kept = prepare(job_dir, row, None if not lanes else n_new % lanes)
            n_new += 1
            word = "resubmitted" if again else "submitted"
            if settings.SUBMIT:
                job_id = submit(job_dir)
                status[word] += 1
                print("  %-13s %s  job %s" % (word, label, job_id))
            else:
                plain = word.replace("ted", "")          # submit / resubmit
                status["would " + plain] += 1
                print("  would %-8s %s" % (plain, label))
            if kept:
                n_other += 1
                print("  %-13s %s" % ("", frozen_settings.kept_note(kept)))

    print("\n%d TSs collected by step 10 (%d rows of %s without quasi_irc/%s)"
          % (n_collected, len(rows) - n_collected, layout.TS_COLLECT_CSV, layout.TS_START))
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