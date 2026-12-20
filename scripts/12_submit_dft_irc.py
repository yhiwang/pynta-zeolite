#!/usr/bin/env python
"""Step 12 -- DFT quasi-IRC: two jobs per TS with a step 11 result, one for
each side of the first mode (see scripts/dft_irc_one.py).

    python scripts/12_submit_dft_irc.py            # submit new ones, report the rest
    python scripts/12_submit_dft_irc.py --resume   # ... and resubmit the stopped ones

Which TSs: every row of DFT_TS/ts_collected.csv (all sites of the framework)
with a quasi_irc/vib/result.json (step 11), when

    - its step 11 verdict is in DFT_IRC_VERDICTS (first_order and
      higher_order; a minimum has no mode to push along), and
    - its first mode stretches a reacting bond by DFT_IRC_MODE_MIN or more
      (mode_bond_stretches of the step 11 result, mode of unit length; the
      rule of step 4)

Every other TS gets no job and reports "no IRC" with the reason. There is no
other filter: duplicates get their jobs too. With
F = runs/<MODEL>/<ROUND>/<FRAMEWORK>, T = F/DFT_TS/<site>/<i>_rxn/pair_<k>/<stem>
and <side> = forward (the push toward the final state) or reverse:

    T/quasi_irc/irc/<side>/job.sh            runs dft_irc_one.py
    T/quasi_irc/irc/<side>/job_settings.py   the settings of this job: the worker
                                             reads them from here, not from the
                                             settings files
    T/quasi_irc/irc/<side>/job.id            the SLURM id
    ... and the worker's relax.traj, relax.log, progress.json, end.xyz, vasp/,
    result.json there

Every TS reports one line. With both sides done, the line starts with the
verdict for the TS (pyntaz.quasi_irc.verdict):

    connected      one end is the initial state, the other the final state
    same_side      the two ends are the same state: start.xyz is not on the
                   DFT barrier between them, or the push was too small
    other_state    an end is neither the initial nor the final state
    not_converged  a relax stopped before DFT_IRC_FMAX (DFT_IRC_STEPS used up)

Until then the line starts with "pending" and gives each side as one of:

    done          result.json written (state, steps)
    in the queue  job.id present, the job is in squeue
    stopped       job.id present, job gone, no result.json: the time limit, a
                  single point that did not reach EDIFF, or a node failure
                  (look at job.err and sacct)
                  -> --resume submits it again and it continues from the
                     last step
    submitted     new, sbatch accepted it (would submit: settings.SUBMIT = False)

A relax that ended not converged has a result; to continue it, raise
DFT_IRC_STEPS in the job_settings.py of that job, delete its result.json and
rerun with --resume.

job_settings.py (scripts/frozen_settings.py) holds what the worker reads:
DFT_IRC_PUSH, DFT_IRC_FMAX, DFT_IRC_STEPS, DFT_IRC_VASP_CHANGES,
DFT_IRC_KEEP_WAVECAR, TS_HARMONIC_BOND_CUTOFF, SP_VASP, DFT_DEVICE and
GPU_VASP_CHANGES, as they are in scripts/settings.py and dft/dft_settings.py
when a new job is submitted. After that an edit of the settings files does
not change the job. This script never writes over a job_settings.py:
--resume keeps it, so a job continues with the values it started with. To run
a stopped job again with another value (nelm, for example), change the value
in its job_settings.py, then --resume. A line under the TS tells when a kept
file is not equal to the settings files now. A stopped job with no
job_settings.py (the file was deleted) gets a new one from the settings
files, but only after you answer yes to a question; with no, nothing is
submitted. DFT_IRC_VERDICTS and DFT_IRC_MODE_MIN are read here and not by the
worker: they only say which TSs get jobs.

VASP binary, ranks and memory come from dft/dft_settings.py, and the module,
launch, POTCARs, account and partition from scripts/machine.py, as in steps 9
and 11; they go into job.sh, which is written again at every submit.
DFT_DEVICE picks the CPU or the GPU build of VASP in the same way; job.sh
takes it from the job_settings.py of the job, so the job script and the
worker agree. Disk: each running job keeps a WAVECAR in vasp/. job.sh deletes
the big VASP files (layout.DFT_IRC_BULKY) after every exit, finished or
failed, unless DFT_IRC_KEEP_WAVECAR; a job killed at the time limit keeps
them for --resume. With DFT_IRC_LANES = N the jobs share N names and carry
--dependency=singleton: all can be queued at once while at most N run (None:
no limit). Jobs carry --no-requeue: after a node failure SLURM does not start
a job again by itself; --resume submits it again.

settings.SUBMIT = False writes job.sh but no job_settings.py, and submits
nothing (dry run). Each job runs scripts/dft_irc_one.py from this checkout, so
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
from pyntaz.quasi_irc import verdict

sys.path.insert(0, os.path.join(_common.REPO, "dft"))
import dft_settings as ds  # noqa: E402

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dft_irc_one.py")
WORKER_NAME = os.path.basename(WORKER)
SOURCES = {"settings": settings, "dft_settings": ds}     # what job_settings.py is written from
SCRIPT = "scripts/" + os.path.basename(__file__)
RESUME_FLAG = "--resume"
WITH_MODE = ("first_order", "higher_order")     # the step 11 verdicts with an imaginary mode
REQUIRED_SETTINGS = ("DFT_IRC_VERDICTS", "DFT_IRC_MODE_MIN", "DFT_IRC_PUSH", "DFT_IRC_FMAX",
                     "DFT_IRC_STEPS", "DFT_IRC_VASP_CHANGES", "DFT_IRC_KEEP_WAVECAR",
                     "DFT_IRC_LANES", "DFT_IRC_SLURM_TIME")
REQUIRED_LAYOUT = ("DFT_TS", "QUASI_IRC_DIR", "DFT_VIB_DIR", "DFT_VIB_MODE", "DFT_IRC_DIR",
                   "DFT_IRC_SIDES", "DFT_IRC_TRAJECTORY", "DFT_IRC_LOG", "DFT_IRC_PROGRESS",
                   "DFT_IRC_STRUCTURE", "DFT_IRC_VASP", "DFT_IRC_BULKY", "TS_COLLECT_CSV",
                   "TS_COLLECT_INFO", "TS_START")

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
%(python)s %(worker)s %(start)s %(side)s
status=$?
%(cleanup)s
exit $status
"""


def check_setup():
    """Stop before touching anything when a setting, layout name or path is missing."""
    missing = ["settings." + n for n in REQUIRED_SETTINGS if not hasattr(settings, n)]
    missing += ["layout." + n for n in REQUIRED_LAYOUT if not hasattr(layout, n)]
    if missing:
        sys.exit("missing: %s\nadd them first (see the docstring of dft_irc_one.py "
                 "and this script)" % ", ".join(missing))
    no_mode = [v for v in settings.DFT_IRC_VERDICTS if v not in WITH_MODE]
    if no_mode:
        sys.exit("settings.DFT_IRC_VERDICTS: %s cannot get an IRC (use %s)"
                 % (", ".join(no_mode), ", ".join(WITH_MODE)))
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


def job_script(name, side, job, lane=None):
    """``job`` holds DFT_DEVICE and DFT_IRC_KEEP_WAVECAR of this job (its
    job_settings.py), so job.sh and the worker use the same two values. With a
    ``lane`` the job is named di_lane<NN> and waits for the previous job of
    that name (--dependency=singleton): at most DFT_IRC_LANES run at once.
    Unless DFT_IRC_KEEP_WAVECAR, the job deletes the big VASP files when the
    worker exits, finished or failed."""
    if lane is not None:
        name = "di_lane%02d" % lane
    if job.DFT_DEVICE == "gpu":     # one GPU, one MPI rank, threads on the CPUs of the job
        header = machine.sbatch_header(machine.GPU_CPUS, machine.GPU_MEMORY,
                                       settings.DFT_IRC_SLURM_TIME, name=name, gpu=True)
        setup, launch = machine.VASP_GPU_SETUP, machine.VASP_GPU_LAUNCH
        threads = "export OMP_NUM_THREADS=%s" % machine.VASP_GPU_THREADS
    else:
        header = machine.sbatch_header(machine.VASP_CPUS_PER_RANK, ds.SP_SLURM_MEMORY,
                                       settings.DFT_IRC_SLURM_TIME, name=name,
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
                           "start": os.path.join(os.pardir, os.pardir, layout.TS_START),
                           "side": side,
                           "cleanup": "" if job.DFT_IRC_KEEP_WAVECAR else
                           "# the big VASP files, after every exit\nrm -f %s" % " ".join(
                               os.path.join(layout.DFT_IRC_VASP, n)
                               for n in layout.DFT_IRC_BULKY)}


def job_name(row, side):
    """di_R1_T2_p02_f -- short enough for squeue (f: forward, r: reverse)."""
    return "di_R%s_%s_p%s_%s" % (row["reaction"], row["site"], row["pair"].split("_")[-1],
                                 side[0])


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


def no_irc(vib_dir):
    """Why the TS with the step 11 folder ``vib_dir`` gets no IRC, or None
    when it gets one."""
    path = os.path.join(vib_dir, layout.TS_SELLA_RESULT)
    if not os.path.isfile(path):
        return "no step 11 result"
    with open(path) as handle:
        result = json.load(handle)
    if result["verdict"] not in settings.DFT_IRC_VERDICTS:
        return "step 11 verdict %s" % result["verdict"]
    stretches = [abs(bond["stretch"]) for bond in result.get("mode_bond_stretches") or []]
    largest = max(stretches) if stretches else 0.0
    if largest < settings.DFT_IRC_MODE_MIN:
        return "wrong mode: largest stretch %.2f, limit %.2f" % (largest,
                                                                 settings.DFT_IRC_MODE_MIN)
    return None


def prepare(job_dir, row, side, lane=None):
    """job_settings.py and job.sh in job_dir; the start (../../start.xyz) is
    step 10's and never changes here. A job_settings.py that is there is
    kept; a new one is written only when this run submits (not in a dry run).
    Returns the names in which a kept file is not equal to the settings files
    now (None: no kept file)."""
    os.makedirs(job_dir, exist_ok=True)
    kept = frozen_settings.prepare(job_dir, WORKER_NAME, SOURCES, SCRIPT, settings.SUBMIT)
    job = frozen_settings.values_for(job_dir, WORKER_NAME, SOURCES)
    with open(os.path.join(job_dir, layout.JOB_SCRIPT), "w") as handle:
        handle.write(job_script(job_name(row, side), side, job, lane))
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
    return "%s, %d steps%s" % (result["state"], result["n_steps"],
                               "" if result["converged"] else ", NOT converged")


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

    lanes = settings.DFT_IRC_LANES
    n_new = 0
    n_other = 0                     # jobs that keep a job_settings.py with other values
    ts_status = Counter()           # one word per TS
    job_status = Counter()          # one word per job
    reasons = Counter()             # why a TS gets no IRC
    by_reaction = defaultdict(list)
    for row in rows:
        by_reaction[int(row["reaction"])].append(row)

    def quasi_irc(row):
        return os.path.join(dft_ts, row["id"], layout.QUASI_IRC_DIR)

    def folder(row, side):
        return os.path.join(quasi_irc(row), layout.DFT_IRC_DIR, side)

    skipped = {row["id"]: no_irc(os.path.join(quasi_irc(row), layout.DFT_VIB_DIR))
               for row in rows}

    # a stopped relax continues from its last step: it gets a new
    # job_settings.py only after a yes, asked once, before anything is submitted
    if resume and settings.SUBMIT:
        no_file = [os.path.join(row["id"], side)
                   for index in sorted(by_reaction) for row in by_reaction[index]
                   if skipped[row["id"]] is None for side in layout.DFT_IRC_SIDES
                   if job_state(folder(row, side), in_queue)[0] == "stopped"
                   and not frozen_settings.exists(folder(row, side))]
        if no_file and not frozen_settings.confirm_new(no_file, WORKER_NAME):
            sys.exit("nothing submitted")

    for index in sorted(by_reaction):
        print("R%-3d %s" % (index, by_reaction[index][0]["reaction_name"]))
        for row in by_reaction[index]:
            label = "%-58s" % row["id"]
            if skipped[row["id"]] is not None:
                ts_status["no IRC"] += 1
                reasons[skipped[row["id"]].split(":")[0]] += 1
                old = [side for side in layout.DFT_IRC_SIDES
                       if job_state(folder(row, side), in_queue)[0] != "new"]
                print("  %-14s %s  %s%s" % ("no IRC", label, skipped[row["id"]],
                                            "  (it has %s job folders from before)"
                                            % " and ".join(old) if old else ""))
                continue
            results, texts, notes = {}, [], []
            for side in layout.DFT_IRC_SIDES:
                job_dir = folder(row, side)
                state, job_id = job_state(job_dir, in_queue)
                if state == "done":
                    with open(os.path.join(job_dir, layout.TS_SELLA_RESULT)) as handle:
                        results[side] = json.load(handle)
                    job_status["done"] += 1
                    texts.append("%s: %s" % (side, describe(results[side])))
                    continue
                if state == "in the queue":
                    job_status["in the queue"] += 1
                    texts.append("%s: in the queue, job %s" % (side, job_id))
                    continue
                if state == "stopped" and not resume:
                    job_status["stopped"] += 1
                    texts.append("%s: stopped, job %s (rerun with %s)"
                                 % (side, job_id, RESUME_FLAG))
                    continue
                again = state == "stopped"
                kept = prepare(job_dir, row, side, None if not lanes else n_new % lanes)
                n_new += 1
                word = "resubmitted" if again else "submitted"
                if settings.SUBMIT:
                    job_id = submit(job_dir)
                    job_status[word] += 1
                    texts.append("%s: %s, job %s" % (side, word, job_id))
                else:
                    plain = word.replace("ted", "")          # submit / resubmit
                    job_status["would " + plain] += 1
                    texts.append("%s: would %s" % (side, plain))
                if kept:
                    n_other += 1
                    notes.append("%s: %s" % (side, frozen_settings.kept_note(kept)))
            if len(results) == len(layout.DFT_IRC_SIDES):
                word = verdict(*(results[side] for side in layout.DFT_IRC_SIDES))
            else:
                word = "pending"
            ts_status[word] += 1
            print("  %-14s %s  %s" % (word, label, "   ".join(texts)))
            for note in notes:
                print("  %-14s %s" % ("", note))

    n_irc = len(rows) - ts_status["no IRC"]
    print("\n%d rows in %s: %d TSs get an IRC, %d get none%s"
          % (len(rows), layout.TS_COLLECT_CSV, n_irc, ts_status["no IRC"],
             " (%s)" % ", ".join("%s %d" % item for item in sorted(reasons.items()))
             if reasons else ""))
    words = sorted(item for item in ts_status.items() if item[0] != "no IRC")
    if words:
        print("TSs:  " + ", ".join("%s %d" % item for item in words))
    if job_status:
        print("jobs: " + ", ".join("%s %d" % item for item in sorted(job_status.items())))
    if job_status["stopped"]:
        print("%d stopped: check one job.err, then rerun with %s"
              % (job_status["stopped"], RESUME_FLAG))
    if n_other:
        print("%d job(s) keep a %s that is not equal to the settings files now: "
              "see the lines above" % (n_other, frozen_settings.FILENAME))
    if not settings.SUBMIT:
        print("dry run: job.sh written, no %s, nothing submitted (settings.SUBMIT = False)"
              % frozen_settings.FILENAME)


if __name__ == "__main__":
    main()
