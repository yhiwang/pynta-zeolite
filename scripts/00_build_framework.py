#!/usr/bin/env python
"""Step 0 -- build the bare framework of every site and save it into the
site's run directory. For a framework with a relaxed cell, submit the relax
of its pure-silica supercell first.

    python scripts/00_build_framework.py

Set FRAMEWORK in settings.py; its sites come from FRAMEWORKS. Each site is
one T label ("T4") for a single Al or a pair name from the printed table
("T2-T4_5.65") for two Al; each gets its own run directory
(layout.run_dirs). With
two Al, SITE_RULE decides whether only the cross pairs (one O on each Al,
the O-Si-O bridges) and their oxygens become sites ("cross") or every
first-shell O and pair does ("all"). Writes <RUN_DIR>/bare.xyz,
framework.json (which records the rule) and <CODE>_pairs.json; every later
step reads the framework from there.

FRAMEWORK_CELL in settings.py gives the cell of the framework:

    "iza"      the cell and the positions of data/<CODE>.cif, as they are.
               Nothing is submitted.
    "relaxed"  the cell and the positions of a DFT relax of the pure-silica
               supercell (before the Al swap). There is one relax for each
               framework, in C = runs/DFT_cell/<FRAMEWORK>/, for every model,
               round and site. This script then does one of:

        submitted     no relax yet: writes C/start.xyz (the IZA supercell),
                      C/job_settings.py (the settings of the job) and C/job.sh,
                      submits it (C/job.id) and stops. The job runs
                      scripts/relax_cell_one.py. settings.SUBMIT = False
                      writes start.xyz and job.sh, no job_settings.py, and
                      submits nothing (would submit)
        in the queue  C/job.id is there and the job is in squeue: stops.
                      Run this script again when the job is done
        stopped       C/job.id is there, the job is gone and there is no
                      C/result.json: usually the time limit; look at C/job.err.
                      Delete C/job.id and run this script again: the new job
                      continues from the last structure VASP wrote, with the
                      C/job_settings.py that is there
        done          C/result.json is there: prints the cell before and after
                      (look at the change before you use it), then builds
                      every site on C/relaxed.xyz, as for "iza". A relax that
                      did not converge stops here with what to do

The VASP values of the relax are SP_VASP of dft/dft_settings.py plus
CELL_RELAX_VASP_CHANGES of settings.py; DFT_DEVICE picks the CPU or the GPU
build, and the module, launch, POTCARs, account and partition come from
scripts/machine.py, as in step 9. The job runs scripts/relax_cell_one.py
from this checkout, so keep it where it is until the job has started.

C/job_settings.py (scripts/frozen_settings.py) holds what the worker reads:
FRAMEWORK, CELL_RELAX_VASP_CHANGES, CELL_RELAX_RUNS, SP_VASP, DFT_DEVICE and
GPU_VASP_CHANGES, as they are in the settings files when the job is
submitted. After that an edit of the settings files does not change the job.
This script never writes over a job_settings.py: a relax that continues keeps
it, so every VASP run of one relax has the same values. To change a value
(CELL_RELAX_RUNS, for example), change it in C/job_settings.py. A line tells
when the kept file is not equal to the settings files now. A relax with VASP
results and no job_settings.py (submitted before this rule, or the file was
deleted) gets a new one from the settings files, but only after you answer yes
to a question; with no, nothing is submitted.

The relax belongs to the supercell: if SUPERCELL_MIN_LENGTH changes the
repeats, the atoms no longer match C/relaxed.xyz and this script stops.
"""

import json
import os
import subprocess
import sys

import _common  # noqa: F401
import frozen_settings
import layout
import settings
from pyntaz.framework import bare_supercell, build_framework, unique_pairs

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "relax_cell_one.py")
WORKER_NAME = os.path.basename(WORKER)
SCRIPT = "scripts/" + os.path.basename(__file__)

JOB_TEMPLATE = """#!/bin/bash
%(header)s
#SBATCH --no-requeue
%(setup)s
%(threads)s
export PYTHONPATH=%(repo)s:$PYTHONPATH
export VASP_PP_PATH=%(pp)s
export ASE_VASP_COMMAND="%(launch)s %(binary)s"
cd "$SLURM_SUBMIT_DIR"

# the env python directly: `conda activate` fails silently in batch jobs
%(python)s %(worker)s %(start)s
"""


def job_script(machine, ds, job):
    """job.sh of the relax job: the VASP job of step 9 with the relax worker.
    ``job`` holds DFT_DEVICE of this job (its job_settings.py), so job.sh and
    the worker use the same build of VASP."""
    name = "cell_%s" % settings.FRAMEWORK
    if job.DFT_DEVICE == "gpu":     # one GPU, one MPI rank, threads on the CPUs of the job
        header = machine.sbatch_header(machine.GPU_CPUS, machine.GPU_MEMORY,
                                       settings.CELL_RELAX_SLURM_TIME, name=name, gpu=True)
        setup, launch = machine.VASP_GPU_SETUP, machine.VASP_GPU_LAUNCH
        threads = "export OMP_NUM_THREADS=%s" % machine.VASP_GPU_THREADS
    else:
        header = machine.sbatch_header(machine.VASP_CPUS_PER_RANK, ds.SP_SLURM_MEMORY,
                                       settings.CELL_RELAX_SLURM_TIME, name=name,
                                       tasks=ds.SP_SLURM_TASKS)
        setup, launch = machine.VASP_SETUP, machine.VASP_LAUNCH
        threads = "export OMP_NUM_THREADS=1\nexport MKL_NUM_THREADS=1"
    return JOB_TEMPLATE % {"header": header, "setup": "\n".join(setup), "threads": threads,
                           "launch": launch, "binary": ds.VASP_BINARY,
                           "pp": machine.VASP_PP_PATH, "repo": _common.REPO,
                           "python": machine.PYTHON, "worker": WORKER,
                           "start": layout.CELL_START}


def queued_ids():
    """SLURM ids of this user's jobs, or None when squeue is unavailable."""
    try:
        out = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return {line.strip() for line in out.splitlines() if line.strip()}


def cell_table(result):
    """The cell before and after the relax, and the change, as text."""
    rows = [("IZA", result["iza"]), ("relaxed", result["relaxed"])]
    lines = ["%-8s %9s %9s %9s %8s %8s %8s %12s"
             % ("", "a (A)", "b (A)", "c (A)", "alpha", "beta", "gamma", "volume (A3)")]
    for name, cell in rows:
        lines.append("%-8s %9.3f %9.3f %9.3f %8.2f %8.2f %8.2f %12.1f"
                     % ((name,) + tuple(cell["cellpar"]) + (cell["volume"],)))
    change = result["change"]
    lines.append("%-8s %8.2f%% %8.2f%% %8.2f%% %+8.2f %+8.2f %+8.2f %11.2f%%"
                 % (("change",) + tuple(change["lengths_percent"])
                    + tuple(change["angles_deg"]) + (change["volume_percent"],)))
    return "\n".join(lines)


def relaxed_supercell():
    """The relaxed pure-silica supercell of settings.FRAMEWORK (ase.Atoms, the
    atom order of the IZA supercell). When the relax is not done, this
    submits or reports the job and stops the script."""
    from ase.io import read, write
    folder = layout.cell_dir(settings.FRAMEWORK)
    result_path = os.path.join(folder, layout.CELL_RESULT)
    id_path = os.path.join(folder, layout.JOB_ID)
    print("%s: relaxed cell, %s" % (settings.FRAMEWORK, folder))

    if os.path.isfile(result_path):
        with open(result_path) as handle:
            result = json.load(handle)
        print("  done          %d VASP run(s), %s, fmax %.3f eV/A, pressure %s kB"
              % (len(result["runs"]),
                 "converged" if result["converged"] else "NOT converged",
                 result["fmax"],
                 "%.2f" % result["pressure_kB"] if result["pressure_kB"] is not None else "?"))
        print(cell_table(result))
        if not result["converged"]:
            sys.exit("the last VASP run did not reach EDIFFG, so no framework is built.\n"
                     "To continue the relax: raise CELL_RELAX_RUNS in %s, delete\n"
                     "%s and %s, and run this script again."
                     % (frozen_settings.path_in(folder), result_path, id_path))
        return read(os.path.join(folder, layout.CELL_RELAXED))

    if os.path.isfile(id_path):
        with open(id_path) as handle:
            job_id = handle.read().strip()
        in_queue = queued_ids()
        if in_queue is None or job_id in in_queue:
            print("  in the queue  job %s -- run this script again when it is done" % job_id)
        else:
            print("  stopped       job %s is gone and there is no %s.\n"
                  "                Look at %s. To continue, delete %s\n"
                  "                and run this script again."
                  % (job_id, layout.CELL_RESULT, os.path.join(folder, layout.JOB_ERR),
                     id_path))
        sys.exit()

    # no relax yet: the IZA supercell, the job script, sbatch
    import machine
    sys.path.insert(0, os.path.join(_common.REPO, "dft"))
    import dft_settings as ds
    for name, path in (("PYTHON", machine.PYTHON), ("WORKER", WORKER),
                       ("VASP_PP_PATH/potpaw_PBE",
                        os.path.join(machine.VASP_PP_PATH, "potpaw_PBE"))):
        if not os.path.exists(path):
            sys.exit("%s does not exist: %s" % (name, path))
    sources = {"settings": settings, "dft_settings": ds}   # what job_settings.py is written from
    frozen_settings.current(WORKER_NAME, sources)     # stops when the worker would miss a setting
    os.makedirs(folder, exist_ok=True)
    start = os.path.join(folder, layout.CELL_START)
    if not os.path.isfile(start):          # kept, so a job that continues has the same start
        supercell, repeats, _, _ = bare_supercell(settings.CODE, settings.SUPERCELL_MIN_LENGTH)
        supercell.info.update(framework=settings.FRAMEWORK, repeats=[int(r) for r in repeats])
        write(start, supercell, format="extxyz")
    # the settings of the job: a file that is there is kept. A relax that
    # continues from VASP results gets a new file only after a yes
    kept = None
    if frozen_settings.exists(folder):
        kept = frozen_settings.different(folder, WORKER_NAME, sources)
    elif settings.SUBMIT:
        continues = (os.path.isdir(os.path.join(folder, layout.CELL_VASP))
                     or os.path.isfile(os.path.join(folder, layout.CELL_PROGRESS)))
        if continues and not frozen_settings.confirm_new([folder], WORKER_NAME):
            sys.exit("nothing submitted")
        frozen_settings.write(folder, WORKER_NAME, sources, SCRIPT)
    job = frozen_settings.values_for(folder, WORKER_NAME, sources)
    with open(os.path.join(folder, layout.JOB_SCRIPT), "w") as handle:
        handle.write(job_script(machine, ds, job))
    if kept:
        print("  %s" % frozen_settings.kept_note(kept))
    if not settings.SUBMIT:
        print("  would submit  %s and %s written, no %s, nothing submitted "
              "(settings.SUBMIT = False)"
              % (layout.CELL_START, layout.JOB_SCRIPT, frozen_settings.FILENAME))
        sys.exit()
    out = subprocess.run(["sbatch", layout.JOB_SCRIPT], cwd=folder,
                         capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit("sbatch failed in %s:\n%s" % (folder, out.stderr))
    job_id = out.stdout.strip().split()[-1]
    with open(id_path, "w") as handle:
        handle.write(job_id + "\n")
    print("  submitted     job %s -- run this script again when it is done" % job_id)
    sys.exit()


relaxed = relaxed_supercell() if settings.CELL == "relaxed" else None

pairs = unique_pairs(settings.CODE, settings.SUPERCELL_MIN_LENGTH, relaxed=relaxed)
print("%d unique second-order pairs in %s:" % (len(pairs), settings.CODE))
for name, record in pairs.items():
    print("  %-14s indices %-12s %.2f A" % (name, record["indices"], record["distance"]))

for site, run_dir in layout.run_dirs(settings.MODEL, settings.ROUND, settings.FRAMEWORK, settings.SITES):
    if site in pairs:
        record = pairs[site]
        framework = build_framework(settings.CODE, record["t_labels"],
                                    indices=record["indices"],
                                    min_length=settings.SUPERCELL_MIN_LENGTH,
                                    max_span=settings.BIDENTATE_MAX_SPAN,
                                    site_rule=settings.SITE_RULE, relaxed=relaxed)
    else:
        framework = build_framework(settings.CODE, (site,),
                                    min_length=settings.SUPERCELL_MIN_LENGTH,
                                    max_span=settings.BIDENTATE_MAX_SPAN,
                                    site_rule=settings.SITE_RULE, relaxed=relaxed)

    print("\n%s" % run_dir)
    print(framework.report())
    layout.save_framework(framework, run_dir)
    layout.save_pairs(pairs, run_dir, settings.CODE)
