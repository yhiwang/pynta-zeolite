#!/usr/bin/env python
"""MACE step 3: every fine-tuned model of the round calculates the same
structures, to find where the models do not agree.

    python mace_ft/03_check_models.py      # CHECK_SUBMIT = False: write job.sh only

The models are every model_<k>.model in
``runs/<MODEL>/<ROUND>/<FRAMEWORK>/models/`` (mace_ft/02_copy_models.py put
them there). CHECK_TARGET in mace_ft/ft_settings.py picks the structures:

    "test"   DFT_sp/training/test.extxyz of the round before settings.ROUND:
             the test set of the data these models were trained on. It has
             DFT values, so the spread of the models can be compared with
             the real error (analysis/plot_model_check.py). One job.
    "pool"   DFT_sp/pool/<i>_rxn/pool.extxyz of settings.ROUND (dft/01).
             One job per reaction.

Each job runs mace_ft/check_models_one.py in its own folder and writes
check.csv there (the columns are in that script's docstring):

    runs/<MODEL>/<ROUND>/<FRAMEWORK>/model_check/test/check.csv
    runs/<MODEL>/<ROUND>/<FRAMEWORK>/model_check/<i>_rxn/check.csv

A job whose check.csv exists is skipped, and so is one submitted before
whose job has not finished (job.id is in its folder; delete job.id to
submit a failed one again). job.sh holds the structure file and the model
files, and job_settings.py in the job folder (scripts/frozen_settings.py)
holds the run the job was submitted for: MODEL, ROUND and FRAMEWORK. The
worker reads only that file, so the settings can change while the job waits.
This script never writes over a job_settings.py; a line tells when a kept
file is not equal to scripts/settings.py now. CHECK_SUBMIT = False writes
job.sh but no job_settings.py. Each job runs check_models_one.py from this
checkout, so keep it where it is until the jobs have started.
"""

import os
import subprocess
import sys

import _common  # noqa: F401
import frozen_settings
import ft_settings as fs
import layout
import machine
import settings

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_models_one.py")
WORKER_NAME = os.path.basename(WORKER)
SOURCES = {"settings": settings}     # what job_settings.py is written from
SCRIPT = "mace_ft/" + os.path.basename(__file__)

JOB_TEMPLATE = """#!/bin/bash
%(header)s

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONPATH=%(repo)s:$PYTHONPATH

# the env python directly: `conda activate` fails silently in batch jobs
%(python)s %(worker)s %(structures)s %(models)s
"""

frame_dir = layout.framework_dir(settings.MODEL, settings.ROUND, settings.FRAMEWORK)
models_dir = os.path.join(frame_dir, layout.ROUND_MODELS)
prefix = layout.DFT_MODEL_PREFIX
numbers = []
if os.path.isdir(models_dir):
    numbers = sorted(int(name[len(prefix):-len(".model")]) for name in os.listdir(models_dir)
                     if name.startswith(prefix) and name.endswith(".model")
                     and name[len(prefix):-len(".model")].isdigit())
models = [os.path.abspath(layout.round_model(settings.MODEL, settings.ROUND, settings.FRAMEWORK, k))
          for k in numbers]
if len(models) < 2:
    sys.exit("%d model(s) in %s -- the check needs two or more (mace_ft/02_copy_models.py "
             "writes them; round0 has none)" % (len(models), models_dir))
for name, path in (("PYTHON", machine.PYTHON), ("WORKER", WORKER)):
    if not os.path.exists(path):
        sys.exit("%s does not exist: %s" % (name, path))
frozen_settings.current(WORKER_NAME, SOURCES)     # stops when the worker would miss a setting

jobs = []                # (job name, structure file)
if fs.CHECK_TARGET == "test":
    if len(settings.ROUNDS) < 2:
        sys.exit("CHECK_TARGET = \"test\" needs the test set of the round before %s" % settings.ROUND)
    before = settings.ROUNDS[-2]
    jobs.append((layout.CHECK_TEST,
                 os.path.join(layout.framework_dir(settings.MODEL, before, settings.FRAMEWORK),
                              layout.DFT_SP, layout.DFT_TRAINING, layout.DFT_TEST)))
elif fs.CHECK_TARGET == "pool":
    pool_dir = os.path.join(frame_dir, layout.DFT_SP, layout.DFT_POOL)
    if not os.path.isdir(pool_dir):
        sys.exit("%s not found -- run dft/01_collect_configs.py first" % pool_dir)
    for reaction in sorted(os.listdir(pool_dir)):
        pool_file = os.path.join(pool_dir, reaction, layout.DFT_POOL_CONFIGS)
        if os.path.isfile(pool_file):
            jobs.append((reaction, pool_file))
else:
    sys.exit("CHECK_TARGET in mace_ft/ft_settings.py must be \"test\" or \"pool\"")
if not jobs:
    sys.exit("no pool file under %s" % pool_dir)

print("%s   %s   target: %s" % (frame_dir, ", ".join(layout.model_dirname(k) for k in numbers),
                                fs.CHECK_TARGET))
counts = {"submit": 0, "done": 0, "queued": 0}
for name, structures in jobs:
    if not os.path.isfile(structures):
        sys.exit("%s not found -- copy it from the machine that ran dft/05_split_training_data.py"
                 % structures)
    job_dir = os.path.join(frame_dir, layout.MODEL_CHECK, name)
    if os.path.exists(os.path.join(job_dir, layout.CHECK_TABLE)):
        print("  already done   %s" % name)
        counts["done"] += 1
        continue
    if os.path.exists(os.path.join(job_dir, layout.JOB_ID)):
        with open(os.path.join(job_dir, layout.JOB_ID)) as handle:
            print("  in the queue   %s  (job %s, no result yet)" % (name, handle.read().strip()))
        counts["queued"] += 1
        continue
    os.makedirs(job_dir, exist_ok=True)
    with open(os.path.join(job_dir, layout.JOB_SCRIPT), "w") as handle:
        handle.write(JOB_TEMPLATE % {
            "header": machine.sbatch_header(fs.CHECK_SLURM_CORES, fs.CHECK_SLURM_MEMORY,
                                            fs.CHECK_SLURM_TIME, name="chk_" + name),
            "repo": _common.REPO, "python": machine.PYTHON, "worker": WORKER,
            "structures": os.path.abspath(structures), "models": " ".join(models)})
    kept = frozen_settings.prepare(job_dir, WORKER_NAME, SOURCES, SCRIPT, fs.CHECK_SUBMIT)
    if kept:
        print("  %s: %s" % (name, frozen_settings.kept_note(kept)))
    if fs.CHECK_SUBMIT:
        result = subprocess.run(["sbatch", layout.JOB_SCRIPT], cwd=job_dir,
                                capture_output=True, text=True)
        print("  %s -> %s" % (name, result.stdout.strip() or result.stderr.strip()))
        if result.returncode != 0:
            sys.exit("sbatch failed, stopping")
        with open(os.path.join(job_dir, layout.JOB_ID), "w") as handle:
            handle.write(result.stdout.strip().split()[-1] + "\n")
    else:
        print("  would submit   %s   (%s)" % (name, structures))
    counts["submit"] += 1

print("\n%d jobs %s, %d already done, %d in the queue  (%s)"
      % (counts["submit"], "submitted" if fs.CHECK_SUBMIT else "would be submitted",
         counts["done"], counts["queued"], os.path.join(frame_dir, layout.MODEL_CHECK)))
if not fs.CHECK_SUBMIT:
    print("dry run: look at one job.sh, then set CHECK_SUBMIT = True in mace_ft/ft_settings.py")