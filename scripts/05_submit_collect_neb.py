#!/usr/bin/env python
"""Step 5 as a job -- submit scripts/05_collect_neb.py for the current
MODEL, ROUND and FRAMEWORK (every site of it) instead of running it on the
login node.

    runs/<MODEL>/<ROUND>/<FRAMEWORK>/collect_neb.sh    the job script
    runs/<MODEL>/<ROUND>/<FRAMEWORK>/job_settings.py   the settings of the job
    runs/<MODEL>/<ROUND>/<FRAMEWORK>/collect_neb.out   what step 5 prints
    runs/<MODEL>/<ROUND>/<FRAMEWORK>/collect_neb.err   errors, if any

job_settings.py (scripts/frozen_settings.py) holds what step 5 reads: MODEL,
ROUND, FRAMEWORK, SITES, TS_SELLA_STARTS and the four NEB band settings, as
they are in scripts/settings.py when the job is submitted. The job reads only
that file, so settings.py can change for the next submission while this job
waits in the queue. It is one file for the framework folder, one level above
the site folders. This script never writes over it: a later step 5 job of the
same MODEL, ROUND and FRAMEWORK keeps the file, and a line tells when it is
not equal to settings.py now (new sites in FRAMEWORKS, for example). Then
change the value in the file, or delete the file to get the values of
settings.py as they are now. Step 5 by hand (python scripts/05_collect_neb.py)
does not use the file: it reads settings.py.

settings.SUBMIT = False writes collect_neb.sh but no job_settings.py, and
submits nothing (dry run). Do not submit a second job for the same MODEL and
FRAMEWORK while the first one runs: both would write the same folders.
"""

import os
import subprocess
import sys

import _common
import frozen_settings
import layout
import machine
import settings

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "05_collect_neb.py")
WORKER_NAME = os.path.basename(WORKER)
SOURCES = {"settings": settings}     # what job_settings.py is written from
SCRIPT = "scripts/" + os.path.basename(__file__)
JOB_SCRIPT = "collect_neb.sh"
JOB_OUT = "collect_neb.out"
JOB_ERR = "collect_neb.err"

JOB_TEMPLATE = """#!/bin/bash
%(header)s

# the env python directly: `conda activate` fails silently in batch jobs;
# -u: every line goes to collect_neb.out as soon as it is printed.
# The folder is where the job_settings.py of this job is
%(python)s -u %(worker)s %(folder)s
"""

folder = os.path.join(_common.REPO, layout.RUNS, settings.MODEL, settings.ROUND,
                      settings.FRAMEWORK)
if not os.path.isdir(folder):
    sys.exit("%s not found -- run steps 0-4 first" % folder)
for name, path in (("PYTHON", machine.PYTHON), ("WORKER", WORKER)):
    if not os.path.exists(path):
        sys.exit("%s does not exist: %s" % (name, path))
frozen_settings.current(WORKER_NAME, SOURCES)     # stops when step 5 would miss a setting

header = machine.sbatch_header(settings.NEB_COLLECT_SLURM_CORES,
                               settings.NEB_COLLECT_SLURM_MEMORY,
                               settings.NEB_COLLECT_SLURM_TIME,
                               name="collect_%s" % settings.MODEL)
script_path = os.path.join(folder, JOB_SCRIPT)
with open(script_path, "w") as handle:
    handle.write(JOB_TEMPLATE % {"header": header, "python": machine.PYTHON,
                                 "worker": WORKER, "folder": folder})

# the settings of the job: a file that is there is kept
kept = frozen_settings.prepare(folder, WORKER_NAME, SOURCES, SCRIPT, settings.SUBMIT)
job = frozen_settings.values_for(folder, WORKER_NAME, SOURCES)
label = "%s %s %s (sites %s)" % (job.MODEL, job.ROUND, job.FRAMEWORK, ", ".join(job.SITES))
if kept:
    print(frozen_settings.kept_note(kept))
if settings.SUBMIT:
    # step 5 finds the runs relative to the repo, so the job runs there; the
    # options here win over the job.out / job.err lines of the header
    out = subprocess.run(["sbatch", "--chdir=" + _common.REPO,
                          "--output=" + os.path.join(folder, JOB_OUT),
                          "--error=" + os.path.join(folder, JOB_ERR), script_path],
                         capture_output=True, text=True)
    print("%s -> %s" % (label, out.stdout.strip() or out.stderr.strip()))
    if out.returncode != 0:
        sys.exit("sbatch failed")
    print("output: %s" % os.path.join(folder, JOB_OUT))
else:
    print("would submit   %s" % label)
    print("job script: %s" % script_path)