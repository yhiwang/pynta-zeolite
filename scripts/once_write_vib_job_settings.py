#!/usr/bin/env python
"""One-time script: give the step 11 (DFT vibration) jobs that were submitted
BEFORE the job_settings.py rule their job_settings.py, so that they can start
with the new code. Delete this script when those jobs are done.

    cd <the repo the pending jobs run from>
    python once_write_vib_job_settings.py runs/mpa0/round2/MOR

Run it BEFORE the `git pull` that brings the new code. It needs nothing of the
new code, so it can lie anywhere; it must be started in the repo folder. The
old worker does not read the file it writes, so nothing changes for a job that
starts before the pull.

The argument is the run folder, runs/<MODEL>/<ROUND>/<FRAMEWORK>. MODEL, ROUND
and FRAMEWORK of scripts/settings.py are not used, so settings.py can be on
another run.

The 7 values are those of scripts/settings.py and dft/dft_settings.py of this
checkout as they are now: DFT_VIB_DELTA, DFT_VIB_IMAG_CUTOFF,
DFT_VIB_VASP_CHANGES, DFT_VIB_KEEP_WAVECAR, DFT_DEVICE, SP_VASP and
GPU_VASP_CHANGES. These are the values a pending job of the old code reads
when it starts. The script prints them: look at them before the pull.

It writes <run>/DFT_TS/.../quasi_irc/vib/job_settings.py only where the vib/
folder has a job.sh, no result.json and no job_settings.py. It never writes
over a file. The file has the format of scripts/frozen_settings.py
(tests/test_job_settings.py compares the two).
"""

import ast
import os
import sys
import time

FILENAME = "job_settings.py"
WIDTH = 79                      # as in scripts/frozen_settings.py
WORKER = "dft_vib_one.py"
NEEDS = (("settings", "scripts/settings.py",
          ("DFT_VIB_DELTA", "DFT_VIB_IMAG_CUTOFF", "DFT_VIB_VASP_CHANGES",
           "DFT_VIB_KEEP_WAVECAR")),
         ("dft_settings", "dft/dft_settings.py",
          ("DFT_DEVICE", "SP_VASP", "GPU_VASP_CHANGES")))
# the names of scripts/layout.py at the time those jobs were submitted
DFT_TS, QUASI_IRC_DIR, VIB_DIR = "DFT_TS", "quasi_irc", "vib"
JOB_SCRIPT, RESULT = "job.sh", "result.json"


def literal(name, value):
    """As literal() of scripts/frozen_settings.py."""
    text = repr(value)
    if isinstance(value, dict) and value and len(name) + 3 + len(text) > WIDTH:
        text = "{\n%s}" % "".join("    %r: %r,\n" % item for item in value.items())
    try:
        back = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        same = False
    else:
        same = back == value and repr(back) == repr(value)
    if not same:
        sys.exit("%s = %r cannot go into %s: it is not a plain Python value"
                 % (name, value, FILENAME))
    return text


def file_text(values):
    """The text of job_settings.py, as file_text() of scripts/frozen_settings.py
    writes it; only the first line names this script."""
    lines = ["# Settings of this job. Written by once_write_vib_job_settings.py, %s."
             % time.strftime("%Y-%m-%d %H:%M"),
             "# The job reads this file and not the settings files of the repo. To run",
             "# this job again with another value, change the value here. Values only",
             "# (numbers, text, True, False, None, lists, tuples, dicts): no code."]
    for _, source, wanted in NEEDS:
        lines += ["", "# from %s" % source]
        lines += ["%s = %s" % (name, literal(name, values[name])) for name in wanted]
    return "\n".join(lines) + "\n"


def vib_folders(dft_ts):
    """Every .../quasi_irc/vib/ folder under ``dft_ts`` that has a job.sh."""
    found = []
    for dirpath, dirnames, filenames in os.walk(dft_ts):
        if (os.path.basename(dirpath) == VIB_DIR
                and os.path.basename(os.path.dirname(dirpath)) == QUASI_IRC_DIR):
            dirnames[:] = []                    # nothing to find below a job folder
            if JOB_SCRIPT in filenames:
                found.append(dirpath)
    return sorted(found)


def main(run_dir):
    repo = os.getcwd()
    for _, source, _ in NEEDS:
        if not os.path.isfile(os.path.join(repo, source)):
            sys.exit("%s not found: start this script in the repo folder" % source)
    dft_ts = os.path.join(run_dir, DFT_TS)
    if not os.path.isdir(dft_ts):
        sys.exit("%s not found: give the run folder, runs/<MODEL>/<ROUND>/<FRAMEWORK>" % dft_ts)

    sys.path[:0] = [os.path.join(repo, "scripts"), os.path.join(repo, "dft")]
    modules = {"settings": __import__("settings"), "dft_settings": __import__("dft_settings")}
    values = {}
    for module, source, wanted in NEEDS:
        for name in wanted:
            if not hasattr(modules[module], name):
                sys.exit("%s has no %s" % (source, name))
            values[name] = getattr(modules[module], name)
    text = file_text(values)
    print("the values, from the settings files of %s as they are now:\n" % repo)
    print("".join("    %s\n" % line for line in text.splitlines()[4:]))

    counts = {"written": 0, "done": 0, "kept": 0}
    for folder in vib_folders(dft_ts):
        path = os.path.join(folder, FILENAME)
        if os.path.exists(path):
            counts["kept"] += 1
            print("has a %s, not changed   %s" % (FILENAME, folder))
        elif os.path.isfile(os.path.join(folder, RESULT)):
            counts["done"] += 1
            print("done (%s), no file      %s" % (RESULT, folder))
        else:
            with open(path + ".tmp", "w") as handle:
                handle.write(text)
            os.replace(path + ".tmp", path)
            counts["written"] += 1
            print("written                          %s" % folder)
    print("\n%d %s written, %d jobs done (no file), %d folders had a file already"
          % (counts["written"], FILENAME, counts["done"], counts["kept"]))
    if not sum(counts.values()):
        print("no %s/%s folder with a %s under %s" % (QUASI_IRC_DIR, VIB_DIR, JOB_SCRIPT, dft_ts))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
