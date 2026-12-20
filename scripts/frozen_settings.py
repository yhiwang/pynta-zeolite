"""The settings of one submitted job: write and read ``job_settings.py``.

A submit script writes ``job_settings.py`` into the job folder just before
``sbatch``. The worker of the job reads that file and nothing from
scripts/settings.py or dft/dft_settings.py. So an edit of the settings files
does not change a job that waits in the queue. To run one job again with
another value, change the value in the ``job_settings.py`` of that job.

The rules, the same in every step:

  - The file holds the names in NEEDS for the worker of the job, with the
    values the settings files have when the submit script runs. Values only:
    numbers, text, True, False, None, lists, tuples and dicts.
  - A script never writes over a ``job_settings.py`` that is there. When it
    keeps one that is not equal to the settings files now, it says so.
  - A dry run writes no ``job_settings.py``.
  - A worker stops at once when its folder has no ``job_settings.py``, when a
    name of NEEDS is not in the file, or when the file holds a name that the
    worker does not read.

The file freezes the values, not the code: a job still runs the worker,
scripts/layout.py and pyntaz/ of the checkout as they are when it starts.

The SLURM values, the modules and the paths of scripts/machine.py are not in
the file. They are in ``job.sh``, which a script writes again at every submit.

To give a worker a new setting: read ``settings.<NAME>`` in the worker and add
<NAME> to NEEDS below. tests/test_job_settings.py compares the two.
"""

import ast
import os
import sys
import time
import types

FILENAME = "job_settings.py"
WIDTH = 79                      # a dict longer than this is written one key per line

# the settings files, by the name the submit scripts pass them under
SOURCES = {"settings": "scripts/settings.py", "dft_settings": "dft/dft_settings.py"}

_VASP = ("DFT_DEVICE", "SP_VASP", "GPU_VASP_CHANGES")
_MACE = ("MACE_MODEL", "MACE_HEAD", "MACE_D3", "D3_DAMPING", "D3_XC")

# worker (file name) -> settings file -> the names the worker reads
NEEDS = {
    "relax_cell_one.py": {                                          # step 0
        "settings": ("FRAMEWORK", "CELL_RELAX_VASP_CHANGES", "CELL_RELAX_RUNS"),
        "dft_settings": _VASP},
    "harmonic_one.py": {                                            # step 3
        "settings": _MACE + (
            "TS_HARMONIC_MODES", "TS_HARMONIC_FREE_STEPS", "TS_HARMONIC_BOND_CUTOFF",
            "TS_HARMONIC_K", "TS_HARMONIC_FRAMEWORK_RADIUS", "TS_HARMONIC_STEPS",
            "TS_HARMONIC_MAX_CYCLES", "TS_HARMONIC_E_TOL", "TS_HARMONIC_FMAX")},
    "ts_sella_one.py": {                                            # step 4
        "settings": _MACE + (
            "TS_SELLA_FMAX", "TS_SELLA_STEPS", "TS_SELLA_INTERNAL", "TS_SELLA_FREE_RADIUS",
            "TS_SELLA_VIB_DELTA", "TS_SELLA_IMAG_CUTOFF", "TS_SELLA_MODE_MIN")},
    "05_collect_neb.py": {                                          # step 5 as a job
        "settings": ("MODEL", "ROUND", "FRAMEWORK", "SITES", "TS_SELLA_STARTS",
                     "NEB_IMAGES_BEFORE", "NEB_IMAGES_AFTER", "NEB_INTERPOLATION",
                     "NEB_FREE_RADIUS")},
    "neb_one.py": {                                                 # step 6
        "settings": _MACE + (
            "NEB_RELAX_ENDPOINTS", "NEB_SPRING", "NEB_METHOD", "NEB_FMAX_ROUGH",
            "NEB_STEPS_ROUGH", "NEB_CLIMB", "NEB_FMAX", "NEB_STEPS", "NEB_TS_RMSD",
            "NEB_TS_BOND", "NEB_MIN_DEPTH")},
    "dft_sella_one.py": {                                           # step 9
        "settings": ("DFT_SELLA_FMAX", "DFT_SELLA_STEPS", "DFT_SELLA_INTERNAL",
                     "DFT_SELLA_OPTIONS", "DFT_SELLA_VASP_CHANGES", "DFT_SELLA_KEEP_WAVECAR"),
        "dft_settings": _VASP},
    "dft_vib_one.py": {                                             # step 11
        "settings": ("DFT_VIB_DELTA", "DFT_VIB_IMAG_CUTOFF", "DFT_VIB_VASP_CHANGES",
                     "DFT_VIB_KEEP_WAVECAR"),
        "dft_settings": _VASP},
    "dft_irc_one.py": {                                             # step 12
        "settings": ("DFT_IRC_PUSH", "DFT_IRC_FMAX", "DFT_IRC_STEPS", "DFT_IRC_VASP_CHANGES",
                     "DFT_IRC_KEEP_WAVECAR", "TS_HARMONIC_BOND_CUTOFF"),
        "dft_settings": _VASP},
    "check_models_one.py": {                                        # mace_ft/03
        "settings": ("MODEL", "ROUND", "FRAMEWORK")},
}


def names(worker):
    """Every name the worker reads, in the order of the file."""
    return [name for source in NEEDS[worker] for name in NEEDS[worker][source]]


def path_in(folder):
    return os.path.join(folder, FILENAME)


def exists(folder):
    return os.path.isfile(path_in(folder))


def literal(name, value):
    """``value`` as the text of a Python value. Stops when the text does not
    give the same value back (a value that is not a plain Python value)."""
    text = repr(value)
    if isinstance(value, dict) and value and len(name) + 3 + len(text) > WIDTH:
        text = "{\n%s}" % "".join("    %r: %r,\n" % item for item in value.items())
    try:
        back = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        back = None
        same = False
    else:
        same = back == value and repr(back) == repr(value)
    if not same:
        sys.exit("%s = %r cannot go into %s: it is not a plain Python value (number, "
                 "text, True, False, None, list, tuple, dict)" % (name, value, FILENAME))
    return text


def current(worker, modules):
    """{name: value} of the worker's names, read from the settings files now.
    ``modules`` is {"settings": the settings module, "dft_settings": ...}.
    Stops when a settings file does not have a name."""
    values = {}
    missing = []
    for source, wanted in NEEDS[worker].items():
        for name in wanted:
            if not hasattr(modules[source], name):
                missing.append("%s in %s" % (name, SOURCES[source]))
            else:
                values[name] = getattr(modules[source], name)
    if missing:
        sys.exit("%s needs these settings, and they are missing: %s"
                 % (worker, ", ".join(missing)))
    for name, value in values.items():
        literal(name, value)
    return values


def file_text(worker, values, script):
    """The text of job_settings.py for the worker, from {name: value}."""
    lines = ["# Settings of this job. Written by %s, %s."
             % (script, time.strftime("%Y-%m-%d %H:%M")),
             "# The job reads this file and not the settings files of the repo. To run",
             "# this job again with another value, change the value here. Values only",
             "# (numbers, text, True, False, None, lists, tuples, dicts): no code."]
    for source, wanted in NEEDS[worker].items():
        lines += ["", "# from %s" % SOURCES[source]]
        lines += ["%s = %s" % (name, literal(name, values[name])) for name in wanted]
    return "\n".join(lines) + "\n"


def write(folder, worker, modules, script):
    """Write job_settings.py into ``folder`` from the settings files now.
    Never writes over a file that is there."""
    path = path_in(folder)
    if os.path.exists(path):
        sys.exit("%s is there already: it is never written again. To use the "
                 "settings of now, delete it first." % path)
    text = file_text(worker, current(worker, modules), script)
    with open(path + ".tmp", "w") as handle:
        handle.write(text)
    os.replace(path + ".tmp", path)             # never a half-written file
    return path


def parse(path):
    """{name: value} of a job_settings.py. Stops on a line that is not
    ``NAME = value`` with a plain Python value, and on a name given twice."""
    with open(path) as handle:
        text = handle.read()
    try:
        tree = ast.parse(text)
    except SyntaxError as error:
        sys.exit("%s, line %s: not valid Python (%s)" % (path, error.lineno, error.msg))
    values = {}
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)):
            sys.exit("%s, line %d: only lines of the form NAME = value" % (path, node.lineno))
        name = node.targets[0].id
        try:
            value = ast.literal_eval(node.value)
        except (ValueError, SyntaxError):
            sys.exit("%s, line %d: the value of %s is not a plain Python value (number, "
                     "text, True, False, None, list, tuple, dict)" % (path, node.lineno, name))
        if name in values:
            sys.exit("%s, line %d: %s is there two times" % (path, node.lineno, name))
        values[name] = value
    return values


def read(folder, worker):
    """The settings of the job in ``folder``, for ``worker``: an object with
    one attribute for each name. Stops when the file is missing, when a name
    the worker reads is not in it, or when it has a name the worker does not
    read."""
    path = path_in(folder)
    if not os.path.isfile(path):
        sys.exit("no %s in %s\nA job reads its settings only from that file. The submit "
                 "script of the step writes it; a job that was submitted before this rule "
                 "has none. Submit the job again with the submit script (--resume in "
                 "steps 9, 11 and 12)." % (FILENAME, os.path.abspath(folder)))
    values = parse(path)
    wanted = names(worker)
    missing = [name for name in wanted if name not in values]
    unknown = [name for name in values if name not in wanted]
    if missing or unknown:
        sys.exit("%s does not fit %s:%s%s\nCorrect the file, or delete it and submit the "
                 "job again: the submit script then writes a new one."
                 % (path, worker,
                    "\n  missing: " + ", ".join(missing) if missing else "",
                    "\n  not read by this worker (wrong name?): " + ", ".join(unknown)
                    if unknown else ""))
    return types.SimpleNamespace(**values)


def different(folder, worker, modules):
    """The names whose value in the job_settings.py of ``folder`` is not the
    value in the settings files now. Checks the file as read() does."""
    kept = vars(read(folder, worker))
    now = current(worker, modules)
    return [name for name in names(worker)
            if kept[name] != now[name] or repr(kept[name]) != repr(now[name])]


def prepare(folder, worker, modules, script, submit):
    """The job_settings.py of the job in ``folder``, before its job.sh is
    submitted. A file that is there is kept and checked: returns the names in
    which it is not equal to the settings files now ([] when it is equal).
    With no file: writes one when ``submit`` is true, nothing in a dry run;
    returns None."""
    if exists(folder):
        return different(folder, worker, modules)
    if submit:
        write(folder, worker, modules, script)
    return None


def values_for(folder, worker, modules):
    """The settings the job in ``folder`` runs with: its job_settings.py, or,
    when it has none yet (a dry run), what a new file would hold."""
    if exists(folder):
        return read(folder, worker)
    return types.SimpleNamespace(**current(worker, modules))


def kept_note(names_different):
    """The line a submit script prints for a job that keeps a job_settings.py
    with other values than the settings files now."""
    return ("%s kept. Different from the settings files now: %s"
            % (FILENAME, ", ".join(names_different)))


def confirm_new(labels, worker):
    """Ask before a job that continues from saved results gets a new
    job_settings.py: such a job had none, so the values it ran with before are
    not known. ``labels`` name the jobs. True for the answer yes; no terminal
    counts as no."""
    print("\n%d stopped job%s no %s:" % (len(labels), " has" if len(labels) == 1 else "s have",
                                         FILENAME))
    for label in labels:
        print("  %s" % label)
    files = " and ".join(SOURCES[source] for source in NEEDS[worker])
    try:
        answer = input("Write it from %s as they are now? [yes/no] " % files)
    except EOFError:
        answer = ""
    return answer.strip().lower() in ("yes", "y")
