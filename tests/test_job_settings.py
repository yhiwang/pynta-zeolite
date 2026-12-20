"""Tests of scripts/frozen_settings.py: the job_settings.py of a submitted job.

    python tests/test_job_settings.py        (or: pytest tests/test_job_settings.py)

Needs only the standard library, except test_real_settings_round_trip, which
imports scripts/settings.py and dft/dft_settings.py and so needs ase; without
ase that test is skipped.

The main check is test_lists_match_workers: for each worker, the names in
frozen_settings.NEEDS must be exactly the names the worker code reads from
``settings``. When it fails, a worker would miss a setting, or a
job_settings.py would hold a name that no code reads.
"""

import ast
import builtins
import importlib.util
import os
import shutil
import sys
import tempfile
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import frozen_settings as fz  # noqa: E402

WORKERS = {                     # worker -> its file
    "relax_cell_one.py": "scripts/relax_cell_one.py",
    "harmonic_one.py": "scripts/harmonic_one.py",
    "ts_sella_one.py": "scripts/ts_sella_one.py",
    "05_collect_neb.py": "scripts/05_collect_neb.py",
    "neb_one.py": "scripts/neb_one.py",
    "dft_sella_one.py": "scripts/dft_sella_one.py",
    "dft_vib_one.py": "scripts/dft_vib_one.py",
    "dft_irc_one.py": "scripts/dft_irc_one.py",
    "check_models_one.py": "mace_ft/check_models_one.py",
}
SUBMIT_SCRIPTS = ("scripts/00_build_framework.py", "scripts/03_submit_harmonic.py",
                  "scripts/04_submit_ts_sella.py", "scripts/05_submit_collect_neb.py",
                  "scripts/06_submit_neb.py", "scripts/09_submit_dft_sella.py",
                  "scripts/11_submit_dft_vib.py", "scripts/12_submit_dft_irc.py",
                  "mace_ft/03_check_models.py",
                  "tests/harmonic_rule/submit.py")
SETTINGS_MODULES = ("settings", "dft_settings", "ft_settings", "machine")


def tree_of(relative):
    with open(os.path.join(REPO, relative)) as handle:
        return ast.parse(handle.read())


def exits(function, *args, **kwargs):
    """The message of the SystemExit that ``function`` stops with, or None."""
    try:
        function(*args, **kwargs)
    except SystemExit as stop:
        return str(stop.code)
    return None


def fake_modules(**changes):
    """Stand-ins for the two settings modules, with every name of NEEDS."""
    values = dict(
        FRAMEWORK="MFI", CELL_RELAX_VASP_CHANGES={"xc": "pbe", "encut": 600, "ediffg": -0.01},
        CELL_RELAX_RUNS=3, MACE_MODEL="/repo/models/mace-mpa-0-medium.model", MACE_HEAD=None,
        MACE_D3=True, D3_DAMPING="bj", D3_XC="pbe",
        TS_HARMONIC_MODES={
            "ts": {"springs": ("form", "break"), "mult": {"form": 1.2, "break": 1.2},
                   "free_relax": False},
            "initial": {"springs": ("break",), "mult": {"form": 1.0, "break": 1.0},
                        "free_relax": True}},
        TS_HARMONIC_FREE_STEPS=300, TS_HARMONIC_BOND_CUTOFF=1.25, TS_HARMONIC_K=30.0,
        TS_HARMONIC_FRAMEWORK_RADIUS=4.0,
        TS_HARMONIC_STEPS={"framework": 100, "spectators": 20, "reacting": 100},
        TS_HARMONIC_MAX_CYCLES=3, TS_HARMONIC_E_TOL=0.01, TS_HARMONIC_FMAX=0.05,
        TS_SELLA_FMAX=0.05, TS_SELLA_STEPS=300, TS_SELLA_INTERNAL=False,
        TS_SELLA_FREE_RADIUS=4.0, TS_SELLA_VIB_DELTA=0.01, TS_SELLA_IMAG_CUTOFF=50.0,
        TS_SELLA_MODE_MIN=0.2, MODEL="mpa0", ROUND="round2", SITES=["T1", "T2"],
        TS_SELLA_STARTS=("harmonic",), NEB_IMAGES_BEFORE=10, NEB_IMAGES_AFTER=10,
        NEB_INTERPOLATION="idpp", NEB_FREE_RADIUS=4.0, NEB_RELAX_ENDPOINTS=True,
        NEB_SPRING=0.1, NEB_METHOD="improvedtangent", NEB_FMAX_ROUGH=0.25,
        NEB_STEPS_ROUGH=300, NEB_CLIMB=True, NEB_FMAX=0.05, NEB_STEPS=1000, NEB_TS_RMSD=0.25,
        NEB_TS_BOND=0.25, NEB_MIN_DEPTH=0.05, DFT_SELLA_FMAX=0.05, DFT_SELLA_STEPS=200,
        DFT_SELLA_INTERNAL=False, DFT_SELLA_OPTIONS={"rho_inc": 1.5, "eta": 5e-3},
        DFT_SELLA_VASP_CHANGES={"lwave": True}, DFT_SELLA_KEEP_WAVECAR=False,
        DFT_VIB_DELTA=0.02, DFT_VIB_IMAG_CUTOFF=50.0, DFT_VIB_VASP_CHANGES={"lwave": True},
        DFT_VIB_KEEP_WAVECAR=False, DFT_IRC_PUSH=0.2, DFT_IRC_FMAX=0.05, DFT_IRC_STEPS=300,
        DFT_IRC_VASP_CHANGES={"lwave": True}, DFT_IRC_KEEP_WAVECAR=False, DFT_DEVICE="gpu",
        SP_VASP={"xc": "rpbe", "ivdw": 12, "encut": 400, "prec": "Normal", "ediff": 1e-6,
                 "ismear": 0, "sigma": 0.05, "nelm": 200, "lwave": False,
                 "kpts": (1, 1, 1), "gamma": True},
        GPU_VASP_CHANGES={"nsim": 16})
    values.update(changes)
    module = types.SimpleNamespace(**values)
    return {"settings": module, "dft_settings": module}


class Folder:
    """A temporary job folder."""

    def __enter__(self):
        self.path = tempfile.mkdtemp(prefix="job_settings_test_")
        return self.path

    def __exit__(self, *_):
        shutil.rmtree(self.path)


# -- the lists and the code ---------------------------------------------------

def read_names(relative):
    """The names a file reads as ``settings.<NAME>``."""
    return {node.attr for node in ast.walk(tree_of(relative))
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
            and node.value.id == "settings"}


def test_lists_match_workers():
    assert set(fz.NEEDS) == set(WORKERS)
    for worker, relative in WORKERS.items():
        listed = fz.names(worker)
        assert len(listed) == len(set(listed)), "%s: a name is two times in NEEDS" % worker
        used = read_names(relative)
        assert used == set(listed), (
            "%s: the code reads %s that are not in NEEDS; NEEDS has %s that the code "
            "does not read" % (worker, sorted(used - set(listed)), sorted(set(listed) - used)))


def test_workers_read_no_settings_file():
    """A worker imports none of the settings modules, and reads its settings
    under the one name ``settings``. Step 5 imports settings.py only in its
    by-hand branch."""
    for worker, relative in WORKERS.items():
        tree = tree_of(relative)
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported += [(alias.name, node) for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                imported.append((node.module, node))
        found = [(name, node) for name, node in imported if name in SETTINGS_MODULES]
        if worker == "05_collect_neb.py":
            assert [name for name, _ in found] == ["settings"]
            branch = [node for node in tree.body if isinstance(node, ast.If)
                      and found[0][1] in node.orelse]
            assert len(branch) == 1, "import settings must be the by-hand branch only"
        else:
            assert not found, "%s imports %s" % (worker, [name for name, _ in found])
        other = {node.value.id for node in ast.walk(tree)
                 if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                 and node.value.id in ("ds", "fs", "dft_settings", "ft_settings", "machine")}
        assert not other, "%s reads from %s" % (worker, sorted(other))


def test_names_are_in_the_settings_files():
    for source, relative in fz.SOURCES.items():
        assigned = {target.id for node in ast.walk(tree_of(relative))
                    if isinstance(node, ast.Assign) for target in node.targets
                    if isinstance(target, ast.Name)}
        for worker, needs in fz.NEEDS.items():
            missing = [name for name in needs.get(source, ()) if name not in assigned]
            assert not missing, "%s: %s not in %s" % (worker, missing, relative)


def test_job_scripts_set_no_settings_variable():
    """No job.sh template gives a setting to the job through the environment."""
    for relative in SUBMIT_SCRIPTS:
        with open(os.path.join(REPO, relative)) as handle:
            assert "export PYNTAZ_JOB" not in handle.read(), relative


# -- write and read -------------------------------------------------------------

def test_round_trip():
    modules = fake_modules()
    for worker in fz.NEEDS:
        with Folder() as folder:
            fz.write(folder, worker, modules, "scripts/test.py")
            job = fz.read(folder, worker)
            assert list(vars(job)) == fz.names(worker)
            for name in fz.names(worker):
                value = getattr(modules["settings"], name)
                assert getattr(job, name) == value, name
                assert repr(getattr(job, name)) == repr(value), name     # tuple stays tuple
            assert fz.different(folder, worker, modules) == []


def test_real_settings_round_trip():
    """Every name of NEEDS, with the values of the real settings files."""
    try:
        import ase  # noqa: F401
    except ImportError:
        print("  skipped: ase is not installed")
        return
    sys.path.insert(0, os.path.join(REPO, "dft"))
    import dft_settings
    import settings
    modules = {"settings": settings, "dft_settings": dft_settings}
    for worker in fz.NEEDS:
        with Folder() as folder:
            fz.write(folder, worker, modules, "scripts/test.py")
            job = fz.read(folder, worker)
            for source, wanted in fz.NEEDS[worker].items():
                for name in wanted:
                    assert getattr(job, name) == getattr(modules[source], name), name
                    assert repr(getattr(job, name)) == repr(getattr(modules[source], name))


def test_a_file_is_never_written_again():
    worker = "dft_vib_one.py"
    with Folder() as folder:
        assert fz.prepare(folder, worker, fake_modules(), "a.py", True) is None      # written
        with open(fz.path_in(folder)) as handle:
            first = handle.read()
        changed = fake_modules(DFT_VIB_DELTA=0.015, GPU_VASP_CHANGES={"nsim": 8})
        assert fz.prepare(folder, worker, changed, "a.py", True) == ["DFT_VIB_DELTA",
                                                                     "GPU_VASP_CHANGES"]
        assert fz.prepare(folder, worker, fake_modules(), "a.py", True) == []        # kept, equal
        with open(fz.path_in(folder)) as handle:
            assert handle.read() == first
        assert "never written again" in exits(fz.write, folder, worker, changed, "a.py")
        assert fz.read(folder, worker).DFT_VIB_DELTA == 0.02
        assert "DFT_VIB_DELTA" in fz.kept_note(["DFT_VIB_DELTA"])


def test_a_dry_run_writes_nothing():
    with Folder() as folder:
        assert fz.prepare(folder, "neb_one.py", fake_modules(), "a.py", False) is None
        assert os.listdir(folder) == []
        job = fz.values_for(folder, "neb_one.py", fake_modules())    # what a new file would hold
        assert job.NEB_STEPS == 1000


def test_a_change_by_hand_is_read():
    worker = "dft_vib_one.py"
    with Folder() as folder:
        fz.write(folder, worker, fake_modules(), "a.py")
        path = fz.path_in(folder)
        with open(path) as handle:
            text = handle.read()
        assert "DFT_VIB_VASP_CHANGES = {'lwave': True}\n" in text
        with open(path, "w") as handle:
            handle.write(text.replace("DFT_VIB_VASP_CHANGES = {'lwave': True}",
                                      "DFT_VIB_VASP_CHANGES = {'lwave': True, 'nelm': 400}"))
        assert fz.read(folder, worker).DFT_VIB_VASP_CHANGES == {"lwave": True, "nelm": 400}
        assert fz.different(folder, worker, fake_modules()) == ["DFT_VIB_VASP_CHANGES"]
        assert fz.values_for(folder, worker, fake_modules()).DFT_VIB_VASP_CHANGES["nelm"] == 400


def test_a_long_dict_has_one_key_per_line():
    with Folder() as folder:
        fz.write(folder, "dft_vib_one.py", fake_modules(), "a.py")
        with open(fz.path_in(folder)) as handle:
            text = handle.read()
        assert "SP_VASP = {\n    'xc': 'rpbe',\n    'ivdw': 12,\n" in text
        assert "    'kpts': (1, 1, 1),\n    'gamma': True,\n}\n" in text
        assert "GPU_VASP_CHANGES = {'nsim': 16}\n" in text
        assert "# from scripts/settings.py\n" in text and "# from dft/dft_settings.py\n" in text


# -- what stops a job -----------------------------------------------------------

def rewrite(folder, change):
    path = fz.path_in(folder)
    with open(path) as handle:
        text = handle.read()
    with open(path, "w") as handle:
        handle.write(change(text))


def test_read_stops_on_a_wrong_file():
    worker = "dft_vib_one.py"
    with Folder() as folder:
        message = exits(fz.read, folder, worker)                       # no file
        assert message and "no job_settings.py in" in message
        fz.write(folder, worker, fake_modules(), "a.py")
        assert exits(fz.read, folder, worker) is None

        cases = (
            (lambda t: t.replace("DFT_VIB_DELTA = 0.02\n", ""), "missing: DFT_VIB_DELTA"),
            (lambda t: t.replace("DFT_VIB_DELTA", "DFT_VIB_DELT"), "DFT_VIB_DELT"),
            (lambda t: t + "NEB_STEPS = 10\n", "not read by this worker (wrong name?): NEB_STEPS"),
            (lambda t: t + "DFT_VIB_DELTA = 0.01\n", "two times"),
            (lambda t: t + "import os\n", "only lines of the form NAME = value"),
            (lambda t: t.replace("DFT_VIB_DELTA = 0.02", "DFT_VIB_DELTA = 2 * 0.01"),
             "not a plain Python value"),
            (lambda t: t.replace("DFT_VIB_DELTA = 0.02", "DFT_VIB_DELTA = 0.02)"),
             "not valid Python"),
        )
        good = open(fz.path_in(folder)).read()
        for change, expected in cases:
            rewrite(folder, change)
            message = exits(fz.read, folder, worker)
            assert message and expected in message, (expected, message)
            with open(fz.path_in(folder), "w") as handle:
                handle.write(good)


def test_write_stops_on_a_missing_or_wrong_setting():
    modules = fake_modules()
    del modules["settings"].DFT_VIB_DELTA
    with Folder() as folder:
        message = exits(fz.write, folder, "dft_vib_one.py", modules, "a.py")
        assert "DFT_VIB_DELTA in scripts/settings.py" in message
        assert os.listdir(folder) == []
        for bad in (float("nan"), float("inf"), object(), os):
            message = exits(fz.write, folder, "dft_vib_one.py",
                            fake_modules(DFT_VIB_DELTA=bad), "a.py")
            assert message and "not a plain Python value" in message, bad
            assert os.listdir(folder) == []


def test_the_question_for_a_stopped_job():
    asked = []
    real_input = builtins.input
    try:
        for answer, expected in (("yes", True), ("y", True), ("no", False), ("", False),
                                 ("maybe", False), (EOFError, False)):
            def fake_input(prompt, answer=answer):
                asked.append(prompt)
                if answer is EOFError:
                    raise EOFError
                return answer
            builtins.input = fake_input
            assert fz.confirm_new(["T1/1_rxn/pair_02/x"], "dft_vib_one.py") is expected, answer
    finally:
        builtins.input = real_input
    assert "scripts/settings.py and dft/dft_settings.py" in asked[0]


# -- the one-time script for the vib jobs of the old code ------------------------

def test_once_script_writes_the_same_file():
    path = os.path.join(REPO, "scripts", "once_write_vib_job_settings.py")
    if not os.path.isfile(path):
        print("  skipped: the one-time script is not there any more")
        return
    spec = importlib.util.spec_from_file_location("once_script", path)
    once = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(once)
    worker = once.WORKER
    assert once.FILENAME == fz.FILENAME and once.WIDTH == fz.WIDTH
    assert [(module, fz.SOURCES[module], names) for module, _, names in once.NEEDS] == \
        [(module, fz.SOURCES[module], names) for module, names in fz.NEEDS[worker].items()]
    assert [source for _, source, _ in once.NEEDS] == \
        [fz.SOURCES[module] for module in fz.NEEDS[worker]]
    modules = fake_modules()
    values = fz.current(worker, modules)
    ours = fz.file_text(worker, values, "x").splitlines()
    theirs = once.file_text(values).splitlines()
    assert ours[1:] == theirs[1:]                      # only the "Written by" line differs
    with Folder() as folder:
        with open(fz.path_in(folder), "w") as handle:
            handle.write(once.file_text(values))
        assert fz.different(folder, worker, modules) == []

    # the folders it picks: vib/ with a job.sh; it writes only with no result and no file
    with Folder() as run:
        base = os.path.join(run, "DFT_TS", "T1", "1_rxn", "pair_02", "stem")
        for name, files in (("a", ("job.sh", "job.id")), ("b", ("job.sh", "result.json")),
                            ("c", ("job.sh", "job_settings.py")), ("d", ())):
            vib = os.path.join(base + name, "quasi_irc", "vib")
            os.makedirs(os.path.join(vib, "displacements"))
            for file_name in files:
                with open(os.path.join(vib, file_name), "w") as handle:
                    handle.write("old\n")
        os.makedirs(os.path.join(base + "a", "dft_sella"))
        found = once.vib_folders(os.path.join(run, "DFT_TS"))
        assert [os.path.relpath(f, run).split(os.sep)[4] for f in found] == ["stema", "stemb",
                                                                              "stemc"]


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items())
             if name.startswith("test_") and callable(value)]
    for test in tests:
        print(test.__name__)
        test()
    print("\nall %d tests passed" % len(tests))
