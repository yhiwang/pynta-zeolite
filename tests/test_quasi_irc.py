"""Tests of step 12, the quasi-IRC: pyntaz/quasi_irc.py and the worker
scripts/dft_irc_one.py.

    python tests/test_quasi_irc.py        (or: pytest tests/test_quasi_irc.py)

Needs ase and numpy; no VASP, no MACE. The worker runs with a toy calculator
in the place of VASP: one H between two framework oxygens in a double well.
H on the first oxygen is the initial state, H on the second the final state,
and H in the middle is the TS.
"""

import json
import os
import shutil
import sys
import tempfile
import types

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import _common  # noqa: E402,F401
import frozen_settings as fz  # noqa: E402
import layout  # noqa: E402
from ase import Atoms  # noqa: E402
from ase.calculators.calculator import Calculator, all_changes  # noqa: E402
from ase.calculators.singlepoint import SinglePointCalculator  # noqa: E402
from ase.io import read, write  # noqa: E402
from pyntaz import quasi_irc  # noqa: E402

import dft_irc_one as worker  # noqa: E402

O_A, O_B, SI, H = 0, 1, 2, 3            # atom indices; the framework is the first three
N_FRAMEWORK = 3
MIDDLE = 7.5                            # A, x of the middle between the two oxygens
WELL = 0.3                              # A, the minima are at MIDDLE -/+ WELL
BARRIER = 0.5                           # eV
BONDS = [(O_A, H, "break"), (H, O_B, "form")]


class DoubleWell(Calculator):
    """E = BARRIER ((x/WELL)^2 - 1)^2 + (y^2 + z^2) for the H (x, y, z from the
    middle) + a spring that holds every other atom where it started."""
    implemented_properties = ["energy", "forces"]

    def __init__(self, home):
        super().__init__()
        self.home = np.array(home, dtype=float)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        away = atoms.positions - self.home
        forces = -2.0 * away
        energy = float((away[:H] ** 2).sum())
        x, y, z = atoms.positions[H] - MIDDLE
        energy += BARRIER * ((x / WELL) ** 2 - 1) ** 2 + y ** 2 + z ** 2
        forces[H] = [-4 * BARRIER * x * (x ** 2 - WELL ** 2) / WELL ** 4, -2 * y, -2 * z]
        self.results = {"energy": energy, "forces": forces}


def structure(x_h=0.0):
    """The toy TS, with the H ``x_h`` from the middle."""
    return Atoms("OOSiH", positions=[[MIDDLE - 1.3, MIDDLE, MIDDLE],
                                    [MIDDLE + 1.3, MIDDLE, MIDDLE], [3.0, 3.0, 3.0],
                                    [MIDDLE + x_h, MIDDLE, MIDDLE]],
                 cell=[15.0, 15.0, 15.0], pbc=True)


def mode_of(scale=-0.7):
    """A mode along x on the H only, at any scale and sign."""
    mode = np.zeros((4, 3))
    mode[H, 0] = scale
    return mode


# -- pyntaz/quasi_irc.py --------------------------------------------------------

def test_push_goes_to_the_final_state():
    ts = structure()
    for scale in (-0.7, 0.4):                       # the sign of the mode as given
        mode = mode_of(scale)
        forward, sign, score = quasi_irc.push(ts, mode, BONDS, "forward", size=0.2)
        reverse, other_sign, _ = quasi_irc.push(ts, mode, BONDS, "reverse", size=0.2)
        assert sign == -other_sign and sign == (1 if scale > 0 else -1)
        assert (score > 0) == (scale > 0)
        assert abs(forward[H, 0] - (MIDDLE + 0.2)) < 1e-12      # toward O_B: the final state
        assert abs(reverse[H, 0] - (MIDDLE - 0.2)) < 1e-12
        assert np.allclose(forward[:H], ts.positions[:H])        # mode is zero there
    assert np.allclose(ts.positions, structure().positions)      # ts itself did not move


def test_push_scales_to_the_atom_that_moves_most():
    ts = structure()
    mode = mode_of(0.5)
    mode[O_B] = [0.1, 0.0, 0.0]
    pushed, _, _ = quasi_irc.push(ts, mode, BONDS, "forward", size=0.3)
    moved = np.linalg.norm(pushed - ts.positions, axis=1)
    assert abs(moved[H] - 0.3) < 1e-12 and abs(moved[O_B] - 0.06) < 1e-12
    for bad in (lambda: quasi_irc.push(ts, np.zeros((4, 3)), BONDS, "forward"),
                lambda: quasi_irc.push(ts, mode, BONDS, "sideways")):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("no ValueError")


def test_end_state():
    ts = structure()
    for x_h, expected in ((-WELL, "initial"), (WELL, "final"), (0.0, "other")):
        state, report, other = quasi_irc.end_state(ts, structure(x_h), BONDS, N_FRAMEWORK,
                                                   sites=(O_A, O_B))
        assert state == expected, (x_h, state)
        assert [entry[:3] for entry in report] == BONDS and other == []
        assert [entry[4] for entry in report] == [x_h < 0, x_h > 0]
    far = structure(WELL)                           # the H leaves both oxygens
    far.positions[H] += [0.0, 3.0, 0.0]
    assert quasi_irc.end_state(ts, far, BONDS, N_FRAMEWORK, sites=(O_A, O_B))[0] == "other"


def test_verdict():
    def end(state, converged=True):
        return {"state": state, "converged": converged}
    assert quasi_irc.verdict(end("final"), end("initial")) == "connected"
    assert quasi_irc.verdict(end("initial"), end("final")) == "connected"
    assert quasi_irc.verdict(end("final"), end("final")) == "same_side"
    assert quasi_irc.verdict(end("initial"), end("initial")) == "same_side"
    assert quasi_irc.verdict(end("final"), end("other")) == "other_state"
    assert quasi_irc.verdict(end("other"), end("other")) == "other_state"
    assert quasi_irc.verdict(end("final"), end("initial", False)) == "not_converged"


def test_relax_moves_only_the_free_atoms():
    atoms = structure(0.2)
    atoms.positions[O_A] += [0.0, 0.1, 0.0]         # off its spring, but not free
    before = atoms.positions.copy()
    seen = []
    out = quasi_irc.relax(atoms, DoubleWell(structure().positions), [O_B, H], fmax=0.01,
                          max_steps=100, observer=lambda a, n: seen.append(n))
    assert out["converged"] and out["fmax"] < 0.01
    assert abs(atoms.positions[H, 0] - (MIDDLE + WELL)) < 0.01
    assert np.allclose(atoms.positions[[O_A, SI]], before[[O_A, SI]])
    assert seen[0] == 0 and seen[-1] == out["n_steps"] == len(seen) - 1


# -- scripts/dft_irc_one.py with the toy calculator --------------------------------

def job_values(**changes):
    values = dict(DFT_IRC_PUSH=0.2, DFT_IRC_FMAX=0.01, DFT_IRC_STEPS=100,
                  DFT_IRC_VASP_CHANGES={"lwave": True}, DFT_IRC_KEEP_WAVECAR=False,
                  TS_HARMONIC_BOND_CUTOFF=1.25, DFT_DEVICE="gpu",
                  SP_VASP={"xc": "rpbe", "encut": 400, "nelm": 200, "kpts": (1, 1, 1)},
                  GPU_VASP_CHANGES={"nsim": 16})
    values.update(changes)
    module = types.SimpleNamespace(**values)
    return {"settings": module, "dft_settings": module}


class TsFolder:
    """A temporary quasi_irc/ folder of the toy TS, as steps 10 and 11 leave
    it, with a job_settings.py in both side folders. ``x_h``: where the
    "MACE TS" start.xyz has its H, from the middle."""

    def __init__(self, x_h=0.0, **changes):
        self.x_h, self.changes = x_h, changes

    def __enter__(self):
        self.path = tempfile.mkdtemp(prefix="quasi_irc_test_")
        ts = structure(self.x_h)
        ts.calc = SinglePointCalculator(ts, energy=-1.0, forces=np.zeros((4, 3)))
        self.start = os.path.join(self.path, layout.TS_START)
        write(self.start, ts, format="extxyz")
        with open(os.path.join(self.path, layout.TS_COLLECT_INFO), "w") as handle:
            json.dump({"id": "T1/0_rxn/pair_00/toy",
                       "where": {"reaction_index": 0, "reaction": "H-Z <=> Z-H"},
                       "site": {"oxygens": [O_A, O_B]},
                       "atoms": {"n_framework": N_FRAMEWORK, "free": [O_A, O_B, H],
                                 "vib": [O_A, O_B, H]},
                       "bonds": [{"name": "%s %d-%d" % (change, i, j), "change": change,
                                  "indices": [i, j]} for i, j, change in BONDS]}, handle)
        vib = os.path.join(self.path, layout.DFT_VIB_DIR)
        os.makedirs(vib)
        with_mode = read(self.start)
        with_mode.new_array("mode", mode_of())
        with_mode.info["mode_frequency"] = -250.0
        write(os.path.join(vib, layout.DFT_VIB_MODE), with_mode, format="extxyz")
        for side in layout.DFT_IRC_SIDES:
            os.makedirs(self.side(side))
            fz.write(self.side(side), worker.WORKER, job_values(**self.changes), "test")
        return self

    def __exit__(self, *_):
        shutil.rmtree(self.path)

    def side(self, side):
        return os.path.join(self.path, layout.DFT_IRC_DIR, side)

    def run(self, side):
        """The worker on one side, with the toy calculator for VASP. Returns
        its result.json."""
        home = structure().positions
        vasp_dir = os.path.join(self.side(side), layout.DFT_IRC_VASP)
        os.makedirs(vasp_dir, exist_ok=True)
        with open(os.path.join(vasp_dir, "WAVECAR"), "w") as handle:
            handle.write("big\n")
        real = worker.vasp_calculator
        worker.vasp_calculator = lambda directory: (DoubleWell(home), {"xc": "toy"})
        real_stdout = sys.stdout
        try:
            with open(os.devnull, "w") as quiet:
                sys.stdout = quiet
                worker.main(self.start, side)
        finally:
            sys.stdout = real_stdout
            worker.vasp_calculator = real
        with open(os.path.join(self.side(side), layout.TS_SELLA_RESULT)) as handle:
            return json.load(handle)


def test_worker_connects_the_two_states():
    with TsFolder() as folder:
        results = {side: folder.run(side) for side in layout.DFT_IRC_SIDES}
        for side, state, x_end in (("forward", "final", WELL), ("reverse", "initial", -WELL)):
            result = results[side]
            assert result["state"] == state and result["converged"], result
            assert result["side"] == side and result["verdict"] == "converged"
            assert result["push"]["size"] == 0.2 and result["push"]["mode_frequency"] == -250.0
            assert result["push"]["sign"] == (-1 if side == "forward" else 1)   # mode points to O_A
            assert result["energy_mace_ts"] == -1.0 and result["other_bonds"] == []
            assert abs(result["energy"]) < 1e-3                  # the bottom of the well
            assert abs(result["energy_pushed"] - BARRIER * ((0.2 / WELL) ** 2 - 1) ** 2) < 1e-9
            assert [b["bonded"] for b in result["bonds"]] == [state == "initial",
                                                              state == "final"]
            end = read(os.path.join(folder.side(side), layout.DFT_IRC_STRUCTURE))
            assert abs(end.positions[H, 0] - (MIDDLE + x_end)) < 0.01
            assert not end.constraints and abs(end.get_potential_energy()) < 1e-3
            frames = read(os.path.join(folder.side(side), layout.DFT_IRC_TRAJECTORY), ":")
            assert len(frames) == result["n_steps"] + 1
            assert abs(abs(frames[0].positions[H, 0] - MIDDLE) - 0.2) < 1e-9   # the push
            assert not os.path.exists(os.path.join(folder.side(side), layout.DFT_IRC_VASP,
                                                   "WAVECAR"))
        assert quasi_irc.verdict(results["forward"], results["reverse"]) == "connected"


def test_worker_reports_the_same_side():
    """start.xyz is not on the barrier: the H is 0.25 A toward the final
    state, so the reverse push (0.2 A) does not cross the top."""
    with TsFolder(x_h=0.25) as folder:
        results = {side: folder.run(side) for side in layout.DFT_IRC_SIDES}
        assert [results[side]["state"] for side in layout.DFT_IRC_SIDES] == ["final", "final"]
        assert quasi_irc.verdict(results["forward"], results["reverse"]) == "same_side"


def test_worker_resumes():
    with TsFolder(DFT_IRC_STEPS=2) as folder:
        side = folder.side("forward")
        first = folder.run("forward")
        assert first["verdict"] == "not_converged" and first["n_steps"] == 2
        assert first["n_parts"] == 1 and not first["converged"]
        with open(os.path.join(side, layout.DFT_IRC_PROGRESS)) as handle:
            progress = json.load(handle)
        assert progress["steps"] == 2

        # as the docstring of step 12 says: raise the steps, delete the result, run again
        path = fz.path_in(side)
        with open(path) as handle:
            text = handle.read()
        with open(path, "w") as handle:
            handle.write(text.replace("DFT_IRC_STEPS = 2", "DFT_IRC_STEPS = 100"))
        os.remove(os.path.join(side, layout.TS_SELLA_RESULT))
        second = folder.run("forward")
        assert second["converged"] and second["state"] == "final" and second["n_parts"] == 2
        assert second["n_steps"] > 2
        assert second["energy_pushed"] == first["energy_pushed"]      # of the first part
        earlier = read(os.path.join(side, "relax.0.traj"), ":")
        later = read(os.path.join(side, layout.DFT_IRC_TRAJECTORY), ":")
        assert len(earlier) == 3
        assert np.allclose(later[0].positions, progress["positions"])  # continues, no new push
        assert len(earlier) + len(later) == second["n_steps"] + 2

        # steps used up: a run with nothing left still writes the end and the result
        with open(path, "w") as handle:
            handle.write(text.replace("DFT_IRC_STEPS = 2", "DFT_IRC_STEPS = %d"
                                      % second["n_steps"]))
        os.remove(os.path.join(side, layout.TS_SELLA_RESULT))
        third = folder.run("forward")
        assert third["n_steps"] == second["n_steps"] and third["n_parts"] == 3


def test_worker_stops_on_a_wrong_start():
    def stops(function, *args):
        try:
            function(*args)
        except SystemExit as stop:
            return str(stop.code)
        return None

    with TsFolder() as folder:
        assert "side must be one of" in stops(worker.main, folder.start, "sideways")
        mode_path = os.path.join(folder.path, layout.DFT_VIB_DIR, layout.DFT_VIB_MODE)
        moved = read(mode_path)
        moved.positions[H] += [0.0, 0.01, 0.0]                  # mode.xyz of another geometry
        write(mode_path, moved, format="extxyz")
        assert "does not hold the atoms of start.xyz" in stops(worker.main, folder.start,
                                                               "forward")
        os.remove(mode_path)
        assert "run scripts/11_submit_dft_vib.py first" in stops(worker.main, folder.start,
                                                                 "forward")
        os.remove(fz.path_in(folder.side("reverse")))
        assert "no job_settings.py in" in stops(worker.main, folder.start, "reverse")
        for side in layout.DFT_IRC_SIDES:                       # nothing was written
            assert not os.path.exists(os.path.join(folder.side(side), layout.TS_SELLA_RESULT))


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items())
             if name.startswith("test_") and callable(value)]
    for test in tests:
        print(test.__name__)
        test()
    print("\nall %d tests passed" % len(tests))
