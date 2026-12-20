#!/usr/bin/env python
"""DFT quasi-IRC of one TS, one side. This is the worker that job.sh runs
inside every DFT_TS/.../<stem>/quasi_irc/irc/<side>/ folder (step 12 writes
the job; <side> is forward or reverse).

    python dft_irc_one.py ../../start.xyz forward

start.xyz is the MACE NEB TS and ts_info.json sits next to it (step 10);
vib/mode.xyz next to them holds the first mode of the DFT vibrations (step
11). The TS is pushed along that mode (pyntaz.quasi_irc.push):

    forward   toward the final state: the direction of the mode in which the
              breaking bonds get longer and the forming bonds shorter
    reverse   the other direction

The mode is scaled so that the atom that moves most moves DFT_IRC_PUSH (A);
every other atom moves less, in proportion. Then BFGS relaxes the pushed
structure (pyntaz.quasi_irc.relax) until every free atom is below
DFT_IRC_FMAX, DFT_IRC_STEPS steps at most. Only the atoms in "free" of
ts_info.json move: the band's free atoms plus the atoms that vibrate in step
11, as in the DFT Sella search of step 9. VASP runs through ASE with SP_VASP
(plus GPU_VASP_CHANGES when DFT_DEVICE is "gpu") plus DFT_IRC_VASP_CHANGES
(lwave=True, so every step starts from the last wavefunction), in the vasp/
subfolder.

Every setting comes from job_settings.py in the job folder, which step 12
wrote when it submitted the job (scripts/frozen_settings.py), not from
scripts/settings.py or dft/dft_settings.py. Without that file the job stops
at once.

This is a quasi-IRC, not an IRC: the relax does not follow the reaction
path, it only finds the minimum this side falls into. start.xyz is a saddle
point of the MACE model, not of DFT, so both sides can fall into the same
minimum; step 12 then reports same_side for the TS.

The end check (pyntaz.quasi_irc.end_state) is the bond check of step 3,
with start.xyz as the structure to compare with and TS_HARMONIC_BOND_CUTOFF
as the bond limit:

    initial   every breaking bond is bonded, no forming bond is, and no other
              bond of the adsorbate is different from start.xyz
    final     every forming bond is bonded, no breaking bond is, and no other
              bond is different from start.xyz
    other     anything else

Every single point must reach EDIFF. When VASP stops at NELM first, the job
stops with an error: raise nelm in DFT_IRC_VASP_CHANGES in the
job_settings.py of this job (--resume keeps that file) and rerun step 12
with --resume.

Resuming: a job stopped by the time limit (or by the check above) leaves
progress.json without result.json. Run again (step 12 --resume): the old
relax.traj becomes relax.0.traj (then .1, ...) and the relax continues from
the last step. DFT_IRC_STEPS counts the steps of every part together. The
Hessian estimate of BFGS starts over on each resume. After a failure job.sh
deletes the big VASP files (layout.DFT_IRC_BULKY), so the resumed job starts
without a WAVECAR; after a time-out they stay.

Writes in irc/<side>/:

    relax.traj      every BFGS step with its DFT energy and forces; the first
                    frame is the pushed structure
    relax.log       the BFGS log: energy and largest force per step
    progress.json   steps so far and the geometry of the last step, written
                    again after every step (what a resume starts from)
    end.xyz         where the relax stopped, DFT energy + forces, no constraint
    result.json     state, converged, numbers; written last, so it also marks
                    the job as finished

Needs ase and numpy (no MACE, no Sella); job.sh loads the VASP module and sets
ASE_VASP_COMMAND and VASP_PP_PATH.
"""

import glob
import json
import os
import re
import shutil
import sys

import _common  # noqa: F401
import frozen_settings
import layout
import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms
from ase.io import read, write
from pyntaz.neb import displacements
from pyntaz.quasi_irc import SIDES, end_state, push, relax

WORKER = os.path.basename(__file__)
settings = None                 # the job_settings.py of the job folder; main() reads it
PART = "relax.%d.traj"          # an earlier part of a resumed relax
SAME_POSITION = 1e-5            # A, mode.xyz must hold the atoms of start.xyz this well


def load_json(path):
    with open(path) as handle:
        return json.load(handle)


def vasp_calculator(directory):
    """ASE's Vasp with SP_VASP (plus GPU_VASP_CHANGES for the GPU build) plus
    DFT_IRC_VASP_CHANGES. It raises when a single point ends without reaching
    EDIFF, so the relax never moves on forces of an unfinished SCF."""
    from ase.calculators.vasp import Vasp

    params = dict(settings.SP_VASP)
    if settings.DFT_DEVICE == "gpu":
        params.update(settings.GPU_VASP_CHANGES)
    params.update(settings.DFT_IRC_VASP_CHANGES)

    class CheckedVasp(Vasp):
        def calculate(self, *args, **kwargs):
            super().calculate(*args, **kwargs)
            if not self.converged:
                raise RuntimeError(
                    "SCF stopped before EDIFF (nelm %s), see %s/OUTCAR: raise nelm in "
                    "DFT_IRC_VASP_CHANGES in the %s of this job, then rerun step 12 "
                    "with --resume"
                    % (params.get("nelm"), self.directory, frozen_settings.FILENAME))

    return CheckedVasp(directory=directory, **params), params


def read_frames(path):
    """Every frame of a trajectory, [] when it is missing, empty or unreadable
    (a job killed while writing can leave a broken last frame)."""
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return []
    try:
        return read(path, ":")
    except Exception as error:                          # noqa: BLE001
        print("  could not read %s (%s); ignoring it" % (path, error))
        return []


def earlier_parts(out_dir):
    """Paths of relax.<k>.traj in order of k."""
    found = glob.glob(os.path.join(out_dir, "relax.*.traj"))
    number = re.compile(r"relax\.(\d+)\.traj$")
    keyed = [(int(number.search(p).group(1)), p) for p in found if number.search(p)]
    return [p for _, p in sorted(keyed)]


def rotate_trajectory(out_dir):
    """Move a leftover relax.traj to the next relax.<k>.traj; return every
    earlier part, oldest first."""
    current = os.path.join(out_dir, layout.DFT_IRC_TRAJECTORY)
    parts = earlier_parts(out_dir)
    if os.path.isfile(current) and os.path.getsize(current) > 0:
        target = os.path.join(out_dir, PART % len(parts))
        shutil.move(current, target)
        parts.append(target)
    elif os.path.exists(current):
        os.remove(current)
    return parts


def load_progress(path):
    """(steps done, positions of the last step or None)."""
    if not os.path.isfile(path):
        return 0, None
    progress = load_json(path)
    return int(progress["steps"]), np.array(progress["positions"])


def save_progress(path, steps, positions):
    """Write-then-rename, so a job killed mid-write leaves the old file."""
    with open(path + ".tmp", "w") as handle:
        json.dump({"steps": int(steps), "positions": positions.tolist()}, handle)
    os.replace(path + ".tmp", path)


def read_mode(path, ts):
    """The first mode of step 11 (natoms x 3) from vib/mode.xyz, and its
    frequency (cm-1, negative: imaginary). Stops when the file is not of the
    atoms of ``ts``."""
    if not os.path.isfile(path):
        sys.exit("%s not found -- run scripts/11_submit_dft_vib.py first" % path)
    atoms = read(path)
    if "mode" not in atoms.arrays:
        sys.exit('%s has no per-atom array "mode"' % path)
    if (len(atoms) != len(ts) or atoms.get_chemical_symbols() != ts.get_chemical_symbols()
            or float(displacements(ts, atoms).max()) > SAME_POSITION):
        sys.exit("%s does not hold the atoms of start.xyz: run step 11 again for this TS"
                 % path)
    return np.array(atoms.arrays["mode"], dtype=float), atoms.info.get("mode_frequency")


def main(start_path, side):
    global settings
    if side not in SIDES:
        sys.exit("side must be one of %s, not %r" % (", ".join(SIDES), side))
    folder = os.path.dirname(os.path.abspath(start_path))          # quasi_irc/
    out_dir = os.path.join(folder, layout.DFT_IRC_DIR, side)
    settings = frozen_settings.read(out_dir, WORKER)   # first: stops when it is missing
    info = load_json(os.path.join(folder, layout.TS_COLLECT_INFO))
    free = info["atoms"]["free"]
    n_framework = info["atoms"]["n_framework"]
    oxygens = info["site"]["oxygens"]
    bonds = [(b["indices"][0], b["indices"][1], b["change"]) for b in info["bonds"]]
    names = [b["name"] for b in info["bonds"]]

    ts = read(start_path)
    try:
        e_mace = float(ts.get_potential_energy())
    except Exception:                                    # noqa: BLE001
        e_mace = None
    mode, frequency = read_mode(os.path.join(folder, layout.DFT_VIB_DIR, layout.DFT_VIB_MODE),
                                ts)
    held = sorted(set(np.flatnonzero(np.abs(mode).sum(axis=1) > 0).tolist()) - set(free))
    if held:
        sys.exit('atoms %s move in the mode but are not in "free" of ts_info.json' % held)
    pushed, sign, score = push(ts, mode, bonds, side, size=settings.DFT_IRC_PUSH)

    parts = rotate_trajectory(out_dir)
    progress_path = os.path.join(out_dir, layout.DFT_IRC_PROGRESS)
    done_steps, positions = load_progress(progress_path)
    atoms = ts.copy()
    atoms.set_positions(pushed if positions is None else positions)
    print("%s   %s" % (info["id"], info["where"]["reaction"]))
    print("%s: pushed %.2f A along %smode%s; free atoms %d; %s"
          % (side, settings.DFT_IRC_PUSH, "+" if sign > 0 else "-",
             "" if frequency is None else " (the mode of %.0f cm-1)" % frequency, len(free),
             "resuming after %d steps (%d earlier part(s))" % (done_steps, len(parts))
             if positions is not None else "new relax"))

    calc, params = vasp_calculator(os.path.join(out_dir, layout.DFT_IRC_VASP))
    remaining = settings.DFT_IRC_STEPS - done_steps
    if remaining > 0:
        search = relax(
            atoms, calc, free, fmax=settings.DFT_IRC_FMAX, max_steps=remaining,
            logfile=os.path.join(out_dir, layout.DFT_IRC_LOG),
            trajectory=os.path.join(out_dir, layout.DFT_IRC_TRAJECTORY),
            observer=lambda a, n: save_progress(progress_path, done_steps + n, a.positions))
        new_steps = search["n_steps"]
    else:
        print("DFT_IRC_STEPS (%d) already used up" % settings.DFT_IRC_STEPS)
        atoms.pbc = True
        atoms.set_constraint(FixAtoms(indices=[a for a in range(len(atoms))
                                               if a not in set(free)]))
        atoms.calc = calc
        new_steps = 0

    energy = float(atoms.get_potential_energy())
    largest = float(np.linalg.norm(atoms.get_forces(), axis=1).max())  # fixed atoms read 0
    converged = largest < settings.DFT_IRC_FMAX
    forces = atoms.get_forces(apply_constraint=False)

    end = atoms.copy()
    end.set_constraint()
    end.calc = SinglePointCalculator(end, energy=energy, forces=forces)
    write(os.path.join(out_dir, layout.DFT_IRC_STRUCTURE), end, format="extxyz")

    first_frames = read_frames(parts[0] if parts else
                               os.path.join(out_dir, layout.DFT_IRC_TRAJECTORY))
    e_pushed = float(first_frames[0].get_potential_energy()) if first_frames else None
    state, report, other = end_state(ts, end, bonds, n_framework, sites=oxygens,
                                     cutoff=settings.TS_HARMONIC_BOND_CUTOFF)
    adsorbate = np.arange(n_framework, len(atoms))
    moved = displacements(ts, end)

    print("\n%-26s %8s %8s  %s" % ("bond", "TS", "end", "at the end"))
    for name, (i, j, _, length, bonded) in zip(names, report):
        print("%-26s %8.3f %8.3f  %s" % (name, ts.get_distance(i, j, mic=True), length,
                                         "bonded" if bonded else "not bonded"))
    for i, j, what in other:
        print("other bond %s: %s%d-%s%d" % (what, end[i].symbol, i, end[j].symbol, j))
    print("\nrelax  %d steps (%d this part), fmax %.3f eV/A, %s"
          % (done_steps + new_steps, new_steps, largest,
             "converged" if converged else "NOT converged"))
    print("moved from the TS: adsorbate RMSD %.3f A, largest %.3f A"
          % (float(np.sqrt(np.mean(moved[adsorbate] ** 2))), float(moved.max())))
    print("state: %s" % state)

    if not settings.DFT_IRC_KEEP_WAVECAR:
        for name in layout.DFT_IRC_BULKY:
            path = os.path.join(out_dir, layout.DFT_IRC_VASP, name)
            if os.path.isfile(path):
                os.remove(path)

    with open(os.path.join(out_dir, layout.TS_SELLA_RESULT), "w") as handle:
        json.dump({"id": info["id"],
                   "reaction_index": info["where"]["reaction_index"],
                   "reaction": info["where"]["reaction"],
                   "side": side, "state": state,
                   "verdict": "converged" if converged else "not_converged",
                   "converged": converged, "fmax": largest,
                   "fmax_limit": settings.DFT_IRC_FMAX,
                   "n_steps": done_steps + new_steps, "n_parts": len(parts) + 1,
                   "push": {"size": settings.DFT_IRC_PUSH, "sign": int(sign),
                            "toward_final": score, "mode_frequency": frequency},
                   "energy_mace_ts": e_mace,
                   "energy_pushed": e_pushed,
                   "energy": energy,
                   "rmsd_adsorbate": float(np.sqrt(np.mean(moved[adsorbate] ** 2))),
                   "max_displacement": float(moved.max()),
                   "bonds": [{"name": name, "change": change, "indices": [i, j],
                              "ts": round(float(ts.get_distance(i, j, mic=True)), 3),
                              "end": round(length, 3), "bonded": bonded}
                             for name, (i, j, change, length, bonded) in zip(names, report)],
                   "other_bonds": [[i, j, what] for i, j, what in other],
                   "bond_cutoff": settings.TS_HARMONIC_BOND_CUTOFF,
                   "n_free": len(free),
                   "vasp": {k: params.get(k) for k in ("xc", "ivdw", "encut", "prec", "ediff",
                                                       "lreal", "ispin", "kpts")}},
                  handle, indent=2)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
