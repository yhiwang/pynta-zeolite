#!/usr/bin/env python
"""DFT relax of the pure-silica supercell of one framework: positions, cell
shape and cell volume. This is the worker that job.sh runs in
runs/DFT_cell/<FRAMEWORK>/ (step 0 writes the job).

    python relax_cell_one.py start.xyz

start.xyz is the IZA supercell before the Al swap (step 0 writes it). VASP
runs through ASE in the vasp/ subfolder, with SP_VASP (plus GPU_VASP_CHANGES
when DFT_DEVICE is "gpu") plus CELL_RELAX_VASP_CHANGES. VASP does the relax
itself (ISIF, IBRION, NSW, EDIFFG): ASE only writes the inputs, starts VASP
and reads the last structure back.

Every setting comes from job_settings.py next to start.xyz, which step 0 wrote
when it submitted the job (scripts/frozen_settings.py), not from
scripts/settings.py or dft/dft_settings.py. Without that file the job stops at
once.

VASP keeps the plane-wave basis of its start cell during a run. So the relax
is CELL_RELAX_RUNS VASP runs in sequence, each from the structure of the run
before, with a new basis for that cell. Writes next to start.xyz:

    relaxed.xyz     the structure after the last finished run, in the atom
                    order of start.xyz, with the DFT energy, forces and stress
    progress.json   one entry for each finished run: ionic steps, cell,
                    energy, largest force, pressure; rewritten after every run
    result.json     the cell before and after, the change and every run;
                    written last, so it also marks the job as finished

"converged" in result.json means that the last VASP run reached EDIFFG
before NSW ionic steps. The table of the runs shows if the cell still
changed in the last run. A run in which a self-consistency loop stopped at
NELM without reaching EDIFF has "scf_converged": false.

Continuing: a job stopped by the time limit leaves no result.json. When the
job runs again (step 0 tells how), it starts from vasp/CONTCAR, the last
structure VASP wrote, and does the runs that are not in progress.json. To add
runs to a finished relax, raise CELL_RELAX_RUNS in the job_settings.py of the
job (step 0 keeps that file) and delete result.json first.

Needs ase and numpy (no MACE, no maze); job.sh loads the VASP module and sets
ASE_VASP_COMMAND and VASP_PP_PATH.
"""

import json
import os
import sys

import _common  # noqa: F401
import frozen_settings
import layout
import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write
from ase.units import GPa

sys.path.insert(0, os.path.join(_common.REPO, "dft"))
from vasp_io import read_resort, scf_converged  # noqa: E402

WORKER = os.path.basename(__file__)
settings = None                 # the job_settings.py of the job folder; main() reads it
CONTCAR = "CONTCAR"


def vasp_calculator(directory):
    """ASE's Vasp with SP_VASP (plus GPU_VASP_CHANGES for the GPU build) plus
    CELL_RELAX_VASP_CHANGES."""
    from ase.calculators.vasp import Vasp
    params = dict(settings.SP_VASP)
    if settings.DFT_DEVICE == "gpu":
        params.update(settings.GPU_VASP_CHANGES)
    params.update(settings.CELL_RELAX_VASP_CHANGES)
    return Vasp(directory=directory, **params), params


def cell_record(atoms):
    """a, b, c (A), alpha, beta, gamma (deg) and the volume (A3)."""
    return {"cellpar": [round(float(v), 4) for v in atoms.cell.cellpar()],
            "volume": round(float(atoms.get_volume()), 3)}


def load_runs(path):
    """The finished runs in progress.json, [] without the file."""
    if not os.path.isfile(path):
        return []
    with open(path) as handle:
        return json.load(handle)["runs"]


def save_runs(path, runs):
    """Write-then-rename, so a job killed mid-write leaves the old file."""
    with open(path + ".tmp", "w") as handle:
        json.dump({"runs": runs}, handle, indent=2)
    os.replace(path + ".tmp", path)


def take_contcar(atoms, vasp_dir):
    """Give ``atoms`` the positions and the cell of vasp/CONTCAR, the last
    structure VASP wrote. True when it was used; False without a readable
    CONTCAR of these atoms (then ``atoms`` is not changed)."""
    path = os.path.join(vasp_dir, CONTCAR)
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return False
    try:
        last = read(path)[read_resort(vasp_dir)]      # back in the order of start.xyz
    except Exception as error:                          # noqa: BLE001
        print("could not read %s (%s); it is not used" % (path, error))
        return False
    if list(last.symbols) != list(atoms.symbols):
        print("%s holds other atoms; it is not used" % path)
        return False
    atoms.set_cell(last.cell)
    atoms.set_positions(last.get_positions())
    return True


def pressure_kb(stress):
    """VASP's external pressure in kB from ASE's stress (eV/A3, 6 values), or
    None without a stress. Positive: the cell wants to grow."""
    if stress is None:
        return None
    return float(-np.mean(stress[:3]) / GPa * 10.0)


def main(start_path):
    global settings
    out_dir = os.path.dirname(os.path.abspath(start_path))
    settings = frozen_settings.read(out_dir, WORKER)   # first: stops when it is missing
    vasp_dir = os.path.join(out_dir, layout.CELL_VASP)
    progress_path = os.path.join(out_dir, layout.CELL_PROGRESS)
    relaxed_path = os.path.join(out_dir, layout.CELL_RELAXED)

    start = read(start_path)
    start.pbc = True
    atoms = start.copy()
    runs = load_runs(progress_path)
    continued = take_contcar(atoms, vasp_dir)
    print("%s: %d atoms, %d of %d VASP runs done; start from %s"
          % (settings.FRAMEWORK, len(atoms), len(runs), settings.CELL_RELAX_RUNS,
             os.path.join(layout.CELL_VASP, CONTCAR) if continued else layout.CELL_START))

    calc, params = vasp_calculator(vasp_dir)
    for number in range(len(runs) + 1, settings.CELL_RELAX_RUNS + 1):
        calc.calculate(atoms)          # VASP's relax; atoms gets the last positions and cell
        energy = float(calc.results["energy"])
        forces = np.array(calc.results["forces"])
        stress = calc.results.get("stress")
        runs.append(dict(cell_record(atoms), run=number,
                         ionic_steps=calc.read_number_of_ionic_steps(),
                         reached_ediffg=bool(calc.converged),
                         scf_converged=bool(scf_converged(vasp_dir)),
                         energy=energy,
                         fmax=float(np.linalg.norm(forces, axis=1).max()),
                         pressure_kB=pressure_kb(stress)))
        final = atoms.copy()
        results = {"energy": energy, "forces": forces}
        if stress is not None:
            results["stress"] = np.array(stress)
        final.calc = SinglePointCalculator(final, **results)
        write(relaxed_path, final, format="extxyz")
        save_runs(progress_path, runs)
        print("run %d: %s ionic steps, %s, fmax %.3f eV/A, volume %.1f A3"
              % (number, runs[-1]["ionic_steps"],
                 "reached EDIFFG" if runs[-1]["reached_ediffg"] else "stopped at NSW",
                 runs[-1]["fmax"], runs[-1]["volume"]))

    if not runs or not os.path.isfile(relaxed_path):
        sys.exit("no finished VASP run: CELL_RELAX_RUNS = %s" % settings.CELL_RELAX_RUNS)
    relaxed = read(relaxed_path)
    before, after = cell_record(start), cell_record(relaxed)
    last = runs[-1]
    lengths = [100.0 * (b / a - 1.0) for a, b in zip(before["cellpar"][:3], after["cellpar"][:3])]
    angles = [b - a for a, b in zip(before["cellpar"][3:], after["cellpar"][3:])]
    repeats = start.info.get("repeats")
    with open(os.path.join(out_dir, layout.CELL_RESULT), "w") as handle:
        json.dump({"framework": settings.FRAMEWORK,
                   "converged": bool(last["reached_ediffg"]),
                   "n_atoms": len(start),
                   "repeats": [int(r) for r in repeats] if repeats is not None else None,
                   "iza": before, "relaxed": after,
                   "change": {"lengths_percent": [round(v, 3) for v in lengths],
                              "angles_deg": [round(v, 3) for v in angles],
                              "volume_percent": round(
                                  100.0 * (after["volume"] / before["volume"] - 1.0), 3)},
                   "energy": last["energy"], "fmax": last["fmax"],
                   "fmax_limit": abs(params["ediffg"]) if params.get("ediffg", 0) < 0 else None,
                   "pressure_kB": last["pressure_kB"],
                   "runs": runs,
                   "vasp": {k: params.get(k) for k in ("xc", "ivdw", "encut", "prec", "ediff",
                                                       "ediffg", "isif", "ibrion", "nsw",
                                                       "isym", "ispin", "kpts")}},
                  handle, indent=2)
    print("%s: volume %.1f -> %.1f A3 (%+.2f %%), %s"
          % (settings.FRAMEWORK, before["volume"], after["volume"],
             100.0 * (after["volume"] / before["volume"] - 1.0),
             "converged" if last["reached_ediffg"] else "NOT converged"))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
