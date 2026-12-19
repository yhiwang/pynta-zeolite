#!/usr/bin/env python
"""DFT vibrations at one TS that step 10 collected. This is the worker that
job.sh runs inside every DFT_TS/.../<stem>/quasi_irc/vib/ folder (step 11
writes the job).

    python dft_vib_one.py ../start.xyz

start.xyz is the MACE NEB TS (step 7's ts.xyz) and ts_info.json sits
next to it (both copied there by step 10). Finite differences with ASE's
Vibrations (pyntaz.ts_sella.frequency_check): every vibrating atom moves
+-DFT_VIB_DELTA along x, y and z, one VASP single point each, 6 n + 1 in all.
VASP runs through ASE with SP_VASP (plus GPU_VASP_CHANGES when DFT_DEVICE is
"gpu") plus DFT_VIB_VASP_CHANGES, in the vasp/ subfolder.

Every setting comes from job_settings.py in vib/, which step 11 wrote when it
submitted the job (scripts/frozen_settings.py), not from scripts/settings.py
or dft/dft_settings.py. Without that file the job stops at once.

Vibrating atoms (every other atom stays where it is): the list "vib" that
step 7 wrote into ts_info.json,

    the adsorbate          index >= n_framework
    the seated oxygens     the framework O the adsorbate reacts with (site.oxygens)

Step 7 also puts every atom of "vib" into "free" (the band's free atoms plus
"vib"). The job stops if that is not so.

start.xyz is a saddle point of the MACE model, not of DFT: DFT forces are
left on its atoms. The harmonic analysis is exact only at a stationary point,
so here the low modes are not reliable and the count of imaginary modes can
be wrong; the verdict is a rough check of the MACE TS.

Every single point must reach EDIFF. When VASP stops at NELM first, the job
stops with an error before that displacement goes into the cache: raise nelm
in DFT_VIB_VASP_CHANGES in the job_settings.py of this job (--resume keeps
that file) and rerun step 11 with --resume.

Resuming: a job stopped by the time limit (or by the check above) keeps every
finished displacement in displacements/; step 11 --resume continues with the
rest (the empty file of the unfinished one is removed first). After a failure
job.sh deletes the big VASP files (layout.DFT_VIB_BULKY), so the resumed job
starts without a WAVECAR; after a time-out they stay. The cache is
only valid for this start.xyz and these settings: to redo a finished
vibration (other settings), delete the whole vib/ folder.

Writes in vib/:

    displacements/        ASE's cache, one file per displacement
    displacements.0.traj  the first mode as an animation, for ase gui
    mode.xyz              start.xyz with the first mode as the per-atom array
                          "mode" (step 12 pushes along it); its energy and
                          forces are those of start.xyz, so MACE values
    result.json           verdict, frequencies, vibrating atoms; written last,
                          so it also marks the job as finished

verdict
    first_order    exactly one imaginary mode above DFT_VIB_IMAG_CUTOFF
    minimum        none
    higher_order   two or more

Needs ase and numpy (no MACE, no Sella); job.sh loads the VASP module and sets
ASE_VASP_COMMAND and VASP_PP_PATH.
"""

import json
import os
import sys

import _common  # noqa: F401
import frozen_settings
import layout
import numpy as np
from ase.io import read, write
from pyntaz.ts_sella import frequency_check

WORKER = os.path.basename(__file__)
settings = None                 # the job_settings.py of the job folder; main() reads it


def load_json(path):
    with open(path) as handle:
        return json.load(handle)


def vasp_calculator(directory):
    """ASE's Vasp with SP_VASP (plus GPU_VASP_CHANGES for the GPU build) plus
    DFT_VIB_VASP_CHANGES. It raises when a single point ends without reaching
    EDIFF, so that displacement is never stored."""
    from ase.calculators.vasp import Vasp

    params = dict(settings.SP_VASP)
    if settings.DFT_DEVICE == "gpu":
        params.update(settings.GPU_VASP_CHANGES)
    params.update(settings.DFT_VIB_VASP_CHANGES)

    class CheckedVasp(Vasp):
        def calculate(self, *args, **kwargs):
            super().calculate(*args, **kwargs)
            if not self.converged:
                raise RuntimeError(
                    "SCF stopped before EDIFF (nelm %s), see %s/OUTCAR: raise nelm in "
                    "DFT_VIB_VASP_CHANGES in the %s of this job, then rerun step 11 "
                    "with --resume"
                    % (params.get("nelm"), self.directory, frozen_settings.FILENAME))

    return CheckedVasp(directory=directory, **params), params


def vibrating_atoms(info):
    """{"adsorbate", "framework"}: the "vib" list of ts_info.json, split at
    n_framework. Stops when the list is missing or an atom of it is not in
    "free"."""
    n_framework = info["atoms"]["n_framework"]
    vib = info["atoms"].get("vib")
    if not vib:
        sys.exit('ts_info.json has no "vib" list: collect this TS again with '
                 "scripts/07_collect_ts.py")
    held = sorted(set(vib) - set(info["atoms"]["free"]))
    if held:
        sys.exit('vibrating atoms %s are not in "free" of ts_info.json' % held)
    return {"adsorbate": [i for i in vib if i >= n_framework],
            "framework": [i for i in vib if i < n_framework]}


def main(start_path):
    global settings
    folder = os.path.dirname(os.path.abspath(start_path))          # quasi_irc/
    out_dir = os.path.join(folder, layout.DFT_VIB_DIR)
    settings = frozen_settings.read(out_dir, WORKER)   # first: stops when it is missing
    info = load_json(os.path.join(folder, layout.TS_COLLECT_INFO))
    bonds = [(b["indices"][0], b["indices"][1], b["change"]) for b in info["bonds"]]
    names = [b["name"] for b in info["bonds"]]

    atoms = read(start_path)
    print("%s   %s" % (info["id"], info["where"]["reaction"]))
    sets = vibrating_atoms(info)
    indices = sets["adsorbate"] + sets["framework"]
    cache = os.path.join(out_dir, layout.DFT_VIB_CACHE)
    print("vibrating: %d adsorbate atoms + %d framework atoms (%s) = %d atoms, "
          "%d single points; %s"
          % (len(sets["adsorbate"]), len(sets["framework"]),
             " ".join("%s %d" % (atoms[i].symbol, i) for i in sets["framework"]),
             len(indices), 6 * len(indices) + 1,
             "resuming" if os.path.isdir(cache) else "new"))

    calc, params = vasp_calculator(os.path.join(out_dir, layout.DFT_VIB_VASP))
    atoms.calc = calc
    check = frequency_check(atoms, indices, bonds, cache, delta=settings.DFT_VIB_DELTA,
                            imag_cutoff=settings.DFT_VIB_IMAG_CUTOFF, resume=True)
    n_imaginary = len(check["imaginary"])
    verdict = ("minimum" if n_imaginary == 0 else
               "first_order" if n_imaginary == 1 else "higher_order")

    print("\nimaginary modes above %.0f cm-1: %s"
          % (settings.DFT_VIB_IMAG_CUTOFF,
             "  ".join("%.0fi" % f for f in check["imaginary"]) or "none"))
    if check["stretches"]:
        print("first mode stretches:  " + "   ".join(
            "%s %+.2f" % (name, s) for name, s in zip(names, check["stretches"])))
    print("verdict: %s" % verdict)

    ts = read(start_path)
    ts.new_array("mode", np.asarray(check["mode"], dtype=float))
    ts.info["mode_frequency"] = check["frequencies"][0]   # cm-1, negative: imaginary
    write(os.path.join(out_dir, layout.DFT_VIB_MODE), ts, format="extxyz")

    if not settings.DFT_VIB_KEEP_WAVECAR:
        for name in layout.DFT_VIB_BULKY:
            path = os.path.join(out_dir, layout.DFT_VIB_VASP, name)
            if os.path.isfile(path):
                os.remove(path)

    with open(os.path.join(out_dir, layout.TS_SELLA_RESULT), "w") as handle:
        json.dump({"id": info["id"],
                   "reaction_index": info["where"]["reaction_index"],
                   "reaction": info["where"]["reaction"],
                   "verdict": verdict, "n_imaginary": n_imaginary,
                   "imaginary": check["imaginary"],
                   "imag_cutoff": settings.DFT_VIB_IMAG_CUTOFF,
                   "frequencies": check["frequencies"],
                   "mode_bond_stretches": [{"name": name, "indices": [i, j], "stretch": s}
                                           for name, (i, j, _), s
                                           in zip(names, bonds, check["stretches"])]
                   if check["stretches"] else None,
                   "vibrating": sets, "n_vibrating": len(indices),
                   "delta": settings.DFT_VIB_DELTA,
                   "vasp": {k: params.get(k) for k in ("xc", "ivdw", "encut", "prec", "ediff",
                                                       "lreal", "ispin", "kpts")}},
                  handle, indent=2)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])