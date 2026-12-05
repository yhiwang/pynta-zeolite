#!/usr/bin/env python
"""Step 8 -- one VASP single point per structure of the TSs step 7 collected:
the initial state, the TS and the final state of each band, at their MACE
geometries.

    python scripts/08_submit_ts_sp.py                    # submit new ones, report the rest
    python scripts/08_submit_ts_sp.py --resubmit-failed  # ... and submit the failed ones again

Which structures: every row of DFT_TS/ts_collected.csv (step 7 does the
choosing) and every state in TS_SP_STATES. With
F = runs/<MODEL>/<ROUND>/<FRAMEWORK>, this step writes for each one

    F/DFT_TS/<site>/<i>_rxn/pair_<k>/<stem>/sp/<state>/config.extxyz

from step 7's <state>.xyz, written like the picks of dft/02 (no calculator,
no constraint, the MACE energy as mace_energy and the MACE forces as
mace_forces). The rest is the code of dft/03_submit_sp.py on these folders:
the VASP inputs, job.sh, job.id, the same report (done, in the queue, failed,
submitted) and the same --resubmit-failed. The VASP values, DFT_DEVICE,
SP_SUBMIT (False: dry run), SP_LIMIT, SP_LANES and the SLURM values come from
dft/dft_settings.py and scripts/machine.py, so these energies compare with
the training data:

    DFT barrier at the MACE geometries = E(sp/ts) - E(sp/initial)

A single point runs in sp/<state>/ and the DFT Sella of step 9 in
dft_sella/, so the two steps can run at the same time. The folders are not
under DFT_sp/, so dft/05 never puts these structures into a training set.

A config.extxyz that is already there is kept. When step 7 has written a
new <state>.xyz since (the NEB changed), the config.extxyz no longer matches
it: without a job.id in the folder it is written again (and the old VASP
inputs are removed); with a job.id the folder is left alone and reported.

Needs in scripts/settings.py: TS_SP_STATES; in scripts/layout.py: DFT_TS,
TS_SP_DIR, TS_COLLECT_CSV, TS_COLLECT_STATES.
"""

import csv
import importlib
import os
import sys

import _common  # noqa: F401
import layout
import numpy as np
import settings
from ase.io import read, write

sys.path.insert(0, os.path.join(_common.REPO, "dft"))
submit_sp = importlib.import_module("03_submit_sp")     # a name that starts with a digit

REQUIRED_SETTINGS = ("TS_SP_STATES",)
REQUIRED_LAYOUT = ("DFT_TS", "TS_SP_DIR", "TS_COLLECT_CSV", "TS_COLLECT_STATES")
SAME_POSITION = 1e-6            # A, a config.extxyz this close to <state>.xyz is the same structure
INPUTS = submit_sp.VASP_INPUTS + ("ase-sort.dat",)      # removed when the structure changed


def check_setup():
    """Stop before touching anything when a setting or layout name is missing."""
    missing = ["settings." + n for n in REQUIRED_SETTINGS if not hasattr(settings, n)]
    missing += ["layout." + n for n in REQUIRED_LAYOUT if not hasattr(layout, n)]
    if missing:
        sys.exit("missing: %s\nadd them first (see the docstring of this script)"
                 % ", ".join(missing))
    unknown = [s for s in settings.TS_SP_STATES if s not in layout.TS_COLLECT_STATES]
    if unknown or not settings.TS_SP_STATES:
        sys.exit("settings.TS_SP_STATES = %r; use one or more of %s"
                 % (settings.TS_SP_STATES, ", ".join(layout.TS_COLLECT_STATES)))


def config(atoms, row, state):
    """A step 7 structure as dft/01 and dft/02 write one: no calculator, no
    constraint, the stored MACE values as mace_energy and mace_forces."""
    copy = atoms.copy()             # a copy has no calculator
    copy.set_constraint()
    copy.pbc = True
    copy.info.clear()
    copy.info.update({"config": "/".join((row["id"].replace(os.sep, "/"), state)),
                      "site": row["site"], "reaction": int(row["reaction"]),
                      "pair": row["pair"], "stem": row["stem"], "state": state,
                      "mace_energy": float(atoms.get_potential_energy())})
    copy.arrays["mace_forces"] = np.array(atoms.get_forces())
    return copy


def same_structure(a, b):
    return (len(a) == len(b) and a.get_chemical_symbols() == b.get_chemical_symbols()
            and np.abs(a.get_positions() - b.get_positions()).max() < SAME_POSITION)


def main():
    resubmit = submit_sp.parse_args(sys.argv[1:])
    check_setup()
    out_dir = os.path.join(layout.framework_dir(settings.MODEL, settings.ROUND,
                                                settings.FRAMEWORK), layout.DFT_TS)
    table = os.path.join(out_dir, layout.TS_COLLECT_CSV)
    if not os.path.isfile(table):
        sys.exit("%s not found -- run scripts/07_collect_ts.py first" % table)
    with open(table) as handle:
        rows = list(csv.DictReader(handle))
    submit_sp.check_potcars()
    print("%s: %d TSs, states: %s" % (table, len(rows), ", ".join(settings.TS_SP_STATES)))

    configs, names = [], {}         # what dft/03 works on: (relative, folder), job names
    written = kept = 0
    missing, changed = [], []
    for row in rows:
        ts_dir = os.path.join(out_dir, row["id"])
        for state in settings.TS_SP_STATES:
            source = os.path.join(ts_dir, layout.TS_COLLECT_STATES[state])
            relative = os.path.join(row["id"], layout.TS_SP_DIR, state)
            if not os.path.isfile(source):
                missing.append(source)
                continue
            folder = os.path.join(ts_dir, layout.TS_SP_DIR, state)
            path = os.path.join(folder, layout.DFT_CONFIG)
            atoms = read(source)
            if os.path.isfile(path) and same_structure(read(path), atoms):
                kept += 1
            elif os.path.isfile(os.path.join(folder, layout.JOB_ID)):
                changed.append(relative)
                kept += 1
            else:
                os.makedirs(folder, exist_ok=True)
                for name in INPUTS:         # of an older structure (a dry run wrote them)
                    if os.path.isfile(os.path.join(folder, name)):
                        os.remove(os.path.join(folder, name))
                write(path, config(atoms, row, state), format="extxyz")
                written += 1
            configs.append((relative, folder))
            names[relative] = "sp_R%s_%s_p%s_%s" % (row["reaction"], row["site"],
                                                   row["pair"].split("_")[-1], state)
    print("%d structures: %d %s written, %d already there\n"
          % (len(configs), written, layout.DFT_CONFIG, kept))
    for source in missing:
        print("missing  %s  (copy the whole DFT_TS folder of step 7 again)" % source)
    for relative in changed:
        print("changed  %s  (step 7 wrote a new structure after this job was submitted; "
              "delete the folder to run the new one)" % relative)
    if not configs:
        sys.exit("no structure to run")
    submit_sp.process(configs, resubmit, names=names)


if __name__ == "__main__":
    main()
