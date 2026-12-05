#!/usr/bin/env python
"""DFT step 6: collect the best NEB band of every reaction for DFT single points.

    python dft/06_collect_best_neb.py      # MODEL, ROUND, FRAMEWORK from scripts/settings.py

It reads every finished NEB folder of every site, with the same numbers as
analysis/neb_barriers_table.py: the verdict from neb_result.json and, from
neb_band.traj,

    Ea_fwd = E(highest inner image) - E(image 0)

For each reaction it takes one band: the lowest Ea_fwd among the bands of
all sites whose verdict is in VERDICTS. From that band it writes three
structures, initial (image 0), ts (the highest inner image) and final (the
last image):

    runs/<MODEL>/<ROUND>/<FRAMEWORK>/DFT_neb_best/<i>_rxn/<site>/<pair>/<stem>/<state>/config.extxyz
    runs/<MODEL>/<ROUND>/<FRAMEWORK>/DFT_neb_best/<i>_rxn/<site>/<pair>/<stem>/<state>/source.json
    runs/<MODEL>/<ROUND>/<FRAMEWORK>/DFT_neb_best/best_neb.csv      one row per reaction

config.extxyz is written like the picks of dft/02 (no calculator, no
constraint, the MACE energy as mace_energy and the MACE forces as
mace_forces) in the same folder shape, so dft/07_submit_best_neb.py submits
it with the code of dft/03. The folder is not DFT_sp, so dft/05 never puts
these structures into a training set.

best_neb.csv has, for the band of each reaction: where it is, the MACE
energies of the three states, Ea_fwd, Ea_rev, dE_rxn, n_bands (how many
bands of the reaction had a verdict in VERDICTS) and IS_above_site_min:
E(initial) of this band minus the lowest E(initial) among those bands on
the same site. A large value means the band starts from a high initial
state, so its low Ea_fwd is not the barrier of the preferred path.

A state folder that already holds config.extxyz is kept as it is (a job may
have run there). A state folder under DFT_neb_best that this run did not
select is listed as a warning: dft/07 submits it too, so delete it by hand
if it is old. At the end the script prints the two commands that copy
DFT_neb_best to Perlmutter through the Mac; it runs neither.

Runs on the login node and submits nothing.
"""

import csv
import json
import os
import sys

import _common  # noqa: F401
import layout
import numpy as np
import settings
from ase.io import read, write

VERDICTS = ("connected",)       # neb_result.json verdicts a band needs to be taken
STATES = ("initial", "ts", "final")
FIELDS = ["reaction", "reaction_name", "site", "pair", "stem", "oxygens", "verdict", "n_bands",
          "n_images", "top_image", "mace_E_initial", "mace_E_ts", "mace_E_final",
          "mace_Ea_fwd", "mace_Ea_rev", "mace_dE_rxn", "IS_above_site_min", "model", "neb_folder"]

# for the copy commands printed at the end (nothing is run)
HIVE_LOGIN = "ivanwang@hive.hpc.ucdavis.edu"
MAC_RUNS = "/Users/ivanwang/Research/hive_runs"
PERLMUTTER_LOGIN = "ivan1007@perlmutter.nersc.gov"
PERLMUTTER_RUNS = "/global/cfs/cdirs/m3548/ivan1007/pynta-zeolite2/runs"


def load(path):
    with open(path) as handle:
        return json.load(handle)


def structure(atoms, info):
    """A copy of a band image as dft/01 and dft/02 write a structure: no
    calculator, no constraint, the stored MACE values as mace_energy and
    mace_forces."""
    stored = atoms.calc.results
    copy = atoms.copy()             # a copy has no calculator
    copy.set_constraint()
    copy.pbc = True
    copy.info.clear()
    copy.info.update(info)
    if "forces" in stored:
        forces = np.array(stored["forces"])
        copy.arrays["mace_forces"] = forces
        copy.info["mace_fmax"] = round(float(np.linalg.norm(forces, axis=1).max()), 4)
    return copy


frame_dir = layout.framework_dir(settings.MODEL, settings.ROUND, settings.FRAMEWORK)
out_dir = os.path.join(frame_dir, layout.DFT_NEB_BEST)
print("%s -> %s" % (frame_dir, out_dir))
print("verdicts: %s" % ", ".join(VERDICTS))

# -- every finished band with a verdict in VERDICTS, all sites ---------------------
bands = []
finished = set()                # reaction indices with a finished NEB, any verdict
for site, run_dir in layout.run_dirs(settings.MODEL, settings.ROUND, settings.FRAMEWORK, settings.SITES):
    neb_dir = layout.RunLayout(run_dir).neb
    if not os.path.isdir(neb_dir):
        print("%s not found -- site skipped" % neb_dir)
        continue
    for root, _, files in sorted(os.walk(neb_dir)):
        if not all(name in files for name in (layout.NEB_RECORD, layout.NEB_FINAL_BAND, layout.NEB_RESULT)):
            continue
        parts = os.path.relpath(root, neb_dir).split(os.sep)     # <i>_rxn/<pair>/<stem>
        if len(parts) != 3:
            continue
        record = load(os.path.join(root, layout.NEB_RECORD))
        result = load(os.path.join(root, layout.NEB_RESULT))
        finished.add(record["index"])
        if result["verdict"] not in VERDICTS:
            continue
        images = read(os.path.join(root, layout.NEB_FINAL_BAND), ":")
        energy = np.array([a.get_potential_energy() for a in images])
        top = int(np.argmax(energy[1:-1]) + 1)
        bands.append({"reaction": record["index"], "reaction_name": record["reaction"], "site": site,
                      "pair": parts[1], "stem": parts[2], "oxygens": record["oxygens"],
                      "n_framework": record["n_framework"], "verdict": result["verdict"],
                      "model": result["model"], "folder": root, "images": images, "top": top,
                      "E": (float(energy[0]), float(energy[top]), float(energy[-1]))})

if not finished:
    sys.exit("no finished NEB folder under %s" % frame_dir)

# -- one band per reaction: the lowest Ea_fwd --------------------------------------
rows, selected = [], []         # best_neb.csv rows; (state folder, structure, source)
print("\n%-9s %-5s %-8s %-28s %7s %7s %7s %9s %6s"
      % ("reaction", "site", "pair", "stem", "Ea_fwd", "Ea_rev", "dE_rxn", "IS-min", "bands"))
for index in sorted(finished):
    part = [b for b in bands if b["reaction"] == index]
    if not part:
        print("%-9s no band with a verdict in VERDICTS" % ("R%d" % index))
        continue
    best = min(part, key=lambda b: b["E"][1] - b["E"][0])
    e_is, e_ts, e_fs = best["E"]
    above = e_is - min(b["E"][0] for b in part if b["site"] == best["site"])
    rows.append({"reaction": index, "reaction_name": best["reaction_name"], "site": best["site"],
                 "pair": best["pair"], "stem": best["stem"],
                 "oxygens": " ".join(str(o) for o in best["oxygens"]), "verdict": best["verdict"],
                 "n_bands": len(part), "n_images": len(best["images"]), "top_image": best["top"],
                 "mace_E_initial": e_is, "mace_E_ts": e_ts, "mace_E_final": e_fs,
                 "mace_Ea_fwd": round(e_ts - e_is, 4), "mace_Ea_rev": round(e_ts - e_fs, 4),
                 "mace_dE_rxn": round(e_fs - e_is, 4), "IS_above_site_min": round(above, 4),
                 "model": best["model"], "neb_folder": best["folder"]})
    print("%-9s %-5s %-8s %-28s %7.2f %7.2f %7.2f %9.2f %6d"
          % ("R%d" % index, best["site"], best["pair"], best["stem"], e_ts - e_is, e_ts - e_fs,
             e_fs - e_is, above, len(part)))
    frames = {"initial": 0, "ts": best["top"], "final": len(best["images"]) - 1}
    for state in STATES:
        atoms = best["images"][frames[state]]
        info = {"config": "/".join((best["site"], best["pair"], best["stem"], state)),
                "site": best["site"], "reaction": index, "pair": best["pair"], "stem": best["stem"],
                "file": "neb_band", "frame": frames[state], "n_frames": len(best["images"]),
                "state": state, "n_atoms": len(atoms), "n_framework": best["n_framework"],
                "mace_energy": float(atoms.get_potential_energy())}
        config = structure(atoms, info)
        source = dict(config.info, model=settings.MODEL, round=settings.ROUND,
                      framework=settings.FRAMEWORK, verdict=best["verdict"],
                      mace_Ea_fwd=round(e_ts - e_is, 4), mace_model=best["model"], neb_folder=best["folder"])
        folder = os.path.join(out_dir, layout.reaction_dirname(index), best["site"], best["pair"],
                              best["stem"], state)
        selected.append((folder, config, source))

# -- write -------------------------------------------------------------------------
os.makedirs(out_dir, exist_ok=True)
written = kept = 0
for folder, config, source in selected:
    if os.path.isfile(os.path.join(folder, layout.DFT_CONFIG)):
        kept += 1
        continue
    os.makedirs(folder, exist_ok=True)
    write(os.path.join(folder, layout.DFT_CONFIG), config, format="extxyz")
    with open(os.path.join(folder, layout.DFT_SOURCE), "w") as handle:
        json.dump(source, handle, indent=2)
    written += 1
table = os.path.join(out_dir, layout.DFT_NEB_BEST_TABLE)
with open(table, "w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
print("\n%d reactions, %d structures: %d written, %d kept (already there)"
      % (len(rows), len(selected), written, kept))
print("wrote %s" % table)

chosen = {os.path.normpath(folder) for folder, _, _ in selected}
old = sorted(root for root, _, files in os.walk(out_dir)
             if layout.DFT_CONFIG in files and os.path.normpath(root) not in chosen)
if old:
    print("\nwarning: %d structure folders under %s are not in this selection; dft/07 submits "
          "them too. Delete them by hand if they are old:" % (len(old), out_dir))
    for root in old:
        print("  %s" % root)

# -- the copy commands, for the Mac -------------------------------------------------
tail = os.path.join(settings.MODEL, settings.ROUND, settings.FRAMEWORK)
mac_dir = os.path.join(MAC_RUNS, tail, layout.DFT_NEB_BEST)
print("\nto copy to Perlmutter, run on the Mac (this script runs neither):")
print("  rsync -av %s:%s/ %s/" % (HIVE_LOGIN, os.path.abspath(out_dir), mac_dir))
print("  scp -r %s %s:%s/" % (mac_dir, PERLMUTTER_LOGIN, os.path.join(PERLMUTTER_RUNS, tail)))
