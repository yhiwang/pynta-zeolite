#!/usr/bin/env python
"""Every model in the list calculates every structure of one file. This is
the worker that job.sh runs (mace_ft/03_check_models.py writes the job).

    python check_models_one.py <structures.extxyz> <model_1.model> <model_2.model> ...

It writes check.csv into the folder it runs in (the job folder): one row per
structure, in the order of the file. Energies in eV, forces in eV/A.

    config, round, reaction, site, file, n_atoms    from the structure
    e_<model>          energy of each model
    e_spread           spread of the energies. Each model's energy is first
                       taken relative to the mean of that model over the
                       reaction, so a constant shift between two models
                       does not count
    f_spread_all       spread of the forces: for each atom the root mean
                       square distance of the models' force vectors from
                       their mean; this is the largest atom
    f_spread_site      the same, largest atom among the adsorbate, the site
                       Al and its first-shell O

"spread" is the standard deviation over the models (divided by the number
of models, not by that number minus one).

When the structures hold DFT values (REF_energy, REF_forces: a test set),
each model also gets its real error:

    e_ref              DFT energy
    e_err_<model>      energy error, both sides relative to the mean of the
                       reaction (as in analysis/plot_mace_dft_energy.py)
    f_err_all_<model>  largest force error on an atom (length of the
                       difference vector)
    f_err_site_<model> the same among the adsorbate and the site atoms

A reaction that holds more than one composition gets one mean per
composition. The models are fine-tuned models: one head, no D3 on top.
MODEL, ROUND and FRAMEWORK come from job_settings.py in the job folder, which
mace_ft/03_check_models.py wrote when it submitted the job
(scripts/frozen_settings.py), not from scripts/settings.py. Without that file
the job stops at once.
Needs only ase, mace and pyntaz.harmonic_relax; the repo must be on
PYTHONPATH (job.sh exports it).
"""

import csv
import json
import os
import sys
from collections import defaultdict

import _common
import frozen_settings
import layout
import numpy as np
from ase.io import read
from pyntaz.harmonic_relax import load_mace

WORKER = os.path.basename(__file__)
settings = None          # the job_settings.py of the job folder; main() reads it
SITE_ATOMS = {}          # (round, site) -> [Al index, its first-shell O indices]


def site_atoms(round_name, site):
    """Indices of the site Al and its first-shell O, from the site's framework.json
    (the same atoms as in dft/02_select_configs.py). The job runs in its own
    folder, so the path starts at the repo."""
    if (round_name, site) not in SITE_ATOMS:
        path = os.path.join(_common.REPO,
                            layout.framework_dir(settings.MODEL, round_name, settings.FRAMEWORK),
                            site, layout.FRAMEWORK_JSON)
        with open(path) as handle:
            record = json.load(handle)
        SITE_ATOMS[round_name, site] = (list(record["al_indices"])
                                        + [s["indices"][0] for s in record["mono_sites"]])
    return SITE_ATOMS[round_name, site]


def main(structures_path, model_paths):
    global settings
    settings = frozen_settings.read(os.getcwd(), WORKER)   # first: stops when it is missing
    names = [os.path.splitext(os.path.basename(path))[0] for path in model_paths]
    structures = read(structures_path, ":")
    with_ref = all("REF_energy" in atoms.info and "REF_forces" in atoms.arrays
                   for atoms in structures)
    print("%d structures from %s" % (len(structures), structures_path))
    print("models: %s    DFT values: %s" % (", ".join(names), "yes" if with_ref else "no"), flush=True)
    models = [load_mace(path) for path in model_paths]

    rows = []
    energies = np.zeros((len(structures), len(models)))
    groups = defaultdict(list)           # (reaction, composition) -> row numbers
    for number, atoms in enumerate(structures):
        atoms.pbc = True                 # the structures are periodic: MACE must see the neighbours
        round_name = atoms.info.get("round", settings.ROUND)
        near = (list(range(atoms.info["n_framework"], len(atoms)))
                + site_atoms(round_name, atoms.info["site"]))
        forces = []
        for k, model in enumerate(models):
            work = atoms.copy()
            work.calc = model
            energies[number, k] = work.get_potential_energy()
            forces.append(work.get_forces())
        forces = np.array(forces)                                    # (models, atoms, 3)
        spread = np.sqrt(((forces - forces.mean(axis=0)) ** 2).sum(axis=2).mean(axis=0))
        row = {"config": atoms.info["config"], "round": round_name,
               "reaction": atoms.info["reaction"], "site": atoms.info["site"],
               "file": atoms.info.get("file", ""), "n_atoms": len(atoms),
               "f_spread_all": spread.max(), "f_spread_site": spread[near].max()}
        for k, name in enumerate(names):
            row["e_" + name] = energies[number, k]
            if with_ref:
                error = np.linalg.norm(forces[k] - atoms.arrays["REF_forces"], axis=1)
                row["f_err_all_" + name] = error.max()
                row["f_err_site_" + name] = error[near].max()
        rows.append(row)
        groups[atoms.info["reaction"], atoms.get_chemical_formula()].append(number)
        if (number + 1) % 25 == 0 or number + 1 == len(structures):
            print("%d / %d done" % (number + 1, len(structures)), flush=True)

    # energies relative to the mean of the reaction, model by model
    for members in groups.values():
        relative = energies[members] - energies[members].mean(axis=0)
        if with_ref:
            reference = np.array([structures[number].info["REF_energy"] for number in members])
            reference_relative = reference - reference.mean()
        for position, number in enumerate(members):
            rows[number]["e_spread"] = relative[position].std()
            if with_ref:
                rows[number]["e_ref"] = reference[position]
                for k, name in enumerate(names):
                    rows[number]["e_err_" + name] = relative[position, k] - reference_relative[position]

    fields = (["config", "round", "reaction", "site", "file", "n_atoms"]
              + ["e_" + name for name in names] + ["e_spread", "f_spread_all", "f_spread_site"])
    if with_ref:
        fields += (["e_ref"] + ["e_err_" + name for name in names]
                   + ["f_err_all_" + name for name in names]
                   + ["f_err_site_" + name for name in names])
    with open(layout.CHECK_TABLE, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "%.6f" % value if isinstance(value, float) else value
                             for key, value in row.items()})
    print("wrote %s" % os.path.abspath(layout.CHECK_TABLE))


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])