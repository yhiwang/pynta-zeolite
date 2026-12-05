#!/usr/bin/env python
"""Step 7 -- collect the TS, the initial state and the final state of the
finished NEBs worth a DFT calculation into one DFT_TS/ folder for the
framework, all sites together, with everything about each TS in one place.
Submits nothing; runs on the login node.

    python scripts/07_collect_ts.py      # MODEL, ROUND, FRAMEWORK from scripts/settings.py

A band is good when its neb_result.json verdict is in TS_COLLECT_VERDICTS
(connected, different_ts: the climbing stage got below NEB_FMAX and the band
has a single barrier). TS_COLLECT_SELECT says which good bands are collected:

    "all"                every good band
    "best_each_site"     the best band of each reaction on each site: the
                         lowest E_TS, the MACE energy of the TS structure
                         (4 sites x 7 reactions = 28 at most for MOR)
    "best_of_all_sites"  the best band of each reaction from all the sites:
                         of the best_each_site bands, the one with the lowest
                         Ea_fwd, E_TS - E_initial of the same band (7 at
                         most). A barrier and not E_TS, because E_TS on two
                         sites also differs by the energy of the Al position.

Everything comes from neb_band.traj -- one model, one free region, end points
re-relaxed -- never mixed with the step 3/4 energies in neb.json, which used
smaller free regions. With F = runs/<MODEL>/<ROUND>/<FRAMEWORK>:

    F/DFT_TS/<site>/<i>_rxn/pair_<k>/<stem>/ts.xyz        the top (climbing) image
    F/DFT_TS/<site>/<i>_rxn/pair_<k>/<stem>/initial.xyz   the band's initial state
    F/DFT_TS/<site>/<i>_rxn/pair_<k>/<stem>/final.xyz     the band's final state
                      (extxyz, MACE energy + full forces, no constraint)
    F/DFT_TS/<site>/<i>_rxn/pair_<k>/<stem>/ts_info.json  facts about this TS, below
    F/DFT_TS/ts_collected.csv   one row per collected TS + the ranking
    F/DFT_TS/ts_table.csv       reactions x sites: Ea_fwd of the collected TS
                                with the lowest E_TS (empty: nothing collected)

ts_info.json
    where     model, round, framework, site, run dir; reaction index and
              name, pair, stem, the NEB folder it came from
    site      the seated oxygens and the framework Al next to them
    atoms     n_atoms, n_framework, adsorbate formula;
              vib: the atoms that move in the DFT vibration step = the
              adsorbate, the seated oxygens and every atom of a reacting
              bond (as a rule the bonds add no atom);
              free: the atoms that move in the DFT saddle search = the
              band's free atoms plus vib, so an atom that vibrates is always
              free in the search (free_added lists the atoms of vib that
              were not free in the band)
    bonds     every breaking / forming bond: indices, elements, length in the
              initial state, the TS and the final state (A, minimum image)
    neb       verdict, converged, final band fmax and its limit, steps per
              stage, top image, top vs Sella TS (RMSD, bond change, energy),
              model, and the step 4 Sella imaginary frequency
    energies  MACE E of initial, TS, final; Ea_fwd, Ea_rev, dE_rxn; ts_fmax,
              the largest force on a free atom of the band at the TS

ts_collected.csv adds the ranking. It is per reaction and site (same atoms,
same cell, same Al position, so absolute energies compare across pairs and
stems) and over every good band there, whatever TS_COLLECT_SELECT is:
    dE_ts_min     E_TS - lowest E_TS of the reaction on the site
    duplicate_of  a lower TS of the same reaction and site within
                  TS_DUPLICATE_RMSD (adsorbate, minimum image, no
                  superposition) and TS_DUPLICATE_ENERGY, else empty. Atoms
                  are compared by index, so a TS that only differs by swapped
                  equivalent atoms (two H of a CH3) is not caught: duplicates
                  can be missed, never invented.

A TS folder with a job.id in it or below it (a DFT job was submitted there)
is never rewritten; its ts_info.json and ts.xyz still go into the tables.
Every other collected folder is written fresh on every run, so rerunning
after new NEBs updates it. Folders that are not in this selection (bands that
no longer pass, or another TS_COLLECT_SELECT before) are left alone and
reported: they are not in ts_collected.csv.

Needs in scripts/settings.py: TS_COLLECT_VERDICTS, TS_COLLECT_REACTIONS,
TS_COLLECT_SELECT, TS_DUPLICATE_RMSD, TS_DUPLICATE_ENERGY; in
scripts/layout.py: DFT_TS, TS_COLLECT_STATES, TS_COLLECT_INFO,
TS_COLLECT_CSV, TS_COLLECT_TABLE.
"""

import csv
import json
import os
import sys
from collections import Counter, defaultdict

import _common  # noqa: F401
import layout
import numpy as np
import settings
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write
from pyntaz.neb import displacements

REQUIRED_SETTINGS = ("MODEL", "ROUND", "FRAMEWORK", "SITES", "TS_COLLECT_VERDICTS",
                     "TS_COLLECT_REACTIONS", "TS_COLLECT_SELECT", "TS_DUPLICATE_RMSD",
                     "TS_DUPLICATE_ENERGY")
REQUIRED_LAYOUT = ("DFT_TS", "TS_COLLECT_STATES", "TS_COLLECT_INFO", "TS_COLLECT_CSV",
                   "TS_COLLECT_TABLE")
SELECT_MODES = ("all", "best_each_site", "best_of_all_sites")
STATES = ("initial", "ts", "final")
AL_O_MAX = 2.2          # A, a framework Al this close to a seated oxygen is the site's Al

COLUMNS = ["id", "site", "reaction", "reaction_name", "pair", "stem", "oxygens", "al",
           "verdict", "neb_fmax", "ts_fmax", "E_initial", "E_ts", "E_final", "Ea_fwd",
           "Ea_rev", "dE_rxn", "dE_ts_min", "duplicate_of", "bonds_ts", "model"]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def check_setup():
    """Stop before touching anything when a setting or layout name is missing."""
    missing = ["settings." + n for n in REQUIRED_SETTINGS if not hasattr(settings, n)]
    missing += ["layout." + n for n in REQUIRED_LAYOUT if not hasattr(layout, n)]
    if missing:
        sys.exit("missing: %s\nadd them first (see the docstring of this script)"
                 % ", ".join(missing))
    if settings.TS_COLLECT_SELECT not in SELECT_MODES:
        sys.exit("settings.TS_COLLECT_SELECT = %r; use one of %s"
                 % (settings.TS_COLLECT_SELECT, ", ".join(SELECT_MODES)))


def load_json(path):
    with open(path) as handle:
        return json.load(handle)


def has_job(folder):
    """True when ``folder`` or a folder below it holds a job.id."""
    return any(layout.JOB_ID in files for _, _, files in os.walk(folder))


def single_point(atoms):
    """A clean copy of a band image: no constraint, its MACE energy and the
    forces on every atom (frozen ones included)."""
    copy = atoms.copy()
    copy.set_constraint()
    copy.pbc = True
    copy.calc = SinglePointCalculator(copy, energy=float(atoms.get_potential_energy()),
                                      forces=atoms.get_forces(apply_constraint=False))
    return copy


def site_al(atoms, oxygens, n_framework):
    """Framework Al atoms within AL_O_MAX of any seated oxygen."""
    al = [i for i in range(n_framework) if atoms[i].symbol == "Al"]
    near = set()
    for o in (oxygens if al else []):
        distances = atoms.get_distances(o, al, mic=True)
        near.update(int(al[k]) for k in np.flatnonzero(distances < AL_O_MAX))
    return sorted(near)


def bond_records(record, states):
    """Every reacting bond of neb.json with its length in the three states."""
    out = []
    for bond in record["bonds"]:
        i, j = bond["indices"]
        entry = {"name": "%s %s" % (bond["change"], "-".join(bond["tags"])),
                 "change": bond["change"], "tags": bond["tags"], "indices": [i, j],
                 "elements": [states["ts"][i].symbol, states["ts"][j].symbol]}
        for state in STATES:
            entry[state] = round(float(states[state].get_distance(i, j, mic=True)), 3)
        out.append(entry)
    return out


# --------------------------------------------------------------------------
# one band
# --------------------------------------------------------------------------

def collect_band(folder, ident, site, run_dir, target, record, result):
    """(info, states) of one finished NEB folder; writes nothing."""
    band = load_json(os.path.join(folder, layout.NEB_BAND_INFO))
    images = read(os.path.join(folder, layout.NEB_FINAL_BAND), ":")
    top = int(result["top_image"])
    energies = [float(a.get_potential_energy()) for a in images]
    if top != int(np.argmax(energies[1:-1]) + 1):
        print("  warning %s: top_image %d is not the highest image of neb_band.traj"
              % (ident, top))
    states = {"initial": single_point(images[0]), "ts": single_point(images[top]),
              "final": single_point(images[-1])}

    n_framework = record["n_framework"]
    band_free = band["free"]
    vib = sorted(set(range(n_framework, len(states["ts"]))) | set(record["oxygens"])
                 | {i for bond in record["bonds"] for i in bond["indices"]})
    free = sorted(set(band_free) | set(vib))
    ts_forces = states["ts"].get_forces()[band_free]
    e_is, e_ts, e_fs = (float(states[s].get_potential_energy()) for s in STATES)
    parts = ident.split(os.sep)          # <site>/<i>_rxn/<pair>/<stem>
    climb = result.get("climb") or {}

    info = {
        "id": ident,
        "where": {"model": settings.MODEL,
                  "round": settings.ROUND,
                  "framework": settings.FRAMEWORK,
                  "site": site,
                  "run_dir": run_dir,
                  "reaction_index": record["index"],
                  "reaction": record["reaction"],
                  "pair": parts[2],
                  "stem": os.path.join(*parts[3:]),
                  "neb_folder": os.path.relpath(folder, target)},
        "site": {"oxygens": record["oxygens"],
                 "al": site_al(states["ts"], record["oxygens"], n_framework)},
        "atoms": {"n_atoms": len(states["ts"]),
                  "n_framework": n_framework,
                  "adsorbate": states["ts"][n_framework:].get_chemical_formula(),
                  "vib": vib,
                  "free": free,
                  "free_added": sorted(set(free) - set(band_free))},
        "bonds": bond_records(record, states),
        "neb": {"verdict": result["verdict"],
                "converged": result["converged"],
                "fmax": result["fmax"],
                "fmax_limit": result["settings"]["fmax"],
                "steps_rough": result["rough"]["n_steps"],
                "steps_climb": climb.get("n_steps"),
                "n_images": result["n_images"],
                "top_image": top,
                "top_vs_ts_rmsd": result.get("top_vs_ts_rmsd"),
                "top_vs_ts_bond_max": result.get("top_vs_ts_bond_max"),
                "top_minus_ts_energy": result.get("top_minus_ts_energy"),
                "model": result["model"],
                "sella_imaginary": record.get("imaginary")},
        "energies": {"initial": e_is, "ts": e_ts, "final": e_fs,
                     "Ea_fwd": e_ts - e_is, "Ea_rev": e_ts - e_fs, "dE_rxn": e_fs - e_is,
                     "ts_fmax": float(np.linalg.norm(ts_forces, axis=1).max())},
    }
    return info, states


def write_band(target, info, states):
    os.makedirs(target, exist_ok=True)
    for state in STATES:
        write(os.path.join(target, layout.TS_COLLECT_STATES[state]), states[state],
              format="extxyz")
    with open(os.path.join(target, layout.TS_COLLECT_INFO), "w") as handle:
        json.dump(info, handle, indent=2)


def group_key(info):
    """(reaction index, site): the bands whose absolute energies compare."""
    return info["where"]["reaction_index"], info["where"]["site"]


# --------------------------------------------------------------------------
# ranking within each reaction and site, and the selection
# --------------------------------------------------------------------------

def duplicate_of(info, kept, structures, rmsd_tol, energy_tol):
    """id of the first kept TS this one repeats, or None."""
    atoms = structures[info["id"]]
    adsorbate = np.arange(info["atoms"]["n_framework"], len(atoms))
    for other in kept:
        ref = structures[other["id"]]
        if len(ref) != len(atoms):
            continue
        if abs(info["energies"]["ts"] - other["energies"]["ts"]) > energy_tol:
            continue
        rmsd = float(np.sqrt((displacements(ref, atoms, adsorbate) ** 2).mean()))
        if rmsd < rmsd_tol:
            return other["id"]
    return None


def rank(infos, structures):
    """{id: ranking dict}; within a reaction and site, lowest E_TS first."""
    groups = defaultdict(list)
    for info in infos:
        groups[group_key(info)].append(info)
    ranking = {}
    for (index, site), group in groups.items():
        formulas = {(i["atoms"]["n_atoms"], i["atoms"]["adsorbate"]) for i in group}
        if len(formulas) > 1:
            print("  warning R%d %s: TSs with different atoms %s -- energies not comparable"
                  % (index, site, sorted(formulas)))
        group.sort(key=lambda i: i["energies"]["ts"])
        e_ts_min = group[0]["energies"]["ts"]
        kept = []
        for info in group:
            same = duplicate_of(info, kept, structures, settings.TS_DUPLICATE_RMSD,
                                settings.TS_DUPLICATE_ENERGY)
            ranking[info["id"]] = {"dE_ts_min": info["energies"]["ts"] - e_ts_min,
                                   "duplicate_of": same}
            if same is None:
                kept.append(info)
    return ranking


def select(infos, mode):
    """The ids of the good bands that ``mode`` collects."""
    if mode == "all":
        return {info["id"] for info in infos}
    best = {}                       # (reaction, site) -> the band with the lowest E_TS
    for info in infos:
        key = group_key(info)
        if key not in best or info["energies"]["ts"] < best[key]["energies"]["ts"]:
            best[key] = info
    if mode == "best_each_site":
        return {info["id"] for info in best.values()}
    winner = {}                     # reaction -> the best_each_site band with the lowest Ea_fwd
    for (index, _), info in best.items():
        if (index not in winner
                or info["energies"]["Ea_fwd"] < winner[index]["energies"]["Ea_fwd"]):
            winner[index] = info
    return {info["id"] for info in winner.values()}


def table_row(info, ranking):
    e = info["energies"]
    r = ranking[info["id"]]
    return {"id": info["id"],
            "site": info["where"]["site"],
            "reaction": info["where"]["reaction_index"],
            "reaction_name": info["where"]["reaction"],
            "pair": info["where"]["pair"],
            "stem": info["where"]["stem"],
            "oxygens": " ".join(str(o) for o in info["site"]["oxygens"]),
            "al": " ".join(str(a) for a in info["site"]["al"]),
            "verdict": info["neb"]["verdict"],
            "neb_fmax": round(info["neb"]["fmax"], 4),
            "ts_fmax": round(e["ts_fmax"], 4),
            "E_initial": round(e["initial"], 6),
            "E_ts": round(e["ts"], 6),
            "E_final": round(e["final"], 6),
            "Ea_fwd": round(e["Ea_fwd"], 4),
            "Ea_rev": round(e["Ea_rev"], 4),
            "dE_rxn": round(e["dE_rxn"], 4),
            "dE_ts_min": round(r["dE_ts_min"], 4),
            "duplicate_of": r["duplicate_of"] or "",
            "bonds_ts": "; ".join("%s %.3f" % (b["name"], b["ts"]) for b in info["bonds"]),
            "model": info["neb"]["model"]}


def lowest_ts(rows):
    return min(rows, key=lambda row: row["E_ts"])


# --------------------------------------------------------------------------

def main():
    check_setup()
    sites = list(settings.SITES)
    frame_dir = layout.framework_dir(settings.MODEL, settings.ROUND, settings.FRAMEWORK)
    out_dir = os.path.join(frame_dir, layout.DFT_TS)
    verdicts = set(settings.TS_COLLECT_VERDICTS)
    reactions = settings.TS_COLLECT_REACTIONS
    mode = settings.TS_COLLECT_SELECT
    print("%s -> %s" % (frame_dir, out_dir))
    print("verdicts: %s   select: %s\n" % (", ".join(sorted(verdicts)), mode))

    # -- every good band of every site (nothing is written yet) -----------------
    infos, structures, fresh = [], {}, {}       # fresh: id -> (target, states) to write
    names, counts = {}, defaultdict(Counter)    # counts: (reaction, site) -> verdicts
    for site, run_dir in layout.run_dirs(settings.MODEL, settings.ROUND, settings.FRAMEWORK,
                                         sites):
        neb_dir = layout.RunLayout(run_dir).neb
        if not os.path.isdir(neb_dir):
            print("%s not found -- site skipped" % neb_dir)
            continue
        for root, dirs, files in os.walk(neb_dir):
            dirs.sort()
            if layout.NEB_RESULT not in files:
                continue
            record = load_json(os.path.join(root, layout.NEB_RECORD))
            index = record["index"]
            if reactions is not None and index not in reactions:
                continue
            result = load_json(os.path.join(root, layout.NEB_RESULT))
            names[index] = record["reaction"]
            counts[(index, site)][result["verdict"]] += 1
            if result["verdict"] not in verdicts:
                continue

            ident = os.path.join(site, os.path.relpath(root, neb_dir))
            target = os.path.join(out_dir, ident)
            if has_job(target):
                info = load_json(os.path.join(target, layout.TS_COLLECT_INFO))
                ts = read(os.path.join(target, layout.TS_COLLECT_STATES["ts"]))
            else:
                info, states = collect_band(root, ident, site, run_dir, target, record, result)
                fresh[ident] = (target, states)
                ts = states["ts"]
            infos.append(info)
            structures[ident] = ts

    if not names:
        sys.exit("no finished NEB (neb_result.json) under %s" % frame_dir)
    ranking = rank(infos, structures)
    chosen = select(infos, mode)

    # -- write the selection -------------------------------------------------------
    status = Counter()
    for info in infos:
        if info["id"] not in chosen:
            continue
        if info["id"] in fresh:
            write_band(fresh[info["id"]][0], info, fresh[info["id"]][1])
            status["written"] += 1
        else:
            status["kept (DFT job submitted)"] += 1
    rows = sorted((table_row(i, ranking) for i in infos if i["id"] in chosen),
                  key=lambda row: (row["reaction"], sites.index(row["site"]), row["dE_ts_min"]))
    cells = defaultdict(list)                   # (reaction, site) -> collected rows
    for row in rows:
        cells[(row["reaction"], row["site"])].append(row)
    if rows:
        os.makedirs(out_dir, exist_ok=True)
        csv_path = os.path.join(out_dir, layout.TS_COLLECT_CSV)
        with open(csv_path, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        table_path = os.path.join(out_dir, layout.TS_COLLECT_TABLE)
        with open(table_path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["reaction", "reaction_name"] + sites)
            for index in sorted(names):
                writer.writerow([index, names[index]]
                                + ["%.4f" % lowest_ts(cells[(index, site)])["Ea_fwd"]
                                   if cells[(index, site)] else "" for site in sites])

    # -- report ------------------------------------------------------------------
    good = Counter(group_key(info) for info in infos)
    for index in sorted(names):
        print("R%-3d %s" % (index, names[index]))
        for site in sites:
            found = counts.get((index, site))
            if not found:
                print("     %-5s no finished NEB" % site)
                continue
            line = "     %-5s %s" % (site, ", ".join("%s %d" % (v, n)
                                                     for v, n in sorted(found.items())))
            part = cells[(index, site)]
            if not good[(index, site)]:
                print(line + "  ->  no good band")
            elif not part:
                print(line + "  ->  %d good, 0 collected" % good[(index, site)])
            else:
                best = lowest_ts(part)
                unique = sum(1 for row in part if not row["duplicate_of"])
                print(line + "  ->  %d good, %d collected%s; lowest E_TS: %s/%s  Ea_fwd %.3f eV (%s)"
                      % (good[(index, site)], len(part),
                         ", %d unique" % unique if len(part) > 1 else "", best["pair"],
                         best["stem"], best["Ea_fwd"], best["verdict"]))

    print("\nEa_fwd (eV, MACE) of the collected TS with the lowest E_TS; (n): collected TSs "
          "in the cell if more than one")
    print("%-9s" % "reaction" + "".join("%12s" % site for site in sites))
    for index in sorted(names):
        line = "%-9s" % ("R%d" % index)
        for site in sites:
            part = cells[(index, site)]
            text = "-"
            if part:
                text = "%.2f" % lowest_ts(part)["Ea_fwd"]
                if len(part) > 1:
                    text += " (%d)" % len(part)
            line += "%12s" % text
        print(line)

    print("\n%d good bands, %d collected: %s"
          % (len(infos), len(rows),
             ", ".join("%s %d" % (k, n) for k, n in sorted(status.items())) or "nothing"))
    added = [len(i["atoms"].get("free_added", [])) for i in infos if i["id"] in chosen]
    if added:
        print("free list: an atom of the vibration set was added in %d of %d TSs"
              % (sum(1 for n in added if n), len(added)))
    if rows:
        print("table: %s" % csv_path)
        print("grid:  %s" % table_path)
    # a TS folder holds ts_info.json and ts.xyz (a job subfolder can hold a copy of ts_info.json)
    other = sorted(os.path.relpath(root, out_dir) for root, _, files in os.walk(out_dir)
                   if layout.TS_COLLECT_INFO in files and layout.TS_COLLECT_STATES["ts"] in files
                   and os.path.relpath(root, out_dir) not in chosen)
    if other:
        print("\nnote: %d TS folders under %s are not in this selection. They are left alone "
              "and are not in %s:" % (len(other), out_dir, layout.TS_COLLECT_CSV))
        for name in other:
            print("  %s" % name)


if __name__ == "__main__":
    main()
