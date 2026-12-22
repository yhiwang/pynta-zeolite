#!/usr/bin/env python
"""Table of the DFT quasi-IRCs (step 12): one row per TS that step 7
collected, with the state each side relaxed to, the verdict of the TS and its
DFT barrier. It only reads: it submits nothing and does not call squeue.

    python analysis/dft_irc_table.py
    # for the MODEL, ROUND and FRAMEWORK set in scripts/settings.py; with
    # F = runs/<MODEL>/<ROUND>/<FRAMEWORK> it reads F/DFT_TS/ts_collected.csv
    # and writes
    #   F/DFT_TS/dft_irc_table.csv    one row per TS
    #   F/DFT_TS/dft_irc_table.png    one panel per site

Rows: every row of ts_collected.csv, in that order. With T = F/DFT_TS/<id>
the script reads

    T/quasi_irc/irc/<side>/result.json   step 12, <side> = forward, reverse
    T/quasi_irc/vib/result.json          step 11
    T/quasi_irc/start.xyz                the TS that both sides were pushed from
    T/sp/ts/, T/sp/initial/              step 8: config.extxyz and OUTCAR

verdict (the first four are pyntaz.quasi_irc.verdict on the two results)

    connected      one end is the initial state, the other the final state
    same_side      the two ends are the same state
    other_state    an end is neither the initial nor the final state
    not_converged  a relax stopped before DFT_IRC_FMAX
    unfinished     a side has no result.json; the note gives the side and
                   whether it has a job.id
    no IRC         no side has a job.id or a result.json, and step 12 gives
                   the TS no job; the note is the reason of step 12
                   (scripts/12_submit_dft_irc.py, no_irc)

Check columns, for each side, from its result.json

    <side>_state        initial, final or other: the bond check of step 12
    <side>_converged, <side>_steps, <side>_fmax (eV/A)
    <side>_rmsd         A, the adsorbate at the end against the TS
    <side>_bonds        every reacting bond: its length at the end (A) and
                        whether it is bonded
    <side>_other_bonds  the bonds that are not reacting bonds and are
                        different from the TS
    <side>_E            eV, the DFT energy of the end

Energies (eV, DFT)

    E_ts           the step 8 single point sp/ts. Step 12 runs no single
                   point at start.xyz, so this is the only TS energy. It is
                   used only when the structure of sp/ts is start.xyz (every
                   atom within SAME_POSITION); the note says when it is not,
                   and when sp/ts is missing
    E_initial_end, E_final_end
                   the end whose checked state is initial / final, whatever
                   the name of its folder. swapped = yes: forward ended in
                   the initial state and reverse in the final state
    Ea_fwd = E_ts - E_initial_end,  Ea_rev = E_ts - E_final_end,
    dE_rxn = E_final_end - E_initial_end
                   for a connected TS only; every other verdict gets none
    <side>_dE_pushed = E(pushed structure) - E_ts
                   the first frame of the relax of that side against the TS.
                   Negative when the TS is the top along the mode in DFT; a
                   positive value says that it is not (the note repeats it)
    Ea_fwd_sp = E(sp/ts) - E(sp/initial)
                   the step 8 barrier at the MACE geometries, to compare
                   with Ea_fwd

E_ts is DFT at the MACE TS geometry and the ends are DFT minima, so Ea_fwd
and Ea_rev are approximate. All energies are electronic: no ZPE.

The image has one panel per site, one column per reaction and one row per O
pair (atom indices, as in neb_table.png). A cell is colored by the verdict.
The number is Ea_fwd ("no E_TS": a connected TS with no E_ts); the line
under it is the state of the reverse end, then of the forward end (ini, fin,
oth). When an O pair has several TSs of a reaction the cell shows one: the
best verdict (the order above), then the lowest Ea_fwd; a TS with no Ea_fwd
comes after those with one, in the order of ts_collected.csv. The small
number in the corner is how many TSs the cell holds.

The terminal shows one line per TS (the bond lengths are only in the csv),
the count of every verdict per reaction, and the cells of the image.
"""

import csv
import importlib
import json
import os
import sys
from collections import Counter, defaultdict

import _common  # noqa: F401
import layout
import settings
from ase.io import read
from pyntaz.neb import displacements
from pyntaz.quasi_irc import verdict as irc_verdict

sys.path.insert(0, os.path.join(_common.REPO, "dft"))
from vasp_io import finished, read_dft, scf_converged  # noqa: E402

step12 = importlib.import_module("12_submit_dft_irc")   # a name that starts with a digit

OUT_CSV = "dft_irc_table.csv"       # in DFT_TS/
OUT_PNG = "dft_irc_table.png"       # in DFT_TS/
SAME_POSITION = 1e-3                # A, sp/ts is start.xyz when no atom differs by more
                                    # (the POSCAR precision, as dft/vasp_io.POSITION_TOL)
FORWARD, REVERSE = layout.DFT_IRC_SIDES
SP_TS, SP_INITIAL = "ts", "initial"     # the step 8 states this table reads

CELL = 0.62                 # inches per square; the font sizes below fit this size
PANELS_PER_ROW = 4          # panels side by side
# the order is the rank of a cell; the first four colors are those of neb_table.png
RANK = ["connected", "same_side", "other_state", "not_converged", "unfinished", "no IRC"]
COLOR = {"connected": "#1b9e77", "same_side": "#e6ab02", "other_state": "#7570b3",
         "not_converged": "#bdbdbd", "unfinished": "#ffffff", "no IRC": "#e8e8e8"}
WHITE_INK = ("connected", "other_state")    # verdicts with white text on their color
EDGE = "#cccccc"            # outline of a cell with no TS
SHORT = {"initial": "ini", "final": "fin", "other": "oth"}

SIDE_COLUMNS = ("state", "converged", "steps", "fmax", "rmsd", "bonds", "other_bonds", "E",
                "dE_pushed")
COLUMNS = (["id", "site", "reaction", "reaction_name", "pair", "stem", "oxygens",
            "vib_verdict", "verdict", "swapped"]
           + ["%s_%s" % (side, name) for side in (FORWARD, REVERSE) for name in SIDE_COLUMNS]
           + ["E_ts", "E_initial_end", "E_final_end", "Ea_fwd", "Ea_rev", "dE_rxn",
              "Ea_fwd_sp", "note"])
ENERGY = "%.6f"             # an energy in the csv
DIFFERENCE = "%.4f"         # an energy difference, a force, a length in the csv


def load(path):
    with open(path) as handle:
        return json.load(handle)


def pair_label(pair):
    return " · ".join("O%d" % o for o in pair)


# ---- one TS -----------------------------------------------------------------------
def sp_energy(ts_dir, state):
    """(energy, config, problem) of the step 8 single point of one state:
    the DFT energy and the structure it belongs to, or (None, None, why)."""
    folder = os.path.join(ts_dir, layout.TS_SP_DIR, state)
    name = "%s/%s" % (layout.TS_SP_DIR, state)
    path = os.path.join(folder, layout.DFT_CONFIG)
    if not os.path.isfile(path):
        return None, None, "no %s" % name
    if not finished(folder):
        return None, None, "%s is not finished" % name
    if not scf_converged(folder):
        return None, None, "the SCF of %s did not reach EDIFF" % name
    config = read(path)
    try:
        energy, _ = read_dft(folder, config)
    except (ValueError, OSError) as error:
        return None, None, "%s: %s" % (name, error)
    return energy, config, None


def same_structure(a, b):
    return (len(a) == len(b) and a.get_chemical_symbols() == b.get_chemical_symbols()
            and float(displacements(a, b).max()) < SAME_POSITION)


def side_result(job_dir):
    """(result.json of one step 12 job, None) or (None, what the folder holds)."""
    path = os.path.join(job_dir, layout.TS_SELLA_RESULT)
    if os.path.isfile(path):
        return load(path), None
    if os.path.isfile(os.path.join(job_dir, layout.JOB_ID)):
        return None, "%s, no %s" % (layout.JOB_ID, layout.TS_SELLA_RESULT)
    return None, "no %s" % layout.JOB_ID


def bond_text(result):
    return "; ".join("%s %.3f %s" % (b["name"], b["end"], "bonded" if b["bonded"] else "not bonded")
                     for b in result["bonds"])


def other_bond_text(result, symbols):
    """'C290-O71 formed; ...' (atom indices only when start.xyz is missing)."""
    def atom(i):
        return "%s%d" % (symbols[i] if symbols else "", i)
    return "; ".join("%s-%s %s" % (atom(i), atom(j), what) for i, j, what in result["other_bonds"])


def collect(row, order, dft_ts):
    """Everything the table holds about the TS of one ts_collected.csv row.
    Values that do not exist are None."""
    ts_dir = os.path.join(dft_ts, row["id"])
    quasi = os.path.join(ts_dir, layout.QUASI_IRC_DIR)
    vib_dir = os.path.join(quasi, layout.DFT_VIB_DIR)
    entry = {"id": row["id"], "site": row["site"], "reaction": int(row["reaction"]),
             "reaction_name": row["reaction_name"], "pair": row["pair"], "stem": row["stem"],
             "oxygens": row["oxygens"], "pair_key": tuple(int(o) for o in row["oxygens"].split()),
             "order": order, "vib_verdict": None, "swapped": None, "E_ts": None,
             "E_initial_end": None, "E_final_end": None, "Ea_fwd": None, "Ea_rev": None,
             "dE_rxn": None, "Ea_fwd_sp": None}
    notes = []

    vib_path = os.path.join(vib_dir, layout.TS_SELLA_RESULT)
    if os.path.isfile(vib_path):
        entry["vib_verdict"] = load(vib_path)["verdict"]

    # ---- the two sides and the verdict
    results, missing = {}, {}
    for side in (FORWARD, REVERSE):
        results[side], missing[side] = side_result(os.path.join(quasi, layout.DFT_IRC_DIR, side))
    started = any(os.path.isfile(os.path.join(quasi, layout.DFT_IRC_DIR, side, name))
                  for side in (FORWARD, REVERSE)
                  for name in (layout.JOB_ID, layout.TS_SELLA_RESULT))
    reason = None if started else step12.no_irc(vib_dir)
    if results[FORWARD] is not None and results[REVERSE] is not None:
        entry["verdict"] = irc_verdict(results[FORWARD], results[REVERSE])
    elif reason is not None:
        entry["verdict"] = "no IRC"
        notes.append(reason)
    else:
        entry["verdict"] = "unfinished"
        notes += ["%s: %s" % (side, missing[side]) for side in (FORWARD, REVERSE)
                  if results[side] is None]

    # ---- the TS energy: sp/ts, only when its structure is start.xyz
    start_path = os.path.join(quasi, layout.TS_START)
    start = read(start_path) if os.path.isfile(start_path) else None
    e_sp_ts, config, problem = sp_energy(ts_dir, SP_TS)
    if problem is not None:
        notes.append("%s: no E_ts" % problem)
    elif start is None:
        notes.append("no %s/%s: no E_ts" % (layout.QUASI_IRC_DIR, layout.TS_START))
    elif not same_structure(config, start):
        notes.append("%s/%s is not the structure of %s/%s: no E_ts"
                     % (layout.TS_SP_DIR, SP_TS, layout.QUASI_IRC_DIR, layout.TS_START))
    else:
        entry["E_ts"] = e_sp_ts
    e_ts = entry["E_ts"]

    # ---- the check columns of each side
    symbols = start.get_chemical_symbols() if start is not None else None
    for side in (FORWARD, REVERSE):
        result = results[side]
        values = dict.fromkeys(SIDE_COLUMNS)
        if result is not None:
            values.update({"state": result["state"], "converged": result["converged"],
                           "steps": result["n_steps"], "fmax": result["fmax"],
                           "rmsd": result["rmsd_adsorbate"], "bonds": bond_text(result),
                           "other_bonds": other_bond_text(result, symbols),
                           "E": result["energy"]})
            pushed = result.get("energy_pushed")
            if pushed is not None and e_ts is not None:
                values["dE_pushed"] = pushed - e_ts
                if values["dE_pushed"] > 0:
                    notes.append("%s: the pushed structure is %.3f eV above the TS"
                                 % (side, values["dE_pushed"]))
        for name, value in values.items():
            entry["%s_%s" % (side, name)] = value

    # ---- the barrier: a connected TS only, the ends by their checked state
    if entry["verdict"] == "connected":
        ends = {results[side]["state"]: results[side] for side in (FORWARD, REVERSE)}
        entry["E_initial_end"] = ends["initial"]["energy"]
        entry["E_final_end"] = ends["final"]["energy"]
        entry["dE_rxn"] = entry["E_final_end"] - entry["E_initial_end"]
        entry["swapped"] = results[FORWARD]["state"] == "initial"
        if entry["swapped"]:
            notes.append("swapped: %s ended in the initial state" % FORWARD)
        if e_ts is not None:
            entry["Ea_fwd"] = e_ts - entry["E_initial_end"]
            entry["Ea_rev"] = e_ts - entry["E_final_end"]

    # ---- the step 8 barrier at the MACE geometries
    e_sp_initial, _, problem = sp_energy(ts_dir, SP_INITIAL)
    if e_sp_ts is not None and e_sp_initial is not None:
        entry["Ea_fwd_sp"] = e_sp_ts - e_sp_initial
    elif e_sp_ts is not None:
        notes.append("%s: no Ea_fwd_sp" % problem)

    entry["note"] = "; ".join(notes)
    return entry


# ---- the csv ----------------------------------------------------------------------
def csv_value(name, value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return (ENERGY if name in ("E_ts", "E_initial_end", "E_final_end")
                or name.endswith("_E") else DIFFERENCE) % value
    return value


def write_csv(entries, path):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for e in entries:
            writer.writerow({name: csv_value(name, e[name]) for name in COLUMNS})
    print("wrote %s" % path)


# ---- the terminal -----------------------------------------------------------------
def number(value, form="%7.2f"):
    return form % value if value is not None else " " * (len(form % 0.0) - 1) + "-"


def side_text(e, side):
    if e["%s_state" % side] is None:
        return "%-21s" % "-"
    return "%-7s %3d %5.3f%s" % (e["%s_state" % side], e["%s_steps" % side], e["%s_fmax" % side],
                                 "    " if e["%s_converged" % side] else " NC ")


def print_rows(entries):
    """One line per TS, by reaction, and a second line when there is a note."""
    width = max(len(e["id"]) for e in entries)
    by_reaction = defaultdict(list)
    for e in entries:
        by_reaction[e["reaction"]].append(e)
    head = "  %-13s %-*s  %-21s %-21s %7s %7s %7s %9s %8s %8s" % (
        "verdict", width, "TS", REVERSE + " end", FORWARD + " end", "Ea_fwd", "Ea_rev",
        "dE_rxn", "Ea_fwd_sp", "push_rev", "push_fwd")
    for index in sorted(by_reaction):
        print("\nR%-3d %s" % (index, by_reaction[index][0]["reaction_name"]))
        print(head)
        for e in by_reaction[index]:
            print("  %-13s %-*s  %s %s %s %s %s %s %s %s" % (
                e["verdict"], width, e["id"], side_text(e, REVERSE), side_text(e, FORWARD),
                number(e["Ea_fwd"]), number(e["Ea_rev"]), number(e["dE_rxn"]),
                number(e["Ea_fwd_sp"], "%9.2f"), number(e["%s_dE_pushed" % REVERSE], "%8.3f"),
                number(e["%s_dE_pushed" % FORWARD], "%8.3f")))
            if e["note"]:
                print("  %-13s %s" % ("", e["note"]))
    print("\nan end: its state, steps, fmax (eV/A), NC = not converged. Energies in eV. "
          "push_rev, push_fwd = E(pushed) - E_ts")


def print_counts(entries):
    """How many TSs have each verdict, per reaction, and how many barriers."""
    reactions = sorted({e["reaction"] for e in entries})
    counts = Counter((e["reaction"], e["verdict"]) for e in entries)
    print("\n%-6s" % "" + "".join("%15s" % v for v in RANK) + "%8s" % "TSs")
    for r in reactions:
        print("%-6s" % ("R%d" % r) + "".join("%15d" % counts[(r, v)] for v in RANK)
              + "%8d" % sum(counts[(r, v)] for v in RANK))
    print("%-6s" % "all" + "".join("%15d" % sum(counts[(r, v)] for r in reactions) for v in RANK)
          + "%8d" % len(entries))
    connected = [e for e in entries if e["verdict"] == "connected"]
    print("%d of %d connected TSs have E_ts, so Ea_fwd and Ea_rev (the others: see the notes)"
          % (sum(e["Ea_fwd"] is not None for e in connected), len(connected)))


# ---- the cells --------------------------------------------------------------------
def cell_rank(e):
    """Lower is shown: the verdict, then the lowest Ea_fwd; a TS with no
    Ea_fwd after those with one, in the order of ts_collected.csv."""
    return (RANK.index(e["verdict"]), e["Ea_fwd"] is None,
            e["Ea_fwd"] if e["Ea_fwd"] is not None else 0.0, e["order"])


def states_text(e):
    """'ini · fin': the state of the reverse end, then of the forward end."""
    return " · ".join(SHORT[e["%s_state" % side]] for side in (REVERSE, FORWARD))


def build_panels(entries):
    """One panel per site, in the order of settings.SITES: its O pairs (rows)
    and, per (reaction, pair), the TSs of the cell, the shown one first."""
    sites = [s for s in settings.SITES if any(e["site"] == s for e in entries)]
    sites += sorted({e["site"] for e in entries} - set(sites))
    panels = []
    for site in sites:
        part = [e for e in entries if e["site"] == site]
        cells = defaultdict(list)
        for e in part:
            cells[(e["reaction"], e["pair_key"])].append(e)
        for members in cells.values():
            members.sort(key=cell_rank)
        panels.append({"site": site, "rows": sorted({e["pair_key"] for e in part}),
                       "cells": dict(cells)})
    return panels


def cell_words(e):
    """(the large text, the small text under it) of the cell that shows ``e``."""
    if e["verdict"] in ("unfinished", "no IRC"):
        return e["verdict"], None
    if e["verdict"] == "connected":
        return ("%.2f" % e["Ea_fwd"] if e["Ea_fwd"] is not None else "no E_TS"), states_text(e)
    return None, states_text(e)


def print_cells(panels, reactions):
    for panel in panels:
        print("\n=== %s" % panel["site"])
        print("%-14s" % "" + "".join("%26s" % ("R%d" % r) for r in reactions))
        for p in panel["rows"]:
            line = "%-14s" % pair_label(p)
            for r in reactions:
                members = panel["cells"].get((r, p))
                if not members:
                    line += "%26s" % "-"
                    continue
                large, small = cell_words(members[0])
                text = " ".join(t for t in (large, small) if t)
                if members[0]["verdict"] not in ("connected", "unfinished", "no IRC"):
                    text = "%s %s" % (members[0]["verdict"][:5], text)
                line += "%26s" % (text + (" [%d]" % len(members) if len(members) > 1 else ""))
            print(line)
    print("\ncell: Ea_fwd (eV) of a connected TS, then the reverse end · the forward end; "
          "[n] = TSs in the cell")


# ---- the image --------------------------------------------------------------------
def draw(panels, reactions, names, where, out):
    """One figure with the panels side by side, PANELS_PER_ROW per line. All
    positions are in cells: x to the right, y down. matplotlib is imported
    here, so the csv and the terminal table do not need it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    ncol = len(reactions)
    step = 2.6 + ncol + 0.9                     # row labels + cells + gap
    per_row = min(PANELS_PER_ROW, len(panels))
    tops, y = [], 1.8                           # y of the top of every line of panels
    for k in range(0, len(panels), per_row):
        tops.append(y)
        y += 2.0 + max(len(panel["rows"]) for panel in panels[k:k + per_row]) + 1.0
    notes = ["number: Ea_fwd = E(sp/ts) - E(initial end) of a connected TS, eV "
             "(no E_TS: no step 8 single point of this TS)",
             "under it: the state of the reverse end · the state of the forward end "
             "(ini = initial, fin = final, oth = other)",
             "one TS per cell: the best verdict, then the lowest Ea_fwd; "
             "corner: how many TSs the cell holds"]
    width, height = 0.4 + step * per_row, y + 1.0 + 0.5 * (len(notes) + ncol)
    fig = plt.figure(figsize=(CELL * width, CELL * height), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0.4, 0.6, "DFT quasi-IRC: verdict and barrier Ea_fwd (eV)", fontsize=10, va="center")
    ax.text(0.4, 1.3, where, fontsize=9, va="center", color="#555555")

    for k, panel in enumerate(panels):
        x0 = 0.4 + (k % per_row) * step + 2.6
        y0 = tops[k // per_row] + 2.0
        ax.text(x0, y0 - 1.4, panel["site"], fontsize=13, fontweight="bold", va="center")
        for j, r in enumerate(reactions):
            ax.text(x0 + j + .5, y0 - .4, "R%d" % r, ha="center", va="center", fontsize=9)
        for i, p in enumerate(panel["rows"]):
            ax.text(x0 - .25, y0 + i + .5, pair_label(p), ha="right", va="center", fontsize=8.5)
            for j, r in enumerate(reactions):
                members = panel["cells"].get((r, p))
                if not members:                 # no TS of this reaction on this pair
                    ax.add_patch(Rectangle((x0 + j, y0 + i), 1, 1, facecolor="white",
                                           edgecolor=EDGE))
                    continue
                shown = members[0]
                large, small = cell_words(shown)
                ink = "white" if shown["verdict"] in WHITE_INK else "#262626"
                ax.add_patch(Rectangle((x0 + j, y0 + i), 1, 1, facecolor=COLOR[shown["verdict"]],
                                       edgecolor=EDGE if shown["verdict"] == "unfinished"
                                       else "white"))
                if large is not None:
                    numeric = shown["Ea_fwd"] is not None
                    ax.text(x0 + j + .5, y0 + i + (.40 if small else .5), large, ha="center",
                            va="center", fontsize=8.5 if numeric else 6, color=ink)
                if small is not None:
                    ax.text(x0 + j + .5, y0 + i + (.76 if large else .5), small, ha="center",
                            va="center", fontsize=6, color=ink)
                if len(members) > 1:
                    ax.text(x0 + j + .93, y0 + i + .08, str(len(members)), ha="right", va="top",
                            fontsize=5.5, color=ink)

    x = 0.4
    for v in RANK:                              # legend: colored box + word
        ax.add_patch(Rectangle((x, y - .17), .5, .34, facecolor=COLOR[v], edgecolor=EDGE, lw=.5))
        ax.text(x + .65, y, v, fontsize=8, va="center")
        x += 1.1 + 0.135 * len(v)
    for n, line in enumerate(notes + ["R%d  %s" % (r, names[r]) for r in reactions]):
        ax.text(0.4, y + .9 + .5 * n, line, fontsize=7.5, va="center", color="#555555")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote %s" % out)


def main():
    dft_ts = os.path.join(layout.framework_dir(settings.MODEL, settings.ROUND,
                                               settings.FRAMEWORK), layout.DFT_TS)
    table = os.path.join(dft_ts, layout.TS_COLLECT_CSV)
    if not os.path.isfile(table):
        sys.exit("%s not found -- run scripts/07_collect_ts.py first" % table)
    with open(table) as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        sys.exit("%s has no rows -- nothing to show" % table)
    print("%s: %d TSs" % (table, len(rows)))
    entries = [collect(row, order, dft_ts) for order, row in enumerate(rows)]

    print_rows(entries)
    print_counts(entries)
    reactions = sorted({e["reaction"] for e in entries})
    names = {e["reaction"]: e["reaction_name"] for e in entries}
    panels = build_panels(entries)
    print_cells(panels, reactions)
    print()
    write_csv(entries, os.path.join(dft_ts, OUT_CSV))
    draw(panels, reactions, names, dft_ts, os.path.join(dft_ts, OUT_PNG))


if __name__ == "__main__":
    main()
