#!/usr/bin/env python
"""Table of the DFT quasi-IRCs (step 12), in the style of a table in a paper:
one PNG for each reaction and one csv. Every TS with a quasi-IRC is a row,
with the energy and the verdict of its initial state (IS), its TS and its
final state (FS). It only reads: it submits nothing and does not call squeue.

    python analysis/dft_irc_table.py
    # for the MODEL, ROUND and FRAMEWORK set in scripts/settings.py; with
    # F = runs/<MODEL>/<ROUND>/<FRAMEWORK> it reads F/DFT_TS/ts_collected.csv
    # and writes
    #   F/DFT_TS/dft_irc_table_R<i>.png   the table of reaction <i>
    #   F/DFT_TS/dft_irc_table.csv        the same values, all reactions

For every row of ts_collected.csv, with T = F/DFT_TS/<id>, the script reads

    T/quasi_irc/irc/<side>/result.json   step 12, <side> = forward, reverse
    T/quasi_irc/vib/result.json          step 11
    T/quasi_irc/start.xyz                the TS that both sides were pushed from
    T/sp/ts/                             step 8: config.extxyz and OUTCAR

Rows: every TS with a step 12 job (a job.id or a result.json in a side
folder), in the order of settings.SITES, then the O pair, then
ts_collected.csv. No TS is picked as the best one. A TS with no step 12 job
is not a row; a line under the table counts them, with the reason of step 12
(scripts/12_submit_dft_irc.py, no_irc).

Columns: Reaction, Site, O pair (atom indices), TS guess (the name of the
guess folder, to tell the TSs of one O pair apart), then

    E_IS, E_FS   the DFT energy (eV) of the end of the quasi-IRC whose
                 checked state is initial / final (the bond check of step
                 12), whatever the name of its folder. When both ends are
                 the same state, IS is the reverse end and FS the forward
                 end. Verdict:
                   ok             the end is this state and its relax converged
                   not converged  the end is this state, the relax stopped
                                  before DFT_IRC_FMAX
                   not found      both sides finished, no end is this state
                   unfinished     a side has no result.json and the other
                                  end is not this state
    E_TS         the step 8 single point sp/ts (eV). Step 12 runs no single
                 point at start.xyz, so this is the only TS energy. It is
                 used only when the structure of sp/ts is start.xyz (every
                 atom within SAME_POSITION); else it is empty and the csv
                 note says why. Verdict: the step 11 word, first-order or
                 higher-order
    Ea           E_TS - E_IS, only when IS and FS are ok and E_TS is there
    dE_rxn       E_FS - E_IS, only when IS and FS are ok

In the PNG the energy and the verdict of a state are in the same cell: the
energy on the first line, the verdict under it. The name of the reaction is
under the table. The csv has the same values, one column each, plus the id
of the TS folder and a note (why E_TS is empty).

E_TS is DFT at the MACE TS geometry and the ends are DFT minima, so Ea is
approximate. All energies are electronic: no ZPE, so dE_rxn is not an
enthalpy.

The terminal shows one line per reaction and why E_TS is empty.
"""

import csv
import importlib
import json
import os
import sys
from collections import Counter

import _common  # noqa: F401
import layout
import settings
from ase.io import read
from pyntaz.neb import displacements

sys.path.insert(0, os.path.join(_common.REPO, "dft"))
from vasp_io import finished, read_dft, scf_converged  # noqa: E402

step12 = importlib.import_module("12_submit_dft_irc")   # a name that starts with a digit

OUT_CSV = "dft_irc_table.csv"           # in DFT_TS/
OUT_PNG = "dft_irc_table_R%d.png"       # in DFT_TS/, one for each reaction
SAME_POSITION = 1e-3                    # A, sp/ts is start.xyz when no atom differs by more
                                        # (the POSCAR precision, as dft/vasp_io.POSITION_TOL)
FORWARD, REVERSE = layout.DFT_IRC_SIDES
SP_TS = "ts"                            # the step 8 state with the TS energy
# the side that was pushed toward each state: it comes first when both ends are that state
TOWARD = {"initial": (REVERSE, FORWARD), "final": (FORWARD, REVERSE)}
OK = "ok"

COLUMNS = ["reaction", "site", "oxygens", "stem", "E_IS", "IS_verdict", "E_TS", "TS_verdict",
           "E_FS", "FS_verdict", "Ea", "dE_rxn", "id", "note"]

# ---- the look of the PNG ----------------------------------------------------------
DPI = 200
FONTS = ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"]   # first one found
SIZE, SMALL = 11, 9.5       # points: a cell, and the verdicts and the lines under the table
LINE = 0.25                 # inches, the unit of every height below
ROW = 1.75                  # a row: the energy line and the verdict line
GAP = 0.30                  # inches between two columns
MARGIN = 0.20               # inches around the table
INK, GRAY = "#111111", "#4a4a4a"
HEAD = ["Reaction", "Site", "O pair", "TS guess", r"$E_{\mathrm{IS}}$ (eV)",
        r"$E_{\mathrm{TS}}$ (eV)", r"$E_{\mathrm{FS}}$ (eV)", r"$E_{\mathrm{a}}$ (eV)",
        r"$\Delta E_{\mathrm{rxn}}$ (eV)"]
N_LEFT = 4                  # the first columns are left-aligned, the others centered
NOTES = ["IS, FS: the end of the quasi-IRC with that state. ok; not converged; not found: "
         "no end is this state; unfinished.",
         "TS: single point at the MACE TS geometry; first-order or higher-order from the DFT "
         "vibrations.",
         "Ea = E(TS) \u2212 E(IS) and \u0394E(rxn) = E(FS) \u2212 E(IS), only when IS and FS "
         "are ok. Electronic energies, no ZPE."]


def load(path):
    with open(path) as handle:
        return json.load(handle)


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


def ts_energy(ts_dir):
    """(E_TS, why it is None): the single point sp/ts, only when its
    structure is quasi_irc/start.xyz."""
    energy, config, problem = sp_energy(ts_dir, SP_TS)
    if problem is not None:
        return None, problem
    start_path = os.path.join(ts_dir, layout.QUASI_IRC_DIR, layout.TS_START)
    if not os.path.isfile(start_path):
        return None, "no %s/%s" % (layout.QUASI_IRC_DIR, layout.TS_START)
    if not same_structure(config, read(start_path)):
        return None, "%s/%s is not the structure of %s/%s" % (
            layout.TS_SP_DIR, SP_TS, layout.QUASI_IRC_DIR, layout.TS_START)
    return energy, None


def state_cell(results, state):
    """(energy, verdict) of the initial or the final state of a TS from its
    two step 12 results, {side: result.json or None}."""
    for side in TOWARD[state]:
        result = results[side]
        if result is not None and result["state"] == state:
            return result["energy"], OK if result["converged"] else "not converged"
    if any(result is None for result in results.values()):
        return None, "unfinished"
    return None, "not found"


def collect(row, order, dft_ts):
    """The table row of the TS of one ts_collected.csv row, or the reason
    (a str) why it is not a row: it has no step 12 job."""
    ts_dir = os.path.join(dft_ts, row["id"])
    quasi = os.path.join(ts_dir, layout.QUASI_IRC_DIR)
    vib_dir = os.path.join(quasi, layout.DFT_VIB_DIR)
    results, started = {}, False
    for side in (FORWARD, REVERSE):
        job_dir = os.path.join(quasi, layout.DFT_IRC_DIR, side)
        path = os.path.join(job_dir, layout.TS_SELLA_RESULT)
        results[side] = load(path) if os.path.isfile(path) else None
        started = (started or results[side] is not None
                   or os.path.isfile(os.path.join(job_dir, layout.JOB_ID)))
    if not started:
        return (step12.no_irc(vib_dir) or "not submitted").split(":")[0]

    entry = {"id": row["id"], "site": row["site"], "reaction": int(row["reaction"]),
             "reaction_name": row["reaction_name"], "stem": row["stem"],
             "oxygens": row["oxygens"], "pair_key": tuple(int(o) for o in row["oxygens"].split()),
             "order": order, "Ea": None, "dE_rxn": None}
    entry["E_IS"], entry["IS_verdict"] = state_cell(results, "initial")
    entry["E_FS"], entry["FS_verdict"] = state_cell(results, "final")
    entry["E_TS"], problem = ts_energy(ts_dir)
    entry["note"] = "" if problem is None else "%s: no E_TS" % problem
    vib_path = os.path.join(vib_dir, layout.TS_SELLA_RESULT)
    entry["TS_verdict"] = (load(vib_path)["verdict"].replace("_", "-") if os.path.isfile(vib_path)
                           else "no step 11 result")
    if entry["IS_verdict"] == OK and entry["FS_verdict"] == OK:
        entry["dE_rxn"] = entry["E_FS"] - entry["E_IS"]
        if entry["E_TS"] is not None:
            entry["Ea"] = entry["E_TS"] - entry["E_IS"]
    return entry


def collect_all(rows, dft_ts):
    """(entries in table order, {reaction: Counter of the reasons for no step
    12 job}, {reaction: name})."""
    entries, skipped, names = [], {}, {}
    for order, row in enumerate(rows):
        reaction = int(row["reaction"])
        names[reaction] = row["reaction_name"]
        skipped.setdefault(reaction, Counter())
        entry = collect(row, order, dft_ts)
        if isinstance(entry, str):
            skipped[reaction][entry] += 1
        else:
            entries.append(entry)
    sites = list(settings.SITES) + sorted({e["site"] for e in entries} - set(settings.SITES))
    entries.sort(key=lambda e: (e["reaction"], sites.index(e["site"]), e["pair_key"], e["order"]))
    return entries, skipped, names


# ---- the csv and the terminal -----------------------------------------------------
def csv_value(name, value):
    if value is None:
        return ""
    if isinstance(value, float):
        return ("%.6f" if name in ("E_IS", "E_TS", "E_FS") else "%.4f") % value
    return value


def write_csv(entries, path):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for e in entries:
            writer.writerow({name: csv_value(name, e[name]) for name in COLUMNS})
    print("wrote %s" % path)


def skipped_text(reasons):
    """'3 TSs (2 step 11 verdict minimum, 1 wrong mode)' of one reaction."""
    total = sum(reasons.values())
    return "%d TS%s (%s)" % (total, "" if total == 1 else "s",
                             ", ".join("%d %s" % (n, why) for why, n in sorted(reasons.items())))


def print_summary(entries, skipped, names):
    """One line per reaction, then why E_TS is empty."""
    print("\n%-5s %8s %14s %8s %8s" % ("", "rows", "IS and FS ok", "with Ea", "no IRC"))
    for reaction in sorted(names):
        part = [e for e in entries if e["reaction"] == reaction]
        print("%-5s %8d %14d %8d %8d   %s" % (
            "R%d" % reaction, len(part), sum(e["dE_rxn"] is not None for e in part),
            sum(e["Ea"] is not None for e in part), sum(skipped[reaction].values()),
            names[reaction]))
    print("%-5s %8d %14d %8d %8d" % (
        "all", len(entries), sum(e["dE_rxn"] is not None for e in entries),
        sum(e["Ea"] is not None for e in entries), sum(sum(c.values()) for c in skipped.values())))
    why = Counter(e["note"] for e in entries if e["note"])
    for note, n in sorted(why.items()):
        print("%d row%s: %s" % (n, "" if n == 1 else "s", note))
    print()


# ---- the PNG ----------------------------------------------------------------------
def number(value, digits=3):
    """'−1802.914' with a real minus sign, '–' for no value."""
    return "\u2013" if value is None else ("%.*f" % (digits, value)).replace("-", "\u2212")


def table_cells(part):
    """([(first-line texts, verdict texts)], rows that start a new site) of
    the rows of one reaction, one text per column ('' = nothing). A label
    that repeats the row above (the reaction, the site, the O pair) is left
    out."""
    cells, new_site, last = [], [], (None, None)
    for k, e in enumerate(part):
        here = (e["site"], e["pair_key"])
        first = ["R%d" % e["reaction"] if k == 0 else "",
                 e["site"] if here[0] != last[0] else "",
                 "\u2013".join("O%d" % o for o in e["pair_key"]) if here != last else "",
                 e["stem"], number(e["E_IS"]), number(e["E_TS"]), number(e["E_FS"]),
                 number(e["Ea"], 2), number(e["dE_rxn"], 2)]
        second = ["", "", "", "", e["IS_verdict"], e["TS_verdict"], e["FS_verdict"], "", ""]
        if k and here[0] != last[0]:
            new_site.append(k)
        cells.append((first, second))
        last = here
    return cells, new_site


def draw(reaction, name, part, reasons, out):
    """The table of one reaction as a PNG. Every column is as wide as its
    widest text, so the table fits any font and any guess name. matplotlib is
    imported here, so the csv does not need it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells, new_site = table_cells(part)
    caption = ("Table R%d. DFT quasi-IRC: energy and verdict of the initial state (IS), the TS "
               "and the final state (FS)." % reaction)
    under = list(NOTES)
    if reasons:
        under.append("No quasi-IRC, not in the table: %s." % skipped_text(reasons))
    under.append("R%d   %s" % (reaction, name))

    with plt.rc_context({"font.family": "serif", "font.serif": FONTS, "mathtext.fontset": "stix"}):
        scratch = plt.figure(figsize=(1, 1), dpi=DPI)
        renderer = scratch.canvas.get_renderer()

        def width(text, size, style="normal"):
            if not text:
                return 0.0
            item = scratch.text(0, 0, text, size=size, style=style)
            inches = item.get_window_extent(renderer).width / DPI
            item.remove()
            return inches

        widths = [max([width(HEAD[k], SIZE)] + [width(first[k], SIZE) for first, _ in cells]
                      + [width(second[k], SMALL, "italic") for _, second in cells])
                  for k in range(len(HEAD))]
        lefts, x = [], MARGIN
        for w in widths:
            lefts.append(x)
            x += w + GAP
        table_right = x - GAP
        total_width = max([table_right] + [MARGIN + width(caption, SIZE)]
                          + [MARGIN + width(line, SMALL) for line in under]) + MARGIN
        plt.close(scratch)

        n_lines = (0.6 + 1.25 + 0.2 + 1.05 + 0.2 + ROW * len(cells) + 0.3 * len(new_site) + 0.1
                   + 0.3 + 0.9 * len(under) + 0.5)
        fig = plt.figure(figsize=(total_width, LINE * n_lines), dpi=DPI)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, total_width)
        ax.set_ylim(n_lines, 0)             # x in inches, y in lines, down
        ax.axis("off")

        def put(k, y, text, size=SIZE, **kwargs):
            kwargs.setdefault("color", INK)
            if k < N_LEFT:
                ax.text(lefts[k], y, text, size=size, ha="left", va="center", **kwargs)
            else:
                ax.text(lefts[k] + widths[k] / 2, y, text, size=size, ha="center", va="center",
                        **kwargs)

        def rule(y, weight):
            ax.plot([MARGIN, table_right], [y, y], color=INK, lw=weight, solid_capstyle="butt")

        y = 0.6
        ax.text(MARGIN, y + 0.5, caption, size=SIZE, va="center", color=INK)
        y += 1.25
        rule(y, 1.4)
        y += 0.2
        for k, label in enumerate(HEAD):
            put(k, y + 0.5, label)
        y += 1.05
        rule(y, 0.7)
        y += 0.2
        for k, (first, second) in enumerate(cells):
            if k in new_site:
                y += 0.3
            for column, text in enumerate(first):
                put(column, y + 0.52, text)
            for column, text in enumerate(second):
                put(column, y + 1.2, text, size=SMALL, style="italic", color=GRAY)
            y += ROW
        y += 0.1
        rule(y, 1.4)
        y += 0.3
        for line in under:
            ax.text(MARGIN, y + 0.45, line, size=SMALL, va="center", color=INK)
            y += 0.9
        fig.savefig(out, facecolor="white")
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
    entries, skipped, names = collect_all(rows, dft_ts)

    print_summary(entries, skipped, names)
    write_csv(entries, os.path.join(dft_ts, OUT_CSV))
    for reaction in sorted(names):
        part = [e for e in entries if e["reaction"] == reaction]
        if not part:
            print("R%d: no TS with a quasi-IRC, no table" % reaction)
            continue
        draw(reaction, names[reaction], part, skipped[reaction],
             os.path.join(dft_ts, OUT_PNG % reaction))


if __name__ == "__main__":
    main()
