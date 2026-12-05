#!/usr/bin/env python
"""Table of the TSs that step 7 collected for DFT: one row per reaction, one
column per site. The cell is Ea_fwd (eV, MACE: E_TS - E_initial of the same
band) in a box colored by the NEB verdict, and below it the O pair of that
band (atom indices), which is the row of that band in neb_table.png. When a
cell holds several collected TSs (TS_COLLECT_SELECT = "all") it shows the one
with the lowest E_TS, and the small number in the corner is how many it
holds. An empty box: nothing collected for that reaction on that site.

    python analysis/ts_collect_table.py
    # for the MODEL, ROUND and FRAMEWORK set in scripts/settings.py, reads
    #   runs/<MODEL>/<ROUND>/<FRAMEWORK>/DFT_TS/ts_collected.csv
    # and writes
    #   runs/<MODEL>/<ROUND>/<FRAMEWORK>/DFT_TS/ts_table.png

Everything comes from ts_collected.csv, so rerun scripts/07_collect_ts.py
first if the NEBs or TS_COLLECT_SELECT changed.
"""

import csv
import os
import sys

import _common  # noqa: F401
import layout
import settings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT_PNG = "ts_table.png"
CELL = 0.55                 # inches per unit; the font sizes below fit this size
WIDE = 1.9                  # cell width in units (the height is 1): room for the O pair

# the same order and colors as analysis/neb_barriers_table.py
RANK = ["connected", "different_ts", "intermediate", "not_converged"]
COLOR = {"connected": "#1b9e77", "different_ts": "#e6ab02", "intermediate": "#7570b3",
         "not_converged": "#bdbdbd"}
EDGE = "#cccccc"            # outline of an empty cell


def pair_label(oxygens):
    """'71 73' (the oxygens column) -> 'O71 · O73'."""
    return " · ".join("O%s" % o for o in oxygens.split())


frame_dir = layout.framework_dir(settings.MODEL, settings.ROUND, settings.FRAMEWORK)
out_dir = os.path.join(frame_dir, layout.DFT_TS)
table = os.path.join(out_dir, layout.TS_COLLECT_CSV)
if not os.path.isfile(table):
    sys.exit("%s not found -- run scripts/07_collect_ts.py first" % table)
with open(table) as handle:
    rows = list(csv.DictReader(handle))
if not rows:
    sys.exit("%s has no rows -- nothing to draw" % table)

sites = list(settings.SITES)
reactions = sorted({int(row["reaction"]) for row in rows})
names = {int(row["reaction"]): row["reaction_name"] for row in rows}
models = sorted({row["model"] for row in rows})
cells = {}                  # (reaction, site) -> (the row with the lowest E_TS, rows in the cell)
for row in rows:
    key = (int(row["reaction"]), row["site"])
    best, n = cells.get(key, (None, 0))
    if best is None or float(row["E_ts"]) < float(best["E_ts"]):
        best = row
    cells[key] = (best, n + 1)
unknown = sorted({row["site"] for row in rows} - set(sites))
if unknown:
    sys.exit("%s has sites %s that are not in settings.SITES -- is FRAMEWORK the same as "
             "in step 7?" % (table, ", ".join(unknown)))

# ---- print the same table ----------------------------------------------------------
print("%-6s" % "" + "".join("%22s" % site for site in sites))
for r in reactions:
    line = "%-6s" % ("R%d" % r)
    for site in sites:
        best, n = cells.get((r, site), (None, 0))
        line += "%22s" % ("-" if best is None else "%.2f %s %s" % (
            float(best["Ea_fwd"]), best["verdict"][:4], pair_label(best["oxygens"]).replace(" ", "")))
    print(line)

# ---- draw: positions are in units, x to the right, y down ----------------------------
x0, y0 = 1.3, 2.3           # top left corner of the cells
width = x0 + WIDE * len(sites) + 0.4
legend_y = y0 + len(reactions) + 0.7
height = legend_y + 0.9 + 0.5 * len(reactions) + 0.3
fig = plt.figure(figsize=(CELL * width, CELL * height), dpi=150)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, width)
ax.set_ylim(height, 0)
ax.set_aspect("equal")
ax.axis("off")
ax.text(0.4, 0.5, "TSs collected for DFT: Ea_fwd (eV, MACE) and the O pair   %s"
        % ", ".join(models), fontsize=10, va="center")
ax.text(0.4, 1.15, out_dir, fontsize=9, va="center", color="#555555")

for j, site in enumerate(sites):
    ax.text(x0 + WIDE * (j + .5), y0 - .4, site, ha="center", va="center", fontsize=11,
            fontweight="bold")
for i, r in enumerate(reactions):
    ax.text(x0 - .25, y0 + i + .5, "R%d" % r, ha="right", va="center", fontsize=9)
    for j, site in enumerate(sites):
        x, y = x0 + WIDE * j, y0 + i
        best, n = cells.get((r, site), (None, 0))
        if best is None:
            ax.add_patch(Rectangle((x, y), WIDE, 1, facecolor="white", edgecolor=EDGE, zorder=2))
            continue
        ink = "white" if best["verdict"] in ("connected", "intermediate") else "#262626"
        ax.add_patch(Rectangle((x, y), WIDE, 1, facecolor=COLOR.get(best["verdict"], "#e8e8e8"),
                               edgecolor="white"))
        ax.text(x + WIDE / 2, y + .37, "%.2f" % float(best["Ea_fwd"]), ha="center", va="center",
                fontsize=9.5, color=ink)
        ax.text(x + WIDE / 2, y + .76, pair_label(best["oxygens"]), ha="center", va="center",
                fontsize=6.5, color=ink)
        if n > 1:
            ax.text(x + WIDE - .07, y + .08, str(n), ha="right", va="top", fontsize=5.5, color=ink)

x = 0.4
for v in [v for v in RANK if any(row["verdict"] == v for row in rows)]:   # legend: box + word
    ax.add_patch(Rectangle((x, legend_y - .17), .5, .34, facecolor=COLOR[v], edgecolor=EDGE, lw=.5))
    ax.text(x + .65, legend_y, v, fontsize=8, va="center")
    x += 1.1 + 0.135 * len(v)
ax.add_patch(Rectangle((x, legend_y - .17), .5, .34, facecolor="white", edgecolor=EDGE, lw=.8))
ax.text(x + .65, legend_y, "nothing collected", fontsize=8, va="center")
for n, r in enumerate(reactions):
    ax.text(0.4, legend_y + .9 + .5 * n, "R%d  %s" % (r, names[r]), fontsize=7.5, va="center",
            color="#555555")
out = os.path.join(out_dir, OUT_PNG)
fig.savefig(out, bbox_inches="tight", pad_inches=0.15)
plt.close(fig)
print("\nwrote %s" % out)
