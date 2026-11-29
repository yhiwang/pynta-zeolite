#!/usr/bin/env python
"""Does the spread of the models find the structures where the pipeline
model is wrong? Two figures from the test-set check of mace_ft/03.

    python analysis/plot_model_check.py        # MODEL, ROUND, FRAMEWORK below

It reads runs/<MODEL>/<ROUND>/<FRAMEWORK>/model_check/test/check.csv (the
models of ROUND on the test set of the round before, which has DFT values)
and writes, next to it:

    spread_vs_error.png    one point per structure: the spread of the models
                           (x) against the real error of the pipeline model
                           (y). On the line y = x the spread is as large as
                           the error.
    spread_ranking.png     the structures sorted by spread, largest first:
                           how much of the total real error is in the first
                           10%, 20%, ... of them. "perfect" sorts by the
                           real error itself, "random" is a pick by chance.

Three panels in each figure, one per measure of check.csv:

    force, all atoms                 f_spread_all   against f_err_all
    force, adsorbate and site atoms  f_spread_site  against f_err_site
    energy                           e_spread       against |e_err|

The energy is relative to the mean of the reaction (see
mace_ft/check_models_one.py). In the first figure the color and the marker
together give the reaction. The table that is printed holds the numbers of
both figures: the rank correlation (1 = the same order, 0 = no relation),
the middle value of error / spread, and the share of the total error in the
SHARE of the structures with the largest spread.
"""

import csv
import os
import sys

import _common  # noqa: F401
import layout
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

MODEL = "mpa0"                  # the check to plot: runs/<MODEL>/<ROUND>/<FRAMEWORK>/model_check/test
ROUND = "round1"
FRAMEWORK = "MOR"
PIPELINE_MODEL = 1              # the model whose real error is on the y axis
SHARE = 0.20                    # the share of the structures marked in spread_ranking.png

FIGURE_POINTS = "spread_vs_error.png"
FIGURE_RANKING = "spread_ranking.png"
MEASURES = (                    # (title, spread column, error column without the model, unit)
    ("Force, all atoms", "f_spread_all", "f_err_all_", "eV/Å"),
    ("Force, adsorbate and site atoms", "f_spread_site", "f_err_site_", "eV/Å"),
    ("Energy, relative to the reaction mean", "e_spread", "e_err_", "eV"),
)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
COLORS = (BLUE, ORANGE, AQUA)   # reaction i: color i % 3 and marker i // 3, so every
MARKERS = ("o", "^", "s", "D", "v", "P")    # reaction has its own pair
INK, INK2, LINE = "#0b0b0b", "#52514e", "#b5b4ae"
FLOOR = 1e-6                    # values below this are drawn here (log axes)


def style(position):
    return COLORS[position % len(COLORS)], MARKERS[(position // len(COLORS)) % len(MARKERS)]


def rank_correlation(x, y):
    """Spearman: the correlation of the two orders."""
    return float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1])


def captured(order, error):
    """Share of the total error in the first 1, 2, ... structures of ``order``."""
    return np.cumsum(error[order]) / error.sum()


def clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(LINE)
    ax.tick_params(colors=INK2, labelsize=9, which="both")


folder = os.path.join(layout.framework_dir(MODEL, ROUND, FRAMEWORK), layout.MODEL_CHECK,
                      layout.CHECK_TEST)
table = os.path.join(folder, layout.CHECK_TABLE)
if not os.path.isfile(table):
    sys.exit("%s not found -- run mace_ft/03_check_models.py with CHECK_TARGET = \"test\" first"
             % table)
with open(table) as handle:
    rows = list(csv.DictReader(handle))
model = layout.model_dirname(PIPELINE_MODEL)
if "e_err_" + model not in rows[0]:
    sys.exit("%s has no real error of %s -- is PIPELINE_MODEL right, and is this a test set?"
             % (table, model))
reactions = sorted({int(row["reaction"]) for row in rows})
reaction_of = np.array([int(row["reaction"]) for row in rows])
run_name = "%s / %s / %s" % (MODEL, ROUND, FRAMEWORK)
n_pick = max(1, int(round(SHARE * len(rows))))

data = []                       # (title, unit, spread, error) per measure
for title, spread_column, error_column, unit in MEASURES:
    spread = np.array([float(row[spread_column]) for row in rows])
    error = np.abs(np.array([float(row[error_column + model]) for row in rows]))
    data.append((title, unit, spread, error))

# 1. table
print("%s   %d test structures   real error: %s" % (run_name, len(rows), model))
print("\n%-40s %10s %14s %16s %10s %10s"
      % ("measure", "rank corr", "error / spread", "top %d%% by spread" % round(100 * SHARE),
         "perfect", "random"))
print("%-40s %10s %14s %16s %10s %10s"
      % ("", "", "middle value", "share of error", "", ""))
for title, unit, spread, error in data:
    by_spread = captured(np.argsort(-spread), error)[n_pick - 1]
    perfect = captured(np.argsort(-error), error)[n_pick - 1]
    print("%-40s %10.2f %14.1f %15.0f%% %9.0f%% %9.0f%%"
          % (title, rank_correlation(spread, error),
             float(np.median(error / np.maximum(spread, FLOOR))),
             100 * by_spread, 100 * perfect, 100 * n_pick / len(rows)))

# 2. spread against real error, one point per structure
fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.4))
for ax, (title, unit, spread, error) in zip(axes, data):
    x, y = np.maximum(spread, FLOOR), np.maximum(error, FLOOR)
    for position, index in enumerate(reactions):
        color, marker = style(position)
        chosen = reaction_of == index
        ax.scatter(x[chosen], y[chosen], s=46, color=color, marker=marker, alpha=0.9,
                   edgecolors="white", linewidths=0.8)
    lo, hi = min(x.min(), y.min()) / 1.5, max(x.max(), y.max()) * 1.5
    ax.plot([lo, hi], [lo, hi], color=LINE, lw=1.0, zorder=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_box_aspect(1)         # the two axes have the same limits: a square panel
    ax.set_xlabel("spread of the models  (%s)" % unit, color=INK2)
    ax.set_ylabel("real error of %s  (%s)" % (model, unit), color=INK2)
    ax.set_title(title, fontsize=10, color=INK)
    ax.text(0.97, 0.04, "n = %d\nrank correlation %.2f\nerror / spread %.1f (middle value)"
            % (len(rows), rank_correlation(spread, error), float(np.median(y / x))),
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color=INK2,
            linespacing=1.4)
    clean(ax)
handles = []
for position, index in enumerate(reactions):
    color, marker = style(position)
    handles.append(Line2D([], [], linestyle="", marker=marker, color=color, markersize=7.5,
                          markeredgecolor="white", markeredgewidth=0.8,
                          label="R%d  (%d)" % (index, int((reaction_of == index).sum()))))
handles.append(Line2D([], [], color=LINE, lw=1.0, label="error = spread"))
fig.legend(handles=handles, frameon=False, fontsize=9.5, ncol=len(handles), loc="upper center",
           bbox_to_anchor=(0.5, 0.925), labelcolor=INK2, handletextpad=0.3, columnspacing=1.4)
fig.suptitle("%s    spread of the models against the real error, test set" % run_name,
             fontsize=12, color=INK, y=0.985)
fig.subplots_adjust(left=0.055, right=0.99, bottom=0.11, top=0.80, wspace=0.22)
out = os.path.join(folder, FIGURE_POINTS)
fig.savefig(out, dpi=150)
plt.close(fig)
print("\nwrote %s" % out)

# 3. ranking: how much of the total real error do the largest spreads hold
fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.0))
share = np.arange(1, len(rows) + 1) / len(rows)
for ax, (title, unit, spread, error) in zip(axes, data):
    by_spread = captured(np.argsort(-spread), error)
    perfect = captured(np.argsort(-error), error)
    ax.plot([0, 1], [0, 1], color=LINE, lw=1.2, linestyle=":", label="random pick")
    ax.plot(np.append(0, share), np.append(0, perfect), color=INK2, lw=1.4, linestyle="--",
            label="perfect pick (sorted by real error)")
    ax.plot(np.append(0, share), np.append(0, by_spread), color=BLUE, lw=2.0,
            label="sorted by the spread of the models")
    ax.axvline(n_pick / len(rows), color=LINE, lw=1.0, zorder=0)
    ax.scatter([n_pick / len(rows)], [by_spread[n_pick - 1]], s=46, color=BLUE, zorder=3,
               edgecolors="white", linewidths=0.8)
    ax.text(0.97, 0.04, "top %d%% by spread: %.0f%% of the error\nperfect %.0f%%,  random %.0f%%"
            % (round(100 * SHARE), 100 * by_spread[n_pick - 1], 100 * perfect[n_pick - 1],
               100 * n_pick / len(rows)),
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color=INK2,
            linespacing=1.4)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("share of the structures picked", color=INK2)
    ax.set_ylabel("share of the total real error of %s" % model, color=INK2)
    ax.set_title(title, fontsize=10, color=INK)
    clean(ax)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles[::-1], labels[::-1], frameon=False, fontsize=9.5, ncol=3, loc="upper center",
           bbox_to_anchor=(0.5, 0.925), labelcolor=INK2)
fig.suptitle("%s    does the spread find the structures with the largest error? test set"
             % run_name, fontsize=12, color=INK, y=0.985)
fig.tight_layout(rect=(0, 0, 1, 0.90))
out = os.path.join(folder, FIGURE_RANKING)
fig.savefig(out, dpi=150)
plt.close(fig)
print("wrote %s" % out)