#!/usr/bin/env python
"""Step 10 -- copy every MACE NEB TS that step 7 collected into its own
quasi_irc/ folder, where step 11 (vibrations) and step 12 (quasi-IRC) run.
Submits nothing; runs on the login node.

    python scripts/10_collect_quasi_irc.py

Which TSs: every row of DFT_TS/ts_collected.csv (all sites of the framework;
step 7 does the choosing). The DFT Sella search of step 9 is not used: the
start of the next steps is the top image of the MACE band. Per TS, only what
the next steps need. With F = runs/<MODEL>/<ROUND>/<FRAMEWORK> and
T = F/DFT_TS/<site>/<i>_rxn/pair_<k>/<stem>:

    T/quasi_irc/start.xyz      copy of step 7's ts.xyz (MACE geometry, MACE
                               energy and forces)
    T/quasi_irc/ts_info.json   copy of step 7's ts_info.json

start.xyz is a saddle point of the MACE model, not of DFT: DFT forces are
left on its atoms (step 8's single point at ts.xyz gives them).

Every row reports one of:

    collected       start.xyz and ts_info.json written
    kept            quasi_irc/vib/job.id present (a step 11 job was submitted):
                    the folder is never rewritten

Every folder without a vib/job.id is written fresh on every run, so rerunning
after step 7 collected new TSs adds them. A kept folder holds the start.xyz
its job was submitted with; to give it a new start, delete its quasi_irc/
folder and rerun this step.

Needs in scripts/layout.py: DFT_TS, QUASI_IRC_DIR, DFT_VIB_DIR, TS_COLLECT_CSV,
TS_COLLECT_INFO, TS_COLLECT_STATES.
"""

import csv
import os
import shutil
import sys
from collections import Counter, defaultdict

import _common  # noqa: F401
import layout
import settings

REQUIRED_LAYOUT = ("DFT_TS", "QUASI_IRC_DIR", "DFT_VIB_DIR", "TS_COLLECT_CSV",
                   "TS_COLLECT_INFO", "TS_COLLECT_STATES")


def check_setup():
    """Stop before touching anything when a layout name is missing."""
    missing = ["layout." + n for n in REQUIRED_LAYOUT if not hasattr(layout, n)]
    if missing:
        sys.exit("missing: %s\nadd them first (see the docstring)" % ", ".join(missing))


def main():
    check_setup()
    dft_ts = os.path.join(layout.framework_dir(settings.MODEL, settings.ROUND,
                                               settings.FRAMEWORK), layout.DFT_TS)
    table = os.path.join(dft_ts, layout.TS_COLLECT_CSV)
    if not os.path.isfile(table):
        sys.exit("%s not found -- run scripts/07_collect_ts.py first" % table)
    with open(table) as handle:
        rows = list(csv.DictReader(handle))

    status = Counter()
    by_reaction = defaultdict(list)
    for row in rows:
        by_reaction[int(row["reaction"])].append(row)
    for index in sorted(by_reaction):
        print("R%-3d %s" % (index, by_reaction[index][0]["reaction_name"]))
        for row in by_reaction[index]:
            ts_dir = os.path.join(dft_ts, row["id"])
            target = os.path.join(ts_dir, layout.QUASI_IRC_DIR)
            label = "%-58s" % row["id"]
            if os.path.isfile(os.path.join(target, layout.DFT_VIB_DIR, layout.JOB_ID)):
                status["kept"] += 1
                print("  kept           %s  (step 11 job submitted)" % label)
                continue
            os.makedirs(target, exist_ok=True)
            shutil.copy2(os.path.join(ts_dir, layout.TS_COLLECT_STATES["ts"]),
                         os.path.join(target, layout.TS_START))
            shutil.copy2(os.path.join(ts_dir, layout.TS_COLLECT_INFO),
                         os.path.join(target, layout.TS_COLLECT_INFO))
            status["collected"] += 1
            print("  collected      %s" % label)

    print("\n%d rows in %s" % (len(rows), layout.TS_COLLECT_CSV))
    print(", ".join("%s %d" % item for item in sorted(status.items())))


if __name__ == "__main__":
    main()
