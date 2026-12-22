"""Tests of analysis/dft_irc_table.py, the table of the step 12 quasi-IRCs.

    python tests/test_dft_irc_table.py        (or: pytest tests/test_dft_irc_table.py)

Needs ase, numpy and matplotlib; no VASP. Every TS folder is made up, and the
OUTCAR reader of step 8 (dft/vasp_io.py) is replaced by one that reads the
energy from a file energy.txt next to config.extxyz.
"""

import csv
import json
import os
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for folder in ("scripts", "analysis"):
    sys.path.insert(0, os.path.join(REPO, folder))

import layout  # noqa: E402
from ase import Atoms  # noqa: E402
from ase.io import write  # noqa: E402

import dft_irc_table as table  # noqa: E402

E_TS = -100.0
ENERGY_FILE = "energy.txt"
table.finished = lambda folder: os.path.isfile(os.path.join(folder, ENERGY_FILE))
table.scf_converged = lambda folder: True


def read_energy(folder, config):
    with open(os.path.join(folder, ENERGY_FILE)) as handle:
        return float(handle.read()), None


table.read_dft = read_energy


def structure(x_h=0.0):
    return Atoms("OOSiH", positions=[[5.0, 5.0, 5.0], [7.6, 5.0, 5.0], [3.0, 3.0, 3.0],
                                    [6.3 + x_h, 5.0, 5.0]], cell=[15.0, 15.0, 15.0], pbc=True)


def end(state, energy, converged=True, pushed=E_TS - 0.05, other=()):
    return {"state": state, "converged": converged, "fmax": 0.03 if converged else 0.2,
            "n_steps": 40 if converged else 300, "energy": energy, "energy_pushed": pushed,
            "rmsd_adsorbate": 0.5,
            "bonds": [{"name": "break *1-*3", "change": "break", "indices": [0, 3], "ts": 1.3,
                       "end": 1.0 if state == "initial" else 2.2, "bonded": state == "initial"}],
            "other_bonds": [list(bond) for bond in other]}


def make_ts(dft_ts, ident, forward=None, reverse=None, job_ids=(), sp_ts=E_TS, sp_ts_shift=0.0,
            sp_initial=E_TS - 0.6, vib="first_order", stretch=0.6):
    """One TS folder; returns its ts_collected.csv row. ``forward`` and
    ``reverse`` are result.json dicts (None: no result), ``job_ids`` the sides
    with a job.id, ``sp_ts`` / ``sp_initial`` the step 8 energies (None: no
    single point), ``sp_ts_shift`` moves the H of sp/ts away from start.xyz."""
    ts_dir = os.path.join(dft_ts, ident)
    quasi = os.path.join(ts_dir, layout.QUASI_IRC_DIR)
    os.makedirs(os.path.join(quasi, layout.DFT_VIB_DIR))
    write(os.path.join(quasi, layout.TS_START), structure(), format="extxyz")
    with open(os.path.join(quasi, layout.DFT_VIB_DIR, layout.TS_SELLA_RESULT), "w") as handle:
        json.dump({"verdict": vib, "mode_bond_stretches":
                   [{"name": "break *1-*3", "indices": [0, 3], "stretch": stretch}]}, handle)
    for side, result in zip(layout.DFT_IRC_SIDES, (forward, reverse)):
        job_dir = os.path.join(quasi, layout.DFT_IRC_DIR, side)
        if result is not None or side in job_ids:
            os.makedirs(job_dir)
            with open(os.path.join(job_dir, layout.JOB_ID), "w") as handle:
                handle.write("1\n")
        if result is not None:
            with open(os.path.join(job_dir, layout.TS_SELLA_RESULT), "w") as handle:
                json.dump(result, handle)
    for state, energy, shift in (("ts", sp_ts, sp_ts_shift), ("initial", sp_initial, -0.3)):
        if energy is None:
            continue
        sp_dir = os.path.join(ts_dir, layout.TS_SP_DIR, state)
        os.makedirs(sp_dir)
        write(os.path.join(sp_dir, layout.DFT_CONFIG), structure(shift), format="extxyz")
        with open(os.path.join(sp_dir, ENERGY_FILE), "w") as handle:
            handle.write(repr(energy))
    site, reaction, pair, stem = ident.split("/")
    return {"id": ident, "site": site, "reaction": reaction.split("_")[0],
            "reaction_name": "A <=> B", "pair": pair, "stem": stem, "oxygens": "0 1"}


def collect(**kwargs):
    with tempfile.TemporaryDirectory() as dft_ts:
        return table.collect(make_ts(dft_ts, "T1/0_rxn/pair_00/stem", **kwargs), 0, dft_ts)


def close(a, b):
    return abs(a - b) < 1e-9


def test_connected_gets_a_barrier():
    e = collect(forward=end("final", E_TS - 0.3), reverse=end("initial", E_TS - 0.8))
    assert e["verdict"] == "connected" and e["swapped"] is False and e["note"] == ""
    assert close(e["Ea_fwd"], 0.8) and close(e["Ea_rev"], 0.3) and close(e["dE_rxn"], 0.5)
    assert close(e["E_ts"], E_TS) and close(e["Ea_fwd_sp"], 0.6)
    assert close(e["forward_dE_pushed"], -0.05) and close(e["reverse_dE_pushed"], -0.05)
    assert e["reverse_state"] == "initial" and e["reverse_steps"] == 40
    assert e["reverse_bonds"] == "break *1-*3 1.000 bonded"
    assert e["vib_verdict"] == "first_order"


def test_ends_go_by_their_state_not_by_the_folder():
    e = collect(forward=end("initial", E_TS - 0.8), reverse=end("final", E_TS - 0.3),
                sp_initial=None)
    assert e["verdict"] == "connected" and e["swapped"] is True
    assert close(e["Ea_fwd"], 0.8) and close(e["Ea_rev"], 0.3)
    assert "swapped" in e["note"] and "no sp/initial" in e["note"] and e["Ea_fwd_sp"] is None


def test_other_verdicts_get_no_barrier():
    for forward, reverse, verdict in (
            (end("initial", E_TS - 0.3), end("initial", E_TS - 0.8), "same_side"),
            (end("other", E_TS - 0.3, other=[(2, 3, "formed")]), end("initial", E_TS - 0.8),
             "other_state"),
            (end("final", E_TS - 0.3, converged=False), end("initial", E_TS - 0.8),
             "not_converged")):
        e = collect(forward=forward, reverse=reverse)
        assert e["verdict"] == verdict
        assert all(e[name] is None for name in ("Ea_fwd", "Ea_rev", "dE_rxn", "E_initial_end",
                                                "E_final_end", "swapped"))
        assert close(e["forward_dE_pushed"], -0.05)         # the top check needs no verdict
    assert e["forward_converged"] is False and e["forward_steps"] == 300
    e = collect(forward=end("other", E_TS - 0.3, other=[(2, 3, "formed")]),
                reverse=end("initial", E_TS - 0.8))
    assert e["forward_other_bonds"] == "Si2-H3 formed"


def test_no_ts_energy():
    ends = dict(forward=end("final", E_TS - 0.3), reverse=end("initial", E_TS - 0.8))
    e = collect(sp_ts=None, **ends)                         # step 8 did not run for this TS
    assert e["verdict"] == "connected" and close(e["dE_rxn"], 0.5)
    assert e["E_ts"] is None and e["Ea_fwd"] is None and e["forward_dE_pushed"] is None
    assert e["note"] == "no sp/ts: no E_ts"
    e = collect(sp_ts_shift=0.01, **ends)                   # sp/ts of another structure
    assert e["E_ts"] is None and e["Ea_fwd"] is None and close(e["dE_rxn"], 0.5)
    assert "is not the structure of" in e["note"]
    assert close(e["Ea_fwd_sp"], 0.6)                       # step 8 against step 8 still holds


def test_pushed_above_the_ts_is_noted():
    e = collect(forward=end("final", E_TS - 0.3, pushed=E_TS + 0.02),
                reverse=end("initial", E_TS - 0.8))
    assert close(e["forward_dE_pushed"], 0.02)
    assert e["note"] == "forward: the pushed structure is 0.020 eV above the TS"


def test_unfinished_and_no_irc():
    e = collect(reverse=end("initial", E_TS - 0.8), job_ids=("forward",))
    assert e["verdict"] == "unfinished" and e["note"] == "forward: job.id, no result.json"
    assert e["reverse_state"] == "initial" and e["forward_state"] is None
    e = collect()                                           # step 12 would submit it
    assert e["verdict"] == "unfinished"
    assert e["note"] == "forward: no job.id; reverse: no job.id"
    e = collect(vib="minimum")
    assert e["verdict"] == "no IRC" and e["note"] == "step 11 verdict minimum"
    e = collect(stretch=0.1)
    assert e["verdict"] == "no IRC" and e["note"].startswith("wrong mode")
    e = collect(vib="minimum", forward=end("final", E_TS - 0.3),
                reverse=end("initial", E_TS - 0.8))         # results on disk are shown
    assert e["verdict"] == "connected"


def test_cell_shows_the_best_verdict_then_the_lowest_barrier():
    def entry(order, verdict, ea=None):
        return {"verdict": verdict, "Ea_fwd": ea, "order": order}
    members = [entry(0, "no IRC"), entry(1, "same_side"), entry(2, "connected"),
               entry(3, "connected", 0.9), entry(4, "connected", 0.4), entry(5, "connected"),
               entry(6, "unfinished"), entry(7, "other_state"), entry(8, "not_converged")]
    assert [e["order"] for e in sorted(members, key=table.cell_rank)] == [4, 3, 2, 5, 1, 7, 8, 6, 0]


def test_csv_and_image_are_written():
    with tempfile.TemporaryDirectory() as dft_ts:
        rows = [make_ts(dft_ts, "T1/0_rxn/pair_00/a", forward=end("final", E_TS - 0.3),
                        reverse=end("initial", E_TS - 0.8)),
                make_ts(dft_ts, "T1/0_rxn/pair_00/b", vib="minimum", sp_ts=None),
                make_ts(dft_ts, "T2/1_rxn/pair_01/a", forward=end("initial", E_TS - 0.3),
                        reverse=end("initial", E_TS - 0.3), sp_ts=None)]
        entries = [table.collect(row, order, dft_ts) for order, row in enumerate(rows)]
        table.write_csv(entries, os.path.join(dft_ts, table.OUT_CSV))
        with open(os.path.join(dft_ts, table.OUT_CSV)) as handle:
            written = list(csv.DictReader(handle))
        assert list(written[0]) == table.COLUMNS and len(written) == 3
        assert written[0]["Ea_fwd"] == "0.8000" and written[0]["swapped"] == "no"
        assert written[0]["E_ts"] == "-100.000000" and written[0]["reverse_converged"] == "yes"
        assert written[1]["verdict"] == "no IRC" and written[1]["Ea_fwd"] == ""
        assert written[2]["verdict"] == "same_side" and written[2]["swapped"] == ""

        panels = table.build_panels(entries)
        assert [panel["site"] for panel in panels] == ["T1", "T2"]
        assert [e["id"] for e in panels[0]["cells"][(0, (0, 1))]] == [rows[0]["id"], rows[1]["id"]]
        assert table.cell_words(entries[0]) == ("0.80", "ini · fin")
        assert table.cell_words(entries[1]) == ("no IRC", None)
        assert table.cell_words(entries[2]) == (None, "ini · ini")
        out = os.path.join(dft_ts, table.OUT_PNG)
        table.draw(panels, [0, 1], {0: "A <=> B", 1: "A <=> B"}, dft_ts, out)
        assert os.path.getsize(out) > 0


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items())
             if name.startswith("test_") and callable(value)]
    for test in tests:
        print(test.__name__)
        test()
    print("\nall %d tests passed" % len(tests))
