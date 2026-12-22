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


def end(state, energy, converged=True):
    """The part of a step 12 result.json that the table reads."""
    return {"state": state, "converged": converged, "energy": energy}


def make_ts(dft_ts, ident, forward=None, reverse=None, job_ids=(), sp_ts=E_TS, sp_ts_shift=0.0,
            vib="first_order", stretch=0.6, oxygens="0 1"):
    """One TS folder; returns its ts_collected.csv row. ``forward`` and
    ``reverse`` are result.json dicts (None: no result), ``job_ids`` the sides
    with a job.id, ``sp_ts`` the step 8 energy (None: no single point),
    ``sp_ts_shift`` moves the H of sp/ts away from start.xyz."""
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
    if sp_ts is not None:
        sp_dir = os.path.join(ts_dir, layout.TS_SP_DIR, "ts")
        os.makedirs(sp_dir)
        write(os.path.join(sp_dir, layout.DFT_CONFIG), structure(sp_ts_shift), format="extxyz")
        with open(os.path.join(sp_dir, ENERGY_FILE), "w") as handle:
            handle.write(repr(sp_ts))
    site, reaction, pair, stem = ident.split("/")
    return {"id": ident, "site": site, "reaction": reaction.split("_")[0],
            "reaction_name": "A <=> B", "pair": pair, "stem": stem, "oxygens": oxygens}


def collect(**kwargs):
    with tempfile.TemporaryDirectory() as dft_ts:
        return table.collect(make_ts(dft_ts, "T1/0_rxn/pair_00/stem", **kwargs), 0, dft_ts)


def close(a, b):
    return abs(a - b) < 1e-9


def test_three_good_states_give_the_barrier():
    e = collect(forward=end("final", E_TS - 0.3), reverse=end("initial", E_TS - 0.8))
    assert (e["IS_verdict"], e["TS_verdict"], e["FS_verdict"]) == ("ok", "first-order", "ok")
    assert close(e["E_IS"], E_TS - 0.8) and close(e["E_TS"], E_TS) and close(e["E_FS"], E_TS - 0.3)
    assert close(e["Ea"], 0.8) and close(e["dE_rxn"], 0.5) and e["note"] == ""
    e = collect(forward=end("final", E_TS - 0.3), reverse=end("initial", E_TS - 0.8),
                vib="higher_order")
    assert e["TS_verdict"] == "higher-order" and close(e["Ea"], 0.8)


def test_states_go_by_the_check_not_by_the_folder():
    e = collect(forward=end("initial", E_TS - 0.8), reverse=end("final", E_TS - 0.3))
    assert e["IS_verdict"] == "ok" and e["FS_verdict"] == "ok"
    assert close(e["E_IS"], E_TS - 0.8) and close(e["E_FS"], E_TS - 0.3)
    assert close(e["Ea"], 0.8) and close(e["dE_rxn"], 0.5)


def test_a_state_that_is_not_ok_gives_no_barrier():
    for forward, reverse, verdicts in (
            (end("initial", E_TS - 0.3), end("initial", E_TS - 0.8), ("ok", "not found")),
            (end("final", E_TS - 0.3), end("final", E_TS - 0.8), ("not found", "ok")),
            (end("other", E_TS - 0.3), end("initial", E_TS - 0.8), ("ok", "not found")),
            (end("final", E_TS - 0.3, converged=False), end("initial", E_TS - 0.8),
             ("ok", "not converged")),
            (end("final", E_TS - 0.3), end("initial", E_TS - 0.8, converged=False),
             ("not converged", "ok")),
            (None, end("initial", E_TS - 0.8), ("ok", "unfinished")),
            (None, end("final", E_TS - 0.3), ("unfinished", "ok")),
            (None, end("other", E_TS - 0.3), ("unfinished", "unfinished")),
            (None, None, ("unfinished", "unfinished"))):
        e = collect(forward=forward, reverse=reverse, job_ids=layout.DFT_IRC_SIDES)
        assert (e["IS_verdict"], e["FS_verdict"]) == verdicts, verdicts
        assert e["Ea"] is None and e["dE_rxn"] is None
        assert close(e["E_TS"], E_TS)                       # the TS energy does not need the ends
    e = collect(forward=end("initial", E_TS - 0.3), reverse=end("initial", E_TS - 0.8))
    assert close(e["E_IS"], E_TS - 0.8) and e["E_FS"] is None      # both initial: the reverse end
    e = collect(forward=end("final", E_TS - 0.3), reverse=end("final", E_TS - 0.8))
    assert close(e["E_FS"], E_TS - 0.3) and e["E_IS"] is None      # both final: the forward end
    e = collect(forward=end("final", E_TS - 0.3, converged=False), reverse=end("initial", -1.0))
    assert close(e["E_FS"], E_TS - 0.3)                     # the energy shows, the verdict warns


def test_no_ts_energy():
    ends = dict(forward=end("final", E_TS - 0.3), reverse=end("initial", E_TS - 0.8))
    e = collect(sp_ts=None, **ends)                         # step 8 did not run for this TS
    assert e["E_TS"] is None and e["Ea"] is None and close(e["dE_rxn"], 0.5)
    assert e["note"] == "no sp/ts: no E_TS" and e["TS_verdict"] == "first-order"
    e = collect(sp_ts_shift=0.01, **ends)                   # sp/ts of another structure
    assert e["E_TS"] is None and e["Ea"] is None and close(e["dE_rxn"], 0.5)
    assert "is not the structure of" in e["note"]


def test_a_ts_with_no_step_12_job_is_not_a_row():
    assert collect(vib="minimum") == "step 11 verdict minimum"
    assert collect(stretch=0.1) == "wrong mode"
    assert collect() == "not submitted"                     # step 12 would give it a job
    e = collect(vib="minimum", forward=end("final", E_TS - 0.3),
                reverse=end("initial", E_TS - 0.8))         # results on disk are shown
    assert e["TS_verdict"] == "minimum" and close(e["Ea"], 0.8)


def test_rows_csv_and_png():
    with tempfile.TemporaryDirectory() as dft_ts:
        good = dict(forward=end("final", E_TS - 0.3), reverse=end("initial", E_TS - 0.8))
        rows = [make_ts(dft_ts, "T2/0_rxn/pair_00/a", **good),
                make_ts(dft_ts, "T1/0_rxn/pair_01/b", oxygens="1 0", sp_ts=None, **good),
                make_ts(dft_ts, "T1/0_rxn/pair_00/b", **good),
                make_ts(dft_ts, "T1/0_rxn/pair_00/a", forward=end("initial", E_TS - 0.3),
                        reverse=end("initial", E_TS - 0.8)),
                make_ts(dft_ts, "T1/0_rxn/pair_00/c", vib="minimum"),
                make_ts(dft_ts, "T1/1_rxn/pair_00/a", stretch=0.1)]
        entries, skipped, names = table.collect_all(rows, dft_ts)
        # site, then O pair, then the order of ts_collected.csv; no TS is left out as a duplicate
        assert [e["id"] for e in entries] == [rows[2]["id"], rows[3]["id"], rows[1]["id"],
                                              rows[0]["id"]]
        assert dict(skipped[0]) == {"step 11 verdict minimum": 1}
        assert dict(skipped[1]) == {"wrong mode": 1} and names == {0: "A <=> B", 1: "A <=> B"}
        assert table.skipped_text(skipped[0]) == "1 TS (1 step 11 verdict minimum)"

        table.write_csv(entries, os.path.join(dft_ts, table.OUT_CSV))
        with open(os.path.join(dft_ts, table.OUT_CSV)) as handle:
            written = list(csv.DictReader(handle))
        assert list(written[0]) == table.COLUMNS and len(written) == 4
        assert written[0]["E_IS"] == "-100.800000" and written[0]["IS_verdict"] == "ok"
        assert written[0]["Ea"] == "0.8000" and written[0]["dE_rxn"] == "0.5000"
        assert written[1]["FS_verdict"] == "not found" and written[1]["E_FS"] == ""
        assert written[1]["Ea"] == "" and written[1]["dE_rxn"] == ""
        assert written[2]["E_TS"] == "" and written[2]["note"] == "no sp/ts: no E_TS"

        cells, new_site = table.table_cells(entries)
        minus, dash = "\u2212", "\u2013"
        assert cells[0][0] == ["R0", "T1", "O0" + dash + "O1", "b", minus + "100.800",
                               minus + "100.000", minus + "100.300", "0.80", "0.50"]
        assert cells[0][1] == ["", "", "", "", "ok", "first-order", "ok", "", ""]
        assert cells[1][0][:4] == ["", "", "", "a"]          # same site and O pair: not repeated
        assert cells[1][0][6:] == [dash, dash, dash] and cells[1][1][6] == "not found"
        assert cells[2][0][:4] == ["", "", "O1" + dash + "O0", "b"]
        assert cells[3][0][:3] == ["", "T2", "O0" + dash + "O1"] and new_site == [3]

        out = os.path.join(dft_ts, table.OUT_PNG % 0)
        table.draw(0, names[0], entries, skipped[0], out)
        assert os.path.getsize(out) > 0
        table.print_summary(entries, skipped, names)


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items())
             if name.startswith("test_") and callable(value)]
    for test in tests:
        print(test.__name__)
        test()
    print("\nall %d tests passed" % len(tests))
