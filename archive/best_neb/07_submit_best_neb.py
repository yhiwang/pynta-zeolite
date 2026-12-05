#!/usr/bin/env python
"""DFT step 7: one VASP single point per structure of dft/06_collect_best_neb.py.

    python dft/07_submit_best_neb.py                    # submit new configs, report the rest
    python dft/07_submit_best_neb.py --resubmit-failed  # ... and submit the failed ones again

This is dft/03_submit_sp.py on another folder: it reads every config.extxyz under
runs/<MODEL>/<ROUND>/<FRAMEWORK>/DFT_neb_best/ and not under DFT_sp/. The code, the
VASP values, the SLURM values and the report are those of dft/03 (dft/dft_settings.py,
scripts/machine.py), so these single points compare with the training data.
"""

import importlib

import _common  # noqa: F401
import layout

submit_sp = importlib.import_module("03_submit_sp")     # a name that starts with a digit

if __name__ == "__main__":
    submit_sp.main(layout.DFT_NEB_BEST)
