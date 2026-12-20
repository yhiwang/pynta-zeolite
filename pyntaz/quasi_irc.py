"""Step 12 of the workflow: quasi-IRC of one TS. The TS is pushed along its
first vibration mode to both sides, and each side is relaxed to a minimum.
The two minima tell which states the TS joins.

    push        one pushed structure: the TS moved along the mode to the
                "forward" side (toward the final state) or the "reverse" side
    relax       BFGS on a pushed structure with every atom fixed except the
                ``free`` ones
    end_state   "initial", "final" or "other": the bond check of a relaxed
                end against the reacting bonds
    verdict     one word for the TS from its two ends: "connected",
                "same_side", "other_state" or "not_converged"

This is not an IRC: the relax does not follow the steepest-descent path, it
only finds the minimum each side falls into. When the TS is not a saddle
point of the calculator (a MACE TS relaxed with DFT), both sides can fall
into the same minimum; the verdict "same_side" tells that.

Only ASE and numpy are needed. Nothing here reads or writes run directories
except the optimizer log / trajectory the caller points to.
"""

import numpy as np
from ase.constraints import FixAtoms

from pyntaz.harmonic_relax import endpoint_check
from pyntaz.ts_sella import bond_stretches

PUSH = 0.2              # A, how far the atom that moves most is pushed
FMAX = 0.05             # eV/A
MAX_STEPS = 300
CUTOFF = 1.25           # bonded if r < (r_i + r_j) x this, r = ASE covalent radius
SIDES = ("forward", "reverse")
STATE_BONDS = {"initial": ("break",), "final": ("form",)}   # the bonds a state has


def toward_final(atoms, mode, bonds):
    """How much ``mode`` (natoms x 3, any scale) moves the reacting bonds
    toward the final state: the stretch of every breaking bond minus the
    stretch of every forming bond (:func:`pyntaz.ts_sella.bond_stretches`,
    mode of unit length). Positive: along +mode the breaking bonds get longer
    and the forming bonds shorter. ``bonds`` are (i, j, change)."""
    stretches = bond_stretches(atoms, mode, bonds)
    return float(sum(s if change == "break" else -s
                     for (_, _, change), s in zip(bonds, stretches)))


def push(atoms, mode, bonds, side, size=PUSH):
    """Positions of ``atoms`` pushed along ``mode`` to one ``side``:

        "forward"   toward the final state, the direction of the mode with a
                    positive :func:`toward_final` (+mode when it is zero)
        "reverse"   the other direction

    ``mode`` is natoms x 3 at any scale, zero on the atoms that do not
    vibrate. It is scaled so that the atom that moves most moves ``size``
    (A); every other atom moves less, in proportion.

    Returns (positions, sign, score): ``sign`` is +1 or -1, the factor on the
    mode as given, and ``score`` is toward_final of the mode as given.
    """
    if side not in SIDES:
        raise ValueError("side must be one of %s, not %r" % (", ".join(SIDES), side))
    mode = np.asarray(mode, dtype=float)
    largest = float(np.linalg.norm(mode, axis=1).max())
    if largest == 0:
        raise ValueError("the mode is zero on every atom")
    score = toward_final(atoms, mode, bonds)
    sign = 1.0 if score >= 0 else -1.0
    if side == "reverse":
        sign = -sign
    return atoms.get_positions() + sign * size * mode / largest, sign, score


def relax(atoms, calc, free, fmax=FMAX, max_steps=MAX_STEPS, logfile=None,
          trajectory=None, observer=None):
    """BFGS on ``atoms`` in place, only ``free`` atoms moving.

    ``observer(atoms, n_steps)`` is called after every step, and once before
    the first one.

    Returns a dict: ``converged`` (largest force on a free atom below
    ``fmax``, checked here rather than taken from the optimizer), ``fmax``,
    ``n_steps`` and ``energy``. ``atoms`` keeps ``calc`` and the FixAtoms
    constraint.
    """
    from ase.optimize import BFGS

    atoms.pbc = True
    free = set(free)
    atoms.set_constraint(FixAtoms(indices=[a for a in range(len(atoms)) if a not in free]))
    atoms.calc = calc
    with BFGS(atoms, logfile=logfile, trajectory=trajectory) as optimizer:
        if observer is not None:
            optimizer.attach(lambda: observer(atoms, optimizer.nsteps))
        optimizer.run(fmax=fmax, steps=max_steps)
        n_steps = optimizer.nsteps
    largest = float(np.linalg.norm(atoms.get_forces(), axis=1).max())  # fixed atoms read 0
    return {"converged": largest < fmax, "fmax": largest, "n_steps": n_steps,
            "energy": float(atoms.get_potential_energy())}


def end_state(ts, end, bonds, n_framework, sites=(), cutoff=CUTOFF):
    """Which state the relaxed ``end`` is, by the bond check of step 3
    (:func:`pyntaz.harmonic_relax.endpoint_check`) with the TS ``ts`` as the
    structure to compare with:

        "initial"   every breaking bond is bonded, no forming bond is, and no
                    other bond of the adsorbate is different from the TS
        "final"     every forming bond is bonded, no breaking bond is, and no
                    other bond is different from the TS
        "other"     anything else

    ``bonds`` are the reacting bonds (i, j, change) and ``sites`` the seated
    oxygens. Returns (state, report, other): ``report`` is [(i, j, change,
    length, bonded)] for the reacting bonds, ``other`` is [(i, j, "formed" or
    "broken")] for the bonds that are not reacting bonds and are different
    from the TS.
    """
    state = "other"
    for name, bonded_changes in STATE_BONDS.items():
        report, other, check = endpoint_check(ts, end, bonds, n_framework, bonded_changes,
                                              sites=sites, cutoff=cutoff)
        if check == "ok":
            state = name
    return state, [entry[:5] for entry in report], other


def verdict(forward, reverse):
    """One word for a TS from its two ends. Each end is a dict with
    ``converged`` and ``state`` (:func:`end_state`).

        not_converged   a relax stopped before the force criterion
        connected       one end is the initial state, the other the final state
        other_state     an end is neither the initial nor the final state
        same_side       the two ends are the same state
    """
    if not (forward["converged"] and reverse["converged"]):
        return "not_converged"
    states = {forward["state"], reverse["state"]}
    if states == {"initial", "final"}:
        return "connected"
    if "other" in states:
        return "other_state"
    return "same_side"
