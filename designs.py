"""Experimental designs: exhaustive enumeration, truncation, greedy search.

WHICH DESIGN WHEN
  Level A (hub bins, N <= 12)   -> exhaustive. With local weights 2^N is cheap,
                                   and Mobius inversion on a complete lattice
                                   returns EXACT interaction coefficients at
                                   every order, not estimates.
  Level B (TF footprints, N~40+) -> exhaustive is impossible; truncate + greedy.
"""
import random
from itertools import combinations

import numpy as np

MAX_EXHAUSTIVE = 12


def exhaustive(ids):
    """Every subset. N=6 -> 64, N=11 -> 2048, N=12 -> 4096."""
    n = len(ids)
    if n > MAX_EXHAUSTIVE:
        raise ValueError(
            f"N={n}: exhaustive doubles with every element and stops paying off "
            f"past {MAX_EXHAUSTIVE}. Use truncated_lattice() + greedy instead."
        )
    return [frozenset(c) for k in range(n + 1) for c in combinations(ids, k)]


def truncated_lattice(ids, max_order=3, n_holdout=200, seed=0):
    """All subsets up to `max_order`, plus a random sample of higher-order ones.

    The holdout subsets are the point: predict them from the low-order Mobius
    coefficients and compare to the measured value. Large deviation means the
    truncation is discarding real signal and max_order must go up.
    """
    rng = random.Random(seed)
    out = [frozenset(c) for k in range(min(max_order, len(ids)) + 1)
           for c in combinations(ids, k)]
    seen = set(out)
    hi = list(range(max_order + 1, len(ids) + 1))

    holdout = []
    while hi and len(holdout) < n_holdout:
        k = rng.choice(hi)
        s = frozenset(rng.sample(list(ids), k))
        if s not in seen:
            seen.add(s)
            holdout.append(s)
    return out, holdout


def greedy_collapse(ids, eval_fn):
    """Forward greedy: repeatedly remove whatever costs the most output.

    eval_fn(frozenset_of_knocked_out) -> y  (log scale)
    Returns [(removed_set, y), ...] from wild type to fully collapsed.

    Greedy gives ONE trajectory. If you have the exhaustive lattice, read the
    landscape from that instead -- this is for Level B, where you cannot.
    """
    removed, remaining = [], list(ids)
    traj = [(frozenset(), eval_fn(frozenset()))]
    while remaining:
        nxt = min(remaining, key=lambda e: eval_fn(frozenset(removed + [e])))
        removed.append(nxt)
        remaining.remove(nxt)
        traj.append((frozenset(removed), eval_fn(frozenset(removed))))
    return traj


def greedy_sufficiency(ids, eval_fn):
    """Reverse greedy: start from everything shuffled except the promoter, then
    add elements back one at a time, always taking the biggest gain.

    NOTE eval_fn here receives the set that is KEPT, not the set knocked out.

    Read-out:
      small minimal sufficient set -> a few cores carry the hub -> Universal Scaffold
      no small sufficient set      -> distributed              -> Flexible Assembly
    """
    kept, remaining = [], list(ids)
    traj = [(frozenset(), eval_fn(frozenset()))]
    while remaining:
        nxt = max(remaining, key=lambda e: eval_fn(frozenset(kept + [e])))
        kept.append(nxt)
        remaining.remove(nxt)
        traj.append((frozenset(kept), eval_fn(frozenset(kept))))
    return traj


def minimal_sufficient_set(traj, wt_y, frac=0.9):
    """Smallest kept-set in a greedy_sufficiency trajectory that recovers `frac`
    of wild-type output. Inputs are log2, so `frac` becomes an additive offset."""
    for kept, y in traj:
        if y >= wt_y + np.log2(frac):
            return kept
    return None
