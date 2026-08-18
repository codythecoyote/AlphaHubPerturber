"""Mobius inversion on the subset lattice: exact epistasis at every order.

    omega(T) = sum_{S subset of T} (-1)^(|T|-|S|) * y(S)

{y(S)} and {omega(T)} are the same information in two coordinate systems
(this is the Walsh-Hadamard / zeta-Mobius pair) and the transform is invertible.
Because the lattice is complete, these coefficients are exact -- there is no
model fitting and no estimation error.

    omega({})        wild type
    omega({i})       marginal effect of element i (negative == knockout lowers output)
    omega({i,j})     pairwise epistasis
        < 0  super-additive loss = redundancy / buffering  -> Flexible signature
        > 0  sub-additive = masking / hierarchy            -> Scaffold signature
        ~ 0  independent
    omega(T), |T|>=3 genuine higher-order interaction

y must use one consistent scale. This pilot compares both log and linear
expression nulls and keeps contact on AlphaGenome's native scale.
"""
from itertools import combinations

import numpy as np


def _index(ids):
    return {e: i for i, e in enumerate(ids)}


def pack(y_dict, ids):
    """{frozenset: y} -> array of length 2^N indexed by bitmask."""
    idx, n = _index(ids), len(ids)
    arr = np.full(1 << n, np.nan)
    for S, y in y_dict.items():
        m = 0
        for e in S:
            m |= 1 << idx[e]
        arr[m] = y
    if np.isnan(arr).any():
        raise ValueError("Incomplete lattice: Mobius needs all 2^N subsets.")
    return arr


def mobius(arr):
    """Fast Mobius transform, O(2^N * N)."""
    n = int(round(np.log2(len(arr))))
    w = arr.copy()
    for i in range(n):
        bit = 1 << i
        for m in range(len(w)):
            if m & bit:
                w[m] -= w[m ^ bit]
    return w


def inverse_mobius(w):
    """omega -> y. Used as a self-check."""
    n = int(round(np.log2(len(w))))
    a = w.copy()
    for i in range(n):
        bit = 1 << i
        for m in range(len(a)):
            if m & bit:
                a[m] += a[m ^ bit]
    return a


def decompose(y_dict, ids):
    """Full decomposition -> {frozenset(T): omega(T)}."""
    arr = pack(y_dict, ids)
    w = mobius(arr)
    assert np.allclose(inverse_mobius(w), arr, atol=1e-8), "Mobius self-check failed"

    rev = {i: e for e, i in _index(ids).items()}
    return {frozenset(rev[i] for i in range(len(ids)) if m & (1 << i)): float(w[m])
            for m in range(len(w))}


# --------------------------- DISCRIMINATION CRITERIA ---------------------------

def robustness_profile(y_dict, ids):
    """THE MAIN FIGURE. For each k = |S|, the distribution of y over all subsets
    of that size.

    The key insight for this project: what separates the two models is the
    VARIANCE, not the mean. Both models can give the same average single-knockout
    effect. Under Universal Scaffold those single effects are wildly heterogeneous
    (one huge, the rest ~zero); under Flexible Assembly they are uniform.

        k=1 spread large, with outliers -> Universal Scaffold
        k=1 spread small, mean declines gently -> Flexible Assembly

    Returns {k: array of y}.
    """
    return {k: np.array([y for S, y in y_dict.items() if len(S) == k])
            for k in range(len(ids) + 1)}


def keystone_score(omega, ids):
    """max_i |omega({i})| / sum_i |omega({i})|

    -> 1    one element dominates      -> Universal Scaffold
    -> 1/N  effects spread evenly      -> Flexible Assembly
    """
    s = np.array([abs(omega[frozenset([e])]) for e in ids])
    return float(s.max() / s.sum()) if s.sum() > 0 else np.nan


def epistasis_spectrum(omega, ids):
    """Fraction of interaction energy sum(omega^2) carried by each order k.

    Energy concentrated at k=1 -> additive, no synergy at all.
    Energy at k>=2            -> real synergy, and you can read off its order.
    This is the direct quantitative answer to "how is the synergy achieved".

    Returns array of length N+1; index 0 is unused.
    """
    e = np.zeros(len(ids) + 1)
    for T, w in omega.items():
        if T:
            e[len(T)] += w ** 2
    tot = e[1:].sum()
    return e / tot if tot > 0 else e


def pairwise_table(omega, ids, noise_floor=0.0):
    """Pairwise coefficients with their biological reading, strongest first.

    noise_floor should be the shuffle-to-shuffle sd from measure(). Anything
    smaller is called independent. Without this, floating-point residue of order
    1e-16 gets a confident sign and reads as a real interaction.
    """
    tol = 1e-9 if not np.isfinite(noise_floor) else max(noise_floor, 1e-9)
    rows = []
    for i, j in combinations(ids, 2):
        w = omega[frozenset([i, j])]
        if w < -tol:
            call = "buffering (super-additive loss) -> Flexible signature"
        elif w > tol:
            call = "masking (sub-additive) -> Scaffold signature"
        else:
            call = "independent (|omega| below noise floor)"
        rows.append({"a": i, "b": j, "omega": w, "call": call})
    return sorted(rows, key=lambda r: -abs(r["omega"]))
