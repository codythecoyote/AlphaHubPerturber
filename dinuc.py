"""Dinucleotide-preserving shuffle (Altschul-Erikson Euler-path algorithm).

WHY PRESERVE DINUCLEOTIDES
   GC and CpG content are strong features for the model. If you replace an
   element with uniform random sequence, the measured effect is a mixture of
   "the motifs are gone" and "the base composition changed". Preserving the
   dinucleotide frequencies removes the second confounder, so the effect you
   measure is attributable to the loss of sequence grammar.
"""
import numpy as np

ALPHABET = "ACGT"


def dinuc_shuffle(seq: str, rng: np.random.Generator) -> str:
    """Shuffle `seq` while preserving its dinucleotide frequencies.

    Non-ACGT characters (N etc.) are left in place and excluded from the shuffle.
    """
    seq = seq.upper()
    ok = np.array([c in ALPHABET for c in seq])
    if ok.sum() < 3:
        return seq

    idx = np.flatnonzero(ok)
    shuffled = _euler_shuffle("".join(seq[i] for i in idx), rng)

    out = list(seq)
    for i, c in zip(idx, shuffled):
        out[i] = c
    return "".join(out)


def _euler_shuffle(s: str, rng: np.random.Generator) -> str:
    n = len(s)
    if n < 3:
        return s

    # Edge list: edges[a] = every base that follows an `a` in the sequence.
    edges = {c: [] for c in ALPHABET}
    for a, b in zip(s[:-1], s[1:]):
        edges[a].append(b)
    last = s[-1]

    # Randomise the out-edges, but only accept an ordering whose last-edge graph
    # forms a tree rooted at `last`. That condition is what guarantees the walk
    # traverses every edge (i.e. that an Eulerian path exists).
    for _ in range(100):
        cand = {c: list(v) for c, v in edges.items()}
        for c in cand:
            rng.shuffle(cand[c])
        if _connected_to_last(cand, last):
            break
    else:
        return s  # pathological input; leave unshuffled rather than corrupt it

    pos = {c: 0 for c in ALPHABET}
    out, cur = [s[0]], s[0]
    for _ in range(n - 1):
        nxt = cand[cur][pos[cur]]
        pos[cur] += 1
        out.append(nxt)
        cur = nxt
    return "".join(out)


def _connected_to_last(cand, last):
    """Check that following each node's final out-edge always reaches `last`."""
    parent = {c: v[-1] for c, v in cand.items() if v and c != last}
    for c in parent:
        seen, cur = set(), c
        while cur != last:
            if cur in seen or cur not in parent:
                return False
            seen.add(cur)
            cur = parent[cur]
    return True


def shuffle_regions(seq: str, regions, rng: np.random.Generator) -> str:
    """Replace each (start, end) of `seq` with a dinucleotide shuffle of itself.

    IN-PLACE REPLACEMENT, NOT DELETION. The model input length is fixed, so
    deleting an element would shift every downstream coordinate and scramble the
    spatial relationships across the whole locus -- the contact map readout would
    become meaningless. Replacement keeps every other element exactly where it is.
    """
    out = list(seq)
    for start, end in regions:
        out[start:end] = list(dinuc_shuffle(seq[start:end], rng))
    return "".join(out)
