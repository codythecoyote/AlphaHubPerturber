"""Knockout construction and replicated measurement."""
from dataclasses import replace

import numpy as np
import zlib

from dinuc import shuffle_regions


def knockout(win, units, subset, rng):
    """Shuffle every region of every unit in `subset`. Returns a new sequence.

    win    : Window
    units  : {unit_name: {"chrom", "regions": [(start, end), ...]}}  genomic coords
    subset : iterable of unit names to knock out
    """
    regions = []
    for name in sorted(subset):
        regions.extend(win.to_local_many(units[name]["regions"]))
    return shuffle_regions(win.seq, regions, rng)


def _seed_for(seed, subset, rep):
    tag = "|".join(sorted(subset)) or "WT"
    # Python's hash() changes between processes. CRC32 keeps shuffles reproducible.
    return [int(seed), zlib.crc32(tag.encode("utf-8")), int(rep)]


def measure_replicates(win, units, subset, score_fn, n_shuffle, seed=0):
    """Return every replicate score for one knockout subset."""
    subset = frozenset(subset)
    if not subset:
        return [float(score_fn(win.seq))]

    vals = []
    for rep in range(n_shuffle):
        rng = np.random.default_rng(_seed_for(seed, subset, rep))
        vals.append(float(score_fn(knockout(win, units, subset, rng))))
    return vals


def measure_added(win, background_units, background_subset, focal_units,
                  focal_subset, score_fn, n_shuffle, seed=0):
    """Measure a focal knockout on identical sensitized backgrounds."""
    background_subset = frozenset(background_subset)
    focal_subset = frozenset(focal_subset)
    background_values, combined_values = [], []

    for rep in range(n_shuffle):
        if background_subset:
            background_seed = [f"background:{name}" for name in background_subset]
            background_rng = np.random.default_rng(
                _seed_for(seed, background_seed, rep)
            )
            background_seq = knockout(
                win, background_units, background_subset, background_rng
            )
        else:
            background_seq = win.seq

        focal_seed = [f"focal:{name}" for name in focal_subset]
        focal_rng = np.random.default_rng(_seed_for(seed, focal_seed, rep))
        combined_seq = knockout(
            replace(win, seq=background_seq), focal_units, focal_subset, focal_rng
        )
        background_values.append(float(score_fn(background_seq)))
        combined_values.append(float(score_fn(combined_seq)))

    background_values = np.asarray(background_values)
    combined_values = np.asarray(combined_values)
    return (
        float(background_values.mean()),
        float(combined_values.mean()),
        float(np.std(combined_values - background_values)),
    )


def measure(win, units, subset, score_fn, n_shuffle, seed=0):
    """Score one knockout, averaged over n_shuffle independent shuffles.

    Returns (mean, sd).

    WHY REPLICATE
      A single shuffle can accidentally create a new motif, or accidentally
      preserve one. That is noise, not signal. The sd across shuffles is the
      noise floor for this perturbation:

          any effect smaller than the shuffle-to-shuffle sd must not be interpreted.

      The wild type needs no replication -- it is deterministic.
    """
    vals = measure_replicates(win, units, subset, score_fn, n_shuffle, seed)
    return float(np.mean(vals)), float(np.std(vals))
