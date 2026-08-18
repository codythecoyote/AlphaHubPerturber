"""Hub loading and perturbation-unit handling.

HOW WE DEFINE A PERTURBATION UNIT -- AND WHY NOT WITH ATAC PEAKS
----------------------------------------------------------------
Stored hub members span roughly 5-62 kb in the exported annotations. A bin is
not itself an enhancer; it is a block that can contain enhancers. We need
something much smaller to shuffle.

Three ways to get there, and why we use the third:

  ATAC peaks       200-500 bp. Still far too wide: a 500 bp peak holds maybe
                   three motifs and 470 bp of filler. Knock it out and you learn
                   "this peak matters", not "this TF matters" -- which is exactly
                   the question this project exists to answer. It also drags in an
                   external dataset we do not need.

  Uniform tiling   What CREME does. Tile boundaries are arbitrary, so a motif can
  (CREME-style)    straddle two tiles and show up in neither. Gets you from 5 kb to
                   ~1 kb, not to motif resolution.

  Model gradients  Base resolution, no external data. We have the local JAX
  (what we use)    weights, so one backward pass gives per-base attribution.
                   API users cannot do this; we can.

So units are discovered in two steps (03_screen_tiles.py, 04_refine_units.py):
the tile screen finds the kb-scale chunks that matter at all, then attribution
inside those chunks resolves the actual functional bases.

  ATTRIBUTION PROPOSES, PERTURBATION DISPOSES.
  Gradients measure local sensitivity at the wild-type point; a shuffle is a large
  discrete perturbation. In a non-linear model the two can disagree -- that is the
  whole reason the CREME paper does perturbation rather than attribution. So every
  attribution-derived candidate is confirmed with a real shuffle before use. Only
  confirmed units enter the analysis.

ATAC is now optional, and only as an independent cross-check: model-derived units
landing mostly in open chromatin is evidence the method works. It is not an input.
"""
import csv
import json
from collections import defaultdict


def read_bins(path):
    """Read hubs_bins.tsv -> {chid: [bin dicts]}, each bin sorted by start."""
    hubs = defaultdict(list)
    with open(path) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            hubs[r["chid"]].append({
                "name": r["name"],
                "chrom": r["chrom"],
                "start": int(r["start"]),
                "end": int(r["end"]),
            })
    for chid in hubs:
        hubs[chid].sort(key=lambda b: b["start"])
    return dict(hubs)


def read_bed(path):
    """Minimal BED reader -> {chrom: [(start, end), ...]}. Optional cross-check only."""
    peaks = defaultdict(list)
    if not path:
        return {}
    with open(path) as fh:
        for line in fh:
            if line.startswith(("#", "track", "browser")):
                continue
            f = line.split()
            if len(f) >= 3:
                peaks[f[0]].append((int(f[1]), int(f[2])))
    for c in peaks:
        peaks[c].sort()
    return dict(peaks)


def overlaps(peaks, chrom, start, end):
    return any(pe > start and ps < end for ps, pe in peaks.get(chrom, []))


def tile_bin(b, tile_size):
    """Split one bin into tiles. The last tile absorbs the remainder rather than
    being left as a runt, so no sequence is skipped."""
    tiles = []
    n = max(1, (b["end"] - b["start"]) // tile_size)
    for i in range(n):
        s = b["start"] + i * tile_size
        e = b["end"] if i == n - 1 else s + tile_size
        tiles.append({"tile_id": f"{b['name']}:t{i}", "bin_name": b["name"],
                      "chrom": b["chrom"], "start": s, "end": e})
    return tiles


def block_units(bins):
    """Whole-bin units. Deliberately crude -- see 02_assign_target.py for the one
    place where crude is the right tool."""
    return {b["name"]: {"chrom": b["chrom"], "regions": [(b["start"], b["end"])],
                        "bp": b["end"] - b["start"], "provenance": "block"}
            for b in bins}


def merge_regions(regions, gap=0):
    """Merge overlapping or near-touching intervals."""
    if not regions:
        return []
    out = [list(r) for r in sorted(regions)[:1]]
    for s, e in sorted(regions)[1:]:
        if s - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [tuple(r) for r in out]


def write_units(path, units):
    json.dump({k: {**v, "regions": [list(r) for r in v["regions"]]}
               for k, v in units.items()}, open(path, "w"), indent=2)


def read_units(path):
    d = json.load(open(path))
    return {k: {**v, "regions": [tuple(r) for r in v["regions"]]} for k, v in d.items()}


def hub_span(bins):
    return min(b["start"] for b in bins), max(b["end"] for b in bins)
