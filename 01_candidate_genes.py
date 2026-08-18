#!/usr/bin/env python
"""
Step 1: Find every gene that a hub could plausibly be regulating.

THE PROBLEM THIS STEP SETS UP
  A hub is a set of bins. Some of those bins contain a promoter, some are pure
  enhancers -- but the exported hub annotations do not tell us which is which, and the
  bins are roughly 5-62 kb, so a promoter-containing bin can hold several TSSs. We do
  not yet know which gene the hub is actually acting on.

  This script does NOT answer that. It only enumerates the candidates and the
  bins they sit in. 02_assign_target.py picks the winner using the model.

WHAT COUNTS AS A CANDIDATE
  Any gene whose TSS falls inside any hub bin. Note "any bin", not "the promoter
  bin": we do not presuppose which bin is the anchor. A bin containing a TSS is
  an anchor candidate; the rest are enhancer candidates. Bins can contain more
  than one TSS, and a hub can have more than one anchor candidate -- both are
  handled downstream.

USAGE
  python 01_candidate_genes.py --config config.yaml --chid chr1_5

OUTPUT
  results/<chid>/candidates.tsv   one row per candidate gene
"""
import argparse
import csv
import gzip
import os
import re
from collections import defaultdict

import yaml

from hubio import read_bins, hub_span


CANDIDATE_FIELDS = [
    "chid", "bin_name", "bin_start", "bin_end", "gene_id", "gene_name",
    "gene_type", "chrom", "gene_start", "gene_end", "strand", "tss",
]


def parse_gtf(path, biotypes):
    """Minimal GENCODE reader -> list of gene dicts with TSS.

    Only 'gene' feature lines are read, so this stays fast on a full GENCODE GTF.
    Coordinates are converted to 0-based half-open to match everything else.
    """
    attr = lambda s, k: (re.search(rf'{k} "([^"]+)"', s) or [None, None])[1]
    opener = gzip.open if path.endswith(".gz") else open
    genes = []
    with opener(path, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9 or f[2] != "gene":
                continue
            bt = attr(f[8], "gene_type")
            if biotypes and bt not in biotypes:
                continue
            start, end, strand = int(f[3]) - 1, int(f[4]), f[6]
            genes.append({
                "gene_id": attr(f[8], "gene_id"),
                "gene_name": attr(f[8], "gene_name"),
                "gene_type": bt,
                "chrom": f[0],
                "start": start,
                "end": end,
                "strand": strand,
                "tss": start if strand == "+" else end - 1,
            })
    return genes


def genes_by_chromosome(genes):
    """Index genes once so only the selected hub's chromosome is searched."""
    out = defaultdict(list)
    for gene in genes:
        out[gene["chrom"]].append(gene)
    return out


def find_candidates(chid, bins, genes_by_chrom):
    """Return eligible GENCODE genes whose TSS lies in a hub member bin."""
    rows = []
    chrom_genes = genes_by_chrom.get(bins[0]["chrom"], [])
    for b in bins:
        for g in chrom_genes:
            if b["start"] <= g["tss"] < b["end"]:
                rows.append({
                    "chid": chid,
                    "bin_name": b["name"],
                    "bin_start": b["start"],
                    "bin_end": b["end"],
                    "gene_id": g["gene_id"],
                    "gene_name": g["gene_name"],
                    "gene_type": g["gene_type"],
                    "chrom": g["chrom"],
                    "gene_start": g["start"],
                    "gene_end": g["end"],
                    "strand": g["strand"],
                    "tss": g["tss"],
                })
    return rows


def write_candidates(out_root, chid, rows):
    """Write one stable candidate table, including a header when it is empty."""
    outdir = os.path.join(out_root, chid)
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "candidates.tsv")
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CANDIDATE_FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--chid", required=True,
                    help="one hub id from hubs_bins.tsv")
    args = ap.parse_args()

    with open(args.config) as handle:
        cfg = yaml.safe_load(handle)
    assert cfg["genome"]["assembly"] == "hg38", "coordinate assert: hg38 only"
    assert cfg["genome"]["coord_base"] == 0, "coordinate assert: 0-based half-open only"

    out_root = cfg["run"]["out_dir"]
    hubs = read_bins(os.path.join(out_root, "hubs_bins.tsv"))
    if args.chid not in hubs:
        raise SystemExit(f"{args.chid} not found in hubs_bins.tsv")

    print(f"[hub] reading candidates for {args.chid}")
    genes = parse_gtf(cfg["genome"]["gtf"], set(cfg["genome"]["biotypes"]))
    by_chrom = genes_by_chromosome(genes)
    print(f"[gtf] {len(genes)} genes of type {cfg['genome']['biotypes']}")

    chid = args.chid
    bins = hubs[chid]
    chrom = bins[0]["chrom"]
    lo, hi = hub_span(bins)
    rows = find_candidates(chid, bins, by_chrom)
    path = write_candidates(out_root, chid, rows)

    anchors = sorted({r["bin_name"] for r in rows})
    print(f"\n=== {chid} ===")
    print(f"  {chrom}:{lo}-{hi}  span={(hi-lo)/1000:.1f} kb  bins={len(bins)}")
    print(f"  candidate genes : {len(rows)}")
    print(f"  anchor-candidate bins (contain a TSS): {len(anchors)} -> {anchors}")
    print(f"  pure enhancer bins (no TSS)          : {len(bins) - len(anchors)}")
    for row in rows:
        print(f"    {row['bin_name']:>14}  {row['gene_name']:<18} "
              f"{row['gene_type']:<16} {row['strand']} TSS={row['tss']}")
    if len(anchors) > 1:
        print("  NOTE: more than one bin contains a TSS; target assignment "
              "will record a biological stop rather than force one anchor.")
    print(f"  -> {path}")

    print(f"\nNext: python 02_assign_target.py --config {args.config} --chid {chid}")


if __name__ == "__main__":
    main()
