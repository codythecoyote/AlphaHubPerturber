#!/usr/bin/env python
"""
Step 3: Tile screen -- find which kb-scale chunks of each bin do anything at all.

WHY THIS STEP EXISTS
  An observed hub bin is roughly 5-62 kb. Most of it is inert. Before attribution we
  cheaply ask, tile by tile: does shuffling this 1 kb change the target gene?

  This is CREME's necessity test, and it is the right tool here -- but it is a
  SCREEN, not the final answer. Tile boundaries are arbitrary and a motif can
  straddle two tiles. 04_refine_units.py does the real work at base resolution
  inside whatever survives here.

=============================================================================
WHY THERE ARE TWO SCREENS AND NOT ONE -- READ THIS, IT IS THE WHOLE PROJECT
=============================================================================
  A redundant enhancer has a near-zero marginal effect BY DEFINITION. That is what
  buffering means: knock it out alone and its partners cover for it, so nothing
  happens. So a plain single-knockout screen is exactly the wrong instrument for
  finding redundant elements.

  If we screened singles and dropped whatever failed, we would systematically
  delete precisely the elements that constitute Flexible Assembly. Stage A would
  then find only the one keystone that survived the screen and report "Universal
  Scaffold" -- BY CONSTRUCTION. The screen would be quietly rigging the verdict it
  is supposed to inform.

  So every tile is screened twice:

    NAIVE       shuffle the tile in the wild-type background.
                Finds elements that matter on their own. Blind to redundancy.

    SENSITISED  shuffle the tile in a background where every OTHER enhancer bin is
                already knocked out, so nothing is left to buffer it.
                Finds elements whose contribution is real but normally masked.

  A tile is active if EITHER screen sees it. This is the classic sensitised-
  background trick from genetics. Paired background scoring can require three
  predictions per tile and replicate; progress output makes that cost explicit.

  A tile that is flat in the naive screen but strong in the sensitised screen is
  not noise. It is a buffered element, and it is the single most interesting
  category this project can find.

  The target-TSS tile is the one exception: as a positive control for the normal
  RNA readout, it must reduce expression in the NAIVE background by more than the
  shared screen threshold and its own shuffle SD. A sensitised-only TSS tile is
  recorded, but it does not permit refinement.

  Refinement also requires active tiles in at least two enhancer bins. With fewer,
  step 04 cannot possibly confirm enough bins for a combinatorial analysis.
=============================================================================

WHY NOT JUST USE ATAC PEAKS
  A 500 bp ATAC peak contains maybe three motifs and 470 bp of filler, so knocking
  one out tells you "this peak matters", not "this TF matters". It also assumes
  open chromatin is where the model looks, which is the thing we would rather test
  than assume. The tile screen makes no such assumption and needs no external data.

COST
  Up to three evaluations per tile and replicate: naive, sensitised baseline,
  and sensitised focal knockout. Progress output reports elapsed time and ETA.

USAGE
  python 03_screen_tiles.py --config config.yaml --chid chr1_5
  python 03_screen_tiles.py --config config.yaml --chid chr1_5 --tile_size 500

OUTPUT
  results/<chid>/tiles.tsv        every tile with its effect
  results/<chid>/active_tiles.json  the survivors, grouped by bin
  results/<chid>/tile_screen.json   combined TSS and active-enhancer-bin gates
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import yaml

from hubio import read_bins, read_bed, tile_bin, overlaps, block_units
from model import AlphaGenomeScorer, fetch_window
from perturb import measure, measure_added


def find_tss_tile(rows, anchor_bin, target_tss):
    """Return the one anchor tile containing the target TSS."""
    matches = [row for row in rows
               if row["bin_name"] == anchor_bin
               and row["start"] <= target_tss < row["end"]]
    if len(matches) != 1:
        raise RuntimeError(f"expected one tile containing target TSS {target_tss}, "
                           f"found {len(matches)}")
    return matches[0]


def tss_control_call(tile, screen_threshold):
    """Require a naive TSS-tile drop above global and tile-specific noise."""
    threshold = max(float(screen_threshold), float(tile["sd_naive"]))
    passed = float(tile["delta_naive"]) < -threshold
    if passed:
        status = "passed_naive"
    elif tile["hit_naive"]:
        status = "naive_below_tile_noise"
    elif tile["hit_sens"]:
        status = "sensitized_only"
    else:
        status = "failed"
    return passed, status, threshold


def stage_gate(tss_pass, tss_status, n_active_enhancer_bins, required_bins):
    """Combine the promoter control with refinement's necessary bin count."""
    reasons = []
    if not tss_pass:
        reasons.append(f"tss_control:{tss_status}")
    if n_active_enhancer_bins < required_bins:
        reasons.append("insufficient_active_enhancer_bins")
    return not reasons, reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--chid", required=True)
    ap.add_argument("--tile_size", type=int, default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    tile_size = args.tile_size or cfg["units"]["tile_size"]
    outdir = os.path.join(cfg["run"]["out_dir"], args.chid)
    tgt = json.load(open(os.path.join(outdir, "target.json")))
    if tgt.get("chid") != args.chid or not tgt.get("pilot_eligible", False):
        raise SystemExit(f"{args.chid} failed target-assignment gates; stop this hub.")

    bins = read_bins(os.path.join(cfg["run"]["out_dir"], "hubs_bins.tsv"))[args.chid]
    win = fetch_window(cfg["genome"]["fasta"], tgt["window"]["chrom"],
                       tgt["target"]["tss"], cfg["model"]["seq_len"])
    # RNA tracks are stranded, so keep the selected gene's strand throughout.
    gene = {"start": tgt["target"]["gene_start"],
            "end": tgt["target"]["gene_end"],
            "strand": tgt["target"]["strand"]}

    scorer = AlphaGenomeScorer(cfg)
    score_fn = lambda s: scorer.score_expr(s, win, gene)

    # Screen every bin, anchor included: the target-TSS tile is the required
    # positive control on the normal RNA readout.
    tiles = [t for b in bins for t in tile_bin(b, tile_size)]
    n_shuffle = cfg["units"]["n_shuffle_screen"]
    blocks = block_units(bins)
    print(f"[plan] {len(tiles)} tiles x (naive + paired sensitised) x "
          f"{n_shuffle} shuffles = up to ~{3*len(tiles)*n_shuffle} forward passes",
          file=sys.stderr)

    wt = score_fn(win.seq)
    enh_bins = [b["name"] for b in bins if b["name"] != tgt["anchor_bin"]]

    rows = []
    started = time.monotonic()
    for i, t in enumerate(tiles, 1):
        tu = {t["tile_id"]: {"chrom": t["chrom"], "regions": [(t["start"], t["end"])]}}

        # NAIVE: tile alone, wild-type background.
        naive, sd_n = measure(win, tu, [t["tile_id"]], score_fn, n_shuffle,
                              cfg["run"]["seed"])

        # SENSITISED: tile on top of every other enhancer bin already gone.
        others = [n for n in enh_bins if n != t["bin_name"]]
        y_bg, y_sens, sd_s = measure_added(
            win, blocks, others, tu, [t["tile_id"]], score_fn,
            n_shuffle, cfg["run"]["seed"]
        )

        rows.append({**t, "wt": wt, "ko_naive": naive, "delta_naive": naive - wt,
                     "sd_naive": sd_n, "bg": y_bg, "ko_sens": y_sens,
                     "delta_sens": y_sens - y_bg, "sd_sens": sd_s})
        if i % 25 == 0 or i == len(tiles):
            elapsed = time.monotonic() - started
            eta = elapsed * (len(tiles) - i) / i
            print(f"  [{i}/{len(tiles)}] elapsed={elapsed/60:.1f}m "
                  f"eta={eta/60:.1f}m", file=sys.stderr)

    sds = [r[k] for r in rows for k in ("sd_naive", "sd_sens") if r[k] > 0]
    noise = float(np.median(sds)) if sds else 0.0
    thresh = max(noise * cfg["units"]["screen_sd_mult"], cfg["units"]["screen_min_delta"])

    # Active if EITHER screen sees it. Tiles that raise expression are real
    # (silencers) but a separate question -- recorded, not carried forward.
    for r in rows:
        r["hit_naive"] = bool(r["delta_naive"] < -thresh)
        r["hit_sens"] = bool(r["delta_sens"] < -thresh)
        r["active"] = bool(r["hit_naive"] or r["hit_sens"])
        r["buffered"] = bool(r["hit_sens"] and not r["hit_naive"])
        r["silencer"] = bool(r["delta_naive"] > thresh)

    # The target promoter is the screen's required positive control.
    target_tss = int(tgt["target"]["tss"])
    tss_tile = find_tss_tile(rows, tgt["anchor_bin"], target_tss)
    tss_pass, tss_status, tss_threshold = tss_control_call(tss_tile, thresh)
    for r in rows:
        r["is_target_tss_tile"] = (r is tss_tile)

    with open(os.path.join(outdir, "tiles.tsv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    active = {}
    for r in rows:
        if r["active"]:
            active.setdefault(r["bin_name"], []).append([r["start"], r["end"]])
    json.dump(active, open(os.path.join(outdir, "active_tiles.json"), "w"), indent=2)

    required_enhancer_bins = int(cfg["pilot"]["min_confirmed_enhancer_bins"])
    active_enhancer_bins = sorted(
        name for name in tgt["enhancer_bins"] if active.get(name))
    enhancer_bin_pass = len(active_enhancer_bins) >= required_enhancer_bins
    stage_pass, blocking_reasons = stage_gate(
        tss_pass, tss_status, len(active_enhancer_bins), required_enhancer_bins)

    screen_summary = {
        "chid": args.chid,
        "target_gene_id": tgt["target"]["gene_id"],
        "target_tss": target_tss,
        "stage_status": "ready_for_refinement" if stage_pass else "blocked",
        "stage_passed": stage_pass,
        "blocking_failure_reasons": blocking_reasons,
        "tile_size": tile_size,
        "threshold": thresh,
        "target_tss_tile": tss_tile["tile_id"],
        "target_tss_tile_start": tss_tile["start"],
        "target_tss_tile_end": tss_tile["end"],
        "target_tss_tile_active": bool(tss_tile["active"]),
        "delta_naive": tss_tile["delta_naive"],
        "sd_naive": tss_tile["sd_naive"],
        "delta_sensitized": tss_tile["delta_sens"],
        "sd_sensitized": tss_tile["sd_sens"],
        "tss_control_threshold": tss_threshold,
        "tss_control_status": tss_status,
        "tss_control_passed": bool(tss_pass),
        "active_enhancer_bins": active_enhancer_bins,
        "n_active_enhancer_bins": len(active_enhancer_bins),
        "required_active_enhancer_bins": required_enhancer_bins,
        "enhancer_bin_gate_passed": enhancer_bin_pass,
    }
    with open(os.path.join(outdir, "tile_screen.json"), "w") as fh:
        json.dump(screen_summary, fh, indent=2)

    # Optional cross-check: ATAC is NOT an input to this pipeline. If it happens to
    # be configured, report how often the model's answer lands in open chromatin.
    # Good agreement is independent evidence the screen works; it is not required.
    atac = read_bed(cfg["genome"].get("atac_bed"))
    if atac:
        act = [r for r in rows if r["active"]]
        hit = sum(overlaps(atac, r["chrom"], r["start"], r["end"]) for r in act)
        bg = sum(overlaps(atac, r["chrom"], r["start"], r["end"]) for r in rows)
        print(f"\n[cross-check vs ATAC (not used as input)]")
        print(f"  active tiles overlapping a peak : {hit}/{len(act)}"
              f" ({100*hit/max(len(act),1):.0f}%)")
        print(f"  all tiles overlapping a peak    : {bg}/{len(rows)}"
              f" ({100*bg/len(rows):.0f}%)")
        print(f"  enrichment tells you whether the model agrees with open chromatin.")

    n_buf = sum(r["buffered"] for r in rows)
    print(f"\n=== Tile screen / {args.chid} -> {tgt['target']['gene_name']} ===")
    print(f"tile size        : {tile_size} bp")
    print(f"noise floor      : {noise:.3f} log2   threshold: {thresh:.3f}")
    print(f"active tiles     : {sum(r['active'] for r in rows)}/{len(rows)}")
    print(f"  naive screen   : {sum(r['hit_naive'] for r in rows)}")
    print(f"  sensitised     : {sum(r['hit_sens'] for r in rows)}")
    print(f"  BUFFERED       : {n_buf}  (flat alone, real once partners are gone)")
    print(f"silencer-like    : {sum(r['silencer'] for r in rows)} (recorded, not carried forward)")
    print(f"target TSS tile  : {tss_tile['tile_id']} "
          f"naive={tss_tile['delta_naive']:+.3f} "
          f"sens={tss_tile['delta_sens']:+.3f} "
          f"threshold={tss_threshold:.3f} "
          f"{'PASS' if tss_pass else 'FAIL'} ({tss_status})")
    print(f"active enhancer bins: {len(active_enhancer_bins)}/"
          f"{len(tgt['enhancer_bins'])} "
          f"({'PASS' if enhancer_bin_pass else 'FAIL'}; "
          f"require >={required_enhancer_bins})")
    if n_buf:
        print(f"\n  {n_buf} buffered tile(s). A single-knockout screen would have thrown")
        print("  these away and Stage A would have reported Scaffold by construction.")
    print("\nper bin:")
    for b in bins:
        act = [r for r in rows if r["bin_name"] == b["name"] and r["active"]]
        tot = [r for r in rows if r["bin_name"] == b["name"]]
        kb = sum(r["end"] - r["start"] for r in act) / 1000
        tag = " (anchor)" if b["name"] == tgt["anchor_bin"] else ""
        print(f"  {b['name']:>14}{tag:9} {len(act):>3}/{len(tot):<3} active  "
              f"{kb:>6.1f} kb of {(b['end']-b['start'])/1000:>5.1f} kb")

    dead = [b["name"] for b in bins
            if b["name"] != tgt["anchor_bin"]
            and not any(r["bin_name"] == b["name"] and r["active"] for r in rows)]
    if dead:
        print(f"\n[note] no active tile in EITHER screen: {dead}")
        print("  The model sees nothing in these bins even with buffering removed.")
        print("  They are hub members by contact but carry no sequence the model uses")
        print("  for this gene. They cannot contribute units to refinement; if fewer")
        print("  than the required enhancer-bin count remain, this blocks the hub.")

    print(f"\n-> {outdir}/tiles.tsv, active_tiles.json, tile_screen.json")
    print(f"[model] total forward passes: {scorer.n_forward_calls}")
    if not stage_pass:
        print("Tile-screen biological gate failed: "
              f"{', '.join(blocking_reasons)}. Stop this hub.")
        return
    print(f"\nNext: python 04_refine_units.py --config config.yaml --chid {args.chid}")


if __name__ == "__main__":
    main()
