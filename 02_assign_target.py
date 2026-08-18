#!/usr/bin/env python
"""
Step 2: Decide WHICH gene the hub regulates.

=============================================================================
THE PROBLEM
  Hub bins are roughly 5-62 kb. A bin containing a promoter can contain several
  genes, and nothing in the hub data says which one the enhancers act on. If we
  guess wrong, every downstream number describes the wrong gene.

THE IDEA
  Let the model decide, using the hub itself as the perturbation.

  Knock out ALL enhancer bins at once and see which candidate gene falls over.
  The gene that depends on the hub is the gene the hub regulates.

  What makes this clean rather than circular: every candidate gene inside the
  same anchor bin receives the IDENTICAL perturbation -- we never touch the
  anchor bin, only the enhancers. So the genes in a bin are each other's natural
  internal controls. If MYC drops 3-fold and its neighbour 1.02-fold under the
  exact same sequence change, that is not a confound, that is the answer.

THREE FILTERS, IN ORDER
  1. EXPRESSED. A gene predicted off in this cell type cannot drop. Filter it
     out first, otherwise log2(0 + eps) noise pollutes the ranking.
  2. RESPONSIVE. Largest drop under hub-wide enhancer knockout, and the drop
     must exceed both 0.2 log2 and three times that candidate's shuffle SD.
  3. SPECIFIC. The winner's drop must beat the runner-up in the same bin by a
     clear margin. If two genes in one bin both collapse, the hub may genuinely
     be shared -- report it rather than forcing a single call.

  Contact support (mean predicted contact between the gene's TSS bin and the
  enhancer bins) is reported as a fourth, weaker line of evidence. It is weak on
  purpose: at 2048 bp the contact map cannot finely resolve which TSS in a bin
  is the contacted one.

AFTER THE CALL
  The winner's bin becomes the anchor; every other bin becomes an enhancer. The
  1 Mb window is then re-centred on the winner's TSS and we re-check that every
  enhancer bin still fits. A hub that passed the 800 kb span filter in step 0 can
  still fail here if its TSS sits at one end.

  A fixed 1 kb TSS-centred shuffle is recorded as a diagnostic. It is not a
  target-assignment gate because a gene-level TSS window need not erase a broad
  or alternative promoter. Step 03 supplies the required promoter control by
  testing the actual TSS-containing tile in the naive screen.
=============================================================================

USAGE
  python 02_assign_target.py --config config.yaml --chid chr1_5

OUTPUT
  results/<chid>/target.json      the call + full ranking + the Stage A setup
"""
import argparse
import csv
import json
import os

import numpy as np
import yaml

from hubio import read_bins, block_units
from model import AlphaGenomeScorer, fetch_window
from perturb import measure


def load_candidates(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    for r in rows:
        for k in ("bin_start", "bin_end", "gene_start", "gene_end", "tss"):
            r[k] = int(r[k])
    return rows


def gene_region(candidate):
    """Model expression region, including strand-dependent RNA selection."""
    return {"start": candidate["gene_start"], "end": candidate["gene_end"],
            "strand": candidate["strand"]}


def ranking_record(candidate, rank):
    """Keep every candidate in the output, including failed filters."""
    keys = ("gene_name", "gene_id", "gene_type", "bin_name", "gene_start",
            "gene_end", "strand", "tss", "wt_expr", "ko_expr", "delta",
            "ko_sd", "response_threshold", "contact_support")
    return {
        "rank": rank,
        **{key: candidate.get(key) for key in keys},
        "expressed": bool(candidate.get("expressed", False)),
        "responsive": bool(candidate.get("responsive", False)),
    }


def write_target(path, result):
    json.dump(result, open(path, "w"), indent=2)
    print(f"\n-> {path}")


def target_assignment_decision(failure_reasons, promoter_supportive):
    """Keep blocking target failures separate from promoter diagnostics."""
    eligible = not failure_reasons
    status = ("ready_for_tss_tile_screen" if eligible
              else "target_assignment_failed")
    flags = ([] if promoter_supportive else
             ["fixed_promoter_shuffle_not_supportive"])
    return eligible, status, flags


def response_call(delta, shuffle_sd, min_delta, sd_mult):
    """Call a hub response only when it clears absolute and replicate noise."""
    threshold = max(float(min_delta), float(sd_mult) * float(shuffle_sd))
    return float(delta) < -threshold, threshold


def centered_interval(center, width):
    """Return a fixed-width half-open interval centred on one coordinate."""
    start = center - width // 2
    return start, start + width


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--chid", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    outdir = os.path.join(cfg["run"]["out_dir"], args.chid)
    target_path = os.path.join(outdir, "target.json")

    bins = read_bins(os.path.join(cfg["run"]["out_dir"], "hubs_bins.tsv"))[args.chid]
    cands = load_candidates(os.path.join(outdir, "candidates.tsv"))
    if not cands:
        result = {
            "chid": args.chid,
            "pilot_eligible": False,
            "pilot_failure_reasons": ["no_candidate_genes"],
            "gates": {
                "single_tss_bin": None,
                "candidate_expressed": False,
                "hub_response": None,
                "specificity": None,
                "window_fit": None,
                "gene_body_fit": None,
            },
            "target": None,
            "anchor_bin": None,
            "enhancer_bins": [],
            "window": None,
            "ranking": [],
            "not_expressed": [],
            "n_forward_calls": 0,
        }
        write_target(target_path, result)
        print("[pilot] INELIGIBLE: no candidate genes")
        return

    chrom = bins[0]["chrom"]
    anchor_candidates = sorted({candidate["bin_name"] for candidate in cands})
    failure_reasons = []
    if len(anchor_candidates) != 1:
        failure_reasons.append("multiple_tss_bins")

    # Score every candidate in its own TSS-centred window. Check every hub
    # member and the whole gene body before any model inference.
    seq_len = cfg["model"]["seq_len"]
    chromosome_window_failures = []
    hub_window_failures = []
    gene_body_failures = []
    for candidate in cands:
        try:
            candidate["_window"] = fetch_window(
                cfg["genome"]["fasta"], chrom, candidate["tss"], seq_len)
        except ValueError as error:
            chromosome_window_failures.append({
                "gene_name": candidate["gene_name"], "reason": str(error)})
            continue

        outside_bins = []
        for b in bins:
            try:
                candidate["_window"].to_local(b["start"], b["end"])
            except ValueError:
                outside_bins.append(b["name"])
        if outside_bins:
            hub_window_failures.append({
                "gene_name": candidate["gene_name"],
                "outside_bins": outside_bins,
            })
        try:
            candidate["_window"].to_local(candidate["gene_start"],
                                          candidate["gene_end"])
        except ValueError as error:
            gene_body_failures.append({
                "gene_name": candidate["gene_name"], "reason": str(error)})

    if chromosome_window_failures or hub_window_failures or gene_body_failures:
        if chromosome_window_failures:
            failure_reasons.append("tss_window_outside_chromosome")
        if hub_window_failures:
            failure_reasons.append("hub_outside_tss_window")
        if gene_body_failures:
            failure_reasons.append("gene_body_outside_tss_window")
        result = {
            "chid": args.chid,
            "pilot_eligible": False,
            "pilot_failure_reasons": failure_reasons,
            "gates": {
                "single_tss_bin": len(anchor_candidates) == 1,
                "candidate_expressed": None,
                "hub_response": None,
                "specificity": None,
                "window_fit": not (chromosome_window_failures or
                                   hub_window_failures),
                "gene_body_fit": not gene_body_failures,
            },
            "window_failures": {
                "chromosome": chromosome_window_failures,
                "hub_members": hub_window_failures,
                "gene_bodies": gene_body_failures,
            },
            "target": None,
            "anchor_bin": None,
            "enhancer_bins": [],
            "window": None,
            "ranking": [ranking_record(c, i) for i, c in enumerate(cands, 1)],
            "not_expressed": [],
            "n_forward_calls": 0,
        }
        write_target(target_path, result)
        print(f"[pilot] INELIGIBLE: {', '.join(failure_reasons)}")
        print("Stop this hub; no model inference was run.")
        return

    # --- Perturbation units: whole blocks, on purpose ---------------------
    # Everywhere else in this pipeline we go to great lengths to avoid shuffling
    # whole multi-kb bins. Here it is the right tool, and this is the one place it is.
    #
    # The question at this step is binary: does this gene depend on the hub at all?
    # We want MAXIMUM sensitivity, so we destroy the enhancer blocks completely.
    # The usual objection to block mode -- too destructive, off-distribution -- does
    # not bite here, because we are not interpreting the magnitude. We are comparing
    # genes that sit in the SAME anchor bin under the IDENTICAL perturbation. Even
    # if the absolute numbers are distorted, the comparison between them is
    # internally controlled.
    #
    # It also breaks a chicken-and-egg problem: fine-grained units are discovered by
    # attribution against the target gene, and we do not have a target gene yet.
    units = block_units(bins)
    print(f"[units] whole-block mode (deliberate -- see the comment in this script)")
    for n, u in sorted(units.items()):
        print(f"    {n:>14}  {u['bp']/1000:>6.1f} kb")

    scorer = AlphaGenomeScorer(cfg)
    n_shuffle = cfg["assign"]["n_shuffle"]

    # --- Filter 1: expressed ---------------------------------------------
    wt_thresh = cfg["assign"]["min_wt_log2_expr"]
    print(f"[target] scoring WT expression for {len(cands)} candidate gene(s) ...")
    for index, c in enumerate(cands, 1):
        candidate_window = c["_window"]
        c["wt_expr"] = scorer.score_expr(
            candidate_window.seq, candidate_window, gene_region(c))
        c["expressed"] = c["wt_expr"] >= wt_thresh
        c["ko_expr"] = None
        c["ko_sd"] = None
        c["delta"] = None
        c["responsive"] = False
        c["contact_support"] = None
        print(f"  [WT {index}/{len(cands)}] {c['gene_name']}={c['wt_expr']:.3f}")
    expressed = [c for c in cands if c["wt_expr"] >= wt_thresh]

    print(f"\n[filter 1: expressed] {len(expressed)}/{len(cands)} pass "
          f"(WT log2 expr >= {wt_thresh})")
    for c in cands:
        mark = "keep" if c in expressed else "DROP (not expressed)"
        print(f"    {c['gene_name']:<18} WT={c['wt_expr']:6.2f}  {mark}")
    if not expressed:
        failure_reasons.append("no_expressed_candidate")
        ranked_all = sorted(cands, key=lambda c: c["wt_expr"], reverse=True)
        result = {
            "chid": args.chid,
            "median_ko_shuffle_sd": None,
            "ambiguous": None,
            "margin": None,
            "pilot_eligible": False,
            "pilot_failure_reasons": failure_reasons,
            "gates": {
                "single_tss_bin": len(anchor_candidates) == 1,
                "candidate_expressed": False,
                "hub_response": None,
                "specificity": None,
                "window_fit": True,
                "gene_body_fit": True,
            },
            "target": None,
            "anchor_bin": None,
            "enhancer_bins": [],
            "window": None,
            "ranking": [ranking_record(c, i) for i, c in enumerate(ranked_all, 1)],
            "not_expressed": [c["gene_name"] for c in cands],
            "n_forward_calls": scorer.n_forward_calls,
        }
        write_target(target_path, result)
        print(f"[model] total forward passes: {scorer.n_forward_calls}")
        print("[pilot] INELIGIBLE: no candidate is expressed")
        return

    # --- Filter 2: responsive to hub-wide enhancer knockout ---------------
    # For each candidate, the enhancer set is every unit except its own bin.
    # Candidates sharing a bin receive the same genomic perturbation, each in
    # its own TSS-centred inference window.
    by_bin = {}
    for c in expressed:
        by_bin.setdefault(c["bin_name"], []).append(c)

    noise = []
    scored_knockouts = 0
    for bin_name, group in by_bin.items():
        enh = [n for n in units if n != bin_name]
        if not enh:
            for c in group:
                c["ko_expr"], c["ko_sd"], c["delta"] = c["wt_expr"], 0.0, 0.0
            continue
        for c in group:
            gene = gene_region(c)
            candidate_window = c["_window"]
            m, sd = measure(candidate_window, units, enh,
                            lambda seq, g=gene, w=candidate_window: scorer.score_expr(seq, w, g),
                            n_shuffle, cfg["run"]["seed"])
            c["ko_expr"], c["ko_sd"] = m, sd
            c["delta"] = m - c["wt_expr"]           # negative == hub-dependent
            noise.append(sd)
            scored_knockouts += 1
            print(f"  [hub KO {scored_knockouts}/{len(expressed)}] "
                  f"{c['gene_name']} delta={c['delta']:+.3f}")

    median_ko_sd = float(np.median(noise)) if noise else 0.0
    response_min = cfg["assign"]["min_delta"]
    response_sd_mult = cfg["assign"]["response_sd_mult"]
    for c in expressed:
        c["responsive"], c["response_threshold"] = response_call(
            c["delta"], c["ko_sd"], response_min, response_sd_mult)
    responsive = [c for c in expressed if c["responsive"]]

    print(f"\n[filter 2: responsive] knock out all enhancer bins, measure each gene")
    print(f"    median KO shuffle SD (descriptive only) = {median_ko_sd:.3f} log2")
    print(f"    required drop > max({response_min:.3f}, "
          f"{response_sd_mult:.1f} x candidate SD)")
    for c in sorted(expressed, key=lambda x: x["delta"]):
        tag = "RESPONSIVE" if c in responsive else "flat"
        print(f"    {c['gene_name']:<18} bin={c['bin_name']:<14} "
              f"WT={c['wt_expr']:6.2f} KO={c['ko_expr']:6.2f} "
              f"delta={c['delta']:+6.3f} (sd {c['ko_sd']:.3f}; "
              f"required {c['response_threshold']:.3f})  {tag}")
    # Contact is corroborating evidence and is retained for the full ranking.
    ranked_expressed = sorted(expressed, key=lambda c: c["delta"])
    for c in ranked_expressed:
        candidate_window = c["_window"]
        tss_bin = {"start": c["tss"] - 1024, "end": c["tss"] + 1024}
        vals = [scorer.score_contact(candidate_window.seq, candidate_window, tss_bin,
                                     {"start": min(s for s, _ in units[n]["regions"]),
                                      "end": max(e for _, e in units[n]["regions"])})
                for n in units if n != c["bin_name"]]
        c["contact_support"] = float(np.mean(vals)) if vals else None

    print(f"\n[weak evidence: contact support]  (2048 bp resolution -- corroborating only)")
    for c in ranked_expressed:
        value = "NA" if c["contact_support"] is None else f"{c['contact_support']:.3f}"
        print(f"    {c['gene_name']:<18} mean native contact to enhancer bins = {value}")

    ranked_all = ranked_expressed + sorted(
        (c for c in cands if not c["expressed"]),
        key=lambda c: c["wt_expr"], reverse=True)
    if not responsive:
        failure_reasons.append("no_hub_responsive_candidate")
        result = {
            "chid": args.chid,
            "median_ko_shuffle_sd": median_ko_sd,
            "response_rule": {"min_delta": response_min,
                              "sd_mult": response_sd_mult},
            "ambiguous": None,
            "margin": None,
            "pilot_eligible": False,
            "pilot_failure_reasons": failure_reasons,
            "gates": {
                "single_tss_bin": len(anchor_candidates) == 1,
                "candidate_expressed": True,
                "hub_response": False,
                "specificity": None,
                "window_fit": True,
                "gene_body_fit": True,
            },
            "target": None,
            "anchor_bin": None,
            "enhancer_bins": [],
            "window": None,
            "ranking": [ranking_record(c, i) for i, c in enumerate(ranked_all, 1)],
            "not_expressed": [c["gene_name"] for c in cands if not c["expressed"]],
            "n_forward_calls": scorer.n_forward_calls,
        }
        write_target(target_path, result)
        print(f"[model] total forward passes: {scorer.n_forward_calls}")
        print("[pilot] INELIGIBLE: no candidate responds to the hub knockout")
        return

    # --- Filter 3: specificity within the anchor bin ----------------------
    top = sorted(responsive, key=lambda c: c["delta"])[0]
    same_bin = [c for c in ranked_expressed
                if c is not top and c["bin_name"] == top["bin_name"]]
    runner = same_bin[0] if same_bin else None
    margin = (runner["delta"] - top["delta"]) if runner else None
    ambiguous = runner is not None and margin < cfg["assign"]["min_margin"]

    print(f"\n[filter 3: specificity within the anchor bin]")
    print(f"    winner      : {top['gene_name']}  delta={top['delta']:+.3f}")
    if runner:
        print(f"    runner-up   : {runner['gene_name']}  delta={runner['delta']:+.3f}")
        print(f"    margin      : {margin:.3f} (threshold {cfg['assign']['min_margin']})")
        print("    -> same perturbation, different response: the comparison is clean.")
    else:
        print("    only one responsive gene in this bin.")
    if ambiguous:
        failure_reasons.append("ambiguous_same_bin_target")
        print("    INELIGIBLE: margin too small; do not force one target.")

    # --- Re-centre on the winner and re-check the fit ---------------------
    # A hub that passed the 800 kb span filter can still fail here: if the TSS
    # sits at one end of the hub, the far bins can fall outside +/-500 kb.
    win2 = top["_window"]
    enh_names = [n for n in units if n != top["bin_name"]]
    unfit = []
    for n in units:
        for s, e in units[n]["regions"]:
            try:
                win2.to_local(s, e)
            except ValueError:
                unfit.append(n)
                break
    if unfit:
        failure_reasons.append("hub_outside_tss_window")
        print(f"\n[window gate] INELIGIBLE: re-centring on {top['gene_name']} "
              f"pushes {unfit} outside the 1 Mb window")

    # This fixed window is useful evidence, but it is not a hard gate. Broad or
    # alternative promoters can survive one composition-preserving shuffle. The
    # required promoter gate is the target-TSS tile in step 03.
    promoter_width = cfg["pilot"]["promoter_width"]
    promoter_start, promoter_end = centered_interval(top["tss"], promoter_width)
    promoter = {
        "promoter": {
            "chrom": chrom,
            "regions": [(promoter_start, promoter_end)],
            "bp": promoter_width,
            "provenance": "fixed_promoter_shuffle_diagnostic",
        }
    }
    target_gene = gene_region(top)
    promoter_wt = scorer.score_expr(win2.seq, win2, target_gene)
    promoter_ko, promoter_sd = measure(
        win2, promoter, ["promoter"],
        lambda seq: scorer.score_expr(seq, win2, target_gene),
        n_shuffle, cfg["run"]["seed"])
    promoter_drop = promoter_wt - promoter_ko
    promoter_threshold = max(
        cfg["assign"]["promoter_diagnostic_sd_mult"] * promoter_sd,
        cfg["assign"]["promoter_diagnostic_min_delta"])
    promoter_supportive = promoter_drop > promoter_threshold

    print("\n[fixed promoter-shuffle diagnostic; non-blocking]")
    print(f"    WT={promoter_wt:.3f} KO={promoter_ko:.3f} "
          f"drop={promoter_drop:.3f} (sd {promoter_sd:.3f})")
    print(f"    reference drop > {promoter_threshold:.3f}: "
          f"{'SUPPORTIVE' if promoter_supportive else 'NOT SUPPORTIVE'}")
    print("    required promoter gate: naive TSS-containing tile in step 03")

    n_enh = len(enh_names)
    print(f"\n[Stage A setup]")
    print(f"    target gene : {top['gene_name']} ({top['gene_id']})")
    print(f"    anchor bin  : {top['bin_name']}")
    print(f"    enhancers   : {n_enh} -> {enh_names}")
    print(f"    window      : {chrom}:{win2.start}-{win2.end} (centred on TSS)")
    print(f"    exhaustive  : 2^{n_enh} = {2**n_enh} subsets"
          f"{'  -- TOO MANY, use truncated+greedy' if n_enh > 12 else ''}")

    pilot_eligible, pilot_status, diagnostic_flags = target_assignment_decision(
        failure_reasons, promoter_supportive)
    res = {
        "chid": args.chid,
        "median_ko_shuffle_sd": median_ko_sd,
        "response_rule": {"min_delta": response_min,
                          "sd_mult": response_sd_mult},
        "ambiguous": bool(ambiguous),
        "margin": margin,
        "pilot_eligible": pilot_eligible,
        "pilot_status": pilot_status,
        "pilot_failure_reasons": failure_reasons,
        "diagnostic_flags": diagnostic_flags,
        "gates": {
            "single_tss_bin": len(anchor_candidates) == 1,
            "candidate_expressed": True,
            "hub_response": True,
            "specificity": not ambiguous,
            "window_fit": not unfit,
            "gene_body_fit": True,
        },
        "diagnostics": {
            "fixed_promoter_shuffle": {
                "required_for_pilot": False,
                "start": promoter_start,
                "end": promoter_end,
                "wt_expr": promoter_wt,
                "ko_expr": promoter_ko,
                "drop": promoter_drop,
                "shuffle_sd": promoter_sd,
                "reference_min_delta": cfg["assign"]["promoter_diagnostic_min_delta"],
                "reference_sd_mult": cfg["assign"]["promoter_diagnostic_sd_mult"],
                "reference_threshold": promoter_threshold,
                "meets_reference_threshold": promoter_supportive,
            }
        },
        "target": {k: top[k] for k in
                   ("gene_id", "gene_name", "gene_type", "chrom", "gene_start",
                    "gene_end", "strand", "tss", "bin_name", "wt_expr", "delta")},
        "anchor_bin": top["bin_name"],
        "enhancer_bins": enh_names,
        "window": {"chrom": chrom, "start": win2.start, "end": win2.end},
        "ranking": [ranking_record(c, i) for i, c in enumerate(ranked_all, 1)],
        "not_expressed": [c["gene_name"] for c in cands if not c["expressed"]],
        "n_forward_calls": scorer.n_forward_calls,
    }
    write_target(target_path, res)
    print(f"[model] total forward passes: {scorer.n_forward_calls}")
    if pilot_eligible:
        print("[pilot] TARGET ASSIGNMENT PASSED; promoter gate pending step 03")
        print(f"\nNext: python 03_screen_tiles.py --config config.yaml --chid {args.chid}")
    else:
        print(f"[pilot] INELIGIBLE: {', '.join(failure_reasons)}")
        print("Do not continue this hub downstream.")


if __name__ == "__main__":
    main()
