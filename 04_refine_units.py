#!/usr/bin/env python
"""
Step 4: Refine active tiles into base-resolution units, then confirm each one.

THE POINT OF THIS SCRIPT
  Replace 200-500 bp ATAC peaks with ~10-30 bp motif-scale units, derived from the
  model alone, with no external data.

HOW
  1. ATTRIBUTION PROPOSES. Per-base importance across each active tile. With local
     JAX weights this is one backward pass (method: grad).

  2. CALL PEAKS. Contiguous runs above a robust (median + k*MAD) threshold, merged
     across small gaps, filtered by minimum width. These are candidate units.

  3. PERTURBATION DISPOSES. Every candidate gets a real dinucleotide shuffle and
     must reproduce an effect above the noise floor. Unconfirmed candidates are
     discarded.

     This step is not optional bookkeeping. Gradients measure LOCAL SENSITIVITY at
     the wild-type sequence; a shuffle is a LARGE DISCRETE perturbation. In a
     non-linear model these can disagree, and that disagreement is precisely why
     the CREME paper argues for perturbation over attribution. Attribution is a
     cheap way to decide where to look. It is not evidence.

     CONFIRMATION RUNS IN TWO BACKGROUNDS, for the same reason 03 screens twice.
     A buffered unit produces nothing when shuffled on its own -- confirming only
     in the wild-type background would throw away every redundant element and hand
     Stage A a Scaffold answer by construction. So each candidate is also shuffled
     in a sensitised background with the other enhancer bins already gone, and is
     confirmed if EITHER background shows an effect.

  4. NAME THE TF. Shuffle the unit and see which predicted TF ChIP track collapses
     at that position. No PWM database needed, and it doubles as the knockout
     validation from the protocol. Units without a TF drop stay in the expression
     analysis but are explicitly flagged as not TF-validated.

USAGE
  python 04_refine_units.py --config config.yaml --chid chr1_5

OUTPUT
  results/<chid>/units.json      confirmed units, grouped by bin -> input to Stage A
  results/<chid>/units.tsv       one row per unit, with its TF call
  results/<chid>/controls.json    shifted and distance-matched specificity gates
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import yaml

from hubio import (read_bins, read_bed, write_units, merge_regions, overlaps,
                   block_units)
from model import AlphaGenomeScorer, fetch_window
from perturb import measure, measure_added, knockout


def write_refinement_status(outdir, chid, status, reason, details=None):
    """Atomically publish the machine-readable terminal outcome of step 04."""
    payload = {
        "schema_version": 1,
        "stage": "04_refine_units",
        "chid": chid,
        "status": status,
        "reason": reason,
        "details": details or {},
    }
    path = os.path.join(outdir, "refinement_status.json")
    temporary = path + ".tmp"
    with open(temporary, "w") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
        fh.write("\n")
    os.replace(temporary, path)
    return path


def call_peaks(attr, lo, hi, mad_mult, min_width, merge_gap):
    """Contiguous runs of high attribution -> candidate intervals (window-local).

    Threshold is median + k*MAD over the tile, not mean + k*sd: attribution is
    spiky by construction, and a couple of strong motifs would drag a mean/sd
    threshold up far enough to hide everything else.
    """
    seg = attr[lo:hi]
    med = np.median(seg)
    mad = np.median(np.abs(seg - med)) * 1.4826      # -> sd-equivalent
    if mad <= 0:
        return []
    thresh = med + mad_mult * mad

    above = seg > thresh
    runs, start = [], None
    for i, v in enumerate(above):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((lo + start, lo + i))
            start = None
    if start is not None:
        runs.append((lo + start, hi))

    runs = merge_regions(runs, gap=merge_gap)
    return [r for r in runs if r[1] - r[0] >= min_width]


def interval_overlaps(start, end, regions):
    return any(region_end > start and region_start < end
               for region_start, region_end in regions)


def distance_matched_regions(source, tss, win, bins, gene, n=5):
    """Choose fixed non-hub, non-gene intervals before any control is scored."""
    width = source["end"] - source["start"]
    source_center = (source["start"] + source["end"]) // 2
    target_distance = abs(source_center - tss)
    excluded = [(b["start"], b["end"]) for b in bins.values()]
    excluded.append((gene["start"], gene["end"]))
    selected = []

    # Stay within 10% of the source distance, searching deterministically.
    tolerance = max(1000, int(round(target_distance * 0.10)))
    step = max(width * 2, tolerance // 10, 1)
    errors = [0] + [x for delta in range(step, tolerance + 1, step)
                    for x in (-delta, delta)]
    for error in errors:
        distance = target_distance + error
        if distance <= width:
            continue
        for side in (-1, 1):
            center = tss + side * distance
            start = center - width // 2
            end = start + width
            if start < win.start or end > win.end:
                continue
            if interval_overlaps(start, end, excluded):
                continue
            if interval_overlaps(start, end,
                                 [(r["start"], r["end"]) for r in selected]):
                continue
            selected.append({"chrom": source["chrom"], "start": start, "end": end,
                             "width": width,
                             "distance_to_tss": abs(center - tss),
                             "distance_error": abs(abs(center - tss) - target_distance)})
            if len(selected) == n:
                return selected
    return selected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--chid", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    uc = cfg["units"]
    method = uc["attribution_method"]
    if method != "grad":
        raise SystemExit("This pilot requires JAX gradient attribution; ISM is out of scope.")
    outdir = os.path.join(cfg["run"]["out_dir"], args.chid)

    tgt = json.load(open(os.path.join(outdir, "target.json")))
    if tgt.get("chid") != args.chid or not tgt.get("pilot_eligible", False):
        raise SystemExit(f"{args.chid} failed target-assignment gates; stop this hub.")
    screen = json.load(open(os.path.join(outdir, "tile_screen.json")))
    if (screen.get("chid") != args.chid or
            screen.get("target_gene_id") != tgt["target"]["gene_id"] or
            screen.get("tss_control_passed") is not True or
            screen.get("enhancer_bin_gate_passed") is not True or
            screen.get("stage_passed") is not True):
        raise SystemExit(f"{args.chid} failed the tile-screen gates; stop this hub.")
    active = json.load(open(os.path.join(outdir, "active_tiles.json")))
    bins = {b["name"]: b for b in
            read_bins(os.path.join(cfg["run"]["out_dir"], "hubs_bins.tsv"))[args.chid]}
    # Refuse mixed artifacts if step 03 or the bin-count setting has changed.
    required_bins = int(cfg["pilot"]["min_confirmed_enhancer_bins"])
    active_enhancer_bins = sorted(
        name for name in tgt["enhancer_bins"] if active.get(name))
    if (screen.get("active_enhancer_bins") != active_enhancer_bins or
            screen.get("n_active_enhancer_bins") != len(active_enhancer_bins) or
            screen.get("required_active_enhancer_bins") != required_bins):
        raise SystemExit("Tile-screen artifacts or configuration have changed; "
                         "rerun step 03 before refinement.")
    target_tss = int(tgt["target"]["tss"])
    if not any(start <= target_tss < end
               for start, end in active.get(tgt["anchor_bin"], [])):
        raise SystemExit("Target TSS tile failed the screen; stop this hub.")

    # The orchestrator supplies a clean or recoverably quarantined stage.
    stage_outputs = ("units.tsv", "units.json", "controls.json",
                     "refinement_status.json")
    existing = [name for name in stage_outputs
                if os.path.exists(os.path.join(outdir, name))]
    if existing:
        raise SystemExit(
            "Step-04 outputs already exist; use pipeline.py --resume instead of "
            f"overwriting them: {', '.join(existing)}")

    win = fetch_window(cfg["genome"]["fasta"], tgt["window"]["chrom"],
                       tgt["target"]["tss"], cfg["model"]["seq_len"])
    # RNA tracks are stranded, so keep the selected gene's strand throughout.
    gene = {"start": tgt["target"]["gene_start"],
            "end": tgt["target"]["gene_end"],
            "strand": tgt["target"]["strand"]}
    scorer = AlphaGenomeScorer(cfg)
    score_fn = lambda s: scorer.score_expr(s, win, gene)
    wt = score_fn(win.seq)

    active_bp = sum(e - s for v in active.values() for s, e in v)
    print(f"[plan] method={method}  active sequence={active_bp/1000:.1f} kb", file=sys.stderr)
    # ---- 1+2: attribution -> candidate units ----------------------------
    candidates = {}      # bin_name -> [(gstart, gend), ...]
    active_regions = [(bin_name, gs, ge)
                      for bin_name, tiles in active.items()
                      for gs, ge in merge_regions([tuple(t) for t in tiles],
                                                  gap=uc["merge_gap"])]
    if not active_regions:
        raise SystemExit("No active regions were supplied by the tile screen.")

    # The gene score has one global gradient; reuse it across every active region.
    attr_started = time.monotonic()
    print("  [gradient] compiling/running one backward pass", file=sys.stderr)
    attr = np.asarray(scorer.attribute(win.seq, win, gene, method=method))
    if attr.ndim != 1 or len(attr) != len(win.seq):
        status_path = write_refinement_status(
            outdir, args.chid, "indeterminate", "malformed_gradient_shape",
            {
                "observed_shape": list(attr.shape),
                "expected_shape": [len(win.seq)],
            },
        )
        print(f"Unexpected gradient shape {attr.shape}; expected "
              f"({len(win.seq)},). Stop and inspect the adapter.")
        print(f"-> {status_path}")
        return
    if not np.isfinite(attr).all():
        status_path = write_refinement_status(
            outdir, args.chid, "indeterminate", "nonfinite_gradient",
            {
                "n_values": int(attr.size),
                "n_nonfinite": int(np.count_nonzero(~np.isfinite(attr))),
            },
        )
        print("Non-finite gradient values. Stop and inspect; thresholds were not "
              "changed.")
        print(f"-> {status_path}")
        return
    print(f"  [gradient] complete in {(time.monotonic()-attr_started)/60:.1f}m; "
          f"calling peaks in {len(active_regions)} active region(s)", file=sys.stderr)
    for bin_name, gs, ge in active_regions:
        lo, hi = win.to_local(gs, ge)
        for ls, le in call_peaks(attr, lo, hi, uc["mad_mult"], uc["min_width"],
                                 uc["merge_gap"]):
            candidates.setdefault(bin_name, []).append(
                (ls + win.start, le + win.start))

    n_cand = sum(len(v) for v in candidates.values())
    widths = [e - s for v in candidates.values() for s, e in v]
    print(f"\n[attribution] {n_cand} candidate units")
    if widths:
        print(f"  width: median {int(np.median(widths))} bp, "
              f"range {min(widths)}-{max(widths)} bp")
        print(f"  (compare: an ATAC peak would be 200-500 bp)")
    if not n_cand:
        status_path = write_refinement_status(
            outdir, args.chid, "indeterminate", "no_gradient_candidates",
            {
                "attribution_method": method,
                "active_bp": int(active_bp),
                "n_active_regions": len(active_regions),
                "n_candidates": 0,
            },
        )
        print("No candidate units. Stop and inspect the gradient and active regions; "
              "thresholds were not changed.")
        print(f"-> {status_path}")
        return
    motif_max_median = int(uc.get("max_median_width", 40))
    motif_fraction = np.mean(np.asarray(widths) <= motif_max_median)
    print(f"  motif-scale (<= {motif_max_median} bp): {motif_fraction:.0%}")
    if np.median(widths) > motif_max_median:
        status_path = write_refinement_status(
            outdir, args.chid, "indeterminate",
            "non_motif_attribution_widths",
            {
                "n_candidates": int(n_cand),
                "median_width_bp": float(np.median(widths)),
                "min_width_bp": int(min(widths)),
                "max_width_bp": int(max(widths)),
                "max_median_width_bp": motif_max_median,
                "motif_scale_fraction": float(motif_fraction),
            },
        )
        print("Attribution widths are not motif-scale. Stop and inspect; thresholds "
              "were not changed automatically.")
        print(f"-> {status_path}")
        return

    # ---- 3: confirm every candidate by real shuffle, in two backgrounds --
    print(f"\n[confirmation] shuffling each candidate for real, naive + sensitised")
    blocks = block_units(list(bins.values()))
    enh_bins = [n for n in bins if n != tgt["anchor_bin"]]
    n_sh = uc["n_shuffle_confirm"]

    rows = []
    confirm_started = time.monotonic()
    done = 0
    for bin_name, regs in candidates.items():
        others = [n for n in enh_bins if n != bin_name]
        for gs, ge in regs:
            u = {"u": {"chrom": bins[bin_name]["chrom"], "regions": [(gs, ge)]}}
            naive, sd_n = measure(win, u, ["u"], score_fn, n_sh, cfg["run"]["seed"])
            y_bg, sens, sd_s = measure_added(
                win, blocks, others, u, ["u"], score_fn, n_sh,
                cfg["run"]["seed"]
            )
            rows.append({"bin_name": bin_name, "chrom": bins[bin_name]["chrom"],
                         "start": gs, "end": ge, "width": ge - gs,
                         "wt": wt, "ko_naive": naive, "delta_naive": naive - wt,
                         "sd_naive": sd_n, "bg": y_bg, "ko_sens": sens,
                         "delta_sens": sens - y_bg, "sd_sens": sd_s})
            done += 1
            elapsed = time.monotonic() - confirm_started
            eta = elapsed * (n_cand - done) / done
            print(f"  [confirm {done}/{n_cand}] elapsed={elapsed/60:.1f}m "
                  f"eta={eta/60:.1f}m", file=sys.stderr)

    sds = [r[k] for r in rows for k in ("sd_naive", "sd_sens") if r[k] > 0]
    noise = float(np.median(sds)) if sds else 0.0
    thresh = max(noise * uc["confirm_sd_mult"], uc["confirm_min_delta"])
    for r in rows:
        r["ok_naive"] = bool(r["delta_naive"] < -thresh)
        r["ok_sens"] = bool(r["delta_sens"] < -thresh)
        r["confirmed"] = bool(r["ok_naive"] or r["ok_sens"])
        r["buffered"] = bool(r["ok_sens"] and not r["ok_naive"])
        r["delta"] = min(r["delta_naive"], r["delta_sens"])

    n_ok = sum(r["confirmed"] for r in rows)
    n_buf = sum(r["buffered"] for r in rows)
    print(f"  noise floor {noise:.3f}, threshold {thresh:.3f}")
    print(f"  confirmed {n_ok}/{len(rows)} candidates "
          f"(naive {sum(r['ok_naive'] for r in rows)}, "
          f"sensitised {sum(r['ok_sens'] for r in rows)}, buffered-only {n_buf})")
    print(f"  {len(rows)-n_ok} attribution peaks did NOT survive a real shuffle in")
    print("  either background. That gap is expected: gradients are local, shuffles")
    print("  are not. Only confirmed units go forward.")
    if n_buf:
        print(f"  {n_buf} unit(s) are BUFFERED: invisible alone, real once their")
        print("  partners are gone. Confirming only in the wild-type background would")
        print("  have discarded them and biased Stage A toward Scaffold.")

    # ---- 4: name the TF from the model's own ChIP heads -----------------
    # Factor names come directly from the selected model metadata.
    tf_tracks = scorer.tf_names
    tf_factors = scorer.tf_factors
    tf_total = sum(r["confirmed"] for r in rows)
    tf_done = 0
    tf_started = time.monotonic()
    for r in rows:
        if not r["confirmed"]:
            r["tf"] = ""
            r["tf_track"] = ""
            r["tf_drop"] = 0.0
            r["tf_validated"] = False
            continue
        base = scorer.tf_profile(win.seq, win, (r["start"], r["end"]))
        u = {"u": {"chrom": r["chrom"], "regions": [(r["start"], r["end"])]}}
        rng = np.random.default_rng(cfg["run"]["seed"])
        ko = scorer.tf_profile(knockout(win, u, ["u"], rng), win, (r["start"], r["end"]))
        drop = base - ko
        k = int(np.argmax(drop))
        r["tf"] = tf_factors[k]
        r["tf_track"] = tf_tracks[k]
        r["tf_drop"] = float(drop[k])
        r["tf_validated"] = bool(r["tf_drop"] >= uc["min_tf_drop"])
        tf_done += 1
        if tf_done % 10 == 0 or tf_done == tf_total:
            elapsed = time.monotonic() - tf_started
            eta = elapsed * (tf_total - tf_done) / tf_done
            print(f"  [TF {tf_done}/{tf_total}] elapsed={elapsed/60:.1f}m "
                  f"eta={eta/60:.1f}m", file=sys.stderr)

    with open(os.path.join(outdir, "units.tsv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    # ---- Stage A units: per bin, the union of its confirmed units -------
    units = {}
    for r in rows:
        if r["confirmed"]:
            units.setdefault(r["bin_name"], {"chrom": r["chrom"], "regions": [],
                                             "provenance": f"attr:{method}"})
            units[r["bin_name"]]["regions"].append((r["start"], r["end"]))
    for u in units.values():
        u["regions"] = merge_regions(u["regions"], gap=uc["merge_gap"])
        u["bp"] = sum(e - s for s, e in u["regions"])
    write_units(os.path.join(outdir, "units.json"), units)

    # ---- Specificity controls on the strongest enhancer unit -----------
    pilot_cfg = cfg.get("pilot", {})
    required_enhancer_bins = int(pilot_cfg.get("min_confirmed_enhancer_bins", 2))
    control_shift = int(pilot_cfg.get("control_shift", 200))
    n_distance_controls = int(pilot_cfg.get("n_distance_controls", 5))
    enhancer_bins = sorted(bn for bn in units if bn != tgt["anchor_bin"])
    controls = {
        "chid": args.chid,
        "target_gene_id": tgt["target"]["gene_id"],
        "threshold": thresh,
        "required_confirmed_enhancer_bins": required_enhancer_bins,
        "confirmed_enhancer_bins": enhancer_bins,
        "passed": False,
    }
    if len(enhancer_bins) < required_enhancer_bins:
        controls["reason"] = (f"only {len(enhancer_bins)} enhancer bin(s) have "
                              "confirmed units")
    else:
        enhancer_rows = [r for r in rows
                         if r["confirmed"] and r["bin_name"] != tgt["anchor_bin"]]
        source = min(enhancer_rows,
                     key=lambda r: (r["delta"], r["chrom"], r["start"], r["end"]))
        background = ("naive" if source["delta_naive"] <= source["delta_sens"]
                      else "sensitised")
        others = ([n for n in enh_bins if n != source["bin_name"]]
                  if background == "sensitised" else [])
        background_regions = [region for name in others for region in blocks[name]["regions"]]

        controls["source"] = {k: source[k] for k in
                              ("bin_name", "chrom", "start", "end", "width",
                               "delta_naive", "delta_sens", "buffered")}
        controls["background"] = background

        # Select every control coordinate before making a model call.
        shifted = []
        for offset in (-control_shift, control_shift):
            start, end = source["start"] + offset, source["end"] + offset
            invalid = None
            if start < win.start or end > win.end:
                invalid = "outside model window"
            elif interval_overlaps(start, end, [(source["start"], source["end"])]):
                invalid = "overlaps the source unit"
            elif interval_overlaps(start, end, background_regions):
                invalid = "overlaps a sensitised-background knockout"
            shifted.append({"label": f"shift_{offset:+d}", "offset": offset,
                            "chrom": source["chrom"], "start": start, "end": end,
                            "width": end - start, "valid": invalid is None,
                            "invalid_reason": invalid})

        matched = distance_matched_regions(
            source, target_tss, win, bins, gene, n=n_distance_controls)
        for i, region in enumerate(matched, 1):
            region["label"] = f"distance_{i}"

        def score_control(control):
            label = control["label"]
            control_unit = {label: {"chrom": control["chrom"],
                                    "regions": [(control["start"], control["end"])]}}
            if background == "naive":
                score, sd = measure(win, control_unit, [label], score_fn, n_sh,
                                    cfg["run"]["seed"])
                control_baseline = wt
            else:
                control_baseline, score, sd = measure_added(
                    win, blocks, others, control_unit, [label], score_fn,
                    n_sh, cfg["run"]["seed"]
                )
            control["score"] = score
            control["delta"] = score - control_baseline
            control["sd"] = sd
            control["below_threshold"] = bool(abs(control["delta"]) < thresh)

        print("\n[specificity controls] strongest enhancer unit", file=sys.stderr)
        for control in shifted:
            if control["valid"]:
                score_control(control)
        for control in matched:
            score_control(control)

        valid_shifted = [c for c in shifted if c["valid"]]
        shifted_effect = (max(abs(c["delta"]) for c in valid_shifted)
                          if valid_shifted else None)
        distance_effect = (float(np.median([abs(c["delta"]) for c in matched]))
                           if len(matched) == n_distance_controls else None)
        shifted_pass = bool(len(valid_shifted) == len(shifted)
                            and shifted_effect < thresh)
        distance_pass = bool(len(matched) == n_distance_controls
                             and distance_effect < thresh)
        controls.update({
            "shifted": shifted,
            "distance_matched": matched,
            "shifted_max_abs_effect": shifted_effect,
            "distance_median_abs_effect": distance_effect,
            "shifted_pass": shifted_pass,
            "distance_matched_pass": distance_pass,
            "passed": bool(shifted_pass and distance_pass),
        })
        if len(matched) != n_distance_controls:
            controls["reason"] = (f"found only {len(matched)}/{n_distance_controls} "
                                  "eligible distance-matched controls")
        elif len(valid_shifted) != len(shifted):
            controls["reason"] = "one or more shifted controls could not be isolated"
        elif not shifted_pass:
            controls["reason"] = "a shifted-unit control exceeded the threshold"
        elif not distance_pass:
            controls["reason"] = "distance-matched median exceeded the threshold"
        else:
            controls["reason"] = "all specificity gates passed"

    controls_path = os.path.join(outdir, "controls.json")
    with open(controls_path, "w") as fh:
        json.dump(controls, fh, indent=2, allow_nan=False)

    # Keep stage classification independent of human-readable log text.
    if len(enhancer_bins) < required_enhancer_bins:
        stage_status = "biological_failure"
        stage_reason = "insufficient_confirmed_enhancer_bins"
    elif len(matched) != n_distance_controls:
        stage_status = "structural_failure"
        stage_reason = "distance_matched_controls_unavailable"
    elif len(valid_shifted) != len(shifted):
        stage_status = "structural_failure"
        stage_reason = "shifted_controls_unavailable"
    elif not shifted_pass:
        stage_status = "biological_failure"
        stage_reason = "shifted_control_failed"
    elif not distance_pass:
        stage_status = "biological_failure"
        stage_reason = "distance_matched_control_failed"
    else:
        stage_status = "passed"
        stage_reason = "all_stage04_gates_passed"
    status_path = write_refinement_status(
        outdir, args.chid, stage_status, stage_reason,
        {
            "target_gene_id": tgt["target"]["gene_id"],
            "confirmed_enhancer_bins": enhancer_bins,
            "n_confirmed_enhancer_bins": len(enhancer_bins),
            "required_confirmed_enhancer_bins": required_enhancer_bins,
            "n_confirmed_units": int(n_ok),
            "shifted_pass": controls.get("shifted_pass"),
            "distance_matched_pass": controls.get("distance_matched_pass"),
        },
    )

    # ---- Optional cross-check, never an input ---------------------------
    atac = read_bed(cfg["genome"].get("atac_bed"))
    if atac:
        ok = [r for r in rows if r["confirmed"]]
        hit = sum(overlaps(atac, r["chrom"], r["start"], r["end"]) for r in ok)
        print(f"\n[cross-check vs ATAC (not an input)]  {hit}/{len(ok)} confirmed units "
              f"({100*hit/max(len(ok),1):.0f}%) fall in an ATAC peak")
        print("  High agreement means the model independently rediscovered open")
        print("  chromatin at motif resolution. Units outside peaks are worth a look,")
        print("  not an automatic discard.")

    print(f"\n=== Units / {args.chid} -> {tgt['target']['gene_name']} ===")
    for bn in sorted(units):
        tag = " (anchor)" if bn == tgt["anchor_bin"] else ""
        print(f"  {bn:>14}{tag:9} {len(units[bn]['regions']):>2} units, "
              f"{units[bn]['bp']:>5} bp total")
    print("\nconfirmed units:")
    for r in sorted([r for r in rows if r["confirmed"]], key=lambda x: x["delta"]):
        tag = " [BUFFERED]" if r["buffered"] else ""
        print(f"  {r['bin_name']:>14} {r['chrom']}:{r['start']}-{r['end']} "
              f"({r['width']:>3} bp)  naive={r['delta_naive']:+.3f} "
              f"sens={r['delta_sens']:+.3f}  TF={r['tf']} "
              f"(ChIP drop {r['tf_drop']:+.2f}){tag}")
    no_tf = [r for r in rows if r["confirmed"] and r["tf_drop"] < uc["min_tf_drop"]]
    if no_tf:
        print(f"\n[warn] {len(no_tf)} confirmed unit(s) move expression but no TF track "
              f"drops.")
        print("  Either the responsible factor has no ChIP head in the model, or the")
        print("  effect is not TF-binding-mediated. Retained with tf_validated=false.")

    print(f"\nconfirmed enhancer bins: {len(enhancer_bins)} "
          f"({'PASS' if len(enhancer_bins) >= required_enhancer_bins else 'FAIL'}; "
          f"require >={required_enhancer_bins})")
    print(f"specificity controls   : "
          f"{'PASS' if controls['passed'] else 'FAIL'} ({controls['reason']})")
    print(f"\n-> {outdir}/units.json, units.tsv, controls.json, "
          "refinement_status.json")
    print(f"[model] total forward passes: {scorer.n_forward_calls}")
    if not controls["passed"]:
        print("Unit-refinement gate failed; stop this hub. "
              f"Details: {controls_path}")
        return
    print(f"\nNext: python 05_run_stage_a.py --config config.yaml --chid {args.chid} "
          f"--readout expr")


if __name__ == "__main__":
    main()
