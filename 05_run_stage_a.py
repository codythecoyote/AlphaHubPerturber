#!/usr/bin/env python
"""Step 5: exhaustively perturb every combination of confirmed enhancer bins.

Expression is inferred once on its native linear scale. The log and linear null
models are then derived from the same replicate predictions, so a disagreement
between nulls cannot be caused by different shuffled sequences.

USAGE
  python 05_run_stage_a.py --config config.yaml --chid chr1_5 --readout expr --n_shuffle 3
  python 05_run_stage_a.py --config config.yaml --chid chr1_5 --readout expr --n_shuffle 10
  python 05_run_stage_a.py --config config.yaml --chid chr1_5 --readout contact --n_shuffle 10

OUTPUT
  results/<chid>/stage_a_expr_raw.json
  results/<chid>/stage_a_expr_log.json
  results/<chid>/stage_a_expr_linear.json
  results/<chid>/stage_a_contact.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import yaml

from designs import MAX_EXHAUSTIVE, exhaustive
import epistasis as ep
from hubio import read_bins, read_units
from model import AlphaGenomeScorer, fetch_window
from perturb import measure_replicates


def subset_key(subset):
    return "|".join(sorted(subset)) or "WT"


def transform_replicates(values, null, eps):
    """Transform saved raw expression values without another model call."""
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("non-finite model output in Stage A")
    if null == "linear":
        return values
    if null == "log":
        if np.any(values + eps <= 0):
            raise ValueError("raw expression plus eps must be positive for log2")
        return np.log2(values + eps)
    raise ValueError(f"unknown null model: {null}")


def summarize_lattice(chid, tgt, ids, subsets, replicate_values, null,
                      n_shuffle, seed, n_forward_calls, eps=None,
                      source_raw=None):
    """Build one complete lattice result from per-subset replicate values."""
    transformed = {
        subset: transform_replicates(replicate_values[subset], null, eps)
        if eps is not None else np.asarray(replicate_values[subset], dtype=float)
        for subset in subsets
    }
    y_dict = {subset: float(np.mean(vals)) for subset, vals in transformed.items()}
    sd_dict = {subset: float(np.std(vals)) for subset, vals in transformed.items()}
    sds = [sd for subset, sd in sd_dict.items() if subset and sd > 0]
    noise = float(np.median(sds)) if sds else 0.0

    omega = ep.decompose(y_dict, ids)
    profile = ep.robustness_profile(y_dict, ids)
    spectrum = ep.epistasis_spectrum(omega, ids)
    keystone = ep.keystone_score(omega, ids)
    if not np.isfinite(keystone):
        keystone = 0.0
    pairs = ep.pairwise_table(omega, ids, noise_floor=noise)

    result = {
        "chid": chid,
        "readout": "expr" if eps is not None else "contact",
        "null": null,
        "target_gene": tgt["target"]["gene_name"],
        "target_gene_id": tgt["target"].get("gene_id"),
        "target_strand": tgt["target"]["strand"],
        "ids": ids,
        "wt": y_dict[frozenset()],
        "noise_floor": noise,
        "n_shuffle": n_shuffle,
        "seed": seed,
        "n_forward_calls": n_forward_calls,
        "y": {subset_key(s): y_dict[s] for s in subsets},
        "sd": {subset_key(s): sd_dict[s] for s in subsets},
        "omega": {subset_key(s): value for s, value in omega.items()},
        "keystone_score": keystone,
        "epistasis_spectrum": spectrum.tolist(),
        "robustness_profile": {str(k): values.tolist()
                               for k, values in profile.items()},
        "pairwise": pairs,
    }
    if source_raw:
        result["source_raw"] = source_raw
    return result


def save_json(path, value):
    with open(path, "w") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)


def report_result(result):
    profile = {int(k): np.asarray(v)
               for k, v in result["robustness_profile"].items()}
    scale = ("log2" if result["null"] == "log" else
             "native" if result["null"] == "native" else "linear")
    print(f"\n=== Stage A / {result['chid']} / {result['readout']} / "
          f"null={result['null']} ===")
    print(f"WT {scale} output   : {result['wt']:.3f}")
    print(f"noise floor         : {result['noise_floor']:.3f}")
    print(f"keystone score      : {result['keystone_score']:.3f}")
    print(f"k=1 spread (sd)     : {np.std(profile[1]):.3f}")
    print(f"epistasis by order  : "
          f"{[round(x, 3) for x in result['epistasis_spectrum'][1:]]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--chid", required=True)
    parser.add_argument("--readout", choices=["expr", "contact"], default="expr")
    parser.add_argument("--n_shuffle", type=int, default=None)
    args = parser.parse_args()

    with open(args.config) as handle:
        cfg = yaml.safe_load(handle)
    outdir = os.path.join(cfg["run"]["out_dir"], args.chid)
    with open(os.path.join(outdir, "target.json")) as handle:
        tgt = json.load(handle)
    if tgt.get("chid") != args.chid or not tgt.get("pilot_eligible", False):
        raise SystemExit(f"{args.chid} failed target-assignment gates; stop this hub.")
    target_gene_id = tgt["target"]["gene_id"]
    with open(os.path.join(outdir, "tile_screen.json")) as handle:
        tile_screen = json.load(handle)
    if (tile_screen.get("chid") != args.chid or
            tile_screen.get("target_gene_id") != target_gene_id or
            tile_screen.get("stage_passed") is not True):
        raise SystemExit(f"{args.chid} failed the tile-screen gates; stop this hub.")
    with open(os.path.join(outdir, "controls.json")) as handle:
        controls = json.load(handle)
    if (controls.get("chid") != args.chid or
            controls.get("target_gene_id") != target_gene_id or
            not controls.get("passed", False)):
        raise SystemExit(f"{args.chid} failed unit-refinement controls; stop this hub.")

    n_shuffle = args.n_shuffle or cfg["run"]["n_shuffle"]
    if n_shuffle < 1:
        raise SystemExit("--n_shuffle must be at least 1")
    bins = read_bins(os.path.join(cfg["run"]["out_dir"], "hubs_bins.tsv"))[args.chid]
    units = read_units(os.path.join(outdir, "units.json"))

    # Stage A contains enhancer bins only; the promoter remains intact.
    ids = sorted(name for name in tgt["enhancer_bins"] if name in units)
    missing = sorted(name for name in tgt["enhancer_bins"] if name not in units)
    if missing:
        print(f"[note] no confirmed unit; dropped from Stage A: {missing}",
              file=sys.stderr)
    if len(ids) < 2:
        raise SystemExit("Fewer than two enhancer bins have confirmed units; "
                         "the pilot cannot compare hub architectures.")
    if len(ids) > MAX_EXHAUSTIVE:
        raise SystemExit(f"{len(ids)} enhancers require 2^{len(ids)} subsets; "
                         "this exceeds the exhaustive limit.")

    win = fetch_window(cfg["genome"]["fasta"], tgt["window"]["chrom"],
                       tgt["target"]["tss"], cfg["model"]["seq_len"])
    gene = {"start": tgt["target"]["gene_start"],
            "end": tgt["target"]["gene_end"],
            "strand": tgt["target"]["strand"]}
    anchor = next(b for b in bins if b["name"] == tgt["anchor_bin"])
    enhancer_regions = [b for b in bins if b["name"] in ids]

    scorer = AlphaGenomeScorer(cfg)
    if args.readout == "expr":
        score_fn = lambda sequence: scorer.score_expr_raw(sequence, win, gene)
    else:
        # Average anchor-to-member contacts; never collapse members into a hull,
        # which could include the anchor and unrelated gaps between bins.
        score_fn = lambda sequence: float(np.mean([
            scorer.score_contact(sequence, win, anchor, enhancer)
            for enhancer in enhancer_regions
        ]))

    subsets = exhaustive(ids)
    total = (len(subsets) - 1) * n_shuffle + 1
    bp = sum(units[name]["bp"] for name in ids)
    widths = [end - start for name in ids for start, end in units[name]["regions"]]
    print(f"[plan] target={tgt['target']['gene_name']} strand={gene['strand']} "
          f"N={len(ids)} subsets={len(subsets)} n_shuffle={n_shuffle} "
          f"~{total} forward passes", file=sys.stderr)
    print(f"[plan] {bp} perturbable bp; median unit={int(np.median(widths))} bp",
          file=sys.stderr)

    replicate_values = {}
    started = time.time()
    for index, subset in enumerate(subsets, 1):
        replicate_values[subset] = measure_replicates(
            win, units, subset, score_fn, n_shuffle, cfg["run"]["seed"])
        if index % 25 == 0 or index == len(subsets):
            elapsed = time.time() - started
            remaining = elapsed / index * (len(subsets) - index)
            print(f"  [{index}/{len(subsets)}] {elapsed / 60:.1f} min elapsed; "
                  f"~{remaining / 60:.1f} min left", file=sys.stderr)

    if args.readout == "expr":
        raw_name = "stage_a_expr_raw.json"
        raw = {
            "chid": args.chid,
            "readout": "expr",
            "scale": "raw_linear",
            "target_gene": tgt["target"]["gene_name"],
            "target_gene_id": tgt["target"].get("gene_id"),
            "target_strand": gene["strand"],
            "ids": ids,
            "n_shuffle": n_shuffle,
            "seed": cfg["run"]["seed"],
            "n_forward_calls": scorer.n_forward_calls,
            "replicates": {subset_key(s): replicate_values[s] for s in subsets},
        }
        save_json(os.path.join(outdir, raw_name), raw)

        paths = []
        for null in ("log", "linear"):
            result = summarize_lattice(
                args.chid, tgt, ids, subsets, replicate_values, null, n_shuffle,
                cfg["run"]["seed"], scorer.n_forward_calls,
                eps=cfg["readout"]["eps"], source_raw=raw_name)
            path = os.path.join(outdir, f"stage_a_expr_{null}.json")
            save_json(path, result)
            report_result(result)
            paths.append(path)
        print(f"\n-> {os.path.join(outdir, raw_name)}")
        for path in paths:
            print(f"-> {path}")
    else:
        result = summarize_lattice(
            args.chid, tgt, ids, subsets, replicate_values, "native", n_shuffle,
            cfg["run"]["seed"], scorer.n_forward_calls)
        path = os.path.join(outdir, "stage_a_contact.json")
        save_json(path, result)
        report_result(result)
        print(f"\n-> {path}")

    print(f"[model] total forward passes: {scorer.n_forward_calls}")
    print(f"\nNext: python 06_analyze.py --chid {args.chid} --config {args.config}")


if __name__ == "__main__":
    main()
