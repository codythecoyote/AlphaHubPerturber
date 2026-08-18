#!/usr/bin/env python
"""Step 6: compare the log and linear Stage A lattices conservatively.

USAGE
  python 06_analyze.py --config config.yaml --chid chr1_5
"""
import argparse
import csv
import json
import os
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

import epistasis as ep


def plot_robustness(result, ax):
    profile = {int(k): np.asarray(values)
               for k, values in result["robustness_profile"].items()}
    ks = sorted(profile)
    deltas = [profile[k] - result["wt"] for k in ks]
    violin = [(k, values) for k, values in zip(ks, deltas)
              if len(values) > 1 and np.ptp(values) > 0]
    if violin:
        parts = ax.violinplot([values for _, values in violin],
                              positions=[k for k, _ in violin],
                              showextrema=False, widths=0.75)
        for body in parts["bodies"]:
            body.set_alpha(0.25)
    rng = np.random.default_rng(0)
    for k, values in zip(ks, deltas):
        ax.scatter(np.full(len(values), k) + rng.uniform(-0.13, 0.13, len(values)),
                   values, s=10, alpha=0.6, color="#333", zorder=3)
    ax.axhspan(-result["noise_floor"], result["noise_floor"],
               color="grey", alpha=0.18, label="noise floor")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("enhancer bins knocked out (k)")
    scale = "log2" if result["null"] == "log" else "linear"
    ax.set_ylabel(f"delta {scale} expression")
    ax.set_title(f"{result['null']} null: robustness profile", fontsize=9)
    ax.legend(fontsize=7)


def plot_spectrum(result, ax):
    spectrum = result["epistasis_spectrum"][1:]
    ax.bar(range(1, len(spectrum) + 1), spectrum, color="#4C72B0")
    ax.set_xlabel("interaction order")
    ax.set_ylabel("fraction of interaction energy")
    ax.set_title(f"{result['null']} null: epistasis", fontsize=9)


def plot_pairwise(result, ax):
    ids = result["ids"]
    matrix = np.zeros((len(ids), len(ids)))
    for row in result["pairwise"]:
        i, j = ids.index(row["a"]), ids.index(row["b"])
        matrix[i, j] = matrix[j, i] = row["omega"]
    bound = np.abs(matrix).max() or 1.0
    image = ax.imshow(matrix, cmap="RdBu_r", vmin=-bound, vmax=bound)
    labels = [name.split("-")[-1] for name in ids]
    ax.set_xticks(range(len(ids)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(ids)), labels, fontsize=7)
    ax.set_title(f"{result['null']} null: pairwise omega\n"
                 "blue buffering; red masking", fontsize=9)
    plt.colorbar(image, ax=ax, fraction=0.046)


def plot_decoupling(expression, contact, ax):
    keys = sorted((set(expression["y"]) & set(contact["y"])) - {"WT"})
    contact_delta = np.asarray([contact["y"][key] - contact["wt"] for key in keys])
    expr_delta = np.asarray([expression["y"][key] - expression["wt"] for key in keys])
    ax.scatter(contact_delta, expr_delta, s=16, alpha=0.6, color="#C44E52")
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("delta native-scale contact")
    scale = "log2" if expression["null"] == "log" else "linear"
    ax.set_ylabel(f"delta {scale} expression")
    ax.set_title("structure-function decoupling\ncontact is secondary", fontsize=9)


def null_evidence(result):
    """Apply one null's evidence rules without forcing a binary verdict."""
    profile = {int(k): np.asarray(values)
               for k, values in result["robustness_profile"].items()}
    k1_spread = float(np.std(profile[1]))
    noise = float(result["noise_floor"])
    tolerance = max(noise, 1e-9)
    singleton = {name: float(result["omega"][name]) for name in result["ids"]}
    keystone_id = max(singleton, key=lambda name: abs(singleton[name]))
    buffering_pairs = [
        [row["a"], row["b"]] for row in result["pairwise"]
        if row["omega"] < -tolerance
    ]

    scaffold = (k1_spread > noise and
                np.isfinite(result["keystone_score"]) and
                result["keystone_score"] > 0.5)
    flexible = k1_spread <= noise and bool(buffering_pairs)
    call = "Scaffold" if scaffold else "Flexible" if flexible else "inconclusive"
    return {
        "call": call,
        "k1_spread": k1_spread,
        "noise_floor": noise,
        "keystone_score": float(result["keystone_score"]),
        "keystone_id": keystone_id,
        "buffering_pairs": buffering_pairs,
        "higher_order_energy": float(sum(result["epistasis_spectrum"][2:])),
    }


def consensus_verdict(log_evidence, linear_evidence):
    calls = (log_evidence["call"], linear_evidence["call"])
    if calls == ("Scaffold", "Scaffold"):
        if log_evidence["keystone_id"] == linear_evidence["keystone_id"]:
            return "Scaffold-supported"
        return "null-sensitive"
    if calls == ("Flexible", "Flexible"):
        return "Flexible-supported"
    if calls == ("inconclusive", "inconclusive"):
        return "inconclusive"
    return "null-sensitive"


def as_bool(value):
    return str(value).strip().lower() in {"1", "true", "t", "yes"}


def read_unit_validation(path, min_tf_drop):
    """Collect the Stage 4 buffering and TF-validation flags."""
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    units = []
    for row in rows:
        if not as_bool(row.get("confirmed", False)):
            continue
        tf_drop = float(row.get("tf_drop", 0.0))
        tf_validated = (as_bool(row["tf_validated"])
                        if "tf_validated" in row else tf_drop >= min_tf_drop)
        units.append({
            "bin_name": row["bin_name"],
            "chrom": row["chrom"],
            "start": int(row["start"]),
            "end": int(row["end"]),
            "buffered": as_bool(row.get("buffered", False)),
            "tf": row.get("tf", ""),
            "tf_track": row.get("tf_track", ""),
            "tf_drop": tf_drop,
            "tf_validated": tf_validated,
        })
    return {
        "confirmed_units": len(units),
        "buffered_units": sum(unit["buffered"] for unit in units),
        "tf_validated_units": sum(unit["tf_validated"] for unit in units),
        "tf_unvalidated_units": sum(not unit["tf_validated"] for unit in units),
        "units": units,
    }


def contact_summary(contact, expression_results):
    if contact is None:
        return {"available": False, "required_for_pilot": False}
    keys = sorted(set(contact["y"]) - {"WT"})
    delta = np.asarray([contact["y"][key] - contact["wt"] for key in keys])
    summary = {
        "available": True,
        "required_for_pilot": False,
        "noise_floor": float(contact["noise_floor"]),
        "max_abs_delta": float(np.max(np.abs(delta))) if len(delta) else 0.0,
    }
    summary["flat_within_noise"] = summary["max_abs_delta"] <= summary["noise_floor"]
    correlations = {}
    for null, expression in expression_results.items():
        shared = sorted((set(expression["y"]) & set(contact["y"])) - {"WT"})
        x = np.asarray([contact["y"][key] - contact["wt"] for key in shared])
        y = np.asarray([expression["y"][key] - expression["wt"] for key in shared])
        correlations[null] = (float(np.corrcoef(x, y)[0, 1])
                              if len(shared) > 1 and np.std(x) > 0 and np.std(y) > 0
                              else None)
    summary["expression_correlation"] = correlations
    return summary


def load_json(path):
    with open(path) as handle:
        return json.load(handle)


def validate_derived_null(result, raw, eps):
    """Confirm a saved null is exactly derivable from the shared raw values."""
    for key, raw_values in raw["replicates"].items():
        values = np.asarray(raw_values, dtype=float)
        if result["null"] == "log":
            if np.any(values + eps <= 0):
                raise ValueError("raw expression is invalid for log2 transformation")
            values = np.log2(values + eps)
        expected_mean = float(np.mean(values))
        expected_sd = float(np.std(values))
        if not np.isclose(result["y"][key], expected_mean) or \
                not np.isclose(result["sd"][key], expected_sd):
            raise ValueError(f"{result['null']} null was not derived from raw subset {key}")


def validate_lattice_analysis(result):
    """Recompute every field that determines the biological verdict."""
    ids = result["ids"]
    y = {
        frozenset() if key == "WT" else frozenset(key.split("|")): value
        for key, value in result["y"].items()
    }
    omega = ep.decompose(y, ids)
    profile = ep.robustness_profile(y, ids)
    spectrum = ep.epistasis_spectrum(omega, ids)
    keystone = ep.keystone_score(omega, ids)
    if not np.isfinite(keystone):
        keystone = 0.0
    positive_sd = [result["sd"][key] for key in result["sd"]
                   if key != "WT" and result["sd"][key] > 0]
    noise = float(np.median(positive_sd)) if positive_sd else 0.0
    pairs = ep.pairwise_table(omega, ids, noise_floor=noise)

    saved_omega = {
        frozenset() if key == "WT" else frozenset(key.split("|")): value
        for key, value in result["omega"].items()
    }
    saved_profile = {int(key): np.asarray(values)
                     for key, values in result["robustness_profile"].items()}
    if (set(saved_omega) != set(omega) or
            any(not np.isclose(saved_omega[key], value)
                for key, value in omega.items()) or
            set(saved_profile) != set(profile) or
            any(not np.allclose(saved_profile[key], values)
                for key, values in profile.items()) or
            not np.allclose(result["epistasis_spectrum"], spectrum) or
            not np.isclose(result["keystone_score"], keystone) or
            not np.isclose(result["noise_floor"], noise) or
            not np.isclose(result["wt"], result["y"]["WT"]) or
            result["pairwise"] != pairs):
        raise ValueError(f"{result['null']} lattice analysis is inconsistent with y")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--chid", required=True)
    args = parser.parse_args()

    with open(args.config) as handle:
        cfg = yaml.safe_load(handle)
    directory = os.path.join(cfg["run"]["out_dir"], args.chid)
    target = load_json(os.path.join(directory, "target.json"))
    tile_screen = load_json(os.path.join(directory, "tile_screen.json"))
    controls = load_json(os.path.join(directory, "controls.json"))
    if target.get("chid") != args.chid or not target.get("pilot_eligible", False):
        raise SystemExit("target-assignment gates failed; stop this hub")
    expected_gene = target["target"]["gene_id"]
    if (tile_screen.get("chid") != args.chid or
            tile_screen.get("target_gene_id") != expected_gene or
            tile_screen.get("stage_passed") is not True):
        raise SystemExit("tile-screen gates failed; stop this hub")
    if (controls.get("chid") != args.chid or
            controls.get("target_gene_id") != expected_gene or
            not controls.get("passed", False)):
        raise SystemExit("specificity controls failed; stop this hub")
    log_result = load_json(os.path.join(directory, "stage_a_expr_log.json"))
    linear_result = load_json(os.path.join(directory, "stage_a_expr_linear.json"))
    raw = load_json(os.path.join(directory, "stage_a_expr_raw.json"))
    if (log_result.get("readout") != "expr" or
            linear_result.get("readout") != "expr" or
            raw.get("readout") != "expr" or
            log_result.get("null") != "log" or
            linear_result.get("null") != "linear" or
            raw.get("scale") != "raw_linear"):
        raise ValueError("expression Stage A files have unexpected scales")
    for artifact in (raw, log_result, linear_result):
        if (artifact.get("chid") != args.chid or
                artifact.get("target_gene_id") != expected_gene):
            raise ValueError("Stage A expression output does not match target.json")

    # Both nulls must describe the exact raw run and complete subset lattice.
    expected_source = "stage_a_expr_raw.json"
    if log_result.get("source_raw") != expected_source or \
            linear_result.get("source_raw") != expected_source:
        raise ValueError("expression nulls do not identify the same raw Stage A run")
    for result in (log_result, linear_result):
        if (result["ids"] != raw["ids"] or
                result["n_shuffle"] != raw["n_shuffle"] or
                result["seed"] != raw["seed"] or
                set(result["y"]) != set(raw["replicates"])):
            raise ValueError("expression null output does not match raw Stage A data")
        validate_derived_null(result, raw, cfg["readout"]["eps"])
        validate_lattice_analysis(result)
    expected_keys = {"WT"}
    for size in range(1, len(raw["ids"]) + 1):
        expected_keys.update("|".join(group)
                             for group in combinations(raw["ids"], size))
    if set(raw["replicates"]) != expected_keys:
        raise ValueError(f"incomplete Stage A lattice: found {len(raw['replicates'])}, "
                         f"expected {len(expected_keys)}")

    contact_path = os.path.join(directory, "stage_a_contact.json")
    contact = load_json(contact_path) if os.path.exists(contact_path) else None
    if contact and (contact.get("readout") != "contact" or
                    contact.get("null") != "native"):
        raise ValueError("contact Stage A output is not on the native model scale")
    if contact and (contact.get("chid") != args.chid or
                    contact.get("target_gene_id") != expected_gene):
        raise ValueError("Stage A contact output does not match target.json")
    if contact and contact["ids"] != log_result["ids"]:
        raise ValueError("expression and contact lattices contain different enhancer bins")
    if contact and (contact["seed"] != log_result["seed"] or
                    contact["n_shuffle"] != log_result["n_shuffle"]):
        raise ValueError("expression and contact must use the same seed and replicates")
    if contact and set(contact["y"]) != expected_keys:
        raise ValueError("contact Stage A lattice is incomplete")

    evidence = {
        "log": null_evidence(log_result),
        "linear": null_evidence(linear_result),
    }
    verdict = consensus_verdict(evidence["log"], evidence["linear"])
    evidence_strength = "weak" if len(log_result["ids"]) == 2 else "standard"
    validation = read_unit_validation(
        os.path.join(directory, "units.tsv"), cfg["units"]["min_tf_drop"])
    contact_metrics = contact_summary(
        contact, {"log": log_result, "linear": linear_result})

    columns = 4 if contact else 3
    figure, axes = plt.subplots(2, columns, figsize=(5.0 * columns, 8.8),
                                squeeze=False)
    for row, result in enumerate((log_result, linear_result)):
        plot_robustness(result, axes[row, 0])
        plot_spectrum(result, axes[row, 1])
        plot_pairwise(result, axes[row, 2])
        if contact:
            plot_decoupling(result, contact, axes[row, 3])
    figure.suptitle(f"{args.chid} -> {log_result['target_gene']} | {verdict}", y=1.01)
    figure.tight_layout()
    figure_path = os.path.join(directory, "stage_a_figure.png")
    figure.savefig(figure_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    summary = {
        "chid": args.chid,
        "target_gene": log_result["target_gene"],
        "target_gene_id": log_result.get("target_gene_id"),
        "target_strand": log_result["target_strand"],
        "enhancer_bins": log_result["ids"],
        "verdict": verdict,
        "evidence_strength": evidence_strength,
        "null_evidence": evidence,
        "effect_distributions": {
            "log": log_result["robustness_profile"],
            "linear": linear_result["robustness_profile"],
        },
        "pairwise_epistasis": {
            "log": log_result["pairwise"],
            "linear": linear_result["pairwise"],
        },
        "higher_order_epistasis": {
            "log": {key: value for key, value in log_result["omega"].items()
                    if key.count("|") >= 2},
            "linear": {key: value for key, value in linear_result["omega"].items()
                       if key.count("|") >= 2},
        },
        "unit_validation": validation,
        "target_assignment_gates": target["gates"],
        "target_assignment_diagnostics": target.get("diagnostics", {}),
        "promoter_tile_gate": tile_screen,
        "specificity_controls": controls,
        "contact": contact_metrics,
        "engineering_success": contact is not None,
        "engineering_status": ("complete" if contact is not None
                               else "expression_complete_contact_pending"),
        "figure": os.path.basename(figure_path),
    }
    summary_path = os.path.join(directory, "pilot_summary.json")
    with open(summary_path, "w") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)

    print(f"\n=== {args.chid} -> {log_result['target_gene']} ===")
    for null in ("log", "linear"):
        item = evidence[null]
        print(f"{null:>6} null : {item['call']:<12} "
              f"k1_sd={item['k1_spread']:.3f} noise={item['noise_floor']:.3f} "
              f"keystone={item['keystone_id']} ({item['keystone_score']:.3f})")
    print(f"consensus : {verdict} ({evidence_strength} evidence)")
    print(f"units     : {validation['confirmed_units']} confirmed; "
          f"{validation['buffered_units']} buffered; "
          f"{validation['tf_unvalidated_units']} without TF-track validation")
    if contact:
        tag = "flat within noise" if contact_metrics["flat_within_noise"] else "responsive"
        print(f"contact   : {tag} (secondary; does not determine pilot success)")
    else:
        print("contact   : not run yet (secondary; expression result remains valid)")
    print(f"\n-> {summary_path}")
    print(f"-> {figure_path}")


if __name__ == "__main__":
    main()
