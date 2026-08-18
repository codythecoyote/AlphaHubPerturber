#!/usr/bin/env python
"""Portable export, single-hub, and cohort runner for the hub pipeline.

Public interface:
  python pipeline.py export --config config.yaml
  python pipeline.py run --config config.yaml --chid chr2_150 [--resume] [--gates-only]
  python pipeline.py cohort --config config.yaml [--resume]
"""
import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import gzip
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

import yaml


TARGET_FAILURES = {
    "no_candidate_genes",
    "multiple_tss_bins",
    "tss_window_outside_chromosome",
    "hub_outside_tss_window",
    "gene_body_outside_tss_window",
    "no_expressed_candidate",
    "no_hub_responsive_candidate",
    "ambiguous_same_bin_target",
}
STRUCTURAL_ANNOTATION_REASONS = (
    "no_candidate_genes",
    "multiple_tss_bins",
    "tss_window_outside_chromosome",
    "hub_outside_tss_window",
    "gene_body_outside_tss_window",
)
REFINEMENT_STATUS_REASONS = {
    "indeterminate": {
        "no_gradient_candidates",
        "non_motif_attribution_widths",
        "malformed_gradient_shape",
        "nonfinite_gradient",
    },
    "structural_failure": {
        "shifted_controls_unavailable",
        "distance_matched_controls_unavailable",
    },
    "biological_failure": {
        "insufficient_confirmed_enhancer_bins",
        "shifted_control_failed",
        "distance_matched_control_failed",
    },
    "passed": {"all_stage04_gates_passed"},
}
CANDIDATE_FIELDS = [
    "chid", "bin_name", "bin_start", "bin_end", "gene_id", "gene_name",
    "gene_type", "chrom", "gene_start", "gene_end", "strand", "tss",
]
COHORT_OUTCOME_FIELDS = [
    "chid", "category", "failed_stage", "reasons", "target_gene_id",
    "target_gene_name", "runtime_seconds",
]
COHORT_TERMINAL_CATEGORIES = {
    "structural_ineligible", "biological_failure", "passed",
}


class ArtifactError(RuntimeError):
    """A saved stage artifact is missing, malformed, or inconsistent."""


class PipelineInterrupted(RuntimeError):
    """The user or scheduler interrupted an active child process."""


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_json(path):
    def reject_constant(value):
        raise ValueError(f"non-finite JSON value: {value}")

    with open(path) as handle:
        return json.load(handle, parse_constant=reject_constant)


def atomic_json(path, value):
    path = Path(path)
    temp = Path(str(path) + ".tmp")
    with open(temp, "w") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
    os.replace(temp, path)


def atomic_yaml(path, value):
    path = Path(path)
    temp = Path(str(path) + ".tmp")
    with open(temp, "w") as handle:
        yaml.safe_dump(value, handle, sort_keys=False)
    os.replace(temp, path)


def atomic_tsv(path, fieldnames, rows):
    path = Path(path)
    temp = Path(str(path) + ".tmp")
    with open(temp, "w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def resolve_path(config_dir, value):
    if value is None:
        return None
    path = Path(os.path.expandvars(os.path.expanduser(str(value))))
    if not path.is_absolute():
        path = config_dir / path
    return str(path.resolve())


def load_config(path):
    """Load YAML and make every filesystem path independent of the shell cwd."""
    config_path = Path(path).resolve()
    with open(config_path) as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError("configuration must be a YAML mapping")

    required_sections = {
        "data", "genome", "model", "readout", "assign", "units", "run", "pilot"
    }
    missing = sorted(required_sections - set(cfg))
    if missing:
        raise ValueError(f"configuration is missing sections: {missing}")

    base = config_path.parent
    for section, key in (
            ("data", "annotation_rdata"),
            ("genome", "fasta"),
            ("genome", "gtf"),
            ("genome", "atac_bed"),
            ("model", "checkpoint"),
            ("run", "out_dir")):
        if key not in cfg[section]:
            raise ValueError(f"configuration is missing {section}.{key}")
        cfg[section][key] = resolve_path(base, cfg[section][key])

    integer_fields = (
        ("data", "max_span_bp"), ("model", "seq_len"),
        ("readout", "contact_bin"), ("assign", "n_shuffle"),
        ("units", "n_shuffle_screen"), ("units", "n_shuffle_confirm"),
        ("run", "n_shuffle"), ("run", "seed"),
        ("pilot", "min_confirmed_enhancer_bins"),
    )
    for section, key in integer_fields:
        value = cfg[section][key]
        try:
            parsed = int(value)
            if isinstance(value, bool) or float(value) != parsed:
                raise ValueError
        except (TypeError, ValueError) as error:
            raise ValueError(f"{section}.{key} must be an integer") from error
        cfg[section][key] = parsed
    cfg["readout"]["eps"] = float(cfg["readout"]["eps"])

    if cfg["genome"]["assembly"] != "hg38" or cfg["genome"]["coord_base"] != 0:
        raise ValueError("this pipeline requires hg38, 0-based half-open coordinates")
    expected = {
        ("model", "version"): "all_folds",
        ("model", "seq_len"): 1048576,
        ("model", "ontology"): "EFO:0002784",
        ("model", "organism"): "HOMO_SAPIENS",
        ("readout", "rna_track"): "RNA_SEQ",
        ("readout", "rna_assay"): "total RNA-seq",
        ("readout", "contact_track"): "CONTACT_MAPS",
        ("readout", "contact_bin"): 2048,
        ("readout", "tf_track"): "CHIP_TF",
        ("readout", "null"): "log",
        ("units", "attribution_method"): "grad",
    }
    for (section, key), value in expected.items():
        if cfg[section].get(key) != value:
            raise ValueError(f"supported pipeline requires {section}.{key}: {value}")
    if cfg["data"]["max_span_bp"] < 1:
        raise ValueError("data.max_span_bp must be positive")
    if cfg["run"]["n_shuffle"] != 10:
        raise ValueError("supported final lattice requires run.n_shuffle: 10")
    if cfg["run"]["seed"] < 0:
        raise ValueError("run.seed must be non-negative")
    for section, key in (
            ("assign", "n_shuffle"),
            ("units", "n_shuffle_screen"),
            ("units", "n_shuffle_confirm")):
        if cfg[section][key] < 2:
            raise ValueError(f"{section}.{key} must use replicated shuffles")
    if not math.isfinite(cfg["readout"]["eps"]) or cfg["readout"]["eps"] <= 0:
        raise ValueError("readout.eps must be positive")
    if cfg["pilot"]["min_confirmed_enhancer_bins"] < 2:
        raise ValueError("at least two confirmed enhancer bins are required")
    return cfg, config_path


def source_revision(repo_root, ignored_paths=()):
    """Record Git identity without hashing inputs or outputs."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, check=True,
            capture_output=True, text=True).stdout.strip()
        status_command = ["git", "status", "--porcelain", "--", "."]
        for path in ignored_paths:
            try:
                relative = Path(path).resolve().relative_to(Path(repo_root).resolve())
            except ValueError:
                continue
            status_command.append(f":(exclude){relative.as_posix()}")
        status = subprocess.run(
            status_command,
            cwd=repo_root, check=True, capture_output=True, text=True).stdout
        return {"commit": commit, "dirty": bool(status.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def require_reproducible_source(repo_root, ignored_paths=()):
    revision = source_revision(repo_root, ignored_paths)
    if revision["commit"] is None or revision["dirty"] is None:
        print(
            "[provenance] WARNING: no Git revision is available; "
            "the run will record null source provenance",
            file=sys.stderr,
        )
    elif revision["dirty"] is True:
        print(
            "[provenance] WARNING: the source checkout has uncommitted changes",
            file=sys.stderr,
        )
    return revision


def validate_output_root(repo_root, out_root):
    repo_root = Path(repo_root).resolve()
    out_root = Path(out_root).resolve()
    if out_root == repo_root or out_root in repo_root.parents:
        raise ValueError("run.out_dir cannot be the repository or its parent")
    try:
        relative = out_root.relative_to(repo_root)
    except ValueError:
        return out_root
    if not relative.parts or relative.parts[0] not in {"results", "reproductions"}:
        raise ValueError(
            "inside the checkout, run.out_dir must be under results/ or reproductions/")
    try:
        tracked = subprocess.run(
            ["git", "ls-files", "--", relative.as_posix()], cwd=repo_root,
            check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        tracked = ""
    if tracked:
        raise ValueError("run.out_dir contains tracked repository files")
    return out_root


def read_tsv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def parse_bool(value):
    token = str(value).strip().lower()
    if token in {"1", "true", "t", "yes"}:
        return True
    if token in {"0", "false", "f", "no"}:
        return False
    raise ValueError(f"malformed boolean: {value!r}")


def validate_export(out_root):
    bins_path = Path(out_root) / "hubs_bins.tsv"
    summary_path = Path(out_root) / "hubs_summary.tsv"
    bins = read_tsv(bins_path)
    summaries = read_tsv(summary_path)
    bin_fields = {"chrom", "start", "end", "chid", "name", "cardinality", "category"}
    summary_fields = {
        "chid", "chrom", "hub_start", "hub_end", "span", "n_bins",
        "cardinality", "cardinality_ok", "category", "confidence", "fdr_rep1",
        "est_rep1", "fdr_rep2", "est_rep2",
    }
    if not bins or not bin_fields.issubset(bins[0]):
        raise ArtifactError("hubs_bins.tsv is empty or malformed")
    if not summaries or not summary_fields.issubset(summaries[0]):
        raise ArtifactError("hubs_summary.tsv is empty or malformed")
    if any(row["category"] != "Synergistic" for row in bins + summaries):
        raise ArtifactError("export contains a non-Synergistic row")
    bin_ids = {row["chid"] for row in bins}
    summary_ids = {row["chid"] for row in summaries}
    if bin_ids != summary_ids or len(summary_ids) != len(summaries):
        raise ArtifactError("hub IDs disagree between exported tables")

    counts = {}
    cardinalities = {}
    chromosomes = {}
    bounds = {}
    names = set()
    try:
        for row in bins:
            start, end = int(row["start"]), int(row["end"])
            cardinality = int(row["cardinality"])
            if start < 0 or end <= start or cardinality < 1 or not row["name"]:
                raise ValueError
            if row["name"] in names:
                raise ArtifactError(f"duplicate exported bin name: {row['name']}")
            names.add(row["name"])
            counts[row["chid"]] = counts.get(row["chid"], 0) + 1
            cardinalities.setdefault(row["chid"], set()).add(cardinality)
            chromosomes.setdefault(row["chid"], set()).add(row["chrom"])
            if row["chid"] not in bounds:
                bounds[row["chid"]] = [start, end]
            else:
                bounds[row["chid"]][0] = min(bounds[row["chid"]][0], start)
                bounds[row["chid"]][1] = max(bounds[row["chid"]][1], end)

        for row in summaries:
            chid = row["chid"]
            n_bins = int(row["n_bins"])
            cardinality = int(row["cardinality"])
            hub_start, hub_end, span = (
                int(row["hub_start"]), int(row["hub_end"]), int(row["span"]))
            if (n_bins != counts[chid] or len(cardinalities[chid]) != 1 or
                    chromosomes[chid] != {row["chrom"]} or
                    cardinality not in cardinalities[chid] or
                    [hub_start, hub_end] != bounds[chid] or
                    span != hub_end - hub_start or
                    parse_bool(row["cardinality_ok"]) != (n_bins == cardinality)):
                raise ArtifactError(f"membership summary is inconsistent for {chid}")
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactError("export contains malformed coordinates or counts") from error
    return bins, summaries


def export_identity(cfg, revision, interval_count, hub_count):
    return {
        "schema_version": 1,
        "status": "complete",
        "annotation_rdata": cfg["data"]["annotation_rdata"],
        "max_span_bp": int(cfg["data"]["max_span_bp"]),
        "out_dir": cfg["run"]["out_dir"],
        "assembly": cfg["genome"]["assembly"],
        "coord_base": int(cfg["genome"]["coord_base"]),
        "source_revision": revision,
        "synergistic_intervals": int(interval_count),
        "synergistic_hubs": int(hub_count),
    }


def find_rscript():
    sibling = Path(sys.executable).with_name("Rscript")
    if sibling.is_file() and os.access(sibling, os.X_OK):
        return str(sibling)
    found = shutil.which("Rscript")
    if found:
        return found
    raise RuntimeError("Rscript is not available in the active environment")


def require_idle_h100(env):
    """Fail before JAX can fall back to CPU or collide with another GPU process."""
    visible = env.get("CUDA_VISIBLE_DEVICES", "").strip()
    tokens = [token.strip() for token in visible.split(",") if token.strip()]
    if len(tokens) != 1 or tokens[0] in {"-1", "NoDevFiles"}:
        raise RuntimeError(
            "exactly one allocated GPU must be visible in CUDA_VISIBLE_DEVICES")
    try:
        query = subprocess.run([
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ], check=True, capture_output=True, text=True, env=env)
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("nvidia-smi cannot see the allocated GPU") from error

    rows = [next(csv.reader([line]), [])
            for line in query.stdout.splitlines() if line.strip()]
    token = tokens[0]
    if token.isdigit():
        matches = [row for row in rows if len(row) == 5 and row[0].strip() == token]
    else:
        matches = [row for row in rows if len(row) == 5 and
                   row[1].strip().startswith(token)]
    if len(matches) != 1:
        raise RuntimeError(
            f"CUDA_VISIBLE_DEVICES={visible!r} does not resolve to one GPU")
    index, uuid, name, used, total = (value.strip() for value in matches[0])
    try:
        used_mib, total_mib = int(used), int(total)
    except ValueError as error:
        raise RuntimeError("nvidia-smi returned malformed memory values") from error
    if "H100" not in name.upper() or total_mib < 80_000:
        raise RuntimeError(f"the supported run requires an H100 80 GB; found {name}")
    if used_mib > 1024:
        raise RuntimeError(
            f"GPU {index} is not idle ({used_mib} MiB already allocated)")

    try:
        apps = subprocess.run([
            "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ], check=True, capture_output=True, text=True, env=env).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("could not inspect GPU compute processes") from error
    conflicts = []
    for line in apps.splitlines():
        row = next(csv.reader([line]), [])
        if len(row) >= 2 and row[0].strip() == uuid:
            conflicts.append(row[1].strip())
    if conflicts:
        raise RuntimeError(
            f"GPU {index} already has compute process(es): {', '.join(conflicts)}")
    print(f"[gpu] {name}, {used_mib}/{total_mib} MiB used, no compute processes")


def run_export(cfg, repo_root):
    out_root = validate_output_root(repo_root, cfg["run"]["out_dir"])
    revision = require_reproducible_source(repo_root, [out_root])
    rdata = Path(cfg["data"]["annotation_rdata"])
    if not rdata.is_file():
        raise FileNotFoundError(f"annotation RData not found: {rdata}")

    bins_path = out_root / "hubs_bins.tsv"
    summary_path = out_root / "hubs_summary.tsv"
    record_path = out_root / "export_summary.json"
    out_root.mkdir(parents=True, exist_ok=True)
    lock_handle = open(out_root / "export.lock", "w")
    try:
        try:
            fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another hub export is running") from error

        present = [path.exists() for path in (bins_path, summary_path, record_path)]
        if any(present):
            if not all(present):
                raise ArtifactError(
                    "partial export exists; choose a new run.out_dir rather than overwrite it")
            bins, summaries = validate_export(out_root)
            expected = export_identity(cfg, revision, len(bins), len(summaries))
            saved = load_json(record_path)
            if saved != expected:
                raise ArtifactError(
                    "existing export does not match this config/source; choose a new run.out_dir")
            print(f"[export] already complete: {out_root}")
            return 0
        unrelated = [path for path in out_root.iterdir()
                     if path.name != "export.lock"]
        if unrelated:
            raise ArtifactError(
                "run.out_dir is not empty; choose a new directory for this export")

        command = [
            find_rscript(), str(repo_root / "00_export_hubs.R"),
            "--rdata", str(rdata),
            "--outdir", str(out_root),
            "--max_span", str(int(cfg["data"]["max_span_bp"])),
        ]
        print(f"[export] {' '.join(command)}", flush=True)
        proc = subprocess.Popen(command, cwd=repo_root, start_new_session=True)
        try:
            return_code = proc.wait()
        except KeyboardInterrupt:
            stop_process(proc)
            raise
        require_clean_exit(return_code, "export")
        bins, summaries = validate_export(out_root)
        expected = export_identity(cfg, revision, len(bins), len(summaries))
        atomic_json(record_path, expected)
        print(f"[export] complete: {len(bins)} intervals across "
              f"{len(summaries)} hubs -> {out_root}")
        return 0
    finally:
        lock_handle.close()


def hub_preflight(summary_row, bins):
    """Return whether one exported hub is safe to analyze and a reason if not."""
    reasons = hub_preflight_reasons(summary_row, bins)
    return not reasons, reasons[0] if reasons else ""


def hub_preflight_reasons(summary_row, bins):
    """Return every structural membership/cardinality reason in stable order."""
    reasons = []
    if not parse_bool(summary_row.get("cardinality_ok")):
        reasons.append("cardinality_mismatch")
    if int(summary_row.get("n_bins", -1)) != len(bins):
        reasons.append("summary_membership_mismatch")
    if len(bins) < 3:
        reasons.append("fewer_than_3_bins")
    if len(bins) > 13:
        reasons.append("more_than_13_bins")
    return reasons


def parse_gencode_genes(path, biotypes):
    """Parse eligible gene records once for cohort-wide static classification."""
    attribute = lambda text, key: (  # noqa: E731 - mirrors stage 01 exactly
        re.search(rf'{key} "([^"]+)"', text) or [None, None])[1]
    opener = gzip.open if str(path).endswith(".gz") else open
    genes = defaultdict(list)
    with opener(path, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9 or fields[2] != "gene":
                continue
            gene_type = attribute(fields[8], "gene_type")
            if biotypes and gene_type not in biotypes:
                continue
            try:
                start, end, strand = int(fields[3]) - 1, int(fields[4]), fields[6]
            except ValueError as error:
                raise ArtifactError("GTF contains malformed gene coordinates") from error
            gene_id = attribute(fields[8], "gene_id")
            gene_name = attribute(fields[8], "gene_name")
            if (start < 0 or end <= start or strand not in {"+", "-"} or
                    not gene_id or not gene_name):
                raise ArtifactError("GTF contains an invalid eligible gene record")
            genes[fields[0]].append({
                "gene_id": gene_id,
                "gene_name": gene_name,
                "gene_type": gene_type,
                "chrom": fields[0],
                "start": start,
                "end": end,
                "strand": strand,
                "tss": start if strand == "+" else end - 1,
            })
    return genes


def read_chromosome_lengths(fai_path):
    lengths = {}
    with open(fai_path) as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 2:
                raise ArtifactError("FASTA index contains a malformed row")
            try:
                length = int(fields[1])
            except ValueError as error:
                raise ArtifactError("FASTA index contains a malformed length") from error
            if not fields[0] or length < 1 or fields[0] in lengths:
                raise ArtifactError("FASTA index contains an invalid chromosome")
            lengths[fields[0]] = length
    if not lengths:
        raise ArtifactError("FASTA index is empty")
    return lengths


def enumerate_candidates(chid, hub_bins, genes_by_chrom):
    """Mirror Stage 01 without reparsing GENCODE for every cohort hub."""
    rows = []
    chromosome_genes = genes_by_chrom.get(hub_bins[0]["chrom"], [])
    for bin_row in hub_bins:
        for gene in chromosome_genes:
            if bin_row["start"] <= gene["tss"] < bin_row["end"]:
                rows.append({
                    "chid": chid,
                    "bin_name": bin_row["name"],
                    "bin_start": bin_row["start"],
                    "bin_end": bin_row["end"],
                    "gene_id": gene["gene_id"],
                    "gene_name": gene["gene_name"],
                    "gene_type": gene["gene_type"],
                    "chrom": gene["chrom"],
                    "gene_start": gene["start"],
                    "gene_end": gene["end"],
                    "strand": gene["strand"],
                    "tss": gene["tss"],
                })
    return rows


def static_hub_census(cfg, bins, summaries):
    """Partition exported hubs before loading AlphaGenome.

    Returns outcome rows for every hub plus Stage-01-equivalent candidate rows
    for the model queue. Geometry deliberately mirrors Stage 02's conservative
    all-candidate pre-inference checks.
    """
    genes = parse_gencode_genes(
        cfg["genome"]["gtf"], set(cfg["genome"].get("biotypes", [])))
    chromosome_lengths = read_chromosome_lengths(cfg["genome"]["fasta"] + ".fai")
    bins_by_id = defaultdict(list)
    for row in bins:
        bins_by_id[row["chid"]].append({
            "name": row["name"],
            "chrom": row["chrom"],
            "start": int(row["start"]),
            "end": int(row["end"]),
        })
    for rows in bins_by_id.values():
        rows.sort(key=lambda row: row["start"])

    outcomes = {}
    queued_candidates = {}
    sequence_length = int(cfg["model"]["seq_len"])
    for summary in sorted(summaries, key=lambda row: row["chid"]):
        chid = summary["chid"]
        hub_bins = bins_by_id[chid]
        reasons = hub_preflight_reasons(summary, hub_bins)
        failed_stage = "preflight" if reasons else ""
        candidates = []
        if not reasons:
            candidates = enumerate_candidates(chid, hub_bins, genes)
            if not candidates:
                reasons.append("no_candidate_genes")
                failed_stage = "01"
            else:
                anchors = {row["bin_name"] for row in candidates}
                if len(anchors) != 1:
                    reasons.append("multiple_tss_bins")
                chromosome_failure = False
                hub_failure = False
                gene_failure = False
                chromosome = hub_bins[0]["chrom"]
                if chromosome not in chromosome_lengths:
                    raise ArtifactError(
                        f"FASTA index lacks exported chromosome {chromosome}")
                for candidate in candidates:
                    window_start = candidate["tss"] - sequence_length // 2
                    window_end = window_start + sequence_length
                    if (window_start < 0 or
                            window_end > chromosome_lengths[chromosome]):
                        chromosome_failure = True
                        # Stage 02 cannot perform containment checks without a window.
                        continue
                    if any(bin_row["start"] < window_start or
                           bin_row["end"] > window_end for bin_row in hub_bins):
                        hub_failure = True
                    if (candidate["gene_start"] < window_start or
                            candidate["gene_end"] > window_end):
                        gene_failure = True
                if chromosome_failure:
                    reasons.append("tss_window_outside_chromosome")
                if hub_failure:
                    reasons.append("hub_outside_tss_window")
                if gene_failure:
                    reasons.append("gene_body_outside_tss_window")
                if reasons:
                    failed_stage = "02"

        if reasons:
            outcomes[chid] = cohort_outcome(
                chid, "structural_ineligible", failed_stage, reasons)
        else:
            outcomes[chid] = cohort_outcome(chid, "pending", "", [])
            queued_candidates[chid] = candidates
    return outcomes, queued_candidates


def cohort_outcome(chid, category, failed_stage, reasons,
                   target_gene_id="", target_gene_name="", runtime_seconds=0.0):
    if isinstance(reasons, str):
        reasons = [reasons] if reasons else []
    return {
        "chid": chid,
        "category": category,
        "failed_stage": failed_stage,
        "reasons": ",".join(reasons),
        "target_gene_id": target_gene_id or "",
        "target_gene_name": target_gene_name or "",
        "runtime_seconds": f"{float(runtime_seconds):.3f}",
    }


def cohort_category_counts(outcomes):
    counts = Counter(row["category"] for row in outcomes.values())
    return {
        "total_hubs": len(outcomes),
        "structural_ineligible": counts["structural_ineligible"],
        "biological_failure": counts["biological_failure"],
        "passed": counts["passed"],
        "indeterminate": counts["indeterminate"],
        "pending": counts["pending"],
    }


def cohort_reason_counts(outcomes):
    counts = Counter()
    for row in outcomes.values():
        for reason in filter(None, row["reasons"].split(",")):
            counts[reason] += 1
    return dict(sorted(counts.items()))


def load_cohort_outcomes(path, exported_ids):
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != COHORT_OUTCOME_FIELDS:
            raise ArtifactError("cohort_outcomes.tsv has an unexpected schema")
        rows = list(reader)
    if len(rows) != len(exported_ids):
        raise ArtifactError("cohort_outcomes.tsv does not contain one row per hub")
    outcomes = {}
    allowed = COHORT_TERMINAL_CATEGORIES | {"pending", "indeterminate"}
    for row in rows:
        chid = row.get("chid")
        if chid not in exported_ids or chid in outcomes:
            raise ArtifactError("cohort_outcomes.tsv has an unknown or duplicate hub")
        if row.get("category") not in allowed:
            raise ArtifactError("cohort_outcomes.tsv contains an unknown category")
        try:
            runtime = float(row.get("runtime_seconds", ""))
        except ValueError as error:
            raise ArtifactError("cohort outcome runtime is malformed") from error
        if not math.isfinite(runtime) or runtime < 0:
            raise ArtifactError("cohort outcome runtime is invalid")
        if row["category"] in {"pending", "passed"} and row["reasons"]:
            raise ArtifactError("pending/passing cohort outcome has failure reasons")
        if row["category"] not in {"pending", "passed"} and not row["reasons"]:
            raise ArtifactError("failed/indeterminate cohort outcome lacks reasons")
        outcomes[chid] = row
    if set(outcomes) != set(exported_ids):
        raise ArtifactError("cohort outcome hub IDs disagree with the export")
    return outcomes


def cohort_summary_payload(cfg, revision, export_record, outcomes,
                           started_at, status, error=""):
    return {
        "schema_version": 1,
        "status": status,
        "source_revision": revision,
        "resolved_config": cfg,
        "export_identity": export_record,
        "counts": cohort_category_counts(outcomes),
        "reason_breakdown": cohort_reason_counts(outcomes),
        "started_at": started_at,
        "updated_at": utc_now(),
        "error": error,
    }


def write_cohort_state(out_root, cfg, revision, export_record, outcomes,
                       started_at, status, error=""):
    outcomes_path = Path(out_root) / "cohort_outcomes.tsv"
    summary_path = Path(out_root) / "cohort_summary.json"
    atomic_tsv(
        outcomes_path, COHORT_OUTCOME_FIELDS,
        [outcomes[chid] for chid in sorted(outcomes)])
    summary = cohort_summary_payload(
        cfg, revision, export_record, outcomes, started_at, status, error)
    atomic_json(summary_path, summary)
    return summary


def validate_static_outcomes(saved, expected, model_ids):
    for chid, expected_row in expected.items():
        actual = saved[chid]
        if chid not in model_ids:
            if actual != expected_row:
                raise ArtifactError(
                    f"saved static cohort classification changed for {chid}")
        elif (actual["category"] == "structural_ineligible" and
              actual.get("failed_stage") not in {"02", "04"}):
            # Stage 02 repeats geometry defensively; Stage 04 owns control geometry.
            raise ArtifactError(f"model-queue outcome is malformed for {chid}")


def final_count_rows(outcomes):
    counts = cohort_category_counts(outcomes)
    if counts["pending"] or counts["indeterminate"]:
        raise ArtifactError("final cohort counts require zero unresolved hubs")
    partition = (counts["structural_ineligible"] +
                 counts["biological_failure"] + counts["passed"])
    if partition != counts["total_hubs"]:
        raise ArtifactError("final cohort categories do not partition the export")
    return [
        {"metric": "Total exported hubs", "count": counts["total_hubs"]},
        {"metric": "Structural/design eliminated",
         "count": counts["structural_ineligible"]},
        {"metric": "Biological/model eliminated",
         "count": counts["biological_failure"]},
        {"metric": "Passed all gates", "count": counts["passed"]},
    ]


def classify_target(data, chid):
    if data.get("chid") != chid:
        raise ArtifactError("target.json chid does not match the requested hub")
    eligible = data.get("pilot_eligible")
    if eligible is True:
        target = data.get("target")
        if (data.get("pilot_status") != "ready_for_tss_tile_screen" or
                not isinstance(target, dict) or
                not isinstance(target.get("gene_id"), str) or
                not isinstance(target.get("gene_name"), str) or
                not finite_number(target.get("delta")) or
                data.get("pilot_failure_reasons")):
            raise ArtifactError("target.json contains an inconsistent pass state")
        flags = data.get("diagnostic_flags", [])
        if (not isinstance(flags, list) or
                not all(isinstance(flag, str) for flag in flags)):
            raise ArtifactError("target.json contains malformed diagnostic flags")
        return True, ""
    if eligible is False:
        reasons = data.get("pilot_failure_reasons")
        if (not isinstance(reasons, list) or not reasons or
                not all(isinstance(reason, str) for reason in reasons) or
                not set(reasons).issubset(TARGET_FAILURES)):
            raise ArtifactError("target.json contains an unknown biological stop")
        return False, ",".join(reasons)
    raise ArtifactError("target.json lacks a boolean pilot_eligible decision")


def classify_screen(data, chid, target_gene_id):
    if (data.get("chid") != chid or
            data.get("target_gene_id") != target_gene_id):
        raise ArtifactError("tile_screen.json does not match the current target")
    passed = data.get("stage_passed")
    reasons = data.get("blocking_failure_reasons")
    tss_passed = data.get("tss_control_passed")
    bin_passed = data.get("enhancer_bin_gate_passed")
    tss_status = data.get("tss_control_status")
    active = data.get("active_enhancer_bins")
    n_active = data.get("n_active_enhancer_bins")
    required = data.get("required_active_enhancer_bins")
    delta_naive = data.get("delta_naive")
    if (not isinstance(tss_passed, bool) or not isinstance(bin_passed, bool) or
            not isinstance(active, list) or
            not all(isinstance(name, str) for name in active) or
            active != sorted(set(active)) or
            not integer_at_least(n_active, 0) or
            not integer_at_least(required, 1) or
            not finite_number(delta_naive) or
            n_active != len(active) or bin_passed != (n_active >= required)):
        raise ArtifactError("tile_screen.json contains malformed component gates")
    if passed is True:
        if (data.get("stage_status") != "ready_for_refinement" or reasons or
                not tss_passed or not bin_passed or tss_status != "passed_naive"):
            raise ArtifactError("tile_screen.json contains an inconsistent pass state")
        return True, ""
    if passed is False:
        if (data.get("stage_status") != "blocked" or
                not isinstance(reasons, list) or not reasons or
                not all(isinstance(reason, str) for reason in reasons)):
            raise ArtifactError("tile_screen.json contains an incomplete stop state")
        valid_tss_failures = {"failed", "sensitized_only", "naive_below_tile_noise"}
        if ((tss_passed and tss_status != "passed_naive") or
                (not tss_passed and tss_status not in valid_tss_failures)):
            raise ArtifactError("tile_screen.json has an unknown TSS-control state")
        expected = [] if tss_passed else [f"tss_control:{tss_status}"]
        if not bin_passed:
            expected.append("insufficient_active_enhancer_bins")
        if reasons != expected:
            raise ArtifactError("tile_screen.json component gates disagree")
        return False, ",".join(reasons)
    raise ArtifactError("tile_screen.json lacks a boolean stage_passed decision")


def classify_controls(data, chid, target_gene_id):
    if (data.get("chid") != chid or
            data.get("target_gene_id") != target_gene_id):
        raise ArtifactError("controls.json does not match the current target")
    passed = data.get("passed")
    reason = data.get("reason")
    confirmed = data.get("confirmed_enhancer_bins")
    required = data.get("required_confirmed_enhancer_bins")
    if (not isinstance(confirmed, list) or
            not all(isinstance(name, str) for name in confirmed) or
            confirmed != sorted(set(confirmed)) or
            not integer_at_least(required, 1)):
        raise ArtifactError("controls.json lacks confirmed-bin counts")
    if passed is True:
        if (len(confirmed) < required or data.get("shifted_pass") is not True or
                data.get("distance_matched_pass") is not True or
                reason != "all specificity gates passed"):
            raise ArtifactError("controls.json contains an inconsistent pass state")
        return True, reason
    if passed is False:
        if not isinstance(reason, str) or not reason:
            raise ArtifactError("controls.json contains an unexplained stop")
        if len(confirmed) < required:
            expected = f"only {len(confirmed)} enhancer bin(s) have confirmed units"
            if reason != expected:
                raise ArtifactError("controls.json confirmed-bin reason disagrees")
        else:
            shifted = data.get("shifted_pass")
            distance = data.get("distance_matched_pass")
            if (not isinstance(shifted, bool) or
                    not isinstance(distance, bool) or (shifted and distance)):
                raise ArtifactError("controls.json specificity fields disagree")
            known = {
                "one or more shifted controls could not be isolated",
                "a shifted-unit control exceeded the threshold",
                "distance-matched median exceeded the threshold",
            }
            matched_shortfall = re.fullmatch(
                r"found only [0-9]+/[0-9]+ eligible distance-matched controls", reason)
            if reason not in known and matched_shortfall is None:
                raise ArtifactError("controls.json contains an unknown biological stop")
        return False, reason
    raise ArtifactError("controls.json lacks a boolean passed decision")


def classify_refinement_status(data, chid):
    """Validate the Stage-04 machine-readable terminal classification."""
    if (data.get("schema_version") != 1 or
            data.get("stage") != "04_refine_units" or
            data.get("chid") != chid or
            not isinstance(data.get("details"), dict)):
        raise ArtifactError("refinement_status.json is malformed or mismatched")
    status = data.get("status")
    reason = data.get("reason")
    if status not in REFINEMENT_STATUS_REASONS:
        raise ArtifactError("refinement_status.json contains an unknown status")
    if reason not in REFINEMENT_STATUS_REASONS[status]:
        raise ArtifactError(
            "refinement_status.json reason disagrees with its status")
    return status, reason


def refinement_artifacts(outdir):
    return [Path(outdir) / name for name in (
        "refinement_status.json", "units.tsv", "units.json", "controls.json")]


def resolved_stage_artifacts(stage, artifacts, chid):
    """Resolve Stage 04's status-only versus normal committed artifact set."""
    artifacts = [Path(path) for path in artifacts]
    if stage != "04":
        return artifacts
    status_paths = [path for path in artifacts
                    if path.name == "refinement_status.json"]
    if len(status_paths) != 1:
        raise ArtifactError("stage 04 does not declare refinement_status.json")
    status_path = status_paths[0]
    if not status_path.exists():
        return artifacts
    status, _ = classify_refinement_status(load_json(status_path), chid)
    if status == "indeterminate":
        unexpected = [path.name for path in artifacts
                      if path != status_path and path.exists()]
        if unexpected:
            raise ArtifactError(
                "indeterminate Stage 04 has unexpected artifacts: " +
                ", ".join(unexpected))
        return [status_path]
    return artifacts


def stop_process(proc):
    if proc is None:
        return
    # Once cleanup starts, a repeated Ctrl+C or scheduler signal must not leave the
    # separately-sessioned GPU child alive. Restore the handlers after it is reaped.
    protected = [signal.SIGINT, signal.SIGTERM]
    if hasattr(signal, "SIGHUP"):
        protected.append(signal.SIGHUP)
    previous = {sig: signal.getsignal(sig) for sig in protected}
    try:
        for sig in protected:
            signal.signal(sig, signal.SIG_IGN)
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                break
            if proc.poll() is None:
                try:
                    proc.wait(timeout=0.2)
                except subprocess.TimeoutExpired:
                    pass
            else:
                time.sleep(0.2)
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            pass
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if proc.poll() is None:
            proc.wait()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def fingerprint(path):
    path = Path(path)
    if not path.exists():
        return None
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def stage_marker(outdir, stage):
    return Path(outdir) / ".pipeline" / "stages" / f"{stage}.json"


def artifact_fingerprints(artifacts):
    return {Path(path).name: list(fingerprint(path)) for path in artifacts}


def require_stage_commit(outdir, chid, stage, artifacts):
    """Trust artifacts only after their child exited cleanly and the parent committed them."""
    marker_path = stage_marker(outdir, stage)
    if not marker_path.is_file():
        raise ArtifactError(f"stage {stage} artifacts have no successful stage commit")
    marker = load_json(marker_path)
    if (marker.get("chid") != chid or marker.get("stage") != stage or
            marker.get("exit_code") != 0 or marker.get("artifacts") !=
            artifact_fingerprints(artifacts)):
        raise ArtifactError(f"stage {stage} commit does not match its artifacts")


def artifacts_ready(outdir, chid, stage, artifacts):
    present = [Path(path).exists() for path in artifacts]
    marker_exists = stage_marker(outdir, stage).exists()
    if not any(present):
        if marker_exists:
            raise ArtifactError(f"stage {stage} commit exists without artifacts")
        return False
    if not all(present):
        if stage != "04" or not any(
                Path(path).name == "refinement_status.json" and Path(path).exists()
                for path in artifacts):
            raise ArtifactError(f"stage {stage} artifacts are partial")
    committed = resolved_stage_artifacts(stage, artifacts, chid)
    if not all(Path(path).exists() for path in committed):
        raise ArtifactError(f"stage {stage} artifacts are partial")
    require_stage_commit(outdir, chid, stage, committed)
    return True


def reconcile_resume(outdir, chid, stage_specs, summary, summary_path):
    """Quarantine only the first interrupted stage; never discard its files."""
    order = ["01", "02", "03", "04", "05_expr", "05_contact", "06"]
    gap = False
    recovery = None
    for stage in order:
        artifacts = stage_specs[stage][2]
        marker_path = stage_marker(outdir, stage)
        present = [Path(path).exists() for path in artifacts]
        if marker_path.exists():
            if gap:
                raise ArtifactError(f"stage {stage} is committed after an incomplete stage")
            committed = resolved_stage_artifacts(stage, artifacts, chid)
            if not all(Path(path).exists() for path in committed):
                raise ArtifactError(f"stage {stage} commit exists without all artifacts")
            require_stage_commit(outdir, chid, stage, committed)
            continue
        if any(present):
            if gap or recovery is not None:
                raise ArtifactError("artifacts exist downstream of an incomplete stage")
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            destination = Path(outdir) / ".pipeline" / "recovery" / stamp / stage
            destination.mkdir(parents=True, exist_ok=False)
            moved = []
            for path in artifacts:
                path = Path(path)
                if path.exists():
                    target = destination / path.name
                    os.replace(path, target)
                    moved.append(str(target.resolve()))
            recovery = {
                "stage": stage,
                "recovered_at": utc_now(),
                "reason": "artifacts lacked a successful stage commit",
                "files": moved,
            }
            summary.setdefault("recoveries", []).append(recovery)
            atomic_json(summary_path, summary)
            print(f"[pipeline] quarantined uncommitted stage {stage} artifacts -> "
                  f"{destination}")
        gap = True


def reopen_indeterminate_refinement(outdir, chid, summary, summary_path):
    """Recover a committed Stage-04 diagnostic before one explicit retry."""
    status_path = Path(outdir) / "refinement_status.json"
    marker_path = stage_marker(outdir, "04")
    if not status_path.is_file() or not marker_path.is_file():
        raise ArtifactError("an indeterminate retry requires committed Stage 04")
    status, reason = classify_refinement_status(load_json(status_path), chid)
    if status != "indeterminate":
        raise ArtifactError("Stage 04 is not an indeterminate diagnostic")
    require_stage_commit(outdir, chid, "04", [status_path])

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    destination = Path(outdir) / ".pipeline" / "recovery" / stamp / "04_retry"
    destination.mkdir(parents=True, exist_ok=False)
    # Move the commit first. If interruption lands between these two moves, the
    # ordinary resume reconciler will treat the remaining status as uncommitted.
    recovered_marker = destination / "stage_commit.json"
    recovered_status = destination / status_path.name
    os.replace(marker_path, recovered_marker)
    os.replace(status_path, recovered_status)
    summary.setdefault("recoveries", []).append({
        "stage": "04",
        "recovered_at": utc_now(),
        "reason": f"explicit retry of indeterminate:{reason}",
        "files": [str(recovered_marker.resolve()),
                  str(recovered_status.resolve())],
    })
    update_summary(
        summary_path, summary, status="running", stage="03", reason="")
    print(f"[pipeline] reopened indeterminate Stage 04 -> {destination}")


def finite_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool) and
            math.isfinite(value))


def integer_at_least(value, minimum):
    return (isinstance(value, int) and not isinstance(value, bool) and
            value >= minimum)


def require_clean_exit(return_code, stage):
    """Never reinterpret a crashed stage as a biological stop."""
    if return_code != 0:
        raise ArtifactError(f"stage {stage} returned exit code {return_code}")


def update_summary(path, summary, **values):
    summary.update(values)
    summary["updated_at"] = utc_now()
    atomic_json(path, summary)


def run_stage(repo_root, config_path, chid, stage, script, extra,
              artifacts, log_path, summary, summary_path, child_env):
    before = {str(path): fingerprint(path) for path in artifacts}
    command = [sys.executable, "-u", str(repo_root / script),
               "--config", str(config_path), "--chid", chid, *extra]
    update_summary(summary_path, summary, status="running", stage=stage, reason="")
    print(f"\n[pipeline] {stage}: {' '.join(command)}", flush=True)
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    proc = None
    try:
        with open(log_path, "a") as log:
            log.write(f"\n=== {utc_now()} :: {' '.join(command)} ===\n")
            log.flush()
            proc = subprocess.Popen(
                command, cwd=repo_root, env=child_env, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, bufsize=1,
                start_new_session=True)
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            return_code = proc.wait()
    except KeyboardInterrupt as error:
        stop_process(proc)
        raise PipelineInterrupted(f"interrupted during stage {stage}") from error
    except BaseException:
        stop_process(proc)
        raise

    elapsed = time.monotonic() - started
    record = {
        "stage": stage,
        "command": command,
        "exit_code": return_code,
        "elapsed_seconds": round(elapsed, 3),
        "log": str(Path(log_path).resolve()),
        "success": False,
    }
    if return_code != 0:
        summary.setdefault("commands", []).append(record)
        atomic_json(summary_path, summary)
        require_clean_exit(return_code, stage)
    committed = resolved_stage_artifacts(stage, artifacts, chid)
    for path in committed:
        after = fingerprint(path)
        if after is None or after == before[str(path)]:
            raise ArtifactError(f"stage {stage} did not write fresh {Path(path).name}")
    record["success"] = True
    record["artifacts"] = artifact_fingerprints(committed)
    marker_path = stage_marker(Path(summary_path).parent, stage)
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(marker_path, {
        "schema_version": 1,
        "chid": chid,
        "stage": stage,
        "exit_code": 0,
        "completed_at": utc_now(),
        "command": command,
        "elapsed_seconds": round(elapsed, 3),
        "artifacts": record["artifacts"],
    })
    summary.setdefault("commands", []).append(record)
    atomic_json(summary_path, summary)


def validate_candidates(path, chid, hub_bins):
    rows = read_tsv(path)
    with open(path, newline="") as handle:
        fields = set(csv.DictReader(handle, delimiter="\t").fieldnames or [])
    required = {
        "chid", "bin_name", "bin_start", "bin_end", "gene_id", "gene_name",
        "gene_type", "chrom", "gene_start", "gene_end", "strand", "tss",
    }
    if not required.issubset(fields):
        raise ArtifactError("candidates.tsv is malformed")
    bins_by_name = {row["name"]: row for row in hub_bins}
    try:
        seen = set()
        for row in rows:
            if row["chid"] != chid:
                raise ArtifactError("candidates.tsv contains another hub ID")
            if row["bin_name"] not in bins_by_name:
                raise ArtifactError("candidates.tsv names a bin outside the requested hub")
            bin_row = bins_by_name[row["bin_name"]]
            bin_start, bin_end = int(row["bin_start"]), int(row["bin_end"])
            gene_start, gene_end, tss = (
                int(row["gene_start"]), int(row["gene_end"]), int(row["tss"]))
            if (row["chrom"] != bin_row["chrom"] or
                    [bin_start, bin_end] !=
                    [int(bin_row["start"]), int(bin_row["end"])] or
                    row["strand"] not in {"+", "-"} or
                    gene_start < 0 or gene_end <= gene_start or
                    not gene_start <= tss < gene_end or
                    tss != (gene_start if row["strand"] == "+" else gene_end - 1) or
                    not bin_start <= tss < bin_end or
                    not row["gene_id"] or not row["gene_name"]):
                raise ArtifactError("candidates.tsv contains inconsistent coordinates")
            key = (row["gene_id"], row["bin_name"], tss)
            if key in seen:
                raise ArtifactError("candidates.tsv contains a duplicate candidate")
            seen.add(key)
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactError("candidates.tsv contains malformed coordinates") from error
    return rows


def validate_target_membership(target, hub_bins, candidates, cfg):
    expected = {row["name"] for row in hub_bins}
    anchor = target.get("anchor_bin")
    enhancers = target.get("enhancer_bins")
    gene = target.get("target")
    window = target.get("window")
    if (not isinstance(anchor, str) or
            not isinstance(enhancers, list) or
            not all(isinstance(name, str) for name in enhancers) or
            len(enhancers) != len(set(enhancers)) or
            set(enhancers) | {anchor} != expected or anchor in enhancers or
            not isinstance(gene, dict) or gene.get("bin_name") != anchor or
            gene.get("strand") not in {"+", "-"} or
            not isinstance(window, dict)):
        raise ArtifactError("target.json contains inconsistent hub membership")
    try:
        win_start, win_end = int(window["start"]), int(window["end"])
        tss = int(gene["tss"])
        gene_start, gene_end = int(gene["gene_start"]), int(gene["gene_end"])
        seq_len = int(cfg["model"]["seq_len"])
        if (gene.get("chrom") != window.get("chrom") or
                win_start != tss - seq_len // 2 or win_end != win_start + seq_len or
                gene_start < win_start or gene_end > win_end or
                not gene_start <= tss < gene_end):
            raise ArtifactError("target.json contains an invalid model window")
        for row in hub_bins:
            if (row["chrom"] != window.get("chrom") or
                    int(row["start"]) < win_start or int(row["end"]) > win_end):
                raise ArtifactError("target window does not contain every hub member")
        anchor_row = next(row for row in hub_bins if row["name"] == anchor)
        if not int(anchor_row["start"]) <= tss < int(anchor_row["end"]):
            raise ArtifactError("target TSS is outside its anchor bin")
        selected_text = ("gene_id", "gene_name", "gene_type", "chrom",
                         "strand", "bin_name")
        selected_int = ("gene_start", "gene_end", "tss")
        matches = [row for row in candidates
                   if all(row[field] == gene.get(field) for field in selected_text)
                   and all(int(row[field]) == int(gene[field]) for field in selected_int)]
        if len(matches) != 1:
            raise ArtifactError("target.json does not select one candidates.tsv row")
    except (KeyError, TypeError, ValueError, StopIteration) as error:
        raise ArtifactError("target.json contains malformed coordinates") from error


def expected_subset_keys(ids):
    keys = {"WT"}
    for size in range(1, len(ids) + 1):
        keys.update("|".join(group) for group in combinations(ids, size))
    return keys


def validate_units(outdir, target, controls, hub_bins, cfg):
    units = load_json(outdir / "units.json")
    # An empty mapping is a valid biological result when no proposed unit
    # survives shuffle confirmation. The candidate table must still be valid.
    if not isinstance(units, dict):
        raise ArtifactError("units.json is malformed")
    allowed = set(target["enhancer_bins"]) | {target["anchor_bin"]}
    if not set(units).issubset(allowed):
        raise ArtifactError("units.json contains a bin outside the target hub")
    bins_by_name = {row["name"]: row for row in hub_bins}
    win_start, win_end = int(target["window"]["start"]), int(target["window"]["end"])
    for name, unit in units.items():
        regions = unit.get("regions") if isinstance(unit, dict) else None
        if (not isinstance(regions, list) or not regions or
                not all(isinstance(region, list) and len(region) == 2 and
                        integer_at_least(region[0], 0) and
                        integer_at_least(region[1], region[0] + 1)
                        for region in regions)):
            raise ArtifactError(f"units.json has malformed regions for {name}")
        bin_row = bins_by_name[name]
        if (unit.get("chrom") != bin_row["chrom"] or
                unit.get("provenance") !=
                f"attr:{cfg['units']['attribution_method']}" or
                unit.get("bp") != sum(end - start for start, end in regions) or
                any(start < int(bin_row["start"]) or end > int(bin_row["end"]) or
                    start < win_start or end > win_end for start, end in regions)):
            raise ArtifactError(f"units.json regions fall outside {name}")
    confirmed = set(controls["confirmed_enhancer_bins"])
    expected_confirmed = set(units) - {target["anchor_bin"]}
    if confirmed != expected_confirmed:
        raise ArtifactError("controls.json and units.json disagree on confirmed enhancers")

    rows = read_tsv(outdir / "units.tsv")
    with open(outdir / "units.tsv", newline="") as handle:
        fields = set(csv.DictReader(handle, delimiter="\t").fieldnames or [])
    required = {
        "bin_name", "chrom", "start", "end", "width", "confirmed", "tf_validated",
    }
    if not rows or not required.issubset(fields):
        raise ArtifactError("units.tsv is empty or malformed")
    grouped = {}
    try:
        for row in rows:
            name = row["bin_name"]
            if name not in bins_by_name:
                raise ArtifactError("units.tsv names a bin outside the requested hub")
            bin_row = bins_by_name[name]
            start, end, width = int(row["start"]), int(row["end"]), int(row["width"])
            confirmed_row = parse_bool(row["confirmed"])
            tf_validated = parse_bool(row["tf_validated"])
            if (row["chrom"] != bin_row["chrom"] or end <= start or width != end - start or
                    start < int(bin_row["start"]) or end > int(bin_row["end"]) or
                    start < win_start or end > win_end or
                    (tf_validated and not confirmed_row)):
                raise ArtifactError("units.tsv contains inconsistent unit coordinates")
            if confirmed_row:
                grouped.setdefault(name, []).append((start, end))
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactError("units.tsv contains malformed values") from error
    if set(grouped) != set(units):
        raise ArtifactError("confirmed units disagree between units.tsv and units.json")
    merge_gap = int(cfg["units"]["merge_gap"])
    for name, regions in grouped.items():
        merged = []
        for start, end in sorted(regions):
            if merged and start - merged[-1][1] <= merge_gap:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        if merged != units[name]["regions"]:
            raise ArtifactError(f"units.json is not the merged confirmed set for {name}")


def validate_expression(outdir, chid, target_gene_id, cfg):
    raw = load_json(outdir / "stage_a_expr_raw.json")
    log = load_json(outdir / "stage_a_expr_log.json")
    linear = load_json(outdir / "stage_a_expr_linear.json")
    ids = raw.get("ids")
    if (not isinstance(ids, list) or ids != sorted(set(ids)) or
            not all(isinstance(name, str) for name in ids)):
        raise ArtifactError("raw expression enhancer IDs are malformed")
    expected = expected_subset_keys(ids)
    if (raw.get("chid") != chid or raw.get("target_gene_id") != target_gene_id or
            raw.get("readout") != "expr" or raw.get("scale") != "raw_linear" or
            raw.get("n_shuffle") != int(cfg["run"]["n_shuffle"]) or
            raw.get("seed") != int(cfg["run"]["seed"]) or
            len(ids) < 2 or
            set(raw.get("replicates", {})) != expected):
        raise ArtifactError("raw expression lattice is incomplete or mismatched")
    for key, values in raw["replicates"].items():
        expected_n = 1 if key == "WT" else int(cfg["run"]["n_shuffle"])
        if (not isinstance(values, list) or len(values) != expected_n or
                not all(finite_number(value) for value in values)):
            raise ArtifactError(f"raw expression replicate count is wrong for {key}")
    for result, null in ((log, "log"), (linear, "linear")):
        if (result.get("chid") != chid or
                result.get("target_gene_id") != target_gene_id or
                result.get("readout") != "expr" or
                result.get("null") != null or
                result.get("source_raw") != "stage_a_expr_raw.json" or
                result.get("ids") != raw["ids"] or
                result.get("n_shuffle") != raw["n_shuffle"] or
                result.get("seed") != raw["seed"] or
                set(result.get("y", {})) != expected or
                set(result.get("sd", {})) != expected or
                not all(finite_number(value) for value in result["y"].values()) or
                not all(finite_number(value) for value in result["sd"].values())):
            raise ArtifactError(f"{null} expression analysis does not match raw data")
        for key, raw_values in raw["replicates"].items():
            if null == "log":
                eps = float(cfg["readout"]["eps"])
                if any(value + eps <= 0 for value in raw_values):
                    raise ArtifactError("raw expression cannot be log transformed")
                values = [math.log2(value + eps) for value in raw_values]
            else:
                values = raw_values
            mean = sum(values) / len(values)
            sd = math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))
            if (not math.isclose(result["y"][key], mean, rel_tol=1e-6, abs_tol=1e-8) or
                    not math.isclose(result["sd"][key], sd,
                                     rel_tol=1e-6, abs_tol=1e-8)):
                raise ArtifactError(f"{null} values were not derived from raw data")
    return ids


def validate_contact(outdir, chid, target_gene_id, cfg, ids):
    contact = load_json(outdir / "stage_a_contact.json")
    if (contact.get("chid") != chid or
            contact.get("target_gene_id") != target_gene_id or
            contact.get("readout") != "contact" or
            contact.get("null") != "native" or contact.get("ids") != ids or
            contact.get("n_shuffle") != int(cfg["run"]["n_shuffle"]) or
            contact.get("seed") != int(cfg["run"]["seed"]) or
            set(contact.get("y", {})) != expected_subset_keys(ids) or
            set(contact.get("sd", {})) != expected_subset_keys(ids) or
            not all(finite_number(value) for value in contact.get("y", {}).values()) or
            not all(finite_number(value) for value in contact.get("sd", {}).values())):
        raise ArtifactError("contact lattice does not match the expression run")


def validate_final(outdir, chid, target_gene_id, ids):
    final = load_json(outdir / "pilot_summary.json")
    figure = outdir / "stage_a_figure.png"
    if (final.get("chid") != chid or final.get("target_gene_id") != target_gene_id or
            final.get("enhancer_bins") != ids or
            not isinstance(final.get("verdict"), str) or not final["verdict"]):
        raise ArtifactError("pilot_summary.json does not match the current run")
    if not figure.is_file() or figure.stat().st_size == 0:
        raise ArtifactError("final figure is missing or empty")


def expected_refinement_from_controls(controls):
    """Translate validated control fields into the Stage-04 outcome vocabulary."""
    confirmed = controls["confirmed_enhancer_bins"]
    required = controls["required_confirmed_enhancer_bins"]
    if len(confirmed) < required:
        return "biological_failure", "insufficient_confirmed_enhancer_bins"
    reason = controls.get("reason")
    if re.fullmatch(
            r"found only [0-9]+/[0-9]+ eligible distance-matched controls",
            str(reason)):
        return "structural_failure", "distance_matched_controls_unavailable"
    mapping = {
        "one or more shifted controls could not be isolated":
            ("structural_failure", "shifted_controls_unavailable"),
        "a shifted-unit control exceeded the threshold":
            ("biological_failure", "shifted_control_failed"),
        "distance-matched median exceeded the threshold":
            ("biological_failure", "distance_matched_control_failed"),
        "all specificity gates passed":
            ("passed", "all_stage04_gates_passed"),
    }
    if reason not in mapping:
        raise ArtifactError("controls.json cannot be mapped to a refinement outcome")
    return mapping[reason]


def artifact_state(outdir, chid, cfg, hub_bins, gates_only=False):
    """Validate the saved prefix and return the next stage or a terminal outcome."""
    candidates = outdir / "candidates.tsv"
    if not artifacts_ready(outdir, chid, "01", [candidates]):
        return "01", None, ""
    candidate_rows = validate_candidates(candidates, chid, hub_bins)

    target_path = outdir / "target.json"
    if not artifacts_ready(outdir, chid, "02", [target_path]):
        return "02", None, ""
    target = load_json(target_path)
    target_pass, reason = classify_target(target, chid)
    if not target_pass:
        target_reasons = set(filter(None, reason.split(",")))
        terminal = ("structural_stop" if target_reasons.intersection(
                    STRUCTURAL_ANNOTATION_REASONS) else "biological_stop")
        return None, terminal, reason
    validate_target_membership(target, hub_bins, candidate_rows, cfg)
    gene_id = target["target"]["gene_id"]

    screen_path = outdir / "tile_screen.json"
    screen_artifacts = [outdir / "tiles.tsv", outdir / "active_tiles.json", screen_path]
    if not artifacts_ready(outdir, chid, "03", screen_artifacts):
        return "03", None, ""
    screen = load_json(screen_path)
    screen_pass, reason = classify_screen(screen, chid, gene_id)
    if not set(screen["active_enhancer_bins"]).issubset(target["enhancer_bins"]):
        raise ArtifactError("tile_screen.json names a non-enhancer hub bin")
    if not screen_pass:
        return None, "biological_stop", reason

    unit_artifacts = refinement_artifacts(outdir)
    if not artifacts_ready(outdir, chid, "04", unit_artifacts):
        return "04", None, ""
    refinement = load_json(outdir / "refinement_status.json")
    refinement_status, refinement_reason = classify_refinement_status(
        refinement, chid)
    if refinement_status == "indeterminate":
        return None, "indeterminate", refinement_reason

    controls_path = outdir / "controls.json"
    controls = load_json(controls_path)
    controls_pass, reason = classify_controls(controls, chid, gene_id)
    expected_status, expected_reason = expected_refinement_from_controls(controls)
    if (refinement_status, refinement_reason) != (expected_status, expected_reason):
        raise ArtifactError(
            "refinement_status.json disagrees with controls.json")
    details = refinement["details"]
    if (details.get("target_gene_id") != gene_id or
            details.get("confirmed_enhancer_bins") !=
            controls["confirmed_enhancer_bins"] or
            details.get("n_confirmed_enhancer_bins") !=
            len(controls["confirmed_enhancer_bins"]) or
            details.get("required_confirmed_enhancer_bins") !=
            controls["required_confirmed_enhancer_bins"]):
        raise ArtifactError(
            "refinement_status.json details disagree with Stage-04 artifacts")
    # A failed control is trusted only after its unit artifacts pass the same
    # coordinate and cross-file contracts as a successful refinement.
    validate_units(outdir, target, controls, hub_bins, cfg)
    if refinement_status == "structural_failure":
        if controls_pass:
            raise ArtifactError("structural Stage-04 failure has passing controls")
        return None, "structural_stop", refinement_reason
    if refinement_status == "biological_failure":
        if controls_pass:
            raise ArtifactError("biological Stage-04 failure has passing controls")
        return None, "biological_stop", refinement_reason
    if not controls_pass:
        raise ArtifactError("passing Stage-04 status has failing controls")
    if not set(controls["confirmed_enhancer_bins"]).issubset(
            screen["active_enhancer_bins"]):
        raise ArtifactError("confirmed enhancer bins were not active in the tile screen")
    if gates_only:
        return None, "gate_passed", ""

    expr_paths = [outdir / name for name in (
        "stage_a_expr_raw.json", "stage_a_expr_log.json", "stage_a_expr_linear.json")]
    if not artifacts_ready(outdir, chid, "05_expr", expr_paths):
        return "05_expr", None, ""
    ids = validate_expression(outdir, chid, gene_id, cfg)
    if ids != controls["confirmed_enhancer_bins"]:
        raise ArtifactError("Stage A enhancer bins disagree with confirmed controls")

    contact_path = outdir / "stage_a_contact.json"
    if not artifacts_ready(outdir, chid, "05_contact", [contact_path]):
        return "05_contact", None, ""
    validate_contact(outdir, chid, gene_id, cfg, ids)

    final_paths = [outdir / "pilot_summary.json", outdir / "stage_a_figure.png"]
    if not artifacts_ready(outdir, chid, "06", final_paths):
        return "06", None, ""
    validate_final(outdir, chid, gene_id, ids)
    return None, "complete", ""


def make_stage_specs(outdir, cfg):
    return {
        "01": ("01_candidate_genes.py", [], [outdir / "candidates.tsv"]),
        "02": ("02_assign_target.py", [], [outdir / "target.json"]),
        "03": ("03_screen_tiles.py", [], [
            outdir / "tiles.tsv", outdir / "active_tiles.json",
            outdir / "tile_screen.json"]),
        "04": ("04_refine_units.py", [], refinement_artifacts(outdir)),
        "05_expr": ("05_run_stage_a.py", [
            "--readout", "expr", "--n_shuffle", str(int(cfg["run"]["n_shuffle"]))], [
                outdir / "stage_a_expr_raw.json",
                outdir / "stage_a_expr_log.json",
                outdir / "stage_a_expr_linear.json"]),
        "05_contact": ("05_run_stage_a.py", [
            "--readout", "contact", "--n_shuffle",
            str(int(cfg["run"]["n_shuffle"]))], [outdir / "stage_a_contact.json"]),
        "06": ("06_analyze.py", [], [
            outdir / "pilot_summary.json", outdir / "stage_a_figure.png"]),
    }


def commit_precomputed_candidates(outdir, chid, candidate_rows, hub_bins,
                                  run_summary, summary_path):
    """Install the candidates produced by the cohort's one shared GTF parse."""
    candidates_path = Path(outdir) / "candidates.tsv"
    marker_path = stage_marker(outdir, "01")
    if candidates_path.exists() or marker_path.exists():
        raise ArtifactError("cannot install candidates over an existing Stage 01")
    atomic_tsv(candidates_path, CANDIDATE_FIELDS, candidate_rows)
    validate_candidates(candidates_path, chid, hub_bins)
    artifacts = artifact_fingerprints([candidates_path])
    command = ["cohort-static-candidate-enumeration"]
    log_path = Path(outdir) / "logs" / "01.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "x") as log:
        log.write(
            f"=== {utc_now()} :: cohort-wide cached GENCODE enumeration ===\n"
            f"{len(candidate_rows)} candidate row(s) installed for {chid}\n")
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(marker_path, {
        "schema_version": 1,
        "chid": chid,
        "stage": "01",
        "exit_code": 0,
        "completed_at": utc_now(),
        "command": command,
        "elapsed_seconds": 0.0,
        "artifacts": artifacts,
    })
    run_summary.setdefault("commands", []).append({
        "stage": "01",
        "command": command,
        "exit_code": 0,
        "elapsed_seconds": 0.0,
        "log": str(log_path.resolve()),
        "success": True,
        "artifacts": artifacts,
    })
    update_summary(summary_path, run_summary, status="running", stage="01", reason="")


def run_hub(cfg, chid, resume, repo_root, gates_only=False,
            precomputed_candidates=None, progress=None,
            retry_indeterminate=False):
    if retry_indeterminate and not resume:
        raise ValueError("an indeterminate retry requires --resume")
    out_root = validate_output_root(repo_root, cfg["run"]["out_dir"])
    revision = require_reproducible_source(repo_root, [out_root])
    for label, path, kind in (
            ("FASTA", cfg["genome"]["fasta"], "file"),
            ("FASTA index", cfg["genome"]["fasta"] + ".fai", "file"),
            ("GTF", cfg["genome"]["gtf"], "file"),
            ("checkpoint", cfg["model"]["checkpoint"], "dir")):
        exists = Path(path).is_file() if kind == "file" else Path(path).is_dir()
        if not exists:
            raise FileNotFoundError(f"{label} not found: {path}")
    checkpoint = Path(cfg["model"]["checkpoint"])
    for name in ("_METADATA", "_CHECKPOINT_METADATA", "manifest.ocdbt"):
        if not (checkpoint / name).is_file():
            raise FileNotFoundError(
                f"checkpoint is incomplete; missing {checkpoint / name}")

    record_path = out_root / "export_summary.json"
    if not record_path.exists():
        raise ArtifactError("export_summary.json is missing; run the export command first")
    bins, summaries = validate_export(out_root)
    if load_json(record_path) != export_identity(
            cfg, revision, len(bins), len(summaries)):
        raise ArtifactError("export does not match this config/source")
    summary_by_id = {row["chid"]: row for row in summaries}
    if chid not in summary_by_id:
        raise ValueError(f"unknown exported hub ID: {chid}")
    hub_bins = [row for row in bins if row["chid"] == chid]

    outdir = out_root / chid
    saved_config = outdir / "run_config.yaml"
    summary_path = outdir / "run_summary.json"
    if resume:
        if precomputed_candidates is not None:
            raise ValueError("precomputed candidates are only valid for a new run")
        if not outdir.is_dir() or not saved_config.is_file() or not summary_path.is_file():
            raise ArtifactError("--resume requires an existing recorded run")
        with open(saved_config) as handle:
            if yaml.safe_load(handle) != cfg:
                raise ArtifactError("saved run configuration does not match this config")
        run_summary = load_json(summary_path)
        if run_summary.get("chid") != chid:
            raise ArtifactError("saved run_summary.json has another hub ID")
        if run_summary.get("source_revision") != revision:
            raise ArtifactError("saved run source revision does not match this checkout")
        if run_summary.get("hub_summary") != summary_by_id[chid]:
            raise ArtifactError("saved run hub metadata does not match the export")
        saved_mode = run_summary.get("mode", "full")
        expected_mode = "gates_only" if gates_only else "full"
        if saved_mode != expected_mode:
            raise ArtifactError(
                f"saved run mode is {saved_mode}, requested {expected_mode}")
    else:
        if outdir.exists():
            raise FileExistsError(
                f"run directory already exists: {outdir}; use --resume or a new out_dir")
        outdir.mkdir(parents=True)
        atomic_yaml(saved_config, cfg)
        run_summary = {
            "schema_version": 1,
            "chid": chid,
            "mode": "gates_only" if gates_only else "full",
            "status": "running",
            "stage": "preflight",
            "reason": "",
            "source_revision": revision,
            "hub_summary": summary_by_id[chid],
            "config": str(saved_config.resolve()),
            "commands": [],
            "started_at": utc_now(),
            "updated_at": utc_now(),
        }
        atomic_json(summary_path, run_summary)

    lock_path = outdir / "run.lock"
    lock_handle = open(lock_path, "w")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        lock_handle.close()
        raise RuntimeError(f"another process is running {chid}") from error

    safe, reason = hub_preflight(summary_by_id[chid], hub_bins)
    if not safe:
        update_summary(summary_path, run_summary, status="not_analyzable",
                       stage="preflight", reason=reason)
        print(f"[pipeline] {chid}: NOT ANALYZABLE ({reason})")
        lock_handle.close()
        return 0

    confidence = summary_by_id[chid].get("confidence", "")
    print("[hub] upstream evidence: "
          f"confidence={confidence or 'missing'} "
          f"rep1 est={summary_by_id[chid].get('est_rep1', '')} "
          f"fdr={summary_by_id[chid].get('fdr_rep1', '')}; "
          f"rep2 est={summary_by_id[chid].get('est_rep2', '')} "
          f"fdr={summary_by_id[chid].get('fdr_rep2', '')}")
    if confidence != "High Confidence":
        print(f"[pipeline] WARNING: upstream hub confidence is {confidence or 'missing'}; "
              "the model result must be interpreted with that annotation")

    child_env = os.environ.copy()

    stage_specs = make_stage_specs(outdir, cfg)

    try:
        inherited_fraction = child_env.get("XLA_CLIENT_MEM_FRACTION")
        if inherited_fraction is not None:
            try:
                if not math.isclose(float(inherited_fraction), 0.90):
                    raise ValueError
            except ValueError as error:
                raise RuntimeError(
                    "XLA_CLIENT_MEM_FRACTION must be 0.90 for this pipeline") from error
        child_env["XLA_CLIENT_MEM_FRACTION"] = "0.90"
        print(f"[pipeline] XLA_CLIENT_MEM_FRACTION="
              f"{child_env['XLA_CLIENT_MEM_FRACTION']}")
        if resume:
            reconcile_resume(outdir, chid, stage_specs, run_summary, summary_path)
            if retry_indeterminate:
                reopen_indeterminate_refinement(
                    outdir, chid, run_summary, summary_path)
        elif precomputed_candidates is not None:
            commit_precomputed_candidates(
                outdir, chid, precomputed_candidates, hub_bins,
                run_summary, summary_path)
        while True:
            next_stage, terminal, reason = artifact_state(
                outdir, chid, cfg, hub_bins, gates_only=gates_only)
            if terminal:
                terminal_stage = (
                    "complete" if terminal == "complete" else
                    "04" if terminal == "gate_passed" else
                    run_summary.get("stage", ""))
                update_summary(summary_path, run_summary, status=terminal,
                               stage=terminal_stage, reason=reason)
                label = terminal.replace("_", " ").upper()
                print(f"\n[pipeline] {chid}: {label}"
                      f"{f' ({reason})' if reason else ''}")
                print(f"[pipeline] record: {summary_path}")
                return 0

            script, extra, artifacts = stage_specs[next_stage]
            if progress is not None:
                progress(chid, next_stage)
            if next_stage in {"02", "03", "04", "05_expr", "05_contact"}:
                require_idle_h100(child_env)
            run_stage(
                repo_root, saved_config, chid, next_stage, script, extra,
                artifacts, outdir / "logs" / f"{next_stage}.log",
                run_summary, summary_path, child_env)
    except PipelineInterrupted as error:
        update_summary(summary_path, run_summary, status="interrupted",
                       reason=str(error))
        print(f"\n[pipeline] interrupted; resume with the same command and --resume")
        return 130
    except KeyboardInterrupt:
        update_summary(summary_path, run_summary, status="interrupted",
                       reason="interrupted between stages")
        print(f"\n[pipeline] interrupted; resume with the same command and --resume")
        return 130
    except Exception as error:
        update_summary(summary_path, run_summary, status="error", reason=str(error))
        raise
    finally:
        lock_handle.close()


def outcome_from_run(out_root, chid):
    """Convert one validated gates-only run record into a cohort row."""
    summary_path = Path(out_root) / chid / "run_summary.json"
    summary = load_json(summary_path)
    if (summary.get("chid") != chid or
            summary.get("mode", "full") not in {"gates_only", "full"}):
        raise ArtifactError("run summary is malformed or mismatched")
    status = summary.get("status")
    mapping = {
        "not_analyzable": "structural_ineligible",
        "structural_stop": "structural_ineligible",
        "biological_stop": "biological_failure",
        "gate_passed": "passed",
        "complete": "passed",
        "indeterminate": "indeterminate",
        "interrupted": "indeterminate",
        "error": "indeterminate",
    }
    if status not in mapping:
        raise ArtifactError(f"gates-only run has nonterminal status {status!r}")
    category = mapping[status]
    reason = summary.get("reason", "")
    if category == "passed":
        reasons = []
    else:
        reasons = [reason or status]
    target_gene_id = ""
    target_gene_name = ""
    target_path = Path(out_root) / chid / "target.json"
    if target_path.is_file():
        target = load_json(target_path).get("target")
        if isinstance(target, dict):
            target_gene_id = target.get("gene_id", "")
            target_gene_name = target.get("gene_name", "")
    runtime = 0.0
    commands = summary.get("commands", [])
    if not isinstance(commands, list):
        raise ArtifactError("run summary commands are malformed")
    for command in commands:
        if not isinstance(command, dict) or not finite_number(
                command.get("elapsed_seconds")):
            raise ArtifactError("run summary command runtime is malformed")
        runtime += float(command["elapsed_seconds"])
    return cohort_outcome(
        chid, category, "" if category == "passed" else summary.get("stage", ""),
        reasons, target_gene_id, target_gene_name, runtime)


def format_duration(seconds):
    if seconds is None:
        return "unknown"
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:d}:{minutes:02d}:{seconds:02d}"


def print_cohort_progress(chid, index, total, stage, started, durations, outcomes):
    elapsed = time.monotonic() - started
    remaining = total - index + 1
    eta = ((sum(durations) / len(durations)) * remaining
           if durations else None)
    counts = cohort_category_counts(outcomes)
    print(
        f"[cohort] hub={chid} ({index}/{total}) stage={stage} "
        f"elapsed={format_duration(elapsed)} eta={format_duration(eta)} "
        f"counts=structural:{counts['structural_ineligible']},"
        f"biological:{counts['biological_failure']},passed:{counts['passed']},"
        f"indeterminate:{counts['indeterminate']},pending:{counts['pending']}",
        flush=True,
    )


def run_cohort(cfg, resume, repo_root, retry_indeterminate=False):
    """Run the gates-only pipeline sequentially over the frozen exported cohort."""
    if retry_indeterminate and not resume:
        raise ValueError("--retry-indeterminate requires --resume")
    out_root = validate_output_root(repo_root, cfg["run"]["out_dir"])
    revision = require_reproducible_source(repo_root, [out_root])
    record_path = out_root / "export_summary.json"
    if not record_path.is_file():
        raise ArtifactError("export_summary.json is missing; run export first")
    export_record = load_json(record_path)
    bins, summaries = validate_export(out_root)
    if export_record != export_identity(
            cfg, revision, len(bins), len(summaries)):
        raise ArtifactError("export does not match this config/source")
    exported_ids = {row["chid"] for row in summaries}

    lock_handle = open(out_root / "cohort.lock", "w")
    try:
        try:
            fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another cohort coordinator is running") from error

        outcomes_path = out_root / "cohort_outcomes.tsv"
        summary_path = out_root / "cohort_summary.json"
        counts_path = out_root / "cohort_counts.tsv"
        expected_outcomes, queued_candidates = static_hub_census(
            cfg, bins, summaries)
        if resume:
            if not outcomes_path.is_file() or not summary_path.is_file():
                raise ArtifactError("--resume requires existing cohort state")
            saved_summary = load_json(summary_path)
            if (saved_summary.get("schema_version") != 1 or
                    saved_summary.get("source_revision") != revision or
                    saved_summary.get("resolved_config") != cfg or
                    saved_summary.get("export_identity") != export_record or
                    not isinstance(saved_summary.get("started_at"), str)):
                raise ArtifactError(
                    "saved cohort state does not match this config/source/export")
            outcomes = load_cohort_outcomes(outcomes_path, exported_ids)
            validate_static_outcomes(
                outcomes, expected_outcomes, set(queued_candidates))
            started_at = saved_summary["started_at"]
            unresolved = cohort_category_counts(outcomes)
            if counts_path.exists() and (
                    unresolved["pending"] or unresolved["indeterminate"]):
                raise ArtifactError(
                    "cohort_counts.tsv exists despite unresolved cohort outcomes")
        else:
            if outcomes_path.exists() or summary_path.exists() or counts_path.exists():
                raise FileExistsError(
                    "cohort state already exists; use --resume or a new out_dir")
            allowed = {
                "hubs_bins.tsv", "hubs_summary.tsv", "export_summary.json",
                "export.lock", "cohort.lock",
            }
            unexpected = sorted(
                path.name for path in out_root.iterdir() if path.name not in allowed)
            if unexpected:
                raise ArtifactError(
                    "fresh cohort output contains unrelated files: " +
                    ", ".join(unexpected))
            outcomes = expected_outcomes
            started_at = utc_now()
            write_cohort_state(
                out_root, cfg, revision, export_record, outcomes,
                started_at, "running")

        model_ids = sorted(queued_candidates)
        session_started = time.monotonic()
        durations = []
        for index, chid in enumerate(model_ids, 1):
            current = outcomes[chid]
            outdir = out_root / chid

            # Revalidate every already-terminal committed prefix before skipping it.
            recorded_status = None
            recorded_mode = None
            if outdir.is_dir() and (outdir / "run_summary.json").is_file():
                recorded_summary = load_json(outdir / "run_summary.json")
                recorded_status = recorded_summary.get("status")
                recorded_mode = recorded_summary.get("mode", "full")
            adopt_full_terminal = (
                recorded_mode == "full" and recorded_status in {
                    "complete", "biological_stop", "structural_stop",
                    "not_analyzable", "indeterminate",
                })
            retrying_indeterminate = (
                retry_indeterminate and current["category"] == "indeterminate" and
                recorded_mode == "gates_only" and
                recorded_status == "indeterminate")
            skip_after_validation = (
                current["category"] in COHORT_TERMINAL_CATEGORIES or
                (current["category"] == "indeterminate" and
                 recorded_status == "indeterminate") or adopt_full_terminal)
            hub_started = time.monotonic()
            callback = lambda hub, stage, i=index: print_cohort_progress(
                hub, i, len(model_ids), stage, session_started, durations, outcomes)

            try:
                if skip_after_validation:
                    if not outdir.is_dir():
                        raise ArtifactError(
                            f"recorded model outcome lacks run directory for {chid}")
                    return_code = run_hub(
                        cfg, chid, True, repo_root,
                        gates_only=recorded_mode != "full",
                        progress=callback,
                        retry_indeterminate=retrying_indeterminate)
                    validated = outcome_from_run(out_root, chid)
                    if retrying_indeterminate:
                        outcomes[chid] = validated
                        write_cohort_state(
                            out_root, cfg, revision, export_record, outcomes,
                            started_at, "running")
                    elif current["category"] == "pending" and adopt_full_terminal:
                        outcomes[chid] = validated
                        write_cohort_state(
                            out_root, cfg, revision, export_record, outcomes,
                            started_at, "running")
                    elif validated != current:
                        raise ArtifactError(
                            f"saved cohort outcome disagrees with artifacts for {chid}")
                    print_cohort_progress(
                        chid, index, len(model_ids), "already_terminal",
                        session_started, durations, outcomes)
                    if return_code == 130:
                        write_cohort_state(
                            out_root, cfg, revision, export_record, outcomes,
                            started_at, "interrupted")
                        return 130
                    if return_code != 0:
                        raise ArtifactError(
                            f"terminal run validation returned {return_code}")
                    continue

                resume_hub = outdir.exists()
                print_cohort_progress(
                    chid, index, len(model_ids),
                    "resume" if resume_hub else "start",
                    session_started, durations, outcomes)
                return_code = run_hub(
                    cfg, chid, resume_hub, repo_root, gates_only=True,
                    precomputed_candidates=(
                        None if resume_hub else queued_candidates[chid]),
                    progress=callback)
                outcomes[chid] = outcome_from_run(out_root, chid)
                durations.append(time.monotonic() - hub_started)
                state_status = "interrupted" if return_code == 130 else "running"
                write_cohort_state(
                    out_root, cfg, revision, export_record, outcomes,
                    started_at, state_status)
                print_cohort_progress(
                    chid, index, len(model_ids), "recorded",
                    session_started, durations, outcomes)
                if return_code == 130:
                    return 130
                if return_code != 0:
                    raise ArtifactError(f"hub runner returned {return_code}")
            except KeyboardInterrupt:
                if (outdir / "run_summary.json").is_file():
                    outcomes[chid] = outcome_from_run(out_root, chid)
                write_cohort_state(
                    out_root, cfg, revision, export_record, outcomes,
                    started_at, "interrupted")
                raise
            except Exception as error:
                prior = None
                if (outdir / "run_summary.json").is_file():
                    try:
                        prior = outcome_from_run(out_root, chid)
                    except Exception:
                        prior = None
                outcomes[chid] = cohort_outcome(
                    chid, "indeterminate",
                    prior["failed_stage"] if prior else "coordinator",
                    [f"technical_error:{error}"],
                    prior["target_gene_id"] if prior else "",
                    prior["target_gene_name"] if prior else "",
                    float(prior["runtime_seconds"]) if prior else 0.0)
                write_cohort_state(
                    out_root, cfg, revision, export_record, outcomes,
                    started_at, "error", str(error))
                raise

        counts = cohort_category_counts(outcomes)
        if counts["pending"] or counts["indeterminate"]:
            write_cohort_state(
                out_root, cfg, revision, export_record, outcomes,
                started_at, "incomplete")
            print(
                "[cohort] all runnable hubs were processed, but final counts are "
                f"withheld: pending={counts['pending']}, "
                f"indeterminate={counts['indeterminate']}")
            return 0

        write_cohort_state(
            out_root, cfg, revision, export_record, outcomes,
            started_at, "complete")
        rows = final_count_rows(outcomes)
        atomic_tsv(counts_path, ["metric", "count"], rows)
        print(f"[cohort] complete -> {counts_path}")
        for row in rows:
            print(f"  {row['metric']}: {row['count']}")
        return 0
    finally:
        lock_handle.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    export_parser = subparsers.add_parser("export", help="export supplied hubs")
    export_parser.add_argument("--config", required=True)
    run_parser = subparsers.add_parser("run", help="run one exported hub")
    run_parser.add_argument("--config", required=True)
    run_parser.add_argument("--chid", required=True)
    run_parser.add_argument("--resume", action="store_true")
    run_parser.add_argument("--gates-only", action="store_true")
    cohort_parser = subparsers.add_parser(
        "cohort", help="classify all exported hubs through Stage 04")
    cohort_parser.add_argument("--config", required=True)
    cohort_parser.add_argument("--resume", action="store_true")
    cohort_parser.add_argument(
        "--retry-indeterminate", action="store_true",
        help="reopen and retry each committed Stage-04 diagnostic once")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    handled_signals = [signal.SIGTERM]
    if hasattr(signal, "SIGHUP"):
        handled_signals.append(signal.SIGHUP)
    previous_handlers = {sig: signal.getsignal(sig) for sig in handled_signals}

    def interrupt_on_signal(signum, frame):
        raise KeyboardInterrupt

    for sig in handled_signals:
        signal.signal(sig, interrupt_on_signal)
    try:
        cfg, _ = load_config(args.config)
        if args.command == "export":
            return run_export(cfg, repo_root)
        if args.command == "cohort":
            return run_cohort(
                cfg, args.resume, repo_root, args.retry_indeterminate)
        return run_hub(
            cfg, args.chid, args.resume, repo_root,
            gates_only=args.gates_only)
    except KeyboardInterrupt:
        print("\n[pipeline] interrupted", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"[pipeline] ERROR: {error}", file=sys.stderr)
        return 2
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())
