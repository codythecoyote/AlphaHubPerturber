#!/usr/bin/env python
"""Run one hub through the full pipeline, then generate its result figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--chid", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    cfg, config_path = pipeline.load_config(args.config)
    command = [
        sys.executable,
        str(repo_root / "pipeline.py"),
        "run",
        "--config",
        str(config_path),
        "--chid",
        args.chid,
    ]
    if args.resume:
        command.append("--resume")

    print(f"[run-and-plot] {' '.join(command)}", flush=True)
    return_code = subprocess.run(command, cwd=repo_root).returncode
    if return_code != 0:
        return return_code

    run_root = Path(cfg["run"]["out_dir"])
    hub_root = run_root / args.chid
    summary_path = hub_root / "run_summary.json"
    if not summary_path.is_file():
        print(
            "[run-and-plot] pipeline returned without a recorded hub result; "
            "no figures generated",
            file=sys.stderr,
        )
        return 1
    with summary_path.open() as handle:
        summary = json.load(handle)
    if summary.get("status") != "complete":
        print(
            f"[run-and-plot] hub status={summary.get('status')} "
            f"reason={summary.get('reason', '')}; no figures generated"
        )
        return 0

    output_dir = hub_root / "figures"
    figure_command = [
        sys.executable,
        str(repo_root / "figure_scripts" / "generate_hub_figures.py"),
        "--run-root",
        str(run_root),
        "--chid",
        args.chid,
        "--output-dir",
        str(output_dir),
    ]
    print(f"[run-and-plot] {' '.join(figure_command)}", flush=True)
    figure_code = subprocess.run(figure_command, cwd=repo_root).returncode
    if figure_code == 0:
        print(f"[run-and-plot] figures -> {output_dir}")
    return figure_code


if __name__ == "__main__":
    raise SystemExit(main())
