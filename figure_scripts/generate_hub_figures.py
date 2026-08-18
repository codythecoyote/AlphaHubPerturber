#!/usr/bin/env python
"""Generate minimalist Stage 05--10 figures for one completed hub run.

The script is CPU-only and reads existing pipeline artifacts without modifying
them.  It supports any completed hub with a validated expression/contact
lattice, including lattices larger than the frozen three-member CCL20 example.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from itertools import combinations
from pathlib import Path

from common import COLORS, REPO_ROOT, save_slide, short_id

# ``common`` selects Matplotlib's noninteractive Agg backend before pyplot.
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np


PAPER = "#FFFFFF"
INK = COLORS["ink"]
MUTED = COLORS["muted"]
FAINT = COLORS["faint"]
BLUE = COLORS["blue"]
RED = COLORS["red"]
GREEN = COLORS["green"]
GOLD = COLORS["gold"]

RETAINED_PALETTE = [
    "#158F91",  # teal
    "#E28A27",  # orange
    "#2774AE",  # blue
    "#7456A6",  # violet
    "#D95F59",  # coral
    "#8A6F31",  # ochre
]

EXPECTED_OUTPUTS = [
    "target.png",
    "tile_screen.png",
    "units.png",
    "controls.png",
    "lattice.png",
    "conclusion.png",
    "labeled_contact.png",
]


def _coerce(value: str):
    value = value.strip()
    if value == "":
        return None
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    try:
        if all(marker not in value.lower() for marker in (".", "e")):
            return int(value)
        return float(value)
    except ValueError:
        return value


def _read_tsv(path: Path):
    with path.open(newline="") as handle:
        return [
            {key: _coerce(value) for key, value in row.items()}
            for row in csv.DictReader(handle, delimiter="\t")
        ]


def _read_json(path: Path):
    with path.open() as handle:
        return json.load(handle)


def _members(key: str):
    return [] if key == "WT" else key.split("|")


def _expected_keys(ids):
    keys = {"WT"}
    for size in range(1, len(ids) + 1):
        keys.update("|".join(group) for group in combinations(ids, size))
    return keys


def _compact_member(member: str):
    return f"−{short_id(member)}"


def _compact_subset(key: str):
    if key == "WT":
        return "WT"
    return "+".join(_compact_member(member) for member in _members(key))


def _load_hub(run_root: Path, chid: str):
    hub_root = run_root / chid
    required_json = {
        "run_summary": "run_summary.json",
        "target": "target.json",
        "tile_screen": "tile_screen.json",
        "controls": "controls.json",
        "expr_raw": "stage_a_expr_raw.json",
        "expr_log": "stage_a_expr_log.json",
        "expr_linear": "stage_a_expr_linear.json",
        "contact": "stage_a_contact.json",
        "summary": "pilot_summary.json",
    }
    required_tsv = {
        "tiles": "tiles.tsv",
        "units": "units.tsv",
    }
    missing = [
        str(hub_root / name)
        for name in list(required_json.values()) + list(required_tsv.values())
        if not (hub_root / name).is_file()
    ]
    for name in ("hubs_bins.tsv", "hubs_summary.tsv"):
        if not (run_root / name).is_file():
            missing.append(str(run_root / name))
    if missing:
        raise FileNotFoundError("missing required artifact(s): " + ", ".join(missing))

    data = {key: _read_json(hub_root / name) for key, name in required_json.items()}
    data.update({key: _read_tsv(hub_root / name) for key, name in required_tsv.items()})
    data["hub_bins"] = [
        row for row in _read_tsv(run_root / "hubs_bins.tsv") if row["chid"] == chid
    ]
    summaries = [
        row for row in _read_tsv(run_root / "hubs_summary.tsv") if row["chid"] == chid
    ]
    if len(summaries) != 1:
        raise ValueError(f"expected one exported summary row for {chid}")
    data["hub_inventory"] = summaries[0]
    data["hub_root"] = hub_root
    data["chid"] = chid

    _validate_hub(data)
    data["gene"] = data["target"]["target"]["gene_name"]
    data["ids"] = list(data["expr_log"]["ids"])
    data["keystone"] = data["summary"]["null_evidence"]["log"]["keystone_id"]
    data["member_colors"] = _member_colors(data)
    return data


def _validate_hub(data):
    chid = data["chid"]
    if data["run_summary"].get("status") != "complete":
        raise ValueError(f"{chid} is not a completed full pipeline run")
    if data["target"].get("chid") != chid or data["summary"].get("target_gene") != data["target"]["target"].get("gene_name"):
        raise ValueError("target identity disagrees across artifacts")
    if not data["controls"].get("passed"):
        raise ValueError("specificity controls did not pass")
    if not data["summary"].get("engineering_success"):
        raise ValueError("final analysis does not report engineering success")
    ids = list(data["expr_log"].get("ids", []))
    if len(ids) < 2 or ids != data["expr_linear"].get("ids") or ids != data["contact"].get("ids"):
        raise ValueError("expression/contact enhancer IDs disagree")
    if ids != data["summary"].get("enhancer_bins"):
        raise ValueError("summary enhancer IDs disagree with Stage A")
    keys = _expected_keys(ids)
    for name in ("expr_log", "expr_linear", "contact"):
        if set(data[name].get("y", {})) != keys:
            raise ValueError(f"{name} is not a complete {2 ** len(ids)}-state lattice")
    if set(data["expr_raw"].get("replicates", {})) != keys:
        raise ValueError("raw expression lattice is incomplete")
    if data["expr_raw"].get("n_shuffle") != 10:
        raise ValueError("figures require the final 10-shuffle Stage A run")
    bins = data["hub_bins"]
    if len(bins) != int(data["hub_inventory"]["n_bins"]):
        raise ValueError("exported member count disagrees with hub summary")
    if data["target"].get("anchor_bin") not in {row["name"] for row in bins}:
        raise ValueError("anchor member is absent from exported hub")


def _member_colors(data):
    retained = list(data["expr_log"]["ids"])
    keystone = data["summary"]["null_evidence"]["log"]["keystone_id"]
    colors = {row["name"]: "#A7AFBA" for row in data["hub_bins"]}
    palette_index = 0
    for member in retained:
        if member == keystone:
            colors[member] = "#B23A63"
        else:
            colors[member] = RETAINED_PALETTE[palette_index % len(RETAINED_PALETTE)]
            palette_index += 1
    colors[data["target"]["anchor_bin"]] = "#6F963F"
    return colors


def _figure():
    return plt.figure(figsize=(12.8, 7.2), dpi=150, facecolor=PAPER)


def _clean(ax):
    ax.set_facecolor(PAPER)
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(FAINT)
    ax.spines["bottom"].set_color(FAINT)
    ax.tick_params(labelsize=10, colors=INK)


def _ranking_row(data):
    gene_id = data["target"]["target"]["gene_id"]
    matches = [row for row in data["target"]["ranking"] if row["gene_id"] == gene_id]
    if len(matches) != 1:
        raise ValueError("selected target is absent or duplicated in ranking")
    return matches[0]


def _save(fig, output_dir, name):
    return save_slide(fig, Path(output_dir) / name)


def _slide05(data, output_dir):
    bins = sorted(data["hub_bins"], key=lambda row: row["start"])
    target = data["target"]
    gene = target["target"]
    ranking = _ranking_row(data)
    colors = data["member_colors"]

    fig, (locus_ax, score_ax) = plt.subplots(
        1, 2, figsize=(12.8, 7.2), dpi=150,
        gridspec_kw={"width_ratios": [2.45, 1], "wspace": 0.30},
    )
    fig.subplots_adjust(left=0.105, right=0.965, bottom=0.14, top=0.95)
    y = np.arange(len(bins))[::-1]
    for yi, row in zip(y, bins):
        locus_ax.hlines(yi, row["start"], row["end"], color=colors[row["name"]], linewidth=13)
    locus_ax.axvline(gene["tss"], color=COLORS["violet"], linestyle="--", linewidth=1.5)
    locus_ax.annotate(
        f"{data['gene']} TSS", (gene["tss"], y.max()), xytext=(0, 15),
        textcoords="offset points", ha="center", va="bottom", fontsize=10.5,
        color=COLORS["violet"], fontweight="bold",
    )
    locus_ax.set_yticks(
        y,
        [
            f"{_compact_member(row['name'])}  "
            + ("anchor" if row["name"] == target["anchor_bin"] else "shuffled")
            for row in bins
        ],
    )
    for tick, row in zip(locus_ax.get_yticklabels(), bins):
        tick.set_color(colors[row["name"]])
    locus_ax.set_ylim(-0.65, y.max() + 0.7)
    locus_ax.set_xlabel(f"{bins[0]['chrom']} position (Mb, hg38)", fontsize=11.5)
    locus_ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1e6:.3f}"))
    _clean(locus_ax)

    values = [float(ranking["wt_expr"]), float(ranking["ko_expr"])]
    bars = score_ax.bar(
        [0, 1], values, width=0.58,
        color=[COLORS["violet"], COLORS["light_violet"]],
        edgecolor=COLORS["violet"], linewidth=1.3,
    )
    value_range = max(values) - min(values)
    pad = max(0.05 * max(values), 0.15 * value_range, 0.1)
    lower = max(0.0, min(values) - 3.2 * pad)
    upper = max(values) + 2.0 * pad
    for bar, value in zip(bars, values):
        score_ax.text(
            bar.get_x() + bar.get_width() / 2, value + 0.18 * pad,
            f"{value:.3f}", ha="center", va="bottom", fontsize=11.5,
            fontweight="bold",
        )
    score_ax.text(
        0.5, lower + 0.12 * (upper - lower),
        f"Δ = {ranking['delta']:.3f}    gate = −{ranking['response_threshold']:.3f}",
        ha="center", va="bottom", fontsize=10.5, color=COLORS["coral"],
    )
    score_ax.set_xticks([0, 1], ["WT", "all non-anchor\nmembers shuffled"])
    score_ax.set_ylabel(f"{data['gene']} log₂(1 + output)", fontsize=11.5)
    score_ax.set_ylim(lower, upper)
    _clean(score_ax)
    return _save(fig, output_dir, "target.png")


def _slide06(data, output_dir):
    bins = sorted(data["hub_bins"], key=lambda row: row["start"])
    tiles = sorted(data["tiles"], key=lambda row: (row["start"], row["end"]))
    colors = data["member_colors"]
    screen = data["tile_screen"]
    x = np.arange(1, len(tiles) + 1)

    fig = _figure()
    ax = fig.add_axes([0.075, 0.15, 0.90, 0.80])
    for xi, tile in zip(x, tiles):
        color = colors[tile["bin_name"]]
        active = bool(tile["active"])
        naive, sensitized = float(tile["delta_naive"]), float(tile["delta_sens"])
        ax.vlines(xi, naive, sensitized, color=color, alpha=0.55 if active else 0.16, linewidth=1)
        ax.scatter(
            xi, naive, marker="o", s=48 if active else 20, facecolor=color,
            edgecolor="black" if tile["hit_naive"] else "none", linewidth=0.9,
            alpha=1 if active else 0.25, zorder=3,
        )
        ax.scatter(
            xi, sensitized, marker="^", s=53 if active else 23, facecolor=color,
            edgecolor="black" if tile["hit_sens"] else "none", linewidth=0.9,
            alpha=1 if active else 0.25, zorder=3,
        )
    ax.axhline(0, color=INK, linewidth=0.9)
    gate = -float(screen["threshold"])
    ax.axhline(gate, color=GREEN, linestyle="--", linewidth=1)

    centers = []
    offset = 0
    for row in bins:
        count = sum(tile["bin_name"] == row["name"] for tile in tiles)
        centers.append(offset + (count + 1) / 2)
        offset += count
    tss_index, tss_tile = next(
        (xi, tile) for xi, tile in zip(x, tiles) if tile["is_target_tss_tile"]
    )
    tss_y = float(tss_tile["delta_naive"])
    ax.scatter(tss_index, tss_y, marker="*", s=170, facecolor=COLORS["violet"],
               edgecolor=PAPER, linewidth=0.8, zorder=5)
    all_values = [float(row[field]) for row in tiles for field in ("delta_naive", "delta_sens")]
    span = max(all_values) - min(all_values)
    ymin, ymax = min(all_values) - 0.12 * span, max(all_values) + 0.12 * span
    offset_points = 16 if tss_y < (ymin + ymax) / 2 else -18
    ax.annotate(
        f"TSS {tss_y:.3f} ± {float(screen['sd_naive']):.3f}",
        (tss_index, tss_y), xytext=(0, offset_points), textcoords="offset points",
        ha="center", va="bottom" if offset_points > 0 else "top", fontsize=9.5,
        color=COLORS["violet"],
    )
    ax.set_xlim(0.2, len(tiles) + 0.8)
    ax.set_ylim(ymin, ymax)
    ax.set_xticks(centers, [_compact_member(row["name"]) for row in bins])
    for tick, row in zip(ax.get_xticklabels(), bins):
        tick.set_color(colors[row["name"]])
        tick.set_fontweight("bold")
    ax.set_xlabel("hub member", fontsize=11)
    ax.set_ylabel("signed Δlog₂(1 + output)", fontsize=11.5)
    ax.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="none", color=MUTED, label="naive"),
            Line2D([], [], marker="^", linestyle="none", color=MUTED, label="sensitized"),
            Line2D([], [], marker="o", linestyle="none", markerfacecolor=PAPER,
                   markeredgecolor=INK, color=INK, label="screen hit"),
        ],
        loc="lower left", frameon=False, ncol=3, fontsize=9.5,
    )
    _clean(ax)
    return _save(fig, output_dir, "tile_screen.png")


def _confirmation_effect(row):
    effect = float(row["delta"])
    if math.isclose(effect, float(row["delta_sens"]), rel_tol=0, abs_tol=1e-10):
        return effect, float(row["sd_sens"])
    return effect, float(row["sd_naive"])


def _slide07(data, output_dir):
    colors = data["member_colors"]
    bin_order = [row["name"] for row in sorted(data["hub_bins"], key=lambda row: row["start"])]
    shown_bins = [member for member in bin_order if any(row["bin_name"] == member for row in data["units"])]
    y_base = {member: len(shown_bins) - 1 - index for index, member in enumerate(shown_bins)}

    fig = _figure()
    ax = fig.add_axes([0.11, 0.14, 0.85, 0.81])
    x_values = []
    for member in shown_bins:
        rows = sorted(
            (row for row in data["units"] if row["bin_name"] == member),
            key=lambda row: row["start"],
        )
        jitters = np.linspace(-0.28, 0.28, len(rows)) if len(rows) > 1 else [0.0]
        for jitter, row in zip(jitters, rows):
            effect, sd = _confirmation_effect(row)
            x_values.extend([effect - sd, effect + sd])
            y = y_base[member] + jitter
            ax.hlines(y, effect - sd, effect + sd, color=FAINT, linewidth=0.8, zorder=1)
            if not row["confirmed"]:
                ax.scatter(effect, y, marker="x", s=27, color=MUTED, linewidth=1)
            elif row["tf_validated"]:
                ax.scatter(effect, y, marker="o", s=55, facecolor=colors[member],
                           edgecolor=PAPER, linewidth=0.8, zorder=3)
            else:
                ax.scatter(effect, y, marker="o", s=55, facecolor=PAPER,
                           edgecolor=colors[member], linewidth=1.6, zorder=3)
    threshold = float(data["controls"]["threshold"])
    ax.axvline(0, color=INK, linewidth=0.9)
    ax.axvline(-threshold, color=GREEN, linestyle="--", linewidth=1)
    xmin, xmax = min(x_values), max(x_values)
    span = xmax - xmin
    ax.set_xlim(xmin - 0.05 * span, max(xmax + 0.18 * span, 0.08))
    ax.set_ylim(-0.62, len(shown_bins) - 0.38)
    ax.set_yticks([y_base[member] for member in shown_bins], [_compact_member(member) for member in shown_bins])
    for tick, member in zip(ax.get_yticklabels(), shown_bins):
        tick.set_color(colors[member])
        tick.set_fontweight("bold")
    ax.set_xlabel("stronger naive/sensitized Δlog₂(1 + output)", fontsize=11.5)
    ax.legend(
        handles=[
            Line2D([], [], marker="x", linestyle="none", color=MUTED, label="proposed"),
            Line2D([], [], marker="o", linestyle="none", markerfacecolor=MUTED,
                   markeredgecolor=PAPER, color=MUTED, label="confirmed + TF-track"),
            Line2D([], [], marker="o", linestyle="none", markerfacecolor=PAPER,
                   markeredgecolor=MUTED, color=MUTED, label="confirmed, no TF-track"),
        ],
        loc="lower left", frameon=False, ncol=3, fontsize=9.2,
    )
    _clean(ax)
    return _save(fig, output_dir, "units.png")


def _slide08(data, output_dir):
    controls = data["controls"]
    source = controls["source"]
    background = controls["background"]
    source_effect = float(source["delta_sens"] if background == "sensitised" else source["delta_naive"])
    entries = [(f"source\n{_compact_member(source['bin_name'])}", source_effect, RED)]
    entries.extend((row["label"].replace("shift_", ""), float(row["delta"]), GOLD) for row in controls["shifted"])
    entries.extend((f"C{index}", float(row["delta"]), BLUE) for index, row in enumerate(controls["distance_matched"], 1))
    x = np.arange(len(entries))
    values = np.asarray([entry[1] for entry in entries])
    threshold = float(controls["threshold"])

    fig = _figure()
    ax = fig.add_axes([0.09, 0.14, 0.87, 0.81])
    ax.axhspan(-threshold, threshold, color=COLORS["light_green"], alpha=0.8)
    ax.axhline(-threshold, color=GREEN, linestyle="--", linewidth=1)
    ax.axhline(threshold, color=GREEN, linestyle="--", linewidth=1)
    ax.axhline(0, color=INK, linewidth=0.9)
    ax.vlines(x, 0, values, color=[entry[2] for entry in entries], linewidth=2)
    ax.scatter(x, values, s=[90] + [65] * (len(entries) - 1),
               color=[entry[2] for entry in entries], edgecolor=PAPER, linewidth=0.8, zorder=3)
    for position, value in zip(x, values):
        ax.annotate(f"{value:+.3f}", (position, value), xytext=(0, 8 if value >= 0 else -10),
                    textcoords="offset points", ha="center",
                    va="bottom" if value >= 0 else "top", fontsize=9)
    span = max(values.max(), threshold) - min(values.min(), -threshold)
    ax.set_ylim(min(values.min(), -threshold) - 0.12 * span,
                max(values.max(), threshold) + 0.16 * span)
    ax.set_xticks(x, [entry[0] for entry in entries])
    ax.set_ylabel("signed Δlog₂(1 + output)", fontsize=11.5)
    ax.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="none", color=RED, label=f"source ({background})"),
            Line2D([], [], marker="o", linestyle="none", color=GOLD, label="±200 bp"),
            Line2D([], [], marker="o", linestyle="none", color=BLUE, label="distance-matched"),
        ],
        loc="lower right", frameon=False, fontsize=9.5,
    )
    _clean(ax)
    return _save(fig, output_dir, "controls.png")


def _state_color(key, keystone):
    if key == "WT":
        return MUTED
    return RED if keystone in _members(key) else BLUE


def _ordered_keys(result):
    order = {key: index for index, key in enumerate(result["y"])}
    return sorted(result["y"], key=lambda key: (len(_members(key)), order[key]))


def _slide09(data, output_dir):
    result = data["expr_log"]
    keystone = data["keystone"]
    grouped = {}
    for key in _ordered_keys(result):
        grouped.setdefault(len(_members(key)), []).append(key)

    fig = _figure()
    ax = fig.add_axes([0.09, 0.14, 0.87, 0.81])
    all_effects = []
    for knockout_count, keys in grouped.items():
        values = np.asarray([float(result["y"][key]) - float(result["wt"]) for key in keys])
        all_effects.extend(values.tolist())
        if len(values) > 1 and np.ptp(values) > 0:
            parts = ax.violinplot([values], positions=[knockout_count], widths=0.72,
                                  showmeans=False, showmedians=False, showextrema=False)
            body = parts["bodies"][0]
            body.set_facecolor(FAINT)
            body.set_edgecolor(MUTED)
            body.set_alpha(0.30)
        offsets = np.linspace(-0.22, 0.22, len(keys)) if len(keys) > 1 else np.asarray([0.0])
        for offset, key, value in zip(offsets, keys, values):
            sd = float(result["sd"].get(key, 0.0))
            color = _state_color(key, keystone)
            ax.errorbar(knockout_count + offset, value, yerr=sd, fmt="o", ms=6.5,
                        color=color, ecolor=color, capsize=2, markeredgecolor=PAPER,
                        markeredgewidth=0.7, zorder=4)
            # Three-member lattices can carry every compact subset label.  For
            # larger lattices, label singletons and the full knockout only;
            # all intermediate states remain visible as points/violins without
            # turning the plot into a wall of overlapping text.
            should_label = (
                key != "WT"
                and (len(result["ids"]) <= 3
                     or len(_members(key)) in {1, len(result["ids"])})
            )
            if should_label:
                ax.annotate(_compact_subset(key), (knockout_count + offset, value),
                            xytext=(0, 7), textcoords="offset points", ha="center",
                            va="bottom", fontsize=7.3, color=INK)
    noise = float(result["noise_floor"])
    ax.axhspan(-noise, noise, color=MUTED, alpha=0.10)
    ax.axhline(0, color=INK, linewidth=0.9)
    yspan = max(all_effects) - min(all_effects)
    ax.set_ylim(min(all_effects) - 0.12 * yspan, max(max(all_effects) + 0.18 * yspan, 0.08 * yspan))
    ax.set_xlim(-0.4, len(result["ids"]) + 0.4)
    ax.set_xticks(range(len(result["ids"]) + 1))
    ax.set_xlabel("confirmed enhancer members shuffled (k)", fontsize=11.5)
    ax.set_ylabel(f"change in {data['gene']} log₂(1 + output)", fontsize=11.5)
    ax.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="none", color=RED,
                   label=f"contains keystone {_compact_member(keystone)}"),
            Line2D([], [], marker="o", linestyle="none", color=BLUE, label="other subset"),
        ],
        loc="lower left", frameon=False, fontsize=9.5,
    )
    _clean(ax)
    return _save(fig, output_dir, "lattice.png")


def _slide10(data, output_dir):
    log_result, linear_result = data["expr_log"], data["expr_linear"]
    metrics = np.asarray([
        [float(log_result["keystone_score"]), float(log_result["epistasis_spectrum"][1])],
        [float(linear_result["keystone_score"]), float(linear_result["epistasis_spectrum"][1])],
    ])
    x = np.arange(2)
    width = 0.32
    fig = _figure()
    ax = fig.add_axes([0.14, 0.17, 0.79, 0.76])
    log_call = data["summary"]["null_evidence"]["log"]["call"]
    linear_call = data["summary"]["null_evidence"]["linear"]["call"]
    ax.bar(x - width / 2, metrics[0], width, color=BLUE, label=f"log₂ scale — {log_call}")
    ax.bar(x + width / 2, metrics[1], width, color=GOLD, label=f"linear scale — {linear_call}")
    for row, offset in ((0, -width / 2), (1, width / 2)):
        for position, value in zip(x + offset, metrics[row]):
            ax.text(position, value + 0.025, f"{value:.3f}", ha="center", va="bottom", fontsize=12)
    ax.set_xticks(x, ["keystone score", "first-order energy"])
    ax.set_ylim(0, 1.10)
    ax.set_ylabel("fraction / score", fontsize=13)
    ax.legend(frameon=False, fontsize=11, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2)
    _clean(ax)
    return _save(fig, output_dir, "conclusion.png")


def _repel_labels(ax, texts, anchors, iterations=250):
    """Deterministically separate compact point labels in display space."""
    fig = ax.figure
    for _ in range(iterations):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes = [text.get_window_extent(renderer).expanded(1.06, 1.14) for text in texts]
        moved = False
        shifts = np.zeros((len(texts), 2), dtype=float)
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                if boxes[i].overlaps(boxes[j]):
                    overlap_x = min(boxes[i].x1, boxes[j].x1) - max(boxes[i].x0, boxes[j].x0)
                    overlap_y = min(boxes[i].y1, boxes[j].y1) - max(boxes[i].y0, boxes[j].y0)
                    if overlap_y <= overlap_x:
                        direction = -1 if boxes[i].y0 <= boxes[j].y0 else 1
                        shifts[i, 1] += direction * (overlap_y / 2 + 2.5)
                        shifts[j, 1] -= direction * (overlap_y / 2 + 2.5)
                    else:
                        direction = -1 if boxes[i].x0 <= boxes[j].x0 else 1
                        shifts[i, 0] += direction * (overlap_x / 2 + 2.5)
                        shifts[j, 0] -= direction * (overlap_x / 2 + 2.5)
                    moved = True
        if not moved:
            break
        for index, text in enumerate(texts):
            if not np.any(shifts[index]):
                continue
            display = ax.transData.transform(text.get_position()) + shifts[index]
            position = ax.transData.inverted().transform(display)
            xlim, ylim = ax.get_xlim(), ax.get_ylim()
            position[0] = np.clip(position[0], xlim[0] + 0.015 * np.ptp(xlim), xlim[1] - 0.10 * np.ptp(xlim))
            position[1] = np.clip(position[1], ylim[0] + 0.03 * np.ptp(ylim), ylim[1] - 0.04 * np.ptp(ylim))
            text.set_position(position)
    for text, anchor in zip(texts, anchors):
        position = text.get_position()
        ax.plot([anchor[0], position[0]], [anchor[1], position[1]], color=FAINT,
                linewidth=0.55, zorder=1)


def _backup03(data, output_dir):
    expression, contact = data["expr_log"], data["contact"]
    keys = [key for key in _ordered_keys(expression) if key != "WT"]
    x = np.asarray([float(contact["y"][key]) - float(contact["wt"]) for key in keys])
    y = np.asarray([float(expression["y"][key]) - float(expression["wt"]) for key in keys])
    colors = [_state_color(key, data["keystone"]) for key in keys]

    fig = _figure()
    ax = fig.add_axes([0.10, 0.12, 0.86, 0.83])
    ax.scatter(x, y, s=65, color=colors, edgecolor=PAPER, linewidth=0.8, zorder=3)
    slope, intercept = np.polyfit(x, y, 1)
    fit_x = np.linspace(x.min(), x.max(), 100)
    ax.plot(fit_x, slope * fit_x + intercept, color=MUTED, linewidth=1.8, zorder=2)
    ax.axhline(0, color=INK, linewidth=0.9)
    xpad = max(0.08 * np.ptp(x), 1e-5)
    ypad = max(0.10 * np.ptp(y), 1e-5)
    ax.set_xlim(x.min() - xpad, x.max() + xpad)
    ax.set_ylim(y.min() - ypad, max(y.max() + ypad, 0.08 * np.ptp(y)))
    texts, anchors = [], []
    display_offsets = [(8, 9), (-8, -13), (8, 17), (-8, -20)]
    for index, (key, xi, yi) in enumerate(zip(keys, x, y)):
        dx, dy = display_offsets[index % len(display_offsets)]
        display = ax.transData.transform((xi, yi)) + np.asarray([dx, dy])
        label_x, label_y = ax.transData.inverted().transform(display)
        texts.append(ax.text(label_x, label_y, _compact_subset(key),
                             fontsize=7.8, color=INK,
                             ha="left" if dx > 0 else "right",
                             va="bottom" if dy > 0 else "top", zorder=4))
        anchors.append((xi, yi))
    _repel_labels(ax, texts, anchors)
    correlation = float(data["summary"]["contact"]["expression_correlation"]["log"])
    ax.text(0.02, 0.97, f"r = {correlation:.3f}", transform=ax.transAxes,
            ha="left", va="top", fontsize=10.5, color=INK)
    ax.set_xlabel("change in native-scale predicted contact", fontsize=11.5)
    ax.set_ylabel(f"change in {data['gene']} log₂(1 + output)", fontsize=11.5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
    _clean(ax)
    return _save(fig, output_dir, "labeled_contact.png")


def build_all(run_root: Path, chid: str, output_dir: Path):
    data = _load_hub(run_root.resolve(), chid)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        _slide05(data, output_dir),
        _slide06(data, output_dir),
        _slide07(data, output_dir),
        _slide08(data, output_dir),
        _slide09(data, output_dir),
        _slide10(data, output_dir),
        _backup03(data, output_dir),
    ]
    for path in paths:
        with path.open("rb") as handle:
            header = handle.read(24)
        if len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"not a PNG: {path}")
        width, height = int.from_bytes(header[16:20], "big"), int.from_bytes(header[20:24], "big")
        if (width, height) != (1920, 1080) or path.stat().st_size == 0:
            raise ValueError(f"invalid output dimensions or size: {path}")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=REPO_ROOT / "results" / "my-hub-runs")
    parser.add_argument("--chid", required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir or args.run_root / args.chid / "figures"
    paths = build_all(args.run_root, args.chid, output_dir.resolve())
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
