"""Minimal shared helpers for CPU-only hub result figures."""

from __future__ import annotations

import os
from pathlib import Path

_MPL_CONFIG_DIR = Path(os.environ.get("TMPDIR", "/tmp")) / "alphahubperturber_matplotlib"
_MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CONFIG_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[1]

COLORS = {
    "background": "#FFFFFF",
    "paper": "#FFFFFF",
    "ink": "#172033",
    "muted": "#5E687A",
    "faint": "#AAB2C0",
    "grid": "#DDE2EA",
    "blue": "#2774AE",
    "light_blue": "#DCECF7",
    "teal": "#198C85",
    "light_teal": "#D9F0ED",
    "green": "#2E8B57",
    "light_green": "#DFF1E6",
    "gold": "#E3A018",
    "light_gold": "#FAEDC8",
    "coral": "#D95F59",
    "light_coral": "#F7DEDC",
    "red": "#B83B46",
    "violet": "#7456A6",
    "light_violet": "#E9E2F4",
    "gray": "#7C8595",
    "light_gray": "#EEF1F5",
}


def save_slide(fig, path: str | Path, *, close: bool = True) -> Path:
    """Save a figure at exactly 1920 by 1080 pixels."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output,
        dpi=150,
        facecolor=fig.get_facecolor(),
        edgecolor="none",
        pad_inches=0,
    )
    if close:
        plt.close(fig)
    return output


def short_id(value: str) -> str:
    """Return the member suffix used in compact plot labels."""
    value = str(value)
    return "WT" if value == "WT" else value.rsplit("-", 1)[-1]
