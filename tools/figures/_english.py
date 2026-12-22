"""Render the English edition from the original figure scripts and data."""

from __future__ import annotations

import json
import re
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.text import Text

import _style

HERE = Path(__file__).resolve().parent
LABELS = json.loads((HERE / "english.json").read_text(encoding="utf-8"))

# Keep longer English labels clear of nearby arrows, cells and diagrams.
# Offsets use the original script's axes, so they are independent of DPI.
OFFSETS = {
    "ch14b_superposition_2d": {"特征 2": (-0.3, 0), "特征 5": (0.3, 0)},
}


def fit_labels(fig: Figure, name: str) -> None:
    """Fit centered labels to their original diagram boxes."""
    offsets = {LABELS[k]: v for k, v in OFFSETS.get(name, {}).items()}
    for ax in fig.axes:
        for text in ax.texts:
            if text.get_text() in offsets:
                x, y = text.get_position()
                dx, dy = offsets[text.get_text()]
                text.set_position((x + dx, y + dy))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        boxes = [p.get_window_extent(renderer) for p in ax.patches
                 if isinstance(p, (Rectangle, FancyBboxPatch))]
        for text in ax.texts:
            if not text.get_text() or text.get_ha() != "center":
                continue
            bounds = text.get_window_extent(renderer)
            for box in boxes:
                if (abs(box.x0 + box.x1 - bounds.x0 - bounds.x1) < 4
                        and abs(box.y0 + box.y1 - bounds.y0 - bounds.y1) < 4
                        and box.width > 10 and box.height > 10):
                    scale = min(0.93 * box.width / max(1, bounds.width),
                                0.92 * box.height / max(1, bounds.height))
                    if scale < 1:
                        text.set_fontsize(text.get_fontsize() * scale)
                    break


def main() -> None:
    plt.switch_backend("Agg")
    scripts = sorted(HERE.glob("[!_]*.py"))
    requested = set(sys.argv[1:])
    unknown = requested.difference(script.stem for script in scripts)
    if unknown:
        raise SystemExit(f"Unknown figure scripts: {', '.join(sorted(unknown))}")

    # Translate before layout, including ticks and labels assembled at runtime.
    set_text = Text.set_text
    savefig = Figure.savefig

    def translate(text, value):
        if isinstance(value, str):
            value = LABELS.get(value, value).replace("〈", "⟨").replace("〉", "⟩")
        return set_text(text, value)

    def save(fig, filename, *args, **kwargs):
        fit_labels(fig, Path(filename).stem)
        for text in fig.findobj(Text):
            if re.search(r"[\u3400-\u9fff，。；、：（）【】《》]", text.get_text()):
                raise ValueError(f"{filename}: missing translation for {text.get_text()!r}")
        return savefig(fig, filename, *args, **kwargs)

    with (patch.object(_style, "ROOT", _style.ROOT / "en"),
          patch.object(_style, "use_cjk_font", lambda: None),
          patch.object(Text, "set_text", translate),
          patch.object(Figure, "savefig", save),
          plt.rc_context({"font.family": ["Arial", "DejaVu Sans"]})):
        for script in scripts:
            if not requested or script.stem in requested:
                runpy.run_path(str(script), run_name="__main__")
                plt.close("all")


if __name__ == "__main__":
    main()
