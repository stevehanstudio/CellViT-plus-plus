#!/usr/bin/env python3
"""Create class-wise nuclear galleries with and without contours."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import openslide
from PIL import Image, ImageDraw

from phase5a_common import (
    figure_dir,
    add_title,
    class_name,
    draw_scale_bar,
    load_config,
    load_json,
    load_font,
    prediction_paths,
    um_to_px,
)
from viz_palette import draw_class_contour


def pick_examples(cells, class_label, n, rng):
    subset = [cell for cell in cells if class_name(cell["type"]) == class_label]
    if class_label == "Neoplastic" or len(subset) <= n:
        return subset
    subset = sorted(subset, key=lambda cell: float(cell["type_prob"]))
    n_low = n // 3
    n_high = n // 3
    n_mid = n - n_low - n_high
    low = subset[: max(n_low * 4, n_low)]
    high = subset[-max(n_high * 4, n_high) :]
    mid_start = len(subset) // 2 - n_mid * 2
    mid = subset[max(0, mid_start) : max(0, mid_start) + n_mid * 4]
    chosen = []
    for pool, k in ((low, n_low), (mid, n_mid), (high, n_high)):
        idx = rng.choice(len(pool), size=min(k, len(pool)), replace=False)
        chosen.extend(pool[i] for i in idx)
    # Fill if rounding left the gallery short.
    remaining = [cell for cell in subset if cell not in chosen]
    rng.shuffle(remaining)
    chosen.extend(remaining[: max(0, n - len(chosen))])
    return chosen[:n]


def crop_nucleus(slide, cell, crop_px, slide_w, slide_h):
    cx, cy = cell["centroid"]
    x = int(round(cx - crop_px / 2))
    y = int(round(cy - crop_px / 2))
    x = min(max(0, x), slide_w - crop_px)
    y = min(max(0, y), slide_h - crop_px)
    image = slide.read_region((x, y), 0, (crop_px, crop_px)).convert("RGB")
    return image, x, y


def draw_contour(image, cell, origin, color, palette=None):
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay, "RGBA")
    contour = [(pt[0] - origin[0], pt[1] - origin[1]) for pt in cell["contour"]]
    draw_class_contour(draw, contour, color, width=2, palette=palette)
    return overlay


def make_sheet(pairs, title, crop_px, mpp, out_path, colors):
    cols = 6
    rows = int(np.ceil(len(pairs) / cols))
    label_h = 28
    sheet = Image.new("RGB", (cols * crop_px, rows * (crop_px * 2 + label_h)), (255, 255, 255))
    font = load_font(12)
    draw = ImageDraw.Draw(sheet)
    for i, (plain, outlined, cell) in enumerate(pairs):
        r, c = divmod(i, cols)
        x = c * crop_px
        y = r * (crop_px * 2 + label_h)
        sheet.paste(plain, (x, y))
        sheet.paste(outlined, (x, y + crop_px))
        caption = f"{class_name(cell['type'])[:3]} p={cell['type_prob']:.2f}"
        draw.text((x + 4, y + crop_px * 2 + 4), caption, fill=(20, 20, 20), font=font)
    sheet = add_title(
        sheet,
        title,
        f"Each pair is {crop_px * mpp:.1f} µm wide. Top: H&E. Bottom: contour overlay. type_prob is a vote fraction, not diagnostic certainty.",
    )
    # Add a scale bar on the first crop.
    bar_img = sheet.copy()
    draw_scale_bar(bar_img, mpp, 10.0, margin=10)
    bar_img.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    rng = np.random.default_rng(int(cfg["random_seed"]))
    out = figure_dir(cfg, "galleries")
    cells = load_json(prediction_paths(cfg)["cells_json"])["cells"]
    colors = cfg["class_colors"]
    slide = openslide.OpenSlide(str(cfg["slide_path"]))
    mpp = float(slide.properties["openslide.mpp-x"])
    crop_px = um_to_px(float(cfg["gallery_crop_um"]), mpp)
    slide_w, slide_h = slide.dimensions

    gallery_spec = [
        ("Connective", int(cfg["n_connective_gallery"])),
        ("Inflammatory", int(cfg["n_inflammatory_gallery"])),
        ("Neoplastic", 37),
    ]
    summary = {}
    for label, n in gallery_spec:
        selected = pick_examples(cells, label, n, rng)
        pairs = []
        records = []
        for cell in selected:
            plain, x, y = crop_nucleus(slide, cell, crop_px, slide_w, slide_h)
            outlined = draw_contour(plain, cell, (x, y), colors[label], cfg["palette"])
            pairs.append((plain, outlined, cell))
            records.append(
                {
                    "centroid": cell["centroid"],
                    "type_prob": cell["type_prob"],
                    "type": label,
                }
            )
        make_sheet(
            pairs,
            f"{label} nuclear gallery (n={len(pairs)})",
            crop_px,
            mpp,
            out / f"gallery_{label.lower()}.png",
            colors,
        )
        summary[label] = {
            "n": len(records),
            "type_prob_min": min(r["type_prob"] for r in records),
            "type_prob_max": max(r["type_prob"] for r in records),
        }
    with (out / "gallery_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    slide.close()
    print("wrote galleries to", out)


if __name__ == "__main__":
    main()
