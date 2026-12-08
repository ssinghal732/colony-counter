"""Build the figures for docs/how-it-works.md and the README.

Every figure comes from the real code in src/plate.py and src/dense_end.py, not
a re-implementation, so what the documents show is what the tool actually does.

    ./venv/bin/python -m src.figures

Output goes to docs/images/. Rebuilding needs the plate photos in
data/raw_images/, which are lab data and not in this repo.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from src import dense_end
from src.loader import load_plate_image
from src.plate import (WORK_WIDTH, _shrink, detect_plate, otsu_threshold,
                       yellowness)

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw_images"
OUT = ROOT / "docs" / "images"

MAIN = "IMG_0375"        # the plate the walkthrough follows
DENSE = "IMG_0277"       # the one where hole filling does something visible

INK = "#1a1a1a"
ACCENT = "#c0392b"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.edgecolor": "#999999",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def photo(image_id: str):
    return load_plate_image(next(RAW.glob(image_id + ".*"))).rgb


def save(fig, name: str) -> Path:
    path = OUT / name
    fig.savefig(path, dpi=170, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"  {path.relative_to(ROOT)}")
    return path


def fig_pixels() -> None:
    """A photo, and a handful of its actual numbers."""
    rgb = photo(MAIN)
    small, _ = _shrink(rgb, 500)

    # A patch straddling the edge of the dish, so both agar and bench show up.
    plate = detect_plate(rgb)
    step = max(1, round(rgb.shape[1] / 500))
    cx = int(plate.center_x / step)
    cy = int(plate.center_y / step)
    r = int(plate.radius / step)
    y0, x0 = cy, cx - r - 3
    patch = small[y0:y0 + 6, x0:x0 + 6].astype(int)

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 5),
                                      gridspec_kw={"width_ratios": [1, 1.15]})
    left.imshow(small.astype(np.uint8))
    left.add_patch(plt.Rectangle((x0, y0), 6, 6, fill=False,
                                 color=ACCENT, linewidth=1.5))
    left.set_axis_off()
    left.set_title("One photo", loc="left", fontsize=10)

    right.imshow(patch.astype(np.uint8), interpolation="nearest")
    for i in range(6):
        for j in range(6):
            r_, g_, b_ = patch[i, j]
            shade = "white" if (int(r_) + int(g_) + int(b_)) / 3 < 128 else INK
            right.text(j, i, f"{r_}\n{g_}\n{b_}", ha="center", va="center",
                       fontsize=6.5, color=shade, linespacing=1.1)
    right.set_axis_off()
    right.set_title("36 of those pixels, with their red, green, and blue values",
                    loc="left", fontsize=10)
    save(fig, "01-pixels.png")


def fig_yellowness() -> None:
    rgb = photo(MAIN)
    small, _ = _shrink(rgb, WORK_WIDTH)
    yellow = yellowness(small)

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 6.5))
    left.imshow(small.astype(np.uint8))
    left.set_title("The photo", loc="left", fontsize=10)
    shown = right.imshow(yellow, cmap="magma")
    right.set_title("How yellow each pixel is", loc="left", fontsize=10)
    for panel in (left, right):
        panel.set_axis_off()
    bar = fig.colorbar(shown, ax=right, fraction=0.046, pad=0.03)
    bar.ax.tick_params(labelsize=7)
    save(fig, "02-yellowness.png")


def fig_histogram() -> None:
    rgb = photo(MAIN)
    small, _ = _shrink(rgb, WORK_WIDTH)
    yellow = yellowness(small)
    cut = otsu_threshold(yellow)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    counts, edges = np.histogram(yellow, bins=140)
    centers = (edges[:-1] + edges[1:]) / 2
    ax.fill_between(centers, counts, color="#b9c6d4", linewidth=0)
    ax.axvline(cut, color=ACCENT, linewidth=1.8)
    ax.text(cut, ax.get_ylim()[1] * 0.55, f"  Cutoff, chosen at {cut:.0f}",
            color=ACCENT, fontsize=9, va="center")
    ax.annotate("The bench", xy=(centers[np.argmax(counts)], max(counts)),
                xytext=(-18, -34), textcoords="offset points", fontsize=9,
                ha="right", arrowprops=dict(arrowstyle="-", color="#666666"))
    right_lump = centers[(centers > cut)][np.argmax(counts[centers > cut])]
    ax.annotate("The dish", xy=(right_lump, counts[centers == right_lump][0]),
                xytext=(30, 26), textcoords="offset points", fontsize=9,
                arrowprops=dict(arrowstyle="-", color="#666666"))
    ax.set_yscale("log")
    ax.set_xlabel("Yellowness")
    ax.set_ylabel("Number of pixels")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "03-histogram.png")


def fig_mask() -> None:
    """Yellowness beside the mask, so the cutoff is visible as a step.

    Laid out side by side rather than as one tall picture: a portrait image at
    full column width comes out taller than a letter page, so it splits across
    two of them.
    """
    rgb = photo(MAIN)
    small, _ = _shrink(rgb, WORK_WIDTH)
    yellow = yellowness(small)
    mask = yellow > otsu_threshold(yellow)

    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 6.2))
    left.imshow(yellow, cmap="magma")
    left.set_title("How yellow each pixel is", loc="left", fontsize=10)
    right.imshow(mask, cmap="gray")
    right.set_title("The same thing, above and below the cutoff",
                    loc="left", fontsize=10)
    for panel in (left, right):
        panel.set_axis_off()
    save(fig, "04-mask.png")


def fig_holes() -> None:
    rgb = photo(DENSE)
    small, step = _shrink(rgb, WORK_WIDTH)
    plate = detect_plate(rgb)
    mask = yellowness(small) > otsu_threshold(yellowness(small))
    holes = ndimage.binary_fill_holes(mask) & ~mask

    cx, cy, r = plate.center_x / step, plate.center_y / step, plate.radius / step
    box = (slice(int(cy - r), int(cy + r)), slice(int(cx - r), int(cx + r)))

    fig, panels = plt.subplots(1, 3, figsize=(11.5, 4.4))
    panels[0].imshow(small[box].astype(np.uint8))
    panels[0].set_title("The plate", loc="left", fontsize=10)
    panels[1].imshow(mask[box], cmap="gray")
    panels[1].set_title("The mask, with gaps in it", loc="left", fontsize=10)
    panels[2].imshow(holes[box], cmap="gray")
    panels[2].set_title("Just the gaps that get filled", loc="left", fontsize=10)
    for panel in panels:
        panel.set_axis_off()
    save(fig, "05-holes.png")


def fig_circle() -> None:
    """The cleaned blob beside the circle it produces.

    Side by side for the same reason as the mask figure: one portrait image at
    column width runs taller than a page.
    """
    rgb = photo(MAIN)
    plate = detect_plate(rgb)
    small, _ = _shrink(rgb, WORK_WIDTH)
    mask = ndimage.binary_fill_holes(
        yellowness(small) > otsu_threshold(yellowness(small)))
    labels, count = ndimage.label(mask)
    sizes = ndimage.sum_labels(mask, labels, index=range(1, count + 1))
    blob = labels == (int(np.argmax(sizes)) + 1)

    step = max(1, round(max(rgb.shape[:2]) / 800))
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 6.2))
    left.imshow(blob, cmap="gray")
    left.set_title("The blob that is left", loc="left", fontsize=10)
    right.imshow(rgb[::step, ::step])
    right.add_patch(plt.Circle((plate.center_x / step, plate.center_y / step),
                               plate.radius / step, fill=False,
                               color=ACCENT, linewidth=1.8))
    right.plot(plate.center_x / step, plate.center_y / step, marker="+",
               color=ACCENT, markersize=13, markeredgewidth=1.6)
    right.set_title("Its center and radius, back on the photo",
                    loc="left", fontsize=10)
    for panel in (left, right):
        panel.set_axis_off()
    save(fig, "06-circle.png")


def fig_contact() -> None:
    """A sample of the check sheets, so the document shows more than one plate.

    Laid out 6 by 2 rather than 4 by 3 to keep it wide. Figures taller than
    about 90mm do not fit in the space left on a page and jump to the next one,
    leaving a gap behind them.
    """
    ids = [r["image_id"] for r in
           csv.DictReader(open(ROOT / "data" / "metadata" / "images.csv"))]
    picked = ids[:4] + ids[20:24] + ids[40:44]

    fig, panels = plt.subplots(2, 6, figsize=(15, 5.6))
    for panel, image_id in zip(panels.flat, picked):
        rgb = photo(image_id)
        plate = detect_plate(rgb)
        step = max(1, round(max(rgb.shape[:2]) / 320))
        panel.imshow(rgb[::step, ::step])
        panel.add_patch(plt.Circle(
            (plate.center_x / step, plate.center_y / step),
            plate.radius / step, fill=False, color=ACCENT, linewidth=1.2))
        panel.set_title(image_id, fontsize=8)
        panel.set_axis_off()
    save(fig, "07-contact.png")


def fig_rim() -> None:
    """The dense-end mask before and after the rim fix. Used in the README.

    The first version looked at the inner 90% of the dish. INSET is the only
    thing that differs between the two masks.
    """
    rgb = photo(MAIN)
    plate = detect_plate(rgb)
    reach = plate.radius * 1.04

    def crop(image, step):
        return image[int((plate.center_y - reach) / step):int((plate.center_y + reach) / step),
                     int((plate.center_x - reach) / step):int((plate.center_x + reach) / step)]

    fig, panels = plt.subplots(1, 3, figsize=(11.5, 4.4))
    panels[0].imshow(crop(rgb[::4, ::4], 4))
    panels[0].set_title("The plate", loc="left", fontsize=10)

    shipped = dense_end.INSET
    for panel, inset, title in ((panels[1], 0.90, "What the first version marked"),
                                (panels[2], shipped, "After the fix")):
        dense_end.INSET = inset
        mask, _, step = dense_end.colony_mask(rgb, plate)
        panel.imshow(crop(mask, step), cmap="gray", interpolation="nearest")
        panel.set_title(title, loc="left", fontsize=10)
    dense_end.INSET = shipped

    for panel in panels:
        panel.set_axis_off()
    save(fig, "08-rim.png")


def fig_problem() -> None:
    """Why missing one streak matters. Used in the README.

    The wrong names come from src/assign_labels.py, run with one streak taken
    out. This uses the photo in examples/, so it rebuilds without any lab data.
    """
    from demo import FIRST_DILUTION, PHOTO, STREAKS, STREAKS_PLATED
    from src.assign_labels import assign_labels
    from src.dense_end import DENSE_RIGHT

    missed = 2                       # the third streak from the left

    right = assign_labels(STREAKS, STREAKS_PLATED, FIRST_DILUTION, DENSE_RIGHT)
    left_over = [x for i, x in enumerate(STREAKS) if i != missed]
    wrong = assign_labels(left_over, STREAKS_PLATED, FIRST_DILUTION, DENSE_RIGHT)
    wrong_at = {t.x_center_rel: t.dilution_label for t in wrong.detected}

    rgb = load_plate_image(PHOTO).rgb
    plate = detect_plate(rgb)
    r, cx, cy = plate.radius, plate.center_x, plate.center_y
    x0, x1 = cx - r * 0.60, cx + r * 0.68       # the part of the dish shown
    y0, y1 = cy - r * 0.72, cy + r * 0.74
    labels = x0 - r * 0.62                      # row names go left of the photo

    fig, ax = plt.subplots(figsize=(8.6, 7.6))
    ax.imshow(rgb[int(y0):int(y1), int(x0):int(x1)], extent=(x0, x1, y1, y0))

    rows = [y1 + r * step for step in (0.10, 0.25)]
    names = ("The real dilution", "What the tool says if it\nmisses the third streak")
    for y, text, color in zip(rows, names, (INK, ACCENT)):
        ax.text(labels, y, text, fontsize=12, color=color, va="center")
    for x_rel, track in zip(STREAKS, right.tracks):
        x = cx - r + 2 * r * x_rel
        name = wrong_at.get(x_rel)
        off = name != track.dilution_label
        cells = (f"$10^{{{track.dilution_label}}}$",
                 "missed" if name is None else f"$10^{{{name}}}$")
        for y, text, color in zip(rows, cells, (INK, ACCENT if off else INK)):
            ax.text(x, y, text, ha="center", va="center", color=color,
                    fontsize=10.5 if name is None and y == rows[1] else 14)
    ax.plot([labels, x1], [rows[0] + r * 0.075] * 2, color="#c8c8c8", linewidth=0.8)

    # Point at the streak the README example uses.
    ax.annotate("12 colonies in\nthis streak", fontsize=12, color=INK, va="center",
                xy=(cx - r + 2 * r * STREAKS[1] - r * 0.045, cy + r * 0.38),
                xytext=(labels, cy + r * 0.38),
                arrowprops=dict(arrowstyle="->", color=INK, linewidth=1.3))

    ax.set_xlim(labels, x1)
    ax.set_ylim(rows[1] + r * 0.07, y0)
    ax.set_axis_off()
    save(fig, "09-problem.png")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    print("writing figures:")
    fig_pixels()
    fig_yellowness()
    fig_histogram()
    fig_mask()
    fig_holes()
    fig_circle()
    fig_contact()
    fig_rim()
    fig_problem()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
