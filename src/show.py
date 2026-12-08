"""Draw what the tool thinks it found, on top of the photo, so you can judge it.

This exists so nothing in this project has to be taken on trust. Any claim
about what the code can do should be checkable by looking at a picture.

Everything it writes goes into checks/, which is gitignored: these are lab
photos with marks drawn on them, so they never enter a commit.

Two ways to run it.

    ./venv/bin/python -m src.show IMG_0375

        One plate, side by side: the photo, then the photo with the circle.
        Good for looking closely at a single plate.

    ./venv/bin/python -m src.show --all

        Every plate in the answer key, nine to a page. Good for checking the
        whole set at once instead of taking my word for it.

    ./venv/bin/python -m src.show --steps IMG_0375

        The six steps that turn a photo into a circle, drawn one at a time.
        Good for understanding what the code is actually doing.

    ./venv/bin/python -m src.show --chain IMG_0375

        Everything the tool can currently do to one photo, end to end:
        find the dish, find the dense end, put a dilution on each streak.

        Read the caveat on `chain` before trusting the third panel. The
        streak positions in it come from the labeled data, not from the
        tool, because nothing finds streaks yet.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")            # draw straight to a file, never open a window
import matplotlib.pyplot as plt

from src.loader import load_plate_image
from src.plate import detect_plate

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw_images"
CHECKS = ROOT / "checks"

PER_PAGE = 9                     # 3 x 3 grid

ACCENT = "red"                   # everything the tool drew, as opposed to the photo
EMPTY = "#3b7dd8"                # a streak the tool says holds nothing


def find_photo(image_id: str) -> Path:
    """Locate a photo by its id. Most are .JPG, one is .jpeg."""
    matches = list(RAW.glob(image_id + ".*"))
    if not matches:
        raise SystemExit(f"no photo found for {image_id} in {RAW}")
    return matches[0]


def shrink(photo, target: int):
    """Make the picture small enough to look at.

    The originals are 3024 by 4032 pixels, which is far bigger than anything
    you need for eyeballing a circle. Returns the smaller picture and the
    factor it was shrunk by, because the circle has to be shrunk to match.
    """
    step = max(1, round(max(photo.shape[:2]) / target))
    return photo[::step, ::step], step


def draw_circle(panel, plate, step: int) -> None:
    """Put the tool's answer on top of the picture, in red."""
    if not plate.ok:
        return
    panel.add_patch(plt.Circle(
        (plate.center_x / step, plate.center_y / step),
        plate.radius / step,
        fill=False, color=ACCENT, linewidth=1.6,
    ))
    panel.plot(plate.center_x / step, plate.center_y / step,
               marker="+", color=ACCENT, markersize=10)


def show_one(image_id: str) -> Path:
    """One plate, photo on the left and the tool's answer on the right."""
    photo = load_plate_image(find_photo(image_id)).rgb
    plate = detect_plate(photo)
    small, step = shrink(photo, 900)

    fig, (before, after) = plt.subplots(1, 2, figsize=(11, 8))
    for panel in (before, after):
        panel.imshow(small)
        panel.set_axis_off()
    before.set_title("the photo", fontsize=11)
    draw_circle(after, plate, step)
    after.set_title("where the tool says the plate is" if plate.ok
                    else f"found nothing: {plate.problem}", fontsize=11)

    fig.suptitle(image_id, fontsize=13)
    fig.tight_layout()
    out = CHECKS / f"{image_id}.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out


def sheet(image_ids: list[str], page: int, total_pages: int) -> Path:
    """Nine plates on one page, each with the tool's circle drawn on."""
    fig, panels = plt.subplots(3, 3, figsize=(11, 14))
    for panel in panels.flat:
        panel.set_axis_off()

    for panel, image_id in zip(panels.flat, image_ids):
        photo = load_plate_image(find_photo(image_id)).rgb
        plate = detect_plate(photo)
        small, step = shrink(photo, 420)
        panel.imshow(small)
        draw_circle(panel, plate, step)
        panel.set_title(image_id if plate.ok else f"{image_id}: NOTHING FOUND",
                        fontsize=9)

    fig.suptitle(f"Where the tool says each plate is  ({page} of {total_pages})",
                 fontsize=13)
    fig.tight_layout()
    out = CHECKS / f"all_plates_{page:02d}.png"
    fig.savefig(out, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return out


def all_plates() -> list[Path]:
    """Every plate in the answer key, in order, nine to a page."""
    rows = list(csv.DictReader(open(ROOT / "data" / "metadata" / "images.csv")))
    ids = [r["image_id"] for r in rows]
    pages = [ids[i:i + PER_PAGE] for i in range(0, len(ids), PER_PAGE)]
    written = []
    for number, chunk in enumerate(pages, start=1):
        written.append(sheet(chunk, number, len(pages)))
        print(f"  page {number} of {len(pages)}: {len(chunk)} plates")
    return written


def steps(image_id: str) -> Path:
    """Draw the six steps that turn a photo into a circle.

    Nothing here re-implements the detector. It calls the same functions
    src/plate.py uses, so what you see is what actually runs.
    """
    import numpy as np
    from scipy import ndimage
    from src.plate import _shrink, otsu_threshold, yellowness, WORK_WIDTH

    photo = load_plate_image(find_photo(image_id)).rgb
    plate = detect_plate(photo)

    small, step = _shrink(photo, WORK_WIDTH)      # the size the detector works at
    yellow = yellowness(small)                    # one number per pixel
    cut = otsu_threshold(yellow)                  # where to split yellow from grey
    mask = yellow > cut                           # true/false per pixel
    filled = ndimage.binary_fill_holes(mask)      # patch holes the colonies punched
    labels, count = ndimage.label(filled)         # number the separate blobs
    sizes = ndimage.sum_labels(filled, labels, index=range(1, count + 1))
    biggest = labels == (int(np.argmax(sizes)) + 1)

    fig, panels = plt.subplots(2, 3, figsize=(14, 10))
    a, b, c, d, e, f = panels.flat

    display, dstep = shrink(photo, 500)
    a.imshow(display)
    a.set_title("1. the photo\n3024 x 4032 numbers per colour", fontsize=10)

    b.imshow(yellow, cmap="magma")
    b.set_title("2. how yellow is each pixel\nbright = yellow, dark = grey", fontsize=10)

    counts, edges = np.histogram(yellow, bins=120)
    centres = (edges[:-1] + edges[1:]) / 2
    f_ax = c
    f_ax.fill_between(centres, counts, color="0.6")
    f_ax.axvline(cut, color=ACCENT, lw=2)
    f_ax.set_yscale("log")
    f_ax.set_title(f"3. count of pixels at each yellowness\nred line = the cut, "
                   f"chosen at {cut:.1f}", fontsize=10)
    f_ax.set_xlabel("yellowness", fontsize=8)
    f_ax.tick_params(labelsize=7)
    f_ax.set_axis_on()

    d.imshow(mask, cmap="gray")
    d.set_title("4. keep everything above the cut\nwhite = plate, black = not", fontsize=10)

    e.imshow(biggest, cmap="gray")
    e.set_title("5. fill the holes, keep the biggest blob", fontsize=10)

    f.imshow(display)
    draw_circle(f, plate, dstep)
    f.set_title(f"6. centre and size of that blob\nradius {plate.radius:.0f} pixels",
                fontsize=10)

    for panel in (a, b, d, e, f):
        panel.set_axis_off()

    fig.suptitle(f"How the tool finds the plate: {image_id}", fontsize=14)
    fig.tight_layout()
    out = CHECKS / f"steps_{image_id}.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out


def chain(image_id: str) -> Path:
    """The whole tool on one photo: dish, dense end, dilution per streak.

    HONEST LIMIT, and it matters for reading the third panel.

    The first two panels run on nothing but the photo. The third cannot,
    because putting a dilution on a streak needs to know where the streaks
    are, and finding streaks is not built. So the streak positions drawn in
    panel three are the ones Shivam clicked during labeling, read out of
    positions.csv. Only the dilution names on them come from the code.

    When track detection exists this function should switch to using it, and
    this comment should go.
    """
    import numpy as np
    from src.assign_labels import assign_labels
    from src.dense_end import colony_mask, guess_dense_end

    rgb = load_plate_image(find_photo(image_id)).rgb
    plate = detect_plate(rgb)
    guess = guess_dense_end(rgb, plate)

    meta = {r["image_id"]: r for r in
            csv.DictReader(open(ROOT / "data" / "metadata" / "images.csv"))}
    if image_id not in meta:
        raise SystemExit(f"{image_id} is not in the labeled set, so panel 3 has no input")
    row = meta[image_id]
    clicked = {int(r["track_index"]): float(r["x_center_rel"])
               for r in csv.DictReader(open(ROOT / "data" / "metadata" / "positions.csv"))
               if r["image_id"] == image_id}
    truth = {int(r["track_index"]): r
             for r in csv.DictReader(open(ROOT / "data" / "metadata" / "tracks.csv"))
             if r["image_id"] == image_id}

    # Only hand the assigner the streaks that actually carry colonies, which
    # is what a working detector would find. Positions are converted from
    # fraction-of-plate back into pixels using the plate the tool detected.
    visible = [k for k in sorted(clicked) if truth[k]["is_visible"] == "True"]
    peaks = [plate.left_px + clicked[k] * 2 * plate.radius for k in visible]
    result = assign_labels(
        peaks=peaks,
        n_tracks_plated=int(row["n_tracks_plated"]),
        dilution_start=int(row["dilution_start"]),
        direction=guess.direction,
    )

    small, step = shrink(rgb, 620)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15, 7))

    a.imshow(small)
    draw_circle(a, plate, step)
    a.set_title("1. Find the dish\nfrom the photo alone", fontsize=10, loc="left")

    mask, _, mstep = colony_mask(rgb, plate)
    b.imshow(mask, cmap="gray")
    dense_x = (plate.center_x / mstep) + (plate.radius / mstep) * (
        0.75 if guess.direction == "dense_right" else -0.75)
    b.plot([dense_x], [plate.center_y / mstep], marker="v", color=ACCENT,
           markersize=18)
    b.axvline(plate.center_x / mstep, color="#888888", lw=0.8)
    agrees = "agrees with your label" if guess.direction == row["direction_truth"] \
        else "DISAGREES with your label"
    b.set_title(f"2. Find the dense end\nsays {guess.direction}, {agrees}",
                fontsize=10, loc="left")

    c.imshow(small)
    for track in result.tracks:
        x = (plate.left_px + clicked[track.track_index] * 2 * plate.radius) / step
        color = ACCENT if track.detected else EMPTY
        c.axvline(x, color=color, lw=1.2, alpha=0.85)
        count = truth[track.track_index]["colonies_truth"]
        c.text(x, small.shape[0] * 0.045, f"$10^{{{track.dilution_label}}}$",
               color=color, fontsize=9, ha="center",
               bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))
        c.text(x, small.shape[0] * 0.965, count, color=color, fontsize=8,
               ha="center",
               bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    c.set_title("3. Put a dilution on each streak\nred = has colonies, blue = empty. "
                "counts along the bottom are yours",
                fontsize=10, loc="left")

    for panel in (a, b, c):
        panel.set_axis_off()
    fig.suptitle(f"{image_id}: everything the tool can do today.\n"
                 "Panel 3 uses streak positions you clicked, because nothing finds them yet.",
                 fontsize=11, y=1.04)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = CHECKS / f"chain_{image_id}.png"
    fig.savefig(out, dpi=115, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    CHECKS.mkdir(exist_ok=True)
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    if sys.argv[1] == "--steps":
        for image_id in sys.argv[2:]:
            print(steps(image_id))
        return 0
    if sys.argv[1] == "--chain":
        for image_id in sys.argv[2:]:
            print(chain(image_id))
        return 0
    if sys.argv[1] == "--all":
        for path in all_plates():
            print(path)
        return 0
    for image_id in sys.argv[1:]:
        print(show_one(image_id))
    return 0


if __name__ == "__main__":
    sys.exit(main())
