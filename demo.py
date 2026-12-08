"""Run the steps that are built on one real plate photo.

    ./venv/bin/python demo.py            prints each step, saves a picture
    ./venv/bin/python demo.py --smudge   shows what happens when a step stops

The tool can't find the streaks yet. So the streak positions below are ones I
clicked by hand, and everything else is worked out from the photo.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")            # draw straight to a file, never open a window
import matplotlib.pyplot as plt

from src.assign_labels import assign_labels
from src.dense_end import DENSE_RIGHT, guess_dense_end
from src.loader import load_plate_image
from src.plate import detect_plate

HERE = Path(__file__).resolve().parent
PHOTO = HERE / "examples" / "plate.jpg"
PICTURE = HERE / "checks" / "demo.png"

# Clicked by hand, as a fraction of the dish width from its left edge.
STREAKS = [0.267, 0.366, 0.480, 0.570, 0.664, 0.768]
SMUDGE = 0.860                   # something that isn't a streak

# Read off the label on the dish, which says "-1 -> -6".
STREAKS_PLATED = 6
FIRST_DILUTION = -1


def main() -> int:
    positions = STREAKS + ([SMUDGE] if "--smudge" in sys.argv[1:] else [])

    photo = load_plate_image(PHOTO)
    print(f"[load]   {PHOTO.relative_to(HERE)}, {photo.width} by {photo.height} pixels")

    plate = detect_plate(photo.rgb)
    if not plate.ok:
        print(f"[plate]  STOP  {plate.problem}")
        return 1
    print(f"[plate]  center ({plate.center_x:.0f}, {plate.center_y:.0f}), "
          f"radius {plate.radius:.0f} pixels")

    guess = guess_dense_end(photo.rgb, plate)
    if not guess.ok:
        print(f"[dense]  STOP  {guess.problem}")
        return 1
    side = "right" if guess.direction == DENSE_RIGHT else "left"
    print(f"[dense]  the dense end looks like the {side} side (a person should confirm)")

    print(f"[find]   not built yet, using {len(positions)} positions")
    result = assign_labels(positions, STREAKS_PLATED, FIRST_DILUTION, guess.direction)
    if not result.ok:
        print(f"[label]  STOP  {result.problem}")
        return 1
    names = [f"10^{track.dilution_label}" for track in result.tracks]
    print(f"[label]  left to right: {', '.join(names)}")
    print("[count]  not started")

    draw(photo.rgb, plate, side, result)
    print(f"[saved]  {PICTURE.relative_to(HERE)}")
    return 0


def draw(rgb, plate, side, result) -> None:
    """Put what the tool worked out on top of the photo."""
    red = "#c0392b"
    r, cx, cy = plate.radius, plate.center_x, plate.center_y
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(rgb)
    ax.add_patch(plt.Circle((cx, cy), r, fill=False, color=red, linewidth=2))

    top = cy - r * 1.13
    for track in result.tracks:
        x = cx - r + 2 * r * track.x_center_rel
        ax.plot([x, x], [top + r * 0.03, cy - r * 0.66], color=red, linewidth=1)
        ax.text(x, top, f"$10^{{{track.dilution_label}}}$", ha="center", va="bottom",
                fontsize=11, color=red)

    out = 1 if side == "right" else -1
    ax.annotate("Dense\nend", xy=(cx + out * r * 1.02, cy), xytext=(cx + out * r * 1.36, cy),
                va="center", ha="center", fontsize=12, color=red,
                arrowprops=dict(arrowstyle="->", color=red, linewidth=1.6))

    ax.set_xlim(cx - r * 1.3, cx + r * 1.58)
    ax.set_ylim(cy + r * 1.07, cy - r * 1.31)
    ax.set_axis_off()
    PICTURE.parent.mkdir(exist_ok=True)
    fig.savefig(PICTURE, dpi=150, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
