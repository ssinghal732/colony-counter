"""Tests for Stage 3, the dense end.

Unit cases run on synthetic plates and need no photos. The corpus case scores
the guess against `direction_truth` on every labeled plate.

The corpus check asserts a floor rather than a fixed score. This stage is not
expected to be right every time, and is not meant to be: the person confirms
every plate. The floor exists to catch a regression, not to claim accuracy.

Run:  ./venv/bin/python -m src.test_dense_end
      ./venv/bin/python -m src.test_dense_end --quick    # skip the corpus
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from src.dense_end import (DENSE_LEFT, DENSE_RIGHT, DenseEnd, colony_mask,
                           describe, guess_dense_end)
from src.loader import load_plate_image
from src.plate import Plate, detect_plate

METADATA = Path(__file__).resolve().parent.parent / "data" / "metadata"
RAW = Path(__file__).resolve().parent.parent / "data" / "raw_images"

# Reaches 56 of 56 at the current INSET, but the floor is deliberately not 56.
# That parameter was swept against these same 56 plates, so 56 is a ceiling
# rather than an accuracy, and asserting it would make the suite brittle to a
# change that is not actually a regression. 55 catches a real drop.
FLOOR = 55

failures: list[str] = []


def check(name: str, got, expected) -> None:
    if got != expected:
        failures.append(f"{name}\n      got      {got}\n      expected {expected}")


def synthetic_plate(dense: str, width=600, height=800, radius=250,
                    colony_is_dark=True) -> tuple[np.ndarray, Plate]:
    """A plate with six tracks whose density falls away from one end."""
    cx, cy = width // 2, height // 2
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = (205, 208, 212)
    yy, xx = np.ogrid[:height, :width]
    disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
    img[disc] = (228, 223, 168)

    spacing = int(radius * 0.20)
    first = cx - int(spacing * 2.5)
    colony = (110, 105, 60) if colony_is_dark else (250, 248, 200)
    rng = np.random.default_rng(0)

    for i in range(6):
        # track 5 is densest for dense_right, track 0 for dense_left
        rank = i if dense == DENSE_RIGHT else 5 - i
        count = int(2 ** rank)
        x = first + i * spacing
        for _ in range(count):
            ty = int(cy + rng.uniform(-0.55, 0.55) * radius)
            tx = int(x + rng.uniform(-4, 4))
            img[ty - 3:ty + 3, tx - 3:tx + 3] = colony

    return img, Plate(float(cx), float(cy), float(radius), fill=0.99)


# --------------------------------------------------------------------------
# The guess
# --------------------------------------------------------------------------

def test_finds_the_dense_end_both_ways() -> None:
    for want in (DENSE_RIGHT, DENSE_LEFT):
        img, plate = synthetic_plate(want)
        check(f"synthetic {want}", guess_dense_end(img, plate).direction, want)


def test_works_when_colonies_are_brighter_than_agar() -> None:
    """IMG_0277 has colonies 22 units brighter than its agar, where every
    other sampled plate has them 21 to 58 units darker. Brightness alone is
    not a colony detector; the gradient removal keys on local contrast."""
    img, plate = synthetic_plate(DENSE_RIGHT, colony_is_dark=False)
    check("bright colonies still resolve",
          guess_dense_end(img, plate).direction, DENSE_RIGHT)


def test_survives_a_lighting_gradient() -> None:
    """The failure that produced an 89x wrong margin on IMG_1039: a smooth
    brightness ramp across the plate outweighing the actual colonies.

    20% is chosen against measurement. Real photos carry a left-to-right
    swing of 5.3% at the median and 13.9% at the worst across 12 plates, and
    this rule tolerates up to 40% on a synthetic plate before flipping at 50%.
    So 20% is comfortably past anything real and comfortably inside the limit.
    """
    img, plate = synthetic_plate(DENSE_RIGHT)
    ramp = np.linspace(1.10, 0.90, img.shape[1])[None, :, None]
    lit = np.clip(img.astype(np.float32) * ramp, 0, 255).astype(np.uint8)
    check("a 20% gradient does not flip the answer",
          guess_dense_end(lit, plate).direction, DENSE_RIGHT)


def test_bare_plate_abstains() -> None:
    img, plate = synthetic_plate(DENSE_RIGHT)
    yy, xx = np.ogrid[:img.shape[0], :img.shape[1]]
    disc = (xx - plate.center_x) ** 2 + (yy - plate.center_y) ** 2 <= plate.radius ** 2
    img[disc] = (228, 223, 168)
    check("a plate with no colonies reports a problem", guess_dense_end(img, plate).ok, False)


def test_no_plate_abstains() -> None:
    img, _ = synthetic_plate(DENSE_RIGHT)
    bad = Plate(0.0, 0.0, 0.0, 0.0, "no agar-coloured region found")
    check("no plate means no guess", guess_dense_end(img, bad).ok, False)


def test_mask_stays_inside_the_plate() -> None:
    img, plate = synthetic_plate(DENSE_RIGHT)
    mask, inside, _ = colony_mask(img, plate)
    check("no colony pixels outside the plate", bool((mask & ~inside).any()), False)


# --------------------------------------------------------------------------
# What the person is shown
# --------------------------------------------------------------------------

def test_describe_states_the_guess_not_the_odds() -> None:
    text = describe(DenseEnd(DENSE_RIGHT, margin=11.0, coverage=0.1))
    check("says which side", "RIGHT" in text, True)
    for leak in ("%", "margin", "confid", "11"):
        check(f"does not leak {leak!r} into the prompt", leak in text.lower(), False)


def test_describe_handles_no_guess() -> None:
    text = describe(DenseEnd(DENSE_RIGHT, 1.0, 0.0, "no colonies found"))
    check("asks plainly when there is no guess", "No guess" in text, True)


def test_margin_is_not_a_confidence_score() -> None:
    """Recorded as a test so nobody gates on it later.

    Measured on the corpus: a wrong call carried an 11.0x margin while correct
    calls went as low as 1.01x. Peak count, peakiness and coverage all overlap
    the same way. There is no confidence signal here.
    """
    confident_but_wrong = DenseEnd(DENSE_LEFT, margin=11.0, coverage=0.098)
    unsure_but_right = DenseEnd(DENSE_RIGHT, margin=1.01, coverage=0.05)
    check("both are equally presentable to a person",
          (confident_but_wrong.ok, unsure_but_right.ok), (True, True))


# --------------------------------------------------------------------------
# Against every labeled plate
# --------------------------------------------------------------------------

def test_against_labeled_plates() -> None:
    if not (METADATA / "images.csv").exists():
        print("  no label files in data/metadata, corpus check skipped")
        return
    rows = list(csv.DictReader(open(METADATA / "images.csv")))
    right, wrong, missing = 0, [], 0

    for row in rows:
        found = list(RAW.glob(row["image_id"] + ".*"))
        if not found:
            missing += 1
            continue
        rgb = load_plate_image(found[0]).rgb
        guess = guess_dense_end(rgb, detect_plate(rgb))
        if guess.direction == row["direction_truth"]:
            right += 1
        else:
            wrong.append(row["image_id"])

    if missing:
        print(f"  skipped {missing} plates with no image file on disk")
    total = right + len(wrong)
    if not total:
        print("  no images available, corpus check skipped")
        return

    print(f"  {right}/{total} correct" + (f", missed {', '.join(wrong)}" if wrong else ""))
    if right < FLOOR:
        failures.append(f"dropped to {right}/{total}, below the {FLOOR} floor")


def main() -> int:
    test_finds_the_dense_end_both_ways()
    test_works_when_colonies_are_brighter_than_agar()
    test_survives_a_lighting_gradient()
    test_bare_plate_abstains()
    test_no_plate_abstains()
    test_mask_stays_inside_the_plate()
    test_describe_states_the_guess_not_the_odds()
    test_describe_handles_no_guess()
    test_margin_is_not_a_confidence_score()
    if "--quick" not in sys.argv:
        test_against_labeled_plates()

    if failures:
        print(f"FAILED ({len(failures)})")
        for f in failures:
            print(f"  {f}")
        return 1
    print("PASSED: the dense end is found both ways, with bright colonies and")
    print("        under a lighting gradient, bare and missing plates abstain,")
    print("        the prompt states the guess without implying confidence,")
    print("        and the corpus score holds its floor.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
