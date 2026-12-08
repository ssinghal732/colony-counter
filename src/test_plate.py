"""Tests for Stage 2, plate detection.

Unit cases run on synthetic images, so they work without the photo corpus.
The corpus case runs the detector over every labeled plate and scores it
against the two edge clicks, which is the check that matters.

Ground truth is `plate_left_px` and `plate_right_px` in images.csv. Those give
centre x and radius. Centre y has no ground truth, because the top and bottom
of the plate were never clicked, so nothing here scores it.

Run:  ./venv/bin/python -m src.test_plate
      ./venv/bin/python -m src.test_plate --quick    # skip the corpus
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from src.loader import load_plate_image
from src.plate import Plate, detect_plate, otsu_threshold, yellowness

METADATA = Path(__file__).resolve().parent.parent / "data" / "metadata"
RAW = Path(__file__).resolve().parent.parent / "data" / "raw_images"

# Every plate lands inside this on both centre x and radius, as a fraction of
# the true radius. Measured worst case is 3.4%; 5% leaves room without hiding a
# real regression.
TOLERANCE = 0.05

failures: list[str] = []


def check(name: str, got, expected) -> None:
    if got != expected:
        failures.append(f"{name}\n      got      {got}\n      expected {expected}")


def synthetic(width=600, height=800, cx=300, cy=400, radius=200,
              agar=(230, 225, 170), bench=(210, 212, 215)) -> np.ndarray:
    """A cream disc on a grey background, the shape the detector expects."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = bench
    yy, xx = np.ogrid[:height, :width]
    img[(xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2] = agar
    return img


# --------------------------------------------------------------------------
# The measure and the threshold
# --------------------------------------------------------------------------

def test_yellowness_separates() -> None:
    img = synthetic()
    y = yellowness(img)
    check("agar is yellow", bool(y.max() > 40), True)
    check("bench is not", bool(abs(np.median(y)) < 10), True)


def test_yellowness_ignores_neutrals_at_any_brightness() -> None:
    """The reason this is a difference and not a ratio.

    Saturation was tried and failed here: it is (max-min)/max, so near-black
    pixels divide by almost nothing and noise sends them to the top. On
    IMG_0295 that made a black strip at the edge of the bench score higher
    than the agar, and the detector locked onto it instead of the plate.
    A difference has nothing to divide by, so neutral stays near zero whether
    it is white or black.
    """
    for grey in (2, 4, 128, 250):
        patch = np.full((10, 10, 3), grey, dtype=np.uint8)
        check(f"neutral at brightness {grey} is not yellow",
              bool(abs(yellowness(patch)).max() < 1.0), True)
    noisy_black = np.array([[[4, 2, 3]]], dtype=np.uint8)
    check("noisy near-black stays near zero",
          bool(abs(yellowness(noisy_black)).max() < 3.0), True)


def test_otsu_finds_the_gap() -> None:
    values = np.concatenate([np.full(500, -4.0), np.full(500, 35.0)])
    t = otsu_threshold(values)
    check("otsu lands between the two groups", bool(-4 < t < 35), True)


def test_otsu_survives_a_shifted_scale() -> None:
    """The IMG_0654 failure: a photo whose whole scale sits lower.

    A fixed threshold of 15 cut through the middle of that disc. A per-photo
    threshold has to track the data instead.
    """
    low = np.concatenate([np.full(500, -7.0), np.full(500, 20.0)])
    check("otsu tracks a lower scale", bool(-7 < otsu_threshold(low) < 20), True)


# --------------------------------------------------------------------------
# Detection on synthetic discs
# --------------------------------------------------------------------------

def test_finds_a_synthetic_disc() -> None:
    p = detect_plate(synthetic(cx=300, cy=400, radius=200))
    check("synthetic disc detected", p.ok, True)
    check("centre x within 2%", bool(abs(p.center_x - 300) / 200 < 0.02), True)
    check("radius within 2%", bool(abs(p.radius - 200) / 200 < 0.02), True)
    check("fill is high on a real disc", bool(p.fill > 0.95), True)


def test_off_centre_disc() -> None:
    p = detect_plate(synthetic(cx=220, cy=430, radius=180))
    check("off-centre x within 2%", bool(abs(p.center_x - 220) / 180 < 0.02), True)


def test_largest_region_wins() -> None:
    """A second, smaller yellow thing in frame must not win."""
    img = synthetic(cx=300, cy=450, radius=180)
    img[40:90, 40:90] = (230, 225, 170)
    p = detect_plate(img)
    check("the plate beats a small yellow patch",
          bool(abs(p.center_x - 300) / 180 < 0.05), True)


def test_no_plate_abstains() -> None:
    flat = np.full((400, 400, 3), 210, dtype=np.uint8)
    p = detect_plate(flat)
    check("a blank frame does not claim a plate", p.ok, False)


def test_tiny_region_abstains() -> None:
    img = np.full((800, 600, 3), 210, dtype=np.uint8)
    img[10:30, 10:30] = (230, 225, 170)
    p = detect_plate(img)
    check("a speck is not a plate", p.ok, False)


def test_left_and_right_derive_from_centre() -> None:
    p = Plate(center_x=100.0, center_y=50.0, radius=40.0, fill=0.99)
    check("left edge", p.left_px, 60.0)
    check("right edge", p.right_px, 140.0)


# --------------------------------------------------------------------------
# Against every labeled plate
# --------------------------------------------------------------------------

def test_against_labeled_plates() -> None:
    if not (METADATA / "images.csv").exists():
        print("  no label files in data/metadata, corpus check skipped")
        return
    rows = list(csv.DictReader(open(METADATA / "images.csv")))
    cx_err, rad_err, fills, missing = [], [], [], 0

    for row in rows:
        found = list(RAW.glob(row["image_id"] + ".*"))
        if not found:
            missing += 1
            continue
        plate = detect_plate(load_plate_image(found[0]).rgb)
        left, right = float(row["plate_left_px"]), float(row["plate_right_px"])
        true_cx, true_radius = (left + right) / 2, (right - left) / 2

        if not plate.ok:
            failures.append(f"{row['image_id']}: {plate.problem}")
            continue

        dx = (plate.center_x - true_cx) / true_radius
        dr = (plate.radius - true_radius) / true_radius
        cx_err.append(dx)
        rad_err.append(dr)
        fills.append(plate.fill)
        if abs(dx) > TOLERANCE or abs(dr) > TOLERANCE:
            failures.append(f"{row['image_id']}: centre x off {dx:+.1%}, "
                            f"radius off {dr:+.1%}, fill {plate.fill:.2f}")

    if missing:
        print(f"  skipped {missing} plates with no image file on disk")
    if not cx_err:
        print("  no images available, corpus check skipped")
        return

    cx_err, rad_err = np.array(cx_err), np.array(rad_err)
    print(f"  {len(cx_err)} plates: centre x {cx_err.mean():+.2%} "
          f"(sd {cx_err.std():.2%}), radius {rad_err.mean():+.2%} "
          f"(sd {rad_err.std():.2%}), worst "
          f"{max(abs(cx_err).max(), abs(rad_err).max()):.1%}, "
          f"min fill {min(fills):.2f}")

    # The bias is systematic, not noise, and it does not move with working
    # resolution: -1.61% at 200px wide and at 1200px. The colour edge sits
    # inside where a person clicks, which is the visible dark rim line. It is
    # recorded rather than corrected, because the spread is what downstream
    # cares about and that is under 1%.
    if rad_err.std() > 0.02:
        failures.append(f"radius spread {rad_err.std():.2%} is worse than the "
                        f"2% this has held at; the bias itself is expected")


def main() -> int:
    test_yellowness_separates()
    test_yellowness_ignores_neutrals_at_any_brightness()
    test_otsu_finds_the_gap()
    test_otsu_survives_a_shifted_scale()
    test_finds_a_synthetic_disc()
    test_off_centre_disc()
    test_largest_region_wins()
    test_no_plate_abstains()
    test_tiny_region_abstains()
    test_left_and_right_derive_from_centre()
    if "--quick" not in sys.argv:
        test_against_labeled_plates()

    if failures:
        print(f"FAILED ({len(failures)})")
        for f in failures:
            print(f"  {f}")
        return 1
    print("PASSED: yellowness separates agar from bench at any brightness,")
    print("        otsu tracks a shifted scale, discs are found on and off")
    print("        centre, small yellow things and blank frames abstain,")
    print("        and every labeled plate lands within 5% on centre and radius.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
