"""Run the canonical loader over the whole corpus and assert it is correct.

This is a pass/fail check, not a spot inspection. If it passes, orientation
stops being something anyone downstream has to think about.

The core check compares the loader against an independent implementation:
the loader goes through PIL's `exif_transpose`, while the check rotates the
raw stored pixels with numpy according to the EXIF flag. Two different code
paths reaching the same array is evidence; the loader agreeing with itself
would not be.

Run:  ./venv/bin/python -m src.verify_loader
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from src.loader import NORMALISE_K, corpus_paths, load_plate_image

RAW_IMAGES = Path(__file__).resolve().parent.parent / "data" / "raw_images"

# numpy rot90 turns counter-clockwise k times. Expressed per EXIF flag.
K_BY_FLAG = {1: 0, 3: 2, 6: -1, 8: 1}

# After EXIF plus the per-flag normalisation, every photo should be portrait
# with the tracks running vertical.


def check(image_path: Path):
    """Check one image. Returns (loaded image, failure messages).

    An empty failure list means it passed. The loaded image comes back so the
    caller can gather stats without decoding the JPEG a second time.
    """
    failures = []
    img = load_plate_image(image_path)
    flag = img.exif_orientation

    if img.rgb.dtype != np.uint8:
        failures.append(f"dtype is {img.rgb.dtype}, expected uint8")
    if img.rgb.ndim != 3 or img.rgb.shape[2] != 3:
        failures.append(f"shape is {img.rgb.shape}, expected (h, w, 3)")
    if img.capture_datetime is None:
        failures.append("capture_datetime is None")
    if flag not in K_BY_FLAG:
        failures.append(f"unhandled EXIF orientation flag {flag!r}")
        return img, failures

    # Normalisation puts every photo in the same arrangement, so anything
    # landscape means a rotation was missed.
    if not img.is_portrait:
        failures.append(f"flag {flag} came out landscape: {img.width}x{img.height}")

    # Independent implementation: rotate the stored pixels ourselves, EXIF
    # correction plus normalisation, and require the same pixels.
    with Image.open(image_path) as raw:
        stored = np.asarray(raw.convert("RGB"), dtype=np.uint8)
    expected = np.rot90(stored, k=K_BY_FLAG[flag] + NORMALISE_K[flag])
    if expected.shape != img.rgb.shape:
        failures.append(
            f"shape disagrees with numpy rotation: "
            f"loader {img.rgb.shape}, expected {expected.shape}"
        )
    elif not np.array_equal(expected, img.rgb):
        differing = int(np.count_nonzero(expected != img.rgb))
        failures.append(f"pixels disagree with numpy rotation ({differing} values)")

    return img, failures


def main() -> int:
    paths = corpus_paths(RAW_IMAGES)
    if not paths:
        print(f"No images found in {RAW_IMAGES}")
        return 1

    print(f"Verifying the canonical loader over {len(paths)} images\n")

    flags: Counter[int | None] = Counter()
    total_k: Counter[int] = Counter()
    shapes: Counter[tuple[int, int]] = Counter()
    days: Counter[str] = Counter()
    failed: list[tuple[str, list[str]]] = []

    for i, p in enumerate(paths, 1):
        img, problems = check(p)
        flags[img.exif_orientation] += 1
        total_k[(K_BY_FLAG[img.exif_orientation] + img.normalise_k) % 4] += 1
        shapes[(img.width, img.height)] += 1
        if img.capture_datetime:
            days[img.capture_datetime.date().isoformat()] += 1
        if problems:
            failed.append((p.name, problems))
        if i % 50 == 0 or i == len(paths):
            print(f"  {i}/{len(paths)}")

    print("\nEXIF orientation flags found:")
    for flag, n in sorted(flags.items(), key=lambda kv: -kv[1]):
        print(f"  flag {flag}: {n}")

    print("\nTotal rotation from the stored pixels, all flags combined:")
    for k, n in sorted(total_k.items()):
        print(f"  rot90 k={k}: {n}")
    if len(total_k) == 1:
        k = next(iter(total_k))
        print(f"  Every photo needs the same turn, k={k}. The EXIF flag records how")
        print("  the phone thought it was held, and the plate sat the same way against")
        print("  the sensor every time, so the two cancel. That is a habit at the bench,")
        print("  not a property of the format: rotate a plate on the surface and it breaks.")

    print("\nShapes after loading (width x height):")
    for (w, h), n in sorted(shapes.items(), key=lambda kv: -kv[1]):
        print(f"  {w} x {h}: {n}  ({'portrait' if h > w else 'landscape'})")

    print("\nCapture days:")
    for day, n in sorted(days.items()):
        print(f"  {day}: {n}")

    if failed:
        print(f"\nFAILED: {len(failed)} of {len(paths)} images")
        for name, problems in failed[:20]:
            for problem in problems:
                print(f"  {name}: {problem}")
        if len(failed) > 20:
            print(f"  ... and {len(failed) - 20} more")
        return 1

    print(f"\nPASSED: {len(paths)}/{len(paths)} images.")
    print("Orientation is applied exactly once, normalisation puts every photo in")
    print("the same arrangement, and both agree with an independent numpy rotation")
    print("on every pixel. Downstream code can stop worrying about orientation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
