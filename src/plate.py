"""Stage 2: find the agar disc in a plate photo and say where it is.

Everything downstream measures positions as a fraction of plate width, so if
this is wrong every track position is wrong with it, and nothing looks broken.

HOW IT WORKS, AND WHY NOT HOUGH CIRCLES

The agar is cream-yellow and the bench is neutral grey. Measured on six photos
spanning both quality extremes, "yellowness" runs +33 to +45 inside the disc
and -3 to -5 outside it, with a spread of 2 to 7. A gap that wide makes the
threshold a non-decision.

Yellowness is (R + G) / 2 - B. Yellow is strong in red and green and weak in
blue, so it scores high; anything neutral has three roughly equal channels and
lands near zero.

The spec's plan was Hough circle detection, which finds circles from edges.
Two reasons colour won instead. These photos contain two concentric circles,
the outer plastic wall and the inner agar edge, and Hough cannot be told which
one to prefer; the agar edge is the one Stage 5 needs, and colour finds it
directly because the agar is the yellow thing. Second, the ugly photos have a
ruler lying across the top of the frame, which is more edges to be wrong
about, and which colour ignores for free.

WHAT THIS COSTS: it assumes the medium is yellow. Another medium or another
lab breaks it where Hough would survive. That trade is deliberate. Stage 2 is
not trying to generalise, and the product spec puts other labs' plates out of
scope for the first version.

SCORING: `plate_left_px` and `plate_right_px` in images.csv come from two
clicks on the agar edge, so centre x and radius have ground truth. Centre y
does not, because the top and bottom were never clicked.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

# The threshold is chosen per photo, not fixed. A fixed 15 looked safe on six
# sampled photos, where agar ran +33 to +45 against a bench near -4. It failed
# on IMG_0654, whose whole yellowness scale tops out at 26 because the lighting
# and white balance differ, so 15 sliced through the middle of the disc and the
# mask came out a crescent. Photos sit on different scales; the split has to be
# found in each one. See `otsu_threshold`.

# Work at this width instead of the full 3024. Faster, and the shrink averages
# away sensor noise and the colonies, which are small and dark and would
# otherwise punch holes in the mask.
WORK_WIDTH = 400

# The disc has to occupy at least this fraction of the frame to be believed.
# Measured across 56 plates, the radius runs 0.277 to 0.453 of image width, so
# the area fraction never drops near this.
MIN_AREA_FRACTION = 0.04


@dataclass(frozen=True)
class Plate:
    """Where the agar disc is, in full-resolution pixels."""

    center_x: float
    center_y: float
    radius: float

    fill: float
    """How much of the fitted circle the mask actually filled, 0 to 1.

    A clean disc lands near 1. Well below that means the mask is not really a
    circle, which is the signal to hand the photo to a human rather than crop
    it wrong.
    """

    problem: str | None = None

    @property
    def ok(self) -> bool:
        return self.problem is None

    @property
    def left_px(self) -> float:
        return self.center_x - self.radius

    @property
    def right_px(self) -> float:
        return self.center_x + self.radius


def yellowness(rgb: np.ndarray) -> np.ndarray:
    """How yellow each pixel is. Agar scores high, grey bench scores near zero."""
    a = rgb.astype(np.float32)
    return (a[..., 0] + a[..., 1]) / 2.0 - a[..., 2]


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    """Split a two-population image into its two populations.

    The picture here is a histogram with two humps, bench and agar. Otsu's
    method tries every cut between them and keeps the one that leaves the two
    sides as tightly clustered as it can. Equivalently, and this is what the
    code computes, it pushes the two group means as far apart as possible.

    This replaces a hard-coded threshold because different photos sit on
    different scales, so the number that splits one is inside the disc of
    another.
    """
    counts, edges = np.histogram(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2.0
    weight_low = np.cumsum(counts)
    weight_high = weight_low[-1] - weight_low
    usable = (weight_low > 0) & (weight_high > 0)
    if not usable.any():
        return float(values.mean())

    cum = np.cumsum(counts * centers)
    mean_low = np.divide(cum, weight_low, out=np.zeros_like(cum), where=weight_low > 0)
    mean_high = np.divide(cum[-1] - cum, weight_high,
                          out=np.zeros_like(cum), where=weight_high > 0)

    # Between-class variance. Its peak is the cut Otsu wants.
    spread = weight_low * weight_high * (mean_low - mean_high) ** 2
    spread[~usable] = -1.0
    return float(centers[int(np.argmax(spread))])


def _shrink(rgb: np.ndarray, width: int) -> tuple[np.ndarray, float]:
    """Block-average down to roughly `width` across. Returns the image and the scale."""
    step = max(1, round(rgb.shape[1] / width))
    h = (rgb.shape[0] // step) * step
    w = (rgb.shape[1] // step) * step
    blocks = rgb[:h, :w].reshape(h // step, step, w // step, step, rgb.shape[2])
    return blocks.mean(axis=(1, 3)), float(step)


def detect_plate(rgb: np.ndarray, threshold: float | None = None) -> Plate:
    """Find the agar disc. Input is the upright RGB array from `load_plate_image`.

    Pass `threshold` only to override the per-photo one, which is for testing.
    """
    small, scale = _shrink(rgb, WORK_WIDTH)
    yellow = yellowness(small)
    if threshold is None:
        threshold = otsu_threshold(yellow)
    mask = yellow > threshold

    # Colonies are darker than the agar and can fall below the threshold, which
    # would leave holes. Fill them before measuring, or the area underestimates
    # the disc on exactly the dense plates that matter most.
    mask = ndimage.binary_fill_holes(mask)

    labels, count = ndimage.label(mask)
    if count == 0:
        return Plate(0.0, 0.0, 0.0, 0.0, "no agar-coloured region found")

    # Largest blob wins. Anything else yellow in frame is smaller than a plate.
    sizes = ndimage.sum_labels(mask, labels, index=range(1, count + 1))
    disc = labels == (int(np.argmax(sizes)) + 1)

    area = float(disc.sum())
    if area / disc.size < MIN_AREA_FRACTION:
        return Plate(0.0, 0.0, 0.0, 0.0,
                     f"largest region fills only {area / disc.size:.1%} of the frame")

    cy, cx = ndimage.center_of_mass(disc)
    radius = float(np.sqrt(area / np.pi))

    # How much of the fitted circle the mask actually accounts for. A disc that
    # is really a disc scores near 1. A crescent, or two plates merged, does not.
    yy, xx = np.ogrid[:disc.shape[0], :disc.shape[1]]
    circle = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
    fill = float((disc & circle).sum() / max(circle.sum(), 1))

    return Plate(
        center_x=float(cx) * scale,
        center_y=float(cy) * scale,
        radius=radius * scale,
        fill=fill,
    )
