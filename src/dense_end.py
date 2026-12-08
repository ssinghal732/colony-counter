r"""Stage 3: work out which end of the plate holds the least-diluted track.

One bit per plate, and the most expensive bit in the project to get wrong. It
sets which way Stage 5 counts, so flipping it files every colony count on the
plate under the wrong dilution, and the output still looks like a normal set
of numbers.

    dense_right, 6 tracks plated:

        -7    -6    -5    -4    -3    -2
         .     .     :    ::   :::  ####
                                    ^ the dense end

WHY THE USER CONFIRMS THIS

The automatic rule gets 56 of 56 labeled plates, but INSET was tuned on those
same plates, so that is a ceiling. What decided the design is that **it cannot
tell when it is wrong.**

Measured before the 08-13 rim fix, when there were two failures, all four
candidate confidence signals overlapped the correct cases completely:

    margin (bigger side / smaller side)   a wrong call scored 11.0x while
                                          correct ones went down to 1.01x
    number of peaks in the profile        wrong: 7, 7   correct: 2 to 13
    peakiness (max over median)           wrong: 5.2, 6.2   correct: 3.6 to 116
    colony coverage of the plate          wrong: 9.8%, 3.7%   correct: 0.8% to 17%

At the current INSET there are no failures left on these plates, so there is
nothing to test a confidence signal against. That does not mean one exists.

So the tool cannot flag its own mistakes, and a person has to look. That is
fine. The product spec already says the tool corrects rather than creates.

`confirm_dense_end` shows the guess and then requires an arrow key either way.
There is deliberately no default and no Enter binding. The danger in a
pre-filled answer is not that it shows a guess, it is that agreeing costs less
than disagreeing, so attention drifts and Enter gets pressed through a wrong
one. Making both answers cost one keystroke removes the lazy path without
giving up the guess.

Knowing the dense end before track detection also helps Stage 4. Density falls
away from that end, so the detector can expect weaker peaks toward the dilute
side and accept them at a lower bar instead of searching blind. [ASSUMED, not
yet measured; falsified if Stage 4 scores no better with the direction known.]

HOW THE GUESS WORKS, AND TWO THINGS THAT DO NOT WORK

Colonies are found as small dark specks, then the densest column wins.

*Colonies are not reliably darker.* On `IMG_0277` they are brighter than the
agar by 22 units where every other sampled plate has them darker by 21 to 58.
Brightness alone is not a colony detector. It survives here only because the
gradient removal below keys on local contrast rather than absolute darkness.

*Counting everything above the plate average does not work.* Bare agar covers
most of a sparse plate, and a large area with a tiny excess beats a few
colonies with a large one. On `IMG_1039` the empty half won by 89x. The
threshold has to sit well clear of the agar, which is what the MAD cutoff does.

The gradient removal is a trade, and it is the reason `INSET` matters so much.
Subtracting a blurred copy keeps whatever changes fast across the image and
throws away whatever changes slowly. A confluent track is wide, so it gets
thrown away. The dish rim is a sharp edge, so it survives. Left unchecked the
mask fills up with rim and the detector reads plastic instead of bacteria. See
the note on `INSET` for what that measured out at.

KNOWN BLIND SPOT: THIS STAGE CANNOT SEE CONFLUENT TRACKS

[MEASURED, IMG_0838, 2026-08-13] The gradient removal erases anything wider
than the blur, and a confluent TN track is wide. So the densest tracks on a
plate, the ones that define which end is dense, are the ones this stage is
blind to.

IMG_0838 reads TN, TN, 29, 8, 1, 1 from left to right, so the dense end is
unambiguously the left. At INSET 0.825 the peak lands on the track with 8
colonies and the answer comes out wrong; at 0.830 it lands on the track with
29 and comes out right. **Neither setting finds either TN track.** The stage
is choosing between the third and fourth densest things on the plate.

It gets the right answer when the densest track it CAN see happens to sit on
the same side as the one it cannot. On these 56 plates that mostly holds. There
is no reason it has to.

This is the same root cause as the rim problem: blur-and-subtract keeps sharp
things and discards wide ones. Fixing it properly means changing how colonies
are found, not tuning INSET further. Left as is because the user confirms every
plate, so the cost is extra keystrokes rather than wrong numbers. Revisit when
Stage 4 exists, since Stage 4 will produce a real list of tracks and the dense
end could be read off that instead of guessed from a profile.

*Colour is worse than brightness here, which is not what I expected.*
[MEASURED, n=56, 2026-08-13] Colonies are consistently more yellow than agar
while brightness is inconsistent, so colour looked like the better signal. It
scores far worse: 46, 39, 38 and 35 out of 56 at four blur settings, against 55
for brightness. The reason is that the largest colour step in the photo is not
colony against agar, it is the rim, where cream agar meets clear plastic meets
grey bench within a few pixels. Anything keyed on colour finds that first.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from src.plate import Plate

DENSE_RIGHT = "dense_right"
DENSE_LEFT = "dense_left"

# Work at roughly this width. Colonies survive; the arrays stay small.
WORK_WIDTH = 500

# Blur radius for gradient removal, as a fraction of plate radius. 0.20 scored
# 54/56, tied with 0.45 and 0.60 and ahead of 0.06, 0.12, 0.30 and 0.90. The
# tie was not broken on confidence, because no confidence signal separates the
# failures. Smallest of the tied values wins, since a smaller blur erases less
# of the wide TN tracks.
BLUR_FRACTION = 0.20

# How much of the plate to look at, as a fraction of its radius. Everything
# outside this is thrown away before anything else happens.
#
# This was 0.90 and that was far too generous. [MEASURED, n=56, 2026-08-13] At
# 0.90 the mask was 41% dish rim at the median, and on IMG_0375, a plate
# carrying four confluent tracks, it was 97% rim and 1% tracks. The stage was
# marking the shadow where the dish wall meets the agar, plus the handwriting,
# and the answer was still right on 54 plates, so no test gave it away.
#
# "Rim" here means any marked pixel farther out than 75% of the dish radius.
# [MEASURED, n=56, 2026-12-07] At 0.90, dropping those pixels scores 55/56 and
# keeping only those pixels scores 37/56. So the tracks carried the score and
# the rim was noise.
#
# Swept from 0.60 to 1.05 in steps of 0.005:
#
#     inset     correct   median share of the mask that is rim
#     0.760       54/56          2%
#     0.795       55/56          6%
#     0.800       55/56          7%
#     0.830-0.845 56/56      12-15%
#     0.850       55/56         16%
#     0.900       54/56         41%   (as shipped)
#     1.000       46/56         88%
#
# 0.835 sits in the middle of the four consecutive settings that reach 56.
#
# TREAT 56/56 AS A CEILING, NOT AN ACCURACY. This parameter was chosen by
# sweeping it against the same 56 plates it is scored on, which is the
# definition of fitting to your test set. What makes it more than a lucky spike
# is that the window is four settings wide rather than one. On a plate the tool
# has never seen, expect the plateau, not the peak.
INSET = 0.835

# A pixel is colony if it clears the agar by this many robust deviations.
# Median and MAD rather than mean and standard deviation, because on a dense
# plate the colonies would drag a mean threshold up into themselves.
COLONY_SIGMAS = 3.0

# A floor under the spread, so a flat region cannot manufacture colonies.
# With no texture at all the MAD is zero, the cutoff collapses onto the median,
# and half the pixels read as colony purely from which side of the median they
# fall. Measured across 20 photos the real MAD runs 2.17 to 10.11, so 0.5 sits
# more than four times below the quietest real plate and cannot bite one.
MIN_SPREAD = 0.5


@dataclass(frozen=True)
class DenseEnd:
    """The tool's guess at which end is least diluted, and how sure it looks."""

    direction: str
    """`dense_right` or `dense_left`."""

    margin: float
    """Colony area on the fuller side over the emptier side.

    Reported because it is informative to a person looking at the plate. It is
    NOT a confidence score: a wrong call has scored 11.0x while correct ones
    go down to 1.01x. Never gate anything on it.
    """

    coverage: float
    """Fraction of the plate that reads as colony. Also not a confidence score."""

    problem: str | None = None

    @property
    def ok(self) -> bool:
        return self.problem is None


def colony_mask(rgb: np.ndarray, plate: Plate) -> tuple[np.ndarray, np.ndarray, float]:
    """Pixels that read as colony, the plate interior, and the working scale."""
    step = max(1, round(rgb.shape[1] / WORK_WIDTH))
    small = rgb[::step, ::step].astype(np.float32)
    cx, cy, radius = plate.center_x / step, plate.center_y / step, plate.radius / step

    h, w = small.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    inside = (xx - cx) ** 2 + (yy - cy) ** 2 <= (radius * INSET) ** 2

    grey = small.mean(-1)
    # Subtract a blurred copy: what is left is anything smaller than the blur,
    # which is colonies, with the lighting gradient removed. Negated so that
    # dark specks come out positive.
    local = -(grey - ndimage.gaussian_filter(grey, sigma=radius * BLUR_FRACTION))

    interior = local[inside]
    median = np.median(interior)
    mad = max(float(np.median(np.abs(interior - median))), MIN_SPREAD)
    cutoff = median + COLONY_SIGMAS * 1.4826 * mad
    return (local > cutoff) & inside, inside, float(step)


def guess_dense_end(rgb: np.ndarray, plate: Plate) -> DenseEnd:
    """Guess which end of the plate is least diluted.

    Right on all 56 labeled plates, which is a ceiling because INSET was tuned
    on them, and unable to tell you when it is wrong. Always put it in front
    of a person, via `confirm_dense_end`.
    """
    if not plate.ok:
        return DenseEnd(DENSE_RIGHT, 1.0, 0.0, "no plate detected")

    mask, inside, step = colony_mask(rgb, plate)
    if not mask.any():
        return DenseEnd(DENSE_RIGHT, 1.0, 0.0, "no colonies found")

    cx = plate.center_x / step
    radius = plate.radius / step

    # Sum colony pixels down each column, smooth, and take the tallest column.
    # Comparing whole halves scored 52/56 against 54/56 for this, because
    # halves include a lot of empty margin on both sides.
    profile = ndimage.uniform_filter1d(
        mask.sum(axis=0).astype(float), size=max(3, int(radius * 0.05)))
    direction = DENSE_RIGHT if int(np.argmax(profile)) > cx else DENSE_LEFT

    left = float(mask[:, :int(cx)].sum())
    right = float(mask[:, int(cx):].sum())
    margin = max(left, right) / max(min(left, right), 1.0)

    return DenseEnd(
        direction=direction,
        margin=margin,
        coverage=float(mask.sum() / max(inside.sum(), 1)),
    )


def describe(guess: DenseEnd) -> str:
    """What to put in front of the person. States the guess, never the odds."""
    if not guess.ok:
        return f"No guess ({guess.problem}). Which end is densest?"
    side = "RIGHT" if guess.direction == DENSE_RIGHT else "LEFT"
    return f"I think the dense end is {side}. Which is it?"


def confirm_dense_end(rgb: np.ndarray, plate: Plate, guess: DenseEnd,
                      display_max_px: int = 900) -> str | None:
    """Show the plate and the guess, and wait for an arrow key.

    Returns `dense_right`, `dense_left`, or None if the window was closed.

    No default and no Enter binding, on purpose. Both answers cost one
    keystroke so that agreeing is never cheaper than disagreeing.
    """
    import matplotlib.pyplot as plt

    step = max(1, round(max(rgb.shape[:2]) / display_max_px))
    answer: list[str] = []

    fig, ax = plt.subplots(figsize=(7, 9))
    ax.imshow(rgb[::step, ::step])
    ax.axvline(plate.center_x / step, color="white", lw=1, alpha=0.6)
    ax.set_axis_off()

    if guess.ok:
        edge = (plate.center_x + plate.radius * 0.75) / step
        if guess.direction == DENSE_LEFT:
            edge = (plate.center_x - plate.radius * 0.75) / step
        ax.plot([edge], [plate.center_y / step], marker="o", markersize=22,
                markerfacecolor="none", markeredgecolor="yellow", markeredgewidth=3)

    ax.set_title(f"{describe(guess)}\n"
                 "press  ←  for LEFT      →  for RIGHT      q to quit",
                 fontsize=13, pad=14)

    def on_key(event):
        if event.key == "left":
            answer.append(DENSE_LEFT)
        elif event.key == "right":
            answer.append(DENSE_RIGHT)
        elif event.key in ("q", "escape"):
            answer.append("")

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.show()
    while not answer and plt.fignum_exists(fig.number):
        # start_event_loop rather than plt.pause: pause calls show() internally,
        # which raises the window over the terminal on every tick.
        fig.canvas.flush_events()
        fig.canvas.start_event_loop(0.05)
    plt.close(fig)

    return answer[0] if answer and answer[0] else None
