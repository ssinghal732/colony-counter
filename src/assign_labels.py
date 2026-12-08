r"""Stage 5: put a dilution label on each track the detector found.

This is the step that decides a region of pixels is the -4 track. Get it
wrong and every count downstream is filed under the wrong dilution, and the
output still looks like a normal set of numbers, so nothing looks broken.

The whole stage rests on one measurement over the 42 labeled plates: tracks
with no colonies on them are always a contiguous run at the dilute end. Never
a gap in the middle. That follows from dilution thinning colonies out steadily,
so tracks vanish from the outside in.

So the detected tracks are the dense end of the series, and labelling them is
counting inward from that end. How many empty tracks trail off the dilute end
never has to be worked out; it falls out of n_tracks_plated.

    dense_right, n=6, dilution_start=-2, four tracks detected:

        index   0     1     2     3     4     5
        label  -7    -6    -5    -4    -3    -2
        found   .     .     x     x     x     x
                            \_________________/
                             the detected run, dense end on the right

v1 did this by spreading all six labels evenly across the span of what it
could see. On these plates that files 138 of 235 tracks under the wrong
dilution. The span of the visible tracks is not the span of the plated ones.

n_tracks_plated and dilution_start are typed, not inferred. You plated the
tracks, so you know both, and both are already columns in images.csv.

WHERE THIS BREAKS: a track holding one or two colonies in the MIDDLE of the
run. It is a real track, but Stage 4 looks for a peak in a column profile and
one colony may not raise one. Miss it and the run has a hole, the count walks
straight past it, and every label beyond shifts by one. Seven of the 42 plates
carry such a track. The guard is a spacing check, in the technical spec under
Stage 5, and it belongs in a second commit once Stage 4 exists and can be
measured. Building it now means tuning a threshold against a failure nobody
has seen yet.
"""

from __future__ import annotations

from dataclasses import dataclass

DENSE_RIGHT = "dense_right"
DENSE_LEFT = "dense_left"
DIRECTIONS = (DENSE_RIGHT, DENSE_LEFT)


@dataclass(frozen=True)
class Track:
    """One plated track, whether or not the detector found it."""

    track_index: int
    """Positional, 0 = leftmost. Matches positions.csv and tracks.csv."""

    dilution_label: int
    """The exponent. -4 means the 10^-4 dilution."""

    x_center_rel: float | None
    """Fraction of plate width. None when nothing was detected here."""

    detected: bool
    """False means no colonies were found on it, which is a real zero."""


@dataclass(frozen=True)
class Assignment:
    tracks: tuple[Track, ...]
    problem: str | None = None

    @property
    def ok(self) -> bool:
        return self.problem is None

    @property
    def detected(self) -> tuple[Track, ...]:
        return tuple(t for t in self.tracks if t.detected)


def dilution_at(index: int, n_tracks_plated: int, dilution_start: int,
                direction: str) -> int:
    """The label for a positional index.

    dilution_start sits at the dense end and drops by one per step inward.
    Checked against all 42 labeled plates, both directions.
    """
    steps = (n_tracks_plated - 1 - index) if direction == DENSE_RIGHT else index
    return dilution_start - steps


def assign_labels(peaks, n_tracks_plated: int, dilution_start: int,
                  direction: str) -> Assignment:
    """Label every plated track from the peaks Stage 4 found.

    peaks are x positions as a fraction of plate width, any order. Returns a
    Track for all n_tracks_plated, so the ones nothing was detected on come
    back as explicit zeros rather than going missing.

    An Assignment with .problem set means abstain. Reporting counts against
    labels this could not stand behind is the failure the whole project is
    built to avoid.
    """
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}, got {direction!r}")
    if n_tracks_plated < 1:
        raise ValueError(f"n_tracks_plated must be at least 1, got {n_tracks_plated}")

    xs = sorted(peaks)
    labels = [dilution_at(i, n_tracks_plated, dilution_start, direction)
              for i in range(n_tracks_plated)]

    def bare(problem: str) -> Assignment:
        return Assignment(
            tracks=tuple(Track(i, labels[i], None, False) for i in range(n_tracks_plated)),
            problem=problem,
        )

    if len(xs) > n_tracks_plated:
        # Contamination, a condensation blob, or one track split into two
        # peaks. Any of them shifts every label, so do not pick a subset.
        return bare(f"found {len(xs)} tracks but {n_tracks_plated} were plated")
    if not xs:
        return bare("no tracks detected")

    # The detected run sits against the dense end: the last k indices on a
    # dense_right plate, the first k on a dense_left one.
    if direction == DENSE_RIGHT:
        indices = range(n_tracks_plated - len(xs), n_tracks_plated)
    else:
        indices = range(len(xs))
    found = dict(zip(indices, xs))

    return Assignment(tracks=tuple(
        Track(i, labels[i], found.get(i), i in found)
        for i in range(n_tracks_plated)
    ))
