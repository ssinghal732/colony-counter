"""Tests for Stage 5, label assignment.

Two halves. The unit cases pin the rule and its abstentions. The corpus case
scores it against every labeled plate, which is the part that matters: it is
the same check the pipeline will face, run on real plates, before Stage 2, 3
or 4 exist to feed it.

The corpus case stands in for Stage 4 by feeding in the tracks that actually
had colonies on them. That is a generous stand-in, and deliberately so. It
isolates Stage 5: a failure here is Stage 5's own logic, not detection noise.
What it cannot tell you is how Stage 4 will do at finding a faint track, which
is the open question this stage depends on.

Run:  ./venv/bin/python -m src.test_assign_labels
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

from src.assign_labels import DENSE_LEFT, DENSE_RIGHT, assign_labels, dilution_at

METADATA = Path(__file__).resolve().parent.parent / "data" / "metadata"

failures: list[str] = []


def check(name: str, got, expected) -> None:
    if got != expected:
        failures.append(f"{name}\n      got      {got}\n      expected {expected}")


# --------------------------------------------------------------------------
# The rule
# --------------------------------------------------------------------------

def test_all_six_found() -> None:
    """Nothing missing. Labels run start at the dense end, down to the left."""
    a = assign_labels([0.26, 0.36, 0.46, 0.56, 0.66, 0.76], 6, -2, DENSE_RIGHT)
    check("all six found, no problem", a.problem, None)
    check("all six found, labels",
          [t.dilution_label for t in a.tracks], [-7, -6, -5, -4, -3, -2])
    check("all six found, all detected", [t.detected for t in a.tracks], [True] * 6)


def test_two_dilute_tracks_empty() -> None:
    """The v1 failure. Four peaks, six plated: they are the four densest."""
    a = assign_labels([0.46, 0.56, 0.66, 0.76], 6, -2, DENSE_RIGHT)
    check("four of six, labels",
          [t.dilution_label for t in a.tracks], [-7, -6, -5, -4, -3, -2])
    check("four of six, which are detected",
          [t.detected for t in a.tracks], [False, False, True, True, True, True])
    check("four of six, the empty ones carry the dilute labels",
          [t.dilution_label for t in a.tracks if not t.detected], [-7, -6])
    # v1 spread all six across 0.46 to 0.76 and called 0.46 the -7 track.
    check("the densest peak keeps dilution_start",
          a.tracks[-1].dilution_label, -2)


def test_dense_left_mirrors() -> None:
    a = assign_labels([0.24, 0.34, 0.44, 0.54], 6, -3, DENSE_LEFT)
    check("dense_left, labels",
          [t.dilution_label for t in a.tracks], [-3, -4, -5, -6, -7, -8])
    check("dense_left, the run sits at the left",
          [t.detected for t in a.tracks], [True, True, True, True, False, False])


def test_peaks_need_no_sorting() -> None:
    shuffled = assign_labels([0.66, 0.46, 0.76, 0.56], 6, -2, DENSE_RIGHT)
    ordered = assign_labels([0.46, 0.56, 0.66, 0.76], 6, -2, DENSE_RIGHT)
    check("click order does not matter", shuffled, ordered)


def test_one_visible_track() -> None:
    a = assign_labels([0.75], 6, -3, DENSE_RIGHT)
    check("single peak takes dilution_start", a.tracks[-1].dilution_label, -3)
    check("single peak, the rest are zeros",
          sum(t.detected for t in a.tracks), 1)


def test_five_track_plates() -> None:
    a = assign_labels([0.45, 0.55, 0.65], 5, 0, DENSE_RIGHT)
    check("n=5, labels", [t.dilution_label for t in a.tracks], [-4, -3, -2, -1, 0])


# --------------------------------------------------------------------------
# Abstention
# --------------------------------------------------------------------------

def test_too_many_peaks_abstains() -> None:
    a = assign_labels([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], 6, -2, DENSE_RIGHT)
    check("seven peaks on a six-track plate abstains", a.ok, False)
    check("and detects nothing rather than guessing a subset",
          any(t.detected for t in a.tracks), False)
    check("but still reports the labels it would have used",
          [t.dilution_label for t in a.tracks], [-7, -6, -5, -4, -3, -2])


def test_no_peaks_abstains() -> None:
    a = assign_labels([], 6, -2, DENSE_RIGHT)
    check("no peaks abstains", a.ok, False)


def test_bad_input_raises() -> None:
    for bad, why in (("sideways", "unknown direction"), ("", "empty direction")):
        try:
            assign_labels([0.5], 6, -2, bad)
        except ValueError:
            pass
        else:
            failures.append(f"{why} should raise ValueError")
    try:
        assign_labels([0.5], 0, -2, DENSE_RIGHT)
    except ValueError:
        pass
    else:
        failures.append("n_tracks_plated=0 should raise ValueError")


# --------------------------------------------------------------------------
# Against every labeled plate
# --------------------------------------------------------------------------

def load_corpus():
    images = {r["image_id"]: r for r in csv.DictReader(open(METADATA / "images.csv"))}
    positions = defaultdict(dict)
    for r in csv.DictReader(open(METADATA / "positions.csv")):
        positions[r["image_id"]][int(r["track_index"])] = float(r["x_center_rel"])
    tracks = defaultdict(dict)
    for r in csv.DictReader(open(METADATA / "tracks.csv")):
        tracks[r["image_id"]][int(r["track_index"])] = r
    return images, positions, tracks


def test_against_labeled_plates() -> int:
    if not (METADATA / "images.csv").exists():
        print("  no label files in data/metadata, corpus check skipped")
        return 0
    images, positions, tracks = load_corpus()
    plates = wrong = abstained = checked = 0

    for image_id in sorted(images):
        meta = images[image_id]
        n = int(meta["n_tracks_plated"])
        visible = [k for k in range(n) if tracks[image_id][k]["is_visible"] == "True"]
        if not visible:
            continue
        plates += 1

        result = assign_labels(
            peaks=[positions[image_id][k] for k in visible],
            n_tracks_plated=n,
            dilution_start=int(meta["dilution_start"]),
            direction=meta["direction_truth"],
        )
        if not result.ok:
            abstained += 1
            failures.append(f"{image_id} abstained unexpectedly: {result.problem}")
            continue

        for track in result.tracks:
            truth = tracks[image_id][track.track_index]
            checked += 1
            if track.dilution_label != int(truth["dilution_label"]):
                wrong += 1
                failures.append(
                    f"{image_id} track {track.track_index}: labeled "
                    f"{track.dilution_label}, truth {truth['dilution_label']}")
            # A track the rule marks undetected must really have been empty.
            if track.detected != (truth["is_visible"] == "True"):
                wrong += 1
                failures.append(
                    f"{image_id} track {track.track_index}: detected="
                    f"{track.detected}, is_visible={truth['is_visible']}")

    print(f"  {plates} plates, {checked} tracks checked, "
          f"{wrong} wrong, {abstained} abstained")
    return wrong


def main() -> int:
    test_all_six_found()
    test_two_dilute_tracks_empty()
    test_dense_left_mirrors()
    test_peaks_need_no_sorting()
    test_one_visible_track()
    test_five_track_plates()
    test_too_many_peaks_abstains()
    test_no_peaks_abstains()
    test_bad_input_raises()
    test_against_labeled_plates()

    if failures:
        print(f"FAILED ({len(failures)})")
        for f in failures:
            print(f"  {f}")
        return 1
    print("PASSED: labels count inward from the dense end, both directions,")
    print("        5 and 6 track plates, empty tracks come back as zeros,")
    print("        too many or no peaks abstain, and every labeled plate")
    print("        gets the dilution its ground truth says it has.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
