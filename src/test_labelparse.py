"""Tests for the label parser.

Every case here is a real label: four from photos already labeled, five from
the observed-plates table in the technical spec. The abstention cases matter
as much as the successes, since a wrong guess puts bad metadata into the eval
set silently.

Run:  ./venv/bin/python -m src.test_labelparse
"""

from __future__ import annotations

import sys

from src.labelparse import parse_label

failures: list[str] = []


def check(label: str, expected: dict, note: str = "") -> None:
    got = parse_label(label)
    if got != expected:
        extra = f"  ({note})" if note else ""
        failures.append(f"{label!r}{extra}\n      got      {got}\n      expected {expected}")


def test_labels_already_typed() -> None:
    """The four photos labeled so far, verbatim from images.csv."""
    check("0h (1) 13 (A)",
          {"timepoint_h": 0, "tech_rep": "1", "biol_rep": "A", "sample": "13"})
    check("0h (2) 13 (A)",
          {"timepoint_h": 0, "tech_rep": "2", "biol_rep": "A", "sample": "13"})
    check("6h (1) 33 (A) -1 -> -6",
          {"timepoint_h": 6, "tech_rep": "1", "biol_rep": "A", "sample": "33",
           "dilution_start": -1, "dilution_end": -6, "n_tracks_plated": 6})


def test_labels_from_the_spec() -> None:
    """The observed-plates table. These use a looser hand."""
    check("6h 33 (A)",
          {"timepoint_h": 6, "biol_rep": "A", "sample": "33"},
          "no tech rep written")
    check("0h Ink (B2)",
          {"timepoint_h": 0, "biol_rep": "B", "tech_rep": "2", "sample": "Ink"},
          "B2 packs both reps into one group")
    check("4h 13 B ②",
          {"timepoint_h": 4, "sample": "13", "biol_rep": "B", "tech_rep": "2"},
          "circled 2, bare letter")
    check("24h comp (A)②",
          {"timepoint_h": 24, "biol_rep": "A", "tech_rep": "2", "sample": "comp"},
          "word sample")


def test_abstains_when_ambiguous() -> None:
    """Two numeric markers and no way to tell which is which."""
    got = parse_label("0h comp ①②")
    check("0h comp ①②",
          {"timepoint_h": 0, "sample": "comp"},
          "two circled digits, so tech_rep is left alone")
    if "tech_rep" in got:
        failures.append("guessed tech_rep from an ambiguous label")

    # Two letters is equally ambiguous.
    got = parse_label("6h 33 (A) (B)")
    if "biol_rep" in got:
        failures.append("guessed biol_rep from two candidates")

    # Two leftover tokens means the sample is unclear.
    got = parse_label("6h 33 extra (A)")
    if "sample" in got:
        failures.append("guessed sample from two leftover tokens")


def test_dilution_order_does_not_matter() -> None:
    a = parse_label("6h 33 (A) -1 -> -6")
    b = parse_label("6h 33 (A) -6 -> -1")
    if a != b:
        failures.append(f"same plate written either way should parse alike:\n"
                        f"      -1 -> -6  {a}\n      -6 -> -1  {b}")
    if a.get("dilution_start") != -1:
        failures.append(f"dilution_start should be the less-diluted end, got {a.get('dilution_start')}")
    check("0h 13 (A) 0 to -5",
          {"timepoint_h": 0, "biol_rep": "A", "sample": "13",
           "dilution_start": 0, "dilution_end": -5, "n_tracks_plated": 6},
          "written with 'to' instead of an arrow")


def test_track_count_comes_from_the_range() -> None:
    """A written range fixes how many tracks there are.

    The real label that exposed this was "2h 5 -1->-5 (C)(1)": five tracks, but
    the prompt defaulted to 6 and asked for a sixth click that had nowhere to
    go.
    """
    got = parse_label("2h 5 -1->-5 (C)(1)")
    check("2h 5 -1->-5 (C)(1)",
          {"timepoint_h": 2, "sample": "5", "biol_rep": "C", "tech_rep": "1",
           "dilution_start": -1, "dilution_end": -5, "n_tracks_plated": 5},
          "five tracks, not six")

    for label, want in [
        ("-1 -> -6", 6),
        ("-1 -> -5", 5),
        ("0 to -5", 6),
        ("-2 -> -7", 6),
        ("-1 -> -1", 1),
    ]:
        n = parse_label(f"6h 33 (A) {label}").get("n_tracks_plated")
        if n != want:
            failures.append(f"{label!r} should be {want} tracks, got {n}")

    # No range written means no opinion about the count.
    if "n_tracks_plated" in parse_label("6h 33 (A)"):
        failures.append("a label with no range should not claim a track count")


def test_replicate_letters() -> None:
    """Any letter in parentheses is a replicate. Bare letters stay narrow.

    The two ranges differ because single-letter SAMPLES exist. Comp3D uses "S"
    and "S Ctrl", so a bare letter cannot be assumed to be a replicate.
    """
    check("0h Comp (J)(1)",
          {"timepoint_h": 0, "sample": "Comp", "biol_rep": "J", "tech_rep": "1"})

    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        got = parse_label(f"24h Ink ({letter})(2)").get("biol_rep")
        if got != letter:
            failures.append(f"({letter}) in parens should be a replicate, got {got!r}")

    # The sample "S" must survive as a sample, with (A) taken as the replicate.
    check("24h S (A)(1) 0->-5",
          {"timepoint_h": 24, "sample": "S", "biol_rep": "A", "tech_rep": "1",
           "dilution_start": 0, "dilution_end": -5, "n_tracks_plated": 6},
          "single-letter sample, real Comp3D case")

    # A bare letter past J is not treated as a replicate, so it stays a sample.
    got = parse_label("24h S (A)(1)")
    if got.get("sample") != "S":
        failures.append(f"bare S should stay the sample, got {got}")

    # Technical replicates well past single digits.
    for n in (1, 2, 9, 12, 25):
        got = parse_label(f"24h Ink (B)({n})").get("tech_rep")
        if got != str(n):
            failures.append(f"tech rep {n} not recognised, got {got!r}")


def test_degenerate_input() -> None:
    check("", {})
    check("   ", {})
    check("no useful content here", {})
    # A bare number is a plausible sample, but nothing else should be inferred.
    bare = parse_label("12345")
    if "timepoint_h" in bare:
        failures.append(f"bare digits read as a timepoint: {bare}")
    if set(bare) - {"sample"}:
        failures.append(f"bare digits produced more than a sample: {bare}")


def test_default_precedence() -> None:
    """Which of the three sources wins for each prompt."""
    import matplotlib
    matplotlib.use("Agg")
    from src.label import resolve_default as pick

    draft = {"sample": "from-draft", "notes": ""}
    parsed = {"sample": "from-label", "timepoint_h": 6}
    previous = {"sample": "from-previous", "timepoint_h": 0, "biol_rep": "A"}

    if pick("sample", draft, parsed, previous) != "from-draft":
        failures.append("a saved draft should beat both other sources")
    if pick("timepoint_h", draft, parsed, previous) != 6:
        failures.append("the label should beat the previous photo")
    if pick("biol_rep", draft, parsed, previous) != "A":
        failures.append("the previous photo should fill what nothing else knows")
    if pick("quality", draft, parsed, previous, "g") != "g":
        failures.append("the fallback should apply when no source knows")

    # An empty value counts as absent, so a blank note on one photo does not
    # suppress a real value from a lower-priority source.
    if pick("notes", draft, {}, {"notes": "contaminated"}) != "contaminated":
        failures.append("an empty draft value should not mask a real one")

    # No previous photo at all is the first-photo case.
    if pick("sample", {}, parsed, None) != "from-label":
        failures.append("should cope with no previous photo")
    if pick("sample", {}, {}, None) is not None:
        failures.append("should return None when nothing knows and no fallback")


def test_click_plan_matches_positional_labels() -> None:
    """Clicking dense-first must store exactly what left-to-right would.

    This is the invariant that keeps the change cosmetic: whatever order the
    person clicks in, track_index stays positional and the dilution on each row
    matches what dilution_label() computes from that index.
    """
    import matplotlib
    matplotlib.use("Agg")
    from src.label import click_plan
    from src.labelstore import dilution_label

    for direction in ("dense_right", "dense_left"):
        for n in (4, 6, 7):
            for start in (0, -1, -2):
                labels, mapping, side = click_plan(n, start, direction)

                if sorted(mapping) != list(range(n)):
                    failures.append(f"{direction} n={n}: mapping is not a permutation")
                    continue
                if labels[0] != start:
                    failures.append(f"{direction} n={n} start={start}: "
                                    f"first click should be the least diluted")
                if labels[-1] != start - (n - 1):
                    failures.append(f"{direction} n={n} start={start}: "
                                    f"last click should be the most diluted")
                if side != direction.replace("dense_", ""):
                    failures.append(f"{direction}: dense_side came back {side}")

                for click_i, index in enumerate(mapping):
                    want = dilution_label(index, n, start, direction)
                    if labels[click_i] != want:
                        failures.append(
                            f"{direction} n={n} start={start} click {click_i} "
                            f"-> index {index}: stored 10^{labels[click_i]}, "
                            f"positional says 10^{want}")

    # The densest track is at the end it is supposed to be at.
    _, mapping, _ = click_plan(6, -1, "dense_right")
    if mapping[0] != 5:
        failures.append("dense_right should start at the rightmost track")
    _, mapping, _ = click_plan(6, -1, "dense_left")
    if mapping[0] != 0:
        failures.append("dense_left should start at the leftmost track")


def main() -> int:
    test_labels_already_typed()
    test_labels_from_the_spec()
    test_abstains_when_ambiguous()
    test_dilution_order_does_not_matter()
    test_track_count_comes_from_the_range()
    test_replicate_letters()
    test_degenerate_input()
    test_default_precedence()
    test_click_plan_matches_positional_labels()

    if failures:
        print(f"FAILED ({len(failures)})")
        for f in failures:
            print(f"  {f}")
        return 1
    print("PASSED: real labels parse, ambiguous ones abstain, order-independent")
    print("        dilution ranges, degenerate input, default precedence,")
    print("        and dense-first clicking storing positional indices.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
