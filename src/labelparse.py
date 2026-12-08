"""Pull metadata fields out of the label string typed off the plate.

You already read and type the handwriting. This saves retyping the same
information as four separate fields afterwards.

    "0h (1) 13 (A)"            -> timepoint 0, tech_rep 1, sample 13, biol_rep A
    "6h (1) 33 (A) -1 -> -6"   -> the above plus dilution_start -1, end -6
    "24h comp (A)2"            -> timepoint 24, sample comp, biol_rep A, tech_rep 2

Nothing here is authoritative. Every field comes back as a suggested default
that shows in brackets at the prompt, and typing over it wins. Anything the
parser is not confident about is left out entirely, so the prompt just asks
normally. Handwriting varies between people and experiments, and a parser that
guesses would put wrong metadata into the eval set without anyone noticing.

This does not read images. The pipeline still never parses handwriting; that
remains out of scope. This parses a string a person typed.
"""

from __future__ import annotations

import re

# ① through ⑳, which show up in labels as replicate markers.
CIRCLED = {chr(0x2460 + i): i + 1 for i in range(20)}

TIMEPOINT = re.compile(r"(?:^|\s)(\d{1,3})\s*h\b", re.IGNORECASE)
DILUTION = re.compile(r"(-?\d+)\s*(?:->|-->|→|to)\s*(-?\d+)")
PAREN = re.compile(r"\(([^)]*)\)")
# Biological replicate letters, and an optional technical replicate stuck on
# the end as in "(B2)".
#
# Two different ranges on purpose.
#
# Inside parentheses, any letter is a replicate. Samples are never written in
# parens, so there is nothing to collide with, and the observed range already
# runs A-C in the Growth Flask experiments and A-J in Comp3D. A narrow range
# here would silently drop the rep.
REP_IN_PARENS = re.compile(r"^([A-Za-z])(\d{1,2})?$")

# A bare letter outside parens has to stay narrow, because single-letter
# SAMPLES exist: the Comp3D workbooks use "S" and "S Ctrl". Reading "24h S (A)"
# as two replicate candidates would make the parser abstain on both.
REP_BARE = re.compile(r"^[A-Ja-j]$")


def _circled_digits(text: str) -> list[int]:
    return [CIRCLED[ch] for ch in text if ch in CIRCLED]


def parse_label(raw: str) -> dict:
    """Best-effort field extraction. Only confident findings are returned."""
    if not raw or not raw.strip():
        return {}

    text = raw.strip()
    found: dict = {}
    consumed: list[str] = []

    match = TIMEPOINT.search(text)
    if match:
        found["timepoint_h"] = int(match.group(1))
        consumed.append(match.group(0))

    match = DILUTION.search(text)
    if match:
        start, end = int(match.group(1)), int(match.group(2))
        # The least-diluted end is the larger exponent, whichever order it was
        # written in. "-1 -> -6" and "-6 -> -1" describe the same plate.
        found["dilution_start"] = max(start, end)
        found["dilution_end"] = min(start, end)
        # A written range fixes the track count, so do not let a stale default
        # of 6 stand when the label says 5. "-1 -> -5" is five tracks.
        found["n_tracks_plated"] = abs(start - end) + 1
        consumed.append(match.group(0))

    # Replicate markers: parenthesised groups plus any circled digits.
    letters: list[str] = []
    numbers: list[int] = []

    for group in PAREN.findall(text):
        inner = group.strip()
        consumed.append(f"({group})")
        rep = REP_IN_PARENS.match(inner)
        if rep:
            letters.append(rep.group(1).upper())
            if rep.group(2):
                numbers.append(int(rep.group(2)))
        elif inner.isdigit():
            numbers.append(int(inner))
        else:
            numbers.extend(_circled_digits(inner))

    numbers.extend(_circled_digits(text))

    # Whatever is left once the recognised pieces are removed.
    remainder = text
    for piece in consumed:
        remainder = remainder.replace(piece, " ", 1)
    remainder = "".join(" " if ch in CIRCLED else ch for ch in remainder)
    tokens = [t.strip("()[]-") for t in re.split(r"[\s,;]+", remainder) if t]
    tokens = [t for t in tokens if t and not re.fullmatch(r"[-–>→]+", t)]

    # A bare letter outside any parentheses is still a replicate: "4h 13 B" is
    # written as often as "4h 13 (B)".
    letters += [t.upper() for t in tokens if REP_BARE.fullmatch(t)]
    tokens = [t for t in tokens if not REP_BARE.fullmatch(t)]

    # One candidate means it is unambiguous. More than one and the label uses a
    # convention this does not know, so leave the field to be typed.
    if len(letters) == 1:
        found["biol_rep"] = letters[0]
    if len(numbers) == 1:
        found["tech_rep"] = str(numbers[0])

    # What remains is the sample: usually a number like 33 or a word like comp.
    if len(tokens) == 1:
        found["sample"] = tokens[0]

    return found


DISPLAY_NAMES = {
    "timepoint_h": "timepoint hours",
    "sample": "sample",
    "biol_rep": "biol rep",
    "tech_rep": "tech rep",
    "dilution_start": "dilution start",
    "dilution_end": "dilution end",
}


def describe(parsed: dict) -> str:
    """One line summarising what was recognised, for the terminal."""
    if not parsed:
        return "nothing recognised in that label; type the fields below"
    bits = [f"{name}={parsed[key]}"
            for key, name in DISPLAY_NAMES.items() if key in parsed]
    return "read from the label: " + ", ".join(bits)
