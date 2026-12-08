"""Reading and writing the three label CSVs.

Split out from the interactive tool so it can be tested without a display.

Rows are appended after each photo rather than held until the end. Labeling
50 plates is a long sitting, and losing 40 of them to a crash on the 41st is
not a risk worth taking for the convenience of one write at exit.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

METADATA_DIR = Path(__file__).resolve().parent.parent / "data" / "metadata"

IMAGES_CSV = METADATA_DIR / "images.csv"
POSITIONS_CSV = METADATA_DIR / "positions.csv"
TRACKS_CSV = METADATA_DIR / "tracks.csv"
DRAFTS_JSON = METADATA_DIR / "_drafts.json"

IMAGES_FIELDS = [
    "image_id",
    "filename",
    "capture_datetime",
    "exif_orientation",
    "image_width",
    "image_height",
    "plate_left_px",
    "plate_right_px",
    "tilt_deg",
    "timepoint_h",
    "sample",
    "biol_rep",
    "tech_rep",
    "dilution_start",
    "dilution_end",
    "n_tracks_plated",
    "label_raw",
    "direction_truth",
    "quality",
    "notes",
]

POSITIONS_FIELDS = ["image_id", "track_index", "x_center_rel"]

TRACKS_FIELDS = [
    "image_id",
    "track_index",
    "dilution_label",
    "colonies_truth",
    "is_tn",
    "is_visible",
]


def _append(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def labeled_ids() -> set[str]:
    """image_ids already in images.csv, so a session can be resumed."""
    if not IMAGES_CSV.exists():
        return set()
    with IMAGES_CSV.open(newline="") as fh:
        return {row["image_id"] for row in csv.DictReader(fh)}


def save(image_row: dict, position_rows: list[dict], track_rows: list[dict]) -> None:
    """Write one photo's labels. Positions and tracks first, image row last.

    Order matters for resuming: images.csv is what labeled_ids() reads, so it
    is written only once the other two have landed. A crash mid-save leaves an
    image looking unlabeled and it gets redone, rather than looking done with
    pieces missing.
    """
    _append(POSITIONS_CSV, POSITIONS_FIELDS, position_rows)
    _append(TRACKS_CSV, TRACKS_FIELDS, track_rows)
    _append(IMAGES_CSV, IMAGES_FIELDS, [image_row])


def rows_for(image_ids: set[str]) -> dict[str, list[dict]]:
    """Everything currently stored for these images, so it can be shown before
    anything is deleted."""
    found: dict[str, list[dict]] = {}
    for path in (IMAGES_CSV, POSITIONS_CSV, TRACKS_CSV):
        if not path.exists():
            continue
        with path.open(newline="") as fh:
            matching = [r for r in csv.DictReader(fh) if r["image_id"] in image_ids]
        if matching:
            found[path.name] = matching
    return found


def delete_labels(image_ids: set[str]) -> dict[str, int]:
    """Remove every row for these images from all three CSVs.

    Children first, parent last. images.csv is what the resume check reads, so
    if this is interrupted partway the photo still looks labeled and running
    --redo again finishes the job. Deleting rows that are not there is a no-op,
    which is what makes the retry safe.

    Each file is rewritten through a temporary file and swapped into place, so
    a crash mid-write cannot leave a half-written CSV.
    """
    removed: dict[str, int] = {}
    for path in (POSITIONS_CSV, TRACKS_CSV, IMAGES_CSV):
        if not path.exists():
            continue
        with path.open(newline="") as fh:
            reader = csv.DictReader(fh)
            fields = reader.fieldnames or []
            rows = list(reader)
        keep = [r for r in rows if r["image_id"] not in image_ids]
        removed[path.name] = len(rows) - len(keep)

        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(keep)
        tmp.replace(path)
    return removed


def _read_drafts() -> dict[str, dict]:
    if not DRAFTS_JSON.exists():
        return {}
    try:
        return json.loads(DRAFTS_JSON.read_text())
    except json.JSONDecodeError:
        return {}


def save_draft(image_id: str, metadata: dict) -> None:
    """Stash typed metadata before the clicking starts.

    Typing is the slow part of labeling and clicking is where things go wrong,
    so the typing is banked first. Escaping, quitting, or crashing after this
    point costs clicks, never transcription.
    """
    drafts = _read_drafts()
    drafts[image_id] = metadata
    DRAFTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    DRAFTS_JSON.write_text(json.dumps(drafts, indent=2, sort_keys=True))


def load_draft(image_id: str) -> dict:
    return _read_drafts().get(image_id, {})


def clear_draft(image_id: str) -> None:
    drafts = _read_drafts()
    if drafts.pop(image_id, None) is not None:
        DRAFTS_JSON.write_text(json.dumps(drafts, indent=2, sort_keys=True))


def dilution_label(track_index: int, n_tracks: int, dilution_start: int,
                   direction: str) -> int:
    """Which dilution a positional track index corresponds to.

    track_index is positional, 0 = leftmost in the image. direction says which
    end holds the least-diluted track. This is derived, never typed, and never
    stored in pipeline output: it is fully determined by these four values.
    """
    if direction == "dense_left":
        return dilution_start - track_index
    return dilution_start - (n_tracks - 1 - track_index)
