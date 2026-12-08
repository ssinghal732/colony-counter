"""Checks on the label store that do not need a display.

Run:  ./venv/bin/python -m src.test_labelstore
"""

from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path

from src import labelstore
from src.labelstore import dilution_label

failures: list[str] = []


def check(name: str, got, want) -> None:
    if got != want:
        failures.append(f"{name}: got {got!r}, wanted {want!r}")


def test_dilution_labels() -> None:
    # -1 to -6, densest on the right. Rightmost track is the least diluted.
    for i, want in enumerate([-6, -5, -4, -3, -2, -1]):
        check(f"dense_right start=-1 idx={i}", dilution_label(i, 6, -1, "dense_right"), want)

    # Same plate photographed the other way round.
    for i, want in enumerate([-1, -2, -3, -4, -5, -6]):
        check(f"dense_left start=-1 idx={i}", dilution_label(i, 6, -1, "dense_left"), want)

    # 0 to -5, the other range seen in the corpus.
    check("dense_right start=0 leftmost", dilution_label(0, 6, 0, "dense_right"), -5)
    check("dense_right start=0 rightmost", dilution_label(5, 6, 0, "dense_right"), 0)

    # 7 tracks, which the spec says happens occasionally.
    check("7 tracks rightmost", dilution_label(6, 7, -2, "dense_right"), -2)
    check("7 tracks leftmost", dilution_label(0, 7, -2, "dense_right"), -8)


def test_save_and_resume() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        labelstore.IMAGES_CSV = tmp / "images.csv"
        labelstore.POSITIONS_CSV = tmp / "positions.csv"
        labelstore.TRACKS_CSV = tmp / "tracks.csv"

        check("no labels yet", labelstore.labeled_ids(), set())

        image_row = {f: "" for f in labelstore.IMAGES_FIELDS}
        image_row["image_id"] = "IMG_0375"
        positions = [{"image_id": "IMG_0375", "track_index": i, "x_center_rel": i / 10}
                     for i in range(6)]
        tracks = [{"image_id": "IMG_0375", "track_index": i, "dilution_label": -6 + i,
                   "colonies_truth": "0", "is_tn": False, "is_visible": False}
                  for i in range(6)]
        labelstore.save(image_row, positions, tracks)

        check("resume sees it", labelstore.labeled_ids(), {"IMG_0375"})

        with labelstore.POSITIONS_CSV.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        check("positions written", len(rows), 6)
        check("x_center_rel survives", rows[3]["x_center_rel"], "0.3")

        # A second photo appends rather than overwriting, and writes one header.
        image_row2 = dict(image_row, image_id="IMG_0939")
        labelstore.save(image_row2, positions[:1], tracks[:1])
        check("both present", labelstore.labeled_ids(), {"IMG_0375", "IMG_0939"})

        header_lines = [l for l in labelstore.IMAGES_CSV.read_text().splitlines()
                        if l.startswith("image_id,")]
        check("exactly one header", len(header_lines), 1)


def test_drafts() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        labelstore.DRAFTS_JSON = Path(tmp) / "_drafts.json"

        check("no draft yet", labelstore.load_draft("IMG_0375"), {})

        labelstore.save_draft("IMG_0375", {"sample": "33", "timepoint_h": 6})
        check("draft round trips", labelstore.load_draft("IMG_0375"),
              {"sample": "33", "timepoint_h": 6})

        # A second photo's draft does not disturb the first.
        labelstore.save_draft("IMG_0939", {"sample": "comp"})
        check("first draft intact", labelstore.load_draft("IMG_0375")["sample"], "33")

        # Re-saving replaces rather than merges.
        labelstore.save_draft("IMG_0375", {"sample": "13"})
        check("draft replaced", labelstore.load_draft("IMG_0375"), {"sample": "13"})

        labelstore.clear_draft("IMG_0375")
        check("cleared", labelstore.load_draft("IMG_0375"), {})
        check("sibling survives clear", labelstore.load_draft("IMG_0939"), {"sample": "comp"})

        # Clearing something absent is harmless.
        labelstore.clear_draft("IMG_9999")

        # A corrupt drafts file must not stop a labeling session.
        labelstore.DRAFTS_JSON.write_text("{ this is not json")
        check("corrupt file degrades quietly", labelstore.load_draft("IMG_0375"), {})


def test_delete_labels() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        labelstore.IMAGES_CSV = tmp / "images.csv"
        labelstore.POSITIONS_CSV = tmp / "positions.csv"
        labelstore.TRACKS_CSV = tmp / "tracks.csv"

        def photo(image_id):
            row = {f: "" for f in labelstore.IMAGES_FIELDS}
            row["image_id"] = image_id
            pos = [{"image_id": image_id, "track_index": i, "x_center_rel": 0.1 * i}
                   for i in range(6)]
            trk = [{"image_id": image_id, "track_index": i, "dilution_label": -6 + i,
                    "colonies_truth": "0", "is_tn": False, "is_visible": False}
                   for i in range(6)]
            labelstore.save(row, pos, trk)

        photo("IMG_0375")
        photo("IMG_0939")

        seen = labelstore.rows_for({"IMG_0375"})
        check("rows_for finds the image row", len(seen["images.csv"]), 1)
        check("rows_for finds its tracks", len(seen["tracks.csv"]), 6)
        check("rows_for ignores the other photo",
              all(r["image_id"] == "IMG_0375" for rows in seen.values() for r in rows), True)

        removed = labelstore.delete_labels({"IMG_0375"})
        check("removed one image row", removed["images.csv"], 1)
        check("removed six positions", removed["positions.csv"], 6)
        check("removed six tracks", removed["tracks.csv"], 6)

        check("gone from resume set", labelstore.labeled_ids(), {"IMG_0939"})
        check("nothing left behind", labelstore.rows_for({"IMG_0375"}), {})

        survivor = labelstore.rows_for({"IMG_0939"})
        check("other photo untouched", len(survivor["tracks.csv"]), 6)

        # Headers survive, so the files stay readable after a delete.
        header = labelstore.TRACKS_CSV.read_text().splitlines()[0]
        check("tracks header intact", header.startswith("image_id,"), True)

        # Deleting something absent is a no-op, which is what makes an
        # interrupted --redo safe to just run again.
        again = labelstore.delete_labels({"IMG_0375"})
        check("second delete removes nothing", sum(again.values()), 0)
        check("survivor still there", labelstore.labeled_ids(), {"IMG_0939"})

        # Relabeling after a delete appends cleanly rather than duplicating.
        photo("IMG_0375")
        check("relabel restores it", labelstore.labeled_ids(), {"IMG_0375", "IMG_0939"})
        check("no duplicate tracks", len(labelstore.rows_for({"IMG_0375"})["tracks.csv"]), 6)


def main() -> int:
    test_dilution_labels()
    test_save_and_resume()
    test_drafts()
    test_delete_labels()

    if failures:
        print(f"FAILED ({len(failures)})")
        for f in failures:
            print(f"  {f}")
        return 1
    print("PASSED: dilution labels, append/resume, drafts, and delete/redo.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
