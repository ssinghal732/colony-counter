"""The canonical image loader. Every stage that touches pixels goes through here.

Two silent-failure hazards this exists to close.

EXIF orientation. The corpus carries three flags: 360 images at flag 6, 71 at
flag 3, 4 at flag 8. A loader that ignores EXIF is therefore wrong by 90, 180
and 270 degrees at the same time, and no single correction recovers it. Nothing
looks broken when this happens; the coordinates are just wrong. Orientation is
applied exactly once, here, and nowhere else.

Colour order. PIL reads RGB, OpenCV expects BGR. That is the same shape of bug
on a different axis, and it will matter in Phase 2. This returns RGB, always.
Convert at the OpenCV boundary when it arrives, never in here.

Raw files are opened read-only and never written back.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import ExifTags, Image, ImageOps

IMAGE_SUFFIXES = {".jpg", ".jpeg"}

# EXIF orientation -> the rotation needed to display the stored pixels upright.
# Kept here so the verification script can check the loader against an
# independent implementation rather than against itself.
ROTATION_BY_FLAG = {
    1: "none",
    3: "180",
    6: "90 clockwise",
    8: "90 counter-clockwise",
}

# Applying EXIF gets the image the right way up for a viewer, but not the right
# way up for this project. The phone was held differently across sessions, so
# after EXIF correction the corpus still lands in three arrangements:
#
#   flag 6   portrait,  tracks vertical,   label at the top      (the reference)
#   flag 8   portrait,  tracks vertical,   label at the bottom   (180 degrees off)
#   flag 3   landscape, tracks HORIZONTAL, label on the right    (90 degrees off)
#
# One more rotation per flag brings all three to the reference. Values are k for
# np.rot90, which turns counter-clockwise.
#
# [MEASURED 2026-07-31] Checked by eye on 6 of the 71 flag-3 photos, spread
# across the corpus, and on all 4 flag-8 photos. 10/10 came out tracks-vertical
# with the label readable at the top.
#
# This works because the EXIF flag happens to predict how the plate sits in the
# frame. That is a pattern in this corpus, not a rule about photography: a plate
# shot sideways while the phone was held normally would come through wrong. It
# fails visibly rather than quietly, since the labeling tool shows the image.
NORMALISE_K = {1: 0, 6: 0, 3: 1, 8: 2}


@dataclass(frozen=True)
class PlateImage:
    """One loaded photo, upright, plus the metadata `images.csv` needs."""

    image_id: str
    path: Path
    rgb: np.ndarray  # (height, width, 3), uint8, RGB, tracks running vertical
    exif_orientation: int | None
    capture_datetime: datetime | None
    stored_size: tuple[int, int]  # (width, height) as written on disk
    normalise_k: int = 0  # extra quarter-turns applied after EXIF, see NORMALISE_K

    @property
    def height(self) -> int:
        return self.rgb.shape[0]

    @property
    def width(self) -> int:
        return self.rgb.shape[1]

    @property
    def is_portrait(self) -> bool:
        return self.height > self.width


def _capture_datetime(exif: Image.Exif) -> datetime | None:
    """Read DateTimeOriginal from the Exif sub-IFD.

    It is not at the top level. `exif.get(DateTimeOriginal)` returns None on
    every file in this corpus. The top-level `DateTime` tag does return a
    value, which is exactly what makes the naive read fail quietly: a column
    built from it looks populated while holding the wrong field.
    """
    raw = exif.get_ifd(ExifTags.IFD.Exif).get(ExifTags.Base.DateTimeOriginal)
    if not raw:
        return None
    return datetime.strptime(raw, "%Y:%m:%d %H:%M:%S")


def load_plate_image(path: Path | str) -> PlateImage:
    """Load one plate photo with the tracks running vertical, as RGB.

    Two rotations happen here and nowhere else: EXIF orientation, then the
    per-flag correction in NORMALISE_K that puts every photo in the same
    arrangement regardless of how the phone was held.

    An unrecognised orientation flag raises rather than passing the image
    through unrotated. A silently wrong rotation is the failure this whole
    module exists to prevent, so a new flag should stop the run and get looked
    at, not quietly produce coordinates nobody can trust.
    """
    path = Path(path)
    with Image.open(path) as im:
        stored_size = im.size
        exif = im.getexif()
        orientation = exif.get(ExifTags.Base.Orientation)
        capture = _capture_datetime(exif)
        upright = ImageOps.exif_transpose(im).convert("RGB")
        rgb = np.asarray(upright, dtype=np.uint8)

    if orientation not in NORMALISE_K:
        raise ValueError(
            f"{path.name}: EXIF orientation {orientation!r} has no known "
            f"normalisation. Look at the photo and add it to NORMALISE_K "
            f"rather than letting it through unrotated."
        )
    k = NORMALISE_K[orientation]
    if k:
        rgb = np.ascontiguousarray(np.rot90(rgb, k=k))

    return PlateImage(
        image_id=path.stem,
        path=path,
        rgb=rgb,
        exif_orientation=orientation,
        capture_datetime=capture,
        stored_size=stored_size,
        normalise_k=k,
    )


def corpus_paths(directory: Path | str) -> list[Path]:
    """Every plate photo in a directory, sorted.

    Suffix match is case-insensitive and covers both spellings: the corpus is
    434 `.JPG` and one `.jpeg`.
    """
    return sorted(
        p
        for p in Path(directory).iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
