"""Label plate photos: metadata, plate edges, track centres, counts. One pass each.

The spec originally had three passes over every photo, because counts came
from the workbook. Counts are typed now, so all three collapse into one
sitting: read the handwriting off the photo, click, type the numbers, next.

Run:  ./venv/bin/python -m src.label --limit 10
      ./venv/bin/python -m src.label
      ./venv/bin/python -m src.label --images IMG_0375 IMG_0939

The photo opens first and stays open for the whole photo, because every stage
needs it: the handwriting to transcribe, the tracks to click, and the track
labels to count against.

Clicking, per photo:
  2 clicks   left edge of the plate, then the right edge
  2 clicks   top and bottom of any one clear track, which sets the tilt
  n clicks   each track, starting at the DENSEST and working to the most
             dilute. That is right-to-left on a dense_right plate. The dense
             end is identifiable without counting across, so starting there
             saves working out which streak is which first. `track_index` is
             still stored positionally, 0 = leftmost.

Track positions are stored as a fraction of plate width, not as pixels. Plate
radius varied over 40% across five images at the same capture resolution, so
pixel coordinates do not transfer between photos. The two edge clicks make
that normalisation possible before a plate detector exists, and they double as
measured plate extent for Phase 2.

The tilt clicks exist because plates are not always photographed square on.
Tracks then run at an angle, and a vertical guide line does not sit on the
track it is meant to mark. With the tilt measured, guides follow the tracks and
every track position is projected to one reference height, so two tracks
clicked at different heights are still comparable. The angle is stored as
`tilt_deg`, which is ground truth for the rotation step in Phase 2.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt

from src import labelparse, labelstore
from src.loader import corpus_paths, load_plate_image

RAW_IMAGES = Path(__file__).resolve().parent.parent / "data" / "raw_images"

QUALITY_CHOICES = {"g": "good", "o": "ok", "u": "ugly"}
DISPLAY_MAX_PX = 1800

# Angle from vertical, in degrees, past which a plate is worth remarking on.
# Across 23 labeled plates the tilt ran -7.7 to +3.2, so anything past 10 is
# outside what normal handling produces. Past 60 the frame itself is rotated
# and the loader's normalisation did not fit that photo.
TILT_NOTABLE_DEG = 10
TILT_WRONG_FRAME_DEG = 60


def click_plan(n_tracks: int, dilution_start: int, direction: str):
    """Work out what order to ask for track clicks, and where each one belongs.

    Clicking runs from the least-diluted track to the most. The dense end is
    the one you can pick out of a photo without counting across, so starting
    there saves working out which streak is which before you begin.

    Returns (click_labels, click_to_index, dense_side):

    - `click_labels[i]` is the dilution exponent for the i-th click.
    - `click_to_index[i]` is where that click is stored. `track_index` stays
      positional with 0 as the leftmost track, because positions.csv and every
      registration score depend on that, so a dense_right plate is clicked in
      descending index order and mapped back.
    - `dense_side` is "left" or "right", for the prompts.
    """
    click_labels = [dilution_start - i for i in range(n_tracks)]
    if direction == "dense_right":
        return click_labels, [n_tracks - 1 - i for i in range(n_tracks)], "right"
    return click_labels, list(range(n_tracks)), "left"


def resolve_default(field, draft, parsed, previous, fallback=None):
    """Pick the default to offer for one prompt.

    Three sources, most specific first:

    1. `draft`, a saved transcription from an earlier attempt at this photo.
       If it exists the photo is being redone, so it beats everything.
    2. `parsed`, read from the label string just typed. Specific to this photo.
    3. `previous`, what the last photo used. Consecutive photos share 5 or 6 of
       8 fields, so this is right more often than not, and wrong cheaply.

    Empty strings count as absent, otherwise a blank note on one photo would
    suppress the parsed value on the next.
    """
    for source in (draft, parsed, previous or {}):
        if source and source.get(field) not in (None, ""):
            return source[field]
    return fallback


class Skip(Exception):
    """Raised to abandon the current photo without saving."""


class Quit(Exception):
    """Raised to stop the session cleanly."""


def _tick(fig, seconds: float = 0.05) -> None:
    """Let the window process events without stealing focus.

    plt.pause() calls show() internally, which raises the window to the front
    on macOS. Called before every terminal prompt that put the photo on top of
    whatever you were typing into. start_event_loop does the waiting without
    the raise.
    """
    if not plt.fignum_exists(fig.number):
        return
    if fig.stale:
        fig.canvas.draw_idle()
    fig.canvas.flush_events()
    fig.canvas.start_event_loop(seconds)


class PhotoWindow:
    """The plate photo, open for the whole time one photo is being labeled.

    Clicks come in three stages: the two plate edges, two points down one track
    to establish the tilt, then one per track.

    Track clicking runs from the least-diluted track to the most, not left to
    right. The dense end is the one you can pick out without counting, so
    starting there removes a step. Which physical direction that is depends on
    the plate. Storage is unaffected: `track_index` stays positional with 0 as
    the leftmost track, and the caller maps click order back to it.

    The tilt stage exists because plates are not always photographed square on.
    When they are not, the tracks run at an angle, a vertical guide line does
    not follow the track it is meant to mark, and the person clicking has to
    guess. Two clicks down any clear track fix that: every later guide draws at
    the measured angle, and track positions get projected to a common height so
    they can be compared to each other.

    The banner sits above the image rather than on it. Track markers are drawn
    inside the image, and the two used to collide.
    """

    def __init__(self, img):
        self.img = img
        self.step = max(1, round(max(img.rgb.shape[:2]) / DISPLAY_MAX_PX))
        self.clicks: list[tuple[float, float]] = []
        self.marks: list[list] = []  # one list of artists per click, so undo is exact
        self.armed = False
        self.skip = False
        self.total = 0
        self.labels: list[int] | None = None
        self.dense_side = "right"
        self.n_tracks = 0
        self.display_h, self.display_w = img.rgb[:: self.step, :: self.step].shape[:2]

        self.fig, self.ax = plt.subplots(figsize=(11, 8.5))
        self.ax.imshow(img.rgb[:: self.step, :: self.step])
        self.ax.set_axis_off()
        self.fig.canvas.manager.set_window_title(img.image_id)
        self.fig.subplots_adjust(top=0.90, bottom=0.02, left=0.02, right=0.98)

        self.banner = self.fig.text(
            0.5, 0.965, "", ha="center", va="top", fontsize=14,
            color="white", weight="bold",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#c0392b", alpha=0.95),
        )
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)

    # display -------------------------------------------------------------

    def say(self, text: str) -> None:
        self.banner.set_text(text)
        self.fig.canvas.draw_idle()

    def open(self) -> None:
        self.say("Read the label off this plate and type it in the terminal")
        plt.show(block=False)
        _tick(self.fig, 0.2)

    def close(self) -> None:
        plt.close(self.fig)

    def is_open(self) -> bool:
        return plt.fignum_exists(self.fig.number)

    # clicking ------------------------------------------------------------

    def _instruction(self) -> str:
        if not self.armed:
            return "Click this window to focus it, then press SPACE to begin"
        n = len(self.clicks)
        hint = "        (u = undo, esc = skip)"
        if n == 0:
            return "Click the LEFT edge of the plate" + hint
        if n == 1:
            return "Click the RIGHT edge of the plate" + hint
        if n == 2:
            return "Pick any clear track: click its TOP" + hint
        if n == 3:
            return "Now click the BOTTOM of that same track" + hint
        if n >= self.total:
            return "All clicked. Type the counts in the terminal."
        warning = ""
        angle = abs(math.degrees(math.atan(self.tilt)))
        if angle >= TILT_WRONG_FRAME_DEG:
            warning = f"TRACKS LOOK SIDEWAYS ({angle:.0f}deg). Wrong frame?  "
        elif angle >= TILT_NOTABLE_DEG:
            warning = f"Steep tilt ({angle:.0f}deg).  "
        i = n - 4
        if not self.labels:
            return warning + f"Click track {i + 1} of {self.n_tracks}" + hint
        dilution = f"10^{self.labels[i]}"
        if i == 0:
            side = "RIGHT" if self.dense_side == "right" else "LEFT"
            return warning + f"Click the DENSEST track, {dilution}, on the {side}" + hint
        toward = "left" if self.dense_side == "right" else "right"
        return (warning + f"Click {dilution}  ({i + 1} of {self.n_tracks}), "
                f"moving {toward}" + hint)

    def _refresh(self) -> None:
        self.banner.set_text(self._instruction())
        self.fig.canvas.draw_idle()

    @property
    def tilt(self) -> float:
        """dx per unit dy along a track. 0 when the tracks run straight down."""
        if len(self.clicks) < 4:
            return 0.0
        (x0, y0), (x1, y1) = self.clicks[2], self.clicks[3]
        if abs(y1 - y0) < 1e-6:
            return 0.0
        return (x1 - x0) / (y1 - y0)

    @property
    def reference_y(self) -> float:
        """The height track positions are compared at: the middle of the track
        span the tilt was measured over."""
        if len(self.clicks) < 4:
            return self.display_h / 2
        return (self.clicks[2][1] + self.clicks[3][1]) / 2

    def _track_line(self, x: float, y: float, **kw):
        """A guide line through (x, y) running along the tracks, not straight down."""
        t = self.tilt
        ys = [0, self.display_h]
        xs = [x + (yy - y) * t for yy in ys]
        return self.ax.plot(xs, ys, **kw)[0]

    def _on_click(self, event) -> None:
        if not self.armed or event.inaxes is not self.ax or event.xdata is None:
            return
        if len(self.clicks) >= self.total:
            return
        x, y = event.xdata, event.ydata
        self.clicks.append((x, y))
        n = len(self.clicks)
        artists = []

        if n <= 2:  # plate edges
            artists.append(self.ax.axvline(x, color="deepskyblue", lw=2))
        elif n <= 4:  # the two tilt points
            artists.append(self.ax.plot(x, y, "o", color="magenta", ms=9)[0])
            if n == 4:
                # The tilt is known now, so show the axis it produced.
                artists.append(self._track_line(x, y, color="magenta", lw=1.5, alpha=0.8))
        else:  # track centres
            i = n - 5
            caption = f"{i}" if self.labels is None else f"{i}\n10^{self.labels[i]}"
            label_y = 20 if i % 2 == 0 else 130
            artists.append(self._track_line(x, y, color="gold", lw=1.3, ls="--"))
            artists.append(self.ax.text(
                x + (label_y - y) * self.tilt, label_y, caption, color="black",
                fontsize=10, weight="bold", ha="center", va="top",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="gold", alpha=0.9),
            ))

        self.marks.append(artists)
        self._refresh()

    def _on_key(self, event) -> None:
        if event.key == " " and not self.armed:
            self.armed = True
            self._refresh()
        elif event.key == "escape":
            self.skip = True
            plt.close(self.fig)
        elif event.key == "u" and self.clicks:
            self.clicks.pop()
            for artist in self.marks.pop():
                artist.remove()
            self._refresh()

    def collect_clicks(self, n_tracks: int, labels: list[int],
                       dense_side: str = "right"):
        """Wait for plate edges, the track tilt, and the track centres.

        Returns (left_px, right_px, track_px, tilt_deg) in full-resolution
        pixels, and leaves the window open so counts can be typed against it.

        Track x positions are projected along the tilt to a single reference
        height before being returned. Without that, two tracks clicked at
        different heights on a tilted plate would be recorded at x positions
        that differ because of where they were clicked rather than because of
        where the tracks are.
        """
        self.n_tracks = n_tracks
        self.labels = labels
        self.dense_side = dense_side
        self.total = 4 + n_tracks
        self._refresh()

        # Returns as soon as the clicks are in. Closing the window or pressing
        # escape also ends the wait, so this cannot hang the terminal the way
        # a blocking ginput call did.
        while len(self.clicks) < self.total and not self.skip and self.is_open():
            _tick(self.fig)

        if self.skip or len(self.clicks) < self.total:
            self.close()
            raise Skip

        t, ref = self.tilt, self.reference_y
        left, right = sorted(x for x, _ in self.clicks[:2])
        tracks = [x + (ref - y) * t for x, y in self.clicks[4:]]
        tilt_deg = math.degrees(math.atan(t))
        return (left * self.step, right * self.step,
                [x * self.step for x in tracks], tilt_deg)


# terminal prompts --------------------------------------------------------


def ask(prompt: str, default: str | None = None) -> str:
    """Prompt until non-empty. 's' skips this photo, 'q' quits the session."""
    suffix = f" [{default}]" if default not in (None, "") else ""
    while True:
        raw = input(f"{prompt}{suffix}: ").strip()
        if raw.lower() == "q":
            raise Quit
        if raw.lower() == "s":
            raise Skip
        if raw:
            return raw
        if default not in (None, ""):
            return str(default)


def ask_int(prompt: str, default=None) -> int:
    while True:
        raw = ask(prompt, default)
        try:
            return int(raw)
        except ValueError:
            print(f"  not a whole number: {raw!r}")


def ask_choice(prompt: str, choices: dict[str, str], default=None) -> str:
    options = "/".join(f"{k}={v}" for k, v in choices.items())
    while True:
        raw = ask(f"{prompt} ({options})", default).lower()
        if raw in choices:
            return choices[raw]
        if raw in choices.values():
            return raw
        print(f"  pick one of: {options}")


def ask_count(prompt: str) -> tuple[str, bool]:
    """A colony count: a whole number, or TN for too numerous to count."""
    while True:
        raw = ask(prompt)
        if raw.lower() in ("tn", "t"):
            return "TN", True
        try:
            n = int(raw)
        except ValueError:
            print(f"  give a whole number or TN, not {raw!r}")
            continue
        if n < 0:
            print("  counts cannot be negative")
            continue
        return str(n), False


# one photo ---------------------------------------------------------------


def label_one(path: Path, previous: dict | None = None) -> dict:
    img = load_plate_image(path)
    print(f"\n{'=' * 62}\n{img.image_id}  {img.width}x{img.height}  "
          f"flag {img.exif_orientation}  {img.capture_datetime}\n{'=' * 62}")
    print("  s = skip this photo, q = quit and save what is done")
    print("  Opening the photo. It may open behind this terminal.\n")

    window = PhotoWindow(img)
    window.open()

    try:
        draft = labelstore.load_draft(img.image_id)
        if draft:
            print("  Found saved transcription from a previous attempt.")
            print("  Press Enter to accept each value, or type over it.")
        elif previous:
            print("  Defaults carried over from the previous photo where the")
            print("  label does not say otherwise. Press Enter to accept.")

        label_raw = ask("Label, exactly as written on the plate", draft.get("label_raw"))

        # Three sources for every default, most specific first: a saved draft
        # from a previous attempt at this photo, then whatever the label itself
        # says, then whatever the last photo used. All of them are suggestions
        # in brackets that typing over replaces.
        parsed = labelparse.parse_label(label_raw)
        if parsed and not draft:
            print(f"  {labelparse.describe(parsed)}")

        def prior(field, fallback=None):
            return resolve_default(field, draft, parsed, previous, fallback)

        timepoint_h = ask_int("Timepoint (hours)", prior("timepoint_h"))
        sample = ask("Sample", prior("sample"))
        biol_rep = ask("Biological rep", prior("biol_rep"))
        tech_rep = ask("Technical rep", prior("tech_rep"))
        n_tracks = ask_int("Tracks plated", prior("n_tracks_plated", 6))
        dilution_start = ask_int("Least-diluted exponent (e.g. -1 for 10^-1)",
                                 prior("dilution_start"))
        direction = ask_choice("Which end holds the least-diluted track?",
                               {"l": "dense_left", "r": "dense_right"},
                               prior("direction_truth"))
        quality = ask_choice("Image quality", QUALITY_CHOICES, prior("quality", "g"))
        notes = input(f"Notes (optional) [{prior('notes', '')}]: ").strip() \
            or prior("notes", "")

        dilution_end = dilution_start - (n_tracks - 1)

        # The range and the track count have to agree. If the label wrote a
        # range and the count contradicts it, one of the two is wrong and
        # continuing means clicking a track that is not there, or missing one.
        if "dilution_end" in parsed and parsed["dilution_end"] != dilution_end:
            print(f"\n  These disagree:")
            print(f"    the label says 10^{parsed['dilution_start']} "
                  f"to 10^{parsed['dilution_end']}, which is "
                  f"{abs(parsed['dilution_start'] - parsed['dilution_end']) + 1} tracks")
            print(f"    you entered {n_tracks} tracks starting at "
                  f"10^{dilution_start}, which ends at 10^{dilution_end}")
            if ask_choice("  Go with the label's range?",
                          {"y": "label", "n": "entered"}, "y") == "label":
                dilution_start = parsed["dilution_start"]
                dilution_end = parsed["dilution_end"]
                n_tracks = abs(dilution_start - dilution_end) + 1
                print(f"  using {n_tracks} tracks, 10^{dilution_start} "
                      f"to 10^{dilution_end}")

        labelstore.save_draft(img.image_id, {
            "label_raw": label_raw, "timepoint_h": timepoint_h, "sample": sample,
            "biol_rep": biol_rep, "tech_rep": tech_rep, "n_tracks_plated": n_tracks,
            "dilution_start": dilution_start, "dilution_end": dilution_end,
            "direction_truth": direction, "quality": quality, "notes": notes,
        })

        click_labels, click_to_index, dense_side = click_plan(
            n_tracks, dilution_start, direction)
        order = "right to left" if dense_side == "right" else "left to right"
        print(f"\n  Now click, in the photo window. {4 + n_tracks} clicks:")
        print("  1-2  the plate's left edge, then its right edge")
        print("  3-4  the top and bottom of any one clear track (sets the tilt)")
        print(f"  5+   each track starting at the DENSEST (10^{click_labels[0]}) "
              f"and working to 10^{click_labels[-1]}, so {order}")
        print("  Press SPACE in the window first. u = undo, esc = skip.")
        print("  Transcription is saved, so a skip here costs clicks only.\n")

        left_px, right_px, track_px, tilt_deg = window.collect_clicks(
            n_tracks, click_labels, dense_side)

        angle = abs(tilt_deg)
        if angle >= TILT_WRONG_FRAME_DEG:
            print(f"\n  The tracks run {angle:.0f} degrees off vertical on this photo.")
            print("  That usually means the whole frame is rotated and the loader's")
            print("  normalisation did not fit it. Worth checking before this row is")
            print("  used for anything.")
        elif angle >= TILT_NOTABLE_DEG:
            print(f"\n  Note: {angle:.0f} degrees off vertical, steeper than the "
                  f"-7.7 to +3.2 seen so far.")
        plate_width = right_px - left_px
        if plate_width <= 0:
            print("  plate edges look wrong, skipping this photo")
            raise Skip

        # The clicks should march steadily away from the dense end. If they do
        # not, either the direction answer is backwards or a click landed on the
        # wrong track, and both put wrong dilutions on every row.
        drift = [b - a for a, b in zip(track_px, track_px[1:])]
        expected = -1 if dense_side == "right" else 1
        if any(d * expected <= 0 for d in drift):
            print(f"\n  Warning: the clicks do not run steadily {order}.")
            print(f"  You said the densest track is on the {dense_side}. If that is")
            print("  backwards, press s now to skip and redo rather than typing")
            print("  six counts against the wrong dilutions.")

        print("\n  Counts, in the order you clicked. Whole number, 0, or TN.")
        print("  Each track is labeled with its dilution in the photo.")
        positions, tracks = [], []
        for click_i, x in enumerate(track_px):
            dilution = click_labels[click_i]
            index = click_to_index[click_i]
            count, is_tn = ask_count(f"    10^{dilution}")
            positions.append({
                "image_id": img.image_id,
                "track_index": index,
                "x_center_rel": round((x - left_px) / plate_width, 5),
            })
            tracks.append({
                "image_id": img.image_id,
                "track_index": index,
                "dilution_label": dilution,
                "colonies_truth": count,
                "is_tn": is_tn,
                "is_visible": is_tn or count != "0",
            })

        # Stored in positional order, 0 = leftmost, whichever way they were
        # clicked. Everything downstream reads track_index positionally.
        positions.sort(key=lambda r: r["track_index"])
        tracks.sort(key=lambda r: r["track_index"])

        labelstore.save(
            {
                "image_id": img.image_id,
                "filename": path.name,
                "capture_datetime": (img.capture_datetime.isoformat()
                                     if img.capture_datetime else ""),
                "exif_orientation": img.exif_orientation,
                "image_width": img.width,
                "image_height": img.height,
                "plate_left_px": round(left_px, 1),
                "plate_right_px": round(right_px, 1),
                "tilt_deg": round(tilt_deg, 3),
                "timepoint_h": timepoint_h,
                "sample": sample,
                "biol_rep": biol_rep,
                "tech_rep": tech_rep,
                "dilution_start": dilution_start,
                "dilution_end": dilution_end,
                "n_tracks_plated": n_tracks,
                "label_raw": label_raw,
                "direction_truth": direction,
                "quality": quality,
                "notes": notes,
            },
            positions,
            tracks,
        )
        labelstore.clear_draft(img.image_id)
        print(f"  saved {img.image_id}")
        return {
            "timepoint_h": timepoint_h, "sample": sample, "biol_rep": biol_rep,
            "tech_rep": tech_rep, "n_tracks_plated": n_tracks,
            "dilution_start": dilution_start, "direction_truth": direction,
            "quality": quality,
        }
    finally:
        window.close()


def discard_labels(image_ids: set[str]) -> bool:
    """Show what --redo would delete, then delete it once confirmed.

    Returns False if there is nothing to do or the user backs out. Labeling a
    photo costs several minutes of clicking, so the rows are printed in full
    before anything is removed rather than deleted on the user's say-so alone.
    """
    existing = labelstore.rows_for(image_ids)
    if not existing:
        print(f"No existing labels for: {', '.join(sorted(image_ids))}")
        print("Nothing to discard. Use --images to label them normally.")
        return False

    print("This will permanently delete:\n")
    for filename, rows in existing.items():
        print(f"  {filename}  ({len(rows)} row{'s' if len(rows) != 1 else ''})")
        for row in rows:
            if filename == "images.csv":
                print(f"    {row['image_id']}  {row['label_raw']}  "
                      f"{row['direction_truth']}  {row['n_tracks_plated']} tracks")
            elif filename == "tracks.csv":
                print(f"    track {row['track_index']} "
                      f"(10^{row['dilution_label']}) = {row['colonies_truth']}")
            else:
                print(f"    track {row['track_index']} at {row['x_center_rel']}")
        print()

    if input("Delete these and relabel? (yes/no): ").strip().lower() not in ("y", "yes"):
        print("Left alone.")
        return False

    # Keep the transcription. A redo is nearly always about the clicks being
    # wrong, not the handwriting being misread, so the metadata comes back as
    # prefilled defaults rather than being typed out again.
    carried = 0
    for row in existing.get("images.csv", []):
        labelstore.save_draft(row["image_id"], {
            field: row[field] for field in (
                "label_raw", "timepoint_h", "sample", "biol_rep", "tech_rep",
                "n_tracks_plated", "dilution_start", "dilution_end",
                "direction_truth", "quality", "notes",
            ) if row.get(field)
        })
        carried += 1

    removed = labelstore.delete_labels(image_ids)
    for filename, n in removed.items():
        print(f"  removed {n} from {filename}")
    if carried:
        print(f"  kept the transcription for {carried} photo"
              f"{'s' if carried != 1 else ''}; press Enter through the prompts")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", nargs="*", help="specific image_ids, e.g. IMG_0375")
    parser.add_argument("--from-file", dest="from_file",
                        help="file of image_ids, one per line, # comments ignored")
    parser.add_argument("--redo", nargs="+", metavar="IMAGE_ID",
                        help="discard existing labels for these images and label them again")
    parser.add_argument("--limit", type=int, help="stop after this many photos")
    parser.add_argument("--dir", default=RAW_IMAGES, help="where the photos live")
    args = parser.parse_args()

    if args.redo and not discard_labels(set(args.redo)):
        return 0

    if args.from_file:
        listed = [line.split("#")[0].strip()
                  for line in Path(args.from_file).read_text().splitlines()]
        args.images = (args.images or []) + [i for i in listed if i]

    paths = corpus_paths(args.dir)
    if args.redo:
        args.images = args.redo
    if args.images:
        wanted = set(args.images)
        paths = [p for p in paths if p.stem in wanted]
        missing = wanted - {p.stem for p in paths}
        if missing:
            print(f"Not found: {', '.join(sorted(missing))}")

    done = labelstore.labeled_ids()
    todo = [p for p in paths if p.stem not in done]
    if args.limit:
        todo = todo[: args.limit]

    if not todo:
        print(f"Nothing to do. {len(done)} photos already labeled.")
        return 0

    print(f"{len(todo)} photos to label ({len(done)} already done).")

    labeled = 0
    previous: dict | None = None
    for path in todo:
        try:
            previous = label_one(path, previous) or previous
            labeled += 1
        except Skip:
            print(f"  skipped {path.stem}")
            plt.close("all")
        except Quit:
            plt.close("all")
            break

    total = len(labelstore.labeled_ids())
    print(f"\nLabeled {labeled} this session. {total} total.")
    print(f"  {labelstore.IMAGES_CSV}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
