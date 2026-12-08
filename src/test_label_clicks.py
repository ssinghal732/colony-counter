"""Drive the click handling headlessly, using real matplotlib events.

The interaction cannot be clicked by hand in a test, but it can be exercised:
synthetic MouseEvent and KeyEvent objects go through the same canvas callback
path a real click does, including the inaxes and xdata resolution.

Covers the three things that went wrong in the first version: a stray focus
click being recorded, no way to undo, and closing the window hanging forever.

Run:  ./venv/bin/python -m src.test_label_clicks
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backend_bases import KeyEvent, MouseEvent  # noqa: E402

from src import label  # noqa: E402

failures: list[str] = []


def check(name: str, got, want) -> None:
    if got != want:
        failures.append(f"{name}: got {got!r}, wanted {want!r}")


def check_deg(name: str, got, want) -> None:
    if abs(float(got) - want) > 0.05:
        failures.append(f"{name}: got {float(got):.4f}, wanted {want}")


def check_px(name: str, got, want) -> None:
    """Pixel positions, to within a pixel.

    Clicks make a data -> display -> data round trip through the matplotlib
    transform, so exact equality is the wrong bar. Sub-pixel error is far
    below the precision of a human aiming at a track centre anyway.
    """
    if abs(float(got) - want) > 1.0:
        failures.append(f"{name}: got {float(got):.4f}, wanted {want}")


class FakeImage:
    """Just enough of PlateImage for collect_clicks. 4032x3024 like the corpus."""

    image_id = "TEST_0001"
    rgb = np.zeros((4032, 3024, 3), dtype=np.uint8)


def _fire(fig, script) -> None:
    """Replay a script of ('click', xdata) and ('key', k) against the figure."""
    ax = fig.axes[0]
    for kind, value in script:
        if not plt.fignum_exists(fig.number):
            return
        if kind == "close":
            plt.close(fig)
            return
        if kind == "click":
            x, y = value if isinstance(value, tuple) else (value, 100.0)
            px, py = ax.transData.transform((x, y))
            event = MouseEvent("button_press_event", fig.canvas, px, py, button=1)
        else:
            event = KeyEvent("key_press_event", fig.canvas, value, 10, 10)
        fig.canvas.callbacks.process(event.name, event)


LABELS = [-6, -5, -4, -3, -2, -1]

# Two clicks down one track. Same x at both ends means the tracks run straight,
# so projecting to the reference height changes nothing.
STRAIGHT = [("click", (700, 200)), ("click", (700, 1000))]


def run(script):
    """Run a scripted interaction against a PhotoWindow. Returns result or 'SKIP'."""
    window = label.PhotoWindow(FakeImage())
    original = label._tick
    fired = {"done": False}

    def scripted_tick(fig, seconds=0.05):
        # collect_clicks waits by calling _tick. Replay the whole interaction on
        # the first call, then behave as a no-op so an unfinished script ends the
        # wait instead of spinning forever.
        if not fired["done"]:
            fired["done"] = True
            _fire(window.fig, script)
        elif len(window.clicks) < window.total:
            window.skip = True

    label._tick = scripted_tick
    try:
        return window.collect_clicks(n_tracks=6, labels=LABELS)
    except label.Skip:
        return "SKIP"
    finally:
        label._tick = original
        plt.close("all")


def test_stray_click_before_space_is_ignored() -> None:
    # 999 is the focus click. If it were recorded, the first plate edge would
    # land there and every position would be wrong.
    script = [("click", 999)]
    script += [("key", " ")]
    script += [("click", 100), ("click", 1400)]
    script += STRAIGHT
    script += [("click", x) for x in (300, 500, 700, 900, 1100, 1300)]
    result = run(script)
    check("not skipped", result != "SKIP", True)
    if result == "SKIP":
        return
    left, right, tracks, tilt = result
    # step is 2 for a 4032px image, so display coords double back to full res.
    check_px("left edge", left, 200.0)
    check_px("right edge", right, 2800.0)
    check("track count", len(tracks), 6)
    check_px("first track", tracks[0], 600.0)
    check_px("last track", tracks[-1], 2600.0)


def test_undo() -> None:
    script = [("key", " ")]
    script += [("click", 100), ("click", 1400)]
    script += STRAIGHT
    script += [("click", 300), ("click", 480)]   # 480 is a misclick
    script += [("key", "u")]                      # take it back
    script += [("click", x) for x in (500, 700, 900, 1100, 1300)]
    result = run(script)
    check("undo did not skip", result != "SKIP", True)
    if result == "SKIP":
        return
    _, _, tracks, _tilt = result
    check("undone click is gone", any(abs(t - 960.0) < 1.0 for t in tracks), False)
    check_px("replacement kept", tracks[1], 1000.0)
    check("still six tracks", len(tracks), 6)


def test_undo_across_the_edge_boundary() -> None:
    # Undoing back past the second edge must restore the edge prompt, not
    # leave a stray marker behind.
    script = [("key", " ")]
    script += [("click", 100), ("click", 1400)]
    script += STRAIGHT
    script += [("key", "u"), ("key", "u"), ("key", "u")]   # back past the right edge
    script += [("click", 1500)]                            # re-place it
    script += STRAIGHT
    script += [("click", x) for x in (300, 500, 700, 900, 1100, 1300)]
    result = run(script)
    check("boundary undo did not skip", result != "SKIP", True)
    if result != "SKIP":
        check_px("right edge replaced", result[1], 3000.0)


def test_tilt_is_measured_and_projected() -> None:
    """A plate photographed at an angle.

    The tilt clicks run 100px right over 800px down, so tracks lean. Two tracks
    clicked at different heights must come back at positions that differ only
    by where the tracks are, not by where on them they were clicked.
    """
    tilted = [("click", (700, 200)), ("click", (800, 1000))]   # tilt 0.125, ref_y 600
    script = [("key", " ")]
    script += [("click", 100), ("click", 1400)]
    script += tilted
    # Same track, clicked at two different heights, would sit 50px apart raw.
    script += [("click", (500, 100)), ("click", (900, 500))]
    script += [("click", x) for x in (1000, 1100, 1200, 1300)]
    result = run(script)
    check("tilted run did not skip", result != "SKIP", True)
    if result == "SKIP":
        return
    _, _, tracks, tilt = result
    check_deg("tilt recorded", tilt, 7.125)
    # 500 + (600-100)*0.125 = 562.5 in display space, doubled to full res.
    check_px("first track projected up the tilt", tracks[0], 1125.0)
    # 900 + (600-500)*0.125 = 912.5
    check_px("second track projected down the tilt", tracks[1], 1825.0)


def test_straight_plate_has_zero_tilt() -> None:
    script = [("key", " ")]
    script += [("click", 100), ("click", 1400)]
    script += STRAIGHT
    script += [("click", x) for x in (300, 500, 700, 900, 1100, 1300)]
    result = run(script)
    if result != "SKIP":
        check_deg("straight plate reads 0 degrees", result[3], 0.0)


def test_escape_skips() -> None:
    script = [("key", " "), ("click", 100), ("key", "escape")]
    check("escape skips", run(script), "SKIP")


def test_closing_the_window_skips() -> None:
    # The old ginput version blocked forever here and hung the terminal.
    script = [("key", " "), ("click", 100), ("close", None)]
    check("closing the window skips", run(script), "SKIP")


def main() -> int:
    test_stray_click_before_space_is_ignored()
    test_undo()
    test_undo_across_the_edge_boundary()
    test_tilt_is_measured_and_projected()
    test_straight_plate_has_zero_tilt()
    test_escape_skips()
    test_closing_the_window_skips()

    if failures:
        print(f"FAILED ({len(failures)})")
        for f in failures:
            print(f"  {f}")
        return 1
    print("PASSED: focus-click guard, undo across stages, tilt measurement")
    print("        and projection, escape, and closing the window.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
