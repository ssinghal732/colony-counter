# Colony Counter

Biologists estimate how many live bacteria are in a sample by growing them on agar plates and counting the spots, called colonies. In the Gilbert Lab at UC San Diego, where I work, one growth experiment produces 288 plates with six streaks on each. Counting them by hand takes hours. Common counting tools are built for whole plates, so a person still has to mark and name each streak.

Colony Counter is meant to do the whole job from phone photos. It's a side project I started on my own, not assigned lab work.

**Status, December 2026:** It doesn't count colonies yet. It can find the plate in a photo, guess which end holds the densest streak, and name each streak's dilution once a person has clicked where the streaks are. Finding the streaks on its own comes next.

Built by [Shivam Singhal](https://www.linkedin.com/in/singhal-shivam). Written in Python with NumPy, SciPy, Pillow, and Matplotlib.

<img src="docs/images/10-demo.png" width="620" alt="A plate with six streaks of bacteria. A red circle marks the edge of the dish, an arrow marks the dense end on the right, and each streak is named from ten to the minus six on the left to ten to the minus one on the right.">

*What the built steps work out on one plate: the edge of the dish, the dense end, and each streak's dilution. I clicked the streak positions by hand.*

Short on time? Read [What the tests missed](#what-the-tests-missed), about a step that was right 96% of the time and still had a mistake in it.

## The problem

Every streak on a plate comes from the same sample, and each one is diluted 10 times more than the one beside it. The dense streaks merge into solid bands. So a person counts the sparse ones and multiplies back up, which only works if each count goes with the right dilution.

<img src="docs/images/09-problem.png" width="620" alt="The same plate up close, with the real dilution under each streak. A second row shows what the tool says if it misses the third streak: the two streaks to its left both get the wrong dilution.">

*The bottom row is what the tool's naming rule gives when one streak is taken out.*

The second streak here has 12 colonies, at the 10⁻⁵ dilution. If the tool misses the third streak, it calls that one 10⁻⁴ instead. The count is still 12, but the estimate comes out 10 times too low, and nothing about the output looks wrong.

Counting is the easier half. Here is one experiment:

| Result for each streak | Share |
|---|---|
| Too dense to count | 42.5% |
| No colonies | 22.0% |
| Counted | 35.5% |

When there were colonies to count, the median was 6 and the most was 92. Sparse streaks are the easy case for image processing, so most of the work so far has gone into telling the streaks apart.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/workflow-dark.svg">
  <img src="docs/images/workflow-light.svg" alt="A photo goes through six steps. Load, find the plate, guess the dense end, and name each dilution are built. Find the streaks is not built, and count colonies is not started. A person confirms the dense end, clicks the streaks for now, and types what the dish label says.">
</picture>

1. **Load the photo.** Phones often save photos sideways. This step turns every photo the same way.
2. **Find the plate.** It measures how yellow each pixel is and keeps the biggest yellow region.
3. **Guess the dense end.** It marks dark specks, adds them up down each column of the photo, and picks the side with the tallest column. It can't tell when this guess is wrong, so the design has a person confirm every plate with one arrow key. That screen is written, but nothing calls it yet.
4. **Find the streaks.** Not built. I've sketched three approaches and have two left to compare.
5. **Name each dilution.** It counts inward from the dense end, using the number of streaks and the first dilution written on the dish. If it's given more streaks than were plated, it stops.
6. **Count colonies.** Not started.

### How it finds the plate by color

The agar is cream, and the bench is gray. A gray pixel has about the same amount of red, green, and blue. A cream pixel has less blue. So the tool gives each pixel one number: the average of its red and green, minus its blue.

| Pixel from one photo | Red | Green | Blue | Yellowness | Above the cutoff of 16? |
|---|---|---|---|---|---|
| Bench | 156 | 164 | 166 | −6 | No |
| Agar | 137 | 139 | 116 | 22 | Yes |

The cutoff is chosen for each photo with Otsu's method, which tries every cutoff and keeps the one that splits the pixels into the two most separate groups. My first version used one cutoff for every photo. It missed 8 of the 56 plates I checked it on, because the lighting changes between sessions.

The tool then fills any gaps, keeps the biggest region, and fits a circle to it. The center is the average position of the region's pixels, and the radius comes from its area.

![The region left after the cutoff, and the circle it gives, drawn back onto the photo](docs/images/06-circle.png)

*Left: the region that's left. Right: its center and radius, drawn back onto the photo.*

[The walkthrough](docs/how-it-works.md) explains this step for someone who has never done image processing, including three approaches that didn't work.

## Results

I labeled 56 plates by hand, with 326 streaks, to check the tool against.

| Step | Checked against | Result |
|---|---|---|
| Load the photo | A second version of the rotation, pixel by pixel | 435 of 435 photos match |
| Find the plate | The left and right edges I clicked | 56 of 56 plates within 5% on width and left-to-right position, worst 3.4% |
| Guess the dense end | The side I marked | 56 of 56 plates |
| Name each dilution | The dilutions written on the dishes | 326 of 326 streaks, using positions I clicked |

- **Most of this isn't a test on new photos.** I built the tool with the same 56 plates. The dense-end setting was tuned on them, so 56 of 56 is a ceiling.
- **The naming rule did see new plates.** I finished it when I had labeled 42, and it hasn't changed. It got all 85 streaks right on the 14 plates I labeled afterward.
- **I tried not to pick clean plates.** I chose 29 of the 56 by date and phone orientation, without opening the photos. The rest are mostly in file order.

**What it doesn't do yet:** find the streaks, count colonies, or go from photo to answer without a person. The hardest streaks to find will be nearly empty ones in the middle of a plate. Eight of the 56 plates have one with three colonies or fewer, so the streak finder gets tested on those first.

## Try it

You need Python 3.12 or newer. These commands are for Mac and Linux.

```
git clone https://github.com/ssinghal732/colony-counter
cd colony-counter
python3 -m venv venv
./venv/bin/python -m pip install -r requirements.txt
./venv/bin/python demo.py
```

The demo runs the built steps on one real plate photo and saves the picture at the top of this page.

### What it prints

**A run that finishes:**

```text
[load]   examples/plate.jpg, 1512 by 2016 pixels
[plate]  center (694, 1114), radius 509 pixels
[dense]  the dense end looks like the right side (a person should confirm)
[find]   not built yet, using 6 positions
[label]  left to right: 10^-6, 10^-5, 10^-4, 10^-3, 10^-2, 10^-1
[count]  not started
[saved]  checks/demo.png
```

**A run that stops.** `./venv/bin/python demo.py --smudge` adds a seventh position, as if a smudge had been mistaken for a streak. The code calls streaks "tracks."

```text
...
[find]   not built yet, using 7 positions
[label]  STOP  found 7 tracks but 6 were plated
```

It stops because dropping the wrong one would shift the names of the others.

### Your own photo, and the tests

To try plate detection on your own plate, put a JPG straight from your phone in `data/raw_images/` and use its name without the extension. The picture goes in `checks/`.

```
./venv/bin/python -m src.show --steps IMG_0001
```

It expects cream-colored agar on a plain background, photographed from the bottom of the dish.

To run the six test files:

```
for t in src/test_*.py; do ./venv/bin/python -m src.$(basename $t .py); done
```

Three of them skip their check on the 56 plates, because the lab data isn't here.

## What each file does

| File | Job |
|---|---|
| `demo.py` | Runs the built steps on the example photo. |
| `src/loader.py` | Loads a photo and turns it the right way up. |
| `src/plate.py` | Finds the dish by color. |
| `src/dense_end.py` | Guesses the dense end, and has the screen for confirming it. |
| `src/assign_labels.py` | Names each streak's dilution. |
| `src/label.py` | The labeling tool I used on the 56 plates. |
| `src/labelstore.py`, `src/labelparse.py` | Save the labels, and fill in fields from what's written on the dish. |
| `src/show.py` | Draws what the tool found on top of a photo. |
| `src/figures.py` | Makes the photo figures from the real code. |
| `src/verify_loader.py` | Checks the loader on every photo. |
| `src/test_*.py` | Six test files. |
| [`docs/how-it-works.md`](docs/how-it-works.md) | The walkthrough of finding the plate. `build_pdf.sh` turns it into a PDF. |

## How it was built

I started in summer 2026, after hours of counting plates by hand. I made the design decisions and labeled the plates. I built this with an AI coding assistant, Claude Code.

The work happened in a separate repo with about 30 commits. It's private because it holds lab data and my notes. This is a clean copy, so its history starts with one commit.

### What the tests missed

The first version of the dense-end step was right on 54 of the 56 plates (96%), and every test passed. But the assistant had written those tests and scored them itself. So I had it build `src/show.py`, which draws what the tool found, and I asked to see each step.

![One plate, what the first version marked as bacteria, and what it marks after the fix](docs/images/08-rim.png)

*Middle: what the first version marked as bacteria. Right: what it marks now.*

It had marked a thin ring at the edge of the dish, parts of the handwriting, and only a sliver of the six streaks. A step that evens out the lighting was throwing away anything wide, and a dense streak is wide. The tests only checked the final answer, so none of them could have shown this.

On the median plate, 41% of the marks were in the outer quarter of the dish, where the rim is. Looking at the inner 83.5% of the dish instead of the inner 90% cut that to 13%, and the score went from 54 to 56.

A later check measured how much the rim had mattered. With the outer marks removed, the first version gets 55 of 56. With only those marks, it gets 37. So the streaks were carrying most of the score, and the rim was noise that no test was looking for.

## Data

Except for the photo in `examples/`, the plate photos, counts, and labels are lab data and aren't in this repo.
