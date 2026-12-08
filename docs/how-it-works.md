# Finding the plate

*Colony Counter, part one. How the tool works out which part of a photo is the dish.*

Every photo I take has a plate somewhere in it, sitting on a bench, sometimes with a ruler in frame or a shadow along one edge. I can look at any one of them and tell you instantly where the dish stops and the bench starts, but the computer has no idea what a plate even is. All it gets is a few million numbers with no sense of which ones belong together. So the first thing the tool has to figure out is which part of the photo is the dish, and everything else depends on getting that right.

## What a photo actually is

There's no picture inside the computer, just a table of numbers and a screen that turns those numbers into light. Each of my photos is 3024 numbers across and 4032 down, and every position in that grid holds three numbers instead of one: how much red, how much green, and how much blue, each on a scale from 0 to 255. Mix those three and you get any color a screen can display, which adds up to a little over 36 million numbers for a single photo. So when I say the tool "looks at" a photo, what it's really doing is math on that pile of numbers.

![One plate photo, and 36 of its pixels as numbers](images/01-pixels.png)

*One photo, and thirty-six of its pixels with their actual red, green, and blue values. The red square on the left marks where the patch came from.*

Look at the numbers in that patch and you can already see the thing the whole method depends on. The gray columns on the left, which are bench, have all three values sitting within about ten of each other. The columns on the right, which are agar, have blue running roughly twenty lower than red and green.

## Turning color into one number

The agar is cream and the bench is gray, which is obvious to me and completely invisible to the computer, so I had to turn that difference into something it could calculate. Cream and yellow surfaces reflect a lot of red and green while absorbing most of the blue, and gray and white surfaces reflect all three about equally, which is exactly what makes them look colorless. That means I can average the red and green together, subtract the blue, and get a single number per pixel that says how yellow it is:

$$\text{yellowness} = \frac{\text{red} + \text{green}}{2} - \text{blue}$$

Run that on the two kinds of pixel in the patch above and the gap is obvious. A bench pixel reading 156, 164, 166 gives you $(156 + 164)/2 - 166$, which is about $-6$. An agar pixel reading 137, 139, 116 gives you $(137 + 139)/2 - 116$, which is about $+22$. One measurement, and the two materials land on opposite sides of zero.

This is a homemade version of a real measurement called the [b\* channel in CIELAB](https://www.hunterlab.com/blog/what-is-cielab-color-space/), which is the standard way of describing how far a color sits toward yellow or blue. The proper version models human vision much more carefully and costs more to compute, but mine is three operations per pixel and it separates these plates cleanly, so that's what the tool ends up using.

![The plate photo beside its yellowness map](images/02-yellowness.png)

*The photo, and the same photo turned into a map of yellowness. Bright means yellow, dark means gray.*

## Picking the cutoff

Now every pixel has one number attached to it and I need a yes or a no out of that, which means picking a cutoff. Anything above it counts as dish, anything below counts as background, and choosing where that line goes turned out to be most of the work.

If you count how many pixels landed at each yellowness value you get a shape with two lumps in it. There's a tall narrow one near zero, which is the bench taking up most of the frame, and a shorter, wider one further along, which is the dish. The valley between those two lumps is where the cutoff belongs.

![Histogram of yellowness values with the cutoff marked](images/03-histogram.png)

*How many pixels landed at each yellowness value. The vertical scale is squashed so the smaller bumps stay visible, otherwise the bench lump would flatten everything else.*

My first attempt was to eyeball six photos, find roughly where that valley sat, and hardcode the number. It worked on those six and then broke on eight of my fifty-six, because photos taken under different lighting sit on completely different scales. On one of them the cutoff I'd picked cut straight through the middle of the dish, so half the plate came out as background and the mask ended up shaped like a crescent.

The fix is a method [Nobuyuki Otsu published in 1979](https://en.wikipedia.org/wiki/Otsu%27s_method), which tries every possible cutoff and keeps whichever one leaves the two groups most tightly bunched together. A dim photo gets a low cutoff, a bright one gets a high cutoff, and I never have to touch it. [This walkthrough](https://www.baeldung.com/cs/otsu-segmentation) goes through the math if you want it.

Trying every possible cutoff sounds expensive, and done the obvious way it is. The trick is to count the pixels once into that histogram and then never look at the pixels again, since everything the method needs can be read off the counts. Testing a cutoff becomes a couple of lookups instead of another pass over millions of numbers.

## Making the mask

Applying that cutoff turns every pixel into a yes or a no, which gives me a black and white picture where white means dish and black means everything else. A grid of yes/no values like that is called a mask, since you use it to mask off part of the image and work with only what's left.

![The yellowness map beside the mask](images/04-mask.png)

*The yellowness map on the left and the mask on the right. Everything above the cutoff turns white and everything below it turns black.*

## Cleaning it up

The mask that comes out is rarely a clean disc, and there are two separate things wrong with it.

The first problem is holes, and I have to switch plates to show you properly. The one I've been following all the way through has so few gaps in its mask that you can barely make them out, roughly six hundred pixels of handwriting and nothing else. So the pictures below come from a different plate where the same thing happens about ten times over and you can actually see it.

On that one there's a dark crescent along the bottom rim where the wall of the dish shadows the agar, plus a patch near the top where I wrote the label in marker. Neither of those is agar, so both fall below the cutoff and get counted as background even though they're clearly inside the dish, and if I measured the mask right then the plate would come out smaller than it really is. So there's a step that finds any gap completely surrounded by white and fills it in. The way it decides is pretty simple: for each black pixel it asks whether you could walk from there to the edge of the picture without ever crossing white, and if you can't, then you're trapped inside the disc and you get filled.

![A plate, its mask with gaps, and the gaps on their own](images/05-holes.png)

*A different plate from the rest of the walkthrough, picked because the gaps are visible on it. Left to right: the plate, the mask with gaps in it, and the gaps on their own. Those gaps are the handwriting and the shadow along the rim, not colonies.*

The second problem is that the mask sometimes picks up things that aren't the dish at all, like a warm-colored smudge on the bench or a reflection off something nearby. To handle that, the code groups touching white pixels into separate clumps, keeps whichever one is biggest, and throws the rest away. The dish is by far the largest cream-colored object in any of these photos, so the biggest clump is always the one I want.

## Getting a circle out of a blob

What's left is one solid blob, and I need two numbers out of it: where the center is and how big it is.

The center is just the average position of every pixel in the blob, so you add up all the horizontal positions and divide by how many there are, then do the same vertically. That average point is called the centroid, and on something disc-shaped it lands right in the middle.

The radius comes from the area. The blob covers some number of pixels and that count is its area, and since the area of a circle is $\pi$ times the radius squared, I can rearrange it:

$$\text{area} = \pi r^2 \qquad \text{so} \qquad r = \sqrt{\frac{\text{area}}{\pi}}$$

Working from area instead of measuring across the widest point makes the whole thing much steadier. A single stray pixel out on the rim would throw off a width measurement pretty badly, but changing an area of fifty thousand pixels by one pixel barely moves the radius at all.

![The cleaned-up mask, and the fitted circle drawn on the photo](images/06-circle.png)

*The blob that survives the clean-up, and the center and radius it produces drawn back onto the original photo.*

## Does it actually work

None of this means anything unless it gets checked against something outside the code, which is what the 56 labeled plates are for. When I went through and labeled them I clicked the left and right edge of every dish by hand, and those clicks are what the tool's circle gets compared against.

On all 56, the width of the tool's circle and its left-to-right position land within 5% of mine. The worst plate in the set is off by 3.4%.

![Twelve plates with the fitted circle drawn on each](images/07-contact.png)

*Twelve of the 56, in the order I labeled them: the first four, four starting at the 21st, and four starting at the 41st. They weren't picked for how they look.*

There is one pattern in it though. The tool's circle comes out slightly smaller than mine on 55 of the 56 plates, and that consistency tells me it isn't random error. My best guess is that I was clicking the visible dark rim line while the color actually changes a fraction inside it. I left it alone, since everything further down the line measures positions as a fraction of the dish width, so a steady small shrink cancels itself out.

## Three things that didn't work

The failures are probably more useful than the approach that survived, so here they are.

### Hough circles

This was the original plan, and it's the textbook answer for finding circles in an image. It works by picking out edges and seeing which of them fall on a common circle. The problem is that my photos contain two circles, the outer plastic rim and the inner edge where the agar stops, and there's no way to tell Hough which of the two I meant. Going by color skips the problem entirely, since only one of those circles is cream-colored.

### A hardcoded cutoff

Described above. It survived six photos and died on the full set of fifty-six.

### Detecting the white bench instead of the cream dish

This was the idea I liked most and it failed the hardest. The usual way to measure how white something is uses saturation, which describes how colorful a pixel is relative to how bright it is, and that calculation involves a division. Dividing by a number close to zero gives you an enormous result, so on a nearly black pixel a couple units of ordinary camera noise reads as intensely colorful. One of my photos has a black strip along the bottom where the bench ends, and the tool locked onto that strip and ignored the dish completely. Yellowness avoids all of this because it subtracts instead of dividing, so black and white both land near zero and only real color scores high.

---

The code for all of this is in `src/plate.py`. The figures come from `src/figures.py`, which calls that same code rather than reimplementing it, so what's shown here is what actually runs.
