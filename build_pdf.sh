#!/bin/bash
# Turn a doc in docs/ into a PDF.
#
#   ./build_pdf.sh how-it-works           one continuous page, no breaks
#   ./build_pdf.sh how-it-works --paged   normal letter pages
#
# Goes markdown -> HTML (pandoc) -> PDF (headless Chrome), because Chrome
# renders the CSS in docs/pdf.css and gives a web-article look. Going straight
# through LaTeX would come out looking like a journal paper.
#
# WHY CONTINUOUS IS THE DEFAULT
#
# This document is seven figures at roughly half a page each, and a figure
# cannot be split across a page break. On letter pages that leaves gaps and
# pushes figures away from the text that introduces them. Measured over the
# whole document: 309mm of wasted space as-is, 1168mm if every section starts
# on a fresh page. One tall page has no breaks, so it has no gaps.
#
# The page height is measured from the rendered content rather than guessed,
# otherwise the tail end of the PDF is blank.
#
# Nothing here needs installing: pandoc and Chrome are already on the machine.

set -euo pipefail

NAME="${1:-how-it-works}"
MODE="${2:-}"
DOCS="$(cd "$(dirname "$0")" && pwd)/docs"
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

[ -f "$DOCS/$NAME.md" ] || { echo "no such doc: docs/$NAME.md"; exit 1; }
cd "$DOCS"

render() {   # $1 = css file, $2 = output html
  pandoc "$NAME.md" \
    --standalone \
    --from=markdown-implicit_figures \
    --to=html5 \
    --css="$1" \
    --mathml \
    --metadata title="" \
    --output="$2"
}

if [ "$MODE" = "--paged" ]; then
  render pdf.css "_$NAME.html"
else
  # Pass one: render at the width the PDF will use and ask the page how tall
  # it came out. 216mm wide minus 18mm margins each side leaves 180mm, which
  # is 680 CSS pixels at 96 per inch.
  sed 's/^  size: letter;/  size: 216mm 9999mm;/; s/^  margin: .*/  margin: 18mm;/' pdf.css > _measure.css
  render _measure.css "_measure.html"
  cat >> _measure.html <<'EOF'
<script>
window.addEventListener('load',()=>{
  const mm = document.body.scrollHeight * 25.4/96;
  // 36 for the top and bottom margins, plus 64 of slack. Chrome's print
  // renderer comes out taller than its screen renderer, and being short by
  // even a millimetre spills a sliver onto a second page. Measured on this
  // document: +51 still gave two pages, +100 gave one, so the real gap is
  // somewhere between. The cost of overshooting is a little blank at the
  // bottom, under 2% of a page this tall, which is cheaper than the check
  // below failing.
  document.body.innerHTML='<pre>HEIGHT'+Math.ceil(mm+100)+'</pre>';
});
</script>
EOF
  HEIGHT=$("$CHROME" --headless --disable-gpu --virtual-time-budget=8000 \
    --window-size=680,20000 --dump-dom "file://$DOCS/_measure.html" 2>/dev/null \
    | grep -o 'HEIGHT[0-9]*' | sed 's/HEIGHT//')
  [ -n "$HEIGHT" ] || { echo "could not measure the page height"; exit 1; }
  echo "content measures ${HEIGHT}mm tall"

  sed "s/^  size: letter;/  size: 216mm ${HEIGHT}mm;/; s/^  margin: .*/  margin: 18mm;/" pdf.css > _tall.css
  render _tall.css "_$NAME.html"
  rm -f _measure.css _measure.html
fi

"$CHROME" \
  --headless \
  --disable-gpu \
  --no-pdf-header-footer \
  --print-to-pdf="$DOCS/$NAME.pdf" \
  "file://$DOCS/_$NAME.html" 2>/dev/null

rm -f "_$NAME.html" _tall.css

# Check it actually came out as one page. Being short spills a sliver onto a
# second one, which is worse than a bit of blank at the bottom.
if [ "$MODE" != "--paged" ]; then
  PAGES=$(python3 -c "
import re,sys
d=open('$DOCS/$NAME.pdf','rb').read()
print(len(re.findall(rb'/Type\s*/Page[^s]', d)))")
  if [ "$PAGES" != "1" ]; then
    echo "WARNING: came out as $PAGES pages, not 1. Raise the slack in the measure step."
  fi
fi
echo "docs/$NAME.pdf"
