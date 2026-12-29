"""Makes signs.html out of the drawings in cards.py: the traffic signs on a phone. One file, no internet, nothing to install. And signs.png, all of them in one picture for the README.

    python page.py            writes both beside this file

On the phone every sign fills the screen, a tap (or a swipe) shows the next one. The last page is a traffic light that changes by itself.
Printed from a computer the same file gives cards to cut out, 6 cm wide. Tap and wake lock need a script, all the rest works without one (some phones only show a preview of the file)."""
from pathlib import Path

import cv2
import numpy as np

import cards

RED_S, GREEN_S, YELLOW_S = 8, 10, 2                    # so long the lamps of the light that changes by itself shine
WIDE, HIGH, BIG, ACROSS = 210, 215, 160, 6             # the picture for the README: one field with its sign and its name (pixels), so many fields in a row

STYLE = """
* { margin: 0; box-sizing: border-box; -webkit-user-select: none; user-select: none; -webkit-tap-highlight-color: transparent }
html { scroll-snap-type: y mandatory; background: BACK; color: #e8ecf2; font: 600 5vmin/1.25 system-ui, sans-serif }
section { height: 100vh; height: 100dvh; scroll-snap-align: start; scroll-snap-stop: always; display: flex; flex-direction: column; justify-content: flex-end; align-items: center; padding: 3vmin 0; text-align: center; overflow: hidden }
section p { margin: 0 4vmin auto }
section b { display: block; font-size: 8vmin }
section small { font-size: 3.4vmin; font-weight: 400; color: #a9b4c4 }
svg { width: 92vmin; height: 92vmin; flex: none; display: block }
@media (orientation: landscape) {
  section { flex-direction: row; justify-content: center; padding: 0 }
  section p { position: absolute; left: 3vmin; width: calc(50vw - 52vmin); margin: 0; align-self: center }
  section { position: relative }
  svg { width: 94vmin; height: 94vmin }
}
@media print {
  @page { size: A4; margin: 8mm }
  html { background: #fff; color: #000; font: 9pt/1.3 sans-serif }
  body { display: flex; flex-wrap: wrap; gap: 4mm }
  section { height: auto; width: 62mm; display: block; padding: 2mm 1mm; border: 0.2mm solid #999; break-inside: avoid }
  section p, section b, section small { position: static; width: auto; margin: 0; font-size: 8pt; color: #555 }
  section p { padding-top: 8mm; margin-top: 2mm; border-top: 0.2mm dashed #999 }
  section { display: flex; flex-direction: column-reverse }
  svg { width: 60mm; height: 60mm }
  * { -webkit-print-color-adjust: exact; print-color-adjust: exact }
  .phone { display: none }
}
.top, .middle, .low { animation: ALLs infinite step-end }
.top { animation-name: top } .middle { animation-name: middle } .low { animation-name: low }
@keyframes top { 0% { fill: TOP } A% { fill: OFF } }
@keyframes low { 0% { fill: OFF } A% { fill: LOW } B% { fill: OFF } }
@keyframes middle { 0% { fill: OFF } B% { fill: MIDDLE } }
"""
SCRIPT = """
addEventListener("click", () => {
  const all = [...document.querySelectorAll("section")], at = Math.round(scrollY / innerHeight);
  all[(at + 1) % all.length].scrollIntoView();
  if (document.documentElement.requestFullscreen) document.documentElement.requestFullscreen().catch(() => {});
  if (navigator.wakeLock) navigator.wakeLock.request("screen").catch(() => {});
});
"""


def light():
    """The traffic light that changes by itself: red, green, yellow, red"""
    out = cards.svg("light_red").replace('fill="%s"' % cards.LAMPS["light_red"], 'fill="%s"' % cards.DARK)
    for name in ("top", "middle", "low"):                                  # its three lamps, from the top to the bottom
        out = out.replace('fill="%s"' % cards.DARK, 'class="%s"' % name, 1)
    return out


def page():
    """The whole file as text"""
    everything = RED_S + GREEN_S + YELLOW_S
    style = STYLE.replace("ALL", str(everything)).replace("BACK", cards.BACK["phone"]).replace("A%", "%.1f%%" % (100 * RED_S / everything)).replace("B%", "%.1f%%" % (100 * (RED_S + GREEN_S) / everything))
    for word, color in (("OFF", cards.DARK), ("TOP", cards.LAMPS["light_red"]), ("MIDDLE", cards.LAMPS["light_yellow"]), ("LOW", cards.LAMPS["light_green"])):
        style = style.replace(word, color)
    parts = ['<section class="%s"><p><b>%s</b>%s</p>%s</section>' % (name, cards.WORDS[name], cards.MEANS[name], cards.svg(name)) for name in cards.NAMES]
    parts.append('<section class="phone"><p><b>TRAFFIC LIGHT</b>changes by itself</p>%s</section>' % light())
    parts[0] = parts[0].replace("</p>", '<br><small class="phone">Tap: next sign. Put the phone upright on the floor beside the road, the screen to the car.</small></p>')
    return '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n<title>Signs for the car</title>\n<style>%s</style></head>\n<body>\n%s\n<script>%s</script>\n</body></html>\n' % (style, "\n".join(parts), SCRIPT)


def picture():
    """All the signs with their names in one picture"""
    rows = -(-len(cards.NAMES) // ACROSS)
    img = np.full((rows * HIGH, ACROSS * WIDE, 3), cards.bgr(cards.BACK["phone"]), np.uint8)
    for i, name in enumerate(cards.NAMES):
        y, x = i // ACROSS * HIGH, i % ACROSS * WIDE
        a, b = y + 15, x + (WIDE - BIG) // 2
        face, there = (cv2.resize(q, (BIG, BIG), interpolation=cv2.INTER_AREA) for q in cards.face(name))
        m = there[..., None] / 255.0
        img[a:a + BIG, b:b + BIG] = face * m + img[a:a + BIG, b:b + BIG] * (1 - m)
        how = cv2.FONT_HERSHEY_DUPLEX, 0.55, 1
        wide = cv2.getTextSize(cards.WORDS[name], *how)[0][0]
        cv2.putText(img, cards.WORDS[name], (x + (WIDE - wide) // 2, y + HIGH - 15), how[0], how[1], (242, 236, 232), how[2], cv2.LINE_AA)
    return img


if __name__ == "__main__":
    file = Path(__file__).resolve().parent / "signs.html"
    file.write_text(page(), encoding="utf-8", newline="\n")
    print("written:", file.name, file.stat().st_size // 1024, "KB")
    file = file.with_suffix(".png")
    file.write_bytes(cv2.imencode(".png", picture(), [cv2.IMWRITE_PNG_COMPRESSION, 9])[1].tobytes())       # cv2.imwrite cannot write into every folder
    print("written:", file.name, file.stat().st_size // 1024, "KB")
