"""Step 5: make a video with the tab scrolling next to the player."""
import argparse
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from predict import frames_to_notes, load_models, transcribe

W, H = 1280, 720
BACK, PANEL, LINE, TEXT, DIM = "#101418", "#1a2027", "#4a5663", "#f2f4f5", "#93a0ad"
ACTIVE, IDLE = "#ffb347", "#3f6b8f"
SPEED = 190                        # pixels per second
FRETS = 15

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("file")
parser.add_argument("--model", required=True, nargs="+")
parser.add_argument("--capo", type=int, default=0)
parser.add_argument("--title", default="")
parser.add_argument("--out", default="demo.mp4")
args = parser.parse_args()

notes = frames_to_notes(transcribe(args.file, load_models(args.model), args.capo))
font = {size: ImageFont.load_default(size) for size in (18, 22, 24, 34)}

video = cv2.VideoCapture(args.file)
fps = video.get(cv2.CAP_PROP_FPS) or 30
vw, vh = int(video.get(3)), int(video.get(4))
scale = min(H / vh, 560 / vw)
pw, ph = int(vw * scale), int(vh * scale)
left = pw + 30                     # the panel starts here
right = W - 30
rows = [190 + 38 * i for i in range(6)]            # high e on top
playhead = left + 40 + (right - left) // 3
neck_top, neck_left, neck_gap = 490, left + 50, 28
fret_w = (right - neck_left - 20) / FRETS

writer = subprocess.Popen(
    ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
     "-r", str(fps), "-i", "-", "-i", args.file, "-map", "0:v", "-map", "1:a", "-c:v", "libx264",
     "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", "-movflags", "+faststart", args.out],
    stdin=subprocess.PIPE)

# the parts that never move are drawn once
base = Image.new("RGB", (W, H), BACK)
d = ImageDraw.Draw(base)
d.text((left, 40), args.title or "Guitar Tab Listener", fill=TEXT, font=font[34])
d.text((left, 86), "Tab written by the neural network from the sound alone"
       + (f"  |  capo {args.capo}" if args.capo else ""), fill=DIM, font=font[18])
d.rounded_rectangle((left, 160, right, 410), 12, fill=PANEL)
for i, y in enumerate(rows):
    d.line((left + 40, y, right, y), fill=LINE, width=2)
    d.text((left + 20, y), "eBGDAE"[i], fill=DIM, font=font[22], anchor="mm")
d.text((left, 440), "Where the model thinks the fingers are", fill=DIM, font=font[18])
for f in range(FRETS + 1):
    x = neck_left + f * fret_w
    d.line((x, neck_top, x, neck_top + 5 * neck_gap), fill=TEXT if f == 0 else LINE, width=5 if f == 0 else 2)
    if f:
        d.text((x - fret_w / 2, neck_top + 5 * neck_gap + 26), str(f), fill=DIM, font=font[18], anchor="mm")
for i in range(6):
    y = neck_top + i * neck_gap
    d.line((neck_left, y, right - 20, y), fill=LINE, width=2)

frame = 0
while True:
    ok, image = video.read()
    if not ok:
        break
    t = frame / fps
    page = base.copy()
    d = ImageDraw.Draw(page)
    image = cv2.cvtColor(cv2.resize(image, (pw, ph), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    page.paste(Image.fromarray(image), (0, (H - ph) // 2))
    d.line((playhead, 168, playhead, 402), fill=ACTIVE, width=2)
    for start, end, string, fret in notes:
        x, x_end = playhead + (start - t) * SPEED, playhead + (end - t) * SPEED
        if x_end < left + 58 or x > right - 18:
            continue
        now, y = start <= t < end, rows[5 - string]
        color = ACTIVE if now else IDLE
        d.line((max(x, left + 48), y, min(x_end, right - 6), y), fill=color, width=6)
        if x > left + 58:
            d.rounded_rectangle((x - 16, y - 15, x + 16, y + 15), 8, fill=color)
            d.text((x, y), str(fret), fill=BACK if now else TEXT, font=font[22], anchor="mm")
        if now and fret <= FRETS:
            ny = neck_top + (5 - string) * neck_gap
            nx = neck_left - 18 if fret == 0 else neck_left + (fret - 0.5) * fret_w
            if fret == 0:
                d.ellipse((nx - 9, ny - 9, nx + 9, ny + 9), outline=ACTIVE, width=3)
            else:
                d.ellipse((nx - 12, ny - 12, nx + 12, ny + 12), fill=ACTIVE)
    writer.stdin.write(np.asarray(page).tobytes())
    frame += 1
writer.stdin.close()
if writer.wait():
    raise SystemExit("ffmpeg could not write the video.")
print(f"Saved {args.out} ({frame} frames)")
