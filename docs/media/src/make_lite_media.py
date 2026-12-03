"""(Dancer girl by vaess, CC BY 4.0; Mixamo dance played on the Lite weights.)
SkinReady Lite covers + demo GIF from the genuine frames of render_lite_media.py (Mendbox style: navy gradient,
big name, big orange benefit line, one result image, 8 % margins; GIF text only in the top band, never over footage).
  python3 docs/media/src/make_lite_media.py <frames dir>  -> docs/media/skinready-lite-*.png / .gif / .mp4"""
import glob
import os
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
FR = sys.argv[1]
FONT = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
WHITE, ORANGE, DIM, GREEN = (232, 240, 250), (255, 138, 31), (140, 165, 195), (120, 220, 140)
TOP, BOT = (20, 58, 92), (5, 13, 22)
CREDIT = "Model: Dancer girl by vaess, CC BY 4.0"


def f(px):
    return ImageFont.truetype(FONT, int(px))


def background(W, H):
    bg = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(bg)
    for y in range(H):
        u = y / (H - 1)
        d.line([(0, y), (W, y)], fill=tuple(int(a + (b - a) * u) for a, b in zip(TOP, BOT)))
    return bg


def crop_alpha(im, pad=0.03):
    x0, y0, x1, y1 = im.split()[3].point(lambda v: 255 if v > 20 else 0).getbbox()
    p = int(pad * (y1 - y0))
    return im.crop((max(0, x0 - p), max(0, y0 - p), min(im.width, x1 + p), min(im.height, y1 + p)))


def name(d, x, y, px, anchor="la"):
    w = f(px).getlength("SkinReady Lite")
    if anchor == "mm":
        x -= w / 2
        anchor = "lm"
    d.text((x, y), "Skin", font=f(px), fill=WHITE, anchor=anchor)
    x2 = x + f(px).getlength("Skin")
    d.text((x2, y), "Ready", font=f(px), fill=ORANGE, anchor=anchor)
    d.text((x2 + f(px).getlength("Ready "), y), "Lite", font=f(px), fill=WHITE, anchor=anchor)


def hero():
    return crop_alpha(Image.open(os.path.join(FR, "hero_106.png")).convert("RGBA"))


def wide(W, H, fn):
    bg = background(W, H)
    h = hero()
    ih = int(H * 0.86)
    img = h.resize((round(h.width * ih / h.height), ih), Image.LANCZOS)
    bg.paste(img, (int(W * (0.77 if W / H >= 1.9 else 0.82) - img.width / 2), int(H * 0.07)), img)
    d = ImageDraw.Draw(bg)
    s = H / 1080
    x = W * 0.08 if W / H < 1.9 else H * 0.16
    name(d, x, H * 0.08, 150 * s)
    d.text((x + 4 * s, H * 0.30), "FREE", font=f(96 * s), fill=GREEN)
    y = H * 0.45
    for line in ("Auto skinning", "for Blender"):
        d.text((x + 4 * s, y), line, font=f(92 * s), fill=ORANGE)
        y += 112 * s
    d.text((x + 6 * s, H * 0.72), "Characters up to 15,000 vertices", font=f(50 * s), fill=WHITE)
    d.text((x + 6 * s, H * 0.92 - 36 * s), "Blender 4.2+  |  Mendbox Studio", font=f(36 * s), fill=DIM)
    d.text((W - x * 0.5, H - 20 * s), CREDIT, font=f(22 * s), fill=DIM, anchor="rd")
    bg.save(os.path.join(OUT, fn))


def square(W, fn):
    H = W
    bg = background(W, H)
    h = hero()
    ih = int(H * 0.56)
    img = h.resize((round(h.width * ih / h.height), ih), Image.LANCZOS)
    bg.paste(img, ((W - img.width) // 2, int(H * 0.03)), img)
    d = ImageDraw.Draw(bg)
    s = W / 1000
    name(d, W / 2, H * 0.65, 118 * s, anchor="mm")
    d.text((W / 2, H * 0.77), "FREE auto skinning", font=f(76 * s), fill=ORANGE, anchor="mm")
    d.text((W / 2, H * 0.86), "Up to 15,000 vertices", font=f(54 * s), fill=WHITE, anchor="mm")
    d.text((W / 2, H * 0.96), CREDIT, font=f(20 * s), fill=DIM, anchor="mm")
    bg.save(os.path.join(OUT, fn))


def gif():
    W, H, BAND = 480, 660, 92
    base = background(W, H)
    frames, durs = [], []

    DANCE = [os.path.join(FR, "d_%03d.png" % n) for n in range(72, 169, 2)]
    paths = [os.path.join(FR, "w_00.png")] + DANCE
    box = None
    for p in paths:                                  # one crop for every frame: the union of the character
        b = Image.open(p).split()[3].point(lambda v: 255 if v > 20 else 0).getbbox()
        box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3]))
    pad = 12
    box = (box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad)
    k = min((W - 20) / (box[2] - box[0]), (H - BAND - 20) / (box[3] - box[1]))

    def frame(path, title, sub):
        im = Image.open(path).convert("RGBA").crop(box)
        im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
        fr = base.copy()
        fr.paste(im, ((W - im.width) // 2, BAND + (H - BAND - im.height) // 2), im)
        d = ImageDraw.Draw(fr)
        d.rectangle((0, 0, W, BAND), fill=(8, 22, 36))
        d.text((W / 2, 32), title, font=f(30), fill=ORANGE, anchor="mm")
        d.text((W / 2, 68), sub, font=f(20), fill=WHITE, anchor="mm")
        return fr.convert("P", palette=Image.ADAPTIVE, colors=255, dither=Image.Dither.NONE)

    frames.append(frame(os.path.join(FR, "w_00.png"), "Auto Skin weights", "SkinReady Lite weights, 9,509 vertices"))
    durs.append(1800)
    for p in DANCE:
        frames.append(frame(p, "Ready to animate", "Free for characters up to 15,000 vertices"))
        durs.append(100)
    durs[-1] = 900
    path = os.path.join(OUT, "skinready-lite-demo.gif")
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durs, loop=0, optimize=True)
    print("gif", os.path.getsize(path))


def mp4():
    """The dance frames over the navy gradient, no text, 1080x1350 at 20 fps."""
    W, H = 1080, 1350
    base = background(W, H)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H),
                            "-r", "20", "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", os.path.join(OUT, "skinready-lite-dance.mp4")], stdin=subprocess.PIPE)
    for n in range(72, 169):
        im = Image.open(os.path.join(FR, "d_%03d.png" % n)).convert("RGBA").resize((W, H), Image.LANCZOS)
        fr = base.copy()
        fr.paste(im, (0, 0), im)
        enc.stdin.write(fr.tobytes())
    enc.stdin.close()
    assert enc.wait() == 0


wide(2400, 1200, "skinready-lite-cover.png")
wide(1280, 720, "skinready-lite-cover-1280x720.png")
square(1000, "skinready-lite-cover-square.png")
gif()
mp4()
