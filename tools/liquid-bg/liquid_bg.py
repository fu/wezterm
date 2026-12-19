#!/usr/bin/env python3
# LOCAL(wezterm-animation): renders the "liquid" animation effect as a
# looping animated image so it can be used with a *stock* wezterm build via
# `config.background` (no custom binary / plugin needed).
#
# The look mirrors the GPU shader in wezterm-gui/src/anim-frag.glsl:
# two rounds of domain-warped fractal noise, blended across three accent
# colors taken from your color scheme.  Time is embedded on a circle so
# the animation loops seamlessly.
#
# Usage:
#   python3 liquid_bg.py --preset tokyo-night --out liquid.gif
#   python3 liquid_bg.py --colors 82aaff c099ff 86e1fc --bg 1a1b26 \
#       --width 800 --frames 60 --fps 15 --out liquid.gif
#
# Then in wezterm.lua (stock wezterm):
#   config.background = {
#     {
#       source = { File = { path = "/path/to/liquid.gif", speed = 1.5 } },
#       opacity = 0.55,
#     },
#   }
#
# Output formats by extension: .gif (default, best stock-wezterm support),
# .webp and .apng (support real alpha transparency; newer wezterm builds
# animate webp/apng too).

import argparse
import math
import sys

import numpy as np
from PIL import Image

# Approximations of the bright ANSI 12/13/14 (blue/magenta/aqua) entries of
# popular color schemes; the same trio the in-binary Liquid effect uses.
PRESETS = {
    "tokyo-night":  ("82aaff", "c099ff", "86e1fc", "1a1b26"),
    "catppuccin-mocha": ("89b4fa", "f5c2e7", "94e2d5", "1e1e2e"),
    "nord":         ("81a1c1", "b48ead", "8fbcbb", "2e3440"),
    "dracula":      ("bd93f9", "ff79c6", "8be9fd", "282a36"),
    "onedark":      ("61afef", "c678dd", "56b6c2", "282c34"),
    "gruvbox-dark": ("83a598", "d3869b", "8ec07c", "282828"),
    "solarized-dark": ("268bd2", "6c71c4", "2aa198", "002b36"),
    "monokai":      ("66d9ef", "ae81ff", "a6e22e", "272822"),
}


def parse_hex(s):
    s = s.lstrip("#")
    if len(s) != 6:
        raise argparse.ArgumentTypeError(f"expected RRGGBB, got {s!r}")
    return tuple(int(s[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1.0 / 2.4) - 0.055)


def hash21(x, y):
    """Mirror of hash21 in anim-frag.glsl."""
    p3x = np.mod(x * 0.1031, 1.0, dtype=np.float32)
    p3y = np.mod(y * 0.1031, 1.0, dtype=np.float32)
    p3z = p3x
    dot = p3x * (p3y + 33.33) + p3y * (p3x + 33.33) + p3z * (p3y + 33.33)
    p3x = p3x + dot
    p3y = p3y + dot
    p3z = p3z + dot
    return np.mod((p3x + p3y) * p3z, 1.0, dtype=np.float32)


def vnoise(x, y):
    ix = np.floor(x)
    iy = np.floor(y)
    fx = (x - ix).astype(np.float32)
    fy = (y - iy).astype(np.float32)
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    a = hash21(ix, iy)
    b = hash21(ix + 1.0, iy)
    c = hash21(ix, iy + 1.0)
    d = hash21(ix + 1.0, iy + 1.0)
    return (a * (1 - ux) + b * ux) * (1 - uy) + (c * (1 - ux) + d * ux) * uy


def fbm(x, y, octaves):
    v = np.zeros_like(x, dtype=np.float32)
    a = 0.5
    for _ in range(octaves):
        v += a * vnoise(x, y)
        x = x * 2.03 + 17.3
        y = y * 2.03 + 9.1
        a *= 0.5
    return v


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def render_frame(i, n_frames, width, octaves, cols_lin, bg_lin):
    """Render one frame; returns uint8 HxWx3 RGB."""
    height = round(width * 9.0 / 16.0)
    # Pixel coords normalized by height, like uv = p / resolution.y in shader
    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float32) / height,
        np.arange(width, dtype=np.float32) / height,
        indexing="ij",
    )

    # Looping time: each temporal term moves on a circle (integer multiples
    # of the base phase keep the loop seamless).
    th = 2.0 * math.pi * i / n_frames
    R = 0.35
    o1 = (R * math.cos(th), R * math.sin(th))
    o2 = (R * math.cos(th + 2.1), -R * math.sin(th + 2.1))
    o3 = (0.6 * R * math.cos(2.0 * th + 4.2), 0.6 * R * math.sin(2.0 * th + 4.2))
    o4 = (-0.5 * R * math.cos(2.0 * th + 0.7), 0.5 * R * math.sin(2.0 * th + 0.7))

    s = 2.5
    qx = fbm(xx * s + o1[0], yy * s + o1[1], octaves)
    qy = fbm(xx * s + 5.2 + o2[0], yy * s + 1.3 + o2[1], octaves)
    rx = fbm(xx * s + 3.0 * qx + 1.7 + o3[0], yy * s + 3.0 * qy + 9.2 + o3[1], octaves)
    ry = fbm(xx * s + 3.0 * qx + 8.3 + o4[0], yy * s + 3.0 * qy + 2.8 + o4[1], octaves)
    f = fbm(xx * s + 3.0 * rx, yy * s + 3.0 * ry, octaves)

    a_lin, b_lin, c_lin = cols_lin

    wq = np.clip(np.sqrt(qx * qx + qy * qy), 0.0, 1.0)[..., None]
    col = a_lin * (1.0 - wq) + b_lin * wq
    wr = np.clip(rx * rx, 0.0, 1.0)[..., None]
    col = col * (1.0 - wr) + c_lin * wr

    col = col + 0.08 * smoothstep(0.6, 0.95, f)[..., None]

    alpha = smoothstep(0.25, 0.85, f)[..., None]
    rgb_lin = col * alpha + bg_lin * (1.0 - alpha)

    rgb = linear_to_srgb(rgb_lin)
    return (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description="Render a looping liquid background")
    ap.add_argument("--out", default="liquid.gif", help="output file (.gif/.webp/.apng)")
    ap.add_argument("--preset", choices=sorted(PRESETS), help="color scheme preset")
    ap.add_argument(
        "--colors",
        nargs=3,
        type=parse_hex,
        metavar="RRGGBB",
        help="three accent colors (overrides --preset)",
    )
    ap.add_argument("--bg", type=parse_hex, help="background color (default: preset bg)")
    ap.add_argument("--width", type=int, default=800, help="frame width in px (16:9)")
    ap.add_argument("--frames", type=int, default=60, help="number of frames in the loop")
    ap.add_argument("--fps", type=int, default=15, help="frames per second")
    ap.add_argument("--octaves", type=int, default=4, help="fbm octaves (3 is faster)")
    args = ap.parse_args()

    if args.colors:
        cols = args.colors
        bg = args.bg if args.bg else (0.10, 0.11, 0.15)
    elif args.preset:
        p = PRESETS[args.preset]
        cols = [parse_hex(c) for c in p[:3]]
        bg = parse_hex(p[3]) if args.bg is None else args.bg
    else:
        ap.error("provide --preset or --colors")

    cols_lin = [srgb_to_linear(np.array(c, dtype=np.float32)) for c in cols]
    bg_lin = srgb_to_linear(np.array(bg, dtype=np.float32))

    fmt = args.out.rsplit(".", 1)[-1].lower()
    if fmt not in ("gif", "webp", "apng", "png"):
        ap.error(f"unsupported output format .{fmt}")

    frames = []
    for i in range(args.frames):
        arr = render_frame(i, args.frames, args.width, args.octaves, cols_lin, bg_lin)
        img = Image.fromarray(arr, "RGB")
        if fmt == "gif":
            # GIF supports 256 colors; adaptive palette + dithering keeps
            # the gradients from banding badly.
            img = img.quantize(
                colors=256,
                method=Image.Quantize.MEDIANCUT,
                dither=Image.Dither.FLOYDSTEINBERG,
            )
        frames.append(img)
        if (i + 1) % 10 == 0 or i == 0:
            print(f"frame {i + 1}/{args.frames}", file=sys.stderr)

    duration = int(1000 / args.fps)
    if fmt == "gif":
        frames[0].save(
            args.out,
            save_all=True,
            append_images=frames[1:],
            duration=duration,
            loop=0,
            optimize=False,
        )
    else:
        rgba = [f.convert("RGBA") for f in frames]
        rgba[0].save(
            args.out,
            save_all=True,
            append_images=rgba[1:],
            duration=duration,
            loop=0,
        )

    print(f"wrote {args.out} ({len(frames)} frames @ {args.fps} fps)")


if __name__ == "__main__":
    main()