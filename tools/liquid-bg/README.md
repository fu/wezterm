# liquid-bg — the "liquid" effect for stock wezterm

wezterm has no plugin API for custom rendering, so the in-binary
`Liquid` animation effect (see `LOCAL(wezterm-animation)` in this repo)
cannot be loaded by a stock wezterm on, e.g., a corporate laptop.
Stock wezterm's Lua also has **no rendering hooks** (no per-frame
callback, no shader injection) — the only natively supported animated
surface is `config.background`.

This directory contains a generator that renders the *same* effect
(domain-warped fbm blobs, three theme accent colors, seamless loop) as an
animated GIF/PNG/WebP, which stock wezterm supports via `config.background`
(animated images play while the window is focused).

## Memory & size (important)

wezterm decodes **every frame to raw RGBA in memory**
(`AnimRgba8` in wezterm-cell/src/image.rs), so runtime memory is roughly:

    width * height * 4 bytes * frames

and the file itself only affects load/disk. The liquid pattern is
low-frequency (large soft blobs), so it survives low resolution and low
frame rates very well. Recommended lightweight recipe:

    --width 480 --frames 40 --fps 10 --octaves 3   -> ~20 MB RAM, <1 MB webp

The layer is scaled up by wezterm (`height = "Cover"`), which just makes
the blobs a little softer.

## Generate

```sh
# lightweight (recommended; ~20 MB RAM in wezterm, <1 MB file):
python3 liquid_bg.py --preset tokyo-night \
    --width 480 --frames 40 --fps 10 --octaves 3 --out liquid.webp

# or your scheme's own bright blue/magenta/aqua colors:
python3 liquid_bg.py --colors 82aaff c099ff 86e1fc --bg 1a1b26 --out liquid.gif

# remember: wezterm RAM usage ~= width * height * 4 * frames
```

Presets: tokyo-night, catppuccin-mocha, nord, dracula, onedark,
gruvbox-dark, solarized-dark, monokai.

## Use in wezterm.lua (stock wezterm)

```lua
config.background = {
  {
    source = {
      File = {
        path = os.getenv('HOME') .. '/.config/wezterm/liquid-tokyo-night.gif',
        speed = 1.5, -- animation rate multiplier
      },
    },
    opacity = 0.55,        -- overall layer opacity
    hsb = { brightness = 0.8 }, -- optional dimming/tuning
  },
}
```

Notes:

* The background layer renders *behind* terminal text automatically; you
  do not need `window_background_opacity` for that.
* GIFs are limited to 256 colors (the script dithers to hide banding).
  `--out liquid.webp` / `.apng` produce higher quality but need a newer
  wezterm build (docs officially list animated GIF/PNG support).
* Do **not** copy `config.animation_effect = ...` into the corporate
  config — stock wezterm will reject the unknown config option.
* Re-generate whenever you change color scheme; the colors are baked in.