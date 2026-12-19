---
tags:
  - tuning
---
# `effect_layers`

A list of GPU effect layers, each rendering a user-authored WGSL fragment
shader at a configurable z-index relative to the terminal content.  Effects
are drawn between the window backdrop layers and the terminal text by
default, so they show through beneath the text without requiring
`window_background_opacity`.

```lua
config.effect_layers = {
  { shader = "effects/liquid.wgsl", zindex = -1, fps = 24, opacity = 0.6 },
}
```

Example shaders are bundled in `assets/effects/` in the source tree
(`aurora.wgsl`, `matrix.wgsl`, `liquid.wgsl`).  Copy them into your config
directory and edit freely: shader files are re-read from disk whenever they
change, so tweaks show up without restarting wezterm.  A shader that fails
to compile disables only its own layer and logs the error; the rest of the
terminal keeps running.

## Fields

| Name | Type | Default | Description |
| --- | --- | --- | --- |
| `shader` | string | (*required*) | Path to the WGSL fragment shader.  Absolute paths are used as-is; relative paths are resolved against the wezterm config directories. |
| `zindex` | integer | `-1` | Draw order relative to the render layers; see below. |
| `fps` | integer | `20` | Target frames per second; clamped to 1..=60. |
| `opacity` | float | `1.0` | Overall opacity, passed to the shader as `params.y`. |
| `blend` | string | `"Alpha"` | One of `"Alpha"`, `"Additive"`, `"PremultipliedAlpha"`. |

## Z-index

Window backdrop layers occupy z-index -127..=-1 and the terminal content is
drawn at 0.  An effect with z-index `Z` is drawn after all render layers
with a lower z-index, so the default `-1` places it above the window
backdrop and below the terminal text.  Use `0` or higher to draw on top of
the content, or a very negative value to draw beneath everything.

While any effect layer sits below the content (z-index < 0), the opaque
terminal background color is not painted, so the effect remains visible
beneath the text.

## Shader contract

wezterm prepends a bundled vertex stage (a full-screen quad) to your
source, so the two together form a single WGSL module.  Your fragment
shader must:

* define the fragment entry point
  `fn fs_main(@location(0) tex: vec2f) -> @location(0) vec4f`
  (`tex` runs 0..1 across the window, with v=0 at the top);
* bind a uniform buffer at `@group(0) @binding(0)` with this layout:

```wgsl
struct EffectUniforms {
  resolution: vec2f, // window size in physical pixels
  cell_size: vec2f,  // terminal cell size in pixels
  tint: vec4f,       // theme accent A (linear rgb)
  color_b: vec4f,    // theme accent B
  color_c: vec4f,    // theme accent C
  params: vec4f,     // x: time in seconds, y: layer opacity
}
```

* not define `vs_main` or the `WeztermEffect*` names, which are reserved
  for the bundled vertex stage.

The accent colors are taken from the bright ANSI palette entries (blue,
magenta, aqua) of the active color scheme and converted to linear space, so
effects can follow the theme.  On the OpenGL backend the shader is
transpiled with naga; on WebGPU it is compiled directly.

## Performance

The window is repainted at the rate of the fastest configured layer while
effects are enabled, and every layer is redrawn on each of those frames;
with a single layer this matches its `fps` setting exactly.  Frames are
only scheduled while the effect is enabled, following the same mechanism as
cursor blink easing.