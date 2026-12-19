// LOCAL(wezterm-animation): fragment shader for the animation effect layer.
// Implements the animation effects entirely on the GPU from a time uniform,
// so no per-frame CPU work is needed beyond updating the uniforms:
//
//   * effect 0: "matrix" style code rain (classic green)
//   * effect 1: "liquid" flowing backdrop, colored from the theme's accent
//     colors (passed in via tint / color_b / color_c)
//
// The glyphs are drawn from a small built-in 5x7 bitmap font, which keeps
// this shader independent of wezterm's glyph atlas.

precision highp float;

in vec2 o_tex;
out vec4 color;

uniform vec2 resolution; // window size in pixels
uniform vec2 cell_size;  // terminal cell size in pixels
uniform vec4 tint;       // effect color A (linear space; only rgb is used)
uniform vec4 color_b;    // effect color B (linear space; only rgb is used)
uniform vec4 color_c;    // effect color C (linear space; only rgb is used)
uniform float time_s;    // animation time in seconds
uniform float opacity;   // global opacity of the effect
uniform float effect_id; // 0: matrix rain, 1: liquid

const int GLYPH_COUNT = 20;

// 5x7 bitmap font; each glyph is 35 bits, row major, top row first.
// GLSL integer literals are limited to 32 bits, so each glyph is split
// into a 3-bit high word (bits 32..34) and a 32-bit low word (bits 0..31).
const uint FONT_HI[20] = uint[20](
    0x3u, 0x7u, 0x7u, 0x3u, 0x2u,
    0x3u, 0x3u, 0x0u, 0x3u, 0x1u,
    0x3u, 0x1u, 0x7u, 0x4u, 0x3u,
    0x4u, 0x3u, 0x0u, 0x2u, 0x5u
);
const uint FONT_LO[20] = uint[20](
    0xa3bae62eu, 0xc84210c4u, 0xc444422eu, 0xa304110fu, 0x11f4a988u,
    0xa3083c3fu, 0xa317844cu, 0x8422221fu, 0xa317462eu, 0x910f462eu,
    0xa308721eu, 0x08422a31u, 0xc211111fu, 0x544255c4u, 0xa307062eu,
    0x62a22a31u, 0xc213842fu, 0x84222110u, 0x94afa94au, 0x41551155u
);

float hash11(float p) {
  p = fract(p * 0.1031);
  p *= p + 33.33;
  p *= p + p;
  return fract(p);
}

float hash21(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

// Smooth value noise and fractal Brownian motion, used by the liquid
// effect to build slowly flowing, organic blobs.
float vnoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(
      mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
      mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
      u.y);
}

float fbm(vec2 p) {
  float v = 0.0;
  float a = 0.5;
  for (int i = 0; i < 4; i++) {
    v += a * vnoise(p);
    p = p * 2.03 + vec2(17.3, 9.1);
    a *= 0.5;
  }
  return v;
}

void main() {
  // Pixel coordinates with the top-left corner as the origin
  vec2 p = o_tex * resolution;

  if (effect_id > 0.5) {
    // Liquid: two rounds of domain warping produce slow, organic
    // blobs; the theme accent colors are blended by the warp field.
    vec2 uv = p / resolution.y;
    float t = time_s * 0.12;
    vec2 q = vec2(
        fbm(uv * 2.5 + vec2(0.0, t)),
        fbm(uv * 2.5 + vec2(5.2, 1.3 - t)));
    vec2 r = vec2(
        fbm(uv * 2.5 + 3.0 * q + vec2(1.7, 9.2) + 0.25 * t),
        fbm(uv * 2.5 + 3.0 * q + vec2(8.3, 2.8) - 0.20 * t));
    float f = fbm(uv * 2.5 + 3.0 * r);

    vec3 c = mix(tint.rgb, color_b.rgb, clamp(length(q), 0.0, 1.0));
    c = mix(c, color_c.rgb, clamp(r.x * r.x, 0.0, 1.0));

    // Soft blobs with a bit of highlight in the densest regions
    float a = smoothstep(0.25, 0.85, f);
    c += vec3(0.08) * smoothstep(0.6, 0.95, f);

    color = vec4(c, a * opacity);
    return;
  }

  vec2 cell = floor(p / cell_size);
  vec2 local = fract(p / cell_size);

  float rows = resolution.y / cell_size.y;

  // Per-column randomized parameters
  float col_seed = hash21(vec2(cell.x, 7.31));
  float speed = mix(4.0, 15.0, hash11(col_seed * 91.7 + 3.1));
  float trail = mix(7.0, 20.0, hash11(col_seed * 57.3 + 11.7));
  float phase = hash11(col_seed * 13.9 + 27.3) * 251.0;

  // The head of the rain falls down the column, wrapping with a gap
  float cycle = rows + trail + 16.0;
  float head = mod(time_s * speed + phase, cycle);
  float age = head - cell.y;

  if (age < 0.0 || age >= trail) {
    discard;
  }

  // Fade towards the tail of the streak
  float brightness = 1.0 - age / trail;
  brightness *= brightness;

  // The glyph identity changes a few times per second
  float gtick = floor(time_s * 3.0);
  float gsel = hash21(cell + vec2(gtick * 17.0, col_seed));
  int glyph = clamp(int(floor(gsel * float(GLYPH_COUNT))), 0, GLYPH_COUNT - 1);

  // Sample the 5x7 bitmap within the cell, with a small margin
  float gx = floor((local.x - 0.1) / 0.8 * 5.0);
  float gy = floor(local.y * 7.0);
  if (gx < 0.0 || gx > 4.0 || gy < 0.0 || gy > 6.0) {
    discard;
  }

  uint bidx = uint(int(gy) * 5 + int(gx));
  uint bit = (bidx >= 32u)
      ? ((FONT_HI[glyph] >> (bidx - 32u)) & 1u)
      : ((FONT_LO[glyph] >> bidx) & 1u);
  if (bit == 0u) {
    discard;
  }

  // The leading glyph glows in a brighter color
  float is_head = 1.0 - step(1.0, age);
  vec3 c = mix(tint.rgb, vec3(0.72, 1.0, 0.78), is_head * 0.9);

  color = vec4(c, brightness * opacity);
}