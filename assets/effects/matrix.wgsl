// matrix.wgsl — example effect layer: classic "matrix" style code rain.
//
// Contract:
//   * wezterm supplies the full-screen quad and the vertex stage; this
//     file only defines the fragment entry point (`fs_main`).
//   * wezterm binds a uniform buffer at @group(0) @binding(0) with the
//     layout below.  Colors are in linear space; this effect uses the
//     classic matrix green and ignores the theme accent colors.
//   * Output is blended onto the frame using the layer's configured
//     blend mode (Alpha / Additive / PremultipliedAlpha).
//
// The glyphs are drawn from a small built-in 5x7 bitmap font, which
// keeps this shader independent of wezterm's glyph atlas.

struct EffectUniforms {
  resolution: vec2f, // window size in physical pixels
  cell_size: vec2f,  // terminal cell size in pixels (for grid-aligned effects)
  tint: vec4f,       // theme accent A (unused by this effect)
  color_b: vec4f,    // theme accent B (unused by this effect)
  color_c: vec4f,    // theme accent C (unused by this effect)
  params: vec4f,     // x: time in seconds, y: layer opacity, z/w: reserved
}

@group(0) @binding(0)
var<uniform> uniforms: EffectUniforms;

const GLYPH_COUNT: u32 = 20u;

// 5x7 bitmap font; each glyph is 35 bits, row major, top row first.
// Integer literals are limited to 32 bits, so each glyph is split into a
// 3-bit high word (bits 32..34) and a 32-bit low word (bits 0..31).
const FONT_HI: array<u32, 20> = array<u32, 20>(
    0x00000003u, 0x00000007u, 0x00000007u, 0x00000003u, 0x00000002u,
    0x00000003u, 0x00000003u, 0x00000000u, 0x00000003u, 0x00000001u,
    0x00000003u, 0x00000001u, 0x00000007u, 0x00000004u, 0x00000003u,
    0x00000004u, 0x00000003u, 0x00000000u, 0x00000002u, 0x00000005u
);
const FONT_LO: array<u32, 20> = array<u32, 20>(
    0xa3bae62eu, 0xc84210c4u, 0xc444422eu, 0xa304110fu, 0x11f4a988u,
    0xa3083c3fu, 0xa317844cu, 0x8422221fu, 0xa317462eu, 0x910f462eu,
    0xa308721eu, 0x08422a31u, 0xc211111fu, 0x544255c4u, 0xa307062eu,
    0x62a22a31u, 0xc213842fu, 0x84222110u, 0x94afa94au, 0x41551155u
);

fn hash11(p: f32) -> f32 {
  var q = fract(p * 0.1031);
  q = q * (q + 33.33);
  q = q * (q + q);
  return fract(q);
}

fn hash21(p: vec2f) -> f32 {
  var p3 = fract(vec3f(p.x, p.y, p.x) * 0.1031);
  p3 = p3 + dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

@fragment
fn fs_main(@location(0) tex: vec2f) -> @location(0) vec4f {
  let resolution = uniforms.resolution;
  let cell_size = uniforms.cell_size;
  let time_s = uniforms.params.x;
  let opacity = uniforms.params.y;

  // Pixel coordinates with the top-left corner as the origin
  let p = tex * resolution;

  let cell = floor(p / cell_size);
  let local = fract(p / cell_size);

  let rows = resolution.y / cell_size.y;

  // Per-column randomized parameters
  let col_seed = hash21(vec2f(cell.x, 7.31));
  let speed = mix(4.0, 15.0, hash11(col_seed * 91.7 + 3.1));
  let trail = mix(7.0, 20.0, hash11(col_seed * 57.3 + 11.7));
  let phase = hash11(col_seed * 13.9 + 27.3) * 251.0;

  // The head of the rain falls down the column, wrapping with a gap
  let cycle = rows + trail + 16.0;
  let head = (time_s * speed + phase) % cycle;
  let age = head - cell.y;

  if (age < 0.0 || age >= trail) {
    discard;
  }

  // Fade towards the tail of the streak
  var brightness = 1.0 - age / trail;
  brightness = brightness * brightness;

  // The glyph identity changes a few times per second
  let gtick = floor(time_s * 3.0);
  let gsel = hash21(cell + vec2f(gtick * 17.0, col_seed));
  let glyph = u32(floor(gsel * f32(GLYPH_COUNT))) % GLYPH_COUNT;

  // Sample the 5x7 bitmap within the cell, with a small margin
  let gx = floor((local.x - 0.1) / 0.8 * 5.0);
  let gy = floor(local.y * 7.0);

  if (gx < 0.0 || gx > 4.0 || gy < 0.0 || gy > 6.0) {
    discard;
  }

  let bidx = u32(gy) * 5u + u32(gx);
  let bit = select(
    (FONT_LO[glyph] >> bidx) & 1u,
    (FONT_HI[glyph] >> (bidx - 32u)) & 1u,
    bidx >= 32u
  );
  if (bit == 0u) {
    discard;
  }

  // The classic matrix green; the leading glyph glows in a brighter
  // color.
  let is_head = 1.0 - step(1.0, age);
  let c = mix(vec3f(0.0, 1.0, 0.25), vec3f(0.72, 1.0, 0.78), is_head * 0.9);

  return vec4f(c, brightness * opacity);
}