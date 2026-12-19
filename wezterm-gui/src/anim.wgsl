// LOCAL(wezterm-animation): WGSL shader for the animation effect layer.
// This is the WebGPU mirror of anim-vertex.glsl + anim-frag.glsl; it
// implements the animation effects entirely on the GPU from a time
// uniform:
//
//   * effect 0: "matrix" style code rain (classic green)
//   * effect 1: "liquid" flowing backdrop, colored from the theme's accent
//     colors (passed in via tint / color_b / color_c)
//
// Keep the GLSL and WGSL versions in sync when tweaking the effects.
//
// The glyphs are drawn from a small built-in 5x7 bitmap font, which keeps
// this shader independent of wezterm's glyph atlas.

struct Uniforms {
  resolution: vec2f,
  cell_size: vec2f,
  tint: vec4f,
  color_b: vec4f,
  color_c: vec4f,
  params: vec4f, // x: time in seconds, y: opacity, z: effect id
}

@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

struct VertexInput {
  @location(0) position: vec2f,
  @location(1) tex: vec2f,
}

struct VertexOutput {
  @builtin(position) clip_position: vec4f,
  @location(0) tex: vec2f,
}

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
  var output: VertexOutput;
  output.clip_position = vec4f(input.position, 0.0, 1.0);
  output.tex = input.tex;
  return output;
}

const GLYPH_COUNT: u32 = 20u;

// 5x7 bitmap font; each glyph is 35 bits, row major, top row first.
// Integer literals are limited to 32 bits, so each glyph is split into a
// 3-bit high word (bits 32..34) and a 32-bit low word (bits 0..31).
// Keep in sync with anim-frag.glsl.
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

// Smooth value noise and fractal Brownian motion, used by the liquid
// effect to build slowly flowing, organic blobs.  Keep in sync with
// anim-frag.glsl.
fn vnoise(p: vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(
      mix(hash21(i), hash21(i + vec2f(1.0, 0.0)), u.x),
      mix(hash21(i + vec2f(0.0, 1.0)), hash21(i + vec2f(1.0, 1.0)), u.x),
      u.y);
}

fn fbm(p_in: vec2f) -> f32 {
  var p = p_in;
  var v = 0.0;
  var a = 0.5;
  for (var i = 0; i < 4; i++) {
    v = v + a * vnoise(p);
    p = p * 2.03 + vec2f(17.3, 9.1);
    a = a * 0.5;
  }
  return v;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4f {
  let resolution = uniforms.resolution;
  let cell_size = uniforms.cell_size;

  // Pixel coordinates with the top-left corner as the origin
  let p = input.tex * resolution;

  if (uniforms.params.z > 0.5) {
    // Liquid: two rounds of domain warping produce slow, organic
    // blobs; the theme accent colors are blended by the warp field.
    let uv = p / resolution.y;
    let t = uniforms.params.x * 0.12;
    let q = vec2f(
        fbm(uv * 2.5 + vec2f(0.0, t)),
        fbm(uv * 2.5 + vec2f(5.2, 1.3 - t)));
    let r = vec2f(
        fbm(uv * 2.5 + 3.0 * q + vec2f(1.7, 9.2) + 0.25 * t),
        fbm(uv * 2.5 + 3.0 * q + vec2f(8.3, 2.8) - 0.20 * t));
    let f = fbm(uv * 2.5 + 3.0 * r);

    var c = mix(uniforms.tint.rgb, uniforms.color_b.rgb, clamp(length(q), 0.0, 1.0));
    c = mix(c, uniforms.color_c.rgb, clamp(r.x * r.x, 0.0, 1.0));

    // Soft blobs with a bit of highlight in the densest regions
    let a = smoothstep(0.25, 0.85, f);
    c = c + vec3f(0.08) * smoothstep(0.6, 0.95, f);

    return vec4f(c, a * uniforms.params.y);
  }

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
  let head = (uniforms.params.x * speed + phase) % cycle;
  let age = head - cell.y;

  if (age < 0.0 || age >= trail) {
    discard;
  }

  // Fade towards the tail of the streak
  var brightness = 1.0 - age / trail;
  brightness = brightness * brightness;

  // The glyph identity changes a few times per second
  let gtick = floor(uniforms.params.x * 3.0);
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

  // The leading glyph glows in a brighter color
  let is_head = 1.0 - step(1.0, age);
  let c = mix(uniforms.tint.rgb, vec3f(0.72, 1.0, 0.78), is_head * 0.9);

  return vec4f(c, brightness * uniforms.params.y);
}