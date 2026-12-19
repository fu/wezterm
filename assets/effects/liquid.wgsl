// liquid.wgsl — example effect layer: a slowly flowing "liquid"
// backdrop whose colors are derived from the active color scheme (the
// bright blue/magenta/aqua entries of the ANSI palette, passed in as
// tint / color_b / color_c).
//
// Contract:
//   * wezterm supplies the full-screen quad and the vertex stage; this
//     file only defines the fragment entry point (`fs_main`).
//   * wezterm binds a uniform buffer at @group(0) @binding(0) with the
//     layout below.  Colors are in linear space and already resolved
//     from the active color scheme, so the effect follows the theme.
//   * Output is blended onto the frame using the layer's configured
//     blend mode (Alpha / Additive / PremultipliedAlpha).

struct EffectUniforms {
  resolution: vec2f, // window size in physical pixels
  cell_size: vec2f,  // terminal cell size in pixels (unused by this effect)
  tint: vec4f,       // theme accent A (linear rgb; alpha unused)
  color_b: vec4f,    // theme accent B
  color_c: vec4f,    // theme accent C
  params: vec4f,     // x: time in seconds, y: layer opacity, z/w: reserved
}

@group(0) @binding(0)
var<uniform> uniforms: EffectUniforms;

fn hash21(p: vec2f) -> f32 {
  var p3 = fract(vec3f(p.x, p.y, p.x) * 0.1031);
  p3 = p3 + dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

// Smooth value noise and fractal Brownian motion, used to build slowly
// flowing, organic blobs.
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
  for (var i = 0; i < 4; i = i + 1) {
    v = v + a * vnoise(p);
    p = p * 2.03 + vec2f(17.3, 9.1);
    a = a * 0.5;
  }
  return v;
}

@fragment
fn fs_main(@location(0) tex: vec2f) -> @location(0) vec4f {
  let resolution = uniforms.resolution;

  // Pixel coordinates with the top-left corner as the origin
  let p = tex * resolution;

  // Two rounds of domain warping produce slow, organic blobs; the
  // theme accent colors are blended by the warp field.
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