// aurora.wgsl — example effect shader for wezterm's `effect_layers`
// config proposal.
//
// Contract:
//   * wezterm supplies the full-screen quad and the vertex stage; this
//     file only defines the fragment entry point (`fs_main`).
//   * wezterm binds a uniform buffer at @group(0) @binding(0) with the
//     layout below.  Colors are in linear space and already resolved
//     from the active color scheme, so the effect follows the theme.
//   * Output is blended onto the frame using the layer's configured
//     blend mode (Alpha / Additive / PremultipliedAlpha); the shader
//     only needs to produce sensible rgba.

struct EffectUniforms {
  resolution: vec2f, // window size in physical pixels
  cell_size: vec2f,  // terminal cell size in pixels (for grid-aligned effects)
  tint: vec4f,       // theme accent A (linear rgb; alpha unused)
  color_b: vec4f,    // theme accent B
  color_c: vec4f,    // theme accent C
  params: vec4f,     // x: time in seconds, y: layer opacity, z/w: reserved
}

@group(0) @binding(0)
var<uniform> uniforms: EffectUniforms;

@fragment
fn fs_main(@location(0) tex: vec2f) -> @location(0) vec4f {
  // tex: x 0..1 left->right, y 0..1 top->bottom.  Correct for aspect so
  // the curtains don't stretch on wide windows.
  var uv = tex;
  uv.x = uv.x * (uniforms.resolution.x / uniforms.resolution.y);

  let t = uniforms.params.x * 0.05;

  // Three overlapping sine "curtains" at different frequencies; their
  // sum wobbles the height of the aurora edge over time.
  var wobble = sin(uv.x * 3.0 + t + 0.5 * sin(uv.x * 7.0 - 0.7 * t));
  wobble = wobble + 0.6 * sin(uv.x * 5.0 - 1.3 * t + 1.7);
  wobble = wobble + 0.4 * sin(uv.x * 9.0 + 0.5 * t + 4.2);

  // Height of the curtain edge, measured from the top of the window.
  let edge = 0.35 + 0.15 * wobble;

  // Brightness peaks just below the edge and fades downwards, with a
  // gentle vertical shimmer so the light feels alive.
  let d = uv.y - edge;
  var a = smoothstep(0.0, 0.05, d) * exp(-max(d, 0.0) * 4.0);
  a = a * (0.7 + 0.3 * sin(uv.x * 40.0 + 2.0 * t + uv.y * 3.0));

  // Color: drift between theme accents along x; the brightest band
  // right at the edge picks up the third accent.
  var c = mix(uniforms.tint.rgb, uniforms.color_b.rgb, 0.5 + 0.5 * sin(uv.x * 2.0 + t));
  c = mix(c, uniforms.color_c.rgb, smoothstep(0.1, 0.0, d));

  return vec4f(c, clamp(a, 0.0, 1.0) * uniforms.params.y);
}