// LOCAL(effect-layers): bundled vertex stage for effect layers.
//
// This file is prepended to the user-authored fragment shader before it
// is compiled, so together they form a single WGSL module.  The vertex
// stage draws a full-screen quad in clip space; all of the effect work
// happens in the fragment stage.
//
// Contract with the fragment shader:
//   * input  @location(0) position: vec2f  (clip space, -1..1)
//   * input  @location(1) tex: vec2f       (0..1, v=0 at the top)
//   * output @location(0) tex: vec2f       (passed through unchanged)
//   * entry point: `vs_main` (reserved, do not redefine in your shader)
//
// The `WeztermEffect*` names and `vs_main` are reserved for this stage.

struct WeztermEffectVertexInput {
  @location(0) position: vec2f,
  @location(1) tex: vec2f,
}

struct WeztermEffectVertexOutput {
  @builtin(position) clip_position: vec4f,
  @location(0) tex: vec2f,
}

@vertex
fn vs_main(input: WeztermEffectVertexInput) -> WeztermEffectVertexOutput {
  var output: WeztermEffectVertexOutput;
  output.clip_position = vec4f(input.position, 0.0, 1.0);
  output.tex = input.tex;
  return output;
}