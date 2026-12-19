// LOCAL(wezterm-animation): vertex shader for the animation effect layer.
// It draws a full-screen quad directly in clip space; all of the effect
// work happens in the fragment shader.

precision highp float;

in vec2 position;
in vec2 tex;

out vec2 o_tex;

void main() {
  o_tex = tex;
  gl_Position = vec4(position, 0.0, 1.0);
}