// LOCAL(wezterm-animation): configuration for the animation effect layer.
//
// The animation effect layer is an optional, GPU-rendered effect that is
// drawn behind the terminal content and above the window backdrop.  See
// wezterm-gui/src/termwindow/animation.rs for the rendering side.

use wezterm_dynamic::{FromDynamic, ToDynamic};

/// Identifies which animation effect to render.
#[derive(Debug, Clone, Copy, PartialEq, Eq, FromDynamic, ToDynamic)]
pub enum AnimationEffectId {
    /// The classic "matrix" style code rain.
    Matrix,
    /// A slowly flowing "liquid" backdrop whose colors are derived from
    /// the active color scheme (the bright blue/magenta/aqua entries of
    /// the ANSI palette).
    Liquid,
}

impl Default for AnimationEffectId {
    fn default() -> Self {
        Self::Matrix
    }
}

/// Configuration for the animation effect layer.
///
/// Example:
///
/// ```lua
/// config.animation_effect = { id = "Matrix", fps = 24, opacity = 0.6 }
/// config.animation_effect = { id = "Liquid" } -- colors follow the theme
/// ```
#[derive(Default, Debug, Clone, FromDynamic, ToDynamic)]
pub struct AnimationEffectConfig {
    /// Which effect to render.  Defaults to `Matrix`.
    #[dynamic(default)]
    pub id: AnimationEffectId,

    /// Target frames per second for the effect.  The window is only
    /// repainted at this rate while the effect is enabled (and the window
    /// is focused).  Clamped to the range 1..=60.  Defaults to 20.
    #[dynamic(default = "default_animation_effect_fps")]
    pub fps: u8,

    /// Overall opacity of the effect in the range 0.0..=1.0.
    /// Defaults to 0.5.
    #[dynamic(default = "default_animation_effect_opacity")]
    pub opacity: f32,
}

fn default_animation_effect_fps() -> u8 {
    20
}

fn default_animation_effect_opacity() -> f32 {
    0.5
}
