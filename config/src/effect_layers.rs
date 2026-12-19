// LOCAL(effect-layers): configuration for GPU shader effect layers.
//
// Effect layers are user-authored WGSL fragment shaders that wezterm
// renders as additional GPU layers at a configurable z-index, behind
// (or in front of) the terminal content.  See
// wezterm-gui/src/termwindow/effect_layers.rs for the rendering side.

use wezterm_dynamic::{FromDynamic, ToDynamic};

/// How an effect layer is blended onto the frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, FromDynamic, ToDynamic)]
pub enum EffectBlendMode {
    /// Standard alpha blending: `src * a + dst * (1 - a)`.
    Alpha,
    /// Additive blending weighted by the source alpha: `src * a + dst`.
    /// Good for glows and light effects.
    Additive,
    /// Premultiplied alpha blending: `src + dst * (1 - a)`.  The shader
    /// must output premultiplied colors.
    PremultipliedAlpha,
}

impl Default for EffectBlendMode {
    fn default() -> Self {
        Self::Alpha
    }
}

/// A single GPU effect layer: a user-authored WGSL fragment shader
/// rendered at a configurable z-index relative to the terminal content.
///
/// The shader must define the fragment entry point `fs_main` and bind a
/// uniform buffer at `@group(0) @binding(0)`; see the examples in
/// `assets/effects/` for the full contract.
///
/// Example:
///
/// ```lua
/// config.effect_layers = {
///   { shader = "effects/liquid.wgsl", zindex = -1, fps = 24, opacity = 0.6 },
/// }
/// ```
#[derive(Debug, Clone, FromDynamic, ToDynamic)]
pub struct EffectLayer {
    /// Path to the WGSL fragment shader file.  Relative paths are
    /// resolved against the wezterm config directories.
    pub shader: String,

    /// Z-index at which the layer is drawn.  Window backdrop layers
    /// occupy -127..=-1 and the terminal content is drawn at 0, so the
    /// default of -1 places the effect above the window backdrop and
    /// below the terminal text.
    #[dynamic(default = "default_effect_zindex")]
    pub zindex: i8,

    /// Target frames per second for the effect.  The window is only
    /// repainted at this rate while the effect is enabled (and the window
    /// is focused).  Clamped to the range 1..=60.  Defaults to 20.
    #[dynamic(default = "default_effect_fps")]
    pub fps: u8,

    /// Overall opacity of the effect in the range 0.0..=1.0; passed to
    /// the shader as `params.y`.  Defaults to 1.0.
    #[dynamic(default = "default_effect_opacity")]
    pub opacity: f32,

    /// Blend mode used when compositing the layer onto the frame.
    /// Defaults to `Alpha`.
    #[dynamic(default)]
    pub blend: EffectBlendMode,
}

fn default_effect_zindex() -> i8 {
    -1
}

fn default_effect_fps() -> u8 {
    20
}

fn default_effect_opacity() -> f32 {
    1.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use wezterm_dynamic::{FromDynamic, Value};

    fn layer_value(fields: Vec<(&str, Value)>) -> Value {
        let mut map = std::collections::BTreeMap::new();
        for (key, value) in fields {
            map.insert(Value::String(key.to_string()), value);
        }
        Value::Object(wezterm_dynamic::Object::from(map))
    }

    #[test]
    fn parses_layer_with_defaults() {
        let value = layer_value(vec![(
            "shader",
            Value::String("effects/aurora.wgsl".to_string()),
        )]);
        let layer = EffectLayer::from_dynamic(&value, Default::default()).unwrap();
        assert_eq!(layer.shader, "effects/aurora.wgsl");
        assert_eq!(layer.zindex, -1);
        assert_eq!(layer.fps, 20);
        assert_eq!(layer.opacity, 1.0);
        assert_eq!(layer.blend, EffectBlendMode::Alpha);
    }

    #[test]
    fn parses_layer_with_all_fields() {
        let value = layer_value(vec![
            ("shader", Value::String("effects/matrix.wgsl".to_string())),
            ("zindex", Value::I64(-2)),
            ("fps", Value::I64(30)),
            ("opacity", Value::F64(0.5.into())),
            ("blend", Value::String("Additive".to_string())),
        ]);
        let layer = EffectLayer::from_dynamic(&value, Default::default()).unwrap();
        assert_eq!(layer.zindex, -2);
        assert_eq!(layer.fps, 30);
        assert_eq!(layer.opacity, 0.5);
        assert_eq!(layer.blend, EffectBlendMode::Additive);
    }

    #[test]
    fn rejects_unknown_blend_mode() {
        let value = layer_value(vec![
            ("shader", Value::String("x.wgsl".to_string())),
            ("blend", Value::String("Nope".to_string())),
        ]);
        assert!(EffectLayer::from_dynamic(&value, Default::default()).is_err());
    }

    #[test]
    fn requires_shader_path() {
        let value = layer_value(vec![]);
        assert!(EffectLayer::from_dynamic(&value, Default::default()).is_err());
    }
}