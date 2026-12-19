// LOCAL(wezterm-animation): GPU shader based animation effect layer.
//
// This module implements an optional, fully GPU-driven animation layer
// that is drawn between the window backdrop layers (z-index < 0) and the
// terminal content layers (z-index >= 0).  The effect ("matrix" style
// code rain) is computed in the fragment shaders from a time uniform, so
// the CPU only updates a handful of uniforms per frame.
//
// To keep rebasing against upstream wezterm easy, the integration surface
// with the rest of wezterm-gui is deliberately tiny; every hook site is
// marked with a `LOCAL(wezterm-animation)` comment:
//
//   * `termwindow/mod.rs`: declares this module and owns a single
//     `animation: animation::Effect` field on `TermWindow`
//   * `termwindow/render/draw.rs`: calls `Effect::draw_glium` /
//     `Effect::draw_webgpu` at the boundary between the backdrop layers
//     and the content layers, and schedules the next animation frame via
//     the existing `update_next_frame_time` machinery
//   * `termwindow/render/paint.rs`: skips painting the opaque terminal
//     background color while the effect is enabled, so that the effect
//     shows through beneath the terminal text
//   * `renderstate.rs`: exposes `RenderLayer::zindex` so the draw hook
//     can find the backdrop/content boundary
//
// Everything else (shaders, GPU resource management, config reading)
// lives in this module plus `config/src/animation.rs`.  The GLSL shaders
// are in `anim-vertex.glsl` / `anim-frag.glsl` and the WebGPU shader in
// `anim.wgsl`, all next to the existing glyph shaders.

// Clippy hates the implement_vertex macro (see also quad.rs)
#![allow(clippy::unneeded_field_pattern)]

use super::webgpu::WebGpuState;
use crate::uniforms::UniformBuilder;
use ::window::glium;
use ::window::glium::Surface;
use anyhow::Context;
use config::{AnimationEffectConfig, AnimationEffectId, ConfigHandle};
use std::cell::RefCell;
use std::rc::Rc;
use std::time::Duration;
use wezterm_term::color::ColorPalette;
use wgpu::util::DeviceExt;

/// The classic "matrix" green, expressed in linear color space.
const TINT: [f32; 4] = [0.0, 1.0, 0.25, 1.0];

/// The bright ANSI palette indices used as accent colors for the
/// theme-aware effects: blue, magenta, aqua.
const ACCENT_INDICES: [usize; 3] = [12, 13, 14];

/// Extract the accent colors for the theme-aware animation effects from
/// the terminal's resolved color palette, converted to linear color
/// space.  The result is `[a, b, c]` and matches `ACCENT_INDICES`.
pub fn accent_colors(palette: &ColorPalette) -> [[f32; 4]; 3] {
    let mut out = [[0.0f32; 4]; 3];
    for (dst, idx) in out.iter_mut().zip(ACCENT_INDICES) {
        let linear = palette.colors.0[idx].to_linear();
        *dst = [linear.0, linear.1, linear.2, 1.0];
    }
    out
}

/// Per-frame information needed to draw the effect.
pub struct FrameInfo {
    pub pixel_width: usize,
    pub pixel_height: usize,
    pub cell_width: f32,
    pub cell_height: f32,
    /// Milliseconds elapsed since the window was created.
    pub elapsed_ms: u64,
    /// Accent colors derived from the active color scheme, in linear
    /// RGBA form as returned by `accent_colors`.  Only used by the
    /// theme-aware effects (`Liquid`).
    pub accent_colors: [[f32; 4]; 3],
}

#[repr(C)]
#[derive(Copy, Clone, Default, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct AnimVertex {
    position: [f32; 2],
    tex: [f32; 2],
}
glium::implement_vertex!(AnimVertex, position, tex);

/// A full-screen quad as two triangles, in clip space, with texture
/// coordinates such that v=0 corresponds to the top of the window.
const QUAD_VERTICES: [AnimVertex; 6] = [
    AnimVertex {
        position: [-1.0, 1.0],
        tex: [0.0, 0.0],
    },
    AnimVertex {
        position: [1.0, 1.0],
        tex: [1.0, 0.0],
    },
    AnimVertex {
        position: [-1.0, -1.0],
        tex: [0.0, 1.0],
    },
    AnimVertex {
        position: [1.0, 1.0],
        tex: [1.0, 0.0],
    },
    AnimVertex {
        position: [1.0, -1.0],
        tex: [1.0, 1.0],
    },
    AnimVertex {
        position: [-1.0, -1.0],
        tex: [0.0, 1.0],
    },
];
const QUAD_INDICES: [u32; 6] = [0, 1, 2, 3, 4, 5];

const ANIM_VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![
    0 => Float32x2,
    1 => Float32x2,
];

const ANIM_VERTEX_DESC: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
    array_stride: std::mem::size_of::<AnimVertex>() as wgpu::BufferAddress,
    step_mode: wgpu::VertexStepMode::Vertex,
    attributes: &ANIM_VERTEX_ATTRIBUTES,
};

/// Uniform data for the effect shaders.  The layout must match the
/// `Uniforms` struct in `anim.wgsl`; the GLSL shaders bind the same
/// values by name.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct AnimUniforms {
    resolution: [f32; 2],
    cell_size: [f32; 2],
    tint: [f32; 4],
    color_b: [f32; 4],
    color_c: [f32; 4],
    params: [f32; 4], // x: time in seconds, y: opacity, z: effect id
}

struct GliumResources {
    program: glium::Program,
    vertices: glium::VertexBuffer<AnimVertex>,
    indices: glium::IndexBuffer<u32>,
}

struct WebGpuResources {
    pipeline: wgpu::RenderPipeline,
    uniform_layout: wgpu::BindGroupLayout,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
}

/// The animation effect layer.  Owns (lazily created) GPU resources for
/// both render backends.  A single `Effect` instance lives on
/// `TermWindow`; only the backend that is actually in use will ever have
/// its resources initialized.
#[derive(Default)]
pub struct Effect {
    glium: RefCell<Option<GliumResources>>,
    webgpu: RefCell<Option<WebGpuResources>>,
    last_error: RefCell<Option<String>>,
}

impl Effect {
    /// True when the animation effect layer is enabled via the
    /// `animation_effect` config option.
    pub fn is_active(&self, config: &ConfigHandle) -> bool {
        config.animation_effect.is_some()
    }

    /// Draw the effect using the OpenGL (glium) backend.
    ///
    /// Returns `Some(delay)` when the effect was drawn and the caller
    /// should schedule the next animation frame after `delay`, or `None`
    /// when the effect is disabled or failed to draw (in which case the
    /// error has been logged).
    pub fn draw_glium(
        &self,
        frame: &mut glium::Frame,
        gl: &Rc<glium::backend::Context>,
        config: &ConfigHandle,
        info: &FrameInfo,
    ) -> Option<Duration> {
        let effect = config.animation_effect.as_ref()?;
        self.try_draw_glium(frame, gl, effect, info)
            .unwrap_or_else(|err| {
                self.report_error(&err);
                None
            })
    }

    /// Draw the effect using the WebGPU backend.
    ///
    /// `cleared` tracks whether the output surface has already been
    /// cleared/populated by earlier layers; it is updated to reflect that
    /// this pass participated in initializing the surface.
    ///
    /// See `draw_glium` for the meaning of the return value.
    pub fn draw_webgpu(
        &self,
        webgpu: &WebGpuState,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        cleared: &mut bool,
        config: &ConfigHandle,
        info: &FrameInfo,
    ) -> Option<Duration> {
        let effect = config.animation_effect.as_ref()?;
        self.try_draw_webgpu(webgpu, encoder, view, cleared, effect, info)
            .unwrap_or_else(|err| {
                self.report_error(&err);
                None
            })
    }

    fn try_draw_glium(
        &self,
        frame: &mut glium::Frame,
        gl: &Rc<glium::backend::Context>,
        effect: &AnimationEffectConfig,
        info: &FrameInfo,
    ) -> anyhow::Result<Option<Duration>> {
        if self.glium.borrow().is_none() {
            *self.glium.borrow_mut() = Some(self.create_glium_resources(gl)?);
        }
        let guard = self.glium.borrow();
        let res = guard.as_ref().unwrap();

        let data = self.effect_uniforms(effect, info);
        let mut uniforms = UniformBuilder::default();
        uniforms.add("resolution", &data.resolution);
        uniforms.add("cell_size", &data.cell_size);
        uniforms.add("tint", &data.tint);
        uniforms.add("color_b", &data.color_b);
        uniforms.add("color_c", &data.color_c);
        uniforms.add("time_s", &data.params[0]);
        uniforms.add("opacity", &data.params[1]);
        uniforms.add("effect_id", &data.params[2]);

        // Match the standard alpha blending used for terminal content
        // (see termwindow/render/draw.rs).
        let draw_parameters = glium::DrawParameters {
            blend: glium::Blend {
                color: glium::BlendingFunction::Addition {
                    source: glium::LinearBlendingFactor::SourceAlpha,
                    destination: glium::LinearBlendingFactor::OneMinusSourceAlpha,
                },
                alpha: glium::BlendingFunction::Addition {
                    source: glium::LinearBlendingFactor::SourceAlpha,
                    destination: glium::LinearBlendingFactor::OneMinusSourceAlpha,
                },
                constant_value: (0.0, 0.0, 0.0, 0.0),
            },
            ..Default::default()
        };

        frame.draw(
            &res.vertices,
            &res.indices,
            &res.program,
            &uniforms,
            &draw_parameters,
        )?;

        Ok(Some(Self::frame_delay(effect)))
    }

    fn try_draw_webgpu(
        &self,
        webgpu: &WebGpuState,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        cleared: &mut bool,
        effect: &AnimationEffectConfig,
        info: &FrameInfo,
    ) -> anyhow::Result<Option<Duration>> {
        if self.webgpu.borrow().is_none() {
            *self.webgpu.borrow_mut() = Some(self.create_webgpu_resources(webgpu)?);
        }
        let guard = self.webgpu.borrow();
        let res = guard.as_ref().unwrap();

        let data = self.effect_uniforms(effect, info);
        let buffer = webgpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("anim effect uniforms"),
                contents: bytemuck::cast_slice(&[data]),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let bind_group = webgpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            layout: &res.uniform_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
            label: Some("anim effect uniforms bind group"),
        });

        let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("anim effect render pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: if *cleared {
                        wgpu::LoadOp::Load
                    } else {
                        wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.,
                            g: 0.,
                            b: 0.,
                            a: 0.,
                        })
                    },
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes: None,
        });
        render_pass.set_pipeline(&res.pipeline);
        render_pass.set_bind_group(0, &bind_group, &[]);
        render_pass.set_vertex_buffer(0, res.vertices.slice(..));
        render_pass.set_index_buffer(res.indices.slice(..), wgpu::IndexFormat::Uint32);
        render_pass.draw_indexed(0..QUAD_INDICES.len() as u32, 0, 0..1);
        drop(render_pass);
        *cleared = true;

        Ok(Some(Self::frame_delay(effect)))
    }

    fn effect_uniforms(&self, effect: &AnimationEffectConfig, info: &FrameInfo) -> AnimUniforms {
        // The shader branches on the effect id: 0 is the matrix rain,
        // 1 is the liquid backdrop.  Keep in sync with AnimationEffectId.
        let (tint, effect_id) = match effect.id {
            AnimationEffectId::Matrix => (TINT, 0.0),
            AnimationEffectId::Liquid => (info.accent_colors[0], 1.0),
        };
        AnimUniforms {
            resolution: [info.pixel_width as f32, info.pixel_height as f32],
            cell_size: [info.cell_width.max(1.0), info.cell_height.max(1.0)],
            tint,
            color_b: info.accent_colors[1],
            color_c: info.accent_colors[2],
            params: [
                // Wrap the time to one hour so that float precision in
                // the shaders remains meaningful; the pattern jumps
                // once per hour, which is imperceptible in practice.
                (info.elapsed_ms % 3_600_000) as f32 / 1000.0,
                effect.opacity.clamp(0.0, 1.0),
                effect_id,
                0.0,
            ],
        }
    }

    fn frame_delay(effect: &AnimationEffectConfig) -> Duration {
        let fps = effect.fps.clamp(1, 60);
        Duration::from_millis(1000 / fps as u64)
    }

    /// Log an error, but only when it differs from the previously logged
    /// one, so that a persistently failing effect doesn't spam the log.
    fn report_error(&self, err: &anyhow::Error) {
        let msg = format!("{err:#}");
        let mut last = self.last_error.borrow_mut();
        if last.as_deref() != Some(msg.as_str()) {
            log::error!("animation effect layer error: {msg}");
            *last = Some(msg);
        }
    }

    fn create_glium_resources(
        &self,
        gl: &Rc<glium::backend::Context>,
    ) -> anyhow::Result<GliumResources> {
        let program = Self::compile_program(gl)?;
        let vertices = glium::VertexBuffer::dynamic(gl, &QUAD_VERTICES)
            .context("animation effect: vertex buffer")?;
        let indices = glium::IndexBuffer::new(
            gl,
            glium::index::PrimitiveType::TrianglesList,
            &QUAD_INDICES,
        )
        .context("animation effect: index buffer")?;
        Ok(GliumResources {
            program,
            vertices,
            indices,
        })
    }

    /// Mirrors `RenderState::compile_prog`; tries the same range of GLSL
    /// versions so that the effect works wherever the glyph shaders do.
    fn compile_program(gl: &Rc<glium::backend::Context>) -> anyhow::Result<glium::Program> {
        let mut errors = vec![];
        for version in &["330 core", "330", "320 es", "300 es"] {
            let vertex_shader = format!(
                "#version {}\n{}",
                version,
                include_str!("../anim-vertex.glsl")
            );
            let fragment_shader = format!(
                "#version {}\n{}",
                version,
                include_str!("../anim-frag.glsl")
            );
            let source = glium::program::ProgramCreationInput::SourceCode {
                vertex_shader: &vertex_shader,
                fragment_shader: &fragment_shader,
                outputs_srgb: true,
                tessellation_control_shader: None,
                tessellation_evaluation_shader: None,
                transform_feedback_varyings: None,
                uses_point_size: false,
                geometry_shader: None,
            };
            match glium::Program::new(gl, source) {
                Ok(program) => return Ok(program),
                Err(err) => errors.push(format!("shader version {version}: {err:#}")),
            }
        }
        anyhow::bail!(
            "failed to compile animation effect shaders:\n{}",
            errors.join("\n")
        )
    }

    fn create_webgpu_resources(&self, webgpu: &WebGpuState) -> anyhow::Result<WebGpuResources> {
        let shader = webgpu
            .device
            .create_shader_module(wgpu::include_wgsl!("../anim.wgsl"));

        let uniform_layout =
            webgpu
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    entries: &[wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    }],
                    label: Some("anim effect uniform bind group layout"),
                });

        let pipeline_layout =
            webgpu
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("anim effect pipeline layout"),
                    bind_group_layouts: &[&uniform_layout],
                    push_constant_ranges: &[],
                });

        let format = webgpu.config.borrow().format;
        let pipeline = webgpu
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("anim effect render pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[ANIM_VERTEX_DESC],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState {
                    count: 1,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview: None,
                cache: None,
            });

        let vertices = webgpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("anim effect vertex buffer"),
                contents: bytemuck::cast_slice(&QUAD_VERTICES),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let indices = webgpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("anim effect index buffer"),
                contents: bytemuck::cast_slice(&QUAD_INDICES),
                usage: wgpu::BufferUsages::INDEX,
            });

        Ok(WebGpuResources {
            pipeline,
            uniform_layout,
            vertices,
            indices,
        })
    }
}
