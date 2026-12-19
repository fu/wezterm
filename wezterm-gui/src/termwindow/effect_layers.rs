// LOCAL(effect-layers): config-driven GPU effect layers.
//
// This module renders user-authored WGSL fragment shaders as GPU layers
// at configurable z-indices, interleaved with the terminal render layers.
// Each entry of `config.effect_layers` becomes one layer:
//
//   * the shader file is read from disk (relative paths resolve against
//     the config directories) and hot-reloaded when it changes
//   * on the WebGPU backend the WGSL is handed to wgpu directly; on the
//     OpenGL (glium) backend it is transpiled with naga, and the uniform
//     block is flattened into plain uniforms because glium binds
//     uniforms by name
//   * a bundled vertex stage (`effect-vertex.wgsl`) is prepended to the
//     user source, so together they form a single WGSL module
//
// Fragment shader contract (see `assets/effects/` for examples):
//
//   * fragment entry point
//     `fn fs_main(@location(0) tex: vec2f) -> @location(0) vec4f`
//   * a uniform buffer at `@group(0) @binding(0)` with the layout below;
//     colors are in linear space and resolved from the active color
//     scheme, so effects follow the theme
//
//     struct EffectUniforms {
//       resolution: vec2f, // window size in physical pixels
//       cell_size: vec2f,  // terminal cell size in pixels
//       tint: vec4f,       // theme accent A (linear rgb)
//       color_b: vec4f,    // theme accent B
//       color_c: vec4f,    // theme accent C
//       params: vec4f,     // x: time in seconds, y: layer opacity
//     }
//
// Integration surface with the rest of wezterm-gui (every hook site is
// marked with a `LOCAL(effect-layers)` comment):
//
//   * `termwindow/mod.rs`: declares this module and owns the
//     `effects: effect_layers::EffectLayers` field on `TermWindow`
//   * `termwindow/render/draw.rs`: interleaves effect draws with render
//     layers by z-index and schedules the next animation frame via the
//     existing `update_next_frame_time` machinery
//   * `termwindow/render/paint.rs`: skips painting the opaque terminal
//     background while an effect layer sits below the content

// Clippy hates the implement_vertex macro (see also quad.rs)
#![allow(clippy::unneeded_field_pattern)]

use super::webgpu::WebGpuState;
use crate::uniforms::UniformBuilder;
use ::window::glium;
use ::window::glium::Surface;
use anyhow::Context;
use config::{ConfigHandle, EffectBlendMode, EffectLayer};
use naga::back::glsl as glsl_out;
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::{Duration, SystemTime};
use wezterm_term::color::ColorPalette;
use wgpu::util::DeviceExt;

/// The bright ANSI palette indices used as accent colors for the
/// theme-aware effects: blue, magenta, aqua.
const ACCENT_INDICES: [usize; 3] = [12, 13, 14];

/// Extract the accent colors for the effect layers from the terminal's
/// resolved color palette, converted to linear color space.  The result
/// is `[a, b, c]` and matches `ACCENT_INDICES`.
pub fn accent_colors(palette: &ColorPalette) -> [[f32; 4]; 3] {
    let mut out = [[0.0f32; 4]; 3];
    for (dst, idx) in out.iter_mut().zip(ACCENT_INDICES) {
        let linear = palette.colors.0[idx].to_linear();
        *dst = [linear.0, linear.1, linear.2, 1.0];
    }
    out
}

/// Per-frame information needed to draw the effect layers.
pub struct FrameInfo {
    pub pixel_width: usize,
    pub pixel_height: usize,
    pub cell_width: f32,
    pub cell_height: f32,
    /// Milliseconds elapsed since the window was created.
    pub elapsed_ms: u64,
    /// Accent colors derived from the active color scheme, in linear
    /// RGBA form as returned by `accent_colors`.
    pub accent_colors: [[f32; 4]; 3],
}

#[repr(C)]
#[derive(Copy, Clone, Default, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct EffectVertex {
    position: [f32; 2],
    tex: [f32; 2],
}
glium::implement_vertex!(EffectVertex, position, tex);

/// A full-screen quad as two triangles, in clip space, with texture
/// coordinates such that v=0 corresponds to the top of the window.
const QUAD_VERTICES: [EffectVertex; 6] = [
    EffectVertex {
        position: [-1.0, 1.0],
        tex: [0.0, 0.0],
    },
    EffectVertex {
        position: [1.0, 1.0],
        tex: [1.0, 0.0],
    },
    EffectVertex {
        position: [-1.0, -1.0],
        tex: [0.0, 1.0],
    },
    EffectVertex {
        position: [1.0, 1.0],
        tex: [1.0, 0.0],
    },
    EffectVertex {
        position: [1.0, -1.0],
        tex: [1.0, 1.0],
    },
    EffectVertex {
        position: [-1.0, -1.0],
        tex: [0.0, 1.0],
    },
];
const QUAD_INDICES: [u32; 6] = [0, 1, 2, 3, 4, 5];

const EFFECT_VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![
    0 => Float32x2,
    1 => Float32x2,
];

const EFFECT_VERTEX_DESC: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
    array_stride: std::mem::size_of::<EffectVertex>() as wgpu::BufferAddress,
    step_mode: wgpu::VertexStepMode::Vertex,
    attributes: &EFFECT_VERTEX_ATTRIBUTES,
};

/// Uniform data for the effect shaders.  The layout must match the
/// `EffectUniforms` struct in the user's WGSL; the GLSL path binds the
/// same values by name after flattening the naga-generated uniform
/// block.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct EffectUniforms {
    resolution: [f32; 2],
    cell_size: [f32; 2],
    tint: [f32; 4],
    color_b: [f32; 4],
    color_c: [f32; 4],
    params: [f32; 4], // x: time in seconds, y: opacity, z/w: reserved
}

/// The bundled vertex stage, prepended to every user fragment shader.
const BUNDLED_VERTEX_WGSL: &str = include_str!("../effect-vertex.wgsl");

/// Per-shader compilation cache, keyed by the `shader` string from the
/// config.
#[derive(Default)]
struct ShaderEntry {
    /// File mtime at last load.
    mtime: Option<SystemTime>,
    /// Whether the source has been loaded successfully at least once.
    loaded: bool,
    /// User fragment WGSL source.
    source: String,
    /// Bundled vertex stage + user fragment source.
    combined: String,
    /// Compiled OpenGL program (glium backend).
    glium_program: Option<glium::Program>,
    /// Compiled WebGPU pipelines, keyed by (blend mode, surface format).
    webgpu_pipelines: HashMap<(EffectBlendMode, wgpu::TextureFormat), wgpu::RenderPipeline>,
    /// Last error message, for deduplicated logging.
    error: Option<String>,
}

struct GliumQuad {
    vertices: glium::VertexBuffer<EffectVertex>,
    indices: glium::IndexBuffer<u32>,
}

/// Manages the configured effect layers.  A single instance lives on
/// `TermWindow`; only the render backend that is actually in use will
/// ever have its resources initialized.
#[derive(Default)]
pub struct EffectLayers {
    shaders: RefCell<HashMap<String, ShaderEntry>>,
    glium_quad: RefCell<Option<GliumQuad>>,
    webgpu_quad: RefCell<Option<(wgpu::Buffer, wgpu::Buffer)>>,
    /// Bind group layout for the effect uniforms; identical for every
    /// layer, so it is created once and shared.
    webgpu_layout: RefCell<Option<wgpu::BindGroupLayout>>,
}

impl EffectLayers {
    /// True when at least one configured layer is drawn below the
    /// terminal content (z-index < 0).  In that case the opaque
    /// terminal background must be skipped so the effect shows through
    /// beneath the text.
    pub fn is_active(&self, config: &ConfigHandle) -> bool {
        config
            .effect_layers
            .iter()
            .any(|layer| layer.zindex < 0)
    }

    /// Draw one effect layer using the OpenGL (glium) backend.
    ///
    /// Returns `Some(delay)` when the layer was drawn and the caller
    /// should schedule the next animation frame after `delay`, or
    /// `None` when the layer failed to draw (in which case the error
    /// has been logged, deduplicated per shader).
    pub fn draw_glium(
        &self,
        frame: &mut glium::Frame,
        gl: &Rc<glium::backend::Context>,
        layer: &EffectLayer,
        info: &FrameInfo,
    ) -> Option<Duration> {
        self.try_draw_glium(frame, gl, layer, info).unwrap_or_else(|err| {
            self.report_error(layer, &err);
            None
        })
    }

    /// Draw one effect layer using the WebGPU backend.
    ///
    /// `cleared` tracks whether the output surface has already been
    /// cleared/populated by earlier layers; it is updated to reflect
    /// that this pass participated in initializing the surface.
    ///
    /// See `draw_glium` for the meaning of the return value.
    pub fn draw_webgpu(
        &self,
        webgpu: &WebGpuState,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        cleared: &mut bool,
        layer: &EffectLayer,
        info: &FrameInfo,
    ) -> Option<Duration> {
        self.try_draw_webgpu(webgpu, encoder, view, cleared, layer, info)
            .unwrap_or_else(|err| {
                self.report_error(layer, &err);
                None
            })
    }
}

impl EffectLayers {
    fn try_draw_glium(
        &self,
        frame: &mut glium::Frame,
        gl: &Rc<glium::backend::Context>,
        layer: &EffectLayer,
        info: &FrameInfo,
    ) -> anyhow::Result<Option<Duration>> {
        self.load(layer)?;

        // Compile the program if needed.
        {
            let mut shaders = self.shaders.borrow_mut();
            let entry = shaders
                .get_mut(&layer.shader)
                .context("shader cache entry missing")?;
            if entry.glium_program.is_none() {
                let program = compile_glium_program(gl, &entry.combined)?;
                entry.glium_program = Some(program);
            }
        }

        // Shared full-screen quad.
        if self.glium_quad.borrow().is_none() {
            *self.glium_quad.borrow_mut() = Some(Self::create_glium_quad(gl)?);
        }

        let data = effect_uniforms(layer, info);
        let mut uniforms = UniformBuilder::default();
        uniforms.add("resolution", &data.resolution);
        uniforms.add("cell_size", &data.cell_size);
        uniforms.add("tint", &data.tint);
        uniforms.add("color_b", &data.color_b);
        uniforms.add("color_c", &data.color_c);
        uniforms.add("params", &data.params);

        let draw_parameters = glium::DrawParameters {
            blend: glium_blend(layer.blend),
            ..Default::default()
        };

        let shaders = self.shaders.borrow();
        let entry = shaders
            .get(&layer.shader)
            .context("shader cache entry missing")?;
        let program = entry
            .glium_program
            .as_ref()
            .context("glium program missing")?;
        let quad = self.glium_quad.borrow();
        let quad = quad.as_ref().context("glium quad missing")?;
        frame.draw(
            &quad.vertices,
            &quad.indices,
            program,
            &uniforms,
            &draw_parameters,
        )?;

        Ok(Some(frame_delay(layer)))
    }

    fn try_draw_webgpu(
        &self,
        webgpu: &WebGpuState,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        cleared: &mut bool,
        layer: &EffectLayer,
        info: &FrameInfo,
    ) -> anyhow::Result<Option<Duration>> {
        self.load(layer)?;

        let format = webgpu.config.borrow().format;
        let key = (layer.blend, format);

        // Compile the pipeline if needed.
        {
            let layout = self.webgpu_uniform_layout(webgpu)?;
            let mut shaders = self.shaders.borrow_mut();
            let entry = shaders
                .get_mut(&layer.shader)
                .context("shader cache entry missing")?;
            if !entry.webgpu_pipelines.contains_key(&key) {
                let pipeline =
                    create_webgpu_pipeline(webgpu, &entry.combined, layer.blend, format, &layout)?;
                entry.webgpu_pipelines.insert(key, pipeline);
            }
        }

        // Shared full-screen quad.
        if self.webgpu_quad.borrow().is_none() {
            *self.webgpu_quad.borrow_mut() = Some(Self::create_webgpu_quad(webgpu)?);
        }
        let quad = self.webgpu_quad.borrow();
        let (vertices, indices) = quad.as_ref().context("webgpu quad missing")?;

        let layout = self.webgpu_uniform_layout(webgpu)?;
        let data = effect_uniforms(layer, info);
        let buffer = webgpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("effect layer uniforms"),
                contents: bytemuck::cast_slice(&[data]),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let bind_group = webgpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
            label: Some("effect layer uniforms bind group"),
        });

        let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("effect layer render pass"),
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

        let pipeline = {
            let shaders = self.shaders.borrow();
            let entry = shaders
                .get(&layer.shader)
                .context("shader cache entry missing")?;
            entry
                .webgpu_pipelines
                .get(&key)
                .context("webgpu pipeline missing")?
                .clone()
        };
        render_pass.set_pipeline(&pipeline);
        render_pass.set_bind_group(0, &bind_group, &[]);
        render_pass.set_vertex_buffer(0, vertices.slice(..));
        render_pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
        render_pass.draw_indexed(0..QUAD_INDICES.len() as u32, 0, 0..1);
        drop(render_pass);
        *cleared = true;

        Ok(Some(frame_delay(layer)))
    }

    /// Load (or hot-reload) the shader source for one layer.
    fn load(&self, layer: &EffectLayer) -> anyhow::Result<()> {
        let path = resolve_shader_path(&layer.shader)?;
        let mtime = std::fs::metadata(&path)
            .and_then(|m| m.modified())
            .ok();
        let mut shaders = self.shaders.borrow_mut();
        let entry = shaders.entry(layer.shader.clone()).or_default();
        if !entry.loaded || entry.mtime != mtime {
            let source = std::fs::read_to_string(&path)
                .with_context(|| format!("reading effect shader {}", path.display()))?;
            entry.mtime = mtime;
            entry.loaded = true;
            entry.source = source;
            entry.combined = format!("{BUNDLED_VERTEX_WGSL}\n{}", entry.source);
            entry.glium_program = None;
            entry.webgpu_pipelines.clear();
            entry.error = None;
        }
        Ok(())
    }

    /// Log an error, but only when it differs from the previously logged
    /// one for this layer, so that a persistently failing layer doesn't
    /// spam the log.
    fn report_error(&self, layer: &EffectLayer, err: &anyhow::Error) {
        let msg = format!("{err:#}");
        let mut shaders = self.shaders.borrow_mut();
        let entry = shaders.entry(layer.shader.clone()).or_default();
        if entry.error.as_deref() != Some(msg.as_str()) {
            log::error!("effect layer error ({}): {msg}", layer.shader);
            entry.error = Some(msg);
        }
    }

    /// The shared uniform bind group layout: one uniform buffer at
    /// binding 0, visible to the fragment stage.  Identical for every
    /// layer, so it is created once per device.
    fn webgpu_uniform_layout(
        &self,
        webgpu: &WebGpuState,
    ) -> anyhow::Result<wgpu::BindGroupLayout> {
        if self.webgpu_layout.borrow().is_none() {
            let layout = webgpu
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
                    label: Some("effect layer uniform bind group layout"),
                });
            *self.webgpu_layout.borrow_mut() = Some(layout);
        }
        Ok(self
            .webgpu_layout
            .borrow()
            .clone()
            .context("bind group layout missing")?)
    }

    fn create_glium_quad(gl: &Rc<glium::backend::Context>) -> anyhow::Result<GliumQuad> {
        let vertices = glium::VertexBuffer::dynamic(gl, &QUAD_VERTICES)
            .context("effect layer: vertex buffer")?;
        let indices = glium::IndexBuffer::new(
            gl,
            glium::index::PrimitiveType::TrianglesList,
            &QUAD_INDICES,
        )
        .context("effect layer: index buffer")?;
        Ok(GliumQuad { vertices, indices })
    }

    fn create_webgpu_quad(
        webgpu: &WebGpuState,
    ) -> anyhow::Result<(wgpu::Buffer, wgpu::Buffer)> {
        let vertices = webgpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("effect layer vertices"),
                contents: bytemuck::cast_slice(&QUAD_VERTICES),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let indices = webgpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("effect layer indices"),
                contents: bytemuck::cast_slice(&QUAD_INDICES),
                usage: wgpu::BufferUsages::INDEX,
            });
        Ok((vertices, indices))
    }
}

/// Resolve the `shader` config string to a filesystem path.  Absolute
/// paths are used as-is; relative paths are resolved against the
/// wezterm config directories.
fn resolve_shader_path(shader: &str) -> anyhow::Result<PathBuf> {
    let path = Path::new(shader);
    if path.is_absolute() {
        return Ok(path.to_path_buf());
    }
    for dir in config::CONFIG_DIRS.iter() {
        let candidate = dir.join(path);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    anyhow::bail!("effect layer shader not found: {shader}");
}

/// Parse, validate, and transpile the combined WGSL source (bundled
/// vertex stage + user fragment shader) into a glium program, trying a
/// range of GLSL versions so the effect works wherever the glyph
/// shaders do.
fn compile_glium_program(
    gl: &Rc<glium::backend::Context>,
    combined: &str,
) -> anyhow::Result<glium::Program> {
    let module = naga::front::wgsl::parse_str(combined).context("parsing effect shader WGSL")?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .context("validating effect shader WGSL")?;

    let mut errors = vec![];
    for version in [
        glsl_out::Version::Desktop(330),
        glsl_out::Version::Embedded {
            version: 320,
            is_webgl: false,
        },
        glsl_out::Version::Embedded {
            version: 310,
            is_webgl: false,
        },
        glsl_out::Version::Embedded {
            version: 300,
            is_webgl: false,
        },
    ] {
        match transpile_glium(gl, &module, &info, version) {
            Ok(program) => return Ok(program),
            Err(err) => errors.push(format!("GLSL {version}: {err:#}")),
        }
    }
    anyhow::bail!(
        "failed to compile effect layer shaders:\n{}",
        errors.join("\n")
    )
}

fn transpile_glium(
    gl: &Rc<glium::backend::Context>,
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
    version: glsl_out::Version,
) -> anyhow::Result<glium::Program> {
    // The bundled vertex stage already emits GL clip-space coordinates,
    // so naga must not adjust the coordinate space (its default would
    // flip the quad vertically).
    let options = glsl_out::Options {
        version,
        writer_flags: glsl_out::WriterFlags::empty(),
        ..Default::default()
    };
    let vertex_shader = write_glsl(module, info, &options, "vs_main", naga::ShaderStage::Vertex)?;
    let fragment_shader =
        write_glsl(module, info, &options, "fs_main", naga::ShaderStage::Fragment)?;
    // naga emits the effect uniforms as a std140 uniform block, but
    // glium binds uniforms by name; flatten the block into plain
    // uniforms matching the fixed contract.
    let fragment_shader = flatten_uniforms(&fragment_shader);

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
    Ok(glium::Program::new(gl, source)?)
}

fn write_glsl(
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
    options: &glsl_out::Options,
    entry_point: &str,
    stage: naga::ShaderStage,
) -> anyhow::Result<String> {
    let pipeline_options = glsl_out::PipelineOptions {
        shader_stage: stage,
        entry_point: entry_point.to_string(),
        multiview: None,
    };
    let mut out = String::new();
    let mut writer = glsl_out::Writer::new(
        &mut out,
        module,
        info,
        options,
        &pipeline_options,
        naga::proc::BoundsCheckPolicies::default(),
    )?;
    writer.write()?;
    Ok(out)
}

/// naga emits the effect's uniform resource as a std140 uniform block
/// (`uniform EffectUniforms_block_0Fragment { EffectUniforms _group_0_binding_0_fs; };`),
/// but glium binds uniforms by name.  Rewrite the block into plain
/// uniform declarations matching the fixed effect contract, and strip
/// the block instance prefix from member accesses.
fn flatten_uniforms(glsl: &str) -> String {
    const BARE_UNIFORMS: &str = "\
uniform vec2 resolution;
uniform vec2 cell_size;
uniform vec4 tint;
uniform vec4 color_b;
uniform vec4 color_c;
uniform vec4 params;
";
    let mut out = String::with_capacity(glsl.len() + 128);
    let mut instance: Option<String> = None;
    for line in glsl.lines() {
        let trimmed = line.trim();
        if instance.is_none()
            && trimmed.starts_with("uniform ")
            && trimmed.contains("_block_")
            && trimmed.ends_with("};")
        {
            // uniform EffectUniforms_block_0Fragment { EffectUniforms _group_0_binding_0_fs; };
            if let Some(open) = trimmed.find('{') {
                if let Some(close) = trimmed.rfind('}') {
                    let inner = &trimmed[open + 1..close];
                    let mut parts = inner.split_whitespace();
                    let _struct_name = parts.next();
                    if let Some(name) = parts.next() {
                        let name = name.trim_end_matches(';');
                        instance = Some(name.to_string());
                        out.push_str(BARE_UNIFORMS);
                        continue;
                    }
                }
            }
        }
        out.push_str(line);
        out.push('\n');
    }
    match instance {
        Some(name) => out.replace(&format!("{name}."), ""),
        None => out.to_string(),
    }
}

fn wgpu_blend(mode: EffectBlendMode) -> wgpu::BlendState {
    match mode {
        EffectBlendMode::Alpha => wgpu::BlendState::ALPHA_BLENDING,
        EffectBlendMode::Additive => wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        },
        EffectBlendMode::PremultipliedAlpha => wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
    }
}

fn glium_blend(mode: EffectBlendMode) -> glium::Blend {
    let (src, dst) = match mode {
        EffectBlendMode::Alpha => (
            glium::LinearBlendingFactor::SourceAlpha,
            glium::LinearBlendingFactor::OneMinusSourceAlpha,
        ),
        EffectBlendMode::Additive => (
            glium::LinearBlendingFactor::SourceAlpha,
            glium::LinearBlendingFactor::One,
        ),
        EffectBlendMode::PremultipliedAlpha => (
            glium::LinearBlendingFactor::One,
            glium::LinearBlendingFactor::OneMinusSourceAlpha,
        ),
    };
    glium::Blend {
        color: glium::BlendingFunction::Addition {
            source: src,
            destination: dst,
        },
        alpha: glium::BlendingFunction::Addition {
            source: src,
            destination: dst,
        },
        constant_value: (0.0, 0.0, 0.0, 0.0),
    }
}

fn create_webgpu_pipeline(
    webgpu: &WebGpuState,
    combined: &str,
    blend: EffectBlendMode,
    format: wgpu::TextureFormat,
    layout: &wgpu::BindGroupLayout,
) -> anyhow::Result<wgpu::RenderPipeline> {
    let shader = webgpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("effect layer"),
        source: wgpu::ShaderSource::Wgsl(combined.into()),
    });
    let pipeline_layout = webgpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("effect layer pipeline layout"),
        bind_group_layouts: &[layout],
        push_constant_ranges: &[],
    });
    let pipeline = webgpu
        .device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("effect layer render pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[EFFECT_VERTEX_DESC],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu_blend(blend)),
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
    Ok(pipeline)
}

fn effect_uniforms(layer: &EffectLayer, info: &FrameInfo) -> EffectUniforms {
    EffectUniforms {
        resolution: [info.pixel_width as f32, info.pixel_height as f32],
        cell_size: [info.cell_width.max(1.0), info.cell_height.max(1.0)],
        tint: info.accent_colors[0],
        color_b: info.accent_colors[1],
        color_c: info.accent_colors[2],
        params: [
            // Wrap the time to one hour so that float precision in the
            // shaders remains meaningful; the pattern jumps once per
            // hour, which is imperceptible in practice.
            (info.elapsed_ms % 3_600_000) as f32 / 1000.0,
            layer.opacity.clamp(0.0, 1.0),
            0.0,
            0.0,
        ],
    }
}

fn frame_delay(layer: &EffectLayer) -> Duration {
    let fps = layer.fps.clamp(1, 60);
    Duration::from_millis(1000 / fps as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every bundled example must parse, validate, and transpile when
    /// combined with the bundled vertex stage.
    #[test]
    fn bundled_examples_compile() {
        for source in [
            include_str!("../../../assets/effects/aurora.wgsl"),
            include_str!("../../../assets/effects/matrix.wgsl"),
            include_str!("../../../assets/effects/liquid.wgsl"),
        ] {
            let combined = format!("{BUNDLED_VERTEX_WGSL}\n{source}");
            let module = naga::front::wgsl::parse_str(&combined).expect("parse");
            let info = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .expect("validate");

            let options = glsl_out::Options {
                version: glsl_out::Version::Desktop(330),
                writer_flags: glsl_out::WriterFlags::empty(),
                ..Default::default()
            };
            let vertex =
                write_glsl(&module, &info, &options, "vs_main", naga::ShaderStage::Vertex)
                    .expect("vertex glsl");
            let fragment = flatten_uniforms(
                &write_glsl(&module, &info, &options, "fs_main", naga::ShaderStage::Fragment)
                    .expect("fragment glsl"),
            );

            // The flatten step must have removed the uniform block and
            // left plain uniforms behind.
            assert!(!fragment.contains("_block_"));
            assert!(fragment.contains("uniform vec2 resolution;"));
            // Vertex and fragment stages must agree on the varying name.
            assert!(vertex.contains("_vs2fs_location0"));
            assert!(fragment.contains("_vs2fs_location0"));
        }
    }

    #[test]
    fn flattens_uniform_block() {
        let glsl = "\
#version 330 core
struct EffectUniforms {
    vec2 resolution;
};
uniform EffectUniforms_block_0Fragment { EffectUniforms _group_0_binding_0_fs; };

void main() {
    float t = _group_0_binding_0_fs.resolution.x;
}
";
        let flat = flatten_uniforms(glsl);
        assert!(!flat.contains("_block_"));
        assert!(!flat.contains("_group_0_binding_0_fs"));
        assert!(flat.contains("uniform vec2 resolution;"));
        assert!(flat.contains("float t = resolution.x;"));
    }
}