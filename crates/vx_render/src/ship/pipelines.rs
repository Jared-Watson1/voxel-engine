//! The bind group layouts and pipelines of `ship.wgsl`.

use std::borrow::Cow;

use crate::{
    DEPTH_COMPARE, DEPTH_FORMAT, GBUFFER_ALBEDO_FORMAT, GBUFFER_NORMAL_FORMAT, HDR_FORMAT,
    SHADOW_FORMAT,
};

use super::ShadowViewEntry;
use super::panel::PANEL_VIEW_FORMAT;

pub(super) fn buffer_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

pub(super) fn texture_entry(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

/// Layouts of the groups of `ship.wgsl`. Group 2 differs by pass and takes its own bindings of
/// the one group in the shader.
pub(super) struct Layouts {
    /// Group 0: the frame uniform and the parts.
    pub frame: wgpu::BindGroupLayout,
    /// Group 1: a mesh's vertices and light map.
    pub mesh: wgpu::BindGroupLayout,
    /// Group 2 of the light pass.
    pub light: wgpu::BindGroupLayout,
    /// Group 2 of the shadow passes, at a dynamic offset.
    pub shadow_view: wgpu::BindGroupLayout,
    /// Group 2 of the instrument texture's mips.
    pub halve: wgpu::BindGroupLayout,
}

impl Layouts {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        use wgpu::ShaderStages as S;
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty,
            count: None,
        };
        let uniform = |dynamic, size: usize| wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: wgpu::BufferSize::new(size as u64),
        };
        let texture = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let sampler = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);
        let storage = crate::lighting::read_only_storage();
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        Self {
            frame: layout(
                "ship frame",
                &[
                    entry(
                        0,
                        S::VERTEX_FRAGMENT,
                        uniform(false, size_of::<crate::FrameUniform>()),
                    ),
                    entry(1, S::VERTEX, storage),
                ],
            ),
            mesh: layout(
                "ship mesh",
                &[
                    entry(0, S::VERTEX, storage),
                    entry(1, S::FRAGMENT, texture),
                    entry(2, S::FRAGMENT, texture),
                    entry(3, S::FRAGMENT, texture),
                    entry(4, S::FRAGMENT, sampler),
                ],
            ),
            light: layout(
                "ship light",
                &[
                    entry(0, S::FRAGMENT, storage),
                    entry(1, S::FRAGMENT, storage),
                    entry(2, S::FRAGMENT, texture),
                    entry(3, S::FRAGMENT, sampler),
                ],
            ),
            shadow_view: layout(
                "ship shadow view",
                &[entry(
                    4,
                    S::VERTEX,
                    uniform(true, size_of::<ShadowViewEntry>()),
                )],
            ),
            halve: layout(
                "ship panel mips",
                &[
                    entry(2, S::FRAGMENT, texture),
                    entry(3, S::FRAGMENT, sampler),
                ],
            ),
        }
    }
}

pub(super) struct Pipelines {
    pub gbuffer: wgpu::RenderPipeline,
    pub light: wgpu::RenderPipeline,
    /// Marks the screens in the alpha of the image.
    pub mark: wgpu::RenderPipeline,
    /// The outsides of the panes.
    pub glass: wgpu::RenderPipeline,
    /// The insides of the panes: first into the alpha, then from the alpha into the colour.
    pub pane: [wgpu::RenderPipeline; 2],
    pub shadow: wgpu::RenderPipeline,
    pub halve: wgpu::RenderPipeline,
}

/// What sets one pipeline of `ship.wgsl` apart.
struct Kind<'a> {
    label: &'a str,
    group2: Option<&'a wgpu::BindGroupLayout>,
    vertex: &'a str,
    fragment: Option<&'a str>,
    targets: &'a [(wgpu::TextureFormat, Option<wgpu::BlendState>)],
    /// Format, compare function and whether the pass writes it; `None` for a cover without depth.
    depth: Option<(wgpu::TextureFormat, wgpu::CompareFunction, bool)>,
}

impl Pipelines {
    /// Builds every pipeline inside one validation scope.
    pub(super) fn new(
        device: &wgpu::Device,
        layouts: &Layouts,
        source: &str,
    ) -> Result<Self, String> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ship.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
        });
        let make = |kind: Kind| {
            let meshes = kind.depth.is_some();
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(kind.label),
                bind_group_layouts: &[
                    meshes.then_some(&layouts.frame),
                    meshes.then_some(&layouts.mesh),
                    kind.group2,
                ],
                immediate_size: 0,
            });
            let targets: Vec<_> = kind
                .targets
                .iter()
                .map(|&(format, blend)| {
                    Some(wgpu::ColorTargetState {
                        format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })
                })
                .collect();
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(kind.label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(kind.vertex),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: meshes.then_some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: kind
                    .depth
                    .map(|(format, compare, write)| wgpu::DepthStencilState {
                        format,
                        depth_write_enabled: Some(write),
                        depth_compare: Some(compare),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                multisample: Default::default(),
                fragment: kind.fragment.map(|entry| wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        // The lighting leaves in alpha what the water and the air let through (`fs_main`).
        let blend = |src_factor, dst_factor| wgpu::BlendComponent {
            src_factor,
            dst_factor,
            operation: wgpu::BlendOperation::Add,
        };
        use wgpu::BlendFactor as F;
        // Sets the alpha and multiplies the colour by `keep`.
        let alpha_blend = |keep| {
            [(
                HDR_FORMAT,
                Some(wgpu::BlendState {
                    color: blend(F::Zero, keep),
                    alpha: blend(F::One, F::Zero),
                }),
            )]
        };
        let into_alpha = |label, fragment, keep, compare| {
            make(Kind {
                label,
                group2: Some(&layouts.light),
                vertex: "vs_main",
                fragment: Some(fragment),
                targets: &alpha_blend(keep),
                depth: Some((DEPTH_FORMAT, compare, false)),
            })
        };
        let pipelines = Self {
            gbuffer: make(Kind {
                label: "ship gbuffer",
                group2: None,
                vertex: "vs_main",
                fragment: Some("fs_gbuffer"),
                targets: &[(GBUFFER_ALBEDO_FORMAT, None), (GBUFFER_NORMAL_FORMAT, None)],
                depth: Some((DEPTH_FORMAT, DEPTH_COMPARE, true)),
            }),
            light: make(Kind {
                label: "ship light",
                group2: Some(&layouts.light),
                vertex: "vs_main",
                fragment: Some("fs_light"),
                targets: &[(
                    HDR_FORMAT,
                    Some(wgpu::BlendState {
                        color: blend(F::DstAlpha, F::One),
                        alpha: blend(F::One, F::Zero),
                    }),
                )],
                depth: Some((DEPTH_FORMAT, wgpu::CompareFunction::Equal, false)),
            }),
            mark: into_alpha(
                "ship screen mark",
                "fs_mark",
                F::One,
                wgpu::CompareFunction::Equal,
            ),
            pane: [
                into_alpha("ship pane", "fs_pane", F::One, DEPTH_COMPARE),
                into_alpha("ship pane shade", "fs_darken", F::DstAlpha, DEPTH_COMPARE),
            ],
            glass: make(Kind {
                label: "ship glass",
                group2: Some(&layouts.light),
                vertex: "vs_main",
                fragment: Some("fs_glass"),
                targets: &[(
                    HDR_FORMAT,
                    Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                )],
                depth: Some((DEPTH_FORMAT, DEPTH_COMPARE, false)),
            }),
            shadow: make(Kind {
                label: "ship shadow",
                group2: Some(&layouts.shadow_view),
                vertex: "vs_shadow",
                fragment: None,
                targets: &[],
                depth: Some((SHADOW_FORMAT, wgpu::CompareFunction::LessEqual, true)),
            }),
            halve: make(Kind {
                label: "ship panel mips",
                group2: Some(&layouts.halve),
                vertex: "vs_cover",
                fragment: Some("fs_halve"),
                targets: &[(PANEL_VIEW_FORMAT, None)],
                depth: None,
            }),
        };
        // wgpu-core resolves error scopes synchronously on native, so this returns immediately.
        match pollster::block_on(scope.pop()) {
            None => Ok(pipelines),
            Some(error) => Err(error.to_string()),
        }
    }
}
