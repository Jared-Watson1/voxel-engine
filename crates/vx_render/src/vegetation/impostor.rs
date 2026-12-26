//! Octahedral impostors of the trees (M4.8 V, amends D59): the atlas baked on the GPU from the
//! tree models when the models are set, and the pipelines that draw it (`impostor_bake.wgsl`,
//! `impostor.wgsl`).
//!
//! The atlas is two 2D array textures with one layer per tree model: premultiplied albedo with
//! the coverage (`Rgba8Unorm` written as sRGB by the bake and sampled through an sRGB view), and
//! the premultiplied model space normal with the depth along the view (`Rgba8Unorm`). Each layer
//! is a grid of [`IMPOSTOR_FRAMES`] by [`IMPOSTOR_FRAMES`] orthographic views over the upper
//! hemisphere (hemi-octahedral), each [`frame_px`] texels square with its mips down to 4 texels.
//! The bake renders each model's full detail level into a supersampled target per view, then a
//! compute pass halves it into the first level and each level into the next, weighting by the
//! coverage. The whole bake is a few command buffers recorded on the main thread when the models
//! arrive (about a thousand small draws); the main thread waits for nothing (D9).

use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};

use crate::{
    DEPTH_COMPARE, DEPTH_FORMAT, GBUFFER_ALBEDO_FORMAT, GBUFFER_NORMAL_FORMAT, SHADOW_FORMAT,
};

/// Built in copy of `assets/shaders/impostor.wgsl`; the engine replaces it on hot reload.
pub(crate) const IMPOSTOR_WGSL: &str = include_str!("../../../../assets/shaders/impostor.wgsl");
/// Built in copy of `assets/shaders/impostor_bake.wgsl`; the bake runs once per model set, so it
/// has no hot reload.
pub(crate) const IMPOSTOR_BAKE_WGSL: &str =
    include_str!("../../../../assets/shaders/impostor_bake.wgsl");

/// Views per side of the hemi-octahedral grid (`FRAMES` in both impostor shaders).
pub(crate) const IMPOSTOR_FRAMES: u32 = 8;
/// The bake renders each view at this many texels per atlas texel of the first level.
const SUPERSAMPLE: u32 = 2;
/// Edge of the smallest mip of a view, texels.
const SMALLEST_FRAME_PX: u32 = 4;
/// Candidate view sizes in texels, largest first; [`frame_px`] takes the first within the budget.
const FRAME_PX: [u32; 4] = [64, 48, 32, 16];
/// Byte distance of the dynamic uniform entries.
const ENTRY_STRIDE: u64 = 256;
const ATLAS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const ATLAS_VIEW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const BAKE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Matches `struct Bake` in `impostor_bake.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
struct BakeEntry {
    model: u32,
    pad: [u32; 3],
}

/// Matches `struct Down` in `impostor_bake.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
struct DownEntry {
    from_atlas: u32,
    pad: [u32; 3],
}

/// Matches `struct Impostors` in `impostor.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct ImpostorUniform {
    /// The crossfade band, the trees' range and the share of it over which impostors fade out.
    pub(crate) band: [f32; 4],
    /// The thinning: its start, the smallest share kept, the share of the kept share a tree
    /// fades over.
    pub(crate) thin: [f32; 4],
}

/// Matches `struct ImpostorView` in `impostor.wgsl`, one per view at [`ENTRY_STRIDE`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub(crate) struct ImpostorViewEntry {
    pub(crate) first: u32,
    pub(crate) pad: [u32; 3],
}

/// Mip levels of a view of `px` texels: down to [`SMALLEST_FRAME_PX`].
fn mips(px: u32) -> u32 {
    (px / SMALLEST_FRAME_PX).max(1).ilog2() + 1
}

/// GPU bytes of an atlas of `layers` models at `px` texels per view, every mip included.
pub(crate) fn atlas_bytes(layers: usize, px: u32) -> usize {
    let edge = (IMPOSTOR_FRAMES * px) as usize;
    let mut texels = 0;
    for m in 0..mips(px) {
        texels += (edge >> m) * (edge >> m);
    }
    2 * 4 * texels * layers
}

/// The view size of an atlas of `layers` models: the largest of [`FRAME_PX`] whose atlas stays
/// within `Budgets::GPU_IMPOSTOR_BYTES`.
pub(crate) fn frame_px(layers: usize) -> u32 {
    FRAME_PX
        .into_iter()
        .find(|&px| atlas_bytes(layers, px) <= vx_core::Budgets::GPU_IMPOSTOR_BYTES)
        .unwrap_or(FRAME_PX[FRAME_PX.len() - 1])
}

/// The baked atlas.
pub(crate) struct Atlas {
    _albedo: wgpu::Texture,
    _normal: wgpu::Texture,
    pub(crate) albedo_view: wgpu::TextureView,
    pub(crate) normal_view: wgpu::TextureView,
    pub(crate) sampler: wgpu::Sampler,
    pub(crate) bytes: usize,
}

/// The model pools the bake draws from.
pub(crate) struct BakeSource<'a> {
    pub(crate) vertices: &'a wgpu::Buffer,
    pub(crate) indices: &'a wgpu::Buffer,
    pub(crate) models: &'a wgpu::Buffer,
    /// Per atlas layer: the model index and its full detail draw (first index, index count,
    /// base vertex).
    pub(crate) layers: &'a [(u32, u32, u32, i32)],
}

fn layout_entry(binding: u32, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
        ty,
        count: None,
    }
}

/// An entry the downsample alone reads: storage textures are not writable from a vertex stage
/// without a native feature.
fn compute_entry(binding: u32, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        visibility: wgpu::ShaderStages::COMPUTE,
        ..layout_entry(binding, ty)
    }
}

fn storage(read_only: bool) -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

fn uniform(dynamic: bool, size: u64) -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Uniform,
        has_dynamic_offset: dynamic,
        min_binding_size: wgpu::BufferSize::new(size),
    }
}

fn float_texture(dimension: wgpu::TextureViewDimension) -> wgpu::BindingType {
    wgpu::BindingType::Texture {
        sample_type: wgpu::TextureSampleType::Float { filterable: true },
        view_dimension: dimension,
        multisampled: false,
    }
}

fn storage_texture() -> wgpu::BindingType {
    wgpu::BindingType::StorageTexture {
        access: wgpu::StorageTextureAccess::WriteOnly,
        format: ATLAS_FORMAT,
        view_dimension: wgpu::TextureViewDimension::D2,
    }
}

fn buffer_entry(
    binding: u32,
    buffer: &wgpu::Buffer,
    size: Option<u64>,
) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer,
            offset: 0,
            size: size.and_then(wgpu::BufferSize::new),
        }),
    }
}

fn view_entry(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

#[allow(clippy::too_many_arguments)]
fn texture(
    device: &wgpu::Device,
    label: &str,
    edge: u32,
    layers: u32,
    mip_level_count: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
    view_formats: &[wgpu::TextureFormat],
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: edge,
            height: edge,
            depth_or_array_layers: layers,
        },
        mip_level_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats,
    })
}

/// One 2D view of mip `mip` of layer `layer` of `texture`.
fn level_view(texture: &wgpu::Texture, layer: u32, mip: u32) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("impostor level"),
        format: Some(ATLAS_FORMAT),
        dimension: Some(wgpu::TextureViewDimension::D2),
        base_mip_level: mip,
        mip_level_count: Some(1),
        base_array_layer: layer,
        array_layer_count: Some(1),
        ..Default::default()
    })
}

/// Bakes the atlas of `source.layers` from `bake_source` (`impostor_bake.wgsl`); `None` without
/// layers. Errors leave nothing behind (the caller keeps drawing models only).
pub(crate) fn bake(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bake_source: &str,
    source: &BakeSource,
) -> Result<Option<Atlas>, String> {
    profiling::scope!("impostor bake");
    let layers = source.layers.len() as u32;
    if layers == 0 {
        return Ok(None);
    }
    let px = frame_px(layers as usize);
    let edge = IMPOSTOR_FRAMES * px;
    let mip_count = mips(px);
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("impostor_bake.wgsl"),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(bake_source)),
    });
    let bake_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("impostor bake"),
        entries: &[
            layout_entry(0, storage(true)),
            layout_entry(1, storage(true)),
            layout_entry(2, uniform(true, size_of::<BakeEntry>() as u64)),
        ],
    });
    let down_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("impostor downsample"),
        entries: &[
            compute_entry(3, float_texture(wgpu::TextureViewDimension::D2)),
            compute_entry(4, float_texture(wgpu::TextureViewDimension::D2)),
            compute_entry(5, storage_texture()),
            compute_entry(6, storage_texture()),
        ],
    });
    let down_uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("impostor downsample uniform"),
        entries: &[compute_entry(
            0,
            uniform(true, size_of::<DownEntry>() as u64),
        )],
    });
    let bake_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("impostor bake"),
        layout: Some(
            &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("impostor bake"),
                bind_group_layouts: &[Some(&bake_layout)],
                immediate_size: 0,
            }),
        ),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_bake"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_bake"),
            compilation_options: Default::default(),
            targets: &[Some(BAKE_FORMAT.into()), Some(BAKE_FORMAT.into())],
        }),
        multiview_mask: None,
        cache: None,
    });
    let down_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("impostor downsample"),
        layout: Some(
            &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("impostor downsample"),
                bind_group_layouts: &[Some(&down_layout), Some(&down_uniform_layout)],
                immediate_size: 0,
            }),
        ),
        module: &module,
        entry_point: Some("downsample"),
        compilation_options: Default::default(),
        cache: None,
    });
    let atlas_usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING;
    let albedo = texture(
        device,
        "impostor albedo",
        edge,
        layers,
        mip_count,
        ATLAS_FORMAT,
        atlas_usage,
        &[ATLAS_VIEW_FORMAT],
    );
    let normal = texture(
        device,
        "impostor normal",
        edge,
        layers,
        mip_count,
        ATLAS_FORMAT,
        atlas_usage,
        &[],
    );
    let bake_usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
    let bake_edge = edge * SUPERSAMPLE;
    let bake_albedo = texture(
        device,
        "impostor bake albedo",
        bake_edge,
        1,
        1,
        BAKE_FORMAT,
        bake_usage,
        &[],
    );
    let bake_normal = texture(
        device,
        "impostor bake normal",
        bake_edge,
        1,
        1,
        BAKE_FORMAT,
        bake_usage,
        &[],
    );
    let bake_depth = texture(
        device,
        "impostor bake depth",
        bake_edge,
        1,
        1,
        wgpu::TextureFormat::Depth32Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT,
        &[],
    );
    let bake_albedo_view = bake_albedo.create_view(&Default::default());
    let bake_normal_view = bake_normal.create_view(&Default::default());
    let bake_depth_view = bake_depth.create_view(&Default::default());
    // Per layer the bake's model entry; the downsample's two source kinds.
    let mut entries = vec![0u8; layers as usize * ENTRY_STRIDE as usize];
    for (k, layer) in source.layers.iter().enumerate() {
        let e = BakeEntry {
            model: layer.0,
            pad: [0; 3],
        };
        let at = k * ENTRY_STRIDE as usize;
        entries[at..at + size_of::<BakeEntry>()].copy_from_slice(bytemuck::bytes_of(&e));
    }
    let bake_entries = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("impostor bake entries"),
        size: entries.len() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&bake_entries, 0, &entries);
    let mut down = vec![0u8; 2 * ENTRY_STRIDE as usize];
    down[ENTRY_STRIDE as usize..ENTRY_STRIDE as usize + 4].copy_from_slice(&1u32.to_le_bytes());
    let down_entries = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("impostor downsample entries"),
        size: down.len() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&down_entries, 0, &down);
    let bake_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("impostor bake"),
        layout: &bake_layout,
        entries: &[
            buffer_entry(0, source.vertices, None),
            buffer_entry(1, source.models, None),
            buffer_entry(2, &bake_entries, Some(size_of::<BakeEntry>() as u64)),
        ],
    });
    let down_uniform_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("impostor downsample uniform"),
        layout: &down_uniform_layout,
        entries: &[buffer_entry(
            0,
            &down_entries,
            Some(size_of::<DownEntry>() as u64),
        )],
    });
    let down_group = |src_a: &wgpu::TextureView,
                      src_n: &wgpu::TextureView,
                      dst_a: &wgpu::TextureView,
                      dst_n: &wgpu::TextureView| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("impostor downsample"),
            layout: &down_layout,
            entries: &[
                view_entry(3, src_a),
                view_entry(4, src_n),
                view_entry(5, dst_a),
                view_entry(6, dst_n),
            ],
        })
    };
    let tile = px * SUPERSAMPLE;
    for (k, &(_, first_index, index_count, base_vertex)) in source.layers.iter().enumerate() {
        let layer = k as u32;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("impostor bake"),
        });
        {
            let clear = wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("impostor bake"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &bake_albedo_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: clear,
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &bake_normal_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: clear,
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &bake_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&bake_pipeline);
            pass.set_bind_group(0, &bake_group, &[(u64::from(layer) * ENTRY_STRIDE) as u32]);
            pass.set_index_buffer(source.indices.slice(..), wgpu::IndexFormat::Uint32);
            for frame in 0..IMPOSTOR_FRAMES * IMPOSTOR_FRAMES {
                let (i, j) = (frame % IMPOSTOR_FRAMES, frame / IMPOSTOR_FRAMES);
                pass.set_viewport(
                    (i * tile) as f32,
                    (j * tile) as f32,
                    tile as f32,
                    tile as f32,
                    0.0,
                    1.0,
                );
                pass.draw_indexed(
                    first_index..first_index + index_count,
                    base_vertex,
                    frame..frame + 1,
                );
            }
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("impostor downsample"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&down_pipeline);
            for mip in 0..mip_count {
                let (src_a, src_n) = if mip == 0 {
                    (bake_albedo_view.clone(), bake_normal_view.clone())
                } else {
                    (
                        level_view(&albedo, layer, mip - 1),
                        level_view(&normal, layer, mip - 1),
                    )
                };
                let group = down_group(
                    &src_a,
                    &src_n,
                    &level_view(&albedo, layer, mip),
                    &level_view(&normal, layer, mip),
                );
                pass.set_bind_group(0, &group, &[]);
                let from_atlas = u64::from(mip > 0);
                pass.set_bind_group(
                    1,
                    &down_uniform_group,
                    &[(from_atlas * ENTRY_STRIDE) as u32],
                );
                let size = edge >> mip;
                pass.dispatch_workgroups(size.div_ceil(8), size.div_ceil(8), 1);
            }
        }
        queue.submit([encoder.finish()]);
    }
    if let Some(error) = pollster::block_on(scope.pop()) {
        return Err(error.to_string());
    }
    let albedo_view = albedo.create_view(&wgpu::TextureViewDescriptor {
        label: Some("impostor albedo"),
        format: Some(ATLAS_VIEW_FORMAT),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        usage: Some(wgpu::TextureUsages::TEXTURE_BINDING),
        ..Default::default()
    });
    let normal_view = normal.create_view(&wgpu::TextureViewDescriptor {
        label: Some("impostor normal"),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        usage: Some(wgpu::TextureUsages::TEXTURE_BINDING),
        ..Default::default()
    });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("impostor"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    });
    Ok(Some(Atlas {
        _albedo: albedo,
        _normal: normal,
        albedo_view,
        normal_view,
        sampler,
        bytes: atlas_bytes(layers as usize, px),
    }))
}

/// The layout of the impostor draws' group 0: the frame, the impostor uniform, the impostor list,
/// the models, the atlas and its sampler.
pub(crate) fn draw_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("impostor draw"),
        entries: &[
            layout_entry(0, uniform(false, 0).with_no_min()),
            layout_entry(1, uniform(false, 0).with_no_min()),
            layout_entry(2, storage(true)),
            layout_entry(3, storage(true)),
            layout_entry(4, float_texture(wgpu::TextureViewDimension::D2Array)),
            layout_entry(5, float_texture(wgpu::TextureViewDimension::D2Array)),
            layout_entry(
                6,
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            ),
        ],
    })
}

/// The layout of the impostor draws' group 1: the view's region, at a dynamic offset.
pub(crate) fn view_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("impostor view"),
        entries: &[layout_entry(
            0,
            uniform(true, size_of::<ImpostorViewEntry>() as u64),
        )],
    })
}

/// Byte distance of the per view entries of the impostor draws.
pub(crate) const VIEW_STRIDE: u64 = ENTRY_STRIDE;

trait NoMin {
    fn with_no_min(self) -> Self;
}

impl NoMin for wgpu::BindingType {
    fn with_no_min(self) -> Self {
        match self {
            wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset,
                ..
            } => wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset,
                min_binding_size: None,
            },
            other => other,
        }
    }
}

/// The G-buffer pipeline of the impostors (per pixel depth, no face culling) and their shadow
/// pipeline (cut by the coverage, unclipped depth or pancaking as the cascades, D37).
pub(crate) fn build_draw(
    device: &wgpu::Device,
    draw_layout: &wgpu::BindGroupLayout,
    view_layout: &wgpu::BindGroupLayout,
    shadow_layout: &wgpu::BindGroupLayout,
    source: &str,
    unclipped: bool,
) -> Result<(wgpu::RenderPipeline, wgpu::RenderPipeline), String> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("impostor.wgsl"),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
    });
    let gbuffer_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("impostor gbuffer"),
        bind_group_layouts: &[Some(draw_layout), Some(view_layout)],
        immediate_size: 0,
    });
    let gbuffer = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("impostor gbuffer"),
        layout: Some(&gbuffer_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(DEPTH_COMPARE),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[
                Some(GBUFFER_ALBEDO_FORMAT.into()),
                Some(GBUFFER_NORMAL_FORMAT.into()),
            ],
        }),
        multiview_mask: None,
        cache: None,
    });
    let shadow_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("impostor shadow"),
        bind_group_layouts: &[Some(draw_layout), Some(view_layout), Some(shadow_layout)],
        immediate_size: 0,
    });
    let constants = [("PANCAKE", if unclipped { 0.0 } else { 1.0 })];
    let shadow = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("impostor shadow"),
        layout: Some(&shadow_pipeline_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_shadow"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &constants,
                ..Default::default()
            },
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            cull_mode: None,
            unclipped_depth: unclipped,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: SHADOW_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_shadow"),
            compilation_options: Default::default(),
            targets: &[],
        }),
        multiview_mask: None,
        cache: None,
    });
    match pollster::block_on(scope.pop()) {
        None => Ok((gbuffer, shadow)),
        Some(error) => Err(error.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_atlas_fits_its_budget_for_every_model_count() {
        assert_eq!(mips(64), 5);
        assert_eq!(mips(16), 3);
        // The design default world: 4 tree species, 3 variants.
        assert_eq!(frame_px(12), 64);
        for layers in 1..=32 {
            let px = frame_px(layers);
            assert!(
                atlas_bytes(layers, px) <= vx_core::Budgets::GPU_IMPOSTOR_BYTES,
                "{layers} layers at {px}"
            );
        }
    }
}
