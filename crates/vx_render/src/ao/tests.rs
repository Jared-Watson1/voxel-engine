//! AO tests: the uniform layout, the reconstruction of view positions from reverse-Z depth, an
//! analytic G-buffer (planes and an inside corner written with `frag_depth`) through the AO
//! passes and a probe of `ao_at` at full resolution, the upsample across a depth edge, AO off,
//! hot reload, the memory, and through the renderer's own frame ([`crate::FramePasses`]) the pass
//! times at 1080p and preview images.

use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec2, Vec3, Vec4};
use vx_core::{Budgets, LightingParams, PackedVertex, Projection, VertexAttributes};

use super::*;
use crate::atmosphere::tests::{frame_input, headless_device, wgsl_struct_layout};
use crate::{
    ChunkPlacement, DEPTH_CLEAR, DEPTH_FORMAT, FramePasses, GBUFFER_ALBEDO_FORMAT,
    GBUFFER_NORMAL_FORMAT, GpuTimings, MeshUpload, TerrainPoolConfig,
};

#[test]
fn ao_uniform_layout_matches_the_wgsl() {
    let (size, offsets) = wgsl_struct_layout(AO_WGSL, "AoView");
    assert_eq!(size as usize, size_of::<AoUniform>());
    assert_eq!(
        offsets,
        [
            std::mem::offset_of!(AoUniform, axes),
            std::mem::offset_of!(AoUniform, size),
            std::mem::offset_of!(AoUniform, ndc_to_view),
            std::mem::offset_of!(AoUniform, params),
        ]
        .map(|o| o as u32)
    );
}

#[test]
fn the_lookup_skips_only_beyond_the_largest_fade() {
    let limit = format!(
        "const AO_FADE_LIMIT_M: f32 = {:.1};",
        LightingParams::AO_FADE_RANGE_M.end()
    );
    assert!(AO_SAMPLE_WGSL.contains(&limit), "{limit}");
}

/// A view matrix looking along `forward` with `up` as the vertical, as the engine builds it.
fn look(forward: Vec3, up: Vec3) -> Mat4 {
    let f = forward.normalize();
    let right = f.cross(up).normalize();
    Mat4::from_mat3(Mat3::from_cols(right, right.cross(f), -f).transpose())
}

/// The camera relative position of a point reconstructed from its pixel and its f32 reverse-Z
/// depth, as `ao.wgsl` does it, against the point itself: within 1 mm at 10 m and 1 m at 10 km,
/// at the engine's near plane (0.05 m) and the tests' (0.1 m), across the screen.
#[test]
fn view_positions_reconstruct_from_reverse_z_depth() {
    let size = (1920, 1080);
    for near_m in [0.05, 0.1] {
        let mut worst = [0.0_f32; 2];
        let projection = Projection {
            fov_y_rad: 60.0_f32.to_radians(),
            aspect: 1920.0 / 1080.0,
            near_m,
        };
        for forward in [Vec3::new(0.3, -0.2, -1.0), Vec3::new(-1.0, 0.4, 0.2)] {
            let view_proj = projection.matrix() * look(forward, Vec3::Y);
            let uniform = AoUniform::new(view_proj, size, 2.0, 150.0);
            assert_eq!(uniform.params[0], near_m);
            for (distance, tolerance) in [(10.0_f32, 1.0e-3_f32), (10_000.0, 1.0)] {
                for (sx, sy) in [(0.5, 0.5), (0.05, 0.1), (0.93, 0.8), (0.3, 0.97)] {
                    // A point on the ray through screen position (sx, sy), `distance` away.
                    let ndc = Vec2::new(2.0 * sx - 1.0, 1.0 - 2.0 * sy);
                    let far = view_proj.inverse() * Vec4::new(ndc.x, ndc.y, 0.5, 1.0);
                    let point = (far.truncate() / far.w).normalize() * distance;
                    let clip = view_proj * point.extend(1.0);
                    let depth = clip.z / clip.w;
                    let pixel = Vec2::new(
                        (clip.x / clip.w + 1.0) * 0.5 * size.0 as f32,
                        (1.0 - clip.y / clip.w) * 0.5 * size.1 as f32,
                    );
                    let error = (uniform.reconstruct(pixel, depth) - point).length();
                    worst[usize::from(distance > 100.0)] =
                        worst[usize::from(distance > 100.0)].max(error);
                    assert!(
                        error <= tolerance,
                        "near {near_m} m, {distance} m at ({sx}, {sy}): error {error} m"
                    );
                }
            }
        }
        eprintln!(
            "near {near_m} m: worst error {:.2e} m at 10 m, {:.2e} m at 10 km",
            worst[0], worst[1]
        );
    }
}

#[test]
fn a_matrix_without_a_perspective_occludes_nothing() {
    let u = AoUniform::new(Mat4::IDENTITY, (64, 64), 2.0, 150.0);
    assert!(u.params[3] <= 0.0 && u.params[2] < u.params[3]);
}

#[test]
fn ao_bytes_at_1080p() {
    // 960 x 540 texels: f32 depth with mips of 480 x 270, 240 x 135 and 120 x 67, three R8
    // targets and the Rg16Float target.
    let depth = (518_400 + 129_600 + 32_400 + 8_040) * 4;
    assert_eq!(ao_bytes((1920, 1080)), depth + 3 * 518_400 + 4 * 518_400);
    assert_eq!(ao_bytes((1920, 1080)), 6_382_560);
    assert!(ao_bytes((1920, 1080)) < Budgets::GPU_FRAME_RESOURCES_BYTES / 32);
    assert_eq!(half_size((1281, 721)), (641, 361));
}

const SCENE_WGSL: &str = r"
struct Scene {
    inv_view_proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    // Planes as (outward normal, w) with dot(n, p) = w, camera relative.
    plane0: vec4<f32>,
    plane1: vec4<f32>,
    // xy: target size. z: mode (0 plane0, 1 the union of the half spaces behind both planes, 2
    // plane0 left of the screen centre and plane1 right of it). w: unused.
    params: vec4<f32>,
};
@group(0) @binding(0) var<uniform> scene: Scene;

struct GBuffer {
    @location(0) albedo: vec4<f32>,
    @location(1) normal: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

fn hit(plane: vec4<f32>, dir: vec3<f32>) -> f32 {
    let d = dot(plane.xyz, dir);
    if d >= 0.0 {
        return 1.0e30;
    }
    return plane.w / d;
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> GBuffer {
    let uv = pos.xy / scene.params.xy;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let far = scene.inv_view_proj * vec4<f32>(ndc, 0.5, 1.0);
    let dir = normalize(far.xyz / far.w);
    let mode = u32(scene.params.z + 0.5);
    var t = hit(scene.plane0, dir);
    var n = scene.plane0.xyz;
    let t1 = hit(scene.plane1, dir);
    if (mode == 1u && t1 < t) || (mode == 2u && uv.x >= 0.5) {
        t = t1;
        n = scene.plane1.xyz;
    }
    var out: GBuffer;
    out.albedo = vec4<f32>(0.0);
    out.normal = vec4<f32>(0.0);
    out.depth = 0.0;
    if t >= 1.0e29 {
        return out;
    }
    let clip = scene.view_proj * vec4<f32>(t * dir, 1.0);
    out.albedo = vec4<f32>(0.3, 0.5, 0.2, 1.0);
    out.normal = vec4<f32>(n, 0.0);
    out.depth = clip.z / clip.w;
    return out;
}
";

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SceneUniform {
    inv_view_proj: [[f32; 4]; 4],
    view_proj: [[f32; 4]; 4],
    plane0: [f32; 4],
    plane1: [f32; 4],
    params: [f32; 4],
}

/// An analytic scene: planes `(outward normal, w)` with `dot(n, p) = w` relative to the camera.
#[derive(Debug, Clone, Copy)]
enum Shape {
    Plane(Vec4),
    /// The union of the solids behind two planes: an inside corner along their line.
    Corner(Vec4, Vec4),
    /// The first plane on the left half of the screen, the second on the right.
    Split(Vec4, Vec4),
}

impl Shape {
    fn uniform(self, view_proj: Mat4, (w, h): (u32, u32)) -> SceneUniform {
        let none = Vec4::new(0.0, 0.0, 1.0, 1.0e30);
        let (p0, p1, mode) = match self {
            Shape::Plane(p) => (p, none, 0.0),
            Shape::Corner(a, b) => (a, b, 1.0),
            Shape::Split(a, b) => (a, b, 2.0),
        };
        SceneUniform {
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            view_proj: view_proj.to_cols_array_2d(),
            plane0: p0.to_array(),
            plane1: p1.to_array(),
            params: [w as f32, h as f32, mode, 0.0],
        }
    }
}

/// The plane through `point` with outward unit normal `n`.
fn plane(n: Vec3, point: Vec3) -> Vec4 {
    let n = n.normalize();
    n.extend(n.dot(point))
}

const PROBE_WGSL: &str = r"
struct Probe {
    inv_view_proj: mat4x4<f32>,
    size: vec4<f32>,
};
@group(3) @binding(0) var<uniform> probe: Probe;
@group(3) @binding(1) var probe_depth: texture_depth_2d;
@group(3) @binding(2) var probe_normal: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

// x: `ao_at` at the pixel, -1 for the sky. y: the pixel's distance from the camera.
@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(pos.xy);
    let depth = textureLoad(probe_depth, coord, 0);
    if depth == 0.0 {
        return vec4<f32>(-1.0, 0.0, 0.0, 0.0);
    }
    let uv = pos.xy / probe.size.xy;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let p = probe.inv_view_proj * vec4<f32>(ndc, depth, 1.0);
    let distance = length(p.xyz / p.w);
    let n = normalize(textureLoad(probe_normal, coord, 0).xyz);
    return vec4<f32>(ao_at(coord, distance, n), distance, 0.0, 0.0);
}
";

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ProbeUniform {
    inv_view_proj: [[f32; 4]; 4],
    size: [f32; 4],
}

/// `ao_at` of `ao_sample.wgsl` at every full resolution pixel, as the lighting calls it.
struct Probe {
    uniform: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

impl Probe {
    fn new(device: &wgpu::Device) -> Self {
        use wgpu::ShaderStages as S;
        let texture = |binding, sample_type| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: S::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ao probe"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: S::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                texture(1, wgpu::TextureSampleType::Depth),
                texture(2, wgpu::TextureSampleType::Float { filterable: false }),
                // As the lighting's group 3 binding 3.
                texture(3, wgpu::TextureSampleType::Float { filterable: true }),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ao probe"),
            bind_group_layouts: &[None, None, None, Some(&layout)],
            immediate_size: 0,
        });
        let source = format!("{AO_SAMPLE_WGSL}\n{PROBE_WGSL}");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ao probe"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(source)),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ao probe"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba32Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ao probe"),
            size: size_of::<ProbeUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            uniform,
            layout,
            pipeline,
        }
    }

    /// Per pixel `[ao_at, distance]`, row major; `ao_at` is -1 on the sky.
    fn run(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        targets: &FrameTargets,
        ao: &wgpu::TextureView,
        view_proj: Mat4,
    ) -> Vec<[f32; 2]> {
        let (w, h) = targets.size;
        let uniform = ProbeUniform {
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            size: [w as f32, h as f32, 0.0, 0.0],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
        let output = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ao probe output"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ao probe"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform.as_entire_binding(),
                },
                view(1, &targets.depth),
                view(2, &targets.normal),
                view(3, ao),
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let output_view = output.create_view(&Default::default());
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ao probe"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &output_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(3, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit([encoder.finish()]);
        read_texture(device, queue, &output, 0, 16)
            .chunks_exact(16)
            .map(|t| {
                let v: [f32; 4] = bytemuck::pod_read_unaligned(t);
                [v[0], v[1]]
            })
            .collect()
    }
}

/// The bytes of mip `mip` of `texture`, row major without padding.
fn read_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    mip: u32,
    texel_bytes: u32,
) -> Vec<u8> {
    let w = (texture.width() >> mip).max(1);
    let h = (texture.height() >> mip).max(1);
    let row = w * texel_bytes;
    let padded =
        row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ao readback"),
        size: u64::from(padded * h),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: mip,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    buffer.map_async(wgpu::MapMode::Read, .., |r| r.expect("map"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    let data = buffer.get_mapped_range(..).expect("mapped");
    data.chunks_exact(padded as usize)
        .flat_map(|r| r[..row as usize].to_vec())
        .collect()
}

/// The AO passes over an analytic G-buffer, with the probe.
struct Harness {
    device: wgpu::Device,
    queue: wgpu::Queue,
    targets: FrameTargets,
    ao: AoPass,
    timer: GpuTimer,
    scene_uniform: wgpu::Buffer,
    scene_group: wgpu::BindGroup,
    scene_pipeline: wgpu::RenderPipeline,
    probe: Probe,
    width: u32,
    height: u32,
}

impl Harness {
    fn new(width: u32, height: u32) -> Option<Self> {
        let (device, queue) = headless_device(wgpu::Features::TIMESTAMP_QUERY)?;
        let scene_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ao scene"),
            size: size_of::<SceneUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ao scene"),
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
        });
        let scene_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ao scene"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: scene_uniform.as_entire_binding(),
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ao scene"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ao scene"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(SCENE_WGSL)),
        });
        let target = |format| {
            Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })
        };
        let scene_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ao scene"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[target(GBUFFER_ALBEDO_FORMAT), target(GBUFFER_NORMAL_FORMAT)],
            }),
            multiview_mask: None,
            cache: None,
        });
        Some(Self {
            targets: FrameTargets::new(&device, width, height),
            ao: AoPass::new(&device, &queue),
            timer: GpuTimer::new(&device, &queue),
            probe: Probe::new(&device),
            device,
            queue,
            scene_uniform,
            scene_group,
            scene_pipeline,
            width,
            height,
        })
    }

    /// A frame looking along `forward` (up +y) from the origin with the tests' projection.
    fn frame(&self, forward: Vec3) -> FrameInput<'static> {
        frame_input(600_000.0, 2.0, Vec3::Y, forward, self.width, self.height)
    }

    /// Draws `shape` into the G-buffer and runs the AO passes; returns the frame's timings.
    fn render(&mut self, shape: Shape, frame: &FrameInput) -> Option<GpuTimings> {
        let size = (self.width, self.height);
        let scene = shape.uniform(frame.view_proj, size);
        self.queue
            .write_buffer(&self.scene_uniform, 0, bytemuck::bytes_of(&scene));
        self.timer.begin_frame(&self.device);
        self.ao.prepare_frame(&self.queue, frame, size);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let attachment = |view| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ao scene"),
                color_attachments: &[
                    attachment(&self.targets.albedo),
                    attachment(&self.targets.normal),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(DEPTH_CLEAR),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.scene_pipeline);
            pass.set_bind_group(0, &self.scene_group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.ao
            .encode(&self.device, &mut encoder, &self.targets, &mut self.timer);
        self.timer.end_frame(&mut encoder);
        self.queue.submit([encoder.finish()]);
        self.timer.after_submit();
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        self.timer.poll(&self.device);
        self.timer.timings().filter(|t| t.frames_old == 0)
    }

    /// `ao_at` and the distance at every pixel through the AO pass's bound view.
    fn probe(&self, frame: &FrameInput) -> Vec<[f32; 2]> {
        self.probe.run(
            &self.device,
            &self.queue,
            &self.targets,
            self.ao.view(),
            frame.view_proj,
        )
    }

    /// The unit view ray through the centre of pixel `(x, y)`.
    fn ray(&self, frame: &FrameInput, x: u32, y: u32) -> Vec3 {
        let ndc = Vec2::new(
            (x as f32 + 0.5) / self.width as f32 * 2.0 - 1.0,
            1.0 - (y as f32 + 0.5) / self.height as f32 * 2.0,
        );
        let p = frame.view_proj.inverse() * Vec4::new(ndc.x, ndc.y, 0.5, 1.0);
        (p.truncate() / p.w).normalize()
    }
}

/// Visibility statistics over a set of pixels.
#[derive(Debug)]
struct Stats {
    count: usize,
    min: f32,
    mean: f32,
    max: f32,
}

fn stats(values: impl Iterator<Item = f32>) -> Stats {
    let v: Vec<f32> = values.collect();
    Stats {
        count: v.len(),
        min: v.iter().copied().fold(f32::INFINITY, f32::min),
        mean: v.iter().sum::<f32>() / v.len().max(1) as f32,
        max: v.iter().copied().fold(f32::NEG_INFINITY, f32::max),
    }
}

/// Pixels at least `margin` from every edge.
fn interior(w: u32, h: u32, margin: u32) -> impl Iterator<Item = (u32, u32)> {
    (margin..h - margin).flat_map(move |y| (margin..w - margin).map(move |x| (x, y)))
}

/// A plane facing the camera is unoccluded: visibility 1 within 1 % at every interior pixel (up to
/// 41 degrees off axis), at 10 m (a 45 pixel radius at this size) and at 1.5 m (where the 303
/// pixel radius is clamped to 256); so is a ground plane seen from 2 m down to grazing angles,
/// within its first 75 m.
#[test]
fn a_flat_plane_is_unoccluded() {
    let Some(mut h) = Harness::new(640, 360) else {
        eprintln!("no GPU adapter available, skipping a_flat_plane_is_unoccluded");
        return;
    };
    let (w, hh) = (h.width, h.height);
    let ahead = h.frame(Vec3::new(0.0, 0.0, -1.0));
    for distance in [10.0, 1.5] {
        h.render(
            Shape::Plane(plane(Vec3::Z, Vec3::new(0.0, 0.0, -distance))),
            &ahead,
        );
        let probe = h.probe(&ahead);
        let s = stats(interior(w, hh, 70).map(|(x, y)| probe[(y * w + x) as usize][0]));
        eprintln!("plane facing the camera at {distance} m: {s:?}");
        assert!(s.min >= 0.99 && s.mean >= 0.995, "{s:?}");
    }
    let down = h.frame(Vec3::new(0.0, -0.4, -1.0));
    h.render(
        Shape::Plane(plane(Vec3::Y, Vec3::new(0.0, -2.0, 0.0))),
        &down,
    );
    let probe = h.probe(&down);
    let ground: Vec<f32> = interior(w, hh, 70)
        .map(|(x, y)| probe[(y * w + x) as usize])
        .filter(|p| p[0] >= 0.0 && p[1] < 75.0)
        .map(|p| p[0])
        .collect();
    let s = stats(ground.into_iter());
    eprintln!("ground plane from 2 m, within 75 m: {s:?}");
    assert!(s.count > 1000 && s.min >= 0.99 && s.mean >= 0.995, "{s:?}");
}

/// Cosine weighted visibility of a point on a plane at `x` from an infinite perpendicular wall,
/// with occluders counted within the hard radius `r`: one minus the projected solid angle of the
/// wall, a circular segment of the unit disc (Nusselt's analogue) over pi.
fn corner_visibility(x: f32, r: f32) -> f32 {
    let s = (x / r).clamp(0.0, 1.0);
    1.0 - (s.acos() - s * (1.0 - s * s).sqrt()) / std::f32::consts::PI
}

/// The visibility of a corner's pixels against the analytic value, in 0.1 m bands of distance
/// from the crease out to 0.3 m on the floor (index 0) and the wall (index 1), and the floor
/// beyond 1.5 radii.
struct CornerBands {
    /// Per surface and band: the visibility and the analytic value of each pixel.
    bands: [[Vec<(f32, f32)>; 3]; 2],
    open_floor: Vec<f32>,
}

impl CornerBands {
    fn measure(h: &mut Harness, floor_y: f32, wall_z: f32, forward: Vec3) -> Self {
        let (w, hh) = (h.width, h.height);
        let radius = LightingParams::default().ao_radius_m as f32;
        let floor = plane(Vec3::Y, Vec3::new(0.0, floor_y, 0.0));
        let wall = plane(Vec3::Z, Vec3::new(0.0, 0.0, wall_z));
        let frame = h.frame(forward);
        h.render(Shape::Corner(floor, wall), &frame);
        let probe = h.probe(&frame);
        let mut out = Self {
            bands: Default::default(),
            open_floor: Vec::new(),
        };
        for (x, y) in interior(w, hh, 80) {
            let [ao, distance] = probe[(y * w + x) as usize];
            if ao < 0.0 {
                continue;
            }
            let p = h.ray(&frame, x, y) * distance;
            let on_floor = (p.y - floor_y).abs() < 0.02;
            let from_crease = if on_floor {
                p.z - wall_z
            } else if (p.z - wall_z).abs() < 0.02 {
                p.y - floor_y
            } else {
                continue;
            };
            let band = (from_crease / 0.1) as usize;
            if band < 3 {
                out.bands[usize::from(!on_floor)][band]
                    .push((ao, corner_visibility(from_crease, radius)));
            } else if on_floor && from_crease > 1.5 * radius {
                out.open_floor.push(ao);
            }
        }
        out
    }

    /// Mean visibility minus mean analytic value per band, with the per pixel spread, printed.
    fn report(&self, view: &str) -> [[f32; 3]; 2] {
        let mut means = [[0.0; 3]; 2];
        for (surface, name) in ["floor", "wall"].iter().enumerate() {
            for (band, pixels) in self.bands[surface].iter().enumerate() {
                let ao = stats(pixels.iter().map(|p| p.0));
                let analytic = stats(pixels.iter().map(|p| p.1));
                let error = stats(pixels.iter().map(|p| p.0 - p.1));
                means[surface][band] = ao.mean - analytic.mean;
                eprintln!(
                    "{view}, {name} {:.1} to {:.1} m from the crease: {} pixels, AO {:.3} against \
                     {:.3}, per pixel error {:.3} to {:.3}",
                    0.1 * band as f32,
                    0.1 * (band + 1) as f32,
                    ao.count,
                    ao.mean,
                    analytic.mean,
                    error.min,
                    error.max
                );
                assert!(ao.count > 30, "{view} {name} band {band}: {ao:?}");
            }
        }
        means
    }
}

/// An inside corner (a floor meeting a wall at 90 degrees) matches the analytic cosine weighted
/// visibility within 0.1 near the crease: the mean over each 0.1 m band out to 0.3 m (0.15 of the
/// 2 m radius) on both planes seen along the corner's bisector from 6 m, and on the floor seen
/// from 2 m above it at a grazing 14 degrees, 8 m from the wall. Seen that way the wall's foot
/// reads lighter (the floor below it is foreshortened, and two steps per side seldom land on it;
/// printed, not held). Beyond 1.5 radii the floor is unoccluded.
#[test]
fn an_inside_corner_matches_the_analytic_visibility() {
    let Some(mut h) = Harness::new(640, 360) else {
        eprintln!(
            "no GPU adapter available, skipping an_inside_corner_matches_the_analytic_visibility"
        );
        return;
    };
    let bisector = CornerBands::measure(&mut h, -4.24, -4.24, Vec3::new(0.1, -1.0, -1.0));
    let grazing = CornerBands::measure(&mut h, -2.0, -8.0, Vec3::new(0.15, -0.3, -1.0));
    let along = bisector.report("bisector");
    let low = grazing.report("grazing");
    for (surface, band) in (0..2).flat_map(|s| (0..3).map(move |b| (s, b))) {
        assert!(
            along[surface][band].abs() <= 0.1,
            "bisector {surface} {band}: {along:?}"
        );
    }
    assert!(
        low[0].iter().all(|e| e.abs() <= 0.1),
        "grazing floor: {low:?}"
    );
    let open = stats(grazing.open_floor.iter().copied());
    eprintln!("grazing, floor beyond 3 m of the wall: {open:?}");
    assert!(open.count > 1000 && open.min >= 0.99, "{open:?}");
}

/// The ends of `ao_radius_m` (rule 11, D40): at 0.25 m and at 16 m a plane facing the camera
/// at 10 m and the ground plane from 2 m stay unoccluded (visibility 1 within 1 %), and the
/// inside corner of `an_inside_corner_matches_the_analytic_visibility` still darkens within
/// 0.1 m of its crease.
#[test]
fn both_ends_of_the_radius_range_keep_planes_open_and_darken_a_corner() {
    let Some(mut h) = Harness::new(640, 360) else {
        eprintln!("no GPU adapter available, skipping the AO radius range test");
        return;
    };
    let (w, hh) = (h.width, h.height);
    for radius in [
        *LightingParams::AO_RADIUS_RANGE_M.start(),
        *LightingParams::AO_RADIUS_RANGE_M.end(),
    ] {
        h.ao.set_params(&LightingParams {
            ao_radius_m: radius,
            ..LightingParams::default()
        });
        let ahead = h.frame(Vec3::new(0.0, 0.0, -1.0));
        h.render(
            Shape::Plane(plane(Vec3::Z, Vec3::new(0.0, 0.0, -10.0))),
            &ahead,
        );
        let probe = h.probe(&ahead);
        let facing = stats(interior(w, hh, 70).map(|(x, y)| probe[(y * w + x) as usize][0]));
        let down = h.frame(Vec3::new(0.0, -0.4, -1.0));
        h.render(
            Shape::Plane(plane(Vec3::Y, Vec3::new(0.0, -2.0, 0.0))),
            &down,
        );
        let probe = h.probe(&down);
        let ground = stats(
            interior(w, hh, 70)
                .map(|(x, y)| probe[(y * w + x) as usize])
                .filter(|p| p[0] >= 0.0 && p[1] < 75.0)
                .map(|p| p[0]),
        );
        let corner = CornerBands::measure(&mut h, -4.24, -4.24, Vec3::new(0.1, -1.0, -1.0));
        let crease = stats(
            corner.bands[0][0]
                .iter()
                .chain(&corner.bands[1][0])
                .map(|p| p.0),
        );
        eprintln!(
            "radius {radius} m: facing plane {facing:?}, ground {ground:?}, crease {crease:?}"
        );
        assert!(
            facing.min >= 0.99 && facing.mean >= 0.995,
            "{radius}: {facing:?}"
        );
        assert!(
            ground.count > 1000 && ground.min >= 0.99 && ground.mean >= 0.995,
            "{radius}: {ground:?}"
        );
        assert!(
            crease.count > 30 && crease.mean < 0.9,
            "{radius}: {crease:?}"
        );
    }
}

/// The same corner beyond `ao_fade_m` (150 m) is unoccluded, and so is everything with AO off.
#[test]
fn beyond_the_fade_and_with_ao_off_nothing_is_occluded() {
    let Some(mut h) = Harness::new(640, 360) else {
        eprintln!(
            "no GPU adapter available, skipping beyond_the_fade_and_with_ao_off_nothing_is_occluded"
        );
        return;
    };
    let (w, hh) = (h.width, h.height);
    let far = h.frame(Vec3::new(0.0, -0.05, -1.0));
    let corner = Shape::Corner(
        plane(Vec3::Y, Vec3::new(0.0, -10.0, 0.0)),
        plane(Vec3::Z, Vec3::new(0.0, 0.0, -200.0)),
    );
    h.render(corner, &far);
    let probe = h.probe(&far);
    let beyond = stats(
        interior(w, hh, 4)
            .map(|(x, y)| probe[(y * w + x) as usize])
            .filter(|p| p[0] >= 0.0 && p[1] > 150.0)
            .map(|p| p[0]),
    );
    eprintln!("corner at 200 m: {beyond:?}");
    assert!(beyond.count > 1000 && beyond.min >= 0.999, "{beyond:?}");

    let near = h.frame(Vec3::new(0.15, -0.3, -1.0));
    let close = Shape::Corner(
        plane(Vec3::Y, Vec3::new(0.0, -2.0, 0.0)),
        plane(Vec3::Z, Vec3::new(0.0, 0.0, -8.0)),
    );
    h.render(close, &near);
    let on = stats(h.probe(&near).iter().filter(|p| p[0] >= 0.0).map(|p| p[0]));
    let generation = h.ao.generation();
    h.ao.set_enabled(false);
    assert_ne!(
        h.ao.generation(),
        generation,
        "the lighting rebuilds its group"
    );
    h.render(close, &near);
    let off = stats(h.probe(&near).iter().filter(|p| p[0] >= 0.0).map(|p| p[0]));
    eprintln!("corner at 8 m with AO on {on:?} and off {off:?}");
    assert!(on.min < 0.7, "{on:?}");
    assert!(off.min >= 0.999, "{off:?}");
    h.ao.set_enabled(true);
    h.render(close, &near);
    let again = stats(h.probe(&near).iter().filter(|p| p[0] >= 0.0).map(|p| p[0]));
    assert!((again.mean - on.mean).abs() < 1.0e-6, "{again:?} {on:?}");
}

/// The view depth mip 0 of a plane perpendicular to the view axis holds its distance within 1
/// mm at 10 m and 1 m at 10 km, at both near planes, and the coarser mips agree.
#[test]
fn the_view_depth_mips_hold_the_plane_distance() {
    let Some(mut h) = Harness::new(640, 360) else {
        eprintln!("no GPU adapter available, skipping the_view_depth_mips_hold_the_plane_distance");
        return;
    };
    for near_m in [0.05, 0.1] {
        let projection = Projection {
            fov_y_rad: 60.0_f32.to_radians(),
            aspect: h.width as f32 / h.height as f32,
            near_m,
        };
        let mut frame = h.frame(Vec3::new(0.0, 0.0, -1.0));
        frame.view_proj = projection.matrix() * look(Vec3::new(0.0, 0.0, -1.0), Vec3::Y);
        for (distance, tolerance) in [(10.0_f32, 1.0e-3_f32), (10_000.0, 1.0)] {
            h.render(
                Shape::Plane(plane(Vec3::Z, Vec3::new(0.0, 0.0, -distance))),
                &frame,
            );
            let depth = &h.ao.targets.as_ref().expect("targets").depth;
            for mip in 0..DEPTH_MIPS {
                let z: Vec<f32> = read_texture(&h.device, &h.queue, depth, mip, 4)
                    .chunks_exact(4)
                    .map(bytemuck::pod_read_unaligned)
                    .collect();
                let worst = z.iter().map(|z| (z - distance).abs()).fold(0.0, f32::max);
                eprintln!("near {near_m} m, plane at {distance} m, mip {mip}: worst {worst:.2e} m");
                assert!(
                    worst <= tolerance,
                    "near {near_m}, {distance} m, mip {mip}: error {worst} m"
                );
            }
        }
    }
}

/// IEEE half precision bits of a finite value in the normal range (round to nearest).
fn f16_bits(v: f32) -> u16 {
    if v == 0.0 {
        return 0;
    }
    let bits = v.to_bits();
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    assert!(
        (1..31).contains(&exponent),
        "{v} is outside the f16 normal range"
    );
    let mantissa = ((bits & 0x7f_ffff) + 0x1000) >> 13;
    (((bits >> 16) & 0x8000) | (((exponent as u32) << 10) + mantissa)) as u16
}

/// The bilateral upsample: a foreground plane at 5 m on the left half of the screen with AO
/// texels alternating 0.2 and 0.4 along x, a background plane at 20 m on the right with texels at
/// visibility 1. Background pixels next to the edge read 1 and foreground pixels the blend of
/// their own plane's texels, so nothing bleeds across the depth edge; an even pixel reads exactly
/// its texel.
#[test]
fn the_upsample_keeps_occlusion_on_its_own_surface() {
    let Some(mut h) = Harness::new(256, 128) else {
        eprintln!(
            "no GPU adapter available, skipping the_upsample_keeps_occlusion_on_its_own_surface"
        );
        return;
    };
    let (w, hh) = (h.width, h.height);
    let frame = h.frame(Vec3::new(0.0, 0.0, -1.0));
    let near_plane = plane(Vec3::Z, Vec3::new(0.0, 0.0, -5.0));
    let far_plane = plane(Vec3::Z, Vec3::new(0.0, 0.0, -20.0));
    h.render(Shape::Split(near_plane, far_plane), &frame);
    let (hw, hh2) = half_size((w, hh));
    let mut texels = Vec::new();
    for j in 0..hh2 {
        for i in 0..hw {
            let (px, py) = (2 * i, 2 * j);
            let ray = h.ray(&frame, px, py);
            let (visibility, plane) = if px < w / 2 {
                (if i.is_multiple_of(2) { 0.2 } else { 0.4 }, near_plane)
            } else {
                (1.0, far_plane)
            };
            let distance = plane.w / plane.truncate().dot(ray);
            texels.extend_from_slice(&f16_bits(visibility).to_le_bytes());
            texels.extend_from_slice(&f16_bits(distance).to_le_bytes());
        }
    }
    let size = wgpu::Extent3d {
        width: hw,
        height: hh2,
        depth_or_array_layers: 1,
    };
    let synthetic = h.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("synthetic ao"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: AO_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    h.queue.write_texture(
        synthetic.as_image_copy(),
        &texels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(hw * 4),
            rows_per_image: Some(hh2),
        },
        size,
    );
    let probe = h.probe.run(
        &h.device,
        &h.queue,
        &h.targets,
        &synthetic.create_view(&Default::default()),
        frame.view_proj,
    );
    let at = |x: u32, y: u32| probe[(y * w + x) as usize][0];
    let edge = w / 2;
    for y in [hh / 2, hh / 2 + 1, 10, hh - 3] {
        for x in edge..edge + 6 {
            assert!(
                (at(x, y) - 1.0).abs() < 1.0e-3,
                "background ({x}, {y}): {}",
                at(x, y)
            );
        }
        for x in (8..edge).rev().take(12) {
            // Texel i stands for pixel 2i; an odd pixel blends its two texels on the left plane.
            let texel = |i: u32| if i.is_multiple_of(2) { 0.2 } else { 0.4 };
            let i = x / 2;
            let expected = if x.is_multiple_of(2) || 2 * (i + 1) >= edge {
                texel(i)
            } else {
                0.5 * (texel(i) + texel(i + 1))
            };
            assert!(
                (at(x, y) - expected).abs() < 2.0e-3,
                "foreground ({x}, {y}): {} against {expected}",
                at(x, y)
            );
        }
    }
}

/// A broken `ao.wgsl` keeps the previous pipelines; a valid one replaces them all.
#[test]
fn a_broken_ao_shader_keeps_the_previous_pipelines() {
    let Some(mut h) = Harness::new(256, 128) else {
        eprintln!(
            "no GPU adapter available, skipping a_broken_ao_shader_keeps_the_previous_pipelines"
        );
        return;
    };
    let frame = h.frame(Vec3::new(0.0, 0.0, -1.0));
    let shape = Shape::Plane(plane(Vec3::Z, Vec3::new(0.0, 0.0, -10.0)));
    let mean = |h: &mut Harness| {
        h.render(shape, &frame);
        stats(h.probe(&frame).iter().map(|p| p[0])).mean
    };
    assert!(mean(&mut h) > 0.99);
    let quarter = AO_WGSL.replace(
        "out.visibility = saturate(visibility / TERM_SCALE);",
        "out.visibility = 0.25 / TERM_SCALE;",
    );
    assert_ne!(quarter, AO_WGSL);
    h.ao.reload(&h.device, &quarter)
        .expect("a valid source reloads");
    assert!((mean(&mut h) - 0.25).abs() < 0.01);
    assert!(h.ao.reload(&h.device, "fn broken(").is_err());
    let renamed = AO_WGSL.replace("fn denoise_final_fs(", "fn denoise_final_renamed(");
    assert!(
        h.ao.reload(&h.device, &renamed).is_err(),
        "a missing entry point"
    );
    assert!(
        (mean(&mut h) - 0.25).abs() < 0.01,
        "the previous pipelines stay"
    );
    h.ao.reload(&h.device, AO_WGSL)
        .expect("the built in source");
    assert!(mean(&mut h) > 0.99);
}

/// Times the AO passes over the analytic corner at 1080p (every pixel within the fade), for a
/// first number without the rest of the frame.
#[test]
fn ao_pass_times_over_the_analytic_corner_at_1080p() {
    let Some(mut h) = Harness::new(1920, 1080) else {
        eprintln!(
            "no GPU adapter available, skipping ao_pass_times_over_the_analytic_corner_at_1080p"
        );
        return;
    };
    if !h.timer.supported() {
        eprintln!("no timestamp queries, skipping ao_pass_times_over_the_analytic_corner_at_1080p");
        return;
    }
    let frame = h.frame(Vec3::new(0.15, -0.3, -1.0));
    let shape = Shape::Corner(
        plane(Vec3::Y, Vec3::new(0.0, -2.0, 0.0)),
        plane(Vec3::Z, Vec3::new(0.0, 0.0, -8.0)),
    );
    let mut samples: Vec<(&'static str, Vec<f64>)> = Vec::new();
    for i in 0..40 {
        let Some(t) = h.render(shape, &frame) else {
            continue;
        };
        if i < 5 {
            continue;
        }
        let sum = t.ao_ms();
        for (name, ms) in t.passes.into_iter().chain([("sum", sum)]) {
            match samples.iter_mut().find(|(n, _)| *n == name) {
                Some((_, v)) => v.push(ms),
                None => samples.push((name, vec![ms])),
            }
        }
    }
    let medians: Vec<String> = samples
        .into_iter()
        .map(|(n, mut v)| {
            v.sort_by(f64::total_cmp);
            format!("{n} {:.3}", v[v.len() / 2])
        })
        .collect();
    eprintln!(
        "AO medians at 1920x1080 over the corner (ms): {} against AO_MS {}",
        medians.join(", "),
        Budgets::AO_MS
    );
}

/// Debug material layer 3 (materials.rs) is green.
const GREEN: u8 = 3;

/// Terrain chunks of `cells` quads on a side covering `size_m` square each, in a `count` by
/// `count` grid centred on the camera, at `height(x, z)` (metres relative to the camera, x and z
/// camera relative), with normals from the heights.
fn ground(
    passes: &mut FramePasses,
    queue: &wgpu::Queue,
    count: i32,
    size_m: f32,
    cells: u32,
    height: impl Fn(f32, f32) -> f32,
) {
    let voxel = size_m / 32.0;
    let step = size_m / cells as f32;
    for cj in -count / 2..count / 2 {
        for ci in -count / 2..count / 2 {
            let corner = Vec3::new(ci as f32 * size_m, 0.0, cj as f32 * size_m);
            let base = (0..=4)
                .flat_map(|j| (0..=4).map(move |i| (i, j)))
                .map(|(i, j)| {
                    height(
                        corner.x + i as f32 * size_m / 4.0,
                        corner.z + j as f32 * size_m / 4.0,
                    )
                })
                .fold(f32::INFINITY, f32::min)
                - 8.0 * voxel;
            let mut vertices = Vec::new();
            for j in 0..=cells {
                for i in 0..=cells {
                    let (x, z) = (corner.x + i as f32 * step, corner.z + j as f32 * step);
                    let y = height(x, z);
                    let dx = height(x + 0.5 * step, z) - height(x - 0.5 * step, z);
                    let dz = height(x, z + 0.5 * step) - height(x, z - 0.5 * step);
                    vertices.push(PackedVertex::pack(&VertexAttributes {
                        position_voxels: Vec3::new(x - corner.x, y - base, z - corner.z) / voxel,
                        normal: Vec3::new(-dx, step, -dz).normalize(),
                        materials: [(GREEN, 15), (0, 0), (0, 0), (0, 0)],
                    }));
                }
            }
            let row = cells + 1;
            let mut indices = Vec::new();
            for j in 0..cells {
                for i in 0..cells {
                    let a = j * row + i;
                    indices.extend_from_slice(&[a, a + row, a + row + 1, a, a + row + 1, a + 1]);
                }
            }
            let count = indices.len() as u32;
            passes
                .terrain
                .upload_mesh(
                    queue,
                    &MeshUpload {
                        vertices: &vertices,
                        indices: &indices,
                        regular_index_count: count,
                        transition_index_counts: [0; 6],
                    },
                    ChunkPlacement {
                        offset_m: Vec3::new(corner.x, base, corner.z),
                        texture_phase_m: Vec3::ZERO,
                        variation_phase_m: Vec3::ZERO,
                        voxel_size_m: voxel,
                        transition_mask: 0,
                        visible: true,
                    },
                )
                .expect("terrain upload");
        }
    }
}

/// Rolling ground with creases: hills, a gully, a 5 m terrace step 40 m ahead and a field of
/// steep sided mounds, relative to the ground under the camera.
fn crease_height(x: f32, z: f32) -> f32 {
    let hills = 3.0 * (x / 23.0).sin() * (z / 19.0).cos() + 1.2 * (x / 7.3 + z / 11.0).sin();
    let gully = -1.6 * (-((x - 0.35 * z - 9.0) / 1.4).powi(2)).exp();
    let step = 5.0 * (1.0 / (1.0 + (-(-z - 40.0) / 0.6).exp()));
    let mut mounds = 0.0;
    for k in 0..24 {
        let a = k as f32 * 2.399_963;
        let r = 4.0 + 2.6 * k as f32;
        let (cx, cz) = (r * a.cos() - 2.0, -r * a.sin().abs() - 6.0);
        let d = ((x - cx).powi(2) + (z - cz).powi(2)).sqrt() / (1.2 + 0.05 * k as f32);
        mounds += 1.6 * (-d.powi(4)).exp();
    }
    hills + gully + step + mounds
}

/// The renderer's frame over the creased ground with the camera `eye_m` above the ground at the
/// origin, looking along `forward`.
struct Ground {
    device: wgpu::Device,
    queue: wgpu::Queue,
    passes: FramePasses,
    display: wgpu::Texture,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
}

impl Ground {
    fn new(width: u32, height: u32) -> Option<Self> {
        let (device, queue) = headless_device(wgpu::Features::TIMESTAMP_QUERY)?;
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let pools = TerrainPoolConfig {
            vertex_bytes: 32 << 20,
            index_bytes: 32 << 20,
        };
        let mut passes = FramePasses::new(&device, &queue, (width, height), pools, format);
        let eye = 1.7;
        let floor = crease_height(0.0, 0.0) + eye;
        ground(&mut passes, &queue, 8, 32.0, 64, |x, z| {
            crease_height(x, z) - floor
        });
        let display = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("display"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = display.create_view(&Default::default());
        Some(Self {
            device,
            queue,
            passes,
            display,
            view,
            width,
            height,
        })
    }

    fn frame(&self, forward: Vec3) -> FrameInput<'static> {
        let e = 30.0_f32.to_radians();
        let sun = Vec3::new(0.6 * e.cos(), e.sin(), 0.8 * e.cos());
        frame_input(600_000.0, 1.7, sun, forward, self.width, self.height)
    }

    fn render(&mut self, frame: &FrameInput, frames: usize) -> Option<GpuTimings> {
        let mut timings = None;
        for _ in 0..frames {
            self.passes.timer.begin_frame(&self.device);
            let mut encoder = self.device.create_command_encoder(&Default::default());
            self.passes
                .encode(&self.device, &self.queue, &mut encoder, frame, &self.view);
            self.passes.timer.end_frame(&mut encoder);
            self.queue.submit([encoder.finish()]);
            self.passes.terrain.after_submit();
            self.passes.timer.after_submit();
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");
            self.passes.timer.poll(&self.device);
            if let Some(t) = self.passes.timer.timings().filter(|t| t.frames_old == 0) {
                timings = Some(t);
            }
        }
        timings
    }
}

/// Median per pass over `frames` frames after a warm up.
fn pass_medians(g: &mut Ground, frame: &FrameInput, frames: usize) -> Vec<(&'static str, f64)> {
    g.render(frame, 5);
    let mut samples: Vec<(&'static str, Vec<f64>)> = Vec::new();
    for _ in 0..frames {
        let Some(t) = g.render(frame, 1) else {
            continue;
        };
        let ao = t.ao_ms();
        for (name, ms) in t.passes.into_iter().chain([("ao sum", ao)]) {
            match samples.iter_mut().find(|(n, _)| *n == name) {
                Some((_, v)) => v.push(ms),
                None => samples.push((name, vec![ms])),
            }
        }
    }
    samples
        .into_iter()
        .map(|(name, mut v)| {
            v.sort_by(f64::total_cmp);
            (name, v[v.len() / 2])
        })
        .collect()
}

/// `ao_sample.wgsl` with the lookup returning 1, as at the interface commit.
fn stub_sample() -> String {
    let start = AO_SAMPLE_WGSL
        .find("fn ao_at(")
        .expect("the hook is in the module");
    format!(
        "{}fn ao_at(coord: vec2<i32>, distance: f32, n: vec3<f32>) -> f32 {{\n    return 1.0;\n}}\n",
        &AO_SAMPLE_WGSL[..start]
    )
}

/// The AO passes in the renderer's own frame at 1920x1080 over the creased ground: standing at
/// 1.7 m looking at the horizon, looking 50 degrees down (every pixel within the fade), and from
/// 300 m (every pixel beyond it). The lighting pass with the real lookup and with the stub gives
/// the upsample's cost. Prints the medians against `Budgets::AO_MS` without asserting (the
/// machine may be shared).
#[test]
fn ao_pass_times_at_1080p() {
    let Some(mut g) = Ground::new(1920, 1080) else {
        eprintln!("no GPU adapter available, skipping ao_pass_times_at_1080p");
        return;
    };
    if !g.passes.timer.supported() {
        eprintln!("no timestamp queries on this adapter, skipping ao_pass_times_at_1080p");
        return;
    }
    let mut high = g.frame(Vec3::new(0.0, -0.6, -1.0));
    high.camera_offset_m = Vec3::new(0.0, 300.0, 0.0);
    high.planet.centre_m.y -= 300.0;
    let scenes = [
        (
            "stand, looking at the horizon",
            g.frame(Vec3::new(0.0, -0.08, -1.0)),
        ),
        (
            "looking 50 degrees down",
            g.frame(Vec3::new(0.0, -1.2, -1.0)),
        ),
        ("300 m up, looking 31 degrees down", high),
    ];
    let stub = stub_sample();
    eprintln!("AO pass medians at 1920x1080 in the renderer frame (ms):");
    for (name, frame) in &scenes {
        let with = pass_medians(&mut g, frame, 30);
        g.passes
            .reload_shader(&g.device, "ao_sample.wgsl", &stub)
            .expect("the stub lookup");
        let without = pass_medians(&mut g, frame, 30);
        g.passes.ao.set_enabled(false);
        let off_without = pass_medians(&mut g, frame, 30);
        g.passes
            .reload_shader(&g.device, "ao_sample.wgsl", AO_SAMPLE_WGSL)
            .expect("the lookup");
        let off_with = pass_medians(&mut g, frame, 30);
        g.passes.ao.set_enabled(true);
        let get = |m: &[(&str, f64)], n: &str| {
            m.iter()
                .find(|(p, _)| *p == n)
                .map_or(f64::NAN, |(_, ms)| *ms)
        };
        let ao: Vec<String> = GpuTimings::AO_PASSES
            .iter()
            .chain(["ao sum"].iter())
            .map(|n| format!("{n} {:.3}", get(&with, n)))
            .collect();
        let total = |m: &[(&str, f64)]| {
            m.iter()
                .filter(|(n, _)| *n != "ao sum")
                .map(|(_, ms)| ms)
                .sum::<f64>()
        };
        eprintln!(
            "    AO off: lighting {:.3} with the lookup on the 1 x 1 target, {:.3} with the stub; pass sums {:.3} / {:.3} on, {:.3} / {:.3} off",
            get(&off_with, "lighting"),
            get(&off_without, "lighting"),
            total(&with),
            total(&without),
            total(&off_with),
            total(&off_without),
        );
        eprintln!(
            "  {name}: {}; lighting {:.3} with the lookup, {:.3} without (delta {:.3}); terrain {:.3}",
            ao.join(", "),
            get(&with, "lighting"),
            get(&without, "lighting"),
            get(&with, "lighting") - get(&without, "lighting"),
            get(&with, "terrain"),
        );
        assert!(
            GpuTimings::AO_PASSES
                .iter()
                .all(|p| get(&with, p).is_finite())
        );
    }
    eprintln!("  budget AO_MS {} ms", Budgets::AO_MS);
}

fn write_ppm(path: &std::path::Path, w: u32, h: u32, rgb: impl Iterator<Item = [u8; 3]>) {
    let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
    for c in rgb {
        ppm.extend_from_slice(&c);
    }
    std::fs::write(path, ppm).expect("write preview");
    eprintln!("wrote {}", path.display());
}

/// Writes preview images (binary PPM) of the creased ground to `VX_PREVIEW_DIR`: the visibility
/// `ao_at` gives the lighting (white unoccluded, sky blue), and the lit frame with and without
/// AO, standing and looking down. `cargo test -p vx_render ao_previews -- --nocapture`.
#[test]
fn ao_previews() {
    let Ok(dir) = std::env::var("VX_PREVIEW_DIR") else {
        eprintln!("set VX_PREVIEW_DIR to write preview images");
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let Some(mut g) = Ground::new(1280, 720) else {
        return;
    };
    let probe = Probe::new(&g.device);
    let (w, h) = (g.width, g.height);
    for (name, forward) in [
        ("stand", Vec3::new(0.0, -0.12, -1.0)),
        ("down", Vec3::new(0.25, -1.0, -1.0)),
    ] {
        let frame = g.frame(forward);
        g.passes.ao.set_enabled(true);
        g.render(&frame, 4);
        let ao = probe.run(
            &g.device,
            &g.queue,
            &g.passes.targets,
            g.passes.ao.view(),
            frame.view_proj,
        );
        let lit_ao = read_texture(&g.device, &g.queue, &g.display, 0, 4);
        let occluded: Vec<f32> = ao.iter().filter(|p| p[0] >= 0.0).map(|p| p[0]).collect();
        eprintln!("{name}: {:?}", stats(occluded.into_iter()));
        write_ppm(
            &dir.join(format!("ao-{name}-visibility.ppm")),
            w,
            h,
            ao.iter().map(|p| {
                if p[0] < 0.0 {
                    [110, 150, 220]
                } else {
                    [(p[0].clamp(0.0, 1.0) * 255.0).round() as u8; 3]
                }
            }),
        );
        g.passes.ao.set_enabled(false);
        g.render(&frame, 4);
        let lit_off = read_texture(&g.device, &g.queue, &g.display, 0, 4);
        for (suffix, lit) in [("lit", &lit_ao), ("lit-no-ao", &lit_off)] {
            write_ppm(
                &dir.join(format!("ao-{name}-{suffix}.ppm")),
                w,
                h,
                lit.chunks_exact(4).map(|p| [p[0], p[1], p[2]]),
            );
        }
    }
}
