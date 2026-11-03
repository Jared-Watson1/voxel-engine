//! Screen space ambient occlusion (D40): half resolution GTAO after Jimenez et al. 2016
//! ("Practical Realtime Strategies for Accurate Indirect Occlusion"), ported from XeGTAO (Intel,
//! MIT, <https://github.com/GameTechDev/XeGTAO>; the notice and the changes are in the header of
//! `assets/shaders/ao.wgsl`), into the AO target the lighting pass reads at group 3 binding 3
//! through `ao_sample.wgsl` with a bilateral upsample. Applied to the sky ambient, the bounce and
//! the specular ambient, never to the sun; timed as `"ao depth"`, `"ao"`, `"ao denoise"` and
//! `"ao final"` against `Budgets::AO_MS` ([`crate::GpuTimings::AO_PASSES`]).
//!
//! Passes after the G-buffer and before the lighting:
//! 1. `prefilter` (compute): the view depth at half resolution with four mips, a texel standing
//!    for the top left pixel of its 2 x 2 quad (the reverse-Z infinite projection inverted as
//!    `near / depth`, D4).
//! 2. `gtao_fs`: two slices of two steps per side within `LightingParams::ao_radius_m`, fading
//!    to no occlusion by `LightingParams::ao_fade_m`, into the visibility and the packed edges.
//! 3. `denoise_fs`, `denoise_final_fs`: XeGTAO's 3 x 3 edge aware filter twice (a 5 x 5
//!    footprint; the first weighs connected texels alike, averaging the 3 x 3 interleave of slice
//!    rotations), the second into the final target with each texel's distance from the camera.
//!
//! Targets at half resolution: the view depth (`R32Float`, four mips; f32 because f16 errs by up
//! to 4 mm at 10 m), the visibility, the edges and the first denoise (`R8Unorm`, XeGTAO's
//! precision; the visibility is stored over its 1.5 overshoot scale so the averages keep their
//! mean), and the final target (`Rg16Float`: the visibility and the distance, the only extra input
//! the frozen lighting group has room for, read with four loads per pixel). 6.4 MB at
//! 1920x1080 ([`ao_bytes`]).
//!
//! Until the first frame encodes the passes, and whenever AO is off ([`AoPass::set_enabled`]),
//! the lighting binds a 1 x 1 target of visibility 1, so a harness that never runs the passes
//! renders the M3 image.

use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use vx_core::LightingParams;

use crate::timing::GpuTimer;
use crate::{FrameInput, FrameTargets};

#[cfg(test)]
mod tests;

/// Built in copy of `assets/shaders/ao.wgsl`, the AO passes.
pub(crate) const AO_WGSL: &str = include_str!("../../../assets/shaders/ao.wgsl");
/// Built in copy of `assets/shaders/ao_sample.wgsl`, part of the lighting module.
pub(crate) const AO_SAMPLE_WGSL: &str = include_str!("../../../assets/shaders/ao_sample.wgsl");

/// Format of the target the lighting reads: r the visibility from 0 (occluded) to 1, g the
/// distance from the camera in metres of the pixel each texel stands for.
pub(crate) const AO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
/// The visibility, the edges and the first denoise.
const WORKING_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;
/// The view depth mips.
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
/// Mips of the view depth (D40).
const DEPTH_MIPS: u32 = 4;
/// Start of the fade to no occlusion as a fraction of `LightingParams::ao_fade_m`.
const FADE_START: f32 = 0.5;

/// The AO passes' uniform, mirrored by `AoView` in `ao.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct AoUniform {
    /// Columns: the camera's right, up and forward axes in body fixed axes, w unused.
    axes: [[f32; 4]; 3],
    /// Full resolution width and height, half resolution width and height, in pixels.
    size: [f32; 4],
    /// View x and y per unit view depth from the full resolution uv: `xy * uv + zw`.
    ndc_to_view: [f32; 4],
    /// Near plane, effect radius, fade start and fade end, in metres.
    params: [f32; 4],
}

/// Half resolution size for a full resolution `size`, rounding up so every pixel has a texel.
pub(crate) fn half_size((width, height): (u32, u32)) -> (u32, u32) {
    (width.div_ceil(2).max(1), height.div_ceil(2).max(1))
}

impl AoUniform {
    /// The uniform for a frame. `view_proj` is `vx_core::Projection::matrix()` times a rotation
    /// (D4): row 0 is the right axis times `f / aspect`, row 1 the up axis times `f`, row 2
    /// `(0, 0, 0, near)` and row 3 the forward axis. Any other matrix (a test's identity) gives a
    /// fade that ends at 0 m, so nothing is occluded.
    pub(crate) fn new(view_proj: Mat4, size: (u32, u32), radius_m: f32, fade_m: f32) -> Self {
        let rows = [0, 1, 2, 3].map(|i| view_proj.row(i));
        let near = rows[2].w;
        let scale_x = rows[0].truncate().length();
        let scale_y = rows[1].truncate().length();
        let forward = rows[3].truncate();
        let perspective = near > 0.0
            && rows[2].truncate().length() <= 1.0e-6 * near
            && rows[3].w.abs() <= 1.0e-6
            && (forward.length() - 1.0).abs() <= 1.0e-4
            && scale_x > 0.0
            && scale_y > 0.0;
        let (right, up) = if perspective {
            (rows[0].truncate() / scale_x, rows[1].truncate() / scale_y)
        } else {
            (glam::Vec3::X, glam::Vec3::Y)
        };
        let (tan_x, tan_y) = if perspective {
            (1.0 / scale_x, 1.0 / scale_y)
        } else {
            (1.0, 1.0)
        };
        // Without a perspective the fade ends before the camera: nothing is occluded.
        let (fade_start, fade_end) = if perspective {
            (FADE_START * fade_m, fade_m)
        } else {
            (-1.0, 0.0)
        };
        let half = half_size(size);
        Self {
            axes: [right.extend(0.0), up.extend(0.0), forward.extend(0.0)].map(|v| v.to_array()),
            size: [size.0 as f32, size.1 as f32, half.0 as f32, half.1 as f32],
            ndc_to_view: [2.0 * tan_x, -2.0 * tan_y, -tan_x, tan_y],
            params: [
                if perspective { near } else { 1.0 },
                radius_m,
                fade_start,
                fade_end,
            ],
        }
    }

    /// The camera relative position (body fixed axes) of full resolution pixel centre `pixel`
    /// at reverse-Z `depth`, as `ao.wgsl` reconstructs it: the CPU mirror the reconstruction
    /// tests pin.
    #[cfg(test)]
    pub(crate) fn reconstruct(&self, pixel: glam::Vec2, depth: f32) -> glam::Vec3 {
        let z = (self.params[0] / depth.max(1.0e-30)).min(1.0e7);
        let uv = pixel / glam::Vec2::new(self.size[0], self.size[1]);
        let mul = glam::Vec2::new(self.ndc_to_view[0], self.ndc_to_view[1]);
        let add = glam::Vec2::new(self.ndc_to_view[2], self.ndc_to_view[3]);
        let xy = (mul * uv + add) * z;
        let axis = |i: usize| glam::Vec3::from_slice(&self.axes[i][..3]);
        axis(0) * xy.x + axis(1) * xy.y + axis(2) * z
    }
}

/// Nominal bytes of the AO targets for a full resolution `size`: the four view depth mips, the
/// three `R8Unorm` targets and the final target, counted in
/// `Budgets::GPU_FRAME_RESOURCES_BYTES`.
pub(crate) fn ao_bytes(size: (u32, u32)) -> usize {
    let (w, h) = half_size(size);
    let texels = w as usize * h as usize;
    let depth: usize = (0..DEPTH_MIPS)
        .map(|m| (w >> m).max(1) as usize * (h >> m).max(1) as usize)
        .sum::<usize>()
        * crate::texel_bytes(DEPTH_FORMAT);
    depth + 3 * texels * crate::texel_bytes(WORKING_FORMAT) + texels * crate::texel_bytes(AO_FORMAT)
}

struct Layouts {
    shared: wgpu::BindGroupLayout,
    prefilter: wgpu::BindGroupLayout,
    gtao: wgpu::BindGroupLayout,
    denoise: wgpu::BindGroupLayout,
    prefilter_pipeline: wgpu::PipelineLayout,
    gtao_pipeline: wgpu::PipelineLayout,
    denoise_pipeline: wgpu::PipelineLayout,
}

fn layouts(device: &wgpu::Device) -> Layouts {
    use wgpu::ShaderStages as S;
    let unfilterable = |binding, visibility| wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    let storage = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: S::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: DEPTH_FORMAT,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    };
    let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries,
        })
    };
    let shared = layout(
        "ao shared",
        &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: S::COMPUTE | S::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(size_of::<AoUniform>() as u64),
            },
            count: None,
        }],
    );
    let prefilter = layout(
        "ao prefilter",
        &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: S::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            storage(1),
            storage(2),
            storage(3),
            storage(4),
        ],
    );
    let nearest = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: S::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
        count: None,
    };
    let gtao = layout(
        "ao main",
        &[
            unfilterable(0, S::FRAGMENT),
            unfilterable(1, S::FRAGMENT),
            nearest(2),
        ],
    );
    let denoise = layout(
        "ao denoise",
        &[
            unfilterable(0, S::FRAGMENT),
            unfilterable(1, S::FRAGMENT),
            unfilterable(2, S::FRAGMENT),
            nearest(3),
        ],
    );
    let pipeline = |label, groups: &[Option<&wgpu::BindGroupLayout>]| {
        device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: groups,
            immediate_size: 0,
        })
    };
    Layouts {
        prefilter_pipeline: pipeline("ao prefilter", &[Some(&shared), Some(&prefilter)]),
        gtao_pipeline: pipeline("ao main", &[Some(&shared), None, Some(&gtao)]),
        denoise_pipeline: pipeline("ao denoise", &[Some(&shared), None, None, Some(&denoise)]),
        shared,
        prefilter,
        gtao,
        denoise,
    }
}

struct Pipelines {
    prefilter: wgpu::ComputePipeline,
    gtao: wgpu::RenderPipeline,
    denoise: wgpu::RenderPipeline,
    finish: wgpu::RenderPipeline,
}

/// Every AO pipeline from one source, inside a validation error scope: all or nothing, so a bad
/// hot reload keeps the previous set (engineering rule 9).
fn build(device: &wgpu::Device, layouts: &Layouts, source: &str) -> Result<Pipelines, String> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ao.wgsl"),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
    });
    let prefilter = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("ao prefilter"),
        layout: Some(&layouts.prefilter_pipeline),
        module: &module,
        entry_point: Some("prefilter"),
        compilation_options: Default::default(),
        cache: None,
    });
    let render = |label, layout, entry, formats: &[wgpu::TextureFormat]| {
        let targets: Vec<_> = formats
            .iter()
            .map(|&format| {
                Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })
            })
            .collect();
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            multiview_mask: None,
            cache: None,
        })
    };
    let gtao = render(
        "ao main",
        &layouts.gtao_pipeline,
        "gtao_fs",
        &[WORKING_FORMAT, WORKING_FORMAT],
    );
    let denoise = render(
        "ao denoise",
        &layouts.denoise_pipeline,
        "denoise_fs",
        &[WORKING_FORMAT],
    );
    let finish = render(
        "ao final",
        &layouts.denoise_pipeline,
        "denoise_final_fs",
        &[AO_FORMAT],
    );
    match pollster::block_on(scope.pop()) {
        None => Ok(Pipelines {
            prefilter,
            gtao,
            denoise,
            finish,
        }),
        Some(error) => Err(error.to_string()),
    }
}

/// The half resolution targets and their bind groups, for one set of frame targets.
struct Targets {
    /// [`FrameTargets::generation`] the groups were built from.
    frame_generation: u64,
    half: (u32, u32),
    #[cfg(test)]
    depth: wgpu::Texture,
    visibility: wgpu::TextureView,
    edges: wgpu::TextureView,
    denoised: wgpu::TextureView,
    output: wgpu::TextureView,
    prefilter_group: wgpu::BindGroup,
    gtao_group: wgpu::BindGroup,
    denoise_group: wgpu::BindGroup,
    finish_group: wgpu::BindGroup,
}

impl Targets {
    fn new(
        device: &wgpu::Device,
        layouts: &Layouts,
        gather: &wgpu::Sampler,
        frame: &FrameTargets,
    ) -> Self {
        let half = half_size(frame.size);
        let texture = |label, format, mips, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: half.0,
                    height: half.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: mips,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC | usage,
                view_formats: &[],
            })
        };
        let attachment = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let depth = texture(
            "ao view depth",
            DEPTH_FORMAT,
            DEPTH_MIPS,
            wgpu::TextureUsages::STORAGE_BINDING,
        );
        let view = |t: &wgpu::Texture| t.create_view(&Default::default());
        let visibility = view(&texture("ao visibility", WORKING_FORMAT, 1, attachment));
        let edges = view(&texture("ao edges", WORKING_FORMAT, 1, attachment));
        let denoised = view(&texture("ao denoised", WORKING_FORMAT, 1, attachment));
        let output = view(&texture("ao", AO_FORMAT, 1, attachment));
        let depth_all = view(&depth);
        let mip = |level| {
            depth.create_view(&wgpu::TextureViewDescriptor {
                label: Some("ao view depth mip"),
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        let mips = [mip(0), mip(1), mip(2), mip(3)];
        // The views at bindings 0 onwards, then the gather sampler where the layout has one.
        let group = |label, layout, views: &[&wgpu::TextureView], sampler: bool| {
            let mut entries: Vec<_> = views
                .iter()
                .enumerate()
                .map(|(i, &v)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: wgpu::BindingResource::TextureView(v),
                })
                .collect();
            if sampler {
                entries.push(wgpu::BindGroupEntry {
                    binding: views.len() as u32,
                    resource: wgpu::BindingResource::Sampler(gather),
                });
            }
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &entries,
            })
        };
        Self {
            frame_generation: frame.generation,
            half,
            prefilter_group: group(
                "ao prefilter",
                &layouts.prefilter,
                &[&frame.depth, &mips[0], &mips[1], &mips[2], &mips[3]],
                false,
            ),
            gtao_group: group("ao main", &layouts.gtao, &[&depth_all, &frame.normal], true),
            denoise_group: group(
                "ao denoise",
                &layouts.denoise,
                &[&visibility, &edges, &depth_all],
                true,
            ),
            finish_group: group(
                "ao final",
                &layouts.denoise,
                &[&denoised, &edges, &depth_all],
                true,
            ),
            #[cfg(test)]
            depth,
            visibility,
            edges,
            denoised,
            output,
        }
    }
}

/// The AO targets and the passes that fill them.
pub(crate) struct AoPass {
    layouts: Layouts,
    pipelines: Pipelines,
    uniform: wgpu::Buffer,
    shared_group: wgpu::BindGroup,
    /// Nearest and clamped to the edge, for the gathers of the main and denoise passes.
    gather: wgpu::Sampler,
    /// 1 x 1, visibility 1: bound until the passes first run and whenever AO is off.
    unoccluded: wgpu::TextureView,
    targets: Option<Targets>,
    radius_m: f32,
    fade_m: f32,
    enabled: bool,
    /// Changes whenever the bound view changes (new targets, AO switched), so the lighting
    /// rebuilds its bind group.
    generation: u64,
}

impl AoPass {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let layouts = layouts(device);
        let pipelines =
            build(device, &layouts, AO_WGSL).expect("the built in AO shader must compile");
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ao uniform"),
            size: size_of::<AoUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shared_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ao shared"),
            layout: &layouts.shared,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            }],
        });
        let size = wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ao (unoccluded)"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: AO_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        // Visibility 1.0 (f16 0x3c00) and distance 0, which matches no surface, so the lookup
        // answers with the visibility of the nearest texel: 1.
        queue.write_texture(
            texture.as_image_copy(),
            &[0x00, 0x3c, 0x00, 0x00],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            size,
        );
        let defaults = LightingParams::default();
        let gather = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ao gather"),
            ..Default::default()
        });
        Self {
            layouts,
            pipelines,
            uniform,
            shared_group,
            gather,
            unoccluded: texture.create_view(&Default::default()),
            targets: None,
            radius_m: defaults.ao_radius_m as f32,
            fade_m: defaults.ao_fade_m as f32,
            enabled: true,
            generation: 0,
        }
    }

    /// Takes `ao_radius_m` and `ao_fade_m` of the lighting parameters, validated by
    /// [`LightingParams::validate`]; [`LightingParams::default`] until called.
    pub(crate) fn set_params(&mut self, lighting: &LightingParams) {
        self.radius_m = lighting.ao_radius_m as f32;
        self.fade_m = lighting.ao_fade_m as f32;
    }

    /// With AO off (`--no-ao`) the passes are skipped and the lighting binds the unoccluded 1 x 1
    /// target.
    pub(crate) fn set_enabled(&mut self, enabled: bool) {
        if enabled != self.enabled {
            self.enabled = enabled;
            self.generation += 1;
        }
    }

    /// Drops the half resolution targets of the old size; [`AoPass::encode`] creates the new ones.
    pub(crate) fn resize(&mut self, _device: &wgpu::Device, _width: u32, _height: u32) {
        if self.targets.take().is_some() {
            self.generation += 1;
        }
    }

    /// Writes the frame's uniform for frame targets of `size`.
    pub(crate) fn prepare_frame(
        &mut self,
        queue: &wgpu::Queue,
        frame: &FrameInput,
        size: (u32, u32),
    ) {
        if !self.enabled {
            return;
        }
        let uniform = AoUniform::new(frame.view_proj, size, self.radius_m, self.fade_m);
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
    }

    /// The AO passes after the G-buffer and before the lighting. Creates the half resolution
    /// targets on the first frame and whenever the frame targets change.
    pub(crate) fn encode(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        frame: &FrameTargets,
        timer: &mut GpuTimer,
    ) {
        if !self.enabled {
            return;
        }
        profiling::scope!("ao passes");
        if self
            .targets
            .as_ref()
            .is_none_or(|t| t.frame_generation != frame.generation)
        {
            self.targets = Some(Targets::new(device, &self.layouts, &self.gather, frame));
            self.generation += 1;
        }
        let Some(targets) = &self.targets else {
            return;
        };
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ao depth"),
                timestamp_writes: timer.compute_writes("ao depth"),
            });
            pass.set_pipeline(&self.pipelines.prefilter);
            pass.set_bind_group(0, &self.shared_group, &[]);
            pass.set_bind_group(1, &targets.prefilter_group, &[]);
            pass.dispatch_workgroups(targets.half.0.div_ceil(8), targets.half.1.div_ceil(8), 1);
        }
        let attachment = |view| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                    store: wgpu::StoreOp::Store,
                },
            })
        };
        let passes: [(
            &'static str,
            &wgpu::RenderPipeline,
            u32,
            &wgpu::BindGroup,
            Vec<_>,
        ); 3] = [
            (
                "ao",
                &self.pipelines.gtao,
                2,
                &targets.gtao_group,
                vec![attachment(&targets.visibility), attachment(&targets.edges)],
            ),
            (
                "ao denoise",
                &self.pipelines.denoise,
                3,
                &targets.denoise_group,
                vec![attachment(&targets.denoised)],
            ),
            (
                "ao final",
                &self.pipelines.finish,
                3,
                &targets.finish_group,
                vec![attachment(&targets.output)],
            ),
        ];
        for (name, pipeline, group_index, group, attachments) in passes {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(name),
                color_attachments: &attachments,
                depth_stencil_attachment: None,
                timestamp_writes: timer.render_writes(name),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.shared_group, &[]);
            pass.set_bind_group(group_index, group, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    /// Builds every AO pipeline from new `ao.wgsl` source; on any error the previous pipelines
    /// stay.
    pub(crate) fn reload(&mut self, device: &wgpu::Device, source: &str) -> Result<(), String> {
        self.pipelines = build(device, &self.layouts, source)?;
        Ok(())
    }

    /// The view the lighting binds: the final target, or the unoccluded 1 x 1 before the first
    /// frame and with AO off.
    pub(crate) fn view(&self) -> &wgpu::TextureView {
        match (&self.targets, self.enabled) {
            (Some(targets), true) => &targets.output,
            _ => &self.unoccluded,
        }
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }
}
