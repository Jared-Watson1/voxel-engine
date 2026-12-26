//! The lighting pass (D25, D39, D42): one fullscreen pass that lights the G-buffer, shades the
//! water over it, draws the sky and writes the HDR target once, pre-exposed (D41).
//!
//! The shader is one module assembled from seven files in [`LIGHTING_MODULES`] order: the
//! atmosphere (structs, group 0, LUT functions), the shadow lookup (D37), the local air
//! (D60), the AO lookup (D40),
//! the night sky (D43), the water (D33, D42) and the lighting itself, which calls the hooks the
//! others own. Each workstream edits its own file; the water's wave pattern pipeline compiles the
//! same module. A hot reload of any of the seven rebuilds both pipelines ([`crate::FramePasses`]).
//!
//! Bind groups: 0 is the atmosphere's shared group (uniforms, LUT sampler, transmittance and
//! multiple scattering LUTs, the exposure buffer); 2 the lighting inputs (irradiance, sky view
//! and aerial perspective LUTs, the G-buffer, depth, the sky SH buffer); 3 the lights in the
//! order frozen at the interface commit: 0 shadow array, 1 its comparison sampler, 2 far shadow
//! map, 3 AO, 4 water uniform, 5 river depth, 6 water level map, 7 its sampler, 8 wave pattern,
//! 9 its sampler, 10 star buckets, 11 shadow uniform; M4.6 adds 12 the river attribute target
//! and 14 the river look palette (13 is the wave pattern pipeline's storage view of the same
//! module), M5 16 the ship shadow maps and 17 their uniform (D85). Nineteen sampled textures
//! reach the fragment stage with the half resolution target at group 2 binding 7 and the river
//! attributes (M4.6), over the default limit of 16 ([`crate::SAMPLED_TEXTURES_PER_STAGE`] is
//! requested).
//!
//! The G-buffer carries the material model of D39: albedo rgb with the GGX roughness in alpha,
//! the unit normal with the cavity (the share of the ambient light the surface's small scale
//! hollows block) in w.

use crate::air::AIR_WGSL;
use crate::air::AirView;
use crate::ao::{AO_SAMPLE_WGSL, AoPass};
use crate::atmosphere::{ATMOSPHERE_WGSL, AtmospherePass, sampled_entry};
use crate::clouds::CloudPattern;
use crate::shadow::{SHADOW_SAMPLE_WGSL, ShadowPass, ShadowUniform};
use crate::ship::{ShipPass, ShipShadowUniform};
use crate::stars::{NIGHT_WGSL, StarBuffer};
use crate::timing::GpuTimer;
use crate::water::{WATER_WGSL, WaterPass, WaterUniform};
use crate::{FrameTargets, HDR_FORMAT};

/// Built in copy of `assets/shaders/lighting.wgsl`.
pub(crate) const LIGHTING_WGSL: &str = include_str!("../../../assets/shaders/lighting.wgsl");

/// The files of the lighting module, in the order they are concatenated.
pub(crate) const LIGHTING_MODULES: [&str; 7] = [
    "atmosphere.wgsl",
    "shadow_sample.wgsl",
    "air.wgsl",
    "ao_sample.wgsl",
    "night.wgsl",
    "water.wgsl",
    "lighting.wgsl",
];

/// The sources of the seven files of [`LIGHTING_MODULES`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LightingSources([String; 7]);

impl LightingSources {
    /// The built in copies.
    pub(crate) fn builtin() -> Self {
        Self(
            [
                ATMOSPHERE_WGSL,
                SHADOW_SAMPLE_WGSL,
                AIR_WGSL,
                AO_SAMPLE_WGSL,
                NIGHT_WGSL,
                WATER_WGSL,
                LIGHTING_WGSL,
            ]
            .map(str::to_owned),
        )
    }

    /// These sources with `file` replaced by `source`, `None` when `file` is not part of the
    /// module.
    pub(crate) fn with(&self, file: &str, source: &str) -> Option<Self> {
        let index = LIGHTING_MODULES.iter().position(|&f| f == file)?;
        let mut out = self.clone();
        out.0[index] = source.to_owned();
        Some(out)
    }

    /// The module source: the seven files joined in order.
    pub(crate) fn assembled(&self) -> String {
        self.0.join("\n")
    }
}

/// The built in lighting module source, for layout tests and pipelines that include it.
#[cfg(test)]
pub(crate) fn lighting_source() -> String {
    LightingSources::builtin().assembled()
}

/// The passes whose resources the lighting reads in group 3.
pub(crate) struct LightResources<'a> {
    pub shadow: &'a ShadowPass,
    pub ao: &'a AoPass,
    pub water: &'a WaterPass,
    pub stars: &'a StarBuffer,
    pub ship: &'a ShipPass,
}

impl LightResources<'_> {
    /// Changes whenever a resource of group 3 is replaced.
    fn key(&self, targets: &FrameTargets) -> [u64; 6] {
        [
            targets.generation,
            self.shadow.generation(),
            self.ao.generation(),
            self.water.level_generation(),
            self.stars.generation(),
            self.ship.generation(),
        ]
    }
}

fn entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty,
        count: None,
    }
}

fn texture(
    sample_type: wgpu::TextureSampleType,
    view_dimension: wgpu::TextureViewDimension,
) -> wgpu::BindingType {
    wgpu::BindingType::Texture {
        sample_type,
        view_dimension,
        multisampled: false,
    }
}

fn uniform(size: usize) -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Uniform,
        has_dynamic_offset: false,
        min_binding_size: wgpu::BufferSize::new(size as u64),
    }
}

/// A read only storage buffer.
pub(crate) fn read_only_storage() -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only: true },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

/// A G-buffer or depth target read with `textureLoad`.
pub(crate) fn gbuffer_entry(binding: u32, depth: bool) -> wgpu::BindGroupLayoutEntry {
    entry(
        binding,
        wgpu::ShaderStages::FRAGMENT,
        texture(
            if depth {
                wgpu::TextureSampleType::Depth
            } else {
                wgpu::TextureSampleType::Float { filterable: false }
            },
            wgpu::TextureViewDimension::D2,
        ),
    )
}

/// The water's entries of the lighting's group 3 (bindings 4 to 9, D42; 12 and 14, D52, D57).
fn water_entries() -> [wgpu::BindGroupLayoutEntry; 8] {
    use wgpu::ShaderStages as S;
    use wgpu::TextureViewDimension as D;
    let unfilterable = wgpu::TextureSampleType::Float { filterable: false };
    let filterable = wgpu::TextureSampleType::Float { filterable: true };
    [
        entry(4, S::FRAGMENT, uniform(size_of::<WaterUniform>())),
        entry(
            5,
            S::FRAGMENT,
            texture(wgpu::TextureSampleType::Depth, D::D2),
        ),
        entry(6, S::FRAGMENT, texture(unfilterable, D::D2Array)),
        entry(
            7,
            S::FRAGMENT,
            wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
        ),
        entry(8, S::FRAGMENT, texture(filterable, D::D3)),
        entry(
            9,
            S::FRAGMENT,
            wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        ),
        entry(
            12,
            S::FRAGMENT,
            texture(wgpu::TextureSampleType::Uint, D::D2),
        ),
        entry(14, S::FRAGMENT, uniform(crate::water::PALETTE_BYTES)),
    ]
}

/// Layers of the half resolution target (see `ambient_tex` in `lighting.wgsl`).
pub(crate) const AMBIENT_LAYERS: u32 = 3;
/// Format of the half resolution target.
pub(crate) const AMBIENT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Bytes of the half resolution target for a full resolution `size`.
pub(crate) fn ambient_bytes(size: (u32, u32)) -> usize {
    let (w, h) = crate::ao::half_size(size);
    w as usize * h as usize * 8 * AMBIENT_LAYERS as usize
}

/// The pipelines of the lighting module: the full resolution pass with every term per
/// pixel, the same pass reading the half resolution terms, the half resolution pass, the half resolution clouds and their
/// blending over the first two. All but the last come without fog and overcast and with them
/// (`WEATHER` in `atmosphere.wgsl`), and the first three without ships and with them (`SHIPS` in
/// `shadow_sample.wgsl`): the places of [`Variants`].
pub(crate) struct LightingPipelines {
    full: Variants,
    split: Variants,
    ambient: Variants,
    clouds_half: [wgpu::RenderPipeline; 2],
    /// Without and with `SHIPS`.
    clouds: [wgpu::RenderPipeline; 2],
}

/// A pipeline by weather, then by ships.
type Variants = [[wgpu::RenderPipeline; 2]; 2];

struct AmbientTarget {
    generation: u64,
    size: (u32, u32),
    _texture: wgpu::Texture,
    array: wgpu::TextureView,
    layers: [wgpu::TextureView; AMBIENT_LAYERS as usize],
}

impl AmbientTarget {
    fn new(device: &wgpu::Device, targets: &FrameTargets) -> Self {
        let (w, h) = crate::ao::half_size(targets.size);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("lighting ambient"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: AMBIENT_LAYERS,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: AMBIENT_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let array = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let layers = std::array::from_fn(|i| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: i as u32,
                array_layer_count: Some(1),
                ..Default::default()
            })
        });
        Self {
            generation: targets.generation,
            size: targets.size,
            _texture: texture,
            array,
            layers,
        }
    }
}

struct CloudTarget {
    generation: u64,
    size: (u32, u32),
    view: wgpu::TextureView,
}

impl CloudTarget {
    fn new(device: &wgpu::Device, targets: &FrameTargets) -> Self {
        let (width, height) = crate::ao::half_size(targets.size);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("clouds"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: AMBIENT_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        Self {
            generation: targets.generation,
            size: targets.size,
            view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
        }
    }
}

pub(crate) struct LightingPass {
    inputs_layout: wgpu::BindGroupLayout,
    lights_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    pipelines: LightingPipelines,
    sources: LightingSources,
    /// The half resolution clouds, made when the first are drawn, with their targets generation.
    cloud_target: Option<CloudTarget>,
    /// Whether the low frequency terms are shaded at half resolution (D39, D40, D44 as amended).
    half_res: bool,
    /// Whether the air holds clouds to draw (D60).
    clouds: bool,
    /// Whether the air holds fog or a closed deck (D60).
    weather: bool,
    /// Set by `--full-res-lighting`: the configuration can no longer turn the half resolution on.
    forbidden: bool,
    /// Picks the pipelines with or without `SHIPS` whatever the frame holds.
    #[cfg(test)]
    pub(crate) with_ships: Option<bool>,
    /// The half resolution target of [`AMBIENT_LAYERS`] layers, with the targets generation it
    /// was built for.
    ambient: Option<AmbientTarget>,
    /// A 1 x 1 stand in for the ambient target at binding 7 while the half resolution pass
    /// renders into it.
    ambient_dummy: wgpu::TextureView,
    /// Its first layer, the same for the cloud target at binding 10.
    cloud_dummy: wgpu::TextureView,
    /// The cloud layer's pattern and its repeating sampler (D60).
    cloud_pattern: wgpu::TextureView,
    cloud_sampler: wgpu::Sampler,
    /// Group 2 for the half resolution pass (the dummy at binding 7), with the generation.
    inputs_ambient: Option<(u64, wgpu::BindGroup)>,
    /// Group 2, with the targets generation it was built for.
    inputs: Option<(u64, wgpu::BindGroup)>,
    /// Group 3, with the key of [`LightResources`] it was built for.
    lights: Option<([u64; 6], wgpu::BindGroup)>,
}

impl LightingPass {
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        atmosphere: &AtmospherePass,
    ) -> Self {
        use wgpu::ShaderStages as S;
        use wgpu::TextureViewDimension as D;
        let inputs_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lighting inputs"),
            entries: &[
                sampled_entry(0, D::D2),
                sampled_entry(1, D::D2),
                sampled_entry(2, D::D3),
                gbuffer_entry(3, false),
                gbuffer_entry(4, false),
                gbuffer_entry(5, true),
                entry(6, S::FRAGMENT, read_only_storage()),
                entry(
                    7,
                    S::FRAGMENT,
                    texture(
                        wgpu::TextureSampleType::Float { filterable: true },
                        D::D2Array,
                    ),
                ),
                sampled_entry(8, D::D3),
                entry(
                    9,
                    S::FRAGMENT,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
                sampled_entry(10, D::D2),
            ],
        });
        let filterable = wgpu::TextureSampleType::Float { filterable: true };
        let [w4, w5, w6, w7, w8, w9, w12, w14] = water_entries();
        let lights_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lighting lights"),
            entries: &[
                entry(
                    0,
                    S::FRAGMENT,
                    texture(wgpu::TextureSampleType::Depth, D::D2Array),
                ),
                entry(
                    1,
                    S::FRAGMENT,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                ),
                entry(2, S::FRAGMENT, texture(filterable, D::D2Array)),
                entry(3, S::FRAGMENT, texture(filterable, D::D2)),
                w4,
                w5,
                w6,
                w7,
                w8,
                w9,
                entry(10, S::FRAGMENT, read_only_storage()),
                entry(11, S::FRAGMENT, uniform(size_of::<ShadowUniform>())),
                w12,
                w14,
                entry(
                    15,
                    S::FRAGMENT,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(
                    16,
                    S::FRAGMENT,
                    texture(wgpu::TextureSampleType::Depth, D::D2Array),
                ),
                entry(17, S::FRAGMENT, uniform(size_of::<ShipShadowUniform>())),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lighting"),
            bind_group_layouts: &[
                Some(&atmosphere.layouts.shared),
                None,
                Some(&inputs_layout),
                Some(&lights_layout),
            ],
            immediate_size: 0,
        });
        let sources = LightingSources::builtin();
        let pipelines = build(device, &pipeline_layout, &sources)
            .expect("the built in lighting shader must compile");
        let dummy = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("lighting ambient dummy"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: AMBIENT_LAYERS,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: AMBIENT_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let ambient_dummy = dummy.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let cloud_dummy = dummy.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2),
            array_layer_count: Some(1),
            ..Default::default()
        });
        Self {
            inputs_layout,
            lights_layout,
            pipeline_layout,
            pipelines,
            sources,
            half_res: true,
            clouds: false,
            weather: false,
            cloud_target: None,
            forbidden: false,
            #[cfg(test)]
            with_ships: None,
            ambient: None,
            ambient_dummy,
            cloud_dummy,
            cloud_pattern: CloudPattern::get().texture(device, queue),
            cloud_sampler: crate::clouds::sampler(device),
            inputs_ambient: None,
            inputs: None,
            lights: None,
        }
    }

    /// The module sources the pipeline was built from.
    pub(crate) fn sources(&self) -> &LightingSources {
        &self.sources
    }

    /// Builds the pipeline from `sources` without replacing anything.
    pub(crate) fn build(
        &self,
        device: &wgpu::Device,
        sources: &LightingSources,
    ) -> Result<LightingPipelines, String> {
        build(device, &self.pipeline_layout, sources)
    }

    /// Chooses between the half resolution shading of the low frequency terms and the full
    /// resolution reference (`LightingParams::half_res_ambient`).
    pub(crate) fn set_half_res(&mut self, half_res: bool) {
        self.half_res = half_res && !self.forbidden;
    }

    /// Draws only what the local air holds (D60).
    pub(crate) fn set_air(&mut self, air: &AirView) {
        self.clouds = air.draws_clouds();
        self.weather = air.has_weather();
    }

    /// Keeps the half resolution off whatever the configuration says (`--full-res-lighting`).
    pub(crate) fn forbid_half_res(&mut self) {
        self.forbidden = true;
        self.half_res = false;
    }

    /// Bytes of the half resolution targets now allocated.
    pub(crate) fn ambient_bytes(&self) -> usize {
        let clouds = self
            .cloud_target
            .as_ref()
            .map_or(0, |c| ambient_bytes(c.size) / AMBIENT_LAYERS as usize);
        self.ambient.as_ref().map_or(0, |a| ambient_bytes(a.size)) + clouds
    }

    /// Replaces the pipeline with one [`LightingPass::build`] made from `sources`.
    pub(crate) fn commit(&mut self, sources: LightingSources, pipelines: LightingPipelines) {
        self.sources = sources;
        self.pipelines = pipelines;
    }

    /// Replaces one file of the module; on any error the previous pipeline stays.
    #[cfg(test)]
    pub(crate) fn reload(
        &mut self,
        device: &wgpu::Device,
        file: &str,
        source: &str,
    ) -> Result<(), String> {
        let sources = self
            .sources
            .with(file, source)
            .ok_or_else(|| format!("{file} is not part of the lighting module"))?;
        let pipeline = self.build(device, &sources)?;
        self.commit(sources, pipeline);
        Ok(())
    }

    /// Lights the G-buffer and shades the water over it into `targets.hdr`, building groups 2
    /// and 3 when their resources changed. `parity` is the frame's parity; group 0 then carries the exposure buffer the
    /// previous frame wrote ([`AtmospherePass::shared_full`], D41).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        targets: &FrameTargets,
        atmosphere: &AtmospherePass,
        resources: &LightResources,
        parity: usize,
        timer: &mut GpuTimer,
    ) {
        profiling::scope!("lighting pass");
        #[cfg(test)]
        let ships = self.with_ships.unwrap_or(resources.ship.active());
        #[cfg(not(test))]
        let ships = resources.ship.active();
        let view = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        let sampler = |binding, sampler| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::Sampler(sampler),
        };
        let buffer = buffer_entry;
        if self.half_res
            && self
                .ambient
                .as_ref()
                .is_none_or(|a| a.generation != targets.generation || a.size != targets.size)
        {
            self.ambient = Some(AmbientTarget::new(device, targets));
            self.inputs = None;
        }
        if self.clouds
            && self
                .cloud_target
                .as_ref()
                .is_none_or(|c| c.generation != targets.generation || c.size != targets.size)
        {
            self.cloud_target = Some(CloudTarget::new(device, targets));
            self.inputs = None;
        }
        let ambient_generation = self.ambient.as_ref().map_or(0, |a| a.generation);
        if self
            .inputs
            .as_ref()
            .is_none_or(|(generation, _)| *generation != targets.generation + ambient_generation)
        {
            let (irradiance, sky_view, aerial) = atmosphere.lut_views();
            let ambient_view = self
                .ambient
                .as_ref()
                .map_or(&self.ambient_dummy, |a| &a.array);
            let cloud_view = self
                .cloud_target
                .as_ref()
                .map_or(&self.cloud_dummy, |c| &c.view);
            let make = |label, ambient_view: &wgpu::TextureView, cloud_view: &wgpu::TextureView| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout: &self.inputs_layout,
                    entries: &[
                        view(0, irradiance),
                        view(1, sky_view),
                        view(2, aerial),
                        view(3, &targets.albedo),
                        view(4, &targets.normal),
                        view(5, &targets.depth),
                        buffer(6, atmosphere.sky_sh_buffer()),
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: wgpu::BindingResource::TextureView(ambient_view),
                        },
                        view(8, &self.cloud_pattern),
                        sampler(9, &self.cloud_sampler),
                        wgpu::BindGroupEntry {
                            binding: 10,
                            resource: wgpu::BindingResource::TextureView(cloud_view),
                        },
                    ],
                })
            };
            let group = make("lighting inputs", ambient_view, cloud_view);
            let for_ambient = make(
                "lighting inputs (half resolution passes)",
                &self.ambient_dummy,
                &self.cloud_dummy,
            );
            self.inputs = Some((targets.generation + ambient_generation, group));
            self.inputs_ambient = Some((targets.generation, for_ambient));
        }
        let key = resources.key(targets);
        if self.lights.as_ref().is_none_or(|(k, _)| *k != key) {
            let water = resources.water.bindings();
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("lighting lights"),
                layout: &self.lights_layout,
                entries: &[
                    view(0, resources.shadow.maps()),
                    sampler(1, resources.shadow.sampler()),
                    view(2, resources.shadow.far()),
                    view(3, resources.ao.view()),
                    buffer(4, water.uniform),
                    view(5, &targets.river_depth),
                    view(6, water.level_map),
                    sampler(7, water.level_sampler),
                    view(8, water.wave_pattern),
                    sampler(9, water.wave_sampler),
                    buffer(10, resources.stars.buffer()),
                    buffer(11, resources.shadow.uniform()),
                    view(12, &targets.river_attributes),
                    buffer(14, water.palette),
                    buffer(15, water.coverage),
                    view(16, resources.ship.maps()),
                    buffer(17, resources.ship.shadow_uniform()),
                ],
            });
            self.lights = Some((key, group));
        }
        let (Some((_, inputs)), Some((_, lights))) = (&self.inputs, &self.lights) else {
            return;
        };
        let (weather, ships) = (usize::from(self.weather), usize::from(ships));
        if let (true, Some(ambient), Some((_, inputs_ambient))) =
            (self.half_res, &self.ambient, &self.inputs_ambient)
        {
            let attachment = |i: usize| {
                Some(wgpu::RenderPassColorAttachment {
                    view: &ambient.layers[i],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("lighting ambient"),
                color_attachments: &[attachment(0), attachment(1), attachment(2)],
                depth_stencil_attachment: None,
                timestamp_writes: timer.render_writes("lighting ambient"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipelines.ambient[weather][ships]);
            pass.set_bind_group(0, atmosphere.shared_full(parity), &[]);
            pass.set_bind_group(2, inputs_ambient, &[]);
            pass.set_bind_group(3, lights, &[]);
            pass.draw(0..3, 0..1);
        }
        if let (true, Some(target), Some((_, inputs_half))) =
            (self.clouds, &self.cloud_target, &self.inputs_ambient)
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("clouds"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: timer.render_writes("clouds"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipelines.clouds_half[weather]);
            pass.set_bind_group(0, atmosphere.shared_full(parity), &[]);
            pass.set_bind_group(2, inputs_half, &[]);
            pass.set_bind_group(3, lights, &[]);
            pass.draw(0..3, 0..1);
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("lighting"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &targets.hdr,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timer.render_writes("lighting"),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let split = self.half_res && self.ambient.is_some();
        pass.set_pipeline(if split {
            &self.pipelines.split[weather][ships]
        } else {
            &self.pipelines.full[weather][ships]
        });
        pass.set_bind_group(0, atmosphere.shared_full(parity), &[]);
        pass.set_bind_group(2, inputs, &[]);
        pass.set_bind_group(3, lights, &[]);
        pass.draw(0..3, 0..1);
        if self.clouds {
            pass.set_pipeline(&self.pipelines.clouds[ships]);
            pass.draw(0..3, 0..1);
        }
    }
}

fn buffer_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn build(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    sources: &LightingSources,
) -> Result<LightingPipelines, String> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("lighting.wgsl"),
        source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(sources.assembled())),
    });
    let make = |label: &str,
                fragment: &str,
                split: bool,
                weather: bool,
                ships: bool,
                targets: &[Option<wgpu::ColorTargetState>]| {
        let constants = [
            ("SPLIT_LIGHTING", f64::from(u8::from(split))),
            ("WEATHER", f64::from(u8::from(weather))),
            ("SHIPS", f64::from(u8::from(ships))),
        ];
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
                entry_point: Some(fragment),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
                targets,
            }),
            multiview_mask: None,
            cache: None,
        })
    };
    let target = |format| {
        Some(wgpu::ColorTargetState {
            format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })
    };
    let over = Some(wgpu::ColorTargetState {
        format: HDR_FORMAT,
        blend: Some(wgpu::BlendState {
            // Alpha holds what reaches the camera from the surface, for the light of the ships.
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                ..wgpu::BlendComponent::OVER
            },
            ..wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING
        }),
        write_mask: wgpu::ColorWrites::ALL,
    });
    let variants = |make: &dyn Fn(bool, bool) -> wgpu::RenderPipeline| {
        [false, true].map(|weather| [false, true].map(|ships| make(weather, ships)))
    };
    let pipelines = LightingPipelines {
        full: variants(&|weather, ships| {
            make(
                "lighting",
                "fs_main",
                false,
                weather,
                ships,
                &[target(HDR_FORMAT)],
            )
        }),
        split: variants(&|weather, ships| {
            make(
                "lighting (half resolution terms)",
                "fs_main",
                true,
                weather,
                ships,
                &[target(HDR_FORMAT)],
            )
        }),
        ambient: variants(&|weather, ships| {
            make(
                "lighting ambient",
                "fs_ambient",
                false,
                weather,
                ships,
                &std::array::from_fn::<_, { AMBIENT_LAYERS as usize }, _>(|_| {
                    target(AMBIENT_FORMAT)
                }),
            )
        }),
        clouds_half: [false, true].map(|weather| {
            make(
                "clouds",
                "fs_clouds_half",
                false,
                weather,
                false,
                &[target(AMBIENT_FORMAT)],
            )
        }),
        clouds: [false, true].map(|ships| {
            make(
                "clouds over the image",
                "fs_clouds",
                false,
                true,
                ships,
                std::slice::from_ref(&over),
            )
        }),
    };
    match pollster::block_on(scope.pop()) {
        None => Ok(pipelines),
        Some(error) => Err(error.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_module_is_the_seven_files_in_order() {
        let sources = LightingSources::builtin();
        let module = sources.assembled();
        let starts: Vec<usize> = [
            ATMOSPHERE_WGSL,
            SHADOW_SAMPLE_WGSL,
            AIR_WGSL,
            AO_SAMPLE_WGSL,
            NIGHT_WGSL,
            WATER_WGSL,
            LIGHTING_WGSL,
        ]
        .iter()
        .map(|s| module.find(s).expect("every file is in the module"))
        .collect();
        assert!(starts.windows(2).all(|w| w[0] < w[1]), "{starts:?}");
        let changed = sources
            .with("night.wgsl", "// night")
            .expect("a module file");
        assert!(changed.assembled().contains("// night"));
        assert!(!changed.assembled().contains(NIGHT_WGSL));
        assert!(sources.with("tonemap.wgsl", "").is_none());
    }

    #[test]
    fn the_module_validates_under_naga() {
        let module = wgpu::naga::front::wgsl::parse_str(&lighting_source()).expect("parses");
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validates");
        for entry in [
            "vs_main",
            "fs_main",
            "fs_clouds",
            "fs_clouds_half",
            "wave_pattern_main",
        ] {
            assert!(
                module.entry_points.iter().any(|e| e.name == entry),
                "{entry}"
            );
        }
    }

    /// A pixel whose normal was never written is lit as level ground, not to a NaN; terrain
    /// normals, longer than one by their level code, come out as unit vectors.
    #[test]
    fn a_missing_normal_is_the_local_up() {
        let Some((device, queue)) =
            crate::atmosphere::tests::headless_device(wgpu::Features::empty())
        else {
            eprintln!("no GPU adapter available, skipping a_missing_normal_is_the_local_up");
            return;
        };
        let probe = r"
@group(1) @binding(7) var<storage, read_write> probe_out: array<vec4<f32>>;

@compute @workgroup_size(1)
fn normal_probe() {
    let p = vec3<f32>(0.0, 3.0e5, 0.0);
    probe_out[0] = vec4<f32>(surface_normal(vec3<f32>(0.0), p), 0.0);
    probe_out[1] = vec4<f32>(surface_normal(vec3<f32>(0.0, 0.0, 1.0), p), 0.0);
    probe_out[2] = vec4<f32>(surface_normal(vec3<f32>(-17.0, 0.0, 0.0), p), 0.0);
}
";
        let values = run_probe(&device, &queue, probe, "normal_probe", None, 3);
        assert_eq!(values[0], [0.0, 1.0, 0.0, 0.0]);
        assert_eq!(values[1], [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(values[2], [-1.0, 0.0, 0.0, 0.0]);
    }

    /// The BRDF cases the probe integrates: GGX roughness and the cosine of the view angle.
    const LOBE_CASES: [(f32, f32); 8] = [
        (1.0, 1.0),
        (1.0, 0.5),
        (0.5, 1.0),
        (0.5, 0.5),
        (0.25, 1.0),
        (0.25, 0.5),
        (0.15, 1.0),
        (0.15, 0.5),
    ];

    /// The material model of D39 evaluated on the GPU by the lighting module's own functions,
    /// appended to it as a compute entry point: a white Lambert surface lit at normal incidence
    /// by an illuminance of 1 reflects 1 / pi, and the GGX lobe with its Fresnel factor at 1
    /// reflects under all of the light it receives (its directional albedo, integrated over the
    /// hemisphere), close to all of it when smooth and about half at roughness 1, where Smith's
    /// single scattering loses the most.
    #[test]
    fn the_brdf_conserves_energy() {
        let Some((device, queue)) =
            crate::atmosphere::tests::headless_device(wgpu::Features::empty())
        else {
            eprintln!("no GPU adapter available, skipping the_brdf_conserves_energy");
            return;
        };
        const THREADS: usize = 64;
        let cases: Vec<String> = LOBE_CASES
            .iter()
            .map(|(r, c)| format!("vec2<f32>({r:?}, {c:?})"))
            .collect();
        let probe = format!(
            r"
const PROBE_CASES = array<vec2<f32>, 8>({cases});
const PROBE_THREADS: u32 = {THREADS}u;
const PROBE_ROWS: u32 = 1024u;
const PROBE_COLUMNS: u32 = 1024u;
@group(1) @binding(7) var<storage, read_write> probe_out: array<vec4<f32>>;

@compute @workgroup_size({THREADS})
fn brdf_probe(@builtin(local_invocation_index) thread: u32) {{
    let n = vec3<f32>(0.0, 0.0, 1.0);
    if thread == 0u {{
        var white: SurfaceMaterial;
        white.albedo = vec3<f32>(1.0);
        white.roughness = 1.0;
        white.cavity = 0.0;
        white.glossy = true;
        let brdf = surface_brdf(n, n, n, white);
        probe_out[0] = vec4<f32>(brdf.diffuse, brdf.specular);
        probe_out[1] = vec4<f32>(reflect_light(n, n, n, white, vec3<f32>(1.0)), 0.0);
    }}
    // Midpoint rule over the hemisphere of light directions in (theta, phi); each thread takes
    // every PROBE_THREADS-th row of theta.
    let d_theta = 0.5 * PI / f32(PROBE_ROWS);
    let d_phi = 2.0 * PI / f32(PROBE_COLUMNS);
    var cases = PROBE_CASES;
    for (var k = 0u; k < 8u; k++) {{
        let case_k = cases[k];
        let v = vec3<f32>(sqrt(1.0 - case_k.y * case_k.y), 0.0, case_k.y);
        var sum = 0.0;
        for (var row = thread; row < PROBE_ROWS; row += PROBE_THREADS) {{
            let theta = (f32(row) + 0.5) * d_theta;
            let weight = cos(theta) * sin(theta) * d_theta * d_phi;
            for (var column = 0u; column < PROBE_COLUMNS; column++) {{
                let phi = (f32(column) + 0.5) * d_phi;
                let l = vec3<f32>(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta));
                sum += ggx_lobe(n, v, l, case_k.x) * weight;
            }}
        }}
        probe_out[2u + k * PROBE_THREADS + thread] = vec4<f32>(sum, 0.0, 0.0, 0.0);
    }}
}}
",
            cases = cases.join(", ")
        );
        let values = run_probe(
            &device,
            &queue,
            &probe,
            "brdf_probe",
            None,
            2 + LOBE_CASES.len() * THREADS,
        );
        let v = values.as_slice();

        let inv_pi = std::f32::consts::FRAC_1_PI;
        for c in 0..3 {
            assert!(
                (v[0][c] - inv_pi).abs() < 1.0e-6,
                "a white Lambert surface at E = 1 gives 1 / pi: {:?}",
                v[0]
            );
        }
        // At roughness 1 facing the light: D = 1 / pi, V = 1 / 4, F = 0.04.
        assert!(
            (v[0][3] - 0.04 * 0.25 * inv_pi).abs() < 1.0e-6,
            "specular {}",
            v[0][3]
        );
        assert!((v[1][0] - (inv_pi + v[0][3])).abs() < 1.0e-6, "{:?}", v[1]);
        for (k, (roughness, cos_view)) in LOBE_CASES.iter().enumerate() {
            let albedo: f32 = (0..THREADS).map(|t| v[2 + k * THREADS + t][0]).sum();
            eprintln!(
                "GGX directional albedo at roughness {roughness}, view cosine {cos_view}: {albedo:.4}"
            );
            assert!(albedo < 1.0 + 2.0e-3, "under 1: {albedo}");
            let floor = match *roughness {
                r if r >= 1.0 => 0.25,
                r if r >= 0.5 => 0.8,
                _ => 0.9,
            };
            assert!(
                albedo > floor,
                "roughness {roughness}: {albedo} over {floor}"
            );
        }
        // At alpha 1 D is 1 / pi and V is 1 / (2 (n.v + n.l)), so facing the view the integral
        // is that of mu / (1 + mu) over 0 to 1, 1 - ln 2.
        let facing: f32 = (0..THREADS).map(|t| v[2 + t][0]).sum();
        assert!(
            (facing - (1.0 - std::f32::consts::LN_2)).abs() < 2.0e-3,
            "roughness 1 facing the view: {facing}"
        );
    }

    /// Runs `entry` of the lighting module with `probe` appended, one workgroup, and returns the
    /// `values` vec4s it writes to `probe_out` at group 1 binding 7. `sky_sh` binds those
    /// coefficients at the sky SH's group 2 binding 6.
    fn run_probe(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        probe: &str,
        entry: &str,
        sky_sh: Option<&[[f32; 4]; 9]>,
        values: usize,
    ) -> Vec<[f32; 4]> {
        use wgpu::util::DeviceExt;
        let source = format!("{}\n{probe}", lighting_source());
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lighting probe"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("lighting probe"),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(error) = pollster::block_on(scope.pop()) {
            panic!("the probe compiles: {error}");
        }
        let size = (values * 16) as u64;
        let out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lighting probe out"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lighting probe readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lighting probe"),
            layout: &pipeline.get_bind_group_layout(1),
            entries: &[wgpu::BindGroupEntry {
                binding: 7,
                resource: out.as_entire_binding(),
            }],
        });
        let sh_group = sky_sh.map(|coefficients| {
            let sky_sh = crate::atmosphere::SkySh {
                coefficients: *coefficients,
                fog_light: [0.0; 4],
                fog_beam: [0.0; 4],
                cloud_light: [0.0; 4],
                cloud_sky: [0.0; 4],
            };
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lighting probe sky sh"),
                contents: bytemuck::bytes_of(&sky_sh),
                usage: wgpu::BufferUsages::STORAGE,
            });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("lighting probe sky sh"),
                layout: &pipeline.get_bind_group_layout(2),
                entries: &[wgpu::BindGroupEntry {
                    binding: 6,
                    resource: buffer.as_entire_binding(),
                }],
            })
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(1, &group, &[]);
            if let Some(sh_group) = &sh_group {
                pass.set_bind_group(2, sh_group, &[]);
            }
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out, 0, &readback, 0, size);
        queue.submit([encoder.finish()]);
        readback.map_async(wgpu::MapMode::Read, .., |r| r.expect("map"));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let data = readback.get_mapped_range(..).expect("mapped");
        bytemuck::cast_slice(&data).to_vec()
    }

    /// The sky SH shape against the convention `lighting.wgsl` documents (cosine convolved
    /// coefficients, the real basis with Y(1, 0) along z), evaluated by the module's own
    /// `sky_shapes`: a sky radiance uniform over the upper hemisphere about z, whose irradiance
    /// is pi (1 + n.z) / 2, gives the M3 hemisphere weighting 0.5 + 0.5 n.up for a pixel under
    /// the camera, and for a pixel a quarter of the way round the planet (its up along x) the
    /// rotation onto the camera's frame gives the same shape about its own up.
    #[test]
    fn the_sky_sh_shape_follows_the_convention() {
        let Some((device, queue)) =
            crate::atmosphere::tests::headless_device(wgpu::Features::empty())
        else {
            eprintln!("no GPU adapter available, skipping the_sky_sh_shape_follows_the_convention");
            return;
        };
        let pi = std::f32::consts::PI;
        let mut coefficients = [[0.0f32; 4]; 9];
        coefficients[0] = [0.5 * pi / 0.282_095; 4];
        coefficients[2] = [0.5 * pi / 0.488_603; 4];
        coefficients[0][3] = 0.0;
        coefficients[2][3] = 0.0;
        let probe = r"
@group(1) @binding(7) var<storage, read_write> probe_out: array<vec4<f32>>;

@compute @workgroup_size(1)
fn sh_probe() {
    var sky: SkyFrame;
    sky.up = vec3<f32>(0.0, 0.0, 1.0);
    sky.lut_camera = vec3<f32>(0.0, 0.0, 1.0);
    sky.sh = true;
    sky.directional = 1.0;
    sky.sharp = 0.0;
    let ups = array<vec3<f32>, 2>(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0));
    let ns = array<vec3<f32>, 4>(
        vec3<f32>(0.0, 0.0, 1.0),
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(0.0, 0.6, 0.8),
        vec3<f32>(0.0, -0.8, -0.6),
    );
    for (var u = 0u; u < 2u; u++) {
        for (var i = 0u; i < 4u; i++) {
            let up = ups[u];
            // The test normals are given about z; for the second pixel they are turned with it.
            var n = ns[i];
            if u == 1u {
                n = vec3<f32>(ns[i].z, ns[i].y, -ns[i].x);
            }
            let shapes = sky_shapes(n, n, up, sky);
            probe_out[u * 4u + i] = vec4<f32>(shapes.n, 0.5 + 0.5 * dot(n, up));
        }
    }
}
";
        let v = run_probe(&device, &queue, probe, "sh_probe", Some(&coefficients), 8);
        for (i, value) in v.iter().enumerate() {
            for c in 0..3 {
                assert!(
                    (value[c] - value[3]).abs() < 1.0e-4,
                    "case {i}: shape {value:?} against the hemisphere weighting {}",
                    value[3]
                );
            }
        }
    }

    /// The sky ambient's shape from the real sky SH at every camera height (D39): the camera's
    /// sky stands for the sky over the terrain only near the ground, and higher up its L2 fit
    /// reads several times the horizontal irradiance on a sideways normal (3 times at 6 km over
    /// the 600 km planet) and a negative one on an upward normal (20 to 32 km), which lit the
    /// terrain under a 28 km camera at over 1e10 times its radiance. With the fade of
    /// `sky_frame` (its constants, the formula restated here) no normal reads more than 2.5
    /// times the horizontal, at the 600 km design default and the 10 km planet, under a high
    /// and a low sun; with the shape forced fully directional the guard still bounds it.
    #[test]
    fn the_sky_shape_stays_bounded_at_every_altitude() {
        let Some((device, queue)) =
            crate::atmosphere::tests::headless_device(wgpu::Features::empty())
        else {
            eprintln!(
                "no GPU adapter available, skipping the_sky_shape_stays_bounded_at_every_altitude"
            );
            return;
        };
        use crate::atmosphere::tests::{frame_input, run_luts};
        use glam::Vec3;
        let mut normals = Vec::new();
        for x in -1..=1 {
            for y in -1..=1 {
                for z in -1..=1 {
                    if (x, y, z) != (0, 0, 0) {
                        normals.push(Vec3::new(x as f32, y as f32, z as f32).normalize());
                    }
                }
            }
        }
        let list = normals
            .iter()
            .map(|n| format!("vec3<f32>({:?}, {:?}, {:?})", n.x, n.y, n.z))
            .collect::<Vec<_>>()
            .join(", ");
        for radius_m in [600_000.0_f32, 10_000.0] {
            let mut pass = crate::atmosphere::AtmospherePass::new(&device, &queue);
            let params = vx_core::AtmosphereParams::default();
            pass.set_params(&params, f64::from(radius_m));
            let height_m = radius_m * params.height_fraction as f32;
            for sun in [Vec3::Y, Vec3::new(0.95, 0.31, 0.0)] {
                for fraction in [
                    0.0005_f32, 0.02, 0.04, 0.06, 0.1, 0.33, 0.47, 0.53, 1.0, 2.0,
                ] {
                    let altitude_m = fraction * height_m;
                    let frame = frame_input(radius_m, altitude_m, sun, Vec3::X, 64, 64);
                    run_luts(&device, &queue, &mut pass, &frame);
                    let coefficients = read_sky_sh(&device, &queue, pass.sky_sh_buffer());
                    for forced in [false, true] {
                        let directional = if forced {
                            "1.0".to_string()
                        } else {
                            format!(
                                "1.0 - smoothstep(DIRECTIONAL_SKY_BELOW * {height_m:?}, \
                                 HEMISPHERE_SKY_ABOVE * {height_m:?}, {altitude_m:?})"
                            )
                        };
                        let probe = format!(
                            r"
@group(1) @binding(7) var<storage, read_write> probe_out: array<vec4<f32>>;

@compute @workgroup_size(1)
fn shape_probe() {{
    var sky: SkyFrame;
    sky.up = vec3<f32>(0.0, 1.0, 0.0);
    sky.lut_camera = sky.up;
    sky.sh = true;
    sky.directional = {directional};
    sky.sharp = 0.0;
    let ns = array<vec3<f32>, {count}>({list});
    for (var i = 0u; i < {count}u; i++) {{
        let shapes = sky_shapes(ns[i], ns[i], sky.up, sky);
        probe_out[i] = vec4<f32>(shapes.n, sky.directional);
    }}
}}
",
                            count = normals.len()
                        );
                        let v = run_probe(
                            &device,
                            &queue,
                            &probe,
                            "shape_probe",
                            Some(&coefficients),
                            normals.len(),
                        );
                        let limit = if forced { 4.0 } else { 2.5 };
                        for (n, value) in normals.iter().zip(&v) {
                            for c in 0..3 {
                                assert!(
                                    value[c].is_finite() && (0.0..=limit).contains(&value[c]),
                                    "radius {radius_m} m, sun {sun}, altitude {altitude_m} m, \
                                     directional {}: shape {value:?} on the normal {n}",
                                    value[3]
                                );
                            }
                        }
                        if !forced && fraction >= 0.06 {
                            let up = v[normals.iter().position(|n| *n == Vec3::Y).unwrap()];
                            assert!(
                                value_is(up, 1.0),
                                "the hemisphere weighting up high: {up:?}"
                            );
                        }
                    }
                }
            }
        }

        fn value_is(v: [f32; 4], x: f32) -> bool {
            (0..3).all(|c| (v[c] - x).abs() < 1.0e-6)
        }

        fn read_sky_sh(
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            source: &wgpu::Buffer,
        ) -> [[f32; 4]; 9] {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sky sh readback"),
                size: source.size(),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(source, 0, &buffer, 0, source.size());
            queue.submit([encoder.finish()]);
            buffer.map_async(wgpu::MapMode::Read, .., |r| r.expect("map"));
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");
            let data = buffer.get_mapped_range(..).expect("mapped");
            bytemuck::pod_read_unaligned(&data[..144])
        }
    }

    /// Mean absolute difference per channel (of 255) and the share of channel values differing
    /// by more than 8, between two displays.
    fn image_difference(a: &[[u8; 3]], b: &[[u8; 3]]) -> (f64, f64) {
        assert_eq!(a.len(), b.len());
        let mut sum = 0.0;
        let mut over = 0usize;
        for (p, q) in a.iter().zip(b) {
            for c in 0..3 {
                let d = (i32::from(p[c]) - i32::from(q[c])).abs();
                sum += f64::from(d);
                over += usize::from(d > 8);
            }
        }
        let n = (a.len() * 3) as f64;
        (sum / n, over as f64 / n)
    }

    /// The half resolution path (`half_res_ambient` true) renders the same scene as the per
    /// pixel path within a small tolerance, with the switch at both values, on rolling terrain
    /// under the sky with the sun low enough for a shaded side.
    #[test]
    fn half_resolution_terms_match_the_full_resolution_pass() {
        use crate::atmosphere::tests::frame_input;
        use crate::water::tests::frames::Scene;
        use glam::Vec3;
        let Some(mut s) = Scene::new(160, 96) else {
            eprintln!("no GPU adapter available, skipping half_resolution_terms_match");
            return;
        };
        s.terrain(
            Vec3::new(-40.0, -5.0, -70.0),
            80.0,
            32,
            |x, z| 3.0 * ((x * 0.25).sin() + (z * 0.2).cos()),
            |_| 3,
        );
        for (sun, altitude) in [
            (Vec3::new(0.3, 0.8, 0.5), 2.0),
            (Vec3::new(0.8, 0.25, 0.3), 2.0),
            (Vec3::new(0.3, 0.8, 0.5), 400.0),
        ] {
            let frame = frame_input(
                600_000.0,
                altitude,
                sun,
                Vec3::new(0.0, -0.3, -1.0),
                s.width,
                s.height,
            );
            s.passes.lighting.set_half_res(false);
            s.render(&frame, 3);
            let full = s.read_display();
            s.passes.lighting.set_half_res(true);
            s.render(&frame, 3);
            let half = s.read_display();
            assert!(
                s.passes.lighting.ambient_bytes() > 0,
                "the half resolution target exists"
            );
            let (mean, over) = image_difference(&full, &half);
            eprintln!("sun {sun:?} altitude {altitude}: mean {mean:.3}, over 8: {over:.4}");
            assert!(mean < 1.5, "mean difference {mean} at altitude {altitude}");
            assert!(over < 0.02, "share over 8: {over} at altitude {altitude}");
        }
    }
}
