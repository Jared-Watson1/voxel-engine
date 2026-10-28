//! The water pass (D33): the ocean and lakes as an analytic surface per pixel from the planet's
//! water level map, river strips from the river depth target, shaded over the lit frame into the
//! second HDR target, and the view from under the water.
//!
//! `water.wgsl` is compiled appended to `atmosphere.wgsl` and `lighting.wgsl`, so it shares the
//! atmosphere's structs, LUT functions and lighting helpers, and binds the atmosphere's group 0
//! and the lighting pass's input group 2 (irradiance, sky view and aerial perspective LUTs and
//! the G-buffer) as they are; group 3 holds the [`WaterUniform`], the lit frame, the river depth
//! target and the level map. A hot reload of either of the two other files rebuilds this
//! pipeline too ([`WaterPass::reload_prelude`]).
//!
//! The level map is a `texture_2d_array` of six `R32Float` faces read with `textureLoad` and
//! blended in the shader: `R32Float` is filterable only with an optional feature, and a filtered
//! blend would mix the no water sentinel into the levels along every coast.
//!
//! The wave pattern is a sum of sines whose wave vectors are whole cycles over [`WAVE_PERIOD_M`]
//! along each body fixed axis and whose frequencies are whole cycles over
//! [`WATER_TIME_PERIOD_S`]. Its origin is the render origin modulo the period, recovered from the
//! frame inputs (the planet centre relative to the camera and the camera relative to the render
//! origin) and held until it jumps by a rebase, so the pattern is fixed to the ground while the
//! camera moves and wraps with the time without a seam.

use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};
use glam::{DQuat, DVec3, Mat4, Vec3};
use vx_core::Budgets;

use crate::atmosphere::{ATMOSPHERE_WGSL, AtmospherePass, LIGHTING_WGSL};
use crate::post::{texture_entry, uniform_entry};
use crate::timing::GpuTimer;
use crate::{FrameInput, FrameTargets, HDR_FORMAT};

pub(crate) const WATER_WGSL: &str = include_str!("../../../assets/shaders/water.wgsl");

/// The wave pattern repeats in time over this period. Callers wrap the simulation time to it in
/// f64 before converting to f32 for [`WaterView::time_s`], which keeps the f32 exact to well
/// under a millisecond and the pattern free of a jump at the wrap.
pub const WATER_TIME_PERIOD_S: f64 = 1024.0;

/// The wave pattern repeats over this length along each body fixed axis; the render origin
/// enters the shader only modulo it.
pub(crate) const WAVE_PERIOD_M: f64 = 256.0;

/// A move of the render origin implied by the frame inputs larger than this is a rebase. A rebase
/// moves it by at least `WorldConfig::origin_rebase_m` (1 km at the low end of its range); the
/// f32 rounding of the planet centre is centimetres at planetary distances.
const REBASE_DETECT_M: f64 = 100.0;

/// Number of sine waves, matching `WAVE_COUNT` in water.wgsl: three layers of four.
pub(crate) const WAVE_COUNT: usize = 12;

/// Standard gravity for the deep water dispersion `omega = sqrt(g k)` of the waves.
const GRAVITY_M_S2: f64 = 9.81;

/// The planet's water levels for the GPU: six faces of `(cells_per_face + 1)^2` nodes, face
/// major, row major, metres relative to the mean radius; a value under -1e30 means no water
/// (`PlanetAtlas::NO_WATER` in `vx_worldgen`). Sampled through the cube sphere mapping of D21.
#[derive(Debug, Clone, Copy)]
pub struct WaterLevelMap<'a> {
    pub cells_per_face: u32,
    pub layers: &'a [f32],
}

/// Per frame water inputs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaterView {
    /// Draw water at all (false before the atlas is ready and in tests without water).
    pub enabled: bool,
    /// Simulation time for the wave pattern, seconds (wrapped by the caller to keep f32 exact,
    /// see [`WATER_TIME_PERIOD_S`]).
    pub time_s: f32,
}

impl Default for WaterView {
    fn default() -> Self {
        Self {
            enabled: false,
            time_s: 0.0,
        }
    }
}

/// The look of the water (D33): per metre rates of the water path, linear albedos, the waves.
/// The defaults follow the art direction (Lay of the Land): saturated turquoise shallows over
/// pale sand going to a deep blue, a crisp white foam line at the shore, a gentle wave pattern
/// and high transparency in the shallows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaterLook {
    /// Shallow absorption: how fast the light from the bottom fades per metre of water path, per
    /// channel. Red goes first, so the bottom turns turquoise before it turns dark.
    pub absorption_shallow_per_m: Vec3,
    /// Deep absorption: how fast the water's own colour takes over per metre of path, per channel.
    /// Faster than the bottom fades in green and blue, so shallows saturate while they stay clear;
    /// a single physical extinction would turn a yellow sand green instead.
    pub absorption_deep_per_m: Vec3,
    /// Scattering colour: the linear albedo of deep water, lit like a horizontal surface.
    pub scattering: Vec3,
    /// Linear albedo of the foam.
    pub foam_albedo: Vec3,
    /// Water depth under which foam shows, metres.
    pub foam_depth_m: f32,
    /// Wave amplitude: the rms slope of the wave normal.
    pub wave_amplitude: f32,
    /// Wave scale: the wavelength of the largest waves, metres; two smaller layers follow at
    /// 0.45 and 0.2 of it.
    pub wave_scale_m: f32,
    /// Factor on the deep water phase speed of the waves.
    pub wave_speed: f32,
    /// Far field distance: the waves have flattened out at this distance, metres.
    pub far_field_m: f32,
    /// Blinn Phong exponent of the sun glint.
    pub glint_exponent: f32,
    /// Fresnel reflectance at normal incidence (0.02 for water).
    pub fresnel_f0: f32,
}

impl Default for WaterLook {
    fn default() -> Self {
        Self {
            absorption_shallow_per_m: Vec3::new(0.5, 0.09, 0.07),
            absorption_deep_per_m: Vec3::new(0.5, 0.15, 0.15),
            scattering: Vec3::new(0.01, 0.07, 0.36),
            foam_albedo: Vec3::new(0.85, 0.88, 0.9),
            foam_depth_m: 0.6,
            wave_amplitude: 0.08,
            wave_scale_m: 8.0,
            wave_speed: 0.6,
            far_field_m: 1_500.0,
            glint_exponent: 600.0,
            fresnel_f0: 0.02,
        }
    }
}

/// Matches `struct Water` in `assets/shaders/water.wgsl` (engineering rule 9).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct WaterUniform {
    /// x: time as a fraction of [`WATER_TIME_PERIOD_S`]. y: 1 when the level map is set (water
    /// enabled for it). z: cells per face of the level map, 0 without one. w: camera altitude
    /// above the mean radius in metres, computed in f64.
    pub params: [f32; 4],
    /// xyz: camera position modulo [`WAVE_PERIOD_M`] along each body fixed axis. w: 1 when river
    /// strips were drawn into the river depth target this frame.
    pub wave_origin: [f32; 4],
    /// rgb: [`WaterLook::absorption_shallow_per_m`]. w: highest level on the map.
    pub absorption_shallow: [f32; 4],
    /// rgb: [`WaterLook::absorption_deep_per_m`]. w: angular size of a pixel in radians.
    pub absorption_deep: [f32; 4],
    /// rgb: [`WaterLook::scattering`]. w: [`WaterLook::fresnel_f0`].
    pub scattering: [f32; 4],
    /// rgb: [`WaterLook::foam_albedo`]. w: [`WaterLook::foam_depth_m`].
    pub foam: [f32; 4],
    /// x: wave amplitude. y: wave scale. z: far field distance. w: glint exponent.
    pub waves: [f32; 4],
    /// Per wave, xyz: wave vector in cycles per metre. w: cycles per time period.
    pub wave_k: [[f32; 4]; WAVE_COUNT],
    /// Per wave, xyz: slope amplitude along the wave's direction. w: phase offset in cycles.
    pub wave_s: [[f32; 4]; WAVE_COUNT],
}

const _: () = assert!(size_of::<WaterUniform>() == 496);
const _: () = assert!(std::mem::offset_of!(WaterUniform, wave_origin) == 16);
const _: () = assert!(std::mem::offset_of!(WaterUniform, waves) == 96);
const _: () = assert!(std::mem::offset_of!(WaterUniform, wave_k) == 112);
const _: () = assert!(std::mem::offset_of!(WaterUniform, wave_s) == 304);
const _: () = assert!(Budgets::WATER_MS > 0.0);

/// Wave vectors and slope amplitudes for [`WaterUniform::wave_k`] and [`WaterUniform::wave_s`].
type WaveSet = ([[f32; 4]; WAVE_COUNT], [[f32; 4]; WAVE_COUNT]);

/// Per layer: wavelength over the wave scale, relative rms slope, and the axis and angle of a
/// rotation of the layer's tetrahedron of directions, so the layers do not line up.
const WAVE_LAYERS: [(f64, f64, [f64; 3], f64); 3] = [
    (1.0, 0.6, [0.0, 0.0, 1.0], 0.0),
    (0.45, 0.3, [0.36, 0.48, 0.8], 1.1),
    (0.2, 0.15, [0.8, -0.36, 0.48], 2.3),
];

/// Wavelength factors of the four waves within a layer, so no two share a length.
const WAVE_SPREAD: [f64; 4] = [1.0, 0.83, 1.17, 0.92];

/// The derived wave set. Directions are the vertices of a regular tetrahedron per layer, so at
/// any surface orientation at least three waves of each layer run along the surface. Wave
/// vectors are rounded to whole cycles over [`WAVE_PERIOD_M`] and frequencies to whole cycles
/// over [`WATER_TIME_PERIOD_S`], in f64.
fn wave_set(look: &WaterLook) -> WaveSet {
    let tetrahedron = [
        DVec3::new(1.0, 1.0, 1.0),
        DVec3::new(1.0, -1.0, -1.0),
        DVec3::new(-1.0, 1.0, -1.0),
        DVec3::new(-1.0, -1.0, 1.0),
    ];
    let share_norm = WAVE_LAYERS
        .iter()
        .map(|(_, share, _, _)| share * share)
        .sum::<f64>()
        .sqrt();
    // Four sines of slope amplitude a in a layer have an rms slope of a times sqrt(2).
    let per_wave = f64::from(look.wave_amplitude) / (share_norm * std::f64::consts::SQRT_2);
    let mut k_out = [[0.0f32; 4]; WAVE_COUNT];
    let mut s_out = [[0.0f32; 4]; WAVE_COUNT];
    let scale = f64::from(look.wave_scale_m.max(0.05));
    for (layer, (length, share, axis, angle)) in WAVE_LAYERS.iter().enumerate() {
        let rotation = DQuat::from_axis_angle(DVec3::from_array(*axis).normalize(), *angle);
        for (w, (direction, spread)) in tetrahedron.iter().zip(WAVE_SPREAD).enumerate() {
            let i = 4 * layer + w;
            let d = rotation * direction.normalize();
            let cycles = (d * (WAVE_PERIOD_M / (scale * length * spread))).round();
            let cycles = if cycles == DVec3::ZERO {
                DVec3::X
            } else {
                cycles
            };
            let k = cycles / WAVE_PERIOD_M;
            let omega = f64::from(look.wave_speed)
                * (GRAVITY_M_S2 * std::f64::consts::TAU * k.length()).sqrt();
            let time_cycles = (omega * WATER_TIME_PERIOD_S / std::f64::consts::TAU).round();
            let slope = k.normalize() * (per_wave * share);
            let phase = (i as f64 * 0.618_033_988_75).fract();
            k_out[i] = [k.x as f32, k.y as f32, k.z as f32, time_cycles as f32];
            s_out[i] = [slope.x as f32, slope.y as f32, slope.z as f32, phase as f32];
        }
    }
    (k_out, s_out)
}

/// Angular size of a pixel from the projection's vertical focal scale (the view is rotation
/// only, so the second row of the upper 3 x 3 block keeps it).
fn pixel_angle_rad(view_proj: Mat4, height: u32) -> f32 {
    let focal = view_proj.row(1).truncate().length().max(1.0e-6);
    2.0 / (focal * height.max(1) as f32)
}

pub(crate) struct WaterPass {
    look: WaterLook,
    waves: WaveSet,
    uniform: wgpu::Buffer,
    inputs_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    pipeline: wgpu::RenderPipeline,
    level_view: wgpu::TextureView,
    /// Cells per face of the uploaded map, 0 before any upload.
    level_cells: u32,
    max_level_m: f32,
    level_generation: u64,
    /// Group 3, with the targets generation and the level map generation it was built for.
    inputs: Option<(u64, u64, wgpu::BindGroup)>,
    view: WaterView,
    rivers: bool,
    /// The render origin recovered from the frame inputs, held until a rebase moves it.
    origin_m: Option<DVec3>,
    atmosphere_source: String,
    lighting_source: String,
    water_source: String,
}

impl WaterPass {
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        atmosphere: &AtmospherePass,
    ) -> Self {
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("water uniform"),
            size: size_of::<WaterUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let inputs_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water inputs"),
            entries: &[
                uniform_entry(0),
                texture_entry(1, false),
                texture_entry(2, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("water"),
            bind_group_layouts: &[
                Some(&atmosphere.layouts.shared),
                None,
                Some(&atmosphere.layouts.lighting_inputs),
                Some(&inputs_layout),
            ],
            immediate_size: 0,
        });
        let pipeline = water_pipeline(
            device,
            &pipeline_layout,
            ATMOSPHERE_WGSL,
            LIGHTING_WGSL,
            WATER_WGSL,
        )
        .expect("the built in water shader must compile");
        let look = WaterLook::default();
        Self {
            waves: wave_set(&look),
            look,
            uniform,
            inputs_layout,
            pipeline_layout,
            pipeline,
            level_view: level_texture(device, queue, 0, &[f32::MIN; 6]),
            level_cells: 0,
            max_level_m: f32::MIN,
            level_generation: 0,
            inputs: None,
            view: WaterView::default(),
            rivers: false,
            origin_m: None,
            atmosphere_source: ATMOSPHERE_WGSL.to_owned(),
            lighting_source: LIGHTING_WGSL.to_owned(),
            water_source: WATER_WGSL.to_owned(),
        }
    }

    /// Uploads the level map; a map of the wrong length or one the device cannot hold is logged
    /// and the previous map stays.
    pub(crate) fn set_level_map(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        map: &WaterLevelMap,
    ) {
        let edge = map.cells_per_face as usize + 1;
        let nodes = edge * edge * 6;
        if map.cells_per_face == 0 || map.layers.len() != nodes {
            tracing::error!(
                "water level map has {} values, expected {nodes} for {} cells per face",
                map.layers.len(),
                map.cells_per_face
            );
            return;
        }
        let limit = device.limits().max_texture_dimension_2d;
        if edge as u32 > limit {
            tracing::error!(
                "water level map of {edge} nodes per edge exceeds the {limit} texel limit; \
                 keeping the previous map"
            );
            return;
        }
        self.level_view = level_texture(device, queue, map.cells_per_face, map.layers);
        self.level_cells = map.cells_per_face;
        self.max_level_m = map
            .layers
            .iter()
            .copied()
            .filter(|&l| l > -1.0e30)
            .fold(f32::MIN, f32::max);
        self.level_generation += 1;
    }

    pub(crate) fn set_look(&mut self, look: &WaterLook) {
        self.look = *look;
        self.waves = wave_set(look);
    }

    /// Whether the pass runs this frame: water enabled and either a level map or river strips
    /// to draw. Otherwise the tonemap reads the lit frame directly.
    pub(crate) fn runs(&self, frame: &FrameInput, rivers: bool) -> bool {
        frame.water.enabled && (self.level_cells > 0 || rivers)
    }

    /// Writes the frame's uniform when the pass runs; `rivers` says whether the river depth pass
    /// draws strips this frame.
    pub(crate) fn prepare_frame(
        &mut self,
        queue: &wgpu::Queue,
        frame: &FrameInput,
        height: u32,
        rivers: bool,
    ) {
        self.view = frame.water;
        self.rivers = rivers;
        if !self.runs(frame, rivers) {
            return;
        }
        let uniform = self.uniform(frame, height);
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
    }

    fn uniform(&mut self, frame: &FrameInput, height: u32) -> WaterUniform {
        let centre = frame.planet.centre_m.as_dvec3();
        let camera_offset = frame.camera_offset_m.as_dvec3();
        let implied_origin = -centre - camera_offset;
        let origin = match self.origin_m {
            Some(o) if o.distance(implied_origin) < REBASE_DETECT_M => o,
            _ => {
                self.origin_m = Some(implied_origin);
                implied_origin
            }
        };
        let phase = (origin + camera_offset).map(|c| c.rem_euclid(WAVE_PERIOD_M));
        let altitude_m = centre.length() - f64::from(frame.planet.radius_m);
        let time = (f64::from(frame.water.time_s) / WATER_TIME_PERIOD_S).rem_euclid(1.0);
        let look = &self.look;
        let rgb = |v: Vec3, w: f32| v.extend(w).to_array();
        WaterUniform {
            params: [
                time as f32,
                if self.level_cells > 0 { 1.0 } else { 0.0 },
                self.level_cells as f32,
                altitude_m as f32,
            ],
            wave_origin: phase
                .as_vec3()
                .extend(if self.rivers { 1.0 } else { 0.0 })
                .to_array(),
            absorption_shallow: rgb(look.absorption_shallow_per_m, self.max_level_m),
            absorption_deep: rgb(
                look.absorption_deep_per_m,
                pixel_angle_rad(frame.view_proj, height),
            ),
            scattering: rgb(look.scattering, look.fresnel_f0),
            foam: rgb(look.foam_albedo, look.foam_depth_m),
            waves: [
                look.wave_amplitude,
                look.wave_scale_m,
                look.far_field_m,
                look.glint_exponent,
            ],
            wave_k: self.waves.0,
            wave_s: self.waves.1,
        }
    }

    /// Shades the water from the lit frame into `targets.hdr_water`. Runs after the lighting
    /// pass, whose input group it binds; returns false (nothing encoded) when that group does
    /// not exist yet.
    pub(crate) fn encode(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        targets: &FrameTargets,
        atmosphere: &AtmospherePass,
        timer: &mut GpuTimer,
    ) -> bool {
        let Some((_, lighting_inputs)) = &atmosphere.lighting_inputs else {
            return false;
        };
        profiling::scope!("water pass");
        if self.inputs.as_ref().is_none_or(|(generation, level, _)| {
            *generation != targets.generation || *level != self.level_generation
        }) {
            let view = |binding, view| wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::TextureView(view),
            };
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("water inputs"),
                layout: &self.inputs_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform.as_entire_binding(),
                    },
                    view(1, &targets.hdr),
                    view(2, &targets.river_depth),
                    view(3, &self.level_view),
                ],
            });
            self.inputs = Some((targets.generation, self.level_generation, group));
        }
        let Some((_, _, inputs)) = &self.inputs else {
            return false;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("water"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &targets.hdr_water,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timer.render_writes("water"),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &atmosphere.shared_full, &[]);
        pass.set_bind_group(2, lighting_inputs, &[]);
        pass.set_bind_group(3, inputs, &[]);
        pass.draw(0..3, 0..1);
        true
    }

    /// New `water.wgsl` source. All or nothing: on any error the previous pipeline stays.
    pub(crate) fn reload(&mut self, device: &wgpu::Device, source: &str) -> Result<(), String> {
        self.pipeline = water_pipeline(
            device,
            &self.pipeline_layout,
            &self.atmosphere_source,
            &self.lighting_source,
            source,
        )?;
        self.water_source = source.to_owned();
        Ok(())
    }

    /// Rebuilds the pipeline after `atmosphere.wgsl` or `lighting.wgsl` changed (a `None` keeps
    /// that part). All or nothing: on any error the previous pipeline and sources stay.
    pub(crate) fn reload_prelude(
        &mut self,
        device: &wgpu::Device,
        atmosphere: Option<&str>,
        lighting: Option<&str>,
    ) -> Result<(), String> {
        let atmosphere = atmosphere.unwrap_or(&self.atmosphere_source).to_owned();
        let lighting = lighting.unwrap_or(&self.lighting_source).to_owned();
        self.pipeline = water_pipeline(
            device,
            &self.pipeline_layout,
            &atmosphere,
            &lighting,
            &self.water_source,
        )?;
        self.atmosphere_source = atmosphere;
        self.lighting_source = lighting;
        Ok(())
    }
}

/// The level map as a six layer `R32Float` array of `(cells + 1)^2` texels per layer, texel
/// `(i, j)` of layer `face` holding node `(i, j)` of that face.
fn level_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    cells: u32,
    layers: &[f32],
) -> wgpu::TextureView {
    let edge = cells + 1;
    let size = wgpu::Extent3d {
        width: edge,
        height: edge,
        depth_or_array_layers: 6,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("water level map"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        texture.as_image_copy(),
        bytemuck::cast_slice(layers),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(edge * 4),
            rows_per_image: Some(edge),
        },
        size,
    );
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

/// A fullscreen pipeline (`water_vs`, `water_fs`) from the three appended sources, inside a
/// validation error scope so a bad hot reload returns an error instead of aborting.
fn water_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    atmosphere: &str,
    lighting: &str,
    water: &str,
) -> Result<wgpu::RenderPipeline, String> {
    let source = format!("{atmosphere}\n{lighting}\n{water}");
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("water.wgsl"),
        source: wgpu::ShaderSource::Wgsl(Cow::Owned(source)),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("water"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("water_vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("water_fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });
    match pollster::block_on(scope.pop()) {
        None => Ok(pipeline),
        Some(error) => Err(error.to_string()),
    }
}

#[cfg(test)]
mod tests;
