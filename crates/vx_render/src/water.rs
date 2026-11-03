//! The water pass (D33): the ocean and lakes as an analytic surface per pixel from the planet's
//! water level map, river strips from the river depth target, shaded over the lit frame into the
//! second HDR target, and the view from under the water.
//!
//! `water.wgsl` is compiled appended to `atmosphere.wgsl` and `lighting.wgsl`, so it shares the
//! atmosphere's structs, LUT functions and lighting helpers, and binds the atmosphere's group 0
//! and the lighting pass's input group 2 (irradiance, sky view and aerial perspective LUTs and
//! the G-buffer) as they are; group 3 holds the [`WaterUniform`], the lit frame, the river depth
//! target, the level map and the wave pattern. A hot reload of either of the two other files
//! rebuilds this pipeline too ([`WaterPass::reload_prelude`]).
//!
//! The level map is a `texture_2d_array` of six `Rg32Float` faces (the level and the depth
//! allowance) gathered and blended in the shader: 32 bit floats are filterable only with an
//! optional feature, and a filtered blend would mix the no water sentinel into the levels along
//! every coast.
//!
//! The wave normal comes from three layers of one periodic 3D pattern texture (written once by a
//! compute entry point of water.wgsl): each layer's scale is a whole number of pattern periods
//! over [`WAVE_PERIOD_M`] along each body fixed axis and its drift a whole number of periods over
//! [`WATER_TIME_PERIOD_S`]. The pattern's origin is the render origin modulo the period,
//! recovered from the frame inputs (the planet centre relative to the camera and the camera
//! relative to the render origin) and held until it jumps by a rebase, so the waves stay fixed
//! to the ground while the camera moves and wrap with the time without a seam.

use std::borrow::Cow;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::{DVec3, Mat4, Vec3};
use vx_core::Budgets;

use crate::atmosphere::{ATMOSPHERE_WGSL, AtmospherePass, LIGHTING_WGSL};
use crate::timing::GpuTimer;
use crate::{FrameInput, FrameTargets, HDR_FORMAT, texel_bytes};

pub(crate) const WATER_WGSL: &str = include_str!("../../../assets/shaders/water.wgsl");

/// The wave pattern repeats in time over this period. Callers wrap the simulation time to it in
/// f64 before converting to f32 for [`WaterView::time_s`], which keeps the f32 exact to well
/// under a millisecond and the waves free of a jump at the wrap.
pub const WATER_TIME_PERIOD_S: f64 = 1024.0;

/// The wave pattern repeats over this length along each body fixed axis; the render origin
/// enters the shader only modulo it.
pub(crate) const WAVE_PERIOD_M: f64 = 256.0;

/// A move of the render origin implied by the frame inputs larger than this is a rebase. A rebase
/// moves it by at least `WorldConfig::origin_rebase_m` (1 km at the low end of its range); the
/// f32 rounding of the planet centre is centimetres at planetary distances.
const REBASE_DETECT_M: f64 = 100.0;

/// Texels per edge of the 3D wave pattern texture, matching `WAVE_PATTERN_SIZE` in water.wgsl.
pub(crate) const WAVE_PATTERN_SIZE: u32 = 64;
/// Filterable and storage writable without optional features, a quarter of the bandwidth of
/// `Rgba32Float`; the pattern is scaled into the snorm range (`PATTERN_SCALE` in water.wgsl).
const WAVE_PATTERN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Snorm;
/// Format of the water level map texture: level and depth allowance per node.
const LEVEL_MAP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Float;

/// Nominal bytes of the 3D wave pattern texture (one mip).
pub(crate) fn wave_pattern_bytes() -> usize {
    (WAVE_PATTERN_SIZE as usize).pow(3) * texel_bytes(WAVE_PATTERN_FORMAT)
}

/// Nominal bytes of the level map texture for `cells` cells per face: six layers of
/// `(cells + 1)^2` texels (one mip).
pub(crate) fn level_map_bytes(cells: u32) -> usize {
    6 * (cells as usize + 1).pow(2) * texel_bytes(LEVEL_MAP_FORMAT)
}

/// Mean and largest length of the pattern's sines in cycles per pattern period (3.5 to 6.5 in
/// `pattern_cycles` of water.wgsl).
const PATTERN_MEAN_CYCLES: f64 = 5.0;
const PATTERN_MAX_CYCLES: f64 = 6.5;

/// Per wave layer: wavelength over the wave scale, share of the rms slope, and the direction the
/// layer drifts in (body fixed; its part along the local up makes the pattern change in place).
const WAVE_LAYERS: [(f64, f64, [f64; 3]); 2] =
    [(1.0, 0.8, [0.8, 0.1, -0.6]), (0.3, 1.0, [-0.5, 0.7, 0.5])];

/// Standard gravity for the deep water phase speed `sqrt(g lambda / 2 pi)` of the drift.
const GRAVITY_M_S2: f64 = 9.81;

/// The planet's water for the GPU: six faces of `(cells_per_face + 1)^2` nodes, face major, row
/// major, each the water level in metres relative to the mean radius (under -1e30: no water,
/// `PlanetAtlas::NO_WATER` in `vx_worldgen`) and the depth allowance of
/// `PlanetAtlas::water_depth_layers` (how far under the level the water may reach there). Sampled
/// through the cube sphere mapping of D21. Built with [`WaterLevelMap::new`] off the main thread
/// (millions of nodes); shared, not copied, by the renderer.
#[derive(Debug, Clone)]
pub struct WaterLevelMap {
    /// Cells per face edge of the grid; every face holds `cells_per_face + 1` nodes per edge.
    pub cells_per_face: u32,
    /// `[level, depth allowance]` per node.
    pub nodes: Arc<[[f32; 2]]>,
    /// Highest level on the map, `f32::MIN` without water.
    pub max_level_m: f32,
}

impl WaterLevelMap {
    /// Interleaves the levels and the depth allowances and finds the highest level.
    pub fn new(cells_per_face: u32, levels: &[f32], depths: &[f32]) -> Self {
        let nodes: Arc<[[f32; 2]]> = levels.iter().zip(depths).map(|(&l, &d)| [l, d]).collect();
        let max_level_m = levels
            .iter()
            .copied()
            .filter(|&l| l > -1.0e30)
            .fold(f32::MIN, f32::max);
        Self {
            cells_per_face,
            nodes,
            max_level_m,
        }
    }
}

/// Per frame water inputs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaterView {
    /// Draw water at all (false before the atlas is ready and in tests without water).
    pub enabled: bool,
    /// Simulation time for the wave pattern, seconds (wrapped by the caller to keep f32 exact,
    /// see [`WATER_TIME_PERIOD_S`]).
    pub time_s: f32,
    /// Camera altitude above the mean radius in metres from the caller's f64 position; `None`
    /// takes it from the f32 planet centre of the frame, which is off by centimetres far from the
    /// origin and moves the foam line on a gentle beach by metres.
    pub camera_altitude_m: Option<f64>,
}

impl Default for WaterView {
    fn default() -> Self {
        Self {
            enabled: false,
            time_s: 0.0,
            camera_altitude_m: None,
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
    /// Wave scale: the mean wavelength of the larger of the two wave layers, metres; the smaller
    /// follows at 0.3 of it.
    pub wave_scale_m: f32,
    /// Factor on the deep water phase speed at which each wave layer drifts.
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
            wave_amplitude: 0.06,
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
    /// x: time as a fraction of [`WATER_TIME_PERIOD_S`]. y: 1 when the level map is set (the
    /// water enabled for it). z: cells per face of the level map, 0 without one. w: highest
    /// level on the map.
    pub params: [f32; 4],
    /// xyz: camera position relative to the planet centre. w: camera altitude above the mean
    /// radius in metres, computed in f64.
    pub camera: [f32; 4],
    /// xyz: the view ray through the screen centre at the near plane. w: angular size of a pixel.
    pub ray_centre: [f32; 4],
    /// xyz: the change of that ray per unit of x in normalised device coordinates. w: height of
    /// the atmosphere.
    pub ray_dx: [f32; 4],
    /// xyz: its change per unit of y. w: unused.
    pub ray_dy: [f32; 4],
    /// xyz: unit camera forward. w: near plane distance of the reverse-Z projection.
    pub forward: [f32; 4],
    /// xyz: up at the camera the sky view LUT is computed for. w: zenith angle of its horizon.
    pub sky_up: [f32; 4],
    /// xyz: unit horizontal direction towards the sun there. w: 1 when the sun is off the zenith.
    pub sky_sun: [f32; 4],
    /// x: 1 when the camera is inside the atmosphere. y: angular radius of the atmosphere seen
    /// from the camera (pi inside it). z: water level over the camera ([`water_at`]), `NO_LEVEL`
    /// without water or beyond the depth allowance. w: unused.
    pub air: [f32; 4],
    /// xyz: camera position modulo [`WAVE_PERIOD_M`] along each body fixed axis. w: 1 when river
    /// strips were drawn into the river depth target this frame.
    pub wave_origin: [f32; 4],
    /// rgb: [`WaterLook::absorption_shallow_per_m`]. w: unused.
    pub absorption_shallow: [f32; 4],
    /// rgb: [`WaterLook::absorption_deep_per_m`]. w: unused.
    pub absorption_deep: [f32; 4],
    /// rgb: [`WaterLook::scattering`]. w: [`WaterLook::fresnel_f0`].
    pub scattering: [f32; 4],
    /// rgb: [`WaterLook::foam_albedo`]. w: [`WaterLook::foam_depth_m`].
    pub foam: [f32; 4],
    /// x: wave amplitude. y: wave scale. z: far field distance. w: glint exponent.
    pub waves: [f32; 4],
    /// Per layer, x: pattern periods per metre. y: slope amplitude. z: highest frequency in
    /// cycles per metre. w: unused.
    pub wave_layers: [[f32; 4]; 2],
    /// Per layer, xyz: drift in pattern periods per time period (whole numbers). w: unused.
    pub wave_drift: [[f32; 4]; 2],
}

const _: () = assert!(size_of::<WaterUniform>() == 304);
const _: () = assert!(std::mem::offset_of!(WaterUniform, camera) == 16);
const _: () = assert!(std::mem::offset_of!(WaterUniform, wave_origin) == 144);
const _: () = assert!(std::mem::offset_of!(WaterUniform, waves) == 224);
const _: () = assert!(std::mem::offset_of!(WaterUniform, wave_layers) == 240);
const _: () = assert!(std::mem::offset_of!(WaterUniform, wave_drift) == 272);
const _: () = assert!(Budgets::WATER_MS > 0.0);

/// Scales and drifts of the wave layers, for [`WaterUniform::wave_layers`] and
/// [`WaterUniform::wave_drift`].
type WaveLayers = ([[f32; 4]; 2], [[f32; 4]; 2]);

/// The layer scales and drifts: a whole number of pattern periods over [`WAVE_PERIOD_M`] per
/// layer, and drifts at the deep water phase speed of the layer's mean wavelength rounded to a
/// whole number of periods over [`WATER_TIME_PERIOD_S`], all in f64.
fn wave_layers(look: &WaterLook) -> WaveLayers {
    let share_norm = WAVE_LAYERS
        .iter()
        .map(|(_, share, _)| share * share)
        .sum::<f64>()
        .sqrt();
    let scale = f64::from(look.wave_scale_m.max(0.01));
    let mut layers = [[0.0f32; 4]; 2];
    let mut drifts = [[0.0f32; 4]; 2];
    for (i, (length, share, direction)) in WAVE_LAYERS.iter().enumerate() {
        let wavelength = scale * length;
        let periods = (WAVE_PERIOD_M / (wavelength * PATTERN_MEAN_CYCLES))
            .round()
            .max(1.0);
        let period = WAVE_PERIOD_M / periods;
        let slope = f64::from(look.wave_amplitude) * share / share_norm;
        layers[i] = [
            (1.0 / period) as f32,
            slope as f32,
            (PATTERN_MAX_CYCLES / period) as f32,
            0.0,
        ];
        let speed =
            f64::from(look.wave_speed) * (GRAVITY_M_S2 * wavelength / std::f64::consts::TAU).sqrt();
        let drift = (DVec3::from_array(*direction).normalize()
            * (speed * WATER_TIME_PERIOD_S / period))
            .round();
        drifts[i] = [drift.x as f32, drift.y as f32, drift.z as f32, 0.0];
    }
    (layers, drifts)
}

/// Angular size of a pixel from the projection's vertical focal scale (the view is rotation
/// only, so the second row of the upper 3 x 3 block keeps it).
fn pixel_angle_rad(view_proj: Mat4, height: u32) -> f32 {
    let focal = view_proj.row(1).truncate().length().max(1.0e-6);
    2.0 / (focal * height.max(1) as f32)
}

/// The terms of a frame that depend only on the camera, computed once on the CPU.
struct ViewTerms {
    /// The view ray at the near plane through the screen centre, and its change per unit of x
    /// and y in normalised device coordinates. Points on the near plane are linear in those
    /// coordinates, so the vertex stage interpolates the ray exactly.
    ray_centre: Vec3,
    ray_dx: Vec3,
    ray_dy: Vec3,
    /// The reverse-Z projection of `vx_core::Projection` has `clip.z = near` and
    /// `clip.w = dot(forward, p)` for a camera relative `p`: rows 2 and 3 of the view projection.
    forward: Vec3,
    near_m: f32,
    /// As `sky_view_radiance` and `sky_view_uv` in the shaders: the up of the camera lifted onto
    /// the LUT's ground, the zenith angle of the horizon there, and the horizontal direction
    /// towards the sun (none with the sun at the zenith).
    sky_up: Vec3,
    sky_horizon_zenith_rad: f32,
    sky_sun: Option<Vec3>,
    inside_atmosphere: bool,
    /// Angular radius of the atmosphere seen from the camera, pi from inside it (as `fs_main` in
    /// lighting.wgsl).
    atmosphere_radius_rad: f32,
}

impl ViewTerms {
    fn new(frame: &FrameInput, bottom_m: f64, top_m: f64) -> Self {
        let inverse = frame.view_proj.inverse();
        let near_point = |x: f32, y: f32| inverse.project_point3(Vec3::new(x, y, 1.0));
        let ray_centre = near_point(0.0, 0.0);
        let camera = (-frame.planet.centre_m).as_dvec3();
        // `lift_above_ground` in atmosphere.wgsl.
        let floor_m = bottom_m + 1.0e-4 * (top_m - bottom_m);
        let view_height = camera.length().max(floor_m);
        let up = camera.normalize_or(DVec3::Y);
        let horizon = ((view_height - bottom_m) * (view_height + bottom_m))
            .max(0.0)
            .sqrt();
        let beta = (horizon / view_height).clamp(-1.0, 1.0).acos();
        let sun = frame.sun.direction.normalize_or(Vec3::Y).as_dvec3();
        let side = sun - up * sun.dot(up);
        Self {
            ray_centre,
            ray_dx: near_point(1.0, 0.0) - ray_centre,
            ray_dy: near_point(0.0, 1.0) - ray_centre,
            forward: frame.view_proj.row(3).truncate(),
            near_m: frame.view_proj.row(2).w,
            sky_up: up.as_vec3(),
            sky_horizon_zenith_rad: (std::f64::consts::PI - beta) as f32,
            sky_sun: (side.length() > 1.0e-5).then(|| side.normalize().as_vec3()),
            inside_atmosphere: camera.length() < top_m,
            atmosphere_radius_rad: if camera.length() < top_m {
                std::f32::consts::PI
            } else {
                (top_m / camera.length()).min(1.0).asin() as f32
            },
        }
    }
}

struct Pipelines {
    water: wgpu::RenderPipeline,
    pattern: wgpu::ComputePipeline,
}

pub(crate) struct WaterPass {
    look: WaterLook,
    layers: WaveLayers,
    uniform: wgpu::Buffer,
    inputs_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    pattern_pipeline_layout: wgpu::PipelineLayout,
    pipelines: Pipelines,
    pattern_view: wgpu::TextureView,
    pattern_group: wgpu::BindGroup,
    /// The pattern texture is written by the next encoded frame: at creation and after a reload.
    pattern_stale: bool,
    wave_sampler: wgpu::Sampler,
    level_sampler: wgpu::Sampler,
    level_view: wgpu::TextureView,
    /// Cells per face of the uploaded map, 0 before any upload.
    level_cells: u32,
    /// The uploaded map's nodes, for the water over the camera ([`water_at`]).
    level_nodes: Arc<[[f32; 2]]>,
    max_level_m: f32,
    level_generation: u64,
    /// Group 3, with the targets generation and the level map generation it was built for.
    inputs: Option<(u64, u64, wgpu::BindGroup)>,
    rivers: bool,
    /// The render origin recovered from the frame inputs, held until a rebase moves it.
    origin_m: Option<DVec3>,
    atmosphere_source: String,
    lighting_source: String,
    water_source: String,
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

impl WaterPass {
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        atmosphere: &AtmospherePass,
    ) -> Self {
        use wgpu::ShaderStages as S;
        use wgpu::TextureViewDimension as D;
        let unfilterable = wgpu::TextureSampleType::Float { filterable: false };
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("water uniform"),
            size: size_of::<WaterUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // The vertex stage interpolates the view ray and looks up the camera's own water level
        // once for the whole frame.
        let inputs_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water inputs"),
            entries: &[
                entry(
                    0,
                    S::VERTEX_FRAGMENT,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<WaterUniform>() as u64),
                    },
                ),
                entry(1, S::FRAGMENT, texture(unfilterable, D::D2)),
                entry(
                    2,
                    S::FRAGMENT,
                    texture(wgpu::TextureSampleType::Depth, D::D2),
                ),
                entry(3, S::VERTEX_FRAGMENT, texture(unfilterable, D::D2Array)),
                entry(
                    4,
                    S::VERTEX_FRAGMENT,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                ),
                entry(
                    5,
                    S::FRAGMENT,
                    texture(wgpu::TextureSampleType::Float { filterable: true }, D::D3),
                ),
                entry(
                    6,
                    S::FRAGMENT,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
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
        let pattern_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water wave pattern out"),
            entries: &[entry(
                7,
                S::COMPUTE,
                wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: WAVE_PATTERN_FORMAT,
                    view_dimension: D::D3,
                },
            )],
        });
        let pattern_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("water wave pattern"),
                bind_group_layouts: &[None, None, None, Some(&pattern_layout)],
                immediate_size: 0,
            });
        let pipelines = build_pipelines(
            device,
            &pipeline_layout,
            &pattern_pipeline_layout,
            ATMOSPHERE_WGSL,
            LIGHTING_WGSL,
            WATER_WGSL,
        )
        .expect("the built in water shader must compile");
        let pattern = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("water wave pattern"),
            size: wgpu::Extent3d {
                width: WAVE_PATTERN_SIZE,
                height: WAVE_PATTERN_SIZE,
                depth_or_array_layers: WAVE_PATTERN_SIZE,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: WAVE_PATTERN_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let pattern_view = pattern.create_view(&Default::default());
        let pattern_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("water wave pattern out"),
            layout: &pattern_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(&pattern_view),
            }],
        });
        let wave_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("water wave pattern"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        // Gathers only pick texels, so the level map needs no filtering.
        let level_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("water level map"),
            ..Default::default()
        });
        let look = WaterLook::default();
        Self {
            layers: wave_layers(&look),
            look,
            uniform,
            inputs_layout,
            pipeline_layout,
            pattern_pipeline_layout,
            pipelines,
            pattern_view,
            pattern_group,
            pattern_stale: true,
            wave_sampler,
            level_sampler,
            level_view: level_texture(device, queue, 0, &[[f32::MIN, 0.0]; 6]),
            level_cells: 0,
            level_nodes: Arc::from([]),
            max_level_m: f32::MIN,
            level_generation: 0,
            inputs: None,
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
        if map.cells_per_face == 0 || map.nodes.len() != nodes {
            tracing::error!(
                "water level map has {} nodes, expected {nodes} for {} cells per face",
                map.nodes.len(),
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
        self.level_view = level_texture(device, queue, map.cells_per_face, &map.nodes);
        self.level_cells = map.cells_per_face;
        self.level_nodes = Arc::clone(&map.nodes);
        self.max_level_m = map.max_level_m;
        self.level_generation += 1;
    }

    /// Nominal bytes of the level map texture currently bound (a placeholder of six texels until
    /// the first [`WaterPass::set_level_map`]).
    pub(crate) fn level_map_bytes(&self) -> usize {
        level_map_bytes(self.level_cells)
    }

    pub(crate) fn set_look(&mut self, look: &WaterLook) {
        self.look = *look;
        self.layers = wave_layers(look);
    }

    /// Whether the pass runs this frame: water enabled and either a level map or river strips
    /// to draw. Otherwise the tonemap reads the lit frame directly.
    pub(crate) fn runs(&self, frame: &FrameInput, rivers: bool) -> bool {
        frame.water.enabled && (self.level_cells > 0 || rivers)
    }

    /// Writes the frame's uniform when the pass runs; `rivers` says whether the river depth pass
    /// draws strips this frame. Runs after the atmosphere's `prepare_frame`, whose radii it reads.
    pub(crate) fn prepare_frame(
        &mut self,
        queue: &wgpu::Queue,
        frame: &FrameInput,
        height: u32,
        rivers: bool,
        atmosphere: &AtmospherePass,
    ) {
        self.rivers = rivers;
        if !self.runs(frame, rivers) {
            return;
        }
        let k = atmosphere.coefficients();
        let uniform = self.uniform(frame, height, k.bottom_m, k.top_m);
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
    }

    fn uniform(
        &mut self,
        frame: &FrameInput,
        height: u32,
        bottom_m: f64,
        top_m: f64,
    ) -> WaterUniform {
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
        let altitude_m = frame
            .water
            .camera_altitude_m
            .unwrap_or_else(|| centre.length() - f64::from(frame.planet.radius_m));
        // Whether the camera is under water is decided here, in f64, from the water the pass
        // draws over the camera's direction: under the level and within the depth allowance.
        let camera_level = water_at(&self.level_nodes, self.level_cells, -centre)
            .filter(|&(level, allowance)| level - altitude_m <= allowance)
            .map_or(NO_LEVEL, |(level, _)| level as f32);
        let time = (f64::from(frame.water.time_s) / WATER_TIME_PERIOD_S).rem_euclid(1.0);
        let view = ViewTerms::new(frame, bottom_m, top_m);
        let look = &self.look;
        let rgb = |v: Vec3, w: f32| v.extend(w).to_array();
        WaterUniform {
            params: [
                time as f32,
                if self.level_cells > 0 { 1.0 } else { 0.0 },
                self.level_cells as f32,
                self.max_level_m,
            ],
            camera: (-frame.planet.centre_m)
                .extend(altitude_m as f32)
                .to_array(),
            ray_centre: view
                .ray_centre
                .extend(pixel_angle_rad(frame.view_proj, height))
                .to_array(),
            ray_dx: view.ray_dx.extend((top_m - bottom_m) as f32).to_array(),
            ray_dy: view.ray_dy.extend(0.0).to_array(),
            forward: view.forward.extend(view.near_m).to_array(),
            sky_up: view.sky_up.extend(view.sky_horizon_zenith_rad).to_array(),
            sky_sun: view.sky_sun.map_or([0.0; 4], |s| s.extend(1.0).to_array()),
            air: [
                if view.inside_atmosphere { 1.0 } else { 0.0 },
                view.atmosphere_radius_rad,
                camera_level,
                0.0,
            ],
            wave_origin: phase
                .as_vec3()
                .extend(if self.rivers { 1.0 } else { 0.0 })
                .to_array(),
            absorption_shallow: rgb(look.absorption_shallow_per_m, 0.0),
            absorption_deep: rgb(look.absorption_deep_per_m, 0.0),
            scattering: rgb(look.scattering, look.fresnel_f0),
            foam: rgb(look.foam_albedo, look.foam_depth_m),
            waves: [
                look.wave_amplitude,
                look.wave_scale_m,
                look.far_field_m,
                look.glint_exponent,
            ],
            wave_layers: self.layers.0,
            wave_drift: self.layers.1,
        }
    }

    /// Shades the water from the lit frame into `targets.hdr_water`, writing the wave pattern
    /// first when it is stale. Runs after the lighting pass, whose input group it binds; returns
    /// false (nothing encoded) when that group does not exist yet.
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
        if std::mem::take(&mut self.pattern_stale) {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("water wave pattern"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines.pattern);
            pass.set_bind_group(3, &self.pattern_group, &[]);
            let groups = WAVE_PATTERN_SIZE.div_ceil(4);
            pass.dispatch_workgroups(groups, groups, groups);
        }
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
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&self.level_sampler),
                    },
                    view(5, &self.pattern_view),
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::Sampler(&self.wave_sampler),
                    },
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
        pass.set_pipeline(&self.pipelines.water);
        pass.set_bind_group(0, &atmosphere.shared_full, &[]);
        pass.set_bind_group(2, lighting_inputs, &[]);
        pass.set_bind_group(3, inputs, &[]);
        pass.draw(0..3, 0..1);
        true
    }

    /// New `water.wgsl` source. All or nothing: on any error the previous pipelines stay. The
    /// wave pattern is written again from the new source.
    pub(crate) fn reload(&mut self, device: &wgpu::Device, source: &str) -> Result<(), String> {
        self.pipelines = build_pipelines(
            device,
            &self.pipeline_layout,
            &self.pattern_pipeline_layout,
            &self.atmosphere_source,
            &self.lighting_source,
            source,
        )?;
        self.water_source = source.to_owned();
        self.pattern_stale = true;
        Ok(())
    }

    /// Rebuilds the pipelines after `atmosphere.wgsl` or `lighting.wgsl` changed (a `None` keeps
    /// that part). All or nothing: on any error the previous pipelines and sources stay.
    pub(crate) fn reload_prelude(
        &mut self,
        device: &wgpu::Device,
        atmosphere: Option<&str>,
        lighting: Option<&str>,
    ) -> Result<(), String> {
        let atmosphere = atmosphere.unwrap_or(&self.atmosphere_source).to_owned();
        let lighting = lighting.unwrap_or(&self.lighting_source).to_owned();
        self.pipelines = build_pipelines(
            device,
            &self.pipeline_layout,
            &self.pattern_pipeline_layout,
            &atmosphere,
            &lighting,
            &self.water_source,
        )?;
        self.atmosphere_source = atmosphere;
        self.lighting_source = lighting;
        self.pattern_stale = true;
        Ok(())
    }
}

/// The level map as a six layer `Rg32Float` array of `(cells + 1)^2` texels per layer, texel
/// `(i, j)` of layer `face` holding node `(i, j)` of that face (level, depth allowance).
fn level_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    cells: u32,
    nodes: &[[f32; 2]],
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
        format: LEVEL_MAP_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        texture.as_image_copy(),
        bytemuck::cast_slice(nodes),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(edge * 8),
            rows_per_image: Some(edge),
        },
        size,
    );
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

/// The fullscreen water pipeline (`water_vs`, `water_fs`) and the wave pattern pipeline
/// (`wave_pattern_main`) from the three appended sources, inside a validation error scope so a
/// bad hot reload returns an error instead of aborting.
fn build_pipelines(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    pattern_layout: &wgpu::PipelineLayout,
    atmosphere: &str,
    lighting: &str,
    water: &str,
) -> Result<Pipelines, String> {
    let source = format!("{atmosphere}\n{lighting}\n{water}");
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("water.wgsl"),
        source: wgpu::ShaderSource::Wgsl(Cow::Owned(source)),
    });
    let water = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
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
    let pattern = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("water wave pattern"),
        layout: Some(pattern_layout),
        module: &module,
        entry_point: Some("wave_pattern_main"),
        compilation_options: Default::default(),
        cache: None,
    });
    match pollster::block_on(scope.pop()) {
        None => Ok(Pipelines { water, pattern }),
        Some(error) => Err(error.to_string()),
    }
}

/// `NO_LEVEL` of `water.wgsl`: no water over the camera.
const NO_LEVEL: f32 = -3.0e38;

/// The water `water_at` of `water.wgsl` draws at the direction of `p` (relative to the planet
/// centre) on a map of `cells` cells per face: the level, the bilinear blend of the four
/// surrounding nodes renormalised over those holding water, and the depth allowance, their plain
/// bilinear blend; `None` without water. The same cube sphere mapping in f64 (D21).
fn water_at(nodes: &[[f32; 2]], cells: u32, p: DVec3) -> Option<(f64, f64)> {
    let edge = cells as usize + 1;
    if cells == 0 || nodes.len() != 6 * edge * edge {
        return None;
    }
    let a = p.abs();
    let (face, major, minor) = if a.x >= a.y && a.x >= a.z {
        (usize::from(p.x < 0.0), a.x, [p.y, p.z])
    } else if a.y >= a.z {
        (2 + usize::from(p.y < 0.0), a.y, [p.z, p.x])
    } else {
        (4 + usize::from(p.z < 0.0), a.z, [p.x, p.y])
    };
    let n = f64::from(cells);
    let t = minor.map(|m| {
        let x = m / major.max(1.0e-30);
        (5.0 * x / (4.0 + x.abs()) + 1.0) * (0.5 * n)
    });
    let base = t.map(|t| t.floor().clamp(0.0, n - 1.0));
    let f = [
        (t[0] - base[0]).clamp(0.0, 1.0),
        (t[1] - base[1]).clamp(0.0, 1.0),
    ];
    let (i, j) = (base[0] as usize, base[1] as usize);
    let node = |di: usize, dj: usize| nodes[face * edge * edge + (j + dj) * edge + i + di];
    let mut sum = 0.0;
    let mut total = 0.0;
    let mut allowance = 0.0;
    for (di, dj, w) in [
        (0, 0, (1.0 - f[0]) * (1.0 - f[1])),
        (1, 0, f[0] * (1.0 - f[1])),
        (0, 1, (1.0 - f[0]) * f[1]),
        (1, 1, f[0] * f[1]),
    ] {
        let [l, d] = node(di, dj);
        allowance += w * f64::from(d);
        if l > -1.0e30 {
            sum += w * f64::from(l);
            total += w;
        }
    }
    (total > 0.0).then(|| (sum / total, allowance))
}

#[cfg(test)]
mod tests;
