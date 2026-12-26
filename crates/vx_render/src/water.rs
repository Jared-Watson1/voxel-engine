//! The water (D33, D42): the ocean and lakes as an analytic surface per pixel from the planet's
//! water level map, river corridors from the river targets, and the view from under the water,
//! shaded inside the lighting pass over the terrain radiance before the aerial perspective, which
//! is applied once at the water surface.
//!
//! `water.wgsl` is part of the lighting module ([`crate::lighting`]) and owns the lighting's group
//! 3 bindings 4 to 9, 12 and 14: the [`WaterUniform`], the river depth target, the level map and
//! its sampler, the wave pattern and its sampler, the river attribute target and the look palette.
//! This module owns those resources and the compute pipeline
//! that writes the wave pattern (binding 13 of its own layout), built from the same six files so a
//! hot reload of any of them rebuilds it with the lighting ([`WaterPass::build`],
//! [`WaterPass::commit`]). [`WaterView::enabled`] false (`--no-water`) skips every water term in
//! the lighting, the A/B that measures the water's share of the pass against `WATER_MS`.
//!
//! The level map is a `texture_2d_array` of six `Rg32Float` faces (the level and the depth
//! allowance) gathered and blended in the shader: 32 bit floats are filterable only with an
//! optional feature, and a filtered blend would mix the no water sentinel into the levels along
//! every coast.
//!
//! The wave normal comes from two layers of one periodic 3D pattern texture (written once by a
//! compute entry point of water.wgsl): each layer's scale is a whole number of pattern periods
//! over [`WAVE_PERIOD_M`] along each body fixed axis and its drift a whole number of periods over
//! [`WATER_TIME_PERIOD_S`]. The pattern's origin is the render origin modulo the period,
//! recovered from the frame inputs (the planet centre relative to the camera and the camera
//! relative to the render origin) and held until it jumps by a rebase, so the waves stay fixed
//! to the ground while the camera moves and wrap with the time without a seam.
//!
//! Each water body has its own look (D57): the sea's from [`WaterLook`], one look for every lake
//! ([`WaterPass::set_lake_look`]), and per river reach an entry of the look palette
//! ([`PaletteLook`], [`WATER_PALETTE_SIZE`] entries) that the corridor vertices index. A river
//! moves its kind's clear look ([`BodyLook::river`]) towards what it carries by the entry's
//! weight, so clear water keeps the look tuned for it.

use std::borrow::Cow;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::{DVec3, Mat4, Vec3};
use vx_core::Budgets;

use crate::atmosphere::AtmospherePass;
use crate::lighting::{LightingPass, LightingSources};
use crate::river::CarveFade;
use crate::river_coverage::RiverCoverage;
use crate::ship::WaterOver;
use crate::{FrameInput, texel_bytes};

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
    /// The far fade of the river water by the terrain octree's levels (D52); `None` draws every
    /// corridor in full.
    pub carve_fade: Option<CarveFade>,
}

impl Default for WaterView {
    fn default() -> Self {
        Self {
            enabled: false,
            time_s: 0.0,
            camera_altitude_m: None,
            carve_fade: None,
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

/// The colour and extinction of one body of water (D57): the three terms of [`WaterLook`] that
/// differ between bodies. Waves, foam, glint and Fresnel stay the [`WaterLook`]'s.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyLook {
    /// As [`WaterLook::absorption_shallow_per_m`]: how fast the bed fades per metre of path.
    pub absorption_shallow_per_m: Vec3,
    /// As [`WaterLook::absorption_deep_per_m`]: how fast the water's own colour takes over.
    pub absorption_deep_per_m: Vec3,
    /// As [`WaterLook::scattering`]: the linear albedo of deep water.
    pub scattering: Vec3,
}

impl BodyLook {
    /// Clear river water (phase 0 of M4.6): rivers are narrow and shallow against the sea, so the
    /// sea's extinction turned any river into an opaque saturated blue sheet that hid its bed.
    /// Half the sea's extinction in green and blue and less in red than a lake, a bed visible
    /// through a few metres (the bed keeps 74 % of its blue at 5 m against 70 %, but the own
    /// colour reaches 30 % at 5 m against 53 %), and a river green blue rather than ocean blue.
    pub fn river() -> Self {
        Self {
            absorption_shallow_per_m: Vec3::new(0.35, 0.06, 0.04),
            absorption_deep_per_m: Vec3::new(0.35, 0.07, 0.07),
            scattering: Vec3::new(0.02, 0.09, 0.16),
        }
    }

    /// Clear lake water (D57): the clarity of the sea with less of its saturated blue, which the
    /// open sky over it brings back at a distance.
    pub fn lake() -> Self {
        Self {
            absorption_shallow_per_m: Vec3::new(0.45, 0.085, 0.07),
            absorption_deep_per_m: Vec3::new(0.45, 0.13, 0.13),
            scattering: Vec3::new(0.012, 0.075, 0.19),
        }
    }

    /// The body terms of a [`WaterLook`]: the sea's, and the lakes' until a lake look is set.
    pub fn of(look: &WaterLook) -> Self {
        Self {
            absorption_shallow_per_m: look.absorption_shallow_per_m,
            absorption_deep_per_m: look.absorption_deep_per_m,
            scattering: look.scattering,
        }
    }
}

/// A lake node's depth allowance carrying the palette entry `look` of its lake below the eighths of
/// a metre, where `lake_terms` of `water.wgsl` reads it: exact for allowances up to 2 km, which
/// it raises by at most 19 cm.
pub fn lake_look_depth(allowance_m: f32, look: u8) -> f32 {
    (allowance_m.clamp(0.0, 2000.0) * 8.0).ceil() / 8.0 + f32::from(look) / 4096.0
}

/// Entries of the look palette the corridor vertices and the lake nodes index (8 bits).
pub const WATER_PALETTE_SIZE: usize = 256;

/// One entry of the river look palette (D57): a reach's look is the clear river look
/// ([`BodyLook::river`]) times `1 - weight` plus `terms`, where `weight` is the share of the look
/// what the water carries takes (0 for clear water) and `terms` are the looks of those carried
/// matters already multiplied by their shares. The default entry is clear water.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PaletteLook {
    /// Share of the look taken by what the water carries, 0 to 1.
    pub weight: f32,
    /// The weighted looks of what the water carries.
    pub terms: BodyLook,
}

impl Default for PaletteLook {
    fn default() -> Self {
        Self {
            weight: 0.0,
            terms: BodyLook {
                absorption_shallow_per_m: Vec3::ZERO,
                absorption_deep_per_m: Vec3::ZERO,
                scattering: Vec3::ZERO,
            },
        }
    }
}

impl PaletteLook {
    /// The look of a reach of this entry, as the shader forms it.
    pub fn resolve(&self) -> BodyLook {
        let clear = BodyLook::river();
        let keep = 1.0 - self.weight.clamp(0.0, 1.0);
        BodyLook {
            absorption_shallow_per_m: clear.absorption_shallow_per_m * keep
                + self.terms.absorption_shallow_per_m,
            absorption_deep_per_m: clear.absorption_deep_per_m * keep
                + self.terms.absorption_deep_per_m,
            scattering: clear.scattering * keep + self.terms.scattering,
        }
    }
}

/// One palette entry as the shader reads it: `struct PaletteEntry` in water.wgsl.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default, Pod, Zeroable)]
pub(crate) struct PaletteEntry {
    /// rgb: weighted shallow absorption. w: the weight.
    pub absorption_shallow: [f32; 4],
    /// rgb: weighted deep absorption. w: unused.
    pub absorption_deep: [f32; 4],
    /// rgb: weighted scattering. w: unused.
    pub scattering: [f32; 4],
}

const _: () = assert!(size_of::<PaletteEntry>() == 48);

impl From<&PaletteLook> for PaletteEntry {
    fn from(look: &PaletteLook) -> Self {
        let t = &look.terms;
        Self {
            absorption_shallow: t
                .absorption_shallow_per_m
                .extend(look.weight.clamp(0.0, 1.0))
                .to_array(),
            absorption_deep: t.absorption_deep_per_m.extend(0.0).to_array(),
            scattering: t.scattering.extend(0.0).to_array(),
        }
    }
}

/// Bytes of the palette uniform buffer.
pub(crate) const PALETTE_BYTES: usize = WATER_PALETTE_SIZE * size_of::<PaletteEntry>();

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
    /// x: angular size of a pixel. y: height of the atmosphere. z: 1 when the water is drawn this
    /// frame ([`WaterView::enabled`]); 0 skips every water term of the lighting (D42). w: unused.
    pub view: [f32; 4],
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
    /// corridors were drawn into the river targets this frame.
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
    /// rgb: [`BodyLook::river`]'s shallow absorption, the clear look of river water. w: unused.
    pub river_absorption_shallow: [f32; 4],
    /// rgb: its deep absorption. w: unused.
    pub river_absorption_deep: [f32; 4],
    /// rgb: its scattering. w: unused.
    pub river_scattering: [f32; 4],
    /// rgb: the lakes' shallow absorption ([`WaterPass::set_lake_look`]). w: unused.
    pub lake_absorption_shallow: [f32; 4],
    /// rgb: the lakes' deep absorption. w: unused.
    pub lake_absorption_deep: [f32; 4],
    /// rgb: the lakes' scattering. w: unused.
    pub lake_scattering: [f32; 4],
    /// xyz: unit east of the camera's tangent frame, the axis of the first velocity component of
    /// the river attribute target (`camera_tangent_axes` in river.rs). w: unused.
    pub camera_east: [f32; 4],
    /// xyz: unit north of the camera's tangent frame. w: unused.
    pub camera_north: [f32; 4],
}

const _: () = assert!(size_of::<WaterUniform>() == 400);
const _: () = assert!(std::mem::offset_of!(WaterUniform, lake_absorption_shallow) == 320);
const _: () = assert!(std::mem::offset_of!(WaterUniform, camera_north) == 384);
const _: () = assert!(std::mem::offset_of!(WaterUniform, river_absorption_shallow) == 272);
const _: () = assert!(std::mem::offset_of!(WaterUniform, camera) == 16);
const _: () = assert!(std::mem::offset_of!(WaterUniform, view) == 32);
const _: () = assert!(std::mem::offset_of!(WaterUniform, wave_origin) == 112);
const _: () = assert!(std::mem::offset_of!(WaterUniform, waves) == 192);
const _: () = assert!(std::mem::offset_of!(WaterUniform, wave_layers) == 208);
const _: () = assert!(std::mem::offset_of!(WaterUniform, wave_drift) == 240);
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

/// The water resources the lighting pass binds in its group 3 (D42): the uniform at 4, the
/// level map and its sampler at 6 and 7, the wave pattern and its sampler at 8 and 9, the look
/// palette at 14. The river targets (5 and 12) are frame targets.
pub(crate) struct WaterBindings<'a> {
    pub uniform: &'a wgpu::Buffer,
    pub level_map: &'a wgpu::TextureView,
    pub level_sampler: &'a wgpu::Sampler,
    pub wave_pattern: &'a wgpu::TextureView,
    pub wave_sampler: &'a wgpu::Sampler,
    pub palette: &'a wgpu::Buffer,
    /// The river coverage counter at 15 (M4.8 W).
    pub coverage: &'a wgpu::Buffer,
}

/// The water's resources and the wave pattern pipeline; the shading runs in the lighting pass.
pub(crate) struct WaterPass {
    look: WaterLook,
    lake_look: BodyLook,
    layers: WaveLayers,
    uniform: wgpu::Buffer,
    /// [`WATER_PALETTE_SIZE`] entries, created once so the lighting's group 3 never goes stale.
    palette: wgpu::Buffer,
    pattern_pipeline_layout: wgpu::PipelineLayout,
    pattern_pipeline: wgpu::ComputePipeline,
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
    /// The render origin recovered from the frame inputs, held until a rebase moves it.
    origin_m: Option<DVec3>,
    /// River pixels counted by the lighting pass (M4.8 W).
    pub(crate) coverage: RiverCoverage,
}

impl WaterPass {
    /// The wave pattern pipeline compiles the lighting module the lighting pass was built from.
    /// The atmosphere is not read since the fold (D42); the parameter keeps the constructor the
    /// test harnesses call unchanged.
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _atmosphere: &AtmospherePass,
        lighting: &LightingPass,
    ) -> Self {
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("water uniform"),
            size: size_of::<WaterUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pattern_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water wave pattern out"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 13,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: WAVE_PATTERN_FORMAT,
                    view_dimension: wgpu::TextureViewDimension::D3,
                },
                count: None,
            }],
        });
        let pattern_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("water wave pattern"),
                bind_group_layouts: &[None, None, None, Some(&pattern_layout)],
                immediate_size: 0,
            });
        let pattern_pipeline = build_pattern_pipeline(
            device,
            &pattern_pipeline_layout,
            &lighting.sources().assembled(),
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
                binding: 13,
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
        let palette = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("water palette"),
            size: PALETTE_BYTES as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let clear = [PaletteEntry::default(); WATER_PALETTE_SIZE];
        queue.write_buffer(&palette, 0, bytemuck::cast_slice(&clear));
        let look = WaterLook::default();
        Self {
            layers: wave_layers(&look),
            look,
            lake_look: BodyLook::of(&look),
            uniform,
            palette,
            pattern_pipeline_layout,
            pattern_pipeline,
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
            origin_m: None,
            coverage: RiverCoverage::new(device),
        }
    }

    /// The resources the lighting pass binds in its group 3.
    pub(crate) fn bindings(&self) -> WaterBindings<'_> {
        WaterBindings {
            uniform: &self.uniform,
            level_map: &self.level_view,
            level_sampler: &self.level_sampler,
            wave_pattern: &self.pattern_view,
            wave_sampler: &self.wave_sampler,
            palette: &self.palette,
            coverage: self.coverage.counter(),
        }
    }

    /// Changes whenever the level map is replaced.
    pub(crate) fn level_generation(&self) -> u64 {
        self.level_generation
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

    /// Replaces the clear look of the lakes, which their palette entries move (D57).
    pub(crate) fn set_lake_look(&mut self, look: &BodyLook) {
        self.lake_look = *look;
    }

    /// Writes palette entries from index 0; entries past [`WATER_PALETTE_SIZE`] are dropped with
    /// a warning, entries not given keep their values.
    pub(crate) fn set_palette(&mut self, queue: &wgpu::Queue, looks: &[PaletteLook]) {
        if looks.len() > WATER_PALETTE_SIZE {
            tracing::warn!(
                "water palette of {} entries, {} kept",
                looks.len(),
                WATER_PALETTE_SIZE
            );
        }
        let entries: Vec<PaletteEntry> = looks
            .iter()
            .take(WATER_PALETTE_SIZE)
            .map(PaletteEntry::from)
            .collect();
        queue.write_buffer(&self.palette, 0, bytemuck::cast_slice(&entries));
    }

    /// Writes the frame's uniform, every frame: with [`WaterView::enabled`] false it tells the
    /// lighting to skip the water. `rivers` says whether the river pass draws corridors this
    /// frame. Runs after the atmosphere's `prepare_frame`, whose radii it reads.
    pub(crate) fn prepare_frame(
        &mut self,
        queue: &wgpu::Queue,
        frame: &FrameInput,
        height: u32,
        rivers: bool,
        atmosphere: &AtmospherePass,
    ) {
        let k = atmosphere.coefficients();
        let uniform = self.uniform(frame, height, rivers, k.bottom_m, k.top_m);
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
    }

    /// The sea or the lake of the frame about the camera relative `p`, for the ship there; the
    /// lighting decides per pixel on the same map, and on the rivers.
    pub(crate) fn water_over(&self, frame: &FrameInput, p: Vec3) -> Option<WaterOver> {
        if !frame.water.enabled {
            return None;
        }
        let centre = frame.planet.centre_m.as_dvec3();
        let to = p.as_dvec3() - centre;
        let up = to.normalize();
        // The height of `p` over the camera carries no rounding of the planet's radius.
        let along = p.as_dvec3();
        let rise = along.dot(along - 2.0 * centre) / (to.length() + centre.length());
        let altitude_m = camera_altitude_m(frame) + rise;
        let (level, _) = water_at(&self.level_nodes, self.level_cells, to)
            .filter(|&(level, allowance)| level - altitude_m <= allowance)?;
        let look = if level == 0.0 {
            self.look.absorption_shallow_per_m
        } else {
            self.lake_look.absorption_shallow_per_m
        };
        let over = altitude_m - level - up.dot(along);
        Some(WaterOver {
            plane: up.as_vec3().extend(over as f32),
            absorption_per_m: look,
        })
    }

    fn uniform(
        &mut self,
        frame: &FrameInput,
        height: u32,
        rivers: bool,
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
        let altitude_m = camera_altitude_m(frame);
        let enabled = frame.water.enabled;
        let map = enabled && self.level_cells > 0;
        // Whether the camera is under water is decided here, in f64, from the water the lighting
        // draws over the camera's direction: under the level and within the depth allowance.
        let camera_level = if map {
            water_at(&self.level_nodes, self.level_cells, -centre)
                .filter(|&(level, allowance)| level - altitude_m <= allowance)
                .map_or(NO_LEVEL, |(level, _)| level as f32)
        } else {
            NO_LEVEL
        };
        let time = (f64::from(frame.water.time_s) / WATER_TIME_PERIOD_S).rem_euclid(1.0);
        let view = ViewTerms::new(frame, bottom_m, top_m);
        let look = &self.look;
        let river = BodyLook::river();
        let lake = &self.lake_look;
        let (east, north) = crate::river::camera_tangent_axes(frame);
        let rgb = |v: Vec3, w: f32| v.extend(w).to_array();
        let flag = |b: bool| if b { 1.0 } else { 0.0 };
        WaterUniform {
            params: [
                time as f32,
                flag(map),
                self.level_cells as f32,
                self.max_level_m,
            ],
            camera: (-frame.planet.centre_m)
                .extend(altitude_m as f32)
                .to_array(),
            view: [
                pixel_angle_rad(frame.view_proj, height),
                (top_m - bottom_m) as f32,
                flag(enabled),
                0.0,
            ],
            forward: view.forward.extend(view.near_m).to_array(),
            sky_up: view.sky_up.extend(view.sky_horizon_zenith_rad).to_array(),
            sky_sun: view.sky_sun.map_or([0.0; 4], |s| s.extend(1.0).to_array()),
            air: [
                flag(view.inside_atmosphere),
                view.atmosphere_radius_rad,
                camera_level,
                0.0,
            ],
            wave_origin: phase.as_vec3().extend(flag(enabled && rivers)).to_array(),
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
            river_absorption_shallow: rgb(river.absorption_shallow_per_m, 0.0),
            river_absorption_deep: rgb(river.absorption_deep_per_m, 0.0),
            river_scattering: rgb(river.scattering, 0.0),
            lake_absorption_shallow: rgb(lake.absorption_shallow_per_m, 0.0),
            lake_absorption_deep: rgb(lake.absorption_deep_per_m, 0.0),
            lake_scattering: rgb(lake.scattering, 0.0),
            camera_east: rgb(east, 0.0),
            camera_north: rgb(north, 0.0),
        }
    }

    /// Writes the wave pattern texture when it is stale (the first frame and after a reload),
    /// before the lighting pass samples it.
    pub(crate) fn encode_pattern(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if !std::mem::take(&mut self.pattern_stale) {
            return;
        }
        profiling::scope!("water wave pattern");
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("water wave pattern"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pattern_pipeline);
        pass.set_bind_group(3, &self.pattern_group, &[]);
        let groups = WAVE_PATTERN_SIZE.div_ceil(4);
        pass.dispatch_workgroups(groups, groups, groups);
    }

    /// Builds the wave pattern pipeline from new lighting module sources without replacing
    /// anything, so a reload can check every pipeline that includes a file before committing any.
    pub(crate) fn build(
        &self,
        device: &wgpu::Device,
        sources: &LightingSources,
    ) -> Result<wgpu::ComputePipeline, String> {
        build_pattern_pipeline(device, &self.pattern_pipeline_layout, &sources.assembled())
    }

    /// Replaces the pattern pipeline with one [`WaterPass::build`] made; the pattern is written
    /// again from the new source.
    pub(crate) fn commit(&mut self, pipeline: wgpu::ComputePipeline) {
        self.pattern_pipeline = pipeline;
        self.pattern_stale = true;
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

/// The wave pattern pipeline (`wave_pattern_main`) from the assembled lighting module, inside a
/// validation error scope so a bad hot reload returns an error instead of aborting.
fn build_pattern_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    source: &str,
) -> Result<wgpu::ComputePipeline, String> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("water.wgsl"),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
    });
    let pattern = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("water wave pattern"),
        layout: Some(layout),
        module: &module,
        entry_point: Some("wave_pattern_main"),
        compilation_options: Default::default(),
        cache: None,
    });
    match pollster::block_on(scope.pop()) {
        None => Ok(pattern),
        Some(error) => Err(error.to_string()),
    }
}

/// `NO_LEVEL` of `water.wgsl`: no water over the camera.
const NO_LEVEL: f32 = -3.0e38;

/// Altitude of the camera over the mean radius.
fn camera_altitude_m(frame: &FrameInput) -> f64 {
    frame.water.camera_altitude_m.unwrap_or_else(|| {
        frame.planet.centre_m.as_dvec3().length() - f64::from(frame.planet.radius_m)
    })
}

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
pub(crate) mod tests;
