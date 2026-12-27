//! Device, surface, passes and pipelines.
//!
//! The renderer receives packed meshes in chunk local coordinates and positions relative to a
//! floating render origin or to the camera only; no world position ever reaches it (D4, D23). It
//! never depends on the voxel, generation or physics crates.
//!
//! Terrain (D10, D19, D22, D23): meshes live in pooled vertex and index buffers
//! ([`Renderer::upload_mesh`]) with a persistent chunk table of placements relative to the render
//! origin; a compute pass culls every resident chunk and compacts the visible indices, including
//! the transition ranges of masked faces, and one indexed indirect draw renders them into a
//! G-buffer. Water (D33, D42, D52, D57): river corridors in their own pools drawn into a river
//! depth and a river attribute target ([`Renderer::upload_river_mesh`]), and the ocean and lakes
//! found analytically from the water level map ([`Renderer::set_water_level_map`]), all shaded
//! inside the lighting pass over the terrain with a look per body
//! ([`Renderer::set_water_palette`], [`Renderer::set_lake_look`]).
//!
//! Lighting and the sky (D25, D37 to D44): the atmosphere LUTs from [`AtmosphereParams`] (the
//! second light's sky view and aerial perspective pair in the twilight band, D43, D44) and the
//! sky's SH; the shadow cascades fitted in f64 by the caller ([`ShadowView`], the sun's by day and
//! the moon's at night, D37, D43); half resolution GTAO (D40); one fullscreen lighting pass with
//! the Lambert plus GGX material model and the directional sky ambient (D39), the water (D42),
//! the stars, the moon disc and the moonlight ([`NightView`], [`PreparedStarCatalogue`], D43),
//! writing a pre-exposed HDR target; bloom, the histogram auto exposure and the PBR Neutral
//! tonemap into the swapchain ([`ExposureControl`], D41), with egui on top. Below a render scale
//! of 1 ([`Renderer::set_render_scale`], M4.7) every scene pass runs at the scene size, the
//! tonemap writes a scene sized target and an upscale pass writes the swapchain before egui. The
//! hologram ([`HologramView`], D104) lies over that picture and under egui. The mountain shadows
//! beyond the cascades (D38, [`Renderer::set_elevation_map`]) are a stretch, not built.
//!
//! Frame order, as `FramePasses::encode` records it: the shadow cascades (one compute pass culls
//! and compacts every cascade layer of the frame, each into its own region of the compacted
//! index buffer, then one depth pass per layer); the shadow maps of the ships (D85); the main
//! view's cull and compaction, after the cascades because its region spans the whole buffer they
//! drew from (D37); the G-buffer of the plants, the ships and the terrain; river depth; the AO
//! prefilter, main and denoise passes; the far shadow (encodes nothing until D38); the atmosphere
//! LUTs; the sky SH; the water's wave pattern (only when stale); lighting with the water; the
//! instruments and the ships' own light, glass and screens (D84, D90); bloom; exposure; tonemap;
//! the upscale (below a render scale of 1); the hologram while it is held (D104); egui.
//! Each pass is timed with timestamp queries at its boundaries when the adapter has them
//! ([`GpuTimings`], with the budget groups of D46); [`GpuMemory`] counts every GPU resource by budgeted group.

mod air;
mod ao;
mod atmosphere;
mod capture;
mod clouds;
mod cull;
mod hologram;
/// Sampled textures the lighting pass reaches in its fragment stage: 19 with the half
/// resolution ambient target and the river attribute target (M4.6) and the ships' shadow maps
/// (D85), over the WebGPU default of 16. Metal, Vulkan and DX12 adapters on desktop offer far more.
pub(crate) const SAMPLED_TEXTURES_PER_STAGE: u32 = 24;

mod lighting;
mod materials;
mod pool;
mod post;
mod river;
mod river_coverage;
mod shadow;
mod ship;
mod stars;
mod surface_map;
mod terrain;
mod timing;
mod upscale;
mod vegetation;
mod water;

use std::borrow::Cow;
use std::sync::Arc;

use glam::{Mat4, Vec3};
use vx_core::{
    AdapterKind, AtmosphereParams, Budgets, DisplayParams, LightingParams, PackedVertex,
};
use winit::window::Window;

pub use air::{AirPlace, AirView};
pub use capture::CapturedImage;
pub use cull::frustum_planes;
pub use hologram::{HologramLine, HologramMap, HologramMark, HologramView, MarkShape};
pub use materials::CanopyRelief;
pub use post::{ExposureControl, ExposureReadout};
pub use river::{
    CarveFade, GROUND_LEVEL_BIAS, RIVER_ATTRIBUTE_FORMAT, RIVER_INDEX_POOL_BYTES,
    RIVER_SPEED_RANGE_M_S, RIVER_VERTEX_POOL_BYTES, RiverMeshHandle, RiverPlacement, RiverStats,
    RiverVertex,
};
pub use river_coverage::{COVERAGE_STRIDE, RiverCoverageSample};
pub use shadow::{
    CascadeRender, ElevationMap, RenderPart, SHADOW_FORMAT, ShadowCascade, ShadowLayer,
    ShadowLight, ShadowMaps, ShadowView,
};
pub use ship::{
    CheckedShip, MAX_SHIP_SHADOWS, MAX_SHIPS, PANEL_SIZE, PieceDraw, ShipDraw, ShipHandle,
    ShipStats, ship_gpu_bytes,
};
pub use stars::{NightView, PreparedStarCatalogue, StarRecord};
pub use surface_map::{
    SURFACE_MAP_FROM_FOOTPRINT_M, SURFACE_MAP_FULL_FOOTPRINT_M, SurfaceMap, SurfaceMapFormat,
};
pub use terrain::FrameUniform;
pub use vegetation::{
    INSTANCE_POOL_INSTANCES, InstanceHandle, InstancePlacement, MAIN_REGION,
    PreparedVegetationModels, VegetationLod, VegetationModel, VegetationParams, VegetationStats,
    vegetation_bytes_at_most,
};
pub use water::{
    BodyLook, PaletteLook, WATER_PALETTE_SIZE, WATER_TIME_PERIOD_S, WaterLevelMap, WaterLook,
    WaterView, lake_look_depth,
};

/// Sizes of the pooled terrain buffers. The sum, plus material textures, stays under
/// [`Budgets::GPU_TERRAIN_BYTES`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TerrainPoolConfig {
    /// Bytes of the vertex pool.
    pub vertex_bytes: usize,
    /// Bytes of the index pool. The compacted index copy needs the same again.
    pub index_bytes: usize,
}

impl Default for TerrainPoolConfig {
    /// 512 MiB of vertices (32 M packed vertices) and 256 MiB of indices, 1 GiB with the
    /// compacted index copy: about 6,000 resident meshes of 5,000 vertices. The 600 km planet
    /// (D30) keeps about 300 meshes per octree level resident (drawn leaves and their hidden
    /// parents) over 14 levels, which overflowed the 256 and 128 MiB pools of M2 (the index pool
    /// filled at about 3,300 meshes); the 10 km planet used 59 and 81 MB of them.
    fn default() -> Self {
        Self {
            vertex_bytes: 512 << 20,
            index_bytes: 256 << 20,
        }
    }
}

impl TerrainPoolConfig {
    /// Bytes the pools and the compacted index copy occupy on the GPU.
    pub fn gpu_bytes(&self) -> usize {
        self.vertex_bytes + 2 * self.index_bytes
    }
}

const _: () = assert!(
    (512 << 20) + 2 * (256 << 20) <= Budgets::GPU_TERRAIN_BYTES,
    "default pools exceed the GPU terrain budget"
);

/// A resident chunk mesh: the slot in the GPU chunk table, which the packed vertices carry (D14).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MeshHandle(pub u16);

#[derive(Debug, thiserror::Error)]
/// Why an upload to the pools failed. A failed upload has no side effects.
pub enum PoolError {
    #[error("vertex pool full: {needed} bytes needed, largest free range {largest_free} bytes")]
    /// No free range of the vertex pool holds the mesh.
    VertexPoolFull {
        /// Bytes the mesh needs.
        needed: usize,
        /// Bytes of the largest free range.
        largest_free: usize,
    },
    #[error("index pool full: {needed} bytes needed, largest free range {largest_free} bytes")]
    /// No free range of the index pool holds the mesh.
    IndexPoolFull {
        /// Bytes the mesh needs.
        needed: usize,
        /// Bytes of the largest free range.
        largest_free: usize,
    },
    #[error("no free chunk slot (65536 resident meshes)")]
    /// All 65,536 chunk table slots are in use.
    NoFreeSlot,
    #[error("an empty mesh cannot be uploaded")]
    /// The mesh has no vertices or no indices, or its indices are not whole triangles of its vertices.
    EmptyMesh,
    #[error(
        "vegetation instance pool full: {needed} instances needed, largest free range {largest_free}"
    )]
    /// No free range of the vegetation instance pool holds the batch (D59).
    InstancePoolFull {
        /// Instances the batch needs.
        needed: usize,
        /// Instances of the largest free range.
        largest_free: usize,
    },
}

/// Material albedo layers for the texture array: RGBA8 sRGB, `size` by `size`, layer index equal
/// to the material id, with a roughness per layer (D39).
#[derive(Debug, Clone)]
pub struct MaterialTextures {
    /// Edge of every layer in texels.
    pub size: u32,
    /// RGBA8 sRGB pixels per layer, row major, `size * size * 4` bytes each. The layer index is
    /// the material id. From M4 the alpha carries a cavity value for the ambient light (D39).
    pub layers: Vec<Vec<u8>>,
    /// GGX roughness per layer, 0 to 1, one per layer (`vx_worldgen::material_roughness`, D39),
    /// which the terrain pass writes into the G-buffer albedo's alpha.
    pub roughness: Vec<f32>,
}

impl MaterialTextures {
    /// Checks the layer shapes and builds every mip level on the CPU (a box filter in linear
    /// light). Pure CPU work with no device, so it belongs on a worker thread (D9); the renderer
    /// only copies the result.
    pub fn prepare(&self) -> Result<PreparedMaterialTextures, String> {
        materials::prepare(self)
    }
}

/// Most bands of a [`RockPalette`] (the size of the terrain shader's array).
pub const MAX_ROCK_BANDS: usize = 6;

/// The rock column the terrain pass colours rock, red rock and scree with through `rock_tint`
/// in `terrain.wgsl` (M4.8; `vx_worldgen::RockColumn` builds it): bands from a datum down,
/// repeating, folded along one axis. Until [`Renderer::set_rock_palette`] is called the rock
/// keeps its texture's colour.
#[derive(Debug, Clone, PartialEq)]
pub struct RockPalette {
    /// Up to [`MAX_ROCK_BANDS`] bands as (linear colour, thickness in metres), the first below
    /// the datum; more are ignored.
    pub bands: Vec<([f32; 3], f32)>,
    /// Radius of the datum the depth is measured from, metres.
    pub datum_radius_m: f32,
    /// Fold amplitude, metres.
    pub warp_m: f32,
    /// Fold wavelength along `warp_axis`, metres.
    pub warp_wavelength_m: f32,
    /// Unit fold axis in the body fixed frame.
    pub warp_axis: [f32; 3],
    /// Half width of the soft edge between bands, metres.
    pub edge_m: f32,
    /// Dip of the strata as a slope (rise over run) along `dip_axis` (D67); 0 for flat beds.
    /// Read for provinces ([`RockProvinces`]); the single palette ignores it.
    pub dip: f32,
    /// Unit dip axis in the body fixed frame.
    pub dip_axis: [f32; 3],
}

/// The geological provinces the terrain pass colours rock by (D67; `vx_worldgen`'s province
/// channel and rock columns): a province id per atlas node and a column per id.
#[derive(Debug, Clone, PartialEq)]
pub struct RockProvinces {
    /// Cells per face edge of the atlas grid.
    pub cells: u32,
    /// Six face grids of `(cells + 1)^2` province ids without the ghost ring, face major, in the
    /// layout of the water level map.
    pub ids: Vec<u8>,
    /// The column of each id (at most 256), its `datum_radius_m` the province's datum radius.
    pub columns: Vec<RockPalette>,
    /// Planet mean radius, metres.
    pub radius_m: f32,
}

/// Material layers with their mip chains, ready for [`Renderer::set_material_textures`].
#[derive(Debug, Clone)]
pub struct PreparedMaterialTextures {
    pub(crate) size: u32,
    /// Per layer, every level as (width, height, RGBA8 sRGB pixels).
    pub(crate) layers: Vec<Vec<(u32, u32, Vec<u8>)>>,
    pub(crate) roughness: Vec<f32>,
}

impl PreparedMaterialTextures {
    /// Number of layers.
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// GGX roughness per layer (D39).
    pub fn roughness(&self) -> &[f32] {
        &self.roughness
    }

    /// Bytes of all layers with their mip levels.
    pub fn bytes(&self) -> usize {
        self.layers
            .iter()
            .flat_map(|levels| levels.iter().map(|(_, _, p)| p.len()))
            .sum()
    }
}

/// Repeat length of the material textures in metres. Triplanar coordinates are chunk local
/// positions plus [`ChunkPlacement::texture_phase_m`], so they are stable as the camera moves
/// without any world position reaching the shader (D4).
pub const MATERIAL_TILE_M: f64 = 4.0;

/// A packed chunk mesh to upload. `indices` holds the regular range followed by the six
/// transition ranges in face order (low x, high x, low y, high y, low z, high z), with these
/// counts (D22); the counts sum to `indices.len()`.
#[derive(Debug, Clone, Copy)]
pub struct MeshUpload<'a> {
    /// Packed vertices with chunk local positions in voxel units.
    pub vertices: &'a [PackedVertex],
    /// Mesh local indices: the regular range, then the six transition ranges.
    pub indices: &'a [u32],
    /// Indices in the regular range.
    pub regular_index_count: u32,
    /// Indices in each transition range, in face order (D22).
    pub transition_index_counts: [u32; 6],
}

/// Period in metres of the albedo variation noise of the terrain pass (D49): 100 cells of the
/// 300 m octave and 1,000 cells of the 30 m octave, so the pattern repeats seamlessly and a chunk
/// needs only its origin modulo this length.
pub const VARIATION_PERIOD_M: f64 = 30_000.0;

/// Packs a chunk's origin modulo [`VARIATION_PERIOD_M`] into two words: three 21 bit fractions of
/// the period (x in the low bits of word 0, y of word 1, z split with its low 11 bits above x and
/// its high 10 bits above y). Rounding to the nearest unit moves a position by at most 0.8 cm,
/// far below the 30 m noise wavelength.
pub fn pack_variation_phase(phase_m: Vec3) -> [u32; 2] {
    const UNITS: f64 = (1u32 << 21) as f64;
    let unit =
        |v: f32| ((f64::from(v) / VARIATION_PERIOD_M * UNITS).round() as u32).min((1 << 21) - 1);
    let (x, y, z) = (unit(phase_m.x), unit(phase_m.y), unit(phase_m.z));
    [x | (z & 0x7ff) << 21, y | (z >> 11) << 21]
}

/// Where and how a resident chunk draws (D23). Written into the chunk table at upload and again
/// only when it changes: on a rebase of the render origin, a transition mask change or a
/// visibility change.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChunkPlacement {
    /// Chunk origin relative to the render origin in metres, computed in f64 by the caller.
    pub offset_m: Vec3,
    /// Chunk origin modulo [`MATERIAL_TILE_M`] along each axis (0 to the tile length), computed in
    /// f64 by the caller, so texture coordinates do not depend on the camera or the origin.
    pub texture_phase_m: Vec3,
    /// Chunk origin modulo [`VARIATION_PERIOD_M`] along each axis (0 to the period), computed in
    /// f64 by the caller, so the albedo variation (D49) does not depend on the render origin.
    pub variation_phase_m: Vec3,
    /// Sample spacing of the chunk's level; scales the packed positions.
    pub voxel_size_m: f32,
    /// Bit `face` set when the neighbour across that face is drawn one level finer: the vertex
    /// shader moves vertices to their secondary positions and the face's transition range draws.
    pub transition_mask: u8,
    /// Hidden chunks stay resident but are skipped by the cull pass.
    pub visible: bool,
}

/// A chunk's part in a level change crossfade (M4.8 S): after an octree split or merge the
/// outgoing and incoming meshes both draw for a moment, each discarding the pixels of a screen
/// door pattern the other keeps, so the change dissolves instead of popping. The value is the
/// tick of the crossfades' clock ([`Renderer::set_fade_clock`]) the crossfade started at, the
/// same on both sides so their patterns are complementary; the incoming side covers everything
/// [`FADE_TICKS`] later.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChunkFade {
    /// Drawn whole.
    #[default]
    None,
    /// The incoming side since this tick.
    In(u8),
    /// The outgoing side since this tick.
    Out(u8),
}

/// Ticks a crossfade lasts. Half the range of the clock, so a crossfade that ends a few frames
/// late still reads as over.
pub const FADE_TICKS: u32 = 128;

/// `flags` bit 1 of a chunk or batch table entry: it takes part in a level change crossfade (M4.8
/// S). Matches `FLAG_FADING` in the shaders.
pub(crate) const FLAG_FADING: u32 = 1 << 1;
/// `flags` bit 2: the outgoing side of its crossfade.
pub(crate) const FLAG_FADE_OUT: u32 = 1 << 2;
/// `flags` bits 16 to 23: the clock tick the crossfade started at.
pub(crate) const FADE_SHIFT: u32 = 16;

impl ChunkFade {
    /// The crossfade bits of a table entry's flags.
    pub(crate) fn flags(self) -> u32 {
        match self {
            Self::None => 0,
            Self::In(start) => FLAG_FADING | u32::from(start) << FADE_SHIFT,
            Self::Out(start) => FLAG_FADING | FLAG_FADE_OUT | u32::from(start) << FADE_SHIFT,
        }
    }
}

/// The planet as the GPU needs it, relative to the camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlanetView {
    /// Planet centre relative to the camera in metres (body fixed axes).
    pub centre_m: Vec3,
    /// Mean radius in metres; the atmosphere's ground.
    pub radius_m: f32,
    /// Radius of a sphere the terrain never dips below, for the horizon test in the cull pass.
    pub occluder_radius_m: f32,
}

/// The star's light at the planet, above the atmosphere.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SunLight {
    /// Unit direction towards the sun in body fixed axes.
    pub direction: Vec3,
    /// Illuminance above the atmosphere in the renderer's linear units (1.0 is the Sun at 1 AU),
    /// per colour channel: the star's colour from its temperature (D44,
    /// `vx_universe::photometry::star_rgb`).
    pub illuminance: Vec3,
    /// Angular radius of the disc.
    pub angular_radius_rad: f32,
}

/// The moon: its disc drawn by the sky branch of the lighting (Lommel-Seeliger with a seeded
/// albedo pattern and planetshine) and its light a second directional light on the terrain
/// (D43).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoonLight {
    /// Moon centre relative to the camera in metres (body fixed axes).
    pub centre_m: Vec3,
    /// Moon radius in metres.
    pub radius_m: f32,
    /// Linear albedo of the surface, 0 to 1.
    pub albedo: f32,
    /// Illuminance of the moonlight at the planet above the atmosphere by its phase, in the units
    /// of [`SunLight::illuminance`], per channel (`vx_universe::photometry::moon_illuminance`).
    pub illuminance: Vec3,
    /// Phase angle seen from the planet in radians: 0 full, pi new.
    pub phase_angle_rad: f32,
    /// Weight of the sky view and aerial perspective LUTs and the marches built for the moon:
    /// the moon's share added to the sun's, which always counts in full, not a crossfade (D43 as
    /// amended), so the sun keeps lighting the air it reaches, such as the limb seen from orbit
    /// over the night side. 0 is the sun alone (the LUT pair passes are skipped and every lookup
    /// is the sun's bit for bit), 1 the sun plus all of the moon.
    pub light_blend: f32,
}

impl Default for PlanetView {
    fn default() -> Self {
        Self {
            centre_m: Vec3::new(0.0, -10_000.0, 0.0),
            radius_m: 10_000.0,
            occluder_radius_m: 9_000.0,
        }
    }
}

impl Default for SunLight {
    fn default() -> Self {
        Self {
            direction: Vec3::new(0.3, 0.8, 0.5).normalize(),
            illuminance: Vec3::ONE,
            angular_radius_rad: 0.004_65,
        }
    }
}

/// GPU time per pass from timestamp queries, read back a few frames late; `None` from
/// [`Renderer::gpu_timings`] when the adapter has no timestamp queries.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GpuTimings {
    /// Pass name and milliseconds, in frame order.
    pub passes: Vec<(&'static str, f64)>,
    /// Frames since the readback that produced these values.
    pub frames_old: u32,
}

impl GpuTimings {
    /// Names of the passes that count against [`Budgets::SKY_AND_LIGHTING_MS`]: the four LUT
    /// passes (the static two only on frames after a parameter change), the second light's sky
    /// view and aerial perspective LUTs (only where the dominant light changes, D43), the sky SH
    /// projection (D39), the half resolution clouds (only while there are any, D60) and the lighting
    /// passes.
    pub const SKY_AND_LIGHTING_PASSES: [&'static str; 10] = [
        "transmittance lut",
        "multiple scattering lut",
        "sky view lut",
        "aerial perspective lut",
        "sky view lut (second light)",
        "aerial perspective lut (second light)",
        "sky sh",
        "lighting ambient",
        "clouds",
        "lighting",
    ];
    /// Names of the passes that count against [`Budgets::CULL_MS`]: the main view's cull and
    /// compaction, one span from a marker pass to the start of the terrain pass (D46). The
    /// cascades' culls are inside their own first [`GpuTimings::SHADOW_PASSES`] span (D37).
    pub const CULL_PASSES: [&'static str; 1] = ["cull"];
    /// Names of the passes that count against [`Budgets::RIVER_DEPTH_MS`]: the river corridors
    /// drawn into the river depth and attribute targets (D33, D52). The water itself is shaded inside the lighting pass since D42, so its
    /// share of [`Budgets::WATER_MS`] has no pass of its own and is measured by the `--no-water`
    /// A/B.
    pub const RIVER_DEPTH_PASSES: [&'static str; 1] = ["river depth"];
    /// Names of the passes that count against [`Budgets::SHADOW_MS`]: one per cascade layer
    /// rendered this frame, culls included (D37), and the far shadow (D38).
    pub const SHADOW_PASSES: [&'static str; 5] =
        ["shadow 0", "shadow 1", "shadow 2", "shadow 3", "far shadow"];
    /// Names of the passes that count against [`Budgets::AO_MS`] (D40): the view depth
    /// prefilter, the main pass and the two denoise passes.
    pub const AO_PASSES: [&'static str; 4] = ["ao depth", "ao", "ao denoise", "ao final"];
    /// Names of the passes that count against [`Budgets::POST_MS`] (D41).
    pub const POST_PASSES: [&'static str; 3] = ["bloom", "exposure", "tonemap"];
    /// Names of the passes of the render scale (M4.7), counted in [`GpuTimings::post_ms`] with
    /// [`GpuTimings::POST_PASSES`]: the upscale, which runs only below a scale of 1.
    pub const UPSCALE_PASSES: [&'static str; 1] = ["upscale"];
    /// Names of the vegetation's own passes (D59): the instance cull. Its draws run inside the
    /// terrain and the cascade passes, so their share of [`Budgets::VEGETATION_MS`] is measured
    /// by the `--no-vegetation` A/B.
    pub const VEGETATION_PASSES: [&'static str; 1] = ["vegetation cull"];
    /// Names of the ships' shadow passes (D85), one per map.
    pub const SHIP_SHADOW_PASSES: [&'static str; 2] = ["ship shadow 0", "ship shadow 1"];
    /// Names of the passes of the ships' own light (D84): the instruments, and the lamps, glows,
    /// glass and screens. With [`GpuTimings::SHIP_SHADOW_PASSES`] the timed part of
    /// [`Budgets::SHIP_GPU_MS`]; the draws in the terrain pass and the shadow lookup in the
    /// lighting are measured by the `--no-ships` A/B.
    pub const SHIP_LIGHT_PASSES: [&'static str; 2] = ["ship panel", "ship light"];
    /// Names of the passes whose cost does not follow the scene's pixel count (M4.7): the
    /// shadow cascades and their culls, the main view's cull, the vegetation cull, the atmosphere
    /// LUTs and the sky SH (fixed sizes), the ships' shadow maps and instruments, the exposure
    /// (reads the histogram), the upscale, the hologram and egui (the window's size).
    /// Dynamic resolution scales the rest ([`GpuTimings::scene_scaled_ms`]).
    pub const FIXED_PASSES: [&'static str; 21] = [
        "shadow 0",
        "shadow 1",
        "shadow 2",
        "shadow 3",
        "far shadow",
        "cull",
        "vegetation cull",
        "transmittance lut",
        "multiple scattering lut",
        "sky view lut",
        "aerial perspective lut",
        "sky view lut (second light)",
        "aerial perspective lut (second light)",
        "sky sh",
        "ship shadow 0",
        "ship shadow 1",
        "ship panel",
        "exposure",
        "upscale",
        "hologram",
        "egui",
    ];

    /// GPU time of the passes whose cost does not follow the scene's pixel count
    /// ([`GpuTimings::FIXED_PASSES`]).
    pub fn fixed_ms(&self) -> f64 {
        self.sum_of(&Self::FIXED_PASSES)
    }

    /// GPU time of the passes at the scene's resolution, which follow the render scale: every
    /// timed pass but [`GpuTimings::FIXED_PASSES`].
    pub fn scene_scaled_ms(&self) -> f64 {
        self.passes
            .iter()
            .filter(|(n, _)| !Self::FIXED_PASSES.contains(n))
            .map(|(_, ms)| ms)
            .sum()
    }

    fn sum_of(&self, names: &[&str]) -> f64 {
        self.passes
            .iter()
            .filter(|(n, _)| names.contains(n))
            .map(|(_, ms)| ms)
            .sum()
    }

    /// GPU time of the main view's cull and compaction, the cull budget.
    pub fn cull_ms(&self) -> f64 {
        self.sum_of(&Self::CULL_PASSES)
    }

    /// GPU time of the river depth pass. Not the water's share, which the lighting pass holds
    /// (D42) and the `--no-water` A/B measures.
    pub fn river_depth_ms(&self) -> f64 {
        self.sum_of(&Self::RIVER_DEPTH_PASSES)
    }

    /// GPU time of the shadow passes, the shadow budget.
    pub fn shadow_ms(&self) -> f64 {
        self.sum_of(&Self::SHADOW_PASSES)
    }

    /// GPU time of the AO passes, the AO budget.
    pub fn ao_ms(&self) -> f64 {
        self.sum_of(&Self::AO_PASSES)
    }

    /// GPU time of bloom, exposure, the tonemap and the upscale, the post budget.
    pub fn post_ms(&self) -> f64 {
        self.sum_of(&Self::POST_PASSES) + self.sum_of(&Self::UPSCALE_PASSES)
    }

    /// GPU time of the vegetation's instance cull, part of the vegetation budget.
    pub fn vegetation_cull_ms(&self) -> f64 {
        self.sum_of(&Self::VEGETATION_PASSES)
    }

    /// GPU time of the ships' shadow maps, part of [`Budgets::SHIP_GPU_MS`].
    pub fn ship_shadow_ms(&self) -> f64 {
        self.sum_of(&Self::SHIP_SHADOW_PASSES)
    }

    /// GPU time of the ships' own light and the instruments, part of [`Budgets::SHIP_GPU_MS`].
    pub fn ship_light_ms(&self) -> f64 {
        self.sum_of(&Self::SHIP_LIGHT_PASSES)
    }

    /// GPU time of sky and post, the roadmap's M4 exit against [`Budgets::SKY_AND_POST_MS`]:
    /// [`GpuTimings::sky_and_lighting_ms`] plus [`GpuTimings::post_ms`] (D46): the LUT passes,
    /// the sky SH, the lighting pass, bloom, exposure and the tonemap. The lighting pass shades
    /// the water too (D42), so this includes the water share, which only the `--no-water` A/B
    /// separates; with water on screen it is an upper bound of the exit's figure.
    pub fn sky_and_post_ms(&self) -> f64 {
        self.sky_and_lighting_ms() + self.post_ms()
    }

    /// Sum of all timed passes in milliseconds.
    pub fn total_ms(&self) -> f64 {
        self.passes.iter().map(|(_, ms)| ms).sum()
    }

    /// Milliseconds of the named pass, `None` when it was not timed in this frame.
    pub fn pass_ms(&self, name: &str) -> Option<f64> {
        self.passes
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, ms)| *ms)
    }

    /// GPU time of the atmosphere LUTs, the sky SH and the lighting pass with the water inside it
    /// (D42), against [`Budgets::SKY_AND_LIGHTING_MS`] plus [`Budgets::WATER_MS`]; the
    /// `--no-water` A/B separates the two.
    pub fn sky_and_lighting_ms(&self) -> f64 {
        self.sum_of(&Self::SKY_AND_LIGHTING_PASSES)
    }
}

/// Pool occupancy for the overlay and the GPU budget check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PoolStats {
    /// Bytes of the vertex pool in use.
    pub vertex_bytes_used: usize,
    /// Bytes of the vertex pool.
    pub vertex_bytes_capacity: usize,
    /// Bytes of the index pool in use.
    pub index_bytes_used: usize,
    /// Bytes of the index pool.
    pub index_bytes_capacity: usize,
    /// Largest allocatable range in each pool, which shows fragmentation.
    pub largest_free_vertex_bytes: usize,
    /// Largest allocatable range of the index pool.
    pub largest_free_index_bytes: usize,
    /// Resident meshes.
    pub meshes: usize,
    /// Material textures and other fixed terrain resources.
    pub texture_bytes: usize,
}

impl PoolStats {
    /// Bytes the pools, the compacted index copy and the material textures occupy on the GPU.
    pub fn gpu_bytes(&self) -> usize {
        self.vertex_bytes_capacity + 2 * self.index_bytes_capacity + self.texture_bytes
    }
}

/// Nominal GPU bytes of the water system by part (D33), counted against
/// [`Budgets::GPU_WATER_BYTES`]: textures at width times height times texel size with one mip
/// and one sample, buffers at their allocated size. Capacity rather than occupancy, as in
/// [`PoolStats::gpu_bytes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WaterMemory {
    /// River vertex and index pools; 0 until the first river mesh upload creates them.
    pub river_pool_bytes: usize,
    /// River placement storage buffer, which doubles with the mesh count.
    pub river_placement_bytes: usize,
    /// River depth target, screen sized.
    pub river_depth_bytes: usize,
    /// River attribute target ([`RIVER_ATTRIBUTE_FORMAT`]), screen sized.
    pub river_attribute_bytes: usize,
    /// The river look palette ([`WATER_PALETTE_SIZE`] entries).
    pub palette_bytes: usize,
    /// Water level map texture: six faces of `(cells + 1)^2` nodes of 8 bytes.
    pub level_map_bytes: usize,
    /// The 3D wave pattern texture.
    pub wave_pattern_bytes: usize,
}

impl WaterMemory {
    /// Sum of all parts.
    pub fn total(&self) -> usize {
        self.river_pool_bytes
            + self.river_placement_bytes
            + self.river_depth_bytes
            + self.river_attribute_bytes
            + self.palette_bytes
            + self.level_map_bytes
            + self.wave_pattern_bytes
    }
}

/// GPU bytes by budgeted group, from [`Renderer::gpu_memory`] (D46). Textures count width times
/// height times texel size with their mips and one sample, buffers their allocated size:
/// capacity, not occupancy. The groups do not overlap; every group but the terrain is a frame
/// resource, summed by [`GpuMemory::frame_resources_bytes`] against
/// [`Budgets::GPU_FRAME_RESOURCES_BYTES`]. Left out: uniform buffers, the stub textures that
/// stand in for disabled passes, the timestamp and capture readbacks, and egui.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GpuMemory {
    /// Terrain pools, compacted index copy and material textures, against
    /// [`Budgets::GPU_TERRAIN_BYTES`].
    pub terrain_bytes: usize,
    /// The water system, against [`Budgets::GPU_WATER_BYTES`]: the river pools and placements,
    /// the river depth and attribute targets, the look palette, the water level map and the wave
    /// pattern.
    pub water: WaterMemory,
    /// G-buffer, depth and the HDR target at the surface size, against
    /// [`Budgets::GPU_FRAME_TARGET_BYTES`]: 49.8 MB at 1920x1080.
    pub frame_target_bytes: usize,
    /// The bloom chains and the two exposure buffers at the surface size (D41), part of
    /// [`Budgets::GPU_FRAME_RESOURCES_BYTES`]: 6.9 MB at 1920x1080.
    pub post_bytes: usize,
    /// The scene sized sRGB target the tonemap writes below a render scale of 1 (M4.7), part of
    /// [`Budgets::GPU_FRAME_RESOURCES_BYTES`]: 4.7 MB at 0.75 of 1920x1080, 0 at a scale of 1.
    pub upscale_bytes: usize,
    /// The ambient occlusion targets at half the surface size (D40): the view depth mips, the
    /// intermediates and the target the lighting reads, part of
    /// [`Budgets::GPU_FRAME_RESOURCES_BYTES`]: 6.4 MB at 1920x1080.
    pub ao_bytes: usize,
    /// The half resolution target of the lighting's low frequency terms (three Rgba16Float
    /// layers, M4.6), part of [`Budgets::GPU_FRAME_RESOURCES_BYTES`]: 12.4 MB at 1920x1080, 0
    /// with `half_res_ambient` off.
    pub ambient_bytes: usize,
    /// The shadow array (D37), part of [`Budgets::GPU_FRAME_RESOURCES_BYTES`] (D46): 33.6 MB at
    /// the defaults, 0 until the engine sizes it and with `--no-shadows`.
    pub shadow_bytes: usize,
    /// The star buckets the sky reads (D43): 0.7 MB for the default 6,000 stars, the 16 byte
    /// stub until a catalogue is uploaded.
    pub star_bytes: usize,
    /// The atmosphere's LUTs (transmittance, multiple scattering, irradiance, and the sky view
    /// and aerial perspective pairs of both lights, D25, D43) and the sky SH buffers (D39):
    /// 1.0 MB, fixed.
    pub lut_bytes: usize,
    /// The culling (D10, D37): the chunk table it reads (64 bytes per slot, doubling with the
    /// resident meshes up to 4.2 MB), the per view counters and cull views, the five visible
    /// lists (2.6 MB) and the counter readbacks. The compacted index buffer is in
    /// [`GpuMemory::terrain_bytes`].
    pub cull_bytes: usize,
    /// The vegetation (D59): the model pools and tables, the instance pool and its batch table,
    /// the visible lists, counters and draw arguments, against [`Budgets::GPU_VEGETATION_BYTES`];
    /// not a frame resource.
    pub vegetation_bytes: usize,
    /// The planet surface map's levels (M4.8 A), against [`Budgets::GPU_SURFACE_MAP_BYTES`]; not
    /// a frame resource. 0 until a map is set.
    pub surface_map_bytes: usize,
    /// The ships: meshes with their light maps, the shadow maps from the first ship on and the
    /// instrument texture from the first instruments on, against [`Budgets::GPU_SHIP_BYTES`]; not
    /// a frame resource.
    pub ship_bytes: usize,
    /// The hologram's map and its points and marks (D104), part of
    /// [`Budgets::GPU_FRAME_RESOURCES_BYTES`]: 1.6 MB with a map of 256 texels a side.
    pub hologram_bytes: usize,
}

impl GpuMemory {
    /// Every frame resource: all groups but the terrain, against
    /// [`Budgets::GPU_FRAME_RESOURCES_BYTES`] (D46).
    pub fn frame_resources_bytes(&self) -> usize {
        self.water.total()
            + self.frame_target_bytes
            + self.post_bytes
            + self.upscale_bytes
            + self.ao_bytes
            + self.ambient_bytes
            + self.shadow_bytes
            + self.star_bytes
            + self.lut_bytes
            + self.cull_bytes
            + self.hologram_bytes
    }
}

/// Culling results read back from the GPU; `frames_old` says how stale they are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CullStats {
    /// Chunks that passed the frustum and horizon tests.
    pub visible_chunks: u32,
    /// Triangles in the index ranges of the visible chunks.
    pub triangles: u32,
    /// Of those, the triangles of chunks in a level change crossfade (M4.8 S).
    pub fading_triangles: u32,
    /// Frames since the readback that produced these values.
    pub frames_old: u32,
}

/// Depth format for every 3D pass: 32 bit float with reverse-Z (D4).
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// G-buffer albedo: linear albedo stored as sRGB (D25), the GGX roughness in alpha (D39).
pub const GBUFFER_ALBEDO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
/// G-buffer normal: unit normal in body fixed axes in xyz, the cavity in w: the share of the
/// ambient light the surface's small scale hollows block, 0 for none (D39).
pub const GBUFFER_NORMAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Material ids the terrain shader blends, 0 to 12: one weight varying each in
/// `assets/shaders/terrain.wgsl` (`MAX_WEIGHTED_ID` there is this minus one). The material array
/// may hold at most this many layers; ids 13 to 15 are free (D34).
pub const TERRAIN_MATERIAL_IDS: usize = 13;
/// Lit scene radiance before tonemapping.
pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Every shader file the renderer compiles, for hot reload through [`Renderer::reload_shader`].
/// The seven files of the lighting module (atmosphere, shadow_sample, air, ao_sample, night, water,
/// lighting) rebuild the lighting and the water's wave pattern pipelines together (and the LUT
/// pipelines for `atmosphere.wgsl`); `terrain.wgsl` rebuilds the terrain's and the shadow
/// cascades', which copy its vertex section; every other file rebuilds the pipelines of its own
/// pass.
pub const SHADER_FILES: [&str; 21] = [
    "terrain.wgsl",
    "terrain_cull.wgsl",
    "atmosphere.wgsl",
    "shadow_sample.wgsl",
    "air.wgsl",
    "ao_sample.wgsl",
    "night.wgsl",
    "lighting.wgsl",
    "water.wgsl",
    "river.wgsl",
    "tonemap.wgsl",
    "shadow.wgsl",
    "ao.wgsl",
    "bloom.wgsl",
    "exposure.wgsl",
    "vegetation.wgsl",
    "vegetation_cull.wgsl",
    "impostor.wgsl",
    "ship.wgsl",
    "upscale.wgsl",
    "hologram.wgsl",
];
/// Depth clear value for reverse-Z: 0.0 is infinitely far.
pub const DEPTH_CLEAR: f32 = 0.0;
/// Depth test for reverse-Z: nearer fragments have greater depth.
pub const DEPTH_COMPARE: wgpu::CompareFunction = wgpu::CompareFunction::Greater;

#[derive(Debug, thiserror::Error)]
/// Why the renderer could not be created.
pub enum RenderError {
    #[error("creating the surface: {0}")]
    /// The window surface could not be created.
    Surface(#[from] wgpu::CreateSurfaceError),
    #[error("no compatible GPU adapter: {0}")]
    /// No adapter is compatible with the surface.
    Adapter(#[from] wgpu::RequestAdapterError),
    #[error("requesting the device: {0}")]
    /// The device request failed.
    Device(#[from] wgpu::RequestDeviceError),
    #[error("the surface is not supported by the adapter")]
    /// The surface has no sRGB format or no default configuration with the adapter.
    UnsupportedSurface,
    #[error("terrain pools need {requested} bytes, over the {budget} byte GPU terrain budget")]
    /// The configured pools do not fit [`Budgets::GPU_TERRAIN_BYTES`].
    PoolBudget {
        /// Bytes the pools and the compacted index copy need.
        requested: usize,
        /// The budget in bytes.
        budget: usize,
    },
    #[error("terrain pools need a {needed} byte storage binding, the adapter allows {supported}")]
    /// The adapter cannot bind a storage buffer as large as the pools need.
    PoolBindingTooLarge {
        /// Bytes of the storage binding the pools need.
        needed: u64,
        /// Bytes of the largest storage binding the adapter allows.
        supported: u64,
    },
    #[error("the ship mesh cannot be drawn: {0}")]
    /// A ship mesh with nothing in it, or whose parts contradict each other.
    ShipMesh(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Settings fixed at renderer creation.
pub struct RenderSettings {
    /// Wait for vertical blank. Off gives uncapped frame times for measurements.
    pub vsync: bool,
    /// Sizes of the terrain pools.
    pub pools: TerrainPoolConfig,
}

/// egui output for one frame, already tessellated.
pub struct EguiFrame<'a> {
    /// Tessellated egui primitives drawn on top of the scene.
    pub primitives: &'a [egui::ClippedPrimitive],
    /// Consumed by [`Renderer::render`]; egui asserts in debug builds that every delta is applied.
    pub textures_delta: egui::TexturesDelta,
    /// Scale from egui points to pixels.
    pub pixels_per_point: f32,
}

/// Everything the renderer needs for one frame besides the persistent chunk table (D23).
pub struct FrameInput<'a> {
    /// Projection times the rotation only view matrix (body fixed axes to clip space).
    pub view_proj: Mat4,
    /// Camera position relative to the render origin in metres, within the rebase distance.
    pub camera_offset_m: Vec3,
    /// Planet centre and radii relative to the camera.
    pub planet: PlanetView,
    /// The star light at the planet.
    pub sun: SunLight,
    /// The moon drawn in the sky, if any.
    pub moon: Option<MoonLight>,
    /// The water surface this frame (D33).
    pub water: WaterView,
    /// The sun's shadow cascades, `None` without shadows (D37).
    pub shadow: Option<ShadowView>,
    /// The orientation of the stars (D43).
    pub night: NightView,
    /// How the exposure is chosen (D41).
    pub exposure: ExposureControl,
    /// The ships (D76). Any number draws; [`MAX_SHIPS`] says what only the nearest have.
    pub ships: &'a [ShipDraw],
    /// The light the ship shadows follow (D85), there whatever the cascades do: a hull must keep
    /// the sun out at any height and with `shadow` off.
    pub ship_light: Option<ShadowLight>,
    /// The instruments, drawn into the texture the ships' screens show (D90); without it the
    /// texture keeps what it holds.
    pub panel: Option<EguiFrame<'a>>,
    /// The UI drawn after the scene, if any.
    pub egui: Option<EguiFrame<'a>>,
    /// The hologram over the scene and under the UI, if any (D104).
    pub hologram: Option<HologramView<'a>>,
}

/// Outcome of one [`Renderer::render`] call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameResult {
    /// Whether the frame was presented.
    pub status: FrameStatus,
    /// Time spent waiting for a swapchain image. With vsync this is where the frame waits for the
    /// display, so it is excluded from CPU work time.
    pub acquire_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// What happened to a frame.
pub enum FrameStatus {
    /// The frame was drawn and queued for presentation.
    Presented,
    /// The surface was outdated, lost, occluded or timed out; nothing was drawn this frame.
    Skipped(&'static str),
}

#[derive(Debug, Clone)]
/// The adapter and the surface configuration in use, for logs and benchmark lines.
pub struct GpuInfo {
    /// Adapter name.
    pub adapter: String,
    /// Graphics API backend, such as Metal or Vulkan.
    pub backend: String,
    /// Present mode of the swapchain.
    pub present_mode: String,
    /// Format of the swapchain images.
    pub surface_format: String,
    /// `wgpu::DeviceType` of the adapter, as text.
    pub device_type: String,
    /// The adapter's kind, the input of the automatic quality preset (M4.7).
    pub adapter_kind: AdapterKind,
}

/// The wgpu device, the surface and every pass of the frame in the order of the module
/// documentation, egui last.
pub struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    /// sRGB view format the 3D passes render through; egui draws through the surface's own format.
    scene_format: wgpu::TextureFormat,
    /// Set when the last image was suboptimal; the surface cannot be reconfigured while an image
    /// is held, so it happens before the next acquire.
    reconfigure: bool,
    passes: FramePasses,
    egui: egui_wgpu::Renderer,
    capture: capture::Capture,
    info: GpuInfo,
    /// Scene size over window size (M4.7, [`DisplayParams::render_scale`]).
    render_scale: f64,
    /// [`DisplayParams::upscale_sharpness`].
    upscale_sharpness: f32,
}

impl Renderer {
    /// Creates the device and surface. Blocks on adapter and device requests once at startup.
    pub fn new(window: Arc<Window>, settings: RenderSettings) -> Result<Self, RenderError> {
        if settings.pools.gpu_bytes() > Budgets::GPU_TERRAIN_BYTES {
            return Err(RenderError::PoolBudget {
                requested: settings.pools.gpu_bytes(),
                budget: Budgets::GPU_TERRAIN_BYTES,
            });
        }
        clouds::CloudPattern::warm();
        let size = window.inner_size();
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let surface = instance.create_surface(window)?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            ..Default::default()
        }))?;
        // Each pool is one storage binding; the WebGPU default binding limit (128 MiB) is below
        // the default vertex pool, so the limit is raised to the pool size when the adapter can.
        let pool_bytes = settings.pools.vertex_bytes.max(settings.pools.index_bytes) as u64;
        let adapter_limits = adapter.limits();
        let mut required_limits = wgpu::Limits::default();
        required_limits.max_sampled_textures_per_shader_stage =
            SAMPLED_TEXTURES_PER_STAGE.min(adapter_limits.max_sampled_textures_per_shader_stage);
        required_limits.max_storage_buffer_binding_size = required_limits
            .max_storage_buffer_binding_size
            .max(pool_bytes);
        required_limits.max_buffer_size = required_limits.max_buffer_size.max(pool_bytes);
        if required_limits.max_storage_buffer_binding_size
            > adapter_limits.max_storage_buffer_binding_size
            || required_limits.max_buffer_size > adapter_limits.max_buffer_size
        {
            return Err(RenderError::PoolBindingTooLarge {
                needed: pool_bytes,
                supported: adapter_limits
                    .max_storage_buffer_binding_size
                    .min(adapter_limits.max_buffer_size),
            });
        }
        // Timestamps at pass boundaries are all Apple GPUs offer; requested when present so the
        // overlay can show GPU time per pass (engineering rule 4). Unclipped depth keeps shadow
        // casters in front of a cascade's near plane (D37); without it the cascades pancake.
        // BC compression holds the planet surface map in a quarter of the bytes (M4.8 A).
        let required_features = adapter.features()
            & (wgpu::Features::TIMESTAMP_QUERY
                | wgpu::Features::DEPTH_CLIP_CONTROL
                | wgpu::Features::TEXTURE_COMPRESSION_BC);
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("vx device"),
                required_features,
                required_limits,
                ..Default::default()
            }))?;
        // Validation errors outside an error scope are logged rather than aborting, so a bad
        // hot reloaded shader can never take the process down.
        device.on_uncaptured_error(Arc::new(|error| {
            tracing::error!("wgpu: {error}");
        }));
        device.set_device_lost_callback(|reason, message| {
            tracing::error!("wgpu device lost ({reason:?}): {message}");
        });

        // Lighting is computed in linear space and written through an sRGB view. egui expects a
        // non sRGB target, so the surface itself is the linear format when the platform has it.
        let caps = surface.get_capabilities(&adapter);
        let scene_format = caps
            .formats
            .iter()
            .copied()
            .find(wgpu::TextureFormat::is_srgb)
            .ok_or(RenderError::UnsupportedSurface)?;
        let linear = scene_format.remove_srgb_suffix();
        let format = if caps.formats.contains(&linear) {
            linear
        } else {
            scene_format
        };
        let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT;
        if caps.usages.contains(wgpu::TextureUsages::COPY_SRC) {
            usage |= wgpu::TextureUsages::COPY_SRC;
        }
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .ok_or(RenderError::UnsupportedSurface)?;
        config.format = format;
        config.view_formats = if format == scene_format {
            vec![]
        } else {
            vec![scene_format]
        };
        config.usage = usage;
        config.present_mode = if settings.vsync {
            wgpu::PresentMode::AutoVsync
        } else {
            wgpu::PresentMode::AutoNoVsync
        };
        surface.configure(&device, &config);

        let adapter_info = adapter.get_info();
        let info = GpuInfo {
            adapter: adapter_info.name.clone(),
            backend: format!("{:?}", adapter_info.backend),
            present_mode: format!("{:?}", config.present_mode),
            surface_format: format!("{format:?} (scene {scene_format:?})"),
            device_type: format!("{:?}", adapter_info.device_type),
            adapter_kind: match adapter_info.device_type {
                wgpu::DeviceType::IntegratedGpu => AdapterKind::Integrated,
                wgpu::DeviceType::DiscreteGpu => AdapterKind::Discrete,
                wgpu::DeviceType::Cpu => AdapterKind::Software,
                wgpu::DeviceType::VirtualGpu | wgpu::DeviceType::Other => AdapterKind::Other,
            },
        };
        tracing::info!(
            "GPU {} on {}, surface {} {}x{}, {}",
            info.adapter,
            info.backend,
            info.surface_format,
            config.width,
            config.height,
            info.present_mode
        );

        let passes = FramePasses::new(
            &device,
            &queue,
            (config.width, config.height),
            settings.pools,
            scene_format,
        );
        let egui = egui_wgpu::Renderer::new(&device, format, egui_wgpu::RendererOptions::default());
        let capture = capture::Capture::new(usage.contains(wgpu::TextureUsages::COPY_SRC));
        if !passes.timer.supported() {
            tracing::info!("no timestamp queries on this adapter; GPU pass timings disabled");
        }

        let renderer = Self {
            surface,
            device,
            queue,
            config,
            scene_format,
            reconfigure: false,
            passes,
            egui,
            capture,
            info,
            render_scale: 1.0,
            upscale_sharpness: DisplayParams::default().upscale_sharpness as f32,
        };
        renderer.warn_if_over_budget("startup");
        Ok(renderer)
    }

    /// The adapter and the surface configuration in use.
    pub fn info(&self) -> &GpuInfo {
        &self.info
    }

    /// Width and height of the surface in pixels.
    pub fn surface_size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    /// Width and height in pixels the scene passes render at: the surface size times the render
    /// scale (M4.7).
    pub fn scene_size(&self) -> (u32, u32) {
        self.passes.targets.size
    }

    /// The render scale in use.
    pub fn render_scale(&self) -> f64 {
        self.render_scale
    }

    /// Renders the scene at `scale` times the surface size, clamped to
    /// [`DisplayParams::RENDER_SCALE_RANGE`], and upscales it into the surface (M4.7). Recreates
    /// the screen sized targets when the scene size changes, so a caller adjusting it every frame
    /// pays an allocation every frame.
    pub fn set_render_scale(&mut self, scale: f64) {
        let range = DisplayParams::RENDER_SCALE_RANGE;
        let scale = if scale.is_finite() {
            scale.clamp(*range.start(), *range.end())
        } else {
            1.0
        };
        self.render_scale = scale;
        self.resize_scene("a render scale change");
    }

    /// Strength of the upscale's sharpening, 0 to 1 ([`DisplayParams::upscale_sharpness`]).
    pub fn set_upscale_sharpness(&mut self, sharpness: f64) {
        self.upscale_sharpness = sharpness.clamp(0.0, 1.0) as f32;
    }

    fn resize_scene(&mut self, after: &str) {
        let surface = self.surface_size();
        let scene = DisplayParams::scene_size(self.render_scale, surface);
        if scene == surface {
            self.passes.upscale.release();
        }
        if scene != self.passes.targets.size {
            self.passes.resize(&self.device, scene.0, scene.1);
            self.warn_if_over_budget(after);
        }
    }

    /// Reconfigures the surface and recreates the screen sized targets. A zero size is ignored.
    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.resize_scene("a resize");
    }

    /// Copies a packed mesh into the pools, writes its chunk table entry and returns its chunk
    /// slot. The slot is written into every vertex's fourth word before the copy (D14). Indices
    /// are mesh local. Fails without side effects when a pool or the slot table is full.
    pub fn upload_mesh(
        &mut self,
        mesh: &MeshUpload,
        placement: ChunkPlacement,
    ) -> Result<MeshHandle, PoolError> {
        self.passes
            .terrain
            .upload_mesh(&self.queue, mesh, placement)
    }

    /// Replaces a resident chunk's placement; the table entry is rewritten before the next frame.
    pub fn set_placement(&mut self, handle: MeshHandle, placement: ChunkPlacement) {
        self.passes.terrain.set_placement(handle, placement);
    }

    /// Releases the mesh's pool ranges and slot; it is not drawn from the next frame on. The slot
    /// may be handed to the next upload.
    pub fn free_mesh(&mut self, handle: MeshHandle) {
        self.passes.terrain.free_mesh(handle);
    }

    /// Sets the mesh's part in a level change crossfade (M4.8 S); a four byte flag change in its
    /// chunk table entry. The mesh draws only where its placement is visible.
    pub fn set_fade(&mut self, handle: MeshHandle, fade: ChunkFade) {
        self.passes.terrain.set_fade(handle, fade);
    }

    /// Sets the crossfades' clock for the next frame, in ticks modulo 256; a crossfade lasts
    /// [`FADE_TICKS`] of them.
    pub fn set_fade_clock(&mut self, tick: u8) {
        self.passes.terrain.set_fade_clock(tick);
    }

    /// Sets a batch's part in its chunk's level change crossfade (M4.8 S). A plant stands at the
    /// same place in the chunks of every level that scatters its layer (D59), so in a crossfade
    /// the incoming batch draws those whole and the outgoing batch leaves them out; the layers
    /// in `layers` (bit per `VegetationModel::layer`), which only this side's level scatters,
    /// grow in or shrink away with the crossfade.
    pub fn set_instance_fade(&mut self, handle: InstanceHandle, fade: ChunkFade, layers: u8) {
        self.passes.vegetation.set_fade(handle, fade, layers);
    }

    /// Sets the planet's atmosphere (D25); the static LUTs are recomputed over the next two
    /// frames. The atmosphere's ground is [`PlanetView::radius_m`] of each frame; a different
    /// `planet_radius_m` here is logged once and the frame's radius wins.
    pub fn set_atmosphere(&mut self, atmosphere: &AtmosphereParams, planet_radius_m: f64) {
        self.passes
            .atmosphere
            .set_params(atmosphere, planet_radius_m);
    }

    /// Takes the bloom and exposure fields of the lighting parameters (D41):
    /// `bloom_intensity`, `exposure_range_ev`, `night_adaptation` and `adaptation_s`, validated by
    /// [`LightingParams::validate`]. [`LightingParams::default`] until called.
    pub fn set_post_params(&mut self, lighting: &LightingParams) {
        self.passes.post.set_params(lighting);
    }

    /// Takes the surface fields of the lighting parameters (D49): `albedo_variation` and
    /// `detail_normal_strength`, validated by [`LightingParams::validate`]. Both 0 until called,
    /// which draws the terrain as in M4.
    pub fn set_surface_params(&mut self, lighting: &LightingParams) {
        self.passes.terrain.set_surface_look(
            &self.queue,
            lighting.albedo_variation as f32,
            lighting.detail_normal_strength as f32,
        );
    }

    /// Keeps the lighting at full resolution whatever the configuration says (the A/B of
    /// `--full-res-lighting`).
    pub fn force_full_res_lighting(&mut self) {
        self.passes.lighting.forbid_half_res();
    }

    /// Takes `half_res_ambient` of the lighting parameters: whether the lighting pass shades its
    /// low frequency terms at half resolution (true) or per pixel.
    pub fn set_lighting_params(&mut self, lighting: &LightingParams) {
        self.passes.lighting.set_half_res(lighting.half_res_ambient);
    }

    /// Takes the local air of the next frames (D60): the haze, the valley fog, the clouds and the
    /// grading. [`AirView::default`], the planet's own atmosphere alone, until called.
    pub fn set_air(&mut self, air: &AirView) {
        self.passes.set_air(air);
    }

    /// Takes the ambient occlusion fields of the lighting parameters (D40): `ao_radius_m` and
    /// `ao_fade_m`, validated by [`LightingParams::validate`]. [`LightingParams::default`] until
    /// called.
    pub fn set_ao_params(&mut self, lighting: &LightingParams) {
        self.passes.ao.set_params(lighting);
    }

    /// Switches the ambient occlusion passes (D40); on by default. Off (`--no-ao`), the passes are
    /// skipped and the lighting reads a visibility of 1 everywhere.
    pub fn set_ao_enabled(&mut self, enabled: bool) {
        self.passes.ao.set_enabled(enabled);
    }

    /// The exposure the GPU chose for a recent frame, read back without blocking; `None` until
    /// the first readback completes (D41).
    pub fn exposure_readout(&self) -> Option<ExposureReadout> {
        self.passes.post.readout()
    }

    /// Uploads the star catalogue in celestial (system) axes, bucketed on six face grids for the
    /// sky by [`PreparedStarCatalogue::new`] off the main thread (D43, the layout in `stars.rs`),
    /// replacing any earlier one. Only copies the buckets into a new buffer (about 3 entries per
    /// star, 666 KiB for 6,000 stars). Until called, the sky has no stars.
    pub fn set_star_catalogue(&mut self, catalogue: &PreparedStarCatalogue) {
        self.passes.stars.set_prepared(&self.device, catalogue);
        self.warn_if_over_budget("the star catalogue upload");
    }

    /// Sizes the sun's shadow array (D37) from the lighting configuration; the same shape again
    /// keeps the maps. Until called, the renderer draws no cascades.
    pub fn set_shadow_maps(&mut self, maps: ShadowMaps) {
        let before = self.passes.shadow.bytes();
        self.passes.shadow.configure(&self.device, maps);
        if self.passes.shadow.bytes() != before {
            self.warn_if_over_budget("a shadow array change");
        }
    }

    /// Uploads the planet's elevation for the mountain shadows beyond the cascades (D38,
    /// stretch, not built: stores nothing).
    pub fn set_elevation_map(&mut self, map: &ElevationMap) {
        self.passes
            .shadow
            .set_elevation_map(&self.device, &self.queue, map);
    }

    /// GPU time per pass, or `None` when the adapter has no timestamp queries or no readback has
    /// completed yet.
    pub fn gpu_timings(&self) -> Option<GpuTimings> {
        self.passes.timer.timings()
    }

    /// Whether the adapter has timestamp queries, so [`Renderer::gpu_timings`] can ever return
    /// timings.
    pub fn has_gpu_timings(&self) -> bool {
        self.passes.timer.supported()
    }

    /// Uploads a prepared material texture array (mip chains built by
    /// [`MaterialTextures::prepare`] off the main thread). Until called, a built in debug pattern
    /// is used (magenta for layer 0, then grey, brown, green, yellow). A set the device cannot
    /// hold is logged and the previous array stays bound.
    pub fn set_material_textures(&mut self, textures: &PreparedMaterialTextures) {
        self.passes
            .terrain
            .set_material_textures(&self.device, &self.queue, textures);
        let stats = self.passes.terrain.pool_stats();
        if stats.gpu_bytes() > Budgets::GPU_TERRAIN_BYTES {
            tracing::warn!(
                "GPU terrain memory {} bytes exceeds the {} byte budget after the material upload",
                stats.gpu_bytes(),
                Budgets::GPU_TERRAIN_BYTES
            );
        }
    }

    /// Sets the rock column of the terrain pass's `rock_tint` (M4.8).
    pub fn set_rock_palette(&mut self, palette: &RockPalette) {
        self.passes.terrain.set_rock_palette(&self.queue, palette);
    }

    /// Sets the provinces the terrain pass colours rock by, per pixel (D67). On provinces the
    /// device cannot hold, logs and keeps the previous ones.
    pub fn set_rock_provinces(&mut self, provinces: &RockProvinces) {
        if let Err(e) = self
            .passes
            .terrain
            .set_rock_provinces(&self.device, &self.queue, provinces)
        {
            tracing::warn!("rock provinces not set: {e}");
        }
    }

    /// Whether the device samples BC compressed textures: a [`SurfaceMap`] for it should then be
    /// [`SurfaceMapFormat::Bc1`], else [`SurfaceMap::to_rgba8_half`] of it (M4.8 A).
    pub fn supports_bc(&self) -> bool {
        self.device
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
    }

    /// Uploads the planet surface map the far terrain samples (M4.8 A) and enables it. A BC1
    /// map on a device without BC compression is skipped with a warning.
    pub fn set_surface_map(&mut self, map: &SurfaceMap) {
        if map.format == SurfaceMapFormat::Bc1 && !self.supports_bc() {
            tracing::warn!("a BC1 surface map on a device without BC compression; not uploaded");
            return;
        }
        if map.bytes() > Budgets::GPU_SURFACE_MAP_BYTES {
            tracing::warn!(
                "surface map of {} bytes exceeds the {} byte budget",
                map.bytes(),
                Budgets::GPU_SURFACE_MAP_BYTES
            );
        }
        self.passes
            .terrain
            .set_surface_map(&self.device, &self.queue, map);
    }

    /// Terrain pool occupancy and the GPU bytes of the pools and material textures.
    pub fn pool_stats(&self) -> PoolStats {
        self.passes.terrain.pool_stats()
    }

    /// GPU bytes by budgeted group (D46): the terrain, and every frame resource by group with
    /// their total ([`GpuMemory::frame_resources_bytes`]).
    pub fn gpu_memory(&self) -> GpuMemory {
        self.passes.gpu_memory()
    }

    /// Warns when the water, the frame targets or the frame resources as a whole are over their
    /// budget, after a change that can grow them (the level map upload, the star catalogue, a
    /// shadow array change, a resize, startup).
    fn warn_if_over_budget(&self, after: &str) {
        let memory = self.gpu_memory();
        for (group, bytes, budget) in [
            ("water", memory.water.total(), Budgets::GPU_WATER_BYTES),
            (
                "frame target",
                memory.frame_target_bytes,
                Budgets::GPU_FRAME_TARGET_BYTES,
            ),
            (
                "frame resource",
                memory.frame_resources_bytes(),
                Budgets::GPU_FRAME_RESOURCES_BYTES,
            ),
            (
                "vegetation",
                memory.vegetation_bytes,
                Budgets::GPU_VEGETATION_BYTES,
            ),
            ("ship", memory.ship_bytes, Budgets::GPU_SHIP_BYTES),
        ] {
            if bytes > budget {
                tracing::warn!(
                    "GPU {group} memory {bytes} bytes exceeds the {budget} byte budget after {after}"
                );
            }
        }
    }

    /// Uploads the planet's water level map (six faces of `(cells + 1)^2` nodes, D33). Until
    /// called, no analytic water is drawn.
    pub fn set_water_level_map(&mut self, map: &WaterLevelMap) {
        self.passes
            .water
            .set_level_map(&self.device, &self.queue, map);
        self.warn_if_over_budget("the water level map upload");
    }

    /// Uploads the vegetation models (D59, D63), packed off the main thread by
    /// [`PreparedVegetationModels::new`]; replaces any earlier set. Until called, no vegetation
    /// draws.
    pub fn set_vegetation_models(&mut self, models: &PreparedVegetationModels) {
        self.passes
            .vegetation
            .set_models(&self.device, &self.queue, models);
        self.warn_if_over_budget("the vegetation models upload");
    }

    /// Copies one chunk's instances into the vegetation pool with their placement and returns
    /// the batch's handle; the batch slot is written into every instance (D59). Fails without
    /// side effects when the pool or the batch table is full, or the batch is empty.
    pub fn upload_instances(
        &mut self,
        instances: &[vx_core::PackedInstance],
        placement: InstancePlacement,
    ) -> Result<InstanceHandle, PoolError> {
        self.passes
            .vegetation
            .upload(&self.queue, instances, placement)
    }

    /// Replaces a batch's placement (its offset after a rebase, its visibility).
    pub fn set_instance_placement(&mut self, handle: InstanceHandle, placement: InstancePlacement) {
        self.passes.vegetation.set_placement(handle, placement);
    }

    /// Releases a batch's pool range and slot; it is not drawn from the next frame on.
    pub fn free_instances(&mut self, handle: InstanceHandle) {
        self.passes.vegetation.free(handle);
    }

    /// Sets the vegetation's draw distances, levels of detail and shadows;
    /// [`VegetationParams::default`] until called. The terrain's far canopy tint (D59) fades in
    /// under the thinning far trees and its relief (M4.8 V) rises over the impostors' last
    /// stretch, where they fade out, so no ring marks the end of the trees.
    pub fn set_vegetation_params(&mut self, params: &VegetationParams) {
        self.passes.vegetation.set_params(params);
        let range = params.range_m[0].max(1.0);
        let (tint, relief) = if params.impostors {
            (
                (params.thin_from_m.min(0.5 * range), 0.5 * range),
                CanopyRelief {
                    from_m: 0.45 * range,
                    full_m: (1.0 - params.fade.clamp(0.0, 0.5)) * range,
                    scale: params.canopy_relief,
                    crown_from_m: 0.3 * range,
                },
            )
        } else {
            (
                (params.thin_from_m.min(0.6 * range), range),
                CanopyRelief {
                    from_m: 0.8 * range,
                    full_m: 1.6 * range,
                    scale: params.canopy_relief,
                    crown_from_m: 0.6 * range,
                },
            )
        };
        self.passes
            .terrain
            .set_canopy_fade(&self.queue, tint.0, tint.1);
        self.passes.terrain.set_canopy_relief(&self.queue, &relief);
        let look = materials::PlantLook {
            ground: [
                params.ground_full_m.max(1.0),
                params.range_m[3],
                params.ground_per_m2,
                params.plant_slope.max(1.0e-3),
            ],
            shrub: [
                params.shrub_full_m.max(1.0),
                params.range_m[2],
                params.shrubs_per_m2,
                0.0,
            ],
            drift_seed: params.drift_seed,
            pad: [0; 3],
        };
        self.passes.terrain.set_plant_look(&self.queue, look);
    }

    /// Switches the vegetation's cull and draws (`--no-vegetation` for the A/B); on by default.
    pub fn set_vegetation_enabled(&mut self, enabled: bool) {
        self.passes.vegetation.set_enabled(enabled);
    }

    /// Vegetation pool occupancy and the instances the main view drew, read back a few frames
    /// late.
    pub fn vegetation_stats(&self) -> VegetationStats {
        self.passes.vegetation.stats()
    }

    /// Replaces the water's colours, foam and waves (D33); [`WaterLook::default`] until called.
    pub fn set_water_look(&mut self, look: &WaterLook) {
        self.passes.water.set_look(look);
    }

    /// Replaces the clear look of the lakes, which the palette entry in the level map moves
    /// ([`lake_look_depth`], D57); the sea's [`WaterLook`] terms until called.
    pub fn set_lake_look(&mut self, look: &BodyLook) {
        self.passes.water.set_lake_look(look);
    }

    /// Writes the river look palette from entry 0 (D57): a corridor vertex's palette index picks
    /// the entry ([`RiverVertex::palette`]). At most [`WATER_PALETTE_SIZE`] entries; every entry
    /// is clear water until written.
    pub fn set_water_palette(&mut self, looks: &[PaletteLook]) {
        self.passes.water.set_palette(&self.queue, looks);
    }

    /// Copies a river corridor mesh into the river pools with its placement and returns its
    /// handle; fails without side effects when a pool is full.
    pub fn upload_river_mesh(
        &mut self,
        vertices: &[RiverVertex],
        indices: &[u32],
        placement: RiverPlacement,
    ) -> Result<RiverMeshHandle, PoolError> {
        self.passes
            .river
            .upload_mesh(&self.device, &self.queue, vertices, indices, placement)
    }

    /// Replaces a river mesh's placement (offset after a rebase, visibility after culling).
    pub fn set_river_placement(&mut self, handle: RiverMeshHandle, placement: RiverPlacement) {
        self.passes.river.set_placement(handle, placement);
    }

    /// Releases a river mesh's pool ranges and placement slot. It is not drawn from the next frame on.
    pub fn free_river_mesh(&mut self, handle: RiverMeshHandle) {
        self.passes.river.free_mesh(handle);
    }

    /// Makes room for a ship's mesh with its light map (D76, D77) and returns its handle, for
    /// [`Renderer::fill_ship`] to copy it.
    pub fn begin_ship(&mut self, ship: &CheckedShip) -> ShipHandle {
        let handle = self.passes.ship.begin_upload(&self.device, ship);
        self.warn_if_over_budget("a ship upload");
        handle
    }

    /// Copies up to `most_bytes` more of the mesh that `handle` was begun with, on the calling
    /// thread. True once it is whole; a [`ShipDraw`] of it draws nothing before.
    pub fn fill_ship(&mut self, handle: ShipHandle, ship: &CheckedShip, most_bytes: usize) -> bool {
        self.passes.ship.fill(&self.queue, handle, ship, most_bytes)
    }

    /// Releases a ship's mesh; a later [`ShipDraw`] of the handle draws nothing.
    pub fn free_ship(&mut self, handle: ShipHandle) {
        self.passes.ship.free(handle);
    }

    /// The ships of the last frame: drawn, culled and their ranges.
    pub fn ship_stats(&self) -> ShipStats {
        self.passes.ship.stats()
    }

    /// River pool occupancy and the meshes drawn by the last river depth pass.
    pub fn river_stats(&self) -> RiverStats {
        self.passes.river.stats()
    }

    /// Latest culling results, read back without blocking; `None` until the first readback.
    /// Readbacks are polled at the start of [`Renderer::render`], so the values describe a frame
    /// one or two renders ago (`frames_old`).
    pub fn cull_stats(&self) -> Option<CullStats> {
        self.passes.terrain.cull_stats()
    }

    /// River coverage counts landed since the last call, oldest first, each a frame one to four
    /// renders ago (M4.8 W): the pixels on a grid of one in [`COVERAGE_STRIDE`] squared whose
    /// water is a river corridor. Not every frame is sampled; each sample carries its frame
    /// number.
    pub fn take_river_coverage(&mut self) -> Vec<RiverCoverageSample> {
        self.passes.water.coverage.take()
    }

    /// Compiles new source for one of [`SHADER_FILES`] (a file name under `assets/shaders/`). On
    /// any error every previous pipeline built from that file stays in use and the error is
    /// returned for logging (engineering rule 9).
    pub fn reload_shader(&mut self, file: &str, source: &str) -> Result<(), String> {
        self.passes.reload_shader(&self.device, file, source)
    }

    /// Copies the next presented frame, egui included, for [`Renderer::poll_capture`].
    pub fn request_capture(&mut self) -> Result<(), String> {
        self.capture.request()
    }

    /// Returns a finished capture once the GPU readback completes. Never waits.
    pub fn poll_capture(&mut self) -> Option<CapturedImage> {
        if !self.capture.is_pending() {
            return None;
        }
        // Non blocking: only advances completed submissions and fires map callbacks.
        let _ = self.device.poll(wgpu::PollType::Poll);
        self.capture.try_take(self.config.format)
    }

    /// Gives the hologram its planet (D104), in place of the one it had.
    pub fn set_hologram_map(&mut self, map: &HologramMap) {
        self.passes.hologram.set_map(&self.device, &self.queue, map);
        self.warn_if_over_budget("the hologram map upload");
    }

    /// Encodes, submits and presents one frame in the pass order of the module docs, and applies the egui
    /// texture deltas. A frame the surface cannot take is skipped.
    pub fn render(&mut self, mut frame: FrameInput) -> FrameResult {
        profiling::scope!("Renderer::render");
        // egui texture deltas arrive once; they must be applied and freed even when the surface
        // skips the frame, or later frames reference textures that were never uploaded.
        if let Some(ui) = &mut frame.egui {
            for (id, deltas) in ui.textures_delta.set.drain() {
                for delta in &deltas {
                    self.egui
                        .update_texture(&self.device, &self.queue, id, delta);
                }
            }
        }
        if let Some(ui) = &mut frame.panel {
            self.passes
                .ship
                .update_panel_textures(&self.device, &self.queue, ui);
        }
        if std::mem::take(&mut self.reconfigure) {
            self.surface.configure(&self.device, &self.config);
        }
        let acquire_start = std::time::Instant::now();
        let acquired = {
            profiling::scope!("acquire surface");
            self.surface.get_current_texture()
        };
        let acquire_ms = acquire_start.elapsed().as_secs_f64() * 1.0e3;
        let status = self.draw(&frame, acquired);
        if let Some(ui) = &mut frame.egui {
            for id in ui.textures_delta.free.drain() {
                self.egui.free_texture(&id);
            }
        }
        if let Some(ui) = &mut frame.panel {
            self.passes.ship.free_panel_textures(ui);
        }
        FrameResult { status, acquire_ms }
    }

    fn draw(&mut self, frame: &FrameInput, acquired: wgpu::CurrentSurfaceTexture) -> FrameStatus {
        let surface_texture = match acquired {
            wgpu::CurrentSurfaceTexture::Success(t) => t,
            wgpu::CurrentSurfaceTexture::Suboptimal(t) => {
                self.reconfigure = true;
                t
            }
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.surface.configure(&self.device, &self.config);
                return FrameStatus::Skipped("surface outdated");
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                return FrameStatus::Skipped("surface lost");
            }
            wgpu::CurrentSurfaceTexture::Timeout => return FrameStatus::Skipped("surface timeout"),
            wgpu::CurrentSurfaceTexture::Occluded => {
                return FrameStatus::Skipped("window occluded");
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                return FrameStatus::Skipped("surface validation error");
            }
        };
        let scene_view = surface_texture
            .texture
            .create_view(&wgpu::TextureViewDescriptor {
                format: Some(self.scene_format),
                ..Default::default()
            });
        let ui_view = surface_texture
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        self.passes.timer.begin_frame(&self.device);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame"),
            });
        let surface_size = self.surface_size();
        let scene_size = self.passes.targets.size;
        if scene_size == surface_size {
            self.passes
                .encode(&self.device, &self.queue, &mut encoder, frame, &scene_view);
        } else {
            let scaled = self
                .passes
                .upscale
                .scene_view(&self.device, scene_size)
                .clone();
            self.passes
                .encode(&self.device, &self.queue, &mut encoder, frame, &scaled);
            self.passes.upscale.encode(
                &self.queue,
                &mut encoder,
                &scene_view,
                surface_size,
                self.upscale_sharpness,
                &mut self.passes.timer,
            );
        }

        self.passes.hologram.encode(
            &self.device,
            &self.queue,
            &mut encoder,
            (&scene_view, surface_size),
            frame.hologram.as_ref(),
            &mut self.passes.timer,
        );

        let mut extra_buffers = Vec::new();
        if let Some(ui) = &frame.egui {
            profiling::scope!("egui pass");
            let screen = egui_wgpu::ScreenDescriptor {
                size_in_pixels: [self.config.width, self.config.height],
                pixels_per_point: ui.pixels_per_point,
            };
            extra_buffers = self.egui.update_buffers(
                &self.device,
                &self.queue,
                &mut encoder,
                ui.primitives,
                &screen,
            );
            let mut pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("egui"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &ui_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: self.passes.timer.render_writes("egui"),
                    occlusion_query_set: None,
                    multiview_mask: None,
                })
                .forget_lifetime();
            self.egui.render(&mut pass, ui.primitives, &screen);
        }

        self.capture
            .encode_copy(&self.device, &mut encoder, &surface_texture.texture);
        self.passes.timer.end_frame(&mut encoder);

        {
            profiling::scope!("submit and present");
            let panel_buffers = std::mem::take(&mut self.passes.panel_commands);
            self.queue.submit(
                panel_buffers
                    .into_iter()
                    .chain(extra_buffers)
                    .chain([encoder.finish()]),
            );
            self.capture.after_submit();
            self.passes.terrain.after_submit();
            self.passes.vegetation.after_submit();
            self.passes.water.coverage.after_submit();
            self.passes.timer.after_submit();
            self.queue.present(surface_texture);
        }

        FrameStatus::Presented
    }
}

/// The passes that render the scene into the swapchain's scene view, in the frame order of the
/// module documentation, with their targets and timer; egui and the capture stay with the
/// [`Renderer`]. Separate from the surface so a test can run the renderer's real frame headless.
pub(crate) struct FramePasses {
    targets: FrameTargets,
    terrain: terrain::TerrainPass,
    river: river::RiverPass,
    shadow: shadow::ShadowPass,
    ao: ao::AoPass,
    atmosphere: atmosphere::AtmospherePass,
    lighting: lighting::LightingPass,
    water: water::WaterPass,
    stars: stars::StarBuffer,
    post: post::PostPass,
    vegetation: vegetation::VegetationPass,
    ship: ship::ShipPass,
    /// Command buffers of the instruments' egui callbacks, to submit before the frame's.
    panel_commands: Vec<wgpu::CommandBuffer>,
    /// The render scale's upscale into the surface (M4.7); idle at a scale of 1.
    upscale: upscale::UpscalePass,
    /// Drawn after [`FramePasses::encode`] and the upscale, on the window (D104).
    hologram: hologram::HologramPass,
    timer: timing::GpuTimer,
    /// The local air the passes draw (D60).
    air: AirView,
    /// Frames encoded; its parity picks the exposure buffers (D41, [`post::Exposure`]), and it
    /// numbers the river coverage samples.
    frame: u64,
}

impl FramePasses {
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        (width, height): (u32, u32),
        pools: TerrainPoolConfig,
        scene_format: wgpu::TextureFormat,
    ) -> Self {
        // The atmosphere's shared group binds the post pass's exposure buffers; the lighting
        // binds the atmosphere's layouts, and the water's pattern pipeline compiles its module.
        let post = post::PostPass::new(device, scene_format);
        let mut atmosphere = atmosphere::AtmospherePass::new(device, queue);
        atmosphere.set_exposure_buffers(device, post.exposure_buffers());
        let lighting = lighting::LightingPass::new(device, queue, &atmosphere);
        let water = water::WaterPass::new(device, queue, &atmosphere, &lighting);
        let shadow = shadow::ShadowPass::new(device);
        let vegetation = vegetation::VegetationPass::new(device, shadow.unclipped());
        Self {
            targets: FrameTargets::new(device, width, height),
            terrain: terrain::TerrainPass::new(device, queue, pools),
            river: river::RiverPass::new(device, queue),
            shadow,
            ao: ao::AoPass::new(device, queue),
            atmosphere,
            lighting,
            water,
            stars: stars::StarBuffer::new(device),
            post,
            vegetation,
            ship: ship::ShipPass::new(device),
            panel_commands: Vec::new(),
            upscale: upscale::UpscalePass::new(device, scene_format),
            hologram: hologram::HologramPass::new(device, queue, scene_format),
            timer: timing::GpuTimer::new(device, queue),
            air: AirView::default(),
            frame: 0,
        }
    }

    /// Takes the local air of the next frames (D60).
    fn set_air(&mut self, air: &AirView) {
        self.air = *air;
        self.atmosphere.set_air(air);
        self.post.set_air(air);
        self.lighting.set_air(air);
    }

    /// Recreates the screen sized targets for a new surface size.
    fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        self.targets = FrameTargets::new(device, width, height);
        self.ao.resize(device, width, height);
    }

    /// See [`Renderer::gpu_memory`].
    fn gpu_memory(&self) -> GpuMemory {
        let (river_pool_bytes, river_placement_bytes) = self.river.memory_bytes();
        GpuMemory {
            terrain_bytes: self.terrain.pool_stats().gpu_bytes(),
            water: WaterMemory {
                river_pool_bytes,
                river_placement_bytes,
                river_depth_bytes: self.targets.river_depth_bytes(),
                river_attribute_bytes: self.targets.river_attribute_bytes(),
                palette_bytes: water::PALETTE_BYTES,
                level_map_bytes: self.water.level_map_bytes(),
                wave_pattern_bytes: water::wave_pattern_bytes(),
            },
            frame_target_bytes: self.targets.bytes(),
            post_bytes: post::post_bytes(self.targets.size),
            upscale_bytes: self.upscale.bytes(),
            ao_bytes: ao::ao_bytes(self.targets.size),
            ambient_bytes: self.lighting.ambient_bytes(),
            shadow_bytes: self.shadow.bytes(),
            star_bytes: self.stars.bytes(),
            lut_bytes: atmosphere::lut_bytes(),
            cull_bytes: self.terrain.cull_bytes(),
            vegetation_bytes: self.vegetation.bytes(),
            surface_map_bytes: self.terrain.surface_map_bytes(),
            ship_bytes: self.ship.bytes(),
            hologram_bytes: self.hologram.bytes(),
        }
    }

    /// See [`Renderer::reload_shader`]. A file of the lighting module rebuilds the lighting and
    /// the water's wave pattern pipelines (and for `atmosphere.wgsl` the LUT pipelines) all or
    /// nothing: each is built before any is replaced.
    fn reload_shader(
        &mut self,
        device: &wgpu::Device,
        file: &str,
        source: &str,
    ) -> Result<(), String> {
        match file {
            "terrain.wgsl" => {
                // The cascade depth pass copies the terrain's vertex section, so it follows the
                // edit; both build before either is replaced (rule 9, D22).
                let shadow = self.shadow.prepare_terrain_reload(device, source)?;
                self.terrain.reload(device, source)?;
                self.shadow.commit_terrain_reload(shadow);
                Ok(())
            }
            "terrain_cull.wgsl" => self.terrain.reload_cull(device, source),
            "vegetation.wgsl" => self
                .vegetation
                .reload(device, source, self.shadow.pass_layout()),
            "vegetation_cull.wgsl" => self.vegetation.reload_cull(device, source),
            "impostor.wgsl" => {
                self.vegetation
                    .reload_impostor(device, source, self.shadow.pass_layout())
            }
            "ship.wgsl" => self.ship.reload(device, source),
            "river.wgsl" => self.river.reload(device, source),
            "tonemap.wgsl" => self.post.reload(device, source),
            "upscale.wgsl" => self.upscale.reload(device, source),
            "hologram.wgsl" => self.hologram.reload(device, source),
            "bloom.wgsl" => self.post.reload_bloom(device, source),
            "exposure.wgsl" => self.post.reload_exposure(device, source),
            "shadow.wgsl" => self.shadow.reload(device, source),
            "ao.wgsl" => self.ao.reload(device, source),
            other => {
                let Some(sources) = self.lighting.sources().with(other, source) else {
                    return Err(format!("{other} is not a renderer shader"));
                };
                let lighting = self
                    .lighting
                    .build(device, &sources)
                    .map_err(|e| format!("the lighting pass kept its pipeline: {e}"))?;
                let water = self
                    .water
                    .build(device, &sources)
                    .map_err(|e| format!("the water kept its pattern pipeline: {e}"))?;
                if other == "atmosphere.wgsl" {
                    self.atmosphere.reload_luts(device, source)?;
                }
                self.lighting.commit(sources, lighting);
                self.water.commit(water);
                Ok(())
            }
        }
    }

    /// Writes the frame's uniforms and encodes every scene pass in the order of the module
    /// documentation, ending in the tonemap into `scene_view`. The timer's frame is begun by the
    /// caller and ended after any later pass.
    fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame: &FrameInput,
        scene_view: &wgpu::TextureView,
    ) {
        let (width, height) = self.targets.size;
        // The exposure pass writes buffer `parity`; the lighting reads the other (D41).
        let parity = (self.frame % 2) as usize;
        self.frame += 1;
        // River corridors matter only to the water; without it the river pass does not run.
        let rivers = frame.water.enabled && self.river.has_visible();
        self.terrain.prepare_frame(device, queue, frame);
        self.river.prepare_frame(device, queue, frame);
        self.atmosphere.prepare_frame(queue, frame, width, height);
        self.water
            .prepare_frame(queue, frame, height, rivers, &self.atmosphere);
        self.shadow
            .prepare_frame(device, queue, frame, &self.terrain);
        let shadow_draws = self
            .shadow
            .vegetation_draws(self.vegetation.shadow_cascades());
        self.vegetation.prepare_frame(
            device,
            queue,
            frame,
            self.terrain.frame_uniform(),
            self.shadow.pass_layout(),
            &shadow_draws,
        );
        self.ship.prepare_frame(
            device,
            queue,
            frame,
            &self.air,
            self.terrain.frame_uniform(),
            |p| self.water.water_over(frame, p),
        );
        self.ao.prepare_frame(queue, frame, (width, height));
        self.post.prepare_frame(queue, frame);

        // The vegetation's lists feed the cascades' and the G-buffer's draws (D59).
        self.vegetation.encode_cull(encoder, &mut self.timer);
        // The cascades cull into the same compacted buffer as the main view, so they render
        // serially before it (D37).
        self.shadow.encode_cascades(
            device,
            encoder,
            &self.terrain,
            &self.vegetation,
            &mut self.timer,
        );

        self.ship.encode_shadows(encoder, &mut self.timer);

        // The cull pass opens its own untimed compute passes; it is timed from a marker pass to
        // the start of the terrain pass, which depends on its indirect arguments.
        let cull_start = self.timer.marker(encoder);
        self.terrain.encode_cull(encoder);
        self.timer.span_to_next("cull", cull_start);

        {
            profiling::scope!("terrain pass");
            let clear = wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("terrain"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.albedo,
                        depth_slice: None,
                        resolve_target: None,
                        ops: clear,
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.normal,
                        depth_slice: None,
                        resolve_target: None,
                        ops: clear,
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(DEPTH_CLEAR),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: self.timer.render_writes("terrain"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.vegetation.draw_main(&mut pass);
            self.ship.draw_gbuffer(&mut pass);
            self.terrain.draw(&mut pass);
        }
        self.terrain.encode_readback(encoder);
        self.vegetation.encode_readback(encoder);
        // The water reads the river targets only on frames this pass wrote them (a flag in its
        // uniform), so nothing stale shows on frames without corridors.
        self.river
            .encode_depth(device, encoder, &self.targets, &mut self.timer, rivers);
        self.ao
            .encode(device, encoder, &self.targets, &mut self.timer);
        self.shadow.encode_far(device, encoder, &mut self.timer);
        self.atmosphere.encode_luts(encoder, &mut self.timer);
        self.atmosphere.encode_sky_sh(encoder, &mut self.timer);
        self.water.encode_pattern(encoder);
        self.water.coverage.poll(device);
        self.water.coverage.encode_clear(encoder, self.frame);
        self.lighting.encode(
            device,
            encoder,
            &self.targets,
            &self.atmosphere,
            &lighting::LightResources {
                shadow: &self.shadow,
                ao: &self.ao,
                water: &self.water,
                stars: &self.stars,
                ship: &self.ship,
            },
            parity,
            &mut self.timer,
        );
        self.water.coverage.encode_readback(encoder, width, height);
        if let Some(ui) = &frame.panel {
            self.panel_commands =
                self.ship
                    .encode_panel(device, queue, encoder, ui, &mut self.timer);
        }
        self.ship.encode_light(
            device,
            encoder,
            &self.targets,
            self.post.exposure_buffers(),
            self.atmosphere.sky_sh_buffer(),
            parity,
            &mut self.timer,
        );
        self.post.encode_bloom(
            device,
            encoder,
            &self.targets,
            post::HdrSource::Lit,
            parity,
            &mut self.timer,
        );
        self.post
            .encode_exposure(device, encoder, &self.targets, parity, &mut self.timer);
        self.post.encode_tonemap_from(
            device,
            encoder,
            &self.targets,
            post::HdrSource::Lit,
            scene_view,
            parity,
            &mut self.timer,
        );
    }
}

/// The screen sized textures every frame renders through: the G-buffer, depth, the river depth
/// and attribute targets and the HDR target. Recreated on resize.
pub(crate) struct FrameTargets {
    pub(crate) albedo: wgpu::TextureView,
    pub(crate) normal: wgpu::TextureView,
    pub(crate) depth: wgpu::TextureView,
    /// Depth of the river corridors (reverse-Z), read by the water in the lighting pass (D33).
    pub(crate) river_depth: wgpu::TextureView,
    /// What the river pass knows per pixel of a corridor ([`RIVER_ATTRIBUTE_FORMAT`], D52, D57).
    pub(crate) river_attributes: wgpu::TextureView,
    pub(crate) hdr: wgpu::TextureView,
    /// Unique per instance, so passes caching bind groups of these views rebuild them on resize.
    pub(crate) generation: u64,
    pub(crate) size: (u32, u32),
}

/// Compiles `source` into a shader module inside a validation error scope and drops it: the
/// check a hot reload runs before reporting success when the pass has no pipeline to rebuild
/// (the shadow pass before the engine sizes its array).
pub(crate) fn check_shader(device: &wgpu::Device, label: &str, source: &str) -> Result<(), String> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let _module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
    });
    // wgpu-core resolves error scopes synchronously on native, so this returns immediately.
    match pollster::block_on(scope.pop()) {
        None => Ok(()),
        Some(error) => Err(error.to_string()),
    }
}

/// Bytes of one texel of a format with a fixed texel size, as the budgets count textures.
pub(crate) fn texel_bytes(format: wgpu::TextureFormat) -> usize {
    format
        .block_copy_size(None)
        .expect("budgeted texture formats have a fixed texel size") as usize
}

/// Nominal bytes of a `width` by `height` target of `format` (one mip, one sample).
pub(crate) fn target_bytes((width, height): (u32, u32), format: wgpu::TextureFormat) -> usize {
    width as usize * height as usize * texel_bytes(format)
}

/// Nominal bytes of the G-buffer, depth and the HDR target at `size` (24 bytes per pixel), the
/// group of
/// [`Budgets::GPU_FRAME_TARGET_BYTES`]. The river targets are counted with the water.
fn frame_target_bytes(size: (u32, u32)) -> usize {
    [
        GBUFFER_ALBEDO_FORMAT,
        GBUFFER_NORMAL_FORMAT,
        DEPTH_FORMAT,
        HDR_FORMAT,
    ]
    .into_iter()
    .map(|format| target_bytes(size, format))
    .sum()
}

impl FrameTargets {
    /// See [`frame_target_bytes`].
    fn bytes(&self) -> usize {
        frame_target_bytes(self.size)
    }

    /// Nominal bytes of the river depth target, counted in [`Budgets::GPU_WATER_BYTES`].
    fn river_depth_bytes(&self) -> usize {
        target_bytes(self.size, DEPTH_FORMAT)
    }

    /// Nominal bytes of the river attribute target, counted in [`Budgets::GPU_WATER_BYTES`].
    fn river_attribute_bytes(&self) -> usize {
        target_bytes(self.size, RIVER_ATTRIBUTE_FORMAT)
    }

    fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let view = |label, format, extra: wgpu::TextureUsages| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: usage | extra,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        };
        let none = wgpu::TextureUsages::empty();
        Self {
            // Copyable for readbacks of the G-buffer in tests.
            albedo: view(
                "gbuffer albedo",
                GBUFFER_ALBEDO_FORMAT,
                wgpu::TextureUsages::COPY_SRC,
            ),
            normal: view("gbuffer normal", GBUFFER_NORMAL_FORMAT, none),
            depth: view("depth", DEPTH_FORMAT, none),
            river_depth: view("river depth", DEPTH_FORMAT, wgpu::TextureUsages::COPY_SRC),
            river_attributes: view(
                "river attributes",
                RIVER_ATTRIBUTE_FORMAT,
                wgpu::TextureUsages::COPY_SRC,
            ),
            // Copyable for readbacks of the lit frame in tests and debugging.
            hdr: view("hdr", HDR_FORMAT, wgpu::TextureUsages::COPY_SRC),
            generation: atmosphere::next_targets_generation(),
            size: (width, height),
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_variation_phase_packs_into_three_21_bit_fractions() {
        let unit = VARIATION_PERIOD_M / f64::from(1u32 << 21);
        for phase in [
            Vec3::ZERO,
            Vec3::new(1.0, 2.0, 3.0),
            Vec3::new(29_999.9, 15_000.0, 7_654.3),
            Vec3::new(123.0, 29_999.99, 20_000.0),
        ] {
            let [a, b] = pack_variation_phase(phase);
            let x = f64::from(a & 0x1f_ffff) * unit;
            let y = f64::from(b & 0x1f_ffff) * unit;
            let z = f64::from((a >> 21) | (b >> 21) << 11) * unit;
            for (got, want) in [(x, phase.x), (y, phase.y), (z, phase.z)] {
                assert!((got - f64::from(want)).abs() <= unit, "{got} {want}");
            }
        }
    }

    use super::*;
    use crate::atmosphere::tests::{frame_input, headless_device};
    use vx_core::VertexAttributes;

    fn read_rgba8(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture) -> Vec<u8> {
        let (w, h) = (texture.width(), texture.height());
        let bytes_per_row = (w * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame readback"),
            size: u64::from(bytes_per_row * h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(h),
                },
            },
            texture.size(),
        );
        queue.submit([encoder.finish()]);
        buffer.map_async(wgpu::MapMode::Read, .., |r| r.expect("map"));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let data = buffer.get_mapped_range(..).expect("mapped");
        data.chunks_exact(bytes_per_row as usize)
            .flat_map(|row| row[..(w * 4) as usize].to_vec())
            .collect()
    }

    /// The renderer's own frame (the passes of `Renderer::draw` without the surface and egui):
    /// a terrain quad through cull and the G-buffer, the atmosphere and the tonemap, with every
    /// pass timed when the adapter has timestamps.
    #[test]
    fn the_renderer_frame_runs_every_pass_headless() {
        let Some((device, queue)) = headless_device(wgpu::Features::TIMESTAMP_QUERY) else {
            eprintln!(
                "no GPU adapter available, skipping the_renderer_frame_runs_every_pass_headless"
            );
            return;
        };
        let (width, height) = (320, 180);
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let pools = TerrainPoolConfig {
            vertex_bytes: 1 << 16,
            index_bytes: 1 << 16,
        };
        let mut passes = FramePasses::new(&device, &queue, (width, height), pools, format);
        let vertex = |x: f32, y: f32| {
            PackedVertex::pack(&VertexAttributes {
                position_voxels: Vec3::new(x, y, 16.0),
                normal: Vec3::Z,
                materials: [(3, 15), (0, 0), (0, 0), (0, 0)],
            })
        };
        let vertices = [
            vertex(0.0, 0.0),
            vertex(32.0, 0.0),
            vertex(32.0, 32.0),
            vertex(0.0, 32.0),
        ];
        let indices = [0, 1, 2, 0, 2, 3];
        passes
            .terrain
            .upload_mesh(
                &queue,
                &MeshUpload {
                    vertices: &vertices,
                    indices: &indices,
                    regular_index_count: 6,
                    transition_index_counts: [0; 6],
                },
                ChunkPlacement {
                    offset_m: Vec3::new(-16.0, -16.0, -60.0),
                    texture_phase_m: Vec3::ZERO,
                    variation_phase_m: Vec3::ZERO,
                    voxel_size_m: 1.0,
                    transition_mask: 0,
                    visible: true,
                },
            )
            .expect("upload");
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
        let frame = frame_input(
            10_000.0,
            30.0,
            Vec3::new(0.3, 0.8, 0.5),
            Vec3::new(0.0, 0.0, -1.0),
            width,
            height,
        );
        let mut timed: Vec<&'static str> = Vec::new();
        for _ in 0..4 {
            passes.timer.begin_frame(&device);
            let mut encoder = device.create_command_encoder(&Default::default());
            passes.encode(&device, &queue, &mut encoder, &frame, &view);
            passes.timer.end_frame(&mut encoder);
            queue.submit([encoder.finish()]);
            passes.terrain.after_submit();
            passes.water.coverage.after_submit();
            passes.timer.after_submit();
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");
            passes.timer.poll(&device);
            if let Some(timings) = passes.timer.timings() {
                for (name, ms) in timings.passes {
                    assert!(ms.is_finite() && ms >= 0.0, "{name} {ms}");
                    if !timed.contains(&name) {
                        timed.push(name);
                    }
                }
            }
        }
        if passes.timer.supported() {
            for name in [
                "cull",
                "terrain",
                "transmittance lut",
                "multiple scattering lut",
                "sky view lut",
                "aerial perspective lut",
                "lighting",
                "tonemap",
            ] {
                assert!(timed.contains(&name), "{name} timed: {timed:?}");
            }
        }
        let rgba = read_rgba8(&device, &queue, &display);
        let px = |x: u32, y: u32| {
            let i = ((y * width + x) * 4) as usize;
            [rgba[i], rgba[i + 1], rgba[i + 2]]
        };
        let sky = px(4, 4);
        let quad = px(width / 2, height / 2);
        assert!(sky[2] > sky[0], "sky is blue: {sky:?}");
        assert_ne!(quad, sky, "the terrain quad is drawn and lit");
        assert!(quad.iter().any(|&c| c > 20), "the quad is lit: {quad:?}");
    }

    fn shader_path(file: &str) -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../assets/shaders")
            .join(file)
    }

    /// The shaders of the M4 passes outside the lighting module are valid WGSL modules on their
    /// own.
    #[test]
    fn the_standalone_stub_shaders_validate_under_naga() {
        for (file, source) in [
            ("shadow.wgsl", shadow::SHADOW_WGSL),
            ("ao.wgsl", ao::AO_WGSL),
            ("bloom.wgsl", post::BLOOM_WGSL),
            ("exposure.wgsl", post::EXPOSURE_WGSL),
            ("ship.wgsl", ship::SHIP_WGSL),
            ("hologram.wgsl", hologram::HOLOGRAM_WGSL),
        ] {
            let module = wgpu::naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|e| panic!("{file} parses: {e}"));
            wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{file} validates: {e:?}"));
        }
    }

    /// Every file the engine watches exists, reloads from its own source and refuses a broken one
    /// while the frame keeps rendering.
    #[test]
    fn every_shader_file_reloads_and_survives_a_broken_source() {
        let Some((device, queue)) = headless_device(wgpu::Features::empty()) else {
            eprintln!(
                "no GPU adapter available, skipping every_shader_file_reloads_and_survives_a_broken_source"
            );
            return;
        };
        let (width, height) = (64, 48);
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let pools = TerrainPoolConfig {
            vertex_bytes: 1 << 16,
            index_bytes: 1 << 16,
        };
        let mut passes = FramePasses::new(&device, &queue, (width, height), pools, format);
        for file in SHADER_FILES {
            let source = std::fs::read_to_string(shader_path(file))
                .unwrap_or_else(|e| panic!("{file} exists: {e}"));
            assert!(
                passes.reload_shader(&device, file, "fn broken(").is_err(),
                "{file} refuses a broken source"
            );
            passes
                .reload_shader(&device, file, &source)
                .unwrap_or_else(|e| panic!("{file} reloads: {e}"));
        }
        assert!(passes.reload_shader(&device, "unknown.wgsl", "").is_err());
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
        let frame = frame_input(
            10_000.0,
            30.0,
            Vec3::new(0.3, 0.8, 0.5),
            Vec3::new(1.0, 0.2, 0.0),
            width,
            height,
        );
        for _ in 0..2 {
            passes.timer.begin_frame(&device);
            let mut encoder = device.create_command_encoder(&Default::default());
            passes.encode(&device, &queue, &mut encoder, &frame, &view);
            passes.timer.end_frame(&mut encoder);
            queue.submit([encoder.finish()]);
            passes.terrain.after_submit();
            passes.water.coverage.after_submit();
            passes.timer.after_submit();
        }
        let rgba = read_rgba8(&device, &queue, &display);
        assert!(rgba[2] > rgba[0], "the sky still renders: {:?}", &rgba[..3]);
    }

    #[test]
    fn pass_groups_sum_into_their_budgets() {
        let t = GpuTimings {
            passes: vec![
                ("shadow 0", 0.4),
                ("shadow 2", 0.6),
                ("cull", 1.1),
                ("terrain", 5.0),
                ("river depth", 0.05),
                ("ao depth", 0.1),
                ("ao", 0.5),
                ("sky view lut", 0.2),
                ("sky sh", 0.05),
                ("lighting", 1.0),
                ("bloom", 0.4),
                ("exposure", 0.05),
                ("tonemap", 0.25),
                ("upscale", 0.1),
                ("hologram", 0.1),
                ("egui", 0.1),
            ],
            frames_old: 0,
        };
        let close = |a: f64, b: f64| (a - b).abs() < 1.0e-12;
        assert!(close(t.cull_ms(), 1.1));
        assert!(close(t.shadow_ms(), 1.0));
        assert!(close(t.river_depth_ms(), 0.05));
        assert!(close(t.ao_ms(), 0.6));
        assert!(close(t.sky_and_lighting_ms(), 1.25));
        assert!(close(t.post_ms(), 0.8));
        assert!(close(t.sky_and_post_ms(), 2.05));
        assert!((t.total_ms() - 10.0).abs() < 1.0e-9);
        // Shadows, cull, sky view LUT, sky SH, exposure, upscale, hologram and egui do not scale
        // with the scene's pixels; the terrain, river depth, AO, lighting, bloom and tonemap do.
        assert!(close(t.fixed_ms(), 2.7));
        assert!(close(t.scene_scaled_ms(), 7.3));
        assert!((t.fixed_ms() + t.scene_scaled_ms() - t.total_ms()).abs() < 1.0e-9);
        // Every pass the renderer times belongs to at most one budget group.
        let groups = [
            &GpuTimings::CULL_PASSES[..],
            &GpuTimings::SHADOW_PASSES[..],
            &GpuTimings::RIVER_DEPTH_PASSES[..],
            &GpuTimings::AO_PASSES[..],
            &GpuTimings::SKY_AND_LIGHTING_PASSES[..],
            &GpuTimings::POST_PASSES[..],
            &GpuTimings::UPSCALE_PASSES[..],
            &GpuTimings::SHIP_SHADOW_PASSES[..],
            &GpuTimings::SHIP_LIGHT_PASSES[..],
        ];
        for (name, _) in &t.passes {
            let n = groups.iter().filter(|g| g.contains(name)).count();
            assert!(n <= 1, "{name} is in {n} groups");
        }
    }

    /// The nominal sizes the budgets were chosen from: 1920x1080, 512 cells per face, about
    /// 9,600 river tiles in 16,384 placement slots, the default shadow array (2048 texels, three
    /// cascades, four layers), 6,000 stars and a full chunk table.
    fn nominal_gpu_memory(size: (u32, u32)) -> GpuMemory {
        let stars = PreparedStarCatalogue::new(&stars::tests::test_catalogue(6000, 1));
        let shadows = ShadowMaps {
            size: 2048,
            cascades: 3,
            caster_reach_m: 4000.0,
        };
        GpuMemory {
            terrain_bytes: TerrainPoolConfig::default().gpu_bytes(),
            water: WaterMemory {
                river_pool_bytes: river::RIVER_VERTEX_POOL_BYTES + river::RIVER_INDEX_POOL_BYTES,
                river_placement_bytes: 16_384 * 48,
                river_depth_bytes: target_bytes(size, DEPTH_FORMAT),
                river_attribute_bytes: target_bytes(size, RIVER_ATTRIBUTE_FORMAT),
                palette_bytes: water::PALETTE_BYTES,
                level_map_bytes: water::level_map_bytes(512),
                wave_pattern_bytes: water::wave_pattern_bytes(),
            },
            frame_target_bytes: frame_target_bytes(size),
            post_bytes: post::post_bytes(size),
            upscale_bytes: 0,
            ao_bytes: ao::ao_bytes(size),
            ambient_bytes: lighting::ambient_bytes(size),
            shadow_bytes: shadows.bytes(),
            star_bytes: stars.bytes(),
            lut_bytes: atmosphere::lut_bytes(),
            cull_bytes: cull::CullPass::bytes() + terrain::table_bytes(cull::MAX_SLOTS),
            vegetation_bytes: 0,
            surface_map_bytes: 0,
            ship_bytes: 0,
            hologram_bytes: 6 * 4 * 256 * 256,
        }
    }

    #[test]
    fn nominal_gpu_bytes_at_the_design_defaults_fit_their_budgets() {
        let size = (1920, 1080);
        let memory = nominal_gpu_memory(size);
        assert_eq!(memory.frame_target_bytes, 24 * 1920 * 1080);
        assert_eq!(memory.frame_target_bytes, 49_766_400);
        assert!(memory.frame_target_bytes <= Budgets::GPU_FRAME_TARGET_BYTES);

        let water = memory.water;
        assert_eq!(water.river_pool_bytes, 33_554_432);
        assert_eq!(water.river_depth_bytes, 8_294_400);
        assert_eq!(water.river_attribute_bytes, 8_294_400);
        assert_eq!(water.palette_bytes, 12_288);
        assert_eq!(water.level_map_bytes, 12_632_112);
        assert_eq!(water.wave_pattern_bytes, 1_048_576);
        assert_eq!(water.total(), 64_622_640);
        assert!(water.total() <= Budgets::GPU_WATER_BYTES);
        assert_eq!(water::level_map_bytes(0), 6 * 8, "the placeholder map");

        assert_eq!(memory.shadow_bytes, 33_554_432);
        let mb = |b: usize| b as f64 / 1.0e6;
        eprintln!(
            "frame resources at 1080p: {:.1} MB (targets {:.1}, water {:.1}, shadows {:.1}, AO \
             {:.1}, post {:.1}, stars {:.2}, LUTs {:.2}, cull {:.2}); terrain {:.1} MB",
            mb(memory.frame_resources_bytes()),
            mb(memory.frame_target_bytes),
            mb(water.total()),
            mb(memory.shadow_bytes),
            mb(memory.ao_bytes),
            mb(memory.post_bytes),
            mb(memory.star_bytes),
            mb(memory.lut_bytes),
            mb(memory.cull_bytes),
            mb(memory.terrain_bytes),
        );
        assert!(memory.frame_resources_bytes() <= Budgets::GPU_FRAME_RESOURCES_BYTES);
        assert!(memory.terrain_bytes <= Budgets::GPU_TERRAIN_BYTES);
        // D46 keeps room for a 2560x1440 drawable, whose frame targets alone exceed their own
        // budget by design.
        let qhd = nominal_gpu_memory((2560, 1440));
        eprintln!(
            "frame resources at 1440p: {:.1} MB",
            mb(qhd.frame_resources_bytes())
        );
        assert!(qhd.frame_resources_bytes() <= Budgets::GPU_FRAME_RESOURCES_BYTES);
        assert!(qhd.frame_target_bytes > Budgets::GPU_FRAME_TARGET_BYTES);
    }

    /// The ends of `shadow_map_size` in the accounting (rule 11, D46): four layers (three
    /// cascades and the far one's back) of two bytes a texel, 2 MiB at 512 and 128 MiB at 4096.
    /// The top of the range takes the frame resources at 1080p past
    /// `Budgets::GPU_FRAME_RESOURCES_BYTES`, which the renderer logs; printed, not held.
    #[test]
    fn shadow_bytes_at_both_ends_of_the_map_size_range() {
        let mb = |b: usize| b as f64 / 1.0e6;
        for (size, bytes) in [(512, 2_097_152), (4096, 134_217_728)] {
            let maps = ShadowMaps {
                size,
                cascades: 3,
                caster_reach_m: 4000.0,
            };
            assert_eq!(maps.layers(), 4);
            assert_eq!(maps.bytes(), bytes, "{size}");
            let mut memory = nominal_gpu_memory((1920, 1080));
            memory.shadow_bytes = maps.bytes();
            eprintln!(
                "shadow maps of {size}: {:.1} MB, frame resources at 1080p {:.1} MB of {:.1}",
                mb(maps.bytes()),
                mb(memory.frame_resources_bytes()),
                mb(Budgets::GPU_FRAME_RESOURCES_BYTES)
            );
            if size == 512 {
                assert!(memory.frame_resources_bytes() <= Budgets::GPU_FRAME_RESOURCES_BYTES);
            }
        }
    }

    /// The renderer's own accounting on a device: the groups at 1080p, the lazily created river
    /// pools and the level map upload.
    #[test]
    fn gpu_memory_reports_every_group_headless() {
        let Some((device, queue)) = headless_device(wgpu::Features::empty()) else {
            eprintln!("no GPU adapter available, skipping gpu_memory_reports_every_group_headless");
            return;
        };
        let pools = TerrainPoolConfig {
            vertex_bytes: 1 << 16,
            index_bytes: 1 << 16,
        };
        let mut passes = FramePasses::new(
            &device,
            &queue,
            (1920, 1080),
            pools,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );
        let before = passes.gpu_memory();
        assert_eq!(before.frame_target_bytes, 49_766_400);
        assert_eq!(
            before.shadow_bytes, 0,
            "no shadow array before the game sizes it"
        );
        assert_eq!(before.star_bytes, 16, "the stub star buffer");
        assert_eq!(before.lut_bytes, atmosphere::lut_bytes());
        assert!(
            before.cull_bytes > 5 * cull::MAX_SLOTS * 8,
            "the visible lists"
        );
        assert_eq!(
            before.terrain_bytes,
            passes.terrain.pool_stats().gpu_bytes()
        );
        assert_eq!(
            before.water.river_pool_bytes, 0,
            "no pools before an upload"
        );
        assert_eq!(before.water.river_placement_bytes, 256 * 48);
        assert_eq!(before.water.river_depth_bytes, 8_294_400);
        assert_eq!(before.water.river_attribute_bytes, 1920 * 1080 * 4);
        assert_eq!(before.water.palette_bytes, 256 * 48);
        assert_eq!(before.water.level_map_bytes, 48);
        assert_eq!(before.water.wave_pattern_bytes, 1_048_576);

        let vertex = RiverVertex::new([0.0; 3], [1.0, 0.0], 2, 0, false, 0);
        passes
            .river
            .upload_mesh(
                &device,
                &queue,
                &[vertex; 3],
                &[0, 1, 2],
                RiverPlacement {
                    offset_m: Vec3::ZERO,
                    radius_m: 1.0,
                    visible: false,
                    east: Vec3::X,
                    north: Vec3::NEG_Z,
                },
            )
            .expect("river upload");
        let cells = 512;
        let nodes = 6 * (cells as usize + 1).pow(2);
        passes.water.set_level_map(
            &device,
            &queue,
            &WaterLevelMap::new(cells, &vec![0.0; nodes], &vec![1.0; nodes]),
        );
        let after = passes.gpu_memory();
        assert_eq!(
            after.water.river_pool_bytes,
            river::RIVER_VERTEX_POOL_BYTES + river::RIVER_INDEX_POOL_BYTES
        );
        assert_eq!(after.water.level_map_bytes, 12_632_112);
        assert_eq!(
            after.water.total(),
            (32 << 20) + 256 * 48 + 8_294_400 + 8_294_400 + 256 * 48 + 12_632_112 + 1_048_576
        );
        assert!(after.water.total() <= Budgets::GPU_WATER_BYTES);

        passes.shadow.configure(
            &device,
            ShadowMaps {
                size: 2048,
                cascades: 3,
                caster_reach_m: 4000.0,
            },
        );
        let catalogue = PreparedStarCatalogue::new(&stars::tests::test_catalogue(6000, 1));
        passes.stars.set_prepared(&device, &catalogue);
        let full = passes.gpu_memory();
        assert_eq!(full.shadow_bytes, 33_554_432);
        assert_eq!(full.star_bytes, catalogue.bytes());
        assert_eq!(
            full.frame_resources_bytes(),
            full.water.total()
                + full.frame_target_bytes
                + full.post_bytes
                + full.ao_bytes
                + full.ambient_bytes
                + full.shadow_bytes
                + full.star_bytes
                + full.lut_bytes
                + full.cull_bytes
                + full.hologram_bytes
        );
        assert!(full.frame_resources_bytes() <= Budgets::GPU_FRAME_RESOURCES_BYTES);
    }
}
