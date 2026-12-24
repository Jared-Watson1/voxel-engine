//! The planet atlas (D5, D31): the once per planet pipeline on the cube sphere grid of D21 that
//! shapes continents, mountain belts, rivers, lakes and climate, cached on disk and sampled at
//! runtime by the planet sampler (D32).
//!
//! Grid: `cells` cells per face edge, `cells + 1` nodes per edge at grid coordinate
//! `a = (2 i - cells) / cells`, the nodes on an edge shared between faces (the same direction),
//! plus one ghost ring per face (indices -1 and `cells + 1`) holding the neighbouring face's
//! interpolant at the ghost direction, so a runtime stencil never crosses a face. Channels are
//! face major, row major (`j` rows of `i`), `(cells + 3)^2` values per face.
//!
//! Every value is a pure function of (seed, planet parameters, `ATLAS_VERSION`) and bit identical
//! across machines and thread counts (rule 2): loops run in vertex index order, parallel stages
//! partition fixed index ranges and reduce in index order, and nothing uses a hash map, a float
//! atomic or a transcendental function (D13). Elevations are metres relative to the sea level at
//! the mean radius.

mod biomes;
mod climate;
pub(crate) mod drainage;
pub(crate) mod erosion;
mod file;
pub(crate) mod graph;
pub(crate) mod hydrology;
pub(crate) mod lakes;
mod pipeline;
#[cfg(test)]
pub(crate) use pipeline::effective_params;
pub(crate) mod placeholder;
pub(crate) mod plates;
pub(crate) mod pyramid;
mod rivers;

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};

use glam::DVec3;
use vx_core::PlanetParams;

use crate::cubemap::{
    CubeFace, face_of, gnomonic_from_grid, gnomonic_on, grid_from_gnomonic, map_inv_denominator,
    node_direction_from, node_grid_coordinate,
};
use crate::hydro::{LakeRecord, LakeType, WaterMix, WaterOptics};

pub(crate) use graph::{SphereGraph, par_chunks};
pub(crate) use pyramid::{FaceGrids, RiverCells, river_cells};

/// Bumped whenever the pipeline changes what it writes, so cached files of an older pipeline are
/// rebuilt (D31). The test `the_version_is_pinned_to_the_output` fails on any change of the output
/// until the version and its fingerprints move together. Version 3: the elevation mips agree on
/// the shared cube edge nodes. Version 4: river widths are capped at `river_width_cap_m` and the
/// depth stops growing with them. Version 5: the hydrology is kept (D51): precipitation, discharge,
/// flow direction, slope, HAND, Strahler order, lake table, water mix; river width and depth follow
/// the discharge (D53); the erodibility follows the precipitation. Version 6: the geology layer
/// (D67): the tectonic fields kept, provinces with rock columns, volcano, crater and ice lists,
/// and the landmarks (D68) written into the elevation before the drainage (pre hydrology) or
/// after the hydrology. Version 7: the phase 2 recipes (D68), each with its own landmarks and
/// elevation writes.
/// Version 7 also holds volcanoes and craters (R2): the crater list follows the impact
/// flux and erosion, pits filled inside landmarks join the landmark channel, and crater and caldera
/// lakes stand at their water balance.
/// Version 7 also holds the glacial and karst recipes, their tarns, cenotes and fjords in the
/// water level channel, and river levels following lowered floors.
/// Version 7 also gives the post hydrology recipes the final river widths, for the falls and
/// sea cliff landmarks.
/// Version 8: the phase 2 recipes together. Version 9: moisture carried by winds with a
/// meridional part, a slow turning and mixing across them (D61's banding); shields with lava relief,
/// cinder cones and ice carving; no craters whose rims stay under the sea. Version 10: the water
/// balance of every lake, lake types, salt flats and frozen lakes, rivers that end at the level of
/// their lake (D56, D62).
pub const ATLAS_VERSION: u32 = 10;

/// A hash of the seed, [`ATLAS_VERSION`] and every planet parameter the atlas reads; the name of
/// the cache file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AtlasKey(pub u64);

/// The stages of a build, in order, for progress reporting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum AtlasStage {
    /// Plate assignment on the sphere graph.
    Plates = 0,
    /// Crust, hardness and the uplift rate at plate boundaries and hotspots.
    Uplift,
    /// Implicit stream power erosion of the uplifted crust.
    Erosion,
    /// Priority flood lakes, drainage, traced rivers and the roughness channel.
    Drainage,
    /// Temperature, moisture and the distance to the coast.
    Climate,
    /// Biome classification from elevation, temperature and moisture.
    Biomes,
    /// Discharge, hydraulic geometry, HAND, Strahler order, the lake table and the water mixes.
    Hydrology,
    /// Mips, bounds, river cell lists and the GPU water levels.
    Finishing,
    /// The atlas is complete.
    Done,
}

impl AtlasStage {
    /// Every stage in build order.
    pub const ALL: [Self; 9] = [
        Self::Plates,
        Self::Uplift,
        Self::Erosion,
        Self::Drainage,
        Self::Climate,
        Self::Biomes,
        Self::Hydrology,
        Self::Finishing,
        Self::Done,
    ];

    /// Lower case stage name for the HUD and logs.
    pub fn name(self) -> &'static str {
        match self {
            Self::Plates => "plates",
            Self::Uplift => "uplift",
            Self::Erosion => "erosion",
            Self::Drainage => "drainage",
            Self::Climate => "climate",
            Self::Biomes => "biomes",
            Self::Hydrology => "hydrology",
            Self::Finishing => "finishing",
            Self::Done => "done",
        }
    }

    fn from_u8(v: u8) -> Self {
        Self::ALL.get(usize::from(v)).copied().unwrap_or(Self::Done)
    }
}

/// Progress of a build in flight, written by the build thread and read by the HUD.
#[derive(Debug, Default)]
pub struct AtlasProgress {
    stage: AtomicU8,
    percent: AtomicU8,
}

impl AtlasProgress {
    /// The stage being built.
    pub fn stage(&self) -> AtlasStage {
        AtlasStage::from_u8(self.stage.load(Ordering::Relaxed))
    }

    /// Percent of the current stage, 0 to 100.
    pub fn percent(&self) -> u8 {
        self.percent.load(Ordering::Relaxed)
    }

    /// Records the stage and its percent (clamped to 100). Called by the build thread.
    pub fn set(&self, stage: AtlasStage, percent: u8) {
        self.percent.store(percent.min(100), Ordering::Relaxed);
        self.stage.store(stage as u8, Ordering::Relaxed);
    }
}

/// How an atlas was obtained and what it cost.
#[derive(Debug, Clone, PartialEq)]
pub struct AtlasReport {
    /// Loaded from the disk cache rather than built.
    pub cached: bool,
    /// Wall time of the load or the build in milliseconds.
    pub total_ms: f64,
    /// Build stages and their wall times; empty when loaded.
    pub stage_ms: Vec<(AtlasStage, f64)>,
}

/// Summary statistics of an atlas, for the viewer, the tests and the BENCH line.
#[derive(Debug, Clone, PartialEq)]
pub struct AtlasStats {
    /// Share of the nodes above the sea level.
    pub land_fraction: f64,
    /// Connected land components covering over 1 % of the surface.
    pub continents: usize,
    /// Rivers traced from a source to the sea, a lake or a confluence.
    pub rivers: usize,
    /// Standing water bodies other than the ocean.
    pub lakes: usize,
    /// Lowest node elevation in metres relative to the sea level.
    pub min_elevation_m: f64,
    /// Highest node elevation in metres relative to the sea level.
    pub max_elevation_m: f64,
    /// Share of the nodes in each biome, indexed by `Biome as usize`.
    pub biome_fractions: [f64; Biome::COUNT],
}

/// Whittaker style biome classes (D31). The `u8` value is the stored channel value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum Biome {
    /// Nodes at or under the sea level.
    Ocean = 0,
    /// Ice cap: the temperature reduced to the sea level is under the snow temperature.
    Ice,
    /// Cold, treeless land: just above the snow temperature, or cool and dry.
    Tundra,
    /// Cool land with enough moisture for coniferous forest.
    Boreal,
    /// Mild, moist land with broadleaf forest.
    Temperate,
    /// Mild land with moisture for grass but not for forest.
    Grassland,
    /// Dry land, mild or hot.
    Desert,
    /// Hot land with moderate moisture.
    Savanna,
    /// Hot, wet land with rainforest.
    Tropical,
    /// Cold land that is cold mainly because of its elevation.
    Alpine,
}

impl Biome {
    /// Number of biomes.
    pub const COUNT: usize = 10;
    /// Every biome in id order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Ocean,
        Self::Ice,
        Self::Tundra,
        Self::Boreal,
        Self::Temperate,
        Self::Grassland,
        Self::Desert,
        Self::Savanna,
        Self::Tropical,
        Self::Alpine,
    ];

    /// The biome stored as `v`; an unknown value reads as [`Biome::Ocean`].
    pub fn from_u8(v: u8) -> Self {
        Self::ALL
            .get(usize::from(v))
            .copied()
            .unwrap_or(Self::Ocean)
    }

    /// Lower case name for the viewer and logs.
    pub fn name(self) -> &'static str {
        match self {
            Self::Ocean => "ocean",
            Self::Ice => "ice",
            Self::Tundra => "tundra",
            Self::Boreal => "boreal",
            Self::Temperate => "temperate",
            Self::Grassland => "grassland",
            Self::Desert => "desert",
            Self::Savanna => "savanna",
            Self::Tropical => "tropical",
            Self::Alpine => "alpine",
        }
    }
}

/// The surface of a lake of the atlas (D56, D62).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LakeGround {
    /// Open water.
    Water,
    /// Frozen over: ground at the water level.
    Ice,
    /// A playa.
    Salt,
    /// Dry ground beside open water or ice, with the level of the lake.
    Shore,
}

/// A [`LakeGround`] with the lake it belongs to: the ground in the top two bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LakeCode(u32);

impl LakeCode {
    const NONE: Self = Self(u32::MAX);

    fn new(ground: LakeGround, lake: u32) -> Self {
        debug_assert!(lake < (1 << 30) - 1);
        Self((ground as u32) << 30 | lake)
    }

    #[inline(always)]
    pub(crate) fn lake(self) -> Option<(LakeGround, usize)> {
        if self == Self::NONE {
            return None;
        }
        let ground = match self.0 >> 30 {
            0 => LakeGround::Water,
            1 => LakeGround::Ice,
            2 => LakeGround::Salt,
            _ => LakeGround::Shore,
        };
        Some((ground, (self.0 & ((1 << 30) - 1)) as usize))
    }
}

/// The scalar channels of the atlas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtlasChannel {
    /// Metres relative to the sea level; negative on the sea floor.
    Elevation,
    /// Level of standing water at the node: 0 over the ocean, the fill level over a lake,
    /// [`PlanetAtlas::NO_WATER`] elsewhere.
    WaterLevel,
    /// 0 (plains) to 1 (mountains): scales the shape noise of the sampler (D32).
    Roughness,
    /// Rock hardness, 0 to 1.
    Hardness,
    /// Annual mean temperature in degrees Celsius at the node's elevation.
    Temperature,
    /// 0 (dry) to 1 (saturated).
    Moisture,
    /// Metres to the nearest ocean node.
    CoastDistance,
    /// `log10` of the drainage area in square metres (0 on the sea). Interpolates well.
    LogDrainageArea,
    /// X component of the unit tangent towards the receiver, body fixed frame (D51). The three
    /// components interpolate across faces; the interpolated vector is shorter than 1 where
    /// flow converges or diverges, so project to the tangent plane and normalise it when a
    /// direction is wanted, and treat a length under about 0.2 as no direction.
    FlowX,
    /// Y component of the flow direction, see [`AtlasChannel::FlowX`].
    FlowY,
    /// Z component of the flow direction, see [`AtlasChannel::FlowX`].
    FlowZ,
    /// Drop over distance towards the receiver on the filled surface (dimensionless, 0 on the
    /// sea and on lakes).
    Slope,
    /// Height above the nearest drainage downstream (river, lake or sea vertex) in metres, 0 on
    /// the drainage.
    Hand,
    /// Annual precipitation in metres (D51, D61).
    Precipitation,
    /// Discharge in m^3/s: precipitation times area accumulated down the receiver graph, 0 on
    /// the sea. Spans nine decades, so the Catmull-Rom interpolant rings next to rivers (clamped
    /// at 0 by the samplers); prefer [`AtlasChannel::LogDrainageArea`] for smooth lookups and
    /// the river points for the discharge of a reach.
    Discharge,
}

/// Every channel interpolated at one direction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AtlasSample {
    /// Metres relative to the sea level, interpolated.
    pub elevation_m: f64,
    /// Water level of the nearest node in metres relative to the sea level, [`PlanetAtlas::NO_WATER`] as `f64` where there is none.
    pub water_level_m: f64,
    /// 0 (plains) to 1 (mountains), interpolated.
    pub roughness: f64,
    /// Rock hardness, 0 to 1, interpolated.
    pub hardness: f64,
    /// Annual mean temperature in degrees Celsius at the node elevation, interpolated.
    pub temperature_c: f64,
    /// 0 (dry) to 1 (saturated), interpolated.
    pub moisture: f64,
    /// Biome of the nearest node.
    pub biome: Biome,
    /// Metres to the nearest ocean node, never negative.
    pub coast_distance_m: f64,
}

/// One river, from its source to the sea, a lake or a confluence.
#[derive(Debug, Clone, PartialEq)]
pub struct River {
    /// Points from the source downstream.
    pub points: Vec<RiverPoint>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
/// One point of a river centre line.
pub struct RiverPoint {
    /// Unit direction of the point.
    pub dir: DVec3,
    /// Water surface level, metres relative to the sea level; non increasing downstream.
    pub level_m: f32,
    /// Discharge at the point in cubic metres per second (D51, D53).
    pub discharge_m3_s: f32,
    /// Width of the water surface in metres.
    pub width_m: f32,
    /// Depth of the channel under the water surface in metres.
    pub depth_m: f32,
}

/// Summary of the hydrology channels, for the viewer and the tests.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HydroStats {
    /// Lowest precipitation over the nodes in metres a year.
    pub precipitation_min_m: f64,
    /// Highest precipitation over the nodes in metres a year.
    pub precipitation_max_m: f64,
    /// Mean precipitation over the land nodes in metres a year.
    pub land_precipitation_mean_m: f64,
    /// Highest Strahler order.
    pub max_strahler: u8,
    /// Number of lakes.
    pub lakes: usize,
    /// Total surface of the lakes in square kilometres.
    pub lake_area_km2: f64,
}

/// The hydrology channels sampled by [`PlanetAtlas::hydro_sample`] (D51).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HydroSample {
    /// `log10` of the drainage area in square metres, interpolated.
    pub log10_area_m2: f64,
    /// Unit tangent towards the receiver, or zero where the interpolated flow vectors cancel.
    pub flow_dir: DVec3,
    /// Slope of the receiver link, interpolated.
    pub slope: f64,
    /// Height above the nearest drainage in metres, interpolated.
    pub hand_m: f64,
    /// Annual precipitation in metres, interpolated.
    pub precipitation_m: f64,
    /// Discharge in m^3/s, interpolated and clamped at 0.
    pub discharge_m3_s: f64,
    /// Strahler order of the nearest node, 0 off the stream network.
    pub strahler: u8,
    /// Lake of the nearest node.
    pub lake: Option<u32>,
}

/// The hydrology of D51 stored with the atlas, in the layout of the scalar channels.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct HydroData {
    pub(crate) log_area: FaceGrids,
    pub(crate) flow_x: FaceGrids,
    pub(crate) flow_y: FaceGrids,
    pub(crate) flow_z: FaceGrids,
    pub(crate) slope: FaceGrids,
    pub(crate) hand: FaceGrids,
    pub(crate) precipitation: FaceGrids,
    pub(crate) discharge: FaceGrids,
    /// Strahler order per node (nearest, never interpolated).
    pub(crate) strahler: Vec<u8>,
    /// Lake id per node, `u32::MAX` off lakes (nearest, never interpolated).
    pub(crate) lake_id: Vec<u32>,
    pub(crate) lakes: Vec<LakeRecord>,
    pub(crate) lake_outlet_dirs: Vec<DVec3>,
    pub(crate) lake_mix: Vec<WaterMix>,
    /// Water mix per river point, rivers concatenated.
    pub(crate) river_mix: Vec<WaterMix>,
    /// First point of each river in `river_mix`, one more entry than rivers.
    pub(crate) river_offsets: Vec<u32>,
}

impl HydroData {
    /// No hydrology: zero channels, no lakes (the placeholder atlas).
    pub(crate) fn empty(cells: u32) -> Self {
        let g = || FaceGrids::new(cells, 0.0);
        let len = g().data.len();
        Self {
            log_area: g(),
            flow_x: g(),
            flow_y: g(),
            flow_z: g(),
            slope: g(),
            hand: g(),
            precipitation: g(),
            discharge: g(),
            strahler: vec![0; len],
            lake_id: vec![u32::MAX; len],
            lakes: Vec::new(),
            lake_outlet_dirs: Vec::new(),
            lake_mix: Vec::new(),
            river_mix: Vec::new(),
            river_offsets: vec![0],
        }
    }
}

/// The segment from `points[from]` to `points[from + 1]` of river `river`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RiverSegment {
    /// Index of the river in [`PlanetAtlas::rivers`].
    pub river: u32,
    /// Index of the first point of the segment in the river `points`.
    pub from: u32,
}

/// The planet atlas: channels on the cube sphere grid, their mips and bounds, the rivers.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanetAtlas {
    pub(crate) key: AtlasKey,
    pub(crate) radius_m: f64,
    pub(crate) cells: u32,
    pub(crate) elevation: FaceGrids,
    pub(crate) water_level: FaceGrids,
    pub(crate) roughness: FaceGrids,
    pub(crate) hardness: FaceGrids,
    pub(crate) temperature: FaceGrids,
    pub(crate) moisture: FaceGrids,
    pub(crate) coast_distance: FaceGrids,
    /// Biome ids, same layout as the scalar channels (nearest, never interpolated).
    pub(crate) biome: Vec<u8>,
    /// Box filtered elevation, mip 0 the channel itself, each further mip half the cells.
    pub(crate) elevation_mips: Vec<FaceGrids>,
    /// Lowest and highest surface a cell can hold (elevation less the carve and the noise reach
    /// to elevation plus the noise reach, Catmull-Rom overshoot included), per cell without ghosts,
    /// level 0 at `cells` per face edge, halving down to one cell per face.
    pub(crate) bounds: pyramid::BoundsPyramid,
    pub(crate) rivers: Vec<River>,
    /// CSR lists per cell (face major, `cells^2` per face) of the segments whose valley reaches
    /// the cell.
    pub(crate) river_cell_offsets: Vec<u32>,
    pub(crate) river_cell_segments: Vec<RiverSegment>,
    pub(crate) lakes: usize,
    pub(crate) hydro: HydroData,
    /// Water levels for the GPU: six faces of `(cells + 1)^2` nodes without the ghost ring.
    pub(crate) water_level_layers: Vec<f32>,
    /// Tectonic fields, provinces, events and landmarks (D67, D68).
    pub(crate) geology: crate::geology::Geology,
}

impl PlanetAtlas {
    /// The water level channel's value where there is no standing water.
    pub const NO_WATER: f32 = f32::MIN;

    /// Builds the atlas with `threads` worker threads (at least one), reporting progress. The
    /// result does not depend on `threads` (D31). Never called on the main thread (rule 3).
    pub fn build(
        seed: u64,
        params: &PlanetParams,
        threads: usize,
        progress: &AtlasProgress,
    ) -> PlanetAtlas {
        Self::build_with_report(seed, params, threads, progress).0
    }

    /// A cheap synthetic atlas (fBm elevation with the sea level at the ocean fraction, climate
    /// from latitude, biomes from the table, no rivers), for tests and tools: milliseconds at 64
    /// cells per face.
    pub fn placeholder(seed: u64, params: &PlanetParams) -> PlanetAtlas {
        placeholder::build(seed, params)
    }

    /// The cache key of (seed, [`ATLAS_VERSION`], the planet parameters the atlas reads), hashed
    /// by bit pattern.
    pub fn cache_key(seed: u64, params: &PlanetParams) -> AtlasKey {
        file::cache_key(seed, params)
    }

    /// Writes the cache file format (a header, a channel table and the raw channel arrays with a checksum) to `writer`.
    pub fn write_to(&self, writer: &mut impl Write) -> std::io::Result<()> {
        file::write_to(self, writer)
    }

    /// Reads an atlas file and checks its magic, version and key.
    pub fn read_from(reader: &mut impl Read, expected: AtlasKey) -> std::io::Result<PlanetAtlas> {
        file::read_from(reader, expected)
    }

    /// Loads `<cache_dir>/<key>.atlas` when it exists and matches, builds and writes it
    /// otherwise; with no directory, builds. Never panics on a missing or unwritable directory.
    pub fn load_or_build(
        cache_dir: Option<&Path>,
        seed: u64,
        params: &PlanetParams,
        threads: usize,
        progress: &AtlasProgress,
    ) -> (PlanetAtlas, AtlasReport) {
        file::load_or_build(cache_dir, seed, params, threads, progress)
    }

    /// `$VX_ATLAS_DIR`, else `~/.cache/voxel-engine/atlas`, else `None`.
    pub fn default_cache_dir() -> Option<PathBuf> {
        file::default_cache_dir()
    }

    /// The key the atlas was built for.
    pub fn key(&self) -> AtlasKey {
        self.key
    }

    /// Planet mean radius in metres.
    pub fn radius_m(&self) -> f64 {
        self.radius_m
    }

    /// Cells per face edge of mip 0; the grids hold one more node per edge.
    pub fn cells_per_face(&self) -> u32 {
        self.cells
    }

    /// Mips of the elevation, mip 0 included.
    pub fn mip_count(&self) -> u8 {
        self.elevation_mips.len() as u8
    }

    /// Cells per face edge of elevation mip `mip`.
    pub fn mip_cells(&self, mip: u8) -> u32 {
        self.elevation_mips[usize::from(mip)].cells
    }

    fn channel(&self, channel: AtlasChannel) -> &FaceGrids {
        match channel {
            AtlasChannel::Elevation => &self.elevation,
            AtlasChannel::WaterLevel => &self.water_level,
            AtlasChannel::Roughness => &self.roughness,
            AtlasChannel::Hardness => &self.hardness,
            AtlasChannel::Temperature => &self.temperature,
            AtlasChannel::Moisture => &self.moisture,
            AtlasChannel::CoastDistance => &self.coast_distance,
            AtlasChannel::LogDrainageArea => &self.hydro.log_area,
            AtlasChannel::FlowX => &self.hydro.flow_x,
            AtlasChannel::FlowY => &self.hydro.flow_y,
            AtlasChannel::FlowZ => &self.hydro.flow_z,
            AtlasChannel::Slope => &self.hydro.slope,
            AtlasChannel::Hand => &self.hydro.hand,
            AtlasChannel::Precipitation => &self.hydro.precipitation,
            AtlasChannel::Discharge => &self.hydro.discharge,
        }
    }

    /// The Catmull-Rom stencil (nodes `i - 1` to `i + 2`, `j - 1` to `j + 2`, row major) of a
    /// channel on `face` at `mip` (mips exist for the elevation only; other channels take mip 0).
    /// `i` and `j` are cell indices in `0..cells` of that mip.
    pub fn stencil(&self, channel: AtlasChannel, mip: u8, face: u8, i: i32, j: i32) -> [f32; 16] {
        let grid = match channel {
            AtlasChannel::Elevation => &self.elevation_mips[usize::from(mip)],
            other => self.channel(other),
        };
        grid.stencil(face, i, j)
    }

    /// Lowest and highest surface over the cell `(i, j)` of `face` at pyramid level `mip`.
    pub fn bounds_m(&self, face: u8, mip: u8, i: i32, j: i32) -> (f32, f32) {
        self.bounds.cell(face, mip, i, j)
    }

    /// Lowest and highest surface over the inclusive cell range of `face` at pyramid level 0,
    /// through the coarsest pyramid cells that cover it.
    pub fn bounds_over(&self, face: u8, i_lo: i32, i_hi: i32, j_lo: i32, j_hi: i32) -> (f32, f32) {
        self.bounds.over(face, i_lo, i_hi, j_lo, j_hi)
    }

    /// Lowest and highest surface anywhere on the planet.
    pub fn global_bounds_m(&self) -> (f32, f32) {
        self.bounds.global()
    }

    /// Catmull-Rom interpolant of a channel at `dir` (any nonzero length).
    pub fn interpolate(&self, channel: AtlasChannel, dir: DVec3) -> f64 {
        let grid = self.channel(channel);
        let (face, x, y) = locate(dir);
        grid.interpolate(face, x, y)
    }

    /// Elevation relative to the sea level at `dir`, from mip 0.
    pub fn elevation_m(&self, dir: DVec3) -> f64 {
        self.interpolate(AtlasChannel::Elevation, dir)
    }

    /// Elevation at `dir` from mip `mip`.
    pub fn elevation_mip_m(&self, dir: DVec3, mip: u8) -> f64 {
        let (face, x, y) = locate(dir);
        self.elevation_mips[usize::from(mip)].interpolate(face, x, y)
    }

    /// Water level at `dir` (nearest node), [`PlanetAtlas::NO_WATER`] as `f64` without water.
    pub fn water_level_m(&self, dir: DVec3) -> f64 {
        let (face, x, y) = locate(dir);
        f64::from(self.water_level.nearest(face, x, y))
    }

    /// Biome of the node nearest to the unit direction `dir`.
    pub fn biome_at(&self, dir: DVec3) -> Biome {
        let (face, x, y) = locate(dir);
        let (i, j) = self.elevation.nearest_node(x, y);
        Biome::from_u8(self.biome[self.elevation.index(face, i, j)])
    }

    /// Every channel at `dir`.
    pub fn sample(&self, dir: DVec3) -> AtlasSample {
        let (face, x, y) = locate(dir);
        let weights = FaceGrids::weights(self.cells, x, y);
        let at = |grid: &FaceGrids| grid.apply(face, &weights);
        let (i, j) = self.elevation.nearest_node(x, y);
        AtlasSample {
            elevation_m: at(&self.elevation),
            water_level_m: f64::from(self.water_level.nearest(face, x, y)),
            roughness: at(&self.roughness).clamp(0.0, 1.0),
            hardness: at(&self.hardness).clamp(0.0, 1.0),
            temperature_c: at(&self.temperature),
            moisture: at(&self.moisture).clamp(0.0, 1.0),
            biome: Biome::from_u8(self.biome[self.elevation.index(face, i, j)]),
            coast_distance_m: at(&self.coast_distance).max(0.0),
        }
    }

    /// The hydrology channels at `dir` (D51).
    pub fn hydro_sample(&self, dir: DVec3) -> HydroSample {
        let (face, x, y) = locate(dir);
        let weights = FaceGrids::weights(self.cells, x, y);
        let h = &self.hydro;
        let at = |grid: &FaceGrids| grid.apply(face, &weights);
        let (i, j) = self.elevation.nearest_node(x, y);
        let k = self.elevation.index(face, i, j);
        let mut flow = DVec3::new(at(&h.flow_x), at(&h.flow_y), at(&h.flow_z));
        let up = dir.normalize();
        flow -= up * flow.dot(up);
        let flow_dir = if flow.length() > 0.2 {
            flow.normalize()
        } else {
            DVec3::ZERO
        };
        HydroSample {
            log10_area_m2: at(&h.log_area),
            flow_dir,
            slope: at(&h.slope).max(0.0),
            hand_m: at(&h.hand).max(0.0),
            precipitation_m: at(&h.precipitation).max(0.0),
            discharge_m3_s: at(&h.discharge).max(0.0),
            strahler: h.strahler[k],
            lake: (h.lake_id[k] != u32::MAX).then_some(h.lake_id[k]),
        }
    }

    /// Annual precipitation in metres at `dir`, interpolated.
    pub fn precipitation_m(&self, dir: DVec3) -> f64 {
        self.interpolate(AtlasChannel::Precipitation, dir).max(0.0)
    }

    /// The lake of the node nearest to `dir`, an index into [`PlanetAtlas::lake_table`].
    pub fn lake_at(&self, dir: DVec3) -> Option<u32> {
        let (face, x, y) = locate(dir);
        let (i, j) = self.elevation.nearest_node(x, y);
        let id = self.hydro.lake_id[self.elevation.index(face, i, j)];
        (id != u32::MAX).then_some(id)
    }

    /// Calls `visit` with the lake id and the direction of every node of a lake or a salt flat, in
    /// node order; the nodes the faces share come once per face.
    pub fn for_each_lake_node(&self, mut visit: impl FnMut(u32, DVec3)) {
        let n = self.cells as i32;
        for face in 0..6u8 {
            for j in 0..=n {
                for i in 0..=n {
                    let id = self.hydro.lake_id[self.elevation.index(face, i, j)];
                    if id != u32::MAX {
                        visit(id, node_direction(face, n, i, j));
                    }
                }
            }
        }
    }

    /// What stands at every node (D56, D62), laid out as the channels and empty without lakes:
    /// water, ice, salt or shore with the lake it belongs to. A lake without standing water in
    /// the level channel is frozen; the shore is the dry corners of the cells that hold water or
    /// ice. Alike on the nodes the faces share.
    pub(crate) fn lake_nodes(&self) -> Vec<LakeCode> {
        let hydro = &self.hydro;
        if hydro.lakes.is_empty() {
            return Vec::new();
        }
        let mut codes: Vec<LakeCode> = hydro
            .lake_id
            .iter()
            .zip(&self.water_level.data)
            .map(|(&id, &water)| {
                hydro.lakes.get(id as usize).map_or(LakeCode::NONE, |lake| {
                    LakeCode::new(
                        if lake.kind == LakeType::Playa {
                            LakeGround::Salt
                        } else if water > Self::NO_WATER * 0.5 {
                            LakeGround::Water
                        } else {
                            LakeGround::Ice
                        },
                        id,
                    )
                })
            })
            .collect();
        let n = self.cells as i32;
        let level = |c: LakeCode| c.lake().map_or(f32::MIN, |(_, id)| hydro.lakes[id].level_m);
        for face in 0..6u8 {
            for j in 0..n {
                for i in 0..n {
                    let corners = [(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)]
                        .map(|(i, j)| (i, j, self.elevation.index(face, i, j)));
                    let Some(id) = corners
                        .iter()
                        .filter_map(|c| codes[c.2].lake())
                        .filter(|l| matches!(l.0, LakeGround::Water | LakeGround::Ice))
                        .map(|l| l.1)
                        .max_by(|&a, &b| {
                            let l = &hydro.lakes;
                            l[a].level_m.total_cmp(&l[b].level_m).then(a.cmp(&b))
                        })
                    else {
                        continue;
                    };
                    let shore = LakeCode::new(LakeGround::Shore, id as u32);
                    let mut mark = |k: usize| {
                        let was = codes[k];
                        let dry = was.lake().is_none_or(|l| l.0 == LakeGround::Shore);
                        if dry
                            && (level(shore), shore.0)
                                > (level(was), if was == LakeCode::NONE { 0 } else { was.0 })
                        {
                            codes[k] = shore;
                        }
                    };
                    for (i, j, k) in corners {
                        mark(k);
                        if i != 0 && i != n && j != 0 && j != n {
                            continue;
                        }
                        let d = node_direction(face, n, i, j);
                        for other in (0..6u8).filter(|&f| f != face) {
                            let Some((x, y)) = gnomonic_on(other, d) else {
                                continue;
                            };
                            if x.abs() > 1.0 + 1e-9 || y.abs() > 1.0 + 1e-9 {
                                continue;
                            }
                            let (i, j) = pyramid::nearest_node_of(self.cells, x, y);
                            mark(self.elevation.index(other, i, j));
                        }
                    }
                }
            }
        }
        codes
    }

    /// The most the sampler moves a node on a lake: `drop_m` down on an open one, to the level on
    /// a frozen one or a salt flat. 0 without lakes.
    pub(crate) fn lake_reach_m(&self, drop_m: f64) -> f64 {
        self.hydro
            .lake_id
            .iter()
            .zip(&self.elevation.data)
            .filter_map(|(&id, &e)| Some(self.hydro.lakes.get(id as usize)?.level_m - e))
            .fold(0.0, |a: f64, d| a.max(f64::from(d.abs()) + 1.0).max(drop_m))
    }

    /// Whether lake `id` is frozen over (D62), from its first node.
    pub fn lake_is_frozen(&self, id: u32) -> bool {
        self.hydro
            .lake_id
            .iter()
            .position(|&l| l == id)
            .is_some_and(|k| {
                self.hydro.lakes[id as usize].kind != LakeType::Playa
                    && self.water_level.data[k] <= Self::NO_WATER * 0.5
            })
    }

    /// One record per lake (D56); `outlet_vertex` is the face major node index
    /// (`face (cells + 1)^2 + j (cells + 1) + i`) of the first vertex below the lake, and
    /// [`PlanetAtlas::lake_outlet_dir`] gives its direction.
    pub fn lake_table(&self) -> &[LakeRecord] {
        &self.hydro.lakes
    }

    /// Unit direction of the outlet vertex of lake `id`, `None` without an outlet.
    pub fn lake_outlet_dir(&self, id: u32) -> Option<DVec3> {
        self.hydro
            .lake_outlet_dirs
            .get(id as usize)
            .copied()
            .filter(|d| d.length_squared() > 0.5)
    }

    /// Optical parameters of lake `id` (D57), derived from its catchment.
    pub fn lake_optics(&self, id: u32) -> WaterOptics {
        self.hydro
            .lake_mix
            .get(id as usize)
            .map_or(WaterOptics::CLEAR, |m| m.optics())
    }

    /// The water mix of lake `id`.
    pub fn lake_water_mix(&self, id: u32) -> WaterMix {
        let mix = self.hydro.lake_mix.get(id as usize);
        mix.copied().unwrap_or_default()
    }

    /// Calls `visit` with the index in [`PlanetAtlas::water_level_layers`] of every node under a
    /// lake's open water and the lake's id.
    pub fn for_each_lake_water_node(&self, mut visit: impl FnMut(usize, u32)) {
        let n = self.cells as i32;
        let mut index = 0;
        for face in 0..6u8 {
            for j in 0..=n {
                for i in 0..=n {
                    let k = self.elevation.index(face, i, j);
                    let id = self.hydro.lake_id[k];
                    if id != u32::MAX && self.water_level.data[k] > Self::NO_WATER * 0.5 {
                        visit(index, id);
                    }
                    index += 1;
                }
            }
        }
    }

    /// The water mix of point `point` of river `river`.
    pub fn river_water_mix(&self, river: usize, point: usize) -> WaterMix {
        let h = &self.hydro;
        match (h.river_offsets.get(river), h.river_offsets.get(river + 1)) {
            (Some(&a), Some(&b)) if a as usize + point < b as usize => {
                h.river_mix[a as usize + point]
            }
            _ => WaterMix::default(),
        }
    }

    /// Optical parameters of point `point` of river `river` (D57): they change along the course
    /// as the discharge and the slope do.
    pub fn river_optics(&self, river: usize, point: usize) -> WaterOptics {
        self.river_water_mix(river, point).optics()
    }

    /// Optical parameters of the open sea (D57).
    pub fn sea_optics(&self) -> WaterOptics {
        WaterOptics::SEA
    }

    /// Every river, indexed by [`RiverSegment::river`].
    pub fn rivers(&self) -> &[River] {
        &self.rivers
    }

    /// Segments whose valley reaches cell `(i, j)` of `face` (cells of mip 0).
    pub fn rivers_near(&self, face: u8, i: i32, j: i32) -> &[RiverSegment] {
        let n = self.cells as i32;
        if i < 0 || j < 0 || i >= n || j >= n || self.river_cell_offsets.len() < 2 {
            return &[];
        }
        let cell = (usize::from(face) * (n as usize) + j as usize) * (n as usize) + i as usize;
        let from = self.river_cell_offsets[cell] as usize;
        let to = self.river_cell_offsets[cell + 1] as usize;
        &self.river_cell_segments[from..to]
    }

    /// The geology layer (D67): tectonic fields, provinces, events and landmarks.
    pub fn geology(&self) -> &crate::geology::Geology {
        &self.geology
    }

    /// The tectonic fields the build kept (D67).
    pub fn tectonic_fields(&self) -> &crate::geology::TectonicFields {
        &self.geology.tectonics
    }

    /// Every province, indexed by [`crate::geology::Province::id`] (at most
    /// [`crate::geology::MAX_PROVINCES`]).
    pub fn provinces(&self) -> &[crate::geology::Province] {
        &self.geology.provinces
    }

    /// The province of the node nearest to `dir`.
    pub fn province_at(&self, dir: DVec3) -> &crate::geology::Province {
        self.geology.province_at(dir)
    }

    /// Volcanoes, craters and ice caps (D67).
    pub fn events(&self) -> &crate::geology::Events {
        &self.geology.events
    }

    /// The placed landmarks and their spatial index (D68).
    pub fn landmarks(&self) -> &crate::landmark::LandmarkTable {
        &self.geology.landmarks
    }

    /// Six face grids of `(cells + 1)^2` province ids without the ghost ring, in the layout of
    /// [`PlanetAtlas::water_level_layers`]: the GPU province texture the terrain pass reads the
    /// rock column through (D67). A copy.
    pub fn province_layers(&self) -> Vec<u8> {
        let n = self.cells as i32;
        let mut out = Vec::with_capacity(6 * ((n + 1) * (n + 1)) as usize);
        for face in 0..6u8 {
            for j in 0..=n {
                for i in 0..=n {
                    out.push(self.geology.province[self.elevation.index(face, i, j)]);
                }
            }
        }
        out
    }

    /// Six face grids of `(cells + 1)^2` water levels without the ghost ring, face major, for the
    /// GPU water level map (D33).
    pub fn water_level_layers(&self) -> &[f32] {
        &self.water_level_layers
    }

    /// Six face grids of `(cells + 1)^2` elevations in metres relative to the sea level, without
    /// the ghost ring, in the layout of [`PlanetAtlas::water_level_layers`]: the input of the
    /// GPU elevation map the far shadow pass marches over (D38). A copy: compute it off the
    /// main thread.
    pub fn elevation_layers(&self) -> Vec<f32> {
        self.elevation.interior()
    }

    /// The deepest the water may lie under its level at each node, for the GPU water level map
    /// (D33), in the layout of [`PlanetAtlas::water_level_layers`]: on a wet node the level less
    /// the lowest the surface can reach in the four cells around it (noise and carve included);
    /// on a dry node next to water, minus its height above the highest level among its wet
    /// neighbours on the face (the lake fill keeps that height at or above zero); 0 elsewhere.
    /// The water pass blends the levels of the four nodes around a direction over the wet ones,
    /// so a level reaches a whole cell past the last wet node; this allowance, blended without
    /// renormalising, falls to zero just past where the surface crosses the level, so the water
    /// stops at the shore instead of covering every hollow under the level in that cell, such as
    /// a lake's outlet valley (M3 review finding 3). Tens of milliseconds at 512 cells: compute
    /// it off the main thread.
    pub fn water_depth_layers(&self) -> Vec<f32> {
        let n = self.cells as i32;
        let side = (n + 1) as usize;
        let wet = |face: CubeFace, i: i32, j: i32| {
            let w = self.water_level.get(face, i, j);
            (w > Self::NO_WATER * 0.5).then_some(w)
        };
        let mut out = vec![0.0f32; 6 * side * side];
        for face in 0..6u8 {
            for j in 0..=n {
                for i in 0..=n {
                    let k = usize::from(face) * side * side + j as usize * side + i as usize;
                    if let Some(level) = wet(face, i, j) {
                        let mut lowest = f32::MAX;
                        for (ci, cj) in [(i - 1, j - 1), (i, j - 1), (i - 1, j), (i, j)] {
                            lowest = lowest.min(self.bounds.cell(face, 0, ci, cj).0);
                        }
                        out[k] = (level - lowest).max(0.0);
                        continue;
                    }
                    let mut over = None::<f32>;
                    for nj in (j - 1).max(0)..=(j + 1).min(n) {
                        for ni in (i - 1).max(0)..=(i + 1).min(n) {
                            if let Some(w) = wet(face, ni, nj) {
                                over = Some(over.map_or(w, |o| o.max(w)));
                            }
                        }
                    }
                    if let Some(level) = over {
                        out[k] = (level - self.elevation.get(face, i, j)).min(0.0);
                    }
                }
            }
        }
        // A lake's outlet node sits at the lake level (the fill spills there), so its allowance
        // is zero and the ramp from the deep allowance of the wet nodes beside it stays positive
        // over the channel the river carves below the level. Minus the deepest wet allowance
        // around it brings the ramp to zero halfway to the outlet, where the river strip takes
        // over.
        for river in &self.rivers {
            // The first dry node of the river, a few points in at most (a river leaving a lake
            // can start on the lake's last wet node).
            let Some((face, i, j)) = river.points.iter().take(4).find_map(|p| {
                let (face, x, y) = locate(p.dir);
                let (i, j) = self.elevation.nearest_node(x, y);
                wet(face, i, j).is_none().then_some((face, i, j))
            }) else {
                continue;
            };
            let mut deepest = None::<f32>;
            for nj in (j - 1).max(0)..=(j + 1).min(n) {
                for ni in (i - 1).max(0)..=(i + 1).min(n) {
                    if wet(face, ni, nj).is_some() {
                        let d =
                            out[usize::from(face) * side * side + nj as usize * side + ni as usize];
                        deepest = Some(deepest.map_or(d, |o| o.max(d)));
                    }
                }
            }
            if let Some(d) = deepest {
                let k = usize::from(face) * side * side + j as usize * side + i as usize;
                out[k] = out[k].min(-d);
            }
        }
        // A landmark's tarn or cenote holds its water in its own basin: its node takes the
        // body's allowance, so the water does not spread over the lower ground of the cells
        // around it (a trough below a cirque's lip, D56). The dry nodes around it take the
        // negative allowance that brings the blend to zero at the body's reach; their height above
        // the level (a headwall) would dry the middle of the basin.
        let spacing_m = self.radius_m * std::f64::consts::FRAC_PI_2 / f64::from(self.cells);
        for lm in self.geology.landmarks.landmarks() {
            let Some(recipe) = lm.kind.recipe() else {
                continue;
            };
            for body in recipe.water_bodies(lm, self.radius_m) {
                let (face, x, y) = locate(body.dir);
                let (i, j) = self.elevation.nearest_node(x, y);
                let k = usize::from(face) * side * side + j as usize * side + i as usize;
                out[k] = body.allowance_m as f32;
                let share = (body.reach_m / spacing_m).clamp(0.05, 1.0);
                let outside = -(body.allowance_m * (1.0 - share) / share) as f32;
                for nj in (j - 1).max(0)..=(j + 1).min(n) {
                    for ni in (i - 1).max(0)..=(i + 1).min(n) {
                        if wet(face, ni, nj).is_none() {
                            let k = usize::from(face) * side * side + nj as usize * side;
                            out[k + ni as usize] = outside;
                        }
                    }
                }
            }
        }
        out
    }

    /// The direction of the nearest node whose elevation is above `above_m` (use 0 for the sea
    /// level, the beach height for dry ground) and that holds no standing water (a lake bed can
    /// lie above the sea), `dir` itself when it already qualifies.
    /// Deterministic: a growing square ring search around the nearest node on the face of `dir`,
    /// then the other faces whose region can hold a closer node, scanned in face order.
    pub fn nearest_land(&self, dir: DVec3, above_m: f64) -> DVec3 {
        self.nearest_dry_node(dir, above_m, |_, _, _| true)
            .unwrap_or_else(|| dir.normalize())
    }

    /// [`PlanetAtlas::nearest_land`] on a continent, a connected landmass over 1 % of the surface
    /// (as [`AtlasStats::continents`] counts them), so a start never lands on a remote island
    /// (D73). `None` when the planet has no continent with such a node. Labels every landmass on
    /// each call.
    pub fn nearest_mainland(&self, dir: DVec3, above_m: f64) -> Option<DVec3> {
        let land = Landmasses::new(self);
        self.nearest_dry_node(dir, above_m, |face, i, j| land.is_continent(face, i, j))
    }

    /// The search of [`PlanetAtlas::nearest_land`] over the nodes `accept` takes; `None` when
    /// none qualifies.
    fn nearest_dry_node(
        &self,
        dir: DVec3,
        above_m: f64,
        accept: impl Fn(CubeFace, i32, i32) -> bool,
    ) -> Option<DVec3> {
        let p = dir.normalize();
        let dry_marker = f64::from(Self::NO_WATER) * 0.5;
        let n = self.cells as i32;
        let (home, x, y) = locate(p);
        let (ci, cj) = self.elevation.nearest_node(x, y);
        if self.elevation_m(p) > above_m
            && self.water_level_m(p) < dry_marker
            && accept(home, ci, cj)
        {
            return Some(p);
        }
        // Nodes of a ring step are at least this fraction of the mean node spacing apart, with
        // margin for the sheared cells near the cube corners.
        const RING_STEP: f64 = 0.5;
        // A lower bound of the distance from `p` to any direction on `face`: how far `p` lies
        // outside the four planes that bound the face's pyramid.
        fn face_distance_bound(face: CubeFace, p: DVec3) -> f64 {
            let (major, sign, u, v) = crate::cubemap::face_axes(face);
            let m = sign * p[major];
            let outside = |t: f64| (-t * std::f64::consts::FRAC_1_SQRT_2).max(0.0);
            outside(m - p[u])
                .max(outside(m + p[u]))
                .max(outside(m - p[v]))
                .max(outside(m + p[v]))
        }
        let min_step = RING_STEP * std::f64::consts::FRAC_PI_2 / f64::from(n);
        let mut best = (f64::MAX, p);
        let visit = |best: &mut (f64, DVec3), face: CubeFace, i: i32, j: i32| {
            if f64::from(self.elevation.get(face, i, j)) <= above_m
                || f64::from(self.water_level.get(face, i, j)) > dry_marker
                || !accept(face, i, j)
            {
                return;
            }
            let d = node_direction(face, n, i, j);
            let d2 = (d - p).length_squared();
            if d2 < best.0 {
                *best = (d2, d);
            }
        };
        for r in 0..=n {
            let (i_lo, i_hi, j_lo, j_hi) = (ci - r, ci + r, cj - r, cj + r);
            if r == 0 {
                visit(&mut best, home, ci, cj);
            } else {
                for i in i_lo.max(0)..=i_hi.min(n) {
                    if j_lo >= 0 {
                        visit(&mut best, home, i, j_lo);
                    }
                    if j_hi <= n {
                        visit(&mut best, home, i, j_hi);
                    }
                }
                for j in (j_lo + 1).max(0)..=(j_hi - 1).min(n) {
                    if i_lo >= 0 {
                        visit(&mut best, home, i_lo, j);
                    }
                    if i_hi <= n {
                        visit(&mut best, home, i_hi, j);
                    }
                }
            }
            if i_lo < 0 && j_lo < 0 && i_hi > n && j_hi > n {
                break;
            }
            // Nodes on ring r + 1 and beyond are at least r steps away.
            let reach = f64::from(r) * min_step;
            if best.0 < f64::MAX && reach * reach > best.0 {
                break;
            }
        }
        for face in (0..6u8).filter(|&f| f != home) {
            let bound = face_distance_bound(face, p);
            if best.0 < f64::MAX && bound * bound > best.0 {
                continue;
            }
            for j in 0..=n {
                for i in 0..=n {
                    visit(&mut best, face, i, j);
                }
            }
        }
        (best.0 < f64::MAX).then_some(best.1)
    }

    /// Summary statistics over the nodes, computed on each call.
    pub fn stats(&self) -> AtlasStats {
        let identity = pyramid::NodeIdentity::new(self.cells);
        let total = identity.vertex_count();
        let mut land = 0usize;
        let mut min = f64::MAX;
        let mut max = f64::MIN;
        let mut biomes = [0usize; Biome::COUNT];
        for &slot in &identity.rep {
            let k = identity.data_index(slot as usize);
            let e = f64::from(self.elevation.data[k]);
            if e > 0.0 {
                land += 1;
            }
            min = min.min(e);
            max = max.max(e);
            biomes[usize::from(self.biome[k]) % Biome::COUNT] += 1;
        }
        let total_f = total.max(1) as f64;
        AtlasStats {
            land_fraction: land as f64 / total_f,
            continents: self.count_continents(),
            rivers: self.rivers.len(),
            lakes: self.lakes,
            min_elevation_m: min,
            max_elevation_m: max,
            biome_fractions: biomes.map(|c| c as f64 / total_f),
        }
    }

    /// Summary of the hydrology channels, computed on each call.
    pub fn hydro_stats(&self) -> HydroStats {
        let identity = pyramid::NodeIdentity::new(self.cells);
        let (mut lo, mut hi) = (f64::MAX, f64::MIN);
        let (mut sum, mut land) = (0.0f64, 0usize);
        let mut order = 0u8;
        for &slot in &identity.rep {
            let k = identity.data_index(slot as usize);
            let p = f64::from(self.hydro.precipitation.data[k]);
            lo = lo.min(p);
            hi = hi.max(p);
            if self.elevation.data[k] > 0.0 {
                sum += p;
                land += 1;
            }
            order = order.max(self.hydro.strahler[k]);
        }
        HydroStats {
            precipitation_min_m: lo,
            precipitation_max_m: hi,
            land_precipitation_mean_m: sum / land.max(1) as f64,
            max_strahler: order,
            lakes: self.hydro.lakes.len(),
            lake_area_km2: self
                .hydro
                .lakes
                .iter()
                .map(|l| f64::from(l.area_m2))
                .sum::<f64>()
                / 1.0e6,
        }
    }

    /// Landmasses over 1 % of the vertices.
    fn count_continents(&self) -> usize {
        Landmasses::new(self).continents()
    }
}

/// Connected components of land nodes (four neighbours within a face, faces joined through the
/// shared edge vertices), by a union find in vertex order.
struct Landmasses {
    identity: pyramid::NodeIdentity,
    /// The component of each vertex, by its lowest vertex.
    root: Vec<u32>,
    /// Land vertices of the component each root names, 0 elsewhere.
    sizes: Vec<u32>,
}

impl Landmasses {
    fn new(atlas: &PlanetAtlas) -> Self {
        let identity = pyramid::NodeIdentity::new(atlas.cells);
        let n = atlas.cells as i32;
        let total = identity.vertex_count();
        let land = |slot: usize| atlas.elevation.data[identity.data_index(slot)] > 0.0;
        let mut parent: Vec<u32> = (0..total as u32).collect();
        fn find(parent: &mut [u32], mut v: u32) -> u32 {
            while parent[v as usize] != v {
                parent[v as usize] = parent[parent[v as usize] as usize];
                v = parent[v as usize];
            }
            v
        }
        for face in 0..6u8 {
            for j in 0..=n {
                for i in 0..=n {
                    let slot = identity.slot(face, i, j);
                    if !land(slot) {
                        continue;
                    }
                    for (ni, nj) in [(i + 1, j), (i, j + 1)] {
                        if ni > n || nj > n {
                            continue;
                        }
                        let other = identity.slot(face, ni, nj);
                        if !land(other) {
                            continue;
                        }
                        let a = find(&mut parent, identity.vertex[slot]);
                        let b = find(&mut parent, identity.vertex[other]);
                        parent[a.max(b) as usize] = a.min(b);
                    }
                }
            }
        }
        let mut sizes = vec![0u32; total];
        for v in 0..total {
            let root = find(&mut parent, v as u32);
            parent[v] = root;
            if land(identity.rep[v] as usize) {
                sizes[root as usize] += 1;
            }
        }
        Self {
            identity,
            root: parent,
            sizes,
        }
    }

    fn is_large(&self, size: u32) -> bool {
        size as usize * 100 > self.sizes.len()
    }

    fn continents(&self) -> usize {
        self.sizes.iter().filter(|&&s| self.is_large(s)).count()
    }

    /// Whether the node lies on a landmass over 1 % of the vertices.
    fn is_continent(&self, face: CubeFace, i: i32, j: i32) -> bool {
        let vertex = self.identity.vertex[self.identity.slot(face, i, j)];
        self.is_large(self.sizes[self.root[vertex as usize] as usize])
    }
}

/// The face and gnomonic coordinates of `dir`.
#[inline]
pub(crate) fn locate(dir: DVec3) -> (CubeFace, f64, f64) {
    let (face, major, pu, pv) = face_of(dir);
    let inv = if major > 0.0 { 1.0 / major } else { 0.0 };
    (face, pu * inv, pv * inv)
}

/// Grid coordinate in nodes (0 to `cells`) of gnomonic `x` on a grid of `cells` cells; ghost
/// nodes fall just outside.
#[inline]
pub(crate) fn grid_u(x: f64, cells: u32) -> f64 {
    (grid_from_gnomonic(x, map_inv_denominator(x)) + 1.0) * 0.5 * f64::from(cells)
}

/// Unit direction of node `(i, j)` of `face` on a grid of `cells` cells (ghost nodes included).
#[inline]
pub(crate) fn node_direction(face: CubeFace, cells: i32, i: i32, j: i32) -> DVec3 {
    node_direction_from(
        face,
        gnomonic_from_grid(node_grid_coordinate(i, cells)),
        gnomonic_from_grid(node_grid_coordinate(j, cells)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use vx_core::AtlasParams;

    fn small_params() -> PlanetParams {
        PlanetParams {
            atlas: AtlasParams {
                cells_per_face: 64,
                ..AtlasParams::default()
            },
            ..PlanetParams::default()
        }
    }

    #[test]
    fn placeholder_has_the_ocean_fraction_and_every_lookup_works() {
        let params = small_params();
        let atlas = PlanetAtlas::placeholder(1, &params);
        assert_eq!(atlas.cells_per_face(), 64);
        let stats = atlas.stats();
        assert!(
            (stats.land_fraction - (1.0 - params.atlas.ocean_fraction)).abs() < 0.03,
            "{stats:?}"
        );
        assert!(stats.min_elevation_m < 0.0 && stats.max_elevation_m > 0.0);
        assert!(atlas.mip_count() >= 2);
        let (lo, hi) = atlas.global_bounds_m();
        assert!(f64::from(lo) <= stats.min_elevation_m && f64::from(hi) >= stats.max_elevation_m);
        for k in 0..200u64 {
            let d = crate::seed::splitmix64(k);
            let dir = DVec3::new(
                (d & 0xffff) as f64 / 65535.0 - 0.5,
                ((d >> 16) & 0xffff) as f64 / 65535.0 - 0.5,
                ((d >> 32) & 0xffff) as f64 / 65535.0 - 0.5,
            );
            if dir.length_squared() < 1e-6 {
                continue;
            }
            let s = atlas.sample(dir);
            assert!(s.elevation_m.is_finite());
            assert!((0.0..=1.0).contains(&s.moisture));
            let land = atlas.nearest_land(dir, 0.0);
            assert!(
                atlas.elevation_m(land) > -1.0,
                "nearest land is not under water"
            );
        }
        // At a node the biome and the water level agree with the elevation (between nodes the
        // interpolated elevation can cross zero before the nearest node changes).
        for face in 0..6u8 {
            for (i, j) in [(0, 0), (17, 40), (64, 64), (33, 2)] {
                let dir = node_direction(face, 64, i, j);
                let s = atlas.sample(dir);
                let e = f64::from(atlas.elevation.get(face, i, j));
                assert!((s.elevation_m - e).abs() < 1e-3, "{s:?} vs {e}");
                if e <= 0.0 {
                    assert_eq!(s.biome, Biome::Ocean);
                    assert_eq!(s.water_level_m, 0.0);
                } else {
                    assert_ne!(s.biome, Biome::Ocean);
                }
            }
        }
        let layers = atlas.water_level_layers();
        assert_eq!(layers.len(), 6 * 65 * 65);
        let elevations = atlas.elevation_layers();
        assert_eq!(elevations.len(), layers.len());
        for face in 0..6u8 {
            for (i, j) in [(0, 0), (17, 40), (64, 64)] {
                let k = usize::from(face) * 65 * 65 + j * 65 + i;
                assert_eq!(elevations[k], atlas.elevation.get(face, i as i32, j as i32));
            }
        }
        // The depth allowance: positive and below the deepest surface on wet nodes, never
        // positive on dry ones.
        let depths = atlas.water_depth_layers();
        assert_eq!(depths.len(), layers.len());
        let (lo, _) = atlas.global_bounds_m();
        for (&l, &d) in layers.iter().zip(&depths) {
            if l > PlanetAtlas::NO_WATER * 0.5 {
                assert!(d > 0.0 && d <= l - lo + 1e-3, "level {l} depth {d}");
            } else {
                assert!(d <= 0.0, "dry depth {d}");
            }
        }
    }

    #[test]
    fn placeholder_is_deterministic_and_seed_dependent() {
        let params = small_params();
        let a = PlanetAtlas::placeholder(7, &params);
        let b = PlanetAtlas::placeholder(7, &params);
        assert!(a == b);
        let c = PlanetAtlas::placeholder(8, &params);
        assert!(a != c);
        assert_eq!(a.key(), PlanetAtlas::cache_key(7, &params));
        assert_ne!(a.key(), c.key());
    }
}
