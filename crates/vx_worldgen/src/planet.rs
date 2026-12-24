use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use glam::{DVec3, IVec3, UVec3};
use vx_core::{PlanetParams, WorldConfig};
use vx_voxel::{
    Chunk, ChunkKey, DISTANCE_UNITS_PER_VOXEL, Material, SAMPLES_PER_AXIS, SampleBlock, Voxel,
};

use crate::atlas::{
    AtlasChannel, Biome, LakeCode, PlanetAtlas, River, RiverCells, RiverPoint, RiverSegment,
    grid_u, locate, river_cells,
};
use crate::cache::{
    DEFAULT_CAPACITY_TILES, HeightCacheStats, TILE, TILE_NODES, Tile, TileCache, TileKey,
};
use crate::cubemap::{
    CubeFace, SPACING_MAX_OVER_MEAN, cells_per_edge, face_axes, face_of, gnomonic_from_grid,
    gnomonic_on, grid_derivative, grid_from_gnomonic, map_inv_denominator, node_direction_from,
    node_grid_coordinate,
};
use crate::erosion_filter::{ErosionFilter, FadeInputs, FilterInput};
use crate::height::{HeightNoise, MAX_GUIDE_OCTAVES, ShapeWeights};
use crate::hydro::{ReachClass, RiverSample};
use crate::landmark::Landmark;
use crate::landmark::falls::{self, FallsIndex};
use crate::rivers::{
    BANK_SHARE, Centreline, FREEBOARD_M, MAX_PIECES, RiverShape, centreline_with_falls,
    channel_centre_offset_m, controls, river_phases, speed_at,
};
use crate::simplex::LANES;

/// Lower limit of the slope factor `1 / sqrt(1 + slope^2)`, reached at slopes of sqrt(3) (60
/// degrees). Steeper terrain keeps the factor at this floor, which bounds the factor from below
/// everywhere, so the early outs and the shell need no derivative bound of the noise. The floor
/// moves the zero set only through the detail term, by at most a factor of two of the detail
/// amplitude, and only on slopes steeper than 60 degrees.
pub(crate) const SLOPE_FACTOR_MIN: f64 = 0.5;

/// Atlas moisture (0 to 1) under which ground counts as dry enough to terrace: the terrace share
/// ramps from 0 at this moisture to its full value at 0 (D48).
const DRY_MOISTURE: f64 = 0.35;
/// The terrace weight engages over this range of `hardness * 4 r (1 - r) * dryness`: none
/// under the first value, the full `terrace_share` from the second. At seed 1 the product
/// exceeds 0.05 on a third of the land, and a weight of a tenth already draws contour steps on
/// rolling hills, so the benches are kept for the hardest, driest ground (D48).
const TERRACE_ENGAGE_FROM: f64 = 0.25;
const TERRACE_ENGAGE_FULL: f64 = 0.45;

/// A Catmull-Rom patch exceeds the range of its 16 nodes by at most this fraction of the range:
/// the 1D weights' negative part sums to `t (1 - t) / 2 <= 1/8`, and the tensor product's
/// negative part to `N_s (1 + N_t) + N_t (1 + N_s) <= 9/32`.
const CATMULL_ROM_OVERSHOOT: f64 = 9.0 / 32.0;

/// Bound of a Catmull-Rom patch's derivative along one grid axis per grid unit over the largest
/// difference of neighbouring nodes along that axis: the 1D derivative is a combination of the
/// three differences with coefficients whose magnitudes sum to at most 3/2 (at `t = 1/2`), and
/// the weights across the other axis have magnitudes summing to at most 5/4.
const CATMULL_ROM_SLOPE_PER_DIFFERENCE: f64 = 1.5 * 1.25;

/// Widening of the node bounds, as a share of their range, where a level reads a coarse
/// elevation mip: the coarse patch overshoots its nodes by 9/32 of their range, and near a cube
/// edge its ghost nodes are themselves Catmull-Rom interpolants of the neighbouring face that
/// overshoot by as much again (`2 * 9/32 + (9/32)^2 < 3/4`).
const COARSE_MIP_OVERSHOOT: f64 = 0.75;

/// The atlas pyramid's noise reach over the shape noise amplitude of a cell: the amplitude
/// widened by the Catmull-Rom overshoot of values spanning twice the amplitude
/// (`atlas::placeholder::noise_reach_m`), so every pyramid range is at least `2 *
/// PYRAMID_NOISE_REACH * relief_noise_m * share` wide for the largest roughness share of its
/// cells. The erosion filter's bounds rest on it (D54).
const PYRAMID_NOISE_REACH: f64 = 1.0 + 2.0 * CATMULL_ROM_OVERSHOOT;

/// A sample's stencil nodes lie within two node spacings of it along each grid axis, so within
/// `2 sqrt 2` spacings in any direction.
const STENCIL_REACH_SPACINGS: f64 = 2.0 * std::f64::consts::SQRT_2;

/// Samples per brick edge: the unit of the local early outs inside a chunk or block.
const BRICK: u32 = 8;

/// Largest node window gathered per fill; larger footprints (coarse chunks spanning a large part
/// of a face) read nodes through the cache per sample instead.
const MAX_WINDOW_NODES: i64 = 1 << 18;

/// The octree's deepest possible level (`WorldConfig::LOD_LEVELS_RANGE`), for
/// [`PlanetSampler::shell_m`].
const MAX_LEVEL: u8 = (*WorldConfig::LOD_LEVELS_RANGE.end() - 1) as u8;

/// Levels with precomputed river constants; deeper levels compute theirs on demand.
const RIVER_LEVELS: usize = 32;

/// A coarse level's footprint covering more cells of its mip than this is bounded through the
/// pyramid instead of the mip's own nodes.
const MAX_COARSE_CELLS: i64 = 64 * 64;

/// A classification footprint covering more atlas cells than this takes the level's deepest
/// river floor instead of reading every cell's river list.
const MAX_RIVER_LIST_CELLS: i64 = 64;

/// River segments one node keeps for its carve; a node near more segments than this (a busy
/// confluence) evaluates them twice instead.
const NODE_SEGMENTS: usize = 8;

/// Depth of cut in metres over which another segment's fill gives way at a node (D52).
const FILL_YIELD_M: f64 = 1.0;

/// Height over the river's bed the carve's target takes under a fall's free arc, more than any
/// ground stands above it, metres.
const OPEN_FALL_M: f64 = 1.0e5;

/// Width of a river's bank zone beyond the waterline in half widths of the channel (D57): the
/// ground the bank materials (a point bar's sand, a riffle's gravel bars) cover.
const BANK_ZONE_HALF_WIDTHS: f64 = 0.5;

/// Slopes over this share of `rock_slope` count as moderate: gravel in alpine terrain and red
/// rock in deserts (D34).
const MODERATE_SLOPE_SHARE: f64 = 0.5;

/// Share of the atlas detail amplitude kept on flat ground; it rises to 1 on steep rock (D49).
const DETAIL_FLAT_SHARE: f64 = 0.35;
/// Floor of the strata multiplier of the detail on steep rock (D49).
const STRATA_FLOOR: f64 = 0.6;
/// Water deeper than this share of `AtlasParams::ocean_depth_m` has a basalt floor; shallower
/// water, below the sandy shore, a mud floor (D34).
const SHELF_DEPTH_SHARE: f64 = 0.05;

/// Water levels under this are the atlas's "no standing water" ([`PlanetAtlas::NO_WATER`]).
const NO_WATER_BELOW_M: f64 = -1.0e30;

/// The bands of the atlas biome table (D31, `atlas::biomes::biome_of`), evaluated per sample on
/// the interpolated climate so biome borders follow the terrain instead of the atlas cells: the
/// tundra band above the snow temperature, the lapse cooling that makes that band alpine, and
/// the upper temperatures of the cool and temperate tables. The biome blend (D45) reads the same
/// constants as the thresholds it blends across.
pub(crate) const TUNDRA_BAND_C: f64 = 6.0;
pub(crate) const ALPINE_MIN_LIFT_C: f64 = 3.0;
pub(crate) const COOL_BELOW_C: f64 = 10.0;
pub(crate) const TEMPERATE_BELOW_C: f64 = 20.0;
/// The moisture splits of the biome table: boreal forest above `BOREAL_ABOVE` in the cool band;
/// temperate forest above `TEMPERATE_ABOVE` and grassland above `GRASSLAND_ABOVE` in the
/// temperate band; tropical forest above `TROPICAL_ABOVE` and savanna above `SAVANNA_ABOVE` in
/// the warm band; tundra or desert below.
pub(crate) const BOREAL_ABOVE: f64 = 0.3;
pub(crate) const TEMPERATE_ABOVE: f64 = 0.45;
pub(crate) const GRASSLAND_ABOVE: f64 = 0.2;
pub(crate) const TROPICAL_ABOVE: f64 = 0.6;
pub(crate) const SAVANNA_ABOVE: f64 = 0.25;

const N: u32 = SAMPLES_PER_AXIS as u32;

const _: () = assert!(TILE as usize == LANES, "a tile row is one lane group");

/// What a chunk can hold, decided from its bounds and the surface bounds of the atlas, before
/// any noise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkClass {
    /// Entirely above the surface: every sample is air.
    Air,
    /// Entirely below the surface and its layers: every sample is rock.
    Rock,
    /// May hold the surface; generate it.
    Surface,
}

/// Samples a planet's signed distance field in its body fixed frame (D3, D21, D32): the surface
/// height `h(dir)` is the planet atlas elevation, carved by the atlas rivers and roughened by
/// seeded fBm of the unit direction, evaluated on a per level cube sphere node grid and
/// interpolated, so a chunk never evaluates the height per sample.
///
/// At level `L` the grid's mean node spacing at the mean radius is the level's voxel size
/// (`base_voxel_size_m * 2^L`, rounded down to a whole number of cells per face edge; the local
/// spacing lies within 0.72 and 1.083 times the mean). A node's height is the Catmull-Rom
/// interpolant of the atlas elevation mip whose cells are the largest not above the node spacing,
/// plus the shape noise with amplitude `relief_noise_m * mix(plains_roughness, 1, roughness)`
/// (octaves shorter than two of the largest node spacings dropped) and the erosion filter's
/// gullies and spurs (D54, `crate::erosion_filter`, scaled by the same share, its octaves
/// dropped by the same rule), carved by every river whose valley reaches it (only where the
/// valley is at least two node spacings wide). The height
/// between nodes is the Catmull-Rom interpolant of the 4 x 4 nodes around it, and the detail
/// noise (scaled by the roughness too) is dropped once its wavelength is shorter than two voxel
/// sizes. The signed distance is `(|p| - R - h) * slope_factor + detail(p)`, where the slope is
/// the interpolant's gradient against the radial up. Materials come from the atlas climate at
/// the sample (D34). The cube sphere mapping is documented in the `cubemap` module.
///
/// Every method is a pure function of its arguments, the seed, the atlas, the parameters and the
/// level 0 voxel size: the shared height cache changes speed, never results (engineering rule
/// 2). No transcendental function whose result differs between platforms is used in the sample
/// path (D13).
pub struct PlanetSampler {
    seed: u64,
    params: PlanetParams,
    base_voxel_size_m: f64,
    radius_m: f64,
    atlas: Arc<PlanetAtlas>,
    noise: HeightNoise,
    /// The erosion filter on the node height (D54).
    filter: ErosionFilter,
    /// Shape octaves steering the filter: those at least as long as its coarsest octave, so
    /// every level that keeps a filter octave keeps them (at most [`MAX_GUIDE_OCTAVES`]).
    guide_octaves: usize,
    cache: TileCache,
    /// Lowest and highest surface of the atlas pyramid, metres relative to the sea level.
    atlas_lo_m: f64,
    atlas_hi_m: f64,
    /// Absolute slack for floating point rounding in the bounds (the f32 pyramid included).
    slack_m: f64,
    rock_depth_m: f64,
    rock_slope: f64,
    rock_slope_sq: f64,
    moderate_slope: f64,
    moderate_slope_sq: f64,
    lapse_c_per_m: f64,
    shelf_depth_m: f64,
    rivers: Vec<RiverLevel>,
    /// Meander, width and bank shapes of the rivers (D50), shared with the strips.
    river_shape: RiverShape,
    /// Per cell lists of the segments whose valley, widened by the meander offset, the width
    /// variation and the channel shift (D50), reaches the cell: the atlas's lists cover the
    /// valley of the atlas's widths only.
    river_cells: RiverCells,
    /// Centrelines built so far, by river and segment index: pure results shared by every fill
    /// (lookups only), emptied when full.
    lines: RwLock<BTreeMap<(u32, u32), Arc<Centreline>>>,
    /// Noise phase at each point of each river ([`river_phases`]).
    river_phases: Vec<Vec<f64>>,
    /// Whether each segment of each river may hold a waterfall ([`RiverShape::may_fall`]), for
    /// the octree's shell test, which asks it of every segment listed near a key (D52).
    river_falls: Vec<Vec<bool>>,
    /// Bound on every height a valley's band bridges: the shape noise and the atlas relief.
    /// The most the lakes move the ground of a node off the atlas and its noise (D56).
    lake_reach_m: f64,
    /// `PlanetAtlas::lake_nodes`.
    lake_nodes: Vec<LakeCode>,
    bridged_max_m: f64,
    /// Landmarks with a signed distance term (D68), in id order.
    sdf_landmarks: Vec<u32>,
    /// Escarpment falls by the river segment they sit on (D68).
    falls: FallsIndex,
}

/// River constants of one level.
#[derive(Debug, Clone, Copy)]
struct RiverLevel {
    /// Some river's valley is at least two node spacings wide at this level.
    carves: bool,
    /// Deepest river floor (level less depth) of the rivers that carve here; `f64::MAX` if none.
    floor_m: f64,
    /// Largest depth of the rivers that carve here: the most their banks raise the ground.
    depth_m: f64,
    /// Estimate of how far the carve of this level can differ from the next finer level's.
    gap_m: f64,
}

/// Per level constants.
#[derive(Debug, Clone, Copy)]
struct Level {
    level: u8,
    voxel_size_m: f64,
    inv_voxel: f64,
    unit_m: f64,
    /// A distance this far outside the surface quantises to the saturated value: the band plus one
    /// unit.
    skip_m: f64,
    /// `skip_m` plus one more unit, for tests on bounds rather than on exact values.
    coarse_skip_m: f64,
    cells: i32,
    half_cells: f64,
    octaves: usize,
    detail: bool,
    /// Largest detail amplitude (at roughness 1).
    detail_amplitude_m: f64,
    /// Depth below the true surface at which the material layers start at this level: the
    /// level's voxel size less the level 0 voxel size, so zero at level 0. The mesher takes a
    /// vertex's material from the solid sample of its edge, up to one voxel deep, so without
    /// the shift a coarse level (128 m voxels at level 7) would show rock where the surface is
    /// grass; at level 0 a dig finds soil and rock at the depths the parameters name.
    material_shift_m: f64,
    /// Largest node spacing in metres: octaves and river valleys are kept where they span at
    /// least two of it.
    spacing_m: f64,
    /// Erosion filter octaves kept at this level (wavelength at least two spacings, D54).
    filter_octaves: usize,
    /// Elevation mip of the nodes and its cells per face edge.
    mip: u8,
    mip_cells: f64,
    /// Angle (radians) within which a sample's stencil nodes, and the atlas nodes those read,
    /// lie around the sample's direction.
    reach_rad: f64,
    rivers: RiverLevel,
}

/// A sample's place on the cube sphere grid.
#[derive(Debug, Clone, Copy)]
struct Located {
    face: CubeFace,
    x: f64,
    y: f64,
    inv_dx: f64,
    inv_dy: f64,
    /// Grid coordinates in -1 to 1, shared by every grid of the face (the level's and the
    /// atlas's).
    gx: f64,
    gy: f64,
    i: i32,
    j: i32,
    s: f64,
    t: f64,
}

/// A sample's cell of the atlas grid (mip 0) and its bilinear fractions.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AtlasPoint {
    pub(crate) face: CubeFace,
    pub(crate) i: i32,
    pub(crate) j: i32,
    pub(crate) s: f64,
    pub(crate) t: f64,
}

impl AtlasPoint {
    #[inline(always)]
    pub(crate) fn weights(&self) -> [f64; 4] {
        let (s, t) = (self.s, self.t);
        [(1.0 - s) * (1.0 - t), s * (1.0 - t), (1.0 - s) * t, s * t]
    }
}

/// Coarsest level [`PlanetSampler::crest_level`] picks for `exposure_crest_m`.
const MAX_CREST_LEVEL: u8 = 15;
/// Tile slots of a [`CrestGrid`], indexed by the low three bits of the tile coordinates.
const CREST_SLOTS: usize = 64;

/// The tiles of one level's height grid that a ground cover pass has read (D58, D63): exact
/// copies of the shared cache's tiles, so results never depend on it, kept so a mesh's vertices
/// read their few tiles without taking the cache's lock each time.
pub(crate) struct CrestGrid {
    lv: Level,
    carve: CarveMemo,
    slots: Vec<Option<(TileKey, Arc<Tile>)>>,
    /// The last cell's stencil: a mesh's vertices arrive in runs within one cell of the grid
    /// (M4.8 perf).
    last: Option<(CubeFace, i32, i32, CrestStencil)>,
}

/// The 4 x 4 node heights around a cell and the ridge values of its four nodes.
type CrestStencil = ([f64; 16], [f32; 4]);

impl CrestGrid {
    /// The 4 x 4 nodes `i - 1` to `i + 2`, `j - 1` to `j + 2` of `face`, as
    /// `PlanetSampler::stencil_from_cache` gathers them.
    /// The 4 x 4 node heights around cell `(i, j)` and the erosion filter's ridge values of the
    /// four nodes of the cell itself (D54), row major.
    fn stencil(&mut self, s: &PlanetSampler, face: CubeFace, i: i32, j: i32) -> CrestStencil {
        if let Some((f, li, lj, stencil)) = self.last
            && (f, li, lj) == (face, i, j)
        {
            return stencil;
        }
        let mut out = [0.0; 16];
        let mut ridge = [0.0f32; 4];
        for jj in 0..4 {
            for ii in 0..4 {
                let (ni, nj) = (i - 1 + ii, j - 1 + jj);
                let key = PlanetSampler::tile_key(&self.lv, face, ni, nj);
                let slot = ((key.ti & 7) | ((key.tj & 7) << 3)) as usize;
                let tile = match &self.slots[slot] {
                    Some((k, t)) if *k == key => Arc::clone(t),
                    _ => {
                        let t = s.tile(&self.lv, key, &mut self.carve);
                        self.slots[slot] = Some((key, Arc::clone(&t)));
                        t
                    }
                };
                let node = (nj.rem_euclid(TILE) * TILE + ni.rem_euclid(TILE)) as usize;
                out[(jj * 4 + ii) as usize] = tile[node];
                if (1..3).contains(&ii) && (1..3).contains(&jj) {
                    ridge[((jj - 1) * 2 + ii - 1) as usize] = tile.ridge[node];
                }
            }
        }
        self.last = Some((face, i, j, (out, ridge)));
        (out, ridge)
    }
}

/// Levels between a vertex's level and the node grid of its river samples (D58): nodes eight
/// vertex spacings apart, so a chunk asks the river function at about 25 nodes.
const RIVER_GRID_LEVEL_STEP: u8 = 3;
/// Coarsest vertex level that takes river samples (16 m vertices at 1 m voxels, chunks drawn
/// within about 2 km of the camera).
const RIVER_HOOK_MAX_LEVEL: u8 = 4;
/// Node slots of a [`RiverGrid`], indexed by the low four bits of the node coordinates: more
/// than the nodes a chunk's vertices reach, so a chunk computes each node once.
const RIVER_GRID_SLOTS: usize = 256;

/// River samples at the nodes of one level's grid, computed on demand (D58): `river_at` at each
/// node (none where `river_may_answer` says it cannot answer), kept so a mesh's vertices share
/// their nodes. Exact values, so results never depend on what is kept.
pub(crate) struct RiverGrid {
    lv: Level,
    slots: Vec<Option<RiverNode>>,
}

/// A node of a [`RiverGrid`]: its face and coordinates, and the river sample there.
type RiverNode = (CubeFace, i32, i32, Option<RiverSample>);

impl RiverGrid {
    /// The sample at node `(i, j)` of `face` (ghost nodes included).
    fn node(&mut self, s: &PlanetSampler, face: CubeFace, i: i32, j: i32) -> Option<RiverSample> {
        let slot = ((i & 15) | ((j & 15) << 4)) as usize;
        if let Some((f, si, sj, sample)) = self.slots[slot]
            && (f, si, sj) == (face, i, j)
        {
            return sample;
        }
        let cells = self.lv.cells;
        let dir = node_direction_from(
            face,
            gnomonic_from_grid(node_grid_coordinate(i, cells)),
            gnomonic_from_grid(node_grid_coordinate(j, cells)),
        );
        let sample = if s.river_may_answer(dir) {
            s.river_at(dir)
        } else {
            None
        };
        self.slots[slot] = Some((face, i, j, sample));
        sample
    }
}

/// The smoothed shape of the ground around a point, from a height grid at least as coarse as
/// the vertices that ask (D58, D63).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Crest {
    /// Slope (rise over run) of the grid's surface.
    pub(crate) slope: f64,
    /// Mean fall from the grid nodes to their neighbours over the node spacing, in slope units:
    /// positive on crests and spurs, negative in hollows and gullies.
    pub(crate) convexity: f64,
    /// The erosion filter's ridge value (D54), bilinear over the cell's nodes: -1 in gullies to 1
    /// on spurs, scaled by the roughness share; 0 where the filter is off. Read before the carve,
    /// so a carved valley floor keeps the value of the ground the carve replaced.
    pub(crate) ridge: f64,
}

#[inline(always)]
fn dot4(w: &[f64; 4], v: &[f64; 4]) -> f64 {
    w[0] * v[0] + w[1] * v[1] + w[2] * v[2] + w[3] * v[3]
}

/// The interpolated surface below or above a sample.
#[derive(Debug, Clone, Copy)]
struct Evaluated {
    h_m: f64,
    slope_sq: f64,
    /// `(altitude - h) * slope_factor`, the distance before the detail noise.
    base_m: f64,
    point: AtlasPoint,
    /// The detail noise's share of its full amplitude at the sample (from the roughness).
    detail_scale: f64,
    /// The river code of the node nearest to the sample (D57).
    river: RiverCode,
}

/// The 4 x 4 nodes around a sample's cell: heights for the Catmull-Rom patch and river codes.
#[derive(Debug, Clone, Copy)]
struct NodeStencil {
    heights: [f64; 16],
    rivers: [u8; 16],
}

impl NodeStencil {
    /// The river code of the node nearest to the point at fractions `s`, `t` of the cell between
    /// nodes 5 and 10 of the stencil.
    #[inline(always)]
    fn river_near(&self, s: f64, t: f64) -> RiverCode {
        let ii = 1 + usize::from(s >= 0.5);
        let jj = 1 + usize::from(t >= 0.5);
        RiverCode(self.rivers[jj * 4 + ii])
    }
}

/// Outcome of the per sample kernel inside a fill.
enum Sampled {
    Done(Voxel),
    /// Within the band and the detail amplitude: the detail noise decides the stored value.
    NeedsDetail(Evaluated),
}

/// Band samples of a fill waiting for their detail noise, evaluated `LANES` at a time
/// (`PlanetSampler::flush_detail`). Each sample's bits are independent of its batch mates, so
/// the batching changes speed only.
struct PendingDetail {
    indices: [usize; LANES],
    positions: [DVec3; LANES],
    evaluated: [Evaluated; LANES],
    count: usize,
}

impl Default for PendingDetail {
    fn default() -> Self {
        Self {
            indices: [0; LANES],
            positions: [DVec3::ZERO; LANES],
            evaluated: [Evaluated {
                h_m: 0.0,
                slope_sq: 0.0,
                base_m: 0.0,
                point: AtlasPoint {
                    face: 0,
                    i: 0,
                    j: 0,
                    s: 0.0,
                    t: 0.0,
                },
                detail_scale: 1.0,
                river: RiverCode::NONE,
            }; LANES],
            count: 0,
        }
    }
}

impl PendingDetail {
    /// Queues a sample; true when the batch is full.
    #[inline(always)]
    fn push(&mut self, index: usize, p: DVec3, e: Evaluated) -> bool {
        self.indices[self.count] = index;
        self.positions[self.count] = p;
        self.evaluated[self.count] = e;
        self.count += 1;
        self.count == LANES
    }
}

/// The atlas values around one mip 0 cell that the materials and the detail amplitude
/// interpolate: corners `(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)`.
#[derive(Debug, Clone, Copy)]
struct ClimateCell {
    face: CubeFace,
    i: i32,
    j: i32,
    /// Temperature reduced to the sea level through the lapse rate, degrees Celsius.
    sea_level_c: [f64; 4],
    moisture: [f64; 4],
    /// `mix(plains_roughness, 1, roughness)`.
    detail_scale: [f64; 4],
    /// The highest standing water level of the four corners (the shore of a cell with water).
    water_m: f64,
    /// The level of a frozen lake of the cell, `f64::MIN` without one (D62).
    ice_m: f64,
    /// 1 at the corners on a salt flat (D56), 0 elsewhere.
    salt: [f64; 4],
}

/// The climate of one atlas cell with the bilinear weights of a point in it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Climate {
    cell: ClimateCell,
    weights: [f64; 4],
}

impl Climate {
    /// Temperature reduced to the sea level, degrees Celsius.
    #[inline(always)]
    pub(crate) fn sea_level_c(&self) -> f64 {
        dot4(&self.weights, &self.cell.sea_level_c)
    }

    /// Moisture, 0 to 1.
    #[inline(always)]
    pub(crate) fn moisture(&self) -> f64 {
        dot4(&self.weights, &self.cell.moisture)
    }

    /// The highest standing water level of the cell's corners in metres relative to the sea
    /// level, `None` where no corner has standing water.
    #[inline(always)]
    pub(crate) fn water_m(&self) -> Option<f64> {
        (self.cell.water_m > NO_WATER_BELOW_M).then_some(self.cell.water_m)
    }

    /// The level of a frozen lake in the cell (D62).
    #[inline(always)]
    pub(crate) fn ice_m(&self) -> Option<f64> {
        (self.cell.ice_m > NO_WATER_BELOW_M).then_some(self.cell.ice_m)
    }

    /// The share of the ground that is a salt flat, bilinear, 0 to 1 (D56).
    #[inline(always)]
    pub(crate) fn salt(&self) -> f64 {
        dot4(&self.weights, &self.cell.salt)
    }
}

/// Lowest and highest distance from the centre, sea level temperature and moisture over a box
/// ([`PlanetSampler::climate_bounds`]).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ClimateBounds {
    pub(crate) radius_m: (f64, f64),
    pub(crate) sea_level_c: (f64, f64),
    pub(crate) moisture: (f64, f64),
}

/// Largest cell range per face [`PlanetSampler::climate_bounds`] reads.
const MAX_CLIMATE_BOUND_CELLS: i64 = 64 * 64;

/// Widening of a box's gnomonic hull in [`PlanetSampler::climate_bounds`]: about a million
/// times the rounding of a projected coordinate (0.6 mm at the 600 km default).
const CLIMATE_HULL_PAD: f64 = 1.0e-9;

/// Recently read climate cells, `side` by `side` of them keyed by their indices modulo `side`,
/// so cells closer than `side` in both indices never evict each other: a fill spans up to about
/// eight atlas cells per axis on small planets (30 m cells at 10 km and 512 cells), a single
/// sample one. A cache of exact copies: results do not depend on it.
pub(crate) struct ClimateMemo {
    mask: i32,
    shift: u32,
    slots: Vec<ClimateCell>,
}

/// Cells per axis of the climate memo of a fill.
pub(crate) const FILL_CLIMATE_SIDE: u32 = 8;

impl ClimateMemo {
    /// A memo of `side` by `side` cells, `side` a power of two.
    pub(crate) fn new(side: u32) -> Self {
        debug_assert!(side.is_power_of_two());
        let empty = ClimateCell {
            face: u8::MAX,
            i: 0,
            j: 0,
            sea_level_c: [0.0; 4],
            moisture: [0.0; 4],
            detail_scale: [0.0; 4],
            water_m: f64::MIN,
            ice_m: f64::MIN,
            salt: [0.0; 4],
        };
        Self {
            mask: side as i32 - 1,
            shift: side.trailing_zeros(),
            slots: vec![empty; (side * side) as usize],
        }
    }

    #[inline(always)]
    fn cell(&mut self, sampler: &PlanetSampler, p: &AtlasPoint) -> &ClimateCell {
        let k = ((p.i & self.mask) | ((p.j & self.mask) << self.shift)) as usize;
        let slot = &mut self.slots[k];
        if slot.face != p.face || slot.i != p.i || slot.j != p.j {
            *slot = sampler.climate_cell(p.face, p.i, p.j);
        }
        slot
    }
}

/// River lists and centrelines one fill has already built: the tiles of a fill mostly share
/// their atlas cells and segments. Exact copies of pure results, so they change speed only.
#[derive(Default)]
struct CarveMemo {
    /// The cell ranges of the last gather and the sorted, unique segments listed around them.
    ranges: Vec<(CubeFace, i32, i32, i32, i32)>,
    listed: Vec<RiverSegment>,
    /// Recently built centrelines, replaced in turn.
    lines: Vec<(RiverSegment, Arc<Centreline>)>,
    next: usize,
}

/// Centrelines the sampler keeps for all fills (about 10 KiB each).
const SHARED_CENTRELINES: usize = 2048;

/// Centrelines a [`CarveMemo`] keeps.
const CARVE_MEMO_LINES: usize = 16;

/// Dense node heights of one face over an index range of a fill. Tiles are copied in when a
/// brick's footprint or a sample's stencil first reads them ([`Window::ensure`]), so a fill
/// computes only the tiles under its bricks rather than the whole bounding rectangle of its
/// footprint (an oblique slab's image on the face is a slanted strip). Nodes outside the filled
/// tiles are never read.
struct Window {
    face: CubeFace,
    i0: i32,
    j0: i32,
    width: i32,
    height: i32,
    nodes: Vec<f64>,
    rivers: Vec<u8>,
    /// First tile and tiles per row of the tile range covering the window.
    ti0: i32,
    tj0: i32,
    tiles_w: i32,
    filled: Vec<bool>,
}

impl Window {
    fn holds(&self, i_lo: i32, i_hi: i32, j_lo: i32, j_hi: i32) -> bool {
        i_lo >= self.i0
            && j_lo >= self.j0
            && i_hi < self.i0 + self.width
            && j_hi < self.j0 + self.height
    }

    /// Copies in every tile meeting the inclusive node range, which [`Window::holds`], that is
    /// not filled yet.
    #[inline(always)]
    fn ensure(
        &mut self,
        sampler: &PlanetSampler,
        lv: &Level,
        (i_lo, i_hi, j_lo, j_hi): (i32, i32, i32, i32),
        memo: &mut CarveMemo,
    ) {
        for tj in j_lo.div_euclid(TILE)..=j_hi.div_euclid(TILE) {
            for ti in i_lo.div_euclid(TILE)..=i_hi.div_euclid(TILE) {
                let k = ((tj - self.tj0) * self.tiles_w + (ti - self.ti0)) as usize;
                if !self.filled[k] {
                    self.fill_tile(sampler, lv, ti, tj, memo);
                    self.filled[k] = true;
                }
            }
        }
    }

    #[cold]
    fn fill_tile(
        &mut self,
        sampler: &PlanetSampler,
        lv: &Level,
        ti: i32,
        tj: i32,
        memo: &mut CarveMemo,
    ) {
        let tile = sampler.tile(
            lv,
            TileKey {
                level: lv.level,
                face: self.face,
                ti,
                tj,
            },
            memo,
        );
        let i_from = (ti * TILE).max(self.i0);
        let i_to = (ti * TILE + TILE - 1).min(self.i0 + self.width - 1);
        let j_to = (tj * TILE + TILE - 1).min(self.j0 + self.height - 1);
        for j in (tj * TILE).max(self.j0)..=j_to {
            let src = ((j - tj * TILE) * TILE + (i_from - ti * TILE)) as usize;
            let dst = ((j - self.j0) * self.width + (i_from - self.i0)) as usize;
            let len = (i_to - i_from + 1) as usize;
            self.nodes[dst..dst + len].copy_from_slice(&tile.heights[src..src + len]);
            self.rivers[dst..dst + len].copy_from_slice(&tile.rivers[src..src + len]);
        }
    }

    #[inline(always)]
    fn stencil(&self, i: i32, j: i32) -> NodeStencil {
        let w = self.width as usize;
        let base = (j - 1 - self.j0) as usize * w + (i - 1 - self.i0) as usize;
        let mut out = NodeStencil {
            heights: [0.0; 16],
            rivers: [0; 16],
        };
        for jj in 0..4 {
            let row = base + jj * w..base + jj * w + 4;
            out.heights[jj * 4..jj * 4 + 4].copy_from_slice(&self.nodes[row.clone()]);
            out.rivers[jj * 4..jj * 4 + 4].copy_from_slice(&self.rivers[row]);
        }
        out
    }

    /// Smallest and largest node and the largest neighbour differences along i and along j over
    /// the inclusive index range, which [`Window::holds`].
    fn range_stats(&self, i_lo: i32, i_hi: i32, j_lo: i32, j_hi: i32) -> (f64, f64, f64, f64) {
        let w = self.width as usize;
        let mut lo = f64::MAX;
        let mut hi = f64::MIN;
        let mut du = 0.0f64;
        let mut dv = 0.0f64;
        for j in j_lo..=j_hi {
            let row = (j - self.j0) as usize * w;
            let next = row + w;
            for i in i_lo..=i_hi {
                let k = row + (i - self.i0) as usize;
                let v = self.nodes[k];
                lo = lo.min(v);
                hi = hi.max(v);
                if i < i_hi {
                    du = du.max((self.nodes[k + 1] - v).abs());
                }
                if j < j_hi {
                    dv = dv.max((self.nodes[next + (i - self.i0) as usize] - v).abs());
                }
            }
        }
        (lo, hi, du, dv)
    }
}

/// Catmull-Rom weights and their derivatives at `t` in 0 to 1.
#[inline(always)]
fn catmull_rom_weights(t: f64) -> ([f64; 4], [f64; 4]) {
    let t2 = t * t;
    let t3 = t2 * t;
    (
        [
            0.5 * (-t3 + 2.0 * t2 - t),
            0.5 * (3.0 * t3 - 5.0 * t2 + 2.0),
            0.5 * (-3.0 * t3 + 4.0 * t2 + t),
            0.5 * (t3 - t2),
        ],
        [
            0.5 * (-3.0 * t2 + 4.0 * t - 1.0),
            0.5 * (9.0 * t2 - 10.0 * t),
            0.5 * (-9.0 * t2 + 8.0 * t + 1.0),
            0.5 * (3.0 * t2 - 2.0 * t),
        ],
    )
}

/// The Catmull-Rom interpolant of an atlas stencil (f32 nodes, row major) with weights `ws`
/// along i and `wt` along j, in f64.
#[inline(always)]
fn interpolate_stencil(nodes: &[f32; 16], ws: &[f64; 4], wt: &[f64; 4]) -> f64 {
    let mut h = 0.0;
    for jj in 0..4 {
        let r = &nodes[jj * 4..jj * 4 + 4];
        let row = ws[0] * f64::from(r[0])
            + ws[1] * f64::from(r[1])
            + ws[2] * f64::from(r[2])
            + ws[3] * f64::from(r[3]);
        h += wt[jj] * row;
    }
    h
}

/// Cell index and fraction of grid coordinate `g` (-1 to 1) on a grid of `cells` cells.
#[inline(always)]
fn atlas_cell(g: f64, cells: f64) -> (i32, f64) {
    let u = (g + 1.0) * 0.5 * cells;
    let i = (u.floor() as i32).clamp(0, cells as i32 - 1);
    (i, (u - f64::from(i)).clamp(0.0, 1.0))
}

/// Cubic smoothstep on 0 to 1.
#[inline(always)]
fn smoothstep(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Share of a river feature of `width_m` kept by a grid of `spacing_m`: none up to two
/// spacings (the rule D21 applies to octaves), all from four, linear between so a river whose
/// width crosses the threshold along its course shows no step.
#[inline(always)]
fn carve_strength(width_m: f64, spacing_m: f64) -> f64 {
    (width_m / (2.0 * spacing_m) - 1.0).clamp(0.0, 1.0)
}

/// A Catmull-Rom patch over 4 x 4 nodes (row `jj` holds nodes `i - 1 + ii`, `j - 1 + jj`) at
/// fractions `s` along i and `t` along j: the value first, the derivatives on demand.
struct Patch {
    nodes: [f64; 16],
    dws: [f64; 4],
    wt: [f64; 4],
    dwt: [f64; 4],
    /// `ws` applied to each row.
    rows: [f64; 4],
    h: f64,
}

impl Patch {
    #[inline(always)]
    fn new(nodes: [f64; 16], s: f64, t: f64) -> Self {
        let (ws, dws) = catmull_rom_weights(s);
        let (wt, dwt) = catmull_rom_weights(t);
        let mut rows = [0.0; 4];
        let mut h = 0.0;
        for jj in 0..4 {
            let r = &nodes[jj * 4..jj * 4 + 4];
            rows[jj] = ws[0] * r[0] + ws[1] * r[1] + ws[2] * r[2] + ws[3] * r[3];
            h += wt[jj] * rows[jj];
        }
        Self {
            nodes,
            dws,
            wt,
            dwt,
            rows,
            h,
        }
    }

    /// Derivatives per grid unit along i and along j.
    #[inline(always)]
    fn gradient(&self) -> (f64, f64) {
        let mut hs = 0.0;
        let mut ht = 0.0;
        for jj in 0..4 {
            let r = &self.nodes[jj * 4..jj * 4 + 4];
            let along =
                self.dws[0] * r[0] + self.dws[1] * r[1] + self.dws[2] * r[2] + self.dws[3] * r[3];
            hs += self.wt[jj] * along;
            ht += self.dwt[jj] * self.rows[jj];
        }
        (hs, ht)
    }
}

#[inline(always)]
fn length_sq(p: DVec3) -> f64 {
    p.x * p.x + p.y * p.y + p.z * p.z
}

/// Smallest and largest distance from the origin over the axis aligned box `lo` to `hi`.
fn radial_range(lo: DVec3, hi: DVec3) -> (f64, f64) {
    let nearest = DVec3::ZERO.clamp(lo, hi);
    let farthest = DVec3::new(
        lo.x.abs().max(hi.x.abs()),
        lo.y.abs().max(hi.y.abs()),
        lo.z.abs().max(hi.z.abs()),
    );
    (length_sq(nearest).sqrt(), length_sq(farthest).sqrt())
}

fn box_corners(lo: DVec3, hi: DVec3) -> [DVec3; 8] {
    std::array::from_fn(|c| {
        DVec3::new(
            if c & 1 == 0 { lo.x } else { hi.x },
            if c & 2 == 0 { lo.y } else { hi.y },
            if c & 4 == 0 { lo.z } else { hi.z },
        )
    })
}

#[inline(always)]
fn boxes_meet(a_lo: DVec3, a_hi: DVec3, b_lo: DVec3, b_hi: DVec3) -> bool {
    a_lo.x <= b_hi.x
        && a_lo.y <= b_hi.y
        && a_lo.z <= b_hi.z
        && a_hi.x >= b_lo.x
        && a_hi.y >= b_lo.y
        && a_hi.z >= b_lo.z
}

/// False only when no point of the box lies in `face`'s cone (`sign * p[major] >= |p[u]|` and
/// `>= |p[v]|`); conservative.
fn box_may_touch_face(face: CubeFace, lo: DVec3, hi: DVec3) -> bool {
    let (major, sign, u, v) = face_axes(face);
    let reach = if sign > 0.0 { hi[major] } else { -lo[major] };
    let min_abs = |a: f64, b: f64| {
        if a <= 0.0 && b >= 0.0 {
            0.0
        } else {
            a.abs().min(b.abs())
        }
    };
    reach > 0.0 && reach >= min_abs(lo[u], hi[u]) && reach >= min_abs(lo[v], hi[v])
}

/// The gnomonic coordinate ranges of a box's image on `face`, clamped to the face: `None` when a
/// corner lies behind the face's plane, `Some(None)` when the image misses the face.
#[allow(clippy::type_complexity)]
fn gnomonic_hull(face: CubeFace, corners: &[DVec3; 8]) -> Option<Option<(f64, f64, f64, f64)>> {
    let mut x_lo = f64::MAX;
    let mut x_hi = f64::MIN;
    let mut y_lo = f64::MAX;
    let mut y_hi = f64::MIN;
    for &c in corners {
        // The gnomonic projection maps segments to segments, so the box's image is the convex
        // hull of its corners' images when every corner is in front of the plane.
        let (x, y) = gnomonic_on(face, c)?;
        x_lo = x_lo.min(x);
        x_hi = x_hi.max(x);
        y_lo = y_lo.min(y);
        y_hi = y_hi.max(y);
    }
    if x_lo > 1.0 || x_hi < -1.0 || y_lo > 1.0 || y_hi < -1.0 {
        return Some(None);
    }
    Some(Some((
        x_lo.max(-1.0),
        x_hi.min(1.0),
        y_lo.max(-1.0),
        y_hi.min(1.0),
    )))
}

/// Footprint of a box on one face: node index ranges (inclusive) holding the 4 x 4 stencil of
/// every sample of the box that lies on the face, with the gnomonic coordinate ranges. The
/// ranges come from the box's corners, which are sample positions projected with the sample
/// arithmetic; a sample whose rounded projection still lands one node outside reads its stencil
/// through the cache (`stencil_from_cache`), which is exact, so no padding is needed.
#[derive(Debug, Clone, Copy)]
struct Footprint {
    i_lo: i32,
    i_hi: i32,
    j_lo: i32,
    j_hi: i32,
    x_lo: f64,
    x_hi: f64,
    y_lo: f64,
    y_hi: f64,
}

/// One river segment's centreline prepared for the nodes of a tile.
struct CarveSegment {
    line: Arc<Centreline>,
    river: u32,
    /// The pieces that can be nearest to a node of the query box and whose valley box reaches
    /// it, in increasing order: the nearest piece of any node there that lies in the valley is
    /// among them, so the carve is the same as over every piece.
    kept: [u8; MAX_PIECES],
    count: usize,
    /// Bounding box of those pieces' valley boxes (unit directions).
    lo: DVec3,
    hi: DVec3,
    /// Lowest water level of the segment, its cascade sills included, in metres.
    level_lo_m: f64,
    /// Largest varied half width of its valley, its channel shift and its deepest fill, in
    /// metres, for the reach of a node's carve.
    valley_half_m: f64,
    shift_m: f64,
    cap_m: f64,
}

impl CarveSegment {
    /// The segment's pieces whose valley box (the centreline's own: half the wider end's varied
    /// width times the valley factor plus the channel shift) meets the box of directions
    /// `query_lo` to `query_hi`, less those too far from the box's centre to be nearest to any
    /// node in it (a node within `rho` of the centre is nearer to the piece nearest the centre
    /// than to any piece farther from the centre by more than `2 rho`); `None` when no piece
    /// remains.
    fn new(
        line: Arc<Centreline>,
        query_lo: DVec3,
        query_hi: DVec3,
        bounds: SegmentBounds,
    ) -> Option<Self> {
        let centre = 0.5 * (query_lo + query_hi);
        let rho = 0.5 * (query_hi - query_lo).length();
        let mut candidate = [0u8; MAX_PIECES];
        let mut distance = [0.0f64; MAX_PIECES];
        let mut count = 0;
        let mut nearest = f64::MAX;
        for k in 0..line.pieces {
            if boxes_meet(line.box_lo[k], line.box_hi[k], query_lo, query_hi) {
                candidate[count] = k as u8;
                distance[count] = line.piece_distance(centre, k);
                nearest = nearest.min(distance[count]);
                count += 1;
            }
        }
        if count == 0 {
            return None;
        }
        let limit = nearest + 2.0 * rho + 2.0 * line.max_bulge + 1e-15;
        let mut kept = [0u8; MAX_PIECES];
        let mut kept_count = 0;
        let mut lo = DVec3::splat(f64::MAX);
        let mut hi = DVec3::splat(f64::MIN);
        for (&k, &d) in candidate[..count].iter().zip(&distance[..count]) {
            if d <= limit {
                kept[kept_count] = k;
                kept_count += 1;
                lo = lo.min(line.box_lo[usize::from(k)]);
                hi = hi.max(line.box_hi[usize::from(k)]);
            }
        }
        Some(Self {
            line,
            river: bounds.river,
            kept,
            count: kept_count,
            lo,
            hi,
            level_lo_m: bounds.level_lo_m,
            valley_half_m: bounds.valley_half_m,
            shift_m: bounds.shift_m,
            cap_m: bounds.cap_m,
        })
    }

    #[inline(always)]
    fn may_reach(&self, n: DVec3) -> bool {
        boxes_meet(self.lo, self.hi, n, n)
    }

    /// Squared chord distance (unit sphere) from `n` to the kept pieces of the centreline, the
    /// spline parameter of the nearest point and the side of the line `n` lies on
    /// ([`Centreline::nearest`]), or `None` when the nearest chord lies farther than the squared
    /// chord distance `limit_sq`.
    #[inline(always)]
    fn nearest_within(&self, n: DVec3, limit_sq: f64) -> Option<(f64, f64, f64)> {
        self.line
            .nearest_within(n, &self.kept[..self.count], limit_sq)
    }
}

/// Bounds of one segment's carve that a node reads before finding its distance to the curve.
#[derive(Debug, Clone, Copy)]
struct SegmentBounds {
    /// Index of the segment's river in the atlas, which the confluence join tells apart.
    river: u32,
    level_lo_m: f64,
    valley_half_m: f64,
    shift_m: f64,
    cap_m: f64,
}

impl PlanetSampler {
    /// A sampler for `seed` and `params` over `atlas` with the default tile cache capacity.
    /// `base_voxel_size_m` is the voxel size of level 0 in metres.
    pub fn new(
        seed: u64,
        params: &PlanetParams,
        base_voxel_size_m: f64,
        atlas: Arc<PlanetAtlas>,
    ) -> Self {
        Self::with_cache_capacity(
            seed,
            params,
            base_voxel_size_m,
            atlas,
            DEFAULT_CAPACITY_TILES,
        )
    }

    /// A sampler whose height cache holds at most `capacity_tiles` tiles of 4 x 4 nodes
    /// (208 bytes each: the heights, the ridge values of D54 and the river codes of D57); the
    /// default is 65,536 tiles (13 MiB). The capacity changes speed only.
    pub fn with_cache_capacity(
        seed: u64,
        params: &PlanetParams,
        base_voxel_size_m: f64,
        atlas: Arc<PlanetAtlas>,
        capacity_tiles: usize,
    ) -> Self {
        assert!(base_voxel_size_m > 0.0, "voxel size must be positive");
        debug_assert_eq!(
            atlas.key(),
            PlanetAtlas::cache_key(seed, params),
            "the atlas was built for another seed or planet"
        );
        let terrain = &params.terrain;
        let radius_m = params.radius_m();
        let noise = HeightNoise::new(seed, terrain, radius_m);
        let filter = ErosionFilter::new(seed, terrain, radius_m, atlas.cells_per_face());
        let guide_octaves = if filter.is_active() {
            noise
                .octaves_at_least(filter.wavelength_m())
                .min(MAX_GUIDE_OCTAVES)
        } else {
            0
        };
        let (lo, hi) = atlas.global_bounds_m();
        let (atlas_lo_m, atlas_hi_m) = (f64::from(lo), f64::from(hi));
        let span = atlas_lo_m.abs() + atlas_hi_m.abs();
        // The pyramid is f32: a few ulps of its largest magnitude, plus f64 rounding.
        let slack_m = 1e-9 * (radius_m + span) + 1e-6 * span + 1e-3;
        let moderate = MODERATE_SLOPE_SHARE * terrain.rock_slope;
        let river_shape = RiverShape::new(seed, params);
        let river_cells = widened_river_cells(&atlas, params, &river_shape);
        let river_phases = atlas
            .rivers()
            .iter()
            .map(|r| river_phases(&r.points, &river_shape))
            .collect();
        let river_falls = atlas
            .rivers()
            .iter()
            .map(|r| {
                (0..r.points.len().saturating_sub(1))
                    .map(|from| river_shape.may_fall(&r.points, from))
                    .collect()
            })
            .collect();
        // The noise a band bridges carries the erosion filter's offset (D54).
        let bridged_max_m = terrain.relief_noise_m + filter.reach_m() + (atlas_hi_m - atlas_lo_m);
        let rivers = river_levels(
            &atlas,
            params,
            &river_shape,
            base_voxel_size_m,
            bridged_max_m,
        );
        let lake_reach_m = atlas.lake_reach_m(terrain.lake_drop_m);
        let atlas_for_sdf = Arc::clone(&atlas);
        Self {
            seed,
            params: *params,
            base_voxel_size_m,
            radius_m,
            atlas,
            noise,
            filter,
            guide_octaves,
            cache: TileCache::new(capacity_tiles),
            atlas_lo_m,
            atlas_hi_m,
            slack_m,
            rock_depth_m: terrain.grass_depth_m.max(terrain.soil_depth_m),
            rock_slope: terrain.rock_slope,
            rock_slope_sq: terrain.rock_slope * terrain.rock_slope,
            moderate_slope: moderate,
            moderate_slope_sq: moderate * moderate,
            lapse_c_per_m: params.atlas.lapse_rate_c_per_km * 1e-3,
            shelf_depth_m: SHELF_DEPTH_SHARE * params.atlas.ocean_depth_m,
            rivers,
            river_shape,
            river_cells,
            lines: RwLock::default(),
            river_phases,
            river_falls,
            bridged_max_m,
            lake_reach_m,
            lake_nodes: atlas_for_sdf.lake_nodes(),
            sdf_landmarks: Self::sdf_landmark_ids(&atlas_for_sdf),
            falls: FallsIndex::of(&atlas_for_sdf),
        }
    }

    /// The escarpment fall on segment `from` of river `river`, if any (D68).
    pub(crate) fn falls_on(&self, river: u32, from: u32) -> Option<Landmark> {
        self.falls.get(river, from)
    }

    /// The river shape parameters and seeds the carve and the corridors share (D50).
    pub(crate) fn river_shape(&self) -> &RiverShape {
        &self.river_shape
    }

    /// True where the surface of `level` at body fixed `p` takes a river's bed or bar material
    /// (D57: rock, gravel, sand or mud from the river code of the level's node nearest to `p`),
    /// false on a cut bank or a straight bank, which keep the land cover, and away from rivers.
    pub(crate) fn river_bed_at(&self, level: u8, p: DVec3) -> bool {
        let lv = self.level(level);
        if !lv.rivers.carves {
            return false;
        }
        let at = self.locate(&lv, p);
        let mut carve = CarveMemo::default();
        let nodes = self.stencil_from_cache(&lv, at.face, at.i, at.j, &mut carve);
        nodes.river_near(at.s, at.t).material(false).is_some()
    }

    /// The meander phase at the start of segment `from` of river `river` (D50).
    pub(crate) fn river_phase(&self, river: u32, from: u32) -> f64 {
        self.river_phases[river as usize][from as usize]
    }

    /// Segments whose widened valley reaches cell `(i, j)` of `face` (cells of mip 0).
    pub(crate) fn rivers_near(&self, face: u8, i: i32, j: i32) -> &[RiverSegment] {
        let n = self.atlas.cells_per_face() as usize;
        let offsets = &self.river_cells.offsets;
        if i < 0 || j < 0 || i as usize >= n || j as usize >= n || offsets.len() < 2 {
            return &[];
        }
        let cell = (usize::from(face) * n + j as usize) * n + i as usize;
        &self.river_cells.segments[offsets[cell] as usize..offsets[cell + 1] as usize]
    }

    /// The river function of D52 at the unit direction `dir`: the water surface, the depth of the
    /// carved bed under it (negative on a bank, where the ground stands above the water), the
    /// depth averaged speed, the sideways distance from the river's centreline (positive to the
    /// left looking downstream) and the reach class, or `None` outside every river's valley.
    ///
    /// It follows the carve's own path at level 0: the atlas cell's segments, the nearest point
    /// on each C2 centreline curve, the nearest segment's profile and cross section, so
    /// `surface_m - depth_m` is the carve target of a 1 m grid (before the ground is cut to it).
    /// The cost is one cell lookup plus, per listed segment, a scan of up to 96 chords and about
    /// four curve evaluations; centrelines come from the shared cache.
    pub fn river_at(&self, dir: DVec3) -> Option<RiverSample> {
        let (face, x, y) = locate(dir);
        let cells = self.atlas.cells_per_face();
        let index =
            |g: f64| (grid_u(g, cells).floor() as i64).clamp(0, i64::from(cells) - 1) as i32;
        let n = dir.normalize();
        let mut best: Option<(f64, f64, f64, Centreline)> = None;
        for &s in self.rivers_near(face, index(x), index(y)) {
            let points = &self.atlas.rivers()[s.river as usize].points;
            let from = s.from as usize;
            let line = self.shared_centreline(s, points, from);
            let mut kept = [0u8; MAX_PIECES];
            for (k, slot) in kept.iter_mut().enumerate().take(line.pieces) {
                *slot = k as u8;
            }
            let (d_sq, u, side) = line.nearest(n, &kept[..line.pieces]);
            if best.as_ref().is_none_or(|b| d_sq < b.0) {
                best = Some((d_sq, u, side, *line));
            }
        }
        let (d_sq, u, side, line) = best?;
        let reach = line.profile_at(u);
        let across_m = side * d_sq.sqrt() * self.radius_m;
        let (section, d) = self.river_shape.cross_section(&reach, across_m);
        if d >= section.b {
            return None;
        }
        let channel = carve_strength(reach.nominal_width_m, self.level(0).spacing_m);
        let a = section.a;
        Some(RiverSample {
            surface_m: reach.level_m,
            depth_m: -section.target(d, channel),
            speed_m_s: speed_at(&reach, d / a),
            across_m,
            class: line.class_of(&reach),
            valley_share: d / section.b,
        })
    }

    /// The seed the world is generated from.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// The planet parameters the sampler was built with.
    pub fn params(&self) -> &PlanetParams {
        &self.params
    }

    /// Voxel size of level 0 in metres.
    pub fn base_voxel_size_m(&self) -> f64 {
        self.base_voxel_size_m
    }

    /// The planet atlas the node function reads (D32).
    pub fn atlas(&self) -> &Arc<PlanetAtlas> {
        &self.atlas
    }

    /// Level of standing water (the ocean or a lake) along `dir`, metres relative to the mean
    /// radius, or `None` where there is none (D33).
    pub fn water_level_m(&self, dir: DVec3) -> Option<f64> {
        let w = self.atlas.water_level_m(dir);
        (w > f64::from(PlanetAtlas::NO_WATER) * 0.5).then_some(w)
    }

    /// True when `key` may hold the surface (`classify` says `Surface`); the octree's shell test
    /// (D32), so keys the atlas bounds exclude are never requested.
    pub fn may_hold_surface(&self, key: ChunkKey) -> bool {
        self.classify(key) == ChunkClass::Surface
    }

    /// Planet mean radius in metres.
    pub fn radius_m(&self) -> f64 {
        self.radius_m
    }

    /// Estimate in metres of how far the surface of `level` can lie from the surface of the next
    /// finer level at the same place: octaves the coarse level drops count fully, kept octaves
    /// count by Catmull-Rom's error at their sampling density (half under four nodes per
    /// wavelength, a tenth under eight), the detail noise counts when the coarse level drops
    /// it and the fine one keeps it, and the river carve counts where the two levels keep
    /// different shares of a valley (D32). An engineering estimate rather than a proof; the game
    /// skips a transition slab on a face saturated at the distance clamp only while it stays
    /// under two voxels of the level (D26).
    pub fn level_gap_m(&self, level: u8) -> f64 {
        let Some(fine) = level.checked_sub(1) else {
            return 0.0;
        };
        let (coarse, fine) = (self.level(level), self.level(fine));
        let spacing = SPACING_MAX_OVER_MEAN * coarse.voxel_size_m;
        let weight = |nodes_per_wavelength: f64| {
            if nodes_per_wavelength < 2.0 {
                1.0
            } else if nodes_per_wavelength < 4.0 {
                0.5
            } else if nodes_per_wavelength < 8.0 {
                0.1
            } else {
                0.0
            }
        };
        let height = self.noise.weighted_octave_height_m(spacing, weight);
        let detail = if fine.detail && !coarse.detail {
            fine.detail_amplitude_m
        } else {
            0.0
        };
        // Where a level carves, a valley's band widens with the node's own noise (D52), which
        // differs between the levels by the octaves the coarse one drops: across the band the
        // faded height `n (1 - S(u))` with `u` falling as `|n|` grows moves by at most
        // `1 - S(u) + u S'(u) = 1 + 3 u^2 - 4 u^3 <= 1.25` times the noise's change. The erosion
        // filter's offset (D54) is part of that noise, so it is banded too.
        let banded = if coarse.rivers.carves { 1.25 } else { 1.0 };
        let filter = self.filter.gap_m(spacing, coarse.filter_octaves, weight);
        (height + filter) * banded + detail + coarse.rivers.gap_m
    }

    /// [`PlanetSampler::level_gap_m`] for one chunk: the level's estimate off the landmarks, and
    /// unbounded (`f64::INFINITY`) for a chunk of level 1 or coarser whose box meets a
    /// landmark's footprint or signed distance bounds widened by the level's stencil and mip
    /// reach. The level estimate covers the noise, the filter and the carve only; a landmark's
    /// height term (a wall, a needle narrower than the node spacing) and its signed distance term
    /// can move the surface between two levels by far more, so such chunks build every
    /// transition slab (D26, D68). The slab skip compares this value, never the level's, against
    /// two voxels. Landmarks are rare, so chunks off them keep the level's value at the cost of
    /// one bounds test per landmark.
    pub fn chunk_gap_m(&self, key: ChunkKey) -> f64 {
        if key.level > 0 && self.key_meets_landmark(key) {
            f64::INFINITY
        } else {
            self.level_gap_m(key.level)
        }
    }

    /// Inner and outer radius between which the surface lies at every level: outside the outer
    /// radius every sample of every level is outside the solid (positive distance), inside the
    /// inner radius every sample is inside. Margins: the atlas surface range (noise reach,
    /// carve and atlas overshoot included), the river floors, the coarse mip and node grid
    /// Catmull-Rom overshoot, the detail noise divided by the slope factor floor, quantisation
    /// (a distance within half a unit of zero is stored as outside, which can move the inner
    /// side by half a unit of the level over the slope factor floor) and floating point slack.
    /// Levels up to 13, the deepest `WorldConfig::lod_levels` allows, are covered.
    ///
    /// The saturated band (about four voxels on each side of the surface) is level dependent and
    /// enters [`PlanetSampler::classify`], which uses the key's level and its local bounds.
    pub fn shell_m(&self) -> (f64, f64) {
        (0..=MAX_LEVEL).fold((f64::MAX, f64::MIN), |(lo, hi), level| {
            let (a, b) = self.shell_at_m(level);
            (lo.min(a), hi.max(b))
        })
    }

    /// [`PlanetSampler::shell_m`] for one level.
    pub fn shell_at_m(&self, level: u8) -> (f64, f64) {
        let lv = self.level(level);
        let (h_lo, h_hi) = self.global_surface_bounds(&lv);
        let detail = lv.detail_amplitude_m / SLOPE_FACTOR_MIN;
        let quantisation = 0.5 * lv.unit_m / SLOPE_FACTOR_MIN;
        let inner = self.radius_m + h_lo - detail - quantisation - self.slack_m;
        let outer = self.radius_m + h_hi + detail + self.slack_m;
        (inner.max(0.0), outer)
    }

    /// Classifies a chunk from its bounds and the atlas surface bounds over its footprint (D32),
    /// widened by the saturated band of the key's level. `Air` and `Rock` are exact:
    /// [`PlanetSampler::fill_chunk`] would fill the chunk with `Voxel::AIR` or
    /// `Voxel::solid(Material::ROCK)` only. A `Surface` chunk may still turn out uniform.
    pub fn classify(&self, key: ChunkKey) -> ChunkClass {
        let lv = self.level(key.level);
        let min = key.world_sample(IVec3::NEG_ONE);
        let max = key.world_sample(IVec3::splat(N as i32 - 2));
        self.classify_box(&lv, min, max).0
    }

    /// Surface height above the mean radius in metres along `dir` (any nonzero length), at full
    /// detail and without the grid: the level 0 node function at `dir` with every octave, for
    /// the camera's altitude and spawning, not for chunks. The zero vector gives the mean
    /// radius (0).
    pub fn height_m(&self, dir: DVec3) -> f64 {
        let len_sq = length_sq(dir);
        if len_sq == 0.0 {
            return 0.0;
        }
        let unit = dir * (1.0 / len_sq.sqrt());
        let lv = self.level(0);
        let (face, x, y) = locate(unit);
        let gx = grid_from_gnomonic(x, map_inv_denominator(x));
        let gy = grid_from_gnomonic(y, map_inv_denominator(y));
        let mut memo = StencilMemo::new();
        let (elevation, scale, weights) = self.atlas_base(&lv, face, gx, gy, &mut memo);
        let lake = self.lake_node(face, gx, gy, &mut memo);
        let scale = scale * lake.as_ref().map_or(1.0, |l| self.lake_noise_share(l));
        let hydro = if self.filter.is_active() {
            self.atlas_hydro(face, gx, gy, &mut memo)
        } else {
            NodeHydro::NONE
        };
        let (noise, _) = self.shaped_lanes(
            [unit; LANES],
            self.noise.octave_count(),
            self.filter.octave_count(),
            [scale; LANES],
            [weights; LANES],
            &[hydro; LANES],
        );
        let noise = noise[0];
        let elevation = self.landmark_elevation(&lv, face, gx, gy, unit, elevation, noise);
        let (elevation, noise) = match &lake {
            Some(lake) => self.lake_bed(lake, elevation, noise),
            None => (elevation, noise),
        };
        if !lv.rivers.carves {
            return elevation + noise;
        }
        let n0 = self.atlas.cells_per_face();
        let (i, _) = atlas_cell(gx, f64::from(n0));
        let (j, _) = atlas_cell(gy, f64::from(n0));
        let mut segments: Vec<CarveSegment> = Vec::new();
        let mut memo = CarveMemo::default();
        self.gather_segments(
            &lv,
            &[(face, i, i, j, j)],
            unit,
            unit,
            &mut segments,
            &mut memo,
        );
        self.carve_node(&lv, &segments, unit, elevation, noise).0
    }

    /// Signed distance in metres (negative inside) and the solid's material at `p` (body fixed
    /// metres) as level `level` defines the field: exactly the value `fill_chunk` and `fill_block`
    /// store at a sample position of that level, before quantisation.
    pub fn sample(&self, p: DVec3, level: u8) -> (f64, Material) {
        let lv = self.level(level);
        let mut memo = ClimateMemo::new(2);
        let mut carve = CarveMemo::default();
        let mut e = self.evaluate(&lv, p, &mut |face, i, j| {
            self.stencil_from_cache(&lv, face, i, j, &mut carve)
        });
        let distance_m = if lv.detail {
            e.detail_scale = self.detail_scale(&e, &mut memo);
            e.base_m + self.detail_term(&e, p, self.noise.detail(p))
        } else {
            e.base_m
        };
        let (distance_m, in_sdf) = self.landmark_sdf(&lv, &e.point, p, distance_m);
        let depth_m = Self::depth_m(&lv, distance_m);
        (
            distance_m,
            self.landmark_or_terrain_material(&lv, &e, p, depth_m, in_sdf, &mut memo),
        )
    }

    /// Fills every sample of `chunk`, apron included, at the chunk's level. Bit identical to
    /// [`PlanetSampler::sample`] at every sample position, whatever the cache state or thread.
    pub fn fill_chunk(&self, chunk: &mut Chunk) {
        profiling::scope!("PlanetSampler::fill_chunk");
        let key = chunk.key();
        let lv = self.level(key.level);
        debug_assert_eq!(
            chunk.voxel_size_m(),
            lv.voxel_size_m,
            "chunk built for another base voxel size"
        );
        let min = key.world_sample(IVec3::NEG_ONE);
        self.fill_box(&lv, min, UVec3::splat(N), chunk.samples_mut());
    }

    /// Fills every sample of `block` (a transition slab, D22) at the block's level, bit identical
    /// to the fine chunk's samples at the same world sample indices.
    pub fn fill_block(&self, block: &mut SampleBlock) {
        profiling::scope!("PlanetSampler::fill_block");
        let lv = self.level(block.level());
        debug_assert_eq!(
            block.voxel_size_m(),
            lv.voxel_size_m,
            "block built for another base voxel size"
        );
        let (min, dims) = (block.min(), block.dims());
        self.fill_box(&lv, min, dims, block.voxels_mut());
    }

    /// Drops every cached height tile and river centreline (for cold cache measurements). Results
    /// do not change.
    pub fn clear_height_cache(&self) {
        self.cache.clear();
        self.lines
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    /// The ridge and crease value of the erosion filter (D54) along `dir` (any nonzero length)
    /// as the node grid of `level` holds it: the Catmull-Rom interpolant of the 16 nodes around
    /// the direction, clamped to -1 to 1. Positive on spurs and crests, negative in gullies and on
    /// valley floors, scaled by the atlas roughness share (pronounced in mountains, faint on
    /// plains), 0 where the level keeps no filter octave or the filter is off. A pure function of
    /// (level, direction) like the height, so chunks of a level agree on a shared vertex. It
    /// reads the height cache like the sample path's per sample stencils: 16 node lookups when
    /// the level's chunk around the direction was just filled, up to four tile computations when
    /// cold. Per vertex at mesh time it is affordable; per voxel sample it is not.
    pub fn ridge_at(&self, level: u8, dir: DVec3) -> f64 {
        let lv = self.level(level);
        if lv.filter_octaves == 0 || length_sq(dir) == 0.0 {
            return 0.0;
        }
        let at = self.locate(&lv, dir);
        let mut carve = CarveMemo::default();
        let mut nodes = [0.0f64; 16];
        let mut last: Option<(TileKey, Arc<Tile>)> = None;
        for jj in 0..4 {
            for ii in 0..4 {
                let (ni, nj) = (at.i - 1 + ii, at.j - 1 + jj);
                let key = Self::tile_key(&lv, at.face, ni, nj);
                let tile = match &last {
                    Some((k, t)) if *k == key => Arc::clone(t),
                    _ => {
                        let t = self.tile(&lv, key, &mut carve);
                        last = Some((key, Arc::clone(&t)));
                        t
                    }
                };
                nodes[(jj * 4 + ii) as usize] = f64::from(
                    tile.ridge[(nj.rem_euclid(TILE) * TILE + ni.rem_euclid(TILE)) as usize],
                );
            }
        }
        Patch::new(nodes, at.s, at.t).h.clamp(-1.0, 1.0)
    }

    /// Hit and miss counters of the shared height tile cache since the last clear.
    pub fn height_cache_stats(&self) -> HeightCacheStats {
        self.cache.stats()
    }

    fn level(&self, level: u8) -> Level {
        let voxel_size_m = ChunkKey::at_level(level, 0, 0, 0).voxel_size_m(self.base_voxel_size_m);
        let unit_m = voxel_size_m / f64::from(DISTANCE_UNITS_PER_VOXEL);
        let skip_m = f64::from(i8::MAX) * unit_m + unit_m;
        let cells = cells_per_edge(self.radius_m, voxel_size_m);
        let spacing_m = SPACING_MAX_OVER_MEAN * voxel_size_m;
        let detail = self.noise.detail_wavelength_m() >= 2.0 * voxel_size_m;
        // The coarsest mip whose cells are no larger than the node spacing, else mip 0.
        let mip = (0..self.atlas.mip_count())
            .rev()
            .find(|&m| self.atlas.mip_cells(m) as i32 >= cells)
            .unwrap_or(0);
        let n0 = f64::from(self.atlas.cells_per_face());
        let mip_cells = f64::from(self.atlas.mip_cells(mip));
        let cell0_rad = SPACING_MAX_OVER_MEAN * std::f64::consts::FRAC_PI_2 / n0;
        let mut reach_rad = STENCIL_REACH_SPACINGS * spacing_m / self.radius_m + cell0_rad;
        if mip > 0 {
            // A coarse patch reads coarse nodes up to two coarse cells away, and a node of mip
            // `j` averages mip 0 nodes up to `2^(j+1) - 1` cells beyond its own, at most two
            // coarse cells more.
            reach_rad += (4.0 * n0 / mip_cells + 1.0) * cell0_rad;
        }
        let rivers = self
            .rivers
            .get(usize::from(level))
            .copied()
            .unwrap_or_else(|| {
                river_level(
                    &self.atlas,
                    &self.params,
                    &self.river_shape,
                    spacing_m,
                    None,
                    self.bridged_max_m,
                )
            });
        Level {
            level,
            voxel_size_m,
            inv_voxel: 1.0 / voxel_size_m,
            unit_m,
            skip_m,
            coarse_skip_m: skip_m + unit_m,
            cells,
            half_cells: 0.5 * f64::from(cells),
            octaves: self.noise.octaves_at_least(2.0 * spacing_m),
            detail,
            detail_amplitude_m: if detail {
                self.noise.detail_amplitude_m()
            } else {
                0.0
            },
            material_shift_m: voxel_size_m - self.base_voxel_size_m,
            spacing_m,
            filter_octaves: self.filter.octaves_at_least(2.0 * spacing_m),
            mip,
            mip_cells,
            reach_rad,
            rivers,
        }
    }

    fn thresholds(&self, lv: &Level, h_lo: f64, h_hi: f64, slope_factor_min: f64) -> Thresholds {
        let margin = (lv.coarse_skip_m + lv.detail_amplitude_m) / slope_factor_min;
        // Every sample of the box is rock when its depth below the true surface, at least
        // `(R + h_lo - r) * slope_factor_min - detail amplitude - shift`, reaches the rock depth.
        let rock_margin = (self.rock_depth_m + lv.material_shift_m + lv.detail_amplitude_m)
            / slope_factor_min
            + lv.unit_m;
        Thresholds {
            air_m: self.radius_m + h_hi + margin + self.slack_m,
            rock_m: self.radius_m + h_lo - margin.max(rock_margin) - self.slack_m,
            slope_factor_min,
        }
    }

    /// Bounds of the interpolated height of every sample of a level from bounds `lo` to `hi` of
    /// its nodes: the node grid's Catmull-Rom overshoot.
    fn sample_bounds(&self, lo: f64, hi: f64) -> (f64, f64) {
        let overshoot = CATMULL_ROM_OVERSHOOT * (hi - lo);
        (lo - overshoot - self.slack_m, hi + overshoot + self.slack_m)
    }

    /// Node bounds of a level from pyramid bounds `lo` to `hi` (exact for mip 0 nodes only):
    /// unchanged at mip 0, widened by the coarse patch overshoot and the noise where the level
    /// reads a coarse mip.
    fn pyramid_node_bounds(&self, lv: &Level, lo: f64, hi: f64) -> (f64, f64) {
        let filter = self.filter_reach_m(lo, hi);
        if lv.mip == 0 {
            return (lo - filter, hi + filter);
        }
        let widen = COARSE_MIP_OVERSHOOT * (hi - lo)
            + self.params.terrain.relief_noise_m
            + filter
            + self.lake_reach_m;
        (lo - widen, hi + widen)
    }

    /// The most the erosion filter moves a node whose cell lies in a pyramid range `lo` to `hi`
    /// (D54): `2 A s`, `s` the roughness share. A pyramid range is at least `2 *
    /// PYRAMID_NOISE_REACH * relief_noise_m * s` wide for every cell it covers, which bounds `s`
    /// from the range alone; at most `2 A` (`s <= 1`), also for wider, non pyramid ranges.
    fn filter_reach_m(&self, lo: f64, hi: f64) -> f64 {
        let reach = self.filter.reach_m();
        let relief = self.noise.amplitude_m();
        if reach > 0.0 && relief > 0.0 {
            reach.min((hi - lo).max(0.0) * reach / (2.0 * PYRAMID_NOISE_REACH * relief))
        } else {
            reach
        }
    }

    /// Node bounds of a level that reads a coarse mip, from that mip's own nodes under the
    /// gnomonic range `x_lo` to `x_hi`, `y_lo` to `y_hi` of `face` (one cell either way), ghost
    /// nodes included: their range widened by the coarse patch overshoot, plus the shape noise
    /// (at most `relief_noise_m`: the roughness share is clamped to 1). `None` over more than
    /// [`MAX_COARSE_CELLS`] cells.
    fn coarse_node_bounds(
        &self,
        lv: &Level,
        face: CubeFace,
        (x_lo, x_hi, y_lo, y_hi): (f64, f64, f64, f64),
    ) -> Option<(f64, f64)> {
        let cells = lv.mip_cells as u32;
        let last = cells as i32 - 1;
        let cell = |g: f64| grid_u(g, cells).floor() as i32;
        let i_lo = (cell(x_lo) - 1).clamp(0, last);
        let i_hi = (cell(x_hi) + 1).clamp(0, last);
        let j_lo = (cell(y_lo) - 1).clamp(0, last);
        let j_hi = (cell(y_hi) + 1).clamp(0, last);
        if i64::from(i_hi - i_lo + 1) * i64::from(j_hi - j_lo + 1) > MAX_COARSE_CELLS {
            return None;
        }
        // A stencil holds the nodes `i - 1` to `i + 2`: every fourth cell and the last cover them.
        let steps = |lo: i32, hi: i32| (lo..=hi).step_by(4).chain(std::iter::once(hi));
        let mut lo = f32::MAX;
        let mut hi = f32::MIN;
        for j in steps(j_lo, j_hi) {
            for i in steps(i_lo, i_hi) {
                for v in self
                    .atlas
                    .stencil(AtlasChannel::Elevation, lv.mip, face, i, j)
                {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
        }
        let (lo, hi) = (f64::from(lo), f64::from(hi));
        let reach = CATMULL_ROM_OVERSHOOT * (hi - lo)
            + self.params.terrain.relief_noise_m
            + self.filter.reach_m()
            + self.lake_reach_m;
        Some((lo - reach, hi + reach))
    }

    /// Interpolated height bounds of every sample of a level anywhere on the planet.
    fn global_surface_bounds(&self, lv: &Level) -> (f64, f64) {
        let (lo, hi) =
            self.pyramid_node_bounds(lv, self.atlas_lo_m.min(lv.rivers.floor_m), self.atlas_hi_m);
        self.sample_bounds(lo, hi + lv.rivers.depth_m)
    }

    /// Interpolated height bounds of every sample of a level inside the box `lo` to `hi` (D32):
    /// the atlas surface pyramid over the atlas cells holding the box's directions widened by the
    /// stencil reach (the nodes the samples read, and the atlas nodes those read), on every face
    /// the widened box touches, lowered to the deepest river floor listed near those cells.
    fn surface_bounds(&self, lv: &Level, lo: DVec3, hi: DVec3) -> (f64, f64) {
        let (r_min, r_max) = radial_range(lo, hi);
        if r_min <= 0.5 * self.radius_m {
            return self.global_surface_bounds(lv);
        }
        // A node within angle `reach` of a sample at radius `r` lies within `r * reach` of it at
        // the sample's radius, so the widened box holds every node direction.
        let pad = DVec3::splat(r_max * lv.reach_rad);
        let (lo, hi) = (lo - pad, hi + pad);
        let corners = box_corners(lo, hi);
        let n0 = self.atlas.cells_per_face();
        let last = n0 as i32 - 1;
        let mut node_lo = f64::MAX;
        let mut node_hi = f64::MIN;
        let mut floor = f64::MAX;
        let mut raise = 0.0f64;
        for face in 0..6u8 {
            if !box_may_touch_face(face, lo, hi) {
                continue;
            }
            let Some(hull) = gnomonic_hull(face, &corners) else {
                return self.global_surface_bounds(lv);
            };
            let Some((x_lo, x_hi, y_lo, y_hi)) = hull else {
                continue;
            };
            let cell = |g: f64| grid_u(g, n0).floor() as i32;
            // One cell either way for the rounding of the projection.
            let i_lo = (cell(x_lo) - 1).clamp(0, last);
            let i_hi = (cell(x_hi) + 1).clamp(0, last);
            let j_lo = (cell(y_lo) - 1).clamp(0, last);
            let j_hi = (cell(y_hi) + 1).clamp(0, last);
            let coarse = if lv.mip > 0 {
                self.coarse_node_bounds(lv, face, (x_lo, x_hi, y_lo, y_hi))
            } else {
                None
            };
            let (a, b) = coarse.unwrap_or_else(|| {
                let (a, b) = self.atlas.bounds_over(face, i_lo, i_hi, j_lo, j_hi);
                self.pyramid_node_bounds(lv, f64::from(a), f64::from(b))
            });
            node_lo = node_lo.min(a);
            node_hi = node_hi.max(b);
            if lv.rivers.carves {
                // A node gathers the segments listed around its own cell (carve_tile).
                let (i_lo, i_hi) = ((i_lo - 1).max(0), (i_hi + 1).min(last));
                let (j_lo, j_hi) = ((j_lo - 1).max(0), (j_hi + 1).min(last));
                let count = i64::from(i_hi - i_lo + 1) * i64::from(j_hi - j_lo + 1);
                if count > MAX_RIVER_LIST_CELLS {
                    floor = floor.min(lv.rivers.floor_m);
                    raise = raise.max(lv.rivers.depth_m);
                } else {
                    for j in j_lo..=j_hi {
                        for i in i_lo..=i_hi {
                            for s in self.rivers_near(face, i, j) {
                                let (lowest, deepest) = self.segment_reach_m(s);
                                floor = floor.min(lowest);
                                raise = raise.max(deepest);
                            }
                        }
                    }
                }
            }
        }
        if node_lo > node_hi {
            return self.global_surface_bounds(lv);
        }
        self.sample_bounds(node_lo.min(floor), node_hi + raise)
    }

    /// The lowest a segment's carve reaches (its level less its depth at either end) and the most
    /// its banks raise the ground (its larger depth).
    fn segment_reach_m(&self, s: &RiverSegment) -> (f64, f64) {
        let points = &self.atlas.rivers()[s.river as usize].points;
        let (a, b) = (points[s.from as usize], points[s.from as usize + 1]);
        let falls = self.river_falls[s.river as usize][s.from as usize];
        let bound = |p: &RiverPoint| self.river_shape.depth_bound_m(f64::from(p.depth_m), falls);
        let mut floor = (f64::from(a.level_m) - bound(&a)).min(f64::from(b.level_m) - bound(&b));
        if let Some(lm) = self.falls_on(s.river, s.from) {
            // A fall spanning several segments lowers the level of the upper ones to its pools.
            floor = floor.min(falls::lowest_level_m(&lm) - bound(&a).max(bound(&b)));
        }
        (floor, bound(&a).max(bound(&b)))
    }

    /// The class of a box of samples and the interpolated height bounds it was decided from.
    fn classify_box(&self, lv: &Level, min: IVec3, max: IVec3) -> (ChunkClass, (f64, f64)) {
        let lo = min.as_dvec3() * lv.voxel_size_m;
        let hi = max.as_dvec3() * lv.voxel_size_m;
        let (r_min, r_max) = radial_range(lo, hi);
        let bounds = self.surface_bounds(lv, lo, hi);
        let t = self.thresholds(lv, bounds.0, bounds.1, SLOPE_FACTOR_MIN);
        let class = if r_min >= t.air_m {
            ChunkClass::Air
        } else if r_max <= t.rock_m {
            ChunkClass::Rock
        } else {
            ChunkClass::Surface
        };
        (class, bounds)
    }

    #[inline(always)]
    fn locate(&self, lv: &Level, p: DVec3) -> Located {
        let (face, major, pu, pv) = face_of(p);
        let inv_major = if major > 0.0 { 1.0 / major } else { 0.0 };
        Self::locate_on(lv, face, pu * inv_major, pv * inv_major)
    }

    /// Grid place of gnomonic coordinates `(x, y)` on `face`.
    #[inline(always)]
    fn locate_on(lv: &Level, face: CubeFace, x: f64, y: f64) -> Located {
        let inv_dx = map_inv_denominator(x);
        let inv_dy = map_inv_denominator(y);
        let gx = grid_from_gnomonic(x, inv_dx);
        let gy = grid_from_gnomonic(y, inv_dy);
        let u = (gx + 1.0) * lv.half_cells;
        let v = (gy + 1.0) * lv.half_cells;
        let i = (u.floor() as i32).clamp(0, lv.cells - 1);
        let j = (v.floor() as i32).clamp(0, lv.cells - 1);
        Located {
            face,
            x,
            y,
            inv_dx,
            inv_dy,
            gx,
            gy,
            i,
            j,
            s: u - f64::from(i),
            t: v - f64::from(j),
        }
    }

    /// The per sample kernel shared by every path: locate, interpolate, slope, base distance.
    #[inline(always)]
    fn evaluate(
        &self,
        lv: &Level,
        p: DVec3,
        stencil: &mut impl FnMut(CubeFace, i32, i32) -> NodeStencil,
    ) -> Evaluated {
        let at = self.locate(lv, p);
        self.evaluate_at(lv, p, &at, stencil)
    }

    #[inline(always)]
    fn evaluate_at(
        &self,
        lv: &Level,
        p: DVec3,
        at: &Located,
        stencil: &mut impl FnMut(CubeFace, i32, i32) -> NodeStencil,
    ) -> Evaluated {
        let nodes = stencil(at.face, at.i, at.j);
        let patch = Patch::new(nodes.heights, at.s, at.t);
        self.finish(lv, length_sq(p), at, &patch, nodes.river_near(at.s, at.t))
    }

    /// Slope, slope factor and distance from an interpolated patch.
    #[inline(always)]
    fn finish(
        &self,
        lv: &Level,
        r_sq: f64,
        at: &Located,
        patch: &Patch,
        river: RiverCode,
    ) -> Evaluated {
        let h_m = patch.h;
        let (hs, ht) = patch.gradient();
        let hx = hs * lv.half_cells * grid_derivative(at.inv_dx);
        let hy = ht * lv.half_cells * grid_derivative(at.inv_dy);
        let (x, y) = (at.x, at.y);
        // Squared gradient on the unit sphere through the inverse metric of the gnomonic chart,
        // `(1 + x^2 + y^2) [[1 + x^2, x y], [x y, 1 + y^2]]`, then per metre at the sample's
        // radius.
        let gradient_sq = (1.0 + x * x + y * y)
            * ((1.0 + x * x) * hx * hx + 2.0 * x * y * hx * hy + (1.0 + y * y) * hy * hy);
        let slope_sq = gradient_sq / r_sq.max(1.0);
        let slope_factor = (1.0 / (1.0 + slope_sq).sqrt()).max(SLOPE_FACTOR_MIN);
        let altitude_m = r_sq.sqrt() - self.radius_m;
        let n0 = f64::from(self.atlas.cells_per_face());
        let (ai, as_) = atlas_cell(at.gx, n0);
        let (aj, at_) = atlas_cell(at.gy, n0);
        Evaluated {
            h_m,
            slope_sq,
            base_m: (altitude_m - h_m) * slope_factor,
            point: AtlasPoint {
                face: at.face,
                i: ai,
                j: aj,
                s: as_,
                t: at_,
            },
            detail_scale: 1.0,
            river,
        }
    }

    /// The atlas values of one mip 0 cell that the materials and the detail amplitude read.
    fn climate_cell(&self, face: CubeFace, i: i32, j: i32) -> ClimateCell {
        const CORNERS: [usize; 4] = [5, 6, 9, 10];
        let read = |channel| self.atlas.stencil(channel, 0, face, i, j);
        let elevation = read(AtlasChannel::Elevation);
        let temperature = read(AtlasChannel::Temperature);
        let moisture = read(AtlasChannel::Moisture);
        let roughness = read(AtlasChannel::Roughness);
        let water = read(AtlasChannel::WaterLevel);
        let plains = self.params.terrain.plains_roughness;
        let corner = |k: usize| CORNERS[k];
        let lakes = LakeCell::read(&self.atlas, &self.lake_nodes, face, i, j);
        ClimateCell {
            face,
            i,
            j,
            sea_level_c: std::array::from_fn(|k| {
                f64::from(temperature[corner(k)])
                    + self.lapse_c_per_m * f64::from(elevation[corner(k)]).max(0.0)
            }),
            moisture: std::array::from_fn(|k| f64::from(moisture[corner(k)]).clamp(0.0, 1.0)),
            detail_scale: std::array::from_fn(|k| {
                if lakes.is_level(k) {
                    return 0.0;
                }
                plains + (1.0 - plains) * f64::from(roughness[corner(k)]).clamp(0.0, 1.0)
            }),
            water_m: CORNERS
                .iter()
                .map(|&c| f64::from(water[c]))
                .fold(f64::MIN, f64::max),
            ice_m: lakes.ice_m(),
            salt: lakes.salt(),
        }
    }

    /// The detail noise's share of its full amplitude at a sample: the atlas share at its point
    /// times the slope scale, from `DETAIL_FLAT_SHARE` on gentle ground to 1 on steep rock (D49).
    #[inline(always)]
    fn detail_scale(&self, e: &Evaluated, memo: &mut ClimateMemo) -> f64 {
        let cell = memo.cell(self, &e.point);
        let atlas = dot4(&e.point.weights(), &cell.detail_scale);
        let span = self.rock_slope - self.moderate_slope;
        let t = if span > 0.0 {
            ((e.slope_sq.sqrt() - self.moderate_slope) / span).clamp(0.0, 1.0)
        } else {
            f64::from(u8::from(e.slope_sq > self.rock_slope_sq))
        };
        atlas * (DETAIL_FLAT_SHARE + (1.0 - DETAIL_FLAT_SHARE) * (t * t * (3.0 - 2.0 * t)))
    }

    /// The detail noise value `detail` at `p` scaled to the sample: by the slope scaled atlas
    /// share, and on steep rock by the strata multiplier. Never larger in magnitude than
    /// `detail * e.detail_scale`, so the amplitude bounds hold.
    #[inline(always)]
    fn detail_term(&self, e: &Evaluated, p: DVec3, detail: f64) -> f64 {
        let v = detail * e.detail_scale;
        let period = self.params.terrain.strata_m;
        if period > 0.0 && e.slope_sq > self.rock_slope_sq {
            v * self.strata_multiplier(length_sq(p).sqrt(), period)
        } else {
            v
        }
    }

    /// `STRATA_FLOOR + (1 - STRATA_FLOOR) * strata(r)` where `strata` is a smooth periodic wave
    /// of the radial height (1 at the ledges, 0 half a period between), built from a triangle
    /// wave and a smoothstep because the cosine is platform dependent (D13).
    #[inline(always)]
    fn strata_multiplier(&self, r: f64, period_m: f64) -> f64 {
        let f = r / period_m;
        let t = ((f - f.floor()) * 2.0 - 1.0).abs();
        STRATA_FLOOR + (1.0 - STRATA_FLOOR) * (t * t * (3.0 - 2.0 * t))
    }

    /// Depth below the true surface at which the material layers are read: the signed distance
    /// (detail noise included) negated, less the level's shift.
    #[inline(always)]
    fn depth_m(lv: &Level, distance_m: f64) -> f64 {
        -distance_m - lv.material_shift_m
    }

    /// Material of a solid sample `depth_m` below the true surface: the surface layer down to
    /// `grass_depth_m`, soil down to `soil_depth_m`, rock below.
    #[inline(always)]
    fn material(
        &self,
        lv: &Level,
        e: &Evaluated,
        p: DVec3,
        depth_m: f64,
        memo: &mut ClimateMemo,
    ) -> Material {
        let t = &self.params.terrain;
        if depth_m < t.grass_depth_m {
            self.surface_material(lv, e, p, memo)
        } else if depth_m < t.soil_depth_m {
            Material::SOIL
        } else {
            Material::ROCK
        }
    }

    /// The surface layer from the atlas climate at the sample and the surface's height and slope
    /// (D34): under standing water sand, then mud, then basalt by the water's depth (frozen
    /// shallows are ice); rock on slopes over `rock_slope` everywhere; a river's bed and bank
    /// material by reach class where the nearest node's river code has one (D57,
    /// [`RiverCode::material`]); snow where the temperature at the surface's height is under the
    /// snow temperature; sand within `beach_height_m` above standing water; otherwise the biome
    /// of the interpolated climate.
    fn surface_material(
        &self,
        _lv: &Level,
        e: &Evaluated,
        p: DVec3,
        memo: &mut ClimateMemo,
    ) -> Material {
        let t = &self.params.terrain;
        let snow_c = self.params.atlas.snow_temperature_c;
        let climate = self.climate_of(&e.point, memo);
        let h = e.h_m;
        let steep = e.slope_sq > self.rock_slope_sq;
        let sea_level_c = climate.sea_level_c();
        let water = climate.water_m();
        if let Some(level) = water
            && h < level
        {
            let depth = level - h;
            return if steep {
                Material::ROCK
            } else if depth < t.beach_height_m {
                if sea_level_c - self.lapse_c_per_m * level.max(0.0) < snow_c {
                    Material::ICE
                } else {
                    Material::SAND
                }
            } else if depth < self.shelf_depth_m {
                Material::MUD
            } else {
                Material::BASALT
            };
        }
        if steep {
            return Material::ROCK;
        }
        if let Some(floor) = self.lake_floor_material(&climate, p, h, 0.0) {
            return floor;
        }
        let lift_c = self.lapse_c_per_m * h.max(0.0);
        let temperature = sea_level_c - lift_c;
        if let Some(bed) = e.river.material(temperature < snow_c) {
            return bed;
        }
        if temperature < snow_c {
            return Material::SNOW;
        }
        if let Some(level) = water
            && h < level + self.beach_height_m(level)
        {
            return Material::SAND;
        }
        let moderate = e.slope_sq > self.moderate_slope_sq;
        // Soil, rock and gravel patches are blended weights of the vertex slots (D49 amended by
        // D58, `ground.rs`), not voxel materials.
        land_surface_material(
            land_biome(temperature, lift_c, climate.moisture(), snow_c),
            moderate,
        )
    }

    /// The climate of the mip 0 cell holding an atlas point, with the point's bilinear weights.
    #[inline(always)]
    pub(crate) fn climate_of(&self, point: &AtlasPoint, memo: &mut ClimateMemo) -> Climate {
        Climate {
            cell: *memo.cell(self, point),
            weights: point.weights(),
        }
    }

    /// The atlas climate at a body fixed position `p` (metres, nonzero) exactly as a sample at
    /// `p` reads it: the face and gnomonic coordinates of [`PlanetSampler::locate`] and the grid
    /// coordinates of [`PlanetSampler::locate_on`] (neither depends on the level), then the mip 0
    /// cell and its bilinear weights of [`PlanetSampler::finish`]. The biome blend (D45) reads it
    /// at vertex positions.
    #[inline(always)]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn climate_at(&self, p: DVec3, memo: &mut ClimateMemo) -> Climate {
        self.climate_of(&self.atlas_point_at(p), memo)
    }

    /// The mip 0 atlas cell and bilinear fractions of body fixed `p` (see `climate_at`).
    #[inline(always)]
    pub(crate) fn atlas_point_at(&self, p: DVec3) -> AtlasPoint {
        let (face, major, pu, pv) = face_of(p);
        let inv_major = if major > 0.0 { 1.0 / major } else { 0.0 };
        let (x, y) = (pu * inv_major, pv * inv_major);
        let n0 = f64::from(self.atlas.cells_per_face());
        let (i, s) = atlas_cell(grid_from_gnomonic(x, map_inv_denominator(x)), n0);
        let (j, t) = atlas_cell(grid_from_gnomonic(y, map_inv_denominator(y)), n0);
        AtlasPoint { face, i, j, s, t }
    }

    /// Bounds of the climate [`PlanetSampler::climate_at`] gives anywhere in the axis aligned
    /// box `lo` to `hi` (body fixed metres), from the corners of every mip 0 cell the box's
    /// directions reach: the bilinear weights keep each value within its cell's corners (up to
    /// rounding, which the caller allows for). The gnomonic projection of a point of the box lies
    /// in the hull of the corners' projections up to a few ulps of the coordinate, which
    /// [`CLIMATE_HULL_PAD`] covers. `None` when the box comes within half the radius of the
    /// centre, a corner lies behind the plane of a face the box may touch, or a face's cell range
    /// exceeds [`MAX_CLIMATE_BOUND_CELLS`]; any climate is then possible.
    pub(crate) fn climate_bounds(
        &self,
        lo: DVec3,
        hi: DVec3,
        memo: &mut ClimateMemo,
    ) -> Option<ClimateBounds> {
        let (r_min, r_max) = radial_range(lo, hi);
        if r_min <= 0.5 * self.radius_m {
            return None;
        }
        let corners = box_corners(lo, hi);
        let n0 = self.atlas.cells_per_face();
        let last = n0 as i32 - 1;
        let mut out = ClimateBounds {
            radius_m: (r_min, r_max),
            sea_level_c: (f64::MAX, f64::MIN),
            moisture: (f64::MAX, f64::MIN),
        };
        for face in 0..6u8 {
            if !box_may_touch_face(face, lo, hi) {
                continue;
            }
            let Some((x_lo, x_hi, y_lo, y_hi)) = gnomonic_hull(face, &corners)? else {
                continue;
            };
            let cell = |g: f64| (grid_u(g, n0).floor() as i32).clamp(0, last);
            let i_lo = cell(x_lo - CLIMATE_HULL_PAD);
            let i_hi = cell(x_hi + CLIMATE_HULL_PAD);
            let j_lo = cell(y_lo - CLIMATE_HULL_PAD);
            let j_hi = cell(y_hi + CLIMATE_HULL_PAD);
            if i64::from(i_hi - i_lo + 1) * i64::from(j_hi - j_lo + 1) > MAX_CLIMATE_BOUND_CELLS {
                return None;
            }
            for j in j_lo..=j_hi {
                for i in i_lo..=i_hi {
                    let point = AtlasPoint {
                        face,
                        i,
                        j,
                        s: 0.0,
                        t: 0.0,
                    };
                    let c = memo.cell(self, &point);
                    for k in 0..4 {
                        let (t, m) = (c.sea_level_c[k], c.moisture[k]);
                        out.sea_level_c = (out.sea_level_c.0.min(t), out.sea_level_c.1.max(t));
                        out.moisture = (out.moisture.0.min(m), out.moisture.1.max(m));
                    }
                }
            }
        }
        (out.sea_level_c.0 <= out.sea_level_c.1).then_some(out)
    }

    /// Temperature fall per metre of height above the sea level.
    pub(crate) fn lapse_c_per_m(&self) -> f64 {
        self.lapse_c_per_m
    }

    /// Slope over which a surface is rock (`rock_slope`).
    pub(crate) fn rock_slope(&self) -> f64 {
        self.rock_slope
    }

    /// The patch noise at four body fixed positions in one kernel call (D49, D58).
    pub(crate) fn patch_noise_lanes(&self, ps: [DVec3; LANES]) -> [f64; LANES] {
        self.noise.patch_lanes(ps)
    }

    /// Rise over run above which the surface layer counts a slope as moderate (D34).
    pub(crate) fn moderate_slope(&self) -> f64 {
        self.moderate_slope
    }

    pub(crate) fn moderate_slope_sq(&self) -> f64 {
        self.moderate_slope_sq
    }

    /// The level whose height grid the ground cover of a level `level` vertex reads its smoothed
    /// slope and convexity from (D58, D63): the level whose voxels are nearest
    /// `exposure_crest_m` in a ratio, or `level` itself where that is coarser, so the grid never
    /// undersamples the vertices. A function of the two levels alone, so every chunk holding a
    /// vertex at that level reads the same grid.
    pub(crate) fn crest_level(&self, level: u8) -> u8 {
        let target = self.params.terrain.exposure_crest_m;
        let mut crest = 0u8;
        let mut size = self.base_voxel_size_m;
        while crest < MAX_CREST_LEVEL && size * std::f64::consts::SQRT_2 < target {
            crest += 1;
            size *= 2.0;
        }
        crest.max(level)
    }

    /// An empty [`CrestGrid`] of level `level`'s height grid.
    pub(crate) fn crest_grid(&self, level: u8) -> CrestGrid {
        CrestGrid {
            lv: self.level(level),
            carve: CarveMemo::default(),
            slots: vec![None; CREST_SLOTS],
            last: None,
        }
    }

    /// The smoothed shape of the ground at body fixed `p` on `grid`'s height grid (D58, D63):
    /// the slope of the grid's Catmull-Rom surface and the convexity, the bilinear blend over
    /// the four nodes around `p` of each node's mean fall to its four neighbours, over the node
    /// spacing. A pure function of `p` and the grid's level: the nodes are the sample path's
    /// (ghost nodes included), so a vertex shared by two chunks reads the same values.
    pub(crate) fn crest_at(&self, grid: &mut CrestGrid, p: DVec3) -> Crest {
        let at = self.locate(&grid.lv, p);
        let (nodes, ridge) = grid.stencil(self, at.face, at.i, at.j);
        let patch = Patch::new(nodes, at.s, at.t);
        let slope_sq = self
            .finish(&grid.lv, length_sq(p), &at, &patch, RiverCode::NONE)
            .slope_sq;
        let node = |ii: usize, jj: usize| nodes[jj * 4 + ii];
        let fall = |ii: usize, jj: usize| {
            node(ii, jj)
                - 0.25 * (node(ii - 1, jj) + node(ii + 1, jj) + node(ii, jj - 1) + node(ii, jj + 1))
        };
        let (s, t) = (at.s, at.t);
        let convexity_m = (1.0 - s) * (1.0 - t) * fall(1, 1)
            + s * (1.0 - t) * fall(2, 1)
            + (1.0 - s) * t * fall(1, 2)
            + s * t * fall(2, 2);
        let ridge = (1.0 - s) * (1.0 - t) * f64::from(ridge[0])
            + s * (1.0 - t) * f64::from(ridge[1])
            + (1.0 - s) * t * f64::from(ridge[2])
            + s * t * f64::from(ridge[3]);
        Crest {
            slope: slope_sq.sqrt(),
            convexity: convexity_m / grid.lv.voxel_size_m,
            ridge,
        }
    }

    /// The height of `grid`'s Catmull-Rom surface along `dir` (any nonzero length) and the
    /// erosion filter's ridge value there (D54), bilinear over the cell's four nodes: what a
    /// vertex of the grid's level stands on, for the planet surface map (M4.8 A).
    pub(crate) fn grid_surface_at(&self, grid: &mut CrestGrid, dir: DVec3) -> (f64, f64) {
        let at = self.locate(&grid.lv, dir);
        let (nodes, ridge) = grid.stencil(self, at.face, at.i, at.j);
        let (s, t) = (at.s, at.t);
        let ridge = (1.0 - s) * (1.0 - t) * f64::from(ridge[0])
            + s * (1.0 - t) * f64::from(ridge[1])
            + (1.0 - s) * t * f64::from(ridge[2])
            + s * t * f64::from(ridge[3]);
        (Patch::new(nodes, s, t).h, ridge)
    }

    /// The surface layer (D34) of a surface at body fixed `p`, `h_m` above the mean radius with
    /// slope `slope` (rise over run), by the rule the sample path applies, without a river code:
    /// for the planet surface map (M4.8 A).
    pub(crate) fn surface_material_of(
        &self,
        grid: &CrestGrid,
        p: DVec3,
        h_m: f64,
        slope: f64,
        memo: &mut ClimateMemo,
    ) -> Material {
        let e = Evaluated {
            h_m,
            slope_sq: slope * slope,
            base_m: 0.0,
            point: self.atlas_point_at(p),
            detail_scale: 1.0,
            river: RiverCode::NONE,
        };
        self.surface_material(&grid.lv, &e, p, memo)
    }

    /// The level of the node grid the ground cover of a level `level` vertex reads its river
    /// samples from (D58): `RIVER_GRID_LEVEL_STEP` levels coarser, so a chunk asks the river
    /// function at a few dozen nodes; `None` over `RIVER_HOOK_MAX_LEVEL`, where a bank strip is
    /// narrower than the vertex spacing and the grid's nodes would ask the river function about
    /// more segments than the shared centreline cache holds (the carve's fills would rebuild
    /// theirs).
    pub(crate) fn river_grid_level(level: u8) -> Option<u8> {
        (level <= RIVER_HOOK_MAX_LEVEL).then(|| level.saturating_add(RIVER_GRID_LEVEL_STEP))
    }

    /// An empty [`RiverGrid`] of level `level`'s node grid.
    pub(crate) fn river_grid(&self, level: u8) -> RiverGrid {
        RiverGrid {
            lv: self.level(level),
            slots: vec![None; RIVER_GRID_SLOTS],
        }
    }

    /// The river function at body fixed `p` interpolated from `grid`'s nodes around it (D58):
    /// the water surface, depth and speed from the nodes inside a valley, each weighted by its
    /// bilinear weight over their sum, and the valley share with 1 for the nodes outside every
    /// valley, so the share reaches 1 (and a bank effect fades out) wherever the nodes inside a
    /// valley lose their weight; the other fields from the heaviest node inside a valley. `None`
    /// where no node around `p` lies in a valley. A pure function of `p` and the grid's level.
    pub(crate) fn river_near(&self, grid: &mut RiverGrid, p: DVec3) -> Option<RiverSample> {
        let at = self.locate(&grid.lv, p);
        let (s, t) = (at.s, at.t);
        let weights = [(1.0 - s) * (1.0 - t), s * (1.0 - t), (1.0 - s) * t, s * t];
        let corners = [(0, 0), (1, 0), (0, 1), (1, 1)];
        let (mut total, mut surface, mut depth, mut speed, mut share) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let mut heaviest: Option<(f64, RiverSample)> = None;
        for (w, (di, dj)) in weights.into_iter().zip(corners) {
            match grid.node(self, at.face, at.i + di, at.j + dj) {
                Some(sample) => {
                    total += w;
                    surface += w * sample.surface_m;
                    depth += w * sample.depth_m;
                    speed += w * sample.speed_m_s;
                    share += w * sample.valley_share;
                    if heaviest.is_none_or(|(h, _)| w > h) {
                        heaviest = Some((w, sample));
                    }
                }
                None => share += w,
            }
        }
        let (_, sample) = heaviest?;
        if total <= 0.0 {
            return None;
        }
        Some(RiverSample {
            surface_m: surface / total,
            depth_m: depth / total,
            speed_m_s: speed / total,
            valley_share: share,
            ..sample
        })
    }

    /// Whether `river_at(dir)` can give a sample: false when the unit direction `dir` lies
    /// outside the valley box of every segment listed in its atlas cell (the box
    /// `gather_segments` keeps a segment by: the chord between the segment's ends widened by the
    /// valley reach, the meander offset and the spline's bulge), where every listed segment's
    /// valley misses it and `river_at` gives `None`. A few multiplies per listed segment.
    pub(crate) fn river_may_answer(&self, dir: DVec3) -> bool {
        let (face, x, y) = locate(dir);
        let cells = self.atlas.cells_per_face();
        let index =
            |g: f64| (grid_u(g, cells).floor() as i64).clamp(0, i64::from(cells) - 1) as i32;
        let n = dir.normalize();
        let shape = &self.river_shape;
        self.rivers_near(face, index(x), index(y)).iter().any(|s| {
            let points = &self.atlas.rivers()[s.river as usize].points;
            let from = s.from as usize;
            let widest = f64::from(points[from].width_m.max(points[from + 1].width_m));
            let reach_rad = shape.reach_m(widest) / self.radius_m;
            let offset_rad = shape.offset_max_m(widest) / self.radius_m;
            let c = controls(points, from);
            let bulge = 0.15 * ((c[0] - c[1]).length() + (c[3] - c[2]).length())
                + 0.125 * length_sq(c[2] - c[1])
                + 1e-12;
            let pad = DVec3::splat(reach_rad + offset_rad + bulge);
            boxes_meet(c[1].min(c[2]) - pad, c[1].max(c[2]) + pad, n, n)
        })
    }

    /// Elevation (Catmull-Rom of the level's elevation mip) and the shape noise's amplitude share
    /// `mix(plains_roughness, 1, roughness)` (Catmull-Rom of the roughness clamped to 0 to 1) at
    /// grid coordinates `(gx, gy)` of `face`. On a cube edge both interpolants read only the
    /// shared edge nodes, so a node's value does not depend on the face it is looked up on.
    /// The roughness overshoots its 16 nodes by at most 9/32 of their range (and stays at least
    /// 0), so the shape noise stays within `(1 + 9/32) * relief_noise_m * mix(plains_roughness,
    /// 1, r)`, `r` the stencil's largest roughness: the atlas pyramid's noise reach must cover
    /// that (D32, checked by `atlas_bounds_hold_the_node_function`). Every shape of D48 stays
    /// within -1 to 1, so the bound holds for any blend.
    ///
    /// The third value is the blend of the shape noise (D48), from the hardness, the roughness
    /// `r` and the moisture interpolated the same way (clamped to 0 to 1): `ridge = ridge_share *
    /// hardness * r`, `terrace = terrace_share * smoothstep((hardness * 4 r (1 - r) * dryness -
    /// TERRACE_ENGAGE_FROM) / (TERRACE_ENGAGE_FULL - TERRACE_ENGAGE_FROM))` with `dryness =
    /// clamp((0.35 - moisture) / 0.35, 0, 1)`, the pair scaled down where it would exceed
    /// `max(ridge_share, terrace_share)`, and the rest smooth. So no weight leaves 0 to 1, their
    /// sum stays under the larger share (the premise of `HeightNoise::blend_slope`), and all are
    /// continuous in the atlas channels.
    #[inline(always)]
    fn atlas_base(
        &self,
        lv: &Level,
        face: CubeFace,
        gx: f64,
        gy: f64,
        memo: &mut StencilMemo,
    ) -> (f64, f64, ShapeWeights) {
        let (ei, es) = atlas_cell(gx, lv.mip_cells);
        let (ej, et) = atlas_cell(gy, lv.mip_cells);
        let n0 = f64::from(self.atlas.cells_per_face());
        let (ri, rs) = atlas_cell(gx, n0);
        let (rj, rt) = atlas_cell(gy, n0);
        let (ws, _) = catmull_rom_weights(es);
        let (wt, _) = catmull_rom_weights(et);
        let elevation = memo.elevation(&self.atlas, lv.mip, face, ei, ej);
        let elevation_m = interpolate_stencil(elevation, &ws, &wt);
        let (ws, wt) = if lv.mip == 0 {
            (ws, wt)
        } else {
            (catmull_rom_weights(rs).0, catmull_rom_weights(rt).0)
        };
        let roughness = memo.roughness(&self.atlas, face, ri, rj);
        let r = interpolate_stencil(roughness, &ws, &wt).clamp(0.0, 1.0);
        let hardness = memo.hardness(&self.atlas, face, ri, rj);
        let h = interpolate_stencil(hardness, &ws, &wt).clamp(0.0, 1.0);
        let moisture = memo.moisture(&self.atlas, face, ri, rj);
        let m = interpolate_stencil(moisture, &ws, &wt).clamp(0.0, 1.0);
        let t = &self.params.terrain;
        let dryness = ((DRY_MOISTURE - m) / DRY_MOISTURE).clamp(0.0, 1.0);
        // Hard dry ground with middling roughness: the flattest lowland has too little relief
        // for benches to read and the roughest belongs to the ridges, so the selector peaks at
        // roughness 0.5 (plateaus and desert foothills) and vanishes at both ends.
        let terrace_ground = h * 4.0 * r * (1.0 - r) * dryness;
        let ridge = t.ridge_share * h * r;
        let terrace = t.terrace_share
            * smoothstep(
                (terrace_ground - TERRACE_ENGAGE_FROM)
                    / (TERRACE_ENGAGE_FULL - TERRACE_ENGAGE_FROM),
            );
        // The level gap bound of `HeightNoise::blend_slope` assumes the two weights sum to at
        // most the larger share; where both engage the pair is scaled down to it (continuous).
        let cap = t.ridge_share.max(t.terrace_share);
        let sum = ridge + terrace;
        let scale = if sum > cap { cap / sum } else { 1.0 };
        let weights = ShapeWeights::new(ridge * scale, terrace * scale);
        (
            elevation_m,
            t.plains_roughness + (1.0 - t.plains_roughness) * r,
            weights,
        )
    }

    /// The atlas hydrology one node of the erosion filter reads (D54): the flow direction (its
    /// three components), the slope, the HAND and the log drainage area as Catmull-Rom
    /// interpolants of their mip 0 stencils (C1, and the same at every level), the flow times
    /// the slope the downhill vector.
    #[inline(always)]
    fn atlas_hydro(&self, face: CubeFace, gx: f64, gy: f64, memo: &mut StencilMemo) -> NodeHydro {
        let n0 = f64::from(self.atlas.cells_per_face());
        let (i, s) = atlas_cell(gx, n0);
        let (j, t) = atlas_cell(gy, n0);
        let (ws, _) = catmull_rom_weights(s);
        let (wt, _) = catmull_rom_weights(t);
        let (h, drainage) = memo.hydro(&self.atlas, face, i, j);
        if drainage {
            // Every HAND node of the stencil is 0, so the interpolant is exactly 0: the node lies
            // on the drainage, where the filter has no mask and the fade target -1 whatever the
            // flow (D54).
            return NodeHydro::NONE;
        }
        let flow = DVec3::new(
            interpolate_stencil(&h[0], &ws, &wt),
            interpolate_stencil(&h[1], &ws, &wt),
            interpolate_stencil(&h[2], &ws, &wt),
        );
        let slope = interpolate_stencil(&h[3], &ws, &wt).max(0.0);
        NodeHydro {
            downhill: flow * slope,
            hand_m: interpolate_stencil(&h[4], &ws, &wt).max(0.0),
            log_area: interpolate_stencil(&h[5], &ws, &wt),
        }
    }

    /// The shape noise and the erosion filter of one lane group of nodes (D48, D54): per lane
    /// the noise term in metres (the shaped value times the roughness share `scale`, plus the
    /// filter's offset) and the ridge value (the filter's place times the share). The filter
    /// steers by the atlas downhill vector and the gradient of the guide octaves, both projected
    /// on the tangent plane. Lanes are independent. With no filter octave at the level, or no
    /// lane above the drainage with a share, the noise is the shape noise of the value kernels
    /// alone (a lane on the drainage has no mask and the fade target -1).
    #[inline]
    fn shaped_lanes(
        &self,
        dirs: [DVec3; LANES],
        noise_octaves: usize,
        filter_octaves: usize,
        scale: [f64; LANES],
        shapes: [ShapeWeights; LANES],
        hydro: &[NodeHydro; LANES],
    ) -> ([f64; LANES], [f32; LANES]) {
        let engaged =
            filter_octaves > 0 && (0..LANES).any(|l| hydro[l].hand_m > 0.0 && scale[l] > 0.0);
        if !engaged {
            let h = self.noise.height_lanes(dirs, noise_octaves, shapes);
            let ridge = std::array::from_fn(|l| {
                if filter_octaves > 0 {
                    -(scale[l] as f32)
                } else {
                    0.0
                }
            });
            return (std::array::from_fn(|l| h[l] * scale[l]), ridge);
        }
        let (h, guide) =
            self.noise
                .height_and_guide_lanes(dirs, noise_octaves, shapes, self.guide_octaves);
        let relief = self.noise.amplitude_m() / self.radius_m;
        let mut input = FilterInput {
            dirs,
            uphill: [[0.0; LANES]; 3],
            amplitude_m: [0.0; LANES],
            target: [0.0; LANES],
            mask: [0.0; LANES],
        };
        for l in 0..LANES {
            let up = dirs[l];
            let tangent = |v: DVec3| v - up * v.dot(up);
            let noise = tangent(guide.gradient[l] * (relief * scale[l]));
            let atlas = tangent(hydro[l].downhill);
            let g = noise - atlas;
            let (mask, target) = self.filter.fade(FadeInputs {
                hand_m: hydro[l].hand_m,
                log_area: hydro[l].log_area,
                noise: guide.coarse[l],
                noise_slope: noise.length(),
                atlas_slope: atlas.length(),
                uphill: g.length(),
            });
            input.uphill[0][l] = g.x as f32;
            input.uphill[1][l] = g.y as f32;
            input.uphill[2][l] = g.z as f32;
            input.amplitude_m[l] = (self.filter.amplitude_m() * scale[l]) as f32;
            input.target[l] = target;
            input.mask[l] = mask;
        }
        let out = self.filter.apply(&input, filter_octaves);
        (
            std::array::from_fn(|l| h[l] * scale[l] + out.offset_m[l]),
            std::array::from_fn(|l| out.place[l] * scale[l] as f32),
        )
    }

    /// Computes a tile's nodes: the atlas elevation and roughness per node, the shape noise and
    /// the erosion filter one tile row (one lane group) at a time ([`PlanetSampler::shaped_lanes`],
    /// D48, D54), then the river carve, which fades the filter with the shape noise inside a
    /// valley. Nodes beyond the ghost ring are never read: they stay zero, and their lanes
    /// evaluate the face centre instead, which keeps the inverse map away from its pole at
    /// |a| = 5.
    fn compute_tile(&self, lv: &Level, key: TileKey, carve: &mut CarveMemo) -> Tile {
        let mut tile = Tile::ZERO;
        let ghost = -1..=lv.cells + 1;
        let gnomonic = |k: i32| gnomonic_from_grid(node_grid_coordinate(k, lv.cells));
        let centre = node_direction_from(key.face, 0.0, 0.0);
        let xs: [f64; TILE as usize] =
            std::array::from_fn(|ii| gnomonic(key.ti * TILE + ii as i32));
        let valid_i: [bool; TILE as usize] =
            std::array::from_fn(|ii| ghost.contains(&(key.ti * TILE + ii as i32)));
        let mut dirs = [centre; TILE_NODES];
        let mut valid = [false; TILE_NODES];
        for jj in 0..TILE as usize {
            let j = key.tj * TILE + jj as i32;
            if !ghost.contains(&j) {
                continue;
            }
            let y = gnomonic(j);
            for ii in 0..TILE as usize {
                if valid_i[ii] {
                    let k = jj * TILE as usize + ii;
                    dirs[k] = node_direction_from(key.face, xs[ii], y);
                    valid[k] = true;
                }
            }
        }

        // Atlas grid coordinates: interior nodes share the level grid's mapping exactly; ghost
        // nodes lie on a neighbouring face and are located there.
        let mut places = [(key.face, 0.0, 0.0); TILE_NODES];
        let mut elevation = [0.0; TILE_NODES];
        let mut scale = [0.0; TILE_NODES];
        let mut shapes = [ShapeWeights::SMOOTH; TILE_NODES];
        let mut hydro = [NodeHydro::NONE; TILE_NODES];
        // The nodes by a lake in the order of `k`: none on most tiles.
        let mut lakes: Vec<(usize, LakeNode)> = Vec::new();
        let mut memo = StencilMemo::new();
        let interior = 0..=lv.cells;
        for k in (0..TILE_NODES).filter(|&k| valid[k]) {
            let (i, j) = (
                key.ti * TILE + (k % TILE as usize) as i32,
                key.tj * TILE + (k / TILE as usize) as i32,
            );
            places[k] = if interior.contains(&i) && interior.contains(&j) {
                (
                    key.face,
                    node_grid_coordinate(i, lv.cells),
                    node_grid_coordinate(j, lv.cells),
                )
            } else {
                let (face, x, y) = locate(dirs[k]);
                (
                    face,
                    grid_from_gnomonic(x, map_inv_denominator(x)),
                    grid_from_gnomonic(y, map_inv_denominator(y)),
                )
            };
            let (face, gx, gy) = places[k];
            (elevation[k], scale[k], shapes[k]) = self.atlas_base(lv, face, gx, gy, &mut memo);
            if let Some(lake) = self.lake_node(face, gx, gy, &mut memo) {
                scale[k] *= self.lake_noise_share(&lake);
                lakes.push((k, lake));
            }
            if lv.filter_octaves > 0 {
                hydro[k] = self.atlas_hydro(face, gx, gy, &mut memo);
            }
        }

        let mut lakes = lakes.iter().peekable();
        let mut noise = [0.0; TILE_NODES];
        for row in (0..TILE_NODES).step_by(LANES) {
            if !valid[row..row + LANES].iter().any(|&v| v) {
                continue;
            }
            let lanes: [DVec3; LANES] = std::array::from_fn(|l| dirs[row + l]);
            let lane_shapes: [ShapeWeights; LANES] = std::array::from_fn(|l| shapes[row + l]);
            let lane_scale: [f64; LANES] = std::array::from_fn(|l| scale[row + l]);
            let lane_hydro: [NodeHydro; LANES] = std::array::from_fn(|l| hydro[row + l]);
            let (heights, ridge) = self.shaped_lanes(
                lanes,
                lv.octaves,
                lv.filter_octaves,
                lane_scale,
                lane_shapes,
                &lane_hydro,
            );
            for l in (0..LANES).filter(|&l| valid[row + l]) {
                let k = row + l;
                noise[k] = heights[l];
                let (face, gx, gy) = places[k];
                elevation[k] =
                    self.landmark_elevation(lv, face, gx, gy, dirs[k], elevation[k], noise[k]);
                if let Some((_, lake)) = lakes.next_if(|l| l.0 == k) {
                    (elevation[k], noise[k]) = self.lake_bed(lake, elevation[k], noise[k]);
                }
                tile.heights[k] = elevation[k] + noise[k];
                tile.ridge[k] = ridge[l];
            }
        }
        if lv.rivers.carves {
            self.carve_tile(
                lv, &dirs, &valid, &places, &elevation, &noise, &mut tile, carve,
            );
        }
        tile
    }

    /// The centreline of segment `s` from the shared cache, built and kept on a miss. A lock
    /// poisoned by a panicking thread leaves the cache usable: its entries are whole values.
    fn shared_centreline(
        &self,
        s: RiverSegment,
        points: &[RiverPoint],
        from: usize,
    ) -> Arc<Centreline> {
        let key = (s.river, s.from);
        let read = self.lines.read().unwrap_or_else(|e| e.into_inner());
        if let Some(line) = read.get(&key) {
            return Arc::clone(line);
        }
        drop(read);
        let phase0 = self.river_phases[s.river as usize][from];
        let line = Arc::new(centreline_with_falls(
            points,
            from,
            phase0,
            &self.river_shape,
            self.falls_on(s.river, s.from),
        ));
        let mut write = self.lines.write().unwrap_or_else(|e| e.into_inner());
        if write.len() >= SHARED_CENTRELINES {
            write.clear();
        }
        write.insert(key, Arc::clone(&line));
        line
    }

    /// Gathers the segments listed in the cells around the given atlas cell ranges (one cell
    /// either way: the centreline departs from the straight segment the lists were built from),
    /// sorted and without duplicates, and keeps those whose valley box reaches the box of
    /// directions `lo` to `hi`.
    fn gather_segments(
        &self,
        lv: &Level,
        ranges: &[(CubeFace, i32, i32, i32, i32)],
        lo: DVec3,
        hi: DVec3,
        out: &mut Vec<CarveSegment>,
        memo: &mut CarveMemo,
    ) {
        if memo.ranges != ranges {
            let last = self.atlas.cells_per_face() as i32 - 1;
            memo.listed.clear();
            for &(face, i_lo, i_hi, j_lo, j_hi) in ranges {
                for j in (j_lo - 1).max(0)..=(j_hi + 1).min(last) {
                    for i in (i_lo - 1).max(0)..=(i_hi + 1).min(last) {
                        memo.listed.extend_from_slice(self.rivers_near(face, i, j));
                    }
                }
            }
            memo.listed.sort_unstable_by_key(|s| (s.river, s.from));
            memo.listed.dedup();
            memo.ranges.clear();
            memo.ranges.extend_from_slice(ranges);
        }
        let factor = self.params.terrain.valley_width_factor;
        let CarveMemo {
            listed,
            lines,
            next,
            ..
        } = memo;
        for &s in listed.iter() {
            let points = &self.atlas.rivers()[s.river as usize].points;
            let from = s.from as usize;
            let (a, b) = (points[from], points[from + 1]);
            let widest = f64::from(a.width_m.max(b.width_m));
            let shape = &self.river_shape;
            let valley_half_m = 0.5 * factor * widest * shape.width_gain_max();
            if carve_strength(2.0 * (valley_half_m + shape.band_reach_m()), lv.spacing_m) <= 0.0 {
                continue;
            }
            let reach_rad = (shape.reach_m(widest) + shape.band_reach_m()) / self.radius_m;
            let offset_rad = shape.offset_max_m(widest) / self.radius_m;
            // The spline lies within `4/54 (|p0 - p1| + |p3 - p2|)` of its chord (the outer
            // Catmull-Rom weights never exceed 4/54 in magnitude), and normalising moves it by
            // that again plus the chord's sag, so a segment whose widened chord box misses the
            // query needs no centreline.
            let c = controls(points, from);
            let bulge = 0.15 * ((c[0] - c[1]).length() + (c[3] - c[2]).length())
                + 0.125 * length_sq(c[2] - c[1])
                + 1e-12;
            let pad = DVec3::splat(reach_rad + offset_rad + bulge);
            if !boxes_meet(c[1].min(c[2]) - pad, c[1].max(c[2]) + pad, lo, hi) {
                continue;
            }
            let line = match lines.iter().find(|(key, _)| *key == s) {
                Some((_, line)) => Arc::clone(line),
                None => {
                    let line = self.shared_centreline(s, points, from);
                    if lines.len() < CARVE_MEMO_LINES {
                        lines.push((s, Arc::clone(&line)));
                    } else {
                        lines[*next] = (s, Arc::clone(&line));
                        *next = (*next + 1) % CARVE_MEMO_LINES;
                    }
                    line
                }
            };
            // The cascade sills move the level about the smooth curve by under a sill's drop, which
            // is under the segment's fall; the bound takes the fall again below the lower end.
            let (level_a, level_b) = (f64::from(a.level_m), f64::from(b.level_m));
            let bounds = SegmentBounds {
                river: s.river,
                level_lo_m: (level_a.min(level_b) - (level_a - level_b).abs()).min(
                    self.falls_on(s.river, s.from)
                        .map_or(f64::MAX, |lm| falls::lowest_level_m(&lm)),
                ),
                valley_half_m,
                shift_m: BANK_SHARE * 0.5 * widest * shape.width_gain_max(),
                cap_m: shape
                    .depth_bound_m(
                        f64::from(a.depth_m.max(b.depth_m)),
                        self.river_falls[s.river as usize][from],
                    )
                    .max(FREEBOARD_M),
            };
            out.extend(CarveSegment::new(line, lo, hi, bounds));
        }
    }

    /// The carve of every segment near a tile's nodes (D32).
    #[allow(clippy::too_many_arguments)]
    fn carve_tile(
        &self,
        lv: &Level,
        dirs: &[DVec3; TILE_NODES],
        valid: &[bool; TILE_NODES],
        places: &[(CubeFace, f64, f64); TILE_NODES],
        elevation: &[f64; TILE_NODES],
        noise: &[f64; TILE_NODES],
        tile: &mut Tile,
        memo: &mut CarveMemo,
    ) {
        let n0 = f64::from(self.atlas.cells_per_face());
        let mut ranges: [(CubeFace, i32, i32, i32, i32); TILE_NODES] =
            [(u8::MAX, 0, 0, 0, 0); TILE_NODES];
        let mut range_count = 0;
        let mut lo = DVec3::splat(f64::MAX);
        let mut hi = DVec3::splat(f64::MIN);
        for k in (0..TILE_NODES).filter(|&k| valid[k]) {
            let (face, gx, gy) = places[k];
            let (i, _) = atlas_cell(gx, n0);
            let (j, _) = atlas_cell(gy, n0);
            match ranges[..range_count].iter_mut().find(|r| r.0 == face) {
                Some(r) => {
                    r.1 = r.1.min(i);
                    r.2 = r.2.max(i);
                    r.3 = r.3.min(j);
                    r.4 = r.4.max(j);
                }
                None => {
                    ranges[range_count] = (face, i, i, j, j);
                    range_count += 1;
                }
            }
            lo = lo.min(dirs[k]);
            hi = hi.max(dirs[k]);
        }
        let mut segments = Vec::new();
        self.gather_segments(lv, &ranges[..range_count], lo, hi, &mut segments, memo);
        if segments.is_empty() {
            return;
        }
        for k in (0..TILE_NODES).filter(|&k| valid[k]) {
            let (height, code) = self.carve_node(lv, &segments, dirs[k], elevation[k], noise[k]);
            tile.heights[k] = height;
            tile.rivers[k] = code.0;
        }
    }

    /// The node height with the carve of `segments` applied (D32, D52): the shape noise faded
    /// towards the rivers, then for each segment whose valley or band holds the node `weight *
    /// change`, where `change` lowers ground above the profile's target to it and raises ground
    /// under the fill target towards it by at most the river's depth ([`Profile`]); the deepest
    /// cut over the segments wins, and the largest fill applies only where nothing cuts, so a
    /// carve beats a fill where valleys meet and a segment that leaves the node as it is (its
    /// band reaches far beyond its valley) never undoes another's bank. Where two rivers both
    /// cut the dry ground (the spur between a tributary and the river it joins) their cuts join
    /// by a smooth minimum ([`ConfluenceCuts`]) instead of meeting in a crease. Each weight
    /// falls over a band beyond the floodplain that widens with the height it bridges (the noise
    /// for the fade, the change for the carve, [`Profile::weight`]), so the valley floor meets
    /// the natural ground at most at the side slope however narrow the river. Segments that
    /// cannot reach the node give no profile, so extra segments in the list do not change the
    /// result. The river code (D57) names the nearest river whose floodplain holds the node and
    /// whose channel spans at least two node spacings; a narrower channel is not resolved by the
    /// level's grid, so its bed and banks would show as node sized patches and the land cover
    /// stays.
    fn carve_node(
        &self,
        lv: &Level,
        segments: &[CarveSegment],
        n: DVec3,
        elevation_m: f64,
        noise_m: f64,
    ) -> (f64, RiverCode) {
        let mut kept = [Profile::default(); NODE_SEGMENTS];
        let mut count = 0;
        let mut overflow = false;
        let mut fade = 0.0f64;
        let mut settled = 0.0f64;
        let shape = &self.river_shape;
        let spacing = lv.spacing_m;
        for segment in segments {
            if let Some(profile) = self.carve_profile(lv, segment, n, elevation_m, noise_m) {
                fade = fade.max(profile.weight(shape, spacing, noise_m.abs()));
                settled = settled.max(profile.settled);
                if count < NODE_SEGMENTS {
                    kept[count] = profile;
                    count += 1;
                } else {
                    overflow = true;
                }
            }
        }
        // Where a fall's height term already took the noise out, no river fades it again (D68).
        let h = elevation_m + noise_m * (1.0 - fade * (1.0 - settled));
        if count == 0 {
            return (h, RiverCode::NONE);
        }
        let weighted = |p: Profile| {
            let change = if h > p.target {
                p.target - h
            } else if h < p.fill_target {
                (p.fill_target - h).min(p.cap)
            } else {
                0.0
            };
            p.weight(shape, spacing, change.abs()) * change
        };
        let (mut cut, mut fill) = (0.0f64, 0.0f64);
        let mut nearest: Option<Profile> = None;
        let mut join = ConfluenceCuts::default();
        let mut add = |p: Profile| {
            let delta = weighted(p);
            cut = cut.min(delta);
            fill = fill.max(delta);
            join.add(p.river, delta, p.level_m);
            // A tie keeps the first, and the segments come in a fixed order.
            if p.across_m.abs() < p.floodplain_m
                && p.half_width_m >= spacing
                && nearest.is_none_or(|q| p.across_m.abs() < q.across_m.abs())
            {
                nearest = Some(p);
            }
        };
        if overflow {
            segments
                .iter()
                .filter_map(|s| self.carve_profile(lv, s, n, elevation_m, noise_m))
                .for_each(&mut add);
        } else {
            kept[..count].iter().for_each(|&p| add(p));
        }
        // The deepest cut wins over every fill: the largest fill gives way over the first
        // `FILL_YIELD_M` of cut, so the result stays continuous where a cut starts.
        let hard = h + cut + fill * smoothstep(1.0 + cut / FILL_YIELD_M);
        let height = hard - join.extra_cut_m(shape.confluence_blend_m, hard);
        let code = nearest.map_or(RiverCode::NONE, |p| self.river_code(&p, height));
        (height, code)
    }

    /// The river code of a node at `height_m` whose nearest river's profile is `p` (D57): the
    /// class, the zone across the channel (the thalweg within half the half width, the channel's
    /// margin, the bank within [`BANK_ZONE_HALF_WIDTHS`] beyond the waterline, the floodplain),
    /// the side of a bend (inner where the bank asymmetry reaches `point_bar_bend` and the node
    /// lies on the bend's inside, outer on the other side, straight otherwise) and whether the
    /// ground lies under the water.
    fn river_code(&self, p: &Profile, height_m: f64) -> RiverCode {
        let d = p.across_m.abs();
        let a = p.half_width_m;
        let zone = if d < 0.5 * a {
            RiverZone::Thalweg
        } else if d < a {
            RiverZone::Margin
        } else if d < a * (1.0 + BANK_ZONE_HALF_WIDTHS) {
            RiverZone::Bank
        } else {
            RiverZone::Floodplain
        };
        let side = if p.bank.abs() < self.params.terrain.point_bar_bend {
            BankSide::Straight
        } else if p.across_m * p.bank > 0.0 {
            BankSide::Inner
        } else {
            BankSide::Outer
        };
        RiverCode::new(p.class, zone, side, height_m < p.level_m)
    }

    /// The carve of one segment at unit direction `n` (D32, D50, D52): the target height, a
    /// parabola through the floor (the level less the depth) and the level at the waterline
    /// (half the river's width), then the floodplain (the level plus a 1 % rise) for
    /// `floodplain_share` of the way to the valley's edge, level beyond it (the band rises from it
    /// at the side slope at most), and
    /// the fill target: the channel's parabola inside the waterline, the level plus at most the
    /// freeboard outside it, so ground under the river's level is built up to banks (by at most
    /// the depth, the cap). The channel is measured from a centre that moves towards the outer
    /// bank of a bend by [`BANK_SHARE`] of the half width times the bank asymmetry, and the depth
    /// scales from `1 + BANK_SHARE |bank|` on the outer side to `1 - BANK_SHARE |bank|` on the
    /// inner side (the point bar), through 1 at the centre. The weights come later from the
    /// heights they bridge ([`Profile::weight`]). `None` where no weight can reach the node: past
    /// the widest band, or past the band the node's own heights need (its noise, its elevation
    /// above the segment's lowest level, the deepest fill), which is found before the curve.
    #[inline(always)]
    fn carve_profile(
        &self,
        lv: &Level,
        segment: &CarveSegment,
        n: DVec3,
        elevation_m: f64,
        noise_m: f64,
    ) -> Option<Profile> {
        if !segment.may_reach(n) {
            return None;
        }
        let shape = &self.river_shape;
        let noise = noise_m.abs();
        let bridged = (elevation_m + noise - segment.level_lo_m)
            .max(noise)
            .max(segment.cap_m);
        let reach_m =
            segment.valley_half_m + shape.band_m(segment.valley_half_m, bridged) + segment.shift_m;
        let limit = reach_m / self.radius_m + segment.line.max_bulge;
        let (d_sq, u, side) = segment.nearest_within(n, limit * limit)?;
        let reach = segment.line.profile_at(u);
        let (level, width, depth) = (reach.level_m, reach.width_m, reach.depth_m);
        let a = (0.5 * width).max(1e-3);
        let y = side * d_sq.sqrt() * self.radius_m;
        let z = (y - channel_centre_offset_m(a, reach.bank)) / a;
        let d = z.abs() * a;
        let (section, _) = shape.cross_section(&reach, y);
        // The band is measured from the centreline over the nominal floodplain, continuous where
        // the nearest point jumps between the lobes of a bend (the medial axis, which reaches
        // far into a band hundreds of metres wide).
        let (flat_n, band0) = shape.band_start_m(reach.nominal_width_m);
        let beyond = y.abs() - flat_n;
        let widest_band = shape.band_m(band0, f64::MAX);
        if beyond >= widest_band
            || carve_strength(2.0 * (flat_n + widest_band), lv.spacing_m) <= 0.0
        {
            return None;
        }
        let channel = carve_strength(reach.nominal_width_m, lv.spacing_m);
        // Beyond the floodplain the target holds the floodplain's edge: the band of the cut
        // makes the valley side (a side slope in the target as well would add to the band's).
        // Over the valley beyond the floodplain the level gives way to the smooth level along
        // the chord, so the ground farther out neither steps at the medial axis nor carries a
        // cascade's sills.
        let edge = d.min(section.flat);
        let chord_level = segment.line.chord_level_m(n);
        let base = level + (chord_level - level) * smoothstep(beyond / band0.max(1e-9));
        let (confine, settled) = segment.line.falls().map_or((0.0, 0.0), |lm| {
            falls::confinement(lm, n.normalize(), self.radius_m)
        });
        // Under a fall's arc the river lies in the air over its wall: nothing is cut to it.
        let open_m = if segment.line.falls().is_some() {
            reach.fall * OPEN_FALL_M
        } else {
            0.0
        };
        Some(Profile {
            beyond_m: beyond,
            band0_m: band0,
            flat_m: flat_n,
            target: base + section.target(edge, channel) + open_m,
            fill_target: base + section.fill(edge, channel, FREEBOARD_M),
            // Under a fall's arc and in its plunge pool nothing is filled (D68).
            cap: depth * (1.0 + BANK_SHARE * reach.bank.abs()) * (1.0 - reach.free_fall),
            confine,
            settled,
            across_m: z * a,
            half_width_m: a,
            floodplain_m: section.flat,
            bank: reach.bank,
            level_m: level,
            class: segment.line.class_of(&reach),
            river: segment.river,
        })
    }

    fn tile(&self, lv: &Level, key: TileKey, memo: &mut CarveMemo) -> Arc<Tile> {
        self.cache
            .get_or_compute(key, || self.compute_tile(lv, key, memo))
    }

    fn tile_key(lv: &Level, face: CubeFace, i: i32, j: i32) -> TileKey {
        TileKey {
            level: lv.level,
            face,
            ti: i.div_euclid(TILE),
            tj: j.div_euclid(TILE),
        }
    }

    fn stencil_from_cache(
        &self,
        lv: &Level,
        face: CubeFace,
        i: i32,
        j: i32,
        memo: &mut CarveMemo,
    ) -> NodeStencil {
        let mut out = NodeStencil {
            heights: [0.0; 16],
            rivers: [0; 16],
        };
        let mut last: Option<(TileKey, Arc<Tile>)> = None;
        for jj in 0..4 {
            for ii in 0..4 {
                let (ni, nj) = (i - 1 + ii, j - 1 + jj);
                let key = Self::tile_key(lv, face, ni, nj);
                let tile = match &last {
                    Some((k, t)) if *k == key => Arc::clone(t),
                    _ => {
                        let t = self.tile(lv, key, memo);
                        last = Some((key, Arc::clone(&t)));
                        t
                    }
                };
                let node = (nj.rem_euclid(TILE) * TILE + ni.rem_euclid(TILE)) as usize;
                out.heights[(jj * 4 + ii) as usize] = tile.heights[node];
                out.rivers[(jj * 4 + ii) as usize] = tile.rivers[node];
            }
        }
        out
    }

    fn footprint(&self, lv: &Level, face: CubeFace, corners: &[DVec3; 8]) -> Option<Footprint> {
        let (x_lo, x_hi, y_lo, y_hi) = gnomonic_hull(face, corners)??;
        let index = |g: f64| {
            let u = (grid_from_gnomonic(g, map_inv_denominator(g)) + 1.0) * lv.half_cells;
            (u.floor() as i32).clamp(0, lv.cells - 1)
        };
        let ghost = |i: i32| i.clamp(-1, lv.cells + 1);
        Some(Footprint {
            i_lo: ghost(index(x_lo) - 1),
            i_hi: ghost(index(x_hi) + 2),
            j_lo: ghost(index(y_lo) - 1),
            j_hi: ghost(index(y_hi) + 2),
            x_lo,
            x_hi,
            y_lo,
            y_hi,
        })
    }

    /// An empty window over footprint `f` of `face`; `None` over more than [`MAX_WINDOW_NODES`].
    fn new_window(face: CubeFace, f: &Footprint) -> Option<Window> {
        let width = f.i_hi - f.i_lo + 1;
        let height = f.j_hi - f.j_lo + 1;
        if i64::from(width) * i64::from(height) > MAX_WINDOW_NODES {
            return None;
        }
        let (ti0, tj0) = (f.i_lo.div_euclid(TILE), f.j_lo.div_euclid(TILE));
        let tiles_w = f.i_hi.div_euclid(TILE) - ti0 + 1;
        let tiles_h = f.j_hi.div_euclid(TILE) - tj0 + 1;
        Some(Window {
            face,
            i0: f.i_lo,
            j0: f.j_lo,
            width,
            height,
            nodes: vec![0.0; (width * height) as usize],
            rivers: vec![0; (width * height) as usize],
            ti0,
            tj0,
            tiles_w,
            filled: vec![false; (tiles_w * tiles_h) as usize],
        })
    }

    /// The stencil of cell `(i, j)` of `face` from the fill's window on that face when the window
    /// holds it, else through the cache; the same nodes either way.
    #[inline(always)]
    fn window_stencil(
        &self,
        lv: &Level,
        windows: &mut [Window],
        memo: &mut CarveMemo,
        face: CubeFace,
        i: i32,
        j: i32,
    ) -> NodeStencil {
        if let Some(w) = windows.iter_mut().find(|w| w.face == face)
            && w.holds(i - 1, i + 2, j - 1, j + 2)
        {
            w.ensure(self, lv, (i - 1, i + 2, j - 1, j + 2), memo);
            return w.stencil(i, j);
        }
        self.stencil_from_cache(lv, face, i, j, memo)
    }

    /// Thresholds for a brick from its own footprint when it lies on one face inside a window:
    /// the interpolant's range from the nodes it can reach and a slope factor bound from their
    /// differences. Otherwise the bounds of the whole fill box.
    fn brick_thresholds(
        &self,
        lv: &Level,
        windows: &mut [Window],
        memo: &mut CarveMemo,
        box_bounds: (f64, f64),
        lo: DVec3,
        hi: DVec3,
    ) -> Thresholds {
        let fallback = || self.thresholds(lv, box_bounds.0, box_bounds.1, SLOPE_FACTOR_MIN);
        let corners = box_corners(lo, hi);
        let face = face_of(corners[0]).0;
        if corners.iter().any(|&c| face_of(c).0 != face) {
            return fallback();
        }
        let Some(window) = windows.iter_mut().find(|w| w.face == face) else {
            return fallback();
        };
        let Some(f) = self.footprint(lv, face, &corners) else {
            return fallback();
        };
        if !window.holds(f.i_lo, f.i_hi, f.j_lo, f.j_hi) {
            return fallback();
        }
        window.ensure(self, lv, (f.i_lo, f.i_hi, f.j_lo, f.j_hi), memo);
        let (lo_n, hi_n, du, dv) = window.range_stats(f.i_lo, f.i_hi, f.j_lo, f.j_hi);
        let overshoot = CATMULL_ROM_OVERSHOOT * (hi_n - lo_n);
        let h_lo = lo_n - overshoot - self.slack_m;
        let h_hi = hi_n + overshoot + self.slack_m;

        let abs_max = |a: f64, b: f64| a.abs().max(b.abs());
        let abs_min = |a: f64, b: f64| {
            if a <= 0.0 && b >= 0.0 {
                0.0
            } else {
                a.abs().min(b.abs())
            }
        };
        let (x_max, y_max) = (abs_max(f.x_lo, f.x_hi), abs_max(f.y_lo, f.y_hi));
        let hx = CATMULL_ROM_SLOPE_PER_DIFFERENCE
            * du
            * lv.half_cells
            * grid_derivative(map_inv_denominator(abs_min(f.x_lo, f.x_hi)));
        let hy = CATMULL_ROM_SLOPE_PER_DIFFERENCE
            * dv
            * lv.half_cells
            * grid_derivative(map_inv_denominator(abs_min(f.y_lo, f.y_hi)));
        let gradient_sq = (1.0 + x_max * x_max + y_max * y_max)
            * ((1.0 + x_max * x_max) * hx * hx
                + 2.0 * x_max * y_max * hx * hy
                + (1.0 + y_max * y_max) * hy * hy);
        let (r_min, _) = radial_range(lo, hi);
        let slope_sq = gradient_sq * (1.0 + 1e-9) / (r_min * r_min).max(1.0);
        let slope_factor_min = (1.0 / (1.0 + slope_sq).sqrt()).max(SLOPE_FACTOR_MIN);
        self.thresholds(lv, h_lo, h_hi, slope_factor_min)
    }

    /// Fills `out` (x fastest, then y, then z) with the samples of the box of `dims` world samples
    /// of `lv` starting at `min`.
    fn fill_box(&self, lv: &Level, min: IVec3, dims: UVec3, out: &mut [Voxel]) {
        debug_assert_eq!(out.len(), (dims.x * dims.y * dims.z) as usize);
        let max = min + dims.as_ivec3() - IVec3::ONE;
        let (class, box_bounds) = self.classify_box(lv, min, max);
        match class {
            ChunkClass::Air => {
                out.fill(Voxel::AIR);
                return;
            }
            ChunkClass::Rock => {
                out.fill(Voxel::solid(Material::ROCK));
                return;
            }
            ChunkClass::Surface => {}
        }

        let axis = |first: i32, len: u32| -> Vec<f64> {
            (0..len as i32)
                .map(|k| f64::from(first + k) * lv.voxel_size_m)
                .collect()
        };
        let xs = axis(min.x, dims.x);
        let ys = axis(min.y, dims.y);
        let zs = axis(min.z, dims.z);

        let lo = DVec3::new(xs[0], ys[0], zs[0]);
        let hi = DVec3::new(
            xs[dims.x as usize - 1],
            ys[dims.y as usize - 1],
            zs[dims.z as usize - 1],
        );
        let corners = box_corners(lo, hi);
        let mut carve = CarveMemo::default();
        let mut windows: Vec<Window> = Vec::new();
        for c in corners {
            let face = face_of(c).0;
            if windows.iter().any(|w| w.face == face) {
                continue;
            }
            if let Some(w) = self
                .footprint(lv, face, &corners)
                .and_then(|f| Self::new_window(face, &f))
            {
                windows.push(w);
            }
        }

        let (nx, ny) = (dims.x as usize, dims.y as usize);
        let mut pending = PendingDetail::default();
        let mut memo = ClimateMemo::new(FILL_CLIMATE_SIDE);
        for bz in (0..dims.z).step_by(BRICK as usize) {
            for by in (0..dims.y).step_by(BRICK as usize) {
                for bx in (0..dims.x).step_by(BRICK as usize) {
                    let end = (UVec3::new(bx, by, bz) + UVec3::splat(BRICK)).min(dims);
                    let (x0, y0, z0) = (bx as usize, by as usize, bz as usize);
                    let (x1, y1, z1) = (end.x as usize, end.y as usize, end.z as usize);
                    let b_lo = DVec3::new(xs[x0], ys[y0], zs[z0]);
                    let b_hi = DVec3::new(xs[x1 - 1], ys[y1 - 1], zs[z1 - 1]);
                    let t =
                        self.brick_thresholds(lv, &mut windows, &mut carve, box_bounds, b_lo, b_hi);
                    let mut stencil = |face: CubeFace, i: i32, j: i32| {
                        self.window_stencil(lv, &mut windows, &mut carve, face, i, j)
                    };
                    let (r_min, r_max) = radial_range(b_lo, b_hi);
                    // A brick that meets a landmark's signed distance term takes the exact path
                    // (D68): the shortcuts read the height bounds only.
                    let exact = self.box_meets_landmark_sdf(lv, b_lo, b_hi);
                    let uniform = if exact {
                        None
                    } else if r_min >= t.air_m {
                        Some(Voxel::AIR)
                    } else if r_max <= t.rock_m {
                        Some(Voxel::solid(Material::ROCK))
                    } else {
                        None
                    };
                    let (air_sq, rock_sq) = if exact {
                        (f64::MAX, -1.0)
                    } else {
                        (
                            t.air_m * t.air_m,
                            if t.rock_m > 0.0 {
                                t.rock_m * t.rock_m
                            } else {
                                -1.0
                            },
                        )
                    };
                    for (z, &pz) in zs.iter().enumerate().take(z1).skip(z0) {
                        for (y, &py) in ys.iter().enumerate().take(y1).skip(y0) {
                            let row = (z * ny + y) * nx;
                            if let Some(v) = uniform {
                                out[row + x0..row + x1].fill(v);
                                continue;
                            }
                            for (x, &px) in xs.iter().enumerate().take(x1).skip(x0) {
                                let p = DVec3::new(px, py, pz);
                                let r_sq = length_sq(p);
                                out[row + x] = if r_sq >= air_sq {
                                    Voxel::AIR
                                } else if r_sq <= rock_sq {
                                    Voxel::solid(Material::ROCK)
                                } else {
                                    match self.sample_voxel(
                                        lv,
                                        p,
                                        t.slope_factor_min,
                                        exact,
                                        &mut stencil,
                                        &mut memo,
                                    ) {
                                        Sampled::Done(v) => v,
                                        Sampled::NeedsDetail(e) => {
                                            if pending.push(row + x, p, e) {
                                                self.flush_detail(lv, &mut pending, out, &mut memo);
                                            }
                                            continue;
                                        }
                                    }
                                };
                            }
                        }
                    }
                }
            }
        }
        self.flush_detail(lv, &mut pending, out, &mut memo);
    }

    /// Adds the detail noise to the pending samples, `LANES` at a time, and stores them. Lanes
    /// beyond the pending count evaluate the first pending position and are dropped.
    fn flush_detail(
        &self,
        lv: &Level,
        pending: &mut PendingDetail,
        out: &mut [Voxel],
        memo: &mut ClimateMemo,
    ) {
        if pending.count == 0 {
            return;
        }
        let ps: [DVec3; LANES] =
            std::array::from_fn(|l| pending.positions[if l < pending.count { l } else { 0 }]);
        let details = self.noise.detail_lanes(ps);
        for l in 0..pending.count {
            let e = pending.evaluated[l];
            let p = pending.positions[l];
            out[pending.indices[l]] = self.quantise(
                lv,
                &e,
                p,
                e.base_m + self.detail_term(&e, p, details[l]),
                memo,
            );
        }
        pending.count = 0;
    }

    /// The stored voxel of an evaluated sample with its final signed distance in metres.
    #[inline(always)]
    fn quantise(
        &self,
        lv: &Level,
        e: &Evaluated,
        p: DVec3,
        distance_m: f64,
        memo: &mut ClimateMemo,
    ) -> Voxel {
        let (distance_m, in_sdf) = self.landmark_sdf(lv, &e.point, p, distance_m);
        let distance = Voxel::quantise_distance(distance_m * lv.inv_voxel);
        let material = if distance < 0 {
            let depth_m = Self::depth_m(lv, distance_m);
            self.landmark_or_terrain_material(lv, e, p, depth_m, in_sdf, memo)
        } else {
            Material::AIR
        };
        Voxel { distance, material }
    }

    /// The quantised sample at `p`, equal to quantising [`PlanetSampler::sample`], or the
    /// evaluated sample when the detail noise still has to be added (the caller batches those);
    /// skips the detail noise where its amplitude cannot reach the band, unless `exact` (a
    /// sample a landmark's signed distance term may reach, D68).
    #[inline(always)]
    fn sample_voxel(
        &self,
        lv: &Level,
        p: DVec3,
        slope_factor_min: f64,
        exact: bool,
        stencil: &mut impl FnMut(CubeFace, i32, i32) -> NodeStencil,
        memo: &mut ClimateMemo,
    ) -> Sampled {
        let r_sq = length_sq(p);
        let at = self.locate(lv, p);
        let nodes = stencil(at.face, at.i, at.j);
        let patch = Patch::new(nodes.heights, at.s, at.t);
        // The slope factor lies in `slope_factor_min` to 1, so where the height alone puts the
        // sample beyond the band (and deep enough for rock) the slope cannot change the result.
        let above_m = (r_sq.sqrt() - self.radius_m) - patch.h;
        if !exact && above_m * slope_factor_min - lv.detail_amplitude_m > lv.skip_m {
            return Sampled::Done(Voxel::AIR);
        }
        // Saturated inside and deep enough for rock whatever the slope and the detail: the depth
        // below the true surface is at least `-above * slope_factor_min - detail amplitude`.
        let rock_below_m = self.rock_depth_m + lv.material_shift_m + lv.detail_amplitude_m;
        if !exact
            && above_m * slope_factor_min + lv.detail_amplitude_m < -lv.skip_m
            && -above_m * slope_factor_min >= rock_below_m
        {
            return Sampled::Done(Voxel::solid(Material::ROCK));
        }
        let mut e = self.finish(lv, r_sq, &at, &patch, nodes.river_near(at.s, at.t));
        if lv.detail {
            e.detail_scale = self.detail_scale(&e, memo);
            let amplitude = lv.detail_amplitude_m * e.detail_scale;
            if !exact && e.base_m - amplitude > lv.skip_m {
                return Sampled::Done(Voxel::AIR);
            }
            let rock_below_m = self.rock_depth_m + lv.material_shift_m + amplitude;
            if !exact && e.base_m + amplitude < -lv.skip_m && -e.base_m >= rock_below_m {
                return Sampled::Done(Voxel::solid(Material::ROCK));
            }
            // Within the layer depths the detail noise decides the layer, saturated or not.
            Sampled::NeedsDetail(e)
        } else {
            Sampled::Done(self.quantise(lv, &e, p, e.base_m, memo))
        }
    }

    /// Interpolated height and distance before the detail noise at `p` as `face`'s grid defines
    /// them, which may be a neighbouring face for points near a cube edge (ghost nodes extend
    /// every grid).
    #[cfg(test)]
    pub(crate) fn on_face(&self, level: u8, face: CubeFace, p: DVec3) -> Option<(f64, f64)> {
        let lv = self.level(level);
        let (x, y) = gnomonic_on(face, p)?;
        let at = Self::locate_on(&lv, face, x, y);
        let mut carve = CarveMemo::default();
        let e = self.evaluate_at(&lv, p, &at, &mut |face, i, j| {
            self.stencil_from_cache(&lv, face, i, j, &mut carve)
        });
        Some((e.h_m, e.base_m))
    }

    /// The level's interpolated height along `dir` as the sample path sees it.
    #[cfg(test)]
    pub(crate) fn grid_height_m(&self, level: u8, dir: DVec3) -> f64 {
        let lv = self.level(level);
        let mut carve = CarveMemo::default();
        let e = self.evaluate(&lv, dir * self.radius_m, &mut |face, i, j| {
            self.stencil_from_cache(&lv, face, i, j, &mut carve)
        });
        e.h_m
    }

    #[cfg(test)]
    pub(crate) fn level_octaves(&self, level: u8) -> (usize, bool, i32) {
        let lv = self.level(level);
        (lv.octaves, lv.detail, lv.cells)
    }

    /// The surface material the level's grid gives along `dir` (the surface layer at the
    /// grid surface), with the grid height and slope.
    #[cfg(test)]
    pub(crate) fn surface_material_at(&self, level: u8, dir: DVec3) -> (Material, f64, f64) {
        let lv = self.level(level);
        let mut carve = CarveMemo::default();
        let e = self.evaluate(&lv, dir * self.radius_m, &mut |face, i, j| {
            self.stencil_from_cache(&lv, face, i, j, &mut carve)
        });
        let m = self.surface_material(&lv, &e, dir * self.radius_m, &mut ClimateMemo::new(2));
        (m, e.h_m, e.slope_sq.sqrt())
    }

    /// The detail noise's share of its amplitude at `p` on level `level`: the sample's detail
    /// scale, the magnitude of [`PlanetSampler::detail_term`] for a full amplitude detail value
    /// over the amplitude (both within 0 to 1) and the atlas share alone (D49).
    #[cfg(test)]
    pub(crate) fn detail_shares_at(&self, level: u8, p: DVec3) -> (f64, f64, f64) {
        let lv = self.level(level);
        let mut carve = CarveMemo::default();
        let mut e = self.evaluate(&lv, p, &mut |face, i, j| {
            self.stencil_from_cache(&lv, face, i, j, &mut carve)
        });
        let mut memo = ClimateMemo::new(2);
        e.detail_scale = self.detail_scale(&e, &mut memo);
        let atlas = dot4(&e.point.weights(), &memo.cell(self, &e.point).detail_scale);
        let full = self.noise.detail_amplitude_m();
        (
            e.detail_scale,
            self.detail_term(&e, p, full).abs() / full,
            atlas,
        )
    }

    /// The biome of the per sample table at the level's grid surface along `dir`, as land.
    #[cfg(test)]
    pub(crate) fn surface_biome_at(&self, level: u8, dir: DVec3) -> Biome {
        let lv = self.level(level);
        let mut carve = CarveMemo::default();
        let e = self.evaluate(&lv, dir * self.radius_m, &mut |face, i, j| {
            self.stencil_from_cache(&lv, face, i, j, &mut carve)
        });
        let cell = self.climate_cell(e.point.face, e.point.i, e.point.j);
        let w = e.point.weights();
        let lift_c = self.lapse_c_per_m * e.h_m.max(0.0);
        land_biome(
            dot4(&w, &cell.sea_level_c) - lift_c,
            lift_c,
            dot4(&w, &cell.moisture),
            self.params.atlas.snow_temperature_c,
        )
    }

    /// The node value of `level` at node `(i, j)` of `face` and the atlas elevation plus noise
    /// at the same node without any carve.
    #[cfg(test)]
    pub(crate) fn node_and_uncarved(
        &self,
        level: u8,
        face: CubeFace,
        i: i32,
        j: i32,
    ) -> (f64, f64) {
        let lv = self.level(level);
        let mut carve = CarveMemo::default();
        let tile = self.tile(&lv, Self::tile_key(&lv, face, i, j), &mut carve);
        let k = (j.rem_euclid(TILE) * TILE + i.rem_euclid(TILE)) as usize;
        let node = tile.heights[k];
        let mut uncarved = lv;
        uncarved.rivers.carves = false;
        let plain = self.compute_tile(&uncarved, Self::tile_key(&lv, face, i, j), &mut carve);
        (node, plain.heights[k])
    }

    /// The height of node `(i, j)` of `face` at `level`, from the tile cache.
    #[cfg(test)]
    pub(crate) fn node_height_m(&self, level: u8, face: CubeFace, i: i32, j: i32) -> f64 {
        let lv = self.level(level);
        let tile = self.tile(
            &lv,
            Self::tile_key(&lv, face, i, j),
            &mut CarveMemo::default(),
        );
        tile.heights[(j.rem_euclid(TILE) * TILE + i.rem_euclid(TILE)) as usize]
    }

    /// The level's node spacing and whether it carves rivers.
    #[cfg(test)]
    pub(crate) fn level_carve(&self, level: u8) -> (f64, bool, u8) {
        let lv = self.level(level);
        (lv.spacing_m, lv.rivers.carves, lv.mip)
    }
}

/// Radii outside which samples of a box are saturated air (`air_m`) or saturated deep rock
/// (`rock_m`).
#[derive(Debug, Clone, Copy)]
struct Thresholds {
    air_m: f64,
    rock_m: f64,
    /// Lower bound of the slope factor of every sample of the box.
    slope_factor_min: f64,
}

/// Where across its nearest river a node lies (D57).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum RiverZone {
    /// Within half the channel's half width of its centre: the deepest bed.
    Thalweg = 0,
    /// The rest of the channel up to the waterline.
    Margin = 1,
    /// The bank beyond the waterline ([`BANK_ZONE_HALF_WIDTHS`]).
    Bank = 2,
    /// The floodplain beyond the bank.
    Floodplain = 3,
}

/// The side of a bend a node lies on (D57).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum BankSide {
    /// The bend is weaker than `point_bar_bend`.
    Straight = 0,
    /// The inside of the bend: the point bar.
    Inner = 1,
    /// The outside of the bend: the cut bank.
    Outer = 2,
}

/// A node's river for the bed and bank materials (D57), one byte per node of the height tiles,
/// written by the carve from the nearest river's own profile (the river function of D52): bits 0
/// to 2 the [`ReachClass`] plus 1 (0 for no river within its floodplain), bits 3 and 4 the
/// [`RiverZone`], bits 5 and 6 the [`BankSide`], bit 7 set where the ground lies under the
/// water. A sample reads the code of its cell's nearest node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RiverCode(pub(crate) u8);

impl RiverCode {
    pub(crate) const NONE: RiverCode = RiverCode(0);

    pub(crate) fn new(
        class: ReachClass,
        zone: RiverZone,
        side: BankSide,
        under_water: bool,
    ) -> Self {
        Self((class as u8 + 1) | (zone as u8) << 3 | (side as u8) << 5 | u8::from(under_water) << 7)
    }

    pub(crate) fn class(self) -> Option<ReachClass> {
        match self.0 & 7 {
            0 => None,
            c => Some(ReachClass::from_index(c - 1)),
        }
    }

    pub(crate) fn zone(self) -> RiverZone {
        match (self.0 >> 3) & 3 {
            0 => RiverZone::Thalweg,
            1 => RiverZone::Margin,
            2 => RiverZone::Bank,
            _ => RiverZone::Floodplain,
        }
    }

    pub(crate) fn side(self) -> BankSide {
        match (self.0 >> 5) & 3 {
            1 => BankSide::Inner,
            2 => BankSide::Outer,
            _ => BankSide::Straight,
        }
    }

    pub(crate) fn under_water(self) -> bool {
        self.0 & 0x80 != 0
    }

    /// The bed or bank material of the code by reach class (D57), `None` where the land cover
    /// stays: rock in the thalweg of a cascade and coarse gravel at its margins, rock all
    /// through a waterfall's channel and banks, gravel and cobble over a riffle's bed and its
    /// submerged bars, mud in a meander's bed with sand on the point bar (the inside of a bend,
    /// from the channel's margin over the bank) while the cut bank and a straight bank keep the
    /// land cover down to the water, gravel over a braided reach's whole plain. Ground under the
    /// water of a frozen river is ice; the banks of a frozen river follow the land rule (snow).
    pub(crate) fn material(self, frozen: bool) -> Option<Material> {
        let class = self.class()?;
        let under = self.under_water();
        if frozen {
            return under.then_some(Material::ICE);
        }
        let (zone, side) = (self.zone(), self.side());
        match class {
            ReachClass::Waterfall => (zone != RiverZone::Floodplain).then_some(Material::ROCK),
            ReachClass::Cascade => match zone {
                RiverZone::Thalweg => Some(Material::ROCK),
                RiverZone::Margin => Some(Material::GRAVEL),
                RiverZone::Bank if under => Some(Material::GRAVEL),
                _ => None,
            },
            ReachClass::RifflePool => match zone {
                RiverZone::Thalweg | RiverZone::Margin => Some(Material::GRAVEL),
                RiverZone::Bank if under => Some(Material::GRAVEL),
                _ => None,
            },
            ReachClass::Meandering => match (zone, side) {
                (RiverZone::Margin | RiverZone::Bank, BankSide::Inner) => Some(Material::SAND),
                (RiverZone::Thalweg, _) => Some(Material::MUD),
                (RiverZone::Margin | RiverZone::Bank, _) if under => Some(Material::MUD),
                _ => None,
            },
            ReachClass::Braided => Some(Material::GRAVEL),
        }
    }
}

/// Rivers [`ConfluenceCuts`] keeps per node: the deepest cuts of up to this many rivers. The
/// join stays continuous while no more rivers than this cut a node; past it the shallowest are
/// dropped, which changes the height only where a dropped river's cut lies within the join's
/// width of the second deepest (nine valleys meeting at one node).
const CONFLUENCE_RIVERS: usize = NODE_SEGMENTS;

/// The deepest cut of each river that cuts a node, for the smooth join of the carves where
/// valleys meet (D52). Each river's cut is the minimum over its own segments (the hard minimum,
/// since consecutive segments of one river agree at their joint); the entries are ordered by
/// cut, ties broken by the river index then the higher water level, so the result does not
/// depend on the order the segments come in.
#[derive(Debug, Clone, Copy)]
struct ConfluenceCuts {
    /// `(cut, river, level)` of each river with a cut (a negative change), in no order.
    rivers: [(f64, u32, f64); CONFLUENCE_RIVERS],
    count: usize,
}

impl Default for ConfluenceCuts {
    fn default() -> Self {
        Self {
            rivers: [(0.0, u32::MAX, f64::MIN); CONFLUENCE_RIVERS],
            count: 0,
        }
    }
}

/// Whether entry `a` comes before entry `b` in a [`ConfluenceCuts`]: the deeper cut, then the
/// lower river index, then the higher water level.
#[inline(always)]
fn cut_before(a: (f64, u32, f64), b: (f64, u32, f64)) -> bool {
    a.0 < b.0 || (a.0 == b.0 && (a.1 < b.1 || (a.1 == b.1 && a.2 > b.2)))
}

impl ConfluenceCuts {
    /// Adds the change `delta_m` of a profile of river `river` whose water level is `level_m`;
    /// only cuts (negative changes) count.
    #[inline(always)]
    fn add(&mut self, river: u32, delta_m: f64, level_m: f64) {
        if delta_m >= 0.0 {
            return;
        }
        let entry = (delta_m, river, level_m);
        let kept = &mut self.rivers[..self.count];
        if let Some(own) = kept.iter_mut().find(|e| e.1 == river) {
            if cut_before(entry, *own) {
                *own = entry;
            }
            return;
        }
        if self.count < CONFLUENCE_RIVERS {
            self.rivers[self.count] = entry;
            self.count += 1;
            return;
        }
        // Full: the entry replaces the last in order if it comes before it.
        let mut last = 0;
        for k in 1..CONFLUENCE_RIVERS {
            if cut_before(self.rivers[last], self.rivers[k]) {
                last = k;
            }
        }
        if cut_before(entry, self.rivers[last]) {
            self.rivers[last] = entry;
        }
    }

    /// How much deeper than the hard minimum the polynomial smooth minimum of width `blend_m`
    /// cuts a node whose hard height is `hard_m` (Quilez, "smooth minimum"):
    /// `k / 4 max(1 - |a - b| / k, 0)^2` for the two deepest cuts `a` and `b`. The width `k` is a
    /// C1 soft minimum of `blend_m`, the shallower of the two cuts (so the join fades out
    /// continuously where either river's carve ends) and four times the height above the water
    /// plus the freeboard (so the join only rounds dry ground, the spur between the valleys, and
    /// never opens water outside the corridors or deepens a channel). The water is the higher
    /// level of the two deepest rivers, raised towards the level of each further river by a
    /// weight that falls from 1 where its cut equals the second deepest to 0 where it lies the
    /// soft minimum of `blend_m` and the second cut above it: so where a third river's cut
    /// overtakes the second's the two are weighted alike, and the height is continuous. At most
    /// `blend_m / 4`.
    #[inline(always)]
    fn extra_cut_m(&self, blend_m: f64, hard_m: f64) -> f64 {
        if self.count < 2 || blend_m <= 0.0 {
            return 0.0;
        }
        let kept = &self.rivers[..self.count];
        let (mut first, mut second) = if cut_before(kept[0], kept[1]) {
            (0, 1)
        } else {
            (1, 0)
        };
        for (k, &e) in kept.iter().enumerate().skip(2) {
            if cut_before(e, kept[first]) {
                second = first;
                first = k;
            } else if cut_before(e, kept[second]) {
                second = k;
            }
        }
        let (a, b) = (kept[first], kept[second]);
        // `b m(a / b)` with `m(x) = x - x^2 / 4` under 2 and 1 above is a C1 minimum of `a` and
        // `b` never over either, so the width meets its limits without a kink where one takes
        // over from another.
        let soft_min = |a: f64, b: f64| {
            let x = a / b;
            if x < 2.0 { b * (x - 0.25 * x * x) } else { b }
        };
        let width = soft_min(-b.0, blend_m);
        let pair = a.2.max(b.2);
        let mut water = pair;
        for (k, &e) in kept.iter().enumerate() {
            if k == first || k == second || e.2 <= pair {
                continue;
            }
            let x = ((e.0 - b.0) / width).clamp(0.0, 1.0);
            let weight = 1.0 - x * x * (3.0 - 2.0 * x);
            water = water.max(pair + weight * (e.2 - pair));
        }
        let room = hard_m - (water + FREEBOARD_M);
        if room <= 0.0 {
            return 0.0;
        }
        let k = soft_min(4.0 * room, width);
        let gap = b.0 - a.0;
        if gap >= k {
            return 0.0;
        }
        0.25 * (k - gap) * (k - gap) / k
    }
}

/// One segment's carve at a node: ground above `target` is lowered to it, ground under
/// `fill_target` (never above `target`) raised towards it by at most `cap`, both by the weight
/// [`Profile::weight`] of the height changed.
#[derive(Debug, Clone, Copy)]
struct Profile {
    /// Distance in metres from the channel's centre beyond the floodplain's edge, negative on
    /// the floodplain and in the channel.
    beyond_m: f64,
    /// The valley beyond the floodplain in metres: the band of a weight that bridges nothing.
    band0_m: f64,
    /// Half width in metres of the floodplain (the channel included).
    flat_m: f64,
    target: f64,
    fill_target: f64,
    cap: f64,
    /// Signed distance in metres from the channel's centre (positive to the left looking
    /// downstream), the waterline half width, the floodplain's half width, the bank asymmetry,
    /// the water level and the class at the nearest point: the river code (D57).
    across_m: f64,
    half_width_m: f64,
    floodplain_m: f64,
    bank: f64,
    level_m: f64,
    class: ReachClass,
    /// Index of the river in the atlas.
    river: u32,
    /// Share in 0 to 1 by which an escarpment fall's rock confines the band beyond the
    /// floodplain (D68): the band's weight falls by it.
    confine: f64,
    /// Share in 0 to 1 of an escarpment fall's gorge floor (D68), whose height term already
    /// cancels the noise.
    settled: f64,
}

impl Default for Profile {
    fn default() -> Self {
        Self {
            beyond_m: 0.0,
            band0_m: 0.0,
            flat_m: 0.0,
            target: 0.0,
            fill_target: 0.0,
            cap: 0.0,
            across_m: 0.0,
            half_width_m: 0.0,
            floodplain_m: 0.0,
            bank: 0.0,
            level_m: 0.0,
            class: ReachClass::Meandering,
            river: 0,
            confine: 0.0,
            settled: 0.0,
        }
    }
}

impl Profile {
    /// Weight in 0 to 1 of a change of `bridged_m` metres at the node (D52): the strength the
    /// level keeps of a valley as wide as the floodplain and its band ([`carve_strength`]), 1 on
    /// the floodplain and a smoothstep fall over the band ([`RiverShape::band_m`]) beyond it, so
    /// the change rises at most `valley_side_slope` per metre across the band. Continuous in the
    /// node's place and in the height.
    #[inline(always)]
    fn weight(&self, shape: &RiverShape, spacing_m: f64, bridged_m: f64) -> f64 {
        let band = shape.band_m(self.band0_m, bridged_m);
        let strength = carve_strength(2.0 * (self.flat_m + band), spacing_m);
        if self.beyond_m <= 0.0 {
            strength
        } else {
            strength * (1.0 - smoothstep(self.beyond_m / band.max(1e-9))) * (1.0 - self.confine)
        }
    }
}

/// The atlas hydrology of one node that steers the erosion filter (D54).
#[derive(Debug, Clone, Copy)]
struct NodeHydro {
    /// The atlas flow direction times the atlas slope (metres per metre, body axes, not yet on
    /// the tangent plane): downhill along the drainage, shorter where the flow converges or
    /// diverges, zero on the sea.
    downhill: DVec3,
    /// Height above the nearest drainage in metres, 0 on rivers, lakes and the sea.
    hand_m: f64,
    /// log10 of the drainage area in square metres.
    log_area: f64,
}

impl NodeHydro {
    /// No hydrology: on the drainage, no flow.
    const NONE: Self = Self {
        downhill: DVec3::ZERO,
        hand_m: 0.0,
        log_area: 0.0,
    };
}

/// The last atlas stencils a tile read, per channel: neighbouring nodes mostly share a cell.
struct StencilMemo {
    elevation_key: (u8, CubeFace, i32, i32),
    elevation: [f32; 16],
    roughness_key: (CubeFace, i32, i32),
    roughness: [f32; 16],
    hardness_key: (CubeFace, i32, i32),
    hardness: [f32; 16],
    moisture_key: (CubeFace, i32, i32),
    moisture: [f32; 16],
    hydro_key: (CubeFace, i32, i32),
    /// Flow x, y and z, slope, HAND and log drainage area (D54).
    hydro: [[f32; 16]; 6],
    /// Every HAND node of the stencil is 0 (the sea, a lake bed, a river vertex's surroundings).
    drainage: bool,
    lake_key: (CubeFace, i32, i32),
    lake: LakeCell,
}

impl StencilMemo {
    fn new() -> Self {
        Self {
            elevation_key: (u8::MAX, u8::MAX, 0, 0),
            elevation: [0.0; 16],
            roughness_key: (u8::MAX, 0, 0),
            roughness: [0.0; 16],
            hardness_key: (u8::MAX, 0, 0),
            hardness: [0.0; 16],
            moisture_key: (u8::MAX, 0, 0),
            moisture: [0.0; 16],
            hydro_key: (u8::MAX, 0, 0),
            hydro: [[0.0; 16]; 6],
            drainage: false,
            lake_key: (u8::MAX, 0, 0),
            lake: LakeCell::NONE,
        }
    }

    #[inline(always)]
    fn lake(
        &mut self,
        atlas: &PlanetAtlas,
        codes: &[LakeCode],
        face: CubeFace,
        i: i32,
        j: i32,
    ) -> &LakeCell {
        if self.lake_key != (face, i, j) {
            self.lake = LakeCell::read(atlas, codes, face, i, j);
            self.lake_key = (face, i, j);
        }
        &self.lake
    }

    /// The hydrology stencils of cell `(i, j)` and whether the cell lies on the drainage (every
    /// HAND node 0), in which case only the HAND stencil is read.
    #[inline(always)]
    fn hydro(
        &mut self,
        atlas: &PlanetAtlas,
        face: CubeFace,
        i: i32,
        j: i32,
    ) -> (&[[f32; 16]; 6], bool) {
        if self.hydro_key != (face, i, j) {
            const CHANNELS: [AtlasChannel; 4] = [
                AtlasChannel::FlowX,
                AtlasChannel::FlowY,
                AtlasChannel::FlowZ,
                AtlasChannel::Slope,
            ];
            self.hydro[4] = atlas.stencil(AtlasChannel::Hand, 0, face, i, j);
            self.drainage = self.hydro[4].iter().all(|&h| h == 0.0);
            if !self.drainage {
                for (out, channel) in self.hydro.iter_mut().zip(CHANNELS) {
                    *out = atlas.stencil(channel, 0, face, i, j);
                }
                self.hydro[5] = atlas.stencil(AtlasChannel::LogDrainageArea, 0, face, i, j);
            }
            self.hydro_key = (face, i, j);
        }
        (&self.hydro, self.drainage)
    }

    #[inline(always)]
    fn elevation(
        &mut self,
        atlas: &PlanetAtlas,
        mip: u8,
        face: CubeFace,
        i: i32,
        j: i32,
    ) -> &[f32; 16] {
        if self.elevation_key != (mip, face, i, j) {
            self.elevation = atlas.stencil(AtlasChannel::Elevation, mip, face, i, j);
            self.elevation_key = (mip, face, i, j);
        }
        &self.elevation
    }

    #[inline(always)]
    fn roughness(&mut self, atlas: &PlanetAtlas, face: CubeFace, i: i32, j: i32) -> &[f32; 16] {
        if self.roughness_key != (face, i, j) {
            self.roughness = atlas.stencil(AtlasChannel::Roughness, 0, face, i, j);
            self.roughness_key = (face, i, j);
        }
        &self.roughness
    }

    #[inline(always)]
    fn hardness(&mut self, atlas: &PlanetAtlas, face: CubeFace, i: i32, j: i32) -> &[f32; 16] {
        if self.hardness_key != (face, i, j) {
            self.hardness = atlas.stencil(AtlasChannel::Hardness, 0, face, i, j);
            self.hardness_key = (face, i, j);
        }
        &self.hardness
    }

    #[inline(always)]
    fn moisture(&mut self, atlas: &PlanetAtlas, face: CubeFace, i: i32, j: i32) -> &[f32; 16] {
        if self.moisture_key != (face, i, j) {
            self.moisture = atlas.stencil(AtlasChannel::Moisture, 0, face, i, j);
            self.moisture_key = (face, i, j);
        }
        &self.moisture
    }
}

/// The biome of the atlas table (D31) for land with the climate interpolated at the sample: the
/// temperature at the surface's height, the cooling the height above the sea level gives
/// (`lift_c`) and the moisture. Land whose sea level temperature is under the snow temperature
/// is snow before this is asked.
#[inline(always)]
pub(crate) fn land_biome(temperature_c: f64, lift_c: f64, moisture: f64, snow_c: f64) -> Biome {
    if temperature_c < snow_c {
        Biome::Ice
    } else if temperature_c < snow_c + TUNDRA_BAND_C {
        if lift_c >= ALPINE_MIN_LIFT_C {
            Biome::Alpine
        } else {
            Biome::Tundra
        }
    } else if temperature_c < COOL_BELOW_C {
        if moisture > BOREAL_ABOVE {
            Biome::Boreal
        } else {
            Biome::Tundra
        }
    } else if temperature_c < TEMPERATE_BELOW_C {
        if moisture > TEMPERATE_ABOVE {
            Biome::Temperate
        } else if moisture > GRASSLAND_ABOVE {
            Biome::Grassland
        } else {
            Biome::Desert
        }
    } else if moisture > TROPICAL_ABOVE {
        Biome::Tropical
    } else if moisture > SAVANNA_ABOVE {
        Biome::Savanna
    } else {
        Biome::Desert
    }
}

/// The surface material of a land biome (D34) on a moderate slope or a gentler one: the match
/// [`PlanetSampler`] applies after its snow and beach tests, shared with the biome blend (D45).
#[inline(always)]
pub(crate) fn land_surface_material(biome: Biome, moderate: bool) -> Material {
    match biome {
        Biome::Ice => Material::SNOW,
        Biome::Tundra => Material::TUNDRA,
        Biome::Alpine if moderate => Material::GRAVEL,
        Biome::Alpine => Material::ROCK,
        // Desert slopes are sand in the voxels; the ground cover blends red rock, scree and soil
        // onto them by slope and shape (M4.8, amending D34): a voxel switch to red rock at the
        // moderate slope printed blocks of a coarse level's voxel size seen from the air.
        Biome::Desert => Material::SAND,
        Biome::Savanna | Biome::Grassland => Material::DRY_GRASS,
        Biome::Boreal | Biome::Temperate | Biome::Tropical | Biome::Ocean => Material::GRASS,
    }
}

/// The atlas's river cell lists rebuilt for the valleys of D50 and their bands (D52): a
/// segment's valley reaches the width variation, the meander offset and the channel shift beyond
/// the atlas widths' valley ([`RiverShape::reach_m`] and `offset_max_m` over half the valley
/// width, at the widest point), and its band up to `valley_reach_max_m` beyond that, so the same
/// cell reach rule runs on widths grown to that reach.
fn widened_river_cells(
    atlas: &PlanetAtlas,
    params: &PlanetParams,
    shape: &RiverShape,
) -> RiverCells {
    let factor = params.terrain.valley_width_factor;
    let growth = ((shape.reach_m(1.0) + shape.offset_max_m(1.0)) / (0.5 * factor)).max(1.0);
    let band = 2.0 * shape.band_reach_m() / factor;
    let grown: Vec<River> = atlas
        .rivers()
        .iter()
        .map(|r| River {
            points: r
                .points
                .iter()
                .map(|p| RiverPoint {
                    // Rounded up through f32 by the relative margin.
                    width_m: ((f64::from(p.width_m) * growth + band) * (1.0 + 1e-6)) as f32,
                    ..*p
                })
                .collect(),
        })
        .collect();
    let mut cells = river_cells(&grown, factor, params.radius_m(), atlas.cells_per_face());
    // The per cell depth and floor bounds are the atlas's; only the lists are used here.
    cells.depth_m = Vec::new();
    cells.floor_m = Vec::new();
    cells
}

/// River constants of every level up to [`RIVER_LEVELS`]. `bridged_max_m` bounds every height a
/// valley's band bridges (the shape noise and the atlas relief).
fn river_levels(
    atlas: &PlanetAtlas,
    params: &PlanetParams,
    shape: &RiverShape,
    base_voxel_size_m: f64,
    bridged_max_m: f64,
) -> Vec<RiverLevel> {
    (0..RIVER_LEVELS)
        .map(|level| {
            let voxel = base_voxel_size_m * f64::from(1u32 << level);
            let finer = (level > 0).then_some(SPACING_MAX_OVER_MEAN * 0.5 * voxel);
            river_level(
                atlas,
                params,
                shape,
                SPACING_MAX_OVER_MEAN * voxel,
                finer,
                bridged_max_m,
            )
        })
        .collect()
}

/// River constants of a level of node spacing `spacing_m`, the gap estimate against the finer
/// level of `finer_spacing_m`. The carve of a level differs from the finer one's by the strength
/// shares they keep differently times the change the profile makes. A weight's strength reads
/// the width of the floodplain and the band of the change it bridges ([`Profile::weight`]), and
/// a band under `valley_reach_max_m` bridges at most `valley_side_slope / 1.5` of its width: so
/// where the two levels keep different shares (a width under four coarse spacings) the change is
/// at most `valley_side_slope / 1.5` of four spacings, and only a band capped at
/// `valley_reach_max_m` under four spacings bridges more (up to `bridged_max_m`). The channel's
/// share keeps the depth term: the bed lies at most `depth_gain_max` times the atlas depth below
/// the level. The strengths are piecewise linear in the width, so their differences peak at a
/// kink or an end of the width range the variation spans. Where two rivers carve at the finer
/// level their cuts may join by the smooth minimum ([`ConfluenceCuts::extra_cut_m`]), which
/// cuts at most `confluence_blend_m / 4` below the hard minimum at either level, so the gap
/// grows by that much: the join's width follows the cuts and the height above the water, both
/// of which move between the levels, and nothing tighter bounds it without the node's cuts.
fn river_level(
    atlas: &PlanetAtlas,
    params: &PlanetParams,
    shape: &RiverShape,
    spacing_m: f64,
    finer_spacing_m: Option<f64>,
    bridged_max_m: f64,
) -> RiverLevel {
    let factor = params.terrain.valley_width_factor;
    let width_gain = shape.width_gain_max();
    let band_max = shape.band_reach_m();
    let mut out = RiverLevel {
        carves: false,
        floor_m: f64::MAX,
        depth_m: 0.0,
        gap_m: 0.0,
    };
    // A band that is not a whole valley at the coarse level bridges at most this.
    let uncapped = shape.side_slope / 1.5 * 2.0 * spacing_m;
    let mut fine_carving = 0usize;
    for river in atlas.rivers() {
        let mut carves = false;
        let mut fine_carves = false;
        let mut floor = f64::MAX;
        let mut deepest = 0.0f64;
        for (k, p) in river.points.iter().enumerate() {
            let (width, depth) = (f64::from(p.width_m), f64::from(p.depth_m));
            // A point carries the pools of the segments either side of it.
            let last = river.points.len().saturating_sub(1);
            let falls = (k > 0 && shape.may_fall(&river.points, k - 1))
                || (k < last && shape.may_fall(&river.points, k));
            let valley_half = 0.5 * factor * width * width_gain;
            carves |= carve_strength(2.0 * (valley_half + band_max), spacing_m) > 0.0;
            let bound = shape.depth_bound_m(depth, falls);
            floor = floor.min(f64::from(p.level_m) - bound);
            deepest = deepest.max(bound);
            if let Some(fine) = finer_spacing_m {
                fine_carves |= carve_strength(2.0 * (valley_half + band_max), fine) > 0.0;
                let (narrow, wide) = (width * (1.0 - shape.width_variation), width * width_gain);
                let kinks = [2.0, 4.0]
                    .into_iter()
                    .flat_map(|k| [k * spacing_m, k * fine]);
                let mut dc = 0.0f64;
                for w in [narrow, wide]
                    .into_iter()
                    .chain(kinks.filter(|w| (narrow..=wide).contains(w)))
                {
                    dc = dc.max(carve_strength(w, fine) - carve_strength(w, spacing_m));
                }
                let differs = |w: f64| carve_strength(w, fine) - carve_strength(w, spacing_m);
                // The narrowest valley the variation gives: a band from it under four spacings
                // is kept differently; the capped band is as wide as the floodplain plus the cap.
                let narrow_valley = factor * narrow;
                let banded = if narrow_valley < 4.0 * spacing_m {
                    uncapped
                } else {
                    0.0
                };
                let capped = differs(2.0 * (0.5 * narrow + band_max)).max(0.0) * bridged_max_m;
                let term = banded.max(capped).max(dc * bound);
                out.gap_m = out.gap_m.max(term);
            }
        }
        if carves {
            out.carves = true;
            out.floor_m = out.floor_m.min(floor);
            out.depth_m = out.depth_m.max(deepest);
        }
        fine_carving += usize::from(fine_carves);
    }
    if fine_carving >= 2 {
        out.gap_m += 0.25 * shape.confluence_blend_m.max(0.0);
    }
    out
}

#[path = "planet_flora.rs"]
pub(crate) mod flora_surface;
#[path = "planet_lakes.rs"]
mod lakes;
#[path = "planet_landmarks.rs"]
mod landmarks;

use lakes::{LakeCell, LakeNode};

#[cfg(test)]
#[path = "planet_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "lake_tests.rs"]
mod lake_tests;

#[cfg(test)]
#[path = "erosion_tests.rs"]
mod erosion_tests;
