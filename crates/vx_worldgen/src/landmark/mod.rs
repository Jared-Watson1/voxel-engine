//! Landmarks as recipes of natural processes (D68): the [`Recipe`] trait, the [`LandmarkTable`]
//! with its spatial index, and the two build stages of the atlas that place them.
//!
//! A recipe is a chain of processes written as functions of local fields. In the atlas build it
//! proposes candidate sites from an [`AtlasView`] of the planet (tectonics, provinces and their
//! rock, elevation, events, and after the hydrology the drainage and climate); the stage keeps
//! the best sites with spacing and writes each landmark's large form into the atlas elevation
//! through an [`ElevationGrid`], so the far levels show it. At runtime the planet sampler asks
//! the landmarks whose footprint reaches a node for their height term (joined to the node
//! function after the shape noise and before the river carve, so rivers carve through them),
//! for a bounded signed distance term (overhangs, arches, boulders) and for a material term.
//!
//! The atlas keeps the per node elevation each landmark wrote (`Geology::landmark_m`); the
//! sampler subtracts its interpolant and adds the recipe's own [`Recipe::height_term`] instead,
//! so the near levels show the sharp form and the far levels its atlas resolution blur, and the
//! two never disagree by more than that blur (rule 6). Both evaluate the same function: the
//! default [`Recipe::write_elevation`] samples [`Recipe::height_term`] at the atlas nodes.
//!
//! # Stages (D68, amending D51)
//!
//! [`RecipeStage::PreHydrology`] forms change where water goes (volcanic edifices, calderas,
//! craters, hotspot swells, rift scarps, monoliths): they are written after the erosion solve
//! and before the priority flood, the drainage, the rivers and the lakes, so rivers route around
//! cones, fill craters and spill over rims. Their view has no drainage or climate.
//! [`RecipeStage::PostHydrology`] forms are made by water (canyons, scarp retreat, falls, karst,
//! glacial valleys): they read the drainage and climate and write their large scale part into
//! the stored elevation before the mips; the climate and biomes are not recomputed after them.
//!
//! # How to add a recipe
//!
//! 1. Write a module `landmark/<name>.rs` with a unit struct implementing [`Recipe`]. Cite the
//!    calibration sources of its sizes and conditions in the module documentation (D68).
//! 2. Its [`LandmarkKind`] already exists (one per recipe of the design); return your struct
//!    from [`LandmarkKind::recipe`] in place of `None`. That is the whole registration: both
//!    stages and the sampler iterate the kinds in id order.
//! 3. [`Recipe::candidates`] scans the [`AtlasView`] in vertex index order (never a hash map,
//!    D5) and returns sites with a score; draw every random value from a generator seeded by
//!    the `seed` argument (already derived per kind) and the vertex index. Put everything the
//!    form needs into [`LandmarkParams`] (a seed and sixteen floats whose meaning the recipe
//!    documents): the height, distance and material terms read only the landmark, never the
//!    atlas, so the build and the sampler agree.
//! 4. [`Recipe::height_term`] is the metres the form adds to the ground at a point, given the
//!    ground without any landmark; zero outside `footprint_m` (the sampler never asks there) and
//!    continuous, with [`Recipe::height_bounds_m`] bounding it: the surface bounds of the octree
//!    widen by that much inside the footprint only.
//! 5. Optional: [`Recipe::sdf_bounds`] and [`Recipe::sdf_term`] for overhangs (the sampler
//!    evaluates the term only inside the bounds, which must lie inside the footprint), and
//!    [`Recipe::material_term`] for bare rock or scree on the form. Rock colour comes from the
//!    province's rock column per pixel; a form of its own rock adds an intrusion province
//!    ([`ElevationGrid::add_intrusion`]) in its [`Recipe::write_elevation`].
//!    Thin or steep forms need care across levels (rule 6): a heightfield cannot hold a
//!    vertical wall or a form narrower than about two node spacings (its grid rings into
//!    crumbs), so widen and lower such a form by [`TermPoint::spacing_m`]; build walls and
//!    overhangs as the signed distance term and leave it out of levels too coarse for it with
//!    [`Recipe::sdf_max_voxel_m`]. Chunks meeting a footprint or the distance bounds build all
//!    their transition slabs ([`crate::PlanetSampler::chunk_gap_m`]), so the levels may differ
//!    there by any amount without a seam. The arch ([`arch`]) is the worked example of both.
//! 6. Tests next to the recipe: two seeds or two planets give visibly different instances, the
//!    form shows in [`crate::PlanetSampler::height_m`] and the atlas elevation, and the chunk
//!    gate holds inside and outside the footprint (`vx_tools bench-chunk`).
//!
//! The monolith ([`monolith`]) is the worked example.

pub mod arch;
pub mod canyon;
pub mod crater;
pub mod falls;
pub mod glacial;
pub mod karst;
pub(crate) mod lakes;
pub mod mesa;
pub mod monolith;
pub(crate) mod profile;
pub mod seacliff;
pub mod volcano;

use std::collections::BTreeSet;

use glam::DVec3;
use vx_core::PlanetParams;
use vx_voxel::Material;

use crate::atlas::{FaceGrids, SphereGraph, node_direction};
use crate::geology::{
    BoundaryClass, Events, MAX_PROVINCES, Province, VertexTectonics, intrusion_province,
};
use crate::rock::RockFamily;
use crate::seed::{STREAM_LANDMARKS, derive_seed64, splitmix64};

/// The landmark recipes of the design (D68), one kind per recipe. The `u8` value is stored in
/// the atlas file; new kinds append.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum LandmarkKind {
    /// An incised canyon through layered rock (phase 2, R1).
    Canyon = 1,
    /// Mesas, buttes and pillars under a caprock (R1).
    Mesa = 2,
    /// Escarpment falls over a hard lip (R3).
    Falls = 3,
    /// A shield, cone or fissure volcano (R2).
    Volcano = 4,
    /// An impact crater (R2).
    Crater = 5,
    /// Glacial valleys, cirques and horns (R4).
    Glacial = 6,
    /// Tower karst and sinks (R4).
    Karst = 7,
    /// A lone dome or inselberg of hard rock over a worn plain (phase 1, [`monolith`]).
    Monolith = 8,
    /// Sea cliffs, arches and stacks (R3).
    SeaCliff = 9,
    /// Arches and fins (R5).
    Arch = 10,
    /// Salt flats of closed basins.
    SaltFlat = 11,
    /// Dune seas.
    Dunes = 12,
}

impl LandmarkKind {
    /// Number of kinds.
    pub const COUNT: usize = 12;
    /// Every kind in id order: the order the stages run them in.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Canyon,
        Self::Mesa,
        Self::Falls,
        Self::Volcano,
        Self::Crater,
        Self::Glacial,
        Self::Karst,
        Self::Monolith,
        Self::SeaCliff,
        Self::Arch,
        Self::SaltFlat,
        Self::Dunes,
    ];

    /// The kind stored as `v`, `None` for an unknown value.
    pub fn from_u8(v: u8) -> Option<Self> {
        Self::ALL.iter().copied().find(|k| *k as u8 == v)
    }

    /// Lower case name for tools and logs.
    pub fn name(self) -> &'static str {
        match self {
            Self::Canyon => "canyon",
            Self::Mesa => "mesa",
            Self::Falls => "falls",
            Self::Volcano => "volcano",
            Self::Crater => "crater",
            Self::Glacial => "glacial",
            Self::Karst => "karst",
            Self::Monolith => "monolith",
            Self::SeaCliff => "sea cliff",
            Self::Arch => "arch",
            Self::SaltFlat => "salt flat",
            Self::Dunes => "dunes",
        }
    }

    /// The recipe of the kind, `None` while it is not built. The registration point of the
    /// recipes: a phase 2 recipe replaces its `None` here.
    pub fn recipe(self) -> Option<&'static dyn Recipe> {
        match self {
            Self::Canyon => Some(&canyon::Canyon),
            Self::Mesa => Some(&mesa::Mesa),
            Self::Glacial => Some(&glacial::Glacial),
            Self::Karst => Some(&karst::Karst),
            Self::Monolith => Some(&monolith::Monolith),
            Self::Arch => Some(&arch::Arch),
            Self::Volcano => Some(&volcano::Volcano),
            Self::Crater => Some(&crater::Crater),
            Self::Falls => Some(&falls::Falls),
            Self::SeaCliff => Some(&seacliff::SeaCliff),
            _ => None,
        }
    }
}

/// A line of recipe specific detail for the tools (R3: falls and sea cliffs), `None` for kinds
/// without one.
pub fn detail(lm: &Landmark) -> Option<String> {
    match lm.kind {
        LandmarkKind::Falls => Some(falls::describe(lm)),
        LandmarkKind::SeaCliff => Some(seacliff::describe(lm)),
        _ => None,
    }
}

/// A place to stand and a point to look at for a screenshot of the landmark (unit directions),
/// for the tools; `None` for kinds without one.
pub fn viewpoint(lm: &Landmark, radius_m: f64) -> Option<(DVec3, DVec3)> {
    match lm.kind {
        LandmarkKind::Falls => Some(falls::viewpoint(lm, radius_m)),
        LandmarkKind::SeaCliff => Some(seacliff::viewpoint(lm, radius_m)),
        _ => None,
    }
}

/// When a recipe runs in the atlas build (D68, amending D51).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RecipeStage {
    /// After the erosion solve, before the drainage: the form steers the rivers and holds lakes.
    PreHydrology,
    /// After the hydrology and climate, before the mips: the form reads the drainage.
    PostHydrology,
}

/// The values a recipe stores per landmark: a seed and sixteen numbers whose meaning the recipe
/// documents. Everything the height, distance and material terms read must be here.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LandmarkParams {
    /// Seed of the landmark's own details.
    pub seed: u64,
    /// Recipe defined values.
    pub values: [f32; 16],
}

/// A site a recipe proposes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LandmarkSite {
    /// Unit direction of the landmark's centre.
    pub dir: DVec3,
    /// Radius in metres outside which the landmark changes nothing.
    pub footprint_m: f64,
    /// Higher is better; the stage keeps the best sites first.
    pub score: f32,
    /// The recipe's values.
    pub params: LandmarkParams,
}

/// A placed landmark.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Landmark {
    /// Index in [`LandmarkTable::landmarks`].
    pub id: u32,
    /// Its recipe.
    pub kind: LandmarkKind,
    /// Unit direction of its centre, body fixed frame.
    pub dir: DVec3,
    /// Radius in metres outside which it changes nothing.
    pub footprint_m: f64,
    /// Atlas elevation at the centre before the landmark was written, metres above the sea
    /// level: the datum of its local frame.
    pub base_m: f32,
    /// The site's score.
    pub score: f32,
    /// The recipe's values.
    pub params: LandmarkParams,
}

impl Landmark {
    /// The landmark's tangent frame: unit east and north at its centre (north towards the body
    /// y axis, the planet's north, or the z axis within about 2.6 degrees of a pole).
    pub fn frame(&self) -> (DVec3, DVec3) {
        let up = self.dir;
        let axis = if up.y.abs() < 0.999 {
            DVec3::Y
        } else {
            DVec3::Z
        };
        let north = (axis - up * up.dot(axis)).normalize();
        (north.cross(up), north)
    }

    /// The point at unit direction `dir` in the landmark's frame, `ground_m` the ground there
    /// without any landmark.
    pub fn term_point(&self, dir: DVec3, radius_m: f64, ground_m: f64) -> TermPoint {
        let (east, north) = self.frame();
        let along = dir - self.dir * dir.dot(self.dir);
        TermPoint {
            dir,
            east_m: radius_m * dir.dot(east),
            north_m: radius_m * dir.dot(north),
            distance_m: radius_m * along.length(),
            ground_m,
            spacing_m: 0.0,
        }
    }

    /// Body fixed metres of a point given in the landmark's local frame (x east, y north, z up
    /// from the radius `radius_m + base_m`).
    pub fn to_body(&self, local: DVec3, radius_m: f64) -> DVec3 {
        let (east, north) = self.frame();
        east * local.x + north * local.y + self.dir * (radius_m + f64::from(self.base_m) + local.z)
    }

    /// A body fixed point in the landmark's local frame (the inverse of [`Landmark::to_body`]
    /// on the tangent plane: x and y along east and north, z along the centre's up).
    pub fn to_local(&self, p_body_m: DVec3, radius_m: f64) -> DVec3 {
        let (east, north) = self.frame();
        DVec3::new(
            p_body_m.dot(east),
            p_body_m.dot(north),
            p_body_m.dot(self.dir) - radius_m - f64::from(self.base_m),
        )
    }
}

/// Where a height or material term is evaluated, in the landmark's tangent frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TermPoint {
    /// Unit direction of the point.
    pub dir: DVec3,
    /// Metres east of the centre on the tangent plane (`R` times the direction's east
    /// component).
    pub east_m: f64,
    /// Metres north of the centre on the tangent plane.
    pub north_m: f64,
    /// Metres from the centre on the tangent plane (`R sin` of the angle).
    pub distance_m: f64,
    /// The ground without any landmark, metres above the sea level: the atlas, the shape noise
    /// and the erosion filter at the node (the atlas alone in the build).
    pub ground_m: f64,
    /// Node spacing in metres of the grid the height term is sampled on: the level's in the
    /// sampler, the atlas vertex spacing in the build, 0 from [`Landmark::term_point`] and for
    /// material queries. The grid's interpolant cannot hold a form much narrower than two
    /// spacings; a recipe with thin forms widens them to about that (and lowers them to keep
    /// their volume) so a coarse level shows a broad low form instead of a sliver that breaks
    /// into fragments between its samples. Coarse levels already differ from fine ones inside
    /// footprints ([`crate::PlanetSampler::chunk_gap_m`]).
    pub spacing_m: f64,
}

/// A bounded signed distance term (metres, negative inside the solid) and how it joins the
/// terrain's field.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SdfTerm {
    /// Rock added where the term is negative: `min(terrain, term)`.
    Union(f64),
    /// Rock removed where the term is negative: `max(terrain, -term)`.
    Subtract(f64),
}

/// The bounding sphere of a recipe's signed distance term in the landmark's local frame (see
/// [`Landmark::to_body`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SdfBounds {
    /// Centre, local metres.
    pub centre: DVec3,
    /// Radius, metres.
    pub radius_m: f64,
}

/// A solid sample asking for its material.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaterialQuery {
    /// The sample in the landmark's tangent frame (`ground_m` is the surface height there).
    pub at: TermPoint,
    /// Depth below the surface, metres.
    pub depth_m: f64,
    /// Slope of the surface (rise over run).
    pub slope: f64,
    /// Whether the sample is solid because of the landmark's signed distance term.
    pub in_sdf: bool,
}

/// A small body of standing water a landmark holds (a cirque tarn, a cenote), centred on an atlas
/// node: the build writes `level_m` into the water level channel at that node and the water depth
/// map takes `allowance_m` there in place of the generic allowance, so the water fills the
/// landmark's basin and not every hollow under the level within the node's cells (D56).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LandmarkWater {
    /// Unit direction of the body's centre: an atlas node's direction, so the build and the
    /// runtime pick the same node.
    pub dir: DVec3,
    /// Water surface, metres above the sea level.
    pub level_m: f64,
    /// Deepest the water may lie under its level at the node, metres; above the basin's depth, as
    /// the allowance falls towards the nodes around it.
    pub allowance_m: f64,
    /// Distance from the centre where the allowance reaches zero, metres: past the body's shore
    /// and short of the next lower ground.
    pub reach_m: f64,
}

/// A landform recipe (D68). See the module documentation for how to add one.
pub trait Recipe: Sync {
    /// The kind this recipe builds.
    fn kind(&self) -> LandmarkKind;

    /// When it runs in the atlas build.
    fn stage(&self) -> RecipeStage;

    /// Most landmarks of this kind on a planet with `params` at `landmark_density` 1.
    fn max_count(&self, params: &PlanetParams) -> usize;

    /// Least distance in metres between two landmarks of this kind (any two landmarks also keep
    /// their footprints apart).
    fn min_spacing_m(&self, params: &PlanetParams) -> f64;

    /// Candidate sites, in a deterministic order (scan the view in vertex index order).
    fn candidates(
        &self,
        view: &AtlasView<'_>,
        params: &PlanetParams,
        seed: u64,
    ) -> Vec<LandmarkSite>;

    /// Writes the large form into the atlas elevation. The default samples
    /// [`Recipe::height_term`] at every node of the footprint, which keeps the atlas and the
    /// sampler consistent; override to add an intrusion province or to change other channels
    /// as well (then still write the height through [`ElevationGrid::add_m`]).
    fn write_elevation(&self, grid: &mut ElevationGrid<'_>, landmark: &Landmark) {
        write_height_terms(self, grid, landmark);
    }

    /// Metres the form adds to the ground at `at`: continuous, zero at and beyond the footprint,
    /// within [`Recipe::height_bounds_m`]. A pure function of the landmark and the point.
    fn height_term(&self, landmark: &Landmark, at: &TermPoint) -> f64;

    /// The lowest (at most 0) and highest (at least 0) [`Recipe::height_term`] can return.
    fn height_bounds_m(&self, landmark: &Landmark) -> (f64, f64);

    /// The bounding sphere of the signed distance term, `None` without one (the default).
    fn sdf_bounds(&self, _landmark: &Landmark) -> Option<SdfBounds> {
        None
    }

    /// The signed distance term at `local` (the landmark's local frame, metres): called only
    /// inside [`Recipe::sdf_bounds`]; a distance with a gradient of at most 1 that is positive
    /// (for a union) or negative (for a subtraction) beyond two voxels inside the bounds'
    /// surface, so the field is continuous where the sampler stops asking.
    fn sdf_term(&self, _landmark: &Landmark, _local: DVec3) -> Option<SdfTerm> {
        None
    }

    /// The coarsest voxel size (metres) of a level at which the sampler joins the signed
    /// distance term; coarser levels leave it out, so a form thinner than they resolve (a
    /// lintel, a fin's window, a tor's corestones) vanishes whole instead of breaking into
    /// floating fragments or holes. The default joins it at every level the hooks run at.
    fn sdf_max_voxel_m(&self, _landmark: &Landmark) -> f64 {
        f64::INFINITY
    }

    /// The material of a solid sample on the form, `None` to keep the terrain's.
    fn material_term(&self, _landmark: &Landmark, _query: &MaterialQuery) -> Option<Material> {
        None
    }

    /// Standing water bodies the form holds, each centred on an atlas node of a planet of mean
    /// radius `radius_m` (none by default). A pure function of the landmark.
    fn water_bodies(&self, _landmark: &Landmark, _radius_m: f64) -> Vec<LandmarkWater> {
        Vec::new()
    }
}

/// The unit direction of the point `east_m`, `north_m` of `landmark`'s tangent frame (the inverse
/// of the projection in [`Landmark::term_point`]).
pub fn local_dir(landmark: &Landmark, east_m: f64, north_m: f64, radius_m: f64) -> DVec3 {
    let (east, north) = landmark.frame();
    let x = east_m / radius_m;
    let y = north_m / radius_m;
    let up = (1.0 - x * x - y * y).max(0.0).sqrt();
    (landmark.dir * up + east * x + north * y).normalize()
}

/// The direction of the atlas node nearest to `dir` on a grid of `cells` cells per face edge.
pub(crate) fn snap_to_node(dir: DVec3, cells: u32) -> DVec3 {
    let (face, x, y) = crate::atlas::locate(dir);
    let (i, j) = crate::atlas::pyramid::nearest_node_of(cells, x, y);
    node_direction(face, cells as i32, i, j)
}

/// The default [`Recipe::write_elevation`]: the height term sampled at the footprint's nodes.
pub fn write_height_terms<R: Recipe + ?Sized>(
    recipe: &R,
    grid: &mut ElevationGrid<'_>,
    landmark: &Landmark,
) {
    for v in grid.nodes_within(landmark.dir, landmark.footprint_m) {
        let mut at = landmark.term_point(grid.dir(v), grid.radius_m(), grid.ground_m(v));
        at.spacing_m = grid.spacing_m();
        let dh = recipe.height_term(landmark, &at);
        grid.add_m(v, dh);
    }
}

/// The drainage at one vertex, for post hydrology recipes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VertexDrainage {
    /// `log10` of the drainage area in square metres.
    pub log10_area_m2: f64,
    /// Discharge in cubic metres per second.
    pub discharge_m3_s: f64,
    /// Strahler order, 0 off the stream network.
    pub strahler: u8,
    /// Whether the vertex lies in a lake.
    pub lake: bool,
}

/// The per vertex hydrology and climate a post hydrology view carries.
pub(crate) struct ViewHydro<'a> {
    pub(crate) log_area: &'a [f32],
    pub(crate) discharge: &'a [f64],
    pub(crate) strahler: &'a [u8],
    pub(crate) lake: &'a [u32],
    pub(crate) temperature_c: &'a [f32],
    pub(crate) moisture: &'a [f32],
    /// The drainage network of the final surface (receivers, donors, areas).
    pub(crate) network: &'a crate::atlas::erosion::Network,
    /// The filled surface: a river's level at each of its vertices.
    pub(crate) fill: &'a [f64],
    /// Sea vertices.
    pub(crate) sea: &'a [bool],
    /// Drainage area in square metres from which a vertex carries a river.
    pub(crate) river_threshold_m2: f64,
}

/// The planet as recipes see it in the atlas build: per vertex fields of the sphere graph
/// (about `6 cells^2` vertices, `AtlasParams::cells_per_face` cells per face edge).
pub struct AtlasView<'a> {
    pub(crate) graph: &'a SphereGraph,
    pub(crate) elevation_m: &'a [f64],
    pub(crate) tectonics: &'a VertexTectonics,
    pub(crate) province: &'a [u8],
    pub(crate) provinces: &'a [Province],
    pub(crate) hardness: &'a [f64],
    pub(crate) events: &'a Events,
    pub(crate) hydro: Option<ViewHydro<'a>>,
    pub(crate) rivers: &'a [crate::atlas::River],
}

impl AtlasView<'_> {
    /// Number of vertices; vertices are `0..vertex_count()`.
    pub fn vertex_count(&self) -> usize {
        self.graph.len()
    }

    /// Planet mean radius in metres.
    pub fn radius_m(&self) -> f64 {
        self.graph.radius_m
    }

    /// Mean distance between neighbouring vertices in metres (1.84 km at the defaults).
    pub fn spacing_m(&self) -> f64 {
        self.graph.spacing_m
    }

    /// Unit direction of vertex `v`.
    pub fn dir(&self, v: usize) -> DVec3 {
        self.graph.dirs[v]
    }

    /// Atlas cells per face edge.
    pub fn cells(&self) -> u32 {
        self.graph.cells
    }

    /// The vertex nearest to `dir`.
    pub fn vertex_near(&self, dir: DVec3) -> usize {
        self.graph.vertex_near(dir) as usize
    }

    /// The neighbours of `v`.
    pub fn neighbours(&self, v: usize) -> &[u32] {
        self.graph.neighbours_of(v).0
    }

    /// Elevation above the sea level, metres (the sea at or under 0).
    pub fn elevation_m(&self, v: usize) -> f64 {
        self.elevation_m[v]
    }

    /// Steepest slope (rise over run) from `v` to a neighbour.
    pub fn slope(&self, v: usize) -> f64 {
        let (nbrs, lens) = self.graph.neighbours_of(v);
        nbrs.iter()
            .zip(lens)
            .map(|(&u, &l)| {
                (self.elevation_m[u as usize] - self.elevation_m[v]).abs() / f64::from(l)
            })
            .fold(0.0, f64::max)
    }

    /// Plate id.
    pub fn plate(&self, v: usize) -> u8 {
        self.tectonics.plate[v]
    }

    /// Whether the vertex lies on continental crust.
    pub fn continental(&self, v: usize) -> bool {
        self.tectonics.continental[v]
    }

    /// Class of the nearest plate boundary within reach.
    pub fn boundary_class(&self, v: usize) -> BoundaryClass {
        BoundaryClass::from_u8(self.tectonics.class[v])
    }

    /// Distance along the plate to the nearest boundary, metres, capped at the reach (200 km at
    /// 600 km).
    pub fn boundary_distance_m(&self, v: usize) -> f64 {
        f64::from(self.tectonics.distance_m[v])
    }

    /// The reach the boundary distance is capped at, metres.
    pub fn boundary_reach_m(&self) -> f64 {
        f64::from(self.tectonics.reach_m)
    }

    /// Uplift rate as a share of the reference rate.
    pub fn uplift(&self, v: usize) -> f64 {
        f64::from(self.tectonics.uplift[v])
    }

    /// Rock hardness of the atlas channel, 0 to 1.
    pub fn hardness(&self, v: usize) -> f64 {
        self.hardness[v]
    }

    /// The province of the vertex.
    pub fn province(&self, v: usize) -> &Province {
        &self.provinces[usize::from(self.province[v]).min(self.provinces.len() - 1)]
    }

    /// Every province.
    pub fn provinces(&self) -> &[Province] {
        self.provinces
    }

    /// The hotspots.
    pub fn hotspots(&self) -> &[crate::geology::Hotspot] {
        &self.tectonics.hotspots
    }

    /// Volcanoes, craters and (after the climate) ice caps.
    pub fn events(&self) -> &Events {
        self.events
    }

    /// The drainage at `v`; `None` in the pre hydrology stage.
    pub fn drainage(&self, v: usize) -> Option<VertexDrainage> {
        self.hydro.as_ref().map(|h| VertexDrainage {
            log10_area_m2: f64::from(h.log_area[v]),
            discharge_m3_s: h.discharge[v],
            strahler: h.strahler[v],
            lake: h.lake[v] != u32::MAX,
        })
    }

    /// Whether `v` carries one of the atlas rivers (land, off lakes, drainage area over the
    /// river threshold); `false` in the pre hydrology stage.
    pub fn is_river(&self, v: usize) -> bool {
        self.hydro.as_ref().is_some_and(|h| {
            !h.sea[v] && h.lake[v] == u32::MAX && h.network.area_m2[v] >= h.river_threshold_m2
        })
    }

    /// The vertex `v` drains into; `None` on the sea and in the pre hydrology stage.
    pub fn downstream(&self, v: usize) -> Option<usize> {
        let h = self.hydro.as_ref()?;
        let r = h.network.receiver[v];
        (r != u32::MAX).then_some(r as usize)
    }

    /// The main river upstream of river vertex `v`: the river donor with the largest drainage
    /// area, the vertex the atlas rivers continue up through (`None` at a source).
    pub fn upstream_main(&self, v: usize) -> Option<usize> {
        let h = self.hydro.as_ref()?;
        let mut best = None;
        let mut best_area = f64::MIN;
        for &d in h.network.donors_of(v) {
            let d = d as usize;
            if self.is_river(d) && h.network.area_m2[d] > best_area {
                best_area = h.network.area_m2[d];
                best = Some(d);
            }
        }
        best
    }

    /// The vertices draining directly into `v` (donor lists in index order); empty in the pre
    /// hydrology stage.
    pub fn donors(&self, v: usize) -> &[u32] {
        self.hydro.as_ref().map_or(&[], |h| h.network.donors_of(v))
    }

    /// The water level of a river at its vertex `v`, metres above the sea level (the filled
    /// surface the atlas rivers take their level from); `None` in the pre hydrology stage.
    pub fn river_level_m(&self, v: usize) -> Option<f64> {
        self.hydro.as_ref().map(|h| h.fill[v])
    }

    /// The traced rivers with their discharge and hydraulic geometry (the atlas's
    /// [`crate::PlanetAtlas::rivers`], same indices); empty in the pre hydrology stage.
    pub fn rivers(&self) -> &[crate::atlas::River] {
        self.rivers
    }

    /// Annual mean temperature (Celsius) and moisture (0 to 1) at `v`; `None` in the pre
    /// hydrology stage.
    pub fn climate(&self, v: usize) -> Option<(f64, f64)> {
        self.hydro
            .as_ref()
            .map(|h| (f64::from(h.temperature_c[v]), f64::from(h.moisture[v])))
    }
}

/// The atlas elevation as a recipe writes it, per vertex of the sphere graph.
pub struct ElevationGrid<'a> {
    pub(crate) graph: &'a SphereGraph,
    pub(crate) elevation: &'a mut [f64],
    pub(crate) contribution: &'a mut [f64],
    pub(crate) province: &'a mut [u8],
    pub(crate) provinces: &'a mut Vec<Province>,
    pub(crate) seed: u64,
    /// The per vertex water level (metres, [`crate::PlanetAtlas::NO_WATER`] where dry) in the post
    /// hydrology stage, `None` before the drainage computes it.
    pub(crate) water: Option<&'a mut [f32]>,
}

impl ElevationGrid<'_> {
    /// Planet mean radius in metres.
    pub fn radius_m(&self) -> f64 {
        self.graph.radius_m
    }

    /// Mean vertex spacing in metres.
    pub fn spacing_m(&self) -> f64 {
        self.graph.spacing_m
    }

    /// The vertices within `radius_m` of `dir` (along the tangent plane), in index order.
    pub fn nodes_within(&self, dir: DVec3, radius_m: f64) -> Vec<u32> {
        let limit = radius_m / self.graph.radius_m;
        let inside = |v: u32| {
            let d = self.graph.dirs[v as usize];
            d.dot(dir) > 0.0 && (d - dir * d.dot(dir)).length() <= limit
        };
        let start = self.graph.vertex_near(dir);
        let mut seen: BTreeSet<u32> = BTreeSet::new();
        let mut out: BTreeSet<u32> = BTreeSet::new();
        let mut work = vec![start];
        seen.insert(start);
        while let Some(v) = work.pop() {
            // The start always expands, so a footprint smaller than a cell still finds the
            // nodes around it.
            if !inside(v) && v != start {
                continue;
            }
            if inside(v) {
                out.insert(v);
            }
            for &u in self.graph.neighbours_of(v as usize).0 {
                if seen.insert(u) {
                    work.push(u);
                }
            }
        }
        out.into_iter().collect()
    }

    /// Unit direction of vertex `v`.
    pub fn dir(&self, v: u32) -> DVec3 {
        self.graph.dirs[v as usize]
    }

    /// The vertex nearest to `dir`.
    pub fn vertex_near(&self, dir: DVec3) -> u32 {
        self.graph.vertex_near(dir)
    }

    /// The elevation of `v` without what landmarks wrote, metres above the sea level.
    pub fn ground_m(&self, v: u32) -> f64 {
        self.elevation[v as usize] - self.contribution[v as usize]
    }

    /// The elevation of `v` with what landmarks wrote so far, metres above the sea level.
    pub fn elevation_m(&self, v: u32) -> f64 {
        self.elevation[v as usize]
    }

    /// Sets the water level of `v` (metres above the sea level); ignored before the drainage
    /// (the pre hydrology stage), whose fill computes the water itself.
    pub fn set_water_level_m(&mut self, v: u32, level_m: f64) {
        if let Some(w) = self.water.as_deref_mut() {
            w[v as usize] = level_m as f32;
        }
    }

    /// Sets the water level at the atlas node nearest to `dir` (the vertex of that node).
    pub fn set_water_level_at(&mut self, dir: DVec3, level_m: f64) {
        let cells = self.graph.cells;
        let (face, x, y) = crate::atlas::locate(dir);
        let (i, j) = crate::atlas::pyramid::nearest_node_of(cells, x, y);
        let side = cells as usize + 1;
        let node = usize::from(face) * side * side + j as usize * side + i as usize;
        let v = self.graph.face_vertex[node];
        self.set_water_level_m(v, level_m);
    }

    /// Adds `metres` to the elevation of `v` (and to the landmark channel the sampler
    /// replaces with the height terms).
    pub fn add_m(&mut self, v: u32, metres: f64) {
        self.elevation[v as usize] += metres;
        self.contribution[v as usize] += metres;
    }

    /// Adds a province of `family` alone centred at `centre` with its datum at `datum_m` above
    /// the sea level; `None` once [`MAX_PROVINCES`] exist. Stamp it with
    /// [`ElevationGrid::set_province`].
    pub fn add_intrusion(
        &mut self,
        family: RockFamily,
        centre: DVec3,
        datum_m: f64,
        age_myr: f32,
    ) -> Option<u8> {
        if self.provinces.len() >= MAX_PROVINCES {
            return None;
        }
        let id = self.provinces.len() as u8;
        self.seed = splitmix64(self.seed ^ u64::from(id));
        let province = intrusion_province(
            id,
            family,
            centre,
            datum_m,
            age_myr,
            self.graph.radius_m,
            self.seed,
        );
        self.provinces.push(province);
        Some(id)
    }

    /// Adds a province of `kind` with the rock column `column` (its `datum_radius_m` should be
    /// the mean radius plus `datum_m`), centred at `centre`, on the plate and crust of vertex
    /// `like`; `None` once [`MAX_PROVINCES`] exist. For forms whose walls must show the very
    /// strata their shape was cut from (a canyon's benches, a mesa's caprock). Stamp it with
    /// [`ElevationGrid::set_province`].
    pub fn add_province(
        &mut self,
        kind: crate::geology::ProvinceKind,
        column: crate::rock::RockColumn,
        centre: DVec3,
        datum_m: f64,
        like: u32,
    ) -> Option<u8> {
        if self.provinces.len() >= MAX_PROVINCES {
            return None;
        }
        let id = self.provinces.len() as u8;
        let host = &self.provinces
            [usize::from(self.province[like as usize]).min(self.provinces.len().saturating_sub(1))];
        let province = Province {
            id,
            kind,
            age_myr: host.age_myr,
            plate: host.plate,
            continental: host.continental,
            centre,
            datum_m: datum_m as f32,
            rock_column: column,
        };
        self.provinces.push(province);
        Some(id)
    }

    /// The province of `v`.
    pub fn province_of(&self, v: u32) -> &Province {
        &self.provinces[usize::from(self.province[v as usize]).min(self.provinces.len() - 1)]
    }

    /// Sets the province of `v`.
    pub fn set_province(&mut self, v: u32, id: u8) {
        if usize::from(id) < self.provinces.len() {
            self.province[v as usize] = id;
        }
    }
}

/// Runs the recipes of `stage`: candidates from `view` per kind in id order, the best sites
/// kept with spacing (no footprint overlaps another landmark's, same kinds at least
/// [`Recipe::min_spacing_m`] apart, at most [`Recipe::max_count`] times the density), each
/// written through `grid` in acceptance order and appended to `placed`.
pub(crate) fn run_stage(
    stage: RecipeStage,
    view: &AtlasView<'_>,
    params: &PlanetParams,
    seed: u64,
    placed: &mut Vec<Landmark>,
) -> Vec<Landmark> {
    let density = params.atlas.landmark_density;
    let mut fresh: Vec<Landmark> = Vec::new();
    if density <= 0.0 {
        return fresh;
    }
    for kind in LandmarkKind::ALL {
        let Some(recipe) = kind.recipe() else {
            continue;
        };
        if recipe.stage() != stage {
            continue;
        }
        let kind_seed = derive_seed64(seed, STREAM_LANDMARKS ^ (u64::from(kind as u8) << 8));
        let mut sites = recipe.candidates(view, params, kind_seed);
        sites.retain(|s| s.footprint_m > 0.0 && s.score.is_finite() && s.dir.is_finite());
        sites.sort_by(|a, b| {
            b.score.total_cmp(&a.score).then_with(|| {
                let key = |d: DVec3| (d.x.to_bits(), d.y.to_bits(), d.z.to_bits());
                key(a.dir).cmp(&key(b.dir))
            })
        });
        let cap = (recipe.max_count(params) as f64 * density).round() as usize;
        let spacing = recipe.min_spacing_m(params) / view.radius_m();
        let mut count = 0;
        for site in sites {
            if count >= cap {
                break;
            }
            let dir = site.dir.normalize();
            let clear = placed.iter().all(|l| {
                let gap = (l.dir - dir).length() * view.radius_m();
                gap > l.footprint_m + site.footprint_m
                    && (l.kind != kind || (l.dir - dir).length() > spacing)
            });
            if !clear {
                continue;
            }
            let v = view.vertex_near(dir);
            let landmark = Landmark {
                id: placed.len() as u32,
                kind,
                dir,
                footprint_m: site.footprint_m,
                base_m: view.elevation_m(v) as f32,
                score: site.score,
                params: site.params,
            };
            placed.push(landmark);
            fresh.push(landmark);
            count += 1;
        }
    }
    fresh
}

/// Drops the leading points of every river whose atlas vertex lies on fresh lava that carries no
/// streams ([`volcano::sheds_no_streams`]), and the rivers left with fewer than two points. The
/// vertex lists stay parallel to the points.
pub(crate) fn trim_permeable_heads(
    rivers: &mut Vec<crate::atlas::River>,
    vertices: &mut Vec<Vec<u32>>,
    graph: &SphereGraph,
    placed: &[Landmark],
) {
    let lava: Vec<&Landmark> = placed
        .iter()
        .filter(|l| l.kind == LandmarkKind::Volcano)
        .collect();
    if lava.is_empty() {
        return;
    }
    let permeable = |dir: DVec3| {
        lava.iter()
            .any(|l| volcano::sheds_no_streams(l, dir, graph.radius_m))
    };
    let mut kept_rivers = Vec::with_capacity(rivers.len());
    let mut kept_vertices = Vec::with_capacity(vertices.len());
    for (mut river, mut ids) in rivers.drain(..).zip(vertices.drain(..)) {
        let skip = river.points.iter().take_while(|p| permeable(p.dir)).count();
        if river.points.len() - skip < 2 {
            continue;
        }
        river.points.drain(..skip);
        ids.drain(..skip);
        kept_rivers.push(river);
        kept_vertices.push(ids);
    }
    *rivers = kept_rivers;
    *vertices = kept_vertices;
}

/// Writes `landmarks` through `grid` in order.
pub(crate) fn write_stage(grid: &mut ElevationGrid<'_>, landmarks: &[Landmark]) {
    for lm in landmarks {
        if let Some(recipe) = lm.kind.recipe() {
            recipe.write_elevation(grid, lm);
            for body in recipe.water_bodies(lm, grid.radius_m()) {
                grid.set_water_level_at(body.dir, body.level_m);
            }
        }
    }
}

/// Atlas cells per edge of an index tile.
const TILE_CELLS: u32 = 16;
/// Atlas cells beyond a footprint that the index still lists a landmark for: the Catmull-Rom
/// stencil of the landmark channel reaches two cells, one more for rounding.
const INDEX_MARGIN_CELLS: f64 = 3.0;

/// The placed landmarks and their spatial index (D68): per face tiles of
/// 16 x 16 atlas cells listing the landmarks whose footprint, widened by the stencil reach of
/// the landmark channel, may reach the tile.
#[derive(Debug, Clone, PartialEq)]
pub struct LandmarkTable {
    pub(crate) landmarks: Vec<Landmark>,
    cells: u32,
    radius_m: f64,
    tiles_per_face: u32,
    offsets: Vec<u32>,
    ids: Vec<u32>,
}

impl LandmarkTable {
    /// No landmarks.
    pub(crate) fn empty(cells: u32, radius_m: f64) -> Self {
        Self::new(Vec::new(), cells, radius_m)
    }

    /// The table of `landmarks` (ids must be their indices) on an atlas of `cells` cells per
    /// face edge.
    pub(crate) fn new(landmarks: Vec<Landmark>, cells: u32, radius_m: f64) -> Self {
        let tiles_per_face = cells.div_ceil(TILE_CELLS).max(1);
        let tiles = 6 * (tiles_per_face * tiles_per_face) as usize;
        let n = cells as i32;
        let cell_rad = std::f64::consts::FRAC_PI_2 * 1.5 / f64::from(cells.max(1));
        let mut lists: Vec<Vec<u32>> = vec![Vec::new(); tiles];
        if !landmarks.is_empty() {
            for face in 0..6u8 {
                for tj in 0..tiles_per_face {
                    for ti in 0..tiles_per_face {
                        let i0 = (ti * TILE_CELLS) as i32;
                        let j0 = (tj * TILE_CELLS) as i32;
                        let i1 = (i0 + TILE_CELLS as i32).min(n);
                        let j1 = (j0 + TILE_CELLS as i32).min(n);
                        let centre = node_direction(face, n, (i0 + i1) / 2, (j0 + j1) / 2);
                        let tile_chord = [(i0, j0), (i1, j0), (i0, j1), (i1, j1)]
                            .iter()
                            .map(|&(i, j)| (node_direction(face, n, i, j) - centre).length())
                            .fold(0.0, f64::max)
                            + cell_rad;
                        let slot = (usize::from(face) * tiles_per_face as usize + tj as usize)
                            * tiles_per_face as usize
                            + ti as usize;
                        for lm in &landmarks {
                            let reach = lm.footprint_m / radius_m + INDEX_MARGIN_CELLS * cell_rad;
                            if (lm.dir - centre).length() <= reach + tile_chord {
                                lists[slot].push(lm.id);
                            }
                        }
                    }
                }
            }
        }
        let mut offsets = Vec::with_capacity(tiles + 1);
        let mut ids = Vec::new();
        offsets.push(0);
        for l in lists {
            ids.extend(l);
            offsets.push(ids.len() as u32);
        }
        Self {
            landmarks,
            cells,
            radius_m,
            tiles_per_face,
            offsets,
            ids,
        }
    }

    /// Every landmark, indexed by [`Landmark::id`].
    pub fn landmarks(&self) -> &[Landmark] {
        &self.landmarks
    }

    /// Whether the planet holds no landmark.
    pub fn is_empty(&self) -> bool {
        self.landmarks.is_empty()
    }

    /// The landmarks whose footprint meets the cap of `radius_m` around unit direction `dir`.
    pub fn query(&self, dir: DVec3, radius_m: f64) -> impl Iterator<Item = &Landmark> {
        let dir = dir.normalize();
        let r = self.radius_m;
        self.landmarks
            .iter()
            .filter(move |l| (l.dir - dir).length() * r <= l.footprint_m + radius_m)
    }

    /// Ids of the landmarks that may reach cell `(i, j)` of `face` on the atlas grid (mip 0
    /// cells; clamped into the face), with the stencil margin: the sampler's per node lookup.
    #[inline]
    pub fn near_cell(&self, face: u8, i: i32, j: i32) -> &[u32] {
        if self.ids.is_empty() {
            return &[];
        }
        let last = self.cells as i32 - 1;
        let ti = (i.clamp(0, last) as u32 / TILE_CELLS).min(self.tiles_per_face - 1);
        let tj = (j.clamp(0, last) as u32 / TILE_CELLS).min(self.tiles_per_face - 1);
        let slot = (usize::from(face) * self.tiles_per_face as usize + tj as usize)
            * self.tiles_per_face as usize
            + ti as usize;
        &self.ids[self.offsets[slot] as usize..self.offsets[slot + 1] as usize]
    }
}

/// Share of the atmosphere's top the level shells must stay inside.
const SHELL_TOP_SHARE: f64 = 0.5;
/// The shells without landmarks: about this many reliefs plus `SHELL_BASE_M` (measured over the
/// presets and the ends of the gravity range at 64 cells: 1.6 to 2.0 reliefs plus 4 km).
const SHELL_PER_RELIEF: f64 = 1.8;
const SHELL_BASE_M: f64 = 4_000.0;
/// How far the shells grow per metre of a landmark's height range: the Catmull-Rom overshoot
/// of the reach grid and of the pyramid stencil, then the coarse mips' widening.
const SHELL_PER_RANGE: f64 = 3.2;

/// The most height range (largest rise plus largest sink of the height term) one large
/// landmark may span on a planet, so the level shells, which widen with it (`reach_grid`), stay
/// inside half the atmosphere's top. `params` are the effective ones of the atlas pipeline
/// (D69). Generous on Earth like and light worlds; on a very light world under a thin default
/// atmosphere it is a few hundred metres to a few kilometres.
pub(crate) fn height_range_budget_m(params: &PlanetParams) -> f64 {
    let top = params.atmosphere.top_m(params.radius_m());
    ((SHELL_TOP_SHARE * top - SHELL_PER_RELIEF * params.atlas.relief_m - SHELL_BASE_M)
        / SHELL_PER_RANGE)
        .max(0.0)
}

/// The per node bounds the landmarks add to the surface range pyramid (D68: the bounds widen
/// only inside footprints), as two grids: how far below and how far above the ground without
/// the landmarks (the elevation less the landmark channel) the surface may lie. Over every node
/// within a landmark's footprint plus the index margin: the lowest and highest of its height
/// term, plus its signed distance term's extent above or below the form on both sides. The
/// pyramid is built over that ground, whose Catmull-Rom interpolant plus the height terms is
/// the sampler's near height exactly, so the bounds hold without a margin for the interpolant
/// of what the landmarks wrote; the far levels' elevation (ground plus the written terms at the
/// nodes) lies inside them too.
pub(crate) fn reach_grid(
    table: &LandmarkTable,
    cells: u32,
    radius_m: f64,
) -> (FaceGrids, FaceGrids) {
    let mut down = FaceGrids::new(cells, 0.0);
    let mut up = FaceGrids::new(cells, 0.0);
    if table.is_empty() {
        return (down, up);
    }
    let n = cells as i32;
    let cell_rad = std::f64::consts::FRAC_PI_2 * 1.5 / f64::from(cells.max(1));
    for lm in &table.landmarks {
        let Some(recipe) = lm.kind.recipe() else {
            continue;
        };
        let (lo, hi) = recipe.height_bounds_m(lm);
        let sdf = recipe
            .sdf_bounds(lm)
            .map_or(0.0, |b| (b.centre.z.abs() + b.radius_m).max(0.0));
        let below = (lo.min(0.0).abs() + sdf) as f32;
        let above = (hi.max(0.0) + sdf) as f32;
        let limit = lm.footprint_m / radius_m + INDEX_MARGIN_CELLS * cell_rad;
        for face in 0..6u8 {
            for j in -1..=n + 1 {
                for i in -1..=n + 1 {
                    let d = node_direction(face, n, i, j);
                    if (d - lm.dir).length() <= limit {
                        let k = down.index(face, i, j);
                        down.data[k] = down.data[k].max(below);
                        up.data[k] = up.data[k].max(above);
                    }
                }
            }
        }
    }
    (down, up)
}

/// A placeholder atlas with `sites` written into it as the pipeline writes landmarks (the height
/// terms sampled at the nodes into the elevation and the landmark channel), for sampler tests
/// that need a landmark at a chosen place.
#[cfg(test)]
pub(crate) fn atlas_with_landmarks(
    seed: u64,
    params: &PlanetParams,
    sites: &[(LandmarkKind, DVec3, f64, LandmarkParams)],
) -> crate::PlanetAtlas {
    let base = crate::PlanetAtlas::placeholder(seed, params);
    let n = base.cells;
    let radius_m = base.radius_m;
    let landmarks: Vec<Landmark> = sites
        .iter()
        .enumerate()
        .map(|(k, &(kind, dir, footprint_m, params))| Landmark {
            id: k as u32,
            kind,
            dir: dir.normalize(),
            footprint_m,
            base_m: base.elevation_m(dir) as f32,
            score: 1.0,
            params,
        })
        .collect();
    let mut elevation = base.elevation.clone();
    let mut written = FaceGrids::new(n, 0.0);
    let cells = n as i32;
    for face in 0..6u8 {
        for j in 0..=cells {
            for i in 0..=cells {
                let dir = node_direction(face, cells, i, j);
                let ground = f64::from(elevation.get(face, i, j));
                let mut add = 0.0;
                for lm in &landmarks {
                    let Some(recipe) = lm.kind.recipe() else {
                        continue;
                    };
                    let mut at = lm.term_point(dir, radius_m, ground);
                    at.spacing_m = std::f64::consts::FRAC_PI_2 * radius_m / f64::from(n);
                    if at.distance_m < lm.footprint_m && dir.dot(lm.dir) > 0.0 {
                        add += recipe.height_term(lm, &at);
                    }
                }
                elevation.set(face, i, j, (ground + add) as f32);
                written.set(face, i, j, add as f32);
            }
        }
    }
    written.fill_ghosts();
    let land: Vec<bool> = elevation.data.iter().map(|&e| e > 0.0).collect();
    let mut geology = crate::geology::Geology::uniform(n, radius_m, &land, seed);
    geology.landmarks = LandmarkTable::new(landmarks, n, radius_m);
    geology.landmark_m = written;
    crate::atlas::placeholder::finish_with_geology(
        seed,
        params,
        radius_m,
        n,
        [
            elevation,
            base.water_level.clone(),
            base.roughness.clone(),
            base.hardness.clone(),
            base.temperature.clone(),
            base.moisture.clone(),
            base.coast_distance.clone(),
        ],
        base.biome.clone(),
        Vec::new(),
        base.hydro.clone(),
        Some(geology),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atlas::{grid_u, locate};

    fn hashed_dir(h: u64) -> DVec3 {
        let a = splitmix64(h);
        let b = splitmix64(a);
        let c = splitmix64(b);
        let unit = |x: u64| (x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
        DVec3::new(unit(a), unit(b), unit(c)).normalize_or(DVec3::Y)
    }

    fn landmark(id: u32, dir: DVec3, footprint_m: f64) -> Landmark {
        Landmark {
            id,
            kind: LandmarkKind::Monolith,
            dir,
            footprint_m,
            base_m: 0.0,
            score: 1.0,
            params: LandmarkParams::default(),
        }
    }

    /// Every point inside a footprint finds its landmark in the list of its atlas cell (the
    /// sampler's lookup), on a coarse and a fine grid, cube edges included; `query` agrees.
    #[test]
    fn the_landmark_index_finds_every_footprint() {
        let radius_m = 600_000.0;
        for cells in [64u32, 512] {
            let mut landmarks: Vec<Landmark> = (0..40)
                .map(|k| {
                    let footprint = 1_000.0 * (1.0 + (k % 8) as f64 * 7.0);
                    landmark(k, hashed_dir(1000 + u64::from(k)), footprint)
                })
                .collect();
            // On a cube edge and at a corner.
            landmarks.push(landmark(
                40,
                DVec3::new(1.0, 1.0, 0.2).normalize(),
                20_000.0,
            ));
            landmarks.push(landmark(
                41,
                DVec3::new(1.0, -1.0, 1.0).normalize(),
                9_000.0,
            ));
            let table = LandmarkTable::new(landmarks.clone(), cells, radius_m);
            for lm in &landmarks {
                let (east, north) = lm.frame();
                for k in 0..64u64 {
                    let h = splitmix64(u64::from(lm.id) << 8 | k);
                    let r = (h >> 11) as f64 / (1u64 << 53) as f64 * lm.footprint_m;
                    let a = hashed_dir(h);
                    let offset = (east * a.x + north * a.y).normalize_or(east) * r;
                    let dir = (lm.dir * radius_m + offset).normalize();
                    let (face, x, y) = locate(dir);
                    let last = cells as i32 - 1;
                    let i = (grid_u(x, cells).floor() as i32).clamp(0, last);
                    let j = (grid_u(y, cells).floor() as i32).clamp(0, last);
                    assert!(
                        table.near_cell(face, i, j).contains(&lm.id),
                        "{cells} cells: landmark {} missing at {r:.0} m",
                        lm.id
                    );
                    assert!(table.query(dir, 0.0).any(|l| l.id == lm.id));
                }
            }
            // A cell far from every footprint lists nothing.
            let empty = LandmarkTable::new(vec![landmark(0, DVec3::X, 5_000.0)], cells, radius_m);
            assert!(empty.near_cell(1, 0, 0).is_empty() || empty.near_cell(4, 0, 0).is_empty());
        }
    }

    /// A form written between the shaping and the drainage diverts the flow: on a tilted plain
    /// the vertices of a dome's core drain their own slopes only, where the plain without the
    /// dome passes the catchment above it through them (the pre hydrology stage, D68).
    #[test]
    fn the_drainage_routes_around_a_form_written_before_it() {
        let graph = SphereGraph::new(64, 600_000.0, 3, 2);
        let centre = DVec3::new(0.2, 0.3, 1.0).normalize();
        let plain: Vec<f64> = graph
            .dirs
            .iter()
            .map(|d| {
                if d.z > 0.5 {
                    200.0 + 600.0 * d.y
                } else {
                    -100.0
                }
            })
            .collect();
        let radius_m = 80_000.0;
        let core: Vec<u32> = {
            let g = ElevationGrid {
                graph: &graph,
                elevation: &mut plain.clone(),
                contribution: &mut vec![0.0; graph.len()],
                province: &mut vec![0; graph.len()],
                provinces: &mut Vec::new(),
                seed: 0,
                water: None,
            };
            g.nodes_within(centre, 0.4 * radius_m)
        };
        assert!(core.len() >= 4, "{}", core.len());
        let mut domed = plain.clone();
        let mut contribution = vec![0.0; graph.len()];
        {
            let mut g = ElevationGrid {
                graph: &graph,
                elevation: &mut domed,
                contribution: &mut contribution,
                province: &mut vec![0; graph.len()],
                provinces: &mut Vec::new(),
                seed: 0,
                water: None,
            };
            for v in g.nodes_within(centre, radius_m) {
                let r = (g.dir(v) - centre).length() * 600_000.0 / radius_m;
                g.add_m(v, 1500.0 * (1.0 - r * r).max(0.0));
            }
        }
        assert!(contribution.iter().all(|c| *c >= 0.0));
        let flat = crate::atlas::drainage::drain(&graph, plain, 2);
        let formed = crate::atlas::drainage::drain(&graph, domed, 2);
        let own = 25.0 * graph.area_m2[core[0] as usize];
        let through: f64 = core
            .iter()
            .map(|&v| flat.network.area_m2[v as usize])
            .fold(0.0, f64::max);
        assert!(
            through > own,
            "the plain passes {through} m^2 through the core"
        );
        for &v in &core {
            let a = formed.network.area_m2[v as usize];
            assert!(a <= own, "vertex {v} of the dome drains {a} m^2");
        }
    }

    /// Placement keeps footprints apart, follows the density and is the same on every call.
    #[test]
    fn the_stage_places_the_monoliths_apart_and_follows_the_density() {
        let params = PlanetParams {
            atlas: vx_core::AtlasParams {
                cells_per_face: 128,
                ..vx_core::AtlasParams::default()
            },
            ..PlanetParams::default()
        };
        let atlas = crate::PlanetAtlas::build(1, &params, 4, &crate::AtlasProgress::default());
        let lms = atlas.landmarks().landmarks();
        let count = |kind| lms.iter().filter(|l| l.kind == kind).count();
        assert!(count(LandmarkKind::Monolith) > 0, "no monolith at seed 1");
        for kind in lms.iter().map(|l| l.kind) {
            let recipe = kind.recipe().expect("a placed kind has a recipe");
            assert!(count(kind) <= recipe.max_count(&params), "{kind:?}");
        }
        for (k, a) in lms.iter().enumerate() {
            assert_eq!(a.id as usize, k);
            for b in &lms[k + 1..] {
                let gap = (a.dir - b.dir).length() * params.radius_m();
                assert!(gap > a.footprint_m + b.footprint_m);
            }
        }
        let mut none = params;
        none.atlas.landmark_density = 0.0;
        let bare = crate::PlanetAtlas::build(1, &none, 4, &crate::AtlasProgress::default());
        assert!(bare.landmarks().is_empty());
        assert!(bare.geology.landmark_m.data.iter().all(|&x| x == 0.0));
    }
}

/// Prints height profiles through the volcanoes and craters of seed 1 on the presets named in
/// `$VX_PROFILE_PRESETS` (default `default`), for tuning by eye: `cargo test --release -p
/// vx_worldgen print_landmark_profiles -- --ignored --nocapture`. Uses the atlas cache.
#[cfg(test)]
mod profile_report {
    use std::sync::Arc;

    use glam::DVec3;
    use vx_core::PlanetParams;

    use super::LandmarkKind;
    use crate::{AtlasProgress, PlanetAtlas, PlanetSampler};

    #[test]
    #[ignore = "a tuning aid: prints profiles, asserts nothing"]
    fn print_landmark_profiles() {
        let presets = std::env::var("VX_PROFILE_PRESETS").unwrap_or_else(|_| "default".into());
        for name in presets.split(',') {
            let params = PlanetParams::load_preset(name).expect("a preset");
            let (atlas, _) = PlanetAtlas::load_or_build(
                PlanetAtlas::default_cache_dir().as_deref(),
                1,
                &params,
                7,
                &AtlasProgress::default(),
            );
            let atlas = Arc::new(atlas);
            let s = PlanetSampler::new(1, &params, 1.0, Arc::clone(&atlas));
            let r = params.radius_m();
            let mut shown = [0usize; 3];
            for lm in atlas.landmarks().landmarks() {
                let slot = match lm.kind {
                    LandmarkKind::Volcano => (lm.params.values[0] as usize).min(1),
                    LandmarkKind::Crater => 2,
                    _ => continue,
                };
                if shown[slot] >= 3 {
                    continue;
                }
                shown[slot] += 1;
                let (east, _) = lm.frame();
                let water = |d: DVec3| {
                    s.water_level_m(d)
                        .map_or(String::new(), |w| format!(" water {w:.0}"))
                };
                println!(
                    "{name} {:?} {} at base {:.0}, footprint {:.0} m, values {:?}",
                    lm.kind, lm.id, lm.base_m, lm.footprint_m, &lm.params.values
                );
                let n = 24;
                for k in -n..=n {
                    let x = lm.footprint_m * 1.1 * f64::from(k) / f64::from(n);
                    let d = (lm.dir * r + east * x).normalize();
                    println!(
                        "  {x:>9.0} m: {:>8.0} m (atlas {:>8.0}){}",
                        s.height_m(d),
                        atlas.elevation_m(d),
                        water(d)
                    );
                }
            }
        }
    }
}
