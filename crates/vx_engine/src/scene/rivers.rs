//! River water corridors in the game (D33, D52): the tiles built from the atlas on the startup
//! thread stay in memory, already in the renderer's 16 byte vertex with each vertex's look palette
//! entry (D57, [`WaterLooks`]), and a resident set of them lives on the GPU. Each frame the tiles
//! within
//! [`RIVER_RESIDENT_DISTANCE_M`] of the camera stream in nearest first within a share of the
//! frame's upload budget, the tiles beyond [`RIVER_EVICT_DISTANCE_M`] are freed, and the resident
//! ones are placed relative to the render origin like chunks (D23) and culled on the CPU by
//! distance, against the planet's horizon and against the view frustum ([`RiverCull`]); the
//! renderer draws the visible ones into the river targets. The river pools therefore bound the
//! corridors near the camera, not the corridors of the planet.

use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};

use glam::{DVec3, Mat4, Vec3};
use vx_core::{Budgets, CancelToken, JobSystem, Priority};
use vx_render::{
    PoolError, Renderer, RiverMeshHandle, RiverPlacement, RiverVertex, frustum_planes,
};
use vx_worldgen::{RiverCorridors, RiverTile};

use crate::scene::water_looks::WaterLooks;
use crate::scene::world::STAGE_RIVERS;

/// Atlas cells per river tile edge: about 15 km at the defaults, 9,600 tiles of up to a 14 km
/// radius over the planet (measured by workstream B), so the distance cull draws only the water
/// near the camera and the per frame test stays under a tenth of a millisecond.
pub const RIVER_TILE_CELLS: u32 = 8;

/// River corridors draw within this distance of the camera; farther out the carved valleys and
/// the biome tint show the river systems. The terrain carves a 60 m river (a 480 m valley) only at
/// levels whose node spacing resolves the valley, up to level 7, drawn to about 33 km at the
/// defaults; beyond, a corridor would lie under the uncarved ground (M3 review; the far fade of
/// D52 removes it earlier where the reach is narrower).
pub const RIVER_DRAW_DISTANCE_M: f64 = 32_000.0;

/// A tile becomes resident on the GPU once its bounding sphere comes within this distance of the
/// camera: the draw distance plus 8 km, so a tile is uploaded before it can be drawn (53 s of
/// flight at the 150 m/s cruise of 1 km altitude, D47).
pub const RIVER_RESIDENT_DISTANCE_M: f64 = RIVER_DRAW_DISTANCE_M + 8_000.0;

/// A resident tile is freed once its bounding sphere is farther than this from the camera. The
/// 8 km band beyond [`RIVER_RESIDENT_DISTANCE_M`] keeps a camera circling a tile's edge from
/// uploading and freeing it every frame.
pub const RIVER_EVICT_DISTANCE_M: f64 = RIVER_RESIDENT_DISTANCE_M + 8_000.0;

const _: () = assert!(RIVER_DRAW_DISTANCE_M < RIVER_RESIDENT_DISTANCE_M);
const _: () = assert!(RIVER_RESIDENT_DISTANCE_M < RIVER_EVICT_DISTANCE_M);

/// Updates after which a tile the pools refused is tried again without an eviction: about ten
/// seconds of frames, so a tile refused for want of one large enough free range does not stay
/// without water while the camera stands still.
const REFUSED_RETRY_UPDATES: u64 = 600;

/// River corridor bytes uploaded per frame while tiles stream in: a quarter of the frame's upload
/// budget, so chunk uploads keep the rest (rule 4).
pub const RIVER_UPLOAD_BYTES_PER_FRAME: usize = Budgets::UPLOAD_BYTES_PER_FRAME / 4;

/// The camera side of the per frame tile selection: distance, horizon and frustum tests on a
/// tile's bounding sphere, all in f64 body fixed metres. Pure, so a frame's selection depends on
/// the camera alone and costs a fixed few dozen flops per tile.
#[derive(Debug, Clone, Copy)]
pub struct RiverCull {
    camera_m: DVec3,
    occluder_radius_m: f64,
    planes: [[f64; 4]; 6],
}

impl RiverCull {
    /// A selection for a camera at `camera_m` with the frame's `view_proj` (the matrix handed to
    /// the renderer) and the occluder sphere of the terrain cull: a sphere about the planet
    /// centre that the terrain never dips below (`PlanetView::occluder_radius_m`). An occluder
    /// radius of zero turns the horizon test off.
    pub fn new(camera_m: DVec3, view_proj: Mat4, occluder_radius_m: f64) -> Self {
        Self {
            camera_m,
            occluder_radius_m,
            planes: frustum_planes(view_proj).map(|p| p.map(f64::from)),
        }
    }

    /// Distance in metres from the camera to the bounding sphere (`origin_m`, `radius_m`);
    /// negative inside it.
    pub fn distance_m(&self, origin_m: DVec3, radius_m: f64) -> f64 {
        (origin_m - self.camera_m).length() - radius_m
    }

    /// Whether a tile with the bounding sphere (`origin_m`, `radius_m`) is drawn: within
    /// [`RIVER_DRAW_DISTANCE_M`] of the camera, not wholly behind the planet and not wholly
    /// outside a frustum plane.
    pub fn keeps(&self, origin_m: DVec3, radius_m: f64) -> bool {
        let to_tile = origin_m - self.camera_m;
        to_tile.length() < radius_m + RIVER_DRAW_DISTANCE_M
            && !beyond_horizon(self.camera_m, self.occluder_radius_m, origin_m, radius_m)
            && self.planes.iter().all(|plane| {
                DVec3::new(plane[0], plane[1], plane[2]).dot(to_tile) + plane[3] >= -radius_m
            })
    }
}

/// Whether the whole sphere (`origin_m`, `radius_m`) is hidden from the camera by the occluder
/// sphere of `occluder_radius_m` about the origin. Mirrors `horizon_hidden` in
/// `terrain_cull.wgsl` (Cozzi, "Horizon culling", 2013) for a sphere instead of a box: the hidden
/// region is the half space past the plane of the tangent circle intersected with the tangent
/// cone, so the sphere is hidden when it lies inside both. With the camera at distance `d` from
/// the centre, tangent length `h = sqrt(d^2 - r^2)`, and the sphere's centre at `along` the axis
/// to the planet centre and `lateral` off it, the plane lies at `h^2 / d` and the centre is at
/// `(along * r - lateral * h) / d` from the cone surface. A plane test alone would cull a strip
/// on a mountain that stands past the plane but outside the cone, which is visible.
fn beyond_horizon(camera_m: DVec3, occluder_radius_m: f64, origin_m: DVec3, radius_m: f64) -> bool {
    let to_centre = -camera_m;
    let d = to_centre.length();
    if occluder_radius_m <= 0.0 || d <= occluder_radius_m {
        return false;
    }
    let axis = to_centre / d;
    let to_tile = origin_m - camera_m;
    let along = to_tile.dot(axis);
    let h_squared = (d - occluder_radius_m) * (d + occluder_radius_m);
    if along - radius_m <= h_squared / d {
        return false;
    }
    let lateral = (to_tile - axis * along).length();
    (along * occluder_radius_m - lateral * h_squared.sqrt()) / d > radius_m
}

/// Where the resident river meshes live: the renderer in the game, a model of its pools in tests.
pub trait RiverPool {
    /// Copies a corridor mesh into the pools; fails without side effects when a pool is full.
    fn upload(
        &mut self,
        vertices: &[RiverVertex],
        indices: &[u32],
        placement: RiverPlacement,
    ) -> Result<RiverMeshHandle, PoolError>;
    /// Replaces a resident mesh's placement.
    fn place(&mut self, handle: RiverMeshHandle, placement: RiverPlacement);
    /// Releases a resident mesh's ranges and slot.
    fn free(&mut self, handle: RiverMeshHandle);
}

impl RiverPool for Renderer {
    fn upload(
        &mut self,
        vertices: &[RiverVertex],
        indices: &[u32],
        placement: RiverPlacement,
    ) -> Result<RiverMeshHandle, PoolError> {
        self.upload_river_mesh(vertices, indices, placement)
    }

    fn place(&mut self, handle: RiverMeshHandle, placement: RiverPlacement) {
        self.set_river_placement(handle, placement);
    }

    fn free(&mut self, handle: RiverMeshHandle) {
        self.free_river_mesh(handle);
    }
}

/// A river tile as the GPU takes it.
struct GpuTile {
    /// The tile centre's direction times the planet radius, body fixed metres.
    origin_m: DVec3,
    /// Bound on the distance from `origin_m` to every vertex.
    radius_m: f64,
    /// The tangent axes the vertex velocities refer to (`RiverTile::axes`).
    east: Vec3,
    north: Vec3,
    vertices: Vec<RiverVertex>,
    indices: Vec<u32>,
}

impl GpuTile {
    fn new(tile: RiverTile, looks: &WaterLooks) -> Self {
        let (east, north) = tile.axes();
        Self {
            origin_m: tile.origin_m,
            radius_m: tile.radius_m,
            east: east.as_vec3(),
            north: north.as_vec3(),
            // Sections hold (left, centre, right): the first and last are the corridor's edge.
            vertices: tile
                .vertices
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    RiverVertex::new(
                        v.position_m,
                        v.velocity_m_s,
                        v.class,
                        v.carve_level,
                        i % 3 != 1,
                        looks.palette_index(v.water_mix),
                    )
                })
                .collect(),
            indices: tile.indices,
        }
    }
}

/// Where a tile's mesh stands.
enum Mesh {
    /// Built and converted, in memory.
    Ready(GpuTile),
    /// Not built, or freed after the camera left.
    Missing,
    /// A build job is queued or running.
    Pending(CancelToken),
    /// Built to nothing: the tile's candidate segments put no piece in it.
    Empty,
}

struct Tile {
    /// The tile centre's direction times the planet radius, body fixed metres.
    origin_m: DVec3,
    /// Bound on the distance from `origin_m` to every vertex: the corridors' bound until the
    /// tile is built, then the built tile's radius.
    radius_m: f64,
    mesh: Mesh,
    /// The mesh on the GPU while the tile is resident.
    handle: Option<RiverMeshHandle>,
    visible: bool,
    /// The values of [`RiverSet::evictions`] and [`RiverSet::updates`] when the pools last
    /// refused the tile: it is tried again after an eviction has freed space, or after
    /// [`REFUSED_RETRY_UPDATES`] (a refusal from fragmentation with nothing to evict).
    refused_at: Option<(u64, u64)>,
}

impl Tile {
    fn ready(&self) -> Option<&GpuTile> {
        match &self.mesh {
            Mesh::Ready(mesh) => Some(mesh),
            _ => None,
        }
    }

    fn upload_bytes(&self) -> usize {
        self.ready().map_or(0, |mesh| {
            mesh.vertices.len() * size_of::<RiverVertex>() + mesh.indices.len() * 4
        })
    }
}

/// A tile built by a job: its index in the set and its mesh, `None` when it holds nothing.
type Built = (u32, Option<GpuTile>);

/// How a set built from the planet's corridors builds a tile.
enum BuildMode {
    /// A job on the game's job system (rule 3); the result arrives on a later update.
    Jobs(JobSystem),
    /// In the update itself (tests).
    #[cfg(test)]
    Inline,
}

/// The planet's corridors the set builds its tiles from (D52).
struct Builder {
    corridors: Arc<RiverCorridors>,
    looks: Arc<WaterLooks>,
    mode: BuildMode,
    tx: Sender<Built>,
    rx: Receiver<Built>,
}

impl Builder {
    fn build(corridors: &RiverCorridors, looks: &WaterLooks, index: u32) -> Option<GpuTile> {
        let tile = corridors.build(index as usize);
        (!tile.vertices.is_empty() && !tile.indices.is_empty()).then(|| GpuTile::new(tile, looks))
    }
}

/// The planet's river tiles and the resident set of them on the GPU.
#[derive(Default)]
pub struct RiverSet {
    tiles: Vec<Tile>,
    /// Builds the tiles on demand; `None` for a set over tiles given ahead.
    builder: Option<Builder>,
    /// Scratch of a frame: the tiles to upload, and the tiles to build, as (distance, index).
    wanted: Vec<(f64, u32)>,
    to_build: Vec<(f64, u32)>,
    resident: usize,
    resident_vertices: usize,
    uploads: u64,
    evictions: u64,
    builds: u64,
    /// Calls of [`RiverSet::update`].
    updates: u64,
    upload_failures: usize,
    /// Tiles in range that the last update left for a later frame, to upload or to build.
    backlog: usize,
}

impl RiverSet {
    /// A set over `tiles` built ahead (static meshes, once per planet), none resident, each
    /// vertex taking its palette entry from `looks`. Tiles without triangles are dropped.
    /// Converts every vertex: build it off the main thread.
    #[cfg(test)]
    pub fn new(tiles: Vec<RiverTile>, looks: &WaterLooks) -> Self {
        Self {
            tiles: tiles
                .into_iter()
                .filter(|t| !t.vertices.is_empty() && !t.indices.is_empty())
                .map(|tile| Tile {
                    origin_m: tile.origin_m,
                    radius_m: tile.radius_m,
                    mesh: Mesh::Ready(GpuTile::new(tile, looks)),
                    handle: None,
                    visible: false,
                    refused_at: None,
                })
                .collect(),
            ..Self::default()
        }
    }

    /// A set over the tiles of `corridors`, none built: a tile is built by a job on `jobs` once
    /// its bound comes within [`RIVER_RESIDENT_DISTANCE_M`] of the camera, nearest first, and
    /// freed from memory with its GPU mesh beyond [`RIVER_EVICT_DISTANCE_M`] (D52). Each vertex
    /// takes its palette entry from `looks`.
    pub fn from_corridors(
        corridors: Arc<RiverCorridors>,
        looks: Arc<WaterLooks>,
        jobs: JobSystem,
    ) -> Self {
        Self::with_builder(corridors, looks, BuildMode::Jobs(jobs))
    }

    /// A set over the tiles of `corridors` that builds each tile inside the update that wants
    /// it, so a test sees the built tile uploaded in the same frame.
    #[cfg(test)]
    fn inline(corridors: Arc<RiverCorridors>, looks: Arc<WaterLooks>) -> Self {
        Self::with_builder(corridors, looks, BuildMode::Inline)
    }

    fn with_builder(
        corridors: Arc<RiverCorridors>,
        looks: Arc<WaterLooks>,
        mode: BuildMode,
    ) -> Self {
        let tiles = corridors
            .tiles()
            .iter()
            .map(|t| Tile {
                origin_m: t.origin_m,
                radius_m: t.bound_m,
                mesh: Mesh::Missing,
                handle: None,
                visible: false,
                refused_at: None,
            })
            .collect();
        let (tx, rx) = channel();
        Self {
            tiles,
            builder: Some(Builder {
                corridors,
                looks,
                mode,
                tx,
                rx,
            }),
            ..Self::default()
        }
    }

    /// True once the set has been updated and every tile within [`RIVER_RESIDENT_DISTANCE_M`] of
    /// the last update's camera is built and resident (or built to nothing, or refused by the
    /// pools).
    pub fn is_complete(&self) -> bool {
        self.updates > 0 && self.backlog == 0
    }

    /// Takes the meshes the build jobs finished; a tile the camera left meanwhile drops its own.
    fn receive(&mut self) {
        let Some(builder) = &self.builder else {
            return;
        };
        while let Ok((index, mesh)) = builder.rx.try_recv() {
            let tile = &mut self.tiles[index as usize];
            if !matches!(tile.mesh, Mesh::Pending(_)) {
                continue;
            }
            self.builds += 1;
            tile.mesh = match mesh {
                Some(mesh) => {
                    tile.radius_m = mesh.radius_m;
                    Mesh::Ready(mesh)
                }
                None => Mesh::Empty,
            };
        }
    }

    /// Queues the builds of the tiles in `to_build`, nearest first.
    fn request_builds(&mut self) {
        let Some(builder) = &self.builder else {
            return;
        };
        self.to_build
            .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for &(distance_m, index) in &self.to_build {
            let tile = &mut self.tiles[index as usize];
            match &builder.mode {
                BuildMode::Jobs(jobs) => {
                    let token = CancelToken::new();
                    tile.mesh = Mesh::Pending(token.clone());
                    let (corridors, looks, tx) = (
                        Arc::clone(&builder.corridors),
                        Arc::clone(&builder.looks),
                        builder.tx.clone(),
                    );
                    // The chunks' streaming priority in 32 m steps: the ground near the camera
                    // first, a tile around the camera with the nearest chunks.
                    let steps = (distance_m.max(0.0) / 32.0) as u64;
                    let priority = Priority::streaming(steps.saturating_mul(steps));
                    jobs.spawn(STAGE_RIVERS, priority, token, move |token| {
                        if token.is_cancelled() {
                            return;
                        }
                        let mesh = Builder::build(&corridors, &looks, index);
                        let _ = tx.send((index, mesh));
                    });
                }
                #[cfg(test)]
                BuildMode::Inline => {
                    let (token, mesh) = (
                        CancelToken::new(),
                        Builder::build(&builder.corridors, &builder.looks, index),
                    );
                    tile.mesh = Mesh::Pending(token);
                    let _ = builder.tx.send((index, mesh));
                }
            }
        }
    }

    /// One frame of the resident set for the camera of `cull`: takes the finished builds, frees
    /// the resident tiles beyond [`RIVER_EVICT_DISTANCE_M`] (and their memory when the set builds
    /// on demand), queues the builds of the missing tiles within [`RIVER_RESIDENT_DISTANCE_M`],
    /// uploads the built ones nearest first within [`RIVER_UPLOAD_BYTES_PER_FRAME`] (at least
    /// one per frame), selects the visible ones and rewrites the placements that changed;
    /// `rebased` rewrites every offset against the new render origin `origin`. A tile the pools
    /// cannot hold is counted and logged, not fatal.
    pub fn update(
        &mut self,
        cull: &RiverCull,
        origin: DVec3,
        rebased: bool,
        pool: &mut impl RiverPool,
    ) {
        profiling::scope!("rivers");
        self.updates += 1;
        self.receive();
        self.wanted.clear();
        self.to_build.clear();
        let lazy = self.builder.is_some();
        let mut building = 0;
        for (index, tile) in self.tiles.iter_mut().enumerate() {
            let distance_m = cull.distance_m(tile.origin_m, tile.radius_m);
            let Some(handle) = tile.handle else {
                let near = distance_m < RIVER_RESIDENT_DISTANCE_M;
                match &tile.mesh {
                    Mesh::Ready(_) if near => {
                        let waits = tile.refused_at.is_some_and(|(evictions, update)| {
                            evictions == self.evictions
                                && self.updates - update < REFUSED_RETRY_UPDATES
                        });
                        if !waits {
                            self.wanted.push((distance_m, index as u32));
                        }
                    }
                    Mesh::Ready(_) if lazy && distance_m > RIVER_EVICT_DISTANCE_M => {
                        tile.mesh = Mesh::Missing;
                        tile.refused_at = None;
                    }
                    Mesh::Missing if near => self.to_build.push((distance_m, index as u32)),
                    Mesh::Pending(token) if distance_m > RIVER_EVICT_DISTANCE_M => {
                        token.cancel();
                        tile.mesh = Mesh::Missing;
                    }
                    Mesh::Pending(_) if near => building += 1,
                    _ => {}
                }
                continue;
            };
            let vertices = tile.ready().map_or(0, |mesh| mesh.vertices.len());
            if distance_m > RIVER_EVICT_DISTANCE_M {
                pool.free(handle);
                tile.handle = None;
                tile.visible = false;
                self.resident -= 1;
                self.resident_vertices -= vertices;
                self.evictions += 1;
                if lazy {
                    tile.mesh = Mesh::Missing;
                }
                continue;
            }
            let visible = cull.keeps(tile.origin_m, tile.radius_m);
            if (visible != tile.visible || rebased)
                && let Some(placed) = tile.ready().map(|mesh| placement(mesh, origin, visible))
            {
                tile.visible = visible;
                pool.place(handle, placed);
            }
        }
        building += self.to_build.len();
        self.request_builds();
        if matches!(
            self.builder.as_ref().map(|b| &b.mode),
            Some(BuildMode::Jobs(_))
        ) {
            self.backlog = building;
        } else {
            // Inline builds are done: take them and upload this frame.
            self.backlog = 0;
            if !self.to_build.is_empty() {
                self.receive();
                for &(distance_m, index) in &self.to_build {
                    if self.tiles[index as usize].ready().is_some() {
                        self.wanted.push((distance_m, index));
                    }
                }
            }
        }
        if self.wanted.is_empty() {
            return;
        }
        self.wanted
            .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut bytes = 0;
        for (taken, &(_, index)) in self.wanted.iter().enumerate() {
            let tile = &mut self.tiles[index as usize];
            let size = tile.upload_bytes();
            if bytes > 0 && bytes + size > RIVER_UPLOAD_BYTES_PER_FRAME {
                self.backlog += self.wanted.len() - taken;
                break;
            }
            bytes += size;
            let visible = cull.keeps(tile.origin_m, tile.radius_m);
            let Mesh::Ready(mesh) = &tile.mesh else {
                continue;
            };
            match pool.upload(
                &mesh.vertices,
                &mesh.indices,
                placement(mesh, origin, visible),
            ) {
                Ok(handle) => {
                    self.resident_vertices += mesh.vertices.len();
                    tile.handle = Some(handle);
                    tile.visible = visible;
                    tile.refused_at = None;
                    self.resident += 1;
                    self.uploads += 1;
                }
                Err(e) => {
                    tile.refused_at = Some((self.evictions, self.updates));
                    self.upload_failures += 1;
                    if self.upload_failures == 1 {
                        tracing::error!(
                            "river tile upload failed with {} tiles and {} vertices resident: {e}",
                            self.resident,
                            self.resident_vertices
                        );
                    }
                }
            }
        }
    }

    /// Tiles of the planet that may hold corridors (built or not).
    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    /// Tiles built since the set was created (rebuilds after a return count again).
    pub fn build_count(&self) -> u64 {
        self.builds
    }

    /// Tiles resident on the GPU.
    pub fn resident_count(&self) -> usize {
        self.resident
    }

    /// Resident tiles drawn by the last update's selection.
    pub fn visible_count(&self) -> usize {
        self.tiles.iter().filter(|t| t.visible).count()
    }

    /// Corridor vertices resident on the GPU.
    pub fn vertex_count(&self) -> usize {
        self.resident_vertices
    }

    /// Uploads the pools refused since the set was created.
    pub fn upload_failures(&self) -> usize {
        self.upload_failures
    }

    /// Tiles uploaded and tiles freed since the set was created.
    pub fn churn(&self) -> (u64, u64) {
        (self.uploads, self.evictions)
    }

    /// Frees every resident tile, cancels the builds and forgets the planet's tiles.
    pub fn release(&mut self, pool: &mut impl RiverPool) {
        for tile in self.tiles.drain(..) {
            if let Some(handle) = tile.handle {
                pool.free(handle);
            }
            if let Mesh::Pending(token) = tile.mesh {
                token.cancel();
            }
        }
        *self = Self::default();
    }
}

fn placement(mesh: &GpuTile, origin: DVec3, visible: bool) -> RiverPlacement {
    RiverPlacement {
        offset_m: (mesh.origin_m - origin).as_vec3(),
        radius_m: mesh.radius_m as f32,
        visible,
        east: mesh.east,
        north: mesh.north,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Mat3, Vec3};
    use vx_core::Projection;

    /// A small planet (10 km occluder) with the camera 500 m above it on +Z: the tangent length
    /// is sqrt(10,500^2 - 10,000^2) = 3,201.6 m and the tangent plane lies 976.2 m below the
    /// camera.
    const OCCLUDER_M: f64 = 10_000.0;
    const TILE_RADIUS_M: f64 = 500.0;

    fn camera() -> DVec3 {
        DVec3::new(0.0, 0.0, OCCLUDER_M + 500.0)
    }

    fn hidden(origin_m: DVec3, radius_m: f64) -> bool {
        beyond_horizon(camera(), OCCLUDER_M, origin_m, radius_m)
    }

    #[test]
    fn a_tile_on_the_far_side_of_the_planet_is_rejected() {
        assert!(hidden(DVec3::new(0.0, 0.0, -OCCLUDER_M), TILE_RADIUS_M));
        assert!(hidden(DVec3::new(0.0, 6_000.0, -8_000.0), TILE_RADIUS_M));
        assert!(hidden(DVec3::new(OCCLUDER_M, 0.0, 0.0), TILE_RADIUS_M));
    }

    #[test]
    fn a_tile_under_the_camera_is_kept() {
        assert!(!hidden(DVec3::new(0.0, 0.0, OCCLUDER_M), TILE_RADIUS_M));
        assert!(!hidden(DVec3::new(1_000.0, 0.0, 9_950.0), TILE_RADIUS_M));
    }

    #[test]
    fn a_tile_just_over_the_horizon_is_kept() {
        let d = camera().length();
        let tangent_m = (d * d - OCCLUDER_M * OCCLUDER_M).sqrt();
        // The tangent point of the horizon circle: the tile centre on the plane, half of it
        // visible.
        let on_horizon = DVec3::new(OCCLUDER_M * tangent_m / d, 0.0, OCCLUDER_M * OCCLUDER_M / d);
        assert!(!hidden(on_horizon, TILE_RADIUS_M));

        // The centre a little past the plane: the near edge of the sphere still shows.
        let past = on_horizon + DVec3::new(0.5 * TILE_RADIUS_M, 0.0, -0.5 * TILE_RADIUS_M);
        assert!(!hidden(past, TILE_RADIUS_M));
        assert!(hidden(past, 0.0), "a point there is hidden by the cone");
    }

    #[test]
    fn a_tile_past_the_tangent_plane_but_outside_the_cone_is_kept() {
        // On the occluder surface, 2 radii of the tile past the plane: a plane only test would
        // reject it, but the sphere pokes out of the tangent cone (a mountain on the limb).
        let d = camera().length();
        let h_squared = d * d - OCCLUDER_M * OCCLUDER_M;
        let z = d - h_squared / d - 2.0 * TILE_RADIUS_M;
        let origin = DVec3::new((OCCLUDER_M * OCCLUDER_M - z * z).sqrt(), 0.0, z);
        let along = d - origin.z;
        assert!(along - TILE_RADIUS_M > h_squared / d, "beyond the plane");
        assert!(!hidden(origin, TILE_RADIUS_M));
    }

    #[test]
    fn no_occluder_or_a_camera_inside_it_never_culls() {
        let far_side = DVec3::new(0.0, 0.0, -OCCLUDER_M);
        assert!(!beyond_horizon(camera(), 0.0, far_side, TILE_RADIUS_M));
        assert!(!beyond_horizon(camera(), -1.0, far_side, TILE_RADIUS_M));
        let inside = DVec3::new(0.0, 0.0, OCCLUDER_M - 1.0);
        assert!(!beyond_horizon(inside, OCCLUDER_M, far_side, TILE_RADIUS_M));
    }

    /// Every sampled point of a hidden sphere has a sight line that crosses the occluder, over
    /// cameras from the ground to orbit and spheres from the surface to a mountain top.
    #[test]
    fn rejected_spheres_are_hidden_along_every_sampled_sight_line() {
        let crosses = |camera: DVec3, point: DVec3| {
            let ray = point - camera;
            let t = (-camera.dot(ray) / ray.length_squared()).clamp(0.0, 1.0);
            (camera + ray * t).length() <= OCCLUDER_M * (1.0 + 1e-9)
        };
        let samples: Vec<DVec3> = (0..64)
            .map(|i| {
                let z = 1.0 - 2.0 * (f64::from(i) + 0.5) / 64.0;
                let ring = (1.0 - z * z).sqrt();
                let angle = f64::from(i) * 2.399_963_229_728_653;
                DVec3::new(ring * angle.cos(), ring * angle.sin(), z)
            })
            .collect();
        let (mut hidden_count, mut kept_count) = (0, 0);
        for altitude_m in [2.0, 100.0, 500.0, 3_000.0, 30_000.0] {
            let camera = DVec3::new(0.0, 0.0, OCCLUDER_M + altitude_m);
            for polar in 0..48 {
                let polar_rad = f64::from(polar) * std::f64::consts::PI / 47.0;
                for azimuth in 0..2 {
                    let azimuth_rad = f64::from(azimuth) * std::f64::consts::FRAC_PI_2;
                    for height_m in [0.0, 600.0, 2_500.0] {
                        let up = DVec3::new(
                            polar_rad.sin() * azimuth_rad.cos(),
                            polar_rad.sin() * azimuth_rad.sin(),
                            polar_rad.cos(),
                        );
                        let origin = up * (OCCLUDER_M + height_m);
                        for radius_m in [50.0, 500.0, 2_000.0] {
                            if !beyond_horizon(camera, OCCLUDER_M, origin, radius_m) {
                                kept_count += 1;
                                continue;
                            }
                            hidden_count += 1;
                            for s in &samples {
                                let point = origin + *s * radius_m;
                                assert!(
                                    crosses(camera, point),
                                    "visible point {point:?} of a rejected sphere at {origin:?} \
                                     radius {radius_m} from altitude {altitude_m}"
                                );
                            }
                        }
                    }
                }
            }
        }
        assert!(
            hidden_count > 200 && kept_count > 200,
            "{hidden_count} hidden and {kept_count} kept"
        );
    }

    /// Projection times the rotation only view matrix for a camera looking along `forward`.
    fn view_proj(forward: Vec3, up: Vec3) -> Mat4 {
        let right = forward.cross(up).normalize();
        let up = right.cross(forward);
        let orientation = Mat3::from_cols(right, up, -forward);
        Projection::reverse_z_infinite(std::f32::consts::FRAC_PI_3, 16.0 / 9.0, 0.05)
            * Mat4::from_mat3(orientation.transpose())
    }

    #[test]
    fn keeps_combines_distance_horizon_and_frustum() {
        // A planet of 600 km with the camera 5 km above it on +Z, looking along +X: the tangent
        // plane lies 10 km below the camera, so no tile in range is behind the horizon.
        let radius_m = 600_000.0;
        let camera = DVec3::new(0.0, 0.0, radius_m + 5_000.0);
        let cull = RiverCull::new(camera, view_proj(Vec3::X, Vec3::Z), radius_m);
        let on_surface = |east_m: f64, north_m: f64| {
            let (angle_x, angle_y) = (east_m / radius_m, north_m / radius_m);
            DVec3::new(
                radius_m * angle_x.sin(),
                radius_m * angle_y.sin(),
                radius_m * angle_x.cos() * angle_y.cos(),
            )
        };
        assert!(cull.keeps(on_surface(20_000.0, 0.0), 1_000.0), "ahead");
        assert!(
            !cull.keeps(on_surface(-20_000.0, 0.0), 1_000.0),
            "behind the camera, in range and over the horizon, so the frustum rejects it"
        );
        assert!(
            cull.keeps(on_surface(-10_000.0, 0.0), 20_000.0),
            "a big tile behind the camera whose sphere reaches into the view"
        );
        assert!(
            !cull.keeps(on_surface(0.0, 25_000.0), 1_000.0),
            "beside the camera, outside a side plane"
        );
        assert!(
            !cull.keeps(on_surface(40_000.0, 0.0), 1_000.0),
            "ahead but beyond the draw distance"
        );
        assert!(
            cull.keeps(on_surface(33_000.0, 0.0), 2_000.0),
            "the draw distance counts from the edge of the bounding sphere"
        );

        // A 10 km planet seen from above: the far side is in range and in the frustum, so only
        // the horizon rejects it.
        let small = DVec3::new(0.0, 0.0, 13_000.0);
        let near = DVec3::new(0.0, 0.0, 10_000.0);
        let far = DVec3::new(0.0, 0.0, -10_000.0);
        assert!((small - far).length() < RIVER_DRAW_DISTANCE_M);
        let looking_down = view_proj(-Vec3::Z, Vec3::X);
        let cull = RiverCull::new(small, looking_down, 10_000.0);
        assert!(cull.keeps(near, 500.0));
        assert!(!cull.keeps(far, 500.0));
        let no_horizon = RiverCull::new(small, looking_down, 0.0);
        assert!(no_horizon.keeps(far, 500.0));
    }

    /// The renderer's river pools as far as the resident set sees them: two first fit byte
    /// ranges of the real capacities with coalescing frees, so fragmentation counts.
    struct ModelPool {
        free: [Vec<(usize, usize)>; 2],
        meshes: Vec<Option<[(usize, usize); 2]>>,
        used: [usize; 2],
        peak: [usize; 2],
        visible: usize,
    }

    impl ModelPool {
        fn new(vertex_bytes: usize, index_bytes: usize) -> Self {
            Self {
                free: [vec![(0, vertex_bytes)], vec![(0, index_bytes)]],
                meshes: Vec::new(),
                used: [0; 2],
                peak: [0; 2],
                visible: 0,
            }
        }

        fn real() -> Self {
            Self::new(
                vx_render::RIVER_VERTEX_POOL_BYTES,
                vx_render::RIVER_INDEX_POOL_BYTES,
            )
        }

        fn take(&mut self, pool: usize, size: usize) -> Option<(usize, usize)> {
            let at = self.free[pool].iter().position(|r| r.1 >= size)?;
            let (offset, free) = self.free[pool][at];
            if free == size {
                self.free[pool].remove(at);
            } else {
                self.free[pool][at] = (offset + size, free - size);
            }
            self.used[pool] += size;
            self.peak[pool] = self.peak[pool].max(self.used[pool]);
            Some((offset, size))
        }

        fn give(&mut self, pool: usize, range: (usize, usize)) {
            let ranges = &mut self.free[pool];
            let at = ranges.partition_point(|r| r.0 < range.0);
            ranges.insert(at, range);
            if at + 1 < ranges.len() && ranges[at].0 + ranges[at].1 == ranges[at + 1].0 {
                ranges[at].1 += ranges[at + 1].1;
                ranges.remove(at + 1);
            }
            if at > 0 && ranges[at - 1].0 + ranges[at - 1].1 == ranges[at].0 {
                ranges[at - 1].1 += ranges[at].1;
                ranges.remove(at);
            }
            self.used[pool] -= range.1;
        }
    }

    impl RiverPool for ModelPool {
        fn upload(
            &mut self,
            vertices: &[RiverVertex],
            indices: &[u32],
            placement: RiverPlacement,
        ) -> Result<RiverMeshHandle, PoolError> {
            let needed = size_of_val(vertices);
            let Some(vertex) = self.take(0, needed) else {
                return Err(PoolError::VertexPoolFull {
                    needed,
                    largest_free: self.free[0].iter().map(|r| r.1).max().unwrap_or(0),
                });
            };
            let needed = size_of_val(indices);
            let Some(index) = self.take(1, needed) else {
                self.give(0, vertex);
                return Err(PoolError::IndexPoolFull {
                    needed,
                    largest_free: self.free[1].iter().map(|r| r.1).max().unwrap_or(0),
                });
            };
            self.visible += usize::from(placement.visible);
            self.meshes.push(Some([vertex, index]));
            Ok(RiverMeshHandle(self.meshes.len() as u32 - 1))
        }

        fn place(&mut self, handle: RiverMeshHandle, _placement: RiverPlacement) {
            assert!(
                self.meshes[handle.0 as usize].is_some(),
                "placed a freed mesh"
            );
        }

        fn free(&mut self, handle: RiverMeshHandle) {
            let [vertex, index] = self.meshes[handle.0 as usize]
                .take()
                .expect("freed a mesh twice");
            self.give(0, vertex);
            self.give(1, index);
        }
    }

    const PLANET_M: f64 = 600_000.0;

    /// A tile of `quads` corridor pieces at `dir` on the 600 km sphere.
    fn tile(dir: DVec3, radius_m: f64, quads: usize) -> RiverTile {
        RiverTile {
            origin_m: dir.normalize() * PLANET_M,
            radius_m,
            vertices: vec![
                vx_worldgen::RiverVertex {
                    position_m: [0.0; 3],
                    velocity_m_s: [1.0, 0.0],
                    class: 0,
                    depth_m: 0.0,
                    carve_level: 0,
                    water_mix: vx_worldgen::WaterMix::default(),
                };
                2 * (quads + 1)
            ],
            indices: (0..quads as u32)
                .flat_map(|q| [2 * q, 2 * q + 1, 2 * q + 2, 2 * q + 1, 2 * q + 3, 2 * q + 2])
                .collect(),
        }
    }

    /// A camera `altitude_m` above the 600 km sphere at `angle_rad` along the equator, looking
    /// along the flight.
    fn equator_cull(angle_rad: f64, altitude_m: f64) -> (RiverCull, DVec3) {
        let up = DVec3::new(angle_rad.cos(), angle_rad.sin(), 0.0);
        let forward = DVec3::new(-angle_rad.sin(), angle_rad.cos(), 0.0);
        let camera = up * (PLANET_M + altitude_m);
        (
            RiverCull::new(
                camera,
                view_proj(forward.as_vec3(), up.as_vec3()),
                PLANET_M - 4_000.0,
            ),
            camera,
        )
    }

    /// Every resident tile lies within the evict distance, every tile within the resident
    /// distance is resident once the backlog is empty, and the pool model's bytes match the set.
    fn assert_resident_set(set: &RiverSet, cull: &RiverCull, pool: &ModelPool) {
        let mut vertices = 0;
        for tile in &set.tiles {
            let distance_m = cull.distance_m(tile.origin_m, tile.radius_m);
            if tile.handle.is_some() {
                assert!(distance_m <= RIVER_EVICT_DISTANCE_M, "a far tile stayed");
                vertices += tile
                    .ready()
                    .expect("a resident tile is built")
                    .vertices
                    .len();
            } else {
                assert!(!tile.visible, "a tile off the GPU is marked drawn");
                if set.is_complete() && tile.refused_at.is_none() && tile.ready().is_some() {
                    assert!(
                        distance_m >= RIVER_RESIDENT_DISTANCE_M,
                        "a near tile is missing"
                    );
                }
            }
        }
        assert_eq!(vertices, set.vertex_count());
        assert_eq!(pool.used[0], vertices * size_of::<RiverVertex>());
    }

    #[test]
    fn the_resident_set_follows_the_camera_and_frees_what_it_leaves() {
        // Tiles every 0.01 rad (6 km) around the equator, 4,000 vertices each: 40 MB of
        // vertices in all against a 16 MiB pool, so the whole ring cannot be resident, and 112 KB
        // per tile, so the upload share brings in nine tiles a frame.
        let tiles: Vec<RiverTile> = (0..628)
            .map(|i| {
                let a = f64::from(i) * 0.01;
                tile(DVec3::new(a.cos(), a.sin(), 0.0), 4_000.0, 1_999)
            })
            .collect();
        let total: usize = tiles.iter().map(|t| t.vertices.len()).sum();
        assert!(total * size_of::<RiverVertex>() > vx_render::RIVER_VERTEX_POOL_BYTES);
        let mut set = RiverSet::new(tiles, &WaterLooks::clear());
        let mut pool = ModelPool::real();
        assert_eq!((set.tile_count(), set.resident_count()), (628, 0));

        // The first frames bring in the surroundings of the start within the upload share.
        let (cull, camera) = equator_cull(0.0, 1_000.0);
        set.update(&cull, camera, false, &mut pool);
        assert!(!set.is_complete() && set.resident_count() > 0);
        set.update(&cull, camera, false, &mut pool);
        assert!(set.is_complete());

        // One lap at 600 m per frame (far faster than the fly camera near the ground).
        let mut peak = 0;
        for frame in 0..6_284 {
            let (cull, camera) = equator_cull(f64::from(frame) * 0.001, 1_000.0);
            set.update(&cull, camera, frame % 500 == 1, &mut pool);
            assert_resident_set(&set, &cull, &pool);
            assert!(
                set.is_complete(),
                "one tile per frame keeps up with the flight"
            );
            peak = peak.max(set.resident_count());
        }
        assert_eq!(set.upload_failures(), 0);
        // 40 km either side plus the tile radius over a 6 km spacing.
        assert!(
            (12..=20).contains(&peak),
            "{peak} tiles resident at the peak"
        );
        let (uploads, evictions) = set.churn();
        assert!(
            uploads > 628,
            "the start of the lap is uploaded again at its end"
        );
        assert_eq!(uploads - evictions, set.resident_count() as u64);
        assert!(set.visible_count() > 0 && set.visible_count() < set.resident_count());

        // From orbit nothing is in range and everything is freed.
        let (cull, camera) = equator_cull(0.0, 300_000.0);
        set.update(&cull, camera, false, &mut pool);
        assert_eq!((set.resident_count(), set.vertex_count()), (0, 0));
        assert_eq!(pool.used, [0, 0]);
        assert_eq!(pool.free[0], vec![(0, vx_render::RIVER_VERTEX_POOL_BYTES)]);

        let (cull, camera) = equator_cull(1.0, 1_000.0);
        set.update(&cull, camera, false, &mut pool);
        assert!(set.resident_count() > 0);
        set.release(&mut pool);
        assert_eq!(pool.used, [0, 0]);
        assert_eq!(set.tile_count(), 0);
    }

    /// The renderer's vertex keeps the corridor's data, marks the outer two vertices of each
    /// three vertex section as the edge, and takes its palette entry from the looks.
    #[test]
    fn gpu_tiles_mark_the_corridor_edges() {
        let mut mesh = tile(DVec3::X, 1_000.0, 3);
        for (i, v) in mesh.vertices.iter_mut().enumerate() {
            v.class = 1;
            v.carve_level = 4;
            v.velocity_m_s = if i % 3 == 1 { [0.0, 2.0] } else { [0.0; 2] };
        }
        let count = mesh.vertices.len();
        let gpu = GpuTile::new(mesh, &WaterLooks::clear());
        assert_eq!(gpu.vertices.len(), count);
        for (i, v) in gpu.vertices.iter().enumerate() {
            assert_eq!(v.edge(), i % 3 != 1, "vertex {i}");
            assert_eq!((v.class(), v.carve_level(), v.palette()), (1, 4, 0));
        }
        let centre = gpu.vertices[1].velocity_m_s();
        assert!((centre[1] - 2.0).abs() < 0.1, "{centre:?}");
    }

    #[test]
    fn a_tile_hovering_at_the_resident_distance_is_not_churned() {
        let mut set = RiverSet::new(vec![tile(DVec3::X, 4_000.0, 99)], &WaterLooks::clear());
        let mut pool = ModelPool::real();
        // The camera swings across the resident distance and back, inside the evict distance.
        let near = (RIVER_RESIDENT_DISTANCE_M + 4_000.0 - 500.0) / PLANET_M;
        let far = (RIVER_RESIDENT_DISTANCE_M + 4_000.0 + 3_000.0) / PLANET_M;
        for frame in 0..200 {
            let (cull, camera) = equator_cull(if frame % 2 == 0 { near } else { far }, 0.0);
            set.update(&cull, camera, false, &mut pool);
            assert_eq!(set.resident_count(), 1);
        }
        assert_eq!(set.churn(), (1, 0));
    }

    #[test]
    fn uploads_respect_the_frame_budget_nearest_first() {
        // Five tiles of 1.2 MB each around the camera: three fit a 1 MB frame share only one
        // at a time (the first of a frame always goes), the nearest first.
        let quads = 1_200_000 / (2 * size_of::<RiverVertex>() + 24);
        let tiles: Vec<RiverTile> = [0.030, 0.010, 0.020, -0.015, 0.040]
            .iter()
            .map(|&a: &f64| tile(DVec3::new(a.cos(), a.sin(), 0.0), 1_000.0, quads))
            .collect();
        let mut set = RiverSet::new(tiles, &WaterLooks::clear());
        assert!(set.tiles[0].upload_bytes() > RIVER_UPLOAD_BYTES_PER_FRAME);
        let mut pool = ModelPool::real();
        let (cull, camera) = equator_cull(0.0, 100.0);
        let mut order = Vec::new();
        for frame in 0..5 {
            assert!(!set.is_complete() || frame == 0);
            set.update(&cull, camera, false, &mut pool);
            assert_eq!(set.resident_count(), frame + 1);
            let newest = (0..5)
                .find(|i| set.tiles[*i].handle.is_some() && !order.contains(i))
                .expect("one upload per frame");
            order.push(newest);
        }
        assert_eq!(order, [1, 3, 2, 0, 4]);
        assert!(set.is_complete());
    }

    #[test]
    fn a_refused_tile_is_retried_after_an_eviction_or_an_interval() {
        // A pool that holds one tile: the nearer tile goes in, the other is refused once and
        // not tried again until the first leaves.
        let near = tile(DVec3::new(1.0, 0.0, 0.0), 1_000.0, 99);
        let other_angle: f64 = 0.06;
        let other = tile(
            DVec3::new(other_angle.cos(), other_angle.sin(), 0.0),
            1_000.0,
            99,
        );
        let bytes = near.vertices.len() * size_of::<RiverVertex>();
        let mut set = RiverSet::new(vec![near, other], &WaterLooks::clear());
        let mut pool = ModelPool::new(bytes + 32, 1 << 20);
        let (cull, camera) = equator_cull(0.01, 0.0);
        for _ in 0..10 {
            set.update(&cull, camera, false, &mut pool);
        }
        assert_eq!((set.resident_count(), set.upload_failures()), (1, 1));
        assert!(
            set.is_complete(),
            "a refused tile does not hold the automation back"
        );
        // Standing still, the refused tile is tried again once per retry interval.
        for _ in 0..REFUSED_RETRY_UPDATES {
            set.update(&cull, camera, false, &mut pool);
        }
        assert_eq!((set.resident_count(), set.upload_failures()), (1, 2));

        // Past the second tile the first is evicted and the second fits.
        let (cull, camera) = equator_cull(0.06 + 0.06, 0.0);
        set.update(&cull, camera, false, &mut pool);
        set.update(&cull, camera, false, &mut pool);
        assert_eq!((set.resident_count(), set.upload_failures()), (1, 2));
        assert!(set.tiles[1].handle.is_some());
    }

    /// The corridors of the cached seed 1 atlas (built once otherwise), their looks, the
    /// direction of the tile with the most river segments and the planet radius.
    fn seed_1_corridors() -> (Arc<RiverCorridors>, Arc<WaterLooks>, DVec3, f64) {
        use vx_core::PlanetParams;
        use vx_worldgen::{AtlasProgress, PlanetAtlas, PlanetSampler};

        let params = PlanetParams::default();
        let (atlas, _) = PlanetAtlas::load_or_build(
            PlanetAtlas::default_cache_dir().as_deref(),
            1,
            &params,
            4,
            &AtlasProgress::default(),
        );
        let atlas = Arc::new(atlas);
        let sampler = Arc::new(PlanetSampler::new(1, &params, 1.0, Arc::clone(&atlas)));
        let corridors = Arc::new(RiverCorridors::new(sampler, RIVER_TILE_CELLS));
        let densest = corridors
            .tiles()
            .iter()
            .max_by_key(|t| t.segment_count())
            .expect("the planet has rivers")
            .origin_m
            .normalize();
        let looks = Arc::new(WaterLooks::new(&atlas));
        (corridors, looks, densest, params.radius_m())
    }

    /// The cull of a camera 1 km over the unit direction `up` of a planet of `radius_m`.
    fn cull_over(up: DVec3, radius_m: f64) -> (RiverCull, DVec3) {
        let forward = up.cross(DVec3::new(0.3, 0.5, 0.81)).normalize();
        let camera = up * (radius_m + 1_000.0);
        let cull = RiverCull::new(
            camera,
            view_proj(forward.as_vec3(), up.as_vec3()),
            radius_m - 4_000.0,
        );
        (cull, camera)
    }

    /// Updates `set` for the camera of [`cull_over`] until it is complete, `pause` between
    /// updates (the jobs' time to build); the cull.
    fn stand_over(
        set: &mut RiverSet,
        pool: &mut ModelPool,
        up: DVec3,
        radius_m: f64,
        pause: std::time::Duration,
    ) -> RiverCull {
        let (cull, camera) = cull_over(up, radius_m);
        for _ in 0..30_000 {
            set.update(&cull, camera, false, pool);
            if set.is_complete() {
                return cull;
            }
            std::thread::sleep(pause);
        }
        panic!("a stand did not settle");
    }

    fn built(set: &RiverSet) -> usize {
        set.tiles.iter().filter(|t| t.ready().is_some()).count()
    }

    /// The point 200 km from the unit direction `up` on a planet of `radius_m`.
    fn away_from(up: DVec3, radius_m: f64) -> DVec3 {
        (up + up.any_orthogonal_vector() * (200_000.0 / radius_m)).normalize()
    }

    /// The tiles of the real seed 1 planet build when the camera comes near and leave memory
    /// with it: a stand over the tile with the most river segments settles with its
    /// surroundings built and resident, a camera 200 km away holds no built tile, and the
    /// return builds the same tiles again. Loads the cached atlas (builds it once otherwise).
    #[test]
    #[cfg_attr(debug_assertions, ignore = "loads the 600 km atlas: release only")]
    fn the_seed_1_corridors_build_near_the_camera_and_leave_with_it() {
        let (corridors, looks, densest, radius_m) = seed_1_corridors();
        let mut set = RiverSet::inline(corridors, looks);
        assert!(!set.is_complete(), "complete before the first update");
        let mut pool = ModelPool::real();
        let now = std::time::Duration::ZERO;

        let cull = stand_over(&mut set, &mut pool, densest, radius_m, now);
        assert_resident_set(&set, &cull, &pool);
        let (resident, near) = (set.resident_count(), built(&set));
        assert!(
            resident > 0 && near >= resident,
            "{resident} resident, {near} built"
        );
        assert_eq!(set.upload_failures(), 0);
        let first_builds = set.build_count();

        let away = away_from(densest, radius_m);
        stand_over(&mut set, &mut pool, away, radius_m, now);
        stand_over(
            &mut set,
            &mut pool,
            (densest * 3.0 + away).normalize(),
            radius_m,
            now,
        );
        let far = stand_over(&mut set, &mut pool, away, radius_m, now);
        for tile in &set.tiles {
            if tile.ready().is_some() {
                assert!(far.distance_m(tile.origin_m, tile.radius_m) <= RIVER_EVICT_DISTANCE_M);
            }
        }

        stand_over(&mut set, &mut pool, densest, radius_m, now);
        assert_eq!(set.resident_count(), resident);
        assert!(set.build_count() >= first_builds + near as u64);
        println!(
            "RIVER-STAND tiles={} resident={resident} built={near} builds={} vertices={}",
            set.tile_count(),
            set.build_count(),
            set.vertex_count()
        );
    }

    /// The game's path: tiles built as jobs on a real job system settle to the same resident
    /// set as the inline builds, and a camera that leaves while the first builds are queued
    /// cancels them without holding the set back, then comes back to the same set.
    #[test]
    #[cfg_attr(debug_assertions, ignore = "loads the 600 km atlas: release only")]
    fn the_seed_1_corridors_build_as_jobs_and_settle() {
        let (corridors, looks, densest, radius_m) = seed_1_corridors();
        let mut pool = ModelPool::real();
        let mut inline = RiverSet::inline(Arc::clone(&corridors), Arc::clone(&looks));
        stand_over(
            &mut inline,
            &mut pool,
            densest,
            radius_m,
            std::time::Duration::ZERO,
        );
        let resident = inline.resident_count();
        inline.release(&mut pool);

        let jobs = JobSystem::new(2, &crate::scene::world::STAGE_NAMES);
        let mut set = RiverSet::from_corridors(corridors, looks, jobs.clone());
        let mut pool = ModelPool::real();
        let pause = std::time::Duration::from_millis(1);
        let (cull, camera) = cull_over(densest, radius_m);
        set.update(&cull, camera, false, &mut pool);
        assert!(!set.is_complete(), "the builds are queued");
        assert!(set.tiles.iter().any(|t| matches!(t.mesh, Mesh::Pending(_))));

        let far = stand_over(
            &mut set,
            &mut pool,
            away_from(densest, radius_m),
            radius_m,
            pause,
        );
        for tile in &set.tiles {
            let distance_m = far.distance_m(tile.origin_m, tile.radius_m);
            if distance_m > RIVER_EVICT_DISTANCE_M {
                assert!(
                    matches!(tile.mesh, Mesh::Missing | Mesh::Empty),
                    "a far tile kept its build"
                );
            }
        }
        // Other rivers flow 200 km away: their tiles are resident, none of the start's.
        assert_resident_set(&set, &far, &pool);

        let near = stand_over(&mut set, &mut pool, densest, radius_m, pause);
        assert_resident_set(&set, &near, &pool);
        assert_eq!(set.resident_count(), resident);
        assert_eq!(set.upload_failures(), 0);
        println!(
            "RIVER-JOBS resident={resident} builds={} queued={}",
            set.build_count(),
            jobs.queued_total()
        );
    }

    /// The live bug of 2026-11-09 (`vertex pool full`, 1,115 tiles without water): the
    /// corridors of the 600 km planet at seed 1 exceed the river vertex pool, so the whole set
    /// can never be resident. Along three great circles at 1 km altitude and at stands over the
    /// tiles with the most river segments, building each tile as it comes in range (D52), the
    /// resident set never fills the pools.
    #[test]
    #[cfg_attr(debug_assertions, ignore = "builds the 600 km atlas: release only")]
    fn the_seed_1_planet_streams_along_a_flight_without_a_refused_upload() {
        use vx_core::PlanetParams;
        use vx_worldgen::{AtlasProgress, PlanetAtlas, PlanetSampler};

        let params = PlanetParams::default();
        assert_eq!(params.radius_km, 600.0);
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let atlas = Arc::new(PlanetAtlas::build(
            1,
            &params,
            threads,
            &AtlasProgress::default(),
        ));
        let sampler = Arc::new(PlanetSampler::new(1, &params, 1.0, Arc::clone(&atlas)));
        let begin = std::time::Instant::now();
        let corridors = Arc::new(RiverCorridors::new(sampler, RIVER_TILE_CELLS));
        let index_ms = begin.elapsed().as_secs_f64() * 1.0e3;
        let radius_m = params.radius_m();
        let mut densest: Vec<(usize, DVec3)> = corridors
            .tiles()
            .iter()
            .map(|t| (t.segment_count(), t.origin_m.normalize()))
            .collect();
        densest.sort_unstable_by_key(|t| std::cmp::Reverse(t.0));
        densest.truncate(32);

        let begin = std::time::Instant::now();
        let looks = WaterLooks::new(&atlas);
        let looks_ms = begin.elapsed().as_secs_f64() * 1.0e3;
        let (worst, mean) = looks.quantisation_error();
        println!(
            "RIVER-PALETTE entries={} worst_weight_error={worst}/255 mean_weight_error={mean:.2}/255 \
             lake_weights={:?}",
            looks.palette().len(),
            looks.lake_weights()
        );
        println!("RIVER-HANDOVER index_ms={index_ms:.0} looks_ms={looks_ms:.0}");
        let mut set = RiverSet::inline(corridors, Arc::new(looks));
        let mut pool = ModelPool::real();
        let mut peak_resident = 0;
        let mut frames = 0_u64;
        let mut frame = |set: &mut RiverSet, pool: &mut ModelPool, up: DVec3, forward: DVec3| {
            let camera = up * (radius_m + 1_000.0);
            let cull = RiverCull::new(
                camera,
                view_proj(forward.as_vec3(), up.as_vec3()),
                radius_m - 4_000.0,
            );
            set.update(&cull, camera, frames.is_multiple_of(1_000), pool);
            frames += 1;
            peak_resident = peak_resident.max(set.resident_count());
        };

        // Three great circles at 500 m per frame: about 200 times the cruise speed at 1 km
        // (D47), so the upload share is the limit and the resident set lags behind.
        let step_rad = 500.0 / radius_m;
        let steps = (std::f64::consts::TAU / step_rad) as u32;
        for (a, b) in [
            (DVec3::X, DVec3::Y),
            (DVec3::Y, DVec3::Z),
            (DVec3::new(0.6, 0.0, 0.8), DVec3::new(-0.48, 0.8, 0.36)),
        ] {
            for i in 0..steps {
                let angle = f64::from(i) * step_rad;
                let up = a * angle.cos() + b * angle.sin();
                let forward = b * angle.cos() - a * angle.sin();
                frame(&mut set, &mut pool, up, forward);
            }
        }
        // A stand over each of the densest tiles until its surroundings are resident.
        for (_, up) in &densest {
            let forward = up.cross(DVec3::new(0.3, 0.5, 0.81)).normalize();
            let mut waited = 0;
            loop {
                frame(&mut set, &mut pool, *up, forward);
                waited += 1;
                if set.is_complete() {
                    break;
                }
                assert!(
                    waited < 600,
                    "a stand did not settle within ten seconds of frames"
                );
            }
            assert!(set.resident_count() > 0);
        }

        let (uploads, evictions) = set.churn();
        println!(
            "RIVER-RESIDENT candidate_tiles={} builds={} frames={frames} uploads={uploads} \
             evictions={evictions} peak_resident_tiles={peak_resident} peak_vertex_mb={:.2} of \
             {:.0} peak_index_mb={:.2} of {:.0}",
            set.tile_count(),
            set.build_count(),
            pool.peak[0] as f64 / 1.0e6,
            vx_render::RIVER_VERTEX_POOL_BYTES as f64 / 1.0e6,
            pool.peak[1] as f64 / 1.0e6,
            vx_render::RIVER_INDEX_POOL_BYTES as f64 / 1.0e6,
        );
        assert_eq!(set.upload_failures(), 0);
        assert!(
            pool.peak[0] < vx_render::RIVER_VERTEX_POOL_BYTES / 2
                && pool.peak[1] < vx_render::RIVER_INDEX_POOL_BYTES / 2,
            "the resident set leaves less than half of a river pool free"
        );
    }
}
