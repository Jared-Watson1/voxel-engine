//! The planet world: the octree clipmap (D20) decides which chunk keys exist and which are drawn;
//! this module generates and meshes them on the job system (D9, D12), uploads them within the
//! per frame byte budget, keeps their chunk table placements relative to a floating render origin
//! (D23), and replays the edit log at every level so an edit shows from the ground to orbit.
//!
//! The main thread only schedules, drains result channels, uploads and answers picking rays. The
//! octree's own update does bounded work per frame, and nothing here walks every node per frame.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Instant;

use glam::{DVec3, IVec3, Vec3};
use vx_core::{
    AtmosphereParams, Budgets, CHUNK_SIZE, CancelToken, DisplayParams, JobSystem, LightingParams,
    PackedInstance, PlanetParams, Priority, PriorityCell, QualityPreset, Stage, StageStats,
    WorldConfig, WorldPos,
};
use vx_render::{
    ChunkFade, ChunkPlacement, FADE_TICKS, InstanceHandle, InstancePlacement, MATERIAL_TILE_M,
    MeshHandle, MeshUpload, PoolError, Renderer, VARIATION_PERIOD_M,
};
use vx_voxel::{
    ALL_FACES_MASK, Brush, BrushShape, Chunk, ChunkKey, ChunkStore, DISTANCE_UNITS_PER_VOXEL, Face,
    KeyMap, LodCoverage, LodMotion, LodParams, LodStats, LodTree, LodUpdate, PackedMesh, Voxel,
    cone_sees_box, transition_slab,
};
use vx_worldgen::{ChunkClass, Flora, PlanetSampler, mesh_surface_chunk};

use crate::scene::edits::{EditBatches, EditLog};

pub const STAGE_GENERATE: Stage = Stage(0);
pub const STAGE_MESH: Stage = Stage(1);
/// River corridor tiles built near the camera (D52), queued by `rivers::RiverSet`.
pub const STAGE_RIVERS: Stage = Stage(2);
/// The stage of a game's jobs on [`Ctx::jobs`](crate::Ctx::jobs): a row of its own in the debug
/// overlay, apart from the engine's stages, whose times BENCH and the budgets read. The jobs share
/// the workers and the queue with the engine, so an automated run waits for them before it
/// measures and its queue lengths count them.
pub const STAGE_GAME: Stage = Stage(3);
/// Building ships from their models (D76).
pub const STAGE_SHIPS: Stage = Stage(4);
/// The ground of the ships: collision meshes near them (D87), and the height tiles that their
/// flight computers will measure.
pub const STAGE_SHIP_GROUND: Stage = Stage(5);
/// The planet's picture for the hologram (D104), once per world.
pub const STAGE_HOLOGRAM: Stage = Stage(6);
pub const STAGE_NAMES: [&str; 7] = [
    "generate",
    "mesh",
    "rivers",
    "game",
    "ships",
    "ship ground",
    "hologram",
];

/// Seconds between repeated pool full log lines.
const POOL_FULL_LOG_INTERVAL_S: f64 = 2.0;
/// Frames of failed upload retries after which the failure is counted. The upload keeps retrying
/// and the key is never reported ready without its mesh, so the octree keeps the parent drawn and
/// no hole opens (D20); a full pool is an error the overlay shows, not a silent gap.
const UPLOAD_RETRY_FRAMES: u32 = 120;
/// A transition slab on a face saturated at the distance clamp (about four voxels) is skipped only
/// while the sampler's estimate of the gap between this chunk's surface and the finer one stays
/// under this many voxels of the level (D26).
const MAX_GAP_FOR_SLAB_SKIP_VOXELS: f64 = 2.0;
/// Coarsest level whose resident samples a picking ray reads before falling back to the sampler.
const PICK_MAX_LEVEL: u8 = 3;
/// Frames an edit's remeshes may wait for the slowest of them before the ones that arrived upload
/// anyway, so a starved job delays an edit by at most this long.
const EDIT_BATCH_MAX_FRAMES: u64 = 60;
/// Frames between the debug build's full walks that check the pending and meshed counters.
const COUNTER_CHECK_FRAMES: u64 = 256;
/// Range of the streaming coverage measure ([`LodCoverage`], M4.8 S): drawn leaves within this
/// distance of the camera count towards the share drawn coarser than wanted.
pub const COVERAGE_RANGE_M: f64 = 2000.0;
/// Level changes committed inside the view and within this distance of the camera count as
/// visible level changes (M4.8 S); without a crossfade each is a pop.
pub const VIEW_COMMIT_RANGE_M: f64 = 1500.0;
/// A camera step longer than this in one update is a teleport, not motion: the velocity estimate
/// restarts from zero (M4.8 S).
const TELEPORT_STEP_M: f64 = 2000.0;
/// Time constant of the smoothing of the camera velocity estimate, seconds (M4.8 S).
const VELOCITY_SMOOTHING_S: f64 = 0.25;
/// Longest time after the world starts or the camera teleports during which level changes swap at
/// once instead of crossfading, seconds (M4.8 S): the whole view is replaced level by level then,
/// and a crossfade per level would only hold it back. Ends earlier once the octree settles.
const CUT_SETTLE_S: f64 = 5.0;
/// Frames between walks of the octree for the coverage measure, which costs as much as the rest
/// of a quiet octree update (M4.8 S).
const COVERAGE_EVERY_FRAMES: u64 = 8;
/// Most roots the octree may start from: a radius and level count that would give more are
/// raised to a coarser top level (D30), since every root is generated and meshed at startup.
const MAX_ROOTS: usize = 4096;

enum Message {
    Generated {
        key: ChunkKey,
        generation: u64,
        priority: Priority,
        store: ChunkStore,
        has_surface: bool,
        generate_ms: f64,
    },
    Meshed {
        key: ChunkKey,
        generation: u64,
        priority: Priority,
        mesh: PackedMesh,
        /// The chunk's plants and rocks (D59), scattered on the same job.
        instances: Vec<PackedInstance>,
        mesh_ms: f64,
        scatter_ms: f64,
    },
}

struct Upload {
    priority: Priority,
    seq: u64,
    key: ChunkKey,
    generation: u64,
    retries: u32,
    /// Empty when the regenerated chunk has no surface: the upload frees the old mesh.
    mesh: PackedMesh,
    /// Uploaded and freed with the mesh, so an edit's plants change in the same frame (D59).
    instances: Vec<PackedInstance>,
}

impl Upload {
    fn bytes(&self) -> usize {
        self.mesh.vertex_bytes()
            + self.mesh.index_bytes()
            + self.instances.len() * size_of::<PackedInstance>()
    }
}

impl PartialEq for Upload {
    fn eq(&self, other: &Self) -> bool {
        self.priority == other.priority && self.seq == other.seq
    }
}

impl Eq for Upload {}

impl PartialOrd for Upload {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Upload {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (self.priority, self.seq).cmp(&(other.priority, other.seq))
    }
}

/// One key the octree asked for.
struct Node {
    /// Taken from a world wide counter on every generate or edit, so a result from an earlier
    /// generation of this key, or from a previous residency of it, is dropped.
    generation: u64,
    token: CancelToken,
    /// The octree's priority for the key, shared with its queued generate and mesh jobs and
    /// re-ranked as the camera moves (M4.8 S).
    cell: PriorityCell,
    /// Compressed samples once generated; `None` while pending or when the key was classified
    /// as all air or all rock from its bounds.
    store: Option<ChunkStore>,
    mesh: Option<MeshHandle>,
    /// The chunk's batch of plants and rocks (D59), placed like the mesh.
    instances: Option<InstanceHandle>,
    /// A job for the current generation is in flight.
    pending: bool,
    /// The octree has been told this key is ready; later remeshes swap the mesh in place.
    reported: bool,
    visible: bool,
    mask: u8,
    bytes: usize,
    /// The key's part in a level change crossfade (M4.8 S). An outgoing key stays drawn until
    /// the octree ends the crossfade.
    fade: Option<NodeFade>,
}

/// A key's part in a level change crossfade (M4.8 S).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NodeFade {
    /// The crossfades' clock when it started ([`World::fade_tick`]).
    start: u8,
    outgoing: bool,
    /// The key is one of the finer chunks of the level change.
    fine: bool,
}

/// What a key the octree released while it faded out (a merge's children, M4.8 S) still draws
/// until its crossfade ends.
struct Ghost {
    key: ChunkKey,
    mask: u8,
    mesh: Option<MeshHandle>,
    /// Kept only for the layers the coarser chunk does not scatter.
    instances: Option<InstanceHandle>,
}

/// Where the resident chunks live: the renderer in the game, a model of its pools in tests. The
/// methods are the renderer's of the same names.
pub trait ChunkPool {
    fn upload_mesh(
        &mut self,
        mesh: &MeshUpload,
        placement: ChunkPlacement,
    ) -> Result<MeshHandle, PoolError>;
    fn set_placement(&mut self, handle: MeshHandle, placement: ChunkPlacement);
    fn set_fade(&mut self, handle: MeshHandle, fade: ChunkFade);
    fn free_mesh(&mut self, handle: MeshHandle);
    fn upload_instances(
        &mut self,
        instances: &[PackedInstance],
        placement: InstancePlacement,
    ) -> Result<InstanceHandle, PoolError>;
    fn set_instance_placement(&mut self, handle: InstanceHandle, placement: InstancePlacement);
    fn set_instance_fade(&mut self, handle: InstanceHandle, fade: ChunkFade, layers: u8);
    fn free_instances(&mut self, handle: InstanceHandle);
    fn set_fade_clock(&mut self, tick: u8);
}

impl ChunkPool for Renderer {
    fn upload_mesh(
        &mut self,
        mesh: &MeshUpload,
        placement: ChunkPlacement,
    ) -> Result<MeshHandle, PoolError> {
        Renderer::upload_mesh(self, mesh, placement)
    }

    fn set_placement(&mut self, handle: MeshHandle, placement: ChunkPlacement) {
        Renderer::set_placement(self, handle, placement);
    }

    fn set_fade(&mut self, handle: MeshHandle, fade: ChunkFade) {
        Renderer::set_fade(self, handle, fade);
    }

    fn free_mesh(&mut self, handle: MeshHandle) {
        Renderer::free_mesh(self, handle);
    }

    fn upload_instances(
        &mut self,
        instances: &[PackedInstance],
        placement: InstancePlacement,
    ) -> Result<InstanceHandle, PoolError> {
        Renderer::upload_instances(self, instances, placement)
    }

    fn set_instance_placement(&mut self, handle: InstanceHandle, placement: InstancePlacement) {
        Renderer::set_instance_placement(self, handle, placement);
    }

    fn set_instance_fade(&mut self, handle: InstanceHandle, fade: ChunkFade, layers: u8) {
        Renderer::set_instance_fade(self, handle, fade, layers);
    }

    fn free_instances(&mut self, handle: InstanceHandle) {
        Renderer::free_instances(self, handle);
    }

    fn set_fade_clock(&mut self, tick: u8) {
        Renderer::set_fade_clock(self, tick);
    }
}

/// Counters shown in the overlay and the BENCH line.
#[derive(Debug, Clone, Default)]
pub struct WorldStats {
    pub nodes: usize,
    pub meshed: usize,
    pub pending: usize,
    pub upload_queued: usize,
    pub upload_bytes_frame: usize,
    pub upload_bytes_peak: usize,
    pub upload_ms_frame: f64,
    pub voxel_bytes: usize,
    pub voxel_bytes_peak: usize,
    pub generated_total: u64,
    pub meshed_total: u64,
    pub uploaded_total: u64,
    pub upload_failures: u64,
    pub last_generate_ms: f64,
    pub last_mesh_ms: f64,
    /// The vegetation scatter's share of the last mesh job and its largest (D59).
    pub last_scatter_ms: f64,
    pub scatter_ms_max: f64,
    /// Batches of plants uploaded and failed uploads (a full instance pool; the chunk keeps its
    /// mesh, its plants are missing until it is regenerated).
    pub instance_uploads: u64,
    pub instance_upload_failures: u64,
    /// Main thread time of the whole update this frame and its peak.
    pub update_ms: f64,
    pub update_ms_max: f64,
    /// Main thread time of the octree's update this frame and its peak.
    pub lod_ms: f64,
    pub lod_ms_max: f64,
    pub rebases: u64,
    pub rebase_ms_max: f64,
    pub edits: u64,
    pub edit_log_entries: usize,
    /// Remeshes held until the rest of their edit's batch arrives.
    pub edit_held: usize,
    pub edits_rejected: u64,
    pub queued_peak: usize,
    pub stages: Vec<StageStats>,
    pub lod: LodStats,
    /// Drawn leaves near the camera coarser than wanted (M4.8 S).
    pub coverage: LodCoverage,
    /// Level changes shown inside the view within [`VIEW_COMMIT_RANGE_M`] (M4.8 S).
    pub view_commits: u64,
    /// Of those, the ones that swapped in one frame, without a crossfade: visible pops.
    pub pops: u64,
    /// Regions in a crossfade and the released chunks still drawn in one (M4.8 S).
    pub fading: usize,
    pub ghosts: usize,
    /// Camera speed estimated from its motion between updates, m/s.
    pub speed_m_s: f64,
    /// This frame's split start and upload budgets, scaled by the speed (M4.8 S).
    pub split_starts_budget: usize,
    pub upload_bytes_budget: usize,
    /// Queued keys re-ranked since the world was created.
    pub reranked_total: u64,
}

/// Where the camera looks, for the streaming measures (M4.8 S).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamView {
    /// Unit view direction in the body fixed frame.
    pub forward: DVec3,
    /// Cosine of the half angle of a cone around `forward` that contains the view frustum.
    pub cos_half_angle: f64,
}

impl StreamView {
    /// The cone around `forward` containing a frustum of vertical field of view `fov_y_rad` and
    /// width over height `aspect`.
    pub fn new(forward: DVec3, fov_y_rad: f64, aspect: f64) -> Self {
        let t = (fov_y_rad * 0.5).tan();
        let half_diagonal = (t * (1.0 + aspect * aspect).sqrt()).atan();
        Self {
            forward: forward.normalize_or(DVec3::NEG_Z),
            cos_half_angle: half_diagonal.cos(),
        }
    }

    /// True when the box `min`..`max` seen from `camera` may overlap the cone.
    pub fn sees(&self, camera: DVec3, min: DVec3, max: DVec3) -> bool {
        cone_sees_box(camera, self.forward, self.cos_half_angle, min, max)
    }
}

pub struct World {
    config: WorldConfig,
    planet: PlanetParams,
    sampler: Arc<PlanetSampler>,
    /// The vegetation models and scatter rules (D59); `None` scatters nothing.
    flora: Option<Arc<Flora>>,
    jobs: JobSystem,
    lod: LodTree,
    nodes: KeyMap<Node>,
    /// Every brush applied this session. A generate or mesh job replays the brushes that reach
    /// its samples, at its own level, so edits survive eviction and show at every level (D16, D20).
    edits: EditLog,
    batches: EditBatches<Upload>,
    /// The union of the per level shells, which the octree covers.
    shell_m: (f64, f64),
    /// The intersection of the per level shells, inside which a brush must stay so every level
    /// meshes it and classification stays exact.
    edit_shell_m: (f64, f64),
    frame: u64,
    counts: Counts,
    /// The render origin in body fixed metres (D23).
    origin: DVec3,
    next_generation: u64,
    tx: Sender<Message>,
    rx: Receiver<Message>,
    uploads: BinaryHeap<Reverse<Upload>>,
    upload_seq: u64,
    last_pool_full_log: Option<Instant>,
    last_edit_reject_log: Option<Instant>,
    stats: WorldStats,
    /// Camera position and time of the previous update and the smoothed velocity (M4.8 S).
    last_camera: Option<(DVec3, Instant)>,
    velocity_m_s: DVec3,
    /// Priority cells changed since the job heap was last rebuilt.
    rerank_due: bool,
    /// The clock of the octree's request deadlines starts here (M4.8 S).
    created: Instant,
    /// The released chunks still fading out (M4.8 S).
    ghosts: Vec<Ghost>,
    /// When the world started or the camera last teleported, until the octree settles or
    /// [`CUT_SETTLE_S`] passes: level changes swap at once.
    cut_at: Option<Instant>,
}

impl World {
    /// A world on `sampler`, which the caller builds off the main thread (its constructor walks
    /// every river of the atlas, D9).
    pub fn new(
        config: WorldConfig,
        sampler: Arc<PlanetSampler>,
        jobs: JobSystem,
        camera: DVec3,
    ) -> Self {
        let planet = *sampler.params();
        let config = with_lod_levels_for_shell(config, level_shells(&sampler, config.lod_levels).0);
        // The shells of the levels the root count guard settled on.
        let (shell, edit_shell) = level_shells(&sampler, config.lod_levels);
        tracing::info!(
            "shell {:.0} m to {:.0} m above the mean radius, editable {:.0} m to {:.0} m",
            shell.0 - sampler.radius_m(),
            shell.1 - sampler.radius_m(),
            edit_shell.0 - sampler.radius_m(),
            edit_shell.1 - sampler.radius_m()
        );
        // The octree asks the sampler before requesting a key, so keys the atlas bounds exclude
        // (deep under or high above the local surface) are never generated (D32).
        let shell_test = {
            let sampler = Arc::clone(&sampler);
            Arc::new(move |key: ChunkKey| sampler.may_hold_surface(key))
        };
        let lod = LodTree::with_shell_test(LodParams::new(&config, shell), shell_test);
        let (tx, rx) = channel();
        Self {
            config,
            planet,
            sampler,
            flora: None,
            jobs,
            lod,
            nodes: KeyMap::default(),
            edits: EditLog::default(),
            batches: EditBatches::default(),
            shell_m: shell,
            edit_shell_m: edit_shell,
            frame: 0,
            counts: Counts::default(),
            origin: snap_to_voxel_grid(camera, config.voxel_size_m),
            next_generation: 1,
            tx,
            rx,
            uploads: BinaryHeap::new(),
            upload_seq: 0,
            last_pool_full_log: None,
            last_edit_reject_log: None,
            stats: WorldStats::default(),
            last_camera: None,
            velocity_m_s: DVec3::ZERO,
            rerank_due: false,
            created: Instant::now(),
            ghosts: Vec::new(),
            cut_at: None,
        }
    }

    /// The configuration the world runs with (`lod_levels` may be higher than asked, see
    /// [`World::config_matches`]).
    pub fn config(&self) -> &WorldConfig {
        &self.config
    }

    /// True when `requested` would give this same world: equal after the root count guard
    /// against this world's shell, the lighting block aside ([`shapes_same_world`]).
    pub fn config_matches(&self, requested: &WorldConfig) -> bool {
        let shell = level_shells(&self.sampler, requested.lod_levels).0;
        shapes_same_world(&self.config, &with_lod_levels_for_shell(*requested, shell))
    }

    /// True when `requested` gives this world's terrain: equal but for the atmosphere
    /// ([`same_terrain`]).
    pub fn planet_matches(&self, requested: &PlanetParams) -> bool {
        same_terrain(&self.planet, requested)
    }

    /// Takes a new lighting block and atmosphere, the parts of the configuration that change only
    /// how the world is drawn ([`World::config_matches`], [`World::planet_matches`]).
    pub fn set_look(&mut self, lighting: LightingParams, atmosphere: AtmosphereParams) {
        self.config.lighting = lighting;
        self.planet.atmosphere = atmosphere;
    }

    /// Takes a new quality preset name and display block, which change only how the world is
    /// drawn (M4.7); the preset's world fields (the LOD radius) are compared by
    /// [`World::config_matches`] like any other.
    pub fn set_display(&mut self, quality: Option<QualityPreset>, display: DisplayParams) {
        self.config.quality = quality;
        self.config.display = display;
    }

    pub fn planet(&self) -> &PlanetParams {
        &self.planet
    }

    /// Sets the vegetation the mesh jobs scatter from now on (D59), built off the main thread;
    /// chunks meshed before keep their plants until they are regenerated.
    pub fn set_flora(&mut self, flora: Arc<Flora>) {
        self.flora = Some(flora);
    }

    pub fn sampler(&self) -> &Arc<PlanetSampler> {
        &self.sampler
    }

    pub fn edits(&self) -> &EditLog {
        &self.edits
    }

    pub fn flora(&self) -> Option<&Arc<Flora>> {
        self.flora.as_ref()
    }

    pub fn stats(&self) -> &WorldStats {
        &self.stats
    }

    /// The render origin in body fixed metres; the camera offset sent to the GPU is the camera
    /// position minus this.
    pub fn origin(&self) -> DVec3 {
        self.origin
    }

    /// Moves the render origin without the rebase threshold, for placing the camera before any
    /// mesh exists; resident meshes keep their old placements until the next rebase.
    pub fn set_origin(&mut self, origin: DVec3) {
        self.origin = self.snap_to_voxel_grid(origin);
    }

    /// The render origin sits on the level 0 voxel grid, so every chunk offset is a whole number
    /// of voxels and exact in f32 (under 2^24 voxels), and `local * voxel_size + offset` is exact
    /// while it stays under 32,768 voxels of its level (packed positions are 1/1024 voxel, face
    /// vertices 1/512, D26), which `WorldConfig::max_origin_rebase_m` guarantees. Two chunks that
    /// share a vertex then compute the same f32 position on the GPU whatever their levels (rule 6);
    /// `WorldConfig::validate` requires the power of two voxel size this needs.
    fn snap_to_voxel_grid(&self, p: DVec3) -> DVec3 {
        snap_to_voxel_grid(p, self.config.voxel_size_m)
    }

    /// Height of `position` above the terrain under it (full detail height, no edits).
    pub fn altitude_m(&self, position: DVec3) -> f64 {
        position.length() - self.planet.radius_m() - self.sampler.height_m(position)
    }

    /// True once nothing is requested, queued or uploading, so measurements can start from a
    /// settled state.
    pub fn is_settled(&self) -> bool {
        self.lod.is_settled()
            && self.uploads.is_empty()
            && self.batches.is_empty()
            && self.jobs.queued_total() == 0
            && self.jobs.all_stats().iter().all(|s| s.running == 0)
            && self.counts.pending == 0
    }

    /// Runs the main thread part of the pipeline for one frame: the render origin, the octree,
    /// worker results and uploads within the byte budget.
    pub fn update(&mut self, camera: WorldPos, view: StreamView, pool: &mut impl ChunkPool) {
        self.update_at(camera, view, Instant::now(), pool);
    }

    /// [`World::update`] at the time `now` of the camera's motion and the crossfades.
    fn update_at(
        &mut self,
        camera: WorldPos,
        view: StreamView,
        now: Instant,
        pool: &mut impl ChunkPool,
    ) {
        profiling::scope!("World::update");
        let start = Instant::now();
        self.frame += 1;
        if self.last_camera.is_none() {
            self.created = now;
            self.cut_at = Some(now);
        }
        self.track_velocity(camera.m, now);
        self.rebase_if_needed(camera.m, pool);
        if self
            .cut_at
            .is_some_and(|at| (now - at).as_secs_f64() > CUT_SETTLE_S || self.lod.is_settled())
        {
            self.cut_at = None;
        }
        let lod_start = Instant::now();
        self.scale_budgets();
        let motion = LodMotion {
            velocity_m_s: self.velocity_m_s,
            forward: view.forward,
            lead_s: self.config.lod_lead_s,
            split_starts: self.stats.split_starts_budget,
            time_s: (now - self.created).as_secs_f64(),
            fade_s: if self.cut_at.is_none() {
                self.config.lod_fade_s
            } else {
                0.0
            },
            view_cos_half_angle: view.cos_half_angle,
        };
        let update = self.lod.update_moving(camera.m, &motion);
        self.stats.lod_ms = lod_start.elapsed().as_secs_f64() * 1.0e3;
        self.stats.lod_ms_max = self.stats.lod_ms_max.max(self.stats.lod_ms);
        for request in &update.requests {
            self.request(request.key, request.priority);
        }
        self.rerank(&update.priorities);
        self.reprioritize_jobs();
        self.apply_level_changes(&update, camera.m, &view, self.fade_tick(now), pool);
        self.poll_results();
        self.upload(pool);
        self.refresh_stats();
        if self.frame.is_multiple_of(COVERAGE_EVERY_FRAMES) {
            self.stats.coverage = self.lod.coverage(camera.m, view.forward, COVERAGE_RANGE_M);
        }
        let ms = start.elapsed().as_secs_f64() * 1.0e3;
        self.stats.update_ms = ms;
        self.stats.update_ms_max = self.stats.update_ms_max.max(ms);
    }

    /// Applies the octree's visibility, crossfade and mask changes to the chunk table and
    /// releases what it let go. Each changed key is written once, in its final state.
    fn apply_level_changes(
        &mut self,
        update: &LodUpdate,
        camera: DVec3,
        view: &StreamView,
        tick: u8,
        pool: &mut impl ChunkPool,
    ) {
        pool.set_fade_clock(tick);
        for &region in &update.fade_ends {
            for key in family(region) {
                if let Some(node) = self.nodes.get_mut(&key)
                    && node.fade.take().is_some()
                {
                    self.write_node(key, pool);
                }
            }
        }
        if !update.fade_ends.is_empty() {
            // Sorted, so the ghosts of a region are found by its key.
            let mut ended = update.fade_ends.clone();
            ended.sort_unstable();
            self.ghosts.retain(|g| {
                let over = ended.binary_search(&g.key.parent()).is_ok();
                if over {
                    free_ghost(g, pool);
                }
                !over
            });
        }
        for &(key, visible) in &update.visibility {
            if let Some(node) = self.nodes.get_mut(&key) {
                node.visible = visible;
            }
        }
        for fade in &update.fade_starts {
            for key in family(fade.key) {
                let coarse = key == fade.key;
                if let Some(node) = self.nodes.get_mut(&key) {
                    node.fade = Some(NodeFade {
                        start: tick,
                        outgoing: coarse == fade.split,
                        fine: !coarse,
                    });
                    if coarse == fade.split {
                        // The outgoing side's mask ([`vx_voxel::LodFade`]): the coarse chunk ends
                        // on the finer level's faces, as its neighbours and its children do (D22).
                        node.mask = if coarse { ALL_FACES_MASK } else { 0 };
                    }
                }
            }
        }
        for &(key, mask) in &update.masks {
            if let Some(node) = self.nodes.get_mut(&key) {
                node.mask = mask;
            }
            // Every key shown in this update is among the masks.
            self.write_node(key, pool);
        }
        for &(key, visible) in &update.visibility {
            if !visible {
                self.write_node(key, pool);
            } else if self.in_view(key, camera, view) {
                self.stats.view_commits += 1;
                if self.nodes.get(&key).is_none_or(|n| n.fade.is_none()) {
                    self.stats.pops += 1;
                }
            }
        }
        for &key in &update.releases {
            self.remove(key, pool);
        }
    }

    /// Sets this frame's split start and upload budgets from the camera speed: linear from the
    /// values at rest to the fast ones at [`Budgets::STREAMING_FAST_SPEED_M_S`], and back to the
    /// values at rest while the last update overran [`Budgets::MAIN_THREAD_MS`] or the queue holds
    /// over [`Budgets::STREAMING_QUEUED_JOBS_MAX`] jobs (M4.8 S, rule 4).
    fn scale_budgets(&mut self) {
        let busy = self.jobs.queued_total() > Budgets::STREAMING_QUEUED_JOBS_MAX;
        let f = if self.stats.update_ms > Budgets::MAIN_THREAD_MS || busy {
            0.0
        } else {
            (self.stats.speed_m_s / Budgets::STREAMING_FAST_SPEED_M_S).clamp(0.0, 1.0)
        };
        let lerp = |rest: usize, fast: usize| rest + ((fast - rest) as f64 * f).round() as usize;
        self.stats.split_starts_budget = lerp(
            Budgets::SPLIT_STARTS_PER_UPDATE,
            Budgets::SPLIT_STARTS_PER_UPDATE_FAST,
        );
        self.stats.upload_bytes_budget = lerp(
            Budgets::UPLOAD_BYTES_PER_FRAME,
            Budgets::UPLOAD_BYTES_PER_FRAME_FAST,
        );
    }

    /// Moves the queued jobs and uploads of re-ranked keys to their new priorities (M4.8 S). The
    /// job heap is rebuilt by the next worker to take a job; the upload heap, a few entries at
    /// most frames, here.
    fn rerank(&mut self, priorities: &[vx_voxel::LodRequest]) {
        if priorities.is_empty() {
            return;
        }
        for r in priorities {
            if let Some(node) = self.nodes.get(&r.key) {
                node.cell.set(r.priority);
            }
        }
        self.stats.reranked_total += priorities.len() as u64;
        self.rerank_due = true;
        if !self.uploads.is_empty() {
            let mut uploads = std::mem::take(&mut self.uploads).into_vec();
            for Reverse(u) in &mut uploads {
                // An edit's upload keeps its place in front (D9).
                if u.priority != Priority::EDIT
                    && let Some(node) = self.nodes.get(&u.key)
                {
                    u.priority = node.cell.get();
                }
            }
            self.uploads = BinaryHeap::from(uploads);
        }
    }

    /// Asks the workers to rebuild the job heap from the priority cells at most every
    /// [`Budgets::STREAMING_RERANK_FRAMES`] frames.
    fn reprioritize_jobs(&mut self) {
        if self.rerank_due && self.frame.is_multiple_of(Budgets::STREAMING_RERANK_FRAMES) {
            self.rerank_due = false;
            self.jobs.reprioritize();
        }
    }

    /// Smooths the camera velocity from its motion since the last update; a step longer than
    /// [`TELEPORT_STEP_M`] restarts it from rest.
    fn track_velocity(&mut self, camera: DVec3, now: Instant) {
        if let Some((last, at)) = self.last_camera {
            let dt_s = (now - at).as_secs_f64();
            let step = camera - last;
            if step.length() > TELEPORT_STEP_M {
                self.velocity_m_s = DVec3::ZERO;
                self.cut_at = Some(now);
            } else if dt_s > 0.0 {
                let k = 1.0 - (-dt_s / VELOCITY_SMOOTHING_S).exp();
                self.velocity_m_s += (step / dt_s - self.velocity_m_s) * k;
            }
        }
        self.last_camera = Some((camera, now));
        self.stats.speed_m_s = self.velocity_m_s.length();
    }

    /// True when `key`'s box lies within [`VIEW_COMMIT_RANGE_M`] of the camera and may overlap
    /// the view cone.
    fn in_view(&self, key: ChunkKey, camera: DVec3, view: &StreamView) -> bool {
        let (min, max) = key.bounds_m(self.config.voxel_size_m);
        let d_m = (min - camera).max(camera - max).max(DVec3::ZERO).length();
        d_m <= VIEW_COMMIT_RANGE_M && view.sees(camera, min, max)
    }

    /// The crossfades' clock at `now`: [`FADE_TICKS`] per `lod_fade_s`, modulo 256.
    fn fade_tick(&self, now: Instant) -> u8 {
        if self.config.lod_fade_s <= 0.0 {
            return 0;
        }
        let fades = (now - self.created).as_secs_f64() / self.config.lod_fade_s;
        ((fades * f64::from(FADE_TICKS)) as u64 % 256) as u8
    }

    /// The layers (bit per `Layer`) whose coarsest scattering level is `level`: in a level change
    /// between `level` and the next, only the finer chunks hold their plants (D59). Trees go on
    /// to the far tree level, whose chunks hold every tree the cull keeps at their distance
    /// (`vx_core::flora::level_keep`).
    fn layers_ending_at(&self, level: u8) -> u8 {
        let flora = &self.planet.flora;
        let mut max_levels = flora.max_levels;
        max_levels[0] = max_levels[0].max(flora.far_tree_level);
        (0..max_levels.len())
            .filter(|&l| max_levels[l] == u32::from(level))
            .fold(0, |bits, l| bits | 1 << l)
    }

    /// Writes `key`'s placement and crossfade to its mesh and its plants.
    fn write_node(&self, key: ChunkKey, pool: &mut impl ChunkPool) {
        let Some(node) = self.nodes.get(&key) else {
            return;
        };
        if let Some(handle) = node.mesh {
            pool.set_placement(handle, self.placement(key, node));
        }
        if let Some(handle) = node.instances {
            pool.set_instance_placement(handle, self.instance_placement(key, node.visible));
        }
        self.write_fade(key, node, pool);
    }

    fn write_fade(&self, key: ChunkKey, node: &Node, pool: &mut impl ChunkPool) {
        let fade = match node.fade {
            None => ChunkFade::None,
            Some(f) if f.outgoing => ChunkFade::Out(f.start),
            Some(f) => ChunkFade::In(f.start),
        };
        if let Some(handle) = node.mesh {
            pool.set_fade(handle, fade);
        }
        if let Some(handle) = node.instances {
            // The coarse chunk scatters nothing the finer ones lack: its plants swap with theirs.
            let layers = match node.fade {
                Some(f) if f.fine => self.layers_ending_at(key.level),
                _ => 0,
            };
            let fade = if layers == 0 { ChunkFade::None } else { fade };
            pool.set_instance_fade(handle, fade, layers);
        }
    }

    /// Moves the render origin to the camera when it has drifted beyond the rebase distance and
    /// rewrites every resident chunk's placement once (D23).
    fn rebase_if_needed(&mut self, camera: DVec3, pool: &mut impl ChunkPool) {
        if (camera - self.origin).length() <= self.config.origin_rebase_m {
            return;
        }
        let start = Instant::now();
        self.origin = self.snap_to_voxel_grid(camera);
        for (&key, node) in &self.nodes {
            if let Some(handle) = node.mesh {
                pool.set_placement(handle, self.placement(key, node));
            }
            if let Some(handle) = node.instances {
                pool.set_instance_placement(handle, self.instance_placement(key, node.visible));
            }
        }
        for g in &self.ghosts {
            self.write_ghost(g, pool);
        }
        self.stats.rebases += 1;
        self.stats.rebase_ms_max = self
            .stats
            .rebase_ms_max
            .max(start.elapsed().as_secs_f64() * 1.0e3);
    }

    fn write_ghost(&self, g: &Ghost, pool: &mut impl ChunkPool) {
        if let Some(mesh) = g.mesh {
            pool.set_placement(mesh, self.placement_of(g.key, g.mask, true));
        }
        if let Some(instances) = g.instances {
            pool.set_instance_placement(instances, self.instance_placement(g.key, true));
        }
    }

    /// Where `node`'s mesh draws; an outgoing key of a crossfade stays visible until it ends.
    fn placement(&self, key: ChunkKey, node: &Node) -> ChunkPlacement {
        let fading_out = node.fade.is_some_and(|f| f.outgoing);
        self.placement_of(key, node.mask, node.visible || fading_out)
    }

    fn placement_of(&self, key: ChunkKey, mask: u8, visible: bool) -> ChunkPlacement {
        let origin = key.origin_m(self.config.voxel_size_m);
        let phase = origin.map(|v| v.rem_euclid(MATERIAL_TILE_M));
        let variation = origin.map(|v| v.rem_euclid(VARIATION_PERIOD_M));
        ChunkPlacement {
            offset_m: chunk_offset_m(key, self.origin, self.config.voxel_size_m),
            texture_phase_m: Vec3::new(phase.x as f32, phase.y as f32, phase.z as f32),
            variation_phase_m: Vec3::new(
                variation.x as f32,
                variation.y as f32,
                variation.z as f32,
            ),
            voxel_size_m: key.voxel_size_m(self.config.voxel_size_m) as f32,
            transition_mask: mask,
            visible,
        }
    }

    /// Where a chunk's plants draw: its origin relative to the render origin, as the mesh's
    /// (D23), and the metres per unit of the instances' chunk local positions.
    fn instance_placement(&self, key: ChunkKey, visible: bool) -> InstancePlacement {
        InstancePlacement {
            offset_m: chunk_offset_m(key, self.origin, self.config.voxel_size_m),
            unit_m: (key.voxel_size_m(self.config.voxel_size_m)
                / vx_core::flora::INSTANCE_UNITS_PER_VOXEL) as f32,
            visible,
        }
    }

    fn take_generation(&mut self) -> u64 {
        let g = self.next_generation;
        self.next_generation += 1;
        g
    }

    /// Starts making `key` ready with a generate job. The octree requests only keys its shell test
    /// passes (`may_hold_surface` from the atlas bounds, or an edit reaches them), so a key
    /// classified empty never gets here and the test is not repeated (D32).
    fn request(&mut self, key: ChunkKey, priority: Priority) {
        if self.nodes.contains_key(&key) {
            return;
        }
        let generation = self.take_generation();
        let mut node = Node {
            generation,
            token: CancelToken::new(),
            cell: PriorityCell::new(priority),
            store: None,
            mesh: None,
            instances: None,
            pending: false,
            reported: false,
            visible: false,
            mask: 0,
            bytes: 0,
            fade: None,
        };
        debug_assert!(
            self.lod.is_included(key) || self.sampler.classify(key) == ChunkClass::Surface,
            "{key:?} requested but classified empty"
        );
        set_pending(&mut self.counts, &mut node, true);
        self.spawn_generate(key, generation, node.token.clone(), node.cell.clone());
        self.nodes.insert(key, node);
    }

    /// Queues a generate job for `key`: it samples the planet at the key's level, replays the
    /// edits that reach it and, when the chunk has a surface, queues the mesh job with the six
    /// transition slabs itself.
    fn spawn_generate(
        &mut self,
        key: ChunkKey,
        generation: u64,
        token: CancelToken,
        cell: PriorityCell,
    ) {
        let edits = self.edits.for_key(key);
        let sampler = self.sampler.clone();
        let flora = self.flora.clone();
        let base_voxel_size_m = self.config.voxel_size_m;
        let tx = self.tx.clone();
        let jobs = self.jobs.clone();
        self.jobs
            .spawn_ranked(STAGE_GENERATE, cell.clone(), token, move |token| {
                let start = Instant::now();
                let mut chunk = Chunk::new(key, base_voxel_size_m);
                sampler.fill_chunk(&mut chunk);
                for brush in edits.iter() {
                    brush.apply(&mut chunk);
                }
                let store = ChunkStore::compress(&chunk);
                // A coarse chunk near the surface but without a sign change of its own can still
                // need transition or bridge geometry where a finer neighbour's surface meets its
                // face (D26); only a uniform block (every sample clamped far from the surface)
                // is skipped.
                let has_surface =
                    chunk.has_surface() || (key.level > 0 && store.uniform().is_none());
                if token.is_cancelled() {
                    return;
                }
                let _ = tx.send(Message::Generated {
                    key,
                    generation,
                    priority: cell.get(),
                    store,
                    has_surface,
                    generate_ms: start.elapsed().as_secs_f64() * 1.0e3,
                });
                if has_surface {
                    let job = MeshJob {
                        key,
                        generation,
                        cell,
                        chunk,
                        sampler,
                        flora,
                        edits,
                        tx,
                    };
                    job.spawn(&jobs, token.clone());
                }
            });
    }

    fn poll_results(&mut self) {
        profiling::scope!("World::poll_results");
        while let Ok(message) = self.rx.try_recv() {
            match message {
                Message::Generated {
                    key,
                    generation,
                    priority,
                    store,
                    has_surface,
                    generate_ms,
                } => {
                    let Some(node) = self.nodes.get_mut(&key) else {
                        continue;
                    };
                    if node.generation != generation {
                        continue;
                    }
                    self.stats.generated_total += 1;
                    self.stats.last_generate_ms = generate_ms;
                    let bytes = store.resident_bytes();
                    self.stats.voxel_bytes = self.stats.voxel_bytes - node.bytes + bytes;
                    node.bytes = bytes;
                    node.store = Some(store);
                    if !has_surface {
                        // No mesh job follows: an empty upload frees the old mesh and reports the
                        // key, in step with the rest of an edit's batch.
                        self.queue_upload(key, generation, priority, empty_mesh(key), Vec::new());
                    }
                }
                Message::Meshed {
                    key,
                    generation,
                    priority,
                    mesh,
                    instances,
                    mesh_ms,
                    scatter_ms,
                } => {
                    let Some(node) = self.nodes.get(&key) else {
                        continue;
                    };
                    if node.generation != generation {
                        continue;
                    }
                    self.stats.meshed_total += 1;
                    self.stats.last_mesh_ms = mesh_ms;
                    self.stats.last_scatter_ms = scatter_ms;
                    self.stats.scatter_ms_max = self.stats.scatter_ms_max.max(scatter_ms);
                    self.queue_upload(key, generation, priority, mesh, instances);
                }
            }
        }
    }

    /// Queues a result for upload, or holds it while its edit's batch waits for other keys.
    fn queue_upload(
        &mut self,
        key: ChunkKey,
        generation: u64,
        priority: Priority,
        mesh: PackedMesh,
        instances: Vec<PackedInstance>,
    ) {
        self.upload_seq += 1;
        let upload = Upload {
            priority,
            seq: self.upload_seq,
            key,
            generation,
            retries: 0,
            mesh,
            instances,
        };
        if let Some(upload) = self.batches.arrive(key, upload) {
            self.uploads.push(Reverse(upload));
        }
    }

    /// Uploads every edit batch that completed this frame whole, whatever its size, so an edit's
    /// levels change together; then queued meshes in priority order until the frame's byte budget
    /// is spent (at least one mesh per frame so a mesh larger than the budget still lands).
    fn upload(&mut self, pool: &mut impl ChunkPool) {
        profiling::scope!("World::upload");
        let start = Instant::now();
        let mut bytes = 0;
        let mut retry = Vec::new();
        let mut released = Vec::new();
        self.batches
            .release(self.frame, EDIT_BATCH_MAX_FRAMES, &mut released);
        for upload in released {
            bytes += self.upload_one(upload, pool, &mut retry);
        }
        while let Some(Reverse(upload)) = self.uploads.pop() {
            if bytes > 0 && bytes + upload.bytes() > self.stats.upload_bytes_budget {
                self.uploads.push(Reverse(upload));
                break;
            }
            bytes += self.upload_one(upload, pool, &mut retry);
        }
        for upload in retry {
            self.uploads.push(Reverse(upload));
        }
        self.stats.upload_bytes_frame = bytes;
        self.stats.upload_bytes_peak = self.stats.upload_bytes_peak.max(bytes);
        self.stats.upload_ms_frame = start.elapsed().as_secs_f64() * 1.0e3;
    }

    /// Uploads one result (an empty one frees the old mesh) and returns its bytes; a stale result
    /// is dropped and a failed upload goes to `retry`.
    fn upload_one(
        &mut self,
        mut upload: Upload,
        pool: &mut impl ChunkPool,
        retry: &mut Vec<Upload>,
    ) -> usize {
        let key = upload.key;
        let Some(node) = self.nodes.get(&key) else {
            return 0;
        };
        if node.generation != upload.generation {
            return 0;
        }
        let size = upload.bytes();
        let result = if upload.mesh.is_empty() {
            None
        } else {
            let mesh = MeshUpload {
                vertices: &upload.mesh.vertices,
                indices: &upload.mesh.indices,
                regular_index_count: upload.mesh.regular_index_count,
                transition_index_counts: upload.mesh.transition_index_counts,
            };
            Some(pool.upload_mesh(&mesh, self.placement(key, node)))
        };
        let Some(node) = self.nodes.get_mut(&key) else {
            return size;
        };
        let old = match result {
            Some(Err(e)) => {
                let due = self
                    .last_pool_full_log
                    .is_none_or(|t| t.elapsed().as_secs_f64() > POOL_FULL_LOG_INTERVAL_S);
                if due {
                    tracing::error!("mesh upload failed for {key:?}: {e}");
                    self.last_pool_full_log = Some(Instant::now());
                }
                upload.retries += 1;
                if upload.retries == UPLOAD_RETRY_FRAMES {
                    self.stats.upload_failures += 1;
                }
                retry.push(upload);
                return size;
            }
            Some(Ok(handle)) => {
                self.stats.uploaded_total += 1;
                set_mesh(&mut self.counts, node, Some(handle))
            }
            None => set_mesh(&mut self.counts, node, None),
        };
        if let Some(old) = old {
            pool.free_mesh(old);
        }
        // The plants replace the old batch with the mesh; a full pool leaves the chunk without
        // them, counted and logged rather than retried (the mesh is what keeps the world whole).
        let instances = if upload.instances.is_empty() {
            None
        } else {
            let visible = node.visible;
            let placement = self.instance_placement(key, visible);
            match pool.upload_instances(&upload.instances, placement) {
                Ok(handle) => {
                    self.stats.instance_uploads += 1;
                    Some(handle)
                }
                Err(e) => {
                    self.stats.instance_upload_failures += 1;
                    let due = self
                        .last_pool_full_log
                        .is_none_or(|t| t.elapsed().as_secs_f64() > POOL_FULL_LOG_INTERVAL_S);
                    if due {
                        tracing::error!("instance upload failed for {key:?}: {e}");
                        self.last_pool_full_log = Some(Instant::now());
                    }
                    None
                }
            }
        };
        let Some(node) = self.nodes.get_mut(&key) else {
            return size;
        };
        if let Some(old) = std::mem::replace(&mut node.instances, instances) {
            pool.free_instances(old);
        }
        set_pending(&mut self.counts, node, false);
        let faded = node.fade.is_some();
        if !node.reported {
            node.reported = true;
            self.lod.mark_ready(key);
        }
        if faded {
            // An edit's remesh in the middle of a crossfade takes over the old mesh's part.
            self.write_node(key, pool);
        }
        size
    }

    fn remove(&mut self, key: ChunkKey, pool: &mut impl ChunkPool) {
        if let Some(mut node) = self.nodes.remove(&key) {
            node.token.cancel();
            // Cancelled jobs move to the front of the queue at the next re-rank, where a worker
            // drops them at once instead of carrying them in the heap (M4.8 S).
            node.cell.set(Priority(1));
            self.rerank_due = true;
            set_pending(&mut self.counts, &mut node, false);
            let mesh = set_mesh(&mut self.counts, &mut node, None);
            let mut ghost = Ghost {
                key,
                mask: node.mask,
                mesh,
                instances: node.instances.take(),
            };
            // A key fading out keeps drawing until its crossfade ends (M4.8 S), its plants only
            // where the coarser chunk does not hold the same ones.
            if let Some(fade) = node.fade.filter(|f| f.outgoing) {
                let layers = self.layers_ending_at(key.level);
                if let Some(plants) = ghost.instances {
                    if layers == 0 {
                        pool.free_instances(plants);
                        ghost.instances = None;
                    } else {
                        pool.set_instance_fade(plants, ChunkFade::Out(fade.start), layers);
                    }
                }
                self.write_ghost(&ghost, pool);
                self.ghosts.push(ghost);
            } else {
                free_ghost(&ghost, pool);
            }
            self.stats.voxel_bytes -= node.bytes;
            self.batches.forget(key);
        }
    }

    fn refresh_stats(&mut self) {
        if cfg!(debug_assertions) && self.frame.is_multiple_of(COUNTER_CHECK_FRAMES) {
            let walked = Counts {
                pending: self.nodes.values().filter(|n| n.pending).count(),
                meshed: self.nodes.values().filter(|n| n.mesh.is_some()).count(),
            };
            debug_assert_eq!(
                walked, self.counts,
                "node counters out of step with the nodes"
            );
        }
        let s = &mut self.stats;
        s.nodes = self.nodes.len();
        s.meshed = self.counts.meshed;
        s.pending = self.counts.pending;
        s.upload_queued = self.uploads.len();
        s.voxel_bytes_peak = s.voxel_bytes_peak.max(s.voxel_bytes);
        s.edit_log_entries = self.edits.len();
        s.edit_held = self.batches.held();
        s.stages = self.jobs.all_stats();
        s.queued_peak = s.queued_peak.max(self.jobs.queued_total());
        s.lod = self.lod.stats();
        s.fading = s.lod.fading;
        s.ghosts = self.ghosts.len();
    }

    /// The stored sample at world sample `ws` of `level`, or `None` where no generated chunk
    /// of that level holds it.
    fn sample_at_index(&self, level: u8, ws: IVec3) -> Option<Voxel> {
        let n = CHUNK_SIZE as i32;
        let key = ChunkKey::at_level(
            level,
            ws.x.div_euclid(n),
            ws.y.div_euclid(n),
            ws.z.div_euclid(n),
        );
        let node = self.nodes.get(&key)?;
        let local = ws - key.as_ivec3() * n;
        let store = node.store.as_ref()?;
        Some(store.get(local.x as isize, local.y as isize, local.z as isize))
    }

    /// Signed distance in metres at `p`, trilinear between the eight surrounding samples of the
    /// finest level resident there (the surface the mesher draws), or from the sampler beyond
    /// the resident levels (edits ignored there). Outside the shell, which holds every surface
    /// and every edit, the distance to the shell is the answer: a lower bound on the distance to
    /// the surface that costs no sample, for picking and the fly clearance at altitude.
    pub fn distance_m_at(&self, p: DVec3) -> f64 {
        let r = p.length();
        let (inner, outer) = self.shell_m;
        if r > outer {
            return r - outer;
        }
        if r < inner {
            return r - inner;
        }
        for level in 0..=PICK_MAX_LEVEL {
            let voxel = self.config.level_voxel_size_m(level);
            let f = p / voxel;
            let base = f.floor();
            let t = f - base;
            let b = base.as_ivec3();
            let mut d = [0.0f64; 8];
            let mut complete = true;
            for (i, slot) in d.iter_mut().enumerate() {
                let o = IVec3::new((i & 1) as i32, ((i >> 1) & 1) as i32, (i >> 2) as i32);
                match self.sample_at_index(level, b + o) {
                    Some(v) => *slot = f64::from(v.distance_voxels()),
                    None => {
                        complete = false;
                        break;
                    }
                }
            }
            if !complete {
                continue;
            }
            let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
            let x00 = lerp(d[0], d[1], t.x);
            let x10 = lerp(d[2], d[3], t.x);
            let x01 = lerp(d[4], d[5], t.x);
            let x11 = lerp(d[6], d[7], t.x);
            return lerp(lerp(x00, x10, t.y), lerp(x01, x11, t.y), t.z) * voxel;
        }
        self.sampler.sample(p, 0).0
    }

    /// Marches a ray through the field in steps of half the distance (never under half a voxel)
    /// and returns the first point inside the surface, refined by bisection.
    pub fn raycast(&self, origin: WorldPos, direction: DVec3, max_m: f64) -> Option<DVec3> {
        profiling::scope!("World::raycast");
        let direction = direction.normalize_or_zero();
        if direction == DVec3::ZERO {
            return None;
        }
        let min_step = 0.5 * self.config.voxel_size_m;
        let at = |t: f64| self.distance_m_at(origin.m + direction * t);
        let mut t = 0.0;
        let mut d = at(0.0);
        if d < 0.0 {
            return Some(origin.m);
        }
        while t < max_m {
            let next = t + (0.5 * d).max(min_step);
            let dn = at(next);
            if dn < 0.0 {
                let (mut lo, mut hi) = (t, next);
                for _ in 0..12 {
                    let mid = 0.5 * (lo + hi);
                    if at(mid) < 0.0 {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                return Some(origin.m + direction * hi);
            }
            t = next;
            d = dn;
        }
        None
    }

    /// Appends the brush to the edit log and regenerates every resident chunk it reaches at any
    /// level, plus the coarse chunks whose transition slabs it reaches, at edit priority. The old
    /// meshes stay drawn until every new one has arrived, then all upload in one frame. Every key
    /// the brush reaches passes the octree's shell test from now on and is generated whatever the
    /// atlas bounds say, so a dig below the local bounds opens no hole (D32); keys the octree had
    /// left out are adopted by their split parents. A brush that leaves the intersection of the
    /// level shells is rejected: the octree holds no key outside the shell of its level. Returns
    /// how many chunks regenerate.
    pub fn apply_brush(&mut self, brush: &Brush) -> usize {
        profiling::scope!("World::apply_brush");
        if !self.brush_fits_shell(brush) {
            self.stats.edits_rejected += 1;
            let due = self
                .last_edit_reject_log
                .is_none_or(|t| t.elapsed().as_secs_f64() > POOL_FULL_LOG_INTERVAL_S);
            if due {
                let (inner, outer) = self.edit_shell_m;
                tracing::warn!(
                    "edit rejected: it leaves the editable shell {:.0} m to {:.0} m from the centre",
                    inner,
                    outer
                );
                self.last_edit_reject_log = Some(Instant::now());
            }
            return 0;
        }
        let keys = self.edits.push(*brush, &self.config);
        self.lod.include(&keys);
        let mut batch = Vec::new();
        let mut changed = 0;
        for key in keys {
            let Some(node) = self.nodes.get_mut(&key) else {
                continue;
            };
            let generation = self.next_generation;
            self.next_generation += 1;
            let token = CancelToken::new();
            node.token.cancel();
            node.token = token.clone();
            node.generation = generation;
            set_pending(&mut self.counts, node, true);
            // Only drawn keys can show a seam; a key not yet reported lands with its octree split.
            if node.reported {
                batch.push(key);
            }
            self.spawn_generate(key, generation, token, PriorityCell::new(Priority::EDIT));
            changed += 1;
        }
        self.batches.open(&batch, self.frame);
        self.stats.edits += 1;
        changed
    }

    /// True when the brush's shape padded by the level 0 saturated band lies inside every level's
    /// shell.
    fn brush_fits_shell(&self, brush: &Brush) -> bool {
        let (inner, outer) = self.edit_shell_m;
        let pad =
            f64::from(i8::MAX) / f64::from(DISTANCE_UNITS_PER_VOXEL) * self.config.voxel_size_m;
        let (nearest, farthest) = match brush.shape {
            BrushShape::Sphere { centre, radius_m } => {
                let r = centre.m.length();
                (r - radius_m, r + radius_m)
            }
            BrushShape::Box { min, max } => {
                let nearest = DVec3::ZERO.clamp(min.m, max.m).length();
                let farthest = min.m.abs().max(max.m.abs()).length();
                (nearest, farthest)
            }
        };
        nearest - pad >= inner && farthest + pad <= outer
    }

    /// Clears the peak values so a measurement window reports only its own peaks.
    pub fn reset_peaks(&mut self) {
        let s = &mut self.stats;
        s.upload_bytes_peak = 0;
        s.voxel_bytes_peak = s.voxel_bytes;
        s.update_ms_max = 0.0;
        s.lod_ms_max = 0.0;
        s.rebase_ms_max = 0.0;
        s.queued_peak = 0;
        s.view_commits = 0;
        s.pops = 0;
    }

    /// Frees every GPU mesh; called before the world is dropped so the pools are returned.
    pub fn release(&mut self, pool: &mut impl ChunkPool) {
        let keys: Vec<ChunkKey> = self.nodes.keys().copied().collect();
        for key in keys {
            self.remove(key, pool);
        }
        for g in self.ghosts.drain(..) {
            free_ghost(&g, pool);
        }
    }
}

/// `region` and its eight children: the keys a level change of `region` shows or hides.
fn family(region: ChunkKey) -> impl Iterator<Item = ChunkKey> {
    std::iter::once(region).chain(region.children().into_iter().flatten())
}

fn free_ghost(g: &Ghost, pool: &mut impl ChunkPool) {
    if let Some(mesh) = g.mesh {
        pool.free_mesh(mesh);
    }
    if let Some(instances) = g.instances {
        pool.free_instances(instances);
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Counts {
    pending: usize,
    meshed: usize,
}

/// Sets `node.pending`, keeping the world's pending count in step.
fn set_pending(counts: &mut Counts, node: &mut Node, pending: bool) {
    if node.pending != pending {
        node.pending = pending;
        if pending {
            counts.pending += 1;
        } else {
            counts.pending -= 1;
        }
    }
}

/// Replaces `node.mesh`, keeping the world's meshed count in step; returns the old handle.
fn set_mesh(counts: &mut Counts, node: &mut Node, mesh: Option<MeshHandle>) -> Option<MeshHandle> {
    let old = std::mem::replace(&mut node.mesh, mesh);
    counts.meshed = counts.meshed + usize::from(node.mesh.is_some()) - usize::from(old.is_some());
    old
}

fn empty_mesh(key: ChunkKey) -> PackedMesh {
    PackedMesh {
        key,
        vertices: Vec::new(),
        indices: Vec::new(),
        regular_index_count: 0,
        transition_index_counts: [0; 6],
    }
}

/// The mesh stage of one key: fills the six transition slabs from the sampler and the edits
/// (D22) and meshes the chunk with them.
struct MeshJob {
    key: ChunkKey,
    generation: u64,
    cell: PriorityCell,
    chunk: Chunk,
    sampler: Arc<PlanetSampler>,
    flora: Option<Arc<Flora>>,
    edits: Arc<[Brush]>,
    tx: Sender<Message>,
}

impl MeshJob {
    fn spawn(self, jobs: &JobSystem, token: CancelToken) {
        let cell = self.cell.clone();
        jobs.spawn_ranked(STAGE_MESH, cell, token, move |token| {
            let start = Instant::now();
            let base_voxel_size_m = self.sampler.base_voxel_size_m();
            let skip_saturated = self.sampler.chunk_gap_m(self.key)
                < MAX_GAP_FOR_SLAB_SKIP_VOXELS * self.chunk.voxel_size_m();
            let slabs = Face::ALL.map(|face| {
                if skip_saturated && self.chunk.face_is_saturated(face) {
                    return None;
                }
                let mut slab = transition_slab(self.key, face, base_voxel_size_m)?;
                self.sampler.fill_block(&mut slab);
                for brush in self.edits.iter() {
                    brush.apply_block(&mut slab);
                }
                Some(slab)
            });
            if token.is_cancelled() {
                return;
            }
            // Streaming and edit remeshes both mesh here, so the biome blend (D45) reaches both.
            let mesh = mesh_surface_chunk(&self.sampler, &self.chunk, &slabs);
            if token.is_cancelled() {
                return;
            }
            // The plants of the chunk's box, from its own samples with the edits applied (D59).
            let scatter_start = Instant::now();
            let instances = match &self.flora {
                Some(flora) => {
                    flora
                        .scatter(&self.sampler, &self.chunk, base_voxel_size_m, &self.edits)
                        .0
                }
                None => Vec::new(),
            };
            let scatter_ms = scatter_start.elapsed().as_secs_f64() * 1.0e3;
            if token.is_cancelled() {
                return;
            }
            let _ = self.tx.send(Message::Meshed {
                key: self.key,
                generation: self.generation,
                priority: self.cell.get(),
                mesh,
                instances,
                mesh_ms: start.elapsed().as_secs_f64() * 1.0e3,
                scatter_ms,
            });
        });
    }
}

/// Whether `requested` gives the same voxels, meshes and streaming as `current`: every field
/// but the lighting block (shadows, AO, exposure, bloom and stars), the quality preset's name
/// and the display block (M4.7), which change only how the world is drawn, so a lighting edit in `world.ron` never rebuilds the planet.
fn shapes_same_world(current: &WorldConfig, requested: &WorldConfig) -> bool {
    WorldConfig {
        lighting: current.lighting,
        quality: current.quality,
        display: current.display,
        ..*requested
    } == *current
}

/// Whether `requested` gives the same terrain as `current`: every field but the atmosphere, which
/// changes only how the planet is lit, so an atmosphere edit in `system.ron` never rebuilds it.
fn same_terrain(current: &PlanetParams, requested: &PlanetParams) -> bool {
    PlanetParams {
        atmosphere: current.atmosphere,
        ..*requested
    } == *current
}

/// Roots the octree would start from: the top level keys whose box intersects the shell radii.
fn root_count(config: &WorldConfig, shell_m: (f64, f64)) -> usize {
    let params = LodParams::new(config, shell_m);
    let extent = ChunkKey::at_level(config.top_level(), 0, 0, 0).extent_m(config.voxel_size_m);
    let n = (shell_m.1 / extent).floor() as i64 + 1;
    if n > 64 {
        // Over 2 million candidate keys: certainly far too many roots.
        return usize::MAX;
    }
    let (lo, hi) = (-(n as i32), n as i32);
    let mut count = 0;
    for x in lo..=hi {
        for y in lo..=hi {
            for z in lo..=hi {
                if params.intersects_shell(ChunkKey::at_level(config.top_level(), x, y, z)) {
                    count += 1;
                }
            }
        }
    }
    count
}

/// `config` with `lod_levels` raised, within its range, until the octree has at most
/// `MAX_ROOTS` roots around `shell_m` (D30: `--radius-km 600` with eight levels would request
/// hundreds of thousands of 4 km chunks). Logs when it changes anything.
/// The union of the shells of levels `0..levels` (tighter than `shell_m`, which covers every level
/// the configuration range allows) and their intersection (where an edit is seen by every level).
fn level_shells(sampler: &PlanetSampler, levels: u32) -> ((f64, f64), (f64, f64)) {
    let shells: Vec<(f64, f64)> = (0..levels as u8)
        .map(|level| sampler.shell_at_m(level))
        .collect();
    let union = shells
        .iter()
        .fold((f64::INFINITY, 0.0f64), |(lo, hi), &(a, b)| {
            (lo.min(a), hi.max(b))
        });
    let intersection = shells
        .iter()
        .fold((0.0f64, f64::INFINITY), |(lo, hi), &(a, b)| {
            (lo.max(a), hi.min(b))
        });
    (union, intersection)
}

fn with_lod_levels_for_shell(mut config: WorldConfig, shell_m: (f64, f64)) -> WorldConfig {
    let asked = config.lod_levels;
    while root_count(&config, shell_m) > MAX_ROOTS
        && config.lod_levels < *WorldConfig::LOD_LEVELS_RANGE.end()
    {
        config.lod_levels += 1;
    }
    if config.lod_levels != asked {
        tracing::warn!(
            "lod_levels {asked} gives over {MAX_ROOTS} roots at this radius; using {}",
            config.lod_levels
        );
    }
    config
}

/// `p` rounded to the level 0 voxel grid (see `World::set_origin`).
fn snap_to_voxel_grid(p: DVec3, voxel_size_m: f64) -> DVec3 {
    (p / voxel_size_m).round() * voxel_size_m
}

/// A chunk's origin relative to the render origin as the f32 the chunk table holds (D23),
/// subtracted in f64.
fn chunk_offset_m(key: ChunkKey, render_origin: DVec3, base_voxel_size_m: f64) -> Vec3 {
    (key.origin_m(base_voxel_size_m) - render_origin).as_vec3()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lighting_change_keeps_the_world_and_any_other_change_does_not() {
        let current = WorldConfig::default();
        let mut lighting = current;
        lighting.lighting.bloom_intensity = 0.1;
        lighting.lighting.shadow_cascades = 2;
        lighting.lighting.star_count = 100;
        assert!(shapes_same_world(&current, &lighting));
        assert!(shapes_same_world(&current, &current));
        let seed = WorldConfig { seed: 2, ..current };
        assert!(!shapes_same_world(&current, &seed));
        let both = WorldConfig {
            lod_radius_chunks: 6.0,
            ..lighting
        };
        assert!(!shapes_same_world(&current, &both));
    }

    #[test]
    fn an_atmosphere_change_keeps_the_terrain_and_any_other_change_does_not() {
        let current = PlanetParams::default();
        let mut sky = current;
        sky.atmosphere.mie_tint = [1.0, 0.8, 0.6];
        sky.atmosphere.night_radiance = [1.0e-6; 3];
        sky.atmosphere.height_fraction = 0.2;
        assert!(same_terrain(&current, &sky));
        assert!(same_terrain(&current, &current));
        let mut terrain = sky;
        terrain.terrain.biome_band_c = 2.0;
        assert!(!same_terrain(&current, &terrain));
        let radius = PlanetParams {
            radius_km: 10.0,
            ..current
        };
        assert!(!same_terrain(&current, &radius));
    }

    /// The GPU's arithmetic for one vertex: local position times the chunk's voxel size, plus the
    /// chunk offset, minus the camera offset, all f32 (terrain.wgsl).
    fn gpu_position(local_voxels: Vec3, voxel_size_m: f32, offset: Vec3, camera: Vec3) -> Vec3 {
        (local_voxels * voxel_size_m + offset) - camera
    }

    #[test]
    fn vertices_near_the_camera_stay_within_a_millimetre_far_from_the_planet_centre() {
        // Chunk keys are i32 sample indices, so level 0 positions reach 2^31 voxels (2,147 km at
        // 1 m); 1,000 km covers the 600 km worlds of M7 with their atmospheres.
        for base in [0.25, 1.0, 4.0] {
            for camera in [
                DVec3::new(1.0e5, 0.37, -2.5),
                DVec3::new(-3.0e5, 2.0e5, 1.234_567_8e5),
            ] {
                let camera = camera * (base / 0.25_f64).min(4.0);
                let origin = snap_to_voxel_grid(camera + DVec3::splat(1234.5), base);
                let camera_offset = (camera - origin).as_vec3();
                let config = WorldConfig {
                    voxel_size_m: base,
                    ..WorldConfig::default()
                };
                for level in [0u8, 3, 7] {
                    let key = ChunkKey::containing_at(WorldPos::body_fixed(camera), level, &config)
                        .offset(1, -1, 0);
                    let voxel = key.voxel_size_m(base);
                    let offset = chunk_offset_m(key, origin, base);
                    for local in [Vec3::ZERO, Vec3::new(17.5, 3.25, 31.999), Vec3::splat(32.0)] {
                        let exact = key.origin_m(base) + local.as_dvec3() * voxel - camera;
                        let gpu = gpu_position(local, voxel as f32, offset, camera_offset);
                        let error = (gpu.as_dvec3() - exact).length();
                        assert!(
                            error < 1.0e-3,
                            "error {error} m at level {level}, voxel {base} m, camera {camera}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_planet_seen_from_ten_to_the_nine_metres_has_no_visible_jitter() {
        // D4's jitter test: the camera 10^9 m from the planet centre, rebased to itself, looking
        // at surface chunks; the error must stay far below one pixel (about 1e-3 rad at 1080p).
        let base = 1.0;
        let camera = DVec3::new(1.0e9, -3.0e8, 7.0e8);
        let origin = snap_to_voxel_grid(camera, base);
        let camera_offset = (camera - origin).as_vec3();
        for key in [
            ChunkKey::at_level(7, 2, 0, 0),
            ChunkKey::at_level(0, 312, 0, 0),
            ChunkKey::at_level(3, -40, 1, 3),
        ] {
            let voxel = key.voxel_size_m(base);
            let offset = chunk_offset_m(key, origin, base);
            let local = Vec3::new(9.5, 31.0, 0.25);
            let exact = key.origin_m(base) + local.as_dvec3() * voxel - camera;
            let gpu = gpu_position(local, voxel as f32, offset, camera_offset);
            let angle = (gpu.as_dvec3() - exact).length() / exact.length();
            assert!(angle < 1.0e-6, "angular error {angle} rad for {key:?}");
        }
    }

    #[test]
    fn a_shared_vertex_is_bit_identical_from_two_levels() {
        // A level 0 chunk's face vertex and the level 1 chunk's transition vertex on the same face
        // reach the GPU through different offsets; with the origin on the voxel grid both sums
        // are exact, so the f32 results are equal (D22, D23, rule 6).
        let base = 1.0;
        let origin = snap_to_voxel_grid(DVec3::new(10_003.7, 2_511.2, -803.9), base);
        let camera = Vec3::new(0.3, -0.7, 0.2);
        let fine = ChunkKey::at_level(0, 313, 78, -26);
        let coarse = fine.parent();
        let fine_local = Vec3::new(0.0, 12.0 + 341.0 / 1024.0, 7.5);
        let world = fine.origin_m(base) + fine_local.as_dvec3();
        let coarse_local = ((world - coarse.origin_m(base)) / 2.0).as_vec3();
        let a = gpu_position(fine_local, 1.0, chunk_offset_m(fine, origin, base), camera);
        let b = gpu_position(
            coarse_local,
            2.0,
            chunk_offset_m(coarse, origin, base),
            camera,
        );
        assert_eq!(a, b);
    }

    /// A mesh or a batch of plants in [`ModelPool`].
    #[derive(Debug, Clone, Copy)]
    struct Resident {
        offset_m: Vec3,
        visible: bool,
        mask: u8,
        fade: ChunkFade,
        layers: u8,
    }

    /// The renderer's chunk table without a GPU.
    #[derive(Default)]
    struct ModelPool {
        clock: u8,
        next: u16,
        meshes: std::collections::BTreeMap<u16, Resident>,
        batches: std::collections::BTreeMap<u16, Resident>,
        batches_faded: usize,
    }

    impl Resident {
        /// The share of its pixels the entry draws at `clock`, as `lod_fade_state` in
        /// `terrain.wgsl` gives it.
        fn coverage(&self, clock: u8) -> f64 {
            let age =
                |start: u8| (f64::from(clock.wrapping_sub(start)) / f64::from(FADE_TICKS)).min(1.0);
            match (self.visible, self.fade) {
                (false, _) => 0.0,
                (true, ChunkFade::None) => 1.0,
                (true, ChunkFade::In(start)) => age(start),
                (true, ChunkFade::Out(start)) => 1.0 - age(start),
            }
        }
    }

    impl ModelPool {
        fn take(&mut self) -> u16 {
            self.next += 1;
            self.next
        }

        /// The drawn share of every resident mesh.
        fn coverages(&self) -> std::collections::BTreeMap<u16, f64> {
            let of = |(&h, r): (&u16, &Resident)| (h, r.coverage(self.clock));
            self.meshes.iter().map(of).collect()
        }
    }

    impl ChunkPool for ModelPool {
        fn upload_mesh(
            &mut self,
            _mesh: &MeshUpload,
            p: ChunkPlacement,
        ) -> Result<MeshHandle, PoolError> {
            let handle = self.take();
            let resident = Resident {
                offset_m: p.offset_m,
                visible: p.visible,
                mask: p.transition_mask,
                fade: ChunkFade::None,
                layers: 0,
            };
            self.meshes.insert(handle, resident);
            Ok(MeshHandle(handle))
        }

        fn set_placement(&mut self, handle: MeshHandle, p: ChunkPlacement) {
            let r = self.meshes.get_mut(&handle.0).expect("a resident mesh");
            (r.offset_m, r.visible, r.mask) = (p.offset_m, p.visible, p.transition_mask);
        }

        fn set_fade(&mut self, handle: MeshHandle, fade: ChunkFade) {
            self.meshes
                .get_mut(&handle.0)
                .expect("a resident mesh")
                .fade = fade;
        }

        fn free_mesh(&mut self, handle: MeshHandle) {
            self.meshes.remove(&handle.0).expect("a resident mesh");
        }

        fn upload_instances(
            &mut self,
            _instances: &[PackedInstance],
            p: InstancePlacement,
        ) -> Result<InstanceHandle, PoolError> {
            let handle = self.take();
            let resident = Resident {
                offset_m: p.offset_m,
                visible: p.visible,
                mask: 0,
                fade: ChunkFade::None,
                layers: 0,
            };
            self.batches.insert(handle, resident);
            Ok(InstanceHandle(handle))
        }

        fn set_instance_placement(&mut self, handle: InstanceHandle, p: InstancePlacement) {
            let r = self.batches.get_mut(&handle.0).expect("a resident batch");
            (r.offset_m, r.visible) = (p.offset_m, p.visible);
        }

        fn set_instance_fade(&mut self, handle: InstanceHandle, fade: ChunkFade, layers: u8) {
            let r = self.batches.get_mut(&handle.0).expect("a resident batch");
            (r.fade, r.layers) = (fade, layers);
            assert_eq!(fade == ChunkFade::None, layers == 0);
            self.batches_faded += usize::from(layers != 0);
        }

        fn free_instances(&mut self, handle: InstanceHandle) {
            self.batches.remove(&handle.0).expect("a resident batch");
        }

        fn set_fade_clock(&mut self, tick: u8) {
            self.clock = tick;
        }
    }

    const FRAME_S: f64 = 1.0 / 60.0;

    /// A small world over a synthetic atlas with its pool, camera and clock: 4 m voxels and a
    /// short LOD radius keep a level change to a few dozen chunks.
    struct Rig {
        world: World,
        pool: ModelPool,
        up: DVec3,
        height_m: f64,
        view: StreamView,
        now: Instant,
    }

    impl Rig {
        fn new(lod_lead_s: f64, lod_fade_s: f64) -> Self {
            let mut params = PlanetParams {
                radius_km: 10.0,
                ..PlanetParams::default()
            };
            params.atlas.cells_per_face = 64;
            // Shrubs end at level 0 and trees at level 1, so batches of both kinds of level
            // change hold plants the other side lacks.
            params.flora.max_levels = [1, 1, 0, 0];
            params.flora.far_tree_level = 0;
            let config = WorldConfig {
                voxel_size_m: 4.0,
                lod_levels: 6,
                lod_radius_chunks: 2.0,
                lod_lead_s,
                lod_fade_s,
                ..WorldConfig::default()
            };
            config.validate().expect("a valid configuration");
            let atlas = Arc::new(vx_worldgen::PlanetAtlas::placeholder(1, &params));
            let sampler = Arc::new(PlanetSampler::new(1, &params, 4.0, atlas));
            // Land well above the sea.
            let up = (0..500)
                .map(|i| {
                    let a = f64::from(i) * 0.37;
                    DVec3::new(a.cos(), 0.6 * (a * 0.31).sin(), a.sin()).normalize()
                })
                .find(|&d| (40.0..400.0).contains(&sampler.height_m(d)))
                .expect("a planet with land");
            let jobs = JobSystem::new(JobSystem::default_worker_count(), &STAGE_NAMES);
            let ground = up * (params.radius_m() + sampler.height_m(up));
            let world = World::new(config, sampler, jobs, ground);
            Self {
                world,
                pool: ModelPool::default(),
                up,
                height_m: 2_000.0,
                // Everything is in view.
                view: StreamView {
                    forward: -up,
                    cos_half_angle: -1.0,
                },
                now: Instant::now(),
            }
        }

        fn camera(&self) -> WorldPos {
            let ground = self.world.planet.radius_m() + self.world.sampler.height_m(self.up);
            WorldPos::body_fixed(self.up * (ground + self.height_m))
        }

        fn frame(&mut self) {
            self.now += std::time::Duration::from_secs_f64(FRAME_S);
            let camera = self.camera();
            self.world
                .update_at(camera, self.view, self.now, &mut self.pool);
        }

        /// Bounded by time, not frames: the jobs share the machine with every other test.
        fn settle(&mut self) {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(600);
            while std::time::Instant::now() < deadline {
                self.frame();
                if self.world.is_settled() {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
            panic!("the world never settled");
        }

        /// The pool holds what the nodes and the ghosts own and nothing else.
        fn check_ownership(&self) {
            let w = &self.world;
            let meshes = w.nodes.values().filter(|n| n.mesh.is_some()).count()
                + w.ghosts.iter().filter(|g| g.mesh.is_some()).count();
            let batches = w.nodes.values().filter(|n| n.instances.is_some()).count()
                + w.ghosts.iter().filter(|g| g.instances.is_some()).count();
            assert_eq!(self.pool.meshes.len(), meshes);
            assert_eq!(self.pool.batches.len(), batches);
        }

        /// Moves between two heights every `period` frames for `frames` frames; the largest
        /// change of any mesh's drawn share in one frame, counting what appears and disappears.
        fn bounce(&mut self, frames: usize, period: usize) -> f64 {
            let mut worst: f64 = 0.0;
            let mut before = self.pool.coverages();
            for i in 0..frames {
                self.height_m = if (i / period).is_multiple_of(2) {
                    150.0
                } else {
                    900.0
                };
                self.frame();
                self.check_ownership();
                let after = self.pool.coverages();
                for h in before.keys().chain(after.keys()) {
                    let at =
                        |m: &std::collections::BTreeMap<u16, f64>| m.get(h).copied().unwrap_or(0.0);
                    worst = worst.max((at(&before) - at(&after)).abs());
                }
                before = after;
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            worst
        }
    }

    /// A game's jobs leave the counters behind BENCH and the budgets alone (D65).
    #[test]
    fn a_job_of_the_game_is_counted_in_its_own_stage_only() {
        let jobs = JobSystem::new(1, &STAGE_NAMES);
        let (tx, rx) = channel();
        jobs.spawn(
            STAGE_GAME,
            Priority::streaming(0),
            CancelToken::new(),
            move |_| tx.send(()).expect("a receiver"),
        );
        rx.recv().expect("the job runs");
        // The worker counts a job after it returns.
        let deadline = Instant::now() + std::time::Duration::from_secs(60);
        while jobs.stats(STAGE_GAME).completed == 0 && Instant::now() < deadline {
            std::thread::yield_now();
        }
        let done: Vec<_> = jobs
            .all_stats()
            .iter()
            .map(|s| (s.name, s.completed, s.queued, s.running))
            .collect();
        let expected = [
            ("generate", 0, 0, 0),
            ("mesh", 0, 0, 0),
            ("rivers", 0, 0, 0),
            ("game", 1, 0, 0),
            ("ships", 0, 0, 0),
            ("ship ground", 0, 0, 0),
            ("hologram", 0, 0, 0),
        ];
        assert_eq!(done, expected);
        for (stage, name) in [
            (STAGE_GENERATE, "generate"),
            (STAGE_MESH, "mesh"),
            (STAGE_RIVERS, "rivers"),
        ] {
            assert_eq!(jobs.stats(stage).name, name);
        }
    }

    /// Every mesh's drawn share changes by no more than a frame's part of the crossfade, although
    /// the camera turns back long before one ends, at the default and at the upper end of the
    /// range of `lod_fade_s`; no pop is counted.
    #[test]
    fn interrupted_level_changes_never_jump() {
        for lod_fade_s in [WorldConfig::default().lod_fade_s, 1.0] {
            let mut rig = Rig::new(0.0, lod_fade_s);
            rig.settle();
            rig.world.reset_peaks();
            let worst = rig.bounce(600, 7);
            let step = FRAME_S / lod_fade_s + 1.5 / f64::from(FADE_TICKS);
            assert!(worst > 0.0 && worst <= step, "a share jumped by {worst}");
            let s = rig.world.stats();
            assert!(s.view_commits > 20, "{} level changes", s.view_commits);
            assert_eq!(s.pops, 0);
            rig.height_m = 900.0;
            rig.settle();
            assert!(rig.world.ghosts.is_empty());
            assert!(rig.pool.meshes.values().all(|r| r.fade == ChunkFade::None));
            assert!(rig.pool.batches.values().all(|r| r.layers == 0));
            rig.check_ownership();
        }
    }

    /// At the lower end of the range every level change swaps at once and counts as a pop.
    #[test]
    fn without_a_crossfade_every_level_change_in_view_is_a_pop() {
        let mut rig = Rig::new(0.0, 0.0);
        rig.settle();
        rig.world.reset_peaks();
        assert_eq!(rig.bounce(300, 60), 1.0);
        let s = rig.world.stats();
        assert!(s.view_commits > 20, "{} level changes", s.view_commits);
        assert_eq!(s.pops, s.view_commits);
        assert_eq!(s.ghosts, 0);
    }

    /// A merge's children live on as ghosts without transition cells, follow a rebase of the
    /// render origin, keep only the plants the parent lacks and leave when the crossfade ends.
    #[test]
    fn released_chunks_fade_out_as_ghosts() {
        let mut rig = Rig::new(0.0, 1.0);
        rig.height_m = 60.0;
        rig.settle();
        rig.height_m = 1_500.0;
        let mut seen = 0;
        for _ in 0..400 {
            rig.frame();
            rig.check_ownership();
            if !rig.world.ghosts.is_empty() {
                seen = seen.max(rig.world.ghosts.len());
                for g in &rig.world.ghosts {
                    let parent = &rig.world.nodes[&g.key.parent()];
                    assert!(parent.visible && parent.mask == ALL_FACES_MASK);
                    let incoming = parent.fade.expect("the parent fades in");
                    assert!(!incoming.outgoing && !incoming.fine);
                    if let Some(MeshHandle(h)) = g.mesh {
                        let r = rig.pool.meshes[&h];
                        assert!(r.visible);
                        assert_eq!(r.fade, ChunkFade::Out(incoming.start));
                        assert_eq!((r.mask, g.mask), (0, 0));
                        let offset = chunk_offset_m(g.key, rig.world.origin, 4.0);
                        assert_eq!(r.offset_m, offset);
                    }
                    if let Some(InstanceHandle(h)) = g.instances {
                        let r = rig.pool.batches[&h];
                        assert_eq!(r.layers, rig.world.layers_ending_at(g.key.level));
                        assert_eq!(r.fade, ChunkFade::Out(incoming.start));
                        assert!(r.visible);
                    }
                }
                // Rebase in the middle of the crossfades.
                let (origin, camera) = (rig.world.origin, rig.camera());
                rig.world.origin = origin + DVec3::splat(8_000.0);
                rig.world.rebase_if_needed(camera.m, &mut rig.pool);
            }
            std::thread::sleep(std::time::Duration::from_micros(500));
        }
        assert!(seen >= 8, "{seen} ghosts");
        rig.settle();
        assert!(rig.world.ghosts.is_empty());
        rig.world.release(&mut rig.pool);
        assert!(rig.pool.meshes.is_empty() && rig.pool.batches.is_empty());
    }

    #[test]
    fn plants_only_the_finer_chunks_hold_fade_with_them() {
        let mut rig = Rig::new(0.0, 0.5);
        rig.world.flora = Some(Arc::new(Flora::new(1, &rig.world.planet.flora)));
        assert_eq!(rig.world.layers_ending_at(0), 0b1100);
        assert_eq!(rig.world.layers_ending_at(1), 0b0011);
        assert_eq!(rig.world.layers_ending_at(2), 0);
        rig.settle();
        rig.bounce(400, 50);
        assert!(!rig.pool.batches.is_empty(), "nothing grows here");
        assert!(rig.pool.batches_faded > 0);
    }

    /// The levels above the trees' own hold the far trees the cull asks for there (M4.8 V), so
    /// the finer chunks' trees swap with them and grow in only where the far trees end.
    #[test]
    fn trees_the_far_levels_hold_do_not_grow_in_again() {
        let mut rig = Rig::new(0.0, 0.5);
        rig.world.planet.flora.max_levels = [2, 1, 0, 0];
        rig.world.planet.flora.far_tree_level = 4;
        let ending = [0b1100, 0b0010, 0, 0, 0b0001, 0];
        for (level, layers) in ending.into_iter().enumerate() {
            assert_eq!(rig.world.layers_ending_at(level as u8), layers, "{level}");
        }
        rig.world.planet.flora.far_tree_level = 1;
        assert_eq!(rig.world.layers_ending_at(2), 0b0001);
    }

    /// The lead at both ends of its range: the camera descends fast and the octree refines the
    /// more ahead of it the longer the lead; the crossfades hold at both.
    #[test]
    fn the_lead_refines_ahead_at_both_ends_of_its_range() {
        let resident_ahead = |lead_s: f64| {
            let mut rig = Rig::new(lead_s, 0.3);
            rig.height_m = 1_200.0;
            rig.settle();
            rig.world.reset_peaks();
            // 1 s at 600 m/s down to 600 m, then the chunks of the two finest levels.
            for _ in 0..60 {
                rig.height_m -= 600.0 * FRAME_S;
                rig.frame();
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            assert_eq!(rig.world.stats().pops, 0);
            rig.world.nodes.keys().filter(|k| k.level <= 1).count()
        };
        let (none, longest) = (resident_ahead(0.0), resident_ahead(4.0));
        println!("{longest} fine chunks with the longest lead, {none} without");
        assert!(longest > none, "{longest} fine chunks against {none}");
    }

    #[test]
    fn a_re_rank_leaves_an_edit_in_front() {
        let mut rig = Rig::new(0.0, 0.3);
        rig.settle();
        let keys: Vec<ChunkKey> = rig.world.nodes.keys().copied().take(2).collect();
        for (key, priority) in [(keys[0], Priority::EDIT), (keys[1], Priority(50))] {
            let generation = rig.world.nodes[&key].generation;
            rig.world
                .queue_upload(key, generation, priority, empty_mesh(key), Vec::new());
        }
        let moved: Vec<_> = keys
            .iter()
            .map(|&key| vx_voxel::LodRequest {
                key,
                priority: Priority(7),
            })
            .collect();
        rig.world.rerank(&moved);
        let of = |key| {
            let mut found = rig.world.uploads.iter().filter(|u| u.0.key == key);
            found.next().expect("a queued upload").0.priority
        };
        assert_eq!(of(keys[0]), Priority::EDIT);
        assert_eq!(of(keys[1]), Priority(7));
    }

    /// Main thread time of the world update on the fast low flight at the Medium radius with the
    /// lead and the crossfade each on and off (M4.8 S), without a GPU: the pool only counts.
    #[test]
    #[ignore = "timing, run in release"]
    fn fast_flight_update_timing() {
        let params = PlanetParams::default();
        let atlas = Arc::new(vx_worldgen::PlanetAtlas::placeholder(1, &params));
        let sampler = Arc::new(PlanetSampler::new(1, &params, 1.0, atlas));
        let default = WorldConfig::default();
        let (lead, fade) = (default.lod_lead_s, default.lod_fade_s);
        for (lod_lead_s, lod_fade_s) in [(0.0, 0.0), (0.0, fade), (lead, 0.0), (lead, fade)] {
            let config = WorldConfig {
                lod_radius_chunks: 3.0,
                lod_lead_s,
                lod_fade_s,
                ..default
            };
            let mut dir = (0..500)
                .map(|i| {
                    let a = f64::from(i) * 0.37;
                    DVec3::new(a.cos(), 0.6 * (a * 0.31).sin(), a.sin()).normalize()
                })
                .find(|&d| (40.0..1500.0).contains(&sampler.height_m(d)))
                .expect("a planet with land");
            let ahead = dir.cross(DVec3::Y).normalize();
            let at = |d: DVec3| d * (params.radius_m() + sampler.height_m(d).max(0.0) + 300.0);
            let jobs = JobSystem::new(JobSystem::default_worker_count(), &STAGE_NAMES);
            let mut world = World::new(config, Arc::clone(&sampler), jobs, at(dir));
            let mut pool = ModelPool::default();
            let mut fly = |world: &mut World, dir: DVec3| {
                let started = Instant::now();
                let view = StreamView::new(ahead, 1.0, 16.0 / 9.0);
                world.update_at(WorldPos::body_fixed(at(dir)), view, started, &mut pool);
                let ms = started.elapsed().as_secs_f64() * 1.0e3;
                let frame = std::time::Duration::from_millis(20);
                std::thread::sleep(frame.saturating_sub(started.elapsed()));
                (
                    ms,
                    world.stats().lod_ms,
                    world.stats().coverage.coarse_area_share,
                )
            };
            let settling = Instant::now();
            while !world.is_settled() && settling.elapsed().as_secs() < 120 {
                fly(&mut world, dir);
            }
            world.reset_peaks();
            let (mut total, mut lod, mut coarse) = (Vec::new(), 0.0, 0.0);
            let started = Instant::now();
            let mut last = started;
            while started.elapsed().as_secs() < 15 {
                let step = last.elapsed().as_secs_f64() * 300.0 / params.radius_m();
                last = Instant::now();
                dir = (dir + ahead * step).normalize();
                let (ms, lod_ms, share) = fly(&mut world, dir);
                total.push(ms);
                lod += lod_ms;
                coarse += share;
            }
            let n = total.len() as f64;
            let mean = total.iter().sum::<f64>() / n;
            total.sort_unstable_by(f64::total_cmp);
            println!(
                "lead {lod_lead_s} fade {lod_fade_s}: update {mean:.2} ms mean, {:.2} p99, {:.2} \
                 max, octree {:.2} mean, coarse {:.4}, {:?}",
                total[total.len() * 99 / 100],
                total[total.len() - 1],
                lod / n,
                coarse / n,
                world.stats().lod
            );
        }
    }
}
