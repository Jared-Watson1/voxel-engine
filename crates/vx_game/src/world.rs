//! The planet world: the octree clipmap (D20) decides which chunk keys exist and which are drawn;
//! this module generates and meshes them on the job system (D9, D12), uploads them within the
//! per frame byte budget, keeps their chunk table placements relative to a floating render origin
//! (D23), and replays the edit log at every level so an edit shows from the ground to orbit.
//!
//! The main thread only schedules, drains result channels, uploads and answers picking rays. The
//! octree's own update does bounded work per frame, and nothing here walks every node per frame.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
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
    ChunkFade, ChunkPlacement, InstanceHandle, InstancePlacement, MATERIAL_TILE_M, MeshHandle,
    MeshUpload, Renderer, VARIATION_PERIOD_M,
};
use vx_voxel::{
    Brush, BrushShape, Chunk, ChunkKey, ChunkStore, DISTANCE_UNITS_PER_VOXEL, Face, LodCoverage,
    LodMotion, LodParams, LodStats, LodTree, PackedMesh, Voxel, transition_slab,
};
use vx_worldgen::{ChunkClass, Flora, PlanetSampler, mesh_surface_chunk};

use crate::edits::{EditBatches, EditLog};

pub const STAGE_GENERATE: Stage = Stage(0);
pub const STAGE_MESH: Stage = Stage(1);
/// River corridor tiles built near the camera (D52), queued by `rivers::RiverSet`.
pub const STAGE_RIVERS: Stage = Stage(2);
pub const STAGE_NAMES: [&str; 3] = ["generate", "mesh", "rivers"];

/// Seconds between repeated pool full log lines.
const POOL_FULL_LOG_INTERVAL_S: f64 = 2.0;
/// Frames of failed upload retries after which the failure is counted. The upload keeps retrying
/// and the key is never reported ready without its mesh, so the octree keeps the parent drawn and
/// no hole opens (D20); a full pool is an error the overlay shows, not a silent gap.
const UPLOAD_RETRY_FRAMES: u32 = 120;
/// A transition slab on a face saturated at the distance clamp (about four voxels) is skipped only
/// while the sampler's estimate of the gap between this level's surface and the finer one stays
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
    /// When the key's level change crossfade started and whether it is the outgoing side (M4.8
    /// S). An outgoing key stays drawn until the crossfade ends.
    fade: Option<(Instant, bool)>,
}

/// The mesh of a key the octree released while it faded out (a merge's children, M4.8 S): drawn
/// as the outgoing side of its crossfade, then freed.
struct Ghost {
    key: ChunkKey,
    mesh: MeshHandle,
    mask: u8,
    start: Instant,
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
    /// Of those, the ones shown without a crossfade: visible pops.
    pub pops: u64,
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

    /// True when the box `min`..`max` seen from `camera` may overlap the cone: its centre's
    /// angle from the view axis is within the half angle plus the box's angular radius.
    pub fn sees(&self, camera: DVec3, min: DVec3, max: DVec3) -> bool {
        let centre = (min + max) * 0.5;
        let to = centre - camera;
        let d = to.length();
        let radius = (max - min).length() * 0.5;
        if d <= radius {
            return true;
        }
        let angle = (to.dot(self.forward) / d).clamp(-1.0, 1.0).acos();
        let slack = (radius / d).clamp(-1.0, 1.0).asin();
        angle <= self.cos_half_angle.acos() + slack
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
    nodes: HashMap<ChunkKey, Node>,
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
    /// Keys in a level change crossfade and the released meshes fading out (M4.8 S).
    fading: Vec<ChunkKey>,
    ghosts: Vec<Ghost>,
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
            nodes: HashMap::new(),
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
            fading: Vec::new(),
            ghosts: Vec::new(),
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

    pub fn sampler(&self) -> &PlanetSampler {
        &self.sampler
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
    pub fn update(&mut self, camera: WorldPos, view: StreamView, renderer: &mut Renderer) {
        profiling::scope!("World::update");
        let start = Instant::now();
        self.frame += 1;
        self.track_velocity(camera.m, start);
        self.rebase_if_needed(camera.m, renderer);
        let lod_start = Instant::now();
        self.scale_budgets();
        let motion = LodMotion {
            velocity_m_s: self.velocity_m_s,
            forward: view.forward,
            lead_s: self.config.lod_lead_s,
            split_starts: self.stats.split_starts_budget,
            time_s: (start - self.created).as_secs_f64(),
        };
        let update = self.lod.update_moving(camera.m, &motion);
        self.stats.lod_ms_max = self
            .stats
            .lod_ms_max
            .max(lod_start.elapsed().as_secs_f64() * 1.0e3);
        for request in &update.requests {
            self.request(request.key, request.priority);
        }
        self.rerank(&update.priorities);
        self.reprioritize_jobs();
        // A level change (an update that both shows and hides keys) crossfades: every key it
        // shows fades in and every key it hides fades out over `lod_fade_s`, all from this
        // instant, so the two sides' dither patterns are complementary (M4.8 S).
        let crossfade = self.config.lod_fade_s > 0.0
            && update.visibility.iter().any(|v| v.1)
            && update.visibility.iter().any(|v| !v.1);
        for &(key, visible) in &update.visibility {
            let mut truncated = false;
            if let Some(node) = self.nodes.get_mut(&key) {
                node.visible = visible;
                truncated = node.fade.is_some();
                node.fade = (crossfade && node.mesh.is_some()).then_some((start, !visible));
                if node.fade.is_some() && !truncated {
                    self.fading.push(key);
                }
            }
            self.write_placement(key, renderer);
            self.write_fade(key, start, renderer);
            if visible && self.in_view(key, camera.m, &view) {
                self.stats.view_commits += 1;
                if !crossfade || truncated {
                    self.stats.pops += 1;
                }
            }
        }
        for &(key, mask) in &update.masks {
            if let Some(node) = self.nodes.get_mut(&key) {
                node.mask = mask;
            }
            self.write_placement(key, renderer);
        }
        for &key in &update.releases {
            self.remove(key, renderer);
        }
        self.advance_fades(start, renderer);
        self.poll_results();
        self.upload(renderer);
        self.refresh_stats();
        self.stats.coverage = self.lod.coverage(camera.m, view.forward, COVERAGE_RANGE_M);
        let ms = start.elapsed().as_secs_f64() * 1.0e3;
        self.stats.update_ms = ms;
        self.stats.update_ms_max = self.stats.update_ms_max.max(ms);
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
                if let Some(node) = self.nodes.get(&u.key) {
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

    /// The incoming side's coverage of a crossfade that started at `start`, 0 to 255, or `None`
    /// once it is over.
    fn fade_coverage(&self, start: Instant, now: Instant) -> Option<u8> {
        let t = (now - start).as_secs_f64() / self.config.lod_fade_s;
        (t < 1.0).then(|| (t.max(0.0) * 255.0).round() as u8)
    }

    /// Writes `key`'s crossfade state to its mesh.
    fn write_fade(&self, key: ChunkKey, now: Instant, renderer: &mut Renderer) {
        let Some(node) = self.nodes.get(&key) else {
            return;
        };
        let Some(handle) = node.mesh else {
            return;
        };
        let fade = match node
            .fade
            .and_then(|(s, out)| Some((self.fade_coverage(s, now)?, out)))
        {
            Some((c, false)) => ChunkFade::In(c),
            Some((c, true)) => ChunkFade::Out(c),
            None => ChunkFade::None,
        };
        renderer.set_fade(handle, fade);
    }

    /// Advances every crossfade to `now`: writes the coverage, ends the finished ones (an
    /// outgoing key is hidden, a ghost freed).
    fn advance_fades(&mut self, now: Instant, renderer: &mut Renderer) {
        let mut fading = std::mem::take(&mut self.fading);
        fading.retain(|&key| {
            let Some(node) = self.nodes.get_mut(&key) else {
                return false;
            };
            let Some((start, _)) = node.fade else {
                return false;
            };
            if (now - start).as_secs_f64() >= self.config.lod_fade_s {
                node.fade = None;
                self.write_placement(key, renderer);
                self.write_fade(key, now, renderer);
                return false;
            }
            self.write_fade(key, now, renderer);
            true
        });
        self.fading = fading;
        let mut ghosts = std::mem::take(&mut self.ghosts);
        ghosts.retain(|g| match self.fade_coverage(g.start, now) {
            Some(c) => {
                renderer.set_fade(g.mesh, ChunkFade::Out(c));
                true
            }
            None => {
                renderer.free_mesh(g.mesh);
                false
            }
        });
        self.ghosts = ghosts;
    }

    fn write_placement(&self, key: ChunkKey, renderer: &mut Renderer) {
        if let Some(node) = self.nodes.get(&key) {
            if let Some(handle) = node.mesh {
                renderer.set_placement(handle, self.placement(key, node));
            }
            if let Some(handle) = node.instances {
                renderer.set_instance_placement(handle, self.instance_placement(key, node));
            }
        }
    }

    /// Moves the render origin to the camera when it has drifted beyond the rebase distance and
    /// rewrites every resident chunk's placement once (D23).
    fn rebase_if_needed(&mut self, camera: DVec3, renderer: &mut Renderer) {
        if (camera - self.origin).length() <= self.config.origin_rebase_m {
            return;
        }
        let start = Instant::now();
        self.origin = self.snap_to_voxel_grid(camera);
        for (&key, node) in &self.nodes {
            if let Some(handle) = node.mesh {
                renderer.set_placement(handle, self.placement(key, node));
            }
            if let Some(handle) = node.instances {
                renderer.set_instance_placement(handle, self.instance_placement(key, node));
            }
        }
        for g in &self.ghosts {
            renderer.set_placement(g.mesh, self.placement_of(g.key, g.mask, true));
        }
        self.stats.rebases += 1;
        self.stats.rebase_ms_max = self
            .stats
            .rebase_ms_max
            .max(start.elapsed().as_secs_f64() * 1.0e3);
    }

    /// Where `node`'s mesh draws; an outgoing key of a crossfade stays visible until it ends.
    fn placement(&self, key: ChunkKey, node: &Node) -> ChunkPlacement {
        let fading_out = node.fade.is_some_and(|f| f.1);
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
    fn instance_placement(&self, key: ChunkKey, node: &Node) -> InstancePlacement {
        InstancePlacement {
            offset_m: chunk_offset_m(key, self.origin, self.config.voxel_size_m),
            unit_m: (key.voxel_size_m(self.config.voxel_size_m)
                / vx_core::flora::INSTANCE_UNITS_PER_VOXEL) as f32,
            visible: node.visible,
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
    fn upload(&mut self, renderer: &mut Renderer) {
        profiling::scope!("World::upload");
        let start = Instant::now();
        let mut bytes = 0;
        let mut retry = Vec::new();
        let mut released = Vec::new();
        self.batches
            .release(self.frame, EDIT_BATCH_MAX_FRAMES, &mut released);
        for upload in released {
            bytes += self.upload_one(upload, renderer, &mut retry);
        }
        while let Some(Reverse(upload)) = self.uploads.pop() {
            if bytes > 0 && bytes + upload.bytes() > self.stats.upload_bytes_budget {
                self.uploads.push(Reverse(upload));
                break;
            }
            bytes += self.upload_one(upload, renderer, &mut retry);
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
        renderer: &mut Renderer,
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
            Some(renderer.upload_mesh(&mesh, self.placement(key, node)))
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
            renderer.free_mesh(old);
        }
        // The plants replace the old batch with the mesh; a full pool leaves the chunk without
        // them, counted and logged rather than retried (the mesh is what keeps the world whole).
        let instances = if upload.instances.is_empty() {
            None
        } else {
            let placement = InstancePlacement {
                offset_m: chunk_offset_m(key, self.origin, self.config.voxel_size_m),
                unit_m: (key.voxel_size_m(self.config.voxel_size_m)
                    / vx_core::flora::INSTANCE_UNITS_PER_VOXEL) as f32,
                visible: node.visible,
            };
            match renderer.upload_instances(&upload.instances, placement) {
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
            renderer.free_instances(old);
        }
        set_pending(&mut self.counts, node, false);
        if !node.reported {
            node.reported = true;
            self.lod.mark_ready(key);
        }
        size
    }

    fn remove(&mut self, key: ChunkKey, renderer: &mut Renderer) {
        if let Some(mut node) = self.nodes.remove(&key) {
            node.token.cancel();
            // Cancelled jobs move to the front of the queue at the next re-rank, where a worker
            // drops them at once instead of carrying them in the heap (M4.8 S).
            node.cell.set(Priority(1));
            self.rerank_due = true;
            set_pending(&mut self.counts, &mut node, false);
            if let Some(handle) = set_mesh(&mut self.counts, &mut node, None) {
                // A key fading out keeps drawing as a ghost until its crossfade ends (M4.8 S).
                match node.fade {
                    Some((start, true)) => self.ghosts.push(Ghost {
                        key,
                        mesh: handle,
                        mask: node.mask,
                        start,
                    }),
                    _ => renderer.free_mesh(handle),
                }
            }
            if let Some(handle) = node.instances.take() {
                renderer.free_instances(handle);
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
    pub fn release(&mut self, renderer: &mut Renderer) {
        let keys: Vec<ChunkKey> = self.nodes.keys().copied().collect();
        for key in keys {
            self.remove(key, renderer);
        }
        for g in self.ghosts.drain(..) {
            renderer.free_mesh(g.mesh);
        }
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
            let skip_saturated = self.sampler.level_gap_m(self.key.level)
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
}
