//! Octree clipmap over the whole planet (D20).
//!
//! The tree decides which chunk keys must exist and which are drawn; the caller owns the data,
//! the jobs and the meshes. Each [`LodTree::update`] returns the keys to make ready (generate and
//! mesh, or find empty), the keys to release, and the visibility and transition mask changes that
//! became safe to commit. A split commits only once all eight children are ready and a merge only
//! once the parent is ready, so the drawn set always covers the planet shell with no hole and no
//! overlap. Keys entirely outside the shell are never requested and count as ready and empty.
//!
//! # Structure
//!
//! Nodes live in a flat arena indexed by `u32` slots, with a hash index from [`ChunkKey`] to slot
//! used only for lookups (never iterated, so hash order never reaches an output, engineering rule
//! 2). Only keys whose box intersects the shell are stored; a child outside the shell is absent
//! from its parent's child slots and counts as ready and empty. Every stored node has a role:
//!
//! - staged: a child of a pending split (or a root before the first commit), requested, not drawn;
//! - leaf: committed and drawn;
//! - split: committed, hidden, its children are committed.
//!
//! The drawn set is the committed leaves, which partition the part of the shell under the roots.
//!
//! # Update
//!
//! One linear scan over the arena measures the distance from the camera to each committed node's
//! box in units of the node's own extent and collects candidates, then four phases act on them:
//!
//! 1. split commits, coarse first: a pending split whose children are all ready commits when no
//!    leaf two or more levels coarser would touch the new children (2:1 balance over the 26
//!    neighbourhood). A coarser leaf in the way is forced to split (its children are requested
//!    at once) and held while the finer split waits for it;
//! 2. cancels: a pending split whose node moved beyond `radius + hysteresis` and is not held by a
//!    forced split drops its staged children;
//! 3. merges, fine first: a split node beyond `radius + hysteresis` whose children are all leaves
//!    with no pending split merges when it is ready and no leaf two or more levels finer (or a
//!    pending split that would create one) touches it;
//! 4. split starts, coarse first: a leaf within `radius` extents requests its children, at most
//!    [`LodMotion::split_starts`] per update.
//!
//! # Moving camera (M4.8 S)
//!
//! [`LodTree::update_moving`] takes the camera's velocity, view direction and a lead time. The
//! distance that decides splits, cancels and merges is then measured to the nearest point of the
//! path the camera covers within the lead time (the camera to the look ahead point), so the tree
//! refines where the camera will be before it gets there and does not merge what lies just ahead.
//! Request priorities follow the time until a key is needed (its parent within `radius` extents
//! of the camera at the camera's closing speed), with keys behind the view later; queued keys are
//! re-ranked as the camera moves ([`LodUpdate::priorities`]). A camera at rest behaves exactly as
//! with [`LodTree::update`].
//!
//! # Crossfades (M4.8 S)
//!
//! With [`LodMotion::fade_s`] above 0 a split or merge inside the view cone starts a crossfade:
//! the caller draws the outgoing and the incoming chunks of the region together until the tree
//! ends it ([`LodUpdate::fade_starts`], [`LodUpdate::fade_ends`]). Two rules keep that seamless:
//!
//! - a region in a crossfade counts as both its levels in the 2:1 balance, so a level change that
//!   would touch either of them from two levels away, or change the region itself again, waits for
//!   the crossfade to end (its children are generated meanwhile). No crossfade is ever cut short;
//! - while any chunk of the finer level is drawn on either side of a face, every coarser chunk on
//!   that face draws its transition cells: the coarse chunk of a crossfade on all six faces, its
//!   neighbours towards it. All of them then end on the same full resolution face, bit for bit
//!   (D22, D26), whichever of them a pixel shows.
//!
//! Residency: drawn leaves, staged children and split nodes whose children are all drawn leaves
//! (the only nodes that can merge, so a merge back is instant) are resident. A split node with a
//! split child is a grandparent and is released; it is requested again when its last split child
//! merges. Children of a merged node are released with it.

use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;
use std::time::Instant;

use glam::{DVec3, IVec3};
use vx_core::{Priority, WorldConfig};

use crate::key::{ChunkKey, Face};

/// Most new splits started in one update at rest ([`LodMotion::split_starts`] overrides it);
/// each requests up to eight children. Bounds the work and the request burst of a large camera
/// jump, which then settles over several updates.
pub const MAX_SPLIT_STARTS_PER_UPDATE: usize = 64;

/// Most merges committed in one update; each hides and releases up to eight children. At 64 a
/// teleport across the 10 km planet stays near 0.5 ms per update while the old side unwinds.
pub const MAX_MERGES_PER_UPDATE: usize = 64;

/// Octree parameters, from [`WorldConfig`] and the planet's shell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LodParams {
    /// Level 0 voxel size in metres.
    pub base_voxel_size_m: f64,
    /// Number of levels; the top level `levels - 1` holds the roots.
    pub levels: u8,
    /// A node splits when the camera is within this many of its own chunk extents of its box.
    pub radius_chunks: f64,
    /// A split node merges beyond `radius_chunks + hysteresis_chunks` extents.
    pub hysteresis_chunks: f64,
    /// Inner and outer radius of the shell around the body origin that can hold the surface at
    /// any level (from the sampler). Nodes whose box lies entirely inside the inner or outside the
    /// outer radius are never requested.
    pub shell_m: (f64, f64),
}

impl LodParams {
    /// Parameters from the world config and the (inner, outer) shell radii of the sampler.
    pub fn new(config: &WorldConfig, shell_m: (f64, f64)) -> Self {
        Self {
            base_voxel_size_m: config.voxel_size_m,
            levels: config.lod_levels as u8,
            radius_chunks: config.lod_radius_chunks,
            hysteresis_chunks: config.lod_hysteresis_chunks,
            shell_m,
        }
    }

    /// True when the box of `key` intersects the shell: its nearest point to the body origin is
    /// within the outer radius and its farthest point beyond the inner radius.
    pub fn intersects_shell(&self, key: ChunkKey) -> bool {
        let (min, max) = key.bounds_m(self.base_voxel_size_m);
        let nearest = DVec3::ZERO.clamp(min, max).length();
        let farthest = min.abs().max(max.abs()).length();
        nearest <= self.shell_m.1 && farthest >= self.shell_m.0
    }
}

/// How the camera moves, for predictive refinement and request priorities (M4.8 S).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LodMotion {
    /// Camera velocity in body fixed metres per second.
    pub velocity_m_s: DVec3,
    /// Unit view direction; zero when unknown (no key counts as behind the view).
    pub forward: DVec3,
    /// Seconds of travel the tree refines ahead of the camera; 0 refines around the camera only.
    pub lead_s: f64,
    /// Most split starts this update.
    pub split_starts: usize,
    /// Seconds on the caller's monotonic clock, the base of the request deadlines and of the
    /// crossfades; 0 at rest.
    pub time_s: f64,
    /// Seconds a level change in view crossfades; 0 swaps at once.
    pub fade_s: f64,
    /// Cosine of the half angle of the cone around `forward` outside which a level change swaps
    /// at once; -1 crossfades every change.
    pub view_cos_half_angle: f64,
}

impl Default for LodMotion {
    /// A camera at rest: refines around the camera, [`MAX_SPLIT_STARTS_PER_UPDATE`] starts.
    fn default() -> Self {
        Self {
            velocity_m_s: DVec3::ZERO,
            forward: DVec3::ZERO,
            lead_s: 0.0,
            split_starts: MAX_SPLIT_STARTS_PER_UPDATE,
            time_s: 0.0,
            fade_s: 0.0,
            view_cos_half_angle: -1.0,
        }
    }
}

/// True when the box `min`..`max` seen from `camera` may overlap the cone around the unit vector
/// `forward` of half angle `acos(cos_half_angle)`: its centre's angle from the axis is within the
/// half angle plus the angular radius of the box's bounding sphere.
pub fn cone_sees_box(
    camera: DVec3,
    forward: DVec3,
    cos_half_angle: f64,
    min: DVec3,
    max: DVec3,
) -> bool {
    let to = (min + max) * 0.5 - camera;
    let d = to.length();
    let radius = (max - min).length() * 0.5;
    if d <= radius || cos_half_angle <= -1.0 {
        return true;
    }
    let angle = (to.dot(forward) / d).clamp(-1.0, 1.0).acos();
    let slack = (radius / d).clamp(-1.0, 1.0).asin();
    angle <= cos_half_angle.acos() + slack
}

/// A level change that crossfades (M4.8 S). A split's outgoing side is `key`, to be drawn with
/// every bit of its transition mask set, and its incoming side the children shown in the same
/// update; a merge's outgoing side is the children hidden in the same update, to be drawn with a
/// mask of 0 (a merge waits until nothing finer touches them), and its incoming side `key`. The
/// caller keeps the outgoing chunks drawn until the update that lists `key` in
/// [`LodUpdate::fade_ends`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LodFade {
    /// The coarse chunk of the level change.
    pub key: ChunkKey,
    /// True for a split, false for a merge.
    pub split: bool,
}

/// The transition mask with every face set, of the coarse chunk of a crossfade.
pub const ALL_FACES_MASK: u8 = 0x3f;

/// A key the caller should make ready: generate its data and mesh it (or find it empty), then
/// report with [`LodTree::mark_ready`]. Lower priorities are more urgent (`vx_core::Priority`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LodRequest {
    /// The chunk to make ready.
    pub key: ChunkKey,
    /// Urgency, lower is more urgent.
    pub priority: Priority,
}

/// Changes from one [`LodTree::update`], to apply in this order: start the requests, end the
/// finished crossfades, apply the visibility changes, the new crossfades and the mask changes (a
/// handful of chunk table writes, D23), then release.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LodUpdate {
    /// Newly needed keys, most urgent first.
    pub requests: Vec<LodRequest>,
    /// Keys no longer needed: cancel their jobs, free their data and meshes. Never a drawn key.
    pub releases: Vec<ChunkKey>,
    /// Keys whose drawn state changed this update.
    pub visibility: Vec<(ChunkKey, bool)>,
    /// Drawn keys whose transition mask changed (bit `Face as u8` set when the neighbour across
    /// that face is drawn one level finer). Every key that became visible in this update is
    /// listed too, even with a mask of 0, so a key shown again never keeps a stale mask.
    pub masks: Vec<(ChunkKey, u8)>,
    /// Keys requested in an earlier update and still pending whose priority moved as the camera
    /// moved (M4.8 S): the caller re-ranks their queued jobs.
    pub priorities: Vec<LodRequest>,
    /// Level changes of this update that crossfade (M4.8 S).
    pub fade_starts: Vec<LodFade>,
    /// Coarse keys of the crossfades that ended with this update (M4.8 S).
    pub fade_ends: Vec<ChunkKey>,
}

impl LodUpdate {
    /// True when the update changes nothing.
    pub fn is_empty(&self) -> bool {
        self.requests.is_empty()
            && self.releases.is_empty()
            && self.visibility.is_empty()
            && self.masks.is_empty()
            && self.priorities.is_empty()
            && self.fade_starts.is_empty()
            && self.fade_ends.is_empty()
    }
}

/// Counters for the overlay.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LodStats {
    /// Nodes held by the tree, requested or not.
    pub nodes: usize,
    /// Drawn keys per level, index 0 the finest.
    pub drawn_per_level: Vec<usize>,
    /// Requested keys not yet reported ready.
    pub pending: usize,
    /// Splits since the tree was created.
    pub splits_total: u64,
    /// Merges since the tree was created.
    pub merges_total: u64,
    /// Main thread time of the last update.
    pub update_ms: f64,
    /// Keys requested and not released, ready or not.
    pub resident: usize,
    /// Keys reported through [`LodTree::mark_failed`].
    pub failed_total: u64,
    /// Regions in a crossfade (M4.8 S).
    pub fading: usize,
}

/// How much of the drawn surface near the camera is coarser than the tree wants (M4.8 S): a
/// streaming lag measure for the overlay and the BENCH-STREAM line. A drawn leaf is coarser than
/// wanted when the camera lies within `radius_chunks` of its own extents (the tree would split
/// it) and it is above level 0. Areas are the squared extents of the leaves, a proxy for the
/// footprint each covers.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LodCoverage {
    /// Drawn leaves within the range and in front of the camera.
    pub leaves: usize,
    /// Of those, leaves the camera wants split.
    pub coarse_leaves: usize,
    /// Squared extent of the coarse leaves over that of all counted leaves, 0 to 1.
    pub coarse_area_share: f64,
}

const NONE: u32 = u32::MAX;
const NEVER: u64 = 0;

/// Request priorities are deadlines (M4.8 S): `1 + standby * STANDBY_TIER + min(deadline_s *
/// DEADLINE_STEPS_PER_S, STANDBY_TIER - 2)` with `deadline_s = time_s + needed_in_s + (top -
/// level) * LEVEL_S + distance_extents * DISTANCE_S_PER_EXTENT`: earliest first, an absolute time
/// on the caller's clock ([`LodMotion::time_s`]) so a key queued early for a point ahead keeps its
/// place as the camera closes in, instead of being overtaken by keys queued later for the same
/// moment. At rest (`needed_in_s` 0, a constant clock) the order is coarse before fine, then
/// nearest first, as before M4.8.
const DEADLINE_STEPS_PER_S: f64 = 256.0;
const STANDBY_TIER: u32 = 1 << 31;
/// Seconds of deadline per level below the top, which orders coarse keys first (a coarse split
/// unblocks the finer ones) within a sixteenth of a second per level.
const LEVEL_S: f64 = 1.0 / 16.0;
/// Seconds of deadline per extent of distance from the camera: nearest first among keys needed
/// at the same moment; a key four extents away (the split radius) waits a sixteenth of a second.
const DISTANCE_S_PER_EXTENT: f64 = 1.0 / 64.0;
/// Longest time until needed a priority holds, seconds; keys the camera is not closing on take it.
const NEEDED_CAP_S: f64 = 16.0;
/// Seconds added to the time until needed of a key whose box lies wholly behind the camera: the
/// view first, then what a turn would show (M4.8 S).
const BEHIND_VIEW_S: f64 = 0.5;
/// A queued key is re-ranked when its deadline moves by `RERANK_STEPS` (an eighth of a second; a
/// turn or a change of speed moves it, the passing of time does not) or its standby tier changes.
/// Each pending key is checked every `RERANK_EVERY_UPDATES` updates, a quarter of them per update,
/// which bounds the main thread cost of a long queue during fast flight.
const RERANK_STEPS: u32 = 32;
const RERANK_EVERY_UPDATES: u64 = 4;
/// `LodTree::wake_m` of a staged node whose request is pending: only the re-rank looks at it.
const WAKE_STAGED: f64 = -1.0;
/// While the camera leads, every node is looked at this often whatever its wake distance: the
/// point of the path nearest a box can outrun both ends of the path in a turn.
const WAKE_EVERY_UPDATES: u64 = 8;
/// Share of the compared distance held back from a wake distance against rounding.
const WAKE_MARGIN: f64 = 1.0e-6;
/// Slowest camera, m/s, and the cosine of the smallest turn since the last scan that re-rank
/// queued keys.
const RERANK_MIN_SPEED_M_S: f64 = 0.5;
const RERANK_TURN_COS: f64 = 0.999;
/// Shortest path from the camera to the look ahead point that is treated as motion, metres.
const MIN_LEAD_M: f64 = 1.0e-3;

/// The 26 offsets of the face, edge and corner neighbours.
const NEIGHBOUR_OFFSETS: [IVec3; 26] = {
    let mut out = [IVec3::ZERO; 26];
    let mut n = 0;
    let mut i = 0;
    while i < 27 {
        if i != 13 {
            out[n] = IVec3::new(i % 3 - 1, (i / 3) % 3 - 1, i / 9 - 1);
            n += 1;
        }
        i += 1;
    }
    out
};

/// True when child `child` (x fastest, as [`ChunkKey::children`]) of the neighbour at `offset`
/// touches the node the offset is taken from.
fn child_touches(offset: IVec3, child: usize) -> bool {
    (0..3).all(|axis| {
        let low_half = (child >> axis) & 1 == 0;
        match offset[axis] {
            1 => low_half,
            -1 => !low_half,
            _ => true,
        }
    })
}

/// Fx style hasher for maps keyed by [`ChunkKey`] that are only looked up: their iteration order
/// must never reach an output (engineering rule 2).
#[derive(Default)]
pub struct KeyHasher(u64);

/// A map keyed by [`ChunkKey`] for lookups in hot code ([`KeyHasher`]).
pub type KeyMap<V> = HashMap<ChunkKey, V, BuildHasherDefault<KeyHasher>>;

impl KeyHasher {
    const SEED: u64 = 0x517c_c1b7_2722_0a95;

    fn add(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(Self::SEED);
    }
}

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        // The multiply leaves the entropy in the high bits; fold it into the bucket bits.
        self.0 ^ (self.0 >> 32)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.add(u64::from(b));
        }
    }

    fn write_u8(&mut self, v: u8) {
        self.add(u64::from(v));
    }

    fn write_i32(&mut self, v: i32) {
        self.add(u64::from(v as u32));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    Staged,
    Leaf,
    Split,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Status {
    Unrequested,
    Pending,
    Ready,
}

#[derive(Debug, Clone)]
struct Node {
    key: ChunkKey,
    parent: u32,
    /// Slots of the in shell children, `NONE` where the child lies outside the shell. Valid for a
    /// split node and for a leaf with a pending split.
    children: [u32; 8],
    role: Role,
    status: Status,
    pending_split: bool,
    child_count: u8,
    ready_children: u8,
    drawn_children: u8,
    /// Last reported transition mask while a leaf.
    mask: u8,
    /// Update in which a finer split last needed this leaf to split (balance).
    forced_at: u64,
    requested_at: u64,
    /// Priority of the latest request, for re-ranking while pending (M4.8 S).
    priority: u32,
    /// The node is the coarse chunk of a crossfade: a split node still drawn on its way out, or
    /// a merged leaf on its way in (M4.8 S).
    fading: bool,
}

impl Node {
    fn new(key: ChunkKey, parent: u32) -> Self {
        Self {
            key,
            parent,
            children: [NONE; 8],
            role: Role::Staged,
            status: Status::Unrequested,
            pending_split: false,
            child_count: 0,
            ready_children: 0,
            drawn_children: 0,
            mask: 0,
            forced_at: NEVER,
            requested_at: NEVER,
            priority: 0,
            fading: false,
        }
    }

    fn children(&self) -> impl Iterator<Item = u32> + '_ {
        self.children.iter().copied().filter(|&c| c != NONE)
    }
}

#[derive(Debug, Clone, Copy)]
struct Candidate {
    slot: u32,
    key: ChunkKey,
    distance_extents: f64,
}

fn coarse_near_first(a: &Candidate, b: &Candidate) -> std::cmp::Ordering {
    b.key
        .level
        .cmp(&a.key.level)
        .then(a.distance_extents.total_cmp(&b.distance_extents))
        .then(a.key.cmp(&b.key))
}

fn fine_far_first(a: &Candidate, b: &Candidate) -> std::cmp::Ordering {
    a.key
        .level
        .cmp(&b.key.level)
        .then(b.distance_extents.total_cmp(&a.distance_extents))
        .then(a.key.cmp(&b.key))
}

/// The octree of chunk keys (D20): roots at the top level split towards the camera and merge
/// away from it. [`LodTree::update`] returns the keys to request, release and show.
pub struct LodTree {
    shell_test: ShellTest,
    /// Keys that pass the shell test whatever `shell_test` says, closed under `parent`.
    included: HashSet<ChunkKey, BuildHasherDefault<KeyHasher>>,
    params: LodParams,
    top_level: u8,
    nodes: Vec<Option<Node>>,
    free: Vec<u32>,
    /// Per slot the value of `travel_m` before which the scan of `advance` need not look at the
    /// node (M4.8 S): the camera is too far from the distance at which it would split or merge.
    /// Any change to the node wakes it (`node_mut`). [`WAKE_STAGED`] marks a staged pending node.
    wake_m: Vec<f64>,
    /// Metres the camera and its look ahead point moved since the start, summed: no distance the
    /// scan compares changes by more.
    travel_m: f64,
    index: KeyMap<u32>,
    roots: Vec<u32>,
    roots_requested: bool,
    roots_ready: usize,
    roots_committed: bool,
    /// Update counter, starting at 1 so `NEVER` (0) is never a real update.
    now: u64,
    camera_m: DVec3,
    /// The camera's motion of the current update and the path it covers within the lead time.
    motion: LodMotion,
    lead_m: DVec3,
    /// The view direction at the last re-rank scan, and whether this update scans.
    rerank_forward: DVec3,
    rerank_scan: bool,
    pending: usize,
    resident: usize,
    drawn_per_level: Vec<usize>,
    splits_total: u64,
    merges_total: u64,
    failed_total: u64,
    /// Splits started only to keep 2:1 balance.
    forced_total: u64,
    update_ms: f64,
    settled: bool,
    out: LodUpdate,
    mask_dirty: Vec<ChunkKey>,
    residency_dirty: Vec<ChunkKey>,
    /// The crossfades in progress in the order they started: end time, slot and key.
    fades: VecDeque<(f64, u32, ChunkKey)>,
}

/// A per key test the tree asks before requesting a key, beyond the radii of the shell: true when
/// the key may hold a surface (the sampler's classification from the atlas bounds, D32).
pub type ShellTest = Arc<dyn Fn(ChunkKey) -> bool + Send + Sync>;

impl LodTree {
    /// A tree that requests every key inside the shell radii of `params`.
    pub fn new(params: LodParams) -> Self {
        Self::with_shell_test(params, Arc::new(|_| true))
    }

    /// A tree that requests only keys inside the radii of `params.shell_m` that also pass `test`;
    /// keys failing either count as ready and empty, like keys outside the radii.
    pub fn with_shell_test(params: LodParams, test: ShellTest) -> Self {
        let levels = params.levels.clamp(1, 31);
        let top_level = levels - 1;
        let mut tree = Self {
            params,
            shell_test: test,
            included: HashSet::default(),
            top_level,
            nodes: Vec::new(),
            free: Vec::new(),
            wake_m: Vec::new(),
            travel_m: 0.0,
            index: HashMap::default(),
            roots: Vec::new(),
            roots_requested: false,
            roots_ready: 0,
            roots_committed: false,
            now: 1,
            camera_m: DVec3::ZERO,
            motion: LodMotion::default(),
            lead_m: DVec3::ZERO,
            rerank_forward: DVec3::ZERO,
            rerank_scan: false,
            pending: 0,
            resident: 0,
            drawn_per_level: vec![0; usize::from(levels)],
            splits_total: 0,
            merges_total: 0,
            failed_total: 0,
            forced_total: 0,
            update_ms: 0.0,
            settled: false,
            out: LodUpdate::default(),
            mask_dirty: Vec::new(),
            residency_dirty: Vec::new(),
            fades: VecDeque::new(),
        };
        let extent = ChunkKey::at_level(top_level, 0, 0, 0).extent_m(params.base_voxel_size_m);
        let outer = params.shell_m.1;
        if outer.is_finite() && extent > 0.0 {
            let lo = (-outer / extent).floor() as i32;
            let hi = (outer / extent).floor() as i32;
            for x in lo..=hi {
                for y in lo..=hi {
                    for z in lo..=hi {
                        let key = ChunkKey::at_level(top_level, x, y, z);
                        if tree.intersects(key) {
                            let slot = tree.alloc(Node::new(key, NONE));
                            tree.roots.push(slot);
                        }
                    }
                }
            }
        }
        tree
    }

    /// The parameters the tree was created with.
    pub fn params(&self) -> &LodParams {
        &self.params
    }

    /// The radii test of [`LodParams::intersects_shell`] and the shell test given at construction
    /// or [`LodTree::include`].
    fn intersects(&self, key: ChunkKey) -> bool {
        self.params.intersects_shell(key)
            && (self.included.contains(&key) || (self.shell_test)(key))
    }

    /// True when `key` was given to [`LodTree::include`] or is an ancestor of such a key.
    pub fn is_included(&self, key: ChunkKey) -> bool {
        self.included.contains(&key)
    }

    /// Makes `keys` and their ancestors pass the shell test from now on, whatever the test given
    /// at construction says: an edit can put a surface into a key the test excluded (D32). A key
    /// whose parent is already split without it becomes a late child, requested now and shown
    /// once ready; a key under a leaf joins when the leaf splits. A root the test excluded stays
    /// out (a root spans most of the shell, so the test rarely excludes one).
    pub fn include(&mut self, keys: &[ChunkKey]) {
        let mut added = Vec::new();
        for &key in keys {
            let mut k = key;
            while k.level <= self.top_level && self.included.insert(k) {
                added.push(k);
                k = k.parent();
            }
        }
        // Coarse first, so a late parent is in place before its children are considered.
        added.sort_unstable_by(|a, b| b.level.cmp(&a.level).then(a.cmp(b)));
        for key in added {
            self.adopt(key);
        }
    }

    /// Adds `key` as a child of its parent when the parent is split or splitting without it.
    fn adopt(&mut self, key: ChunkKey) {
        if key.level >= self.top_level
            || self.index.contains_key(&key)
            || !self.params.intersects_shell(key)
        {
            return;
        }
        let Some(&parent) = self.index.get(&key.parent()) else {
            return;
        };
        let p = self.node(parent);
        let splitting = p.role == Role::Leaf && p.pending_split;
        if p.role != Role::Split && !splitting {
            return;
        }
        let i = child_position(key);
        debug_assert_eq!(p.children[i], NONE);
        let slot = self.alloc(Node::new(key, parent));
        let p = self.node_mut(parent);
        p.children[i] = slot;
        // A splitting parent waits for the new child like the others; a split parent counts it
        // once it is shown (`mark_ready`), so merges and residency see only drawn children.
        if splitting {
            p.child_count += 1;
        }
        self.request(slot, false);
    }

    /// Advances the tree towards the structure the camera at `camera_m` (body fixed metres) wants.
    /// Does bounded work per call, so a large camera jump settles over several frames.
    ///
    /// Requests are sorted most urgent first. The priority of a key at `level`, whose box lies
    /// `d` of its own extents from the camera, is
    /// `1 + standby * 2^31 + floor(256 (t + (top_level - level) / 16 + d / 64))` for a camera at
    /// rest (`t` the caller's clock, 0 here): always after `Priority::EDIT`, coarse before fine (a
    /// coarse split unblocks the finer ones and a root unblocks the first frame), then nearest
    /// first in the key's own extents. `standby` is 1 for a split parent requested again only so
    /// that a later merge is instant, 0 otherwise. A moving camera adds the time until the key is
    /// needed ([`LodTree::update_moving`]).
    pub fn update(&mut self, camera_m: DVec3) -> LodUpdate {
        self.update_moving(camera_m, &LodMotion::default())
    }

    /// [`LodTree::update`] for a camera moving as `motion` says (M4.8 S): splits, cancels and
    /// merges measure the distance to the path from `camera_m` to `camera_m + velocity * lead`,
    /// priorities add the time until each key is needed, split starts are capped at
    /// `motion.split_starts`, and pending keys whose priority moved are listed in
    /// [`LodUpdate::priorities`].
    pub fn update_moving(&mut self, camera_m: DVec3, motion: &LodMotion) -> LodUpdate {
        profiling::scope!("LodTree::update");
        let start = Instant::now();
        self.now += 1;
        let was_m = (self.camera_m, self.lead_m);
        self.camera_m = camera_m;
        self.motion = *motion;
        let lead_m = motion.velocity_m_s * motion.lead_s.max(0.0);
        self.lead_m = if lead_m.is_finite() && lead_m.length() > MIN_LEAD_M {
            lead_m
        } else {
            DVec3::ZERO
        };
        self.travel_m += was_m.0.distance(self.camera_m) + was_m.1.distance(self.lead_m);
        // Queued keys are re-ranked only while the camera moves or turns: at rest every deadline
        // drifts by the same clock, which leaves their order as it is.
        let turned = motion.forward.dot(self.rerank_forward) < RERANK_TURN_COS;
        self.rerank_scan = motion.velocity_m_s.length() > RERANK_MIN_SPEED_M_S || turned;
        if self.rerank_scan {
            self.rerank_forward = motion.forward;
        }
        if !self.roots_requested {
            self.roots_requested = true;
            for i in 0..self.roots.len() {
                self.request(self.roots[i], false);
            }
        }
        if !self.roots_committed && self.roots_ready == self.roots.len() {
            self.roots_committed = true;
            for i in 0..self.roots.len() {
                self.show(self.roots[i]);
            }
        }
        self.end_fades();
        if self.roots_committed {
            self.advance();
        }
        self.settle_residency();
        let out = self.finish_output();
        self.settled = out.is_empty() && self.pending == 0 && self.fades.is_empty();
        self.update_ms = start.elapsed().as_secs_f64() * 1.0e3;
        out
    }

    /// The caller finished a requested key: its mesh is uploaded (hidden) or it has none. A key
    /// that is not pending (released, never requested, or already reported) is ignored, so a job
    /// that completes after its release is harmless. The caller reports only the result of the
    /// latest request of a key.
    pub fn mark_ready(&mut self, key: ChunkKey) {
        let Some(&slot) = self.index.get(&key) else {
            return;
        };
        let node = self.node_mut(slot);
        if node.status != Status::Pending {
            return;
        }
        node.status = Status::Ready;
        let (role, parent) = (node.role, node.parent);
        self.pending -= 1;
        if role == Role::Staged {
            if parent == NONE {
                self.roots_ready += 1;
            } else if self.node(parent).role == Role::Split {
                // A late child of a split parent (`include`) is shown as soon as it is ready.
                self.show(slot);
                let p = self.node_mut(parent);
                p.child_count += 1;
                p.drawn_children += 1;
                let pkey = p.key;
                self.mark_face_neighbours_dirty(pkey);
            } else {
                self.node_mut(parent).ready_children += 1;
            }
        }
    }

    /// A requested key could not be made ready (for example a full GPU pool); the tree treats it
    /// as ready and empty so the octree never stalls, and counts it.
    pub fn mark_failed(&mut self, key: ChunkKey) {
        let pending = self
            .index
            .get(&key)
            .is_some_and(|&s| self.node(s).status == Status::Pending);
        if pending {
            self.failed_total += 1;
            self.mark_ready(key);
        }
    }

    /// Whether `key` is a drawn leaf.
    pub fn is_drawn(&self, key: ChunkKey) -> bool {
        self.index
            .get(&key)
            .is_some_and(|&s| self.node(s).role == Role::Leaf)
    }

    /// Transition mask of a drawn key, 0 otherwise.
    pub fn mask(&self, key: ChunkKey) -> u8 {
        match self.index.get(&key) {
            Some(&s) if self.node(s).role == Role::Leaf => self.node(s).mask,
            _ => 0,
        }
    }

    /// Every drawn key with its mask, sorted by key.
    pub fn drawn(&self) -> Vec<(ChunkKey, u8)> {
        let mut drawn: Vec<_> = self
            .nodes
            .iter()
            .flatten()
            .filter(|n| n.role == Role::Leaf)
            .map(|n| (n.key, n.mask))
            .collect();
        drawn.sort_unstable_by_key(|d| d.0);
        drawn
    }

    /// Counters for the overlay.
    pub fn stats(&self) -> LodStats {
        LodStats {
            nodes: self.index.len(),
            drawn_per_level: self.drawn_per_level.clone(),
            pending: self.pending,
            splits_total: self.splits_total,
            merges_total: self.merges_total,
            update_ms: self.update_ms,
            resident: self.resident,
            failed_total: self.failed_total,
            fading: self.fades.len(),
        }
    }

    /// The drawn leaves within `range_m` of `camera_m` whose box is not wholly behind the plane
    /// through the camera normal to `forward`, and how many of them are coarser than wanted
    /// ([`LodCoverage`]). One pass over the arena.
    pub fn coverage(&self, camera_m: DVec3, forward: DVec3, range_m: f64) -> LodCoverage {
        let radius = self.params.radius_chunks;
        let mut out = LodCoverage::default();
        let (mut area, mut coarse_area) = (0.0, 0.0);
        for node in self.nodes.iter().flatten() {
            if node.role != Role::Leaf {
                continue;
            }
            let (min, max) = node.key.bounds_m(self.params.base_voxel_size_m);
            let d_m = (min - camera_m)
                .max(camera_m - max)
                .max(DVec3::ZERO)
                .length();
            if d_m > range_m {
                continue;
            }
            let centre = (min + max) * 0.5;
            let half_diagonal = (max - min).length() * 0.5;
            if (centre - camera_m).dot(forward) < -half_diagonal {
                continue;
            }
            let extent = self.extent_m(node.key.level);
            let a = extent * extent;
            out.leaves += 1;
            area += a;
            if node.key.level > 0 && d_m < radius * extent {
                out.coarse_leaves += 1;
                coarse_area += a;
            }
        }
        if area > 0.0 {
            out.coarse_area_share = coarse_area / area;
        }
        out
    }

    /// True when the last update changed nothing and no request is outstanding: the tree has
    /// reached the structure the camera wants (until the camera moves).
    pub fn is_settled(&self) -> bool {
        self.settled
    }

    /// Slot indices held by the tree (parents, children, roots, the index) always point at live
    /// nodes: a node is freed only after its parent's child slot is cleared or the parent merged.
    fn node(&self, slot: u32) -> &Node {
        self.nodes[slot as usize]
            .as_ref()
            .expect("slot indices held by the tree point at live nodes")
    }

    /// The node at `slot` for a change, which the next scan of `advance` looks at.
    fn node_mut(&mut self, slot: u32) -> &mut Node {
        self.wake_m[slot as usize] = 0.0;
        self.nodes[slot as usize]
            .as_mut()
            .expect("slot indices held by the tree point at live nodes")
    }

    /// The node at `slot` if it is still the one recorded for `key`.
    fn live(&self, slot: u32, key: ChunkKey) -> Option<&Node> {
        self.nodes[slot as usize].as_ref().filter(|n| n.key == key)
    }

    fn alloc(&mut self, node: Node) -> u32 {
        let key = node.key;
        let slot = match self.free.pop() {
            Some(slot) => {
                self.nodes[slot as usize] = Some(node);
                self.wake_m[slot as usize] = 0.0;
                slot
            }
            None => {
                self.nodes.push(Some(node));
                self.wake_m.push(0.0);
                (self.nodes.len() - 1) as u32
            }
        };
        let previous = self.index.insert(key, slot);
        debug_assert!(previous.is_none(), "{key:?} stored twice");
        slot
    }

    fn remove(&mut self, slot: u32) {
        self.release(slot);
        let key = self.node(slot).key;
        self.index.remove(&key);
        self.nodes[slot as usize] = None;
        self.free.push(slot);
    }

    fn extent_m(&self, level: u8) -> f64 {
        ChunkKey::at_level(level, 0, 0, 0).extent_m(self.params.base_voxel_size_m)
    }

    /// Distance from the camera to the box of `key`, in extents of the key's level.
    fn distance_extents(&self, key: ChunkKey) -> f64 {
        let (min, max) = key.bounds_m(self.params.base_voxel_size_m);
        box_distance_m(min, max, self.camera_m) / self.extent_m(key.level)
    }

    /// Distance from the camera's path within the lead time to the box of `key`, in extents of
    /// the key's level: the least of the distances from the camera, from the look ahead point
    /// and from the point of the path nearest the box's centre (exact for a box small against
    /// the path, never more than the camera's own distance). Equal to
    /// [`LodTree::distance_extents`] at rest.
    fn need_extents(&self, key: ChunkKey) -> f64 {
        let lead = self.lead_m;
        if lead == DVec3::ZERO {
            return self.distance_extents(key);
        }
        let (min, max) = key.bounds_m(self.params.base_voxel_size_m);
        let p = self.camera_m;
        let centre = (min + max) * 0.5;
        let t = ((centre - p).dot(lead) / lead.length_squared()).clamp(0.0, 1.0);
        let d = box_distance_m(min, max, p)
            .min(box_distance_m(min, max, p + lead * t))
            .min(box_distance_m(min, max, p + lead));
        d / self.extent_m(key.level)
    }

    /// Seconds until `key` is needed: 0 once its parent lies within `radius` extents of the
    /// camera (the parent splits then), otherwise the remaining distance over the camera's
    /// closing speed towards the parent, at most [`NEEDED_CAP_S`]; plus [`BEHIND_VIEW_S`] when
    /// the key's box lies wholly behind the camera.
    fn time_until_needed_s(&self, key: ChunkKey) -> f64 {
        let cap = NEEDED_CAP_S;
        let p = self.camera_m;
        let mut t = 0.0;
        if key.level < self.top_level {
            let parent = key.parent();
            let (min, max) = parent.bounds_m(self.params.base_voxel_size_m);
            let gap_m = box_distance_m(min, max, p)
                - self.params.radius_chunks * self.extent_m(parent.level);
            if gap_m > 0.0 {
                let to = (min + max) * 0.5 - p;
                let closing = self.motion.velocity_m_s.dot(to.normalize_or_zero());
                t = if closing > 0.0 { gap_m / closing } else { cap };
            }
        }
        let forward = self.motion.forward;
        if forward != DVec3::ZERO {
            let (min, max) = key.bounds_m(self.params.base_voxel_size_m);
            let centre = (min + max) * 0.5;
            if (centre - p).dot(forward) < -(max - min).length() * 0.5 {
                t += BEHIND_VIEW_S;
            }
        }
        t.min(cap)
    }

    fn merge_radius(&self) -> f64 {
        self.params.radius_chunks + self.params.hysteresis_chunks
    }

    /// Request priority of `key` (see [`LodTree::update`]); `urgent` keys (children of a split
    /// forced by balance, which a nearer split waits for) count as needed now.
    fn priority(&self, key: ChunkKey, standby: bool, urgent: bool) -> Priority {
        let needed_in_s = if urgent {
            0.0
        } else {
            self.time_until_needed_s(key)
        };
        let deadline_s = self.motion.time_s.max(0.0)
            + needed_in_s
            + f64::from(self.top_level - key.level) * LEVEL_S
            + self.distance_extents(key).min(f64::from(1u32 << 16)) * DISTANCE_S_PER_EXTENT;
        let steps = (deadline_s * DEADLINE_STEPS_PER_S).min(f64::from(STANDBY_TIER - 2)) as u32;
        Priority(1 + u32::from(standby) * STANDBY_TIER + steps)
    }

    /// True when the parent of the staged node at `slot` is splitting because balance forced it.
    fn urgent(&self, slot: u32) -> bool {
        let parent = self.node(slot).parent;
        parent != NONE && self.forced_recently(self.node(parent))
    }

    fn request(&mut self, slot: u32, standby: bool) {
        let key = self.node(slot).key;
        let urgent = !standby && self.urgent(slot);
        let priority = self.priority(key, standby, urgent);
        let now = self.now;
        let node = self.node_mut(slot);
        debug_assert_eq!(node.status, Status::Unrequested);
        node.status = Status::Pending;
        node.requested_at = now;
        node.priority = priority.0;
        self.pending += 1;
        self.resident += 1;
        self.out.requests.push(LodRequest { key, priority });
    }

    fn release(&mut self, slot: u32) {
        let now = self.now;
        let node = self.node_mut(slot);
        let (key, status, requested_at) = (node.key, node.status, node.requested_at);
        if status == Status::Unrequested {
            return;
        }
        node.status = Status::Unrequested;
        if status == Status::Pending {
            self.pending -= 1;
        }
        self.resident -= 1;
        if requested_at == now {
            self.out.requests.retain(|r| r.key != key);
        } else {
            self.out.releases.push(key);
        }
    }

    fn show(&mut self, slot: u32) {
        let node = self.node_mut(slot);
        debug_assert_ne!(node.role, Role::Leaf);
        node.role = Role::Leaf;
        let key = node.key;
        self.drawn_per_level[usize::from(key.level)] += 1;
        self.out.visibility.push((key, true));
        self.mask_dirty.push(key);
    }

    /// Hides a leaf; the caller sets the new role or removes the node.
    fn hide(&mut self, slot: u32) {
        let node = self.node_mut(slot);
        debug_assert_eq!(node.role, Role::Leaf);
        node.mask = 0;
        let key = node.key;
        self.drawn_per_level[usize::from(key.level)] -= 1;
        self.out.visibility.push((key, false));
    }

    fn mark_face_neighbours_dirty(&mut self, key: ChunkKey) {
        for face in Face::ALL {
            self.mask_dirty.push(key.neighbour(face));
        }
    }

    fn forced_recently(&self, node: &Node) -> bool {
        node.forced_at != NEVER && node.forced_at + 1 >= self.now
    }

    fn advance(&mut self) {
        let radius = self.params.radius_chunks;
        let merge_radius = self.merge_radius();
        let mut commits = Vec::new();
        let mut cancels = Vec::new();
        let mut merges = Vec::new();
        let mut starts = Vec::new();
        let mut reranked = Vec::new();
        let moving = self.lead_m != DVec3::ZERO;
        let merge_reach = merge_radius * (1.0 - WAKE_MARGIN);
        let mut wake = std::mem::take(&mut self.wake_m);
        for (slot, wake_m) in wake.iter_mut().enumerate() {
            let turn = slot as u64 + self.now;
            let asleep = if *wake_m == WAKE_STAGED {
                !(self.rerank_scan && turn.is_multiple_of(RERANK_EVERY_UPDATES))
            } else {
                *wake_m > self.travel_m
                    && !(moving
                        && *wake_m < f64::INFINITY
                        && turn.is_multiple_of(WAKE_EVERY_UPDATES))
            };
            if asleep {
                continue;
            }
            let Some(node) = &self.nodes[slot] else {
                *wake_m = f64::INFINITY;
                continue;
            };
            if node.role == Role::Staged {
                *wake_m = if node.status == Status::Pending {
                    WAKE_STAGED
                } else {
                    f64::INFINITY
                };
                if self.rerank_scan
                    && node.status == Status::Pending
                    && node.requested_at != self.now
                    && turn.is_multiple_of(RERANK_EVERY_UPDATES)
                {
                    // A key already needed drifts later as the clock runs on, so the keys
                    // needed now are served nearest first, the camera's position at the time
                    // (M4.8 S, measured: holding the first deadline triples the lag of
                    // `refining_ahead_keeps_up_with_a_fast_camera`).
                    let priority = self.priority(node.key, false, self.urgent(slot as u32));
                    if rerank(node.priority, priority.0) {
                        reranked.push((slot as u32, priority));
                    }
                }
                continue;
            }
            // Most nodes can do nothing whatever their distance: a finest leaf, a split node
            // over split children. The distance is measured only for the rest.
            let idle = match node.role {
                Role::Leaf => node.key.level == 0,
                _ => node.fading || node.drawn_children != node.child_count,
            };
            if idle {
                *wake_m = f64::INFINITY;
                continue;
            }
            let candidate = Candidate {
                slot: slot as u32,
                key: node.key,
                distance_extents: if moving {
                    self.need_extents(node.key)
                } else {
                    self.distance_extents(node.key)
                },
            };
            let d = candidate.distance_extents;
            match node.role {
                Role::Leaf if node.pending_split => {
                    if node.ready_children == node.child_count {
                        commits.push(candidate);
                    }
                    if d > merge_radius {
                        cancels.push(candidate);
                    }
                }
                Role::Leaf => {
                    if d < radius {
                        starts.push(candidate);
                    } else {
                        let slack = d * (1.0 - WAKE_MARGIN) - radius;
                        *wake_m = self.travel_m + slack * self.extent_m(node.key.level);
                    }
                }
                Role::Split => {
                    if d > merge_radius {
                        merges.push(candidate);
                    } else {
                        let slack = merge_reach - d;
                        *wake_m = self.travel_m + slack * self.extent_m(node.key.level);
                    }
                }
                Role::Staged => {}
            }
        }

        self.wake_m = wake;

        for (slot, priority) in reranked {
            let node = self.node_mut(slot);
            node.priority = priority.0;
            let key = node.key;
            self.out.priorities.push(LodRequest { key, priority });
        }

        commits.sort_unstable_by(coarse_near_first);
        for c in &commits {
            self.try_commit_split(c);
        }

        for c in &cancels {
            let Some(node) = self.live(c.slot, c.key) else {
                continue;
            };
            if node.role == Role::Leaf && node.pending_split && !self.forced_recently(node) {
                self.cancel_split(c.slot);
            }
        }

        merges.sort_unstable_by(fine_far_first);
        let mut merged = 0;
        for c in &merges {
            if merged == MAX_MERGES_PER_UPDATE {
                break;
            }
            if self.try_merge(c) {
                merged += 1;
            }
        }

        starts.sort_unstable_by(coarse_near_first);
        let mut started = 0;
        for c in &starts {
            if started == self.motion.split_starts {
                break;
            }
            let ok = self
                .live(c.slot, c.key)
                .is_some_and(|n| n.role == Role::Leaf && !n.pending_split);
            if ok {
                self.start_split(c.slot);
                started += 1;
            }
        }
    }

    fn start_split(&mut self, slot: u32) {
        let key = self.node(slot).key;
        let Some(children) = key.children() else {
            return;
        };
        let mut slots = [NONE; 8];
        let mut count = 0;
        for (i, child) in children.into_iter().enumerate() {
            if !self.intersects(child) {
                continue;
            }
            let s = self.alloc(Node::new(child, slot));
            slots[i] = s;
            count += 1;
            self.request(s, false);
        }
        let node = self.node_mut(slot);
        node.children = slots;
        node.child_count = count;
        node.ready_children = 0;
        node.pending_split = true;
    }

    fn cancel_split(&mut self, slot: u32) {
        let children = self.node(slot).children;
        for c in children.into_iter().filter(|&c| c != NONE) {
            self.remove(c);
        }
        let node = self.node_mut(slot);
        node.children = [NONE; 8];
        node.child_count = 0;
        node.ready_children = 0;
        node.pending_split = false;
        node.forced_at = NEVER;
    }

    fn try_commit_split(&mut self, c: &Candidate) {
        let Some(node) = self.live(c.slot, c.key) else {
            return;
        };
        if node.role != Role::Leaf || !node.pending_split || node.ready_children != node.child_count
        {
            return;
        }
        if c.distance_extents > self.merge_radius() && !self.forced_recently(node) {
            return;
        }
        let blockers = self.split_blockers(c.key);
        if blockers.is_empty() {
            if !self.fade_holds_split(c.key) {
                self.commit_split(c.slot);
            }
            return;
        }
        let now = self.now;
        for b in blockers {
            self.node_mut(b).forced_at = now;
            if !self.node(b).pending_split {
                self.forced_total += 1;
                self.start_split(b);
            }
        }
    }

    /// True when splitting the leaf `key` has to wait for a crossfade (M4.8 S): its own, or one
    /// of a split region of the next level that contains or touches it, whose coarse chunk is
    /// still drawn two levels above the children of `key`.
    fn fade_holds_split(&self, key: ChunkKey) -> bool {
        if self.fades.is_empty() {
            return false;
        }
        let fading = |k: ChunkKey, role: Role| {
            self.index.get(&k).is_some_and(|&s| {
                let n = self.node(s);
                n.fading && n.role == role
            })
        };
        if fading(key, Role::Leaf) {
            return true;
        }
        if key.level >= self.top_level {
            return false;
        }
        // The regions of the next level that touch `key` lie on its side of the parent.
        let (parent, position) = (key.parent(), child_position(key));
        (0..8).any(|i| {
            let step = |axis: usize| match ((i >> axis) & 1, (position >> axis) & 1) {
                (0, _) => 0,
                (_, 0) => -1,
                _ => 1,
            };
            fading(parent.offset(step(0), step(1), step(2)), Role::Split)
        })
    }

    /// Starts the crossfade of the level change just committed at `slot`, when it is in view.
    fn begin_fade(&mut self, slot: u32, split: bool) {
        let m = self.motion;
        if m.fade_s <= 0.0 {
            return;
        }
        let key = self.node(slot).key;
        let (min, max) = key.bounds_m(self.params.base_voxel_size_m);
        if !cone_sees_box(self.camera_m, m.forward, m.view_cos_half_angle, min, max) {
            return;
        }
        self.node_mut(slot).fading = true;
        self.fades.push_back((m.time_s + m.fade_s, slot, key));
        self.out.fade_starts.push(LodFade { key, split });
    }

    /// Ends the crossfades whose time is up; their masks and those of their neighbours follow.
    fn end_fades(&mut self) {
        while let Some(&(end_s, slot, key)) = self.fades.front() {
            if end_s > self.motion.time_s {
                break;
            }
            self.fades.pop_front();
            // A region in a crossfade neither splits, merges nor leaves with its parent's merge,
            // so its node is still there.
            self.node_mut(slot).fading = false;
            self.mask_dirty.push(key);
            self.mark_face_neighbours_dirty(key);
            self.out.fade_ends.push(key);
        }
    }

    /// Committed leaves two or more levels coarser than the children of `key` that would touch
    /// them: each must split before `key` may.
    fn split_blockers(&self, key: ChunkKey) -> Vec<u32> {
        let mut blockers = Vec::new();
        for o in NEIGHBOUR_OFFSETS {
            if let Some(b) = self.covering_coarser_leaf(key.offset(o.x, o.y, o.z))
                && !blockers.contains(&b)
            {
                blockers.push(b);
            }
        }
        blockers
    }

    /// The committed leaf coarser than `q` that covers the box of `q`, if any. A region under a
    /// split node with no stored descendant lies outside the shell and holds nothing.
    fn covering_coarser_leaf(&self, q: ChunkKey) -> Option<u32> {
        let mut a = q;
        loop {
            if let Some(&s) = self.index.get(&a) {
                let n = self.node(s);
                return match n.role {
                    Role::Split => None,
                    Role::Leaf => (a.level > q.level).then_some(s),
                    Role::Staged => (n.parent != NONE).then_some(n.parent),
                };
            }
            if a.level >= self.top_level {
                return None;
            }
            a = a.parent();
        }
    }

    fn commit_split(&mut self, slot: u32) {
        self.hide(slot);
        let node = self.node_mut(slot);
        node.role = Role::Split;
        node.pending_split = false;
        node.forced_at = NEVER;
        node.drawn_children = node.child_count;
        let (key, parent, children) = (node.key, node.parent, node.children);
        for c in children.into_iter().filter(|&c| c != NONE) {
            self.show(c);
        }
        self.mark_face_neighbours_dirty(key);
        self.begin_fade(slot, true);
        if parent != NONE {
            let p = self.node_mut(parent);
            p.drawn_children -= 1;
            let pkey = p.key;
            self.residency_dirty.push(pkey);
        }
        self.splits_total += 1;
    }

    /// Merges the split node of `c` when it is allowed; true when it merged.
    fn try_merge(&mut self, c: &Candidate) -> bool {
        let Some(node) = self.live(c.slot, c.key) else {
            return false;
        };
        if node.role != Role::Split
            || node.status != Status::Ready
            || node.drawn_children != node.child_count
            || node.fading
        {
            return false;
        }
        let children_settled = node.children().all(|ch| {
            let n = self.node(ch);
            n.role == Role::Leaf && !n.pending_split && !n.fading
        });
        if !children_settled || self.merge_refused(c.key) {
            return false;
        }
        self.commit_merge(c.slot);
        true
    }

    /// True when merging `key` would put it next to a leaf two levels finer: a same level
    /// neighbour has a child touching `key` that is split, has a pending split or is still fading
    /// in over its own children.
    fn merge_refused(&self, key: ChunkKey) -> bool {
        NEIGHBOUR_OFFSETS.iter().any(|o| {
            let Some(&s) = self.index.get(&key.offset(o.x, o.y, o.z)) else {
                return false;
            };
            let q = self.node(s);
            q.role == Role::Split
                && (0..8).any(|i| {
                    let c = q.children[i];
                    c != NONE && child_touches(*o, i) && {
                        let cn = self.node(c);
                        cn.role == Role::Split || cn.pending_split || cn.fading
                    }
                })
        })
    }

    fn commit_merge(&mut self, slot: u32) {
        let children = self.node(slot).children;
        for c in children.into_iter().filter(|&c| c != NONE) {
            self.hide(c);
            self.remove(c);
        }
        let node = self.node_mut(slot);
        node.children = [NONE; 8];
        node.child_count = 0;
        node.ready_children = 0;
        node.drawn_children = 0;
        let (key, parent) = (node.key, node.parent);
        self.show(slot);
        self.mark_face_neighbours_dirty(key);
        self.begin_fade(slot, false);
        if parent != NONE {
            let p = self.node_mut(parent);
            p.drawn_children += 1;
            let pkey = p.key;
            self.residency_dirty.push(pkey);
        }
        self.merges_total += 1;
    }

    /// Requests split nodes that became parents of drawn leaves only and releases those that
    /// became grandparents.
    fn settle_residency(&mut self) {
        let mut dirty = std::mem::take(&mut self.residency_dirty);
        dirty.sort_unstable();
        dirty.dedup();
        let merge_radius = self.merge_radius();
        for &key in &dirty {
            let Some(&slot) = self.index.get(&key) else {
                continue;
            };
            let node = self.node(slot);
            if node.role != Role::Split {
                continue;
            }
            let wanted = node.drawn_children == node.child_count;
            match (wanted, node.status) {
                (true, Status::Unrequested) => {
                    let standby = self.need_extents(key) <= merge_radius;
                    self.request(slot, standby);
                }
                (false, Status::Pending | Status::Ready) => self.release(slot),
                _ => {}
            }
        }
        dirty.clear();
        self.residency_dirty = dirty;
    }

    /// Transition mask of the leaf `key`: the faces across which a finer chunk is drawn or a
    /// region crossfades, and every face while `key` itself fades in over finer chunks.
    fn compute_mask(&self, key: ChunkKey) -> u8 {
        if self.index.get(&key).is_some_and(|&s| self.node(s).fading) {
            return ALL_FACES_MASK;
        }
        let mut mask = 0;
        for face in Face::ALL {
            let Some(&s) = self.index.get(&key.neighbour(face)) else {
                continue;
            };
            let q = self.node(s);
            if q.fading {
                mask |= face.bit();
                continue;
            }
            if q.role != Role::Split {
                continue;
            }
            // Children of the neighbour on the side facing `key`.
            let axis = face.axis();
            let facing_bit = usize::from(!face.is_high());
            let finer = (0..8).any(|i| (i >> axis) & 1 == facing_bit && q.children[i] != NONE);
            if finer {
                mask |= face.bit();
            }
        }
        mask
    }

    fn finish_output(&mut self) -> LodUpdate {
        let mut out = std::mem::take(&mut self.out);

        // Net visibility: a key that flipped twice within the update is not reported.
        let mut changes = std::mem::take(&mut out.visibility);
        changes.sort_by_key(|c| c.0);
        let mut i = 0;
        while i < changes.len() {
            let (key, first) = changes[i];
            let mut j = i;
            while j + 1 < changes.len() && changes[j + 1].0 == key {
                j += 1;
            }
            // The state before the update is `!first`; it changed when the last state differs.
            if changes[j].1 == first {
                out.visibility.push((key, first));
            }
            i = j + 1;
        }

        let mut dirty = std::mem::take(&mut self.mask_dirty);
        dirty.sort_unstable();
        dirty.dedup();
        for &key in &dirty {
            let Some(&slot) = self.index.get(&key) else {
                continue;
            };
            if self.node(slot).role != Role::Leaf {
                continue;
            }
            let old = self.node(slot).mask;
            let mask = self.compute_mask(key);
            let shown = out
                .visibility
                .binary_search_by_key(&key, |v| v.0)
                .is_ok_and(|i| out.visibility[i].1);
            if shown || old != mask {
                self.node_mut(slot).mask = mask;
                out.masks.push((key, mask));
            }
        }
        dirty.clear();
        self.mask_dirty = dirty;

        out.requests
            .sort_unstable_by(|a, b| a.priority.cmp(&b.priority).then(a.key.cmp(&b.key)));
        // A key released later in the update after its re-rank is not pending any more.
        out.priorities.retain(|r| {
            self.index
                .get(&r.key)
                .is_some_and(|&s| self.node(s).status == Status::Pending)
        });
        out.priorities.sort_unstable_by_key(|r| r.key);
        out.releases.sort_unstable();
        out
    }
}

/// Distance from `p` to the box `min`..`max`, 0 inside.
fn box_distance_m(min: DVec3, max: DVec3, p: DVec3) -> f64 {
    (min - p).max(p - max).max(DVec3::ZERO).length()
}

/// True when a queued key's priority moved enough to re-rank its jobs: another standby tier or
/// a deadline [`RERANK_STEPS`] earlier or later.
fn rerank(old: u32, new: u32) -> bool {
    old / STANDBY_TIER != new / STANDBY_TIER
        || (old % STANDBY_TIER).abs_diff(new % STANDBY_TIER) >= RERANK_STEPS
}

/// Index of `key` in its parent's [`ChunkKey::children`].
fn child_position(key: ChunkKey) -> usize {
    let c = key.as_ivec3().rem_euclid(IVec3::splat(2));
    (c.x | (c.y << 1) | (c.z << 2)) as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, HashMap, HashSet};

    /// Design defaults: 1 m voxels, 8 levels, radius 4, hysteresis 1, 10 km planet.
    fn defaults_10km() -> LodParams {
        LodParams {
            base_voxel_size_m: 1.0,
            levels: 8,
            radius_chunks: 4.0,
            hysteresis_chunks: 1.0,
            shell_m: (9_800.0, 10_200.0),
        }
    }

    /// The 50 km parameter run: 0.5 m voxels, 10 levels.
    fn params_50km() -> LodParams {
        LodParams {
            base_voxel_size_m: 0.5,
            levels: 10,
            radius_chunks: 4.0,
            hysteresis_chunks: 1.0,
            shell_m: (49_500.0, 50_500.0),
        }
    }

    /// Splitmix64.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }

        fn direction(&mut self) -> DVec3 {
            loop {
                let v = DVec3::new(self.unit(), self.unit(), self.unit()) * 2.0 - 1.0;
                let l = v.length();
                if l > 1.0e-3 && l <= 1.0 {
                    return v / l;
                }
            }
        }
    }

    fn top_keys_in_shell(p: &LodParams) -> Vec<ChunkKey> {
        let top = p.levels - 1;
        let e = ChunkKey::at_level(top, 0, 0, 0).extent_m(p.base_voxel_size_m);
        let n = (p.shell_m.1 / e).ceil() as i32 + 1;
        let mut keys = Vec::new();
        for x in -n..=n {
            for y in -n..=n {
                for z in -n..=n {
                    let k = ChunkKey::at_level(top, x, y, z);
                    if p.intersects_shell(k) {
                        keys.push(k);
                    }
                }
            }
        }
        keys
    }

    fn containing(p: &LodParams, point: DVec3, level: u8) -> ChunkKey {
        let e = ChunkKey::at_level(level, 0, 0, 0).extent_m(p.base_voxel_size_m);
        let f = |v: f64| (v / e).floor() as i32;
        ChunkKey::at_level(level, f(point.x), f(point.y), f(point.z))
    }

    /// A caller with a job queue: keys complete in priority order, a few updates after they were
    /// requested, a bounded number per update; some fail and some released jobs complete late.
    struct Sim {
        tree: LodTree,
        params: LodParams,
        roots: Vec<ChunkKey>,
        rng: Rng,
        step: u64,
        max_latency: u64,
        throughput: usize,
        fail_one_in: u64,
        queue: BTreeMap<(Priority, u64), (ChunkKey, u64)>,
        queued: HashMap<ChunkKey, (Priority, u64)>,
        seq: u64,
        resident: HashSet<ChunkKey>,
        ready: HashSet<ChunkKey>,
        drawn: HashMap<ChunkKey, u8>,
        late: Vec<ChunkKey>,
        ever_drawn: bool,
        failed: u64,
        checks: bool,
        check_every: u64,
        sample_points: usize,
        update_ms: Vec<f64>,
        motion: LodMotion,
        /// Per crossfade in progress its coarse key: whether it is a split, and the outgoing
        /// chunks with their masks.
        fades: HashMap<ChunkKey, (bool, Vec<(ChunkKey, u8)>)>,
        fades_started: usize,
    }

    impl Sim {
        fn new(params: LodParams, checks: bool) -> Self {
            Self::with_tree(LodTree::new(params), checks)
        }

        fn with_tree(tree: LodTree, checks: bool) -> Self {
            let params = *tree.params();
            Self {
                tree,
                params,
                roots: top_keys_in_shell(&params),
                rng: Rng(7),
                step: 0,
                max_latency: 4,
                throughput: 400,
                fail_one_in: 29,
                queue: BTreeMap::new(),
                queued: HashMap::new(),
                seq: 0,
                resident: HashSet::new(),
                ready: HashSet::new(),
                drawn: HashMap::new(),
                late: Vec::new(),
                ever_drawn: false,
                failed: 0,
                checks,
                check_every: 1,
                sample_points: 400,
                update_ms: Vec::new(),
                motion: LodMotion::default(),
                fades: HashMap::new(),
                fades_started: 0,
            }
        }

        fn complete_jobs(&mut self) {
            let step = self.step;
            let due: Vec<_> = self
                .queue
                .iter()
                .filter(|(_, (_, at))| *at <= step)
                .take(self.throughput)
                .map(|(k, v)| (*k, v.0))
                .collect();
            for (qk, key) in due {
                self.queue.remove(&qk);
                self.queued.remove(&key);
                self.ready.insert(key);
                if self.rng.next().is_multiple_of(self.fail_one_in) {
                    self.failed += 1;
                    self.tree.mark_failed(key);
                } else {
                    self.tree.mark_ready(key);
                }
            }
            // Jobs released while in flight finish anyway; the tree ignores them.
            for key in std::mem::take(&mut self.late) {
                if !self.resident.contains(&key) {
                    let before = self.tree.stats();
                    self.tree.mark_ready(key);
                    self.tree.mark_failed(key);
                    assert_eq!(
                        self.tree.stats(),
                        before,
                        "late result of {key:?} changed the tree"
                    );
                }
            }
        }

        fn step(&mut self, camera: DVec3) -> LodUpdate {
            self.step += 1;
            self.complete_jobs();
            let update = self.tree.update_moving(camera, &self.motion);
            self.update_ms.push(self.tree.stats().update_ms);
            self.apply(&update);
            if self.checks && self.step.is_multiple_of(self.check_every) {
                self.check_structure(camera);
            }
            update
        }

        fn apply(&mut self, u: &LodUpdate) {
            let requested: HashSet<ChunkKey> = u.requests.iter().map(|r| r.key).collect();
            assert_eq!(requested.len(), u.requests.len(), "duplicate request");
            for w in u.requests.windows(2) {
                assert!(
                    w[0].priority <= w[1].priority,
                    "requests not most urgent first"
                );
            }
            for r in &u.requests {
                assert!(r.priority > Priority::EDIT);
                assert!(
                    self.params.intersects_shell(r.key),
                    "request outside the shell: {:?}",
                    r.key
                );
                assert!(self.resident.insert(r.key), "{:?} requested twice", r.key);
                let latency = 1 + self.rng.next() % self.max_latency;
                self.seq += 1;
                let qk = (r.priority, self.seq);
                self.queue.insert(qk, (r.key, self.step + latency));
                self.queued.insert(r.key, qk);
            }
            // Re-ranked keys move in the queue, keeping their due step (the job system's heap).
            for r in &u.priorities {
                assert!(self.resident.contains(&r.key), "re-rank of {:?}", r.key);
                if let Some(old) = self.queued.get(&r.key).copied()
                    && let Some(job) = self.queue.remove(&old)
                {
                    let qk = (r.priority, old.1);
                    self.queue.insert(qk, job);
                    self.queued.insert(r.key, qk);
                }
            }
            for key in &u.fade_ends {
                assert!(self.fades.remove(key).is_some(), "{key:?} ended twice");
            }
            for f in &u.fade_starts {
                let out = if f.split {
                    vec![(f.key, ALL_FACES_MASK)]
                } else {
                    let children = f.key.children().expect("a merged key has children");
                    children
                        .iter()
                        .filter(|c| self.drawn.contains_key(c))
                        .map(|c| (*c, 0))
                        .collect()
                };
                let changed = |k: &ChunkKey, v| u.visibility.contains(&(*k, v));
                assert!(out.iter().all(|(k, _)| changed(k, false)));
                assert!(f.split || changed(&f.key, true));
                assert!(
                    self.fades.insert(f.key, (f.split, out)).is_none(),
                    "the crossfade of {:?} was interrupted",
                    f.key
                );
                self.fades_started += 1;
            }
            for &(key, visible) in &u.visibility {
                if visible {
                    assert!(
                        self.ready.contains(&key),
                        "{key:?} shown before it is ready"
                    );
                    assert!(self.resident.contains(&key));
                    assert!(self.drawn.insert(key, 0).is_none(), "{key:?} shown twice");
                    assert!(
                        u.masks.iter().any(|m| m.0 == key),
                        "{key:?} shown without its mask"
                    );
                } else {
                    assert!(self.drawn.remove(&key).is_some(), "{key:?} hidden twice");
                }
            }
            for &(key, mask) in &u.masks {
                let m = self
                    .drawn
                    .get_mut(&key)
                    .expect("mask of a key that is not drawn");
                *m = mask;
            }
            for &key in &u.releases {
                assert!(!requested.contains(&key), "{key:?} requested and released");
                assert!(!self.drawn.contains_key(&key), "drawn key {key:?} released");
                assert!(
                    self.resident.remove(&key),
                    "{key:?} released but not resident"
                );
                self.ready.remove(&key);
                if let Some(qk) = self.queued.remove(&key) {
                    self.queue.remove(&qk);
                    if self.rng.next().is_multiple_of(2) {
                        self.late.push(key);
                    }
                }
            }
            if !self.drawn.is_empty() {
                self.ever_drawn = true;
            }
            for &(key, _) in u.visibility.iter().filter(|v| v.1) {
                assert!(self.ready.contains(&key) && self.resident.contains(&key));
            }

            let s = self.tree.stats();
            assert_eq!(s.drawn_per_level.iter().sum::<usize>(), self.drawn.len());
            if self.checks && self.step.is_multiple_of(self.check_every) {
                let mut replay: Vec<_> = self.drawn.iter().map(|(&k, &m)| (k, m)).collect();
                replay.sort_unstable();
                assert_eq!(
                    replay,
                    self.tree.drawn(),
                    "replayed deltas differ from the tree"
                );
                let mut per_level = vec![0; s.drawn_per_level.len()];
                for k in self.drawn.keys() {
                    per_level[usize::from(k.level)] += 1;
                }
                assert_eq!(per_level, s.drawn_per_level);
            }
            assert_eq!(s.resident, self.resident.len());
            assert_eq!(s.pending, self.resident.len() - self.ready.len());
            assert_eq!(s.failed_total, self.failed);
            assert!(s.nodes >= s.resident);
        }

        fn check_structure(&mut self, camera: DVec3) {
            let p = self.params;
            let top = p.levels - 1;
            if self.drawn.is_empty() {
                assert!(
                    !self.ever_drawn,
                    "the drawn set emptied after the first commit"
                );
                return;
            }

            // Exact partition: no drawn key has a drawn ancestor, and every in shell root is
            // covered by drawn descendants.
            let mut ancestors = HashSet::new();
            for &k in self.drawn.keys() {
                let mut a = k;
                while a.level < top {
                    a = a.parent();
                    assert!(!self.drawn.contains_key(&a), "{k:?} overlaps {a:?}");
                    if !ancestors.insert(a) {
                        break;
                    }
                }
            }
            // A key failing the tree's shell test is a hole by design, and so is a late child
            // of a split parent until it is ready (the region held no surface until the edit).
            fn late_child_pending(tree: &LodTree, k: ChunkKey) -> bool {
                tree.index.get(&k).is_some_and(|&s| {
                    let n = tree.node(s);
                    n.role == Role::Staged
                        && n.parent != NONE
                        && tree.node(n.parent).role == Role::Split
                })
            }
            fn covered(
                k: ChunkKey,
                tree: &LodTree,
                drawn: &HashMap<ChunkKey, u8>,
                ancestors: &HashSet<ChunkKey>,
            ) -> bool {
                drawn.contains_key(&k)
                    || !tree.intersects(k)
                    || late_child_pending(tree, k)
                    || (ancestors.contains(&k)
                        && k.children()
                            .is_some_and(|c| c.iter().all(|&c| covered(c, tree, drawn, ancestors))))
            }
            for &root in &self.roots {
                assert!(
                    covered(root, &self.tree, &self.drawn, &ancestors),
                    "hole under {root:?}"
                );
            }

            // Sampled points: half anywhere in the shell, half near the camera on log scales.
            let (inner, outer) = p.shell_m;
            for i in 0..self.sample_points {
                let point = if i % 2 == 0 {
                    self.rng.direction() * (inner + (outer - inner) * self.rng.unit())
                } else {
                    let near = camera.normalize_or(DVec3::Y) * camera.length().clamp(inner, outer);
                    let dist = 10f64.powf(self.rng.unit() * 4.5);
                    let q = near + self.rng.direction() * dist;
                    let r = q.length();
                    if (inner..=outer).contains(&r) {
                        q
                    } else {
                        q / r * (inner + (outer - inner) * self.rng.unit())
                    }
                };
                let hits = (0..p.levels)
                    .filter(|&l| self.drawn.contains_key(&containing(&p, point, l)))
                    .count();
                // The shell test is monotone (a key passing it has a parent passing it), so a
                // point whose level 0 key passes lies under no hole.
                if self.tree.intersects(containing(&p, point, 0)) {
                    assert_eq!(hits, 1, "point {point} covered {hits} times");
                } else {
                    assert!(hits <= 1, "point {point} covered {hits} times");
                }
            }

            // Everything drawn: the leaves and the outgoing chunks of the crossfades.
            let mut pieces = self.drawn.clone();
            for &(k, mask) in self.fades.values().flat_map(|f| &f.1) {
                assert!(
                    pieces.insert(k, mask).is_none(),
                    "{k:?} drawn twice in a crossfade"
                );
            }

            // 2:1 balance over faces, edges and corners.
            for &k in pieces.keys() {
                for o in NEIGHBOUR_OFFSETS {
                    let q = k.offset(o.x, o.y, o.z);
                    if q.level >= top {
                        continue;
                    }
                    let mut a = q.parent();
                    while a.level < top {
                        a = a.parent();
                        assert!(
                            !pieces.contains_key(&a),
                            "{k:?} touches {a:?}, two or more levels coarser"
                        );
                    }
                }
            }

            // Masks by brute force: a face bit is set when a drawn key one level finer lies
            // across that face, and every bit while finer chunks of a crossfade fill the key's
            // own box, so all coarse chunks on a face with a fine one end on the same full
            // resolution face.
            for (&k, &mask) in &pieces {
                let mut expected = 0;
                for face in Face::ALL {
                    let finer = k.neighbour(face).children().is_some_and(|c| {
                        c.iter().enumerate().any(|(i, c)| {
                            (i >> face.axis()) & 1 == usize::from(!face.is_high())
                                && pieces.contains_key(c)
                        })
                    });
                    // A crossfading neighbour draws all its transition cells, also towards a side
                    // without children (they lie outside the shell).
                    if finer || self.fades.contains_key(&k.neighbour(face)) {
                        expected |= face.bit();
                    }
                }
                if self.fades.contains_key(&k) {
                    expected = ALL_FACES_MASK;
                }
                assert_eq!(mask, expected, "mask of {k:?}");
                if self.drawn.contains_key(&k) {
                    assert_eq!(self.tree.mask(k), expected);
                    assert!(self.tree.is_drawn(k));
                }
            }
        }

        /// Steps at `camera` until the tree settles; returns the number of updates.
        fn settle(&mut self, camera: DVec3, max_updates: usize) -> usize {
            for n in 1..=max_updates {
                self.step(camera);
                if self.tree.is_settled() {
                    return n;
                }
            }
            panic!("not settled after {max_updates} updates");
        }
    }

    fn descent_dir() -> DVec3 {
        DVec3::new(0.36, 0.8, -0.48).normalize()
    }

    fn altitude(i: usize, steps: usize) -> f64 {
        100_000.0 * (2.0f64 / 100_000.0).powf(i as f64 / steps as f64)
    }

    fn describe(label: &str, tree: &LodTree) {
        let s = tree.stats();
        println!(
            "{label}: nodes {} resident {} drawn {} per level {:?}",
            s.nodes,
            s.resident,
            s.drawn_per_level.iter().sum::<usize>(),
            s.drawn_per_level
        );
    }

    fn run_descent(
        params: LodParams,
        surface_m: f64,
        steps: usize,
        check_every: u64,
        label: &str,
    ) -> u64 {
        let dir = descent_dir();
        let mut sim = Sim::new(params, true);
        sim.check_every = check_every;
        let mut first_drawn = None;
        for i in 0..=steps {
            sim.step(dir * (surface_m + altitude(i, steps)));
            if first_drawn.is_none() && sim.ever_drawn {
                first_drawn = Some(i);
            }
        }
        let roots_bound = 6 + sim.roots.len() / sim.throughput;
        assert!(
            first_drawn.is_some_and(|i| i < roots_bound),
            "roots took {first_drawn:?} updates"
        );
        let n = sim.settle(dir * (surface_m + 2.0), 400);
        describe(
            &format!("{label} surface (settled in {n} more updates)"),
            &sim.tree,
        );
        for i in (0..=steps).rev() {
            sim.step(dir * (surface_m + altitude(i, steps)));
        }
        let n = sim.settle(dir * (surface_m + 100_000.0), 400);
        describe(
            &format!("{label} 100 km (settled in {n} more updates)"),
            &sim.tree,
        );
        let s = sim.tree.stats();
        assert!(s.splits_total > 0 && s.merges_total > 0);
        assert_eq!(s.drawn_per_level[0], 0, "level 0 drawn from 100 km");
        assert_eq!(s.pending, 0);
        println!(
            "{label}: splits {} merges {} failed {} forced {}",
            s.splits_total, s.merges_total, s.failed_total, sim.tree.forced_total
        );
        sim.tree.forced_total
    }

    #[test]
    fn descent_from_100_km_partitions_the_shell_at_every_step() {
        let steps = if cfg!(debug_assertions) { 60 } else { 200 };
        run_descent(defaults_10km(), 10_000.0, steps, 1, "10 km");
    }

    #[test]
    fn descent_at_50_km_with_10_levels() {
        let steps = if cfg!(debug_assertions) { 40 } else { 200 };
        let check_every = if cfg!(debug_assertions) { 3 } else { 1 };
        run_descent(params_50km(), 50_000.0, steps, check_every, "50 km");
    }

    #[test]
    fn descent_at_parameter_range_ends_keeps_balance() {
        // The distance rule alone keeps 2:1 balance at a split when radius >= sqrt 3 and at a
        // merge when radius >= hysteresis + sqrt 3. Radius 2 with hysteresis 4 relies on refused
        // merges; radius 1 (below the supported range) relies on forced splits. Radius 16 runs on a 1 km planet with 4 m voxels so the brute force checks stay
        // quick (about 97,000 drawn keys at the 10 km defaults).
        let small = LodParams {
            base_voxel_size_m: 4.0,
            shell_m: (950.0, 1_050.0),
            ..defaults_10km()
        };
        for (radius, hysteresis, levels, base, surface_m) in [
            (2.0, 4.0, 6, defaults_10km(), 10_000.0),
            (2.0, 0.0, 8, defaults_10km(), 10_000.0),
            (1.0, 0.0, 8, defaults_10km(), 10_000.0),
            (16.0, 0.0, 4, small, 1_000.0),
            (16.0, 4.0, 5, small, 1_000.0),
        ] {
            let params = LodParams {
                radius_chunks: radius,
                hysteresis_chunks: hysteresis,
                levels,
                ..base
            };
            let forced = run_descent(
                params,
                surface_m,
                30,
                1,
                &format!("radius {radius} hysteresis {hysteresis} levels {levels}"),
            );
            if radius < 3f64.sqrt() {
                assert!(forced > 0, "balance never needed a forced split");
            }
        }
    }

    #[test]
    fn coverage_is_complete_when_settled_and_lags_after_a_jump() {
        let dir = descent_dir();
        let mut sim = Sim::new(defaults_10km(), false);
        sim.fail_one_in = u64::MAX;
        let camera = dir * 10_002.0;
        sim.settle(camera, 400);
        let forward = dir.any_orthonormal_vector();
        let settled = sim.tree.coverage(camera, forward, 2_000.0);
        assert!(settled.leaves > 0);
        assert_eq!(settled.coarse_leaves, 0);
        assert_eq!(settled.coarse_area_share, 0.0);
        let jumped = (dir * 10_000.0 + forward * 3_000.0).normalize() * 10_002.0;
        let lagging = sim.tree.coverage(jumped, forward, 2_000.0);
        assert!(lagging.coarse_leaves > 0);
        assert!(lagging.coarse_area_share > 0.0 && lagging.coarse_area_share <= 1.0);
    }

    /// A camera 300 m over a 10 km planet at 300 m/s with a job queue that completes 24 keys
    /// per update at 60 updates per second, re-ranking queued keys as the job system does: the
    /// mean share of the area ahead drawn coarser than wanted, and the most pending keys. A
    /// negative `lead_s` gives the tree no motion and no clock.
    fn fast_flight_lag(lead_s: f64, split_starts: usize) -> (f64, usize) {
        let dir = descent_dir();
        let east = dir.cross(DVec3::Y).normalize();
        let r = 10_300.0;
        let mut sim = Sim::new(defaults_10km(), false);
        sim.fail_one_in = u64::MAX;
        sim.throughput = 24;
        sim.max_latency = 6;
        sim.settle(dir * r, 2_000);
        let (dt, speed) = (1.0 / 60.0, 300.0);
        let (mut share, mut pending_max) = (0.0, 0);
        let steps = 600;
        for i in 0..steps {
            let angle = speed * dt * i as f64 / r;
            let p = dir * angle.cos() + east * angle.sin();
            let travel = east * angle.cos() - dir * angle.sin();
            sim.motion = LodMotion {
                velocity_m_s: travel * if lead_s < 0.0 { 0.0 } else { speed },
                forward: if lead_s < 0.0 { DVec3::ZERO } else { travel },
                lead_s,
                split_starts,
                time_s: if lead_s < 0.0 { 0.0 } else { dt * i as f64 },
                ..LodMotion::default()
            };
            sim.step(p * r);
            share += sim.tree.coverage(p * r, travel, 2_000.0).coarse_area_share;
            pending_max = pending_max.max(sim.tree.stats().pending);
        }
        (share / steps as f64, pending_max)
    }

    #[test]
    fn refining_ahead_keeps_up_with_a_fast_camera() {
        // A negative lead stands for the tree before M4.8: no motion and no deadline clock.
        let (before, before_pending) = fast_flight_lag(-1.0, MAX_SPLIT_STARTS_PER_UPDATE);
        let (ahead, ahead_pending) = fast_flight_lag(1.0, MAX_SPLIT_STARTS_PER_UPDATE);
        println!(
            "fast flight lag: before M4.8 {before:.4} ({before_pending} pending), with a 1 s lead \
             {ahead:.4} ({ahead_pending} pending)"
        );
        assert!(ahead < 0.9 * before, "lead {ahead} against {before}");
    }

    /// The same flight at both ends of the ranges of `WorldConfig::lod_lead_s` (0 to 4 s) and
    /// `lod_fade_s` (0 to 1 s): the structure holds at every step, no crossfade is interrupted
    /// (`Sim::apply`), every coarse chunk on a face with a fine one draws its transition cells
    /// and no two chunks two levels apart touch while either is still drawn (`check_structure`).
    #[test]
    fn level_changes_stay_seamless_at_both_ends_of_the_lead_and_fade_ranges() {
        let dir = descent_dir();
        let east = dir.cross(DVec3::Y).normalize();
        let steps = if cfg!(debug_assertions) { 90 } else { 400 };
        for lead_s in [0.0, 0.5, 4.0] {
            for fade_s in [0.0, 0.3, 1.0] {
                let r = 10_120.0;
                let mut sim = Sim::new(defaults_10km(), false);
                sim.fail_one_in = u64::MAX;
                sim.throughput = 200;
                sim.sample_points = 40;
                sim.check_every = 3;
                sim.settle(dir * r, 2_000);
                sim.checks = true;
                let (dt, speed) = (1.0 / 60.0, 300.0);
                let mut p = dir;
                for i in 0..steps {
                    // Out, then back over ground just refined, so merges meet fresh splits.
                    let heading = if i < steps * 2 / 3 { 1.0 } else { -1.0 };
                    let travel = east * heading;
                    p = (p + travel * (speed * dt / r)).normalize();
                    sim.motion = LodMotion {
                        velocity_m_s: travel * speed,
                        forward: travel,
                        lead_s,
                        time_s: dt * f64::from(i),
                        fade_s,
                        ..LodMotion::default()
                    };
                    sim.step(p * r);
                }
                assert_eq!(
                    sim.fades_started > 0,
                    fade_s > 0.0,
                    "{lead_s} s, {fade_s} s"
                );
                // At rest every crossfade ends and the tree settles with the plain masks.
                sim.motion.velocity_m_s = DVec3::ZERO;
                for _ in 0..4_000 {
                    sim.motion.time_s += dt;
                    sim.step(p * r);
                    if sim.tree.is_settled() {
                        break;
                    }
                }
                assert!(sim.tree.is_settled(), "{lead_s} s, {fade_s} s");
                assert!(sim.fades.is_empty());
                assert_eq!(sim.tree.stats().fading, 0);
            }
        }
    }

    /// A camera that turns back in the middle of a crossfade: the region finishes it before it
    /// changes again, and a level change outside the view cone swaps without one.
    #[test]
    fn a_crossfade_runs_its_full_time_and_only_in_view() {
        let dir = descent_dir();
        let (near, far) = (dir * 10_002.0, dir * 10_600.0);
        let fade_s = 0.3;
        let mut sim = Sim::new(defaults_10km(), true);
        sim.fail_one_in = u64::MAX;
        sim.settle(far, 2_000);
        sim.motion.fade_s = fade_s;
        let mut started: HashMap<ChunkKey, f64> = HashMap::new();
        let mut ended = 0;
        for i in 0..900 {
            // Down and up again every five frames, much faster than the fade.
            let camera = if (i / 5) % 2 == 0 { near } else { far };
            sim.motion.time_s = f64::from(i) / 60.0;
            let u = sim.step(camera);
            for key in &u.fade_ends {
                let lasted = sim.motion.time_s - started.remove(key).expect("a started crossfade");
                assert!(
                    (fade_s - 1.0e-9..fade_s + 1.5 / 60.0).contains(&lasted),
                    "{key:?} faded for {lasted} s"
                );
                ended += 1;
            }
            for f in &u.fade_starts {
                started.insert(f.key, sim.motion.time_s);
            }
        }
        assert!(ended > 50, "{ended} crossfades");

        // Looking straight away from the ground nothing below is in view.
        let mut sim = Sim::new(defaults_10km(), true);
        sim.fail_one_in = u64::MAX;
        sim.settle(far, 2_000);
        sim.motion = LodMotion {
            forward: dir,
            fade_s,
            view_cos_half_angle: 0.9,
            ..LodMotion::default()
        };
        let camera = dir * 10_400.0;
        for i in 0..200 {
            sim.motion.time_s = f64::from(i) / 60.0;
            sim.step(camera);
        }
        let splits = sim.tree.stats().splits_total;
        assert!(splits > 0 && sim.fades_started * 10 < splits as usize);
    }

    #[test]
    fn a_resting_camera_ranks_as_before_and_a_moving_one_ranks_ahead_first() {
        let params = defaults_10km();
        let dir = descent_dir();
        let camera = dir * 10_002.0;
        let mut tree = LodTree::new(params);
        tree.camera_m = camera;
        let key = containing(&params, camera, 2);
        let rest = tree.priority(key, false, false);
        let rank = f64::from(tree.top_level - key.level);
        let deadline = rank * LEVEL_S + tree.distance_extents(key) * DISTANCE_S_PER_EXTENT;
        assert_eq!(rest.0, 1 + (deadline * DEADLINE_STEPS_PER_S) as u32);
        let coarser = containing(&params, camera, 3);
        assert!(tree.priority(coarser, false, false) < rest, "coarse first");
        // Two keys 3 km ahead of and behind a camera moving at 300 m/s.
        let east = dir.cross(DVec3::Y).normalize();
        let ahead = containing(&params, camera + east * 3_000.0, 2);
        let behind = containing(&params, camera - east * 3_000.0, 2);
        tree.camera_m = camera;
        tree.motion = LodMotion {
            velocity_m_s: east * 300.0,
            forward: east,
            lead_s: 1.0,
            time_s: 10.0,
            ..LodMotion::default()
        };
        let (pa, pb) = (
            tree.priority(ahead, false, false),
            tree.priority(behind, false, false),
        );
        assert!(pa < pb, "ahead {pa:?} behind {pb:?}");
        assert!(tree.time_until_needed_s(ahead) > 0.0);
        assert!(
            tree.priority(behind, false, true) < pb,
            "urgent keys go first"
        );
        assert!(rerank(pa.0, pb.0));
        assert!(!rerank(pa.0, pa.0 + 1));
    }

    #[test]
    fn nothing_is_drawn_until_every_root_is_ready() {
        let params = defaults_10km();
        let mut tree = LodTree::new(params);
        let u = tree.update(DVec3::new(0.0, 110_000.0, 0.0));
        let roots = top_keys_in_shell(&params);
        assert_eq!(u.requests.len(), roots.len());
        assert!(u.visibility.is_empty());
        for r in &u.requests[1..] {
            tree.mark_ready(r.key);
        }
        assert!(tree.update(DVec3::new(0.0, 110_000.0, 0.0)).is_empty());
        assert!(tree.drawn().is_empty());
        tree.mark_failed(u.requests[0].key);
        let u2 = tree.update(DVec3::new(0.0, 110_000.0, 0.0));
        assert_eq!(u2.visibility.len(), roots.len());
        assert_eq!(u2.masks.len(), roots.len());
        assert!(u2.masks.iter().all(|m| m.1 == 0));
        assert_eq!(tree.stats().failed_total, 1);
        assert_eq!(tree.drawn().len(), roots.len());
    }

    #[test]
    fn unknown_and_repeated_results_are_ignored() {
        let mut tree = LodTree::new(defaults_10km());
        let before = tree.stats();
        tree.mark_ready(ChunkKey::at_level(3, 1, 2, 3));
        tree.mark_failed(ChunkKey::new(0, 0, 0));
        assert_eq!(tree.stats(), before);
        let u = tree.update(DVec3::new(0.0, 20_000.0, 0.0));
        let key = u.requests[0].key;
        tree.mark_ready(key);
        let pending = tree.stats().pending;
        tree.mark_ready(key);
        tree.mark_failed(key);
        assert_eq!(tree.stats().pending, pending);
        assert_eq!(tree.stats().failed_total, 0);
    }

    fn surface_sim(params: LodParams, surface: DVec3) -> Sim {
        let mut sim = Sim::new(params, true);
        sim.settle(surface, 600);
        sim
    }

    #[test]
    fn wobbling_camera_does_not_oscillate() {
        let dir = descent_dir();
        let tangent = dir.cross(DVec3::Y).normalize();
        let surface = dir * 10_002.0;
        let mut sim = surface_sim(defaults_10km(), surface);
        sim.sample_points = 100;
        sim.check_every = 5;
        // 40 m peak to peak, under the 64 m hysteresis band of level 1.
        let cycle = 16;
        let mut counts = Vec::new();
        for c in 0..6 {
            for i in 0..cycle {
                let phase = std::f64::consts::TAU * i as f64 / cycle as f64;
                let p = surface + tangent * 20.0 * phase.sin();
                sim.step(p.normalize() * 10_002.0);
            }
            let s = sim.tree.stats();
            counts.push((c, s.splits_total, s.merges_total));
        }
        println!("wobble (cycle, splits, merges): {counts:?}");
        assert_eq!(counts[1].1, counts[5].1, "splits keep happening");
        assert_eq!(counts[1].2, counts[5].2, "merges keep happening");

        // A radial wobble of 400 m around 4.1 km altitude crosses split radii of levels 5 and 6.
        let mut radial = Vec::new();
        for c in 0..6 {
            for i in 0..cycle {
                let phase = std::f64::consts::TAU * i as f64 / cycle as f64;
                sim.step(dir * (10_000.0 + 4_100.0 + 200.0 * phase.sin()));
            }
            let s = sim.tree.stats();
            radial.push((c, s.splits_total, s.merges_total));
        }
        println!("radial wobble (cycle, splits, merges): {radial:?}");
        assert_eq!(radial[2].1, radial[5].1, "splits keep happening");
        assert_eq!(radial[2].2, radial[5].2, "merges keep happening");
    }

    #[test]
    fn teleport_to_the_far_side_settles_with_coverage_intact() {
        let dir = descent_dir();
        let mut sim = surface_sim(defaults_10km(), dir * 10_002.0);
        sim.sample_points = 100;
        let n = sim.settle(-dir * 10_002.0, 300);
        describe(&format!("teleport settled in {n} updates"), &sim.tree);
        let s = sim.tree.stats();
        let near = sim
            .tree
            .drawn()
            .iter()
            .filter(|(k, _)| k.level == 0)
            .all(|(k, _)| k.origin_m(1.0).dot(dir) < 0.0);
        assert!(near, "level 0 chunks left on the old side");
        assert!(s.drawn_per_level[0] > 0);
    }

    #[test]
    fn identical_runs_give_identical_updates() {
        let run = || {
            let mut sim = Sim::new(defaults_10km(), false);
            let dir = descent_dir();
            let mut log = Vec::new();
            for i in 0..=80 {
                log.push(sim.step(dir * (10_000.0 + altitude(i, 80))));
            }
            for _ in 0..40 {
                log.push(sim.step(-dir * 10_002.0));
            }
            log
        };
        assert!(run() == run());
    }

    /// The scan that skips the nodes asleep (`LodTree::wake_m`) gives the updates of a scan of
    /// every node: through a descent, a turn in place, a teleport and a flight with a lead.
    #[test]
    fn sleeping_nodes_change_no_update() {
        let run = |all_awake: bool| {
            let mut sim = Sim::new(defaults_10km(), false);
            let dir = descent_dir();
            let east = dir.cross(DVec3::Y).normalize();
            let mut log = Vec::new();
            let mut step = |sim: &mut Sim, p: DVec3| {
                if all_awake {
                    sim.tree.wake_m.fill(0.0);
                }
                log.push(sim.step(p));
            };
            for i in 0..=60 {
                step(&mut sim, dir * (10_000.0 + altitude(i, 60)));
            }
            for i in 0..200 {
                sim.motion = LodMotion {
                    velocity_m_s: east * 300.0,
                    forward: east,
                    lead_s: 0.5,
                    time_s: f64::from(i) / 60.0,
                    fade_s: 0.2,
                    ..LodMotion::default()
                };
                step(&mut sim, dir * 10_100.0 + east * (5.0 * f64::from(i)));
            }
            sim.motion = LodMotion {
                time_s: 10.0,
                forward: -east,
                ..LodMotion::default()
            };
            for _ in 0..60 {
                step(&mut sim, -dir * 10_002.0);
            }
            log
        };
        let (skipped, all) = (run(false), run(true));
        for (i, (a, b)) in skipped.iter().zip(&all).enumerate() {
            assert!(a == b, "update {i} differs");
        }
    }

    /// A shell test that excludes keys lying wholly more than 40 m under the 10 km surface (like
    /// the atlas bounds), then an edit 100 m down under the camera: the included keys are adopted
    /// by their split parents, the edit's level 0 key is drawn and the tree stays exact.
    #[test]
    fn included_keys_are_adopted_under_split_parents() {
        let params = defaults_10km();
        let deep = |key: ChunkKey| {
            let (min, max) = key.bounds_m(1.0);
            min.abs().max(max.abs()).length() >= 9_960.0
        };
        let tree = LodTree::with_shell_test(params, Arc::new(deep));
        let mut sim = Sim::with_tree(tree, true);
        sim.check_every = 1;
        let dir = descent_dir();
        let camera = dir * 10_002.0;
        sim.settle(camera, 400);
        let target = dir * 9_900.0;
        let keys: Vec<ChunkKey> = (0..params.levels)
            .map(|l| containing(&params, target, l))
            .collect();
        assert!(!sim.tree.intersects(keys[0]) && !sim.tree.is_drawn(keys[0]));
        let before = sim.tree.stats().nodes;
        sim.tree.include(&keys[..1]);
        assert!(keys.iter().all(|&k| sim.tree.is_included(k)));
        let n = sim.settle(camera, 400);
        assert!(sim.tree.is_drawn(keys[0]), "the edited key is not drawn");
        println!(
            "settled {n} updates after the include, nodes {before} to {}",
            sim.tree.stats().nodes
        );
        // Away and back: the merge drops the late children, the next split takes them again.
        sim.settle(dir * 60_000.0, 400);
        assert!(!sim.tree.is_drawn(keys[0]));
        sim.settle(camera, 400);
        assert!(sim.tree.is_drawn(keys[0]));
    }

    /// Update time at the design defaults; meaningful with `cargo test --release`.
    #[test]
    fn update_time_at_the_defaults() {
        measure_update_time(defaults_10km(), 10_000.0, "10 km");
    }

    /// Update time of the 50 km, 0.5 m run.
    #[test]
    fn update_time_at_50_km() {
        measure_update_time(params_50km(), 50_000.0, "50 km");
    }

    fn measure_update_time(params: LodParams, radius_m: f64, label: &str) {
        let r = radius_m + 2.0;
        let dir = descent_dir();
        let tangent = dir.cross(DVec3::Y).normalize();
        let mut sim = Sim::new(params, false);
        let quick = cfg!(debug_assertions);
        let steps = if quick { 60 } else { 300 };
        for i in 0..=steps {
            sim.step(dir * (radius_m + altitude(i, steps)));
        }
        sim.settle(dir * r, 600);
        let descent: Vec<f64> = std::mem::take(&mut sim.update_ms);
        for _ in 0..if quick { 10 } else { 120 } {
            sim.step(dir * r);
        }
        let standing: Vec<f64> = std::mem::take(&mut sim.update_ms);
        // 100 m/s at 60 updates per second along the surface.
        for i in 0..if quick { 60 } else { 1200 } {
            let p = dir * r + tangent * (i as f64 * 100.0 / 60.0);
            sim.step(p.normalize() * r);
        }
        let walking: Vec<f64> = std::mem::take(&mut sim.update_ms);
        sim.settle(-dir * r, 600);
        let teleport: Vec<f64> = std::mem::take(&mut sim.update_ms);
        let summary = |v: &[f64]| {
            let mut sorted = v.to_vec();
            sorted.sort_by(f64::total_cmp);
            let at = |q: f64| sorted[((sorted.len() - 1) as f64 * q).round() as usize];
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            (mean, at(0.5), at(0.99), at(1.0))
        };
        let build = if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        };
        for (phase, v) in [
            ("descent", &descent),
            ("standing", &standing),
            ("walking 100 m/s", &walking),
            ("teleport", &teleport),
        ] {
            let (mean, median, p99, max) = summary(v);
            println!(
                "LOD update {build} {label} {phase} ({} updates): mean {mean:.4} median {median:.4} \
                 p99 {p99:.4} max {max:.4} ms",
                v.len()
            );
        }
        describe(&format!("{label} after teleport"), &sim.tree);
        // Medians, because other processes preempting the test show up as rare spikes.
        if !cfg!(debug_assertions) {
            assert!(summary(&standing).1 < 0.5);
            assert!(summary(&walking).1 < 0.5);
            assert!(summary(&descent).1 < 0.5);
        }
    }
}
