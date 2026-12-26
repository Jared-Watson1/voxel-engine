//! The edit log and edit batches of the planet world.
//!
//! [`EditLog`] keeps every brush of the session in order and indexes each one by the chunk keys
//! whose generate or mesh job reads a sample it can change, so a job replays only its own brushes
//! instead of the whole log (D16, D20, D22).
//!
//! [`EditBatches`] holds the remeshes one edit causes until every chunk it regenerates has a
//! result, so the fine and coarse meshes of an edit appear in the same frame and no seam opens
//! between levels while they upload (rule 6).
//!
//! [`apply_brush_along_view`] is where an edit of the player or of `--edit-test` starts.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use glam::DVec3;
use vx_core::{WorldConfig, WorldPos};
use vx_voxel::{Brush, BrushOp, BrushShape, ChunkKey, Face};

use super::PlanetScene;
use crate::control::camera::FlyCamera;

/// Brush radius in voxels at startup, and the range the keys move it in.
pub const BRUSH_RADIUS_VOXELS: f64 = 3.0;
pub const BRUSH_RADIUS_MIN_VOXELS: f64 = 1.0;
pub const BRUSH_RADIUS_MAX_VOXELS: f64 = 16.0;
/// Reach of the brush pick ray in chunk extents.
pub const BRUSH_REACH_CHUNKS: f64 = 8.0;

/// Picks the surface along the view direction, applies the brush there and returns the number of
/// chunks it changes. A dig is centred on the hit; a place is pulled back by half a radius so the
/// blob sits on the surface. `side_offset_radii` shifts the centre along the camera's right axis
/// in brush radii.
pub fn apply_brush_along_view(
    scene: &mut PlanetScene,
    camera: &FlyCamera,
    op: BrushOp,
    radius_voxels: f64,
    side_offset_radii: f64,
) -> usize {
    let config = *scene.config();
    let direction = camera.orientation() * DVec3::NEG_Z;
    let right = camera.orientation() * DVec3::X;
    let reach = BRUSH_REACH_CHUNKS * config.chunk_extent_m();
    let Some(hit) = scene.raycast(camera.position, direction, reach) else {
        return 0;
    };
    let radius_m = radius_voxels * config.voxel_size_m;
    let centre = match op {
        BrushOp::Dig => hit,
        BrushOp::Place(_) => hit - direction * (0.5 * radius_m),
    } + right * (side_offset_radii * radius_m);
    let brush = Brush {
        shape: BrushShape::Sphere {
            centre: WorldPos::body_fixed(centre),
            radius_m,
        },
        op,
    };
    scene.apply_brush(&brush)
}

#[derive(Default)]
pub struct EditLog {
    brushes: Vec<Brush>,
    /// Indices into `brushes`, ascending, so a job applies its brushes in log order.
    by_key: HashMap<ChunkKey, Vec<u32>>,
    highest_m: f64,
}

impl EditLog {
    pub fn len(&self) -> usize {
        self.brushes.len()
    }

    /// The brushes from the `seen`th on.
    pub fn since(&self, seen: usize) -> &[Brush] {
        self.brushes.get(seen..).unwrap_or_default()
    }

    /// Appends the brush and returns every key at levels `0..config.lod_levels` whose stored
    /// block it can change, plus the coarse keys whose transition slabs read those samples (a
    /// slab sample of key `K` lies in the stored block of a child of `K` or of a child of a face
    /// neighbour of `K`, D22), sorted and without duplicates.
    pub fn push(&mut self, brush: Brush, config: &WorldConfig) -> Vec<ChunkKey> {
        let index = u32::try_from(self.brushes.len()).expect("fewer than 2^32 edits a session");
        self.brushes.push(brush);
        if matches!(brush.op, BrushOp::Place(_)) {
            self.highest_m = self.highest_m.max(farthest_m(&brush.shape));
        }
        let mut keys = Vec::new();
        for level in 0..config.lod_levels as u8 {
            for key in brush.affected_chunks_at(config, level) {
                keys.push(key);
                let parent = key.parent();
                keys.push(parent);
                keys.extend(Face::ALL.map(|face| parent.neighbour(face)));
            }
        }
        keys.sort();
        keys.dedup();
        for &key in &keys {
            self.by_key.entry(key).or_default().push(index);
        }
        keys
    }

    /// No ground was placed further than this from the planet's centre; 0 before the first.
    pub fn highest_m(&self) -> f64 {
        self.highest_m
    }

    /// Whether any brush reaches `key`'s chunk or its transition slabs.
    pub fn reaches(&self, key: ChunkKey) -> bool {
        self.by_key.contains_key(&key)
    }

    /// The brushes that reach `key`'s chunk or its transition slabs, in log order.
    pub fn for_key(&self, key: ChunkKey) -> Arc<[Brush]> {
        self.by_key.get(&key).map_or_else(
            || Arc::from([]),
            |indices| indices.iter().map(|&i| self.brushes[i as usize]).collect(),
        )
    }
}

/// Distance of a shape's farthest point from the origin.
fn farthest_m(shape: &BrushShape) -> f64 {
    match shape {
        BrushShape::Sphere { centre, radius_m } => centre.m.length() + radius_m,
        BrushShape::Box { min, max } => min.m.abs().max(max.m.abs()).length(),
    }
}

/// Batches of held results keyed by the chunk keys being regenerated.
pub struct EditBatches<T> {
    next_id: u64,
    /// Every key of every open batch, waiting or already held.
    of_key: HashMap<ChunkKey, u64>,
    batches: BTreeMap<u64, Batch<T>>,
}

struct Batch<T> {
    members: HashSet<ChunkKey>,
    waiting: HashSet<ChunkKey>,
    held: Vec<T>,
    opened_frame: u64,
}

impl<T> Default for EditBatches<T> {
    fn default() -> Self {
        Self {
            next_id: 0,
            of_key: HashMap::new(),
            batches: BTreeMap::new(),
        }
    }
}

impl<T> EditBatches<T> {
    /// Opens a batch waiting for `keys`. A key already in an open batch, waiting or held (a
    /// second edit reaching the same chunks before the first landed), merges that batch into the
    /// new one with its held results and its age, so overlapping edits land together: releasing
    /// the first batch alone would show its other keys edited beside the stale old mesh of the
    /// shared key.
    pub fn open(&mut self, keys: &[ChunkKey], frame: u64) {
        if keys.is_empty() {
            return;
        }
        let id = self.next_id;
        self.next_id += 1;
        let mut batch = Batch {
            members: HashSet::new(),
            waiting: HashSet::new(),
            held: Vec::new(),
            opened_frame: frame,
        };
        for key in keys {
            let Some(&old_id) = self.of_key.get(key) else {
                continue;
            };
            let Some(old) = self.batches.remove(&old_id) else {
                continue;
            };
            for &member in &old.members {
                self.of_key.insert(member, id);
            }
            batch.members.extend(old.members);
            batch.waiting.extend(old.waiting);
            batch.held.extend(old.held);
            batch.opened_frame = batch.opened_frame.min(old.opened_frame);
        }
        for &key in keys {
            self.of_key.insert(key, id);
            batch.members.insert(key);
            batch.waiting.insert(key);
        }
        self.batches.insert(id, batch);
    }

    /// Holds `item` when `key` belongs to an open batch and returns `None`; otherwise hands it
    /// back.
    pub fn arrive(&mut self, key: ChunkKey, item: T) -> Option<T> {
        let Some(&id) = self.of_key.get(&key) else {
            return Some(item);
        };
        let batch = self
            .batches
            .get_mut(&id)
            .expect("every key in of_key names an open batch");
        batch.waiting.remove(&key);
        batch.held.push(item);
        None
    }

    /// Stops waiting for `key` (released by the octree, so no result will come; a result already
    /// held for it is dropped at upload as the key is gone).
    pub fn forget(&mut self, key: ChunkKey) {
        if let Some(id) = self.of_key.remove(&key)
            && let Some(batch) = self.batches.get_mut(&id)
        {
            batch.members.remove(&key);
            batch.waiting.remove(&key);
        }
    }

    /// Moves the held results of every complete batch, and of every batch open for at least
    /// `max_frames` (the fallback that bounds how long an edit can stay invisible), into `out`.
    pub fn release(&mut self, frame: u64, max_frames: u64, out: &mut Vec<T>) {
        let due: Vec<u64> = self
            .batches
            .iter()
            .filter(|(_, b)| b.waiting.is_empty() || frame >= b.opened_frame + max_frames)
            .map(|(&id, _)| id)
            .collect();
        for id in due {
            let batch = self.batches.remove(&id).expect("id taken from the map");
            for key in &batch.members {
                self.of_key.remove(key);
            }
            out.extend(batch.held);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.batches.is_empty()
    }

    pub fn held(&self) -> usize {
        self.batches.values().map(|b| b.held.len()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;
    use vx_core::WorldPos;
    use vx_voxel::{BrushOp, BrushShape, Chunk, Material, Voxel, transition_slab};

    fn sphere(centre: DVec3, radius_m: f64, op: BrushOp) -> Brush {
        Brush {
            shape: BrushShape::Sphere {
                centre: WorldPos::body_fixed(centre),
                radius_m,
            },
            op,
        }
    }

    /// Overlapping digs and places in a few chunks, so the replay order matters.
    fn brushes() -> Vec<Brush> {
        let base = DVec3::new(10_012.0, 37.0, -61.0);
        let mut state = 0x9e37_79b9_u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            f64::from(state) / f64::from(u32::MAX)
        };
        (0..12)
            .map(|i| {
                let offset = DVec3::new(next(), next(), next()) * 48.0 - 24.0;
                let op = if i % 3 == 2 {
                    BrushOp::Place(Material::ROCK)
                } else {
                    BrushOp::Dig
                };
                sphere(base + offset, 2.0 + 6.0 * next(), op)
            })
            .collect()
    }

    /// Every key at levels 0 to 3 within one chunk of a brush centre, so keys the brushes miss
    /// are checked as well as the ones they reach.
    fn candidate_keys(brushes: &[Brush], config: &WorldConfig) -> Vec<ChunkKey> {
        let mut keys = Vec::new();
        for brush in brushes {
            let BrushShape::Sphere { centre, .. } = brush.shape else {
                continue;
            };
            for level in 0..4 {
                let key = ChunkKey::containing_at(centre, level, config);
                for z in -1..=1 {
                    for y in -1..=1 {
                        for x in -1..=1 {
                            keys.push(key.offset(x, y, z));
                        }
                    }
                }
            }
        }
        keys.sort();
        keys.dedup();
        keys
    }

    #[test]
    fn replaying_the_indexed_brushes_matches_replaying_the_whole_log() {
        let config = WorldConfig::default();
        let brushes = brushes();
        let mut log = EditLog::default();
        for brush in &brushes {
            log.push(*brush, &config);
        }
        let rock = Voxel::solid(Material::ROCK);
        let mut reached = 0;
        for key in candidate_keys(&brushes, &config) {
            let own = log.for_key(key);
            let mut full = Chunk::new(key, config.voxel_size_m);
            full.samples_mut().fill(rock);
            let mut indexed = full.clone();
            let mut changed = false;
            for brush in &brushes {
                changed |= brush.apply(&mut full);
            }
            for brush in own.iter() {
                brush.apply(&mut indexed);
            }
            assert!(full.samples() == indexed.samples(), "chunk {key:?} differs");
            for face in Face::ALL {
                let Some(mut full_slab) = transition_slab(key, face, config.voxel_size_m) else {
                    continue;
                };
                full_slab.voxels_mut().fill(rock);
                let mut indexed_slab = full_slab.clone();
                for brush in &brushes {
                    changed |= brush.apply_block(&mut full_slab);
                }
                for brush in own.iter() {
                    brush.apply_block(&mut indexed_slab);
                }
                assert!(
                    full_slab.voxels() == indexed_slab.voxels(),
                    "slab {face:?} of {key:?} differs"
                );
            }
            reached += usize::from(changed);
        }
        assert!(reached > 20, "the brushes change only {reached} keys");
    }

    #[test]
    fn push_returns_exactly_the_indexed_keys() {
        let config = WorldConfig::default();
        let mut log = EditLog::default();
        let brush = sphere(DVec3::new(10_000.5, 3.0, 2.0), 4.0, BrushOp::Dig);
        let keys = log.push(brush, &config);
        assert!(keys.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(keys.len(), log.by_key.len());
        assert!(keys.iter().all(|k| log.for_key(*k).len() == 1));
        assert!(log.for_key(ChunkKey::at_level(0, 0, 0, 0)).is_empty());
        assert!(keys.iter().any(|k| k.level == config.lod_levels as u8 - 1));
    }

    fn key(x: i32) -> ChunkKey {
        ChunkKey::at_level(0, x, 0, 0)
    }

    #[test]
    fn a_batch_releases_only_when_every_key_has_arrived() {
        let mut batches = EditBatches::default();
        batches.open(&[key(1), key(2)], 0);
        assert_eq!(batches.arrive(key(3), 30), Some(30));
        assert_eq!(batches.arrive(key(1), 10), None);
        let mut out = Vec::new();
        batches.release(1, 60, &mut out);
        assert!(out.is_empty());
        assert_eq!(batches.arrive(key(2), 20), None);
        batches.release(2, 60, &mut out);
        assert_eq!(out, vec![10, 20]);
        assert!(batches.is_empty());
        assert_eq!(batches.arrive(key(1), 11), Some(11));
    }

    #[test]
    fn an_overlapping_edit_merges_the_open_batch() {
        let mut batches = EditBatches::default();
        batches.open(&[key(1), key(2)], 5);
        assert_eq!(batches.arrive(key(1), 10), None);
        batches.open(&[key(2), key(3)], 8);
        // Merged through key 2, still waiting: the earlier result for key 1 waits too.
        assert_eq!(batches.arrive(key(2), 20), None);
        let mut out = Vec::new();
        batches.release(9, 60, &mut out);
        assert!(out.is_empty());
        assert_eq!(batches.arrive(key(3), 30), None);
        batches.release(10, 60, &mut out);
        assert_eq!(out, vec![10, 20, 30]);
        // The merged batch kept the first batch's age.
        batches.open(&[key(4)], 5);
        batches.open(&[key(4), key(5)], 50);
        batches.release(65, 60, &mut out);
        assert!(batches.is_empty());
    }

    #[test]
    fn an_edit_reaching_a_key_whose_result_is_held_merges_the_batch() {
        let mut batches = EditBatches::default();
        batches.open(&[key(1), key(2)], 0);
        assert_eq!(batches.arrive(key(1), 10), None);
        // A second edit regenerates key 1 after its first result arrived.
        batches.open(&[key(1), key(3)], 1);
        assert_eq!(batches.arrive(key(2), 20), None);
        let mut out = Vec::new();
        batches.release(2, 60, &mut out);
        assert!(out.is_empty(), "key 2 must not land beside the stale key 1");
        assert_eq!(batches.arrive(key(1), 11), None);
        batches.release(3, 60, &mut out);
        assert!(out.is_empty());
        assert_eq!(batches.arrive(key(3), 30), None);
        batches.release(4, 60, &mut out);
        assert_eq!(out, vec![10, 20, 11, 30]);
        assert!(batches.is_empty());
        assert_eq!(batches.arrive(key(1), 12), Some(12));
    }

    #[test]
    fn a_released_key_or_a_timeout_never_holds_a_batch_forever() {
        let mut batches = EditBatches::default();
        batches.open(&[key(1), key(2)], 0);
        assert_eq!(batches.arrive(key(1), 10), None);
        batches.forget(key(2));
        let mut out = Vec::new();
        batches.release(1, 60, &mut out);
        assert_eq!(out, vec![10]);

        batches.open(&[key(1), key(2)], 100);
        assert_eq!(batches.arrive(key(2), 20), None);
        batches.release(159, 60, &mut out);
        assert_eq!(out, vec![10]);
        batches.release(160, 60, &mut out);
        assert_eq!(out, vec![10, 20]);
        assert!(batches.is_empty());
        // The timed out key no longer waits: a late result passes through.
        assert_eq!(batches.arrive(key(1), 11), Some(11));
        assert_eq!(batches.held(), 0);
    }
}
