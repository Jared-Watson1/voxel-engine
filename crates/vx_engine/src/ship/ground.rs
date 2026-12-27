//! The ground under the ships (D87): a triangle mesh per level 0 chunk, made by a job from the
//! same generation, edits and mesher as the drawn chunk, along the way of the next seconds.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};

use glam::{DVec3, Vec3};
use vx_core::{CancelToken, PlanetParams, Priority};
use vx_physics::{Ground, GroundKey, Physics};
use vx_voxel::{Brush, Chunk, ChunkKey, PackedMesh, mesh_chunk};
use vx_worldgen::PlanetSampler;

use super::around::Terrain;
use crate::control::player::STEP_S;
use crate::scene::world::STAGE_SHIP_GROUND;

/// Ground is wanted this far around a ship's sphere and this far ahead on its way.
const MARGIN_M: f64 = 4.0;
const AHEAD_S: f64 = 3.0;
/// At most this many patches with a surface are wanted at once around the ships and on their way.
/// The patches in the ships' own spheres come on top, since a ship is held without them: a sphere
/// of radius r reaches into at most `(2 r / chunk + 2)^3` chunks, so the number of ships bounds
/// the memory.
const MOST_AHEAD: usize = 64;
/// At most this many places are looked at along the way of a fast ship.
const MOST_LOOKS: f64 = 96.0;
/// At most this many chunks are looked at for the first time in one step, the most urgent first,
/// and in [`START_STEPS`] times as many in one look ahead; the next look goes on, so the ships' own
/// spheres fill up whatever their number.
const MOST_NEW: usize = 16;
/// Largest gain of a canyon's depth on a light world, `GRAVITY_CAP` of the canyons in
/// `vx_worldgen`.
const CANYON_GRAVITY_CAP: f64 = 2.0;
/// Over the sum in [`sky_m`], for the landmarks that the atlas does not hold in full.
const SKY_MARGIN_M: f64 = 250.0;
/// Chunks of this level are asked for edits up there.
const EDITS_LEVEL: u8 = 5;
/// Steps from one look ahead to the next. A look takes them all, so that no step has the whole of
/// it to do: in the first ones the chunks are gathered, in the last [`START_STEPS`] they are
/// started. What is wanted when depends on the count of steps alone (rule 8).
const LOOK_EVERY_STEPS: u64 = 8;
const START_STEPS: u64 = 4;
const GATHER_STEPS: u64 = LOOK_EVERY_STEPS - START_STEPS;
/// Steps after which a patch that nobody wants any more is dropped.
const KEEP_STEPS: u64 = (5.0 / STEP_S) as u64;

/// Of a patch needed in `when_s`, up to [`AHEAD_S`].
fn patch_priority(when_s: f64) -> Priority {
    Priority::streaming((4.0 * when_s) as u64)
}

/// Of the tiles that the flight computers will measure, after every patch: a ship is held without
/// a patch, while a missing tile only costs time. One more than [`patch_priority`] at [`AHEAD_S`].
pub(super) const TILES_PRIORITY: Priority = Priority((4.0 * AHEAD_S) as u32 + 2);

/// A ship as its ground sees it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Place {
    /// The sphere around the ship.
    pub centre_m: DVec3,
    pub radius_m: f64,
    pub velocity_m_s: DVec3,
    pub asleep: bool,
    /// Whether it needs ground; a sleeping ship far from the player does not.
    pub wanted: bool,
}

impl Place {
    /// Whether the ship reaches into the chunk of `key`.
    pub fn touches(&self, key: ChunkKey, terrain: &Terrain) -> bool {
        let (low, high) = key.bounds_m(terrain.config.voxel_size_m);
        let c = self.centre_m;
        c.distance(c.clamp(low, high)) <= self.radius_m
    }

    /// Whether this ship, on its way, may run into `other` within a second.
    pub fn may_reach(&self, other: &Self) -> bool {
        !self.asleep
            && self.centre_m.distance(other.centre_m)
                < self.radius_m + other.radius_m + self.velocity_m_s.length() + 1.0
    }
}

/// How soon a chunk is needed.
#[derive(Debug, Clone, Copy)]
struct Urgency {
    /// Around a ship or on its way, not in its sphere.
    ahead: bool,
    when_s: f64,
    /// From the ship, there and then, to the middle of the chunk.
    distance_m: f64,
}

impl Urgency {
    /// In the sphere of a ship now.
    fn own(place: &Place) -> Self {
        Self {
            ahead: false,
            when_s: if place.asleep { AHEAD_S } else { 0.0 },
            distance_m: 0.0,
        }
    }

    fn before(&self, other: &Self) -> std::cmp::Ordering {
        (self.ahead.cmp(&other.ahead))
            .then(self.when_s.total_cmp(&other.when_s))
            .then(self.distance_m.total_cmp(&other.distance_m))
    }
}

/// The level 0 chunks that a sphere reaches into.
fn keys_in(centre_m: DVec3, radius_m: f64, voxel_m: f64) -> impl Iterator<Item = ChunkKey> {
    level_keys_in(0, centre_m, radius_m, voxel_m)
}

/// The chunks of a level that a sphere reaches into.
fn level_keys_in(
    level: u8,
    centre_m: DVec3,
    radius_m: f64,
    voxel_m: f64,
) -> impl Iterator<Item = ChunkKey> {
    let extent = ChunkKey::at_level(level, 0, 0, 0).extent_m(voxel_m);
    let low = ((centre_m - radius_m) / extent).floor().as_ivec3();
    let high = ((centre_m + radius_m) / extent).floor().as_ivec3();
    let all = (low.x..=high.x).flat_map(move |x| {
        (low.y..=high.y).flat_map(move |y| (low.z..=high.z).map(move |z| (x, y, z)))
    });
    all.map(move |(x, y, z)| ChunkKey::at_level(level, x, y, z))
        .filter(move |key| {
            let (low, high) = key.bounds_m(voxel_m);
            centre_m.distance(centre_m.clamp(low, high)) <= radius_m
        })
}

fn ground_key(key: ChunkKey) -> GroundKey {
    let k = key.as_ivec3();
    GroundKey([k.x, k.y, k.z, i32::from(key.level)])
}

/// The mesh of the chunk of `key` as it is drawn, without its colours.
pub(crate) fn patch_mesh(sampler: &PlanetSampler, edits: &[Brush], key: ChunkKey) -> PackedMesh {
    let mut chunk = Chunk::new(key, sampler.base_voxel_size_m());
    sampler.fill_chunk(&mut chunk);
    for brush in edits {
        brush.apply(&mut chunk);
    }
    mesh_chunk(&chunk)
}

fn patch(sampler: &PlanetSampler, edits: &[Brush], key: ChunkKey) -> Option<Ground> {
    let mesh = patch_mesh(sampler, edits, key);
    let voxel_m = sampler.base_voxel_size_m();
    let vertices: Vec<Vec3> = (mesh.vertices.iter())
        .map(|v| v.unpack().position_voxels * voxel_m as f32)
        .collect();
    let triangles: Vec<[u32; 3]> = mesh.indices.as_chunks().0.to_vec();
    Ground::build(key.origin_m(voxel_m), &vertices, &triangles)
}

struct Patch {
    /// The last step that wanted it.
    wanted: u64,
    /// There is something to build; otherwise the chunk is all air or all rock.
    has_surface: bool,
    /// The physics knows it, or knows that nothing is there.
    ready: bool,
    /// Of the job that makes its newest state.
    generation: u64,
    job: CancelToken,
}

type Made = (ChunkKey, u64, Option<Ground>);

/// The height over the atlas's elevation that is free of generated ground: the sum of the shape
/// noise, both ways of the erosion filter, the deepest canyon at the planet's gravity and a margin.
fn sky_m(planet: &PlanetParams) -> f64 {
    let gravity = PlanetParams::REFERENCE_GRAVITY_M_S2 / planet.surface_gravity_m_s2;
    let canyon_m = planet.atlas.canyon_depth_m * gravity.min(CANYON_GRAVITY_CAP);
    let terrain = &planet.terrain;
    terrain.relief_noise_m + 2.0 * terrain.erosion_amplitude_m + canyon_m + SKY_MARGIN_M
}

/// Whether a sphere may reach into ground, generated or placed. False only far above all of it,
/// where a ship may be too fast for any patch to come in time.
fn may_touch_ground(terrain: &Terrain, centre_m: DVec3, radius_m: f64) -> bool {
    if terrain.roughly_above_ground_m(centre_m) - radius_m < sky_m(terrain.planet) {
        return true;
    }
    let level = EDITS_LEVEL.min(terrain.config.lod_levels as u8 - 1);
    terrain.edits.len() > 0
        && level_keys_in(level, centre_m, radius_m, terrain.config.voxel_size_m)
            .any(|key| terrain.edits.reaches(key))
}

/// A look ahead under way.
#[derive(Default)]
struct Looking {
    /// The ships as they were when it began.
    places: Vec<Place>,
    urgent: BTreeMap<ChunkKey, Urgency>,
    /// By urgency, once all are gathered.
    wanted: std::vec::IntoIter<(ChunkKey, Urgency)>,
    /// Patches with a surface around the ships and on their way, so far.
    ahead: usize,
}

/// The patches under all ships.
pub(crate) struct GroundPatches {
    patches: BTreeMap<ChunkKey, Patch>,
    looking: Looking,
    /// Brushes of the edit log already taken in.
    edits_seen: usize,
    step: u64,
    generation: u64,
    tx: Sender<Made>,
    rx: Receiver<Made>,
}

impl Default for GroundPatches {
    fn default() -> Self {
        let (tx, rx) = channel();
        Self {
            patches: BTreeMap::new(),
            looking: Looking::default(),
            edits_seen: 0,
            step: 0,
            generation: 0,
            tx,
            rx,
        }
    }
}

impl GroundPatches {
    /// One step: hands finished patches to the physics, starts those that edits changed or ships
    /// will need, and drops the old. Returns the chunks that new edits reach.
    pub fn update(
        &mut self,
        terrain: &Terrain,
        places: &[Option<Place>],
        physics: &mut Physics,
    ) -> Vec<ChunkKey> {
        while let Ok((key, generation, ground)) = self.rx.try_recv() {
            if let Some(patch) = self.patches.get_mut(&key)
                && patch.generation == generation
            {
                patch.ready = true;
                physics.set_ground(ground_key(key), ground);
            }
        }
        let mut edited = Vec::new();
        for brush in terrain.edits.since(self.edits_seen) {
            edited.extend(brush.affected_chunks_at(terrain.config, 0));
        }
        self.edits_seen = terrain.edits.len();
        edited.sort();
        edited.dedup();
        for &key in &edited {
            // The old patch holds until the new one is there.
            if self.patches.contains_key(&key) {
                self.build(terrain, key, Priority::EDIT);
            }
        }
        let turn = self.step % LOOK_EVERY_STEPS;
        if turn == 0 {
            self.looking = Looking {
                places: places
                    .iter()
                    .flatten()
                    .filter(|p| p.wanted)
                    .copied()
                    .collect(),
                ..Looking::default()
            };
        }
        if turn < GATHER_STEPS {
            self.looking.gather(terrain, turn);
        } else {
            self.start_wanted(terrain);
        }
        if turn == LOOK_EVERY_STEPS - 1 {
            let step = self.step;
            self.patches.retain(|key, patch| {
                let keep = step - patch.wanted <= KEEP_STEPS;
                if !keep {
                    patch.job.cancel();
                    physics.drop_ground(ground_key(*key));
                }
                keep
            });
        }
        self.step += 1;
        edited
    }

    /// Whether every patch in the ship's sphere is there, or none can be: a ship high above all
    /// ground waits for nothing, however fast it is.
    pub fn covers(&self, place: &Place, terrain: &Terrain) -> bool {
        !may_touch_ground(terrain, place.centre_m, place.radius_m)
            || keys_in(place.centre_m, place.radius_m, terrain.config.voxel_size_m)
                .all(|key| self.patches.get(&key).is_some_and(|p| p.ready))
    }

    /// Whether the ship's sphere is in a chunk that holds a surface.
    #[cfg(test)]
    pub fn reaches_surface(&self, place: &Place, terrain: &Terrain) -> bool {
        keys_in(place.centre_m, place.radius_m, terrain.config.voxel_size_m)
            .any(|key| self.patches.get(&key).is_some_and(|p| p.has_surface))
    }

    /// Forgets everything, for another world.
    pub fn clear(&mut self, physics: &mut Physics) {
        for (key, patch) in std::mem::take(&mut self.patches) {
            patch.job.cancel();
            physics.drop_ground(ground_key(key));
        }
        self.looking = Looking::default();
        self.edits_seen = 0;
    }

    /// Wants the ground in the sphere of every ship, then as much of that around it and on its way
    /// as the cap allows, by time and then by distance, that of sleeping ships last.
    fn start_wanted(&mut self, terrain: &Terrain) {
        profiling::scope!("ships ground start");
        let mut new = 0;
        while self.looking.ahead < MOST_AHEAD
            && new < MOST_NEW
            && let Some((key, urgency)) = self.looking.wanted.next()
        {
            if let Some(patch) = self.patches.get_mut(&key) {
                patch.wanted = self.step;
            } else {
                new += 1;
                self.build(terrain, key, patch_priority(urgency.when_s));
            }
            let has_surface = self.patches.get(&key).is_some_and(|p| p.has_surface);
            self.looking.ahead += usize::from(urgency.ahead && has_surface);
        }
    }

    /// Starts the job for a patch, or notes at once that nothing is there.
    fn build(&mut self, terrain: &Terrain, key: ChunkKey, priority: Priority) {
        self.generation += 1;
        let generation = self.generation;
        let edits = terrain.edits.for_key(key);
        let has_surface = !edits.is_empty() || terrain.sampler.may_hold_surface(key);
        let job = CancelToken::new();
        let old = self.patches.insert(
            key,
            Patch {
                wanted: self.step,
                has_surface,
                ready: !has_surface,
                generation,
                job: job.clone(),
            },
        );
        if let (Some(old), Some(patch)) = (old, self.patches.get_mut(&key)) {
            // Kept from now on for as long as any other, so that an edit reaches a ship whose
            // ground was about to go.
            old.job.cancel();
            patch.ready |= old.ready;
        }
        if has_surface {
            let (sampler, tx) = (Arc::clone(terrain.sampler), self.tx.clone());
            let work = move |token: &CancelToken| {
                if !token.is_cancelled() {
                    // The ships may be gone by now.
                    let _ = tx.send((key, generation, patch(&sampler, &edits, key)));
                }
            };
            terrain.jobs.spawn(STAGE_SHIP_GROUND, priority, job, work);
        }
    }
}

impl Looking {
    fn want(&mut self, key: ChunkKey, urgency: Urgency) {
        let most = self.urgent.entry(key).or_insert(urgency);
        if urgency.before(most).is_lt() {
            *most = urgency;
        }
    }

    /// Gathers one share of the chunks that the ships want, and sorts them with the last one.
    fn gather(&mut self, terrain: &Terrain, turn: u64) {
        profiling::scope!("ships ground look ahead");
        let voxel_m = terrain.config.voxel_size_m;
        let extent_m = terrain.config.chunk_extent_m();
        for place in std::mem::take(&mut self.places) {
            if turn == 0 && may_touch_ground(terrain, place.centre_m, place.radius_m) {
                for key in keys_in(place.centre_m, place.radius_m, voxel_m) {
                    self.want(key, Urgency::own(&place));
                }
            }
            let half_chunk_m = 0.5 * extent_m;
            // Close enough that no chunk is stepped over: at a very high speed the looks reach
            // less far ahead.
            let way_m = place.velocity_m_s.length() * AHEAD_S;
            let looks = (way_m / half_chunk_m).ceil();
            let mine = (0..=looks.min(MOST_LOOKS) as u32).skip(turn as usize);
            for look in mine.step_by(GATHER_STEPS as usize) {
                let ahead_s = AHEAD_S * f64::from(look) / looks.max(1.0);
                let at = place.centre_m + place.velocity_m_s * ahead_s;
                if !may_touch_ground(terrain, at, place.radius_m + MARGIN_M) {
                    continue;
                }
                let when = if place.asleep { AHEAD_S } else { ahead_s };
                for key in keys_in(at, place.radius_m + MARGIN_M, voxel_m) {
                    let middle = key.origin_m(voxel_m) + 0.5 * extent_m;
                    let urgency = Urgency {
                        ahead: true,
                        when_s: when,
                        distance_m: at.distance(middle),
                    };
                    self.want(key, urgency);
                }
            }
            self.places.push(place);
        }
        if turn == GATHER_STEPS - 1 {
            let urgent = std::mem::take(&mut self.urgent);
            let mut wanted: Vec<(ChunkKey, Urgency)> = urgent.into_iter().collect();
            wanted.sort_by(|a, b| a.1.before(&b.1).then(a.0.cmp(&b.0)));
            self.wanted = wanted.into_iter();
        }
    }
}

#[cfg(test)]
mod tests;
