//! The ships of a scene (D81, D86) and what a game may do with them. `delivery` builds and uploads
//! them, `flight` moves them and `draw` puts them in the picture.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::Receiver;
use std::time::Instant;

use glam::{DQuat, DVec3};
use vx_core::{CancelToken, FileWatcher, JobSystem, Pose};
use vx_physics::{
    Controls, FlightMode, Globe, LegState, Physics, ShipDesc, ShipId, ShipState, ThrusterState,
};
use vx_render::{CheckedShip, Renderer, ShipDraw, ShipHandle};

use super::aboard::{Deck, arrange};
use super::around::Sky;
use super::course::{CourseOver, Trip};
use super::delivery::{Delivery, Ready, build_asset, start_build};
use super::dock::Link;
use super::door::{DoorState, Placed};
use super::field::HullField;
use super::ground::GroundPatches;
use super::model::{Drive, ShipModel};
use crate::harness::peaks::WaitClock;

/// Further off than this from the sphere around a ship its hull is not looked at.
const SPHERE_FROM_M: f64 = 10.0;

/// What a build came to, for a tool to show.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ShipFacts {
    pub faces: usize,
    /// Texels of the light map.
    pub texels: usize,
    /// Of the mesh with its light, on the GPU.
    pub bytes: usize,
    pub build_ms: f64,
}

/// The files of an asset and the wait for them to come to rest after a change.
pub(super) struct Asset {
    pub(super) dir: PathBuf,
    pub(super) watcher: Option<FileWatcher>,
    pub(super) changed_for_s: Option<f64>,
}

/// What there is once a ship is built and uploaded.
pub(super) struct Body {
    pub(super) model: ShipModel,
    pub(super) field: Arc<HullField>,
    pub(super) mesh: ShipHandle,
    /// Sphere around the ship with every piece in any position.
    pub(super) centre_m: DVec3,
    pub(super) radius_m: f64,
    pub(super) facts: ShipFacts,
    pub(super) pieces: Vec<Placed>,
    pub(super) deck: Deck,
}

pub(super) struct Ship {
    pub(super) id: ShipId,
    /// Its body in [`Ships::physics`], once it is built.
    pub(super) flown: Option<ShipId>,
    /// The controls it fell asleep with, once its ground was dropped. It stays as it is until
    /// something wakes it, so that the ground's return moves nothing.
    pub(super) parked: Option<Controls>,
    /// Something happened to a parked ship that wakes it as soon as its ground is there.
    pub(super) disturbed: bool,
    /// Radius of the water's surface where the ship last asked for it, and the place.
    pub(super) water: Option<(DVec3, Option<f64>)>,
    /// The world was replaced since the last step.
    pub(super) moved_worlds: bool,
    /// The pose of the step before the last.
    pub(super) before: Pose,
    pub(super) state: ShipState,
    /// Between the two, for this frame's picture.
    pub(super) drawn: Pose,
    pub(super) controls: Controls,
    /// The course it is on, and how the last one ended.
    pub(super) trip: Option<Trip>,
    pub(super) course_over: Option<CourseOver>,
    pub(super) body: Option<Body>,
    pub(super) doors: Vec<DoorState>,
    /// Values of drives set from outside, which win over the state.
    pub(super) held: Vec<(Drive, f64)>,
    pub(super) glows: Vec<f32>,
    pub(super) lamps: bool,
    /// Seconds since it was last on the ground or on water, or waited for its ground.
    pub(super) clear_s: f64,
    /// Something moved since the deck was arranged.
    pub(super) moved: bool,
    pub(super) asset: Option<Asset>,
    pub(super) building: Option<Receiver<Delivery>>,
    /// Built, and on its way to the GPU over some frames.
    pub(super) arriving: Option<(Box<Ready>, ShipHandle)>,
    pub(super) error: Option<String>,
    /// Where a test wants it in the next step.
    #[cfg(test)]
    pub(super) next: Option<Pose>,
}

/// Where the meshes go: the renderer, or a counter in a test.
pub(crate) trait ShipMeshes {
    /// Makes room for a mesh.
    fn begin(&mut self, ship: &CheckedShip) -> ShipHandle;
    /// Copies up to `most_bytes` more of it; true once it is whole.
    fn fill(&mut self, handle: ShipHandle, ship: &CheckedShip, most_bytes: usize) -> bool;
    fn free(&mut self, handle: ShipHandle);
}

impl ShipMeshes for Renderer {
    fn begin(&mut self, ship: &CheckedShip) -> ShipHandle {
        self.begin_ship(ship)
    }

    fn fill(&mut self, handle: ShipHandle, ship: &CheckedShip, most_bytes: usize) -> bool {
        self.fill_ship(handle, ship, most_bytes)
    }

    fn free(&mut self, handle: ShipHandle) {
        self.free_ship(handle);
    }
}

/// Counts for the overlay and the report.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct FleetStats {
    pub count: usize,
    pub faces: usize,
    /// Of the last frame.
    pub spent: Spent,
    /// The most that one frame spent on uploads since the start, before the measurement too.
    pub upload_ms_max: f64,
}

/// Main thread time of the ships in one frame.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct Spent {
    /// All of it.
    pub main_ms: f64,
    /// The share of the physics, with the heights of the ground it asks for.
    pub step_ms: f64,
    /// The share of keeping ground under the ships.
    pub ground_ms: f64,
    /// The share of planning courses, when one is set and when the ship leaves on it.
    pub plan_ms: f64,
    /// The share of copying meshes to the GPU.
    pub upload_ms: f64,
    /// Fixed steps in the frame.
    pub steps: u32,
    /// How long the main thread waited in this time for a processor that others had. It tells a
    /// slow ship from a busy machine. `None` when nobody watches or the system does not say.
    pub waited_ms: Option<f64>,
}

impl Spent {
    /// What none of the shares holds: doors, docks, decks, the walker aboard and the draws.
    pub fn rest_ms(&self) -> f64 {
        self.main_ms - self.step_ms - self.ground_ms - self.plan_ms - self.upload_ms
    }
}

pub(super) fn ms_since(begin: Instant) -> f64 {
    begin.elapsed().as_secs_f64() * 1.0e3
}

/// The begin of some work of the ships on the main thread, see [`Ships::spend`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct Span {
    pub begin: Instant,
    /// What the clock of the waits said.
    waited_ms: Option<f64>,
}

/// The ships, reached through [`Ctx::ships`](crate::Ctx::ships).
pub struct Ships {
    pub(super) ships: Vec<Ship>,
    pub(super) next_id: u32,
    pub(super) physics: Physics,
    pub(super) ground: GroundPatches,
    /// Counts the steps, for [`Ships::step`].
    pub(super) steps_flown: u32,
    /// The last job that makes ground for the flight computers.
    pub(super) tiles_job: CancelToken,
    /// The ships in docks, on their way in or on their way out.
    pub(super) links: Vec<Link>,
    /// The planet of the last step, `None` while there is none.
    pub(super) sky: Option<Sky>,
    /// `--no-ships` leaves them out of the picture; they are there all the same.
    pub(super) draw: bool,
    pub(super) draws: Vec<ShipDraw>,
    /// Meshes of ships taken away.
    pub(super) to_free: Vec<ShipHandle>,
    /// Builds of ships taken away before they were there, for a job to free.
    pub(super) to_drop: Vec<Box<dyn Send>>,
    /// Main thread time since the last frame's picture, and that of the last frame.
    pub(super) spent: Spent,
    pub(super) last_frame: Spent,
    /// Open while somebody watches.
    waits: Option<WaitClock>,
    pub(super) upload_ms_max: f64,
}

/// A thing without legs and engines, which nothing moves.
pub(super) fn stands_only(physics: &ShipDesc) -> bool {
    physics.legs.is_empty() && physics.thrusters.is_empty()
}

/// The state of a ship that no physics moves: legs out and on the ground, engines off, full tank.
pub(crate) fn resting_state(pose: Pose, physics: Option<&ShipDesc>) -> ShipState {
    let fuel_kg = physics.map_or(0.0, |p| p.tank.capacity_kg);
    let dry_kg = physics.map_or(0.0, |p| p.dry_mass_kg);
    let mass_kg = dry_kg + fuel_kg;
    let moment = physics.map_or(DVec3::ZERO, |p| {
        p.centre_of_mass_m * dry_kg + p.tank.centre_m * fuel_kg
    });
    ShipState {
        pose,
        velocity_m_s: DVec3::ZERO,
        spin_rad_s: DVec3::ZERO,
        felt_m_s2: DVec3::ZERO,
        thrusters: physics.map_or(Vec::new(), |p| {
            let rest = |t: &vx_physics::Thruster| ThrusterState {
                thrust: 0.0,
                swing_rad: t
                    .swing
                    .map_or(0.0, |s| 0.0_f64.max(s.min_rad).min(s.max_rad)),
            };
            p.thrusters.iter().map(rest).collect()
        }),
        legs: physics.map_or(Vec::new(), |p| {
            let rest = LegState {
                out: 1.0,
                pressed_m: 0.0,
                on_ground: true,
            };
            vec![rest; p.legs.len()]
        }),
        fuel_kg,
        cargo_kg: 0.0,
        mass_kg,
        centre_of_mass_m: if mass_kg > 0.0 {
            moment / mass_kg
        } else {
            DVec3::ZERO
        },
        mode: FlightMode::Off,
        hull_on_ground: false,
        afloat: 0.0,
        height_m: 0.0,
        asleep: true,
        waits_for_ground: false,
        touchdown_m_s: 0.0,
        touchdowns: 0,
        too_steep: false,
        course: None,
        course_end: None,
    }
}

/// The pose of a ship that stands level on the planet with its origin at `origin_m`, body fixed,
/// and its bow towards `ahead`.
pub fn level_pose(origin_m: DVec3, ahead: DVec3) -> Pose {
    let up = origin_m.normalize_or(DVec3::Y);
    let back = (up * ahead.dot(up) - ahead).normalize_or(up.any_orthonormal_vector());
    let axes = glam::DMat3::from_cols(up.cross(back), up, back);
    Pose::body_fixed(origin_m, DQuat::from_mat3(&axes))
}

impl Ships {
    pub(crate) fn new(draw: bool) -> Self {
        Self {
            ships: Vec::new(),
            next_id: 0,
            physics: Physics::new(),
            ground: GroundPatches::default(),
            steps_flown: 0,
            tiles_job: CancelToken::new(),
            links: Vec::new(),
            sky: None,
            draw,
            draws: Vec::new(),
            to_free: Vec::new(),
            to_drop: Vec::new(),
            spent: Spent::default(),
            last_frame: Spent::default(),
            waits: None,
            upload_ms_max: 0.0,
        }
    }

    /// Adds a ship at `pose`. `build` makes its model in a job, which also meshes and lights it;
    /// the ship is there once [`Ships::ready`] says so. Doors, drives and lamps can be set before.
    pub fn spawn(
        &mut self,
        jobs: &JobSystem,
        build: impl FnOnce() -> ShipModel + Send + 'static,
        pose: Pose,
    ) -> ShipId {
        let id = self.add(pose, None);
        let building = start_build(jobs, None, move || Ok(build()));
        if let Some(ship) = self.ships.last_mut() {
            ship.building = Some(building);
        }
        id
    }

    /// [`Ships::spawn`] from the folder of an asset. The ship follows its files: once they change
    /// it is built again and replaced in place. A folder that cannot be built leaves the ship as
    /// it was, see [`Ships::error`].
    pub fn spawn_asset(&mut self, jobs: &JobSystem, dir: &Path, pose: Pose) -> ShipId {
        let id = self.add(
            pose,
            Some(Asset {
                dir: dir.to_path_buf(),
                watcher: None,
                changed_for_s: None,
            }),
        );
        if let Some(ship) = self.ships.last_mut() {
            ship.building = Some(build_asset(jobs, dir));
        }
        id
    }

    fn add(&mut self, pose: Pose, asset: Option<Asset>) -> ShipId {
        let id = ShipId(self.next_id);
        self.next_id += 1;
        self.ships.push(Ship {
            id,
            flown: None,
            parked: None,
            disturbed: false,
            water: None,
            moved_worlds: false,
            before: pose,
            state: resting_state(pose, None),
            drawn: pose,
            controls: Controls::default(),
            trip: None,
            course_over: None,
            body: None,
            doors: Vec::new(),
            held: Vec::new(),
            glows: Vec::new(),
            lamps: true,
            clear_s: 0.0,
            moved: false,
            asset,
            building: None,
            arriving: None,
            error: None,
            #[cfg(test)]
            next: None,
        });
        id
    }

    /// Takes a ship away. A player aboard stays where the ship was.
    pub fn remove(&mut self, id: ShipId) {
        if let Some(i) = self.ships.iter().position(|s| s.id == id) {
            let ship = self.ships.remove(i);
            self.to_free.extend(ship.body.map(|b| b.mesh));
            if let Some((ready, mesh)) = ship.arriving {
                self.to_free.push(mesh);
                self.to_drop.push(ready);
            }
            // It may hold a finished build.
            if let Some(building) = ship.building {
                self.to_drop.push(Box::new(building));
            }
            if let Some(flown) = ship.flown {
                self.physics.remove_ship(flown);
            }
        }
    }

    pub(super) fn get(&self, id: ShipId) -> Option<&Ship> {
        self.ships.iter().find(|s| s.id == id)
    }

    pub(super) fn get_mut(&mut self, id: ShipId) -> Option<&mut Ship> {
        self.ships.iter_mut().find(|s| s.id == id)
    }

    /// Built and uploaded.
    pub fn ready(&self, id: ShipId) -> bool {
        self.get(id).is_some_and(|s| s.body.is_some())
    }

    /// `None` until the ship is ready.
    pub fn model(&self, id: ShipId) -> Option<&ShipModel> {
        Some(&self.get(id)?.body.as_ref()?.model)
    }

    /// What the last build came to, `None` until the ship is ready.
    pub fn facts(&self, id: ShipId) -> Option<ShipFacts> {
        Some(self.get(id)?.body.as_ref()?.facts)
    }

    /// Why the last build failed; the ship is then as it was before.
    pub fn error(&self, id: ShipId) -> Option<&str> {
        self.get(id)?.error.as_deref()
    }

    /// The pose this frame's picture shows. [`Ships::place`] shows in the next one.
    pub fn pose(&self, id: ShipId) -> Option<Pose> {
        Some(self.get(id)?.drawn)
    }

    /// The ship after the last step.
    pub fn state(&self, id: ShipId) -> Option<&ShipState> {
        Some(&self.get(id)?.state)
    }

    /// The planet that the ships flew round in the last step, `None` while there is none.
    pub fn globe(&self) -> Option<Globe> {
        self.sky.as_ref().map(Sky::globe)
    }

    /// The controls as they are held. During and right after a course the engines, the flight
    /// computer and the legs in them are as the course has them.
    pub fn controls(&self, id: ShipId) -> Option<&Controls> {
        Some(&self.get(id)?.controls)
    }

    pub fn controls_mut(&mut self, id: ShipId) -> Option<&mut Controls> {
        Some(&mut self.get_mut(id)?.controls)
    }

    /// Moves a ship to `pose`, at rest, with everybody in it. Its fuel and its legs stay as they
    /// are; from there it falls, unless it is a thing that only stands. A docked ship leaves its
    /// dock by it; a ship that others are docked to takes them along. A course ends.
    pub fn place(&mut self, id: ShipId, pose: Pose) {
        self.end_course(id);
        self.leave_dock(id);
        if let Some(ship) = self.ships.iter_mut().find(|s| s.id == id) {
            if let Some(flown) = ship.flown {
                self.physics.place(flown, pose, DVec3::ZERO);
                ship.take_state(&self.physics);
            }
            ship.state.pose = pose;
            ship.state.velocity_m_s = DVec3::ZERO;
            // The next step finds out whether its ground is there.
            ship.state.waits_for_ground = !ship.only_stands();
            ship.unpark();
            // Asleep and far away it would not ask for its ground.
            ship.disturbed = true;
            ship.before = pose;
            ship.moved = true;
        }
        self.take_docked_along(id);
    }

    /// Puts `kg` into the tank, up to what it holds. Between two steps, so that a flight stays the
    /// same on every machine: from the game's part of a fixed step. A thing that only stands takes
    /// none.
    pub fn add_fuel(&mut self, id: ShipId, kg: f64) {
        let Some(ship) = self.ships.iter_mut().find(|s| s.id == id) else {
            return;
        };
        if ship.only_stands() {
            return;
        }
        if let Some(flown) = ship.flown {
            let state = &ship.state;
            (self.physics).load(flown, state.fuel_kg + kg.max(0.0), state.cargo_kg);
            ship.take_state(&self.physics);
            // The physics is awake by it, a parked ship is still held.
            ship.disturbed = true;
        }
    }

    /// Opens or shuts a door over its time. It opens again while somebody stands in it or on its
    /// ramp. The door of a dock stays shut while [`Ships::door_may_open`] says no.
    pub fn set_door(&mut self, id: ShipId, door: usize, open: bool) {
        if let Some(ship) = self.get_mut(id) {
            grown(&mut ship.doors, door, DoorState::default()).open = open;
        }
    }

    /// 0 shut, 1 open.
    pub fn door(&self, id: ShipId, door: usize) -> f64 {
        self.get(id)
            .and_then(|s| s.doors.get(door))
            .map_or(0.0, |d| d.share)
    }

    /// Sets `Drive::Game(drive)`, 0 to 1.
    pub fn set_drive(&mut self, id: ShipId, drive: usize, share: f64) {
        self.hold_drive(id, Drive::Game(drive), Some(share));
    }

    /// Shows a drive at `share` whatever the ship does, to look at its pieces; `None` lets go.
    /// The state stays: a leg shown stowed still stands.
    pub fn hold_drive(&mut self, id: ShipId, drive: Drive, share: Option<f64>) {
        if let Some(ship) = self.get_mut(id) {
            ship.held.retain(|(d, _)| *d != drive);
            ship.held.extend(share.map(|share| (drive, share)));
            ship.moved = true;
        }
    }

    pub fn set_lamps(&mut self, id: ShipId, on: bool) {
        if let Some(ship) = self.get_mut(id) {
            ship.lamps = on;
        }
    }

    /// Sets the factor on what the faces of a piece glow with, 1 as modelled.
    pub fn set_glow(&mut self, id: ShipId, piece: usize, glow: f32) {
        if let Some(ship) = self.get_mut(id) {
            *grown(&mut ship.glows, piece, 1.0) = glow;
        }
    }

    /// Everything spawned so far is built and uploaded, or has failed, and has its ground.
    pub(crate) fn settled(&self) -> bool {
        let ready = |s: &Ship| !s.is_coming() && !s.state.waits_for_ground;
        self.ships.iter().all(ready)
    }

    pub(crate) fn stats(&self) -> FleetStats {
        let bodies = self.ships.iter().filter_map(|s| s.body.as_ref());
        FleetStats {
            count: self.ships.len(),
            faces: bodies.map(|b| b.facts.faces).sum(),
            spent: self.last_frame,
            upload_ms_max: self.upload_ms_max,
        }
    }

    /// Whether the ships tell from now on what the main thread waited in their time. Called on
    /// that thread, whose clock it opens.
    pub(crate) fn watch_waits(&mut self, watches: bool) {
        if !watches {
            self.waits = None;
        } else if self.waits.is_none() {
            self.waits = WaitClock::open();
        }
    }

    pub(crate) fn begin_span(&self) -> Span {
        // The reading of the clock stays outside of the time.
        let waited_ms = self.waits.as_ref().and_then(WaitClock::waited_ms);
        Span {
            begin: Instant::now(),
            waited_ms,
        }
    }

    /// Counts the time since `span` began as the ships' of this frame.
    pub(crate) fn spend(&mut self, span: Span) {
        self.spent.main_ms += ms_since(span.begin);
        let now_ms = self.waits.as_ref().and_then(WaitClock::waited_ms);
        if let (Some(before_ms), Some(now_ms)) = (span.waited_ms, now_ms) {
            *self.spent.waited_ms.get_or_insert(0.0) += now_ms - before_ms;
        }
    }

    pub(crate) fn deck(&self, id: ShipId) -> Option<&Deck> {
        Some(&self.get(id)?.body.as_ref()?.deck)
    }

    /// Middle and radius of the sphere around a ship as it is drawn.
    pub(crate) fn sphere(&self, id: ShipId) -> Option<(DVec3, f64)> {
        let ship = self.get(id)?;
        let body = ship.body.as_ref()?;
        Some((ship.drawn.point_out(body.centre_m), body.radius_m))
    }

    /// Distance of body fixed `p_m` from the hulls as drawn, but for that of `own`. From far off it
    /// is the one to the sphere around a ship.
    pub(crate) fn away_m(&self, p_m: DVec3, own: ShipId) -> f64 {
        let others = self.ships.iter().filter(|s| s.id != own);
        let away = others.filter_map(|ship| {
            let body = ship.body.as_ref()?;
            let p = ship.drawn.point_in(p_m);
            let sphere_m = p.distance(body.centre_m) - body.radius_m;
            Some(if sphere_m > SPHERE_FROM_M {
                sphere_m
            } else {
                body.deck.hull_distance_m(p)
            })
        });
        away.fold(f64::INFINITY, f64::min)
    }

    /// The room of a ship that body fixed `p_m` is in, by its name.
    pub(crate) fn room_name(&self, id: ShipId, p_m: DVec3) -> Option<&str> {
        let ship = self.get(id)?;
        let body = ship.body.as_ref()?;
        let room = body.deck.room_at(ship.drawn.point_in(p_m))?;
        Some(&body.model.rooms.get(usize::from(room))?.name)
    }

    /// The ships whose spots may be in reach of an eye at `eye_m`, with their drawn poses.
    pub(super) fn decks_near(
        &self,
        eye_m: DVec3,
    ) -> impl Iterator<Item = (ShipId, &ShipModel, &Deck, Pose)> {
        self.ships.iter().filter_map(move |ship| {
            let body = ship.body.as_ref()?;
            let reach = body.model.spots.iter().map(|s| s.reach_m);
            let reach_m = reach.fold(0.0, f64::max);
            let p = ship.drawn.point_in(eye_m);
            (p.distance(body.centre_m) < body.radius_m + reach_m).then_some((
                ship.id,
                &body.model,
                &body.deck,
                ship.drawn,
            ))
        })
    }
}

/// The element `i`, after filling up to it.
fn grown<T: Clone>(values: &mut Vec<T>, i: usize, fill: T) -> &mut T {
    if values.len() <= i {
        values.resize(i + 1, fill);
    }
    &mut values[i]
}

impl Ship {
    /// A build of it is not done or not on the GPU yet.
    pub(super) fn is_coming(&self) -> bool {
        self.building.is_some() || self.arriving.is_some()
    }

    /// A thing without legs and engines only stands where it was put, whatever is under it.
    pub(super) fn only_stands(&self) -> bool {
        (self.body.as_ref()).is_none_or(|b| stands_only(&b.model.physics))
    }

    /// Lets a parked ship go on from here.
    pub(super) fn unpark(&mut self) {
        self.parked = None;
        self.disturbed = false;
    }

    /// Takes over what the physics made of the ship. Legs and engines that moved turn their pieces.
    pub(super) fn take_state(&mut self, physics: &Physics) {
        let Some(now) = self.flown.and_then(|flown| physics.ship(flown)) else {
            return;
        };
        let was = &self.state;
        let swings = |s: &ShipState, i: usize| s.thrusters.get(i).map(|t| t.swing_rad);
        self.moved |= was.legs != now.legs
            || (0..now.thrusters.len()).any(|i| swings(was, i) != swings(now, i));
        self.state = now.clone();
    }

    /// Puts the pieces and the deck where the doors and the drives now have them.
    pub(super) fn arrange(&mut self) {
        if let (Some(body), true) = (&mut self.body, self.moved) {
            (body.pieces, body.deck) = arrange(
                &body.model,
                &body.field,
                &self.doors,
                &self.state,
                &self.held,
            );
            self.moved = false;
        }
    }

    /// Distance from the sphere around the ship, negative inside.
    pub(super) fn sphere_distance_m(&self, p_m: DVec3) -> Option<f64> {
        let body = self.body.as_ref()?;
        let centre = self.state.pose.point_out(body.centre_m);
        Some(centre.distance(p_m) - body.radius_m)
    }
}

#[cfg(test)]
mod tests;
