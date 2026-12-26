//! The ships of a scene (D81, D86): built and uploaded without holding up the main thread, placed,
//! with their doors and drives, and drawn. Until they fly they stand where [`Ships::place`] put
//! them, whatever is under them.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::Instant;

use glam::{DQuat, DVec3, Vec3};
use vx_core::{FileWatcher, JobSystem, Pose, ShipMesh};
use vx_physics::{
    Controls, FlightMode, LegState, ShipBox, ShipDesc, ShipId, ShipState, ThrusterState,
};
use vx_render::{PieceDraw, Renderer, ShipDraw, ShipHandle};

use super::aboard::{Deck, arrange};
use super::delivery::{Delivery, build_asset, start_build};
use super::door::{DoorState, Placed};
use super::field::HullField;
use super::model::{Drive, ShipModel};
use crate::control::player::{Player, PlayerMode};

/// What a light map value of 1 stands for, see `ShipDraw::lamp_scale`: about 1,500 lux, five times
/// a lit living room. With honest 300 lux a room seen from the sunlit ground is black and the
/// open door burns out from within, because one exposure has to hold both and does not do what an
/// eye does. The look wins here; at night the automatic exposure takes the factor out again.
const LAMP_SCALE: f32 = 0.012;
/// Within this distance the rooms are drawn, seen through the door and the windows.
const ROOMS_SEEN_M: f64 = 60.0;
/// How far around a ship the walker meets it.
const BESIDE_M: f64 = 1.5;
/// How far under a hull no plant grows, for the legs and the ground between them.
const CLEAR_BELOW_M: f64 = 3.0;
/// Quiet after the last change of an asset's files before it is built again: a tool writes several.
const SETTLE_S: f64 = 0.3;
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
struct Asset {
    dir: PathBuf,
    watcher: Option<FileWatcher>,
    changed_for_s: Option<f64>,
}

/// What there is once a ship is built and uploaded.
struct Body {
    model: ShipModel,
    field: Arc<HullField>,
    mesh: ShipHandle,
    /// Sphere around the ship with every piece in any position.
    centre_m: DVec3,
    radius_m: f64,
    facts: ShipFacts,
    pieces: Vec<Placed>,
    deck: Deck,
}

struct Ship {
    id: ShipId,
    /// The pose of the step before the last.
    before: Pose,
    state: ShipState,
    /// Between the two, for this frame's picture.
    drawn: Pose,
    controls: Controls,
    body: Option<Body>,
    doors: Vec<DoorState>,
    /// Values of drives set from outside, which win over the state.
    held: Vec<(Drive, f64)>,
    glows: Vec<f32>,
    lamps: bool,
    /// Something moved since the deck was arranged.
    moved: bool,
    asset: Option<Asset>,
    building: Option<Receiver<Delivery>>,
    error: Option<String>,
    /// Where a test wants it in the next step.
    #[cfg(test)]
    next: Option<Pose>,
}

/// Where the meshes go: the renderer, or a counter in a test.
pub(crate) trait ShipMeshes {
    fn upload(&mut self, mesh: &ShipMesh) -> Result<ShipHandle, String>;
    fn free(&mut self, handle: ShipHandle);
}

impl ShipMeshes for Renderer {
    fn upload(&mut self, mesh: &ShipMesh) -> Result<ShipHandle, String> {
        self.upload_ship(mesh).map_err(|e| e.to_string())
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
    /// Of the main thread in the last frame.
    pub main_ms: f64,
}

/// The ships, reached through [`Ctx::ships`](crate::Ctx::ships).
pub struct Ships {
    ships: Vec<Ship>,
    next_id: u32,
    /// `--no-ships` leaves them out of the picture; they are there all the same.
    draw: bool,
    draws: Vec<ShipDraw>,
    /// Meshes of ships taken away.
    to_free: Vec<ShipHandle>,
    /// Main thread time since the last frame's picture.
    spent_ms: f64,
    main_ms: f64,
}

/// A state at rest: legs out and on the ground, engines off, full tank.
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
        asleep: true,
        waits_for_ground: false,
        touchdown_m_s: 0.0,
        touchdowns: 0,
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
            draw,
            draws: Vec::new(),
            to_free: Vec::new(),
            spent_ms: 0.0,
            main_ms: 0.0,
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
            before: pose,
            state: resting_state(pose, None),
            drawn: pose,
            controls: Controls::default(),
            body: None,
            doors: Vec::new(),
            held: Vec::new(),
            glows: Vec::new(),
            lamps: true,
            moved: false,
            asset,
            building: None,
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
        }
    }

    fn get(&self, id: ShipId) -> Option<&Ship> {
        self.ships.iter().find(|s| s.id == id)
    }

    fn get_mut(&mut self, id: ShipId) -> Option<&mut Ship> {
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

    pub fn controls_mut(&mut self, id: ShipId) -> Option<&mut Controls> {
        Some(&mut self.get_mut(id)?.controls)
    }

    /// Moves a ship to `pose`, at rest, with everybody in it.
    pub fn place(&mut self, id: ShipId, pose: Pose) {
        if let Some(ship) = self.get_mut(id) {
            let physics = ship.body.as_ref().map(|b| &b.model.physics);
            ship.state = resting_state(pose, physics);
            ship.before = pose;
            ship.moved = true;
        }
    }

    /// Opens or shuts a door over its time. It opens again while somebody stands in it or on its
    /// ramp.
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

    /// Everything spawned so far is built and uploaded, or has failed.
    pub(crate) fn settled(&self) -> bool {
        self.ships.iter().all(|s| s.building.is_none())
    }

    pub(crate) fn stats(&self) -> FleetStats {
        let bodies = self.ships.iter().filter_map(|s| s.body.as_ref());
        FleetStats {
            count: self.ships.len(),
            faces: bodies.map(|b| b.facts.faces).sum(),
            main_ms: self.main_ms,
        }
    }

    /// Takes in what the build jobs have finished and starts those that changed files ask for.
    /// At most one mesh is uploaded, because one copies up to 20 MB.
    pub(crate) fn poll(&mut self, jobs: &JobSystem, dt_s: f64, meshes: &mut impl ShipMeshes) {
        profiling::scope!("ships poll");
        let begin = Instant::now();
        for handle in self.to_free.drain(..) {
            meshes.free(handle);
        }
        let mut uploaded = false;
        for ship in &mut self.ships {
            if !uploaded {
                uploaded = ship.receive(meshes);
            }
            ship.follow_files(jobs, dt_s);
        }
        self.spent_ms += begin.elapsed().as_secs_f64() * 1.0e3;
    }

    /// One fixed step of `dt_s`: doors, ramps and what they block. `ground` is the signed distance
    /// to the planet in the body fixed frame, `None` before there is one.
    pub(crate) fn step(
        &mut self,
        dt_s: f64,
        player: &Player,
        ground: Option<&dyn Fn(DVec3) -> f64>,
    ) {
        profiling::scope!("ships step");
        let begin = Instant::now();
        for ship in &mut self.ships {
            ship.before = ship.state.pose;
            #[cfg(test)]
            if let Some(pose) = ship.next.take() {
                ship.state.pose = pose;
            }
            ship.step_doors(dt_s, player, ground);
            ship.arrange();
        }
        self.spend(begin);
    }

    /// Counts the time since `begin` as the ships' of this frame.
    pub(crate) fn spend(&mut self, begin: Instant) {
        self.spent_ms += begin.elapsed().as_secs_f64() * 1.0e3;
    }

    /// Sets the poses of this frame's picture, a share `alpha` of a step after the step before the
    /// last. Everything in the picture reads them from [`Ships::pose`].
    pub(crate) fn begin_frame(&mut self, alpha: f64) {
        let begin = Instant::now();
        for ship in &mut self.ships {
            let now = &ship.state.pose;
            ship.drawn = if ship.before == *now {
                *now
            } else {
                ship.before.between(now, alpha)
            };
            ship.arrange();
        }
        self.spend(begin);
    }

    /// The ships of this frame's picture, seen from `camera_m`.
    pub(crate) fn draws(&mut self, camera_m: DVec3) -> &[ShipDraw] {
        let begin = Instant::now();
        self.draws.clear();
        if self.draw {
            let draws = self.ships.iter().filter_map(|s| s.draw(camera_m));
            self.draws.extend(draws);
        }
        self.spend(begin);
        self.main_ms = std::mem::take(&mut self.spent_ms);
        &self.draws
    }

    /// Whether a ship with screens is within `range_m` of the eye.
    pub(crate) fn screens_near(&self, eye_m: DVec3, range_m: f64) -> bool {
        self.ships.iter().any(|ship| {
            ship.body.as_ref().is_some_and(|b| {
                let p = ship.drawn.point_in(eye_m);
                !b.model.screens.is_empty()
                    && p.distance(b.centre_m) < b.radius_m + range_m
                    && b.deck.hull_distance_m(p) < range_m
            })
        })
    }

    pub(crate) fn deck(&self, id: ShipId) -> Option<&Deck> {
        Some(&self.get(id)?.body.as_ref()?.deck)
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

    /// The nearest ship that a walker at `feet_m` meets, after the last step.
    pub(crate) fn beside(&self, feet_m: DVec3) -> Option<(&Deck, Pose)> {
        let near = self.ships.iter().filter_map(|ship| {
            let over_m = ship.sphere_distance_m(feet_m)?;
            let deck = &ship.body.as_ref()?.deck;
            (over_m < BESIDE_M).then_some((over_m, deck, ship.state.pose))
        });
        near.min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, deck, pose)| (deck, pose))
    }

    /// Signed distance to the nearest ship at a body fixed point after the last step, a lower
    /// bound of it from afar; infinite without ships.
    pub fn distance_m(&self, p_m: DVec3) -> f64 {
        let each = self.ships.iter().filter_map(|ship| {
            let over_m = ship.sphere_distance_m(p_m)?;
            // Never a small number away from a surface, which would read as one.
            if over_m > 1.0 {
                return Some(over_m);
            }
            let deck = &ship.body.as_ref()?.deck;
            Some(deck.distance_m(ship.state.pose.point_in(p_m)))
        });
        each.fold(f64::INFINITY, f64::min)
    }

    /// The ship that takes in a walker whose feet are at `feet_m`.
    pub(super) fn taking_in(&self, feet_m: DVec3) -> Option<(ShipId, Pose)> {
        self.ships.iter().find_map(|ship| {
            let deck = &ship.body.as_ref()?.deck;
            let pose = ship.state.pose;
            let near = ship.sphere_distance_m(feet_m)? < 0.0;
            (near && deck.takes_in(pose.point_in(feet_m))).then_some((ship.id, pose))
        })
    }

    /// Velocity of the ship at the body fixed point `p_m`.
    pub(super) fn velocity_at(&self, id: ShipId, p_m: DVec3) -> DVec3 {
        self.state(id).map_or(DVec3::ZERO, |s| {
            let arm = p_m - s.pose.point_out(s.centre_of_mass_m);
            s.velocity_m_s + s.spin_rad_s.cross(arm)
        })
    }

    /// Changes the model alone, as a reload that keeps the hull would.
    #[cfg(test)]
    pub(crate) fn edit_model(&mut self, id: ShipId, edit: impl FnOnce(&mut ShipModel)) {
        if let Some(body) = self.get_mut(id).and_then(|s| s.body.as_mut()) {
            edit(&mut body.model);
        }
    }

    #[cfg(test)]
    pub(crate) fn radius_m(&self, id: ShipId) -> f64 {
        let body = self.get(id).and_then(|s| s.body.as_ref());
        body.map_or(0.0, |b| b.radius_m)
    }

    /// Has a ship move to `pose` in its next step, as the physics will.
    #[cfg(test)]
    pub(crate) fn fly_to(&mut self, id: ShipId, pose: Pose) {
        if let Some(ship) = self.get_mut(id) {
            ship.next = Some(pose);
        }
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
    /// Takes a finished build; true when it uploaded a mesh.
    fn receive(&mut self, meshes: &mut impl ShipMeshes) -> bool {
        let Some(building) = &self.building else {
            return false;
        };
        let delivery = match building.try_recv() {
            Ok(delivery) => delivery,
            Err(TryRecvError::Empty) => return false,
            Err(TryRecvError::Disconnected) => Delivery {
                ready: Err("the build ended without a ship".into()),
                watcher: None,
            },
        };
        self.building = None;
        if let (Some(asset), Some(watcher)) = (&mut self.asset, delivery.watcher) {
            asset.watcher = Some(watcher);
        }
        let ready = match delivery.ready {
            Ok(ready) => *ready,
            Err(e) => return self.fail(e),
        };
        let mesh = &ready.ship.mesh;
        let handle = match meshes.upload(mesh) {
            Ok(handle) => handle,
            Err(e) => return self.fail(e),
        };
        self.error = None;
        let facts = ShipFacts {
            faces: mesh.indices.len() / 6,
            texels: mesh.light.lamps.len(),
            bytes: mesh.bytes(),
            build_ms: ready.build_ms,
        };
        tracing::info!(
            "ship {} built in {:.0} ms: {} faces, {:.1} MB",
            ready.model.name,
            facts.build_ms,
            facts.faces,
            facts.bytes as f64 / 1.0e6
        );
        let centre_m = Vec3::from_array(mesh.centre_m).as_dvec3();
        let radius_m = f64::from(mesh.radius_m);
        let model = ready.model;
        let field = Arc::new(ready.ship.field);
        if let Some(old) = self.body.take() {
            meshes.free(old.mesh);
        }
        self.state = resting_state(self.state.pose, Some(&model.physics));
        self.doors.resize(model.doors.len(), DoorState::default());
        let (pieces, deck) = arrange(&model, &field, &self.doors, &self.state, &self.held);
        self.moved = false;
        self.body = Some(Body {
            model,
            field,
            mesh: handle,
            centre_m,
            radius_m,
            facts,
            pieces,
            deck,
        });
        true
    }

    fn fail(&mut self, error: String) -> bool {
        tracing::error!("ship {} was not built: {error}", self.id.0);
        self.error = Some(error);
        false
    }

    /// Builds the asset again once its files have changed and come to rest.
    fn follow_files(&mut self, jobs: &JobSystem, dt_s: f64) {
        let Some(asset) = &mut self.asset else { return };
        if asset.watcher.as_ref().is_some_and(|w| !w.poll().is_empty()) {
            asset.changed_for_s = Some(0.0);
        } else if let Some(s) = &mut asset.changed_for_s {
            *s += dt_s;
        }
        if self.building.is_none() && asset.changed_for_s.is_some_and(|s| s >= SETTLE_S) {
            asset.changed_for_s = None;
            self.building = Some(build_asset(jobs, &asset.dir));
        }
    }

    fn step_doors(&mut self, dt_s: f64, player: &Player, ground: Option<&dyn Fn(DVec3) -> f64>) {
        let Some(body) = &self.body else { return };
        let pose = self.state.pose;
        let ground = ground.map(|g| move |p: DVec3| g(pose.point_out(p)));
        let ground = ground.as_ref().map(|g| g as &dyn Fn(DVec3) -> f64);
        for (door, state) in body.model.doors.iter().zip(&mut self.doors) {
            let shutting = *state;
            let in_the_way = || {
                player.mode == PlayerMode::Walk
                    && Deck::in_the_way(
                        door,
                        &shutting,
                        pose.point_in(player.feet().m),
                        pose.dir_in(player.up()),
                    )
            };
            self.moved |= state.step(door, dt_s, in_the_way, ground);
        }
    }

    /// Puts the pieces and the deck where the doors and the drives now have them.
    fn arrange(&mut self) {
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
    fn sphere_distance_m(&self, p_m: DVec3) -> Option<f64> {
        let body = self.body.as_ref()?;
        let centre = self.state.pose.point_out(body.centre_m);
        Some(centre.distance(p_m) - body.radius_m)
    }

    fn draw(&self, camera_m: DVec3) -> Option<ShipDraw> {
        let body = self.body.as_ref()?;
        let eye = self.drawn.point_in(camera_m);
        let pieces = body.pieces.iter().enumerate().map(|(i, piece)| PieceDraw {
            rotation: piece.rotation.as_quat(),
            offset_m: piece.offset_m.as_vec3(),
            visible: piece.visible,
            glow: self.glows.get(i).copied().unwrap_or(1.0),
        });
        let near = eye.distance(body.centre_m) < body.radius_m + ROOMS_SEEN_M;
        let clear = |b: ShipBox| (b.centre_m.as_vec3(), b.half_m.as_vec3());
        let none = (Vec3::ZERO, Vec3::ZERO);
        Some(ShipDraw {
            mesh: body.mesh,
            offset_m: (self.drawn.position_m - camera_m).as_vec3(),
            rotation: self.drawn.orientation.as_quat(),
            pieces: pieces.collect(),
            rooms: if near { u64::MAX } else { 0 },
            lamps: f32::from(u8::from(self.lamps)),
            lamp_scale: LAMP_SCALE,
            clear_of_plants: [
                clear(with_ground(hull_bounds(&body.model))),
                body.deck
                    .ramp_bounds()
                    .map_or(none, |b| clear(with_ground(b))),
            ],
        })
    }
}

fn hull_bounds(model: &ShipModel) -> ShipBox {
    let half_m = 0.5 * model.hull.grid.size.as_dvec3() * model.hull.voxel_m;
    ShipBox {
        centre_m: model.hull.at_m + half_m,
        half_m,
    }
}

/// The box and the ground under it.
fn with_ground(b: ShipBox) -> ShipBox {
    let down = DVec3::Y * 0.5 * CLEAR_BELOW_M;
    ShipBox {
        centre_m: b.centre_m - down,
        half_m: b.half_m + down,
    }
}

#[cfg(test)]
mod tests;
