//! The one world of all ships and the step that moves them (D81, D82).

use std::collections::BTreeMap;

use glam::DVec3;
use rapier3d_f64::dynamics::{MassProperties, RigidBodyBuilder, RigidBodyHandle, RigidBodyType};
use rapier3d_f64::geometry::ColliderBuilder;
use rapier3d_f64::math;
use rapier3d_f64::pipeline::PhysicsWorld;
use vx_core::Pose;

use crate::forces::{self, Load, Moment, ThrusterTarget, Weight};
use crate::ground::{Ground, Patches, from_lib, pose_to_lib, rotation_from_lib, to_lib};
use crate::legs::{self, Anchor};
use crate::{
    Controls, FlightMode, GroundKey, LegState, ShipDesc, ShipId, ShipState, Surroundings,
    ThrusterState,
};

/// A ship slower than this for [`REST_S`] while something carries it falls asleep.
const REST_SPEED_M_S: f64 = 0.005;
const REST_SPIN_RAD_S: f64 = 0.05 * std::f64::consts::PI / 180.0;
const REST_S: f64 = 1.0;
/// Change of the water's height that wakes a ship.
const WATER_CHANGE_M: f64 = 1.0e-3;
/// A ship that may reach a sleeping one within this time wakes it.
const WAKE_AHEAD_S: f64 = 0.1;
/// Friction between hull and ground.
const HULL_FRICTION: f64 = 0.6;
/// A touch sooner than this after the last one is a bounce.
const BOUNCE_S: f64 = 1.0;
/// Refuelling on the ground with the engines off, and the share of the tank it goes up to.
const REFILL_KG_S: f64 = 20.0;
const REFILL_SHARE: f64 = 0.25;

struct Ship {
    desc: ShipDesc,
    state: ShipState,
    controls: Controls,
    /// The controls of the last step, to see a change.
    seen: Controls,
    body: RigidBodyHandle,
    /// Reach of hull, legs and floats from the ship's origin.
    reach_m: f64,
    weight: Weight,
    /// Share of its thrust that each thruster still gives.
    limits: Vec<f64>,
    targets: Vec<ThrusterTarget>,
    anchors: Vec<Anchor>,
    still_s: f64,
    /// Seconds since the ship last touched ground or water, endless if it did not since it was
    /// placed; `None` before its first step there, when standing is no touch down.
    clear_s: Option<f64>,
    /// Height of the floats above the water when the ship fell asleep.
    water_seen: Vec<Option<f64>>,
}

/// What of a ship the reading of a step's result needs from before it.
struct Before {
    id: ShipId,
    velocity_m_s: DVec3,
    gravity_m_s2: DVec3,
    /// Out of the ground or water that carries the ship.
    out_of: Option<DVec3>,
}

/// All ships and the ground under them.
pub struct Physics {
    lib: PhysicsWorld,
    ships: BTreeMap<ShipId, Ship>,
    ground: Patches,
    next_id: u32,
}

impl Default for Physics {
    fn default() -> Self {
        Self::new()
    }
}

impl Physics {
    pub fn new() -> Self {
        let mut lib = PhysicsWorld::new();
        // Gravity differs from ship to ship and goes in with the other forces.
        lib.gravity = to_lib(DVec3::ZERO);
        lib.integration_parameters.normalized_max_linear_velocity = f64::MAX;
        Self {
            lib,
            ships: BTreeMap::new(),
            ground: Patches::default(),
            next_id: 0,
        }
    }

    /// Adds a ship at rest with a full tank, no cargo and its legs out.
    pub fn add_ship(&mut self, desc: ShipDesc, pose: Pose) -> ShipId {
        let id = ShipId(self.next_id);
        self.next_id += 1;
        // Never put to sleep by the library, whose limits are wider than the ones here.
        let body = self.lib.insert_body(
            RigidBodyBuilder::dynamic()
                .pose(pose_to_lib(&pose))
                .allow_fast_rotation(true)
                .can_sleep(false),
        );
        for part in &desc.hull {
            let h = part.half_m;
            let at = Pose::body_fixed(part.centre_m, glam::DQuat::IDENTITY);
            self.lib.insert_collider(
                ColliderBuilder::cuboid(h.x, h.y, h.z)
                    .position(pose_to_lib(&at))
                    .density(0.0)
                    .friction(HULL_FRICTION),
                Some(body),
            );
        }
        let fuel_kg = desc.tank.capacity_kg;
        let weight = Weight::new(&desc, fuel_kg, 0.0, &pose);
        let boxes = desc.hull.iter().chain(&desc.floats);
        let reach_m = boxes
            .map(|b| b.centre_m.length() + b.half_m.length())
            .chain(desc.legs.iter().map(|l| l.hip_m.length() + l.length_m))
            .fold(0.0, f64::max);
        let state = ShipState {
            pose,
            velocity_m_s: DVec3::ZERO,
            spin_rad_s: DVec3::ZERO,
            felt_m_s2: DVec3::ZERO,
            thrusters: vec![ThrusterState::default(); desc.thrusters.len()],
            legs: vec![
                LegState {
                    out: 1.0,
                    ..LegState::default()
                };
                desc.legs.len()
            ],
            fuel_kg,
            cargo_kg: 0.0,
            mass_kg: weight.mass_kg,
            centre_of_mass_m: weight.centre_m,
            mode: FlightMode::Off,
            hull_on_ground: false,
            afloat: 0.0,
            asleep: false,
            waits_for_ground: false,
            touchdown_m_s: 0.0,
            touchdowns: 0,
        };
        let mut ship = Ship {
            controls: Controls::default(),
            seen: Controls::default(),
            body,
            reach_m,
            weight,
            limits: vec![1.0; desc.thrusters.len()],
            targets: vec![ThrusterTarget::default(); desc.thrusters.len()],
            anchors: vec![None; desc.legs.len()],
            still_s: 0.0,
            clear_s: None,
            water_seen: Vec::new(),
            desc,
            state,
        };
        ship.weigh(&mut self.lib);
        self.ships.insert(id, ship);
        id
    }

    pub fn remove_ship(&mut self, id: ShipId) {
        if let Some(ship) = self.ships.remove(&id) {
            self.lib.remove_body(ship.body);
        }
    }

    pub fn ship(&self, id: ShipId) -> Option<&ShipState> {
        self.ships.get(&id).map(|s| &s.state)
    }

    pub fn desc(&self, id: ShipId) -> Option<&ShipDesc> {
        self.ships.get(&id).map(|s| &s.desc)
    }

    /// The controls, held until changed. The next step wakes the ship if they did change.
    pub fn controls_mut(&mut self, id: ShipId) -> Option<&mut Controls> {
        self.ships.get_mut(&id).map(|s| &mut s.controls)
    }

    /// Puts a ship somewhere else, without a turn. Fuel, cargo, legs and thrusters stay.
    pub fn place(&mut self, id: ShipId, pose: Pose, velocity_m_s: DVec3) {
        let Some(ship) = self.ships.get_mut(&id) else {
            return;
        };
        ship.state.pose = pose;
        ship.state.velocity_m_s = velocity_m_s;
        ship.state.spin_rad_s = DVec3::ZERO;
        ship.weight.turn_to(&pose);
        ship.anchors.fill(None);
        ship.clear_s = None;
        ship.wake();
        if let Some(body) = self.lib.bodies.get_mut(ship.body) {
            body.set_position(pose_to_lib(&pose), false);
        }
    }

    pub fn load(&mut self, id: ShipId, fuel_kg: f64, cargo_kg: f64) {
        if let Some(ship) = self.ships.get_mut(&id) {
            ship.state.fuel_kg = fuel_kg.clamp(0.0, ship.desc.tank.capacity_kg);
            ship.state.cargo_kg = cargo_kg.max(0.0);
            ship.weigh(&mut self.lib);
            ship.wake();
        }
    }

    /// Damage: the share of its greatest thrust that a thruster still gives. The flight computer
    /// knows it.
    pub fn limit_thruster(&mut self, id: ShipId, thruster: usize, share: f64) {
        if let Some(ship) = self.ships.get_mut(&id)
            && let Some(limit) = ship.limits.get_mut(thruster)
        {
            *limit = share.clamp(0.0, 1.0);
            ship.wake();
        }
    }

    /// An impulse at a point of the outer frame.
    pub fn push(&mut self, id: ShipId, impulse_n_s: DVec3, at_m: DVec3) {
        if let Some(ship) = self.ships.get_mut(&id) {
            let lever = at_m - ship.weight.centre_out_m();
            ship.state.velocity_m_s += impulse_n_s / ship.weight.mass_kg;
            ship.state.spin_rad_s += ship.weight.spin_from(lever.cross(impulse_n_s));
            ship.wake();
        }
    }

    /// Sets the patch of ground under a key; `None` says that there is no surface in it. Ships
    /// that sleep there wake.
    pub fn set_ground(&mut self, key: GroundKey, patch: Option<Ground>) {
        if let Some(old) = self.take_ground(key) {
            self.wake_near(&old);
        }
        if let Some(ground) = patch {
            self.wake_near(&ground);
            let at = Pose::body_fixed(ground.origin_m, glam::DQuat::IDENTITY);
            let collider = self.lib.insert_collider(
                ColliderBuilder::new(ground.shape.clone())
                    .position(pose_to_lib(&at))
                    .friction(HULL_FRICTION),
                None,
            );
            self.ground.insert(key, ground, collider);
        }
    }

    /// Forgets a patch that went out of reach. A ship that sleeps there sleeps on.
    pub fn drop_ground(&mut self, key: GroundKey) {
        self.take_ground(key);
    }

    /// Holds a ship where it is while its ground is missing; it goes on as it was afterwards.
    pub fn hold(&mut self, id: ShipId, waits: bool) {
        if let Some(ship) = self.ships.get_mut(&id) {
            ship.state.waits_for_ground = waits;
        }
    }

    /// Moves all ships on by `dt_s`.
    pub fn step(&mut self, dt_s: f64, around: &dyn Surroundings) {
        if dt_s <= 0.0 {
            return;
        }
        self.wake_the_threatened();
        let mut moving = Vec::with_capacity(self.ships.len());
        for (id, ship) in &mut self.ships {
            if ship.state.asleep && ship.is_disturbed(around) {
                ship.wake();
            }
            let moves = !ship.state.asleep && !ship.state.waits_for_ground;
            ship.set_moving(&mut self.lib, moves);
            if moves {
                let before = ship.act(*id, &mut self.lib, &self.ground, around, dt_s);
                moving.push(before);
            }
        }
        if moving.is_empty() {
            return;
        }
        self.lib.integration_parameters.dt = dt_s;
        self.lib.step();
        for before in moving {
            if let Some(ship) = self.ships.get_mut(&before.id) {
                ship.read_back(&self.lib, before, around, dt_s);
            }
        }
    }

    fn take_ground(&mut self, key: GroundKey) -> Option<Ground> {
        let (ground, collider) = self.ground.remove(key)?;
        self.lib.remove_collider(collider);
        Some(ground)
    }

    /// Wakes the sleeping ships that another one may run into: a fixed body would take the whole
    /// blow without a move.
    fn wake_the_threatened(&mut self) {
        let coming: Vec<(DVec3, f64)> = self
            .ships
            .values()
            .filter(|s| !s.state.asleep && !s.state.waits_for_ground && !s.is_still())
            .map(|s| {
                let ahead_m = s.state.velocity_m_s.length() * WAKE_AHEAD_S;
                (s.state.pose.position_m, s.reach_m + ahead_m)
            })
            .collect();
        for ship in self.ships.values_mut().filter(|s| s.state.asleep) {
            let at = ship.state.pose.position_m;
            if coming
                .iter()
                .any(|(p, reach_m)| p.distance(at) < reach_m + ship.reach_m)
            {
                ship.wake();
            }
        }
    }

    fn wake_near(&mut self, ground: &Ground) {
        for ship in self.ships.values_mut() {
            if ship.state.asleep && ground.is_near(ship.state.pose.position_m, ship.reach_m) {
                ship.wake();
            }
        }
    }
}

impl Ship {
    fn wake(&mut self) {
        self.state.asleep = false;
        self.still_s = 0.0;
    }

    fn is_disturbed(&self, around: &dyn Surroundings) -> bool {
        self.controls != self.seen
            || self
                .water_heights(around)
                .zip(&self.water_seen)
                .any(|(now, then)| match (now, then) {
                    (Some(now), Some(then)) => (now - then).abs() > WATER_CHANGE_M,
                    (now, then) => now.is_some() != then.is_some(),
                })
    }

    fn water_heights(&self, around: &dyn Surroundings) -> impl Iterator<Item = Option<f64>> {
        self.desc
            .floats
            .iter()
            .map(|f| around.above_water_m(self.state.pose.point_out(f.centre_m)))
    }

    /// A ship that sleeps or waits is a fixed body, which costs nothing and still stops others.
    fn set_moving(&self, lib: &mut PhysicsWorld, moves: bool) {
        let Some(body) = lib.bodies.get_mut(self.body) else {
            return;
        };
        let kind = if moves {
            RigidBodyType::Dynamic
        } else {
            RigidBodyType::Fixed
        };
        if body.body_type() != kind {
            body.set_body_type(kind, true);
        }
    }

    /// Takes over the mass of fuel and cargo.
    fn weigh(&mut self, lib: &mut PhysicsWorld) {
        let state = &mut self.state;
        let old_centre = self.weight.centre_out_m();
        self.weight = Weight::new(&self.desc, state.fuel_kg, state.cargo_kg, &state.pose);
        // The ship moves on as it did, seen from its new centre of mass.
        state.velocity_m_s += state
            .spin_rad_s
            .cross(self.weight.centre_out_m() - old_centre);
        state.mass_kg = self.weight.mass_kg;
        state.centre_of_mass_m = self.weight.centre_m;
        if let Some(body) = lib.bodies.get_mut(self.body) {
            let inertia = math::Matrix::from_cols_array(&self.weight.inertia.to_cols_array());
            body.set_additional_mass_properties(
                MassProperties::with_inertia_matrix(
                    to_lib(self.weight.centre_m),
                    self.weight.mass_kg,
                    inertia,
                ),
                false,
            );
            body.recompute_mass_properties_from_colliders(&lib.colliders);
        }
    }

    fn stands(&self) -> bool {
        self.state.hull_on_ground || self.state.legs.iter().any(|l| l.on_ground)
    }

    fn is_still(&self) -> bool {
        self.state.velocity_m_s.length() < REST_SPEED_M_S
            && self.state.spin_rad_s.length() < REST_SPIN_RAD_S
    }

    /// Runs legs and thrusters and hands all forces to the library.
    fn act(
        &mut self,
        id: ShipId,
        lib: &mut PhysicsWorld,
        ground: &Patches,
        around: &dyn Surroundings,
        dt_s: f64,
    ) -> Before {
        if self.controls != self.seen {
            self.seen = self.controls;
            self.still_s = 0.0;
        }
        self.run_thrusters(lib, dt_s);
        let pose = self.state.pose;
        self.weight.turn_to(&pose);
        let now = Moment {
            pose,
            weight: self.weight,
            velocity_m_s: self.state.velocity_m_s,
            spin_rad_s: self.state.spin_rad_s,
            dt_s,
        };
        let centre = now.weight.centre_out_m();
        let gravity = around.gravity_m_s2(centre, now.velocity_m_s);
        let mut load = Load {
            force_n: gravity * self.weight.mass_kg,
            torque_n_m: DVec3::ZERO,
        };
        for (thruster, state) in self.desc.thrusters.iter().zip(&self.state.thrusters) {
            if state.thrust > 0.0 {
                load.push(
                    pose.dir_out(forces::thrust_n(thruster, state)),
                    pose.point_out(thruster.position_m),
                    &self.weight,
                );
            }
        }
        for (leg, state) in self.desc.legs.iter().zip(&mut self.state.legs) {
            legs::deploy(leg, state, self.controls.gear_down, dt_s);
        }
        let under = legs::push_ship(
            &self.desc.legs,
            &mut self.state.legs,
            &mut self.anchors,
            &now,
            ground,
            &mut load,
        );
        let density = around.air_density_kg_m3(centre);
        forces::air(&self.desc.air, density, &now, &mut load);
        self.state.afloat = forces::water(&self.desc.floats, around, gravity, &now, &mut load);
        if let Some(body) = lib.bodies.get_mut(self.body) {
            body.set_linvel(to_lib(now.velocity_m_s), true);
            body.set_angvel(to_lib(now.spin_rad_s), true);
            body.reset_forces(false);
            body.reset_torques(false);
            if load.force_n.is_finite() && load.torque_n_m.is_finite() {
                body.add_force(to_lib(load.force_n), true);
                body.add_torque(to_lib(load.torque_n_m), true);
            }
        }
        let on_water = (self.state.afloat > 0.0).then(|| -gravity.normalize_or_zero());
        Before {
            id,
            velocity_m_s: now.velocity_m_s,
            gravity_m_s2: gravity,
            out_of: under.or(on_water),
        }
    }

    /// Moves thrust and swing towards their targets, burns fuel and refills on the ground.
    fn run_thrusters(&mut self, lib: &mut PhysicsWorld, dt_s: f64) {
        let engines = self.controls.engines;
        self.state.mode = if engines {
            FlightMode::Manual
        } else {
            FlightMode::Off
        };
        if engines {
            forces::steer(&self.desc, &self.controls, &self.limits, &mut self.targets);
        } else {
            self.targets.fill(ThrusterTarget::default());
        }
        let has_fuel = self.state.fuel_kg > 0.0;
        let mut main_n = 0.0;
        for (i, thruster) in self.desc.thrusters.iter().enumerate() {
            let state = &mut self.state.thrusters[i];
            let mut target = self.targets[i];
            target.thrust = target.thrust.min(self.limits[i]);
            if thruster.main && !has_fuel {
                target.thrust = 0.0;
            }
            forces::follow(thruster, state, target, dt_s);
            if thruster.main {
                main_n += thruster.max_n * state.thrust;
            }
        }
        let tank = &self.desc.tank;
        let mut fuel = (self.state.fuel_kg - main_n * tank.burn_kg_n_s * dt_s).max(0.0);
        if self.refills() {
            fuel = (fuel + REFILL_KG_S * dt_s).min(REFILL_SHARE * tank.capacity_kg);
        }
        if fuel != self.state.fuel_kg {
            self.state.fuel_kg = fuel;
            self.weigh(lib);
        }
    }

    fn refills(&self) -> bool {
        !self.controls.engines
            && self.stands()
            && self.state.fuel_kg < REFILL_SHARE * self.desc.tank.capacity_kg
    }

    /// Takes the result of the library's step.
    fn read_back(
        &mut self,
        lib: &PhysicsWorld,
        before: Before,
        around: &dyn Surroundings,
        dt_s: f64,
    ) {
        let Some(body) = lib.bodies.get(self.body) else {
            return;
        };
        self.state.pose.position_m = from_lib(body.translation());
        self.state.pose.orientation = rotation_from_lib(*body.rotation());
        self.state.velocity_m_s = from_lib(body.linvel());
        self.state.spin_rad_s = from_lib(body.angvel());
        self.weight.turn_to(&self.state.pose);
        let acceleration = (self.state.velocity_m_s - before.velocity_m_s) / dt_s;
        let felt = acceleration - before.gravity_m_s2;
        self.state.felt_m_s2 = self.state.pose.dir_in(felt);

        let mut hull_push = DVec3::ZERO;
        self.state.hull_on_ground = false;
        for &hull in body.colliders() {
            for pair in lib.narrow_phase.contact_pairs_with(hull) {
                if pair.total_impulse_magnitude() <= 0.0 {
                    continue;
                }
                let (other, sign) = if pair.collider1 == hull {
                    (pair.collider2, -1.0)
                } else {
                    (pair.collider1, 1.0)
                };
                // Only the ground has no body.
                if lib
                    .colliders
                    .get(other)
                    .is_some_and(|c| c.parent().is_none())
                {
                    self.state.hull_on_ground = true;
                    hull_push += from_lib(pair.total_impulse()) * sign;
                }
            }
        }
        let on_hull = self
            .state
            .hull_on_ground
            .then(|| hull_push.normalize_or_zero());
        self.note_touch(on_hull.or(before.out_of), before.velocity_m_s, dt_s);
        self.rest(before.gravity_m_s2, around, dt_s);
    }

    fn note_touch(&mut self, out_of: Option<DVec3>, velocity_m_s: DVec3, dt_s: f64) {
        self.clear_s = match (out_of, self.clear_s) {
            (Some(out), Some(clear_s)) => {
                if clear_s > BOUNCE_S {
                    self.state.touchdowns += 1;
                    self.state.touchdown_m_s = (-velocity_m_s.dot(out)).max(0.0);
                }
                Some(0.0)
            }
            (Some(_), None) => Some(0.0),
            (None, clear_s) => Some(clear_s.unwrap_or(f64::INFINITY) + dt_s),
        };
    }

    /// Lets the ship fall asleep once nothing moves for a while.
    fn rest(&mut self, gravity_m_s2: DVec3, around: &dyn Surroundings, dt_s: f64) {
        let state = &self.state;
        let still = (self.stands() || state.afloat > 0.0)
            && self.is_still()
            && !self.refills()
            && (self.desc.thrusters.iter().zip(&state.thrusters))
                .zip(&self.targets)
                .all(|((thruster, now), target)| forces::is_idle(thruster, now, *target))
            && state
                .legs
                .iter()
                .all(|l| l.out == f64::from(u8::from(self.controls.gear_down)));
        self.still_s = if still { self.still_s + dt_s } else { 0.0 };
        if self.still_s >= REST_S {
            self.water_seen = self.water_heights(around).collect();
            self.state.asleep = true;
            self.state.velocity_m_s = DVec3::ZERO;
            self.state.spin_rad_s = DVec3::ZERO;
            self.state.felt_m_s2 = self.state.pose.dir_in(-gravity_m_s2);
        }
    }
}
