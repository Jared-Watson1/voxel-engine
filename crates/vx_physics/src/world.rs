//! The one world of all ships and the step that moves them (D81, D82).

use std::collections::BTreeMap;
use std::ops::Range;

use glam::DVec3;
use rapier3d_f64::dynamics::{MassProperties, RigidBodyBuilder, RigidBodyHandle, RigidBodyType};
use rapier3d_f64::geometry::ColliderBuilder;
use rapier3d_f64::math;
use rapier3d_f64::pipeline::PhysicsWorld;
use vx_core::Pose;

use crate::aim;
use crate::allocate::Balance;
use crate::computer::{Answer, Computer, LEGS_IN_M_S};
use crate::forces::{self, Load, Moment, ThrusterTarget, Weight};
use crate::ground::{Bounds, Ground, Patches, from_lib, pose_to_lib, rotation_from_lib, to_lib};
use crate::guide::Guide;
use crate::legs::{self, Anchor};
use crate::lookout::{self, Senses};
use crate::plan::Plan;
use crate::{
    Controls, Course, CourseEnd, FlightMode, GroundKey, LegState, Progress, Refusal, ShipDesc,
    ShipId, ShipState, Surroundings, ThrusterState,
};

/// A ship slower than this for [`REST_S`] while something carries it falls asleep.
const REST_SPEED_M_S: f64 = 0.005;
const REST_SPIN_RAD_S: f64 = 0.05 * std::f64::consts::PI / 180.0;
const REST_S: f64 = 1.0;
/// Change of the water's height that wakes a ship.
const WATER_CHANGE_M: f64 = 1.0e-3;
/// A ship that may reach a sleeping one within this time wakes it.
const WAKE_AHEAD_S: f64 = 0.1;
/// Ground this near a ship's reach is handed to the library, and taken back at twice that.
const NEAR_M: f64 = 2.0;
/// Friction between hull and ground.
const HULL_FRICTION: f64 = 0.6;
/// A touch sooner than this after the last one is a bounce.
const BOUNCE_S: f64 = 1.0;
/// Refuelling on the ground with the engines off, and the share of the tank it goes up to.
const REFILL_KG_S: f64 = 20.0;
const REFILL_SHARE: f64 = 0.25;
/// A ship taken back from a course loses the strength of that in this time.
const HANDS_OVER_S: f64 = 3.0;
/// But for a fall that takes more than the first of these shares of what it may brake with by hand,
/// and all of it from the second on.
const CATCHES: [f64; 2] = [0.55, 0.85];
/// A course is taken with this much more fuel than it is to burn.
const SPARE_FUEL: f64 = 1.1;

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
    /// Share of its thrust that each thruster still gives, and what of that the tank allows.
    limits: Vec<f64>,
    fuelled: Vec<f64>,
    balance: Balance,
    targets: Vec<ThrusterTarget>,
    computer: Computer,
    anchors: Vec<Anchor>,
    still_s: f64,
    /// Seconds since the ship last touched ground or water, endless if it did not since it was
    /// placed; `None` before its first step there, when standing is no touch down.
    clear_s: Option<f64>,
    /// Height of the floats above the water when the ship fell asleep.
    water_seen: Vec<Option<f64>>,
    docked: bool,
    /// Where the last dock let the ship go, body fixed at the centre of mass, and the way it did.
    let_go: Option<(DVec3, DVec3)>,
    guide: Option<Guide>,
    /// See [`Senses::strong`].
    strong: f64,
    throttle: f64,
    /// The pilot steered by a direction in the last step, see [`Senses::steered`].
    steered: bool,
}

/// What of a ship the reading of a step's result needs from before it.
struct Before {
    id: ShipId,
    velocity_m_s: DVec3,
    gravity_m_s2: DVec3,
    /// Out of the ground or water that carries the ship.
    out_of: Option<DVec3>,
    spin_rad_s: DVec3,
    /// What the thrusters give in the step.
    thrust: Load,
}

/// All ships and the ground under them.
pub struct Physics {
    lib: PhysicsWorld,
    ships: BTreeMap<ShipId, Ship>,
    ground: Patches,
    /// Where patches lay that went away under a sleeping ship, until their key is set again.
    dropped: BTreeMap<GroundKey, Bounds>,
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
            dropped: BTreeMap::new(),
            next_id: 0,
        }
    }

    /// Adds a ship at rest with a full tank, no cargo and its legs out.
    pub fn add_ship(&mut self, mut desc: ShipDesc, pose: Pose) -> ShipId {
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
        desc.handling = desc.handling.checked();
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
            height_m: 0.0,
            asleep: false,
            waits_for_ground: false,
            touchdown_m_s: 0.0,
            touchdowns: 0,
            too_steep: false,
            course: None,
            course_end: None,
        };
        let mut ship = Ship {
            controls: Controls::default(),
            seen: Controls::default(),
            body,
            reach_m,
            weight,
            limits: vec![1.0; desc.thrusters.len()],
            fuelled: vec![1.0; desc.thrusters.len()],
            balance: Balance::default(),
            targets: vec![ThrusterTarget::default(); desc.thrusters.len()],
            computer: Computer::default(),
            anchors: vec![None; desc.legs.len()],
            still_s: 0.0,
            clear_s: None,
            water_seen: Vec::new(),
            docked: false,
            let_go: None,
            strong: 0.0,
            throttle: 1.0,
            steered: false,
            guide: None,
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
            self.wake_neighbours(ship.state.pose.position_m, ship.reach_m);
        }
    }

    pub fn ship(&self, id: ShipId) -> Option<&ShipState> {
        self.ships.get(&id).map(|s| &s.state)
    }

    /// Where the flight computer of a ship will ask for the ground in `steps` from now, 1 being the
    /// next, should the ship fly on as it does, and how far from the ship: for surroundings that
    /// make their ground ahead of time. Nothing for a ship that goes nowhere.
    pub fn looks_ahead(&self, id: ShipId, steps: Range<u32>, dt_s: f64) -> Vec<(DVec3, f64)> {
        let lookout = self.ships.get(&id).and_then(|s| s.computer.lookout());
        lookout.map_or_else(Vec::new, |l| l.soon(steps, dt_s))
    }

    pub fn desc(&self, id: ShipId) -> Option<&ShipDesc> {
        self.ships.get(&id).map(|s| &s.desc)
    }

    /// The controls, held until changed. The next step wakes the ship if they did change.
    pub fn controls_mut(&mut self, id: ShipId) -> Option<&mut Controls> {
        self.ships.get_mut(&id).map(|s| &mut s.controls)
    }

    /// Puts a ship somewhere else, without a turn. Fuel, cargo, legs and thrusters stay; a course
    /// ends.
    pub fn place(&mut self, id: ShipId, pose: Pose, velocity_m_s: DVec3) {
        if !(pose.position_m.is_finite()
            && pose.orientation.is_finite()
            && velocity_m_s.is_finite())
        {
            return;
        }
        let Some(ship) = self.ships.get_mut(&id) else {
            return;
        };
        let (left_m, reach_m) = (ship.state.pose.position_m, ship.reach_m);
        ship.state.pose = pose;
        ship.state.velocity_m_s = velocity_m_s;
        ship.state.spin_rad_s = DVec3::ZERO;
        ship.weight.turn_to(&pose);
        ship.anchors.fill(None);
        ship.clear_s = None;
        ship.computer.reset();
        ship.end_course(CourseEnd::TakenBack);
        ship.state.hull_on_ground = false;
        ship.state.afloat = 0.0;
        for leg in &mut ship.state.legs {
            leg.on_ground = false;
            leg.pressed_m = 0.0;
        }
        ship.wake();
        if let Some(body) = self.lib.bodies.get_mut(ship.body) {
            body.set_position(pose_to_lib(&pose), false);
        }
        self.wake_neighbours(left_m, reach_m);
    }

    pub fn load(&mut self, id: ShipId, fuel_kg: f64, cargo_kg: f64) {
        if !(fuel_kg.is_finite() && cargo_kg.is_finite()) {
            return;
        }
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
        if !(impulse_n_s.is_finite() && at_m.is_finite()) {
            return;
        }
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
        let old = self.take_ground(key).map(|g| g.bounds());
        if let Some(old) = old.or(self.dropped.remove(&key)) {
            self.wake_near(&old);
        }
        if let Some(ground) = patch {
            self.wake_near(&ground.bounds());
            self.ground.insert(key, ground);
        }
    }

    /// Forgets a patch that went out of reach. A ship that sleeps there sleeps on.
    pub fn drop_ground(&mut self, key: GroundKey) {
        if let Some(bounds) = self.take_ground(key).map(|g| g.bounds())
            && (self.ships.values()).any(|s| s.state.asleep && s.is_near(&bounds))
        {
            self.dropped.insert(key, bounds);
        }
    }

    /// Holds a ship where it is while its ground is missing; it goes on as it was afterwards.
    pub fn hold(&mut self, id: ShipId, waits: bool) {
        if let Some(ship) = self.ships.get_mut(&id) {
            ship.state.waits_for_ground = waits;
        }
    }

    /// Sends a ship on a course, or says why not. A course on its way gives way to the new one. A
    /// ship that is held goes once it may move. A course needs [`Controls::engines`] on: it never
    /// starts them, and gives up after some minutes without them.
    pub fn set_course(
        &mut self,
        id: ShipId,
        course: Course,
        around: &dyn Surroundings,
    ) -> Result<Progress, Refusal> {
        let ship = self.ships.get(&id).ok_or(Refusal::NoShip)?;
        if ship.docked {
            return Err(Refusal::Docked);
        }
        let (mut guide, plan) = ship.plan(course, &self.ground, around)?;
        guide.follow_plan(plan);
        let progress = guide.progress();
        if let Some(ship) = self.ships.get_mut(&id) {
            ship.guide = Some(guide);
            ship.computer.begin_course();
            ship.state.course = Some(progress);
            ship.state.course_end = None;
            ship.wake();
        }
        Ok(progress)
    }

    /// The fuel in kilograms that a course needs from where the ship is, with a tenth to spare
    /// (D97), or why it would not be taken. A ship may ask while it is docked.
    pub fn course_needs(
        &self,
        id: ShipId,
        course: Course,
        around: &dyn Surroundings,
    ) -> Result<f64, Refusal> {
        let ship = self.ships.get(&id).ok_or(Refusal::NoShip)?;
        let (_, plan) = ship.plan(course, &self.ground, around)?;
        Ok(SPARE_FUEL * plan.fuel_kg)
    }

    /// The way that a ship on a course still has before it, as points in the frame of the ships from
    /// where it is to the goal. Empty without a course.
    pub fn way_ahead(&self, id: ShipId) -> Vec<DVec3> {
        let Some(ship) = self.ships.get(&id) else {
            return Vec::new();
        };
        let guide = ship.guide.as_ref();
        guide.map_or_else(Vec::new, |g| g.way_ahead(ship.state.pose.position_m))
    }

    /// Gives the ship back to the pilot. It goes on as it flies, but for a speed above that of an
    /// orbit (see [`FlightMode::Fast`]).
    pub fn end_course(&mut self, id: ShipId) {
        if let Some(ship) = self.ships.get_mut(&id) {
            ship.end_course(CourseEnd::TakenBack);
        }
    }

    /// Holds a ship at a pose, in mode [`FlightMode::Docked`], until [`Physics::undock`]. A course
    /// has arrived with that.
    pub fn dock(&mut self, id: ShipId, pose: Pose) {
        if let Some(ship) = self.ships.get_mut(&id) {
            ship.end_course(CourseEnd::Arrived);
        }
        self.place(id, pose, DVec3::ZERO);
        if let Some(ship) = self.ships.get_mut(&id) {
            ship.docked = true;
            ship.let_go = None;
            ship.state.mode = FlightMode::Docked;
            ship.state.felt_m_s2 = DVec3::ZERO;
            for thruster in &mut ship.state.thrusters {
                thruster.thrust = 0.0;
            }
        }
    }

    /// Lets a docked ship go with a velocity. A course set near the dock first goes on that way,
    /// until the ship may turn beside what it was docked at.
    pub fn undock(&mut self, id: ShipId, velocity_m_s: DVec3) {
        if let Some(ship) = self.ships.get_mut(&id)
            && ship.docked
        {
            ship.docked = false;
            let out = velocity_m_s.try_normalize();
            ship.let_go = out.map(|out| (ship.weight.centre_out_m(), out));
            ship.state.velocity_m_s = velocity_m_s;
            ship.wake();
        }
    }

    /// Moves all ships on by `dt_s`.
    pub fn step(&mut self, dt_s: f64, around: &dyn Surroundings) {
        if dt_s <= 0.0 {
            return;
        }
        self.wake_the_threatened();
        for ship in self.ships.values_mut() {
            if ship.state.asleep && ship.is_disturbed(around) {
                ship.wake();
            }
            ship.set_moving(&mut self.lib);
        }
        if !self.ships.values().any(Ship::moves) {
            return;
        }
        self.lay_ground();
        let mut moving = Vec::with_capacity(self.ships.len());
        for (id, ship) in self.ships.iter_mut().filter(|(_, s)| s.moves()) {
            moving.push(ship.act(*id, &mut self.lib, &self.ground, around, dt_s));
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
        let patch = self.ground.remove(key)?;
        if let Some(collider) = patch.collider {
            self.lib.remove_collider(collider);
        }
        Some(patch.ground)
    }

    /// Hands the library the patches that a moving ship may touch soon and takes back the others.
    fn lay_ground(&mut self) {
        let moving: Vec<(DVec3, f64)> = (self.ships.values())
            .filter(|s| s.moves())
            .map(|s| {
                let ahead_m = s.state.velocity_m_s.length() * WAKE_AHEAD_S;
                (s.state.pose.position_m, s.reach_m + ahead_m + NEAR_M)
            })
            .collect();
        for patch in self.ground.iter_mut() {
            let bounds = patch.ground.bounds();
            let is_within =
                |more_m: f64| (moving.iter()).any(|(p, m)| bounds.distance_m(*p) < m + more_m);
            match patch.collider {
                None if is_within(0.0) => {
                    let at = Pose::body_fixed(patch.ground.origin_m, glam::DQuat::IDENTITY);
                    let collider = ColliderBuilder::new(patch.ground.shape.clone())
                        .position(pose_to_lib(&at))
                        .friction(HULL_FRICTION);
                    patch.collider = Some(self.lib.insert_collider(collider, None));
                }
                Some(collider) if !is_within(NEAR_M) => {
                    self.lib.remove_collider(collider);
                    patch.collider = None;
                }
                _ => {}
            }
        }
    }

    /// Wakes the sleeping ships that another one may run into: a fixed body would take the whole
    /// blow without a move.
    fn wake_the_threatened(&mut self) {
        let coming: Vec<(DVec3, f64)> = self
            .ships
            .values()
            .filter(|s| s.moves() && !s.is_still())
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

    fn wake_near(&mut self, ground: &Bounds) {
        for ship in self.ships.values_mut() {
            if ship.state.asleep && ship.is_near(ground) {
                ship.wake();
            }
        }
    }

    /// Wakes the ships that may have leaned on one that went away.
    fn wake_neighbours(&mut self, left_m: DVec3, reach_m: f64) {
        for ship in self.ships.values_mut() {
            let apart_m = ship.state.pose.position_m.distance(left_m);
            if ship.state.asleep && apart_m <= ship.reach_m + reach_m {
                ship.wake();
            }
        }
    }
}

impl Ship {
    /// A guide for a course and what the course will take, if the ship can fly it.
    fn plan(
        &self,
        course: Course,
        ground: &Patches,
        around: &dyn Surroundings,
    ) -> Result<(Guide, Plan), Refusal> {
        if self.desc.handling.fast.is_none() {
            return Err(Refusal::NoFastFlight);
        }
        let globe = around.globe().ok_or(Refusal::NoPlanet)?;
        if !course.is_finite() {
            return Err(Refusal::NoWay);
        }
        let mut senses = Senses {
            desc: &self.desc,
            state: &self.state,
            weight: &self.weight,
            limits: &self.limits,
            balanced_n: 0.0,
            strong: 1.0,
            throttle: 1.0,
            steered: false,
            ground,
            around,
            dt_s: 0.0,
        };
        senses.balanced_n = Balance::new(&senses).thrust_n;
        let height_m = lookout::height_m(&senses);
        let mut guide = Guide::new(course, &self.controls, &senses, &globe, height_m);
        guide.leave(self.let_go, &senses);
        if !guide.is_open(&globe) {
            return Err(Refusal::NoWay);
        }
        let needs_m_s = guide.orbit_m_s(&globe, self.weight.centre_out_m());
        let top_m_s = self.desc.handling.fast.map_or(0.0, |f| f.top_m_s);
        if needs_m_s > top_m_s {
            return Err(Refusal::TooSlow { needs_m_s, top_m_s });
        }
        let plan = Plan::new(guide.clone(), &senses, &globe, height_m).ok_or(Refusal::NoWay)?;
        let (needs_kg, has_kg) = (SPARE_FUEL * plan.fuel_kg, self.state.fuel_kg);
        if needs_kg > has_kg {
            return Err(Refusal::Fuel { needs_kg, has_kg });
        }
        Ok((guide, plan))
    }

    fn end_course(&mut self, end: CourseEnd) {
        if self.guide.take().is_some() {
            self.state.course = None;
            self.state.course_end = Some(end);
            self.computer.take_back();
        }
    }

    fn wake(&mut self) {
        self.state.asleep = false;
        self.still_s = 0.0;
    }

    fn moves(&self) -> bool {
        !self.state.asleep && !self.state.waits_for_ground && !self.docked
    }

    fn is_near(&self, ground: &Bounds) -> bool {
        ground.distance_m(self.state.pose.position_m) <= self.reach_m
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
    fn set_moving(&self, lib: &mut PhysicsWorld) {
        let Some(body) = lib.bodies.get_mut(self.body) else {
            return;
        };
        let kind = if self.moves() {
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
        self.run_thrusters(lib, ground, around, dt_s);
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
        let gravity = if gravity.is_finite() {
            gravity
        } else {
            DVec3::ZERO
        };
        // The turning of the planet acts on the speed in the middle of the step. Taken at its
        // start it would feed an orbit energy.
        let gravity = if around.globe().is_some() {
            let middle = around.gravity_m_s2(centre, now.velocity_m_s + gravity * (0.5 * dt_s));
            if middle.is_finite() { middle } else { gravity }
        } else {
            gravity
        };
        let mut load = Load::default();
        for (thruster, state) in self.desc.thrusters.iter().zip(&self.state.thrusters) {
            if state.thrust > 0.0 {
                load.push(
                    pose.dir_out(forces::thrust_n(thruster, state)),
                    pose.point_out(thruster.position_m),
                    &self.weight,
                );
            }
        }
        let thrust = load;
        load.force_n += gravity * self.weight.mass_kg;
        let down = self.legs_go_down();
        for (leg, state) in self.desc.legs.iter().zip(&mut self.state.legs) {
            legs::deploy(leg, state, down, dt_s);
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
            spin_rad_s: now.spin_rad_s,
            thrust,
        }
    }

    /// Moves thrust and swing towards their targets, burns fuel and refills at rest.
    fn run_thrusters(
        &mut self,
        lib: &mut PhysicsWorld,
        ground: &Patches,
        around: &dyn Surroundings,
        dt_s: f64,
    ) {
        let globe = around.globe();
        if (self.guide.as_mut()).is_some_and(|g| globe.is_none() || g.is_taken(&self.controls)) {
            self.end_course(CourseEnd::TakenBack);
        }
        self.hold_back(around, dt_s);
        // An empty tank leaves the main thrusters a share (D97).
        let has_fuel = self.state.fuel_kg > 0.0;
        let reserve = self.reserve();
        for (i, thruster) in self.desc.thrusters.iter().enumerate() {
            self.fuelled[i] = if thruster.main {
                self.limits[i] * reserve * self.throttle
            } else {
                self.limits[i]
            };
        }
        let mut senses = Senses {
            desc: &self.desc,
            state: &self.state,
            weight: &self.weight,
            limits: &self.fuelled,
            balanced_n: self.balance.thrust_n,
            strong: self.strong,
            throttle: self.throttle,
            steered: false,
            ground,
            around,
            dt_s,
        };
        if self.desc.handling.fast.is_some() && !self.balance.holds(&senses) {
            self.balance = Balance::new(&senses);
            senses.balanced_n = self.balance.thrust_n;
        }
        // Never on a course, which flies the ship as it is described.
        self.steered = self.guide.is_none()
            && self.controls.computer
            && (senses.up()).is_some_and(|(up, _)| aim::heading(self.controls.aim, up).is_some());
        senses.steered = self.steered;
        let (mode, flown_by_m) = if self.controls.engines {
            let guide = self.guide.as_mut();
            (self.computer).steer(&self.controls, &senses, &mut self.targets, guide)
        } else {
            self.computer.reset();
            self.targets.fill(ThrusterTarget::default());
            (FlightMode::Off, None)
        };
        let height_m = flown_by_m.unwrap_or_else(|| lookout::height_m(&senses));
        let mut ended = None;
        if let (Some(guide), Some(globe)) = (&mut self.guide, &globe) {
            guide.count(&senses, globe);
            self.state.course = Some(guide.progress());
            ended = guide.ended;
        }
        if let Some(end) = ended {
            self.end_course(end);
            let centre_m = self.weight.centre_out_m().length();
            // Far up the speed may be what holds the ship there.
            let is_free = globe.is_some_and(|g| centre_m > g.radius_m + g.free_m);
            if end == CourseEnd::NoProgress && !is_free {
                self.computer.stop();
            }
        }
        self.state.mode = mode;
        self.state.height_m = height_m;
        self.state.too_steep = self.computer.too_steep();
        let mut main_n = 0.0;
        for (i, thruster) in self.desc.thrusters.iter().enumerate() {
            let state = &mut self.state.thrusters[i];
            let mut target = self.targets[i];
            target.thrust = target.thrust.min(self.fuelled[i]);
            forces::follow(thruster, state, target, self.steered, dt_s);
            if thruster.main && !has_fuel {
                state.thrust = state.thrust.min(self.fuelled[i]);
            }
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

    /// By hand the engines give no more than suits the keys (D93). A ship taken back from its course
    /// comes down to that whatever the keys do, but keeps what it needs to end a fall in time.
    fn hold_back(&mut self, around: &dyn Surroundings, dt_s: f64) {
        let share = self.desc.handling.by_hand.thrust_share;
        let state = &self.state;
        self.strong = if (self.guide.as_mut()).is_some_and(|g| !g.rights(state)) {
            1.0
        } else if self.strong > 0.0 {
            let needs = self.falls_with(around, share).min(self.strong);
            (self.strong - dt_s / HANDS_OVER_S).max(needs)
        } else {
            0.0
        };
        self.throttle = share + (1.0 - share) * self.strong;
    }

    /// The share of their thrust that the tank leaves the main thrusters.
    fn reserve(&self) -> f64 {
        if self.state.fuel_kg > 0.0 {
            1.0
        } else {
            self.desc.tank.reserve_thrust.clamp(0.0, 1.0)
        }
    }

    /// The strength that it takes to end the fall there is before the ground, with engines that give
    /// `share` of their thrust by hand.
    fn falls_with(&self, around: &dyn Surroundings, share: f64) -> f64 {
        let centre_m = self.weight.centre_out_m();
        let velocity = self.state.velocity_m_s;
        let gravity = around.gravity_m_s2(centre_m, velocity);
        let sink = velocity.dot(gravity.normalize_or_zero());
        if sink <= 0.0 {
            return 0.0;
        }
        let engines = self.desc.thrusters.iter().zip(&self.limits);
        let thrust_n: f64 = (engines.filter(|(t, _)| t.main))
            .map(|(t, limit)| t.max_n * limit)
            .sum();
        let brakes =
            (share * self.reserve() * thrust_n / self.weight.mass_kg - gravity.length()).max(1.0);
        let takes = sink * sink / (2.0 * self.state.height_m.max(1.0));
        let [from, to] = CATCHES;
        ((takes / brakes - from) / (to - from)).clamp(0.0, 1.0)
    }

    /// The lever, but fast air keeps the legs in.
    fn legs_go_down(&self) -> bool {
        self.controls.gear_down && self.state.velocity_m_s.length() < LEGS_IN_M_S
    }

    fn refills(&self) -> bool {
        !self.controls.engines
            && (self.stands() || self.state.afloat > 0.0)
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
        let mass = self.weight.mass_kg;
        let answer = Answer {
            thrust_m_s2: before.thrust.force_n / mass,
            thrust_rad_s2: self.weight.spin_from(before.thrust.torque_n_m),
            ship_m_s2: felt,
            ship_rad_s2: (self.state.spin_rad_s - before.spin_rad_s) / dt_s,
        };
        let contact = self.stands() || self.state.afloat > 0.0;
        let is_fast = self.desc.handling.fast.is_some();
        self.computer.learn(&answer, contact, is_fast, dt_s);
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
                .all(|((thruster, now), target)| {
                    forces::is_idle(thruster, now, *target, self.steered)
                })
            && state
                .legs
                .iter()
                .all(|l| l.out == f64::from(u8::from(self.legs_go_down())));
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

/// What the tests of the fast law look at.
#[cfg(test)]
pub(crate) struct Inside {
    /// Speed along the flight, acceleration down, and the greatest sink.
    pub limits: crate::fast::Limits,
    pub sink_m_s: f64,
    pub nose_rad: f64,
    pub lined_up: bool,
    /// Push of the air and the greatest thrust, per kilogram.
    pub air_m_s2: f64,
    pub thrust_m_s2: f64,
    pub off_rad: DVec3,
    /// The acceleration that the fast law wishes for.
    pub wished_m_s2: DVec3,
}

#[cfg(test)]
impl Physics {
    pub(crate) fn inside(&self, id: ShipId, around: &dyn Surroundings) -> Option<Inside> {
        let ship = self.ships.get(&id)?;
        let senses = Senses {
            desc: &ship.desc,
            state: &ship.state,
            weight: &ship.weight,
            limits: &ship.fuelled,
            balanced_n: ship.balance.thrust_n,
            strong: ship.strong,
            throttle: ship.throttle,
            steered: ship.steered,
            ground: &self.ground,
            around,
            dt_s: 1.0 / 120.0,
        };
        let (up, _) = senses.up()?;
        let height_m = lookout::height_m(&senses);
        let place = crate::fast::Place::new(&senses, ship.desc.handling.fast?, up, height_m);
        let flight = ship.state.velocity_m_s.normalize_or(up);
        Some(Inside {
            limits: crate::fast::limits(&senses, flight, -up)?,
            sink_m_s: place.sink_after(0.0),
            air_m_s2: crate::fast::air(&senses).0.length(),
            thrust_m_s2: senses.thrust_n() / senses.weight.mass_kg,
            off_rad: ship.computer.fast().map_or(DVec3::ZERO, |f| f.off_rad()),
            lined_up: ship.computer.fast().is_some_and(|f| f.is_lined_up()),
            nose_rad: ship.computer.fast().map_or(0.0, |f| f.nose_rad()),
            wished_m_s2: ship.computer.fast().map_or(DVec3::ZERO, |f| f.accel_m_s2),
        })
    }
}
