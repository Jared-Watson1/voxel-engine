//! What goes into a step and what comes out of it, in plain types: no type of the physics
//! library leaves this crate (D81).

use glam::DVec3;
use vx_core::Pose;

use crate::{CourseEnd, Progress};

/// A ship of a [`Physics`](crate::Physics) world.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ShipId(pub u32);

/// Speed over the ground above which a ship is on its way somewhere.
const ON_ITS_WAY_M_S: f64 = 30.0;

/// A planet that turns, centred on the origin of the frame the ships move in, which turns with it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Globe {
    pub radius_m: f64,
    pub mu_m3_s2: f64,
    pub spin_rad_s: DVec3,
    /// No ground reaches higher over the radius than this.
    pub clear_m: f64,
    /// From this height up a free body moves as the turning of the frame has it in full (D92).
    pub free_m: f64,
}

/// The world around the ships, all positions in the frame the ships move in.
pub trait Surroundings {
    /// Acceleration of a free body at `p_m` that moves at `v_m_s`. Near the ground the planet's
    /// gravity alone; the velocity is there for the turning planet, which orbit needs (D89).
    fn gravity_m_s2(&self, p_m: DVec3, v_m_s: DVec3) -> DVec3;
    fn air_density_kg_m3(&self, p_m: DVec3) -> f64;
    /// Height of `p_m` above the water over or under it; `None` where there is no water.
    fn above_water_m(&self, p_m: DVec3) -> Option<f64>;
    /// Height of `p_m` above the ground straight below, edits left out.
    fn above_ground_m(&self, p_m: DVec3) -> f64;
    /// The planet to orbit; without one there is no fast flight and no course.
    fn globe(&self) -> Option<Globe> {
        None
    }
}

/// What the pilot asks for, held until changed. Axes are -1 to 1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Controls {
    /// The engines run. Off, the ship only has its weight, its legs and the air.
    pub engines: bool,
    /// The flight computer; off, the axes are thrust and torque themselves.
    pub computer: bool,
    pub gear_down: bool,
    pub ahead: f64,
    pub starboard: f64,
    pub up: f64,
    /// Turn to starboard about the ship's up.
    pub turn: f64,
    /// Nose up. Read with the computer off.
    pub pitch: f64,
    /// Roll to starboard. Read with the computer off.
    pub roll: f64,
    pub boost: bool,
    /// The direction to come round to and to fly along, in the frame the ships move in (D109). Read
    /// in the air with the computer on, where it takes the place of `turn` and, with `up` at rest,
    /// climbs and dives. What is no direction, and what points nearly straight up or down, is left
    /// out.
    pub aim: Option<DVec3>,
}

impl Default for Controls {
    fn default() -> Self {
        Self {
            engines: false,
            computer: true,
            gear_down: true,
            ahead: 0.0,
            starboard: 0.0,
            up: 0.0,
            turn: 0.0,
            pitch: 0.0,
            roll: 0.0,
            boost: false,
            aim: None,
        }
    }
}

/// What the flight computer does, for the panel (D78).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlightMode {
    /// Engines off.
    Off,
    /// The computer is off.
    Manual,
    /// On the ground or on the water with the engines on and no wish to climb.
    Landed,
    /// Near the ground: stands still over it, limits the sink rate.
    Hover,
    /// In the air: holds height, heading and speed.
    Cruise,
    /// High up, where the speed may rise far beyond the boost (D93). Without [`Controls::boost`] a
    /// ship faster than the round orbit at its height slows down to that, also when it is taken from
    /// a course.
    Fast,
    /// Falling freely round the planet, engines idle (D94).
    Orbit,
    /// Held at another ship (D99).
    Docked,
}

/// A thruster as it is now.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ThrusterState {
    /// Share of its greatest thrust.
    pub thrust: f64,
    pub swing_rad: f64,
}

/// A leg as it is now.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LegState {
    /// 0 stowed, 1 out.
    pub out: f64,
    /// How far the strut is pressed in.
    pub pressed_m: f64,
    pub on_ground: bool,
}

/// A ship after a step.
#[derive(Debug, Clone, PartialEq)]
pub struct ShipState {
    pub pose: Pose,
    /// Velocity of the centre of mass.
    pub velocity_m_s: DVec3,
    /// Turn rate about the outer axes.
    pub spin_rad_s: DVec3,
    /// Acceleration without gravity, in ship axes: what a passenger would feel.
    pub felt_m_s2: DVec3,
    pub thrusters: Vec<ThrusterState>,
    pub legs: Vec<LegState>,
    pub fuel_kg: f64,
    pub cargo_kg: f64,
    pub mass_kg: f64,
    pub centre_of_mass_m: DVec3,
    pub mode: FlightMode,
    /// The hull, and not only the legs, touches the ground.
    pub hull_on_ground: bool,
    /// Share of the float volume under water.
    pub afloat: f64,
    /// Height of the soles, or of the hull where it is lower, over the ground or the
    /// water, whichever is higher, near the ground with its edits: what the flight computer flies
    /// by. 0 until the first step.
    pub height_m: f64,
    /// At rest: a step changes nothing until the controls, the ground or a push wake it.
    pub asleep: bool,
    /// The ground under the ship is not there yet, so the ship is held where it is.
    pub waits_for_ground: bool,
    /// Speed into the ground or the water at the last touch down.
    pub touchdown_m_s: f64,
    /// Touch downs so far; a bounce within a second does not count again.
    pub touchdowns: u32,
    /// The ship slid on its legs where it tried to land, or came down on a face or beside an edge
    /// where it cannot stand on them, so the flight computer took it up again and hovers. Holds
    /// until the pilot gives the up or down key anew, or flies on.
    pub too_steep: bool,
    /// The course the ship flies by itself.
    pub course: Option<Progress>,
    /// How the last course ended, until the next one.
    pub course_end: Option<CourseEnd>,
}

impl ShipState {
    /// The way over the ground, level, that a pilot who begins to steer for a direction starts from,
    /// so that the ship flies on as it does: a course brakes with the nose behind (D93). `None` where
    /// the nose is the better start, slow or free over the planet, where it turns without the way.
    pub fn steers_from(&self, globe: Option<Globe>) -> Option<DVec3> {
        let globe = globe?;
        let up = self.pose.position_m.try_normalize()?;
        let level = self.velocity_m_s - up * self.velocity_m_s.dot(up);
        let is_low = self.pose.position_m.length() < globe.radius_m + globe.free_m;
        (is_low && level.length() > ON_ITS_WAY_M_S).then(|| level.normalize())
    }
}

/// The place of a ship's parts of the ground (D87): the collision mesh of one patch of terrain
/// under a key the caller chooses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GroundKey(pub [i32; 4]);
