//! Courses: a target the ship flies to by itself (D95), given as plain heights and places.

use glam::DVec3;
use vx_core::Pose;

/// Where a ship flies by itself.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Course {
    /// A round orbit this high over the planet's radius.
    Orbit { height_m: f64 },
    /// A pose that stands still in the frame the ships move in. The ship lines up at `pose` moved
    /// by `from_m`, then closes in and stops. Both must lie at least 1.5 km over the highest
    /// ground ([`crate::Globe::clear_m`]).
    Meet { pose: Pose, from_m: DVec3 },
    /// Down to a place on the ground, with the ship's origin over it and the bow along `ahead`.
    Land { at_m: DVec3, ahead: DVec3 },
}

impl Course {
    pub(crate) fn is_finite(&self) -> bool {
        match self {
            Self::Orbit { height_m } => height_m.is_finite(),
            Self::Meet { pose, from_m } => {
                pose.position_m.is_finite() && pose.orientation.is_finite() && from_m.is_finite()
            }
            Self::Land { at_m, ahead } => at_m.is_finite() && ahead.is_finite(),
        }
    }
}

/// What a course does now, in the order of a whole flight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Phase {
    /// Off the ground, straight up.
    Lift,
    /// Up until no ground can be in the way.
    Climb,
    /// On the way with the thrust ahead.
    Go,
    /// The ship turns to slow down.
    TurnRound,
    Brake,
    /// The last stretch, slow.
    Approach,
    /// Coming to rest on the ground, in the orbit or at the pose.
    Settle,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Progress {
    pub course: Course,
    pub phase: Phase,
    pub left_s: f64,
    /// Way left along the path.
    pub left_m: f64,
    /// Share of the whole course that is done, 0 at its start and 1 on arrival. It never falls (D103).
    pub done: f64,
}

/// How the last course ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CourseEnd {
    Arrived,
    /// The pilot took the ship.
    TakenBack,
    /// The place does not take the ship, which hovers over it.
    CannotLand,
    /// The ship came no nearer for minutes. It stops, or above [`crate::Globe::free_m`] keeps its
    /// speed over the ground.
    NoProgress,
}

/// Why a course is not taken.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
pub enum Refusal {
    #[error("no such ship")]
    NoShip,
    #[error("nothing to fly around here")]
    NoPlanet,
    #[error("the ship has no fast flight")]
    NoFastFlight,
    #[error("the ship is docked")]
    Docked,
    #[error("the orbit needs {needs_m_s:.0} m/s, the ship flies {top_m_s:.0} m/s")]
    TooSlow { needs_m_s: f64, top_m_s: f64 },
    #[error("{needs_kg:.0} kg of fuel needed, {has_kg:.0} kg in the tank")]
    Fuel { needs_kg: f64, has_kg: f64 },
    /// It would take hours, the pose to meet lies where ground may be, or the course is not finite.
    #[error("the ship would not get there")]
    NoWay,
}
