//! A direction to steer for (D109): what the pilot looks at, as both flight laws read it.

use glam::DVec3;
use rapier3d_f64::na::RealField;

use crate::computer::{smooth, tan};
use crate::lookout::level;

/// A direction nearer than this to straight up or down has no heading.
const LEAST_LEVEL_RAD: f64 = 0.05;
/// So close to behind the ship goes on round the way it turns already.
const BEHIND_RAD: f64 = 3.0;
/// Turn per radian off the direction, and share of the acceleration that ends a turn.
const TURN_GAIN: f64 = 1.5;
const TURN_ENDS_SHARE: f64 = 0.8;
/// While the key ahead is held a ship goes only so fast that it comes round to the direction in this
/// time, but never slower than this for it.
const ROUND_WITHIN_S: f64 = 12.0;
const ROUND_AT_M_S: f64 = 60.0;
/// Pitch that still counts as level, and the one from which all of it counts.
const LEVEL_PITCH_RAD: [f64; 2] = [0.05, 0.1];
/// Speed over the ground from which a pitch climbs or dives, and that from which it does so fully.
const PITCH_FROM_M_S: [f64; 2] = [10.0, 25.0];

/// How far the nose points along a climb or a dive, and how fast it follows, per second.
const MOST_NOSE_RAD: f64 = 0.3;
const NOSE_RATE: f64 = 1.5;

/// How far a direction is off the bow, and over the horizon.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Steer {
    /// To port above 0.
    pub off_rad: f64,
    pub pitch_rad: f64,
}

/// The level part of a direction, as a unit vector. `None` for what is no direction, or has no
/// heading.
pub(crate) fn heading(aim: Option<DVec3>, up: DVec3) -> Option<DVec3> {
    let flat = level(aim?.try_normalize()?, up);
    (flat.length() >= LEAST_LEVEL_RAD).then(|| flat.normalize())
}

/// `bow` and `up` are unit vectors at right angles.
pub(crate) fn steer(aim: Option<DVec3>, bow: DVec3, up: DVec3) -> Option<Steer> {
    let heading = heading(aim, up)?;
    let high = aim?.normalize().dot(up);
    Some(Steer {
        off_rad: to_port_rad(bow, heading, up),
        pitch_rad: RealField::atan2(high, (1.0 - high * high).max(0.0).sqrt()),
    })
}

/// The angle about `up` from one level unit vector to another.
pub(crate) fn to_port_rad(from: DVec3, to: DVec3, up: DVec3) -> f64 {
    RealField::atan2(to.dot(up.cross(from)), to.dot(from))
}

/// The turn, to port above 0, that takes back `off_rad` and can end there.
pub(crate) fn turn_rate(off_rad: f64, most_rad_s: f64, accel_rad_s2: f64) -> f64 {
    let off = off_rad.abs();
    let ends = (2.0 * TURN_ENDS_SHARE * accel_rad_s2 * off).sqrt();
    let rate = most_rad_s.min(TURN_GAIN * off).min(ends);
    if off_rad < 0.0 { -rate } else { rate }
}

/// Greatest speed to which the key ahead leads a ship that is `off_rad` off its direction and bends
/// its way by `bends_m_s2`: one that speeds up all the same turns ever wider.
pub(crate) fn speed_round(off_rad: f64, bends_m_s2: f64) -> f64 {
    (bends_m_s2 * ROUND_WITHIN_S / off_rad.abs().max(1.0e-6)).max(ROUND_AT_M_S)
}

/// How far off a direction is for a ship that turns already: behind it the way round that the ship is
/// on, so that it does not turn back halfway.
pub(crate) fn onward(off_rad: f64, turn_rad_s: f64) -> f64 {
    if off_rad.abs() > BEHIND_RAD && turn_rad_s != 0.0 {
        off_rad.abs().copysign(turn_rad_s)
    } else {
        off_rad
    }
}

/// Share with which the pitch of a flight counts at a speed over the ground.
pub(crate) fn pitch_share(level_m_s: f64) -> f64 {
    let [from, to] = PITCH_FROM_M_S;
    smooth((level_m_s - from) / (to - from))
}

/// The nose of a ship over the horizon while it steers for a direction: it follows the way up and
/// down, softly.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Pitch {
    pub rad: f64,
    pub rate_rad_s: f64,
}

impl Pitch {
    /// Where the nose goes for a climb at a speed over the ground.
    pub fn along(climb_m_s: f64, level_m_s: f64) -> f64 {
        let along = RealField::atan2(climb_m_s, level_m_s.max(1.0));
        along.clamp(-MOST_NOSE_RAD, MOST_NOSE_RAD) * pitch_share(level_m_s)
    }

    /// Follows as a critically damped spring and returns the change of the rate. `pace` is the share
    /// of the full rate that the ship can turn with.
    pub fn follow(&mut self, goal_rad: f64, pace: f64, dt_s: f64) -> f64 {
        let rate = pace * NOSE_RATE;
        let accel = (goal_rad - self.rad) * rate * rate - self.rate_rad_s * rate * 2.0;
        self.rate_rad_s += accel * dt_s;
        self.rad += self.rate_rad_s * dt_s;
        accel
    }
}

impl Steer {
    /// The climb that leads along the direction at a speed over the ground.
    pub fn climb_m_s(&self, level_m_s: f64) -> f64 {
        let [from, to] = LEVEL_PITCH_RAD;
        let counts = smooth((self.pitch_rad.abs() - from) / (to - from));
        level_m_s * tan(self.pitch_rad) * counts * pitch_share(level_m_s)
    }
}
