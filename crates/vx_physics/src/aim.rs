//! A direction to steer for (D109): what the pilot looks at, as both flight laws read it.

use glam::{DVec2, DVec3};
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
/// Pitch that still counts as level, and the one from which all of it counts.
const LEVEL_PITCH_RAD: [f64; 2] = [0.05, 0.1];
/// Speed over the ground from which a pitch climbs or dives, and that from which it does so fully.
const PITCH_FROM_M_S: [f64; 2] = [10.0, 25.0];

/// How far a direction is off the bow, and over the horizon.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Steer {
    /// To port above 0.
    pub off_rad: f64,
    pub pitch_rad: f64,
}

/// `None` for what is no direction or has no heading. `bow` and `up` are unit vectors at right
/// angles.
pub(crate) fn steer(aim: Option<DVec3>, bow: DVec3, up: DVec3) -> Option<Steer> {
    let aim = aim?.try_normalize()?;
    let flat = DVec2::new(aim.dot(bow), aim.dot(up.cross(bow)));
    if level(aim, up).length() < LEAST_LEVEL_RAD {
        return None;
    }
    Some(Steer {
        off_rad: RealField::atan2(flat.y, flat.x),
        pitch_rad: RealField::atan2(aim.dot(up), flat.length()),
    })
}

/// The turn, to port above 0, that takes back `off_rad` and can end there.
pub(crate) fn turn_rate(off_rad: f64, most_rad_s: f64, accel_rad_s2: f64) -> f64 {
    let off = off_rad.abs();
    let ends = (2.0 * TURN_ENDS_SHARE * accel_rad_s2 * off).sqrt();
    let rate = most_rad_s.min(TURN_GAIN * off).min(ends);
    if off_rad < 0.0 { -rate } else { rate }
}

/// Share with which the pitch of a flight counts at a speed over the ground.
pub(crate) fn pitch_share(level_m_s: f64) -> f64 {
    let [from, to] = PITCH_FROM_M_S;
    smooth((level_m_s - from) / (to - from))
}

impl Steer {
    /// How far off the bow the direction is for a ship that turns already: behind it the way round
    /// that the ship is on, so that it does not turn back halfway.
    pub fn off_in_turn(&self, turn_rad_s: f64) -> f64 {
        if self.off_rad.abs() > BEHIND_RAD && turn_rad_s != 0.0 {
            self.off_rad.abs().copysign(turn_rad_s)
        } else {
            self.off_rad
        }
    }

    /// The climb that leads along the direction at a speed over the ground.
    pub fn climb_m_s(&self, level_m_s: f64) -> f64 {
        let [from, to] = LEVEL_PITCH_RAD;
        let counts = smooth((self.pitch_rad.abs() - from) / (to - from));
        level_m_s * tan(self.pitch_rad) * counts * pitch_share(level_m_s)
    }
}
