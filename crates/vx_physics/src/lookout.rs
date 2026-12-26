//! What the flight computer sees: the ship against the horizon, and the ground under and ahead.

use glam::{DVec2, DVec3};
use vx_core::Pose;

use crate::forces::Weight;
use crate::ground::Patches;
use crate::{ShipBox, ShipDesc, ShipState, Surroundings};

/// Below this height the ground is measured by rays from the legs.
const PROBE_BELOW_M: f64 = 50.0;
const PROBE_M: f64 = 70.0;
/// Points of the way ahead that are remembered. One is measured each step.
const LOOKS: usize = 48;
/// Distance the hull keeps from ground too high to fly over, and less from a low step.
const HOLD_OFF_M: f64 = 8.0;
/// Share of the wanted clearance that has to be there before the hull arrives.
const LEAST_CLEAR: f64 = 0.5;
/// Acceleration that a climb over the ground ahead counts on, and the time until it begins.
const CLIMB_ACCEL_M_S2: f64 = 3.0;
const CLIMB_DELAY_S: f64 = 0.7;
/// Share of the greatest level acceleration that braking before a slope counts on.
const BRAKE_SHARE: f64 = 0.7;

/// The parts of a ship's state that the computer reads.
pub(crate) struct Senses<'a> {
    pub desc: &'a ShipDesc,
    pub state: &'a ShipState,
    pub weight: &'a Weight,
    /// Share of its thrust that each thruster still gives.
    pub limits: &'a [f64],
    pub ground: &'a Patches,
    pub around: &'a dyn Surroundings,
    pub dt_s: f64,
}

/// A point of the way ahead: the place at the ship's height and the ground's height under it.
#[derive(Debug, Clone, Copy)]
struct Look {
    at_m: DVec3,
    clear_m: f64,
}

/// The ship against the ground and the horizon, for one step.
pub(crate) struct View {
    pub up: DVec3,
    pub gravity: f64,
    pub starboard: DVec3,
    /// The heading held, level.
    pub bow: DVec3,
    /// The lowest point of soles and hull, under the centre of mass.
    pub keel_m: DVec3,
    /// Height of the keel over ground or water as the surroundings tell it. The way ahead is
    /// measured against this and not against `height_m`, which rays may have found: two sources
    /// that differ would read as rising ground.
    pub told_m: f64,
    /// Height of the lowest part over ground or water.
    pub height_m: f64,
    /// Out of the ground under the legs.
    pub normal: DVec3,
    pub contact: bool,
    pub firm: bool,
    /// Level speed to starboard and ahead, and climb.
    pub pace: DVec2,
    pub climb: f64,
}

/// What the ground ahead asks for.
pub(crate) struct Ahead {
    pub climb_m_s: f64,
    pub speed_m_s: f64,
}

pub(crate) fn level(v: DVec3, up: DVec3) -> DVec3 {
    v - up * v.dot(up)
}

/// The horizontal direction of the ship's nose. When that stands upright it is the direction the
/// nose would swing to on the way to level: of the belly for a nose up, of the back for a nose
/// down.
pub(crate) fn heading(pose: &Pose, up: DVec3) -> DVec3 {
    let nose = level(pose.dir_out(DVec3::NEG_Z), up);
    if nose.length() > 0.1 {
        nose.normalize()
    } else {
        let nose_down = pose.dir_out(DVec3::Z).dot(up).signum();
        level(pose.dir_out(DVec3::Y) * nose_down, up)
            .try_normalize()
            .unwrap_or(up.any_orthonormal_vector())
    }
}

/// How far boxes reach from `from_m` along `way`, all in ship space.
fn reach<'a>(boxes: impl Iterator<Item = &'a ShipBox>, from_m: DVec3, way: DVec3) -> f64 {
    boxes
        .map(|b| (b.centre_m - from_m).dot(way) + b.half_m.dot(way.abs()))
        .fold(0.0, f64::max)
}

impl View {
    /// The view with a level heading `bow`.
    pub fn new(senses: &Senses, up: DVec3, gravity: f64, bow: DVec3) -> Self {
        let (desc, state) = (senses.desc, senses.state);
        let pose = &state.pose;
        let starboard = bow.cross(up);
        let bottom = (desc.hull.iter().chain(&desc.floats))
            .map(|b| b.centre_m.y - b.half_m.y)
            .fold(f64::INFINITY, f64::min);
        let bottom = if bottom.is_finite() { bottom } else { 0.0 };

        let centre = senses.weight.centre_out_m();
        // How far the lowest sole and the lowest part of the hull are under the centre.
        let down = pose.dir_in(-up);
        let hull_m = reach(
            desc.hull.iter().chain(&desc.floats),
            senses.weight.centre_m,
            down,
        );
        let mut sole_m = 0.0_f64;
        for (leg, now) in desc.legs.iter().zip(&state.legs) {
            let out = leg.hip_m - DVec3::Y * (leg.length_m * now.out);
            sole_m = sole_m.max((centre - pose.point_out(out)).dot(up));
        }
        sole_m = sole_m.max(hull_m);

        let told_ground_m = senses.around.above_ground_m(centre) - sole_m;
        let mut ground_m = told_ground_m;
        let mut normal = DVec3::ZERO;
        if ground_m < PROBE_BELOW_M {
            let mut nearest = (senses.ground.cast(centre, -up, PROBE_M))
                .map_or(f64::INFINITY, |hit| hit.distance_m - sole_m);
            for (leg, now) in desc.legs.iter().zip(&state.legs) {
                let hip = pose.point_out(leg.hip_m);
                let reach = (leg.length_m * now.out).max(leg.hip_m.y - bottom);
                let foot = pose.point_out(leg.hip_m - DVec3::Y * reach);
                if let Some(hit) = senses.ground.cast(hip, -up, PROBE_M) {
                    nearest = nearest.min(hit.distance_m - (hip - foot).dot(up));
                    normal += hit.normal;
                }
            }
            if nearest.is_finite() {
                ground_m = nearest;
            }
        }
        let above_water_m = senses.around.above_water_m(centre).unwrap_or(f64::INFINITY);
        let water_m = above_water_m - hull_m;
        let height_m = ground_m.min(water_m).max(0.0);
        let standing = state.legs.iter().filter(|l| l.on_ground).count();
        let afloat = state.afloat > 0.001;
        let on_hull = state.hull_on_ground && height_m < 0.6;
        let v = state.velocity_m_s;
        Self {
            up,
            gravity,
            starboard,
            bow,
            keel_m: centre - up * sole_m,
            told_m: told_ground_m.min(above_water_m - sole_m),
            height_m,
            normal: normal.try_normalize().unwrap_or(up),
            contact: standing > 0 || afloat || on_hull,
            firm: afloat || on_hull || standing >= 3,
            pace: DVec2::new(v.dot(starboard), v.dot(bow)),
            climb: v.dot(up),
        }
    }
}

/// Where the ship is to go, as far as the ground ahead matters to it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Course {
    /// Level speed to starboard and ahead that the keys ask for.
    pub wanted_m_s: DVec2,
    /// The key down is held: the ship may come close to the ground.
    pub sinking: bool,
    /// Time from the wish to brake until the ship brakes.
    pub delay_s: f64,
}

/// Time to gain `rise_m` from a climb of `climb_m_s` on, up to `most_m_s`.
fn climb_time(rise_m: f64, climb_m_s: f64, most_m_s: f64) -> f64 {
    let a = CLIMB_ACCEL_M_S2;
    let from = climb_m_s.min(most_m_s);
    let until = (most_m_s - from) / a;
    let gained = (from + 0.5 * a * until) * until;
    let climbing = if gained >= rise_m {
        ((from * from + 2.0 * a * rise_m).sqrt() - from) / a
    } else {
        until + (rise_m - gained) / most_m_s
    };
    climbing + CLIMB_DELAY_S
}

/// The ground ahead, measured point by point.
#[derive(Debug, Clone)]
pub(crate) struct Lookout {
    looks: [Option<Look>; LOOKS],
    count: u32,
}

impl Default for Lookout {
    fn default() -> Self {
        Self {
            looks: [None; LOOKS],
            count: 0,
        }
    }
}

impl Lookout {
    /// Measures one more point ahead and finds the climb and the speed that clear them all. For
    /// each of them the ship is high enough when its hull arrives, or stops before it.
    pub fn ahead(&mut self, senses: &Senses, view: &View, course: &Course) -> Ahead {
        let handling = &senses.desc.handling;
        let mut found = Ahead {
            climb_m_s: f64::NEG_INFINITY,
            speed_m_s: f64::INFINITY,
        };
        // A slow ship looks where its pilot wants to go: beside a wall it goes on seeing it.
        let wish = course.wanted_m_s.normalize_or_zero();
        let heading = view.pace + wish;
        if heading.length() < 0.3 {
            return found;
        }
        let heading = heading.normalize();
        let speed = view.pace.dot(heading).max(0.0);
        let way = view.starboard * heading.x + view.bow * heading.y;
        let aside = way.cross(view.up);
        let hull = |direction: DVec3| {
            let direction = senses.state.pose.dir_in(direction);
            let boxes = senses.desc.hull.iter().chain(&senses.desc.floats);
            reach(boxes, senses.weight.centre_m, direction)
        };
        let (front_m, side_m) = (hull(way), hull(aside).max(hull(-aside)));

        let brake = BRAKE_SHARE * handling.accel_m_s2;
        let braking_m = speed * speed / (2.0 * brake) + course.delay_s * speed;
        let far = front_m + HOLD_OFF_M + braking_m + speed + 30.0;
        // Spread evenly however long the row is, closer near the ship, and as wide as the hull.
        self.count = self.count.wrapping_add(1);
        let share = (f64::from(self.count) * 0.618_033_988_749_895).fract();
        let beside = f64::from(self.count % 3) - 1.0;
        let at_m = view.keel_m + way * (far * share * share.sqrt()) + aside * (beside * side_m);
        let water = senses.around.above_water_m(at_m).unwrap_or(f64::INFINITY);
        self.looks[self.count as usize % LOOKS] = Some(Look {
            at_m,
            clear_m: senses.around.above_ground_m(at_m).min(water),
        });

        let room = view.told_m.min(3.0 + 0.25 * speed);
        // A ship held back by a wall goes on climbing for the speed it would have.
        let arriving = if course.sinking {
            speed
        } else {
            speed.max(course.wanted_m_s.dot(heading))
        };
        for look in self.looks.iter().flatten() {
            let to = look.at_m - view.keel_m;
            let distance = to.dot(way);
            let off = to.dot(aside).abs();
            if distance < 0.0 || off > side_m + 2.0 + 0.15 * distance {
                continue;
            }
            let ground = to.dot(view.up) - look.clear_m;
            let rise = ground + room;
            if rise <= 0.0 {
                continue;
            }
            let needed = ground + LEAST_CLEAR * room;
            let gap = (distance - front_m - needed.clamp(0.0, HOLD_OFF_M)).max(0.0);
            if arriving > 0.1 {
                let time = (gap - 0.5 * arriving).max(5.0) / arriving;
                found.climb_m_s = found.climb_m_s.max((rise / time).min(handling.climb_m_s));
            }
            if needed > 0.0 {
                let over = gap / climb_time(needed, view.climb, 0.9 * handling.climb_m_s);
                let stop = 2.0 * brake * (gap - course.delay_s * speed).max(0.0);
                found.speed_m_s = found.speed_m_s.min(over.max(stop.sqrt()));
            }
        }
        found
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DQuat;

    #[test]
    fn a_nose_that_stands_upright_heads_where_it_swings_down_to() {
        // Pitched from a heading of -Z by a little less than a right angle and by a little more:
        // the heading is that of the way back to level.
        for pitch in [-1.571, -1.55, 1.55, 1.571] {
            let pose = Pose::body_fixed(DVec3::ZERO, DQuat::from_rotation_x(pitch));
            let heads = heading(&pose, DVec3::Y);
            assert!((heads - DVec3::NEG_Z).length() < 1.0e-9, "{pitch}: {heads}");
        }
    }
}
