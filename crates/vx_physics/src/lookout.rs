//! What the flight computer sees: the ship against the horizon, and the ground under and ahead.

use glam::{DVec2, DVec3};
use vx_core::Pose;

use crate::forces::Weight;
use crate::ground::Patches;
use crate::{ShipDesc, ShipState, Surroundings};

/// Below this height the ground is measured by rays from the legs.
const PROBE_BELOW_M: f64 = 50.0;
const PROBE_M: f64 = 70.0;
/// Points of the way ahead, one of which is measured each step.
const LOOKS: usize = 16;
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
    /// The lowest point under the centre of mass.
    pub keel_m: DVec3,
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

/// The horizontal direction of the ship's nose, or of its belly when the nose stands upright.
pub(crate) fn heading(pose: &Pose, up: DVec3) -> DVec3 {
    let nose = level(pose.dir_out(DVec3::NEG_Z), up);
    if nose.length() > 0.1 {
        nose.normalize()
    } else {
        level(pose.dir_out(DVec3::NEG_Y), up)
            .try_normalize()
            .unwrap_or(up.any_orthonormal_vector())
    }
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
        let (mut sole_m, mut hull_m) = (0.0_f64, 0.0_f64);
        for (leg, now) in desc.legs.iter().zip(&state.legs) {
            let out = leg.hip_m - DVec3::Y * (leg.length_m * now.out);
            let belly = leg.hip_m.with_y(bottom);
            hull_m = hull_m.max((centre - pose.point_out(belly)).dot(up));
            sole_m = sole_m.max((centre - pose.point_out(out)).dot(up));
        }
        if desc.legs.is_empty() {
            let belly = senses.weight.centre_m.with_y(bottom);
            hull_m = (centre - pose.point_out(belly)).dot(up);
        }
        sole_m = sole_m.max(hull_m);

        let mut ground_m = senses.around.above_ground_m(centre) - sole_m;
        let mut normal = DVec3::ZERO;
        if ground_m < PROBE_BELOW_M {
            let mut nearest = f64::INFINITY;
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
        let water_m =
            (senses.around.above_water_m(centre)).map_or(f64::INFINITY, |above| above - hull_m);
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
            height_m,
            normal: normal.try_normalize().unwrap_or(up),
            contact: standing > 0 || afloat || on_hull,
            firm: afloat || on_hull || standing >= 3,
            pace: DVec2::new(v.dot(starboard), v.dot(bow)),
            climb: v.dot(up),
        }
    }
}

/// The ground ahead, measured point by point.
#[derive(Debug, Clone, Default)]
pub(crate) struct Lookout {
    looks: [Option<Look>; LOOKS],
    next: usize,
}

impl Lookout {
    /// Measures one more point ahead and finds the climb and the speed that clear them all.
    pub fn ahead(&mut self, senses: &Senses, view: &View) -> Ahead {
        let handling = &senses.desc.handling;
        let mut found = Ahead {
            climb_m_s: f64::NEG_INFINITY,
            speed_m_s: f64::INFINITY,
        };
        let speed = view.pace.length();
        if speed < 1.0 {
            self.looks = [None; LOOKS];
            return found;
        }
        let way = (view.starboard * view.pace.x + view.bow * view.pace.y) / speed;
        let brake = BRAKE_SHARE * handling.accel_m_s2;
        let far = speed * speed / (2.0 * brake) + 2.0 * speed + 40.0;
        let share = (self.next + 1) as f64 / LOOKS as f64;
        let at_m = view.keel_m + way * (far * share * share.sqrt());
        let water = senses.around.above_water_m(at_m).unwrap_or(f64::INFINITY);
        self.looks[self.next] = Some(Look {
            at_m,
            clear_m: senses.around.above_ground_m(at_m).min(water),
        });
        self.next = (self.next + 1) % LOOKS;

        let room = view.height_m.min(3.0 + 0.25 * speed);
        for look in self.looks.iter().flatten() {
            let to = look.at_m - view.keel_m;
            let distance = to.dot(way);
            let aside = (level(to, view.up) - way * distance).length();
            if distance < 1.0 || aside > 30.0 + 0.3 * distance {
                continue;
            }
            let rise = to.dot(view.up) - look.clear_m + room;
            if rise <= 0.0 {
                continue;
            }
            let time = (distance - 0.5 * speed).max(5.0) / speed;
            found.climb_m_s = found.climb_m_s.max((rise / time).min(handling.climb_m_s));
            let climbing = 0.9 * handling.climb_m_s * distance / rise;
            let braking = (2.0 * brake * (distance - 10.0 - 0.8 * speed).max(0.0)).sqrt();
            found.speed_m_s = found.speed_m_s.min(climbing.max(braking));
        }
        found
    }
}
