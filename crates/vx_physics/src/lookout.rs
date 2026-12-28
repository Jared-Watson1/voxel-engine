//! What the flight computer sees: the ship against the horizon, and the ground under and ahead.

use std::f64::consts::TAU;
use std::ops::Range;

use glam::{DVec2, DVec3};
use rapier3d_f64::na::RealField;
use vx_core::Pose;

use crate::computer::Climbs;
use crate::forces::Weight;
use crate::ground::{Patches, sin_cos};
use crate::{ShipBox, ShipDesc, ShipState, Surroundings};

/// Below this height the ground is measured by rays from the legs.
const PROBE_BELOW_M: f64 = 50.0;
const PROBE_M: f64 = 70.0;
/// Points ahead that are remembered. One is measured each step, and this many in a turn, where
/// they lie spread over all the ways between straight on and the turn.
const LOOKS: usize = 96;
const LOOKS_IN_A_TURN: u32 = 3;
/// Ways tried between the turn asked for and each end of what the ship can fly now.
const WAYS: u32 = 4;
/// A turn is looked at as if flown at this speed at least, and this share of a full circle far.
const LEAST_TURNING_M_S: f64 = 3.0;
const MOST_OF_A_TURN: f64 = 0.7;
/// Distance the hull keeps from ground too high to fly over, and less from a low step.
const HOLD_OFF_M: f64 = 8.0;
/// Share of the wanted clearance that has to be there before the hull arrives.
const LEAST_CLEAR: f64 = 0.5;
/// Told heights are off by up to this: a ship that comes down heeds no lower step.
const LOW_STEP_M: f64 = 1.0;
/// Acceleration that a climb over the ground ahead counts on, and the time until it begins.
const CLIMB_ACCEL_M_S2: f64 = 3.0;
const CLIMB_DELAY_S: f64 = 0.7;
/// Share of the greatest level acceleration that braking before a slope counts on.
const BRAKE_SHARE: f64 = 0.7;
/// Time ahead in which the sink of a ship heeds higher ground.
const SOON_S: f64 = 20.0;
/// Weight that the calm law counts on at least, also far up where a ship weighs next to nothing.
const LEAST_WEIGHT_M_S2: f64 = 1.0;

/// The parts of a ship's state that the computer reads.
pub(crate) struct Senses<'a> {
    pub desc: &'a ShipDesc,
    pub state: &'a ShipState,
    pub weight: &'a Weight,
    /// Share of its thrust that each thruster can give now.
    pub limits: &'a [f64],
    /// What the main thrusters push along the ship's up without turning it, for the fast law.
    pub balanced_n: f64,
    /// How far the ship has the strength of a course, 1, and not that of flight by hand, 0.
    pub strong: f64,
    /// The share of their thrust that the main thrusters so keep to.
    pub throttle: f64,
    /// A pilot steers by a direction, for which the engines may swing further (D110).
    pub steered: bool,
    pub ground: &'a Patches,
    pub around: &'a dyn Surroundings,
    pub dt_s: f64,
}

impl Senses<'_> {
    /// The ship can turn without its engines.
    pub fn has_jets(&self) -> bool {
        self.desc.thrusters.iter().any(|t| !t.main)
    }

    /// What the main thrusters can give together, less what is broken and, with an empty tank,
    /// what that takes.
    pub fn thrust_n(&self) -> f64 {
        (self.desc.thrusters.iter().zip(self.limits))
            .filter(|(t, _)| t.main)
            .map(|(t, limit)| t.max_n * limit)
            .sum()
    }

    /// Which way is up, and the weight of a kilogram along it. Round a planet up is away from its
    /// middle: gravity as a flying ship feels it leans with the speed and ends in an orbit. `None`
    /// where nothing pulls.
    pub fn up(&self) -> Option<(DVec3, f64)> {
        let centre = self.weight.centre_out_m();
        let gravity = (self.around).gravity_m_s2(centre, self.state.velocity_m_s);
        if self.around.globe().is_some() {
            let up = centre.try_normalize()?;
            return Some((up, (-gravity.dot(up)).max(LEAST_WEIGHT_M_S2)));
        }
        let g = gravity.length();
        (g > 0.0 && g.is_finite()).then(|| (-gravity / g, g))
    }

    /// The tank is empty and what thrust that leaves does not carry the ship (D97).
    pub fn is_falling_dry(&self, gravity: f64) -> bool {
        self.state.fuel_kg <= 0.0 && self.thrust_n() <= self.weight.mass_kg * gravity
    }
}

/// A point of the way ahead: the place at the ship's height and the ground's height under it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Look {
    pub at_m: DVec3,
    pub clear_m: f64,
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
    /// The least of that and of what is under the edges of the hull, for a ship that sinks.
    pub clear_m: f64,
    /// All legs are out: the ship is to stand on them.
    pub on_legs: bool,
    /// Out of the ground under the legs.
    pub normal: DVec3,
    /// Steepest rise of the ground from one leg to another, metres per metre.
    pub steepest: f64,
    pub contact: bool,
    pub firm: bool,
    /// Level speed to starboard and ahead, and climb.
    pub pace: DVec2,
    pub climb: f64,
}

/// What the ground ahead asks for.
pub(crate) struct Ahead {
    /// The least climb, below 0 where only a slower sink is asked for.
    pub climb_m_s: f64,
    /// Greatest speed for the way the pilot wants, and the one to brake down to at once.
    pub speed_m_s: f64,
    pub must_m_s: f64,
    /// The turn nearest to the wanted one with which the ship can still stop or climb in time.
    pub turn_rad_s: f64,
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

/// Height of the lowest part of a ship over what is under it, as the flight computer sees it.
/// Endless without gravity, where nothing is under it.
pub(crate) fn height_m(senses: &Senses) -> f64 {
    let Some((up, g)) = senses.up() else {
        return f64::INFINITY;
    };
    View::new(senses, up, g, heading(&senses.state.pose, up)).height_m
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
        let mut steepest = 0.0_f64;
        if ground_m < PROBE_BELOW_M {
            let mut nearest = (senses.ground.cast(centre, -up, PROBE_M))
                .map_or(f64::INFINITY, |hit| hit.distance_m - sole_m);
            // Where the first legs would stand.
            let mut stands = [None; 8];
            for (i, (leg, now)) in desc.legs.iter().zip(&state.legs).enumerate() {
                let hip = pose.point_out(leg.hip_m);
                let reach = (leg.length_m * now.out).max(leg.hip_m.y - bottom);
                let foot = pose.point_out(leg.hip_m - DVec3::Y * reach);
                if let Some(hit) = senses.ground.cast(hip, -up, PROBE_M) {
                    nearest = nearest.min(hit.distance_m - (hip - foot).dot(up));
                    normal += hit.normal;
                    let at = hip - centre - up * hit.distance_m;
                    for other in stands.iter().flatten() {
                        let apart: DVec3 = at - *other;
                        let level_m = level(apart, up).length().max(0.1);
                        steepest = steepest.max(apart.dot(up).abs() / level_m);
                    }
                    if let Some(stand) = stands.get_mut(i) {
                        *stand = Some(at);
                    }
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
            clear_m: height_m,
            on_legs: !state.legs.is_empty() && state.legs.iter().all(|l| l.out > 0.9),
            normal: normal.try_normalize().unwrap_or(up),
            steepest,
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
    /// Climb that the keys ask for. Below 0 the ship may come to the ground.
    pub climb_m_s: f64,
    /// Turn that the ship is in and the one that the keys ask for, about up.
    pub turn_rad_s: f64,
    pub wanted_turn_rad_s: f64,
    /// Time from the wish to brake until the ship brakes.
    pub delay_s: f64,
}

/// What a ship can do about the ground ahead, and how far it keeps from that.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Means {
    pub climb_m_s: f64,
    /// Acceleration of a climb and the time until it begins.
    pub climb_accel_m_s2: f64,
    pub climb_delay_s: f64,
    pub brake_m_s2: f64,
    /// Clearance wanted over the ground, and the share of it that has to be there before the hull
    /// arrives.
    pub room_m: f64,
    pub least_clear: f64,
    /// Distance the hull keeps from ground too high to fly over.
    pub hold_off_m: f64,
    /// How much a round planet falls away, per metre of distance squared.
    pub bend_per_m: f64,
}

impl Means {
    /// Those of the calm law for a level flight at `speed_m_s`.
    fn calm(senses: &Senses, view: &View, climbs: &Climbs, speed_m_s: f64) -> Self {
        let handling = &senses.desc.handling;
        let rises = climbs.rise();
        Self {
            climb_m_s: climbs.up_m_s,
            climb_accel_m_s2: if rises {
                CLIMB_ACCEL_M_S2.max(climbs.accel_m_s2)
            } else {
                CLIMB_ACCEL_M_S2
            },
            climb_delay_s: CLIMB_DELAY_S,
            brake_m_s2: BRAKE_SHARE * handling.accel_m_s2,
            room_m: 3.0 + 0.25 * speed_m_s,
            least_clear: LEAST_CLEAR,
            hold_off_m: HOLD_OFF_M,
            bend_per_m: if rises { bend_per_m(senses, view) } else { 0.0 },
        }
    }

    /// Time to gain `rise_m` from a climb of `climb_m_s` on, up to `most_m_s`. A ship that still
    /// sinks needs it also for ground under it, and none when it stops sinking above that.
    fn climb_time(&self, rise_m: f64, climb_m_s: f64, most_m_s: f64) -> f64 {
        let (a, delay_s) = (self.climb_accel_m_s2, self.climb_delay_s);
        let from = climb_m_s.min(most_m_s);
        let rise_m = rise_m - from.min(0.0) * delay_s;
        if rise_m <= from.min(0.0) * from / (-2.0 * a) {
            return 0.0;
        }
        let until = (most_m_s - from) / a;
        let gained = (from + 0.5 * a * until) * until;
        let climbing = if gained >= rise_m {
            ((from * from + 2.0 * a * rise_m).max(0.0).sqrt() - from) / a
        } else {
            until + (rise_m - gained) / most_m_s
        };
        climbing + delay_s
    }
}

/// Half the curvature of the planet under a ship, 0 without one.
pub(crate) fn bend_per_m(senses: &Senses, view: &View) -> f64 {
    if senses.around.globe().is_some() {
        0.5 / view.keel_m.length().max(1.0)
    } else {
        0.0
    }
}

/// A way with a steady turn: a circle that starts in the direction of flight, or a line.
#[derive(Debug, Clone, Copy)]
struct Way {
    /// Turn to the left per metre.
    per_m: f64,
}

impl Way {
    fn new(turn_rad_s: f64, speed_m_s: f64) -> Self {
        let per_m = turn_rad_s / speed_m_s.max(LEAST_TURNING_M_S);
        Self {
            per_m: if per_m.abs() < 1.0e-6 { 0.0 } else { per_m },
        }
    }

    /// The point after `along_m` and `aside_m` to the right of the way there: metres ahead and to
    /// the right of the start.
    fn point(self, along_m: f64, aside_m: f64) -> DVec2 {
        if self.per_m == 0.0 {
            return DVec2::new(along_m, aside_m);
        }
        let (sin, cos) = sin_cos(along_m * self.per_m);
        DVec2::new(
            sin / self.per_m + aside_m * sin,
            (cos - 1.0) / self.per_m + aside_m * cos,
        )
    }

    /// How far along the way a point is passed and at what distance beside it. None for a point
    /// behind the start.
    fn passes(self, point: DVec2) -> Option<(f64, f64)> {
        if self.per_m == 0.0 {
            return (point.x >= 0.0).then_some((point.x, point.y.abs()));
        }
        // From the middle of the circle.
        let radius = 1.0 / self.per_m.abs();
        let out = point.y * self.per_m.signum() + radius;
        let angle = RealField::atan2(point.x, out);
        let angle = if angle < 0.0 { angle + TAU } else { angle };
        let beside = (DVec2::new(point.x, out).length() - radius).abs();
        (angle < MOST_OF_A_TURN * TAU).then_some((angle * radius, beside))
    }
}

/// What one way asks for.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Asks {
    pub climb_m_s: f64,
    pub speed_m_s: f64,
    /// Height of the keel over the highest ground that the ship comes to in [`SOON_S`].
    pub over_m: f64,
}

/// What an empty sky asks for.
pub(crate) const NOTHING_ASKED: Asks = Asks {
    climb_m_s: f64::NEG_INFINITY,
    speed_m_s: f64::INFINITY,
    over_m: f64::INFINITY,
};

/// The ground ahead, measured point by point.
#[derive(Debug, Clone)]
pub(crate) struct Lookout {
    looks: [Option<Look>; LOOKS],
    count: u32,
    /// Of the last step; `None` for a ship that goes nowhere.
    sweep: Option<Sweep>,
}

/// What decides where a ship looks, for one step.
#[derive(Debug, Clone, Copy)]
struct Sweep {
    /// The keel and the ship's origin.
    from_m: DVec3,
    ship_m: DVec3,
    velocity_m_s: DVec3,
    up: DVec3,
    along: DVec3,
    aside: DVec3,
    speed: f64,
    side_m: f64,
    /// Length of a straight way.
    far_m: f64,
    /// The turn that the ship is in, and the ends of those looked into.
    turn_rad_s: f64,
    turns: (f64, f64),
    looks_a_step: u32,
}

impl Sweep {
    /// The point of the look with the number `count`. They lie evenly however long the row is,
    /// closer near the ship, and as wide as the hull.
    fn point_m(&self, count: u32) -> DVec3 {
        let n = f64::from(count);
        let share = (n * 0.618_033_988_749_895).fract();
        let beside = f64::from(count % 3) - 1.0;
        let (least, most) = self.turns;
        let turn = least + (most - least) * (n * 0.754_877_666_246_693).fract();
        let way = Way::new(turn, self.speed);
        let far = if way.per_m == 0.0 {
            self.far_m
        } else {
            self.far_m.min(MOST_OF_A_TURN * TAU / way.per_m.abs())
        };
        let at = way.point(far * share * share.sqrt(), beside * self.side_m);
        self.from_m + self.along * at.x + self.aside * at.y
    }

    /// The same `time_s` later, for a ship that flies on as it does.
    fn later(&self, time_s: f64) -> Self {
        let turned = |v: DVec3, angle: f64| {
            let (sin, cos) = sin_cos(angle);
            v * cos + self.up.cross(v) * sin
        };
        let angle = self.turn_rad_s * time_s;
        let way_m = turned(self.velocity_m_s, 0.5 * angle) * time_s;
        Self {
            from_m: self.from_m + way_m,
            ship_m: self.ship_m + way_m,
            along: turned(self.along, angle),
            aside: turned(self.aside, angle),
            ..*self
        }
    }
}

impl Default for Lookout {
    fn default() -> Self {
        Self {
            looks: [None; LOOKS],
            count: 0,
            sweep: None,
        }
    }
}

/// The ship on its way over the ground, for one step of the lookout.
struct Flown<'a> {
    view: &'a View,
    course: &'a Course,
    /// Direction of flight and what is right of it, level.
    along: DVec3,
    aside: DVec3,
    speed: f64,
    /// Speed with which the ship comes to the ground ahead when nothing holds it back.
    arriving: f64,
    front_m: f64,
    side_m: f64,
    means: Means,
}

impl<'a> Flown<'a> {
    /// `means` go with the speed over the ground. `None` for a ship that goes nowhere.
    fn new(
        senses: &Senses,
        view: &'a View,
        course: &'a Course,
        means: impl FnOnce(f64) -> Means,
    ) -> Option<Self> {
        // A slow ship looks where its pilot wants to go: beside a wall it goes on seeing it.
        let wish = course.wanted_m_s.normalize_or_zero();
        let heading = view.pace + wish;
        if heading.length() < 0.3 {
            return None;
        }
        let heading = heading.normalize();
        let speed = view.pace.dot(heading).max(0.0);
        let along = view.starboard * heading.x + view.bow * heading.y;
        let aside = along.cross(view.up);
        let hull = |direction: DVec3| {
            let direction = senses.state.pose.dir_in(direction);
            let boxes = senses.desc.hull.iter().chain(&senses.desc.floats);
            reach(boxes, senses.weight.centre_m, direction)
        };
        Some(Self {
            view,
            course,
            along,
            aside,
            speed,
            // A ship held back by a wall goes on climbing for the speed it would have.
            arriving: if course.climb_m_s < 0.0 {
                speed
            } else {
                speed.max(course.wanted_m_s.dot(heading))
            },
            front_m: hull(along),
            side_m: hull(aside).max(hull(-aside)),
            means: means(speed),
        })
    }

    /// Height that the ship loses in `time_s` with the keys as they are.
    fn sinks_m(&self, time_s: f64) -> f64 {
        let sink = -self.view.climb.min(self.course.climb_m_s);
        (sink * time_s).clamp(0.0, (self.view.told_m - LOW_STEP_M).max(0.0))
    }

    /// The climb and the speed that clear every point of a way: for each of them the ship is high
    /// enough when its hull arrives, or stops before it.
    fn ask(&self, looks: &[Option<Look>], way: Way) -> Asks {
        let view = self.view;
        let sinking = self.course.climb_m_s < 0.0;
        let means = &self.means;
        let room = view.told_m.min(means.room_m);
        let mut asks = NOTHING_ASKED;
        for look in looks.iter().flatten() {
            let to = look.at_m - view.keel_m;
            let at = DVec2::new(to.dot(self.along), to.dot(self.aside));
            let ground = to.dot(view.up) - look.clear_m + means.bend_per_m * at.length_squared();
            let step = ground + view.told_m;
            // Ground no higher than that under the ship is in nobody's way, and none that a
            // landing ship steps over.
            if step <= if sinking { LOW_STEP_M } else { 0.0 } {
                continue;
            }
            let Some((distance, off)) = way.passes(at) else {
                continue;
            };
            if off > self.side_m + 2.0 + 0.15 * distance {
                continue;
            }
            if distance - self.front_m < SOON_S * self.speed {
                asks.over_m = asks.over_m.min(-ground);
            }
            // A ship on its way down needs no more room over a low step than the step is high.
            let room = if sinking { room.min(step) } else { room };
            let rise = ground + room;
            let needed = ground + means.least_clear * room;
            let gap = |needed: f64| {
                (distance - self.front_m - needed.clamp(0.0, means.hold_off_m)).max(0.0)
            };
            let time = |gap: f64| (gap - 0.5 * self.arriving).max(5.0) / self.arriving.max(0.1);
            let stop = |gap: f64| {
                let gap = (gap - self.course.delay_s * self.speed).max(0.0);
                (2.0 * means.brake_m_s2 * gap).sqrt()
            };
            if sinking {
                // The key down is a wish to land: before higher ground the ship stops in good
                // time and goes on down. Where it cannot stop any more it stays above.
                let below = needed + self.sinks_m(gap(needed) / self.speed.max(0.1));
                let stop = stop(gap(below));
                if below > 0.0 {
                    asks.speed_m_s = asks.speed_m_s.min(stop);
                }
                if self.speed > 1.15 * stop + 0.5 {
                    let least = rise / time(gap(needed));
                    asks.climb_m_s = asks.climb_m_s.max(least.min(means.climb_m_s));
                }
                continue;
            }
            let gap = gap(needed);
            if rise > 0.0 && self.arriving > 0.1 {
                let least = rise / time(gap);
                asks.climb_m_s = asks.climb_m_s.max(least.min(means.climb_m_s));
            }
            if needed > 0.0 || view.climb < 0.0 {
                let climbs = means.climb_time(needed, view.climb, 0.9 * means.climb_m_s);
                if climbs > 0.0 {
                    asks.speed_m_s = asks.speed_m_s.min((gap / climbs).max(stop(gap)));
                }
            }
        }
        asks
    }
}

impl Lookout {
    /// Measures more points ahead and finds the turn, the climb and the speed that clear them all.
    ///
    /// The ways looked at are those the ship can take from here: straight on, on in the turn it is
    /// in, into the turn that is asked for, and what lies between.
    pub fn ahead(
        &mut self,
        senses: &Senses,
        view: &View,
        course: &Course,
        climbs: &Climbs,
    ) -> Ahead {
        let wanted = course.wanted_turn_rad_s;
        self.sweep = None;
        let means = |speed: f64| Means::calm(senses, view, climbs, speed);
        let Some(flown) = Flown::new(senses, view, course, means) else {
            return Ahead {
                climb_m_s: f64::NEG_INFINITY,
                speed_m_s: f64::INFINITY,
                must_m_s: f64::INFINITY,
                turn_rad_s: wanted,
            };
        };
        let speed = flown.speed;
        let least = wanted.min(course.turn_rad_s).min(0.0);
        let most = wanted.max(course.turn_rad_s).max(0.0);
        let turns = most - least > 1.0e-3;
        let looks = if turns { LOOKS_IN_A_TURN } else { 1 };
        self.look(senses, &flown, looks, (least, most));

        let ask = |turn: f64| flown.ask(&self.looks, Way::new(turn, speed));
        let first = ask(wanted);
        let mut asks = first;
        let mut turn = wanted;
        // Above 1 where the ship can still stop or climb over all that is on the way.
        let safe = |asks: &Asks| ((asks.speed_m_s + 1.0) / speed.max(0.1)).min(2.0);
        if turns && safe(&first) < 1.0 {
            // The nearest turn to the wanted one that is safe, or else the safest of all.
            let mut best = (safe(&first), f64::INFINITY);
            let (mut before, mut before_turn) = ([safe(&first); 2], [wanted; 2]);
            for i in 1..=WAYS {
                let share = f64::from(i) / f64::from(WAYS);
                for (side, end) in [least, most].into_iter().enumerate() {
                    if end == wanted {
                        continue;
                    }
                    let tried = wanted + (end - wanted) * share;
                    let found = ask(tried);
                    let good = safe(&found);
                    let off = (tried - wanted).abs();
                    let better = if good >= 1.0 {
                        best.0 < 1.0 || off < best.1
                    } else {
                        good > best.0
                    };
                    if better {
                        best = (good, off);
                        asks = found;
                        // Between two ways, so that the turn does not jump from one to the next.
                        let back = if good >= 1.0 && before[side] < 1.0 {
                            (good - 1.0) / (good - before[side])
                        } else {
                            0.0
                        };
                        turn = tried + (before_turn[side] - tried) * back;
                    }
                    (before[side], before_turn[side]) = (good, tried);
                }
            }
        }
        Ahead {
            climb_m_s: asks.climb_m_s.max(first.climb_m_s),
            // Slower for the turn that is asked for; braked hard only for the way taken.
            speed_m_s: asks.speed_m_s.min(first.speed_m_s),
            must_m_s: asks.speed_m_s,
            turn_rad_s: turn,
        }
    }

    /// The climb and the speed that clear what is on the one way of `course`, by the `means` of
    /// the fast law. Measures one more point of it.
    pub fn over(&mut self, senses: &Senses, view: &View, course: &Course, means: Means) -> Asks {
        self.sweep = None;
        let Some(flown) = Flown::new(senses, view, course, |_| means) else {
            return NOTHING_ASKED;
        };
        let turn = course.turn_rad_s;
        self.look(senses, &flown, 1, (turn, turn));
        flown.ask(&self.looks, Way::new(turn, flown.speed))
    }

    /// Measures points on the ways from the `turns.0` to the `turns.1`.
    fn look(&mut self, senses: &Senses, flown: &Flown, looks: u32, turns: (f64, f64)) {
        let (speed, delay_s) = (flown.speed, flown.course.delay_s);
        let braking_m = speed * speed / (2.0 * flown.means.brake_m_s2) + delay_s * speed;
        let sweep = Sweep {
            from_m: flown.view.keel_m,
            ship_m: senses.state.pose.position_m,
            velocity_m_s: senses.state.velocity_m_s,
            up: flown.view.up,
            along: flown.along,
            aside: flown.aside,
            speed,
            side_m: flown.side_m,
            far_m: flown.front_m + flown.means.hold_off_m + braking_m + speed + 30.0,
            turn_rad_s: flown.course.turn_rad_s,
            turns,
            looks_a_step: looks,
        };
        for _ in 0..looks {
            self.count = self.count.wrapping_add(1);
            let at_m = sweep.point_m(self.count);
            let water = senses.around.above_water_m(at_m).unwrap_or(f64::INFINITY);
            self.looks[self.count as usize % LOOKS] = Some(Look {
                at_m,
                clear_m: senses.around.above_ground_m(at_m).min(water),
            });
        }
        self.sweep = Some(sweep);
    }

    /// Where the ground will be measured in `steps` from now, 1 being the next, should the ship fly
    /// on as it does: the points and how far from the ship each will be, its own keel among them.
    pub fn soon(&self, steps: Range<u32>, dt_s: f64) -> Vec<(DVec3, f64)> {
        let Some(sweep) = &self.sweep else {
            return Vec::new();
        };
        let mut points = Vec::with_capacity(steps.len() * (1 + sweep.looks_a_step as usize));
        for step in steps {
            let then = sweep.later(f64::from(step) * dt_s);
            points.push((then.from_m, 0.0));
            let before = step.saturating_sub(1) * sweep.looks_a_step;
            for look in 1..=sweep.looks_a_step {
                let at_m = then.point_m(self.count.wrapping_add(before + look));
                points.push((at_m, at_m.distance(then.ship_m)));
            }
        }
        points
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DQuat;

    #[test]
    fn a_way_passes_the_points_that_lie_on_it() {
        // Radius 100 m to the left, 40 m to the right, and straight on.
        for per_m in [0.01, -0.025, 0.0] {
            let way = Way { per_m };
            for (along, aside) in [(0.0, 0.0), (30.0, 5.0), (90.0, -7.0), (160.0, 3.0)] {
                let (at, off) = way.passes(way.point(along, aside)).unwrap();
                assert!((at - along).abs() < 1.0e-9 && (off - f64::abs(aside)).abs() < 1.0e-9);
            }
            assert!(way.passes(DVec2::new(-1.0, 0.0)).is_none());
        }
        // A quarter of a turn to the left ends one radius ahead and one to the left.
        let quarter = Way { per_m: 0.01 }.point(100.0 * TAU / 4.0, 0.0);
        assert!((quarter - DVec2::new(100.0, -100.0)).length() < 1.0e-9);
    }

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
