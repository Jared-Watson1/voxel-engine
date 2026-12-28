//! Flies a ship along a course (D95). From the ground up to where nothing is in the way, and for
//! the last kilometre of a landing, the laws of the pilot fly with keys held; between them the
//! guide wishes for an acceleration itself, along a path that leads straight to the goal or, where
//! the planet is in the way, round it.

use glam::{DQuat, DVec3};
use rapier3d_f64::na::RealField;

use crate::agility::Agility;
use crate::computer::{Flight, axis};
use crate::fast::{
    FALLS_M_S, Fast, LAG_S, NEAR_ORBIT_M_S, NO_DIVE_BELOW_M, Place, air, view_pitch_rad,
};
use crate::lookout::{Senses, View, level};
use crate::plan::Plan;
use crate::{Controls, Course, CourseEnd, FlightMode, Globe, Phase, Progress, ShipState};

/// Height over the ground up to which a ship lifts off straight, by the calm law of the pilot.
const LIFT_M: f64 = 120.0;
/// Room over the highest ground that a ship on its way keeps. The calm law has to stay out of it.
const ROOM_M: f64 = 1500.0;
/// Below this height over the planet's radius, where the air allows little speed, a way that leads up
/// is at least this steep, as the sine of its angle.
const STEEP_BELOW_M: f64 = 10_000.0;
const STEEP: f64 = 0.7;
/// A way round the planet leads higher the longer it is, by this share of what is left, up to the
/// second: the speed allowed goes with the height.
const HIGHER_PER_M: f64 = 0.15;
const HIGHER_M: f64 = 30_000.0;
/// A landing is headed for from above: the point aimed at lies higher by this share of the way
/// left, up to the second, so that the ship comes down ever steeper.
const STEEPER: f64 = 0.5;
const STEEPER_FROM_M: f64 = 60_000.0;
/// From these shares of the sink allowed on a ship gains no more of it, over the gate and under it.
const SINKS_ON: [f64; 2] = [0.3, 0.35];
/// Level acceleration that a ship coming down has at least to get over its place in time.
const COMES_OVER_M_S2: f64 = 1.5;
/// A ship this near the line over its landing place, and this slow along the ground, comes
/// straight down from this height over the gate on.
const OVER_PLACE_M: f64 = 300.0;
const OVER_PLACE_M_S: f64 = 20.0;
const COLUMN_M: f64 = 3000.0;
/// A ship this near its place goes down without a climb first.
const AT_PLACE_M: f64 = 15.0;
/// Below this height the landing counts as the last of the course.
const SETTLE_BELOW_M: f64 = 30.0;
/// The calm law holds a point up to 15 m away.
const HOLD_WITHIN_M: f64 = 14.0;

/// How fast an error of the speed is taken back, per second.
const SPEED_GAIN: f64 = 0.8;
/// Shares of the acceleration allowed: what braking counts on, what a bend of the path may take,
/// and what is planned for climbs and for the way along the ground when both share it.
const BRAKE_SHARE: f64 = 0.9;
const BEND_SHARE: f64 = 0.4;
const PART_SHARE: f64 = 0.5;
/// The last of any way is flown at this speed per metre left.
const NEAR_PER_S: f64 = 0.5;
/// Acceleration of the climb to the height of a way round the planet, and the steepest climb.
const TO_WAY_M_S2: f64 = 7.0;
const STEEPEST: f64 = 0.7;
/// Turn rate of a ship that turns round, and the share of the time for half a turn in which it
/// does not brake.
const TURN_RAD_S: f64 = 0.6;
const LOST_IN_TURN: f64 = 0.7;
/// A ship is turned round once it lies this near the attitude wished for.
const TURNED_RAD: f64 = 0.35;
/// The thrust wished for changes sides in this time, and until then the ship lies as before.
const TURNS_AT_LEAST_S: f64 = 1.5;
/// The speed allowed is looked at so far ahead to brake as it falls, and with this lag.
const BRAKES_AHEAD_S: f64 = 0.1;
const BRAKES_LAG_S: f64 = 0.3;
/// Times this the part of a way that goes down is the share of the sink that it may end with.
const DOWNWARDS: f64 = 1.6;
/// Below this share of the speed allowed it speeds up again: on its way to a place in space, and to
/// a landing nearer than the length below, where the last of the braking leaves it slower than it
/// may be.
const TOO_SLOW: [f64; 2] = [0.6, 0.25];
const LONG_WAY_M: f64 = 60_000.0;
/// A ship slower than this brakes without a word about it.
const SLOW_M_S: f64 = 30.0;
/// A ship that tumbled is upright from this cosine of its lean on, and with a spin below this.
const UPRIGHT: f64 = 0.8;
const STEADY_RAD_S: f64 = 0.8;
/// Least level part of a direction that a ship turns its bow to.
const LEAST_WAY: f64 = 0.2;

/// So far a ship that leaves a dock goes straight on from where it was let go, with this
/// acceleration and up to this speed, before its course begins. Aside of that line by more than the
/// last the dock does not count.
const LEAVES_M: f64 = 45.0;
const LEAVES_M_S2: f64 = 20.0;
const LEAVES_M_S: f64 = 25.0;
const LEAVES_ASIDE_M: f64 = 20.0;

/// Where the last stretch to a pose begins.
const APPROACH_M: f64 = 12.0;
const APPROACH_M_S: f64 = 2.5;
/// Its greatest and least speed, its acceleration, and the speed per metre left.
const CLOSING_M_S: f64 = 6.0;
const LAST_M_S: f64 = 0.1;
const CLOSING_M_S2: f64 = 0.5;
const CLOSING_PER_S: f64 = 0.5;
/// Metres before the pose, the speed there, and what slows the ship down to it.
const SOFTLY: [f64; 2] = [0.5, 0.18];
const ARRIVES_M_S2: f64 = 0.4;
/// Share of the last stretch that is left for the way in with the hull as it has to lie. The ship
/// turns on the way there, and waits there until it lies so.
const TURNS_UNTIL: f64 = 0.35;
/// How far a ship may be off its line and its attitude to begin.
const LINED_UP_M: f64 = 1.0;
const FUNNEL: f64 = 3.0;
const LINED_UP_RAD: f64 = 0.09;
/// Within these the ship is there.
const THERE_M: f64 = 0.15;
const THERE_M_S: f64 = 0.08;
const THERE_RAD: f64 = 0.01;

/// Room over the height from which a free body falls as it does further up.
const OVER_FREE_M: f64 = 500.0;
/// Off its height by less than this a ship at the speed of the orbit trims itself into it.
const ORBIT_NEAR_M: f64 = 100.0;
/// A ship further than this over its orbit is on a way down that ends with a turn round. A nearer one
/// only climbed past it.
const ORBIT_FAR_M: f64 = 1000.0;
/// It comes there with this much less speed, along and up.
const SHORT_M_S: [f64; 2] = [1.0, 0.3];
/// The climb goes over into an orbit at least this share of [`ROOM_M`] under it.
const INTO_ORBIT_SHARE: f64 = 0.6;
/// Weight that is counted on at least, near the speed of an orbit.
const LEAST_WEIGHT_M_S2: f64 = 0.5;
/// Share of the acceleration with which a climb to an orbit ends, and its last speed per metre.
const CLIMB_ENDS: f64 = 0.95;
const INTO_ORBIT_PER_S: f64 = 1.0;
/// Share of the speed of the orbit that is reached during the climb, the time after the end of the
/// climb in which the last of it comes, and the greatest share of the acceleration for it.
const LEVEL_SOON: f64 = 0.2;
const LEVEL_AFTER_S: f64 = 1.2;
const LEVEL_MOST: f64 = 0.8;
/// Share of the acceleration for a climb to an orbit; the rest goes along the ground.
const UP_SHARE: f64 = 0.85;
/// Share of the speed allowed that a climb to an orbit takes.
const CLIMB_FIRST: f64 = 0.9;
/// Share of the time for a turn that the end of a climb is begun earlier, for a ship whose engines
/// swing half the way round and for any other.
const TURN_IN_CLIMB: [f64; 2] = [0.4, 1.0];
/// A course ends when for so long what is left of it has not fallen below this share of the least
/// so far. The longest trim into an orbit takes 40 s.
const GIVES_UP_S: f64 = 180.0;
const NEARER: f64 = 0.99;
/// An axis that moves by more than this takes the ship back.
const TAKES: f64 = 0.05;
/// Below this height over the ground a ship does not turn over for a sink.
const UPRIGHT_BELOW_M: f64 = 10_000.0;
const FALLING_SHARE: f64 = 0.75;
/// So much higher all of the thrust may bend the way.
const DIVES_OVER_M: f64 = 5000.0;
/// Weights of a climb and of a speed along the ground, as metres of the way left.
const CLIMB_COUNTS: f64 = 3.0;
const SPEED_COUNTS_S: f64 = 20.0;
/// How fast the time left follows the plan when the flight is off it, per second.
const TIME_GAIN: f64 = 0.1;
/// Share done that a course shows at most before it has arrived, and the one up to which it goes by
/// the time left. The rest is for a ship that comes later than the plan said.
const NOT_YET_DONE: f64 = 0.999;
const DONE_BY_PLAN: f64 = 0.99;
/// Least and greatest pace of the share done, in those of a flight that keeps to its plan, and the
/// time in which it closes in on its greatest value.
const DONE_PACE: [f64; 2] = [0.2, 3.0];
const DONE_ENDS_S: f64 = 60.0;

/// What the guide wishes for in a step.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Order {
    /// Change of the velocity over the ground.
    pub accel_m_s2: DVec3,
    /// Level direction for the bow.
    pub face: DVec3,
    /// The attitude to lie in, for a ship that closes in on a pose.
    pub pose: Option<DQuat>,
    /// How far the nose points down where the thrust leaves that open.
    pub nose_rad: f64,
    /// The push waits until the ship nearly lies right for it.
    pub waits: bool,
    /// The bow comes round to `face` during a push straight up or down, where any heading does, so
    /// that the turn at its end is a pitch alone and throws nobody aside.
    pub comes_round: bool,
}

/// The way from a place to the goal, at that place.
#[derive(Debug, Clone, Copy)]
struct Route {
    dir: DVec3,
    left_m: f64,
    /// Distance to a stretch round the planet, and its distance from the middle.
    bend: Option<(f64, f64)>,
}

/// A straight way out from a dock.
#[derive(Debug, Clone, Copy)]
struct Leaves {
    from_m: DVec3,
    out: DVec3,
    /// Where the bow points meanwhile.
    bow: DVec3,
}

#[derive(Debug, Clone)]
pub(crate) struct Guide {
    pub course: Course,
    pub phase: Phase,
    pub ended: Option<CourseEnd>,
    /// Level direction of the orbit, or the last one to the goal.
    way: DVec3,
    /// Time lost while the ship turns round.
    turn_s: f64,
    /// Since when it does.
    turning_s: f64,
    /// See [`TURN_IN_CLIMB`].
    turn_in_climb: f64,
    /// The way out of a dock, while the ship is on it.
    leaves: Option<Leaves>,
    /// See [`Guide::rights`].
    rights: bool,
    /// The axes that do not count as the pilot's.
    axes: [f64; 6],
    plan: Plan,
    left_s: f64,
    left_m: f64,
    /// Time that the whole course was to take, and the share of it that is done (D103).
    whole_s: f64,
    done: f64,
    nearest_left: f64,
    no_nearer_s: f64,
    gives_up_s: f64,
}

/// Speed towards a pose on the last stretch: slow enough on the last half metre that a dock takes
/// the ship at once and softly.
fn arrives(left_m: f64) -> f64 {
    let [last_m, last_m_s] = SOFTLY;
    if left_m <= last_m {
        left_m.max(0.0) * last_m_s / last_m
    } else {
        (last_m_s * last_m_s + 2.0 * ARRIVES_M_S2 * (left_m - last_m)).sqrt()
    }
}

/// Greatest speed from which a ship stops within `left_m` with an acceleration, the last of the
/// way at `per_s` metres a second for each metre.
fn stops(left_m: f64, accel: f64, per_s: f64) -> f64 {
    let near_m = accel / (per_s * per_s);
    if left_m <= near_m {
        left_m.max(0.0) * per_s
    } else {
        (2.0 * accel * (left_m - 0.5 * near_m)).sqrt()
    }
}

/// The same for a ship that goes on for `turn_s` before it brakes.
fn stops_after(turn_s: f64, left_m: f64, accel: f64, per_s: f64) -> f64 {
    let near = accel / per_s;
    let slow = left_m.max(0.0) / (turn_s + 1.0 / per_s);
    if slow < near {
        return slow;
    }
    let left_m = left_m - 0.5 * near / per_s;
    let lost = accel * turn_s;
    (lost * lost + 2.0 * accel * left_m).sqrt() - lost
}

/// The steady acceleration with which a ship at `speed` comes to rest in `left_m`, the last of the
/// way as in [`stops`].
fn braking(left_m: f64, speed: f64, per_s: f64) -> f64 {
    let far = speed / per_s;
    if far < left_m {
        per_s * per_s * (left_m - (left_m * left_m - far * far).sqrt())
    } else {
        per_s * speed
    }
}

/// Grows like `x` at first and comes to `most` without a corner, which a fast ship could not fly.
fn rounded(x: f64, most: f64) -> f64 {
    let share = (0.5 * x / most).min(1.0);
    most * share * (2.0 - share)
}

/// The angle between two unit vectors.
fn angle(a: DVec3, b: DVec3) -> f64 {
    RealField::atan2(a.cross(b).length(), a.dot(b))
}

fn arc_cos(x: f64) -> f64 {
    RealField::atan2((1.0 - x * x).max(0.0).sqrt(), x)
}

fn axes(controls: &Controls) -> [f64; 6] {
    let c = controls;
    [c.ahead, c.starboard, c.up, c.turn, c.pitch, c.roll].map(axis)
}

/// A ship that falls on its side or its head.
fn tumbles(state: &ShipState, up: DVec3) -> bool {
    lean(state, up) < 0.5 && state.velocity_m_s.dot(up) < -FALLS_M_S
}

/// Cosine of the angle between the ship's up and the planet's.
fn lean(state: &ShipState, up: DVec3) -> f64 {
    state.pose.dir_out(DVec3::Y).dot(up)
}

/// Distance from the planet's middle from which on no ground is in the way.
fn open_radius_m(globe: &Globe) -> f64 {
    globe.radius_m + globe.clear_m.max(0.0) + ROOM_M
}

impl Leaves {
    /// Whether the ship is still near the dock.
    fn goes_on(&self, senses: &Senses) -> bool {
        let gone_m = (senses.weight.centre_out_m() - self.from_m).dot(self.out);
        (-LEAVES_ASIDE_M..LEAVES_M).contains(&gone_m)
    }

    fn order(&self, place: &Place) -> Order {
        let accel = place.accel(self.out).min(LEAVES_M_S2);
        let off = self.out * LEAVES_M_S - place.senses.state.velocity_m_s;
        Order {
            accel_m_s2: (off * SPEED_GAIN).clamp_length_max(accel),
            face: self.bow,
            pose: None,
            nose_rad: 0.0,
            waits: false,
            comes_round: false,
        }
    }
}

impl Guide {
    /// A guide for a ship as it is now, `height_m` over the ground, without a plan yet.
    pub fn new(
        course: Course,
        controls: &Controls,
        senses: &Senses,
        globe: &Globe,
        height_m: f64,
    ) -> Self {
        let centre = senses.weight.centre_out_m();
        let velocity = senses.state.velocity_m_s;
        let up = centre.normalize_or(DVec3::Y);
        let agility = Agility::in_space(senses, up, 1.0);
        let spin = agility.spin_rad_s2.x.min(agility.spin_rad_s2.y).max(0.01);
        let half = std::f64::consts::PI;
        let turn_s = if TURN_RAD_S * TURN_RAD_S < half * spin {
            half / TURN_RAD_S + TURN_RAD_S / spin
        } else {
            2.0 * (half / spin).sqrt()
        };
        // The plane of an orbit nearest to the flight there is, east for a ship at rest: far up
        // the one against the stars, for which the orbit counts.
        let along = level(velocity, up);
        let star = level(velocity + globe.spin_rad_s.cross(centre), up);
        let flies = along.length() > SLOW_M_S && centre.length() < globe.radius_m + globe.free_m;
        let way = if flies { along } else { star };
        let way = way
            .try_normalize()
            .unwrap_or_else(|| crate::lookout::heading(&senses.state.pose, up));
        let swings = (senses.desc.thrusters.iter()).any(|t| t.main && t.swing.is_some());
        // A ship that flies away from its goal comes no nearer until it is back where it was.
        let accel = senses.desc.handling.fast.map_or(1.0, |f| f.accel_m_s2);
        let turns_back_s = 4.0 * velocity.length() / accel.max(1.0);
        let mut guide = Self {
            course,
            phase: Phase::Lift,
            ended: None,
            way,
            turn_s: LOST_IN_TURN * turn_s,
            turn_in_climb: TURN_IN_CLIMB[usize::from(!swings)],
            turning_s: 0.0,
            leaves: None,
            rights: tumbles(senses.state, up) && centre.length() < open_radius_m(globe),
            axes: axes(controls),
            plan: Plan::default(),
            left_s: 0.0,
            left_m: 0.0,
            whole_s: 0.0,
            done: 0.0,
            nearest_left: f64::INFINITY,
            no_nearer_s: 0.0,
            gives_up_s: GIVES_UP_S + turns_back_s,
        };
        guide.phase = if guide.is_at_the_goal(senses, globe) {
            Phase::Approach
        } else if (velocity.dot(up) > -FALLS_M_S
            && (height_m < LIFT_M
                || (along.length() > SLOW_M_S && centre.length() < open_radius_m(globe))))
            || guide.rights
        {
            // One that flies along the ground is flown as with keys, which see what is ahead.
            Phase::Lift
        } else if centre.length() < open_radius_m(globe) {
            Phase::Climb
        } else {
            Phase::Go
        };
        guide
    }

    /// Begins with the way out of the dock that let the ship go at a place and in a direction.
    pub fn leave(&mut self, let_go: Option<(DVec3, DVec3)>, senses: &Senses) {
        let Some((from_m, out)) = let_go.filter(|_| self.phase == Phase::Go) else {
            return;
        };
        let bow = senses.state.pose.dir_out(DVec3::NEG_Z);
        let leaves = Leaves { from_m, out, bow };
        let to = senses.weight.centre_out_m() - from_m;
        if leaves.goes_on(senses) && (to - out * to.dot(out)).length() < LEAVES_ASIDE_M {
            self.leaves = Some(leaves);
        }
    }

    /// Time in which a ship that turns round does not brake.
    pub fn turn_s(&self) -> f64 {
        self.turn_s
    }

    pub fn follow_plan(&mut self, plan: Plan) {
        self.left_s = plan.seconds();
        self.left_m = plan.metres();
        self.whole_s = self.left_s;
        self.done = 0.0;
        self.plan = plan;
    }

    pub fn progress(&self) -> Progress {
        Progress {
            course: self.course,
            phase: self.phase,
            left_s: self.left_s,
            left_m: self.left_m,
            done: self.done,
        }
    }

    /// The way from a ship at `from_m` to the goal.
    pub fn way_ahead(&self, from_m: DVec3) -> Vec<DVec3> {
        self.plan.way(self.left_m, from_m)
    }

    /// Whether the pilot took the ship. A key that was down when the course was set, and only goes
    /// up again, does not.
    pub fn is_taken(&mut self, controls: &Controls) -> bool {
        let mut taken = !controls.engines || !controls.computer;
        for (then, now) in self.axes.iter_mut().zip(axes(controls)) {
            if now.abs() < TAKES {
                *then = 0.0;
            }
            taken |= (now - *then).abs() > TAKES;
        }
        taken
    }

    /// The limits of a place for this course: wider ones on its way up (D102).
    pub fn limits<'a>(&self, place: Place<'a>) -> Place<'a> {
        let lands = matches!(self.course, Course::Land { .. });
        if self.phase == Phase::Climb || (!lands && self.phase > Phase::Climb) {
            place.rising()
        } else {
            place
        }
    }

    /// The fast law flies, whatever the height over the ground says.
    pub fn is_high(&self) -> bool {
        let lands = matches!(self.course, Course::Land { .. });
        let on_the_way = (Phase::Climb..=Phase::Brake).contains(&self.phase);
        on_the_way || (!lands && self.phase > Phase::Climb)
    }

    /// Close enough to the goal for the last stretch, with nothing in between.
    fn is_at_the_goal(&self, senses: &Senses, globe: &Globe) -> bool {
        let centre = senses.weight.centre_out_m();
        let speed = senses.state.velocity_m_s;
        match self.course {
            Course::Orbit { .. } => false,
            Course::Meet { pose, from_m } => {
                let to = pose.point_out(senses.weight.centre_m) - centre;
                let line = from_m.normalize_or_zero();
                let out = (-to.dot(line)).clamp(0.0, from_m.length());
                (to + line * out).length() < 2.0 * LINED_UP_M && speed.length() < APPROACH_M_S
            }
            Course::Land { at_m, ahead } => {
                let up = stands_at(senses, at_m, ahead).normalize_or(DVec3::Y);
                // The far side of the planet lies on the same line.
                centre.dot(up) > 0.0
                    && level(centre, up).length() < AT_PLACE_M
                    && level(speed, up).length() < 3.0
                    && centre.length() < open_radius_m(globe) + COLUMN_M
            }
        }
    }

    /// Distance from the planet's middle of the orbit.
    fn orbit_radius_m(globe: &Globe, height_m: f64) -> f64 {
        let least = (globe.free_m + OVER_FREE_M).max(globe.clear_m + ROOM_M);
        globe.radius_m + height_m.max(least)
    }

    /// The point that the ship flies to until its last stretch: for a landing one over the place,
    /// higher the further away the ship is.
    fn aim(&self, senses: &Senses, globe: &Globe, from: DVec3) -> DVec3 {
        match self.course {
            Course::Orbit { height_m } => {
                from.normalize_or(DVec3::Y) * Self::orbit_radius_m(globe, height_m)
            }
            Course::Meet { pose, from_m } => pose.point_out(senses.weight.centre_m) + from_m,
            Course::Land { at_m, ahead } => {
                let up = stands_at(senses, at_m, ahead).normalize_or(DVec3::Y);
                let away = angle(from.normalize_or(up), up) * globe.radius_m;
                up * (open_radius_m(globe) + rounded(STEEPER * away, STEEPER * STEEPER_FROM_M))
            }
        }
    }

    /// The way to the goal from a place, for a ship at `speed`.
    fn route(&self, senses: &Senses, globe: &Globe, from: DVec3, speed: f64) -> Route {
        self.route_round(senses, globe, from, speed, None)
    }

    /// The same round the planet at a height that is held, if one is given.
    fn route_round(
        &self,
        senses: &Senses,
        globe: &Globe,
        from: DVec3,
        speed: f64,
        held_m: Option<f64>,
    ) -> Route {
        let to = self.aim(senses, globe, from);
        let (r, to_r) = (from.length(), to.length());
        let up = from / r;
        let line = to - from;
        let length = line.length();
        let dir = line.normalize_or(up);
        let away = angle(up, to / to_r);
        let higher_m = rounded(HIGHER_PER_M * away * globe.radius_m, HIGHER_M);
        let round = held_m.unwrap_or((open_radius_m(globe) + higher_m).min(to_r));
        // Where the straight line comes nearest to the planet.
        let nearest = -from.dot(dir);
        let is_open = nearest <= 0.0
            || nearest >= length
            || r * r - nearest * nearest >= round * round * (1.0 - 1.0e-9);
        if is_open {
            let low = 1.0 - (r - globe.radius_m) / STEEP_BELOW_M;
            let steep = STEEP * (2.0 * low).clamp(0.0, 1.0);
            let rises = dir.dot(up);
            let dir = if rises > 0.0 && rises < steep && to_r - globe.radius_m > STEEP_BELOW_M {
                let along = level(dir, up).normalize_or_zero();
                along * (1.0 - steep * steep).sqrt() + up * steep
            } else {
                dir
            };
            return Route {
                dir,
                left_m: length,
                bend: None,
            };
        }
        let along = level(to, up).try_normalize().unwrap_or(self.way);
        let tangent = |r: f64| (r * r - round * round).max(0.0).sqrt();
        let past = |r: f64| arc_cos((round / r).min(1.0));
        let dir = if r > round {
            (along * round - up * tangent(r)) / r
        } else {
            let climb = stops(round - r, TO_WAY_M_S2, NEAR_PER_S).min(STEEPEST * speed.max(1.0));
            (along * (speed * speed - climb * climb).max(1.0).sqrt() + up * climb).normalize()
        };
        Route {
            dir,
            left_m: tangent(r)
                + round * (away - past(r) - past(to_r)).max(0.0)
                + tangent(to_r)
                + (round - r).max(0.0),
            bend: Some((tangent(r), round)),
        }
    }

    /// What is left of the course, by which its plan is read. Falls all the way.
    pub fn left(&self, senses: &Senses, globe: &Globe) -> f64 {
        let centre = senses.weight.centre_out_m();
        let velocity = senses.state.velocity_m_s;
        let r = centre.length();
        let climb = if self.phase <= Phase::Climb {
            CLIMB_COUNTS * (open_radius_m(globe) - r).max(0.0)
        } else {
            0.0
        };
        let route = || self.route(senses, globe, centre, velocity.length()).left_m;
        climb
            + match self.course {
                Course::Orbit { height_m } => {
                    let star = level(velocity + globe.spin_rad_s.cross(centre), centre / r);
                    let slow = (globe.mu_m3_s2 / r).sqrt() - star.dot(self.way);
                    (Self::orbit_radius_m(globe, height_m) - r).abs() + SPEED_COUNTS_S * slow.abs()
                }
                Course::Meet { pose, .. } if self.phase >= Phase::Approach => {
                    (pose.point_out(senses.weight.centre_m) - centre).length()
                }
                Course::Meet { from_m, .. } => route() + from_m.length(),
                Course::Land { at_m, .. } if self.phase >= Phase::Approach => {
                    (r - at_m.length()).max(0.0)
                }
                Course::Land { at_m, .. } => route() + open_radius_m(globe) - at_m.length(),
            }
    }

    /// Keeps the time and the way left, once a step.
    pub fn count(&mut self, senses: &Senses, globe: &Globe) {
        let left = self.left(senses, globe);
        let (left_s, left_m) = self.plan.at(left);
        self.left_s += ((left_s - self.left_s) * TIME_GAIN - 1.0) * senses.dt_s;
        self.left_s = self.left_s.max(0.0);
        self.left_m = left_m;
        self.go_on(left_s, senses.dt_s);
        if !self.gets_nearer(left, senses.dt_s) && self.ended.is_none() {
            self.ended = Some(CourseEnd::NoProgress);
        }
    }

    /// Moves the share done on, for a ship that the plan sees `plan_s` before the end. It always
    /// moves, also while the ship is behind its plan, and never by a leap.
    fn go_on(&mut self, plan_s: f64, dt_s: f64) {
        let whole_s = self.whole_s.max(dt_s);
        let by_time = 1.0 - self.left_s.min(plan_s) / whole_s;
        let [least, most] = DONE_PACE.map(|pace| pace * dt_s / whole_s);
        let least = least.min((NOT_YET_DONE - self.done) * dt_s / DONE_ENDS_S);
        self.done += (by_time.min(DONE_BY_PLAN) - self.done).clamp(least, most);
    }

    /// Whether what is left has fallen in the last minutes.
    pub fn gets_nearer(&mut self, left: f64, dt_s: f64) -> bool {
        if left < NEARER * self.nearest_left {
            self.nearest_left = left;
            self.no_nearer_s = 0.0;
        } else {
            self.no_nearer_s += dt_s;
        }
        self.no_nearer_s <= self.gives_up_s
    }

    /// Whether a pose to come to and the way into it lie where no ground can be.
    pub fn is_open(&self, globe: &Globe) -> bool {
        let Course::Meet { pose, from_m } = self.course else {
            return true;
        };
        let open_m = open_radius_m(globe);
        let at = pose.position_m;
        at.length() >= open_m && (at + from_m).length() >= open_m
    }

    /// The speed over the ground that the orbit of a course asks for.
    pub fn orbit_m_s(&self, globe: &Globe, centre: DVec3) -> f64 {
        let Course::Orbit { height_m } = self.course else {
            return 0.0;
        };
        let r = Self::orbit_radius_m(globe, height_m);
        let up = centre.normalize_or(DVec3::Y);
        let speed = (globe.mu_m3_s2 / r).sqrt();
        (self.way * speed - globe.spin_rad_s.cross(up * r)).length()
    }

    /// A ship that was set on its course in a tumble is not upright yet. The calm law rights it with
    /// the thrust there is by hand: engines that push harder while they swing would roll it on.
    pub fn rights(&mut self, state: &ShipState) -> bool {
        let up = state.pose.position_m.normalize_or(DVec3::Y);
        let spins = state.spin_rad_s.length();
        self.rights &= lean(state, up) < UPRIGHT || spins > STEADY_RAD_S;
        self.rights
    }

    /// The point of a plan has no attitude.
    pub fn is_upright(&mut self) {
        self.rights = false;
    }

    /// Whether a ship that lifts off goes over into its climb: high enough, or at once to end a
    /// fall.
    fn climbs_now(&self, senses: &Senses, up: DVec3, height_m: f64) -> bool {
        let velocity = senses.state.velocity_m_s;
        let is_due = height_m > LIFT_M || velocity.dot(up) < -FALLS_M_S;
        is_due && level(velocity, up).length() < SLOW_M_S && !self.rights
    }

    /// Goes on to the next phase on the way up.
    pub fn rise(&mut self, place: &Place, globe: &Globe) {
        if self.phase == Phase::Lift && self.climbs_now(place.senses, place.up, place.height_m) {
            self.phase = Phase::Climb;
        }
        if self.phase <= Phase::Climb && place.radius_m > self.climbs_to_m(globe) {
            self.phase = Phase::Go;
        }
    }

    /// Distance from the planet's middle at which the climb straight up ends.
    fn climbs_to_m(&self, globe: &Globe) -> f64 {
        let open_m = open_radius_m(globe);
        match self.course {
            // The least orbit lies there: the climb goes over into it before.
            Course::Orbit { height_m } => {
                open_m.min(Self::orbit_radius_m(globe, height_m) - INTO_ORBIT_SHARE * ROOM_M)
            }
            _ => open_m,
        }
    }

    /// Greatest speed of the climb to where nothing is in the way: one that ends at the height to
    /// which the course leads from there.
    pub fn climb_m_s(&self, place: &Place, globe: &Globe) -> f64 {
        let centre = place.centre_m();
        let to = self.aim(place.senses, globe, centre).length();
        let brakes = PART_SHARE * place.accel(-place.up);
        let climbs = if matches!(self.course, Course::Orbit { .. }) {
            // The weight alone slows a hull that stays level. From the end of this climb on the
            // ship turns and brakes with all it has.
            let ends_m = self.climbs_to_m(globe);
            let turn_s = self.turn_s * self.turn_in_climb;
            let there = stops_after(turn_s, to - ends_m, brakes, NEAR_PER_S);
            let falls = place.weight().max(0.0) * (ends_m - place.radius_m).max(0.0);
            (there * there + 2.0 * falls).sqrt()
        } else {
            let top = to.max(open_radius_m(globe)) + 0.2 * ROOM_M - place.radius_m;
            stops(top, brakes, NEAR_PER_S)
        };
        climbs.min(place.speed(place.up))
    }

    /// What to do on the way, for a hull that is `off_rad` from the attitude wished for.
    pub fn order(&mut self, place: &Place, globe: &Globe, off_rad: f64) -> Order {
        self.leaves = self.leaves.filter(|l| l.goes_on(place.senses));
        if let Some(leaves) = &self.leaves {
            return leaves.order(place);
        }
        match self.course {
            Course::Orbit { height_m } => self.orbit(place, globe, height_m),
            Course::Meet { pose, from_m } if self.phase >= Phase::Approach => self
                .close_in(
                    place,
                    pose.point_out(place.senses.weight.centre_m),
                    from_m,
                    off_rad,
                )
                .map_or_else(
                    || self.along(place, globe, off_rad),
                    |accel_m_s2| Order {
                        accel_m_s2,
                        face: pose.dir_out(DVec3::NEG_Z),
                        pose: Some(pose.orientation),
                        nose_rad: 0.0,
                        waits: false,
                        comes_round: false,
                    },
                ),
            Course::Land { at_m, ahead } if self.phase >= Phase::Approach => {
                let gate_m = place.radius_m - open_radius_m(globe);
                let holds_m_s = if gate_m > 0.0 {
                    SINKS_ON[0] * place.lowered(gate_m).sink().min(place.sink())
                } else {
                    SINKS_ON[1] * place.sink()
                };
                come_down(
                    place,
                    stands_at(place.senses, at_m, ahead),
                    ahead,
                    holds_m_s,
                )
            }
            _ => self.along(place, globe, off_rad),
        }
    }

    /// Along the route: ahead, round, and slower until the last stretch begins.
    fn along(&mut self, place: &Place, globe: &Globe, off_rad: f64) -> Order {
        let senses = place.senses;
        let (centre, up) = (place.centre_m(), place.up);
        let velocity = senses.state.velocity_m_s;
        let speed = velocity.length();
        let route = self.route(senses, globe, centre, speed);
        let dir = route.dir;
        // Straight up or down there is no way over the ground to face.
        let way = level(dir, up);
        if way.length() > LEAST_WAY {
            self.way = way.normalize();
        }
        let accel = place.accel_straight(-dir).min(place.accel_straight(dir));
        let brakes = BRAKE_SHARE * accel;
        let pace = velocity.dot(dir);
        let gravity = senses.around.gravity_m_s2(centre, velocity);
        if self.phase == Phase::Brake && pace < -SLOW_M_S {
            // Gone past, or pushed away: once more.
            self.phase = Phase::Go;
        }

        // How the direction changes a little further on.
        let step_m = (0.25 * speed).max(50.0).min(0.5 * route.left_m.max(1.0));
        let held_m = route.bend.map(|(_, round)| round);
        let next = centre + dir * step_m;
        let next = self.route_round(senses, globe, next, speed, held_m).dir;
        let bend = (next - dir) / step_m;
        // Low over the ground the ship stays upright, and on the long way to a landing only its
        // weight bends the way down.
        let lands = matches!(self.course, Course::Land { .. });
        let dives = if lands {
            ((place.height_m - UPRIGHT_BELOW_M) / DIVES_OVER_M).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let bends = |per_m: f64, falls: f64, dives: f64| {
            let push = BEND_SHARE * accel * dives;
            let falls = falls.max(0.0) * (FALLING_SHARE + (1.0 - FALLING_SHARE) * dives);
            ((push + falls) / per_m.max(1.0e-9)).sqrt()
        };
        let falls = gravity.dot(bend.normalize_or_zero());
        let pushes = if falls > 0.0 { dives } else { 1.0 };
        let mut most = bends(bend.length(), falls, pushes);
        if let Some((to_bend, round)) = route.bend {
            let there = bends(1.0 / round, gravity.length(), dives);
            most = most.min((there * there + 2.0 * brakes * to_bend).sqrt());
        }

        // The speed over the ground of a ship on its way to a landing ends over the place, and its
        // sink in time for the lower limits.
        let sinks = -dir.dot(up);
        let goal = self.aim(senses, globe, centre).normalize_or(up);
        let ground_m = angle(up, goal) * place.radius_m;
        let level_share = level(dir, up).length().max(1.0e-6);
        let level_accel = PART_SHARE * accel;
        // Straight down over the place the ship goes on as fast as it may come through the gate.
        let through = if lands {
            let gate_m = place.radius_m - open_radius_m(globe);
            place.lowered(gate_m.max(0.0)).sink()
        } else {
            0.0
        };
        // The same `on_m` further along the way.
        let falling_at = |on_m: f64, turn_s: f64, lag_s: f64| {
            let by_limit = if sinks > 0.01 {
                (place.lowered(sinks * on_m)).speed_after(dir, turn_s + lag_s)
            } else {
                f64::INFINITY
            };
            let by_way = if lands {
                let level_m = (ground_m - level_share * on_m).max(0.0);
                let ends = stops_after(turn_s + lag_s, level_m, level_accel, NEAR_PER_S);
                let ends = ends / level_share;
                // A flat way comes to its end over the place, and only a steep one goes on down.
                let falls = through * (DOWNWARDS * sinks).clamp(0.0, 1.0);
                (ends * ends + falls * falls).sqrt()
            } else if turn_s > 0.0 {
                stops_after(turn_s, route.left_m, brakes, NEAR_PER_S)
            } else {
                f64::INFINITY
            };
            by_limit.min(by_way)
        };
        let falling = |turn_s: f64, lag_s: f64| falling_at(0.0, turn_s, lag_s);
        most = most.min(place.speed_after(dir, LAG_S));

        // What it may still have so near to a goal in space, but for the last stretch before it,
        // which it takes slower.
        let near = stops(route.left_m, brakes, NEAR_PER_S);
        let is_near = route.left_m < 0.6 * brakes / (NEAR_PER_S * NEAR_PER_S);
        let allowed = if lands {
            most.min(falling(0.0, LAG_S))
        } else if is_near {
            0.0
        } else {
            most.min(near)
        };
        match self.phase {
            Phase::TurnRound => {
                self.turning_s += senses.dt_s;
                if off_rad < TURNED_RAD && self.turning_s > TURNS_AT_LEAST_S {
                    self.phase = Phase::Brake;
                }
            }
            // Much slower than it may be, it has a long way before it still.
            Phase::Brake
                if pace < TOO_SLOW[usize::from(lands && ground_m < LONG_WAY_M)] * allowed =>
            {
                self.phase = Phase::Go;
            }
            Phase::Brake => {}
            _ => {
                let ends = falling(self.turn_s, LAG_S);
                if pace > SLOW_M_S && pace >= ends - 1.0 {
                    self.phase = Phase::TurnRound;
                    self.turning_s = 0.0;
                } else {
                    most = most.min(ends);
                }
            }
        }
        let is_braking = self.phase >= Phase::TurnRound;
        if is_braking && !lands {
            most = most.min(falling(0.0, 1.0 / SPEED_GAIN));
        }
        let mut ahead = SPEED_GAIN * (most - pace);
        if is_braking && lands {
            // One push from the turn on: as the speed allowed falls, and the less the slower the
            // ship is than that, so that it neither coasts nor speeds up again.
            let on_m = (BRAKES_AHEAD_S * pace).max(1.0);
            let now = falling(0.0, BRAKES_LAG_S).max(1.0);
            let then = falling_at(on_m, 0.0, BRAKES_LAG_S);
            let falls = ((now * now - then * then) / (2.0 * on_m)).max(0.0);
            let share = (pace / now).clamp(0.0, 1.0);
            ahead = ahead.min(-falls * share * share + SPEED_GAIN * (now - pace).min(0.0));
        }
        if !lands {
            let left_m = route.left_m;
            if is_near && pace < near {
                ahead = ahead.min(SPEED_GAIN * (near - pace) - NEAR_PER_S * pace);
            } else if is_braking {
                ahead = ahead.min(-braking(left_m, pace.max(0.0), NEAR_PER_S));
            }
            if left_m < APPROACH_M && speed < APPROACH_M_S {
                self.phase = Phase::Approach;
            }
        } else if ground_m < OVER_PLACE_M
            && place.level_m_s.length() < OVER_PLACE_M_S + NEAR_PER_S * ground_m
            && place.radius_m < open_radius_m(globe) + COLUMN_M
        {
            self.phase = Phase::Approach;
        }

        // Errors across the way go first, then the speed along it.
        let across = bend * (pace * pace.abs()) - (velocity - dir * pace) * SPEED_GAIN;
        let across = across.clamp_length_max(0.7 * accel);
        let rest = (accel * accel - across.length_squared()).max(0.0).sqrt();
        let push = place.accel_straight(dir * ahead.signum());
        let mut wished = across + dir * ahead.clamp(-rest.min(push), rest.min(push));
        if lands {
            // Not under the gate before the ship is over the place.
            let gate_m = place.radius_m - open_radius_m(globe);
            let most = stops(
                gate_m - LAG_S * (-place.climb_m_s).max(0.0),
                level_accel,
                NEAR_PER_S,
            );
            let least = SPEED_GAIN * (-most - place.climb_m_s);
            let up_part = wished.dot(up);
            wished += up * (up_part.max(least.min(accel)) - up_part);
            // Nor past the place along the ground.
            let to_place = level(goal, up).normalize_or_zero();
            let ends = stops(ground_m, level_accel, NEAR_PER_S);
            let most = SPEED_GAIN * (ends - velocity.dot(to_place));
            let part = wished.dot(to_place);
            if is_braking && part > most {
                wished += to_place * (most.max(-accel) - part);
            }
        }
        Order {
            accel_m_s2: stays_upright(place, wished),
            face: match self.course {
                Course::Meet { pose, .. } if is_braking && speed < 3.0 * SLOW_M_S => {
                    pose.dir_out(DVec3::NEG_Z)
                }
                // Tail first: the engines reach further ahead than back.
                Course::Land { .. } if is_braking => -self.way,
                _ => self.way,
            },
            pose: None,
            nose_rad: 0.0,
            waits: self.phase == Phase::Go,
            comes_round: false,
        }
    }

    /// The last stretch to a pose. `None` for a ship that was pushed away from it.
    fn close_in(
        &mut self,
        place: &Place,
        at_m: DVec3,
        from_m: DVec3,
        off_rad: f64,
    ) -> Option<DVec3> {
        let velocity = place.senses.state.velocity_m_s;
        let to = at_m - place.centre_m();
        let long = from_m.length();
        let line = -from_m.normalize_or_zero();
        let left = to.dot(line);
        let aside = to - line * left;
        if aside.length() > 3.0 * APPROACH_M || left > long + 3.0 * APPROACH_M {
            self.phase = Phase::Go;
            return None;
        }
        let gain = 1.0;
        let pace = velocity.dot(line);
        // In a funnel: the nearer, the less it may still be off its line.
        let waits_m = if off_rad < LINED_UP_RAD {
            (FUNNEL * aside.length()).min(TURNS_UNTIL * long)
        } else if aside.length() < 3.0 * LINED_UP_M {
            TURNS_UNTIL * long
        } else {
            long
        };
        let begun = left < TURNS_UNTIL * long - 2.0 * LINED_UP_M;
        let lined_up = off_rad < LINED_UP_RAD && waits_m < LINED_UP_M;
        let closing = if lined_up || begun {
            let soon = left - pace.max(0.0) / gain;
            let least = if left > 0.5 * THERE_M { LAST_M_S } else { 0.0 };
            (arrives(soon).max(least)).min(CLOSING_M_S) + CLOSING_PER_S * left.min(0.0)
        } else {
            // Back with half of it: the same jets take the ship to the line.
            let (on_m, back_m) = ((left - waits_m).max(0.0), (waits_m - left).max(0.0));
            let on = stops(on_m, CLOSING_M_S2, CLOSING_PER_S);
            let back = stops(back_m, 0.5 * CLOSING_M_S2, CLOSING_PER_S);
            on.min(CLOSING_M_S) - back.min(CLOSING_M_S)
        };
        let off = aside.length();
        let back = aside.normalize_or_zero() * stops(off, 0.5 * CLOSING_M_S2, CLOSING_PER_S);
        let wanted = line * closing + back;
        if to.length() < 1.0 {
            self.phase = Phase::Settle;
        }
        if to.length() < THERE_M && velocity.length() < THERE_M_S && off_rad < THERE_RAD {
            self.ended = Some(CourseEnd::Arrived);
        }
        Some((wanted - velocity) * gain)
    }

    /// Up or down to the height of the orbit and to the speed round the planet. Some of that speed
    /// is reached on the way, and the rest while the climb ends: one push, which turns from up over
    /// ahead to a little down and back, does both and never lets the climb begin again.
    fn orbit(&mut self, place: &Place, globe: &Globe, height_m: f64) -> Order {
        let senses = place.senses;
        let (centre, up, r) = (place.centre_m(), place.up, place.radius_m);
        // A direction that stands still against the stars turns back in this frame.
        let way = self.way - globe.spin_rad_s.cross(self.way) * senses.dt_s;
        self.way = level(way, up).normalize_or(self.way);
        let accel = place.accel(up).min(place.accel(-up));
        // Low over the ground the ship stays upright, and its weight alone ends a climb.
        let part = if place.height_m < NO_DIVE_BELOW_M {
            CLIMB_ENDS * accel.min(place.weight().max(LEAST_WEIGHT_M_S2))
        } else {
            CLIMB_ENDS * accel
        };

        let rise = Self::orbit_radius_m(globe, height_m) - r;
        let (rise_m, to) = (rise.abs(), rise.signum());
        let climb = place.climb_m_s;
        let nears = climb * to;
        let dir = senses.state.velocity_m_s.normalize_or(up);
        let most = place.speed_after(dir, LAG_S);
        let round = (globe.mu_m3_s2 / r).sqrt() - SHORT_M_S[0];
        let around = self.way * round - level(globe.spin_rad_s.cross(centre), up);

        // The speed along the ground is there soon after the height is.
        let ends_s = LEVEL_AFTER_S
            + if rise_m < ORBIT_NEAR_M {
                2.0 / INTO_ORBIT_PER_S * rise_m / ORBIT_NEAR_M
            } else {
                2.0 * rise_m / nears.max(1.0)
            };
        let off = around - place.level_m_s;
        let level_part = (off.length() / ends_s).min(LEVEL_MOST * part);
        let climb_part = (part * part - level_part * level_part).sqrt();
        // The weight ends a climb, but a way down only after half a turn.
        let turning_s = self.turn_s * if to > 0.0 { self.turn_in_climb } else { 1.0 };
        let brakes_at = stops_after(
            turning_s + LAG_S * 0.5,
            rise_m,
            climb_part,
            INTO_ORBIT_PER_S,
        );
        if self.phase == Phase::Go && nears > SLOW_M_S && nears >= brakes_at {
            self.phase = Phase::Brake;
        } else if self.phase == Phase::Brake && nears < 0.0 && rise_m > ORBIT_NEAR_M {
            self.phase = Phase::Go;
        }
        let comes_down = to < 0.0 && rise_m > ORBIT_FAR_M;
        let ends = self.phase == Phase::Brake;
        let up_accel = if rise_m < ORBIT_NEAR_M {
            // The last of the way into an orbit is a push ahead and up, which the engines give
            // without a turn of the ship.
            INTO_ORBIT_PER_S * (-SHORT_M_S[1] - climb)
        } else if ends {
            -to * braking(rise_m, nears.max(0.0), INTO_ORBIT_PER_S)
        } else {
            let climbs = to * brakes_at.min(CLIMB_FIRST * most);
            let climbs = climbs.max(-place.sink());
            (SPEED_GAIN * (climbs - climb)).min(UP_SHARE * accel)
        }
        .clamp(-accel, accel);
        let rest = (accel * accel - up_accel * up_accel).max(0.0).sqrt();
        let level_accel = if ends || rise_m < ORBIT_NEAR_M {
            off / ends_s
        } else {
            let soon = around * LEVEL_SOON;
            let soon = soon.clamp_length_max((most * most - climb * climb).max(0.0).sqrt());
            let soon = (soon - place.level_m_s) * SPEED_GAIN;
            if !comes_down {
                soon
            } else {
                // On a way down the end of the push leaves thrust for this just before the ship
                // turns round to brake. More than the braking has of it would turn the hull aside.
                soon.clamp_length_max(off.length() / ends_s)
            }
        };
        let accel_m_s2 = level_accel.clamp_length_max(rest) + up * up_accel + place.bend_m_s2;
        let nose_rad = if ends || rise_m < ORBIT_NEAR_M {
            view_pitch_rad(globe, r, around.length())
        } else {
            0.0
        };
        Order {
            // Over all land a climb may end with the ship on its head.
            accel_m_s2: if r > globe.radius_m + globe.clear_m {
                accel_m_s2
            } else {
                stays_upright(place, accel_m_s2)
            },
            face: self.way,
            pose: None,
            nose_rad,
            waits: self.phase == Phase::Go,
            comes_round: comes_down,
        }
    }

    /// Straight up to where nothing is in the way, and the drift taken back.
    fn straight_up(&mut self, place: &Place, globe: &Globe) -> Order {
        let climbs = self.climb_m_s(place, globe);
        let accel = place.accel(place.up).min(place.steady_accel());
        let up = (SPEED_GAIN * (climbs - place.climb_m_s)).clamp(-place.weight().max(0.0), accel);
        let drift = (-place.level_m_s * SPEED_GAIN).clamp_length_max(PART_SHARE * accel);
        Order {
            accel_m_s2: place.up * up + drift,
            face: self.way,
            pose: None,
            nose_rad: 0.0,
            waits: false,
            comes_round: false,
        }
    }

    /// Near enough to the height of the orbit for the fast law to trim the ship into it.
    pub fn trims(&self, place: &Place, globe: &Globe) -> bool {
        match self.course {
            Course::Orbit { height_m } if self.phase >= Phase::Go => {
                let off = Self::orbit_radius_m(globe, height_m) - place.radius_m;
                let climb = place.climb_m_s;
                let is_short = climb < 0.0 && climb > -2.0 * SHORT_M_S[1]
                    || self.phase == Phase::Brake && place.off_round(globe) < NEAR_ORBIT_M_S;
                (off.abs() < 2.0 * ORBIT_NEAR_M && is_short) || self.phase == Phase::Settle
            }
            _ => false,
        }
    }

    /// Flies a step by the fast law.
    pub fn fly(
        &mut self,
        fast: &mut Fast,
        senses: &Senses,
        view: &View,
        globe: &Globe,
    ) -> (FlightMode, Option<crate::allocate::Wish>) {
        let place = match senses.desc.handling.fast {
            Some(limits) => Place::new(senses, limits, view.up, view.height_m),
            None => return (FlightMode::Fast, None),
        };
        self.rise(&place, globe);
        let place = self.limits(place);
        if self.phase == Phase::Climb {
            let order = self.straight_up(&place, globe);
            return (FlightMode::Fast, Some(fast.obey(&place, &order)));
        }
        if self.phase == Phase::Lift {
            let most = place.speed(place.up).max(1.0);
            let keys = Controls {
                up: (self.climb_m_s(&place, globe) / most).min(1.0),
                ahead: -1.0,
                ..Controls::default()
            };
            return fast.fly(&keys, senses, view);
        }
        if self.trims(&place, globe)
            && let Some((mode, wish)) = fast.fly_round(globe, &place)
        {
            self.phase = Phase::Settle;
            if mode == FlightMode::Orbit {
                self.ended = Some(CourseEnd::Arrived);
            }
            return (mode, wish);
        }
        let order = self.order(&place, globe, fast.off_rad().length());
        (FlightMode::Fast, Some(fast.obey(&place, &order)))
    }

    /// The keys with which the calm law flies the ship up, or down over its place.
    pub fn keys(&mut self, flight: &mut Flight, senses: &Senses, view: &View) -> Controls {
        // Without a key the ship stops.
        flight.cruise_m_s = 0.0;
        let mut keys = Controls {
            engines: true,
            up: 1.0,
            ..Controls::default()
        };
        if self.phase < Phase::Approach {
            if self.phase == Phase::Lift && self.climbs_now(senses, view.up, view.height_m) {
                self.phase = Phase::Climb;
            }
            return keys;
        }
        let Course::Land { at_m, ahead } = self.course else {
            return keys;
        };
        if view.height_m < SETTLE_BELOW_M {
            self.phase = Phase::Settle;
        }
        keys.up = -1.0;
        let at_m = stands_at(senses, at_m, ahead);
        let off = level(at_m - senses.weight.centre_out_m(), view.up);
        if view.pace.length() < 3.0 && !view.contact {
            let near = off.clamp_length_max(HOLD_WITHIN_M);
            flight.hold_m = Some(senses.weight.centre_out_m() + near);
        }
        if let Some(ahead) = level(ahead, view.up).try_normalize() {
            // To starboard above 0.
            let side = ahead.dot(view.starboard);
            let turn = if ahead.dot(view.bow) < 0.0 {
                side.signum()
            } else {
                side
            };
            if turn.abs() > 0.01 {
                keys.turn = turn.clamp(-1.0, 1.0);
            }
        }
        keys
    }

    /// Sees after a step of the calm law whether the ship stands.
    pub fn sees(&mut self, flight: &Flight) {
        if self.phase < Phase::Approach {
            return;
        }
        if flight.too_steep {
            self.ended = Some(CourseEnd::CannotLand);
        } else if flight.mode == FlightMode::Landed {
            self.ended = Some(CourseEnd::Arrived);
        }
    }
}

/// Where the centre of mass comes to when the ship's origin stands over its place.
fn stands_at(senses: &Senses, at_m: DVec3, ahead: DVec3) -> DVec3 {
    let up = at_m.normalize_or(DVec3::Y);
    let centre = senses.weight.centre_m;
    level(ahead, up)
        .try_normalize()
        .map_or(at_m, |bow| at_m + bow.cross(up) * centre.x - bow * centre.z)
}

/// Straight down over the landing place, as fast as the limits allow.
fn come_down(place: &Place, at_m: DVec3, ahead: DVec3, holds_m_s: f64) -> Order {
    let up = at_m.normalize_or(place.up);
    let off = -level(place.centre_m(), up);
    let far = off.length();
    let accel = place.accel(place.up);
    let to = off.normalize_or_zero() * stops(far, 0.25 * accel, NEAR_PER_S);
    // With the slowing down that goes on all the way there, once it is as fast as it may be.
    let pace = place.level_m_s.dot(to.normalize_or_zero()).max(0.0);
    let share = (pace / to.length().max(1.0e-3)).min(1.0);
    let slows = (NEAR_PER_S * pace).min(0.25 * accel) * share * share;
    let aside = (to - place.level_m_s) * SPEED_GAIN - to.normalize_or_zero() * slows;
    let aside = aside.clamp_length_max(PART_SHARE * accel);
    // A ship that comes in fast gains no more: the air soon slows it down anyway.
    let sinks = -place.climb_m_s;
    let most = place.sink();
    let sinks_to = if sinks > holds_m_s {
        most.min(sinks)
    } else {
        most
    };
    // Not down before it is over the place.
    let over_s = 2.0 * (far / COMES_OVER_M_S2).sqrt();
    let sinks_to = sinks_to.min(place.height_m / over_s.max(0.1));
    let sink = (SPEED_GAIN * (sinks - sinks_to)).clamp(-accel, accel);
    Order {
        accel_m_s2: held_upright(place, aside + place.up * sink),
        face: ahead,
        pose: None,
        nose_rad: 0.0,
        waits: false,
        comes_round: false,
    }
}

/// Takes from a wish to sink what would stand the ship on its nose low over the ground: some of the
/// weight is always left to the engines, whatever the air holds.
fn stays_upright(place: &Place, wished: DVec3) -> DVec3 {
    if place.height_m > UPRIGHT_BELOW_M {
        wished
    } else {
        held_upright(place, wished)
    }
}

/// The same at any height.
fn held_upright(place: &Place, wished: DVec3) -> DVec3 {
    let sink = wished.dot(place.up);
    let held = air(place.senses).0.dot(place.up).max(0.0);
    let least = held - FALLING_SHARE * place.weight().max(0.0);
    wished + place.up * (sink.max(least) - sink)
}
