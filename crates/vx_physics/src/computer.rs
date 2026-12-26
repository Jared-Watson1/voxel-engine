//! The flight computer (D78, D88): turns what the pilot asks for into a push and a turn that
//! are smooth enough to stand in, and hands them to the thrusters.
//!
//! It never steers at the pilot's wish directly. A wish moves a commanded speed whose
//! acceleration and jerk are limited; the ship follows the command, which it knows ahead, and
//! only the small rest is feedback. So nothing rocks after a stop although engines and hull
//! are slow.

use glam::{DMat3, DQuat, DVec2, DVec3};
use vx_core::Pose;

use crate::agility::Agility;
use crate::allocate::{Allocator, Wish};
use crate::forces::ThrusterTarget;
use crate::ground::{sin_cos, turn_about};
use crate::lookout::{Ahead, Course, Lookout, Senses, View, heading, level};
use crate::underside::Underside;
use crate::{Controls, FlightMode, Handling, ShipDesc};

/// Speed over the ground above which the legs stay in.
pub(crate) const LEGS_IN_M_S: f64 = 60.0;

/// Greatest change of the commanded acceleration, and when the ground ahead asks for it.
const JERK_M_S3: f64 = 2.5;
const URGENT_JERK_M_S3: f64 = 4.0;
/// Greatest commanded acceleration up and down, and when the ground ahead asks for it.
const CLIMB_ACCEL_M_S2: f64 = 2.5;
const URGENT_CLIMB_ACCEL_M_S2: f64 = 4.0;
/// Share of the ship's level acceleration used at walking pace and slower; full from 40 m/s on.
const SLOW_ACCEL_SHARE: f64 = 0.5;
/// How fast errors of level speed and of climb are taken back, per second.
const SPEED_GAIN: f64 = 0.8;
const CLIMB_GAIN: f64 = 1.5;
/// Greatest acceleration that taking back an error may add.
const MAX_CORRECTION_M_S2: f64 = 2.5;
/// How far the commanded speed may run ahead of the ship, or the ship be pushed off it.
const MAX_LAG_M_S: f64 = 4.0;
/// Speed asked for per metre off the point or height held, and its greatest value for a point.
const HOLD_GAIN: f64 = 0.25;
const HEIGHT_GAIN: f64 = 0.5;
const MAX_HOLD_M_S: f64 = 2.0;
/// A point further off than this is given up for the one where the ship stops.
const MAX_HOLD_M: f64 = 15.0;
/// The lean follows its goal as a critically damped spring of this rate, so that it starts and
/// ends without a jerk. The commands run ahead of it by its delay.
const LEAN_RATE: f64 = 2.0;
/// How far the hull may be off the wanted lean before the level push waits for it, and where it
/// is given up. Beyond that the wanted lean comes back to the hull.
const LAGS_FROM_RAD: f64 = 0.1;
const LAGS_FULLY_RAD: f64 = 0.35;
/// Turn asked for per radian off the wanted attitude, its greatest value, and how fast an error
/// of the turn is taken back.
const ATTITUDE_GAIN: f64 = 1.5;
const MAX_RIGHTING_RAD_S: f64 = 0.6;
const SPIN_GAIN: f64 = 4.0;
const MAX_SPIN_RAD_S2: f64 = 1.0;
const TURN_ACCEL_RAD_S2: f64 = 0.3;
/// Share of the greatest lean that a turn uses; the rest is left to correct with.
const TURN_LEAN_SHARE: f64 = 0.9;
/// Turn that a full axis gives with the computer off.
const MANUAL_SPIN_RAD_S2: f64 = 0.6;
/// Time over which the push of air on the hull is measured.
const AIR_EASE_S: f64 = 0.25;
/// Greatest sink by height, and what is left of it at the ground.
const SINK_PER_M: f64 = 0.35;
const SINK_BRAKE_M_S2: f64 = 1.5;
const LEAST_SINK_M_S: f64 = 0.6;
/// A fall that needs a stronger brake than this to end over the ground gets it, up to the thrust
/// there is and without regard for the jerk.
const HARD_BRAKE_M_S2: f64 = 3.5;
const HARD_JERK_M_S3: f64 = 60.0;
const HARD_BRAKE_ROOM_M: f64 = 3.0;
/// Greatest level speed at the ground, and by the height over it: in flight, and with the key down
/// held, when the ship is to come to the ground also where that rises.
const SPEED_AT_GROUND_M_S: f64 = 1.0;
const SPEED_PER_M: f64 = 2.5;
const LANDING_SPEED_PER_M: f64 = 1.0;
/// Engines that start this low over the ground let the ship stand.
const STANDS_BELOW_M: f64 = 0.3;
/// A level key asks the lookout for at least this share of the hover speed.
const COURSE_SHARE: f64 = 0.5;
/// Share of the weight that the thrust still carries once feet are down, and how fast it gets
/// there. The rest gives the feet the grip that a ship lying along a slope needs.
const SETTLED_LIFT: f64 = 0.65;
const SETTLING_PER_S: f64 = 0.35;

/// What the thrusters did in a step and what the ship did, outer axes, without gravity.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Answer {
    pub thrust_m_s2: DVec3,
    pub thrust_rad_s2: DVec3,
    pub ship_m_s2: DVec3,
    pub ship_rad_s2: DVec3,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Computer {
    allocator: Allocator,
    flight: Option<Flight>,
    /// Acceleration and turn that air and water give the ship.
    air_m_s2: DVec3,
    air_rad_s2: DVec3,
}

/// A commanded speed and its acceleration.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Command {
    pub speed: DVec2,
    pub accel: DVec2,
}

impl Command {
    /// Moves towards `goal` with at most `accel` and `jerk` and returns the jerk of the step.
    /// `rate` is the share of the full rates that the ship can follow.
    fn ease(&mut self, goal: DVec2, accel: f64, jerk: f64, rate: f64, dt_s: f64) -> DVec2 {
        let gap = goal - self.speed;
        let size = gap.length();
        let jerk = jerk * rate * rate;
        // The acceleration from which the jerk still ends it at the goal.
        let most = accel
            .min(0.8 * (2.0 * jerk * size).sqrt())
            .min(1.5 * rate * size);
        let change = (gap.normalize_or_zero() * most - self.accel).clamp_length_max(jerk * dt_s);
        self.accel += change;
        self.speed += self.accel * dt_s;
        change / dt_s
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Flight {
    pub mode: FlightMode,
    /// Share of the push and turn that is given: goes to 0 on the ground.
    pub power: f64,
    /// Horizontal heading the ship shall have, and its turn to port.
    pub bow: DVec3,
    pub turn_rad_s: f64,
    /// Level speed to starboard and ahead of `bow`.
    pub pace: Command,
    /// Climb, in x.
    pub climb: Command,
    /// Height still to climb to the one held.
    pub rise_m: Option<f64>,
    /// The point held.
    pub hold_m: Option<DVec3>,
    /// Speed ahead that cruise holds.
    pub cruise_m_s: f64,
    /// The key that slows the ship in cruise was pressed at speed: it stops at a standstill.
    pub braking: bool,
    /// Tangents of the lean to starboard and ahead.
    pub lean: DVec2,
    pub lean_rate: DVec2,
    pub contact_s: f64,
    pub clear_s: f64,
    /// Share of the lift that is given while settling.
    pub carried: f64,
    /// The thrust goes down after a landing.
    pub ending: bool,
    /// How long the hull has lain still on something, and how long the ship has slid.
    pub lies_s: f64,
    pub slides_s: f64,
    /// Speed of a slide, which falls no faster than one that will not end.
    pub skid_m_s: f64,
    /// Back in the air from a slope too steep to stand on; and the key down was let go since.
    pub too_steep: bool,
    pub let_go: bool,
    /// The axis up as the computer takes it.
    pub up: f64,
    pub lookout: Lookout,
    pub underside: Underside,
}

fn smooth(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn tan(angle_rad: f64) -> f64 {
    let (sin, cos) = sin_cos(angle_rad);
    sin / cos
}

pub(crate) fn axis(value: f64) -> f64 {
    if value.is_finite() {
        value.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

impl Computer {
    /// Forgets the flight, for a ship whose engines stop or that was put elsewhere.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// The ship hovers over a slope it slid on.
    pub fn too_steep(&self) -> bool {
        self.flight.as_ref().is_some_and(|f| f.too_steep)
    }

    /// Learns from a step what the air did. In contact the ground would count as air.
    pub fn learn(&mut self, answer: &Answer, contact: bool, dt_s: f64) {
        let (push, spin) = if contact {
            (DVec3::ZERO, DVec3::ZERO)
        } else {
            (
                (answer.ship_m_s2 - answer.thrust_m_s2).clamp_length_max(8.0),
                (answer.ship_rad_s2 - answer.thrust_rad_s2).clamp_length_max(1.0),
            )
        };
        let share = dt_s / (dt_s + AIR_EASE_S);
        self.air_m_s2 += (push - self.air_m_s2) * share;
        self.air_rad_s2 += (spin - self.air_rad_s2) * share;
    }

    /// Writes the targets of all thrusters for a step with the engines on. Also gives the height
    /// that the computer flew by, if it flew.
    pub fn steer(
        &mut self,
        controls: &Controls,
        senses: &Senses,
        targets: &mut [ThrusterTarget],
    ) -> (FlightMode, Option<f64>) {
        let (mode, height_m, wish) = if controls.computer {
            self.fly(controls, senses)
        } else {
            self.flight = None;
            (FlightMode::Manual, None, Some(by_hand(controls, senses)))
        };
        match wish {
            Some(wish) => self.allocator.assign(senses, &wish, targets),
            None => {
                self.allocator = Allocator::default();
                targets.fill(ThrusterTarget::default());
            }
        }
        (mode, height_m)
    }

    fn fly(
        &mut self,
        controls: &Controls,
        senses: &Senses,
    ) -> (FlightMode, Option<f64>, Option<Wish>) {
        let centre = senses.weight.centre_out_m();
        let gravity = (senses.around).gravity_m_s2(centre, senses.state.velocity_m_s);
        let g = gravity.length();
        if !(g > 0.0 && g.is_finite()) {
            // No up to fly by.
            self.flight = None;
            return (FlightMode::Manual, None, Some(by_hand(controls, senses)));
        }
        let up = -gravity / g;
        let starts = self.flight.is_none();
        let flight = self
            .flight
            .get_or_insert_with(|| Flight::start(senses.desc, &senses.state.pose, up));
        flight.keep_bow(&senses.state.pose, up);
        let mut view = View::new(senses, up, g, flight.bow);
        flight.feel_hull(senses, &mut view);
        flight.look_under(controls, senses, &mut view);
        if starts && !view.contact && view.height_m > STANDS_BELOW_M {
            // Engines on in the air, or the computer after a pilot by hand: it flies at once.
            flight.take_over(senses, &view, None);
            flight.power = 1.0;
        }
        flight.choose_mode(controls, senses, &view);
        if flight.mode == FlightMode::Landed {
            return (FlightMode::Landed, Some(view.height_m), None);
        }
        let wish = flight.wish(controls, senses, &view, self.air_m_s2, self.air_rad_s2);
        (flight.mode, Some(view.height_m), Some(wish))
    }
}

/// The axes as shares of thrust and turn, with nothing held and nothing damped.
fn by_hand(controls: &Controls, senses: &Senses) -> Wish {
    let all_n: f64 = (senses.desc.thrusters.iter().zip(senses.limits))
        .filter(|(t, _)| t.main)
        .map(|(t, limit)| t.max_n * limit)
        .sum();
    let accel = senses.desc.handling.accel_m_s2;
    Wish {
        axes: [DVec3::X, DVec3::Y, DVec3::NEG_Z],
        push_m_s2: DVec3::new(
            axis(controls.starboard) * accel,
            axis(controls.up).max(0.0) * all_n / senses.weight.mass_kg,
            axis(controls.ahead) * accel,
        ),
        spin_rad_s2: DVec3::new(
            axis(controls.pitch),
            -axis(controls.turn),
            -axis(controls.roll),
        ) * MANUAL_SPIN_RAD_S2,
        turn: DVec3::ONE,
    }
}

impl Flight {
    fn start(desc: &ShipDesc, pose: &Pose, up: DVec3) -> Self {
        let bow = heading(pose, up);
        let mut flight = Self {
            mode: FlightMode::Landed,
            power: 0.0,
            bow,
            turn_rad_s: 0.0,
            pace: Command::default(),
            climb: Command::default(),
            rise_m: None,
            hold_m: None,
            cruise_m_s: 0.0,
            braking: false,
            lean: DVec2::ZERO,
            lean_rate: DVec2::ZERO,
            contact_s: 0.0,
            clear_s: 0.0,
            carried: 1.0,
            ending: false,
            lies_s: 0.0,
            slides_s: 0.0,
            skid_m_s: 0.0,
            too_steep: false,
            let_go: false,
            up: 0.0,
            lookout: Lookout::default(),
            underside: Underside::new(desc),
        };
        flight.take_lean(pose, up);
        flight
    }

    /// Starts the lean from the one the ship has.
    pub fn take_lean(&mut self, pose: &Pose, up: DVec3) {
        let mast = pose.dir_out(DVec3::Y);
        let upright = mast.dot(up).max(0.5);
        self.lean = DVec2::new(mast.dot(self.bow.cross(up)), mast.dot(self.bow)) / upright;
        self.lean_rate = DVec2::ZERO;
    }

    /// Keeps the wanted heading level. A ship turned far off by a blow takes the one it has.
    fn keep_bow(&mut self, pose: &Pose, up: DVec3) {
        let nose = heading(pose, up);
        self.bow = level(self.bow, up).try_normalize().unwrap_or(nose);
        if nose.dot(self.bow) < 0.9 {
            self.bow = nose;
        }
    }

    fn wish(
        &mut self,
        controls: &Controls,
        senses: &Senses,
        view: &View,
        air_m_s2: DVec3,
        air_rad_s2: DVec3,
    ) -> Wish {
        let dt_s = senses.dt_s;
        let handling = &senses.desc.handling;
        let agility = Agility::new(senses, view.up, view.gravity);
        let settling = self.is_settling(view) && self.up <= 0.0;
        let lifting = view.contact && self.power < 1.0;
        let keys = DVec2::new(axis(controls.starboard), axis(controls.ahead));
        let brakes_with = agility.push.min_element();
        let course = Course {
            wanted_m_s: keys * (COURSE_SHARE * handling.hover_m_s),
            climb_m_s: self.up * handling.climb_m_s,
            turn_rad_s: self.turn_rad_s,
            wanted_turn_rad_s: self.wanted_turn(controls, handling, view),
            delay_s: 0.8 / (brakes_with * brakes_with),
        };
        let ahead = self.lookout.ahead(senses, view, &course);

        let hold = settling || lifting;
        self.steer_climb(senses, view, &ahead, agility.spare_m_s2, settling, lifting);
        let turn_accel = self.steer_turn(senses, view, &agility, ahead.turn_rad_s);
        let jerk = self.steer_pace(controls, senses, view, &ahead, &agility, hold);

        // Level push to starboard and ahead: the command, the pull into the turn, the error.
        let (r, v) = (self.turn_rad_s, self.pace.speed);
        let into_turn = DVec2::new(-r * v.y, r * v.x);
        let error =
            ((v - view.pace) * agility.push * SPEED_GAIN).clamp_length_max(MAX_CORRECTION_M_S2);
        let air = DVec2::new(air_m_s2.dot(view.starboard), air_m_s2.dot(self.bow));
        let push = self.pace.accel + into_turn + error - air;
        let coming = jerk + DVec2::new(-turn_accel * v.y, turn_accel * v.x);

        let climb_error = ((self.climb.speed.x - view.climb) * CLIMB_GAIN)
            .clamp(-MAX_CORRECTION_M_S2, MAX_CORRECTION_M_S2);
        let lift = (view.gravity + self.climb.accel.x + climb_error - air_m_s2.dot(view.up))
            .max(0.2 * view.gravity);
        let step = SETTLING_PER_S * dt_s;
        self.carried = if settling {
            (self.carried - step).max(SETTLED_LIFT)
        } else {
            (self.carried + 2.0 * step).min(1.0)
        };

        // The hull behind the wanted lean: the way it leans now is where the thrust can push.
        let mast = senses.state.pose.dir_out(DVec3::Y);
        let upright = mast.dot(view.up);
        let leans = DVec2::new(mast.dot(view.starboard), mast.dot(self.bow)) / upright.max(0.5);
        let behind = if upright > 0.5 {
            (leans - self.lean).length()
        } else {
            LAGS_FULLY_RAD
        };
        let lags = smooth((behind - LAGS_FROM_RAD) / (LAGS_FULLY_RAD - LAGS_FROM_RAD));
        self.lean += (leans.clamp_length_max(1.0) - self.lean) * (lags * dt_s);
        let had = push * agility.swings + leans * lift * (DVec2::ONE - agility.swings);
        let given = push + (had - push) * lags;

        let goal = if settling {
            // Feet on a slope: the hull lies down along it.
            let n = view.normal;
            DVec2::new(n.dot(view.starboard), n.dot(self.bow)) / n.dot(view.up).max(0.5)
        } else {
            let delay_s = DVec2::splat(2.0 / LEAN_RATE) / agility.lean;
            (push + coming * delay_s) * (DVec2::ONE - agility.swings) / lift
        };
        let goal = goal.clamp_length_max(tan(handling.lean_rad));
        let rate = agility.lean * LEAN_RATE;
        let lean_accel = (goal - self.lean) * rate * rate - self.lean_rate * rate * 2.0;
        self.lean_rate += lean_accel * dt_s;
        self.lean += self.lean_rate * dt_s;

        let pose = &senses.state.pose;
        let spin =
            self.righting(senses, view, &agility, turn_accel, lean_accel) - pose.dir_in(air_rad_s2);
        let most = agility.spin_rad_s2.min(DVec3::splat(MAX_SPIN_RAD_S2));
        Wish {
            axes: [view.starboard, view.up, self.bow].map(|a| pose.dir_in(a)),
            push_m_s2: DVec3::new(given.x, lift * self.carried, given.y) * self.power,
            spin_rad_s2: spin.clamp(-most, most) * self.power,
            turn: agility.turn,
        }
    }

    fn steer_climb(
        &mut self,
        senses: &Senses,
        view: &View,
        ahead: &Ahead,
        spare_m_s2: f64,
        settling: bool,
        lifting: bool,
    ) {
        let (handling, dt_s) = (&senses.desc.handling, senses.dt_s);
        if let Some(rise) = &mut self.rise_m {
            *rise -= view.climb * dt_s;
        }
        let up = self.up;
        // The height at which the sink of now has ended.
        let height = (view.clear_m + self.climb.speed.x.min(0.0) * 0.6).max(0.0);
        let sink = (SINK_PER_M * height)
            .min((2.0 * SINK_BRAKE_M_S2 * height).sqrt())
            .clamp(LEAST_SINK_M_S, handling.climb_m_s.max(LEAST_SINK_M_S));
        let mut goal = if up != 0.0 {
            self.rise_m = self.rise_m.filter(|r| up > 0.0 && *r > 0.0);
            up * handling.climb_m_s
        } else if settling {
            -LEAST_SINK_M_S
        } else if let Some(rise) = self.rise_m {
            let most = (0.8 * CLIMB_ACCEL_M_S2 * rise.abs()).sqrt();
            (HEIGHT_GAIN * rise).clamp(-most, most)
        } else {
            if self.climb.speed.x.abs() < 0.02 && self.climb.accel.x.abs() < 0.05 {
                self.rise_m = Some(0.0);
            }
            0.0
        };
        let urgent = ahead.climb_m_s > goal.max(-sink) && !settling;
        if urgent {
            goal = ahead.climb_m_s;
            self.rise_m = None;
        }
        goal = goal.max(-sink);
        if lifting {
            self.climb = Command::default();
            return;
        }
        let falls = -view.climb;
        let room = view.clear_m - 0.4 * falls - HARD_BRAKE_ROOM_M;
        let brake = falls * falls / (2.0 * room.max(1.0));
        let (accel, jerk) = if falls > sink && brake > HARD_BRAKE_M_S2 {
            let brake = (1.3 * brake).min(spare_m_s2.max(CLIMB_ACCEL_M_S2));
            (brake, HARD_JERK_M_S3)
        } else if urgent {
            (URGENT_CLIMB_ACCEL_M_S2, URGENT_JERK_M_S3)
        } else {
            (CLIMB_ACCEL_M_S2, JERK_M_S3)
        };
        let lag = (self.climb.speed.x - view.climb).clamp(-MAX_LAG_M_S, MAX_LAG_M_S);
        self.climb.speed.x = view.climb + lag;
        (self.climb).ease(DVec2::new(goal, 0.0), accel, jerk, 1.0, dt_s);
    }

    /// The turn that the keys ask for, as fast as the lean allows at this speed.
    fn wanted_turn(&self, controls: &Controls, handling: &Handling, view: &View) -> f64 {
        if view.contact {
            return 0.0;
        }
        let speed = self.pace.speed.length().max(0.1);
        let to_side = view.gravity * tan(TURN_LEAN_SHARE * handling.lean_rad);
        -axis(controls.turn) * handling.turn_rad_s.min(to_side / speed)
    }

    /// Turns the wanted heading and returns the change of its turn rate.
    fn steer_turn(&mut self, senses: &Senses, view: &View, agility: &Agility, goal: f64) -> f64 {
        let dt_s = senses.dt_s;
        let speed = self.pace.speed.length().max(0.1);
        let jerk = JERK_M_S3 * agility.push.x * agility.push.x;
        let most = TURN_ACCEL_RAD_S2
            .min(0.5 * agility.spin_rad_s2.y)
            .min(jerk / speed)
            * dt_s;
        let change = (goal - self.turn_rad_s).clamp(-most, most);
        self.turn_rad_s += change;
        self.bow = turn_about(view.up, self.turn_rad_s * dt_s) * self.bow;
        change / dt_s
    }

    /// Moves the commanded level speed and returns its jerk.
    fn steer_pace(
        &mut self,
        controls: &Controls,
        senses: &Senses,
        view: &View,
        ahead: &Ahead,
        agility: &Agility,
        stay: bool,
    ) -> DVec2 {
        let dt_s = senses.dt_s;
        let handling = &senses.desc.handling;
        let wish = DVec2::new(axis(controls.starboard), axis(controls.ahead));
        // From hovering to cruising limits over a band of height around the change of mode.
        let below = handling.hover_below_m;
        let high = smooth((view.height_m - 0.75 * below) / (0.5 * below));
        let most = if controls.boost {
            2.0 * handling.hover_m_s * (1.0 - high) + handling.boost_m_s * high
        } else {
            handling.hover_m_s * (1.0 - high) + handling.cruise_m_s * high
        };
        let back = 0.5 * handling.hover_m_s;
        let mut goal = DVec2::new(wish.x * 0.4 * handling.hover_m_s, 0.0);
        if self.mode == FlightMode::Cruise {
            self.braking = wish.y < 0.0 && (self.braking || self.cruise_m_s > 1.0);
            let least = if self.braking { 0.0 } else { -back };
            // Enough of a gap for the full acceleration, and little to run on after a release.
            let near = 1.6 * handling.accel_m_s2;
            self.cruise_m_s = (self.cruise_m_s + 2.0 * wish.y * handling.accel_m_s2 * dt_s)
                .clamp(self.pace.speed.y - near, self.pace.speed.y + near)
                .clamp(least, most.max(least));
            // A ship that was all but stopped stands still.
            goal.y = if wish.y == 0.0 && self.cruise_m_s.abs() < 1.0 {
                0.0
            } else {
                self.cruise_m_s
            };
        } else {
            goal.y = wish.y * if wish.y > 0.0 { most } else { back };
        }

        let per_m = if self.up < 0.0 {
            LANDING_SPEED_PER_M
        } else {
            SPEED_PER_M
        };
        let near = SPEED_AT_GROUND_M_S + per_m * view.clear_m;
        let safe = ahead.speed_m_s.min(near).max(0.0);
        let limited = goal.length() > safe;
        goal = goal.clamp_length_max(safe);
        if stay {
            goal = DVec2::ZERO;
        }

        let at = senses.weight.centre_out_m();
        if goal != DVec2::ZERO || stay || limited {
            self.hold_m = None;
        } else if let Some(hold) = self.hold_m {
            let off = hold - at;
            let off = DVec2::new(off.dot(view.starboard), off.dot(self.bow));
            if off.length() > MAX_HOLD_M {
                self.hold_m = None;
            } else {
                goal = (off * agility.push * HOLD_GAIN).clamp_length_max(MAX_HOLD_M_S);
            }
        } else if self.pace.speed.length() < 0.05 && view.pace.length() < 0.3 {
            self.hold_m = Some(at);
        }

        // Whatever the keys say: a ship let go before a wall stops as hard as one held at it.
        let speed = self.pace.speed.length();
        let braking = self.too_steep || speed > ahead.must_m_s.min(near).max(0.0);
        let share = if braking {
            1.0
        } else {
            SLOW_ACCEL_SHARE + (1.0 - SLOW_ACCEL_SHARE) * smooth((speed - 15.0) / 25.0)
        };
        let jerk = if braking { URGENT_JERK_M_S3 } else { JERK_M_S3 };
        // A ship pushed off its course eases back from where the push left it.
        let lag = (self.pace.speed - view.pace).clamp_length_max(MAX_LAG_M_S);
        self.pace.speed = view.pace + lag;
        // A push along both axes goes at the rate of the slower one.
        let gap = (goal - self.pace.speed).abs().normalize_or(DVec2::X);
        let rate = (gap * gap).dot(agility.push);
        (self.pace).ease(goal, share * handling.accel_m_s2, jerk, rate, dt_s)
    }

    /// The turn about the ship's axes that brings the hull to the wanted lean and heading.
    fn righting(
        &self,
        senses: &Senses,
        view: &View,
        agility: &Agility,
        turn_accel: f64,
        lean_accel: DVec2,
    ) -> DVec3 {
        let out = |lean: DVec2| view.starboard * lean.x + self.bow * lean.y;
        let mast = view.up + out(self.lean);
        let size = mast.length();
        let mast = mast / size;
        let aft = level(-self.bow, mast).normalize();
        let wanted = DQuat::from_mat3(&DMat3::from_cols(mast.cross(aft), mast, aft));
        let pose = &senses.state.pose;
        let off = wanted * pose.orientation.inverse();
        let off = DVec3::new(off.x, off.y, off.z) * if off.w < 0.0 { -2.0 } else { 2.0 };
        let off = pose.dir_in(off);
        // No faster than the ship can stop again at the end.
        let stops = (off.abs() * agility.spin_rad_s2).to_array().map(f64::sqrt);
        let most = DVec3::from_array(stops).min(DVec3::splat(MAX_RIGHTING_RAD_S));
        let back = (off * agility.turn * ATTITUDE_GAIN).clamp(-most, most);
        let spin = view.up * self.turn_rad_s + mast.cross(out(self.lean_rate)) / size;
        let ahead = view.up * turn_accel + mast.cross(out(lean_accel)) / size;
        let error = pose.dir_in(spin - senses.state.spin_rad_s) + back;
        pose.dir_in(ahead) + error * agility.turn * SPIN_GAIN
    }
}
