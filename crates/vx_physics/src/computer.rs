//! The flight computer (D78, D88): turns what the pilot asks for into a push and a turn that
//! are smooth enough to stand in, and hands them to the thrusters.
//!
//! It never steers at the pilot's wish directly. A wish moves a commanded speed whose
//! acceleration and jerk are limited; the ship follows the command, which it knows ahead, and
//! only the small rest is feedback. So nothing rocks after a stop although engines and hull
//! are slow.

use glam::{DMat3, DQuat, DVec2, DVec3};
use vx_core::Pose;

use crate::allocate::{Allocator, Wish};
use crate::forces::{ThrusterTarget, Weight};
use crate::ground::{Patches, sin_cos, turn_about};
use crate::{Controls, FlightMode, Handling, ShipDesc, ShipState, Surroundings};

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
const LEAN_DELAY_S: f64 = 2.0 / LEAN_RATE;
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
/// Height that a lift off goes to.
const LIFT_OFF_M: f64 = 5.0;
/// Greatest sink by height, and what is left of it at the ground.
const SINK_PER_M: f64 = 0.35;
const SINK_BRAKE_M_S2: f64 = 1.5;
const LEAST_SINK_M_S: f64 = 0.6;
/// Greatest level speed at the ground, and by the height over it.
const SPEED_AT_GROUND_M_S: f64 = 1.0;
const SPEED_PER_M: f64 = 2.5;
/// Seconds over which the thrust comes on for a lift off and goes after a landing, and in the
/// air, when the engines start there.
const POWER_S: f64 = 1.0;
const POWER_IN_AIR_S: f64 = 0.3;
/// Contact longer than this without a wish to move is a landing.
const SETTLE_AFTER_S: f64 = 1.0;
/// After this long on fewer than three legs the thrust goes all the same.
const SETTLE_AT_MOST_S: f64 = 4.0;
/// Share of the weight that the thrust still carries once feet are down, and how fast it gets
/// there. The rest gives the feet the grip that a ship lying along a slope needs.
const SETTLED_LIFT: f64 = 0.5;
const SETTLING_PER_S: f64 = 0.5;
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
struct Command {
    speed: DVec2,
    accel: DVec2,
}

impl Command {
    /// Moves towards `goal` with at most `accel` and `jerk` and returns the jerk of the step.
    fn ease(&mut self, goal: DVec2, accel: f64, jerk: f64, dt_s: f64) -> DVec2 {
        let gap = goal - self.speed;
        let size = gap.length();
        // The acceleration from which the jerk still ends it at the goal.
        let most = accel.min(0.8 * (2.0 * jerk * size).sqrt()).min(1.5 * size);
        let change = (gap.normalize_or_zero() * most - self.accel).clamp_length_max(jerk * dt_s);
        self.accel += change;
        self.speed += self.accel * dt_s;
        change / dt_s
    }
}

/// A point of the way ahead: the place at the ship's height and the ground's height under it.
#[derive(Debug, Clone, Copy)]
struct Look {
    at_m: DVec3,
    clear_m: f64,
}

#[derive(Debug, Clone)]
struct Flight {
    mode: FlightMode,
    /// Share of the push and turn that is given: goes to 0 on the ground.
    power: f64,
    /// Horizontal heading the ship shall have, and its turn to port.
    bow: DVec3,
    turn_rad_s: f64,
    /// Level speed to starboard and ahead of `bow`.
    pace: Command,
    /// Climb, in x.
    climb: Command,
    /// Height still to climb to the one held.
    rise_m: Option<f64>,
    /// The point held.
    hold_m: Option<DVec3>,
    /// Speed ahead that cruise holds.
    cruise_m_s: f64,
    /// The key that slows the ship in cruise was pressed at speed: it stops at a standstill.
    braking: bool,
    /// Tangents of the lean to starboard and ahead.
    lean: DVec2,
    lean_rate: DVec2,
    contact_s: f64,
    clear_s: f64,
    /// Share of the lift that is given while settling.
    carried: f64,
    /// The thrust goes down after a landing.
    ending: bool,
    looks: [Option<Look>; LOOKS],
    next_look: usize,
}

/// The ship against the ground and the horizon, for one step.
struct View {
    up: DVec3,
    gravity: f64,
    starboard: DVec3,
    /// The lowest point under the centre of mass.
    keel_m: DVec3,
    /// Height of the lowest part over ground or water.
    height_m: f64,
    /// Out of the ground under the legs.
    normal: DVec3,
    contact: bool,
    firm: bool,
    /// Level speed to starboard and ahead, and climb.
    pace: DVec2,
    climb: f64,
}

/// What the ground ahead asks for.
struct Ahead {
    climb_m_s: f64,
    speed_m_s: f64,
}

fn smooth(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn tan(angle_rad: f64) -> f64 {
    let (sin, cos) = sin_cos(angle_rad);
    sin / cos
}

fn level(v: DVec3, up: DVec3) -> DVec3 {
    v - up * v.dot(up)
}

/// The horizontal direction of the ship's nose, or of its belly when the nose stands upright.
fn heading(pose: &Pose, up: DVec3) -> DVec3 {
    let nose = level(pose.dir_out(DVec3::NEG_Z), up);
    if nose.length() > 0.1 {
        nose.normalize()
    } else {
        level(pose.dir_out(DVec3::NEG_Y), up)
            .try_normalize()
            .unwrap_or(up.any_orthonormal_vector())
    }
}

fn axis(value: f64) -> f64 {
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

    /// Writes the targets of all thrusters for a step with the engines on.
    pub fn steer(
        &mut self,
        controls: &Controls,
        senses: &Senses,
        targets: &mut [ThrusterTarget],
    ) -> FlightMode {
        let (mode, wish) = if controls.computer {
            self.fly(controls, senses)
        } else {
            self.flight = None;
            (FlightMode::Manual, Some(by_hand(controls, senses)))
        };
        match wish {
            Some(wish) => self.allocator.assign(
                &senses.desc.thrusters,
                &senses.state.thrusters,
                senses.limits,
                senses.weight,
                &wish,
                senses.dt_s,
                targets,
            ),
            None => {
                self.allocator = Allocator::default();
                targets.fill(ThrusterTarget::default());
            }
        }
        mode
    }

    fn fly(&mut self, controls: &Controls, senses: &Senses) -> (FlightMode, Option<Wish>) {
        let centre = senses.weight.centre_out_m();
        let gravity = (senses.around).gravity_m_s2(centre, senses.state.velocity_m_s);
        let g = gravity.length();
        if !(g > 0.0 && g.is_finite()) {
            // No up to fly by.
            self.flight = None;
            return (FlightMode::Manual, Some(by_hand(controls, senses)));
        }
        let up = -gravity / g;
        let flight = self
            .flight
            .get_or_insert_with(|| Flight::start(&senses.state.pose, up));
        let view = flight.look_around(senses, up, g);
        flight.choose_mode(controls, senses, &view);
        if flight.mode == FlightMode::Landed {
            return (FlightMode::Landed, None);
        }
        let wish = flight.wish(controls, senses, &view, self.air_m_s2, self.air_rad_s2);
        (flight.mode, Some(wish))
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
    }
}

impl Flight {
    fn start(pose: &Pose, up: DVec3) -> Self {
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
            looks: [None; LOOKS],
            next_look: 0,
        };
        flight.take_lean(pose, up);
        flight
    }

    /// Starts the lean from the one the ship has.
    fn take_lean(&mut self, pose: &Pose, up: DVec3) {
        let mast = pose.dir_out(DVec3::Y);
        let upright = mast.dot(up).max(0.5);
        self.lean = DVec2::new(mast.dot(self.bow.cross(up)), mast.dot(self.bow)) / upright;
        self.lean_rate = DVec2::ZERO;
    }

    fn look_around(&mut self, senses: &Senses, up: DVec3, gravity: f64) -> View {
        let (desc, state) = (senses.desc, senses.state);
        let pose = &state.pose;
        self.bow = level(self.bow, up)
            .try_normalize()
            .unwrap_or_else(|| heading(pose, up));
        // A ship turned far off by a blow keeps the heading it has.
        let nose = heading(pose, up);
        if nose.dot(self.bow) < 0.9 {
            self.bow = nose;
        }
        let starboard = self.bow.cross(up);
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
        View {
            up,
            gravity,
            starboard,
            keel_m: centre - up * sole_m,
            height_m,
            normal: normal.try_normalize().unwrap_or(up),
            contact: standing > 0 || afloat || on_hull,
            firm: afloat || on_hull || standing >= 3,
            pace: DVec2::new(v.dot(starboard), v.dot(self.bow)),
            climb: v.dot(up),
        }
    }

    fn choose_mode(&mut self, controls: &Controls, senses: &Senses, view: &View) {
        let dt_s = senses.dt_s;
        if view.contact {
            self.contact_s += dt_s;
            self.clear_s = 0.0;
        } else {
            self.contact_s = 0.0;
            self.clear_s += dt_s;
        }
        let up = axis(controls.up);
        let handling = &senses.desc.handling;
        if self.mode == FlightMode::Landed {
            let falls = self.clear_s > 0.3;
            if !falls && (up <= 0.0 || senses.state.fuel_kg <= 0.0) {
                return;
            }
            // Takes over the ship as it moves.
            self.mode = FlightMode::Hover;
            self.bow = heading(&senses.state.pose, view.up);
            self.turn_rad_s = 0.0;
            self.take_lean(&senses.state.pose, view.up);
            self.pace = Command {
                speed: view.pace,
                accel: DVec2::ZERO,
            };
            self.climb = Command {
                speed: DVec2::new(view.climb, 0.0),
                accel: DVec2::ZERO,
            };
            self.hold_m = None;
            self.rise_m = (!falls).then_some(LIFT_OFF_M);
            self.ending = false;
        }
        if up < 0.0 {
            self.rise_m = None;
        }
        let idle = up == 0.0
            && axis(controls.ahead) == 0.0
            && axis(controls.starboard) == 0.0
            && self.rise_m.unwrap_or(0.0) < 0.3
            && self.contact_s > SETTLE_AFTER_S;
        let slow = view.pace.length() < 2.0;
        if up > 0.0 || self.clear_s > 0.3 {
            self.ending = false;
        } else if self.is_settling(view)
            && (up < 0.0 || idle)
            && slow
            && (view.firm || self.contact_s > SETTLE_AT_MOST_S)
        {
            self.ending = true;
        }
        let goal = if self.ending { 0.0 } else { 1.0 };
        let ramp_s = if view.contact {
            POWER_S
        } else {
            POWER_IN_AIR_S
        };
        self.power += (goal - self.power).clamp(-dt_s / ramp_s, dt_s / ramp_s);
        if self.ending && self.power <= 0.0 {
            self.mode = FlightMode::Landed;
            return;
        }
        // A little apart, so that the mode does not flicker over rough ground.
        if self.mode == FlightMode::Hover && view.height_m > 1.05 * handling.hover_below_m {
            self.mode = FlightMode::Cruise;
            self.cruise_m_s = self.pace.speed.y;
        } else if self.mode == FlightMode::Cruise && view.height_m < 0.95 * handling.hover_below_m {
            self.mode = FlightMode::Hover;
        }
    }

    /// Touches the ground and is not on the way up.
    fn is_settling(&self, view: &View) -> bool {
        view.contact && self.rise_m.unwrap_or(0.0) < 0.3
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
        let settling = self.is_settling(view) && axis(controls.up) <= 0.0;
        let lifting = view.contact && self.power < 1.0;
        let ahead = self.look_ahead(senses, view);

        self.steer_climb(controls, handling, view, &ahead, settling, lifting, dt_s);
        let turn_accel = self.steer_turn(controls, handling, view, dt_s);
        let jerk = self.steer_pace(controls, senses, view, &ahead, settling || lifting);

        // Level push to starboard and ahead: the command, the pull into the turn, the error.
        let (r, v) = (self.turn_rad_s, self.pace.speed);
        let into_turn = DVec2::new(-r * v.y, r * v.x);
        let error = ((v - view.pace) * SPEED_GAIN).clamp_length_max(MAX_CORRECTION_M_S2);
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

        let goal = if settling {
            // Feet on a slope: the hull lies down along it.
            let n = view.normal;
            DVec2::new(n.dot(view.starboard), n.dot(self.bow)) / n.dot(view.up).max(0.5)
        } else {
            let swings = swing_share(senses);
            (push + coming * LEAN_DELAY_S) * (DVec2::ONE - swings) / lift
        };
        let goal = goal.clamp_length_max(tan(handling.lean_rad));
        let lean_accel =
            (goal - self.lean) * (LEAN_RATE * LEAN_RATE) - self.lean_rate * (2.0 * LEAN_RATE);
        self.lean_rate += lean_accel * dt_s;
        self.lean += self.lean_rate * dt_s;

        let spin = self.righting(senses, view, turn_accel, lean_accel) - air_rad_s2;
        let pose = &senses.state.pose;
        Wish {
            axes: [view.starboard, view.up, self.bow].map(|a| pose.dir_in(a)),
            push_m_s2: DVec3::new(push.x, lift * self.carried, push.y) * self.power,
            spin_rad_s2: pose.dir_in(spin.clamp_length_max(MAX_SPIN_RAD_S2)) * self.power,
        }
    }

    fn steer_climb(
        &mut self,
        controls: &Controls,
        handling: &Handling,
        view: &View,
        ahead: &Ahead,
        settling: bool,
        lifting: bool,
        dt_s: f64,
    ) {
        if let Some(rise) = &mut self.rise_m {
            *rise -= view.climb * dt_s;
        }
        let up = axis(controls.up);
        // The height at which the sink of now has ended.
        let height = (view.height_m + self.climb.speed.x.min(0.0) * 0.6).max(0.0);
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
        let urgent = ahead.climb_m_s > goal;
        if urgent && !settling {
            goal = ahead.climb_m_s;
            self.rise_m = None;
        }
        goal = goal.max(-sink);
        if lifting {
            self.climb = Command::default();
            return;
        }
        let (accel, jerk) = if urgent {
            (URGENT_CLIMB_ACCEL_M_S2, URGENT_JERK_M_S3)
        } else {
            (CLIMB_ACCEL_M_S2, JERK_M_S3)
        };
        let lag = (self.climb.speed.x - view.climb).clamp(-MAX_LAG_M_S, MAX_LAG_M_S);
        self.climb.speed.x = view.climb + lag;
        self.climb.ease(DVec2::new(goal, 0.0), accel, jerk, dt_s);
    }

    /// Turns the wanted heading and returns the change of its turn rate.
    fn steer_turn(
        &mut self,
        controls: &Controls,
        handling: &Handling,
        view: &View,
        dt_s: f64,
    ) -> f64 {
        let speed = self.pace.speed.length().max(0.1);
        let to_side = view.gravity * tan(TURN_LEAN_SHARE * handling.lean_rad);
        let goal = if view.contact {
            0.0
        } else {
            -axis(controls.turn) * handling.turn_rad_s.min(to_side / speed)
        };
        let most = TURN_ACCEL_RAD_S2.min(JERK_M_S3 / speed) * dt_s;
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

        let safe = (ahead.speed_m_s)
            .min(SPEED_AT_GROUND_M_S + SPEED_PER_M * view.height_m)
            .max(0.0);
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
                goal = (off * HOLD_GAIN).clamp_length_max(MAX_HOLD_M_S);
            }
        } else if self.pace.speed.length() < 0.05 && view.pace.length() < 0.3 {
            self.hold_m = Some(at);
        }

        let braking = limited && self.pace.speed.length() > safe;
        let speed = self.pace.speed.length();
        let share = if braking {
            1.0
        } else {
            SLOW_ACCEL_SHARE + (1.0 - SLOW_ACCEL_SHARE) * smooth((speed - 15.0) / 25.0)
        };
        let jerk = if braking { URGENT_JERK_M_S3 } else { JERK_M_S3 };
        // A ship pushed off its course eases back from where the push left it.
        let lag = (self.pace.speed - view.pace).clamp_length_max(MAX_LAG_M_S);
        self.pace.speed = view.pace + lag;
        (self.pace).ease(goal, share * handling.accel_m_s2, jerk, dt_s)
    }

    /// Measures one more point ahead and finds the climb and the speed that clear them all.
    fn look_ahead(&mut self, senses: &Senses, view: &View) -> Ahead {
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
        let way = (view.starboard * view.pace.x + self.bow * view.pace.y) / speed;
        let brake = BRAKE_SHARE * handling.accel_m_s2;
        let far = speed * speed / (2.0 * brake) + 2.0 * speed + 40.0;
        let share = (self.next_look + 1) as f64 / LOOKS as f64;
        let at_m = view.keel_m + way * (far * share * share.sqrt());
        let water = senses.around.above_water_m(at_m).unwrap_or(f64::INFINITY);
        self.looks[self.next_look] = Some(Look {
            at_m,
            clear_m: senses.around.above_ground_m(at_m).min(water),
        });
        self.next_look = (self.next_look + 1) % LOOKS;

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

    /// The turn, outer axes, that brings the hull to the wanted lean and heading.
    fn righting(&self, senses: &Senses, view: &View, turn_accel: f64, lean_accel: DVec2) -> DVec3 {
        let out = |lean: DVec2| view.starboard * lean.x + self.bow * lean.y;
        let mast = view.up + out(self.lean);
        let size = mast.length();
        let mast = mast / size;
        let aft = level(-self.bow, mast).normalize();
        let wanted = DQuat::from_mat3(&DMat3::from_cols(mast.cross(aft), mast, aft));
        let off = wanted * senses.state.pose.orientation.inverse();
        let off = DVec3::new(off.x, off.y, off.z) * if off.w < 0.0 { -2.0 } else { 2.0 };
        let spin = view.up * self.turn_rad_s
            + mast.cross(out(self.lean_rate)) / size
            + (off * ATTITUDE_GAIN).clamp_length_max(MAX_RIGHTING_RAD_S);
        let ahead = view.up * turn_accel + mast.cross(out(lean_accel)) / size;
        ahead + (spin - senses.state.spin_rad_s) * SPIN_GAIN
    }
}

/// How much of the greatest level acceleration the engines give by turning, to the side and
/// ahead; the lean gives the rest.
fn swing_share(senses: &Senses) -> DVec2 {
    let mut reach = DVec2::ZERO;
    for (thruster, limit) in senses.desc.thrusters.iter().zip(senses.limits) {
        if let Some(swing) = thruster.swing.filter(|_| thruster.main) {
            let least = swing.min_rad.abs().min(swing.max_rad.abs());
            let across = swing.axis.cross(thruster.direction).abs();
            reach += DVec2::new(across.x, across.z)
                * (thruster.max_n * limit * sin_cos(least.min(1.5)).0);
        }
    }
    let needed = senses.weight.mass_kg * senses.desc.handling.accel_m_s2;
    (reach / needed).min(DVec2::ONE)
}
