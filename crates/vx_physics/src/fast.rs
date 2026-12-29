//! The fast law (D93, D94): flight high over the ground, where a ship may go as fast as thrust, air
//! and height allow, up to an orbit in which its engines stop.
//!
//! The calm law leans a hull that hovers. Far up a ship weighs less the faster it goes, so here
//! everything starts from the acceleration wished for: less what gravity and air give it is the
//! thrust, and the ship turns to where its engines give that. [`Fast::steer_to`] is this part,
//! which knows nothing of keys; [`Fast::fly`] reads the pilot.
//!
//! The speed holds when the keys are let go, but not above that of an orbit: high up a ship that is
//! faster slows down to just under the speed of the orbit there. With boost held it goes faster, but
//! only as far as its engines can still hold it down at its height. One that the pilot takes from a
//! course on its way slows down too, by some 2 km/s far up.
//!
//! A pilot who steers by a direction (D109, D110) turns the bow there and has it stay: the way
//! follows, and engines that swing push back and ahead from under a level hull. Only a ship that has
//! to be held down in its height turns over.

use glam::{DMat3, DQuat, DVec2, DVec3};
use rapier3d_f64::na::RealField;
use vx_core::Pose;

use crate::agility::{Agility, Arc, turned};
use crate::aim::{self, Pitch};
use crate::allocate::Wish;
use crate::computer::{CALM_BELOW_M, Climbs, Flight, axis, smooth, tan, turn_between, turn_to};
use crate::forces::{self, Load, Moment};
use crate::ground::{sin_cos, turn_about};
use crate::guide::Order;
use crate::lookout::{
    Asks, Course, Lookout, Means, NOTHING_ASKED, Senses, View, bend_per_m, heading, level,
};
use crate::{ByHand, Controls, FastFlight, FlightMode, Globe};

/// The fast law takes over from the calm one this high over the ground, and gives back at
/// [`CALM_BELOW_M`].
const FAST_ABOVE_M: f64 = 1200.0;
/// From this height on the full acceleration is allowed.
const FULL_ACCEL_FROM_M: f64 = 5000.0;
/// Shares of the thrust there is: what a wished acceleration may use, and what the drag may take
/// at the greatest speed.
const THRUST_SHARE: f64 = 0.9;
const DRAG_SHARE: f64 = 0.25;
/// The same for a course on its way up, which leaves the time to the ground and the rise of the
/// acceleration with the height out as well (D102), but for a gentle start from the calm law.
const COURSE_DRAG_SHARE: f64 = 0.5;
const COURSE_ACCEL_M: [f64; 2] = [200.0, 1000.0];
/// A ship on a course that sinks faster than this ends that with all it has.
pub(crate) const FALLS_M_S: f64 = 20.0;
/// Thrust that is left to hold the hull against the air, for the push of that.
const HOLDS_AIR: f64 = 0.35;
/// Speed allowed at any height, and the time to the ground that it has to leave above that.
const LOW_SPEED_M_S: f64 = 120.0;
const TO_GROUND_S: f64 = 5.0;
/// Share of the allowed acceleration with which a ship slows down for the lower limits below it.
const DESCENT_SHARE: f64 = 0.5;
/// Heights on the way down whose limits are looked at, as shares of the way to the calm law.
const LOOKS: [f64; 7] = [0.0, 0.08, 0.2, 0.35, 0.5, 0.65, 0.8];
/// No limit asks for less than this.
const LEAST_ACCEL_M_S2: f64 = 0.5;

/// How fast an error of the speed is taken back, per second, and the time by which the speed lags
/// behind a limit that falls.
const SPEED_GAIN: f64 = 0.5;
pub(crate) const LAG_S: f64 = 1.0 / SPEED_GAIN;
/// The same for a height held, and the greatest speed back to it.
const HEIGHT_GAIN: f64 = 0.2;
const MAX_BACK_M_S: f64 = 50.0;
/// The wished acceleration goes from nothing to all that is allowed in this time.
pub(crate) const BUILD_UP_S: f64 = 1.0;
/// Share of the acceleration that the speed along the ground gets before the climb does, for a
/// ship that is to stop and for any other.
const BRAKE_FIRST: f64 = 0.9;
const LEVEL_FIRST: f64 = 0.6;
/// Climb below which the height is held.
const HOLDS_BELOW_M_S: f64 = 1.0;
/// How long the speed still rises after a key is let go.
const RUN_ON_S: f64 = 0.2;
/// Down to the lower of these heights a wish to sink takes away most of the weight and no more,
/// so that a ship near the ground does not stand on its nose for it. From the higher one on it may.
pub(crate) const NO_DIVE_BELOW_M: f64 = 5000.0;
const DIVES_FROM_M: f64 = 10_000.0;
const FALLING_SHARE: f64 = 0.75;
/// Lift that is kept there for a turn, per push to the side.
const TURN_LIFT: f64 = 3.0;
/// Share of the acceleration that a turn of the way uses, and how fast the turn builds up.
const TURN_SHARE: f64 = 0.5;
const TURN_ACCEL_RAD_S2: f64 = 0.3;
/// The share for a pilot who steers by a direction, and how far such a ship leans at most. The bow
/// may be so far off the way in thick air, where the ship would fly on its side.
const STEERED_TURN_SHARE: f64 = 0.9;
const STEERED_LEAN_RAD: f64 = 1.05;
/// Speeds over the ground up to which it leans no further than in a hover, and from which all of that.
const LEANS_BETWEEN_M_S: [f64; 2] = [100.0, 250.0];
/// Speeds up to which a ship that is to speed up comes round first, and from which it does not.
const COMES_ROUND_M_S: [f64; 2] = [600.0, 1000.0];
/// So far off its direction it speeds up all the same.
const CORRECTS_RAD: f64 = 0.55;
const NOSE_OFF_WAY_RAD: f64 = 0.3;
/// Lift that a lean goes by at least: a ship without weight does not roll for every small push.
const LEANS_ON_M_S2: f64 = 3.0;
/// Weight that the keys leave a steered ship for a turn, and the angle off its aim from which it has
/// all of that.
const TURNS_WITH_M_S2: f64 = 3.0;
const TURNS_WITHIN_RAD: f64 = 0.5;
/// Cosine of the angle between bow and way from which a push ahead counts for the speed.
const ALONG_WAY_COS: f64 = 0.2;
/// Slower than this a ship goes nowhere yet.
const GOES_FROM_M_S: f64 = 10.0;
/// Cosine of the angle off the flight from which the key ahead bends an orbit, 20 degrees.
const BENDS_ORBIT_COS: f64 = 0.94;
/// The way of a steered ship that keeps its bow leads its flight by this speed to the side at most.
const WAY_AHEAD_M_S: f64 = 5.0;
/// Weight from which a steered ship turns over to be held down, and the one from which it comes back.
const TURNS_OVER_M_S2: [f64; 2] = [-0.5, -0.1];
/// So does one that climbs faster than the first of these and that its weight alone would take longer
/// than this to stop; it comes back once that takes less than the last.
const CLIMBS_AWAY_M_S: f64 = 30.0;
const CLIMBS_AWAY_S: [f64; 2] = [60.0, 10.0];

/// Clearance over the ground ahead, which keeps the ship above the calm law, that of a ship on its
/// way down, and the share of it that is there before the ship arrives.
const ROOM_M: f64 = 1150.0;
const LANDING_ROOM_M: f64 = 200.0;
const LEAST_ROOM: f64 = 0.92;
/// Distance from ground too high to fly over yet.
const HOLD_OFF_M: f64 = 100.0;
/// Shares of the speed of a climb and of any acceleration that are counted on for the ground
/// ahead, and the time until the ship brakes.
const MEANS_SHARE: [f64; 2] = [0.85, 0.5];
const BRAKE_DELAY_S: f64 = 2.0;
/// Share of the acceleration that a climb over the ground ahead gets while the ship brakes.
const CLIMB_FIRST: f64 = 0.7;
/// A ship that sinks looks ahead this long before it is within its room over the highest ground.
const STAYS_S: f64 = 20.0;

/// A thrust weaker than this does not turn the ship, which then lies level.
const LEAST_AIM_M_S2: f64 = 0.3;
/// Into an orbit the ship lies as for this much more push ahead.
const NOSE_AIM_M_S2: f64 = 4.0;
/// What the ship leans and pitches for with its bow on the way, beyond the swing of its engines.
/// For more it turns about the radial, and turns back when it would need the lesser ones.
const LEAN_RAD: [f64; 2] = [0.75, 0.6];
const PITCH_RAD: [f64; 2] = [0.35, 0.2];
/// Off its attitude by less than the first of these a ship on a course pushes with all it wishes
/// for, and from the second on with the share below. Not in air that pushes harder than the last.
const PUSHES_WITHIN_RAD: [f64; 2] = [0.35, 1.0];
const LEAST_PUSH: f64 = 0.2;
const SWINGS_S: f64 = 0.5;
/// So much slower the push builds up meanwhile: the turn of the hull adds to it.
const WAITS_BUILD: f64 = 0.7;
const IN_AIR_M_S2: f64 = 0.5;
/// Shares of the thrust that may go into holding a ship down that is faster than an orbit: the most
/// that the keys ahead lead to, and those between which a ship that came by more, as from a course,
/// begins and ends to slow down before anything else. It does so with these parts of all there is,
/// down and back.
const HELD_DOWN: f64 = 0.5;
const TOO_FAST: [f64; 2] = [0.55, 0.7];
const HOLDS_SHARE: f64 = 0.6;
const SLOWS_SHARE: f64 = 0.8;
/// Level part of a push down that does not tell yet which way round the ship turns for it.
const STRAIGHT_DOWN: f64 = 0.1;
/// In an orbit the nose goes down until the horizon lies this far below it, but no further than the
/// second, at the rate below and with that change of it.
const HORIZON_BELOW_NOSE_RAD: f64 = 0.1745;
const MOST_NOSE_DOWN_RAD: f64 = 0.4363;
/// What is left to an orbit, along the way and up, that a ship slow over the ground takes back as
/// it lies: more than [`NEAR_ORBIT_M_S`] both ways at once.
const LYING_M_S: f64 = 3.0;
/// Speed over the ground from which a ship in orbit turns to its way and lowers its nose, that from
/// which it does so all the way, and how fast it turns between them, per second and at most.
const LOOKS_AHEAD_M_S: [f64; 2] = [50.0, 300.0];
const TO_WAY_GAIN: f64 = 0.3;
const TO_WAY_RAD_S: f64 = 0.1;
const NOSE_RAD_S: f64 = 0.045;
const NOSE_RAD_S2: f64 = 0.015;
const NOSE_GAIN: f64 = 0.3;
/// Turn that holds the nose at most.
const NOSE_TURNS_RAD_S2: f64 = 0.05;
/// Cosine of the angle over which fixed engines turn to their push first and to the bow after.
const MAST_FIRST: f64 = 0.94;
/// How fast the bow comes round to the way during a push straight up or down.
const COMES_ROUND_RAD_S: f64 = 0.1;
/// Share of the thrust along the ground from which that has a direction to turn to, for a push up
/// and for one down: a ship on its head would roll round and round after a small one.
const LEVEL_SHARE: [f64; 2] = [0.17, 0.5];
/// Shares of the thrust that the air on its side would take: a ship whose engines swing pitches
/// less from the first on, and from the second on stays level but for this, with its bow on the
/// way.
const BROADSIDE_SHARE: [f64; 2] = [0.05, 0.15];
const PITCH_IN_AIR_RAD: f64 = 0.1;
/// Greatest push to the side that is left to the jets.
const ASIDE_M_S2: f64 = 0.5;
/// A smaller push ahead or back does not start the engines of a ship that holds its attitude.
const BY_JETS_M_S2: f64 = 0.02;
/// Share of the thrust there is that an order may take, so that some is left to balance with.
const MOST_SHARE: f64 = 0.97;
/// Fine burns turn the engines at any thrust.
const LEAST_TO_SWING: f64 = 1.0e-4;

/// Off a round orbit by less than this the ship trims itself into it.
pub(crate) const NEAR_ORBIT_M_S: f64 = 2.0;
/// The keys bring a ship to this much under the speed of the orbit.
const BELOW_ORBIT_M_S: f64 = 1.0;
/// How far off it may be when the engines stop: along and up. A burn goes on until it is within
/// this share of that.
const TRIMMED_M_S: [f64; 2] = [0.05, 0.1];
const TRIMMED_WELL: f64 = 0.7;
/// The same for the whole speed of a ship that lies still. No engine starts for the push that less
/// would ask for.
const STILL_M_S: f64 = 0.045;
/// Engines that have to turn the ship push it as well. Without jets it may be this much further
/// off, which still leaves it within [`ORBIT_OFF_M`] of its height.
const NO_JETS_TRIM: f64 = 8.0;
/// Off the height of the orbit by more than the first it is corrected, to within the second.
const ORBIT_OFF_M: f64 = 500.0;
const ORBIT_BACK_M: f64 = 100.0;
/// Speed back to that height per metre, and its greatest value.
const ORBIT_BACK_GAIN: f64 = 0.02;
const ORBIT_BACK_M_S: f64 = 10.0;
/// A burn for less than the first keeps its direction until the second is left along it: a turn
/// for every small change would never end.
const SMALL_BURN_M_S: f64 = 0.1;
const BURNT_M_S: f64 = 0.02;
/// Without jets every turn changes the burn, whose direction stays while it takes back this share.
const KEPT_SHARE: f64 = 0.5;
/// A ship too fast for its orbit is first made too slow by this, within the second.
const SHORT_M_S: f64 = 0.5;
const SHORT_WITHIN_M_S: f64 = 0.15;
/// How fast a burn takes back what is left, per second.
const BURN_GAIN: f64 = 1.5;
/// Cosines of the angle off its direction between which a burn comes on.
const BURNS_WITHIN: [f64; 2] = [0.97, 0.995];
/// The hull is level and turns with the horizon.
const LEVEL_RAD: f64 = 0.03;
const STEADY_RAD_S: f64 = 5.0e-4;
const STOPPED_RAD_S: f64 = 3.0e-3;

/// What a ship may do in one direction.
#[derive(Debug, Clone, Copy)]
#[cfg(test)]
pub(crate) struct Limits {
    /// Greatest speed over the ground.
    pub speed_m_s: f64,
    pub accel_m_s2: f64,
}

/// A ship at its place, for one step.
#[derive(Clone, Copy)]
pub(crate) struct Place<'a> {
    pub senses: &'a Senses<'a>,
    fast: FastFlight,
    pub up: DVec3,
    /// From the planet's middle, and over the ground.
    pub radius_m: f64,
    pub height_m: f64,
    /// Velocity along the ground, and up.
    pub level_m_s: DVec3,
    pub climb_m_s: f64,
    /// The change of the velocity that keeps speed and climb as they are over a round planet.
    pub bend_m_s2: DVec3,
    /// The thrust that gives it, per kilogram, and the greatest there is in balance.
    needs_m_s2: DVec3,
    thrust_m_s2: f64,
    calm: Climbs,
    /// A course that leads up flies the ship.
    rises: bool,
    /// So much lower than the ship the place is.
    lowered_m: f64,
}

/// Greatest speed for a flight along `flight_dir` and greatest acceleration along `push_dir`, both
/// unit vectors. `None` for a ship without fast flight and where nothing pulls.
#[cfg(test)]
pub(crate) fn limits(senses: &Senses, flight_dir: DVec3, push_dir: DVec3) -> Option<Limits> {
    let fast = senses.desc.handling.fast?;
    let (up, _) = senses.up()?;
    let place = Place::new(senses, fast, up, crate::lookout::height_m(senses));
    Some(Limits {
        speed_m_s: place.speed_down(-flight_dir.dot(up), f64::INFINITY, 0.0),
        accel_m_s2: place.accel(push_dir),
    })
}

/// Whether the fast law flies a ship at a height over the ground, `calm` if the other one did.
pub(crate) fn flies(senses: &Senses, height_m: f64, calm: bool) -> bool {
    let from_m = if calm { FAST_ABOVE_M } else { CALM_BELOW_M };
    senses.desc.handling.fast.is_some() && senses.around.globe().is_some() && height_m > from_m
}

/// Push and turn of the air on the ship, outer axes.
pub(crate) fn air(senses: &Senses) -> (DVec3, DVec3) {
    air_at(senses, senses.state.pose.orientation)
}

/// The same if it lay otherwise.
fn air_at(senses: &Senses, orientation: DQuat) -> (DVec3, DVec3) {
    let now = Moment {
        pose: Pose {
            orientation,
            ..senses.state.pose
        },
        weight: *senses.weight,
        velocity_m_s: senses.state.velocity_m_s,
        spin_rad_s: senses.state.spin_rad_s,
        dt_s: senses.dt_s,
    };
    let density = (senses.around).air_density_kg_m3(senses.weight.centre_out_m());
    let mut load = Load::default();
    forces::air(&senses.desc.air, density, &now, &mut load);
    (
        load.force_n / senses.weight.mass_kg,
        senses.weight.spin_from(load.torque_n_m),
    )
}

/// The attitude of a level ship.
fn upright(bow: DVec3, up: DVec3) -> DQuat {
    DQuat::from_mat3(&DMat3::from_cols(bow.cross(up), up, -bow))
}

/// The same with the nose down.
fn nosed(bow: DVec3, up: DVec3, down_rad: f64) -> DQuat {
    turn_about(bow.cross(up), -down_rad) * upright(bow, up)
}

/// The shortest turn from one unit vector to another.
fn shortest_turn(from: DVec3, to: DVec3) -> DQuat {
    let axis = from.cross(to);
    let turn = DQuat::from_xyzw(axis.x, axis.y, axis.z, 1.0 + from.dot(to));
    if turn.length_squared() > 1.0e-12 {
        turn.normalize()
    } else {
        let across = from.any_orthonormal_vector();
        DQuat::from_xyzw(across.x, across.y, across.z, 0.0)
    }
}

/// The turn of the horizon for a ship that flies past below it.
fn horizon_turn(velocity_m_s: DVec3, centre_m: DVec3) -> DVec3 {
    centre_m.cross(velocity_m_s) / centre_m.length_squared()
}

impl FastFlight {
    /// What there is of it `by_hand`, or for a ship that is that `strong` still.
    fn within(self, by_hand: &ByHand, strong: f64) -> Self {
        let mix = |all: f64, most: f64| all - (all - most.min(all)) * (1.0 - strong);
        Self {
            accel_m_s2: mix(self.accel_m_s2, by_hand.accel_m_s2),
            top_m_s: mix(self.top_m_s, by_hand.top_m_s),
        }
    }
}

impl<'a> Place<'a> {
    pub fn new(senses: &'a Senses<'a>, fast: FastFlight, up: DVec3, height_m: f64) -> Self {
        let fast = fast.within(&senses.desc.handling.by_hand, senses.strong);
        let centre = senses.weight.centre_out_m();
        let velocity = senses.state.velocity_m_s;
        let radius_m = centre.length();
        let climb_m_s = velocity.dot(up);
        let level_m_s = velocity - up * climb_m_s;
        let bend_m_s2 = (level_m_s * climb_m_s - up * level_m_s.length_squared()) / radius_m;
        let gravity = senses.around.gravity_m_s2(centre, velocity);
        let thrust_m_s2 = senses.balanced_n / senses.weight.mass_kg;
        let spare = THRUST_SHARE * thrust_m_s2 + gravity.dot(up);
        Self {
            senses,
            fast,
            up,
            radius_m,
            height_m,
            level_m_s,
            climb_m_s,
            bend_m_s2,
            needs_m_s2: bend_m_s2 - gravity - air(senses).0,
            thrust_m_s2,
            calm: Climbs::at(&senses.desc.handling, CALM_BELOW_M, spare),
            rises: false,
            lowered_m: 0.0,
        }
    }

    /// The limits further down.
    pub fn lowered(self, by_m: f64) -> Self {
        Self {
            radius_m: self.radius_m - by_m,
            height_m: self.height_m - by_m,
            lowered_m: self.lowered_m + by_m,
            ..self
        }
    }

    /// The same with the limits of a course on its way up.
    pub fn rising(self) -> Self {
        Self {
            rises: true,
            ..self
        }
    }

    /// Greatest acceleration the handling allows at a height over the ground.
    fn accel_at(&self, height_m: f64) -> f64 {
        let low = self.senses.desc.handling.accel_m_s2;
        let [from_m, to_m] = if self.rises {
            COURSE_ACCEL_M
        } else {
            [CALM_BELOW_M, FULL_ACCEL_FROM_M]
        };
        let share = (height_m - from_m) / (to_m - from_m);
        // A fall ends with all there is, however low.
        let falls = if self.rises {
            (-self.climb_m_s / FALLS_M_S).clamp(0.0, 1.0)
        } else {
            0.0
        };
        low + (self.fast.accel_m_s2 - low) * share.clamp(falls, 1.0)
    }

    pub fn accel(&self, push_dir: DVec3) -> f64 {
        self.accel_with(self.needs_m_s2, push_dir)
    }

    /// The same for a ship that does not fly round the planet but straight on.
    pub fn accel_straight(&self, push_dir: DVec3) -> f64 {
        self.accel_with(self.needs_m_s2 - self.bend_m_s2, push_dir)
    }

    fn accel_with(&self, needs_m_s2: DVec3, push_dir: DVec3) -> f64 {
        // The longest push along the direction that together with what the ship needs anyway stays
        // within the thrust.
        let most = THRUST_SHARE * self.thrust_m_s2;
        let along = needs_m_s2.dot(push_dir);
        let inside = along * along - needs_m_s2.length_squared() + most * most;
        let there_is = inside.max(0.0).sqrt() - along;
        there_is.clamp(LEAST_ACCEL_M_S2, self.accel_at(self.height_m))
    }

    /// The acceleration up that leaves the engines enough to hold the hull against the air, which
    /// pushes behind the centre of mass.
    pub fn steady_accel(&self) -> f64 {
        let air_m_s2 = air(self.senses).0.length();
        let most = THRUST_SHARE * self.thrust_m_s2 - HOLDS_AIR * air_m_s2;
        (most - self.weight()).max(LEAST_ACCEL_M_S2)
    }

    /// The acceleration that slows a sinking ship down, summed up over the way from the calm law
    /// to a height.
    fn summed_accel(&self, height_m: f64) -> f64 {
        let spare = (THRUST_SHARE * self.thrust_m_s2 - self.needs_m_s2.dot(self.up).max(0.0))
            .max(LEAST_ACCEL_M_S2);
        let low = self.accel_at(CALM_BELOW_M).min(spare);
        let high = self.fast.accel_m_s2.min(spare);
        let way = height_m - CALM_BELOW_M;
        let rising = FULL_ACCEL_FROM_M - CALM_BELOW_M;
        let risen = way.min(rising);
        low * risen + (high - low) * risen * risen / (2.0 * rising) + high * (way - rising).max(0.0)
    }

    /// The speed allowed at `height_m`, which is `drop_m` further down, without a thought for what
    /// lies below that.
    /// `area_m2` is the drag area that the ship has along its flight.
    fn speed_at(&self, height_m: f64, drop_m: f64, area_m2: f64) -> f64 {
        self.speed_in_air(DRAG_SHARE, drop_m, area_m2)
            .min(LOW_SPEED_M_S.max(height_m / TO_GROUND_S))
            .min(self.fast.top_m_s)
    }

    /// The speed at which the air takes a share of the thrust.
    fn speed_in_air(&self, share: f64, drop_m: f64, area_m2: f64) -> f64 {
        let at = self.senses.weight.centre_out_m() - self.up * (self.lowered_m + drop_m);
        let per_v2 = 0.5 * self.senses.around.air_density_kg_m3(at).max(0.0) * area_m2;
        if per_v2 > 0.0 {
            (share * self.senses.thrust_n() / per_v2).sqrt()
        } else {
            f64::INFINITY
        }
    }

    /// The least of the speeds allowed here and of those from which the ship slows down in time
    /// for the ones on its way down, of which it goes `sinks` metres per metre of its way,
    /// less than 0 for one that climbs. `floor_m_s` is the speed at which the calm law takes over.
    fn speed_down(&self, sinks: f64, floor_m_s: f64, lag_s: f64) -> f64 {
        // As the ship flies when it is level with its bow on the way, whatever it does just now: a
        // limit that fell when the ship pitches up to brake would have it pitch up further.
        let area = self.senses.desc.air.drag_area_m2;
        let ahead = (1.0 - sinks * sinks).max(0.0).sqrt();
        let area = DVec2::new(area.y * sinks, area.z * ahead).length();
        // One that leads to a place in space has no ground to slow down for.
        if self.rises {
            let by_air = self.speed_in_air(COURSE_DRAG_SHARE, 0.0, area);
            return by_air.min(self.fast.top_m_s);
        }
        if sinks <= 0.01 {
            return self.speed_at(self.height_m, 0.0, area);
        }
        // Where the ship is once its speed has followed the limit.
        let lag_m = lag_s * (-self.climb_m_s).max(0.0);
        let here = (self.height_m - lag_m).max(CALM_BELOW_M);
        let mut most = self.speed_at(here, self.height_m - here, area);
        let summed = self.summed_accel(here);
        for share in LOOKS {
            let below = CALM_BELOW_M + (here - CALM_BELOW_M) * share;
            let mut there = self.speed_at(below, self.height_m - below, area);
            if share == 0.0 {
                there = there.min(floor_m_s);
            }
            let braked = DESCENT_SHARE * (summed - self.summed_accel(below)) / sinks;
            most = most.min((there * there + 2.0 * braked).sqrt());
        }
        most
    }

    /// Greatest speed along `dir` to steer for.
    pub fn speed(&self, dir: DVec3) -> f64 {
        self.speed_after(dir, LAG_S)
    }

    /// The same for a ship that starts to brake after `lag_s`.
    pub fn speed_after(&self, dir: DVec3, lag_s: f64) -> f64 {
        self.speed_down(-dir.dot(self.up), f64::INFINITY, lag_s)
    }

    /// Greatest speed straight down to steer for: the speed follows a limit that falls.
    pub fn sink(&self) -> f64 {
        self.sink_after(LAG_S)
    }

    /// Greatest speed straight down where the ship is after `lag_s`.
    pub fn sink_after(&self, lag_s: f64) -> f64 {
        let after_m = self.height_m + lag_s * self.climb_m_s.min(0.0);
        let floor = (self.calm).sink_at(&self.senses.desc.handling, after_m.min(CALM_BELOW_M));
        self.speed_down(1.0, floor, lag_s)
    }

    /// The speed over the ground along `way` at which the ship has a weight per kilogram: 0 in a round
    /// orbit, less for a ship that has to be held down. `None` where no speed that way does that.
    fn speed_that_weighs(&self, way: DVec3, weight_m_s2: f64) -> Option<f64> {
        let centre = self.senses.weight.centre_out_m();
        let falls = |v: DVec3| -(self.senses.around.gravity_m_s2(centre, v)).dot(self.up);
        let still = falls(DVec3::ZERO);
        // The turning of the planet adds a part that goes with the speed.
        let turning = falls(way) - still;
        let r = self.radius_m;
        let inside = turning * turning + 4.0 * (still - weight_m_s2) / r;
        let speed = 0.5 * r * (turning + inside.max(-0.0).sqrt());
        (inside >= 0.0 && speed >= 0.0).then_some(speed)
    }

    /// The speed over the ground along `way` at which it takes `held_m_s2` to hold the ship down.
    fn held_down_speed(&self, way: DVec3, held_m_s2: f64) -> f64 {
        self.speed_that_weighs(way, -held_m_s2).unwrap_or(0.0)
    }

    /// The ship's weight per kilogram as it moves now, below 0 where it would rise by itself.
    pub fn weight(&self) -> f64 {
        self.needs_m_s2.dot(self.up)
    }

    pub fn centre_m(&self) -> DVec3 {
        self.senses.weight.centre_out_m()
    }

    /// What the velocity does without thrust, and the thrust per kilogram that a wished change of it
    /// takes.
    pub fn falls_m_s2(&self) -> DVec3 {
        self.bend_m_s2 - self.needs_m_s2
    }

    pub fn thrust_for(&self, wished_m_s2: DVec3) -> f64 {
        (wished_m_s2 - self.falls_m_s2()).length()
    }

    /// Greatest speed, along `way_m_s` which it goes now, for the keys without boost, less than the
    /// one there is where the sheet has an easy one. The step to it is no longer than what the easy
    /// acceleration makes of the speed.
    fn eased(&self, most_m_s: f64, way_m_s: f64) -> f64 {
        let hand = &self.senses.desc.handling.by_hand;
        let step = hand.easy_accel_m_s2 / SPEED_GAIN;
        most_m_s.min(hand.easy_m_s.clamp(way_m_s - step, way_m_s + step))
    }

    /// The same for a change of the velocity: no more of it than the easy one makes the ship faster.
    fn gathered(&self, change_m_s2: DVec3) -> DVec3 {
        let goes = self
            .senses
            .state
            .velocity_m_s
            .normalize_or(change_m_s2.normalize_or_zero());
        let most = self.senses.desc.handling.by_hand.easy_accel_m_s2;
        change_m_s2 - goes * (change_m_s2.dot(goes) - most).max(0.0)
    }

    /// How far the speed is off that of a round orbit here.
    pub fn off_round(&self, globe: &Globe) -> f64 {
        let along = self.level_m_s + globe.spin_rad_s.cross(self.centre_m());
        let slow = (globe.mu_m3_s2 / self.radius_m).sqrt() - along.length();
        slow.abs().max(self.climb_m_s.abs())
    }
}

/// The nose of a ship in its orbit: how far it points down, and how fast it goes on down.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct Nose {
    down_rad: f64,
    rate_rad_s: f64,
}

impl Nose {
    /// Goes on to a pitch without a jerk.
    fn lower(mut self, to_rad: f64, dt_s: f64) -> Self {
        let rate = (NOSE_GAIN * (to_rad - self.down_rad)).clamp(-NOSE_RAD_S, NOSE_RAD_S);
        let change = NOSE_RAD_S2 * dt_s;
        self.rate_rad_s += (rate - self.rate_rad_s).clamp(-change, change);
        self.down_rad += self.rate_rad_s * dt_s;
        self
    }
}

/// Share with which a ship in orbit looks along its way, by its speed over the ground: one that
/// hardly moves may lie beside another, and lies as the pilot left it.
fn looks_ahead(level_m_s: f64) -> f64 {
    let [from, to] = LOOKS_AHEAD_M_S;
    smooth((level_m_s - from) / (to - from))
}

/// How far a ship that keeps its bow leans at its speed.
fn most_lean(senses: &Senses, up: DVec3) -> f64 {
    let [from, to] = LEANS_BETWEEN_M_S;
    let pace = level(senses.state.velocity_m_s, up).length();
    let slow = senses.desc.handling.lean_rad.min(STEERED_LEAN_RAD);
    slow + (STEERED_LEAN_RAD - slow) * smooth((pace - from) / (to - from))
}

/// Hardly moves over the ground, as beside a ship that stands there.
fn beside_another(place: &Place) -> bool {
    looks_ahead(place.level_m_s.length()) == 0.0
}

/// How far a ship in orbit points its nose down, so that the pilot has the horizon in view.
pub(crate) fn view_pitch_rad(globe: &Globe, radius_m: f64, level_m_s: f64) -> f64 {
    let flat = globe.radius_m;
    let sight_m = (radius_m * radius_m - flat * flat).max(0.0).sqrt();
    let down = RealField::atan2(sight_m, flat) - HORIZON_BELOW_NOSE_RAD;
    looks_ahead(level_m_s) * down.clamp(0.0, MOST_NOSE_DOWN_RAD)
}

/// The heading of a hull in an orbit a step later: along the way, but the slower the ship is over
/// the ground the slower it turns there.
fn turned_to_way(rests: DVec3, along: DVec3, place: &Place, dt_s: f64) -> DVec3 {
    let share = looks_ahead(place.level_m_s.length());
    let (Some(rests), true) = (level(rests, place.up).try_normalize(), share < 1.0) else {
        return along;
    };
    let port = place.up.cross(rests);
    let off = RealField::atan2(along.dot(port), along.dot(rests));
    let turn = share * (TO_WAY_GAIN * off).clamp(-TO_WAY_RAD_S, TO_WAY_RAD_S);
    (rests + port * (turn * dt_s)).normalize()
}

/// Turns a ship in its orbit by its jets alone, level round the planet but for its nose.
fn hold_nose(senses: &Senses, bow: DVec3, up: DVec3, turns: DVec3, nose: &Nose) -> Wish {
    let pose = &senses.state.pose;
    let starboard = bow.cross(up);
    let wanted = nosed(bow, up, nose.down_rad);
    let turning = turns - starboard * nose.rate_rad_s;
    let agility = Agility::in_space(senses, pose.dir_out(DVec3::Y), 0.0);
    let spin = turn_to(senses, &agility, wanted, turning, DVec3::ZERO) - pose.dir_in(air(senses).1);
    let greatest = agility.spin_rad_s2.min(DVec3::splat(NOSE_TURNS_RAD_S2));
    Wish {
        axes: [DVec3::X, DVec3::Y, DVec3::NEG_Z],
        push_m_s2: DVec3::ZERO,
        spin_rad_s2: spin.clamp(-greatest, greatest),
        turn: agility.turn,
        least_to_swing: LEAST_TO_SWING,
        engines_out: true,
    }
}

/// How the ship comes to a round orbit and stays there.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Round {
    /// Too far off, or the pilot flies.
    No,
    /// Burns along `aim` for the orbit `radius_m` from the planet's middle.
    Trims {
        radius_m: f64,
        aim: Option<DVec3>,
        /// First to a speed a little below that of the orbit.
        short: bool,
    },
    /// In the orbit, coming level.
    Levels { radius_m: f64, aim: Option<DVec3> },
    /// Falls freely.
    Falls { radius_m: f64, nose: Nose },
}

#[derive(Debug, Clone)]
pub(crate) struct Fast {
    /// The acceleration wished for now, over the ground.
    pub accel_m_s2: DVec3,
    /// Level direction the pilot flies in, and its turn to port.
    way: DVec3,
    pub turn_rad_s: f64,
    /// Speed along it that is held without a key.
    held_m_s: f64,
    /// Distance from the planet's middle that is held.
    held_radius_m: Option<f64>,
    round: Round,
    /// Level heading of the hull in an orbit.
    rests: DVec3,
    /// Level heading the hull is brought to, and whether it gave up the one asked for.
    bow: DVec3,
    turned_away: bool,
    /// Too near the ground to turn over for a push.
    low: bool,
    /// Slows down before anything else, see [`TOO_FAST`].
    too_fast: bool,
    arc: Arc,
    /// The direction that the pilot steers by, with a heading.
    aim: Option<DVec3>,
    /// Level heading of the hull on its way there, and its turn to port.
    facing: Option<(DVec3, f64)>,
    /// The nose along a climb or a dive.
    path: Pitch,
    /// Its lean into a turn, to starboard.
    lean: Pitch,
    /// A steered ship pushes with its bow where it is and does not turn over.
    keeps_nose: bool,
    /// How far the hull is off the attitude wished for, in ship space.
    off_rad: DVec3,
    /// A ship on a course has turned for its push, and waits with it no more.
    lined_up: bool,
    /// As its order says.
    comes_round: bool,
    /// How far down the nose of a hull points that lies as it likes: 0 but on a course into an
    /// orbit, which ends with the horizon in view.
    nose_rad: f64,
    pub lookout: Lookout,
    /// Height over the highest ground that comes soon.
    over_m: f64,
}

impl Fast {
    /// Starts from the motion there is, after the calm law from what that did.
    pub fn start(senses: &Senses, up: DVec3, calm: Option<&Flight>) -> Self {
        let velocity = senses.state.velocity_m_s;
        let bow = calm.map_or_else(|| heading(&senses.state.pose, up), |c| c.bow);
        let along = level(velocity, up);
        let way = if along.length() > MAX_BACK_M_S {
            along.normalize()
        } else {
            bow
        };
        let centre = senses.weight.centre_out_m();
        // Without thrust until now the ship falls.
        let falls = || senses.around.gravity_m_s2(centre, velocity) + air(senses).0;
        Self {
            accel_m_s2: calm.map_or_else(falls, |c| c.accel_m_s2(up)),
            way,
            turn_rad_s: calm.map_or(0.0, |c| c.turn_rad_s),
            held_m_s: along.dot(way),
            held_radius_m: (calm.and_then(|c| c.rise_m)).map(|rise| centre.length() + rise),
            round: Round::No,
            rests: bow,
            bow,
            turned_away: false,
            low: false,
            too_fast: false,
            arc: Arc::new(senses),
            aim: None,
            facing: None,
            path: calm.map_or_else(Pitch::default, |c| c.nose),
            lean: Pitch::default(),
            keeps_nose: false,
            off_rad: DVec3::ZERO,
            lined_up: false,
            comes_round: false,
            nose_rad: 0.0,
            over_m: f64::INFINITY,
            lookout: calm.map_or_else(Lookout::default, |c| c.lookout.clone()),
        }
    }

    /// How far the ship still has to climb to the height it holds.
    pub fn rise_m(&self, senses: &Senses) -> Option<f64> {
        (self.held_radius_m).map(|r| r - senses.weight.centre_out_m().length())
    }

    /// How far the hull is off the attitude wished for, about the ship's axes.
    pub fn off_rad(&self) -> DVec3 {
        self.off_rad
    }

    /// Flies as the pilot asks. Gives no wish where the ship falls freely.
    pub fn fly(
        &mut self,
        controls: &Controls,
        senses: &Senses,
        view: &View,
    ) -> (FlightMode, Option<Wish>) {
        let (Some(fast), Some(globe), Some((up, _))) = (
            senses.desc.handling.fast,
            senses.around.globe(),
            senses.up(),
        ) else {
            return (FlightMode::Fast, None);
        };
        let place = Place::new(senses, fast, up, view.height_m);
        self.nose_rad = 0.0;
        self.comes_round = false;
        // The key ahead asks for no more than the round orbit, which the ship is in.
        self.aim = controls.aim.filter(|_| senses.steered);
        let coasts = axis(controls.up) == 0.0
            && axis(controls.starboard) == 0.0
            && (axis(controls.turn) == 0.0 || self.aim.is_some())
            && (axis(controls.ahead) == 0.0
                || (axis(controls.ahead) > 0.0 && !controls.boost && !self.bends_orbit(&place)));
        if coasts && let Some((mode, wish)) = self.fly_round(&globe, &place) {
            return (mode, wish);
        }
        self.round = Round::No;
        self.low = place.height_m < NO_DIVE_BELOW_M;
        let wished = self.wished(controls, &globe, &place, view);
        let wished = self.within_lean(&place, wished);
        let step = (self.accel_limit(&place) / BUILD_UP_S) * senses.dt_s;
        self.accel_m_s2 += (wished - self.accel_m_s2).clamp_length_max(step);
        self.face_aim(&place);
        let faces = self.facing.map_or(self.way, |(bow, _)| bow);
        let wish = self.steer_to(senses, self.accel_m_s2, faces);
        (FlightMode::Fast, Some(wish))
    }

    /// The pilot looks so far off the flight that the key ahead asks for another orbit.
    fn bends_orbit(&self, place: &Place) -> bool {
        let goes = (place.level_m_s.try_normalize()).filter(|_| !beside_another(place));
        (goes.zip(aim::heading(self.aim, place.up)))
            .is_some_and(|(goes, aim)| goes.dot(aim) < BENDS_ORBIT_COS)
    }

    /// For a course, which has a bow of its own.
    pub fn forget_aim(&mut self) {
        self.aim = None;
        self.facing = None;
        self.path = Pitch::default();
        self.keeps_nose = false;
    }

    /// Whether a ship steered by a direction can fly as it is to with its bow kept, which takes
    /// engines that swing. `rises` for one that is to climb.
    fn keep_nose(&mut self, place: &Place, rises: bool) {
        if self.aim.is_none() || !self.arc.swings() {
            self.keeps_nose = false;
            return;
        }
        let weight = place.weight();
        let over = TURNS_OVER_M_S2[usize::from(!self.keeps_nose)];
        let away_s = CLIMBS_AWAY_S[usize::from(!self.keeps_nose)];
        let away = !rises && place.climb_m_s > CLIMBS_AWAY_M_S.max(away_s * weight);
        let keeps = weight > over && !away;
        if keeps && !self.keeps_nose {
            let mast = place.senses.state.pose.dir_out(DVec3::Y);
            let starboard = heading(&place.senses.state.pose, place.up).cross(place.up);
            let lean = RealField::atan2(mast.dot(starboard), mast.dot(place.up));
            self.lean = Pitch {
                rad: lean.clamp(-STEERED_LEAN_RAD, STEERED_LEAN_RAD),
                rate_rad_s: 0.0,
            };
        }
        self.keeps_nose = keeps;
    }

    /// Turns the heading of the hull towards the aim, near the way in thick air, and the nose along
    /// the climb.
    fn face_aim(&mut self, place: &Place) {
        let (senses, up) = (place.senses, place.up);
        let Some(aim) = aim::heading(self.aim, up) else {
            self.facing = None;
            self.path = Pitch::default();
            return;
        };
        let (bow, rate) = self.facing(senses, up);
        let pace = place.level_m_s.length();
        let goes = if pace > GOES_FROM_M_S {
            place.level_m_s / pace
        } else {
            self.way
        };
        let in_air = self.in_air(senses);
        let within = NOSE_OFF_WAY_RAD + (std::f64::consts::PI - NOSE_OFF_WAY_RAD) * (1.0 - in_air);
        let off_way = aim::onward(aim::to_port_rad(goes, aim, up), self.turn_rad_s);
        let to = if off_way.abs() > within {
            turn_about(up, within.copysign(off_way)) * goes
        } else {
            aim
        };
        let agility = Agility::in_space(senses, up, place.weight().max(0.0));
        let accel = TURN_ACCEL_RAD_S2.min(0.5 * agility.spin_rad_s2.y);
        let off = aim::onward(aim::to_port_rad(bow, to, up), rate);
        let goal = aim::turn_rate(off, senses.desc.handling.turn_rad_s, accel);
        let step = accel * senses.dt_s;
        let rate = rate + (goal - rate).clamp(-step, step);
        self.facing = Some((turn_about(up, rate * senses.dt_s) * bow, rate));
        let goal = if self.keeps_nose {
            Pitch::along(place.climb_m_s, pace)
        } else {
            0.0
        };
        self.path.follow(goal, agility.turn.x, senses.dt_s);
    }

    /// The heading of the hull and its turn, from that of the ship on when it was not steered.
    fn facing(&self, senses: &Senses, up: DVec3) -> (DVec3, f64) {
        let pose = &senses.state.pose;
        self.facing.map_or_else(
            || (heading(pose, up), senses.state.spin_rad_s.dot(up)),
            |(bow, rate)| {
                let bow = level(bow, up).try_normalize();
                (bow.unwrap_or_else(|| heading(pose, up)), rate)
            },
        )
    }

    /// How far down a course holds the nose, zero by hand.
    #[cfg(test)]
    pub fn nose_rad(&self) -> f64 {
        self.nose_rad
    }

    /// Whether a ship on a course has turned for its push.
    #[cfg(test)]
    pub fn is_lined_up(&self) -> bool {
        self.lined_up
    }

    /// A course begins or ends: the first push of the next waits again until the ship lies right, and
    /// by hand it is seen anew whether the ship is too fast.
    pub fn begin(&mut self) {
        self.lined_up = false;
        self.too_fast = false;
    }

    /// Holds no speed over the ground any more.
    pub fn stop(&mut self) {
        self.held_m_s = 0.0;
    }

    /// Keeps the motion there is for a pilot who takes the ship now. One that hardly moves over the
    /// ground has no way of its own and goes where it `faces`.
    fn goes_on(&mut self, place: &Place, faces: DVec3) {
        let pace = place.level_m_s.length();
        self.way = if pace > MAX_BACK_M_S {
            place.level_m_s / pace
        } else {
            faces
        };
        self.held_m_s = place.level_m_s.dot(self.way);
        self.held_radius_m = None;
        self.turn_rad_s = 0.0;
    }

    /// Flies as a course wishes, and keeps what a pilot goes on from who takes the ship.
    pub fn obey(&mut self, place: &Place, order: &Order) -> Wish {
        let senses = place.senses;
        self.round = Round::No;
        self.low = place.height_m < NO_DIVE_BELOW_M;
        let faces = (level(order.face, place.up).try_normalize())
            .unwrap_or_else(|| heading(&senses.state.pose, place.up));
        self.goes_on(place, faces);
        self.nose_rad = order.nose_rad;
        self.comes_round = order.comes_round;
        // A ship that turns far for its first push gives all of it only once it nearly lies right:
        // engines that already push that hard have nothing left to end the turn with. In air they
        // hold on, and without jets the push itself turns the ship. A hull that still swings is not
        // there yet.
        let off = self.off_rad.length() + SWINGS_S * senses.state.spin_rad_s.length();
        let [near, far] = PUSHES_WITHIN_RAD;
        let pushes = self.accel_m_s2.length() > 0.5 * LEAST_PUSH * order.accel_m_s2.length();
        self.lined_up = order.waits && (self.lined_up || (pushes && off < 0.5 * near));
        let waits = order.waits
            && !self.lined_up
            && senses.has_jets()
            && air(senses).0.length() < IN_AIR_M_S2;
        let (share, builds) = if waits {
            let there = smooth((far - off) / (far - near));
            (LEAST_PUSH + (1.0 - LEAST_PUSH) * there, WAITS_BUILD)
        } else {
            (1.0, 1.0)
        };
        let step = builds * (self.accel_limit(place) / BUILD_UP_S) * senses.dt_s;
        let wished = order.accel_m_s2 * share;
        self.accel_m_s2 += (wished - self.accel_m_s2).clamp_length_max(step);
        match order.pose {
            Some(pose) => self.lie(senses, self.accel_m_s2, pose, DVec3::ZERO),
            None => self.steer_to(senses, self.accel_m_s2, order.face),
        }
    }

    /// Pushes the ship any way it can while it lies in an attitude that itself turns over the
    /// ground with `turning_rad_s`.
    fn lie(
        &mut self,
        senses: &Senses,
        wished_m_s2: DVec3,
        wanted: DQuat,
        turning_rad_s: DVec3,
    ) -> Wish {
        let pose = &senses.state.pose;
        let velocity = senses.state.velocity_m_s;
        let gravity = (senses.around).gravity_m_s2(senses.weight.centre_out_m(), velocity);
        let (push, spin) = air(senses);
        let thrust = wished_m_s2 - gravity - push;
        self.off_rad = pose.dir_in(turn_between(pose.orientation, wanted));
        let asked = pose.dir_in(thrust);
        let agility = Agility::in_space(senses, thrust.normalize_or(pose.dir_out(DVec3::Y)), 0.0);
        let turn =
            turn_to(senses, &agility, wanted, turning_rad_s, DVec3::ZERO) - pose.dir_in(spin);
        let greatest = agility.spin_rad_s2.min(DVec3::ONE);
        Wish {
            axes: [DVec3::X, DVec3::Y, DVec3::NEG_Z],
            push_m_s2: DVec3::new(asked.x.clamp(-ASIDE_M_S2, ASIDE_M_S2), asked.y, -asked.z),
            spin_rad_s2: turn.clamp(-greatest, greatest),
            turn: agility.turn,
            least_to_swing: LEAST_TO_SWING,
            // The jets hold the ship as long as they can.
            engines_out: senses.has_jets()
                && asked.y.abs() < ASIDE_M_S2
                && asked.z.abs() < BY_JETS_M_S2,
        }
    }

    fn accel_limit(&self, place: &Place) -> f64 {
        place.accel_at(place.height_m).max(1.0)
    }

    /// The acceleration that the keys ask for.
    fn wished(&mut self, controls: &Controls, globe: &Globe, place: &Place, view: &View) -> DVec3 {
        let (senses, up) = (place.senses, place.up);
        let handling = &senses.desc.handling;
        let ahead = axis(controls.ahead);
        let climbs = axis(controls.up);
        self.way = (level(self.way, up).try_normalize())
            .unwrap_or_else(|| heading(&senses.state.pose, up));
        let pace = place.level_m_s.dot(self.way);
        let velocity = senses.state.velocity_m_s;
        // Up and down go before the climb along the aim, which goes with the speed.
        let steer = aim::steer(self.aim, self.way, up);
        let steep = (steer.filter(|_| climbs == 0.0))
            .map_or(0.0, |s| s.climb_m_s(pace.max(0.0)) / pace.max(1.0));
        let level_share = 1.0 / (1.0 + steep * steep).sqrt();
        let rises = climbs > 0.0 || steep > 0.0;
        self.keep_nose(place, rises);

        // What the whole velocity may be the way the ship goes, or is to go.
        let keys = self.way * ahead.max(0.0) + up * climbs;
        let dir = if velocity.length() > 10.0 {
            velocity.normalize()
        } else {
            keys.normalize_or(up)
        };
        let there_can = place.speed(dir);
        // Up to where an orbit is possible the keys lead gently to an easy speed (D111).
        let easy = !controls.boost && place.radius_m < globe.radius_m + globe.free_m;
        let held = ahead > 0.0 || climbs != 0.0;
        let most = if easy && held {
            place.eased(there_can, velocity.length())
        } else {
            there_can
        };
        // Nor faster than a steered ship comes round, and no harder back to that than it speeds up.
        let is_low = place.radius_m < globe.radius_m + globe.free_m;
        let most = match steer.filter(|_| is_low && ahead > 0.0) {
            Some(s) => {
                let bends = self.steered_bend(place, up.cross(self.way));
                let far = (s.off_rad.abs() - CORRECTS_RAD).max(0.0);
                let step = handling.by_hand.easy_accel_m_s2 / SPEED_GAIN;
                let slows_to = velocity.length() - step;
                let round = most.min(aim::speed_round(far, bends).max(slows_to));
                // Faster it weighs too little to turn by its lean, and slowing pushes its way off.
                let [from, to] = COMES_ROUND_M_S;
                round + (most - round) * smooth((velocity.length() - from) / (to - from))
            }
            None => most,
        };
        // Ground that rises soon counts for the sink as if the ship were over it.
        let sink = Place {
            height_m: place.height_m.min(self.over_m).max(0.0),
            ..*place
        }
        .sink();
        let shared = if ahead > 0.0 && climbs != 0.0 {
            std::f64::consts::FRAC_1_SQRT_2
        } else {
            1.0
        };
        // A steered ship leans for its turns, and goes only so fast that it weighs enough for one.
        let leans_on = (steer.filter(|_| self.keeps_nose)).map_or(0.0, |s| {
            TURNS_WITH_M_S2 * smooth(s.off_rad.abs() / TURNS_WITHIN_RAD)
        });
        let round = place.speed_that_weighs(self.way, leans_on);
        let capped = |speed: f64| match round {
            // From below, so that the last push into an orbit comes with the bow ahead.
            Some(round) if !controls.boost => speed.min((round - BELOW_ORBIT_M_S).max(0.0)),
            _ => speed,
        };
        let run_on = self.accel_m_s2.dot(self.way) * RUN_ON_S;
        // The speed held is that along a climb or a dive.
        let mut along = if ahead > 0.0 {
            self.held_m_s = (pace + run_on) / level_share;
            most * shared * ahead
        } else if ahead < 0.0 {
            self.held_m_s = (pace + run_on).max(0.0) / level_share;
            0.0
        } else {
            self.held_m_s
        };
        along = capped(along).min(most) * level_share;
        // No faster than the ship can still be held down, unless it is to rise.
        let there_is = THRUST_SHARE * place.thrust_m_s2;
        if !rises {
            along = along.min(place.held_down_speed(self.way, HELD_DOWN * there_is));
        }
        let down = if climbs < 0.0 { -sink } else { 0.0 };
        let dives = climbs < 0.0 || steep < 0.0;
        let asks = self.ground_ahead(globe, place, view, along, down, dives);
        self.over_m = asks.over_m;
        along = along.min(asks.speed_m_s);

        let mut climb = if climbs > 0.0 {
            self.held_radius_m = None;
            climbs * most * shared
        } else if climbs < 0.0 {
            self.held_radius_m = None;
            climbs * sink.min(most * shared)
        } else if steep != 0.0 {
            self.held_radius_m = None;
            (steep * pace).min(most)
        } else {
            if self.held_radius_m.is_none() && place.climb_m_s.abs() < HOLDS_BELOW_M_S {
                self.held_radius_m = Some(place.radius_m);
            }
            (self.held_radius_m).map_or(0.0, |r| {
                (HEIGHT_GAIN * (r - place.radius_m)).clamp(-MAX_BACK_M_S, MAX_BACK_M_S)
            })
        }
        .max(-sink);
        // The ground ahead goes before the speed.
        let has_to = asks.climb_m_s > climb;
        if has_to {
            climb = asks.climb_m_s.min(there_can);
            along = along.min((there_can * there_can - climb * climb).max(0.0).sqrt());
            self.held_radius_m = None;
        }
        let whole = (along * along + climb * climb).sqrt();
        let fits = (if has_to { there_can } else { most } / whole.max(1.0)).min(1.0);
        let side = self.way.cross(up) * (axis(controls.starboard) * 0.4 * handling.hover_m_s);
        let off_level = self.way * (along * fits) + side - place.level_m_s;
        let off_climb = climb * fits - place.climb_m_s;

        let off = off_level + up * off_climb;
        let accel = place.accel(off.normalize_or(up));
        let (level_accel, climb_accel) = if has_to {
            let brakes = off_level.dot(place.level_m_s) < 0.0;
            let most = if brakes { CLIMB_FIRST * accel } else { accel };
            let up = (SPEED_GAIN * off_climb).clamp(-place.weight().max(0.0), most);
            let rest = (accel * accel - up * up).max(0.0).sqrt();
            ((SPEED_GAIN * off_level.length()).min(rest), up)
        } else {
            self.shares(controls, place, off_level.length(), off_climb, accel, dives)
        };

        // The way turns as fast as part of the acceleration bends the flight.
        let port = up.cross(self.way);
        let bends = if steer.is_some() {
            self.steered_bend(place, port)
        } else {
            TURN_SHARE * place.accel(port)
        };
        let most_turn = handling.turn_rad_s.min(bends / pace.abs().max(1.0));
        let turn_accel = TURN_ACCEL_RAD_S2.min(0.5 * accel / pace.abs().max(1.0));
        let turn = steer.map_or(-axis(controls.turn) * most_turn, |s| {
            aim::turn_rate(
                aim::onward(s.off_rad, self.turn_rad_s),
                most_turn,
                turn_accel,
            )
        });
        let step = turn_accel * senses.dt_s;
        self.turn_rad_s += (turn - self.turn_rad_s).clamp(-step, step);
        self.way = turn_about(up, self.turn_rad_s * senses.dt_s) * self.way;
        if self.keeps_nose && place.level_m_s.length() > GOES_FROM_M_S {
            // No further ahead of the ship than it follows.
            let goes = place.level_m_s.normalize();
            let most = WAY_AHEAD_M_S / place.level_m_s.length();
            let off = aim::to_port_rad(goes, self.way, up);
            self.way = turn_about(up, off.clamp(-most, most)) * goes;
        }

        // Far too fast to keep the height with what the engines give a pilot, as after a course near
        // its top speed: most of the push slows the ship down, and the rest holds it.
        let from = TOO_FAST[usize::from(!self.too_fast)] * there_is;
        self.too_fast = -place.weight() > from && !rises && !has_to;
        if self.too_fast {
            self.held_radius_m = None;
            let back = SLOWS_SHARE * self.accel_limit(place).min(there_is);
            return place.falls_m_s2()
                - up * (HOLDS_SHARE * there_is)
                - place.level_m_s.normalize_or_zero() * back;
        }
        let change = off_level.normalize_or_zero() * level_accel + up * climb_accel;
        let change = if easy && !has_to {
            place.gathered(change)
        } else {
            change
        };
        change + port * (self.turn_rad_s * pace) + place.bend_m_s2
    }

    /// The acceleration to port that bends the way of a steered ship. One that keeps its bow gives it
    /// by the lean, against its weight, and with the engines along a bow that stands across the way.
    fn steered_bend(&self, place: &Place, port: DVec3) -> f64 {
        let all = STEERED_TURN_SHARE * place.accel(port);
        if !self.keeps_nose {
            return all;
        }
        let across = self.facing.map_or(0.0, |(bow, _)| bow.dot(port));
        let most = most_lean(place.senses, place.up);
        let leans = STEERED_TURN_SHARE * place.weight().max(0.0) * tan(most);
        all.min(leans + all * across * across)
    }

    /// The climb and the speed that keep the ship clear of the ground ahead when it is to fly at
    /// `along_m_s` and climb with `climb_m_s`, less than 0 down. It keeps so much room that the calm law does not take over for a hill.
    fn ground_ahead(
        &mut self,
        globe: &Globe,
        place: &Place,
        view: &View,
        along_m_s: f64,
        climb_m_s: f64,
        dives: bool,
    ) -> Asks {
        // No ground reaches a ship that stays this far above all of it.
        let over_all_m = place.radius_m - globe.radius_m - globe.clear_m;
        if over_all_m + STAYS_S * place.climb_m_s.min(0.0) > ROOM_M {
            return NOTHING_ASKED;
        }
        let wanted = self.way * along_m_s;
        let course = Course {
            wanted_m_s: DVec2::new(wanted.dot(view.starboard), wanted.dot(view.bow)),
            climb_m_s,
            turn_rad_s: self.turn_rad_s,
            wanted_turn_rad_s: self.turn_rad_s,
            delay_s: BRAKE_DELAY_S,
        };
        let back = -place.level_m_s.normalize_or(self.way);
        let means = Means {
            climb_m_s: MEANS_SHARE[0] * place.speed(place.up),
            climb_accel_m_s2: MEANS_SHARE[1] * place.accel(place.up),
            climb_delay_s: BUILD_UP_S,
            brake_m_s2: MEANS_SHARE[1] * place.accel(back),
            room_m: if dives { LANDING_ROOM_M } else { ROOM_M },
            least_clear: LEAST_ROOM,
            hold_off_m: HOLD_OFF_M,
            bend_per_m: bend_per_m(place.senses, view),
        };
        (self.lookout).over(place.senses, view, &course, means)
    }

    /// Shares the acceleration out between the speed along the ground and the climb.
    fn shares(
        &self,
        controls: &Controls,
        place: &Place,
        off_level: f64,
        off_climb: f64,
        accel: f64,
        sinks: bool,
    ) -> (f64, f64) {
        let rest = |used: f64| (accel * accel - used * used).max(0.0).sqrt();
        let (want_level, want_climb) = (SPEED_GAIN * off_level, SPEED_GAIN * off_climb);
        let weight = place.weight();
        // A sink too fast for what lies below ends before anything else.
        let catches = off_climb > 0.0 && place.climb_m_s < 0.0;
        if axis(controls.ahead) < 0.0 && !catches {
            let along = want_level.min(BRAKE_FIRST * accel);
            let least = self.least_climb_accel(place, weight, sinks);
            return (
                along,
                want_climb.clamp(-rest(along), rest(along)).max(least),
            );
        }
        let most = if catches {
            accel
        } else {
            rest(want_level.min(LEVEL_FIRST * accel))
        };
        let up = (want_climb.clamp(-most, most)).max(self.least_climb_accel(place, weight, sinks));
        (want_level.min(rest(up)), up)
    }

    /// The strongest push down that is worth turning the ship over for.
    fn least_climb_accel(&self, place: &Place, weight: f64, sinks: bool) -> f64 {
        if self.keeps_nose && !sinks {
            return -weight;
        } else if weight <= 0.0 {
            return if self.keeps_nose {
                -weight
            } else {
                f64::NEG_INFINITY
            };
        }
        let agility = Agility::new(place.senses, place.up, weight);
        let upright_s = 2.0 + 2.0 * (1.9 / agility.spin_rad_s2.x.clamp(0.05, 1.0)).sqrt();
        let dives = if sinks && !self.keeps_nose {
            smooth((place.height_m - NO_DIVE_BELOW_M) / (DIVES_FROM_M - NO_DIVE_BELOW_M))
        } else {
            0.0
        };
        // The last of a climb ends by the weight alone, and so does the last before the greatest
        // sink, while the ship comes upright again.
        if !self.keeps_nose && place.climb_m_s > weight * upright_s * (1.0 - dives) {
            f64::NEG_INFINITY
        } else if !sinks {
            -weight
        } else if -place.climb_m_s > place.sink_after(LAG_S + upright_s) {
            -weight * FALLING_SHARE
        } else {
            // A turn needs weight to lean against, or the ship would lie on its side for it.
            let aside = (self.turn_rad_s * place.level_m_s.length()).abs();
            let falls = (weight * FALLING_SHARE).min((weight - TURN_LIFT * aside).max(0.0));
            -falls - dives * self.accel_limit(place)
        }
    }

    /// Brings the ship into a round orbit near which it flies, and keeps it there.
    pub fn fly_round(
        &mut self,
        globe: &Globe,
        place: &Place,
    ) -> Option<(FlightMode, Option<Wish>)> {
        let (senses, up, r) = (place.senses, place.up, place.radius_m);
        if r < globe.radius_m + globe.free_m {
            return None;
        }
        // Against the stars, for which alone an orbit is round.
        let turning = globe.spin_rad_s.cross(up * r);
        let along = place.level_m_s + turning;
        let speed = along.length();
        let along = along.try_normalize()?;
        // Level all the way round, seen from the frame that turns.
        let mut turns = horizon_turn(along * speed, up * r) - globe.spin_rad_s;
        let slow = (globe.mu_m3_s2 / r).sqrt() - speed;
        let near = slow.abs() < NEAR_ORBIT_M_S && place.climb_m_s.abs() < NEAR_ORBIT_M_S;
        let jets = senses.has_jets();
        let trimmed = TRIMMED_M_S.map(|off| off * if jets { 1.0 } else { NO_JETS_TRIM });
        let within = |along: f64, up: f64, share: f64| {
            along.abs() < trimmed[0] * share && up.abs() < trimmed[1] * share
        };
        let holds = within(slow, place.climb_m_s, 1.0);
        if self.round != Round::No || near {
            // What a pilot or a course finds that ends the orbit, however long that lasted.
            self.accel_m_s2 = senses
                .around
                .gravity_m_s2(senses.weight.centre_out_m(), senses.state.velocity_m_s);
            let bow = heading(&senses.state.pose, up);
            self.goes_on(place, bow);
            if self.round == Round::No {
                self.rests = bow;
            }
            if let Some(steer) = aim::steer(self.aim, self.rests, up) {
                // Round to where the pilot looks, also on the way into the orbit.
                let rate = (TO_WAY_GAIN * steer.off_rad).clamp(-TO_WAY_RAD_S, TO_WAY_RAD_S);
                self.rests = turn_about(up, rate * senses.dt_s) * self.rests;
                turns += up * rate;
                self.facing = Some((self.rests, rate));
                self.path = Pitch::default();
            } else {
                self.rests = turned_to_way(self.rests, along, place, senses.dt_s);
            }
        }
        let face = self.rests;
        self.round = match self.round {
            Round::No if near => Round::Trims {
                radius_m: r,
                aim: None,
                short: false,
            },
            Round::No => return None,
            Round::Falls { radius_m, nose } if (r - radius_m).abs() < ORBIT_OFF_M => {
                if !jets {
                    return Some((FlightMode::Orbit, None));
                }
                let nose = nose.lower(
                    view_pitch_rad(globe, r, place.level_m_s.length()),
                    senses.dt_s,
                );
                self.round = Round::Falls { radius_m, nose };
                let wish = hold_nose(senses, face, up, turns, &nose);
                return Some((FlightMode::Orbit, Some(wish)));
            }
            Round::Falls { radius_m, .. } => Round::Trims {
                radius_m,
                aim: None,
                short: false,
            },
            Round::Levels { radius_m, .. } if !holds => Round::Trims {
                radius_m,
                aim: None,
                short: false,
            },
            same => same,
        };
        // Directions kept turn with the horizon, as the ship does.
        let carried = |aim: DVec3| (aim + turns.cross(aim) * senses.dt_s).normalize_or(along);
        if let Round::Trims {
            radius_m,
            aim,
            short,
        } = self.round
        {
            let back = ORBIT_BACK_GAIN * (radius_m - r);
            let back = if (radius_m - r).abs() < ORBIT_BACK_M {
                0.0
            } else {
                back.clamp(-ORBIT_BACK_M_S, ORBIT_BACK_M_S)
            };
            let off = along * slow + up * (back - place.climb_m_s);
            // Engines go out slowly: the speed they still give counts as given.
            let coming: DVec3 = (senses.desc.thrusters.iter().zip(&senses.state.thrusters))
                .map(|(t, now)| forces::thrust_n(t, now) * t.response_s)
                .sum::<DVec3>()
                / senses.weight.mass_kg;
            let left = off - senses.state.pose.dir_out(coming);
            // The last of the speed comes from behind, with the bow ahead: a ship that is too fast
            // or climbs first gets a little too slow.
            let short_left = left - along * SHORT_M_S;
            let short = if short {
                short_left.length() > SHORT_WITHIN_M_S
            } else {
                left.dot(along) < left.dot(up).abs()
            };
            // Beside another ship nothing is to slide on, also across the way.
            let is_still = jets && beside_another(place);
            // Nor does a course turn the hull again that it brought into the orbit as it is to lie.
            let is_nosed = jets && self.nose_rad > 0.0;
            let is_still = is_still && left.length() < LYING_M_S;
            // Nor does a pilot who steers it.
            let is_held = jets && self.aim.is_some() && self.arc.swings();
            let lies = is_still || (is_nosed && left.length() < LYING_M_S) || is_held;
            let still_left = left + along * place.level_m_s.dot(along) - place.level_m_s;
            let done = back == 0.0
                && if lies && is_still {
                    still_left.length() < STILL_M_S
                } else {
                    within(left.dot(along), left.dot(up), TRIMMED_WELL)
                };
            if !done {
                if lies {
                    // What a key leaves beside another ship goes with the hull as it lies.
                    self.round = Round::Trims {
                        radius_m,
                        aim: None,
                        short: false,
                    };
                    let (push, turning) = if is_still {
                        let push = (still_left * SPEED_GAIN).clamp_length_max(ASIDE_M_S2);
                        (push, up * self.facing.map_or(0.0, |(_, rate)| rate))
                    } else {
                        (left * BURN_GAIN, turns)
                    };
                    let lying = nosed(face, up, self.nose_rad);
                    let wish = self.lie(senses, self.accel_m_s2 + push, lying, turning);
                    return Some((FlightMode::Fast, Some(wish)));
                }
                let left = if short { short_left } else { left };
                let aim = aim
                    .filter(|a| {
                        let small = left.length() < SMALL_BURN_M_S || !jets;
                        small && left.dot(*a) > BURNT_M_S.max(KEPT_SHARE * left.length())
                    })
                    .unwrap_or_else(|| left.normalize());
                self.round = Round::Trims {
                    radius_m,
                    aim: Some(carried(aim)),
                    short,
                };
                let limit = place.accel(aim);
                let push = aim * (BURN_GAIN * left.dot(aim)).clamp(0.0, limit);
                let wish = self.push(senses, push - air(senses).0, face, turns, aim, true);
                return Some((FlightMode::Fast, Some(wish)));
            }
            // Without jets the ship stays as it is: its engines would push it out of its orbit
            // while they level it.
            self.round = Round::Levels {
                radius_m,
                aim: aim.filter(|_| !jets),
            };
        }
        if let Round::Levels { radius_m, aim } = self.round {
            let wish = self.push(senses, DVec3::ZERO, face, turns, aim.unwrap_or(up), true);
            let burns = (senses.state.thrusters.iter()).any(|t| t.thrust > 1.0e-3);
            let spin = (senses.state.spin_rad_s - turns).length();
            self.round = Round::Levels {
                radius_m,
                aim: aim.map(carried),
            };
            let steady = if aim.is_none() {
                // On a course the jets go on to hold the nose, and take the rest of the turn.
                let most = if self.nose_rad > 0.0 || self.aim.is_some() {
                    STOPPED_RAD_S
                } else {
                    STEADY_RAD_S
                };
                self.off_rad.length() < LEVEL_RAD && spin < most
            } else {
                spin < STOPPED_RAD_S && !burns
            };
            if steady && holds {
                let nose = Nose {
                    down_rad: self.nose_rad,
                    rate_rad_s: 0.0,
                };
                self.round = Round::Falls { radius_m, nose };
                return Some((FlightMode::Orbit, None));
            }
            return Some((FlightMode::Fast, Some(wish)));
        }
        None
    }

    /// Pushes the ship so that its velocity over the ground changes with `wished_m_s2`, with the
    /// bow along `face` as far as the engines give the thrust that way.
    pub fn steer_to(&mut self, senses: &Senses, wished_m_s2: DVec3, face: DVec3) -> Wish {
        let centre = senses.weight.centre_out_m();
        let gravity = (senses.around).gravity_m_s2(centre, senses.state.velocity_m_s);
        let thrust = wished_m_s2 - gravity - air(senses).0;
        let up = centre.normalize_or(DVec3::Y);
        let turning = horizon_turn(senses.state.velocity_m_s, centre)
            + up * self.facing.map_or(self.turn_rad_s, |(_, rate)| rate);
        // The ship turns for the thrust it needs once it lies level: the air changes with every
        // pitch, and a hull that followed that would swing for ever.
        let bow = level(self.bow, up).try_normalize();
        let lies = bow.map_or(senses.state.pose.orientation, |bow| upright(bow, up));
        let steady = wished_m_s2 - gravity - air_at(senses, lies).0;
        let aim = if self.nose_rad > 0.0 {
            // The nose stays where it is to end while the last small pushes change their way.
            steady + face * NOSE_AIM_M_S2
        } else if steady.length() > LEAST_AIM_M_S2 {
            steady
        } else {
            up
        };
        if self.keeps_nose {
            return self.push_kept(senses, thrust, face, turning, aim);
        }
        self.push(senses, thrust, face, turning, aim, false)
    }

    /// What of a wished acceleration a ship that keeps its bow can have. To the side it pushes by its
    /// lean alone, against its weight: near the speed of an orbit it weighs nothing, and flies on as
    /// the turning of the planet has it.
    fn within_lean(&self, place: &Place, wished_m_s2: DVec3) -> DVec3 {
        let Some((bow, _)) = self.facing.filter(|_| self.keeps_nose) else {
            return wished_m_s2;
        };
        let thrust = wished_m_s2 - place.falls_m_s2();
        let starboard = bow.cross(place.up);
        let aside = thrust.dot(starboard);
        let lean = most_lean(place.senses, place.up);
        let most = ASIDE_M_S2 + thrust.dot(place.up).max(0.0) * tan(lean);
        let leaned = wished_m_s2 + starboard * (aside.clamp(-most, most) - aside);
        // What is missing to the side is not to make the ship faster than it wishes.
        let cos = bow.dot(self.way);
        let faster = (leaned - wished_m_s2).dot(self.way);
        if cos > ALONG_WAY_COS && faster > 0.0 {
            leaned - bow * (faster / cos)
        } else {
            leaned
        }
    }

    /// Pushes a ship that keeps its bow, up before all else, while its engines swing.
    fn push_kept(
        &mut self,
        senses: &Senses,
        thrust_m_s2: DVec3,
        face: DVec3,
        turning_rad_s: DVec3,
        aim: DVec3,
    ) -> Wish {
        if !self.arc.holds(senses) {
            self.arc = Arc::new(senses);
        }
        let pose = &senses.state.pose;
        let up = senses.weight.centre_out_m().normalize_or(DVec3::Y);
        let most = MOST_SHARE * senses.thrust_n() / senses.weight.mass_kg;
        let thrust = thrust_m_s2.clamp_length_max(most);
        let along = thrust.normalize_or(pose.dir_out(DVec3::Y));
        let agility = Agility::in_space(senses, along, thrust.length());
        let wanted = self.kept_attitude(senses, up, aim, face, agility.turn.z);
        let turning_rad_s = turning_rad_s + self.bow * self.lean.rate_rad_s;
        self.off_rad = pose.dir_in(turn_between(pose.orientation, wanted));
        let turn = turn_to(senses, &agility, wanted, turning_rad_s, DVec3::ZERO);
        let gentle = agility.spin_rad_s2.min(DVec3::ONE);
        let spin = turn.clamp(-gentle, gentle) - pose.dir_in(air(senses).1);
        let greatest = agility.spin_rad_s2;
        let axes = [self.bow.cross(up), up, self.bow];
        Wish {
            axes: axes.map(|a| pose.dir_in(a)),
            push_m_s2: DVec3::from_array(axes.map(|a| a.dot(thrust))),
            spin_rad_s2: spin.clamp(-greatest, greatest),
            turn: agility.turn,
            least_to_swing: LEAST_TO_SWING,
            engines_out: senses.has_jets()
                && thrust.dot(up) < BY_JETS_M_S2
                && level(thrust, up).length() < BY_JETS_M_S2,
        }
    }

    /// Turns the ship to where its engines push along `aim`, an attitude that itself turns with
    /// `turning_rad_s`, and pushes with what they give now of `thrust_m_s2`. A ship that `burns`
    /// for an orbit has no level to keep, and waits with the thrust until it lies right.
    fn push(
        &mut self,
        senses: &Senses,
        thrust_m_s2: DVec3,
        face: DVec3,
        turning_rad_s: DVec3,
        aim: DVec3,
        burns: bool,
    ) -> Wish {
        if !self.arc.holds(senses) {
            self.arc = Arc::new(senses);
        }
        let state = senses.state;
        let pose = &state.pose;
        let centre = senses.weight.centre_out_m();
        let up = centre.normalize_or(DVec3::Y);
        let most = MOST_SHARE * senses.thrust_n() / senses.weight.mass_kg;
        let thrust = thrust_m_s2.clamp_length_max(most);
        let size = thrust.length();
        let mut wanted = self.attitude(senses, up, aim.normalize_or(up), face, burns);
        let jets = senses.has_jets();
        let mast = pose.dir_out(DVec3::Y);
        let to = wanted * DVec3::Y;
        if !jets && (burns || (!self.arc.swings() && mast.dot(to) < MAST_FIRST)) {
            // Engines that turn the ship push it as well: it turns no more than the thrust needs.
            // Fixed ones hardly turn it about their push, and for both at once it would tumble.
            wanted = shortest_turn(mast, to) * pose.orientation;
        }
        self.off_rad = pose.dir_in(turn_between(pose.orientation, wanted));

        // The engines push where they can that is nearest to the thrust, and the less the further
        // off that is.
        let asked = pose.dir_in(thrust);
        let angle = self.arc.nearest(RealField::atan2(-asked.z, asked.y));
        let along = Arc::direction(angle);
        let given = asked.dot(along).max(0.0);
        let true_to = (given / size.max(1.0e-9)).min(1.0);
        let given = given
            * if burns {
                let [from, to] = BURNS_WITHIN;
                smooth((true_to - from) / (to - from))
            } else {
                true_to
            };

        let agility = Agility::in_space(senses, pose.dir_out(along), given);
        let turn = turn_to(senses, &agility, wanted, turning_rad_s, DVec3::ZERO);
        let by_air = pose.dir_in(air(senses).1);
        let gentle = agility.spin_rad_s2.min(DVec3::ONE);
        // The air is held against with all there is: it would take the hull along in the climb of a
        // course, also when a pilot has just taken the ship.
        let (spin, greatest) = (turn.clamp(-gentle, gentle) - by_air, agility.spin_rad_s2);
        Wish {
            axes: [DVec3::X, along, DVec3::X.cross(along)],
            push_m_s2: DVec3::new(asked.x.clamp(-ASIDE_M_S2, ASIDE_M_S2), given, 0.0),
            spin_rad_s2: spin.clamp(-greatest, greatest),
            turn: agility.turn,
            least_to_swing: LEAST_TO_SWING,
            engines_out: given == 0.0 && jets,
        }
    }

    /// The attitude in which the engines push along the unit vector `aim`: level as far as their
    /// swing reaches, with the bow along `face` if that is enough and else along the push.
    fn attitude(
        &mut self,
        senses: &Senses,
        up: DVec3,
        aim: DVec3,
        face: DVec3,
        burns: bool,
    ) -> DQuat {
        let face =
            (level(face, up).try_normalize()).unwrap_or_else(|| heading(&senses.state.pose, up));
        // Pitch beyond the swing with the bow along a heading, and lean to its starboard.
        let (arc, nose) = (&self.arc, self.nose_rad);
        let tilt = |bow: DVec3| {
            let (high, along) = (aim.dot(up), aim.dot(bow));
            let mut angle = RealField::atan2(along, high);
            if high < 0.0 && along.abs() < STRAIGHT_DOWN {
                // Either way round is as far. It goes the one that the engines swing further to.
                angle = angle.abs()
                    * if -arc.back_rad > arc.ahead_rad {
                        -1.0
                    } else {
                        1.0
                    };
            }
            let within = arc.nearest(turned(angle - nose));
            let aside = aim.dot(bow.cross(up));
            let lean = RealField::atan2(aside, (high * high + along * along).sqrt());
            (turned(angle - within), lean, within)
        };
        let i = usize::from(self.turned_away);
        let (pitch, lean, _) = tilt(face);
        let along = level(aim, up);
        // A burn in an orbit has no level to keep, and pitches all the way.
        self.turned_away = !burns
            && (lean.abs() > LEAN_RAD[i] || (arc.swings() && (pitch - nose).abs() > PITCH_RAD[i]));
        let in_air = self.in_air(senses);
        let mut held_level = false;
        let bow = if !self.turned_away {
            face
        } else if in_air >= 1.0 || self.low {
            // The air slows the ship down, and near the ground it stays upright: the engines help
            // as far as they do head on.
            held_level = true;
            face
        } else if along.length() > LEVEL_SHARE[usize::from(aim.dot(up) < 0.0)] {
            along.normalize()
        } else {
            let bow = level(self.bow, up).try_normalize().unwrap_or(face);
            let to = RealField::atan2(face.dot(up.cross(bow)), face.dot(bow));
            let most = if self.comes_round {
                COMES_ROUND_RAD_S * senses.dt_s
            } else {
                0.0
            };
            turn_about(up, to.clamp(-most, most)) * bow
        };
        self.bow = bow;
        let (mut pitch, mut lean, within) = tilt(bow);
        if held_level {
            pitch = pitch.clamp(-PITCH_RAD[0], PITCH_RAD[0]);
            lean = lean.clamp(-LEAN_RAD[0], LEAN_RAD[0]);
        }
        if arc.swings() {
            // Only for a push ahead: the one that slows a ship down in air changes too fast.
            let least = PITCH_IN_AIR_RAD * smooth(2.0 * aim.dot(bow));
            let most = least + (std::f64::consts::PI - least) * (1.0 - in_air);
            pitch = pitch.clamp(-most, most);
        }
        let starboard = bow.cross(up);
        let pitched = turn_about(starboard, -pitch) * upright(bow, up);
        let push = pitched * Arc::direction(within);
        turn_about(push.cross(starboard), lean) * pitched
    }

    /// The attitude of a ship that keeps its bow along `face` and its nose along its climb. It rolls
    /// for a push aside, as far as it has weight to lean against, and pitches a little for one that
    /// its engines do not reach.
    fn kept_attitude(
        &mut self,
        senses: &Senses,
        up: DVec3,
        push: DVec3,
        face: DVec3,
        pace: f64,
    ) -> DQuat {
        let bow =
            (level(face, up).try_normalize()).unwrap_or_else(|| heading(&senses.state.pose, up));
        (self.bow, self.turned_away) = (bow, false);
        let starboard = bow.cross(up);
        let (high, aside) = (push.dot(up), push.dot(starboard));
        let most = most_lean(senses, up);
        let lean = RealField::atan2(aside, high.max(LEANS_ON_M_S2)).clamp(-most, most);
        self.lean.follow(lean, pace, senses.dt_s);
        let (sin, cos) = sin_cos(self.lean.rad);
        let mast = up * cos + starboard * sin;
        let nose = -self.path.rad;
        let angle = RealField::atan2(push.dot(bow), push.dot(mast));
        let off = turned(angle - nose);
        let in_air = self.in_air(senses);
        let most = PITCH_IN_AIR_RAD + (PITCH_RAD[0] - PITCH_IN_AIR_RAD) * (1.0 - in_air);
        let beyond = turned(off - self.arc.nearest(off)).clamp(-most, most);
        let pitch = (nose + beyond).clamp(-PITCH_RAD[0], PITCH_RAD[0]);
        let across = bow.cross(mast);
        let lying =
            turn_about(across, -pitch) * DQuat::from_mat3(&DMat3::from_cols(across, mast, -bow));
        // The pitch of a hull that leans turns its nose aside as well.
        let nose = level(lying * DVec3::NEG_Z, up).normalize_or(bow);
        turn_about(up, aim::to_port_rad(nose, bow, up)) * lying
    }

    /// How far the air is thick enough at this speed that the ship has to lie along its way.
    fn in_air(&self, senses: &Senses) -> f64 {
        let [from, to] = BROADSIDE_SHARE;
        smooth((self.broadside(senses) - from) / (to - from))
    }

    /// How much more the air would push on the ship with its widest side across the flight than it
    /// does on a level one with its bow on the way, as a share of the thrust.
    fn broadside(&self, senses: &Senses) -> f64 {
        let velocity = senses.state.velocity_m_s;
        let centre = senses.weight.centre_out_m();
        let up = centre.normalize_or(DVec3::Y);
        let Some(bow) = level(self.bow, up).try_normalize() else {
            return 0.0;
        };
        let along = upright(bow, up).inverse() * velocity.normalize_or_zero();
        let area = senses.desc.air.drag_area_m2;
        let push = 0.5 * senses.around.air_density_kg_m3(centre) * velocity.length_squared();
        push * (area.max_element() - (area * along).length()) / senses.thrust_n().max(1.0)
    }
}
