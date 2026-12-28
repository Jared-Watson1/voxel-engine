//! What a ship can do: how fast its thrusters turn it, and what they leave to brake a fall with.
//! The flight computer asks no ship for more, so that a sluggish one flies as steadily as a
//! nimble one, only slower.

use glam::{DVec2, DVec3};
use std::f64::consts::PI;

use crate::allocate::{SAME_CENTRE_M, balances};
use crate::ground::sin_cos;
use crate::lookout::Senses;

/// Angular acceleration from which a ship is flown at the full rates of the computer. Below it
/// all rates go with the root of what there is.
const NIMBLE_RAD_S2: f64 = 0.6;
/// No ship is flown at less than this share of the full rates.
const LEAST_PACE: f64 = 0.08;
/// Share of its thrust that an engine can always give more or less of for a turn.
const LEAST_FREE: f64 = 0.03;
/// Share of the pitch and of the roll that jets give at once: both come from the same ones.
const SHARED_TURN: f64 = 0.5;
/// Turn of an engine about its swing that yaw may count on.
const YAW_SWING: f64 = 0.3;
/// Share of the thrust left over that a hard brake uses; the rest keeps the ship upright.
const BRAKE_THRUST: f64 = 0.95;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Agility {
    /// Angular acceleration to be had about the ship's axes while the thrust carries the weight.
    pub spin_rad_s2: DVec3,
    /// Share of the computer's full rates for turns about the ship's axes.
    pub turn: DVec3,
    /// The same for a lean to starboard and ahead.
    pub lean: DVec2,
    /// The same for the level push to starboard and ahead, which engines that swing give without
    /// a lean.
    pub push: DVec2,
    /// How much of the level push the engines give by swinging; the lean gives the rest.
    pub swings: DVec2,
    /// Acceleration upwards that is left over the weight as the ship lies now.
    pub spare_m_s2: f64,
}

impl Agility {
    /// For a ship whose thrust carries `gravity` along `up`.
    pub fn new(senses: &Senses, up: DVec3, gravity: f64) -> Self {
        Self::with_free(senses, up, gravity, LEAST_FREE)
    }

    /// The same for a ship whose engines may be all but out. One with jets then turns by those
    /// alone, so that its engines do not push it about.
    pub fn in_space(senses: &Senses, up: DVec3, push: f64) -> Self {
        let jets = senses.has_jets();
        let mut agility = Self::with_free(senses, up, push, if jets { 0.0 } else { LEAST_FREE });
        agility.spin_rad_s2 *= DVec3::new(SHARED_TURN, 1.0, SHARED_TURN);
        agility
    }

    fn with_free(senses: &Senses, up: DVec3, gravity: f64, least_free: f64) -> Self {
        let weight = senses.weight;
        let up = senses.state.pose.dir_in(up);
        let thrusters = || senses.desc.thrusters.iter().zip(senses.limits);
        let (mut all_n, mut up_n) = (0.0, 0.0);
        for (t, limit) in thrusters().filter(|(t, _)| t.main) {
            all_n += t.max_n * limit * t.direction.y.max(0.0);
            up_n += t.max_n * limit * t.direction.dot(up).max(0.0);
        }
        let carried = (weight.mass_kg * gravity / f64::max(all_n, 1.0)).clamp(0.0, 1.0);
        // An engine can give as much more or less as the nearer of its limits allows.
        let free = carried.min(1.0 - carried).max(least_free);
        let mut spin = DVec3::ZERO;
        let mut reach = DVec2::ZERO;
        for (t, limit) in thrusters() {
            let turn = |direction: DVec3| {
                let torque = (t.position_m - weight.centre_m).cross(direction * t.max_n * *limit);
                weight.spin_in_ship(torque).abs()
            };
            if !t.main {
                // Jets push one way only: half of them for a turn either way.
                spin += turn(t.direction) * 0.5;
                continue;
            }
            spin += turn(t.direction) * free;
            if let Some(swing) = &t.swing {
                let across = swing.axis.cross(t.direction);
                spin.y += turn(across).y * carried * YAW_SWING;
                let least = swing
                    .min_rad
                    .abs()
                    .min(swing.most_rad(senses.steered).abs());
                let across = across.abs();
                reach +=
                    DVec2::new(across.x, across.z) * (t.max_n * limit * sin_cos(least.min(1.5)).0);
            }
        }
        let turn = DVec3::from_array(
            spin.to_array()
                .map(|s| (s / NIMBLE_RAD_S2).sqrt().clamp(LEAST_PACE, 1.0)),
        );
        let lean = DVec2::new(turn.z, turn.x);
        let needed = weight.mass_kg * senses.desc.handling.accel_m_s2;
        let swings = (reach / needed).min(DVec2::ONE);
        Self {
            spin_rad_s2: spin,
            turn,
            lean,
            push: swings + (DVec2::ONE - swings) * lean,
            swings,
            spare_m_s2: (BRAKE_THRUST * up_n / weight.mass_kg - gravity).max(0.0),
        }
    }
}

/// Share of the thrust that a direction has to take in balance to count as one the engines reach.
const REACHED_SHARE: f64 = 0.85;
/// Halvings of the way from up to the end of the swing.
const HALVINGS: u32 = 6;

/// The directions in which the engines push without a lean of the ship: angles from its up, ahead
/// above 0 and back below. Engines that push away from the centre of mass reach less far than they
/// swing, because the ship would turn over.
#[derive(Debug, Clone)]
pub(crate) struct Arc {
    pub back_rad: f64,
    pub ahead_rad: f64,
    centre_m: DVec3,
    limits: Vec<f64>,
    steered: bool,
}

impl Arc {
    pub fn new(senses: &Senses) -> Self {
        let (mut back, mut ahead) = (-PI, PI);
        for t in senses.desc.thrusters.iter().filter(|t| t.main) {
            let swing =
                (t.swing.as_ref()).filter(|s| s.axis.x.abs() > 0.99 && t.direction.y > 0.99);
            // About starboard a turn to the right hand side goes back.
            let (low, high) = swing.map_or((0.0, 0.0), |s| {
                let most_rad = s.most_rad(senses.steered);
                if s.axis.x > 0.0 {
                    (-most_rad, -s.min_rad)
                } else {
                    (s.min_rad, most_rad)
                }
            });
            back = f64::max(back, low.min(0.0));
            ahead = f64::min(ahead, high.max(0.0));
        }
        let push_m_s2 = REACHED_SHARE * senses.thrust_n() / senses.weight.mass_kg;
        let reached = |end: f64| {
            if end == 0.0 || balances(senses, Self::direction(end) * push_m_s2) {
                return end;
            }
            let (mut good, mut bad) = (0.0, end);
            for _ in 0..HALVINGS {
                let middle = 0.5 * (good + bad);
                if balances(senses, Self::direction(middle) * push_m_s2) {
                    good = middle;
                } else {
                    bad = middle;
                }
            }
            good
        };
        Self {
            back_rad: reached(back),
            ahead_rad: reached(ahead),
            centre_m: senses.weight.centre_m,
            limits: senses.limits.to_vec(),
            steered: senses.steered,
        }
    }

    /// Whether the ship is still the one the arc was found for.
    pub fn holds(&self, senses: &Senses) -> bool {
        self.centre_m.distance(senses.weight.centre_m) < SAME_CENTRE_M
            && self.limits == senses.limits
            && self.steered == senses.steered
    }

    /// The engines turn, so that there is a choice between a swing and a lean.
    pub fn swings(&self) -> bool {
        self.ahead_rad - self.back_rad > 0.5
    }

    /// The direction in ship space at an angle from up to ahead.
    pub fn direction(angle_rad: f64) -> DVec3 {
        let (sin, cos) = sin_cos(angle_rad);
        DVec3::new(0.0, cos, -sin)
    }

    /// The angle of the arc nearest to one from -PI to PI, the short way round.
    pub fn nearest(&self, angle_rad: f64) -> f64 {
        if (self.back_rad..=self.ahead_rad).contains(&angle_rad) {
            angle_rad
        } else if turned(angle_rad - self.back_rad).abs() < turned(angle_rad - self.ahead_rad).abs()
        {
            self.back_rad
        } else {
            self.ahead_rad
        }
    }
}

/// An angle between -2 PI and 2 PI as the one between -PI and PI.
pub(crate) fn turned(angle_rad: f64) -> f64 {
    if angle_rad > PI {
        angle_rad - 2.0 * PI
    } else if angle_rad < -PI {
        angle_rad + 2.0 * PI
    } else {
        angle_rad
    }
}
