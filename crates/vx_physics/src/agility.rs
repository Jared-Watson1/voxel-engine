//! What a ship can do: how fast its thrusters turn it, and what they leave to brake a fall with.
//! The flight computer asks no ship for more, so that a sluggish one flies as steadily as a
//! nimble one, only slower.

use glam::{DVec2, DVec3};

use crate::ground::sin_cos;
use crate::lookout::Senses;

/// Angular acceleration from which a ship is flown at the full rates of the computer. Below it
/// all rates go with the root of what there is.
const NIMBLE_RAD_S2: f64 = 0.6;
/// No ship is flown at less than this share of the full rates.
const LEAST_PACE: f64 = 0.08;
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
    pub fn new(senses: &Senses, up: DVec3, gravity: f64) -> Self {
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
        let free = carried.min(1.0 - carried).max(0.03);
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
                let least = swing.min_rad.abs().min(swing.max_rad.abs());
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
