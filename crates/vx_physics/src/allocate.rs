//! Finds who gives a wanted force and torque (D88): bounded least squares over all thrusters.

use glam::DVec3;
use rapier3d_f64::na::RealField;

use crate::forces::{ThrusterTarget, thrust_direction};
use crate::ground::sin_cos;
use crate::lookout::Senses;
use crate::{Swing, Thruster};

/// Weights of the wanted values in the order of `Wish`: a turn of 1 rad/s2 counts like 5 m/s2,
/// and level force gives way before height does.
const WEIGHTS: [f64; 6] = [0.25, 1.0, 0.25, 5.0, 5.0, 5.0];
/// What it costs to move an engine or a jet from its rest. Jets are cheap: they do the turning
/// as far as they reach, and the engines help beyond.
const ENGINE_COST: f64 = 0.2;
const JET_COST: f64 = 1.0e-4;
/// Response the engines get by asking for more than is wanted while they follow.
const LED_RESPONSE_S: f64 = 0.1;
/// Below this share an engine keeps its angle, which would mean nothing.
const LEAST_TO_SWING: f64 = 0.02;
/// Rounds of the solver. It starts from the answer of the step before, so that a few suffice.
const ROUNDS: usize = 24;

/// One thing the computer can turn up or down, as the change it makes in six wanted values per
/// unit of its setting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Actuator {
    pub effect: [f64; 6],
    pub low: f64,
    pub high: f64,
    /// Where the setting stands if nobody needs it elsewhere, and how much it costs to leave.
    pub rest: f64,
    pub cost: f64,
}

/// The settings within their bounds that come closest to `wanted`, each of the six values with
/// its weight. `start` is a guess, the last answer. Projected Gauss Seidel with a fixed count of
/// rounds: the same work and the same bits every time.
pub(crate) fn allocate(
    actuators: &[Actuator],
    wanted: [f64; 6],
    weights: [f64; 6],
    start: &[f64],
) -> Vec<f64> {
    let square = weights.map(|w| w * w);
    let dot = |a: &[f64; 6], b: &[f64; 6]| (0..6).map(|k| square[k] * a[k] * b[k]).sum::<f64>();
    let mut settings: Vec<f64> = actuators
        .iter()
        .enumerate()
        .map(|(i, a)| start.get(i).copied().unwrap_or(a.rest).clamp(a.low, a.high))
        .collect();
    let mut missing = wanted;
    for (a, x) in actuators.iter().zip(&settings) {
        for (m, e) in missing.iter_mut().zip(a.effect) {
            *m -= e * x;
        }
    }
    let sizes: Vec<f64> = actuators
        .iter()
        .map(|a| dot(&a.effect, &a.effect) + a.cost)
        .collect();
    for _ in 0..ROUNDS {
        for ((a, x), size) in actuators.iter().zip(&mut settings).zip(&sizes) {
            if *size <= 0.0 {
                continue;
            }
            let pull = dot(&a.effect, &missing) + a.cost * (a.rest - *x);
            let next = (*x + pull / size).clamp(a.low, a.high);
            for (m, e) in missing.iter_mut().zip(a.effect) {
                *m -= e * (next - *x);
            }
            *x = next;
        }
    }
    settings
}

/// What a ship shall do: an acceleration without gravity along three axes, and a turn.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Wish {
    /// To the side, up and ahead, in ship space. Up outweighs the others.
    pub axes: [DVec3; 3],
    /// Along `axes`.
    pub push_m_s2: DVec3,
    /// About the ship's own axes.
    pub spin_rad_s2: DVec3,
    /// Share of the computer's full rates that the ship can turn with. The slower it turns, the
    /// more its small turns count, or they would weigh less than the cost of an engine's move.
    pub turn: DVec3,
}

/// The last settings, from which the next search starts.
#[derive(Debug, Clone, Default)]
pub(crate) struct Allocator {
    ideal: Vec<f64>,
    real: Vec<f64>,
}

impl Allocator {
    /// Writes a target for every thruster. A turning engine counts twice, straight and across, to
    /// find the angle it should have; then all thrusts are found again for the angles the engines
    /// have by now, so that height and balance do not wait for a swing.
    pub fn assign(&mut self, senses: &Senses, wish: &Wish, targets: &mut [ThrusterTarget]) {
        let (thrusters, states) = (&senses.desc.thrusters, &senses.state.thrusters);
        let (limits, weight, dt_s) = (senses.limits, senses.weight, senses.dt_s);
        let effect = |t: &Thruster, direction: DVec3| {
            let force = direction * t.max_n;
            let push = wish.axes.map(|a| a.dot(force) / weight.mass_kg);
            let spin = weight.spin_in_ship((t.position_m - weight.centre_m).cross(force));
            [push[0], push[1], push[2], spin.x, spin.y, spin.z]
        };
        let wanted = [
            wish.push_m_s2.x,
            wish.push_m_s2.y,
            wish.push_m_s2.z,
            wish.spin_rad_s2.x,
            wish.spin_rad_s2.y,
            wish.spin_rad_s2.z,
        ];
        // Everyone's fair share of the push, which leaves the least to do for the search.
        let force_n = (0..3)
            .map(|i| wish.axes[i] * wish.push_m_s2[i])
            .sum::<DVec3>()
            * weight.mass_kg;
        let rest = |direction: &dyn Fn(&Thruster) -> Option<DVec3>| {
            let all: f64 = (thrusters.iter().zip(limits))
                .filter(|(t, _)| t.main && direction(t).is_some())
                .map(|(t, limit)| t.max_n * limit)
                .sum();
            move |d: DVec3| if all > 0.0 { force_n.dot(d) / all } else { 0.0 }
        };
        let share_straight = rest(&|t| Some(t.direction));
        let share_across = rest(&|t| t.swing.map(|s| s.axis));
        // Jets come first in the search, so that they answer first.
        let mut order: Vec<usize> = (0..thrusters.len()).collect();
        order.sort_by_key(|&i| thrusters[i].main);
        let jet = |i: usize| Actuator {
            effect: effect(&thrusters[i], thrusters[i].direction),
            low: 0.0,
            high: limits[i],
            rest: 0.0,
            cost: JET_COST,
        };

        let mut ideal = Vec::with_capacity(2 * thrusters.len());
        for &i in &order {
            let t = &thrusters[i];
            if !t.main {
                ideal.push(jet(i));
                continue;
            }
            ideal.push(Actuator {
                effect: effect(t, t.direction),
                low: 0.0,
                high: limits[i],
                rest: share_straight(t.direction) * limits[i],
                cost: ENGINE_COST,
            });
            if let Some(swing) = &t.swing {
                let side = across(swing, t);
                ideal.push(Actuator {
                    effect: effect(t, side),
                    low: sin_cos(swing.min_rad).0 * limits[i],
                    high: sin_cos(swing.max_rad).0 * limits[i],
                    rest: share_across(side) * limits[i],
                    cost: ENGINE_COST,
                });
            }
        }
        let mut weights = WEIGHTS;
        weights[3] /= wish.turn.x * wish.turn.x;
        weights[5] /= wish.turn.z * wish.turn.z;
        self.ideal = allocate(&ideal, wanted, weights, &self.ideal);

        let mut settings = self.ideal.iter();
        let mut real = Vec::with_capacity(thrusters.len());
        for &i in &order {
            let t = &thrusters[i];
            let along = settings.next().copied().unwrap_or(0.0);
            if !t.main {
                real.push(jet(i));
                continue;
            }
            let mut rest = along;
            if t.swing.is_some() {
                let side = settings.next().copied().unwrap_or(0.0);
                if along.max(side.abs()) > LEAST_TO_SWING {
                    targets[i].swing_rad = RealField::atan2(side, along);
                }
                let (sin, cos) = sin_cos(states[i].swing_rad);
                rest = along * cos + side * sin;
            }
            real.push(Actuator {
                effect: effect(t, thrust_direction(t, &states[i])),
                low: 0.0,
                high: limits[i],
                rest,
                cost: ENGINE_COST,
            });
        }
        self.real = allocate(&real, wanted, weights, &self.real);
        for (&i, wanted) in order.iter().zip(&self.real) {
            let (t, now) = (&thrusters[i], states[i].thrust);
            let lead = ((dt_s + t.response_s) / (dt_s + LED_RESPONSE_S)).max(1.0);
            targets[i].thrust = (now + (wanted - now) * lead).clamp(0.0, limits[i]);
        }
    }
}

/// Unit direction an engine's force turns towards.
fn across(swing: &Swing, thruster: &Thruster) -> DVec3 {
    swing.axis.cross(thruster.direction)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Four lifters at the corners of a square: force up, roll and pitch.
    fn square() -> Vec<Actuator> {
        [(1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)]
            .map(|(x, z)| Actuator {
                effect: [0.0, 1.0, 0.0, z, 0.0, x],
                low: 0.0,
                high: 1.0,
                rest: 0.5,
                cost: 1.0e-4,
            })
            .to_vec()
    }

    #[test]
    fn a_reachable_wish_is_met() {
        let settings = allocate(&square(), [0.0, 2.0, 0.0, 0.4, 0.0, -0.2], [1.0; 6], &[]);
        for (setting, expected) in settings.iter().zip([0.55, 0.65, 0.35, 0.45]) {
            assert!((setting - expected).abs() < 1.0e-3, "{settings:?}");
        }
    }

    #[test]
    fn the_heavier_value_wins_when_not_all_can_be_had() {
        // One lifter is dead; the full force up needs all four, the torque only balance.
        let mut lifters = square();
        lifters[0].high = 0.0;
        let mut settings = Vec::new();
        for _ in 0..20 {
            settings = allocate(
                &lifters,
                [0.0, 4.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0, 30.0, 30.0, 30.0],
                &settings,
            );
        }
        assert!(settings.iter().all(|x| (0.0..=1.0).contains(x)));
        let roll = settings[0] - settings[1] + settings[2] - settings[3];
        let pitch = settings[0] + settings[1] - settings[2] - settings[3];
        assert!(roll.abs() < 0.02 && pitch.abs() < 0.02, "{settings:?}");
        assert!((settings[1] - 1.0).abs() < 0.02 && (settings[2] - 1.0).abs() < 0.02);
    }

    #[test]
    fn nothing_to_turn_up_is_no_error() {
        assert!(allocate(&[], [1.0; 6], [1.0; 6], &[]).is_empty());
    }
}
