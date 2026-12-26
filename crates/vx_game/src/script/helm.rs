//! The hands of the script on the pilot's keys: what it holds in a step of the flight. It reads
//! plain values, so that a trip can be flown in a test without a window.

use glam::DVec3;
use vx_engine::geometry;
use vx_engine::ship::physics::{FlightMode, ShipState};
use winit::keyboard::KeyCode;

use super::Step;
use super::measure::RESTS_M_S;
use crate::pilot::Seen;

/// How the script flies to a place.
struct Manner {
    /// How hard it brakes before a stop, well under what the hauler can.
    brake_m_s2: f64,
    most_m_s: f64,
    /// How far under and over the wished speed is well enough.
    slack_m_s: [f64; 2],
    /// Speed for a turn of more than 40 degrees.
    turning_m_s: f64,
    /// Over the place, for a stop and on the way past, and slow enough there.
    stop_within_m: f64,
    pass_within_m: f64,
    stopped_m_s: f64,
    /// Turns less than this are left alone.
    turns_from_deg: f64,
    /// Nearer than this it stops, turns and goes on: a curve would lead round the place for ever.
    turns_first_m: f64,
}

const CALM: Manner = Manner {
    brake_m_s2: 2.0,
    most_m_s: f64::INFINITY,
    slack_m_s: [1.0, 0.5],
    turning_m_s: 20.0,
    stop_within_m: 10.0,
    pass_within_m: 100.0,
    stopped_m_s: 0.5,
    turns_from_deg: 4.0,
    turns_first_m: 200.0,
};

/// High up in fast flight, slower than an orbit, which would keep the ship. Every push turns the
/// ship over there, so it turns at a speed that shows its way and that it need not hold.
const FAST: Manner = Manner {
    brake_m_s2: 12.0,
    most_m_s: 1000.0,
    slack_m_s: [20.0, 2.0],
    turning_m_s: 100.0,
    stop_within_m: 500.0,
    pass_within_m: 2000.0,
    stopped_m_s: 5.0,
    turns_from_deg: 1.0,
    turns_first_m: 3000.0,
};

/// Faster than this a ship in fast flight goes where it flies, and its bow may point elsewhere.
const HAS_A_WAY_M_S: f64 = 30.0;

/// The keys of a frame, others stay as they are, and whether the step is over.
pub struct Stick {
    pub keys: Vec<(KeyCode, bool)>,
    pub there: bool,
}

fn hold_until(key: KeyCode, there: bool) -> Stick {
    Stick {
        keys: vec![(key, !there)],
        there,
    }
}

#[derive(Debug, Default)]
pub struct Helm {
    /// Seconds in a state that has to last.
    lasted_s: f64,
}

impl Helm {
    /// Whether `now` has held for `for_s` without a break.
    fn lasts(&mut self, now: bool, for_s: f64, dt_s: f64) -> bool {
        self.lasted_s = if now { self.lasted_s + dt_s } else { 0.0 };
        self.lasted_s >= for_s
    }

    /// The keys for a step at the stick; `to` is the place that [`Step::Fly`] goes to.
    pub fn take(
        &mut self,
        step: &Step,
        state: &ShipState,
        seen: &Seen,
        to: Option<DVec3>,
        dt_s: f64,
    ) -> Stick {
        match (step, to) {
            (Step::Climb(height_m), _) => hold_until(KeyCode::Space, seen.height_m >= *height_m),
            (Step::Rise, _) => hold_until(KeyCode::Space, seen.orbit_here),
            (Step::Orbit, _) => hold_until(KeyCode::KeyW, seen.mode == FlightMode::Orbit),
            (Step::Sink(height_m), _) => hold_until(KeyCode::KeyC, seen.height_m <= *height_m),
            (Step::Land, _) => {
                let down = seen.on_ground || seen.afloat;
                let rests = down && seen.speed_m_s < RESTS_M_S;
                Stick {
                    keys: vec![(KeyCode::KeyC, !down)],
                    there: self.lasts(rests, 1.0, dt_s),
                }
            }
            (Step::Fly(_, stop), Some(to)) => self.fly(state, seen, to, *stop, dt_s),
            _ => Stick {
                keys: Vec::new(),
                there: false,
            },
        }
    }

    /// Turns to the place with A and D and flies there with W, to a stop over it or past it.
    fn fly(&mut self, state: &ShipState, seen: &Seen, to: DVec3, stop: bool, dt_s: f64) -> Stick {
        let fast = matches!(seen.mode, FlightMode::Fast | FlightMode::Orbit);
        let manner = if fast { FAST } else { CALM };
        let from = state.pose.point_out(state.centre_of_mass_m);
        let up = geometry::radial_up(from);
        let away = to - from;
        let away_m = (away - up * away.dot(up)).length();
        let nose = state.pose.dir_out(DVec3::NEG_Z);
        let level = state.velocity_m_s - up * state.velocity_m_s.dot(up);
        // To brake in fast flight the ship turns its bow away, and still goes on along its way.
        let (way, speed) = if fast && level.length() > HAS_A_WAY_M_S {
            (level, level.length())
        } else {
            (nose, state.velocity_m_s.dot(nose))
        };
        let heading = geometry::heading_deg(from, way);
        let turn = geometry::turn_deg(heading, geometry::bearing_deg(from, to));
        let over = away_m
            < if stop {
                manner.stop_within_m
            } else {
                manner.pass_within_m
            };
        // The computer holds the speed when both keys are let go, so S brakes: before a stop as
        // hard as the way left asks for, and in a turn because slower it is tighter.
        let turns_first = away_m < manner.turns_first_m && turn.abs() > 15.0;
        let mut wanted = if stop && (over || turns_first) {
            0.0
        } else if turn.abs() > 40.0 {
            manner.turning_m_s
        } else {
            manner.most_m_s
        };
        if stop {
            wanted = wanted.min((2.0 * manner.brake_m_s2 * away_m).sqrt());
        }
        let there = if stop {
            self.lasts(over && seen.speed_m_s < manner.stopped_m_s, 1.0, dt_s)
        } else {
            over
        };
        // After a stop every key is let go.
        let holds = !(stop && there);
        let [under, above] = manner.slack_m_s;
        Stick {
            keys: vec![
                (KeyCode::KeyA, !over && turn < -manner.turns_from_deg),
                (KeyCode::KeyD, !over && turn > manner.turns_from_deg),
                (KeyCode::KeyW, holds && speed < wanted - under),
                (KeyCode::KeyS, holds && speed > wanted + above),
            ],
            there,
        }
    }
}
