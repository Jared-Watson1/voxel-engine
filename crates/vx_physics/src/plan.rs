//! What a course will take (D95, D97): the same guide flies a point with the ship's thrust and
//! weight through the whole course in coarse steps.

use glam::{DMat3, DQuat, DVec3};

use crate::computer::{CALM_BELOW_M, Climbs};
use crate::fast::Place;
use crate::forces::Weight;
use crate::ground::Patches;
use crate::guide::Guide;
use crate::lookout::{Senses, level};
use crate::{Course, FlightMode, Globe, Phase};

/// Steps, and those far up, where little changes from one to the next.
const STEP_S: f64 = 1.0;
const FAR_STEP_S: f64 = 2.0;
const FAR_M: f64 = 60_000.0;
/// The last stretch is flown in fine steps, or a turn that lasts one too long misses the goal.
const LAST_M: f64 = 20_000.0;
/// So shortly before a goal in space the steps are this short: a ship that brakes with nearly all
/// it has would shoot past in longer ones.
const CLOSE_S: f64 = 12.0;
const CLOSE_STEP_S: f64 = 0.2;
/// Steps that a plan has at most.
const STEPS: usize = 3000;
/// Every so many steps become a row.
const STEPS_A_ROW: usize = 2;
/// Time for the thrust to come on at a lift off, for the first turn of a ship in space, for the
/// thrust to go after a landing, and for the trim into an orbit.
const LIFT_S: f64 = 3.0;
const FIRST_TURN_S: f64 = 3.0;
const LAND_S: f64 = 3.0;
const TRIM_S: f64 = 3.0;
/// Off the speed of its orbit by less than this the point is in it.
const ROUND_M_S: f64 = 3.0;
/// The heights over the ground at the start and at the landing place count this far from them.
const NEAR_M: f64 = 5000.0;
/// Even pieces of the way ahead.
const WAY_PIECES: usize = 64;

#[derive(Debug, Clone, Copy)]
struct Row {
    /// [`Guide::left`], which falls along the course.
    left: f64,
    seconds: f64,
    metres: f64,
    /// Where the centre of mass is.
    at_m: DVec3,
}

/// Time and way left by what is left of a course.
#[derive(Debug, Clone, Default)]
pub(crate) struct Plan {
    /// From the end to the start.
    rows: Vec<Row>,
    pub fuel_kg: f64,
    /// Of the planet.
    radius_m: f64,
}

impl Plan {
    /// Flies the course of a guide from where the ship is, `height_m` over the ground. None when
    /// the ship does not get there in [`STEPS`], or comes no nearer for as long as ends a course.
    pub fn new(mut guide: Guide, senses: &Senses, globe: &Globe, height_m: f64) -> Option<Self> {
        let limits = senses.desc.handling.fast?;
        guide.is_upright();
        let mut plan = Self {
            radius_m: globe.radius_m,
            ..Self::default()
        };
        let none = Patches::default();
        let mut state = senses.state.clone();
        let start = senses.weight.centre_out_m();
        // Distance from the planet's middle at which the ship would stand on the ground.
        let stands_m = start.length() - height_m;
        let keel_m = senses.around.above_ground_m(start) - height_m;
        let mut at = start;
        let (mut t, mut way_m, mut turned_s) = (0.0, 0.0, 0.0);
        if state.mode == FlightMode::Landed || state.mode == FlightMode::Off || height_m < 1.0 {
            t += LIFT_S;
        } else if guide.phase == Phase::Go {
            t += FIRST_TURN_S;
        }
        // The time from the last step to the end, once the ship is there.
        let mut ends_s = None;
        let mut left = f64::INFINITY;
        for i in 0..STEPS {
            let is_far = at.length() - globe.radius_m > FAR_M
                && left > LAST_M
                && guide.phase < Phase::Approach;
            let is_close = left < CLOSE_S * state.velocity_m_s.length()
                && guide.is_high()
                && guide.phase > Phase::Climb;
            let step_s = if is_far {
                FAR_STEP_S
            } else if is_close {
                CLOSE_STEP_S
            } else {
                STEP_S
            };
            let up = at.normalize_or(DVec3::Y);
            let bow = level(state.velocity_m_s, up)
                .try_normalize()
                .unwrap_or_else(|| up.any_orthonormal_vector());
            state.pose.orientation =
                DQuat::from_mat3(&DMat3::from_cols(bow.cross(up), up, -bow)).normalize();
            let weight = Weight::new(senses.desc, state.fuel_kg, state.cargo_kg, &state.pose);
            state.pose.position_m = at - state.pose.dir_out(weight.centre_m);
            let mut weight = weight;
            weight.turn_to(&state.pose);
            let now = Senses {
                state: &state,
                weight: &weight,
                ground: &none,
                dt_s: step_s,
                ..*senses
            };
            let ground_m = match guide.course {
                Course::Land { at_m, .. } if (at_m - at).length() < NEAR_M => {
                    at_m.length() + keel_m
                }
                _ if (start - at).length() < NEAR_M => stands_m,
                Course::Land { at_m, .. } => at_m.length() + keel_m,
                _ => globe.radius_m,
            };
            let height_m = (at.length() - ground_m).max(0.0);
            let place = Place::new(&now, limits, up, height_m);
            guide.rise(&place, globe);
            let place = guide.limits(place);
            left = guide.left(&now, globe);
            // Ends early for a ship that gets nowhere, or has too long a way for the steps left.
            let reach_m = limits.top_m_s * FAR_STEP_S * (STEPS - i) as f64;
            if !guide.gets_nearer(left, step_s) || left > reach_m {
                return None;
            }
            if i % STEPS_A_ROW == 0 {
                plan.rows.push(Row {
                    left,
                    seconds: t,
                    metres: way_m,
                    at_m: at,
                });
            }
            let phase = guide.phase;
            let calm = height_m < CALM_BELOW_M && !guide.is_high();
            let accel = if guide.phase <= Phase::Climb || calm {
                let goes = if guide.phase <= Phase::Climb {
                    guide.climb_m_s(&place, globe)
                } else if height_m < 0.5 {
                    ends_s = Some(LAND_S);
                    break;
                } else {
                    -place.sink()
                };
                straight(&place, goes, calm, step_s)
            } else {
                // A ship that turns round lies as it should after a while, and on its last metre
                // it has long done so.
                let turns = guide.phase < Phase::Settle && turned_s < guide.turn_s();
                let off = if turns { 1.0 } else { 0.0 };
                let order = guide.order(&place, globe, off);
                if guide.ended.is_some() {
                    ends_s = Some(0.0);
                    break;
                }
                if guide.trims(&place, globe) && place.off_round(globe) < ROUND_M_S {
                    ends_s = Some(TRIM_S);
                    break;
                }
                if guide.phase == Phase::TurnRound {
                    place.falls_m_s2()
                } else {
                    order.accel_m_s2
                }
            };
            turned_s = if guide.phase == phase {
                turned_s + step_s
            } else {
                0.0
            };
            let thrust = place.thrust_for(accel);
            let burnt = thrust * weight.mass_kg * senses.desc.tank.burn_kg_n_s * step_s;
            state.fuel_kg = (state.fuel_kg - burnt).max(0.0);
            plan.fuel_kg += burnt;
            let before = state.velocity_m_s;
            state.velocity_m_s += accel * step_s;
            let gone = (before + state.velocity_m_s) * (0.5 * step_s);
            at += gone;
            way_m += gone.length();
            t += step_s;
        }
        let ends_s = ends_s?;
        // A ship has arrived with a little left to its goal, and takes the last seconds from there.
        plan.rows.push(Row {
            left,
            seconds: t,
            metres: way_m,
            at_m: at,
        });
        t += ends_s;
        plan.rows.push(Row {
            left: 0.0,
            seconds: t,
            metres: way_m,
            at_m: at,
        });
        plan.rows.reverse();
        let mut most = 0.0_f64;
        for row in &mut plan.rows {
            row.seconds = t - row.seconds;
            row.metres = way_m - row.metres;
            most = most.max(row.left);
            row.left = most;
        }
        // The start counts from before the thrust comes on.
        if let Some(first) = plan.rows.last_mut() {
            first.seconds = t;
        }
        Some(plan)
    }

    pub fn seconds(&self) -> f64 {
        self.rows.last().map_or(0.0, |r| r.seconds)
    }

    pub fn metres(&self) -> f64 {
        self.rows.last().map_or(0.0, |r| r.metres)
    }

    /// Seconds and metres left when `left` is what is left of the course.
    pub fn at(&self, left: f64) -> (f64, f64) {
        let i = self.rows.partition_point(|r| r.left < left);
        let (Some(high), Some(low)) = (self.rows.get(i), self.rows.get(i.saturating_sub(1))) else {
            return (self.seconds(), self.metres());
        };
        let wide = high.left - low.left;
        let share = if wide > 0.0 {
            ((left - low.left) / wide).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let mix = |a: f64, b: f64| a + (b - a) * share;
        (mix(low.seconds, high.seconds), mix(low.metres, high.metres))
    }

    /// The last `left_m` of the way in even pieces, for a ship at `from_m`. What the ship is off the
    /// plan goes evenly along the way, which so has no corner and still ends at the goal.
    /// No piece dips below the mean ground.
    pub fn way(&self, left_m: f64, from_m: DVec3) -> Vec<DVec3> {
        let off = from_m - self.place(left_m);
        let raised = |at: DVec3| at * (self.radius_m / at.length().max(1.0)).max(1.0);
        let point = |i: usize| {
            let share = (WAY_PIECES - i) as f64 / WAY_PIECES as f64;
            // The place of the ship itself may lie in a hollow.
            if i == 0 {
                from_m
            } else {
                raised(self.place(share * left_m) + off * share)
            }
        };
        let points: Vec<DVec3> = (0..=WAY_PIECES).map(point).collect();
        // A ship far off the plan has made some pieces longer than others.
        let mut gone = vec![0.0; points.len()];
        for i in 1..points.len() {
            gone[i] = gone[i - 1] + points[i].distance(points[i - 1]);
        }
        let whole_m = gone[WAY_PIECES];
        let even = |i: usize| {
            let along_m = whole_m * i as f64 / WAY_PIECES as f64;
            let next = gone.partition_point(|&g| g < along_m).clamp(1, WAY_PIECES);
            let long_m = gone[next] - gone[next - 1];
            let share = if long_m > 0.0 {
                ((along_m - gone[next - 1]) / long_m).min(1.0)
            } else {
                1.0
            };
            raised(points[next - 1].lerp(points[next], share))
        };
        (0..=WAY_PIECES)
            .map(|i| if i == 0 { from_m } else { even(i) })
            .collect()
    }

    /// Where the plan is with so many metres left.
    fn place(&self, left_m: f64) -> DVec3 {
        let i = self.rows.partition_point(|r| r.metres < left_m);
        let (Some(high), Some(low)) = (self.rows.get(i), self.rows.get(i.saturating_sub(1))) else {
            return self.rows.last().map_or(DVec3::ZERO, |r| r.at_m);
        };
        let long_m = high.metres - low.metres;
        let share = if long_m > 0.0 {
            (left_m - low.metres) / long_m
        } else {
            0.0
        };
        low.at_m.lerp(high.at_m, share)
    }
}

/// Up or down at `goes` with what drift there is taken back.
fn straight(place: &Place, goes: f64, calm: bool, step_s: f64) -> DVec3 {
    let handling = &place.senses.desc.handling;
    let (goes, most) = if calm {
        let climbs = Climbs::at(handling, place.height_m, place.accel(place.up));
        let sink = climbs.most_sink_m_s(handling, place.height_m);
        (goes.clamp(-sink, climbs.up_m_s), climbs.accel_m_s2)
    } else {
        (goes, place.accel(place.up * goes.signum()))
    };
    let climb = 0.8 * (goes - place.climb_m_s);
    let climb = climb.max(-1.0 / step_s * f64::max(place.climb_m_s - goes, 0.0));
    let up = if climb > 0.0 { climb.min(most) } else { climb };
    place.up * up
        - (place.level_m_s * 0.5)
            .clamp_length_max(place.accel(-place.level_m_s.normalize_or(place.up)))
}
