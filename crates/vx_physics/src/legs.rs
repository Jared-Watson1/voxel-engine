//! Spring struts whose feet hold to the ground by static friction (D82).

use glam::DVec3;

use crate::forces::{Load, Moment};
use crate::ground::{Hit, Patches};
use crate::{Leg, LegState};

/// Stiffness of a foot's hold on its anchor as the angle its spring turns in one step. Stable
/// for any mass because the spring is derived from the mass it moves; at 120 Hz a ship on a
/// slope of 20 degrees hangs about 4 mm below the spot where it touched down.
const HOLD_ANGLE_PER_STEP: f64 = 0.25;
const HOLD_DAMPING_RATIO: f64 = 0.7;
/// The most of a foot's speed that the strut's damper may take away in one step.
const MAX_DAMPED_SHARE: f64 = 0.5;
/// Share of the way past the end of the travel that the solid strut takes back in one step.
const STOP_SHARE_PER_STEP: f64 = 0.2;
/// Greatest speed at which a strut pressed past its end pushes the ship out.
const STOP_SPEED_M_S: f64 = 2.0;
/// The most a strut changes the speed of its share of the ship in one step, 24 g at 120 Hz. In
/// a harder impact the hull takes the blow: strut and hull would each stop the ship in the same
/// step and together throw it back.
const MAX_CHANGE_M_S: f64 = 2.0;

/// The leg's hold on the ground: where its foot stands, `None` in the air.
pub(crate) type Anchor = Option<DVec3>;

/// Moves the leg out or in.
pub(crate) fn deploy(leg: &Leg, state: &mut LegState, down: bool, dt_s: f64) {
    let change = if leg.deploy_s > dt_s {
        dt_s / leg.deploy_s
    } else {
        1.0
    };
    let change = if down { change } else { -change };
    state.out = (state.out + change).clamp(0.0, 1.0);
}

/// Adds what all legs do to the ship and returns the normal of the ground under one that stands.
pub(crate) fn push_ship(
    legs: &[Leg],
    states: &mut [LegState],
    anchors: &mut [Anchor],
    now: &Moment,
    ground: &Patches,
    load: &mut Load,
) -> Option<DVec3> {
    let (pose, weight, dt_s) = (&now.pose, &now.weight, now.dt_s);
    let up = pose.dir_out(DVec3::Y);
    let stands = |hit: &Hit| hit.normal.dot(up) > 0.0;
    let hits: Vec<Option<Hit>> = legs
        .iter()
        .zip(&*states)
        .map(|(leg, state)| {
            let length_m = leg.length_m * state.out;
            if length_m <= 0.0 {
                return None;
            }
            ground
                .cast(pose.point_out(leg.hip_m), -up, length_m)
                .filter(stands)
        })
        .collect();
    let standing = hits.iter().flatten().count() as f64;
    let mut under = None;
    for (((leg, state), anchor), hit) in legs.iter().zip(states).zip(anchors).zip(hits) {
        state.on_ground = hit.is_some();
        let Some(hit) = hit else {
            state.pressed_m = 0.0;
            *anchor = None;
            continue;
        };
        let foot = pose.point_out(leg.hip_m) - up * hit.distance_m;
        let pressed_m = leg.length_m * state.out - hit.distance_m;
        state.pressed_m = pressed_m.min(leg.travel_m);
        let velocity = now.velocity_at(foot);
        let mass = |dir: DVec3| weight.mass_at(foot, dir) / standing;

        let along = axial_force(leg, pressed_m, velocity.dot(up), mass(up), dt_s);
        // The strut pushes along the ship's up, the hold along the ground; friction limits what
        // both together ask of the ground sideways.
        let press = along * up.dot(hit.normal);
        let side = along * up - press * hit.normal;
        let held = anchor.unwrap_or(foot);
        let flat = |v: DVec3| v - hit.normal * v.dot(hit.normal);
        let (a, b) = hit.normal.any_orthonormal_pair();
        let angle_rate = HOLD_ANGLE_PER_STEP / dt_s;
        let share = mass(a).min(mass(b));
        let spring = share * angle_rate * angle_rate;
        let damping = 2.0 * HOLD_DAMPING_RATIO * share * angle_rate;
        let hold = flat(held - foot) * spring - flat(velocity) * damping;
        let wanted = side + hold;
        let given = wanted.clamp_length_max(leg.friction * press);
        *anchor = Some(if given == wanted {
            held
        } else {
            // The foot slips: the anchor trails it at the distance the friction can hold.
            foot + (given - side).clamp_length_max(leg.friction * press) / spring
        });
        load.push(hit.normal * press + given, foot, weight);
        under = Some(hit.normal);
    }
    under
}

/// Force of the strut along itself, never a pull. `mass_kg` is what the foot has to stop.
fn axial_force(leg: &Leg, pressed_m: f64, speed_out_m_s: f64, mass_kg: f64, dt_s: f64) -> f64 {
    let damping = leg.damping_n_s_m.min(MAX_DAMPED_SHARE * mass_kg / dt_s);
    let spring = leg.spring_n_m * pressed_m.min(leg.travel_m) - damping * speed_out_m_s;
    let past_m = pressed_m - leg.travel_m;
    let stop = if past_m > 0.0 {
        let out_m_s = (STOP_SHARE_PER_STEP * past_m / dt_s).min(STOP_SPEED_M_S);
        mass_kg * (out_m_s - speed_out_m_s) / dt_s
    } else {
        0.0
    };
    spring.max(stop).clamp(0.0, mass_kg * MAX_CHANGE_M_S / dt_s)
}
