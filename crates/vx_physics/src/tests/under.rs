//! Ground beside an edge: what is under the bow, the tail and the sides of a ship that sinks.

use super::ahead::meets;
use super::pilot::*;
use super::rescue::{Slope, clearance};
use super::*;
use crate::FlightMode;

/// Sinks with the key down held and nothing else. The ship ends on its feet, or in the air and
/// says that it cannot land, and never hangs on its hull.
fn sinks(what: &str, desc: &ShipDesc, told: Slope, height_m: f64) -> Option<String> {
    let site = Site { told, ..planet() };
    let mut pilot = Pilot::aboard(desc.clone(), site, site.above(height_m));
    // Fine enough for edges a hull hangs on.
    site.lay_cells(&mut pilot.physics, 0.5, (-2, 2), (-2, 2));
    pilot.fly(5.0, |_| {});
    let hit = meets(&mut pilot, 60.0, |c| c.up = -1.0);
    let state = pilot.state();
    let tilt = state.pose.dir_out(DVec3::Y).dot(site.up());
    println!(
        "{what}: {hit:?}, touch {:.2} m/s, too steep {}, {:?}, clear by {:.1} m",
        state.touchdown_m_s,
        state.too_steep,
        state.mode,
        clearance(&pilot)
    );
    let hangs = state.hull_on_ground || tilt < 0.9 || state.velocity_m_s.length() > 0.1;
    let ends = state.too_steep || state.mode == FlightMode::Landed;
    (hit.is_some() || hangs || !ends).then(|| format!("{what}: {hit:?}, hangs {hangs}"))
}

/// Sinks over each of the grounds and tells all that went wrong.
fn all_sink(ship: &str, desc: &ShipDesc, height_m: f64, grounds: &[(&str, Slope)]) -> Vec<String> {
    grounds
        .iter()
        .filter_map(|(ground, told)| sinks(&format!("{ship}, {ground}"), desc, *told, height_m))
        .collect()
}

#[test]
fn a_corner_over_an_oblique_wall_is_seen_in_a_descent() {
    // Walls of 85 degrees, 45 degrees off the bow, so near that a corner sinks onto them.
    let mut wrong = all_sink(
        "hauler",
        &hauler(),
        180.0,
        &[
            ("1.2 m", |x, z| {
                (11.43 * ((x - z) * 0.707 - 1.2)).clamp(0.0, 120.0)
            }),
            ("0.6 m", |x, z| {
                (11.43 * ((x - z) * 0.707 - 0.6)).clamp(0.0, 120.0)
            }),
            ("0.0 m", |x, z| {
                (11.43 * ((x - z) * 0.707 - 0.0)).clamp(0.0, 120.0)
            }),
            ("aft", |x, z| {
                (11.43 * ((x + z) * 0.707 - 11.0)).clamp(0.0, 120.0)
            }),
        ],
    );
    wrong.extend(all_sink(
        "box",
        &little_box(),
        150.0,
        &[
            ("3.5 m", |x, z| {
                (11.43 * ((x - z) * 0.707 - 3.5)).clamp(0.0, 90.0)
            }),
            ("3 m", |x, z| {
                (11.43 * ((x - z) * 0.707 - 3.0)).clamp(0.0, 90.0)
            }),
            ("aft", |x, z| {
                (11.43 * ((x + z) * 0.707 - 3.2)).clamp(0.0, 90.0)
            }),
        ],
    ));
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn the_lip_of_a_terrace_under_the_tail_is_seen_in_a_descent() {
    // The hull of the hauler reaches from 0 to 15.6 m, its feet from 3 to 12.4 m; the box is 6 m
    // long and stands on feet 5 m apart.
    let mut wrong = all_sink(
        "hauler",
        &hauler(),
        60.0,
        &[
            ("tail 0.8 m", |_, z| (11.43 * (z - 14.8)).clamp(0.0, 12.0)),
            ("tail 2 m", |_, z| (11.43 * (z - 13.6)).clamp(0.0, 12.0)),
            ("bow 2 m", |_, z| (11.43 * (2.0 - z)).clamp(0.0, 12.0)),
            ("side 1 m", |x, _| (11.43 * (x - 4.0)).clamp(0.0, 12.0)),
        ],
    );
    wrong.extend(all_sink(
        "box",
        &little_box(),
        50.0,
        &[
            ("tail 0.3 m", |_, z| (11.43 * (z - 2.7)).clamp(0.0, 12.0)),
            ("side 0.4 m", |x, _| (11.43 * (x - 2.1)).clamp(0.0, 12.0)),
        ],
    ));
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn the_foot_of_a_wall_under_the_bow_is_seen_in_a_descent() {
    let mut wrong = all_sink(
        "hauler",
        &hauler(),
        100.0,
        &[
            ("65 degrees, 1 m", |_, z| {
                (2.145 * (1.0 - z)).clamp(0.0, 60.0)
            }),
            ("65 degrees, 2.5 m", |_, z| {
                (2.145 * (2.5 - z)).clamp(0.0, 60.0)
            }),
            ("75 degrees, 1 m", |_, z| {
                (3.732 * (1.0 - z)).clamp(0.0, 60.0)
            }),
            ("75 degrees, 2.5 m", |_, z| {
                (3.732 * (2.5 - z)).clamp(0.0, 60.0)
            }),
        ],
    );
    wrong.extend(all_sink(
        "box",
        &little_box(),
        90.0,
        &[
            ("65 degrees", |_, z| (2.145 * (-2.4 - z)).clamp(0.0, 60.0)),
            ("75 degrees", |_, z| (3.732 * (-2.4 - z)).clamp(0.0, 60.0)),
            ("75 degrees, 1 m", |_, z| {
                (3.732 * (-2.0 - z)).clamp(0.0, 60.0)
            }),
        ],
    ));
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Where no patch of ground is laid yet, the told heights show the edge.
#[test]
fn an_edge_is_seen_before_its_ground_is_there() {
    let told: Slope = |_, z| (11.43 * (z - 13.6)).clamp(0.0, 12.0);
    let site = Site { told, ..planet() };
    let mut pilot = Pilot::aboard(hauler(), site, site.above(60.0));
    pilot.fly(5.0, |_| {});
    pilot.fly(30.0, |c| c.up = -1.0);
    let clear_m = clearance(&pilot);
    println!("clear by {clear_m:.1} m");
    assert!(pilot.state().too_steep && clear_m > 2.0);
}

/// The feet meet such ground before the hull, so what is under the hull changes nothing.
#[test]
fn a_landing_on_level_ground_and_gentle_slopes_is_not_disturbed() {
    let grounds: [(&str, Slope); 7] = [
        ("level", |_, _| 0.0),
        ("up 5", |_, z| -0.0875 * z),
        ("up 9", |_, z| -0.1584 * z),
        ("up 13", |_, z| -0.2309 * z),
        ("down 13", |_, z| 0.2309 * z),
        ("across 9", |x, _| 0.1584 * x),
        ("across 13", |x, _| 0.2309 * x),
    ];
    for (name, desc) in both() {
        for (ground, told) in grounds {
            let site = Site { told, ..planet() };
            let mut pilot = Pilot::aboard(desc.clone(), site, site.above(40.0));
            site.lay_area(&mut pilot.physics, (-1, 1), (-1, 1));
            pilot.fly(5.0, |_| {});
            let down = pilot.fly_until(60.0, |c| c.up = -1.0, |s| s.touchdowns > 0);
            let seconds = down.seconds();
            pilot.fly_until(30.0, |c| c.up = -1.0, |s| s.asleep);
            let state = pilot.state();
            println!(
                "{name} {ground}: down after {seconds:.3} s at {:.4} m/s",
                state.touchdown_m_s
            );
            assert!(state.asleep && !state.too_steep && !state.hull_on_ground);
            assert!(state.touchdown_m_s < 0.7 && state.touchdowns == 1);
        }
    }
}
