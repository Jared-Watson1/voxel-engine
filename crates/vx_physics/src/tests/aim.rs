//! The calm law with a direction to steer for (D109).

use super::pilot::*;
use super::*;
use crate::aim::{steer, turn_rate};
use crate::{Controls, FlightMode};

/// A direction in the site's axes: `heading` to starboard of the start and `pitch` over the horizon.
fn towards(site: &Site, heading_deg: f64, pitch_rad: f64) -> Option<DVec3> {
    let (sin, cos) = heading_deg.to_radians().sin_cos();
    let (high, flat) = pitch_rad.sin_cos();
    Some(site.pose.dir_out(DVec3::new(sin * flat, high, -cos * flat)))
}

/// The freighter with the lean of the game, `height_m` up at `speed_m_s` with the keys let go.
fn cruising(height_m: f64, speed_m_s: f64) -> Pilot {
    let mut desc = hauler();
    desc.handling.lean_rad = 0.6;
    let mut pilot = Pilot::hovering(desc, planet(), height_m);
    pilot.fly_until(
        60.0,
        |c| c.ahead = 1.0,
        |s| s.velocity_m_s.length() >= speed_m_s,
    );
    pilot.fly(5.0, |c| c.aim = towards(&planet(), 0.0, 0.0));
    pilot
}

/// Height of the nose over the horizon.
fn nose_rad(pilot: &Pilot) -> f64 {
    let nose = pilot.state().pose.dir_out(DVec3::NEG_Z);
    nose.dot(pilot.site.up()).asin()
}

#[test]
fn steer_ignores_what_is_no_direction() {
    let (bow, up) = (DVec3::NEG_Z, DVec3::Y);
    for aim in [
        None,
        Some(DVec3::NAN),
        Some(DVec3::new(0.0, f64::INFINITY, -1.0)),
        Some(DVec3::ZERO),
        Some(DVec3::Y),
        Some(DVec3::new(0.04, 1.0, 0.0)),
        Some(DVec3::new(0.0, -1.0, -0.04)),
    ] {
        assert!(steer(aim, bow, up).is_none(), "{aim:?}");
    }
    // Port is above 0, and how long the direction is does not matter.
    let found = steer(Some(DVec3::new(-3.0, 0.0, 0.0)), bow, up).unwrap();
    assert_near(
        "off to port",
        found.off_rad,
        std::f64::consts::FRAC_PI_2,
        1.0e-9,
    );
    let found = steer(Some(DVec3::new(0.0, -1.0, -1.0)), bow, up).unwrap();
    assert_near("ahead", found.off_rad, 0.0, 1.0e-9);
    assert_near(
        "down",
        found.pitch_rad,
        -std::f64::consts::FRAC_PI_4,
        1.0e-9,
    );
}

#[test]
fn turn_rate_ends_without_a_swing_past() {
    for side in [1.0, -1.0] {
        let (mut off, mut rate, mut past) = (3.0 * side, 0.0_f64, 0.0_f64);
        for _ in 0..(30.0 / DT_S) as usize {
            let step = 0.3 * DT_S;
            rate += (turn_rate(off, 0.5, 0.3) - rate).clamp(-step, step);
            off -= rate * DT_S;
            past = past.max(-off * side);
        }
        assert!(past < 0.01, "{past}");
        assert!(off.abs() < 0.01, "{off}");
    }
    assert_eq!(turn_rate(0.0, 0.5, 0.3), 0.0);
}

#[test]
fn the_ship_comes_round_to_the_aim() {
    let mut pilot = cruising(300.0, 60.0);
    let start = pilot.fly(DT_S, |_| {}).last().clone();
    let site = pilot.site;
    let track = pilot.fly(20.0, |c| c.aim = towards(&site, 90.0, 0.0));
    track.report("hauler: 90 degrees to the aim");
    assert_near("heading, degrees", track.last().heading_deg, 90.0, 2.0);
    let on = pilot.fly(10.0, |c| c.aim = towards(&site, 90.0, 0.0));
    let past = track
        .most(|s| s.heading_deg)
        .max(on.most(|s| s.heading_deg))
        - 90.0;
    println!("past by {past:.2} degrees");
    assert!(past < 5.0);
    let off = |t: &Track| t.most(|s| (s.at.y - start.at.y).abs());
    assert!(off(&track).max(off(&on)) < 5.0);
}

#[test]
fn an_aim_behind_turns_one_way() {
    for behind in [180.0, 179.0, -179.0] {
        let mut pilot = cruising(300.0, 60.0);
        let site = pilot.site;
        let mut side = 0.0;
        let track = pilot.fly(60.0, |c| c.aim = towards(&site, behind, 0.0));
        track.report("hauler: a half turn");
        for w in track.0.windows(2) {
            let change = (w[1].heading_deg - w[0].heading_deg + 540.0).rem_euclid(360.0) - 180.0;
            let left = (behind - w[1].heading_deg + 540.0).rem_euclid(360.0) - 180.0;
            if left.abs() < 5.0 {
                break;
            }
            if change.abs() > 1.0e-4 {
                assert!(side == 0.0 || side == change.signum(), "turned back");
                side = change.signum();
            }
        }
        let left = (behind - track.last().heading_deg + 540.0).rem_euclid(360.0) - 180.0;
        assert!(left.abs() < 2.0, "{left}");
        assert!(track.most(|s| s.tilt_deg) < 45.0);
    }
}

/// With the keys ahead and boost held the ship first slows to where it turns well.
#[test]
fn a_ship_that_is_to_speed_up_comes_round_first() {
    let mut desc = hauler();
    desc.handling.lean_rad = 0.6;
    let mut pilot = Pilot::hovering(desc, planet(), 600.0);
    let site = pilot.site;
    let keys = |c: &mut Controls| (c.ahead, c.boost) = (1.0, true);
    pilot.fly_until(120.0, keys, |s| s.velocity_m_s.length() >= 170.0);
    let from = pilot.fly(DT_S, |_| {}).last().at.y;
    let fast = pilot.state().velocity_m_s.length();
    let track = pilot.fly(55.0, |c| {
        keys(c);
        c.aim = towards(&site, 180.0, 0.0);
    });
    track.report("hauler: a half turn with W and Shift");
    let left = (track.last().heading_deg + 540.0).rem_euclid(360.0) - 180.0;
    let left = 180.0 - left.abs();
    assert!(
        fast >= 169.0 && left < 5.0,
        "from {fast:.0} m/s, {left} left"
    );
    assert!(track.most(|s| (s.at.y - from).abs()) < 30.0);
    // And a small correction costs no speed.
    let (speed, end) = (|s: &Sample| s.velocity.length(), 200.0_f64);
    pilot.fly(60.0, |c| {
        keys(c);
        c.aim = towards(&site, 180.0, 0.0);
    });
    let track = pilot.fly(10.0, |c| {
        keys(c);
        c.aim = towards(&site, end, 0.0);
    });
    let least = -track.most(|s| -speed(s));
    assert!(least > 0.9 * speed(&track.0[0]), "{least}");
}

#[test]
fn looking_up_climbs_and_down_dives() {
    for pitch in [0.3, -0.3] {
        let mut pilot = cruising(400.0, 60.0);
        let site = pilot.site;
        let track = pilot.fly(10.0, |c| c.aim = towards(&site, 0.0, pitch));
        let expected = 60.0 * f64::sin(pitch);
        let climb = track.last().velocity.y;
        assert_near("climb, m/s", climb, expected, 0.2 * expected.abs());
    }
}

#[test]
fn a_level_aim_holds_the_height() {
    for pitch in [0.04, -0.04] {
        let mut pilot = cruising(300.0, 60.0);
        let site = pilot.site;
        let track = pilot.fly(20.0, |c| c.aim = towards(&site, 0.0, pitch));
        let from = track.0[0].at.y;
        assert!(track.most(|s| (s.at.y - from).abs()) < 2.0);
    }
}

#[test]
fn space_and_c_win_over_the_pitch() {
    let mut pilot = cruising(400.0, 60.0);
    let site = pilot.site;
    let track = pilot.fly(5.0, |c| {
        c.up = -1.0;
        c.aim = towards(&site, 0.0, 0.3);
    });
    assert!(
        track.last().velocity.y < -10.0,
        "{}",
        track.last().velocity.y
    );
}

#[test]
fn standing_still_the_pitch_does_nothing() {
    let mut pilot = Pilot::hovering(hauler(), planet(), 300.0);
    let site = pilot.site;
    let track = pilot.fly(20.0, |c| c.aim = towards(&site, 0.0, -0.5));
    let from = track.0[0].at.y;
    assert!(track.most(|s| (s.at.y - from).abs()) < 1.0);
}

#[test]
fn the_nose_shows_the_climb() {
    let mut pilot = cruising(300.0, 60.0);
    let site = pilot.site;
    pilot.fly(8.0, |c| c.aim = towards(&site, 0.0, 0.3));
    let nose = nose_rad(&pilot);
    println!("nose {nose:.3} rad over the horizon");
    assert!((0.1..0.35).contains(&nose));
}

#[test]
fn a_dive_at_the_ground_ends_over_it() {
    for ahead in [0.0, 1.0] {
        let mut pilot = cruising(400.0, 85.0);
        let site = pilot.site;
        site.lay_wide(&mut pilot.physics);
        let track = pilot.fly(60.0, |c| {
            c.ahead = ahead;
            c.aim = towards(&site, 0.0, -0.6);
        });
        let state = pilot.state();
        println!(
            "lowest {:.1} m, {} touch downs at {:.2} m/s",
            track.least(|s| s.at.y),
            state.touchdowns,
            state.touchdown_m_s
        );
        assert!(track.least(|s| s.at.y) < 200.0, "never dived");
        assert!(state.touchdowns == 0 || state.touchdown_m_s < 4.0);
        assert!(!state.hull_on_ground);
    }
}

#[test]
fn a_direction_that_is_none_leaves_the_flight_as_it_was() {
    let fly = |aim: Option<DVec3>| {
        let mut pilot = Pilot::hovering(hauler(), planet(), 300.0);
        pilot.fly(10.0, |c| {
            c.ahead = 1.0;
            c.turn = 0.3;
            c.aim = aim;
        });
        assert_eq!(pilot.state().mode, FlightMode::Cruise);
        pilot.state().clone()
    };
    let straight_up = planet().up();
    let without = fly(None);
    assert_eq!(without, fly(Some(DVec3::NAN)));
    assert_eq!(without, fly(Some(straight_up)));
}

#[test]
fn two_steered_flights_give_equal_bits() {
    let fly = || {
        let mut pilot = cruising(300.0, 60.0);
        let site = pilot.site;
        pilot.fly(6.0, |c| c.aim = towards(&site, 130.0, 0.2));
        pilot.fly(6.0, |c: &mut Controls| c.aim = towards(&site, -20.0, -0.4));
        pilot.state().clone()
    };
    assert_eq!(fly(), fly());
}
