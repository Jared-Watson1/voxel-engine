//! Flight by hand without boost gathers speed calmly (D111).

use super::fast::{Flown, Moment, freighter, keys, valley};
use super::*;
use crate::{Controls, FlightMode};

fn over(height_m: f64, speed_m_s: f64) -> Flown {
    let (up, ahead) = valley();
    let pose = Turning::at(up, height_m, ahead);
    let bow = pose.dir_out(DVec3::NEG_Z);
    let mut desc = freighter();
    desc.handling.by_hand.easy_accel_m_s2 = 15.0;
    desc.handling.by_hand.easy_m_s = 250.0;
    Flown::new("freighter", desc, pose, bow * speed_m_s)
}

fn boosted(held: Controls) -> Controls {
    Controls {
        boost: true,
        ..held
    }
}

/// Flies and returns the last moment with the greatest speed and the greatest gain and loss of it
/// over half a second.
fn fly(ship: &mut Flown, seconds: f64, held: Controls) -> (Moment, f64, f64, f64) {
    let every = (0.5 / DT_S).round() as usize;
    let mut before = ship.state().velocity_m_s.length();
    let (mut i, mut top, mut gain, mut loss) = (0, before, 0.0_f64, 0.0_f64);
    let end = ship.until(seconds, held, |_, now| {
        i += 1;
        top = top.max(now.speed);
        if i % every == 0 {
            let a = (now.speed - before) / 0.5;
            (gain, loss) = (gain.max(a), loss.max(-a));
            before = now.speed;
        }
        false
    });
    println!("at most {top:.1} m/s, {gain:.2} m/s2 faster, {loss:.2} slower");
    (end, top, gain, loss)
}

#[test]
fn without_boost_the_speed_stays_easy() {
    for held in [keys(1.0, 0.0), keys(0.0, 1.0), keys(1.0, 1.0)] {
        let mut ship = over(5000.0, 0.0);
        let (end, top, gain, _) = fly(&mut ship, 60.0, held);
        assert!(top <= 252.0 && gain <= 15.5, "{top} m/s, {gain} m/s2");
        assert!(end.speed > 235.0, "{} m/s", end.speed);
    }
}

#[test]
fn boost_gives_all_there_is() {
    for held in [keys(1.0, 0.0), keys(0.0, 1.0)] {
        let mut ship = over(5000.0, 0.0);
        let (_, top, gain, _) = fly(&mut ship, 60.0, boosted(held));
        assert!(top > 400.0 && gain > 20.0, "{top} m/s, {gain} m/s2");
    }
}

#[test]
fn letting_boost_go_slows_gently_to_easy() {
    let mut ship = over(10_000.0, 600.0);
    let (end, _, _, loss) = fly(&mut ship, 60.0, keys(1.0, 0.0));
    assert!(loss <= 15.5, "{loss} m/s2");
    assert!(end.speed <= 252.0 && end.speed > 240.0);
}

#[test]
fn speed_holds_when_all_keys_are_let_go() {
    let mut ship = over(10_000.0, 600.0);
    let (end, _, _, _) = fly(&mut ship, 20.0, Controls::default());
    assert_near("speed, m/s", end.speed, 600.0, 5.0);
}

#[test]
fn from_the_height_of_an_orbit_w_leads_to_it() {
    let mut ship = over(30_000.0, 250.0);
    let end = ship.until(200.0, keys(1.0, 0.0), |_, now| {
        now.mode == FlightMode::Orbit
    });
    assert_eq!(end.mode, FlightMode::Orbit);
}

#[test]
fn turns_and_brakes_are_not_easy() {
    let mut ship = over(6000.0, 250.0);
    let (end, _, _, loss) = fly(&mut ship, 30.0, keys(-1.0, 0.0));
    assert!(loss > 15.0, "{loss} m/s2");
    assert!(end.speed < 10.0);
}
