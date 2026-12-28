//! The flight computer flown by script.

use super::pilot::*;
use super::*;
use crate::{Controls, FlightMode};

#[test]
fn a_lift_off_ends_in_a_steady_hover() {
    for (name, desc) in both() {
        let site = planet();
        let mut pilot = Pilot::aboard(desc, site, site.above(0.5));
        site.lay(&mut pilot.physics, |_, _| 0.0);
        let parked = pilot.fly(4.0, |_| {});
        assert_eq!(parked.last().mode, FlightMode::Landed);
        assert!(pilot.state().asleep);
        let start = parked.last().at.y;
        let rise = pilot.fly(1.0, |c| c.up = 1.0);
        rise.report(&format!("{name}: space for 1 s"));
        let rise = pilot.fly(14.0, |_| {});
        rise.report(&format!("{name}: rise to 5 m"));
        assert_near("height reached, m", rise.last().at.y - start, 5.0, 0.3);
        let over = rise.most(|s| s.at.y) - rise.last().at.y;
        println!("overshoot {over:.3} m");
        let hover = pilot.fly(30.0, |_| {});
        hover.report(&format!("{name}: hover"));
        let first = &hover.0[0];
        let off = hover.most(|s| (s.at - first.at).length());
        let turned = hover.most(|s| (s.heading_deg - first.heading_deg).abs());
        println!(
            "{name}: off {off:.4} m, tilt {:.3}, turned {turned:.3} degrees",
            hover.most(|s| s.tilt_deg)
        );
        assert!(off < 0.2 && turned < 0.5 && hover.most(|s| s.tilt_deg) < 0.5);
        // How often a thrust turns from rising to falling or back, by more than a hundredth of
        // a percent.
        for i in 0..first.thrusts.len() {
            let mut turns = 0;
            let (mut low, mut high, mut rising) = (first.thrusts[i], first.thrusts[i], None);
            for s in &hover.0 {
                let now = s.thrusts[i];
                (low, high) = (low.min(now), high.max(now));
                if now < high - 1.0e-4 && rising != Some(false) {
                    (rising, low, turns) = (Some(false), now, turns + 1);
                } else if now > low + 1.0e-4 && rising != Some(true) {
                    (rising, high, turns) = (Some(true), now, turns + 1);
                }
            }
            let span = hover.most(|s| s.thrusts[i]) - hover.least(|s| s.thrusts[i]);
            println!("{name}: thruster {i} turns {turns} times in 30 s, within {span:.6}");
            assert!(turns < 120);
        }
    }
}

#[test]
fn a_dash_ends_without_a_swing_back() {
    for (name, desc) in both() {
        let cruise = desc.handling.cruise_m_s;
        let mut pilot = Pilot::hovering(desc, planet(), 400.0);
        let dash = pilot.fly_until(
            60.0,
            |c| c.ahead = 1.0,
            |s| s.velocity_m_s.length() > 0.99 * cruise,
        );
        dash.report(&format!("{name}: to {cruise} m/s"));
        assert!(dash.seconds() < 40.0);
        let hold = pilot.fly(10.0, |_| {});
        hold.report(&format!("{name}: cruise released"));
        assert_near("speed held, m/s", level_speed(hold.last()), cruise, 2.0);
        assert_near("height held, m", hold.last().at.y, dash.0[0].at.y, 1.0);
        let from = hold.last().at;
        let stop = pilot.fly_until(60.0, |c| c.ahead = -1.0, |s| s.velocity_m_s.length() < 1.0);
        let end = pilot.fly(15.0, |_| {});
        stop.report(&format!("{name}: stop"));
        end.report(&format!("{name}: stand"));
        let way = (stop.last().at - from).length();
        let far = stop
            .0
            .iter()
            .chain(&end.0)
            .map(|s| from.z - s.at.z)
            .fold(0.0, f64::max);
        let back = far - (from.z - end.last().at.z);
        println!(
            "{name}: stopped in {way:.0} m, swing back {back:.2} m, speed at last {:.3}",
            level_speed(end.last())
        );
        assert!(way < 1200.0 && back < 5.0);
        assert!(level_speed(end.last()) < 0.1);
    }
}

#[test]
fn a_turn_keeps_the_height() {
    // The turn ends with the key let go early by the angle it takes to run out.
    for (name, desc, speed, height, early) in [
        ("hauler", hauler(), 25.0, 100.0, 8.0),
        ("hauler", hauler(), 90.0, 400.0, 3.0),
        ("box", little_box(), 0.0, 50.0, 34.0),
        ("box", little_box(), 15.0, 50.0, 10.0),
    ] {
        let mut pilot = Pilot::hovering(desc, planet(), height);
        let on = if speed > 0.0 { 1.0 } else { 0.0 };
        pilot.fly(35.0, |c| c.ahead = on);
        let ahead = if speed > 80.0 { 0.0 } else { on };
        let before = pilot.fly(5.0, |c| c.ahead = ahead).last().clone();
        assert_near(
            "speed before the turn, m/s",
            level_speed(&before),
            speed,
            1.5,
        );
        let nose = pilot.site.pose.orientation;
        let turn = pilot.fly_until(
            60.0,
            |c| {
                c.ahead = ahead;
                c.turn = 1.0;
            },
            |s| {
                let nose = nose.inverse() * s.pose.dir_out(DVec3::NEG_Z);
                nose.x.atan2(-nose.z).to_degrees() > 90.0 - early
            },
        );
        turn.report(&format!("{name}: 90 degrees at {speed} m/s"));
        let after = pilot.fly(8.0, |c| c.ahead = ahead);
        after.report(&format!("{name}: out of the turn"));
        let low = turn.least(|s| s.at.y).min(after.least(|s| s.at.y));
        let high = turn.most(|s| s.at.y).max(after.most(|s| s.at.y));
        println!(
            "{name}: height {:.2} to {:.2} m, heading {:.1}, speed {:.2}",
            low - before.at.y,
            high - before.at.y,
            after.last().heading_deg,
            level_speed(after.last())
        );
        assert!(before.at.y - low < 2.0 && high - before.at.y < 2.0);
        assert!((after.last().heading_deg - 90.0).abs() < 5.0);
        let still = pilot.fly(3.0, |c| c.ahead = ahead);
        let drift = still.last().heading_deg - after.last().heading_deg;
        assert_near("heading held, degrees", drift, 0.0, 0.5);
        assert_near(
            "speed after the turn, m/s",
            level_speed(still.last()),
            speed,
            1.5,
        );
    }
}

/// Descends with C held from `height_m` over the ground given, which the ship is told as `told`,
/// until it sleeps, and returns the pilot and the way down.
fn land(
    name: &str,
    desc: ShipDesc,
    site: Site,
    ground: impl Fn(f64, f64) -> f64,
    height_m: f64,
    cargo_kg: f64,
) -> (Pilot, Track) {
    let mut pilot = Pilot::aboard(desc, site, site.above(height_m));
    site.lay(&mut pilot.physics, ground);
    let fuel = pilot.state().fuel_kg;
    pilot.physics.load(pilot.id, fuel, cargo_kg);
    pilot.fly(6.0, |_| {});
    let down = pilot.fly_until(120.0, |c| c.up = -1.0, |s| s.touchdowns > 0);
    down.report(&format!("{name}: down from {height_m} m"));
    let rest = pilot.fly_until(20.0, |c| c.up = -1.0, |s| s.asleep);
    rest.report(&format!("{name}: settle"));
    let state = pilot.state();
    println!(
        "{name}: touch {:.3} m/s, asleep after {:.1} s {}, tilt {:.2}, mode {:?}",
        state.touchdown_m_s,
        rest.seconds(),
        state.asleep,
        rest.last().tilt_deg,
        state.mode
    );
    assert!(state.asleep && rest.seconds() < 10.0, "{state:?}");
    assert_eq!(state.mode, FlightMode::Landed);
    assert!(state.touchdown_m_s < 1.2);
    assert_eq!(state.touchdowns, 1);
    (pilot, down)
}

#[test]
fn a_held_descent_lands_softly() {
    for (name, desc) in both() {
        // 10 degrees up to the nose, and across.
        let slope = 10.0_f64.to_radians().tan();
        land(name, desc.clone(), planet(), |_, _| 0.0, 60.0, 0.0);
        land(name, desc.clone(), planet(), |_, z| -slope * z, 30.0, 0.0);
        land(name, desc.clone(), planet(), |x, _| slope * x, 30.0, 0.0);
        // The ground the ship is told of is wrong by more than a metre either way.
        for told in [(|_, _| 1.5) as fn(f64, f64) -> f64, |_, _| -1.5] {
            let site = Site { told, ..planet() };
            land(name, desc.clone(), site, |_, _| 0.0, 60.0, 0.0);
        }
    }
    land(
        "full hauler",
        hauler(),
        planet(),
        |_, _| 0.0,
        60.0,
        12_000.0,
    );
}

#[test]
fn it_lands_on_water_and_lifts_off_again() {
    for (name, desc) in both() {
        let site = Site {
            water_m: Some(0.0),
            told: |_, _| -30.0,
            ..planet()
        };
        let mut pilot = Pilot::aboard(desc, site, site.above(40.0));
        pilot.fly(6.0, |_| {});
        let down = pilot.fly_until(60.0, |c| c.up = -1.0, |s| s.asleep);
        down.report(&format!("{name}: down to the water, to sleep"));
        let state = pilot.state();
        println!(
            "{name}: touch {:.3} m/s, afloat {:.3}",
            state.touchdown_m_s, state.afloat
        );
        assert!(state.asleep && state.afloat > 0.01 && state.touchdown_m_s < 1.2);
        assert_eq!(state.mode, FlightMode::Landed);
        let low = down.last().at.y;
        pilot.fly(1.0, |c| c.up = 1.0);
        let up = pilot.fly(15.0, |_| {});
        up.report(&format!("{name}: up from the water"));
        assert_near(
            "height over the water line, m",
            up.last().at.y - low,
            5.0,
            0.4,
        );
    }
}

#[test]
fn a_full_ship_hovers_and_keeps_its_height_in_a_dash() {
    let mut pilot = Pilot::aboard(hauler(), planet(), planet().above(100.0));
    pilot.physics.load(pilot.id, 10_000.0, 12_000.0);
    assert_eq!(pilot.state().mass_kg, 50_400.0);
    let before = pilot.fly(8.0, |_| {}).last().at.y;
    let dash = pilot.fly(15.0, |c| c.ahead = 1.0);
    dash.report("full hauler: 15 s ahead");
    let stop = pilot.fly(20.0, |_| {});
    stop.report("full hauler: stop");
    for track in [&dash, &stop] {
        assert!(track.most(|s| (s.at.y - before).abs()) < 1.0);
    }
    assert!(level_speed(dash.last()) > 20.0 && level_speed(stop.last()) < 0.1);
}

#[test]
fn a_weak_engine_does_not_flip_it() {
    for (name, desc) in both() {
        let mut pilot = Pilot::hovering(desc, planet(), 100.0);
        let before = pilot.fly(0.1, |_| {}).last().at;
        pilot.physics.limit_thruster(pilot.id, 1, 0.5);
        let after = pilot.fly(15.0, |_| {});
        after.report(&format!("{name}: engine 1 falls to half"));
        let off = after.most(|s| (s.at - before).length());
        println!(
            "{name}: off {off:.2} m, at last {:.2} m",
            (after.last().at - before).length()
        );
        assert!(after.most(|s| s.tilt_deg) < 10.0 && off < 3.0);
        let turn = pilot.fly(10.0, |c| {
            c.ahead = 1.0;
            c.turn = 1.0;
        });
        turn.report(&format!("{name}: and flies a turn with it"));
        assert!(turn.most(|s| s.tilt_deg) < 35.0);
        assert!(turn.most(|s| (s.at.y - before.y).abs()) < 5.0);
    }
}

#[test]
fn a_push_is_taken_back_without_a_key() {
    for (name, desc) in both() {
        let mut pilot = Pilot::hovering(desc, planet(), 60.0);
        let before = pilot.fly(0.1, |_| {}).last().clone();
        let mass = pilot.state().mass_kg;
        let centre = pilot.state().centre_of_mass_m;
        let at = (pilot.state().pose).point_out(centre + DVec3::new(0.0, 0.3, 0.5));
        let push = pilot.site.pose.dir_out(DVec3::new(8.0, -3.0, 2.0)) * mass;
        pilot.physics.push(pilot.id, push, at);
        let after = pilot.fly(25.0, |_| {});
        after.report(&format!("{name}: pushed at 8.8 m/s"));
        let last = after.last();
        println!(
            "{name}: comes to rest {:.1} m away, {:.2} m lower at most, speed {:.4}",
            (last.at - before.at).length(),
            before.at.y - after.least(|s| s.at.y),
            last.velocity.length()
        );
        assert!(last.velocity.length() < 0.05 && last.tilt_deg < 0.5);
    }
}

#[test]
fn a_slope_ahead_is_climbed_or_kept_away_from() {
    // 40 degrees from 1,500 m ahead on, and a wall of 70 degrees.
    type Slope = fn(f64, f64) -> f64;
    let cases: [(&str, Slope); 2] = [
        ("40 degrees", |_, z| 0.8391 * (-z - 1500.0).max(0.0)),
        ("70 degrees", |_, z| 2.7475 * (-z - 1500.0).max(0.0)),
    ];
    for (name, desc, height) in [
        ("hauler", hauler(), 230.0),
        ("hauler", hauler(), 30.0),
        ("box", little_box(), 60.0),
    ] {
        for (slope, told) in cases {
            let site = Site { told, ..planet() };
            let mut pilot = Pilot::hovering(desc.clone(), site, height);
            // Starts at full speed.
            let speed = if height > 200.0 {
                90.0
            } else {
                25.0_f64.min(desc.handling.hover_m_s)
            };
            let state = pilot.state().clone();
            let ahead = site.pose.dir_out(DVec3::NEG_Z);
            let pose = state.pose;
            pilot.physics.place(pilot.id, pose, ahead * speed);
            pilot.fly(2.0, |c| c.ahead = 1.0);
            let way = pilot.fly(150.0, |c| c.ahead = 1.0);
            way.report(&format!("{name}: {speed} m/s at a slope of {slope}"));
            // The hull within its half diagonal of the ground, beside the slope.
            let clear = way.least(|s| s.at.y - told(s.at.x, s.at.z));
            let last = way.last();
            println!(
                "{name}: clear by {clear:.1} m, at last {:.0} m ahead, {:.0} m up, {:.1} m/s",
                -last.at.z,
                last.at.y,
                last.velocity.length()
            );
            assert!(clear > 3.0);
            assert_eq!(pilot.state().touchdowns, 0);
        }
    }
}

#[test]
fn the_axes_are_shares_with_the_computer_off() {
    let mut pilot = Pilot::hovering(hauler(), planet(), 300.0);
    let share = pilot.state().mass_kg * G / (4.0 * 185_000.0);
    let hang = pilot.fly(5.0, |c| {
        c.computer = false;
        c.up = share;
    });
    assert_eq!(hang.last().mode, FlightMode::Manual);
    assert!(hang.last().velocity.length() < 0.5);
    // Half a turn axis for 1 s, and the turn dies out when it is let go (D109).
    let set = |c: &mut Controls| {
        c.computer = false;
        c.up = share;
    };
    pilot.fly(1.0, |c| {
        set(c);
        c.turn = 0.5;
    });
    let turning = pilot.state().spin_rad_s.length();
    // 0.3 rad/s2 for 1 s, against the damping of the air over the moment of inertia.
    // The fuel sits at the centre of mass and adds none. The engines answer late.
    let inertia = 28_400.0 * (3.0 * 3.0 + 7.5 * 7.5) / 3.0;
    let fade: f64 = 2.0e5 * (1.2 / 1.225) / inertia;
    let expected = 0.3 * (1.0 - (-fade).exp()) / fade;
    assert_near(
        "turn after 1 s of half the axis, rad/s",
        turning,
        expected,
        0.05,
    );
    pilot.fly(4.0, set);
    let later = pilot.state().spin_rad_s.length();
    println!("turn 4 s later {later:.4} rad/s");
    assert!(later < 0.02);
    // The computer catches what the hand left.
    let caught = pilot.fly(15.0, |_| {});
    caught.report("hauler: computer on again");
    assert!(caught.last().velocity.length() < 0.1 && caught.last().tilt_deg < 0.5);
}

#[test]
fn legs_stay_in_at_speed_whatever_the_lever_says() {
    let mut pilot = Pilot::hovering(hauler(), planet(), 400.0);
    assert!(pilot.state().legs.iter().all(|l| l.out == 1.0));
    pilot.fly(30.0, |c| c.ahead = 1.0);
    assert!(pilot.state().velocity_m_s.length() > 80.0);
    assert!(pilot.state().legs.iter().all(|l| l.out == 0.0));
    pilot.fly(30.0, |c| c.ahead = -1.0);
    assert!(pilot.state().legs.iter().all(|l| l.out == 1.0));
}

#[test]
fn nothing_jumps_where_hovering_becomes_cruising() {
    let mut pilot = Pilot::hovering(hauler(), planet(), 120.0);
    let up = pilot.fly(20.0, |c| {
        c.up = 0.5;
        c.ahead = 1.0;
    });
    up.report("hauler: climb through 200 m at speed");
    assert_eq!(up.0[0].mode, FlightMode::Hover);
    assert_eq!(up.last().mode, FlightMode::Cruise);
    let level = pilot.fly(10.0, |_| {});
    level.report("hauler: released above it");
    let down = pilot.fly(30.0, |c| c.up = -0.5);
    down.report("hauler: down through 200 m at speed");
    assert_eq!(down.last().mode, FlightMode::Hover);
    for track in [&up, &level, &down] {
        assert!(track.ride().1 < 6.0);
    }
}

#[test]
fn a_descent_at_speed_and_a_fall_end_softly() {
    for (name, desc) in both() {
        // Down and ahead held together.
        let mut pilot = Pilot::aboard(desc.clone(), planet(), planet().above(60.0));
        planet().lay_wide(&mut pilot.physics);
        pilot.fly(5.0, |_| {});
        let down = pilot.fly_until(
            60.0,
            |c| {
                c.up = -1.0;
                c.ahead = 1.0;
            },
            |s| s.touchdowns > 0,
        );
        down.report(&format!("{name}: down and ahead held to the ground"));
        println!("{name}: level {:.2} m/s", level_speed(down.last()));
        assert!(pilot.state().touchdown_m_s < 1.2 && level_speed(down.last()) < 3.0);
        // Engines start in a fall at 12 m/s.
        let mut pilot = Pilot::aboard(desc, planet(), planet().above(80.0));
        planet().lay_wide(&mut pilot.physics);
        pilot.fly_until(
            5.0,
            |c| c.engines = false,
            |s| s.velocity_m_s.length() > 12.0,
        );
        let caught = pilot.fly(15.0, |_| {});
        caught.report(&format!("{name}: engines on in a fall"));
        let left = caught.least(|s| s.at.y);
        println!("{name}: caught at {left:.1} m");
        assert!(left > 10.0 && caught.last().velocity.length() < 0.1);
    }
}

#[test]
fn a_beginner_who_lets_go_is_safe() {
    for (name, desc) in both() {
        for seed in 1..=12_u64 {
            let mut bits = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut key = |of: u64| {
                bits ^= bits << 13;
                bits ^= bits >> 7;
                bits ^= bits << 17;
                (bits >> 20) % of
            };
            // Every second run also plays with the switches: the computer, the engines, the legs.
            let switches = seed % 2 == 0;
            let site = planet();
            let height_m = if switches { 150.0 } else { 25.0 };
            let mut pilot = Pilot::aboard(desc.clone(), site, site.above(height_m));
            site.lay_wide(&mut pilot.physics);
            let (mut worst, mut hardest) = (0.0_f64, 0.0_f64);
            for i in 0..40 {
                let axes = [(); 6].map(|()| key(3) as f64 - 1.0);
                let [ahead, starboard, up, turn, pitch, roll] = axes;
                // Down more often than up, so that it plays about the ground.
                let up = (up - f64::from(i % 2)).max(-1.0);
                let by_hand = switches && key(5) == 0;
                let engines = !switches || key(8) != 0;
                let gear_down = !switches || key(2) == 0;
                let boost = key(2) == 0;
                let seconds = if by_hand || !engines { 0.7 } else { 1.5 };
                let track = pilot.fly(seconds, |c| {
                    *c = Controls {
                        engines,
                        computer: !by_hand,
                        gear_down,
                        ahead,
                        starboard,
                        up,
                        turn,
                        pitch,
                        roll,
                        boost,
                        aim: None,
                    };
                });
                worst = worst.max(track.most(|s| s.tilt_deg));
                hardest = hardest.max(pilot.state().touchdown_m_s);
            }
            pilot.fly(30.0, |_| {});
            let state = pilot.state();
            println!(
                "{name} {seed}: tilt {worst:.1}, {} touches at up to {hardest:.2} m/s, at last {:.4} m/s",
                state.touchdowns,
                state.velocity_m_s.length()
            );
            // By hand and without engines a ship may hit the ground, but not with the computer.
            assert!(switches || (worst < 40.0 && hardest < 1.5));
            // Above 200 m it cruises on level at its speed; below it stands or has landed.
            assert!(state.velocity_m_s.dot(site.up()).abs() < 0.1);
            assert!(state.mode == FlightMode::Cruise || state.velocity_m_s.length() < 0.1);
            assert!(state.pose.dir_out(DVec3::Y).dot(site.up()) > 0.99);
        }
    }
}

#[test]
fn two_flights_give_equal_bits_and_bad_axes_do_no_harm() {
    let fly = || {
        let mut pilot = Pilot::hovering(hauler(), planet(), 30.0);
        pilot.fly(4.0, |c| {
            c.ahead = 1.0;
            c.turn = -0.7;
        });
        pilot.fly(4.0, |c| {
            c.up = f64::NAN;
            c.ahead = f64::INFINITY;
        });
        let s = pilot.state();
        assert!(s.velocity_m_s.length() < 30.0);
        (
            s.pose.position_m.to_array().map(f64::to_bits),
            s.pose.orientation.to_array().map(f64::to_bits),
            s.velocity_m_s.to_array().map(f64::to_bits),
        )
    };
    assert_eq!(fly(), fly());
}

/// The time of a step in low flight, and with `$VX_FLIGHT_CSV` the course of a whole flight as a
/// table to look at.
#[test]
fn a_flight_from_ground_to_ground() {
    let site = planet();
    let mut pilot = Pilot::aboard(hauler(), site, site.above(0.5));
    site.lay_wide(&mut pilot.physics);
    let clock = std::time::Instant::now();
    let mut all = pilot.fly(3.0, |_| {}).0;
    all.extend(pilot.fly(1.0, |c| c.up = 1.0).0);
    all.extend(pilot.fly(9.0, |_| {}).0);
    all.extend(pilot.fly(4.0, |c| c.up = 1.0).0);
    all.extend(pilot.fly(12.0, |c| c.ahead = 1.0).0);
    all.extend(pilot.fly(6.0, |c| (c.ahead, c.turn) = (1.0, 1.0)).0);
    all.extend(pilot.fly(16.0, |_| {}).0);
    let stopped = all.last().unwrap().clone();
    all.extend(pilot.fly_until(80.0, |c| c.up = -1.0, |s| s.asleep).0);
    let ms = clock.elapsed().as_secs_f64() * 1000.0 / all.len() as f64;
    // A busy machine is no fault of the computer: only a step ten times as slow as it may be is.
    println!("mean step {ms:.4} ms over {} steps", all.len());
    assert!(ms < 2.5, "a step took {ms} ms");
    assert!(stopped.velocity.length() < 0.1);
    assert!(pilot.state().asleep && pilot.state().touchdown_m_s < 1.2);
    if let Some(path) = std::env::var_os("VX_FLIGHT_CSV") {
        let mut text = String::from("t_s,height_m,speed_m_s,climb_m_s,tilt_deg,felt_m_s2\n");
        for s in all.iter().step_by(12) {
            text += &format!(
                "{:.2},{:.3},{:.3},{:.3},{:.3},{:.3}\n",
                s.t,
                s.at.y - all[0].at.y,
                level_speed(s),
                s.velocity.y,
                s.tilt_deg,
                (s.felt - DVec3::Y * G).length()
            );
        }
        std::fs::write(path, text).unwrap();
    }
}
