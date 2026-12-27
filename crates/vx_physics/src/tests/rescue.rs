//! What a beginner does to a ship: walls ahead, a restart in a fall, switches in flight, steep
//! ground; and ships that are slow to turn. All of it was found by the review of the computer.

use super::pilot::*;
use super::*;
use crate::{FlightMode, Handling};

/// The least distance of a hull corner over the ground the site tells.
pub fn clearance(pilot: &Pilot) -> f64 {
    let state = pilot.state();
    let mut least = f64::INFINITY;
    for b in &pilot.physics.desc(pilot.id).unwrap().hull {
        for i in 0..8 {
            let side = |bit: i32| if i & bit == 0 { -1.0 } else { 1.0 };
            let corner = b.centre_m + b.half_m * DVec3::new(side(1), side(2), side(4));
            let p = pilot.site.pose.point_in(state.pose.point_out(corner));
            least = least.min(p.y - (pilot.site.told)(p.x, p.z));
        }
    }
    least
}

pub type Slope = fn(f64, f64) -> f64;

#[test]
fn a_wall_ahead_never_meets_the_hull() {
    // Tangents of 40, 60, 70 and 85 degrees.
    let low: [(&str, Slope); 4] = [
        ("40", |_, z| (0.839 * (-z - 200.0)).clamp(0.0, 250.0)),
        ("60", |_, z| (1.732 * (-z - 200.0)).clamp(0.0, 250.0)),
        ("70", |_, z| (2.747 * (-z - 200.0)).clamp(0.0, 250.0)),
        ("85", |_, z| (11.43 * (-z - 200.0)).clamp(0.0, 250.0)),
    ];
    let high: [(&str, Slope); 4] = [
        ("40", |_, z| (0.839 * (-z - 9000.0)).clamp(0.0, 800.0)),
        ("60", |_, z| (1.732 * (-z - 9000.0)).clamp(0.0, 800.0)),
        ("70", |_, z| (2.747 * (-z - 9000.0)).clamp(0.0, 800.0)),
        ("85", |_, z| (11.43 * (-z - 9000.0)).clamp(0.0, 800.0)),
    ];
    let mut flights = Vec::new();
    for (name, desc) in both() {
        for boost in [false, true] {
            for (angle, told) in low {
                flights.push((name, desc.clone(), angle, told, 10.0, 200.0, boost, 100));
            }
            for (angle, told) in high {
                // Time to come to the wall and over it.
                let speed = match boost {
                    true => desc.handling.boost_m_s,
                    false => desc.handling.cruise_m_s,
                };
                let seconds = (9000.0 / speed) as i32 + 130;
                flights.push((
                    name,
                    desc.clone(),
                    angle,
                    told,
                    350.0,
                    9000.0,
                    boost,
                    seconds,
                ));
            }
        }
    }
    for (name, desc, angle, told, height_m, wall_m, boost, seconds) in flights {
        let site = Site { told, ..planet() };
        let mut pilot = Pilot::aboard(desc, site, site.above(height_m));
        site.lay_strip(&mut pilot.physics, wall_m + 1200.0);
        pilot.fly(5.0, |_| {});
        let (mut least, mut fastest, mut tilt) = (f64::INFINITY, 0.0_f64, 0.0_f64);
        for _ in 0..seconds * 10 {
            let track = pilot.fly(0.1, |c| (c.ahead, c.boost) = (1.0, boost));
            least = least.min(clearance(&pilot));
            fastest = fastest.max(level_speed(track.last()));
            tilt = tilt.max(track.most(|s| s.tilt_deg));
            let state = pilot.state();
            assert!(
                !state.hull_on_ground && state.touchdowns == 0,
                "{name} {angle}"
            );
        }
        let past = -site.pose.point_in(pilot.state().pose.position_m).z - wall_m;
        println!(
            "{name}: {angle} degrees at up to {fastest:.0} m/s: clear by {least:.1} m, tilt {tilt:.0}, at last {past:.0} m past its foot"
        );
        assert!(least > 3.0 && tilt < 35.0);
        assert!(past > 100.0, "it stays before the wall");
    }
}

#[test]
fn a_ship_beside_a_wall_climbs_it() {
    let told: Slope = |_, z| (11.43 * (-z - 25.0)).clamp(0.0, 200.0);
    for (name, desc) in both() {
        let site = Site { told, ..planet() };
        let mut pilot = Pilot::aboard(desc, site, site.above(3.0));
        site.lay_strip(&mut pilot.physics, 500.0);
        let start = pilot.fly(5.0, |_| {}).last().at.y;
        // Without a key it stands there.
        let still = pilot.fly(10.0, |_| {}).last().at.y;
        assert_near("height beside the wall without a key", still, start, 0.1);
        let mut least = f64::INFINITY;
        for _ in 0..600 {
            pilot.fly(0.1, |c| c.ahead = 1.0);
            least = least.min(clearance(&pilot));
        }
        let at = site.pose.point_in(pilot.state().pose.position_m);
        println!("{name}: clear by {least:.1} m, at last {at:.0}");
        assert!(least > 1.5 && at.y > 200.0 && at.z < -60.0);
        assert_eq!(pilot.state().touchdowns, 0);
    }
}

#[test]
fn engines_on_in_a_long_fall_stop_it_over_the_ground() {
    for (name, desc) in both() {
        for off_s in [1.0, 2.0, 3.0, 4.0] {
            let mut pilot = Pilot::hovering(desc.clone(), planet(), 195.0);
            planet().lay_wide(&mut pilot.physics);
            let fall = pilot.fly(off_s, |c| c.engines = false);
            let caught = pilot.fly(25.0, |_| {});
            let low = caught.least(|s| s.at.y);
            println!(
                "{name}: {off_s} s off, {:.1} m/s at {:.0} m, caught at {low:.1} m, felt {:.1}",
                -fall.last().velocity.y,
                fall.last().at.y,
                caught.ride().0
            );
            assert_eq!(pilot.state().touchdowns, 0);
            assert!(low > 5.0 && caught.last().velocity.length() < 0.05);
        }
    }
}

#[test]
fn the_computer_takes_over_without_a_drop() {
    for (name, desc) in both() {
        for (height_m, ahead) in [(300.0, 0.0), (300.0, 1.0), (6.0, 0.0)] {
            let mut pilot = Pilot::hovering(desc.clone(), planet(), height_m);
            planet().lay_wide(&mut pilot.physics);
            pilot.fly(20.0, |c| c.ahead = ahead);
            let main_n: f64 = (desc.thrusters.iter().filter(|t| t.main))
                .map(|t| t.max_n * t.direction.y)
                .sum();
            // As a hand holds it: the weight, upright or at the lean of the moment.
            let upright = pilot.state().pose.dir_out(DVec3::Y).dot(pilot.site.up());
            let share = pilot.state().mass_kg * G / main_n / upright;
            pilot.fly(0.5, |c| (c.computer, c.up) = (false, share));
            let before = pilot.state().clone();
            let y = pilot.site.height_m(&before);
            let after = pilot.fly(5.0, |_| {});
            let centre = pilot.site.height_m(pilot.state()) - after.last().at.y;
            let drop = y - (after.least(|s| s.at.y) + centre);
            println!(
                "{name} at {height_m} m: drop {drop:.2} m, jerk {:.1}",
                after.ride().1
            );
            assert!(drop < 0.4 && after.ride().1 < 8.0);
        }
    }
}

#[test]
fn ahead_and_down_held_land_on_water_and_where_the_ground_is_told_wrong() {
    let cases: [(&str, Option<f64>, Slope, bool); 7] = [
        ("ground", None, |_, _| 0.0, true),
        ("ground told 0.3 m too high", None, |_, _| 0.3, true),
        ("ground told 1 m too high", None, |_, _| 1.0, true),
        ("ground told 1 m too low", None, |_, _| -1.0, true),
        ("water", Some(0.0), |_, _| -30.0, true),
        ("water, legs in", Some(0.0), |_, _| -30.0, false),
        ("hill of 10 degrees", None, |_, z| -0.176 * z, true),
    ];
    for (name, desc) in both() {
        for (what, water_m, told, gear_down) in cases {
            let site = Site {
                water_m,
                told,
                ..planet()
            };
            let mut pilot = Pilot::aboard(desc.clone(), site, site.above(16.0));
            if what.starts_with("hill") {
                site.lay_strip(&mut pilot.physics, 1500.0);
            } else if water_m.is_none() {
                site.lay_wide(&mut pilot.physics);
            }
            pilot.fly(8.0, |c| c.gear_down = gear_down);
            let down = pilot.fly_until(
                45.0,
                |c| (c.ahead, c.up, c.gear_down) = (1.0, -1.0, gear_down),
                |s| s.asleep,
            );
            let state = pilot.state();
            println!(
                "{name}, {what}: at rest after {:.1} s, touch {:.2} m/s",
                down.seconds(),
                state.touchdown_m_s
            );
            assert_eq!(state.mode, FlightMode::Landed);
            assert!(down.seconds() < 44.0 && state.touchdown_m_s < 1.5);
        }
    }
}

/// A ship of 300 t whose thrusters turn it by about 0.1 rad/s2.
fn giant() -> ShipDesc {
    let mut desc = boxy();
    desc.dry_mass_kg = 300_000.0;
    desc.inertia_half_m = DVec3::new(12.0, 6.0, 30.0);
    desc.handling = hauler().handling;
    for thruster in &mut desc.thrusters {
        thruster.max_n = 1.2e6;
        thruster.response_s = 0.6;
    }
    desc
}

#[test]
fn a_sluggish_ship_flies_too() {
    let mut ships = vec![("300 t".to_string(), giant())];
    for (name, desc) in both() {
        for scale in [3.0, 6.0, 10.0, 14.0] {
            let mut desc = desc.clone();
            desc.inertia_half_m *= scale;
            ships.push((
                format!("{name}, moment of inertia x{}", scale * scale),
                desc,
            ));
        }
    }
    for (name, desc) in ships {
        let mut pilot = Pilot::hovering(desc, planet(), 60.0);
        let y = pilot.fly(0.1, |_| {}).last().at.y;
        let mut tracks = vec![pilot.fly(20.0, |c| c.ahead = 1.0)];
        tracks.push(pilot.fly(6.0, |c| (c.ahead, c.turn) = (1.0, 1.0)));
        tracks.push(pilot.fly(6.0, |c| (c.ahead, c.starboard) = (-1.0, 1.0)));
        tracks.push(pilot.fly(120.0, |_| {}));
        let tilt = (tracks.iter().map(|t| t.most(|s| s.tilt_deg))).fold(0.0, f64::max);
        let off = (tracks.iter().map(|t| t.most(|s| (s.at.y - y).abs()))).fold(0.0, f64::max);
        let last = tracks[3].last();
        println!(
            "{name}: tilt {tilt:.1}, height off by {off:.2} m, at last {:.2} m/s tilt {:.2}",
            last.velocity.length(),
            last.tilt_deg
        );
        assert!(tilt < 35.0 && off < 5.0);
        assert!(last.velocity.length() < 1.0 && last.tilt_deg < 3.0);
    }
}

#[test]
fn a_ship_that_lies_on_the_ground_ends_its_flight() {
    let roof = DQuat::from_rotation_z(3.1);
    for (name, desc) in both() {
        // On its roof, without a key and after one.
        let mut pilot = Pilot::aboard(desc.clone(), planet(), planet().at(DVec3::Y * 9.0, roof));
        planet().lay(&mut pilot.physics, |_, _| 0.0);
        pilot.fly(12.0, |c| c.engines = false);
        for up in [0.0, 1.0] {
            pilot.fly(5.0, |c| c.up = up);
            pilot.fly(15.0, |_| {});
            assert_eq!(pilot.state().mode, FlightMode::Landed, "{name} on its roof");
            assert!(pilot.state().asleep);
        }
        // On its belly along a slope of 25 degrees.
        let mut pilot = Pilot::aboard(desc.clone(), planet(), planet().above(25.0));
        planet().lay(&mut pilot.physics, |_, z| -0.4663 * z);
        pilot.fly(5.0, |c| c.gear_down = false);
        pilot.fly(35.0, |c| (c.up, c.gear_down) = (-1.0, false));
        assert_eq!(
            pilot.state().mode,
            FlightMode::Landed,
            "{name} on its belly"
        );
        // Without fuel, whatever key is held.
        let mut pilot = Pilot::aboard(desc.clone(), planet(), planet().above(12.0));
        planet().lay_wide(&mut pilot.physics);
        pilot.fly(5.0, |_| {});
        pilot.physics.load(pilot.id, 0.0, 0.0);
        pilot.fly(15.0, |_| {});
        assert_eq!(
            pilot.state().mode,
            FlightMode::Landed,
            "{name} without fuel"
        );
        pilot.fly(5.0, |c| (c.up, c.ahead) = (1.0, 1.0));
        assert_eq!(pilot.state().mode, FlightMode::Landed);
        // Too heavy to lift.
        let mut weak = desc;
        for thruster in weak.thrusters.iter_mut().filter(|t| t.main) {
            thruster.max_n *= 0.4;
        }
        let mut pilot = Pilot::aboard(weak, planet(), planet().above(0.5));
        planet().lay(&mut pilot.physics, |_, _| 0.0);
        pilot.fly(5.0, |_| {});
        pilot.fly(1.0, |c| c.up = 1.0);
        pilot.fly(15.0, |_| {});
        assert_eq!(pilot.state().mode, FlightMode::Landed, "{name} too heavy");
        assert!(pilot.state().asleep);
    }
}

#[test]
fn ground_too_steep_to_stand_on_is_left_again() {
    for (name, desc) in both() {
        for (degrees, flagged) in [(14.0_f64, false), (30.0, true), (40.0, true)] {
            let site = planet();
            let slope = degrees.to_radians().tan();
            let mut pilot = Pilot::aboard(desc.clone(), site, site.above(30.0));
            site.lay(&mut pilot.physics, |x, _| slope * x);
            pilot.fly(5.0, |_| {});
            pilot.fly_until(40.0, |c| c.up = -1.0, |s| s.touchdowns > 0);
            let from = pilot.state().pose.position_m;
            let held = pilot.fly(20.0, |c| c.up = -1.0);
            let state = pilot.state();
            let moved = (state.pose.position_m - from).length();
            println!(
                "{name} across {degrees} degrees: too steep {}, moved {moved:.1} m, tilt {:.0}, {:?}",
                state.too_steep,
                held.most(|s| s.tilt_deg),
                state.mode
            );
            assert_eq!(state.too_steep, flagged);
            assert_eq!(state.touchdowns, 1);
            let mode = [FlightMode::Landed, FlightMode::Hover][usize::from(flagged)];
            assert_eq!(state.mode, mode);
            assert!(state.velocity_m_s.length() < 0.1 && moved < 35.0);
            if flagged {
                // It stays up and says so until the key is given anew.
                pilot.fly(2.0, |_| {});
                assert!(pilot.state().too_steep);
                pilot.fly(0.1, |c| c.up = -1.0);
                assert!(!pilot.state().too_steep);
            }
        }
    }
}

#[test]
fn a_ship_flies_with_no_handling_at_all() {
    for (name, mut desc) in both() {
        desc.handling = Handling {
            cruise_m_s: 0.0,
            boost_m_s: f64::NAN,
            hover_m_s: 0.0,
            hover_below_m: 0.0,
            climb_m_s: 0.0,
            accel_m_s2: 0.0,
            turn_rad_s: f64::INFINITY,
            lean_rad: 0.0,
            hard_landing_m_s: 0.0,
            fast: None,
            by_hand: Default::default(),
        };
        let mut pilot = Pilot::aboard(desc, planet(), planet().above(6.0));
        planet().lay_wide(&mut pilot.physics);
        let start = pilot.fly(5.0, |_| {}).last().at;
        let moved = pilot.fly(5.0, |c| (c.ahead, c.boost) = (1.0, true));
        let moved = (moved.last().at - start).length();
        println!("{name}: moves {moved:.2} m in 5 s");
        assert!(moved > 0.5);
        let down = pilot.fly_until(60.0, |c| c.up = -1.0, |s| s.asleep);
        assert!(pilot.state().asleep && down.most(|s| s.tilt_deg) < 5.0);
    }
}

#[test]
fn a_ship_put_nose_down_levels_out_the_short_way() {
    // Nose down with the back towards -Z, and nose up with the belly towards it.
    for (tilt, heading) in [(-1.571, 0.0), (1.571, 0.0), (-1.55, 0.0)] {
        let site = planet();
        let start = site.at(DVec3::Y * 400.0, DQuat::from_rotation_x(tilt));
        let mut pilot = Pilot::aboard(hauler(), site, start);
        let level = pilot.fly(10.0, |_| {});
        let turned = (level.last().heading_deg - heading).abs();
        println!("pitched by {tilt}: heading {:.1}", level.last().heading_deg);
        assert!(level.last().tilt_deg < 1.0 && turned < 10.0);
    }
}
