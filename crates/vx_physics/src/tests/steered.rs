//! The fast law with a direction to steer for (D110).

use super::fast::{Flown, Moment, courier, freighter, in_orbit, keys, valley};
use super::*;
use crate::{Controls, Course, FlightMode};
use rapier3d_f64::na::RealField;

/// Where a pilot looks: a level heading that is carried round the planet, and a pitch.
struct Look {
    ahead: DVec3,
    pitch_rad: f64,
}

impl Look {
    fn new(ahead: DVec3) -> Self {
        Self {
            ahead,
            pitch_rad: 0.0,
        }
    }

    /// Turned to starboard.
    fn aside(mut self, up: DVec3, angle_rad: f64) -> Self {
        let up = up.normalize();
        self.ahead = DQuat::from_axis_angle(up, -angle_rad) * level(self.ahead, up);
        self
    }

    fn dir(&mut self, up: DVec3) -> DVec3 {
        self.ahead = level(self.ahead, up);
        self.ahead * self.pitch_rad.cos() + up * self.pitch_rad.sin()
    }
}

fn level(v: DVec3, up: DVec3) -> DVec3 {
    (v - up * v.dot(up)).normalize()
}

fn angle(a: DVec3, b: DVec3) -> f64 {
    RealField::atan2(a.cross(b).length(), a.dot(b))
}

/// A ship over the valley at a height, with its speed along the bow, and where that points.
fn over(height_m: f64, speed_m_s: f64) -> (Flown, Look) {
    let (up, ahead) = valley();
    let pose = Turning::at(up, height_m, ahead);
    let bow = pose.dir_out(DVec3::NEG_Z);
    let ship = Flown::new("freighter", freighter(), pose, bow * speed_m_s);
    (ship, Look::new(bow))
}

fn up(ship: &Flown) -> DVec3 {
    ship.state().pose.position_m.normalize()
}

fn nose(ship: &Flown) -> DVec3 {
    ship.state().pose.dir_out(DVec3::NEG_Z)
}

/// Flies with the keys towards the look until `done`, at most `most_s`.
fn steer(
    ship: &mut Flown,
    look: &mut Look,
    most_s: f64,
    held: Controls,
    mut done: impl FnMut(&Flown, &Moment, DVec3) -> bool,
) -> Moment {
    let steps = (most_s / DT_S).round() as usize;
    for i in 0.. {
        let aim = look.dir(up(ship));
        let now = ship.step(Controls {
            aim: Some(aim),
            ..held
        });
        let ends = done(ship, &now, aim) || i + 1 >= steps;
        if i % 240 == 0 || ends {
            ship.print(&now);
            let off = angle(nose(ship), aim).to_degrees();
            let way = angle(ship.state().velocity_m_s, aim).to_degrees();
            println!("    nose {off:.1}, way {way:.1} degrees off the aim");
        }
        if ends {
            return now;
        }
    }
    unreachable!()
}

#[test]
fn a_steered_ship_brakes_with_its_nose_ahead() {
    let (mut ship, mut look) = over(10_000.0, 800.0);
    steer(&mut ship, &mut look, 3.0, Controls::default(), |_, _, _| {
        false
    });
    let (from_t, from) = (ship.t, ship.state().velocity_m_s.length());
    let mut off = 0.0_f64;
    let end = steer(
        &mut ship,
        &mut look,
        160.0,
        keys(-1.0, 0.0),
        |s, now, aim| {
            off = off.max(angle(nose(s), aim));
            now.level < 5.0
        },
    );
    let brake = (from - end.level) / (end.t - from_t);
    println!("nose off by {off:.3} rad, {brake:.1} m/s2");
    assert!(end.level < 5.0 && off < 0.4 && brake >= 5.0);
    assert_near("height, m", end.height, 10_000.0, 100.0);
}

#[test]
fn the_nose_leads_the_way_little_in_air() {
    let (mut ship, look) = over(1500.0, 250.0);
    let mut look = look.aside(up(&ship), std::f64::consts::FRAC_PI_2);
    let (mut off, mut tilt, mut past) = (0.0_f64, 0.0_f64, 0.0_f64);
    let end = steer(
        &mut ship,
        &mut look,
        45.0,
        Controls::default(),
        |s, now, aim| {
            let v = s.state().velocity_m_s;
            off = off.max(angle(nose(s), v));
            tilt = tilt.max(now.tilt_deg);
            // Beyond the aim the way lies to starboard of it.
            past = past.max(v.normalize().dot(aim.cross(up(s))));
            angle(v, aim) < 0.1
        },
    );
    println!(
        "nose off the way by {off:.3} rad, tilt {tilt:.1}, there after {:.1} s",
        end.t
    );
    assert!(off < 0.35 && tilt < 65.0);
    assert!(end.t < 40.0);
    let start = end.height;
    let on = steer(
        &mut ship,
        &mut look,
        15.0,
        Controls::default(),
        |s, _, aim| {
            let v = s.state().velocity_m_s;
            past = past.max(v.normalize().dot(aim.cross(up(s))));
            false
        },
    );
    println!("past by {:.2} degrees", past.asin().to_degrees());
    assert!(past.asin().to_degrees() < 5.0);
    assert_near("height, m", on.height, start, 30.0);
}

#[test]
fn in_space_the_nose_goes_to_the_aim() {
    let (mut ship, look) = over(40_000.0, 1000.0);
    let mut look = look.aside(up(&ship), std::f64::consts::FRAC_PI_2);
    let held = keys(1.0, 0.0);
    let mut tilt = 0.0_f64;
    let end = steer(&mut ship, &mut look, 15.0, held, |s, now, aim| {
        tilt = tilt.max(now.tilt_deg);
        angle(nose(s), aim) < 0.1
    });
    println!("nose there after {:.1} s", end.t);
    assert!(end.t < 15.0);
    let way = |s: &Flown, aim: DVec3| angle(s.state().velocity_m_s, aim);
    assert!(way(&ship, look.dir(up(&ship))) > 0.5, "the way came first");
    let end = steer(&mut ship, &mut look, 300.0, held, |s, now, aim| {
        tilt = tilt.max(now.tilt_deg);
        way(s, aim) < 0.1
    });
    println!("way there after {:.1} s, tilt {tilt:.1}", end.t);
    assert!(way(&ship, look.dir(up(&ship))) < 0.1 && tilt < 65.0);
}

/// As the scripted flight has it: W and Shift held while the pilot looks back.
#[test]
fn a_steered_ship_comes_round_before_it_speeds_up() {
    let held = Controls {
        boost: true,
        ..keys(1.0, 0.0)
    };
    for speed in [250.0, 500.0] {
        let (mut ship, look) = over(3000.0, speed);
        let mut look = look.aside(up(&ship), 3.1);
        look.pitch_rad = 0.25;
        let mut fastest = 0.0_f64;
        let end = steer(&mut ship, &mut look, 90.0, held, |s, now, aim| {
            fastest = fastest.max(now.level);
            level(nose(s), up(s)).dot(level(aim, up(s))) > 0.996
        });
        println!("{speed} m/s: round after {:.1} s, {fastest:.0} m/s", end.t);
        assert!(end.t < 0.1 * speed + 20.0, "{:.1} s", end.t);
        assert!(fastest < speed + 15.0, "{fastest}");
        // Then it goes there as fast as before.
        steer(&mut ship, &mut look, 40.0, held, |s, _, _| {
            s.state().velocity_m_s.length() > speed + 100.0
        });
        assert!(ship.state().velocity_m_s.length() > speed + 100.0);
    }
}

/// The bow is round before the way is, which leaves a drift aside to brake.
#[test]
fn a_slow_steered_ship_leans_no_more_than_in_a_hover() {
    let (mut ship, look) = over(3000.0, 180.0);
    let most_deg = freighter().handling.lean_rad.to_degrees() + 6.0;
    let mut look = look.aside(up(&ship), 3.1);
    let mut tilt = 0.0_f64;
    let mut see = |s: &Flown, now: &Moment| {
        if s.state().velocity_m_s.length() < 100.0 {
            tilt = tilt.max(now.tilt_deg);
        }
    };
    steer(&mut ship, &mut look, 60.0, keys(1.0, 0.0), |s, now, aim| {
        see(s, now);
        angle(nose(s), aim) < 0.08
    });
    let end = steer(&mut ship, &mut look, 60.0, keys(-1.0, 0.0), |s, now, _| {
        see(s, now);
        s.state().velocity_m_s.length() < 0.5
    });
    println!("tilt {tilt:.1}, {:.1} m/s", end.level);
    assert!(end.level < 1.0 && tilt < most_deg, "{tilt} of {most_deg}");
}

/// The view turned right round at full speed: one smooth turn, the short way, that ends there.
#[test]
fn a_steered_turn_never_rolls_over() {
    for (height, speed, most_s) in [(1500.0, 250.0, 120.0), (40_000.0, 1000.0, 300.0)] {
        for side in [3.1, -3.1] {
            let (mut ship, look) = over(height, speed);
            let mut look = look.aside(up(&ship), side);
            let (mut tilt, mut back, mut past) = (0.0_f64, 0.0_f64, 0.0_f64);
            let mut before = nose(&ship);
            let end = steer(
                &mut ship,
                &mut look,
                most_s,
                Controls::default(),
                |s, now, aim| {
                    tilt = tilt.max(now.tilt_deg);
                    let (up, now) = (up(s), level(nose(s), up(s)));
                    let to_starboard = level(before, up).cross(now).dot(-up) * side.signum();
                    let left = angle(now, level(aim, up));
                    if left > 0.1 {
                        back = back.max(-to_starboard);
                    }
                    if left < 0.5 {
                        past = past.max(aim.cross(now).dot(-up) * side.signum());
                    }
                    before = now;
                    now.dot(aim) > 0.9999 && angle(s.state().velocity_m_s, aim) < 0.02
                },
            );
            println!(
                "{height} m, {side}: {:.1} s, tilt {tilt:.1}, past {past:.3}",
                end.t
            );
            assert!(tilt < 65.0 && back < 1.0e-4, "{tilt}, back {back}");
            assert!(past < 5.0_f64.to_radians().sin(), "{past}");
            assert!(end.t < most_s, "never came round");
        }
    }
}

#[test]
fn looking_up_in_fast_flight_climbs() {
    for pitch in [0.3, -0.3] {
        let (mut ship, mut look) = over(8000.0, 240.0);
        look.pitch_rad = pitch;
        let end = steer(
            &mut ship,
            &mut look,
            12.0,
            Controls::default(),
            |_, _, _| false,
        );
        let path = RealField::atan2(end.climb, end.level);
        assert_near("flight path, rad", path, pitch, 0.06);
        assert_near("speed, m/s", end.speed, 240.0, 12.0);
        look.pitch_rad = 0.0;
        steer(
            &mut ship,
            &mut look,
            25.0,
            Controls::default(),
            |_, _, _| false,
        );
        let held = steer(&mut ship, &mut look, 0.1, Controls::default(), |_, _, _| {
            false
        });
        let end = steer(
            &mut ship,
            &mut look,
            10.0,
            Controls::default(),
            |_, _, _| false,
        );
        assert_near("height held, m", end.height, held.height, 5.0);
        assert_near("speed, m/s", end.speed, 240.0, 12.0);
    }
}

#[test]
fn a_dive_out_of_fast_flight_ends_over_the_ground() {
    let (mut ship, mut look) = over(4000.0, 200.0);
    look.pitch_rad = -0.5;
    let end = steer(&mut ship, &mut look, 120.0, keys(1.0, 0.0), |_, _, _| false);
    println!("{:.0} m, {:.0} m/s", end.height, end.speed);
    assert!(end.height < 300.0 && ship.state().touchdowns == 0);
    assert_ne!(end.mode, FlightMode::Fast);
}

#[test]
fn a_trim_into_an_orbit_keeps_the_nose() {
    let (mut ship, mut look) = over(30_000.0, 1200.0);
    steer(&mut ship, &mut look, 120.0, keys(1.0, 0.0), |_, now, _| {
        now.star > now.round - 1.5
    });
    let mut off = 0.0_f64;
    let end = steer(
        &mut ship,
        &mut look,
        90.0,
        Controls::default(),
        |s, now, aim| {
            off = off.max(angle(nose(s), aim));
            now.mode == FlightMode::Orbit
        },
    );
    println!("nose off by {off:.3} rad");
    assert_eq!(end.mode, FlightMode::Orbit);
    assert!(off < 0.5);
}

#[test]
fn in_orbit_the_ship_faces_the_aim() {
    let mut ship = in_orbit("freighter", freighter(), valley());
    let mut look = Look::new(nose(&ship)).aside(up(&ship), std::f64::consts::FRAC_PI_2);
    let from = ship.step(Controls::default());
    let mut quickest = 0.0_f64;
    let facing = |s: &Flown, aim: DVec3| angle(level(nose(s), up(s)), aim);
    let end = steer(
        &mut ship,
        &mut look,
        60.0,
        Controls::default(),
        |s, now, aim| {
            assert_eq!(now.mode, FlightMode::Orbit);
            quickest = quickest.max(s.state().spin_rad_s.length());
            facing(s, aim) < 0.03
        },
    );
    println!(
        "faces the aim after {:.1} s, at most {quickest:.3} rad/s",
        end.t - from.t
    );
    assert!(facing(&ship, look.dir(up(&ship))) < 0.03);
    let end = steer(
        &mut ship,
        &mut look,
        60.0,
        Controls::default(),
        |s, now, aim| {
            assert_eq!(now.mode, FlightMode::Orbit);
            assert!(facing(s, aim) < 0.1);
            false
        },
    );
    assert_near("height, m", end.height, from.height, 500.0);
}

#[test]
fn only_a_ship_over_its_orbit_turns_over() {
    let mut ship = in_orbit("freighter", freighter(), valley());
    let mut look = Look::new(nose(&ship));
    let from = ship.step(Controls::default()).height;
    let boost = Controls {
        boost: true,
        ..keys(1.0, 0.0)
    };
    let mut tilt = 0.0_f64;
    let past = steer(&mut ship, &mut look, 25.0, boost, |_, now, _| {
        tilt = tilt.max(now.tilt_deg);
        false
    });
    println!("tilt {tilt:.0}, {:.0} m higher", past.height - from);
    assert!(past.star > past.round + 100.0);
    assert_near("height held past the orbit, m", past.height, from, 500.0);
    let back = steer(&mut ship, &mut look, 120.0, keys(1.0, 0.0), |_, now, _| {
        now.mode == FlightMode::Orbit
    });
    assert_eq!(back.mode, FlightMode::Orbit);
    assert!(back.tilt_deg < 30.0);
}

/// Engines that do not swing push where the hull turns them: such a ship flies as before, but comes
/// round to the aim.
#[test]
fn a_ship_without_swings_is_steered_too() {
    let (up_there, ahead) = valley();
    let pose = Turning::at(up_there, 8000.0, ahead);
    let bow = pose.dir_out(DVec3::NEG_Z);
    let mut ship = Flown::new("courier", courier(), pose, bow * 200.0);
    let mut look = Look::new(bow).aside(up(&ship), 1.0);
    let end = steer(
        &mut ship,
        &mut look,
        60.0,
        Controls::default(),
        |_, _, _| false,
    );
    let aim = look.dir(up(&ship));
    assert!(angle(ship.state().velocity_m_s, aim) < 0.03);
    assert_near("speed, m/s", end.level, 200.0, 5.0);
    let end = steer(&mut ship, &mut look, 60.0, keys(-1.0, 0.0), |_, now, _| {
        now.level < 5.0
    });
    assert!(end.level < 5.0);
}

#[test]
fn courses_ignore_the_aim() {
    let fly = |aim: Option<DVec3>| {
        let (up, ahead) = valley();
        let pose = Turning::at(up, 300.0, ahead);
        let mut ship = Flown::new("freighter", freighter(), pose, DVec3::ZERO);
        ship.until(2.0, Controls::default(), |_, _| false);
        let course = Course::Orbit { height_m: 40_000.0 };
        ship.physics
            .set_course(ship.id, course, &Turning)
            .expect("a course");
        let held = Controls {
            aim,
            ..Controls::default()
        };
        ship.until(50.0, held, |_, _| false);
        assert!(ship.state().course.is_some());
        ship.state().clone()
    };
    assert_eq!(fly(None), fly(Some(DVec3::new(0.3, -0.5, 0.7))));
}

/// High up the weight is mostly gone, and slowing down pushes the way off instead of round.
#[test]
fn a_fast_steered_ship_corrects_its_way_without_slowing() {
    for (height, speed, off_deg) in [
        (15_000.0, 1200.0, 5.0_f64),
        (15_000.0, 1200.0, 10.0),
        (15_000.0, 1200.0, 30.0),
        (20_000.0, 1400.0, 30.0),
        (20_000.0, 1400.0, -30.0),
    ] {
        let (mut ship, look) = over(height, speed);
        let mut look = look.aside(up(&ship), off_deg.to_radians());
        let held = Controls {
            boost: true,
            ..keys(1.0, 0.0)
        };
        let mut slowest = f64::MAX;
        steer(&mut ship, &mut look, 45.0, held, |s, _, _| {
            slowest = slowest.min(s.state().velocity_m_s.length());
            false
        });
        let way = level(ship.state().velocity_m_s, up(&ship));
        let left = angle(way, look.dir(up(&ship))).to_degrees();
        println!("{height} m, {speed} m/s, {off_deg}: slowest {slowest:.0}, {left:.1} left");
        assert!(slowest > 0.95 * speed, "{off_deg}: {slowest:.0} m/s");
        assert!(left < 5.0, "{off_deg}: {left:.1} left");
    }
}

/// A course brakes with the hull turned over (D93), so the nose points back when it is taken over.
#[test]
fn a_course_taken_back_while_it_brakes_holds_its_way() {
    let (up_there, ahead) = valley();
    let pose = Turning::at(up_there, 300.0, ahead);
    let mut ship = Flown::new("freighter", freighter(), pose, DVec3::ZERO);
    ship.until(2.0, Controls::default(), |_, _| false);
    let there = DQuat::from_axis_angle(ahead.cross(up_there).normalize(), -0.25) * pose.position_m;
    let goal = Course::Land {
        at_m: Turning::at(there.normalize(), 0.0, ahead).position_m,
        ahead,
    };
    (ship.physics.set_course(ship.id, goal, &Turning)).expect("a course");
    let globe = Turning.globe();
    ship.until(600.0, Controls::default(), |s, _| level_speed(s) > 1000.0);
    let mut taken = 0;
    for below_m_s in [2000.0, 600.0, 250.0, 130.0] {
        ship.until(600.0, Controls::default(), |s, _| {
            let v = level_speed(s);
            let back = nose(s).dot(s.state().velocity_m_s) < 0.0;
            back && v < below_m_s
        });
        if level_speed(&ship) < 50.0 || nose(&ship).dot(ship.state().velocity_m_s) > 0.0 {
            continue;
        }
        taken += 1;
        // A copy of the flight from here on by hand, without a key.
        let state = ship.state().clone();
        let mut by_hand = Flown::new("freighter", freighter(), state.pose, state.velocity_m_s);
        let mut look = Look::new(state.steers_from(globe).unwrap_or(nose(&by_hand)));
        let before = level(state.velocity_m_s, up(&by_hand));
        let axis = up(&by_hand);
        let mut worst = 0.0_f64;
        steer(
            &mut by_hand,
            &mut look,
            60.0,
            Controls::default(),
            |s, _, _| {
                if level_speed(s) > 20.0 {
                    let carried = DQuat::from_rotation_arc(axis, up(s)) * before;
                    worst = worst.max(angle(level(s.state().velocity_m_s, up(s)), carried));
                }
                false
            },
        );
        println!(
            "{:.0} m/s at {:.0} m: way off {:.1}",
            state.velocity_m_s.length(),
            state.height_m,
            worst.to_degrees()
        );
        assert!(worst < 0.1, "{below_m_s}: {:.1}", worst.to_degrees());
    }
    assert!(taken >= 3, "{taken}");
}

fn level_speed(ship: &Flown) -> f64 {
    let v = ship.state().velocity_m_s;
    (v - up(ship) * v.dot(up(ship))).length()
}

/// Slow, or free over the planet, where the nose alone turns, it is the nose that counts.
#[test]
fn only_a_fast_low_ship_is_steered_from_its_way() {
    let from = |height, speed| {
        let (ship, look) = over(height, speed);
        (ship.state().steers_from(Turning.globe()), look.ahead)
    };
    let (way, bow) = from(3000.0, 200.0);
    assert!(angle(way.expect("a way"), bow) < 1.0e-6);
    assert_eq!(from(3000.0, 10.0).0, None);
    assert_eq!(from(200_000.0, 1500.0).0, None);
}
