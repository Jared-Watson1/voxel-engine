//! Courses flown from start to end round a planet that turns (D95).

use super::fast::{Flown, Moment, Range, clearance_m, courier, freighter, in_orbit, valley};
use super::*;
use rapier3d_f64::na::RealField;

use crate::{Controls, Course, CourseEnd, FastFlight, FlightMode, Phase, Progress, Refusal};

/// The pose of a ship at the main ship: over the equator at the longitude of the valley, as high as
/// an orbit that stands still, with the floor towards the planet.
fn berth() -> Pose {
    let globe = Turning::GLOBE;
    let radius = (globe.mu_m3_s2 / globe.spin_rad_s.length_squared()).cbrt();
    Turning::at(DVec3::X, radius - globe.radius_m, DVec3::NEG_Z)
}

fn to_berth() -> Course {
    let pose = berth();
    Course::Meet {
        pose,
        from_m: pose.dir_out(DVec3::X) * 100.0,
    }
}

/// How a course went.
#[derive(Debug, Clone, Copy)]
struct Trip {
    first: Progress,
    end: Moment,
    seconds: f64,
    burnt_kg: f64,
}

/// Flies a course to its end with the legs as the engine sets them.
fn fly(
    ship: &mut Flown,
    course: Course,
    most_s: f64,
    mut sees: impl FnMut(&Flown, &Moment),
) -> Trip {
    let around = std::mem::replace(&mut ship.around, Box::new(Turning));
    let first = ship.physics.set_course(ship.id, course, &*around).unwrap();
    ship.around = around;
    let (t, fuel) = (ship.t, ship.state().fuel_kg);
    println!(
        "{course:?}: {:.0} s, {:.1} km",
        first.left_s,
        first.left_m / 1000.0
    );
    let mut phase = None;
    let mut next_s = t;
    let mut now;
    loop {
        let lands = matches!(course, Course::Land { .. });
        let low = ship.state().height_m < 200.0;
        ship.physics.controls_mut(ship.id).unwrap().gear_down = lands && low;
        now = ship.step(Controls::default());
        sees(ship, &now);
        let state = ship.state();
        let progress = state.course;
        if progress.map(|p| p.phase) != phase || ship.t >= next_s || progress.is_none() {
            phase = progress.map(|p| p.phase);
            next_s = ship.t + 5.0;
            let inside = ship.inside();
            println!(
                "# {:5.1} {phase:?} {:?} left {:.2} km {:.0} s, h {:.0} climb {:.1} level {:.1} accel \
                 {:.1} tilt {:.0} off {:.0} air {:.2} fuel {:.0}",
                now.t - t,
                now.mode,
                progress.map_or(0.0, |p| p.left_m / 1000.0),
                progress.map_or(0.0, |p| p.left_s),
                now.height,
                now.climb,
                now.level,
                now.accel.length(),
                now.tilt_deg,
                inside.off_rad.length().to_degrees(),
                inside.air_m_s2 / inside.thrust_m_s2,
                state.fuel_kg,
            );
        }
        if progress.is_none() || ship.t - t > most_s {
            break;
        }
    }
    let trip = Trip {
        first,
        end: now,
        seconds: ship.t - t,
        burnt_kg: fuel - ship.state().fuel_kg,
    };
    println!(
        "{:?} after {:.1} s of {:.1} foretold, {:.0} kg burnt",
        ship.state().course_end,
        trip.seconds,
        first.left_s,
        trip.burnt_kg
    );
    trip
}

/// A ship that stands on ground laid for it.
fn standing(name: &'static str, desc: ShipDesc) -> Flown {
    let (up, ahead) = valley();
    let mut ship = Flown::new(name, desc, Turning::at(up, 1.5, ahead), DVec3::ZERO);
    Turning::lay(&mut ship.physics, up);
    ship.physics.controls_mut(ship.id).unwrap().gear_down = true;
    ship.until(3.0, Controls::default(), |_, _| false);
    ship
}

fn needs(ship: &Flown, course: Course) -> f64 {
    ship.physics
        .course_needs(ship.id, course, &*ship.around)
        .unwrap()
}

/// The plan was right.
fn foretold(trip: &Trip, needs_kg: f64) {
    assert_near("time, share", trip.seconds / trip.first.left_s, 1.0, 0.15);
    assert_near("fuel, share", trip.burnt_kg / (needs_kg / 1.1), 1.0, 0.15);
}

#[test]
fn to_orbit() {
    let mut ship = standing("freighter", freighter());
    let course = Course::Orbit { height_m: 40_000.0 };
    let needs_kg = needs(&ship, course);
    let trip = fly(&mut ship, course, 300.0, |_, _| {});
    assert_eq!(ship.state().course_end, Some(CourseEnd::Arrived));
    assert_eq!(trip.end.mode, FlightMode::Orbit);
    assert_near("height, m", trip.end.height, 40_000.0, 500.0);
    foretold(&trip, needs_kg);
    // The plan asks for 120 s. The limits of D93 leave no less than about 130: 36 s to 1.5 km by
    // the calm law, 35 s more to 10 km at the speed that the air allows a level hull, then 48 s for
    // the rest of the climb with all the thrust, and the trim.
    assert!(trip.seconds < 145.0);
}

/// Off a pose: metres, metres a second, degrees.
fn off(ship: &Flown, pose: &Pose) -> (f64, f64, f64) {
    let state = ship.state();
    let turn = pose.orientation.inverse() * state.pose.orientation;
    (
        state.pose.position_m.distance(pose.position_m),
        state.velocity_m_s.length(),
        2.0 * DVec3::new(turn.x, turn.y, turn.z)
            .length()
            .asin()
            .to_degrees(),
    )
}

/// The distance to a point falls all the way after the turn round, to a metre, and the ship never
/// goes past it by more.
#[derive(Default)]
struct Closing {
    nearest: f64,
    grew: f64,
    past: f64,
}

impl Closing {
    fn see(&mut self, ship: &Flown, pose: &Pose, from: DVec3) {
        let Some(progress) = ship.state().course else {
            return;
        };
        let off = ship.state().pose.position_m - pose.position_m;
        // Up to the point where the ship lines up, then from there on.
        let last = progress.phase >= Phase::Approach;
        let left = if last {
            off.length()
        } else {
            (off - from).length()
        };
        if progress.phase < Phase::TurnRound || (last && self.past == 0.0) {
            self.nearest = left;
            self.past = if last { f64::MIN_POSITIVE } else { 0.0 };
        }
        if left > 1.0 {
            self.grew = self.grew.max(left - self.nearest);
        }
        self.nearest = self.nearest.min(left);
        if last {
            self.past = self.past.max(-off.dot(from.normalize()));
        }
    }
}

#[test]
fn to_a_point_far_up_and_back() {
    let mut ship = standing("freighter", freighter());
    let place = ship.state().pose;
    let course = to_berth();
    let Course::Meet { pose, from_m } = course else {
        unreachable!()
    };
    let needs_kg = needs(&ship, course);
    let mut closing = Closing::default();
    let trip = fly(&mut ship, course, 600.0, |s, _| {
        closing.see(s, &pose, from_m)
    });
    assert_eq!(ship.state().course_end, Some(CourseEnd::Arrived));
    let (metres, speed, degrees) = off(&ship, &pose);
    println!(
        "@ off by {metres:.3} m, {speed:.3} m/s, {degrees:.3} degrees, past by {:.3} m, grew by {:.3} m",
        closing.past, closing.grew
    );
    assert!(metres < 0.3 && speed < 0.1 && degrees < 1.0);
    assert!(closing.past < 1.0 && closing.grew < 1.0);
    foretold(&trip, needs_kg);

    let ground = place.position_m.normalize() * Turning::GLOBE.radius_m;
    let down = Course::Land {
        at_m: ground,
        ahead: place.dir_out(DVec3::NEG_Z),
    };
    let needs_kg = needs(&ship, down);
    let back = fly(&mut ship, down, 700.0, |_, _| {});
    let state = ship.state();
    assert_eq!(state.course_end, Some(CourseEnd::Arrived));
    let away = state.pose.position_m.distance(place.position_m);
    let turned = state
        .pose
        .dir_out(DVec3::NEG_Z)
        .dot(place.dir_out(DVec3::NEG_Z));
    println!(
        "@ {away:.2} m from the start, bow {turned:.5}, touch down at {:.2} m/s, {} times",
        state.touchdown_m_s, state.touchdowns
    );
    assert!(away < 1.0 && turned > 0.999 && state.touchdown_m_s < 1.0);
    assert_eq!(state.mode, FlightMode::Landed);
    foretold(&back, needs_kg);
    println!("@ {:.0} s there, {:.0} s back", trip.seconds, back.seconds);
    // The goals from the valley to the main ship and home (D102).
    assert!(trip.seconds < 240.0 && back.seconds < 300.0);
}

/// What the engine half of the courses asks for: a ship may ask at a dock, asleep or held, a dock ends
/// a course as arrived, and one that was just let go flies off.
#[test]
fn a_ship_that_does_not_fly_asks_and_goes() {
    let orbit = Course::Orbit { height_m: 40_000.0 };
    let mut ship = standing("freighter", freighter());
    let flying = needs(&ship, orbit);
    ship.physics.dock(ship.id, berth());
    let docked = needs(&ship, orbit);
    println!("@ needs {flying:.0} kg, from the dock {docked:.0} kg");
    let set = |ship: &mut Flown| ship.physics.set_course(ship.id, orbit, &Turning);
    assert_eq!(set(&mut ship), Err(Refusal::Docked));
    let out = berth().dir_out(DVec3::X);
    ship.physics.undock(ship.id, out);
    ship.step(Controls::default());
    assert!(set(&mut ship).is_ok());
    ship.until(5.0, Controls::default(), |_, _| false);
    assert!(ship.state().course.is_some());
    ship.physics.dock(ship.id, berth());
    let state = ship.state();
    assert!(state.course.is_none() && state.mode == FlightMode::Docked);
    assert_eq!(state.course_end, Some(CourseEnd::Arrived));

    let mut ship = standing("freighter", freighter());
    ship.physics.hold(ship.id, true);
    assert!(set(&mut ship).is_ok());
    let held = ship.state().pose;
    ship.until(2.0, Controls::default(), |_, _| false);
    assert!(ship.state().pose == held && ship.state().course.is_some());
    ship.physics.hold(ship.id, false);
    ship.until(5.0, Controls::default(), |_, _| false);
    assert!(ship.state().height_m > 5.0);

    let mut ship = standing("freighter", freighter());
    let engines = |ship: &mut Flown, on: bool| {
        *ship.physics.controls_mut(ship.id).unwrap() = Controls {
            engines: on,
            ..Controls::default()
        };
    };
    engines(&mut ship, false);
    while !ship.state().asleep {
        ship.physics.step(DT_S, &Turning);
        ship.t += DT_S;
        assert!(ship.t < 60.0);
    }
    needs(&ship, orbit);
    assert!(ship.state().asleep);
    engines(&mut ship, true);
    assert!(set(&mut ship).is_ok());
    ship.until(5.0, Controls::default(), |_, _| false);
    assert!(ship.state().height_m > 5.0);
}

#[test]
fn a_course_beyond_the_tank_is_refused() {
    let mut ship = standing("freighter", freighter());
    let needs_kg = needs(&ship, to_berth());
    ship.physics.load(ship.id, 0.5 * needs_kg, 0.0);
    let refused = ship.physics.set_course(ship.id, to_berth(), &Turning);
    println!("{refused:?}");
    let Err(Refusal::Fuel { needs_kg, has_kg }) = refused else {
        panic!("{refused:?}")
    };
    assert!(needs_kg > has_kg && has_kg > 0.0);
    assert!(ship.state().course.is_none());
}

/// The planet with ground that rises to `high_m` further than `side_m` to the starboard of a line
/// through a place, and for a canyon to port as well.
#[derive(Clone, Copy)]
struct Walls {
    starboard: DVec3,
    side_m: f64,
    high_m: f64,
    both: bool,
}

impl Walls {
    fn at(pose: &Pose, side_m: f64, high_m: f64, both: bool) -> Self {
        Self {
            starboard: pose.dir_out(DVec3::X),
            side_m,
            high_m,
            both,
        }
    }
}

impl Surroundings for Walls {
    fn gravity_m_s2(&self, p_m: DVec3, v_m_s: DVec3) -> DVec3 {
        Turning.gravity_m_s2(p_m, v_m_s)
    }

    fn air_density_kg_m3(&self, p_m: DVec3) -> f64 {
        Turning.air_density_kg_m3(p_m)
    }

    fn above_water_m(&self, _: DVec3) -> Option<f64> {
        None
    }

    fn above_ground_m(&self, p_m: DVec3) -> f64 {
        let x = p_m.dot(self.starboard);
        let x = if self.both { x.abs() } else { x };
        let wall = if x > self.side_m { self.high_m } else { 0.0 };
        Turning.above_ground_m(p_m) - wall
    }

    fn globe(&self) -> Option<Globe> {
        Some(Globe {
            clear_m: self.high_m,
            ..Turning::GLOBE
        })
    }
}

fn arrived(ship: &Flown) {
    assert_eq!(ship.state().course_end, Some(CourseEnd::Arrived));
}

#[test]
fn from_behind_the_planet() {
    let (up, ahead) = valley();
    let up = up.normalize();
    let globe = Turning::GLOBE;
    let clear_m = 3000.0;
    let mut ship = Flown::new(
        "freighter",
        freighter(),
        Turning::at(-up, 5000.0, ahead),
        DVec3::ZERO,
    );
    let start = ship.state().pose;
    ship.around = Box::new(Walls::at(&start, f64::INFINITY, clear_m, false));
    Turning::lay(&mut ship.physics, up);
    let course = Course::Land {
        at_m: up * globe.radius_m,
        ahead,
    };
    let needs_kg = needs(&ship, course);
    let mut low = f64::INFINITY;
    let trip = fly(&mut ship, course, 1500.0, |s, now| {
        let at = s.state().pose.position_m.normalize();
        let away = RealField::atan2(at.cross(up).length(), at.dot(up)) * globe.radius_m;
        if away > 5000.0 {
            low = low.min(now.height);
        }
    });
    println!("@ lowest far from the place: {low:.0} m");
    arrived(&ship);
    assert!(low > clear_m);
    foretold(&trip, needs_kg);
}

#[test]
fn out_of_a_canyon_and_beside_a_cliff() {
    let (up, ahead) = valley();
    for (what, both) in [("canyon", true), ("cliff", false)] {
        for speed in [0.0, 40.0] {
            let pose = Turning::at(up, if speed > 0.0 { 60.0 } else { 1.5 }, ahead);
            let bow = pose.dir_out(DVec3::NEG_Z);
            let walls = Walls::at(&pose, 30.0, 800.0, both);
            let mut ship = Flown::new("freighter", freighter(), pose, bow * speed);
            ship.around = Box::new(walls);
            Turning::lay(&mut ship.physics, up);
            let mut clear = f64::INFINITY;
            let orbit = Course::Orbit { height_m: 40_000.0 };
            let around = walls;
            ship.physics.set_course(ship.id, orbit, &around).unwrap();
            while ship.state().height_m < 5000.0 {
                ship.step(Controls::default());
                if ship.state().height_m > 2.0 {
                    clear = clear.min(clearance_m(&ship));
                }
                assert!(ship.t < 200.0 && !ship.state().hull_on_ground);
            }
            println!("@ {what} at {speed} m/s: out with {clear:.1} m of room");
            assert!(clear > 1.0);
            // And back down between the walls.
            let down = Course::Land {
                at_m: up.normalize() * Turning::GLOBE.radius_m,
                ahead,
            };
            let mut clear = f64::INFINITY;
            fly(&mut ship, down, 300.0, |s, _| {
                if s.state().height_m > 2.0 {
                    clear = clear.min(clearance_m(s));
                }
            });
            println!("@ {what} at {speed} m/s: back with {clear:.1} m of room");
            arrived(&ship);
            assert!(clear > 1.0 && ship.state().touchdowns == 1);
        }
    }
}

#[test]
fn with_a_full_hold_and_with_half_an_engine() {
    for what in ["full hold", "half an engine"] {
        let mut ship = standing("freighter", freighter());
        if what == "full hold" {
            ship.physics.load(ship.id, 10_000.0, 12_000.0);
        } else {
            ship.physics.limit_thruster(ship.id, 0, 0.5);
        }
        let needs_kg = needs(&ship, to_berth());
        let trip = fly(&mut ship, to_berth(), 900.0, |_, _| {});
        let (metres, speed, degrees) = off(&ship, &berth());
        println!("@ {what}: {metres:.2} m, {speed:.2} m/s, {degrees:.2} degrees");
        arrived(&ship);
        assert!(metres < 0.3 && speed < 0.3 && degrees < 1.0);
        foretold(&trip, needs_kg);
        let (up, ahead) = valley();
        let down = Course::Land {
            at_m: up.normalize() * Turning::GLOBE.radius_m,
            ahead,
        };
        fly(&mut ship, down, 900.0, |_, _| {});
        arrived(&ship);
        println!("@ {what}: down at {:.2} m/s", ship.state().touchdown_m_s);
        assert!(ship.state().touchdown_m_s < 1.0);
    }
}

#[test]
fn another_ship_flies_courses() {
    let mut ship = standing("courier", courier());
    let place = ship.state().pose;
    fly(
        &mut ship,
        Course::Orbit { height_m: 40_000.0 },
        900.0,
        |_, _| {},
    );
    arrived(&ship);
    let down = Course::Land {
        at_m: place.position_m.normalize() * Turning::GLOBE.radius_m,
        ahead: place.dir_out(DVec3::NEG_Z),
    };
    fly(&mut ship, down, 1500.0, |_, _| {});
    arrived(&ship);
}

/// Takes the ship back in every phase, sees it hold, and sends it on again.
#[test]
fn taking_over_in_every_phase() {
    let mut ship = standing("freighter", freighter());
    let place = ship.state().pose;
    let down = Course::Land {
        at_m: place.position_m.normalize() * Turning::GLOBE.radius_m,
        ahead: place.dir_out(DVec3::NEG_Z),
    };
    let mut flown = Vec::new();
    for (name, course) in [
        ("orbit", Course::Orbit { height_m: 40_000.0 }),
        ("berth", to_berth()),
        ("valley", down),
    ] {
        let mut taken: Vec<Phase> = Vec::new();
        // A pilot who slows down from near the main ship by hand burns most of a tank.
        ship.physics.load(ship.id, 10_000.0, 0.0);
        ship.physics.set_course(ship.id, course, &Turning).unwrap();
        let (mut since, mut phase) = (ship.t, None);
        let t = ship.t;
        while let Some(progress) = ship.state().course {
            assert!(ship.t - t < 1500.0, "{name} {progress:?}");
            let lands = name == "valley" && ship.state().height_m < 200.0;
            ship.physics.controls_mut(ship.id).unwrap().gear_down = lands;
            let last = ship.step(Controls::default());
            if phase != Some(progress.phase) {
                (since, phase) = (ship.t, Some(progress.phase));
            }
            if taken.contains(&progress.phase) || ship.t < since + 1.5 {
                continue;
            }
            taken.push(progress.phase);
            // Every other one by a key.
            let key = taken.len().is_multiple_of(2);
            let press = Controls {
                turn: 0.1,
                ..Controls::default()
            };
            if !key {
                ship.physics.end_course(ship.id);
            }
            let (mut before, mut step) = (last.accel, 0.0_f64);
            let now = ship.until(
                if key { 0.1 } else { 0.01 },
                if key { press } else { Controls::default() },
                |_, now| {
                    step = step.max((now.accel - before).length());
                    before = now.accel;
                    false
                },
            );
            assert_eq!(ship.state().course_end, Some(CourseEnd::TakenBack));
            let held = now;
            let mut climb = f64::INFINITY;
            let mut sees = |now: &Moment| {
                step = step.max((now.accel - before).length());
                before = now.accel;
                climb = now.climb.abs();
                climb < 0.5
            };
            ship.until(200.0, Controls::default(), |_, now| sees(now));
            if held.star > held.round {
                // Faster than a pilot's engines hold down: it rises while it slows down first.
                ship.until(300.0, Controls::default(), |_, now| {
                    sees(now);
                    now.star - now.round < 5.0
                });
                ship.until(300.0, Controls::default(), |_, now| sees(now));
            }
            // The hold takes back the last metres of a stop.
            ship.until(30.0, Controls::default(), |_, now| {
                sees(now);
                false
            });
            println!(
                "@ {name} {:?}: from {:.0} m, {:.0} m/s: accel changes by {step:.2}, climb {climb:.2}, {:?}",
                progress.phase,
                held.height,
                held.speed,
                ship.state().mode
            );
            // The level speed is kept, but for one above that of an orbit: it goes down to the
            // speed of the orbit there (D94).
            let last = ship.step(Controls::default());
            println!(
                "@ level {:.0} then {:.0} m/s, star {:.0} of {:.0}",
                held.level, last.level, last.star, last.round
            );
            if held.star > held.round {
                // Seen from the weight: low down the spin counts only in part, and the ship follows
                // the speed at which it weighs nothing there.
                let state = ship.state();
                let (at, v) = (state.pose.position_m, state.velocity_m_s);
                let (r, up) = (at.length(), at.normalize());
                let level = v.reject_from_normalized(up).length();
                let weighs = level * level / r + Turning.gravity_m_s2(at, v).dot(up);
                let over = weighs * r / (last.star + last.round);
                println!("@ {over:.1} m/s over the orbit");
                assert!(over.abs() < 5.0);
            } else if held.level > 60.0 {
                // A slower one goes on where it faces.
                assert!(last.level > held.level - 10.0);
            }
            // The push of a course builds up by 0.83 m/s2 in a step.
            assert!(step < 1.0 && climb < 0.5);
            ship.physics.load(ship.id, 10_000.0, 0.0);
            if let Err(e) = ship.physics.set_course(ship.id, course, &Turning) {
                panic!("{name}: {e}");
            }
            phase = None;
        }
        println!(
            "@ {name}: taken in {taken:?}, {:.0} kg left",
            ship.state().fuel_kg
        );
        arrived(&ship);
        flown.extend(taken);
    }
    for phase in [
        Phase::Lift,
        Phase::Climb,
        Phase::Go,
        Phase::TurnRound,
        Phase::Brake,
        Phase::Approach,
        Phase::Settle,
    ] {
        assert!(flown.contains(&phase), "{phase:?}");
    }
}

#[test]
fn a_course_ends_with_the_engines_off_and_over_a_slope() {
    let (up, ahead) = valley();
    let up = up.normalize();
    let pose = Turning::at(up, 1000.0, ahead);
    let mut ship = Flown::new("freighter", freighter(), pose, DVec3::ZERO);
    let origin = up * Turning::GLOBE.radius_m;
    // 35 degrees, far more than a ship stands on.
    let (x, z) = (pose.dir_out(DVec3::X), pose.dir_out(DVec3::Z));
    let corner = |a: f64, c: f64| (x * a + z * c + up * (0.7 * a)).as_vec3();
    let corners = [
        corner(-60.0, -60.0),
        corner(-60.0, 60.0),
        corner(60.0, -60.0),
        corner(60.0, 60.0),
    ];
    let slope = Ground::build(origin, &corners, &[[0, 1, 2], [2, 1, 3]]);
    ship.physics.set_ground(GroundKey([7, 7, 7, 7]), slope);
    let down = Course::Land {
        at_m: origin,
        ahead,
    };
    fly(&mut ship, down, 200.0, |_, _| {});
    assert_eq!(ship.state().course_end, Some(CourseEnd::CannotLand));
    let now = ship.until(20.0, Controls::default(), |_, _| false);
    println!(
        "@ over the slope: {:?}, climb {:.2}",
        ship.state().mode,
        now.climb
    );
    assert!(!ship.state().hull_on_ground && now.climb.abs() < 0.2);

    ship.physics
        .set_course(ship.id, to_berth(), &Turning)
        .unwrap();
    ship.until(3.0, Controls::default(), |_, _| false);
    assert!(ship.state().course.is_some());
    ship.physics.controls_mut(ship.id).unwrap().engines = false;
    ship.physics.step(DT_S, &Turning);
    assert_eq!(ship.state().course_end, Some(CourseEnd::TakenBack));
}

/// The goal is almost straight up, and the brakes push the ship down: it hangs on its head and keeps
/// its bow where it was.
#[test]
fn a_hop_straight_up_does_not_roll_or_pass_its_goal() {
    let to = berth().position_m;
    let from = Turning::at(to + DVec3::new(0.0, -1300.0, 1000.0), 344_000.0, DVec3::Z);
    let mut ship = Flown::new("freighter", freighter(), from, DVec3::new(0.0, 40.0, -30.0));
    let (mut past, mut off) = (f64::NEG_INFINITY, 0.0_f64);
    let mut lay = false;
    let trip = fly(&mut ship, to_berth(), 200.0, |s, _| {
        let state = s.state();
        past = past.max(state.pose.position_m.length() - to.length());
        let braking = state.course.is_some_and(|c| c.phase == Phase::Brake);
        if braking && s.inside().off_rad.length() < 0.1 {
            lay = true;
        }
        // With a small push left it turns level again.
        if braking && lay && s.inside().wished_m_s2.length() > 2.0 {
            off = off.max(s.inside().off_rad.length());
        }
    });
    arrived(&ship);
    println!(
        "@ hop: {:.0} s, past by {past:.1} m, off by {off:.2}",
        trip.seconds
    );
    assert!(past < 5.0 && lay && off < 0.3);
}

/// A small planet that stands still, all its land at one height, and thin air.
#[derive(Clone, Copy)]
struct Small {
    land_m: f64,
}

impl Small {
    const R: f64 = 10_000.0;
}

impl Surroundings for Small {
    fn gravity_m_s2(&self, p_m: DVec3, _: DVec3) -> DVec3 {
        p_m * (-G * Self::R * Self::R / p_m.length().powi(3))
    }

    fn air_density_kg_m3(&self, p_m: DVec3) -> f64 {
        1.2 * (-(p_m.length() - Self::R) / 100.0).exp()
    }

    fn above_water_m(&self, _: DVec3) -> Option<f64> {
        None
    }

    fn above_ground_m(&self, p_m: DVec3) -> f64 {
        p_m.length() - Self::R - self.land_m
    }

    fn globe(&self) -> Option<Globe> {
        Some(Globe {
            radius_m: Self::R,
            mu_m3_s2: G * Self::R * Self::R,
            spin_rad_s: DVec3::ZERO,
            clear_m: 9147.0,
            free_m: 9147.0,
        })
    }
}

/// The digger's box: 2 t on four fixed engines canted to the middle, no jets.
fn digger() -> ShipDesc {
    let mut desc = boxy();
    let hull = ShipBox {
        centre_m: DVec3::new(0.0, 1.5, 0.0),
        half_m: DVec3::new(2.5, 1.5, 3.0),
    };
    desc.dry_mass_kg = 1800.0;
    desc.inertia_half_m = hull.half_m;
    desc.hull = vec![hull];
    desc.floats = vec![hull];
    for engine in &mut desc.thrusters {
        let x = engine.position_m.x;
        engine.position_m = DVec3::new(x, 1.5, engine.position_m.z.signum() * 2.5);
        engine.direction = DVec3::new(-x.signum() * 0.198_67, 0.980_07, 0.0).normalize();
        engine.max_n = 10_000.0;
    }
    for leg in &mut desc.legs {
        leg.hip_m.z = leg.hip_m.z.signum() * 2.5;
        leg.spring_n_m = 4.0e4;
        leg.damping_n_s_m = 2.7e3;
    }
    desc.air = AirShape {
        drag_area_m2: DVec3::new(6.0, 10.0, 4.0),
        centre_m: hull.centre_m,
        spin_damping_n_m_s: 5.0e3,
        lift_area_m2: 0.0,
    };
    desc.tank = Tank {
        capacity_kg: 200.0,
        centre_m: hull.centre_m,
        burn_kg_n_s: 5.0e-6,
        reserve_thrust: 0.6,
    };
    desc.handling = Handling {
        fast: Some(FastFlight {
            accel_m_s2: 10.0,
            top_m_s: 1000.0,
        }),
        ..Handling::default()
    };
    desc
}

impl Small {
    /// The box as high as told over the land, still.
    fn over(self, up: DVec3, height_m: f64) -> Flown {
        let up = up.normalize();
        let pose = Pose::body_fixed(
            up * (Self::R + self.land_m + height_m),
            DQuat::from_rotation_arc(DVec3::Y, up),
        );
        let mut ship = Flown::new("digger", digger(), pose, DVec3::ZERO);
        ship.around = Box::new(self);
        ship
    }
}

/// The least orbit lies 1.5 km over the highest land, and the higher the land under the ship the
/// less room there is to end the climb. The box turns slowly and pushes one way only.
#[test]
fn the_least_orbit_is_reached_over_high_land_and_left_again() {
    for land_m in [0.0, 700.0, 2500.0] {
        let small = Small { land_m };
        let mut ship = small.over(DVec3::new(0.3, 1.0, 0.2), 300.0);
        let up = fly(
            &mut ship,
            Course::Orbit { height_m: 3000.0 },
            600.0,
            |_, _| {},
        );
        arrived(&ship);
        let r = ship.state().pose.position_m.length() - Small::R;
        println!("@ land {land_m}: orbit at {r:.0} m");
        assert!((r - 10_647.0).abs() < 200.0);
        assert_near("time up, share", up.seconds / up.first.left_s, 1.0, 0.15);

        let ground = DVec3::X * (Small::R + land_m);
        let corners = [
            (-200.0, -200.0),
            (-200.0, 200.0),
            (200.0, -200.0),
            (200.0, 200.0),
        ]
        .map(|(y, z)| glam::Vec3::new(0.0, y, z));
        let flat = Ground::build(ground, &corners, &[[0, 2, 1], [1, 2, 3]]);
        ship.physics.set_ground(GroundKey([1; 4]), flat);
        let course = Course::Land {
            at_m: ground,
            ahead: DVec3::Z,
        };
        let down = fly(&mut ship, course, 900.0, |_, _| {});
        arrived(&ship);
        assert_near(
            "time down, share",
            down.seconds / down.first.left_s,
            1.0,
            // Engines that push one way only take the box over its place later than a point.
            0.2,
        );
        assert!(ship.state().touchdown_m_s < 1.0);
    }
}

#[test]
fn an_orbit_faster_than_the_ship_is_refused() {
    let mut desc = freighter();
    desc.handling.fast.as_mut().unwrap().top_m_s = 1000.0;
    let mut ship = standing("freighter", desc);
    let orbit = Course::Orbit { height_m: 40_000.0 };
    let refused = ship.physics.set_course(ship.id, orbit, &Turning);
    println!("@ {}", refused.unwrap_err());
    let Err(Refusal::TooSlow { needs_m_s, top_m_s }) = refused else {
        panic!("{refused:?}")
    };
    // The planet turns along: some 1,610 m/s against the stars are less over the ground.
    assert!((1000.0..1620.0).contains(&needs_m_s) && top_m_s == 1000.0);
    assert!(ship.state().course.is_none());
    // It gets to the berth, only later.
    let trip = fly(&mut ship, to_berth(), 900.0, |_, _| {});
    arrived(&ship);
    assert_near("time, share", trip.seconds / trip.first.left_s, 1.0, 0.15);
}

/// Fixed engines without jets cannot move the box aside while it lies in a pose: the course gives
/// up. Low over the planet the ship then stops, far up it keeps its speed over the ground.
#[test]
fn a_course_without_progress_ends() {
    for (name, r, high_m, around) in [
        ("far up", Small::R, 20_000.0, None),
        (
            "low",
            Turning::GLOBE.radius_m,
            5000.0,
            Some(Box::new(Turning)),
        ),
    ] {
        let mut ship = Small { land_m: 0.0 }.over(DVec3::Y, 0.0);
        let still = around.is_none();
        if let Some(around) = around {
            ship.around = around;
        }
        let up = DVec3::new(0.0, 1.0, if still { 0.3 } else { 0.01 }).normalize();
        let start = Pose::body_fixed(
            up * (r + high_m - 1000.0),
            DQuat::from_rotation_arc(DVec3::Y, up),
        );
        ship.physics.place(ship.id, start, DVec3::ZERO);
        let pose = Pose::body_fixed(DVec3::Y * (r + high_m), DQuat::IDENTITY);
        let from_m = DVec3::X * 60.0;
        let mut level = 0.0;
        fly(&mut ship, Course::Meet { pose, from_m }, 900.0, |_, now| {
            level = now.level
        });
        assert_eq!(ship.state().course_end, Some(CourseEnd::NoProgress));
        let now = ship.until(30.0, Controls::default(), |_, _| false);
        println!(
            "@ {name}: from {level:.2} m/s, holds at {:.2} m/s",
            now.level
        );
        let holds = if still { level } else { 0.0 };
        assert!((now.level - holds).abs() < 0.5 && now.climb.abs() < 0.5);
    }
}

/// Without thrust a ship in orbit gets nowhere. The course ends and the ship stays in its orbit.
#[test]
fn a_course_that_gives_up_in_orbit_stays_there() {
    let mut desc = freighter();
    desc.tank.reserve_thrust = 0.0;
    let mut ship = in_orbit("freighter", desc, valley());
    let higher = Course::Orbit { height_m: 60_000.0 };
    ship.physics.set_course(ship.id, higher, &Turning).unwrap();
    ship.physics.load(ship.id, 0.0, 0.0);
    ship.until(900.0, Controls::default(), |s, _| {
        s.state().course.is_none()
    });
    assert_eq!(ship.state().course_end, Some(CourseEnd::NoProgress));
    ship.physics.load(ship.id, 10_000.0, 0.0);
    let now = ship.until(60.0, Controls::default(), |_, _| false);
    println!(
        "@ gave up at {:.0} s, a minute later {:?} at {:.0} m, {:.0} of {:.0} m/s",
        ship.t, now.mode, now.height, now.star, now.round
    );
    assert!((now.star - now.round).abs() < 20.0 && now.height > 30_000.0);
}

/// A pose near the ground may have a mountain in the way, and a ship that hardly climbs would take
/// hours.
#[test]
fn a_course_that_would_not_get_there_is_refused() {
    let mut ship = standing("freighter", freighter());
    let up = DVec3::Y * Turning::GLOBE.radius_m;
    let meets = |high_m: f64, from_m: DVec3| Course::Meet {
        pose: Pose::body_fixed(up + DVec3::Y * high_m, DQuat::IDENTITY),
        from_m,
    };
    for (course, goes) in [
        (meets(f64::NAN, DVec3::ZERO), false),
        (
            Course::Orbit {
                height_m: f64::INFINITY,
            },
            false,
        ),
        (meets(1400.0, DVec3::ZERO), false),
        (meets(1600.0, DVec3::Y * -200.0), false),
        (meets(1600.0, DVec3::X * 60.0), true),
    ] {
        let asked = ship.physics.course_needs(ship.id, course, &Turning);
        println!("@ {course:?}: {asked:?}");
        assert_eq!(asked.is_ok(), goes);
        if !goes {
            let set = ship.physics.set_course(ship.id, course, &Turning);
            assert_eq!((asked, set), (Err(Refusal::NoWay), Err(Refusal::NoWay)));
        }
    }
    let mut desc = freighter();
    if let Some(fast) = &mut desc.handling.fast {
        fast.top_m_s = 30.0;
    }
    let slow = standing("slow", desc);
    let asked = (slow.physics).course_needs(slow.id, to_berth(), &Turning);
    println!("@ slow: {asked:?}");
    assert_eq!(asked, Err(Refusal::NoWay));
}

/// A course set after half a lap starts from the acceleration there is then.
#[test]
fn a_course_from_an_orbit_starts_without_a_kick() {
    let (up, ahead) = valley();
    let down = Course::Land {
        at_m: up.normalize() * Turning::GLOBE.radius_m,
        ahead,
    };
    let higher = Course::Orbit { height_m: 60_000.0 };
    for (name, course) in [("land", down), ("berth", to_berth()), ("orbit", higher)] {
        let mut ship = in_orbit("freighter", freighter(), valley());
        ship.until(663.0, Controls::default(), |_, _| false);
        let mut last = ship.step(Controls::default()).accel;
        ship.physics.set_course(ship.id, course, &Turning).unwrap();
        let (mut jump, mut soon) = (0.0_f64, 0.0);
        let t = ship.t;
        let first = last;
        ship.until(5.0, Controls::default(), |s, now| {
            jump = jump.max((now.accel - last).length());
            last = now.accel;
            if s.t < t + 0.1 {
                soon = (now.accel - first).length();
            }
            false
        });
        println!("@ {name}: accel changes by {jump:.2} in a step, by {soon:.2} in 0.1 s");
        assert!(ship.state().course.is_some() && jump < 1.0 && soon < 4.0);
    }
}

/// What a whole course told of itself.
struct Told {
    name: &'static str,
    /// Share done at the start and after every step.
    done: Vec<f64>,
    /// Every five seconds the place of the ship and the way ahead.
    ways: Vec<(DVec3, Vec<DVec3>)>,
    goal: Course,
}

/// Flies a course to its end and keeps what it tells.
fn listen(ship: &mut Flown, name: &'static str, goal: Course) -> Told {
    let mut told = Told {
        name,
        done: vec![],
        ways: vec![],
        goal,
    };
    assert!(ship.physics.way_ahead(ship.id).is_empty());
    let trip = fly(ship, goal, 1500.0, |s, _| {
        let Some(progress) = s.state().course else {
            return;
        };
        if told.done.len().is_multiple_of(600) {
            let at = s.state().pose.position_m;
            told.ways.push((at, s.physics.way_ahead(s.id)));
        }
        told.done.push(progress.done);
    });
    told.done.insert(0, trip.first.done);
    arrived(ship);
    assert!(ship.physics.way_ahead(ship.id).is_empty());
    let last = told.done.last().unwrap();
    println!("@ {name}: {:.1} s, done {last:.4}", trip.seconds);
    told
}

/// The three courses one after the other, the main ship from the ground, and courses from odd
/// places. Flown once for all tests of what a course tells.
fn told() -> &'static [Told] {
    static TOLD: std::sync::OnceLock<Vec<Told>> = std::sync::OnceLock::new();
    TOLD.get_or_init(|| {
        let (up, ahead) = valley();
        let up = up.normalize();
        let down = Course::Land {
            at_m: up * Turning::GLOBE.radius_m,
            ahead,
        };
        let orbit = Course::Orbit { height_m: 40_000.0 };
        let mut ship = standing("freighter", freighter());
        let mut told = vec![
            listen(&mut ship, "orbit", orbit),
            listen(&mut ship, "berth from orbit", to_berth()),
            listen(&mut ship, "valley", down),
            listen(&mut ship, "berth from the ground", to_berth()),
        ];

        let mut at = |name, pose: Pose, goal| {
            let mut ship = Flown::new("freighter", freighter(), pose, DVec3::ZERO);
            Turning::lay(&mut ship.physics, up);
            told.push(listen(&mut ship, name, goal));
        };
        let berth = berth();
        let beside = berth.position_m + berth.dir_out(DVec3::X) * 60.0;
        let beside = Pose::body_fixed(beside, berth.orientation);
        at("beside the berth", beside, to_berth());
        let aside = up * Turning::GLOBE.radius_m + up.any_orthonormal_vector() * 50.0;
        at("50 m aside", Turning::at(aside, 30.0, ahead), down);
        let mut ship = in_orbit("freighter", freighter(), (-up, ahead));
        Turning::lay(&mut ship.physics, up);
        told.push(listen(&mut ship, "valley from the far side", down));
        told
    })
}

#[test]
fn the_share_done_never_falls() {
    for Told { name, done, .. } in told() {
        assert!(done[0] < 0.01 && done[1] < 0.01, "{name}");
        assert!(done.windows(2).all(|d| d[0] <= d[1]), "{name}");
        let last = *done.last().unwrap();
        assert!(last > 0.97 && last < 1.0, "{name}: {last}");
    }
}

#[test]
fn the_share_done_keeps_going() {
    let still = (5.0 / DT_S).round() as usize;
    for Told { name, done, .. } in told() {
        let jump = done.windows(2).map(|d| d[1] - d[0]).fold(0.0, f64::max);
        let least = (done.windows(still + 1).enumerate())
            .map(|(i, d)| (d[still] - d[0], i))
            .fold((1.0, 0), |a, b| if b.0 < a.0 { b } else { a });
        let (least, i) = least;
        println!(
            "@ {name}: at most {jump:.5} in a step, at least {least:.6} in 5 s from {:.1} s of {:.1} on, at {:.4}",
            i as f64 * DT_S,
            done.len() as f64 * DT_S,
            done[i.min(done.len() - 1)],
        );
        assert!(jump < 0.03 && least > 0.0, "{name}");
    }
}

#[test]
fn the_way_ahead_leads_from_the_ship_to_the_goal() {
    let radius_m = Turning::GLOBE.radius_m;
    for Told {
        name, ways, goal, ..
    } in told()
    {
        for (at, way) in ways {
            assert!((2..=128).contains(&way.len()), "{name}");
            assert!(way[0].distance(*at) < 1.0, "{name}");
            let last = way[way.len() - 1];
            let off = match goal {
                Course::Orbit { height_m } => (last.length() - radius_m - height_m).abs(),
                Course::Meet { pose, .. } => last.distance(pose.position_m),
                Course::Land { at_m, .. } => last.distance(*at_m),
            };
            assert!(off < 200.0, "{name}: {off}");
            let gaps: Vec<f64> = way.windows(2).map(|w| w[0].distance(w[1])).collect();
            let whole: f64 = gaps.iter().sum();
            let widest = gaps.iter().copied().fold(0.0, f64::max);
            assert!(widest <= whole / 20.0, "{name}: {widest} of {whole}");
            // The ship stands on the mean radius, give or take the bend of its ground.
            assert!(way.iter().all(|p| p.length() > radius_m - 1.0), "{name}");
        }
    }
}

#[test]
fn a_new_course_begins_at_nothing() {
    let mut ship = standing("freighter", freighter());
    let orbit = Course::Orbit { height_m: 40_000.0 };
    let half_way = |ship: &mut Flown| {
        ship.until(300.0, Controls::default(), |s, _| {
            s.state().course.is_none_or(|c| c.done > 0.5)
        });
        assert!(ship.state().course.is_some_and(|c| c.done > 0.5));
    };
    let begins = |ship: &mut Flown, course| {
        let set = ship.physics.set_course(ship.id, course, &Turning).unwrap();
        assert_eq!(set.done, 0.0);
        ship.step(Controls::default());
        let done = ship.state().course.unwrap().done;
        assert!(done < 0.01, "{done}");
    };
    begins(&mut ship, orbit);
    half_way(&mut ship);
    ship.physics.end_course(ship.id);
    assert!(ship.physics.way_ahead(ship.id).is_empty());
    begins(&mut ship, orbit);
    half_way(&mut ship);
    // In place of the one that still runs.
    begins(&mut ship, to_berth());
}

/// One line of a path, ten a second.
#[derive(Debug, Clone, Copy)]
struct Point {
    now: Moment,
    phase: Phase,
    /// Speed towards the point that the way leads to before its last stretch.
    towards: f64,
    nose_deg: f64,
    /// The push to starboard of the way against the stars, in m/s2.
    aside: f64,
}

struct Path {
    name: &'static str,
    trip: Trip,
    needs_kg: f64,
    points: Vec<Point>,
    state: ShipState,
    /// The furthest that the ship was beyond the hatch.
    past_m: f64,
}

/// Flies a course and keeps its path.
fn path(ship: &mut Flown, name: &'static str, course: Course) -> Path {
    let needs_kg = needs(ship, course);
    let begin = ship.t;
    let mut points: Vec<Point> = vec![];
    let mut past_m = f64::NEG_INFINITY;
    let trip = fly(ship, course, 1500.0, |s, now| {
        let state = s.state();
        let at = state.pose.position_m;
        if let Course::Meet { pose, from_m } = course {
            let off = pose.position_m - at;
            if off.length() < 60.0 {
                past_m = past_m.max(off.dot(from_m.normalize()));
            }
        }
        let is_due = points.len() as f64 * 0.1 <= s.t - begin;
        let Some(progress) = state.course.filter(|_| is_due) else {
            return;
        };
        let up = at.normalize();
        let line = match course {
            Course::Meet { pose, from_m } => pose.position_m + from_m - at,
            Course::Land { at_m, .. } => at_m - at,
            Course::Orbit { .. } => up,
        };
        let star = state.velocity_m_s + Turning::GLOBE.spin_rad_s.cross(at);
        points.push(Point {
            aside: now.accel.dot(star.cross(up).normalize_or_zero()),
            now: Moment {
                t: now.t - begin,
                ..*now
            },
            phase: progress.phase,
            towards: state.velocity_m_s.dot(line.normalize_or(up)),
            nose_deg: (state.pose.dir_out(DVec3::NEG_Z).dot(up))
                .asin()
                .to_degrees(),
        });
    });
    Path {
        name,
        trip,
        needs_kg,
        points,
        state: ship.state().clone(),
        past_m,
    }
}

/// To orbit, on to the main ship and home, the straight way to the main ship and the one from there
/// to orbit, on a planet with land as high as the shipped one has somewhere else.
fn all_paths(desc: &ShipDesc, cargo_kg: f64, half: bool) -> [Path; 5] {
    let (up, ahead) = valley();
    let down = Course::Land {
        at_m: up.normalize() * Turning::GLOBE.radius_m,
        ahead,
    };
    let pose = berth();
    let to_dock = Course::Meet {
        pose,
        from_m: pose.dir_out(DVec3::X) * 40.0,
    };
    let ready = || {
        let mut ship = standing("freighter", desc.clone());
        let high = Walls::at(&ship.state().pose, f64::INFINITY, 8554.0, false);
        ship.around = Box::new(high);
        ship.physics.load(ship.id, 10_000.0, cargo_kg);
        if half {
            ship.physics.limit_thruster(ship.id, 0, 0.5);
        }
        ship
    };
    std::thread::scope(|scope| {
        let direct = scope.spawn(|| path(&mut ready(), "valley to dock", to_dock));
        let mut ship = ready();
        let orbit = path(&mut ship, "orbit", Course::Orbit { height_m: 40_000.0 });
        let dock = path(&mut ship, "orbit to dock", to_dock);
        // As the engine lets it go.
        let leaves = |ship: &mut Flown| {
            let out = pose.dir_out(DVec3::X);
            let away = Pose::body_fixed(pose.position_m + out * 15.0, pose.orientation);
            ship.physics.dock(ship.id, away);
            ship.physics.undock(ship.id, out * 3.0);
            ship.physics.load(ship.id, 10_000.0, cargo_kg);
        };
        let back = scope.spawn(move || {
            let mut ship = ready();
            leaves(&mut ship);
            path(
                &mut ship,
                "dock to orbit",
                Course::Orbit { height_m: 40_000.0 },
            )
        });
        leaves(&mut ship);
        let home = path(&mut ship, "dock to valley", down);
        let last = [direct.join().unwrap(), back.join().unwrap()];
        let [direct, back] = last;
        [orbit, dock, home, direct, back]
    })
}

/// Those of the hauler as it is, flown once.
fn paths() -> &'static [Path; 5] {
    static PATHS: std::sync::OnceLock<[Path; 5]> = std::sync::OnceLock::new();
    PATHS.get_or_init(|| all_paths(&freighter(), 0.0, false))
}

fn all_arrived(paths: &[Path; 5], hard_m_s: f64) {
    for p in paths {
        assert_eq!(p.state.course_end, Some(CourseEnd::Arrived), "{}", p.name);
        assert!(p.state.touchdown_m_s < hard_m_s, "{}", p.name);
    }
}

#[test]
fn the_plan_and_the_flight_agree() {
    for p in paths() {
        let (flown_s, told_s) = (p.trip.seconds, p.trip.first.left_s);
        let (burnt, told) = (p.trip.burnt_kg, p.needs_kg / 1.1);
        println!(
            "@ {}: {flown_s:.1} s of {told_s:.1}, {burnt:.0} kg of {told:.0}",
            p.name
        );
        assert_near(p.name, flown_s, told_s, (0.05 * told_s).max(6.0));
        assert_near(p.name, burnt / told, 1.0, 0.1);
    }
}

/// Who walks about aboard and looks out feels no push come or go at once, and sees no way flown
/// twice.
#[test]
fn the_path_is_calm() {
    let fast = freighter().handling.fast.unwrap();
    for p in paths() {
        let high = p.points.iter().map(|q| q.now.height);
        let highest = high.fold(0.0, f64::max);
        let mut wildest = (0.0, 0.0);
        for pair in p.points.windows(2) {
            let (a, b) = (&pair[0], &pair[1]);
            let per_s = (b.now.accel - a.now.accel).length() / (b.now.t - a.now.t);
            if per_s > wildest.0 {
                wildest = (per_s, a.now.t);
            }
        }
        println!(
            "@ {}: {highest:.0} m up, {:.1} m past, push by {:.0} m/s3 at {:.1} s",
            p.name, p.past_m, wildest.0, wildest.1
        );
        let mut last = 0.0_f64;
        for q in &p.points {
            let (t, climb) = (q.now.t, q.now.climb);
            if p.name == "orbit" && q.now.height > 1.0 {
                let least = if q.now.height < 39_800.0 { 0.0 } else { -1.0 };
                assert!(climb > least, "{} at {t:.1}: {climb}", p.name);
            }
            // Once under way it goes towards its goal until the last stretch.
            if (Phase::Climb..Phase::Approach).contains(&q.phase) && !p.name.ends_with("orbit") {
                last = last.max(q.towards);
                assert!(
                    last < 30.0 || q.towards > 0.0,
                    "{} at {t:.1}: {}",
                    p.name,
                    q.towards
                );
            }
        }
        assert!(p.name != "orbit" || highest < 40_500.0, "{highest}");
        assert!(p.past_m < 5.0, "{}: {}", p.name, p.past_m);
        // The turn of the hull and the lag of the engines add a little to the push that builds up.
        let most = 1.2 * fast.accel_m_s2 / crate::fast::BUILD_UP_S;
        assert!(wildest.0 <= most, "{}: {wildest:?}", p.name);
    }
}

/// Greatest pushes with a dip of `deep` or more between them, by time.
fn pushes(points: &[Point], deep: f64) -> Vec<(f64, f64)> {
    let mut found = vec![];
    let (mut top, mut low, mut rises) = ((0.0, 0.0), 0.0_f64, true);
    for q in points {
        let a = q.now.accel.length();
        if rises {
            if a > top.0 {
                top = (a, q.now.t);
            } else if a < top.0 - deep {
                found.push(top);
                (low, rises) = (a, false);
            }
        } else {
            low = low.min(a);
            if a > low + deep {
                (top, rises) = ((a, q.now.t), true);
            }
        }
    }
    if rises && top.0 > deep {
        found.push(top);
    }
    found
}

/// Out of the dock and down to an orbit: the phase says so while the ship brakes, and the turn round
/// before that throws nobody from one side to the other.
#[test]
fn the_way_from_the_dock_to_an_orbit_brakes_without_a_sway() {
    let p = paths().iter().find(|p| p.name == "dock to orbit").unwrap();
    let mut brakes = 0;
    for pair in p.points.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        brakes += u32::from(a.phase != Phase::Brake && b.phase == Phase::Brake);
        if b.now.speed < a.now.speed - 1.0 {
            assert_eq!(b.phase, Phase::Brake, "slows down at {:.1} s", b.now.t);
        }
    }
    assert_eq!(brakes, 1);
    // The way out of the dock itself leads aside.
    let high = p.points.iter().filter(|q| q.now.speed > 1000.0);
    let [low, high] = high.fold([0.0_f64; 2], |[low, high], q| {
        [low.min(q.aside), high.max(q.aside)]
    });
    println!("@ aside from {low:.1} to {high:.1} m/s2");
    assert!(low.min(-high) > -15.0 && low.max(-high) > -8.0);
}

/// One push to get under way, one turn round and one braking: no pulses, and no speed gained again
/// that was braked away before.
#[test]
fn a_course_pushes_once_and_brakes_once() {
    let mut wrong = vec![];
    // In air the greatest speed allowed sets the push of a climb, and that comes in steps.
    let from_space = |p: &&Path| p.name != "orbit" && p.name != "valley to dock";
    for p in paths().iter().filter(from_space) {
        let entered = |phase| {
            let before = std::iter::once(None).chain(p.points.iter().map(|q| Some(q.phase)));
            before
                .zip(&p.points)
                .filter(|(b, q)| q.phase == phase && *b != Some(phase))
                .count()
        };
        let turns = entered(Phase::TurnRound);
        let brakes = entered(Phase::Brake);
        let speed = |q: &Point| q.now.speed;
        let top = (0..p.points.len())
            .max_by(|&a, &b| speed(&p.points[a]).total_cmp(&speed(&p.points[b])))
            .unwrap();
        // The greatest speed may lie within the turn round, where the braking already begins.
        let all = pushes(&p.points, 20.0);
        let mut least = f64::INFINITY;
        let mut again = (0.0, 0.0);
        for q in &p.points[top..] {
            least = least.min(speed(q));
            if speed(q) - least > again.0 {
                again = (speed(q) - least, q.now.t);
            }
        }
        println!(
            "@ {}: turns {turns}, brakes {brakes}, top at {:.1} s, pushes {all:.1?}, \
             {:.1} m/s again at {:.1} s",
            p.name, p.points[top].now.t, again.0, again.1
        );
        // The way to an orbit ends with the push into it.
        let gains = if p.name.ends_with("orbit") {
            1.0e9
        } else {
            5.0
        };
        if turns > 1 || brakes > 1 || all.len() > 2 || again.0 > gains {
            wrong.push(p.name);
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

#[test]
fn an_orbit_is_reached_with_the_horizon_in_view() {
    let orbit = &paths()[0];
    assert_eq!(orbit.state.course_end, Some(CourseEnd::Arrived));
    let (last, r) = (
        orbit.points.last().unwrap(),
        orbit.state.pose.position_m.length(),
    );
    let down = crate::fast::view_pitch_rad(&Turning::GLOBE, r, last.now.level).to_degrees();
    println!("@ nose {:.2}, horizon {down:.2}", last.nose_deg);
    assert_near("nose down, degrees", -last.nose_deg, down, 5.0);
}

/// With all the crates, and with one engine that gives half (D97).
#[test]
fn a_weak_ship_flies_all_five() {
    let hard_m_s = freighter().handling.hard_landing_m_s;
    all_arrived(&all_paths(&freighter(), 12_000.0, false), hard_m_s);
    all_arrived(&all_paths(&freighter(), 0.0, true), hard_m_s);
}

/// On the reserve of an empty tank a course has no fuel to count on: it is refused, and the ship
/// stays where it is.
#[test]
fn an_empty_tank_is_refused() {
    let mut ship = standing("freighter", freighter());
    ship.physics.load(ship.id, 0.0, 0.0);
    let (up, ahead) = valley();
    let home = Course::Land {
        at_m: up.normalize() * Turning::GLOBE.radius_m,
        ahead,
    };
    let refused = |ship: &mut Flown, course| {
        let answer = ship.physics.set_course(ship.id, course, &Turning);
        assert!(matches!(answer, Err(Refusal::Fuel { .. })), "{answer:?}");
        assert_eq!(ship.state().course, None);
    };
    refused(&mut ship, Course::Orbit { height_m: 40_000.0 });
    let mut ship = in_orbit("freighter", freighter(), (up, ahead));
    ship.physics.load(ship.id, 0.0, 0.0);
    refused(&mut ship, home);
}

/// A pilot who takes a climb to orbit back and holds the key for it has within 3 s no more than by
/// hand, and feels no step of it.
#[test]
fn the_strength_of_a_course_goes_with_it() {
    let hand = freighter().handling.by_hand;
    let climbs = Controls {
        up: 1.0,
        ..Controls::default()
    };
    for taken_m in [600.0, 2500.0, 8000.0, 20_000.0] {
        let mut ship = standing("freighter", freighter());
        let orbit = Course::Orbit { height_m: 40_000.0 };
        ship.physics.set_course(ship.id, orbit, &Turning).unwrap();
        let mut last = ship.until(100.0, Controls::default(), |_, now| now.height > taken_m);
        let (taken_s, mut step) = (last.t, 0.0_f64);
        let (mut accel, mut thrust) = (0.0_f64, 0.0_f64);
        ship.until(12.0, climbs, |s, now| {
            step = step.max((now.accel - last.accel).length());
            last = *now;
            if now.t > taken_s + 3.1 {
                accel = accel.max(s.inside().wished_m_s2.length());
                let engines = freighter().thrusters.into_iter().zip(&s.state().thrusters);
                let given = engines
                    .filter(|(t, _)| t.main)
                    .map(|(t, n)| t.max_n * n.thrust);
                thrust = thrust.max(given.sum());
            }
            false
        });
        println!(
            "@ taken at {taken_m} m: {accel:.1} m/s2, {:.2} MN, {step:.2} m/s2 a step",
            thrust / 1.0e6
        );
        assert_eq!(ship.state().course_end, Some(CourseEnd::TakenBack));
        assert!(accel < 1.02 * hand.accel_m_s2 && step < 1.0);
        assert!(thrust < 1.02 * hand.thrust_share * 4.5e6);
    }
}

/// The nose that a course holds down for the view goes with the course, also where the ship is in
/// its orbit already and only coasts on from there.
#[test]
fn a_ship_taken_back_in_its_orbit_keeps_nothing_of_the_course() {
    let mut ship = standing("freighter", freighter());
    let orbit = Course::Orbit { height_m: 40_000.0 };
    ship.physics.set_course(ship.id, orbit, &Turning).unwrap();
    ship.until(200.0, Controls::default(), |s, now| {
        (now.star - now.round).abs() < 1.5 && now.climb.abs() < 1.5 && s.inside().nose_rad > 0.0
    });
    assert!(ship.state().course.is_some() && ship.inside().nose_rad > 0.0);
    ship.physics.end_course(ship.id);
    ship.step(Controls::default());
    assert_eq!(ship.inside().nose_rad, 0.0);
}

/// The ship that has turned for the push of one course has yet to turn for that of the next.
#[test]
fn a_new_course_lines_up_again() {
    let mut ship = in_orbit("freighter", freighter(), valley());
    for replaced in [true, false] {
        ship.physics.load(ship.id, 10_000.0, 0.0);
        ship.physics
            .set_course(ship.id, to_berth(), &Turning)
            .unwrap();
        ship.until(60.0, Controls::default(), |s, _| s.inside().lined_up);
        assert!(ship.inside().lined_up);
        if !replaced {
            ship.physics.end_course(ship.id);
            assert!(!ship.inside().lined_up);
        }
        ship.physics
            .set_course(ship.id, to_berth(), &Turning)
            .unwrap();
        assert!(!ship.inside().lined_up);
    }
}

/// A ship that ran dry on its course brakes with the reserve alone, and keeps the strength of the
/// course for as long as its fall takes that.
#[test]
fn a_fall_on_the_reserve_keeps_the_strength_of_the_course() {
    let (up, ahead) = valley();
    let up = up.normalize();
    let desc = freighter();
    let mut lows = vec![];
    for (cargo_kg, height_m, sinks) in [
        (0.0, 500.0, 110.0),
        (6000.0, 500.0, 95.0),
        (12_000.0, 300.0, 60.0),
    ] {
        let pose = Turning::at(up, height_m, ahead);
        let mut ship = Flown::new("freighter", desc.clone(), pose, up * -sinks);
        let orbit = Course::Orbit { height_m: 40_000.0 };
        ship.physics.set_course(ship.id, orbit, &Turning).unwrap();
        ship.step(Controls::default());
        ship.physics.load(ship.id, 0.0, cargo_kg);
        ship.physics.end_course(ship.id);
        let mut least = f64::INFINITY;
        ship.until(30.0, Controls::default(), |s, now| {
            least = least.min(clearance_m(s));
            now.climb > -1.0
        });
        println!("@ dry with {cargo_kg} kg at {height_m} m, sinks {sinks}: least {least:.0} m");
        lows.push(least);
    }
    assert!(lows.iter().all(|&m| m > 2.0), "{lows:.1?}");
}

/// A course set in a fall ends the fall first, whatever the ground and however the ship lies.
#[test]
fn a_course_set_in_a_fall_stays_off_the_ground() {
    let (up, ahead) = valley();
    let up = up.normalize();
    let bow = Turning::at(up, 0.0, ahead).dir_out(DVec3::NEG_Z);
    let (mut hits, mut goes, mut refused) = (0, 0, vec![]);
    for rise in [0.0, 0.3, 1.0] {
        for (height_m, turned, sinks, along) in [
            (400.0, false, 80.0, 0.0),
            (400.0, false, 80.0, 25.0),
            (400.0, false, 80.0, 60.0),
            (1000.0, false, 80.0, 0.0),
            (1000.0, false, 80.0, 60.0),
            (500.0, true, 80.0, 0.0),
            (1000.0, true, 80.0, 0.0),
            (250.0, false, 50.0, 0.0),
        ] {
            let ground = Range {
                start: up,
                ahead: bow,
                from_m: -0.5 * Range::HIGH_M / f64::max(rise, 0.1),
                rise,
            };
            let place = up * Turning::GLOBE.radius_m;
            let mut pose = Turning::at(up, ground.height_m(place) + height_m, ahead);
            if turned {
                pose.orientation *= DQuat::from_rotation_z(std::f64::consts::PI);
            }
            let far = berth();
            for course in [
                Course::Orbit { height_m: 40_000.0 },
                Course::Meet {
                    pose: far,
                    from_m: far.dir_out(DVec3::X) * 40.0,
                },
                // On the level ground behind the start.
                Course::Land {
                    at_m: Turning::at(up, 0.0, ahead)
                        .point_out(DVec3::Z * 9000.0)
                        .normalize()
                        * Turning::GLOBE.radius_m,
                    ahead: bow,
                },
            ] {
                let mut ship = Flown::new("freighter", freighter(), pose, bow * along - up * sinks);
                ship.around = Box::new(Range {
                    start: up,
                    ahead: bow,
                    from_m: -0.5 * Range::HIGH_M / f64::max(rise, 0.1),
                    rise,
                });
                let set = ship.physics.set_course(ship.id, course, &*ship.around);
                match &set {
                    Ok(_) => goes += 1,
                    Err(e) => {
                        refused.push(format!("{course:?} at {height_m} m, slope {rise}: {e}"))
                    }
                }
                let mut least = f64::INFINITY;
                let end = ship.until(40.0, Controls::default(), |s, now| {
                    least = least.min(clearance_m(s));
                    least < 0.0 || now.height > 8000.0
                });
                println!(
                    "@ slope {rise}, {height_m} m, on its head {turned}, sinks {sinks}, along \
                     {along}: {} least {least:.0} m, {:.0} m/s",
                    if set.is_ok() { "goes" } else { "refused" },
                    end.speed
                );
                hits += u32::from(least < 5.0);
            }
        }
    }
    println!("@ {goes} go, refused {refused:#?}");
    assert_eq!(hits, 0);
    assert_eq!(refused, Vec::<String>::new());
}
