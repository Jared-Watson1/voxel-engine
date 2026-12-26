//! Courses flown from start to end round a planet that turns (D95).

use super::fast::{Flown, Moment, freighter, valley};
use super::*;
use crate::{Controls, Course, CourseEnd, FlightMode, Phase, Progress, Refusal};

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
    assert!(trip.seconds < 330.0 && back.seconds < 400.0);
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
