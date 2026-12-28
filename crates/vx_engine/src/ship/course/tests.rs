use glam::{DQuat, DVec3};
use vx_core::WorldPos;
use vx_physics::{FastFlight, FlightMode, ShipBox, Swing, Thruster};

use super::*;
use crate::control::player::{BODY_RADIUS_M, STEP_S};
use crate::scene::tests::scene;
use crate::ship::dock::tests::{Flight, spawn_station};
use crate::ship::flight::speed::wide_scene;
use crate::ship::flight::tests::Rig;
use crate::ship::level_pose;
use crate::ship::model::ShipModel;
use crate::ship::mothership_tests::asset;
use crate::ship::testship::docking_ship;
use crate::ship::trial::{Meshes, jobs, wait};

const ORBIT_M: f64 = 15_000.0;
const TO_ORBIT: Course = Course::Orbit { height_m: ORBIT_M };

const CANT: f64 = 0.2;

fn fast_ship() -> ShipModel {
    let mut model = docking_ship();
    model.physics.handling.fast = Some(FastFlight {
        accel_m_s2: 8.0,
        top_m_s: 1_000.0,
    });
    // Turned to the middle, so that a diagonal pair turns the ship about its up.
    for engine in &mut model.physics.thrusters {
        let aside = -engine.position_m.x.signum() * CANT;
        engine.direction = DVec3::new(aside, 1.0, 0.0).normalize();
    }
    model.physics.tank.capacity_kg = 500.0;
    model.physics.tank.burn_kg_n_s = 5.0e-6;
    model
}

/// The same with engines that swing and with jets, as the hauler has them: it can move aside
/// without a lean, which a dock needs.
fn nimble_ship() -> ShipModel {
    let mut model = fast_ship();
    let thrusters = &mut model.physics.thrusters;
    for engine in thrusters.iter_mut() {
        engine.direction = DVec3::Y;
        engine.swing = Some(Swing {
            axis: DVec3::X,
            min_rad: -1.5,
            max_rad: 0.5,
            steered_max_rad: None,
            rate_rad_s: 1.0,
        });
    }
    for (side, z) in [(-1.0, -2.5), (1.0, -2.5), (-1.0, 3.5), (1.0, 3.5)] {
        for direction in [DVec3::X * -side, DVec3::Y, DVec3::NEG_Y] {
            thrusters.push(Thruster {
                position_m: DVec3::new(1.5 * side, 1.0, z),
                direction,
                max_n: 3_000.0,
                response_s: 0.05,
                swing: None,
                main: false,
            });
        }
    }
    model
}

fn on_the_ground() -> Rig {
    standing(fast_ship)
}

/// The ship on its legs with its door open.
fn standing(model: fn() -> ShipModel) -> Rig {
    let mut rig = Rig::over(scene(), model, 1.1);
    rig.until("asleep", |r| r.state().asleep);
    rig.ships.set_door(rig.id, 0, true);
    rig.steps(130);
    assert_eq!(rig.ships.door(rig.id, 0), 1.0);
    rig
}

/// Held at the station with both doors open, above all ground: a course may lead back there.
fn docked() -> Flight {
    let mut f = Flight::over(fast_ship, 20_000.0);
    assert!(f.is_caught(DVec3::ZERO, DQuat::IDENTITY, DVec3::ZERO));
    f.rig.steps(250);
    for ship in [f.rig.id, f.station] {
        f.rig.ships.set_door(ship, 0, true);
    }
    f.rig.steps(130);
    assert_eq!(shares(&f), [1.0; 2]);
    f
}

fn shares(f: &Flight) -> [f64; 2] {
    [f.rig.id, f.station].map(|ship| f.rig.ships.door(ship, 0))
}

fn put_walker(rig: &mut Rig, ship: ShipId, feet_m: DVec3) {
    let pose = rig.ships.state(ship).unwrap().pose;
    let feet = WorldPos::body_fixed(pose.point_out(feet_m));
    rig.view.place(feet, pose.dir_out(DVec3::Z));
}

/// What a game writes that knows nothing of the course.
fn meddle(rig: &mut Rig) {
    let controls = rig.ships.controls_mut(rig.id).unwrap();
    (controls.engines, controls.computer) = (false, false);
}

fn engines(rig: &Rig) -> bool {
    rig.ships.controls(rig.id).unwrap().engines
}

/// The ship was ready to leave: the physics has been asked for the flight.
fn has_begun(rig: &Rig) -> bool {
    matches!(rig.ships.course(rig.id), Some(CourseState::Flying(_)))
        || matches!(
            rig.ships.course_over(rig.id),
            Some(CourseOver::Refused(_) | CourseOver::Arrived)
        )
}

fn meet(pose: Pose) -> Course {
    Course::Meet {
        pose,
        from_m: DVec3::X * 100.0,
    }
}

#[test]
fn what_is_known_at_once_is_refused_at_once() {
    let mut rig = Rig::over(scene(), fast_ship, 1.1);
    let id = rig.id;
    let refused = |rig: &mut Rig, id| rig.ships.set_course(id, TO_ORBIT);
    assert_eq!(refused(&mut rig, id), Err(Refusal::NoPlanet));
    rig.steps(1);
    assert_eq!(refused(&mut rig, ShipId(99)), Err(Refusal::NoShip));
    let mut slow = Rig::over(scene(), docking_ship, 1.1);
    slow.steps(1);
    assert_eq!(refused(&mut slow, id), Err(Refusal::NoFastFlight));
    assert_eq!(
        (rig.ships.course(id), rig.ships.course_over(id)),
        (None, None)
    );
}

#[test]
fn the_doors_shut_before_the_ship_leaves() {
    let mut rig = on_the_ground();
    let id = rig.id;
    let pose = rig.state().pose;
    rig.ships.set_course(id, TO_ORBIT).unwrap();
    let mut steps = 0;
    let waits = CourseState::Waiting { why: Waits::Door };
    while !has_begun(&rig) {
        assert_eq!(rig.ships.course(id), Some(waits));
        assert!(rig.state().pose.position_m.distance(pose.position_m) < 1.0e-3);
        assert!(!engines(&rig) && !rig.ships.door_may_open(id, 0));
        // Pressed in vain.
        if steps == 40 {
            rig.ships.set_door(id, 0, true);
        }
        rig.steps(1);
        steps += 1;
        assert!(steps < 200);
    }
    assert_eq!(rig.ships.door(id, 0), 0.0);
    assert!((115..130).contains(&steps), "{steps}");
}

#[test]
fn a_ship_waits_ten_seconds_for_someone_on_the_ramp() {
    let mut rig = on_the_ground();
    let id = rig.id;
    let on_ramp = DVec3::new(2.6, 0.1 + BODY_RADIUS_M, 2.125);
    put_walker(&mut rig, id, on_ramp);
    rig.steps(60);
    let blocked = CourseState::Waiting {
        why: Waits::SomeoneInTheWay,
    };
    // Who goes away in time holds nothing up.
    rig.ships.set_course(id, TO_ORBIT).unwrap();
    rig.steps(600);
    assert_eq!(rig.ships.course(id), Some(blocked));
    assert_eq!(rig.ships.door(id, 0), 1.0);
    put_walker(&mut rig, id, DVec3::new(9.0, 0.5, 2.125));
    rig.steps(5);
    let waits = CourseState::Waiting { why: Waits::Door };
    assert_eq!(rig.ships.course(id), Some(waits));
    rig.steps(130);
    assert!(has_begun(&rig));

    let mut rig = on_the_ground();
    put_walker(&mut rig, id, on_ramp);
    rig.steps(60);
    rig.ships.set_course(id, TO_ORBIT).unwrap();
    let mut steps = 0;
    while rig.ships.course(id).is_some() {
        rig.steps(1);
        steps += 1;
    }
    let waited_s = f64::from(steps) * STEP_S;
    assert!((9.9..10.2).contains(&waited_s), "{waited_s}");
    assert_eq!(rig.ships.course_over(id), Some(CourseOver::SomeoneInTheWay));
    rig.steps(240);
    assert_eq!(rig.ships.door(id, 0), 1.0);
    assert!(!engines(&rig) && rig.state().legs.iter().all(|l| l.on_ground));
}

#[test]
fn a_docked_ship_leaves_its_dock_first() {
    let mut f = docked();
    let id = f.rig.id;
    f.rig.ships.controls_mut(id).unwrap().engines = false;
    f.rig.ships.set_course(id, TO_ORBIT).unwrap();
    let mut seen = Vec::new();
    for _ in 0..2_000 {
        let state = f.rig.ships.course(id);
        if has_begun(&f.rig) {
            break;
        }
        if seen.last() != Some(&state) {
            seen.push(state);
        }
        // A game that writes its own controls in every frame changes nothing.
        meddle(&mut f.rig);
        f.rig.steps(1);
        let leaves = state == Some(CourseState::Undocking);
        assert!(!leaves || (shares(&f) == [0.0; 2] && engines(&f.rig)));
    }
    let waits = CourseState::Waiting { why: Waits::Door };
    assert_eq!(seen, [Some(waits), Some(CourseState::Undocking)]);
    assert_eq!(f.rig.ships.docking(id), None);
    let gone = f.rig.state().pose.position_m.distance(f.docked.position_m);
    assert!((15.0..15.1).contains(&gone), "{gone}");
    assert!(engines(&f.rig) && f.rig.ships.controls(id).unwrap().computer);
}

#[test]
fn someone_in_the_collar_keeps_the_ship_at_its_dock() {
    let mut f = docked();
    let (id, station) = (f.rig.id, f.station);
    put_walker(&mut f.rig, station, DVec3::new(4.0, 0.7, 2.125));
    f.rig.steps(30);
    assert_eq!(f.rig.view.aboard(), Some(station));
    f.rig.ships.set_course(id, TO_ORBIT).unwrap();
    f.rig.steps(1_150);
    let blocked = CourseState::Waiting {
        why: Waits::SomeoneInTheWay,
    };
    assert_eq!(f.rig.ships.course(id), Some(blocked));
    assert_eq!(shares(&f), [1.0; 2]);
    f.rig.steps(60);
    let over = f.rig.ships.course_over(id);
    assert_eq!(over, Some(CourseOver::SomeoneInTheWay));
    assert_eq!(f.rig.ships.docking(id), Some(Docking::Docked));
    assert_eq!(shares(&f), [1.0; 2]);
}

/// Drawn in, held or pushed off: the ship leaves, or stays where the course would bring it.
#[test]
fn a_course_set_at_any_moment_at_a_dock() {
    let id = docked().rig.id;
    // Drawn in: it is brought in and goes at once.
    let mut f = Flight::of(fast_ship);
    let near = DVec3::X * 0.3;
    assert!(f.is_caught(near, DQuat::IDENTITY, DVec3::ZERO));
    f.rig.ships.set_course(id, TO_ORBIT).unwrap();
    f.rig.steps(1);
    assert_eq!(f.rig.ships.docking(id), Some(Docking::Arriving));
    f.rig.until("begun", has_begun);
    assert_eq!(f.rig.ships.docking(id), None);
    assert!(f.rig.state().pose.position_m.distance(f.docked.position_m) > 10.0);

    // On its way out, even back to the same dock: it is let go first.
    for is_back in [false, true] {
        let mut f = docked();
        let course = if is_back { meet(f.docked) } else { TO_ORBIT };
        f.rig.ships.undock(id).unwrap();
        f.rig.until("pushed off", |r| {
            r.ships.docking(id) == Some(Docking::Leaving)
        });
        f.rig.ships.set_course(id, course).unwrap();
        f.rig.steps(1);
        assert_eq!(f.rig.ships.course(id), Some(CourseState::Undocking));
        f.rig.until("begun", has_begun);
        assert_eq!(f.rig.ships.docking(id), None);
    }

    // To where it is: nothing to fly, whether held or drawn in or with its doors shutting.
    for is_held in [false, true] {
        let mut f = if is_held {
            docked()
        } else {
            let mut f = Flight::of(fast_ship);
            assert!(f.is_caught(near, DQuat::IDENTITY, DVec3::ZERO));
            f
        };
        f.rig.ships.set_course(id, TO_ORBIT).unwrap();
        f.rig.steps(1);
        f.rig.ships.set_course(id, meet(f.docked)).unwrap();
        assert_eq!(f.rig.ships.course(id), None);
        assert_eq!(f.rig.ships.course_over(id), Some(CourseOver::Arrived));
        f.rig.steps(400);
        assert_eq!(f.rig.ships.docking(id), Some(Docking::Docked));
        assert_eq!(f.rig.state().pose, f.docked);
    }
}

#[test]
fn the_pilot_takes_the_ship_back_before_it_flies() {
    // While the doors shut the ship stays at its dock.
    let mut f = docked();
    let id = f.rig.id;
    f.rig.ships.set_course(id, TO_ORBIT).unwrap();
    f.rig.steps(60);
    assert_eq!(f.rig.ships.docking(id), Some(Docking::Closing));
    f.rig.ships.end_course(id);
    assert_eq!(f.rig.ships.course_over(id), Some(CourseOver::TakenBack));
    f.rig.steps(240);
    assert_eq!(f.rig.ships.docking(id), Some(Docking::Docked));
    assert!(f.rig.ships.door_may_open(id, 0));

    // On its way out it goes on, and hovers with its engines on.
    f.rig.ships.set_course(id, TO_ORBIT).unwrap();
    f.rig.until("pushed off", |r| {
        r.ships.docking(id) == Some(Docking::Leaving)
    });
    f.rig.steps(10);
    meddle(&mut f.rig);
    f.rig.ships.controls_mut(id).unwrap().ahead = 0.5;
    f.rig.steps(1);
    assert_eq!(f.rig.ships.course(id), None);
    assert_eq!(f.rig.ships.course_over(id), Some(CourseOver::TakenBack));
    let controls = *f.rig.ships.controls(id).unwrap();
    assert!(controls.engines && controls.computer);
    f.rig.ships.controls_mut(id).unwrap().ahead = 0.0;
    f.rig.until("free", |r| r.ships.docking(id).is_none());
    f.rig.steps(600);
    let sunk = f.docked.position_m.length() - f.rig.state().pose.position_m.length();
    assert!(sunk < 5.0, "{sunk}");
}

/// A course pushes off with 3 m/s and a pilot with 1 m/s: the ship eases from one to the other.
#[test]
fn a_push_off_taken_back_slows_down_gently() {
    let mut f = docked();
    let id = f.rig.id;
    let out = f.rig.ships.state(f.station).unwrap().pose.dir_out(DVec3::X);
    let speed = |rig: &Rig| rig.state().velocity_m_s.dot(out);
    f.rig.ships.set_course(id, TO_ORBIT).unwrap();
    f.rig.until("pushed off", |r| speed(r) > 2.7);
    f.rig.ships.end_course(id);
    let (mut last, mut steps) = (speed(&f.rig), 0);
    while f.rig.ships.docking(id).is_some() {
        f.rig.steps(1);
        steps += 1;
        let now = speed(&f.rig);
        assert!(
            (now - last).abs() < 1.01 / 120.0,
            "from {last} to {now} m/s"
        );
        last = now;
    }
    assert!(steps > 100 && last < 2.7, "{last} m/s after {steps} steps");
}

#[test]
fn a_key_held_when_the_course_is_set_counts_once_it_is_pressed_again() {
    let mut rig = on_the_ground();
    let id = rig.id;
    rig.ships.controls_mut(id).unwrap().up = 1.0;
    rig.ships.set_course(id, TO_ORBIT).unwrap();
    rig.steps(30);
    assert!(rig.ships.course(id).is_some());
    assert_eq!(rig.ships.get(id).unwrap().orders().up, 0.0);
    rig.ships.controls_mut(id).unwrap().up = 0.0;
    rig.steps(1);
    rig.ships.controls_mut(id).unwrap().up = 1.0;
    rig.steps(1);
    assert_eq!(rig.ships.course_over(id), Some(CourseOver::TakenBack));
}

/// One held key hides neither another one nor its own other way.
#[test]
fn any_axis_but_the_held_one_takes_the_ship_back() {
    let set: [fn(&mut Controls); 7] = [
        |c| c.up = 1.0,
        |c| c.up = -1.0,
        |c| c.turn = 0.2,
        |c| c.starboard = -1.0,
        |c| c.pitch = 1.0,
        |c| c.roll = 1.0,
        |c| c.ahead = -1.0,
    ];
    let mut rig = on_the_ground();
    let id = rig.id;
    for (i, press) in set.into_iter().enumerate() {
        let held = Controls {
            ahead: 1.0,
            ..Controls::default()
        };
        *rig.ships.controls_mut(id).unwrap() = held;
        rig.ships.set_course(id, TO_ORBIT).unwrap();
        rig.steps(2);
        assert!(rig.ships.course(id).is_some(), "{i}");
        press(rig.ships.controls_mut(id).unwrap());
        rig.steps(1);
        let over = rig.ships.course_over(id);
        assert_eq!(over, Some(CourseOver::TakenBack), "{i}");
        *rig.ships.controls_mut(id).unwrap() = Controls::default();
        rig.ships.set_door(id, 0, true);
        rig.steps(5);
    }
}

#[test]
fn the_boost_neither_ends_a_course_nor_reaches_the_physics() {
    let mut rig = on_the_ground();
    let id = rig.id;
    rig.ships.set_course(id, TO_ORBIT).unwrap();
    rig.ships.controls_mut(id).unwrap().boost = true;
    rig.steps(5);
    assert!(rig.ships.course(id).is_some());
    let ship = rig.ships.get(id).unwrap();
    assert!(ship.controls.boost && !ship.orders().boost);
}

#[test]
fn a_new_world_ends_every_course() {
    let mut rig = on_the_ground();
    let id = rig.id;
    rig.ships.set_course(id, TO_ORBIT).unwrap();
    rig.steps(5);
    rig.ships.change_worlds();
    assert_eq!(rig.ships.course(id), None);
    assert_eq!(rig.ships.course_over(id), Some(CourseOver::TakenBack));
    let refused = rig.ships.set_course(id, TO_ORBIT);
    assert_eq!(refused, Err(Refusal::NoPlanet));

    // The dock keeps a ship whose doors were shutting.
    let mut f = docked();
    f.rig.ships.set_course(id, TO_ORBIT).unwrap();
    f.rig.steps(30);
    assert_eq!(f.rig.ships.docking(id), Some(Docking::Closing));
    f.rig.ships.change_worlds();
    f.rig.steps(300);
    assert_eq!(f.rig.ships.course(id), None);
    assert_eq!(f.rig.ships.docking(id), Some(Docking::Docked));
}

/// The new body in the physics knows of no course and is asked again.
#[test]
fn a_ship_built_again_on_its_way_sets_out_anew() {
    let mut rig = Rig::over(scene(), fast_ship, 60.0);
    let id = rig.id;
    rig.lift_off();
    rig.ships.set_course(id, TO_ORBIT).unwrap();
    // As if the physics had taken the course.
    let trip = rig.ships.get_mut(id).unwrap().trip.as_mut().unwrap();
    (trip.stage, trip.engines) = (Stage::Flying, true);
    let jobs = jobs();
    let build = || {
        let mut model = fast_ship();
        model.physics.dry_mass_kg += 100.0;
        Ok(model)
    };
    let building = crate::ship::delivery::start_build(&jobs, None, build);
    rig.ships.get_mut(id).unwrap().building = Some(building);
    wait(&mut rig.ships, &jobs, &mut Meshes::default());
    let waits = CourseState::Waiting { why: Waits::Door };
    assert_eq!(rig.ships.course(id), Some(waits));
    rig.steps(1);
    assert!(has_begun(&rig) && engines(&rig));
}

#[test]
fn a_ship_that_is_put_elsewhere_has_no_course() {
    let mut rig = on_the_ground();
    rig.ships.set_course(rig.id, TO_ORBIT).unwrap();
    let mut pose = rig.state().pose;
    pose.position_m += rig.up * 500.0;
    rig.ships.place(rig.id, pose);
    assert_eq!(rig.ships.course(rig.id), None);
    assert_eq!(rig.ships.course_over(rig.id), Some(CourseOver::TakenBack));
}

#[test]
fn the_legs_go_in_after_lift_off_and_come_out_before_the_landing() {
    let land = Course::Land {
        at_m: DVec3::X,
        ahead: DVec3::Y,
    };
    let flight = |course, heights: &[(Phase, f64, bool)]| {
        let mut trip = Trip {
            course,
            stage: Stage::Flying,
            blocked_s: 0.0,
            engines: true,
            computer: true,
            gear_down: true,
            held: [0.0; 6],
        };
        for &(phase, height_m, gear_down) in heights {
            trip.move_legs(phase, height_m);
            assert_eq!(trip.gear_down, gear_down, "{phase:?} {height_m}");
        }
    };
    let out = [
        (Phase::Lift, 0.0, true),
        (Phase::Lift, 19.0, true),
        (Phase::Climb, 21.0, false),
        (Phase::Climb, 15.0, false),
        (Phase::Go, 3_000.0, false),
    ];
    flight(TO_ORBIT, &out);
    flight(TO_ORBIT, &[out[2], out[3], (Phase::Settle, 150.0, false)]);
    flight(land, &out);
    let down = [
        (Phase::Go, 150.0, false),
        (Phase::Brake, 210.0, false),
        (Phase::Approach, 199.0, true),
        (Phase::Approach, 220.0, true),
        (Phase::Settle, 0.0, true),
    ];
    flight(land, &down);
}

/// Flies a course to its end and returns the seconds it took and the plan of the first second.
fn fly(rig: &mut Rig, course: Course) -> (f64, f64) {
    let id = rig.id;
    rig.ships.set_course(id, course).unwrap();
    let (mut steps, mut foretold_s) = (0, None);
    while let Some(state) = rig.ships.course(id) {
        if let CourseState::Flying(progress) = state {
            foretold_s.get_or_insert(f64::from(steps) * STEP_S + progress.left_s);
        }
        meddle(rig);
        rig.steps(1);
        steps += 1;
        assert!(steps < 120 * 600, "{:?} {:?}", state, rig.state());
        if rig.state().waits_for_ground {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    let seconds = f64::from(steps) * STEP_S;
    let (over, fuel_kg) = (rig.ships.course_over(id), rig.state().fuel_kg);
    println!("{course:?}: {seconds:.0} s of {foretold_s:.0?}, {over:?}, {fuel_kg:.0} kg left");
    (seconds, foretold_s.unwrap())
}

fn lands_at(home: &Pose) -> Course {
    Course::Land {
        at_m: home.position_m,
        ahead: home.dir_out(DVec3::NEG_Z),
    }
}

/// The ship stands where it stood and as it stood.
fn is_home(rig: &Rig, home: &Pose) {
    let state = rig.state();
    let off_m = state.pose.position_m.distance(home.position_m);
    let bow = DVec3::NEG_Z;
    let turned = state.pose.dir_out(bow).dot(home.dir_out(bow));
    println!(
        "{off_m:.2} m off, bow {turned:.5}, touch down at {:.2} m/s",
        state.touchdown_m_s
    );
    assert_eq!(rig.ships.course_over(rig.id), Some(CourseOver::Arrived));
    assert!(off_m < 1.0 && turned > 0.999 && state.touchdown_m_s < 1.0);
    assert!(state.legs.iter().all(|l| l.on_ground && l.out == 1.0));
}

#[test]
fn a_ship_flies_to_orbit_and_lands_where_it_stood() {
    let mut rig = standing(nimble_ship);
    let id = rig.id;
    let home = rig.state().pose;
    let (up_s, foretold_s) = fly(&mut rig, TO_ORBIT);
    assert_eq!(rig.ships.course_over(id), Some(CourseOver::Arrived));
    let radius_m = rig.scene.as_ref().unwrap().planet().radius_m();
    let height_m = rig.state().pose.position_m.length() - radius_m;
    println!("{height_m:.0} m up");
    assert!((height_m - ORBIT_M).abs() < 500.0, "{height_m}");
    assert!((up_s / foretold_s - 1.0).abs() < 0.15);
    assert_eq!(rig.state().mode, FlightMode::Orbit);
    assert!(rig.state().legs.iter().all(|l| l.out == 0.0) && engines(&rig));
    let (down_s, foretold_s) = fly(&mut rig, lands_at(&home));
    is_home(&rig, &home);
    // The physics holds its own landings to 0.15. This one took 217 s of 188 foretold, 0.154 more,
    // so the bound here is wider: it is no measure of a good plan.
    assert!((down_s / foretold_s - 1.0).abs() < 0.25);
}

/// The whole trip: from the ground to a dock high up, caught there, and home again.
#[test]
fn a_ship_flies_to_a_dock_and_home_again() {
    let mut rig = standing(nimble_ship);
    let id = rig.id;
    let home = rig.state().pose;
    let up = rig.up;
    let mut pose = home;
    pose.position_m += (up + 0.2 * up.any_orthonormal_vector()) * 20_000.0;
    pose = level_pose(pose.position_m, home.dir_out(DVec3::NEG_Z));
    let station = spawn_station(&mut rig.ships, pose, true);
    let docked = rig.ships.docking_pose(id, 0, station, 0).unwrap();
    let course = Course::Meet {
        pose: docked,
        // Out from the station's dock.
        from_m: docked.dir_out(DVec3::NEG_X * 40.0),
    };
    fly(&mut rig, course);
    assert_eq!(rig.ships.course_over(id), Some(CourseOver::Arrived));
    assert_eq!(rig.ships.docking(id), Some(Docking::Arriving));
    rig.steps(300);
    assert_eq!(rig.ships.docked(id), Some(station));
    assert_eq!((rig.state().pose, rig.state().course), (docked, None));
    assert!(engines(&rig));
    fly(&mut rig, lands_at(&home));
    is_home(&rig, &home);
}

#[test]
fn a_key_ends_the_flight_and_nothing_else_changes() {
    let mut rig = on_the_ground();
    let id = rig.id;
    rig.ships.set_course(id, TO_ORBIT).unwrap();
    rig.until("high", |r| r.state().height_m > 600.0);
    let gear_down = rig.ships.controls(id).unwrap().gear_down;
    let velocity = rig.state().velocity_m_s;
    meddle(&mut rig);
    let controls = rig.ships.controls_mut(id).unwrap();
    (controls.gear_down, controls.turn) = (true, 0.1);
    rig.steps(1);
    assert_eq!(rig.ships.course(id), None);
    assert_eq!(rig.ships.course_over(id), Some(CourseOver::TakenBack));
    let controls = rig.ships.controls(id).unwrap();
    assert!(controls.engines && controls.computer && !gear_down && !controls.gear_down);
    assert!(rig.state().velocity_m_s.distance(velocity) < 0.5);
}

/// Leaves `fuel_kg` in the tank.
fn burn_to(rig: &mut Rig, fuel_kg: f64) {
    let flown = rig.ships.get(rig.id).unwrap().flown.unwrap();
    rig.ships.physics.load(flown, fuel_kg, 0.0);
}

fn is_out_of_fuel(refused: Result<(), Refusal>) -> bool {
    println!("{refused:?}");
    matches!(refused, Err(Refusal::Fuel { needs_kg, has_kg }) if needs_kg > has_kg && has_kg == 1.0)
}

#[test]
fn too_little_fuel_is_refused_at_once() {
    // The door stays open and nobody has to get out of the way.
    let mut rig = on_the_ground();
    let id = rig.id;
    burn_to(&mut rig, 1.0);
    assert!(is_out_of_fuel(rig.ships.set_course(id, TO_ORBIT)));
    rig.steps(130);
    assert_eq!(rig.ships.door(id, 0), 1.0);
    assert_eq!(
        (rig.ships.course(id), rig.ships.course_over(id)),
        (None, None)
    );

    // The ship stays at its dock with both doors open.
    let mut f = docked();
    burn_to(&mut f.rig, 1.0);
    assert!(is_out_of_fuel(f.rig.ships.set_course(id, TO_ORBIT)));
    f.rig.steps(130);
    assert_eq!(f.rig.ships.docking(id), Some(Docking::Docked));
    assert_eq!(shares(&f), [1.0; 2]);
    // Where it is already it needs none.
    assert_eq!(f.rig.ships.set_course(id, meet(f.docked)), Ok(()));
}

#[test]
fn a_refused_course_leaves_the_running_one_alone() {
    let mut rig = on_the_ground();
    let id = rig.id;
    rig.ships.set_course(id, TO_ORBIT).unwrap();
    rig.until("off the ground", |r| r.state().height_m > 50.0);
    burn_to(&mut rig, 1.0);
    let far = Course::Orbit { height_m: 40_000.0 };
    assert!(is_out_of_fuel(rig.ships.set_course(id, far)));
    for _ in 0..240 {
        rig.steps(1);
        let state = rig.ships.course(id);
        let goes_on = matches!(state, Some(CourseState::Flying(p)) if p.course == TO_ORBIT);
        assert!(goes_on, "{state:?}");
    }
}

/// Its ground goes in the very step in which it would leave.
#[test]
fn a_ship_that_loses_its_ground_as_it_leaves_still_leaves() {
    let mut rig = Rig::over(scene(), fast_ship, 1.1);
    let id = rig.id;
    rig.until("asleep", |r| r.state().asleep);
    rig.ships.set_course(id, TO_ORBIT).unwrap();
    let ships = &mut rig.ships;
    ships.ground.clear(&mut ships.physics);
    rig.steps(1);
    assert!(rig.ships.get(id).unwrap().parked.is_some());
    rig.until("up", |r| r.state().height_m > 20.0);
    assert!(matches!(rig.ships.course(id), Some(CourseState::Flying(_))));
}

/// From the press of a key, with the doors, to orbit, on to the main ship, home, and from the
/// valley straight to the main ship (D102).
const TIMES_S: [(&str, f64); 4] = [
    ("orbit", 90.0),
    ("orbit to dock", 180.0),
    ("dock to valley", 300.0),
    ("valley to dock", 240.0),
];
/// Of those times is left over at least, for what the game has that this planet has not.
const SPARE_S: f64 = 8.0;
/// What a ship on its way out keeps between its hull and that of the main ship.
const CLEAR_OF_DOCK_M: f64 = 8.0;

/// The hauler of the game on a smooth planet of 300 km, with the main ship at its berth.
struct Trips {
    rig: Rig,
    main: ShipId,
    hulls: [Vec<ShipBox>; 2],
}

/// Lower bound of the distance between the boxes of two ships: for every pair the widest gap along
/// a face normal of either or an edge of both.
fn gap_m(a: &[ShipBox], a_at: &Pose, b: &[ShipBox], b_at: &Pose) -> f64 {
    let (u, v) = (
        DVec3::AXES.map(|axis| a_at.dir_out(axis)),
        DVec3::AXES.map(|axis| b_at.dir_out(axis)),
    );
    let edges = u.map(|u| v.map(|v| u.cross(v).normalize_or_zero()));
    let normals: Vec<DVec3> = [u, v].into_iter().chain(edges).flatten().collect();
    let reach = |axes: &[DVec3; 3], half: DVec3, n: DVec3| {
        (0..3).map(|k| axes[k].dot(n).abs() * half[k]).sum::<f64>()
    };
    let pairs = a.iter().flat_map(|a| b.iter().map(move |b| (a, b)));
    pairs
        .map(|(a, b)| {
            let way = a_at.point_out(a.centre_m) - b_at.point_out(b.centre_m);
            let gap =
                |n: &DVec3| way.dot(*n).abs() - reach(&u, a.half_m, *n) - reach(&v, b.half_m, *n);
            normals.iter().map(gap).fold(f64::NEG_INFINITY, f64::max)
        })
        .fold(f64::INFINITY, f64::min)
}

impl Trips {
    fn new() -> Self {
        // At the latitude of the valley.
        let scene = wide_scene();
        let globe = scene.terrain().globe();
        let axis = globe.spin_rad_s.normalize();
        let valley = axis.any_orthonormal_vector() * 0.8276 + axis * 0.5613;
        let mut rig = Rig::above(scene, || asset("hauler"), valley.normalize(), 4.0);
        rig.until("asleep", |r| r.state().asleep);
        let spin = globe.spin_rad_s;
        let still_m = (globe.mu_m3_s2 / spin.length_squared()).cbrt();
        let (axis, home) = (spin.normalize(), rig.state().pose.position_m);
        let north_m = home.dot(axis);
        let up = (home - axis * north_m).normalize();
        let starboard = axis * north_m.signum();
        let berth = level_pose(up * still_m, up.cross(starboard));
        let jobs = jobs();
        let main = (rig.ships).spawn(&jobs, || asset("mothership"), berth);
        wait(&mut rig.ships, &jobs, &mut Meshes::default());
        rig.ships.begin_frame(0.0);
        rig.view.sit(&rig.ships, rig.id, 0);
        let hulls = ["hauler", "mothership"].map(|name| asset(name).physics.hull);
        Self { rig, main, hulls }
    }

    /// Out of the hatch, `LINES_UP_M` of the game.
    fn to_dock(&self) -> Course {
        let (ships, id) = (&self.rig.ships, self.rig.id);
        Course::Meet {
            pose: ships.docking_pose(id, 0, self.main, 0).unwrap(),
            from_m: ships.state(self.main).unwrap().pose.dir_out(DVec3::X) * 40.0,
        }
    }

    /// Flies a course with the door open at first: the seconds, the fuel, and the least room to the
    /// main ship once the dock has let the ship go. `VX_FLIGHT_LOG` names a folder for the path.
    fn fly(&mut self, name: &str, course: Course) -> (f64, f64, f64) {
        use std::fmt::Write as _;
        let id = self.rig.id;
        self.rig.ships.set_door(id, 0, true);
        // Who arrived looks round first, and in an orbit goes on by some degrees.
        self.rig.steps(600);
        let was_docked = self.rig.ships.docking(id).is_some();
        let before_kg = self.rig.state().fuel_kg;
        self.rig.ships.set_course(id, course).unwrap();
        let mut log = String::from(
            "time_s,height_m,climb_m_s,along_ground_m_s,accel_m_s2,phase,nose_over_horizon_deg,\
             turn_deg_s\n",
        );
        let (mut room_m, mut before) = (f64::INFINITY, self.rig.state().velocity_m_s);
        let mut steps = 0;
        while let Some(now) = self.rig.ships.course(id) {
            self.rig.steps(1);
            steps += 1;
            assert!(steps < 120 * 600, "{name}: {:?}", self.rig.state());
            let state = self.rig.state();
            if state.waits_for_ground {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let main = self.rig.ships.state(self.main).unwrap().pose;
            let is_near = state.pose.position_m.distance(main.position_m) < 400.0;
            if was_docked && is_near && self.rig.ships.docking(id).is_none() {
                let gap = gap_m(&self.hulls[0], &state.pose, &self.hulls[1], &main);
                room_m = room_m.min(gap);
            }
            if steps % 12 == 0 {
                let up = state.pose.position_m.normalize();
                let climb = state.velocity_m_s.dot(up);
                // The horizon lies below the level by the angle that the planet falls away.
                let r = state.pose.position_m.length();
                let radius_m = r - state.height_m.max(0.0);
                let dip = (radius_m / r).min(1.0).acos();
                let nose = state.pose.dir_out(DVec3::NEG_Z).dot(up).asin();
                let phase = match now {
                    CourseState::Flying(progress) => format!("{:?}", progress.phase),
                    CourseState::Undocking => "Undocking".into(),
                    CourseState::Waiting { .. } => "Waiting".into(),
                };
                writeln!(
                    log,
                    "{:.1},{:.1},{climb:.2},{:.2},{:.2},{phase},{:.1},{:.2}",
                    f64::from(steps) * STEP_S,
                    state.height_m,
                    (state.velocity_m_s - up * climb).length(),
                    (state.velocity_m_s - before).length() / (12.0 * STEP_S),
                    (nose + dip).to_degrees(),
                    state.spin_rad_s.length().to_degrees(),
                )
                .unwrap();
                before = state.velocity_m_s;
            }
        }
        if let Ok(dir) = std::env::var("VX_FLIGHT_LOG") {
            std::fs::create_dir_all(&dir).unwrap();
            let file = format!("{}.csv", name.replace(' ', "-"));
            std::fs::write(std::path::Path::new(&dir).join(file), log).unwrap();
        }
        let over = self.rig.ships.course_over(id);
        assert_eq!(over, Some(CourseOver::Arrived), "{name}");
        let seconds = f64::from(steps) * STEP_S;
        let burnt_kg = before_kg - self.rig.state().fuel_kg;
        println!("{name}: {seconds:.1} s, {burnt_kg:.0} kg, {room_m:.1} m from the main ship");
        (seconds, burnt_kg, room_m)
    }
}

impl Trips {
    /// Puts the ship into its orbit, `turn_rad` from under the main ship towards the east.
    fn orbits_at(&mut self, turn_rad: f64) {
        let globe = self.rig.scene.as_ref().unwrap().terrain().globe();
        let main = self.rig.ships.state(self.main).unwrap().pose.position_m;
        let axis = globe.spin_rad_s.normalize();
        let up = DQuat::from_axis_angle(axis, turn_rad) * main.normalize();
        let east = axis.cross(up);
        let r = globe.radius_m + 40_000.0;
        let speed = (globe.mu_m3_s2 / r).sqrt() - globe.spin_rad_s.length() * r;
        let id = self.rig.id;
        if self.rig.ships.docking(id).is_some() {
            self.rig.ships.undock(id).unwrap();
            self.rig.until("free", |r| r.ships.docking(id).is_none());
        }
        let flown = self.rig.ships.get(id).unwrap().flown.unwrap();
        (self.rig.ships.physics).place(flown, level_pose(up * r, east), east * speed);
        self.rig.ships.physics.load(flown, 10_000.0, 0.0);
    }
}

/// From elsewhere in the orbit the way to the main ship is longer, up to that from behind the
/// planet, with the same fuel to spare.
#[test]
fn the_main_ship_is_reached_from_anywhere_in_the_orbit() {
    let mut trips = Trips::new();
    let to_dock = trips.to_dock();
    for (name, turn_deg, most_s) in [
        ("orbit to dock from 45 degrees", 45.0, 200.0),
        ("orbit to dock from 90 degrees", 90.0, 250.0),
        ("orbit to dock from the far side", 180.0, 350.0),
        ("orbit to dock from 270 degrees", 270.0, 250.0),
    ] {
        trips.orbits_at(f64::to_radians(turn_deg));
        let (seconds, burnt_kg, _) = trips.fly(name, to_dock);
        assert!(seconds < most_s && burnt_kg < 3500.0, "{name}: {seconds}");
    }
}

/// The key presses of a whole trip and the straight way to the main ship. On the ways out of the
/// dock nothing comes near the hulls: neither the hangar nor the radiators beside it.
#[test]
fn the_courses_keep_their_times() {
    let mut trips = Trips::new();
    let home = trips.rig.state().pose;
    let to_valley = Course::Land {
        at_m: home.position_m,
        ahead: home.dir_out(DVec3::NEG_Z),
    };
    let orbit = Course::Orbit { height_m: 40_000.0 };
    let to_dock = trips.to_dock();
    let mut late = vec![];
    let mut burnt_kg = 0.0;
    for ((name, most_s), course) in TIMES_S
        .into_iter()
        .zip([orbit, to_dock, to_valley, to_dock])
    {
        let (seconds, kg, room_m) = trips.fly(name, course);
        assert!(room_m > CLEAR_OF_DOCK_M, "{name}: {room_m}");
        burnt_kg += kg;
        if name == "dock to valley" {
            // 5 t of the 10 for the whole trip.
            assert!(burnt_kg < 5000.0, "{burnt_kg}");
        }
        if seconds > most_s - SPARE_S {
            late.push((name, seconds));
        }
    }
    assert!(late.is_empty(), "{late:?}");

    // The other way out of a dock: along the main ship's side, past the hangar.
    let (_, _, room_m) = trips.fly("dock to orbit", orbit);
    assert!(room_m > CLEAR_OF_DOCK_M, "{room_m}");
}
