use glam::{DQuat, DVec3};
use vx_core::WorldPos;
use vx_physics::FastFlight;

use super::*;
use crate::control::player::{BODY_RADIUS_M, STEP_S};
use crate::scene::tests::scene;
use crate::ship::dock::tests::Flight;
use crate::ship::flight::tests::Rig;
use crate::ship::level_pose;
use crate::ship::model::ShipModel;
use crate::ship::testship::docking_ship;
use crate::ship::trial::{Meshes, jobs, wait};

const TO_ORBIT: Course = Course::Orbit { height_m: 3_000.0 };

fn fast_ship() -> ShipModel {
    let mut model = docking_ship();
    model.physics.handling.fast = Some(FastFlight {
        accel_m_s2: 8.0,
        top_m_s: 1_000.0,
    });
    model
}

/// The ship on its legs with its door open.
fn on_the_ground() -> Rig {
    let mut rig = Rig::over(scene(), fast_ship, 1.1);
    rig.until("asleep", |r| r.state().asleep);
    rig.ships.set_door(rig.id, 0, true);
    rig.steps(130);
    assert_eq!(rig.ships.door(rig.id, 0), 1.0);
    rig
}

/// Held at the station with both doors open.
fn docked() -> Flight {
    let mut f = Flight::of(fast_ship);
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
    rig.ships.edit_model(id, |m| m.physics.handling.fast = None);
    assert_eq!(refused(&mut rig, id), Err(Refusal::NoFastFlight));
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
    assert!((10.0..10.1).contains(&gone), "{gone}");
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
    for course in [TO_ORBIT, meet(f.docked)] {
        let mut f = docked();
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

const NEEDS_FLIGHT: &str = "vx_physics refuses every course until m5-courses is merged";

fn fly(rig: &mut Rig, course: Course) {
    let id = rig.id;
    rig.ships.set_course(id, course).expect(NEEDS_FLIGHT);
    let mut steps = 0;
    while rig.ships.course(id).is_some() {
        meddle(rig);
        rig.steps(1);
        steps += 1;
        assert!(steps < 120 * 600, "{:?}", rig.ships.course(id));
        if rig.state().waits_for_ground {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    println!("{course:?}: {:.0} s", f64::from(steps) * STEP_S);
}

#[test]
#[ignore = "vx_physics refuses every course until m5-courses is merged"]
fn a_ship_flies_to_orbit_and_lands_where_it_stood() {
    let mut rig = on_the_ground();
    let id = rig.id;
    let home = rig.state().pose;
    fly(&mut rig, TO_ORBIT);
    assert_eq!(rig.ships.course_over(id), Some(CourseOver::Arrived));
    let height_m = rig.state().pose.position_m.length() - home.position_m.length();
    assert!((2_000.0..4_000.0).contains(&height_m), "{height_m}");
    assert!(rig.state().legs.iter().all(|l| l.out == 0.0) && engines(&rig));
    fly(
        &mut rig,
        Course::Land {
            at_m: home.position_m,
            ahead: home.dir_out(DVec3::NEG_Z),
        },
    );
    assert_eq!(rig.ships.course_over(id), Some(CourseOver::Arrived));
    assert!(rig.state().pose.position_m.distance(home.position_m) < 10.0);
    assert!(rig.state().legs.iter().all(|l| l.on_ground));
}

#[test]
#[ignore = "vx_physics refuses every course until m5-courses is merged"]
fn a_course_to_a_dock_ends_when_the_ship_is_caught() {
    let mut f = Flight::of(fast_ship);
    let id = f.rig.id;
    let mut pose = f.docked;
    pose.position_m = f.docked.point_out(DVec3::NEG_X * 200.0);
    pose = level_pose(pose.position_m, f.docked.dir_out(DVec3::NEG_Z));
    f.rig.launch(pose, DVec3::ZERO);
    // The ship's dock is to starboard, so it comes from its port side.
    let course = Course::Meet {
        pose: f.docked,
        from_m: f.docked.dir_out(DVec3::NEG_X * 40.0),
    };
    fly(&mut f.rig, course);
    assert_eq!(f.rig.ships.course_over(id), Some(CourseOver::Arrived));
    assert_eq!(f.rig.ships.docking(id), Some(Docking::Arriving));
    f.rig.steps(400);
    assert_eq!(f.rig.ships.docked(id), Some(f.station));
    assert_eq!(f.rig.state().course, None);
    assert!(engines(&f.rig));
}

#[test]
#[ignore = "vx_physics refuses every course until m5-courses is merged"]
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
