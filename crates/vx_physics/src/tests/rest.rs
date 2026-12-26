//! Standing on legs, sleep and what ends it.

use super::*;
use crate::FlightMode;

/// How far the legs of the test ship give under its weight on flat ground.
const SAG_M: f64 = 30_000.0 * G / 4.0 / 3.0e5;

fn parked(site: &Site) -> (Physics, ShipId) {
    let (mut physics, id) = with_ship(boxy(), site.above(SOLE_M));
    site.lay(&mut physics, |_, _| 0.0);
    run_to_sleep(&mut physics, id, site, 20.0);
    (physics, id)
}

fn moved_m(physics: &Physics, id: ShipId, from: &ShipState) -> f64 {
    (physics.ship(id).unwrap().pose.position_m - from.pose.position_m).length()
}

/// A step that finds the controls changed keeps the ship awake without any force.
fn fidget(physics: &mut Physics, id: ShipId, i: usize) {
    physics.controls_mut(id).unwrap().boost = i.is_multiple_of(2);
}

#[test]
fn legs_hold_the_ship_on_a_slope() {
    for site in Site::both() {
        for degrees in [0.0_f64, 10.0, 20.0] {
            let slope = degrees.to_radians().tan();
            // Starts upright and leans into the slope by itself.
            let (mut physics, id) = with_ship(boxy(), site.above(SOLE_M + 4.5 * slope));
            site.lay(&mut physics, |_, z| slope * z);
            let t = run_to_sleep(&mut physics, id, &site, 30.0);
            println!("slope {degrees}: asleep after {t:.2} s");
            let rest = physics.ship(id).unwrap().clone();
            assert!(rest.legs.iter().all(|l| l.on_ground), "{rest:?}");
            assert!(!rest.hull_on_ground);

            // Asleep nothing moves at all.
            run(&mut physics, &site, 60.0);
            assert_eq!(physics.ship(id).unwrap(), &rest);

            // Kept awake, friction alone holds it as well.
            for i in 0..120 * 60 {
                fidget(&mut physics, id, i);
                physics.step(DT_S, &site);
                assert!(!physics.ship(id).unwrap().asleep);
            }
            let moved = moved_m(&physics, id, &rest);
            assert_near("creep in 60 s awake, m", moved, 0.0, 0.001);
        }
    }
}

#[test]
fn the_legs_give_as_their_springs_say() {
    let site = Site::planet();
    let (physics, id) = parked(&site);
    let state = physics.ship(id).unwrap();
    for leg in &state.legs {
        assert_near("leg pressed in, m", leg.pressed_m, SAG_M, 0.002);
    }
    assert_near("height, m", site.height_m(state), SOLE_M - SAG_M, 0.002);
    assert_near("felt, m/s2", state.felt_m_s2.y, G, 1.0e-3);
}

#[test]
fn a_ship_slides_where_friction_ends() {
    let site = Site::origin();
    // Friction 0.8 holds up to 38.7 degrees.
    let slope = 45.0_f64.to_radians();
    let lean = DQuat::from_rotation_x(-slope);
    let (mut physics, id) = with_ship(boxy(), site.at(DVec3::Y * SOLE_M * 1.3, lean));
    site.lay(&mut physics, |_, z| z);
    run(&mut physics, &site, 2.0);
    let before = physics.ship(id).unwrap().clone();
    run(&mut physics, &site, 1.0);
    let after = physics.ship(id).unwrap();
    assert!(!after.hull_on_ground);
    let gained = after.velocity_m_s.length() - before.velocity_m_s.length();
    let expected = G * (slope.sin() - 0.8 * slope.cos());
    assert_near(
        "acceleration downhill, m/s2",
        gained,
        expected,
        0.05 * expected,
    );
}

#[test]
fn a_push_wakes_the_ship_and_it_rests_again() {
    let site = Site::planet();
    let (mut physics, id) = parked(&site);
    let rest = physics.ship(id).unwrap().clone();
    let at = rest.pose.point_out(DVec3::new(2.5, 2.0, 1.0));
    physics.push(id, site.pose.dir_out(DVec3::NEG_X) * 30_000.0, at);
    physics.step(DT_S, &site);
    assert!(!physics.ship(id).unwrap().asleep);
    let t = run_to_sleep(&mut physics, id, &site, 20.0);
    let moved = moved_m(&physics, id, &rest);
    println!("pushed at 1 m/s: rests after {t:.2} s, {moved:.4} m away");
    assert!(moved < 0.5);
}

#[test]
fn changed_controls_and_new_ground_wake_the_ship() {
    let site = Site::planet();
    let (mut physics, id) = parked(&site);
    assert!(physics.controls_mut(id).is_some());
    physics.step(DT_S, &site);
    assert!(physics.ship(id).unwrap().asleep, "only a change wakes");
    physics.controls_mut(id).unwrap().turn = 0.5;
    physics.step(DT_S, &site);
    assert!(!physics.ship(id).unwrap().asleep);
    run_to_sleep(&mut physics, id, &site, 5.0);

    // Patch 0 is 45 m away, patch 10 lies under a leg.
    site.lay_patch(&mut physics, 0, &|_, _| 0.0);
    assert!(physics.ship(id).unwrap().asleep);
    site.lay_patch(&mut physics, 10, &|_, _| -0.1);
    assert!(!physics.ship(id).unwrap().asleep);
    run_to_sleep(&mut physics, id, &site, 20.0);
    physics.set_ground(GroundKey([10, 0, 0, 0]), None);
    assert!(!physics.ship(id).unwrap().asleep);
}

#[test]
fn a_dig_under_a_leg_lets_the_ship_settle() {
    let site = Site::planet();
    let (mut physics, id) = parked(&site);
    site.lay_patch(&mut physics, 10, &|x, z| {
        if (x - 2.0).hypot(z - 4.5) < 1.5 {
            -3.0
        } else {
            0.0
        }
    });
    run_to_sleep(&mut physics, id, &site, 30.0);
    let state = physics.ship(id).unwrap();
    let upright = state.pose.dir_out(DVec3::Y).dot(site.up());
    println!("over the hole: up . up = {upright:.4}");
    assert!(upright > 0.9);
    assert!(site.height_m(state) > 0.0);
}

#[test]
fn a_parked_ship_outlasts_the_loss_of_its_ground() {
    let site = Site::planet();
    let (mut physics, id) = parked(&site);
    let rest = physics.ship(id).unwrap().clone();
    for _ in 0..5 {
        let before = physics.ship(id).unwrap().pose;
        for i in 0..16 {
            physics.drop_ground(GroundKey([i, 0, 0, 0]));
        }
        physics.hold(id, true);
        run(&mut physics, &site, 5.0);
        let state = physics.ship(id).unwrap();
        assert!(state.waits_for_ground);
        assert_eq!(state.pose, before);
        site.lay(&mut physics, |_, _| 0.0);
        physics.hold(id, false);
        run_to_sleep(&mut physics, id, &site, 10.0);
    }
    let moved = moved_m(&physics, id, &rest);
    assert_near("moved by five reloads, m", moved, 0.0, 0.001);
}

#[test]
fn a_held_ship_goes_on_as_it_was() {
    let site = Site::planet();
    let (mut physics, id) = with_ship(boxy(), site.above(100.0));
    run(&mut physics, &site, 1.0);
    let before = physics.ship(id).unwrap().clone();
    physics.hold(id, true);
    run(&mut physics, &site, 5.0);
    let held = physics.ship(id).unwrap();
    assert_eq!(
        (held.pose, held.velocity_m_s),
        (before.pose, before.velocity_m_s)
    );
    physics.hold(id, false);
    run(&mut physics, &site, 1.0);
    let speed = -physics.ship(id).unwrap().velocity_m_s.dot(site.up());
    assert_near(
        "speed after 1 s, 5 s held and 1 s, m/s",
        speed,
        2.0 * G,
        1.0e-6,
    );
}

#[test]
fn legs_lower_the_ship_onto_its_belly_and_lift_it_again() {
    let site = Site::planet();
    let (mut physics, id) = parked(&site);
    physics.controls_mut(id).unwrap().gear_down = false;
    physics.step(DT_S, &site);
    run_to_sleep(&mut physics, id, &site, 20.0);
    let state = physics.ship(id).unwrap();
    assert!(state.hull_on_ground && state.legs.iter().all(|l| l.out == 0.0 && !l.on_ground));
    assert_near("height on the belly, m", site.height_m(state), 0.0, 0.02);
    physics.controls_mut(id).unwrap().gear_down = true;
    physics.step(DT_S, &site);
    run_to_sleep(&mut physics, id, &site, 20.0);
    let state = physics.ship(id).unwrap();
    assert_near(
        "height on the legs, m",
        site.height_m(state),
        SOLE_M - SAG_M,
        0.003,
    );
}

#[test]
fn a_patch_that_comes_back_empty_wakes_the_ship_that_slept_there() {
    let site = Site::planet();
    let (mut physics, id) = parked(&site);
    physics.set_ground(GroundKey([99, 0, 0, 0]), None);
    assert!(
        physics.ship(id).unwrap().asleep,
        "a key never seen changes nothing"
    );
    for i in [5, 6, 9, 10] {
        physics.drop_ground(GroundKey([i, 0, 0, 0]));
    }
    assert!(physics.ship(id).unwrap().asleep);
    for i in [5, 6, 9, 10] {
        physics.set_ground(GroundKey([i, 0, 0, 0]), None);
    }
    run(&mut physics, &site, 1.0);
    let state = physics.ship(id).unwrap();
    assert!(!state.asleep && state.velocity_m_s.length() > 5.0);
}

#[test]
fn a_leg_does_not_stand_on_the_back_of_the_ground() {
    let site = Site::planet();
    let (mut physics, id) = with_ship(boxy(), site.above(SOLE_M - 0.2));
    // A ceiling: triangles that face down, seen by the legs from inside the rock.
    let across = [(-20.0, -20.0), (20.0, -20.0), (20.0, 20.0), (-20.0, 20.0)];
    let corners = across.map(|(x, z)| site.pose.dir_out(DVec3::new(x, 0.0, z)).as_vec3());
    let origin = site.pose.position_m;
    for (faces, stands) in [
        ([[0, 1, 2], [0, 2, 3]], false),
        ([[0, 2, 1], [0, 3, 2]], true),
    ] {
        let patch = Ground::build(origin, &corners, &faces);
        physics.set_ground(GroundKey([0; 4]), patch);
        physics.place(id, site.above(SOLE_M - 0.2), DVec3::ZERO);
        physics.step(DT_S, &site);
        let state = physics.ship(id).unwrap();
        assert!(
            state.legs.iter().all(|l| l.on_ground == stands),
            "{state:?}"
        );
    }
    // A new place forgets the contacts of the old one at once.
    physics.place(id, site.above(100.0), DVec3::ZERO);
    let state = physics.ship(id).unwrap();
    assert!(
        state
            .legs
            .iter()
            .all(|l| !l.on_ground && l.pressed_m == 0.0)
    );
}

#[test]
fn a_ship_wakes_when_the_one_beside_it_goes() {
    let site = Site::planet();
    let (mut physics, a) = parked(&site);
    for remove in [true, false] {
        let beside = site.at(DVec3::new(6.0, SOLE_M, 0.0), DQuat::IDENTITY);
        let b = physics.add_ship(boxy(), beside);
        run_to_sleep(&mut physics, b, &site, 20.0);
        run_to_sleep(&mut physics, a, &site, 20.0);
        if remove {
            physics.remove_ship(b);
        } else {
            physics.place(b, site.above(300.0), DVec3::ZERO);
        }
        assert!(!physics.ship(a).unwrap().asleep);
    }
}

#[test]
fn what_is_not_finite_is_refused() {
    let site = Site::planet();
    let (mut physics, id) = parked(&site);
    let rest = physics.ship(id).unwrap().clone();
    physics.push(id, DVec3::NAN, DVec3::ZERO);
    physics.place(id, rest.pose, DVec3::INFINITY);
    physics.load(id, f64::NAN, 0.0);
    assert_eq!(physics.ship(id).unwrap(), &rest);
    let broken = Site {
        gravity: f64::NAN,
        ..site
    };
    physics.push(id, site.up() * 3.0e4, rest.pose.position_m);
    run(&mut physics, &broken, 0.1);
    assert_finite(physics.ship(id).unwrap());
}

#[test]
fn a_docked_ship_stays_put_and_leaves_with_the_push() {
    for site in Site::both() {
        let (mut physics, id) = with_ship(boxy(), site.above(50.0));
        let pose = site.above(30.0);
        physics.dock(id, pose);
        let controls = physics.controls_mut(id).unwrap();
        (controls.engines, controls.up) = (true, 1.0);
        run(&mut physics, &site, 10.0);
        let state = physics.ship(id).unwrap();
        assert_eq!(state.pose, pose);
        assert_eq!(state.mode, FlightMode::Docked);
        assert_eq!(state.velocity_m_s, DVec3::ZERO);

        let push = site.up().any_orthonormal_vector();
        physics.undock(id, push);
        assert_eq!(physics.ship(id).unwrap().velocity_m_s, push);
        run(&mut physics, &site, 0.5);
        let state = physics.ship(id).unwrap();
        assert!(state.velocity_m_s.dot(push) > 0.3, "{state:?}");
        assert_ne!(state.mode, FlightMode::Docked);
    }
}
