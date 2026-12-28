//! Weight, thrust and air.

use super::*;
use crate::forces::Weight;
use crate::{FlightMode, Swing};

#[test]
fn a_ship_falls_as_newton_says() {
    for site in Site::both() {
        let (mut physics, id) = with_ship(boxy(), site.above(500.0));
        run(&mut physics, &site, 3.0);
        let state = physics.ship(id).unwrap();
        let fallen = 500.0 - site.height_m(state);
        let expected = 0.5 * G * 9.0;
        assert_near("fall in 3 s, m", fallen, expected, 0.001 * expected);
        assert!(state.felt_m_s2.length() < 1.0e-6, "{}", state.felt_m_s2);
        assert!(!state.asleep);
    }
}

#[test]
fn neither_speed_nor_turn_is_capped() {
    let site = Site {
        gravity: 0.0,
        ..Site::planet()
    };
    let (mut physics, id) = with_ship(boxy(), site.above(0.0));
    let start = site.above(0.0).position_m;
    let ahead = site.pose.dir_out(DVec3::NEG_Z);
    physics.place(id, site.above(0.0), ahead * 2000.0);
    run(&mut physics, &site, 1.0);
    let state = physics.ship(id).unwrap();
    assert_near("speed, m/s", state.velocity_m_s.dot(ahead), 2000.0, 1.0e-6);
    let way = (state.pose.position_m - start).length();
    assert_near("way in 1 s, m", way, 2000.0, 1.0e-3);

    // Two opposite pushes turn the ship about its up axis at 150 rad/s, 72 degrees a step.
    let i_up = 30_000.0 / 3.0 * (2.5 * 2.5 + 6.0 * 6.0);
    let push = site.pose.dir_out(DVec3::X) * (i_up * 150.0 / 2.0);
    let centre = state.pose.point_out(state.centre_of_mass_m);
    physics.push(id, push, centre - ahead);
    physics.push(id, -push, centre + ahead);
    let spin = physics.ship(id).unwrap().spin_rad_s.length();
    assert_near("turn at first, rad/s", spin, 150.0, 0.01);
    run(&mut physics, &site, 1.0);
    let spin = physics.ship(id).unwrap().spin_rad_s.length();
    assert_near("turn after 1 s, rad/s", spin, 150.0, 0.1);
}

#[test]
fn drag_ends_the_fall_at_the_terminal_speed() {
    let site = Site {
        density: 1.2,
        ..Site::planet()
    };
    let (mut physics, id) = with_ship(boxy(), site.above(0.0));
    run(&mut physics, &site, 60.0);
    let fall = -physics.ship(id).unwrap().velocity_m_s.dot(site.up());
    let expected = (2.0 * 30_000.0 * G / (1.2 * 60.0_f64)).sqrt();
    assert_near("terminal speed, m/s", fall, expected, 0.01 * expected);
}

#[test]
fn lift_follows_the_angle_of_attack() {
    let site = Site {
        density: 1.2,
        gravity: 0.0,
        ..Site::planet()
    };
    let mut desc = boxy();
    desc.air.drag_area_m2 = DVec3::ZERO;
    desc.air.lift_area_m2 = 80.0;
    let (mut physics, id) = with_ship(desc, site.above(0.0));
    // The path points 0.05 rad below the nose.
    let path = site.pose.dir_out(DVec3::new(0.0, -0.05, -1.0)).normalize();
    physics.place(id, site.above(0.0), path * 100.0);
    physics.step(DT_S, &site);
    let felt = physics.ship(id).unwrap().felt_m_s2;
    let expected = 0.5 * 1.2 * 100.0 * 100.0 * 80.0 * 0.05 / 30_000.0;
    assert_near("lift, m/s2", felt.y, expected, 0.01 * expected);
}

#[test]
fn air_slows_a_turn() {
    let site = Site {
        density: 1.225,
        gravity: 0.0,
        ..Site::origin()
    };
    let mut desc = boxy();
    desc.air.drag_area_m2 = DVec3::ZERO;
    let i_up = 30_000.0 / 3.0 * (2.5 * 2.5 + 6.0 * 6.0);
    desc.air.spin_damping_n_m_s = i_up / 2.0;
    let (mut physics, id) = with_ship(desc, site.above(0.0));
    let centre = DVec3::new(0.0, 1.5, 0.0);
    physics.push(id, DVec3::X * i_up * 0.5, centre + DVec3::Z);
    physics.push(id, DVec3::X * i_up * -0.5, centre - DVec3::Z);
    run(&mut physics, &site, 2.0);
    let spin = physics.ship(id).unwrap().spin_rad_s.length();
    let expected = (-1.0_f64).exp();
    assert_near("turn after one time constant, rad/s", spin, expected, 0.01);
}

#[test]
fn thrust_equal_to_the_weight_holds_the_height() {
    for site in Site::both() {
        let (mut physics, id) = with_ship(boxy(), site.above(50.0));
        let weight_n = physics.ship(id).unwrap().mass_kg * G;
        let controls = physics.controls_mut(id).unwrap();
        controls.engines = true;
        controls.computer = false;
        controls.up = weight_n / 600_000.0;
        run(&mut physics, &site, 3.0);
        physics.place(id, site.above(50.0), DVec3::ZERO);
        let mut most = 0.0_f64;
        for _ in 0..1200 {
            physics.step(DT_S, &site);
            most = most.max((site.height_m(physics.ship(id).unwrap()) - 50.0).abs());
        }
        assert_near("greatest error of height in 10 s, m", most, 0.0, 0.01);
        assert_eq!(physics.ship(id).unwrap().mode, FlightMode::Manual);
    }
}

#[test]
fn thrust_follows_its_response_and_its_limit() {
    let site = Site::origin();
    let (mut physics, id) = with_ship(boxy(), site.above(500.0));
    physics.limit_thruster(id, 1, 0.25);
    let controls = physics.controls_mut(id).unwrap();
    controls.engines = true;
    controls.computer = false;
    controls.up = 1.0;
    run(&mut physics, &site, 0.2);
    let thrust = physics.ship(id).unwrap().thrusters[0].thrust;
    assert_near("thrust after the response time", thrust, 0.632, 0.015);
    run(&mut physics, &site, 3.0);
    let state = physics.ship(id).unwrap();
    assert_eq!(state.thrusters[0].thrust, 1.0);
    assert_eq!(state.thrusters[1].thrust, 0.25);
    physics.controls_mut(id).unwrap().engines = false;
    run(&mut physics, &site, 3.0);
    assert_eq!(physics.ship(id).unwrap().thrusters[0].thrust, 0.0);
}

#[test]
fn an_engine_swings_at_its_rate_within_its_range() {
    use crate::forces::{ThrusterTarget, follow, thrust_n};
    let engine = Thruster {
        swing: Some(Swing {
            axis: DVec3::X,
            min_rad: -0.5,
            max_rad: 1.0,
            steered_max_rad: None,
            rate_rad_s: 0.5,
        }),
        ..boxy().thrusters[0].clone()
    };
    let mut state = crate::ThrusterState::default();
    let target = ThrusterTarget {
        thrust: 1.0,
        swing_rad: 2.0,
    };
    for _ in 0..120 {
        follow(&engine, &mut state, target, false, DT_S);
    }
    assert_near("swing after 1 s, rad", state.swing_rad, 0.5, 1.0e-9);
    for _ in 0..240 {
        follow(&engine, &mut state, target, false, DT_S);
    }
    assert_near("swing at its end, rad", state.swing_rad, 1.0, 1.0e-9);
    // Right handed about +X, up turns towards +Z.
    let force = thrust_n(&engine, &state);
    let expected = DVec3::new(0.0, 1.0_f64.cos(), 1.0_f64.sin()) * 150_000.0;
    assert!((force - expected).length() < 1.0, "{force}");
}

#[test]
fn main_thrusters_burn_the_fuel_and_stop_without_it() {
    let site = Site {
        gravity: 0.0,
        ..Site::origin()
    };
    let mut desc = boxy();
    desc.tank.burn_kg_n_s = 1.0e-4;
    let (mut physics, id) = with_ship(desc, site.above(0.0));
    let state = physics.ship(id).unwrap();
    assert_eq!((state.fuel_kg, state.mass_kg), (4000.0, 34_000.0));
    let controls = physics.controls_mut(id).unwrap();
    controls.engines = true;
    controls.computer = false;
    controls.up = 1.0;
    // 600 kN burn 60 kg/s; the thrust that is missing at first is that of one response time.
    run(&mut physics, &site, 10.0);
    let state = physics.ship(id).unwrap();
    assert_near("fuel after 10 s, kg", state.fuel_kg, 3412.0, 2.0);
    assert_near("mass, kg", state.mass_kg, 30_000.0 + state.fuel_kg, 1.0e-9);
    let used = state.fuel_kg;
    // The rocket equation: the speed is the exhaust speed of 10 km/s times the log of the
    // masses.
    let expected = 1.0e4 * (34_000.0 / (30_000.0 + used)).ln();
    let speed = state.velocity_m_s.length();
    assert_near("speed gained, m/s", speed, expected, 0.001 * expected);
    while physics.ship(id).unwrap().fuel_kg > 0.0 {
        assert_eq!(physics.ship(id).unwrap().thrusters[0].thrust, 1.0);
        physics.step(DT_S, &site);
    }
    // The first step without fuel is one without thrust.
    physics.step(DT_S, &site);
    let state = physics.ship(id).unwrap();
    assert_eq!(state.thrusters[0].thrust, 0.0);
}

#[test]
fn the_tank_refills_to_a_quarter_at_rest_only() {
    let site = Site::planet();
    let mut desc = boxy();
    desc.tank.burn_kg_n_s = 1.0e-4;
    let (mut physics, id) = with_ship(desc, site.above(400.0));
    physics.load(id, 0.0, 0.0);
    run(&mut physics, &site, 2.0);
    assert_eq!(physics.ship(id).unwrap().fuel_kg, 0.0);
    site.lay(&mut physics, |_, _| 0.0);
    physics.place(id, site.above(SOLE_M - 0.2), DVec3::ZERO);
    run(&mut physics, &site, 10.0);
    let fuel = physics.ship(id).unwrap().fuel_kg;
    assert_near("fuel after 10 s on the ground, kg", fuel, 200.0, 0.5);
    run(&mut physics, &site, 60.0);
    let state = physics.ship(id).unwrap();
    assert_eq!(state.fuel_kg, 1000.0);
    assert!(state.asleep);
}

#[test]
fn fuel_and_cargo_move_the_centre_of_mass() {
    let mut desc = boxy();
    desc.hold_m = DVec3::new(0.0, 1.5, 4.0);
    let pose = Site::origin().above(0.0);
    let weight = Weight::new(&desc, 0.0, 10_000.0, &pose);
    assert_eq!(weight.mass_kg, 40_000.0);
    assert_near("centre, m", weight.centre_m.z, 1.0, 1.0e-12);
    // The box about its middle, and both masses about the common centre.
    let expected = 30_000.0 / 3.0 * (1.5 * 1.5 + 6.0 * 6.0) + 30_000.0 + 10_000.0 * 9.0;
    assert_near("inertia about x", weight.inertia.x_axis.x, expected, 1.0e-6);
    let roll = 30_000.0 / 3.0 * (2.5 * 2.5 + 1.5 * 1.5);
    assert_near("inertia about z", weight.inertia.z_axis.z, roll, 1.0e-6);
}
