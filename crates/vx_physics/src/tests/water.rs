//! Floating.

use super::*;

/// Depth of the test ship's floor under water: its mass over its area and the water's density.
const DRAUGHT_M: f64 = 30_000.0 / (1000.0 * 5.0 * 12.0);

#[test]
fn a_box_floats_as_deep_as_its_mass_says() {
    for mut site in Site::both() {
        site.water_m = Some(0.0);
        site.density = 1.2;
        let tilt = DQuat::from_euler(glam::EulerRot::XYZ, 0.1, 0.4, -0.15);
        let start = site.at(DVec3::Y * 1.0, tilt);
        let (mut physics, id) = with_ship(boxy(), start);
        run(&mut physics, &site, 20.0);
        let state = physics.ship(id).unwrap();
        assert_near(
            "bobbing after 20 s, m/s",
            state.velocity_m_s.length(),
            0.0,
            0.005,
        );
        assert_near("draught, m", -site.height_m(state), DRAUGHT_M, 0.02);
        assert_near("share under water", state.afloat, DRAUGHT_M / 3.0, 0.01);
        let upright = state.pose.dir_out(DVec3::Y).dot(site.up());
        assert_near("upright", upright, 1.0, 1.0e-4);
        run_to_sleep(&mut physics, id, &site, 20.0);
        // The tide comes in.
        site.water_m = Some(0.3);
        physics.step(DT_S, &site);
        assert!(!physics.ship(id).unwrap().asleep);
        run_to_sleep(&mut physics, id, &site, 40.0);
        let depth = 0.3 - site.height_m(physics.ship(id).unwrap());
        assert_near("draught on the higher water, m", depth, DRAUGHT_M, 0.02);
    }
}

#[test]
fn a_box_on_its_side_floats_too() {
    let site = Site {
        water_m: Some(0.0),
        ..Site::planet()
    };
    let on_side = DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2);
    let (mut physics, id) = with_ship(boxy(), site.at(DVec3::Y, on_side));
    run(&mut physics, &site, 60.0);
    let state = physics.ship(id).unwrap();
    assert_finite(state);
    assert_near("share under water", state.afloat, DRAUGHT_M / 3.0, 0.01);
}

#[test]
fn an_impact_on_water_ends_the_dive() {
    let site = Site {
        water_m: Some(0.0),
        ..Site::planet()
    };
    let (mut physics, id) = with_ship(boxy(), site.above(20.0));
    let dive = site.pose.dir_out(DVec3::new(0.0, -90.0, -120.0));
    physics.place(id, site.above(20.0), dive);
    let mut fastest = 0.0_f64;
    for _ in 0..120 * 60 {
        physics.step(DT_S, &site);
        let state = physics.ship(id).unwrap();
        assert_finite(state);
        fastest = fastest.max(state.velocity_m_s.length());
    }
    assert!(fastest < 155.0, "{fastest}");
    let state = physics.ship(id).unwrap();
    assert_near(
        "share under water at last",
        state.afloat,
        DRAUGHT_M / 3.0,
        0.02,
    );
    let expected = (90.0 * 90.0 + 2.0 * G * 20.0_f64).sqrt();
    assert_near(
        "speed into the water, m/s",
        state.touchdown_m_s,
        expected,
        0.1,
    );
    assert_eq!(state.touchdowns, 1);
}

#[test]
fn an_empty_tank_refills_afloat_so_that_nobody_is_trapped() {
    let mut site = Site::planet();
    site.water_m = Some(0.0);
    let mut desc = boxy();
    desc.tank.burn_kg_n_s = 1.0e-4;
    let (mut physics, id) = with_ship(desc, site.above(0.0));
    physics.load(id, 0.0, 0.0);
    run(&mut physics, &site, 10.0);
    assert!(physics.ship(id).unwrap().fuel_kg > 100.0);
}

#[test]
fn the_height_is_told_over_land_and_water_with_the_engines_off_too() {
    let mut site = Site::planet();
    // A lake 20 m deep.
    site.told = |_, _| -20.0;
    let (mut physics, id) = with_ship(boxy(), site.above(50.0));
    physics.step(DT_S, &site);
    let dry = physics.ship(id).unwrap().height_m;
    assert_near("over land, m", dry, 70.0 - SOLE_M, 0.01);
    site.water_m = Some(0.0);
    physics.step(DT_S, &site);
    let over = physics.ship(id).unwrap().height_m;
    assert!((45.0..=50.1).contains(&over), "over water: {over}");
    run(&mut physics, &site, 30.0);
    let state = physics.ship(id).unwrap();
    assert!(
        state.afloat > 0.0 && state.height_m < 0.1,
        "afloat: {state:?}"
    );
}
