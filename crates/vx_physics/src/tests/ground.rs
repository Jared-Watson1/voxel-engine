//! Landings, falls and impacts on the ground.

use std::time::Instant;

use super::*;
use crate::ground::Patches;

/// Uneven ground with bumps of about a metre.
fn rough(x: f64, z: f64) -> f64 {
    (x * 0.7).sin() * 0.5 + (z * 0.9 + x * 0.3).cos() * 0.6
}

#[test]
fn a_drop_from_three_metres_stays_above_the_ground() {
    for site in Site::both() {
        let (mut physics, id) = with_ship(boxy(), site.above(SOLE_M + 3.0));
        site.lay(&mut physics, |_, _| 0.0);
        let mut lowest = f64::MAX;
        for _ in 0..120 * 20 {
            physics.step(DT_S, &site);
            lowest = lowest.min(site.height_m(physics.ship(id).unwrap()));
        }
        let state = physics.ship(id).unwrap();
        assert!(state.asleep);
        println!("lowest height of the floor after a drop of 3 m: {lowest:.4} m");
        assert!(lowest > -0.02);
        let expected = (2.0 * G * 3.0_f64).sqrt();
        assert_near("touch down, m/s", state.touchdown_m_s, expected, 0.1);
        assert_eq!(state.touchdowns, 1);
        assert!(state.legs.iter().all(|l| l.on_ground));
    }
}

#[test]
fn a_parked_ship_never_touched_down() {
    let site = Site::planet();
    let (mut physics, id) = with_ship(boxy(), site.above(SOLE_M - 0.2));
    site.lay(&mut physics, |_, _| 0.0);
    run_to_sleep(&mut physics, id, &site, 20.0);
    assert_eq!(physics.ship(id).unwrap().touchdowns, 0);
}

#[test]
fn a_ship_on_its_roof_rests_on_the_hull() {
    for site in Site::both() {
        let over = DQuat::from_rotation_z(std::f64::consts::PI);
        let (mut physics, id) = with_ship(boxy(), site.at(DVec3::Y * 4.0, over));
        site.lay(&mut physics, |_, _| 0.0);
        let t = run_to_sleep(&mut physics, id, &site, 30.0);
        let state = physics.ship(id).unwrap();
        println!("on the roof after {t:.2} s");
        assert!(state.hull_on_ground);
        assert!(state.legs.iter().all(|l| !l.on_ground));
        assert_near("height of the floor, m", site.height_m(state), 3.0, 0.02);
    }
}

#[test]
fn an_impact_at_150_m_s_stays_finite_and_on_its_side() {
    // Level into a wall, a dive, and a roll into rough ground.
    let cases = [
        (DVec3::new(0.0, 0.0, -150.0), DQuat::IDENTITY),
        (DVec3::new(0.0, -150.0, 0.0), DQuat::IDENTITY),
        (DVec3::new(90.0, -70.0, -97.0), DQuat::from_rotation_z(2.0)),
    ];
    for (i, (velocity, turn)) in cases.into_iter().enumerate() {
        let site = Site::planet();
        let start = site.at(DVec3::new(0.0, 15.0, 20.0), turn);
        let (mut physics, id) = with_ship(boxy(), start);
        site.lay(&mut physics, |x, z| {
            rough(x, z) + 60.0 / (1.0 + (z + 20.0).exp())
        });
        physics.place(id, start, site.pose.dir_out(velocity));
        let (mut fastest, mut deepest) = (0.0_f64, f64::MAX);
        for _ in 0..120 * 20 {
            physics.step(DT_S, &site);
            let state = physics.ship(id).unwrap();
            assert_finite(state);
            let p = site
                .pose
                .point_in(state.pose.point_out(state.centre_of_mass_m));
            if p.x.abs() > 60.0 || p.z.abs() > 60.0 {
                break;
            }
            fastest = fastest.max(state.velocity_m_s.length());
            let ground = rough(p.x, p.z) + 60.0 / (1.0 + (p.z + 20.0).exp());
            deepest = deepest.min(p.y - ground);
        }
        let state = physics.ship(id).unwrap();
        println!(
            "impact {i}: fastest {fastest:.1} m/s, centre at least {deepest:.2} m over ground, at last {:.3} m/s",
            state.velocity_m_s.length()
        );
        assert!(fastest < 155.0);
        assert!(state.touchdowns > 0);
        assert!(
            deepest > -1.0,
            "the centre went {deepest} m into the ground"
        );
    }
}

/// Energy of motion and height of a test ship, with the uniform box's own inertia.
fn energy_j(site: &Site, state: &ShipState) -> f64 {
    let half = DVec3::new(2.5, 1.5, 6.0);
    let sq = half * half;
    let inertia = DVec3::new(sq.y + sq.z, sq.z + sq.x, sq.x + sq.y) * 1.0e4;
    let spin = state.pose.dir_in(state.spin_rad_s);
    let centre = site
        .pose
        .point_in(state.pose.point_out(state.centre_of_mass_m));
    0.5 * 3.0e4 * state.velocity_m_s.length_squared()
        + 0.5 * (inertia * spin).dot(spin)
        + 3.0e4 * G * centre.y
}

#[test]
fn a_dive_at_150_m_s_ends_on_flat_ground_without_a_throw() {
    for (legs_out, turn) in [(true, 0.0), (false, 0.0), (false, 0.7), (false, 3.1)] {
        let site = Site::planet();
        let start = site.at(DVec3::Y * 40.0, DQuat::from_rotation_z(turn));
        let mut desc = boxy();
        if !legs_out {
            desc.legs.clear();
        }
        let (mut physics, id) = with_ship(desc, start);
        site.lay(&mut physics, |_, _| 0.0);
        physics.place(id, start, site.up() * -150.0);
        let mut energy = energy_j(&site, physics.ship(id).unwrap());
        let whole = energy;
        let (mut lowest, mut rise) = (f64::MAX, 0.0_f64);
        for _ in 0..120 * 30 {
            physics.step(DT_S, &site);
            let state = physics.ship(id).unwrap();
            assert_finite(state);
            let centre = site
                .pose
                .point_in(state.pose.point_out(state.centre_of_mass_m));
            // Off its edge the ship is hurled past the end of the ground.
            if state.asleep || centre.x.abs().max(centre.z.abs()) > 57.0 {
                break;
            }
            lowest = lowest.min(centre.y);
            rise = rise.max(state.velocity_m_s.dot(site.up()));
            let now = energy_j(&site, state);
            // The struts keep a little and give it back.
            assert!(now < energy + 0.01 * whole, "{now} J after {energy} J");
            energy = energy.min(now);
        }
        let state = physics.ship(id).unwrap();
        println!(
            "dive, legs {legs_out}, turned {turn}: into the ground at {:.1} m/s, centre at least \
             {lowest:.2} m up, up again at {rise:.2} m/s, {:.1} % of the energy left, asleep {}",
            state.touchdown_m_s,
            100.0 * energy / whole,
            state.asleep
        );
        // The hull reaches 1.5 m from the centre.
        assert!(lowest > 1.4, "{lowest}");
        if turn == 0.0 {
            assert!(rise < 4.0 && state.asleep, "{rise}");
        }
    }
}

#[test]
fn a_ship_rests_on_uneven_ground_wherever_it_is_put() {
    let site = Site::planet();
    for (x, z, turn) in [
        (0.0, 0.0, 0.0),
        (7.0, -11.0, 0.8),
        (-15.0, 9.0, 2.0),
        (3.0, 20.0, 4.0),
    ] {
        let start = site.at(DVec3::new(x, 3.0, z), DQuat::from_rotation_y(turn));
        let (mut physics, id) = with_ship(boxy(), start);
        site.lay(&mut physics, rough);
        let t = run_to_sleep(&mut physics, id, &site, 30.0);
        let rest = physics.ship(id).unwrap().clone();
        let p = site.pose.point_in(rest.pose.position_m);
        println!(
            "uneven ground at {x}, {z}: asleep after {t:.2} s, floor {:.2} m up",
            p.y
        );
        assert!(p.y > -1.2 && p.y < 2.5, "{p}");
        assert!(rest.pose.dir_out(DVec3::Y).dot(site.up()) > 0.8);
        run(&mut physics, &site, 10.0);
        assert_eq!(physics.ship(id).unwrap(), &rest);
    }
}

#[test]
fn a_hull_reports_the_speed_it_met_the_ground_with() {
    let site = Site::planet();
    let mut desc = boxy();
    desc.legs.clear();
    let (mut physics, id) = with_ship(desc, site.above(3.0));
    site.lay(&mut physics, |_, _| 0.0);
    run_to_sleep(&mut physics, id, &site, 20.0);
    let state = physics.ship(id).unwrap();
    let expected = (2.0 * G * 3.0_f64).sqrt();
    assert_near(
        "hull on the ground at, m/s",
        state.touchdown_m_s,
        expected,
        0.1,
    );
    assert_eq!(state.touchdowns, 1);
}

/// Two ships thrown onto rough ground, one of them into the other, with the patches of ground
/// laid in the order given.
fn rough_scene(order: impl Iterator<Item = i32>) -> Vec<ShipState> {
    let site = Site {
        density: 1.2,
        water_m: Some(-0.4),
        ..Site::planet()
    };
    let lean = DQuat::from_euler(glam::EulerRot::XYZ, 0.3, 0.8, -0.5);
    let (mut physics, a) = with_ship(boxy(), site.at(DVec3::Y * 6.0, lean));
    for i in order {
        site.lay_patch(&mut physics, i, &rough);
    }
    let start = site.at(DVec3::new(0.0, 9.0, 25.0), DQuat::IDENTITY);
    let b = physics.add_ship(boxy(), start);
    physics.place(b, start, site.pose.dir_out(DVec3::new(1.0, 0.0, -25.0)));
    let controls = physics.controls_mut(b).unwrap();
    controls.engines = true;
    controls.computer = false;
    controls.up = 0.4;
    let mut states = Vec::new();
    for _ in 0..120 * 10 {
        physics.step(DT_S, &site);
        states.push(physics.ship(a).unwrap().clone());
        states.push(physics.ship(b).unwrap().clone());
    }
    states
}

#[test]
fn two_runs_give_equal_bits() {
    let one = rough_scene(0..16);
    let bits = |s: &ShipState| {
        let q = s.pose.orientation;
        let turn = DVec3::new(q.x, q.y, q.z);
        [s.pose.position_m, turn, s.velocity_m_s, s.spin_rad_s]
            .map(|v| v.to_array().map(f64::to_bits))
    };
    let shuffled = (0..16).map(|i| (i * 7 + 3) % 16);
    for two in [rough_scene(0..16), rough_scene(shuffled)] {
        let mut pairs = one.iter().zip(&two);
        assert!(pairs.all(|(a, b)| bits(a) == bits(b) && a == b));
    }
    assert!(one.iter().any(|s| s.hull_on_ground));
}

#[test]
fn a_ship_that_runs_into_a_sleeping_one_wakes_it() {
    let site = Site::planet();
    let (mut physics, a) = with_ship(boxy(), site.above(SOLE_M));
    site.lay(&mut physics, |_, _| 0.0);
    run_to_sleep(&mut physics, a, &site, 20.0);
    let rest = physics.ship(a).unwrap().pose;
    let start = site.at(DVec3::new(15.0, SOLE_M, 0.0), DQuat::IDENTITY);
    let b = physics.add_ship(boxy(), start);
    physics.place(b, start, site.pose.dir_out(DVec3::NEG_X * 15.0));
    run(&mut physics, &site, 2.0);
    let moved = (physics.ship(a).unwrap().pose.position_m - rest.position_m).length();
    println!("the ship that was hit moved {moved:.2} m");
    assert!(moved > 0.1);
    run_to_sleep(&mut physics, a, &site, 30.0);
    run_to_sleep(&mut physics, b, &site, 30.0);
    run(&mut physics, &site, 5.0);
    assert!(physics.ship(a).unwrap().asleep && physics.ship(b).unwrap().asleep);
}

#[test]
fn a_step_over_16_patches_is_quick() {
    let site = Site {
        density: 1.2,
        water_m: Some(-20.0),
        ..Site::planet()
    };
    // Cost per step over a run, each step timed: a mean and the slowest.
    let time = |physics: &mut Physics, what: &str| {
        let mut times: Vec<f64> = (0..600)
            .map(|_| {
                let start = Instant::now();
                physics.step(DT_S, &site);
                start.elapsed().as_secs_f64() * 1.0e3
            })
            .collect();
        times.sort_by(f64::total_cmp);
        let mean = times.iter().sum::<f64>() / 600.0;
        println!(
            "step {what}: mean {mean:.4} ms, 99th {:.4} ms, slowest {:.4} ms",
            times[594], times[599]
        );
    };
    let (mut physics, id) = with_ship(boxy(), site.above(SOLE_M + 1.0));
    site.lay(&mut physics, rough);
    let controls = physics.controls_mut(id).unwrap();
    controls.engines = true;
    controls.computer = false;
    controls.up = 0.1;
    time(&mut physics, "on its legs");
    physics.controls_mut(id).unwrap().gear_down = false;
    run(&mut physics, &site, 3.0);
    time(&mut physics, "on its belly");
    let start = site.at(DVec3::new(0.0, 5.0, 60.0), DQuat::IDENTITY);
    physics.place(id, start, site.pose.dir_out(DVec3::Z * -20.0));
    time(&mut physics, "sliding at 20 m/s");
}

/// Every triangle of a patch has its own normal, and a ray tells that of the one it hits.
#[test]
fn a_ray_tells_the_normal_of_the_ground_it_hits() {
    let site = Site::planet();
    // Level up to z = 0, down with 45 degrees up to 10, then up with a rise of 2.
    let heights = [(-20.0, 0.0), (0.0, 0.0), (10.0, -10.0), (20.0, 10.0)];
    let vertices: Vec<Vec3> = heights
        .iter()
        .flat_map(|&(z, y)| [-5.0, 5.0].map(|x| DVec3::new(x, y, z)))
        .map(|v| site.pose.dir_out(v).as_vec3())
        .collect();
    let strips = [0, 2, 4].map(|a| [[a, a + 2, a + 1], [a + 1, a + 2, a + 3]]);
    let mut patches = Patches::default();
    let ground = Ground::build(site.pose.position_m, &vertices, &strips.concat()).unwrap();
    patches.insert(GroundKey([0; 4]), ground);
    for (z, height, normal) in [
        (-10.5, 0.0, DVec3::Y),
        (4.5, -4.5, DVec3::new(0.0, 1.0, 1.0)),
        (15.5, 1.0, DVec3::new(0.0, 1.0, -2.0)),
    ] {
        for x in [-3.3, 3.3] {
            let from = site.pose.point_out(DVec3::new(x, 40.0, z));
            let hit = patches.cast(from, -site.up(), 80.0).unwrap();
            let off = (site.pose.dir_in(hit.normal) - normal.normalize()).length();
            assert_near("height hit, m", 40.0 - hit.distance_m, height, 1.0e-4);
            assert_near("normal off by", off, 0.0, 1.0e-4);
        }
    }
}
