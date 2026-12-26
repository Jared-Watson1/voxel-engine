use super::*;
use crate::scene::tests::scene;

#[test]
fn gravity_and_air_thin_out_upwards() {
    let scene = scene();
    let terrain = scene.terrain();
    let around = Around::new(&terrain, &[]);
    let r = terrain.planet.radius_m();
    let g = terrain.planet.surface_gravity_m_s2;
    let up = DVec3::new(0.6, -0.48, 0.64);
    let pull = |h: f64| around.gravity_m_s2(up * h, DVec3::ZERO);
    assert!(pull(r).distance(up * -g) < 1.0e-9);
    assert!(pull(2.0 * r).distance(up * -g / 4.0) < 1.0e-9);
    let air = |h: f64| around.air_density_kg_m3(up * (r + h));
    assert!((air(0.0) - 1.225).abs() < 1.0e-9);
    // 10 km of radius, a tenth of it air, 8 % of that the scale height.
    let planet = &terrain.planet.atmosphere;
    let scale_m = r * planet.height_fraction * planet.rayleigh_scale_height_fraction;
    assert!((air(scale_m) / air(0.0) - (-1.0_f64).exp()).abs() < 1.0e-9);
    // The place itself is asked where no ship is near.
    let level = terrain.water_radius_m(up * r).map(|w| r - w);
    assert_eq!(around.above_water_m(up * r), level);
}

#[test]
fn the_sea_is_under_a_ship_and_a_river_only_near_its_banks() {
    let scene = scene();
    let terrain = scene.terrain();
    let r = terrain.planet.radius_m();
    let dirs = || {
        (0..20_000).map(|i| {
            let a = f64::from(i) * 0.01;
            DVec3::new(a.cos(), 0.8 * (0.37 * a).sin(), a.sin()).normalize()
        })
    };
    let sea = dirs()
        .find(|d| terrain.sampler.height_m(*d) < -20.0)
        .expect("a sea");
    let waters = [(sea * r, terrain.water_radius_m(sea * r))];
    let around = Around::new(&terrain, &waters);
    let at = |h: f64| around.above_water_m(sea * (r + h)).expect("water");
    let level = terrain.sampler.water_level_m(sea).expect("a level");
    assert!((at(level + 3.0) - 3.0).abs() < 1.0e-6);
    assert!((at(level - 2.0) + 2.0).abs() < 1.0e-6);
    let mut rivers = 0;
    for d in dirs() {
        let Some(river) = terrain.sampler.river_at(d) else {
            continue;
        };
        let level = terrain.water_radius_m(d * r).map(|w| w - r);
        if river.depth_m > 0.0 {
            rivers += 1;
            assert!(level.expect("a river") >= river.surface_m - 1.0e-6);
        } else if river.depth_m < -BANK_M {
            let standing = terrain.sampler.water_level_m(d);
            assert_eq!(level.is_some(), standing.is_some());
        }
    }
    println!("{rivers} looks into rivers");
}
