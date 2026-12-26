use vx_worldgen::{AtlasProgress, PlanetAtlas};

use super::*;
use crate::scene::tests::scene;
use crate::scene::world::STAGE_NAMES;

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
fn the_sea_is_under_a_ship() {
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
}

/// On a river the ship has its water, on land above its banks none.
#[test]
fn a_river_has_water_only_near_its_banks() {
    let mut planet = PlanetParams {
        radius_km: 100.0,
        ..PlanetParams::default()
    };
    planet.atlas.cells_per_face = 128;
    let atlas = PlanetAtlas::build(1, &planet, 4, &AtlasProgress::default());
    let points: Vec<DVec3> = (atlas.rivers().iter())
        .flat_map(|r| r.points.iter().map(|p| p.dir))
        .collect();
    let config = WorldConfig::default();
    let sampler = PlanetSampler::new(1, &planet, config.voxel_size_m, Arc::new(atlas));
    let jobs = JobSystem::new(1, &STAGE_NAMES);
    let terrain = Terrain {
        sampler: &Arc::new(sampler),
        planet: &planet,
        config: &config,
        edits: &EditLog::default(),
        jobs: &jobs,
    };
    let r = planet.radius_m();
    let (mut wet, mut dry) = (0, 0);
    for point in points.iter().step_by(1 + points.len() / 300) {
        let aside = point.any_orthonormal_vector();
        for off_m in [0.0, 20.0, 60.0, 150.0, 300.0] {
            let p = (*point * r + aside * off_m).normalize() * r;
            let Some(river) = terrain.sampler.river_at(p) else {
                continue;
            };
            let standing = terrain.sampler.water_level_m(p);
            let level = terrain.water_radius_m(p).map(|w| w - r);
            if river.depth_m > 0.0 {
                wet += 1;
                let level = level.expect("a river has water");
                let highest = standing.map_or(river.surface_m, |s| s.max(river.surface_m));
                assert!((level - highest).abs() < 1.0e-6);
                assert!(terrain.above_ground_m(p.normalize() * (r + level)) > -0.5);
            } else if river.depth_m < -BANK_M && standing.is_none() {
                dry += 1;
                assert_eq!(level, None);
            }
        }
    }
    assert!(wet > 20 && dry > 20, "{wet} wet, {dry} dry");
}
