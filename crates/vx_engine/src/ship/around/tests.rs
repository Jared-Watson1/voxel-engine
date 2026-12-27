use glam::DQuat;
use vx_core::{Pose, WorldPos};
use vx_physics::Physics;
use vx_voxel::{Brush, BrushOp, BrushShape};
use vx_worldgen::{AtlasProgress, PlanetAtlas};

use super::*;
use crate::scene::tests::scene;
use crate::scene::world::STAGE_NAMES;
use crate::ship::testship::flying_ship;

/// A planet of the default proportions with a smooth atlas, and what a flight reads of it.
struct Planet {
    params: PlanetParams,
    config: WorldConfig,
    sampler: Arc<PlanetSampler>,
    edits: EditLog,
    jobs: JobSystem,
}

impl Planet {
    fn new(radius_km: f64) -> Self {
        let mut params = PlanetParams {
            radius_km,
            ..PlanetParams::default()
        };
        params.atlas.cells_per_face = 64;
        Self::of(params, PlanetAtlas::placeholder(1, &params))
    }

    fn of(params: PlanetParams, atlas: PlanetAtlas) -> Self {
        let config = WorldConfig::default();
        let sampler = PlanetSampler::new(1, &params, config.voxel_size_m, Arc::new(atlas));
        Self {
            params,
            config,
            sampler: Arc::new(sampler),
            edits: EditLog::default(),
            jobs: JobSystem::new(1, &STAGE_NAMES),
        }
    }

    fn terrain(&self) -> Terrain<'_> {
        Terrain {
            sampler: &self.sampler,
            planet: &self.params,
            config: &self.config,
            edits: &self.edits,
            jobs: &self.jobs,
        }
    }
}

#[test]
fn gravity_and_air_thin_out_upwards() {
    let scene = scene();
    let terrain = scene.terrain();
    let sky = Sky::new(&terrain);
    let around = Around::new(&sky, &[]);
    let r = terrain.planet.radius_m();
    let g = terrain.planet.surface_gravity_m_s2;
    let up = DVec3::new(0.6, -0.48, 0.64);
    let pull = |h: f64| around.gravity_m_s2(up * h, DVec3::ZERO);
    assert!(pull(r).distance(up * -g) < 1.0e-9);
    assert!(pull(0.5 * r).distance(up * -g * 4.0) < 1.0e-9);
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

/// D92: gravity alone near the ground, true orbits from 25 km up.
#[test]
fn the_turning_fades_in_with_height() {
    let planet = Planet::new(300.0);
    let terrain = planet.terrain();
    let sky = Sky::new(&terrain);
    let around = Around::new(&sky, &[]);
    let globe = around.globe().unwrap();
    let r = globe.radius_m;
    assert_eq!((r, globe.free_m), (300_000.0, 25_000.0));
    let up = DVec3::new(0.6, -0.48, 0.64);
    let v = DVec3::new(500.0, 200.0, -900.0);
    let turning = |h: f64| {
        let p = up * (r + h);
        around.gravity_m_s2(p, v) + up * globe.mu_m3_s2 / ((r + h) * (r + h))
    };
    for h in [0.0, 1_000.0, 2_000.0] {
        assert!(turning(h).length() < 1.0e-9, "{h}: {}", turning(h));
    }
    let full = |h: f64| {
        let w = globe.spin_rad_s;
        -w.cross(w.cross(up * (r + h))) - 2.0 * w.cross(v)
    };
    assert!(turning(13_500.0).distance(0.5 * full(13_500.0)) < 1.0e-9);
    for h in [25_000.0, 300_000.0] {
        assert!(turning(h).distance(full(h)) < 1.0e-9, "{h}");
    }

    // A ship without air to slow it, engines off, on a circle that leans over the equator.
    let mut desc = flying_ship().physics;
    desc.air.drag_area_m2 = DVec3::ZERO;
    desc.air.lift_area_m2 = 0.0;
    let fall = |from_m: DVec3, velocity_m_s: DVec3, check: &mut dyn FnMut(f64, DVec3)| {
        let mut physics = Physics::new();
        let id = physics.add_ship(desc.clone(), Pose::body_fixed(from_m, DQuat::IDENTITY));
        physics.place(id, Pose::body_fixed(from_m, DQuat::IDENTITY), velocity_m_s);
        for step in 1..=7_200 {
            physics.step(1.0 / 120.0, &around);
            let state = physics.ship(id).unwrap();
            let centre = state.pose.point_out(state.centre_of_mass_m);
            check(f64::from(step) / 120.0, centre);
        }
    };
    let centre_m = {
        let mut physics = Physics::new();
        let id = physics.add_ship(desc.clone(), Pose::body_fixed(DVec3::ZERO, DQuat::IDENTITY));
        physics.ship(id).unwrap().centre_of_mass_m
    };
    for h in [25_000.0, 60_000.0] {
        let start = up * (r + h);
        let across = up.any_orthonormal_vector();
        let speed = (globe.mu_m3_s2 / (r + h)).sqrt();
        let velocity = across * speed - globe.spin_rad_s.cross(start);
        let (mut off, mut behind) = (0.0_f64, 0.0_f64);
        fall(start - centre_m, velocity, &mut |t_s, p| {
            // Seen from the stars.
            let p = DQuat::from_rotation_y(globe.spin_rad_s.y * t_s) * p;
            let side = p.dot(up.cross(across));
            let round = (p - up.cross(across) * side).length() - (r + h);
            off = off.max(side.hypot(round));
            let angle = speed / (r + h) * t_s;
            behind = behind.max(p.distance((up * angle.cos() + across * angle.sin()) * (r + h)));
        });
        println!("{h} m up: {off:.3} m off the circle, {behind:.3} m off the place on it");
        assert!(off < 1.0, "{off}");
    }

    // Where a turn takes as long as the planet's, 361.8 km up over the equator.
    let still = (globe.mu_m3_s2 / globe.spin_rad_s.length_squared()).cbrt();
    assert!((still - r - 361_800.0).abs() < 50.0, "{still}");
    let place = DVec3::new(0.8, 0.0, 0.6) * still;
    let mut moved = 0.0_f64;
    fall(place - centre_m, DVec3::ZERO, &mut |_, p| {
        moved = moved.max(p.distance(place));
    });
    println!("over the equator: {moved:.6} m");
    assert!(moved < 0.1, "{moved}");
}

/// The heights of D92 follow the air of a planet and stay over its ground, at both ends of the
/// range of the radius too.
#[test]
fn a_planet_of_any_size_can_be_orbited_over_its_ground() {
    for radius_km in [1.0, 10.0, 300.0, 6_371.0] {
        let planet = Planet::new(radius_km);
        let globe = planet.terrain().globe();
        println!(
            "{radius_km} km: ground to {:.0} m, free from {:.0} m",
            globe.clear_m, globe.free_m
        );
        assert!(globe.free_m >= globe.clear_m && globe.free_m <= 25_000.0_f64.max(globe.clear_m));
        for i in 0..2_000 {
            let a = f64::from(i) * 0.61;
            let up = DVec3::new(a.cos(), 0.7 * (a * 0.41).sin(), a.sin()).normalize();
            assert!(planet.sampler.height_m(up) < globe.clear_m);
        }
    }
}

#[test]
fn what_is_built_high_up_raises_the_clear_height() {
    let mut planet = Planet::new(300.0);
    let before = planet.terrain().globe();
    let tower = |radius_m: f64, op: BrushOp| Brush {
        shape: BrushShape::Sphere {
            centre: WorldPos::body_fixed(DVec3::Y * (300_000.0 + 40_000.0)),
            radius_m,
        },
        op,
    };
    planet.edits.push(tower(9.0, BrushOp::Dig), &planet.config);
    assert_eq!(planet.terrain().globe(), before);
    let place = BrushOp::Place(vx_voxel::Material::ROCK);
    planet.edits.push(tower(5.0, place), &planet.config);
    let globe = planet.terrain().globe();
    assert!((globe.clear_m - 40_005.0).abs() < 1.0e-6);
    assert_eq!(globe.free_m, before.free_m);
}

/// What a ship reads of the ground: exact low down, near enough high up and far ahead, and there
/// from few of the sampler's tiles.
#[test]
fn far_heights_are_cheap_and_near_enough() {
    let mut params = PlanetParams {
        radius_km: 100.0,
        ..PlanetParams::default()
    };
    params.atlas.cells_per_face = 128;
    let atlas = PlanetAtlas::build(1, &params, 4, &AtlasProgress::default());
    let planet = Planet::of(params, atlas);
    let terrain = planet.terrain();
    let r = planet.params.radius_m();
    let ups: Vec<DVec3> = (0..20_000)
        .map(|i| {
            let a = f64::from(i) * 0.61;
            DVec3::new(a.cos(), 0.7 * (a * 0.41).sin(), a.sin()).normalize()
        })
        .filter(|up| planet.sampler.atlas().elevation_m(*up) > 5.0)
        .take(2_000)
        .collect();
    let off = |height_m: f64, away_m: f64| {
        let sky = Sky::new(&terrain);
        let off = ups.iter().map(|up| {
            let p = *up * (r + planet.sampler.height_m(*up) + height_m);
            let waters = [(p + up.any_orthonormal_vector() * away_m, None)];
            let seen = Around::new(&sky, &waters).above_ground_m(p);
            (seen - terrain.above_ground_m(p)).abs()
        });
        let mut off: Vec<f64> = off.collect();
        off.sort_by(f64::total_cmp);
        let of = |share: f64| off[(share * (off.len() - 1) as f64) as usize];
        println!(
            "{height_m} m up, {away_m} m ahead: median {:.3}, 99 of 100 {:.2}, worst {:.2} m",
            of(0.5),
            of(0.99),
            of(1.0)
        );
        (of(0.99), of(1.0))
    };
    assert_eq!(off(200.0, 0.0).1, 0.0);
    assert!(off(100.0, 300.0).0 < 1.0);
    assert!(off(100.0, 3_000.0).0 < 5.0);
    assert!(off(1_500.0, 0.0).0 < 5.0);
    for (height_m, away_m) in [(2_750.0, 0.0), (3_100.0, 0.0), (20_000.0, 5_000.0)] {
        assert!(off(height_m, away_m).1 < 100.0);
    }

    // Ten kilometres at 1,500 m/s, 5 km up.
    planet.sampler.clear_height_cache();
    let along = ups[0].any_orthonormal_vector();
    let steps = 800;
    let sky = Sky::new(&terrain);
    for i in 0..steps {
        let p = (ups[0] * r + along * (12.5 * f64::from(i))).normalize() * (r + 5_000.0);
        Around::new(&sky, &[(p, None)]).above_ground_m(p);
    }
    let made = planet.sampler.height_cache_stats().misses;
    println!("{made} tiles for {steps} steps");
    assert!(made < 200, "{made}");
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
    let sky = Sky::new(&terrain);
    let around = Around::new(&sky, &waters);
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
    let planet = Planet::of(planet, atlas);
    let terrain = planet.terrain();
    let r = planet.params.radius_m();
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

/// A step that asks for ground which a job has made computes no tile of it.
#[test]
fn ground_made_before_is_there_when_a_ship_asks() {
    let scene = scene();
    let terrain = scene.terrain();
    let sampler = terrain.sampler;
    let up = DVec3::new(0.6, 0.48, 0.64);
    let along = up.any_orthonormal_vector();
    let ship_m = up * (sampler.radius_m() + sampler.height_m(up) + 120.0);
    let points: Vec<(DVec3, f64)> = (0..12)
        .map(|i| (ship_m + along * (40.0 * f64::from(i)), 40.0 * f64::from(i)))
        .collect();
    let sky = Sky::new(&terrain);
    let waters = [(ship_m, None)];
    let around = Around::new(&sky, &waters);
    let ask = || -> Vec<(f64, Option<f64>)> {
        let look = |(p, _): &(DVec3, f64)| (around.above_ground_m(*p), around.above_water_m(*p));
        points.iter().map(look).collect()
    };
    sampler.clear_height_cache();
    let cold = ask();
    assert!(sampler.height_cache_stats().misses > 10);
    sampler.clear_height_cache();
    let token = CancelToken::new();
    token.cancel();
    make_ground(sampler, &points, &token);
    assert_eq!(sampler.height_cache_stats().misses, 0);
    make_ground(sampler, &points, &CancelToken::new());
    let made = sampler.height_cache_stats().misses;
    assert_eq!(ask(), cold);
    assert_eq!(sampler.height_cache_stats().misses, made);
}
