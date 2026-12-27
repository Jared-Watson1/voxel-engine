use std::time::{Duration, Instant};

use vx_core::{JobSystem, PackedVertex, WorldConfig, WorldPos};
use vx_render::{
    ChunkFade, ChunkPlacement, InstanceHandle, InstancePlacement, MeshHandle, MeshUpload, PoolError,
};
use vx_voxel::{BrushOp, BrushShape};
use vx_worldgen::PlanetAtlas;

use super::*;
use crate::scene::world::{ChunkPool, STAGE_NAMES, StreamView, World};

/// Keeps what is drawn, with where it lies.
#[derive(Default)]
struct Drawn {
    next: u16,
    meshes: BTreeMap<u16, (Vec3, Vec<PackedVertex>, Vec<u32>)>,
}

impl ChunkPool for Drawn {
    fn upload_mesh(
        &mut self,
        mesh: &MeshUpload,
        p: ChunkPlacement,
    ) -> Result<MeshHandle, PoolError> {
        self.next += 1;
        let mesh = (p.offset_m, mesh.vertices.to_vec(), mesh.indices.to_vec());
        self.meshes.insert(self.next, mesh);
        Ok(MeshHandle(self.next))
    }

    fn set_placement(&mut self, handle: MeshHandle, p: ChunkPlacement) {
        if let Some(mesh) = self.meshes.get_mut(&handle.0) {
            mesh.0 = p.offset_m;
        }
    }

    fn set_fade(&mut self, _: MeshHandle, _: ChunkFade) {}

    fn free_mesh(&mut self, handle: MeshHandle) {
        self.meshes.remove(&handle.0);
    }

    fn upload_instances(
        &mut self,
        _: &[vx_core::PackedInstance],
        _: InstancePlacement,
    ) -> Result<InstanceHandle, PoolError> {
        Ok(InstanceHandle(0))
    }

    fn set_instance_placement(&mut self, _: InstanceHandle, _: InstancePlacement) {}
    fn set_instance_fade(&mut self, _: InstanceHandle, _: ChunkFade, _: u8) {}
    fn free_instances(&mut self, _: InstanceHandle) {}
    fn set_fade_clock(&mut self, _: u8) {}
}

/// Under a ship lies what is drawn, dug and all: the same vertices as the drawn level 0 chunks,
/// on the surface that the walker feels.
#[test]
fn the_ground_of_a_ship_is_the_ground_that_is_drawn() {
    let mut params = PlanetParams {
        radius_km: 10.0,
        ..PlanetParams::default()
    };
    params.atlas.cells_per_face = 64;
    let config = WorldConfig {
        lod_levels: 8,
        lod_radius_chunks: 2.0,
        ..WorldConfig::default()
    };
    let atlas = Arc::new(PlanetAtlas::placeholder(1, &params));
    let sampler = Arc::new(PlanetSampler::new(1, &params, config.voxel_size_m, atlas));
    let up = (0..500)
        .map(|i| {
            let a = f64::from(i) * 0.37;
            DVec3::new(a.cos(), 0.6 * (a * 0.31).sin(), a.sin()).normalize()
        })
        .find(|&d| (40.0..400.0).contains(&sampler.height_m(d)))
        .expect("a planet with land");
    let ground = up * (params.radius_m() + sampler.height_m(up));
    let jobs = JobSystem::new(4, &STAGE_NAMES);
    let mut world = World::new(config, Arc::clone(&sampler), jobs, ground);
    let mut drawn = Drawn::default();
    world.apply_brush(&Brush {
        shape: BrushShape::Sphere {
            centre: WorldPos::body_fixed(ground),
            radius_m: 4.0,
        },
        op: BrushOp::Dig,
    });
    let camera = WorldPos::body_fixed(ground + up * 5.0);
    let deadline = Instant::now() + Duration::from_secs(600);
    // Straight down with a wide lens: all that matters here is near.
    while !world.is_settled() {
        world.update(camera, StreamView::new(-up, 3.0, 1.0), &mut drawn);
        std::thread::sleep(Duration::from_micros(200));
        assert!(Instant::now() < deadline, "the world never settled");
    }
    let (mut patches, mut off, mut middle, mut edge) = (0, 0.0_f64, 0.0_f64, 0.0_f64);
    for key in keys_in(ground, 8.0, config.voxel_size_m) {
        let mesh = patch_mesh(&sampler, &world.edits().for_key(key), key);
        if mesh.indices.is_empty() {
            continue;
        }
        patches += 1;
        let origin = key.origin_m(config.voxel_size_m);
        let offset = (origin - world.origin()).as_vec3();
        let places = |vertices: &[PackedVertex]| -> Vec<Vec3> {
            vertices
                .iter()
                .map(|v| v.unpack().position_voxels)
                .collect()
        };
        let mine = places(&mesh.vertices);
        assert!(
            drawn.meshes.values().any(|(at, vertices, indices)| {
                *at == offset && places(vertices) == mine && *indices == mesh.indices
            }),
            "{key:?} is drawn in another way"
        );
        let out = |v: Vec3| origin + v.as_dvec3() * config.voxel_size_m;
        for v in &mine {
            off = off.max(world.distance_m_at(out(*v)).abs());
        }
        for t in mesh.indices.as_chunks::<3>().0 {
            let [a, b, c] = t.map(|i| out(mine[i as usize]));
            // The rim of the dig is an edge, which a mesh of 1 m triangles cuts.
            let off = world.distance_m_at((a + b + c) / 3.0).abs();
            let rim = ((a + b + c) / 3.0).distance(ground) - 4.0;
            if rim.abs() > 1.5 {
                middle = middle.max(off);
            } else {
                edge = edge.max(off);
            }
            // Seen from the air the corners go round against the clock.
            let normal = (b - a).cross(c - a).normalize_or_zero();
            let centre = (a + b + c) / 3.0;
            let rises = world.distance_m_at(centre + normal * 0.2)
                - world.distance_m_at(centre - normal * 0.2);
            assert!(normal == DVec3::ZERO || rises > 0.0, "{normal} {rises}");
        }
    }
    println!(
        "{patches} patches: vertices {off:.4} m, middles {middle:.4} m off the field, {edge:.4} m at the rim"
    );
    assert!(patches > 0 && off < 0.02 && middle < 0.15, "{off} {middle}");
}

/// However small the voxels and however many the ships, every ship gets the ground in its own
/// sphere, and the ground ahead stays capped.
#[test]
fn every_ship_gets_the_ground_in_its_own_sphere() {
    let mut planet = PlanetParams {
        radius_km: 10.0,
        ..PlanetParams::default()
    };
    planet.atlas.cells_per_face = 64;
    let atlas = Arc::new(PlanetAtlas::placeholder(1, &planet));
    let jobs = JobSystem::new(4, &STAGE_NAMES);
    let up = DVec3::new(0.6, 0.48, 0.64);
    let (x, z) = up.any_orthonormal_pair();
    for (voxel_size_m, radius_m, ships) in [(0.25, 11.0, 1), (0.25, 14.0, 4), (1.0, 14.0, 6)] {
        let config = WorldConfig {
            voxel_size_m,
            ..WorldConfig::default()
        };
        let sampler = PlanetSampler::new(1, &planet, voxel_size_m, Arc::clone(&atlas));
        let terrain = Terrain {
            sampler: &Arc::new(sampler),
            planet: &planet,
            config: &config,
            edits: &crate::scene::edits::EditLog::default(),
            jobs: &jobs,
        };
        let places: Vec<Option<Place>> = (0..ships)
            .map(|i| {
                let aside = x * 60.0 * f64::from(i % 3) + z * 60.0 * f64::from(i / 3);
                let dir = (up * planet.radius_m() + aside).normalize();
                Some(Place {
                    centre_m: dir * (planet.radius_m() + terrain.sampler.height_m(dir) + 3.0),
                    radius_m,
                    velocity_m_s: if i == 0 { x * 180.0 } else { DVec3::ZERO },
                    asleep: i == 3,
                    wanted: true,
                })
            })
            .collect();
        let mut physics = Physics::new();
        let mut ground = GroundPatches::default();
        let begin = Instant::now();
        let covered = |ground: &GroundPatches| {
            (places.iter().flatten())
                .filter(|p| ground.covers(p, &terrain))
                .count()
        };
        while covered(&ground) < places.len() {
            for _ in 0..LOOK_EVERY_STEPS {
                ground.update(&terrain, &places, &mut physics);
            }
            std::thread::sleep(Duration::from_millis(1));
            assert!(
                begin.elapsed().as_secs() < 30,
                "{} of {ships} ships have ground at {voxel_size_m} m",
                covered(&ground)
            );
        }
        for _ in 0..40 * LOOK_EVERY_STEPS {
            ground.update(&terrain, &places, &mut physics);
        }
        let ahead = (ground.patches.iter())
            .filter(|(key, patch)| {
                patch.has_surface && !places.iter().flatten().any(|p| p.touches(**key, &terrain))
            })
            .count();
        println!(
            "{voxel_size_m} m, {ships} ships: {} patches, {ahead} ahead",
            ground.patches.len()
        );
        assert!(ahead <= MOST_AHEAD, "{ahead}");
    }
}

/// How far the height that the flight computer reads is from the ground the legs stand on.
#[test]
fn the_height_over_the_ground_agrees_with_the_ground() {
    let scene = crate::scene::tests::scene();
    let terrain = scene.terrain();
    let r = terrain.planet.radius_m();
    let mut bins = [(0_u32, 0.0_f64, 0.0_f64, 0.0_f64); 5];
    let mut spent = Duration::ZERO;
    for i in 0..60 {
        let a = f64::from(i) * 0.61;
        let up = DVec3::new(a.cos(), 0.7 * (a * 0.41).sin(), a.sin()).normalize();
        if terrain.sampler.height_m(up) < 1.0 {
            continue;
        }
        let ground = up * (r + terrain.sampler.height_m(up));
        for key in keys_in(ground, 1.0, terrain.config.voxel_size_m) {
            let mesh = patch_mesh(terrain.sampler, &[], key);
            for v in &mesh.vertices {
                let v = v.unpack();
                let p = key.origin_m(terrain.config.voxel_size_m)
                    + v.position_voxels.as_dvec3() * terrain.config.voxel_size_m;
                let lean = v.normal.as_dvec3().dot(p.normalize()).acos().to_degrees();
                let bin = &mut bins[((lean / 10.0) as usize).min(4)];
                let begin = Instant::now();
                let off = terrain.above_ground_m(p);
                spent += begin.elapsed();
                let rough = p.length() - r - terrain.sampler.height_m(p);
                *bin = (
                    bin.0 + 1,
                    bin.1 + off * off,
                    bin.2.max(off.abs()),
                    bin.3.max(rough.abs()),
                );
            }
        }
    }
    for (i, (n, sum, worst, rough)) in bins.iter().enumerate() {
        let rms = (sum / f64::from((*n).max(1))).sqrt();
        println!(
            "slope from {} degrees: {n} vertices, rms {rms:.3} m, worst {worst:.3} m, height_m alone {rough:.3} m",
            i * 10
        );
    }
    let count: u32 = bins.iter().map(|b| b.0).sum();
    println!(
        "{:.1} us a look",
        spent.as_secs_f64() * 1.0e6 / f64::from(count)
    );
    let flat = bins[0];
    assert!(flat.0 > 100 && flat.2 < 0.5, "{flat:?}");
    // Along a way at 180 m/s, as a flight looks at it.
    let up = DVec3::new(0.6, 0.48, 0.64);
    let along = up.any_orthonormal_vector();
    let time = |look: &dyn Fn(DVec3) -> f64| {
        let begin = Instant::now();
        let sum: f64 = (0..2_000)
            .map(|i| {
                look((up * (r + 300.0) + along * (1.5 * f64::from(i))).normalize() * (r + 300.0))
            })
            .sum();
        assert!(sum.is_finite());
        begin.elapsed().as_secs_f64() * 1.0e6 / 2_000.0
    };
    let height_us = time(&|p| terrain.sampler.height_m(p));
    let sample_us = time(&|p| terrain.sampler.sample(p.normalize() * r, 0).0);
    let look_us = time(&|p| terrain.above_ground_m(p));
    println!("on a way: height {height_us:.1} us, field {sample_us:.1} us, look {look_us:.1} us");
    // Looks a chunk's tiles apart, each at tiles that nothing has touched yet.
    let across = up.cross(along);
    let mut cold_us: Vec<f64> = (0..1_000)
        .map(|i| {
            let (sin, cos) = ((97.0 * f64::from(i) + 500.0) / r).sin_cos();
            let p = (up * cos + across * sin) * (r + 300.0);
            let begin = Instant::now();
            assert!(terrain.above_ground_m(p).is_finite());
            begin.elapsed().as_secs_f64() * 1.0e6
        })
        .collect();
    cold_us.sort_by(f64::total_cmp);
    let mean_us = cold_us.iter().sum::<f64>() / 1_000.0;
    println!(
        "97 m apart: mean {mean_us:.0} us, p99 {:.0}, worst {:.0}",
        cold_us[990], cold_us[999]
    );
}

/// The presets, and the default planet at 10 km and 600 km of radius.
fn planets() -> Vec<(&'static str, PlanetParams)> {
    let preset = |name| (name, PlanetParams::load_preset(name).unwrap());
    let default = PlanetParams::default();
    vec![
        preset("default"),
        preset("light-dry-old"),
        preset("heavy-wet-young"),
        ("10 km", default.with_radius_km(10.0)),
        ("600 km", default.with_radius_km(600.0)),
    ]
}

/// The noise, the filter and the deepest canyon may stand on top of each other.
#[test]
fn no_patch_is_waited_for_only_above_all_that_the_generator_adds() {
    for (name, planet) in planets() {
        let gravity = (9.81 / planet.surface_gravity_m_s2).min(2.0);
        let (terrain, atlas) = (&planet.terrain, &planet.atlas);
        let filter_m = 2.0 * terrain.erosion_amplitude_m;
        let sum_m = terrain.relief_noise_m + filter_m + atlas.canyon_depth_m * gravity;
        println!(
            "{name}: {sum_m:.0} m in sum, free from {:.0} m",
            sky_m(&planet)
        );
        assert!(sky_m(&planet) > sum_m, "{name}");
    }
    assert!(sky_m(&PlanetParams::load_preset("default").unwrap()) > 2_160.0);
}

/// A look ahead asks for the same patches in the same steps whether the jobs are quick or do
/// nothing at all, and no step starts more than its share.
#[test]
fn what_is_wanted_when_depends_on_the_steps_alone() {
    let scene = crate::scene::tests::scene();
    let r = scene.terrain().planet.radius_m();
    let up = DVec3::new(0.6, 0.48, 0.64);
    let way = up.any_orthonormal_vector();
    let run = |pause: Duration| {
        let terrain = scene.terrain();
        let (mut physics, mut ground) = (Physics::new(), GroundPatches::default());
        let height_m = terrain.sampler.height_m(up) + 60.0;
        let mut counts = Vec::new();
        for step in 0..120 {
            let place = Place {
                centre_m: (up * r + way * (1.5 * f64::from(step))).normalize() * (r + height_m),
                radius_m: 14.0,
                velocity_m_s: way * 180.0,
                asleep: false,
                wanted: true,
            };
            let before = ground.generation;
            ground.update(&terrain, &[Some(place)], &mut physics);
            assert!(ground.generation - before <= MOST_NEW as u64);
            counts.push((
                ground.generation,
                ground.patches.keys().copied().collect::<Vec<_>>(),
            ));
            std::thread::sleep(pause);
        }
        counts
    };
    let quick = run(Duration::ZERO);
    let started = quick.last().map_or(0, |(started, _)| *started);
    println!("{started} patches started");
    assert!(started > 40);
    assert!(quick == run(Duration::from_millis(2)));
}

#[test]
fn the_patches_go_before_the_tiles() {
    assert!(patch_priority(AHEAD_S) < TILES_PRIORITY);
    assert_eq!(patch_priority(AHEAD_S).0 + 1, TILES_PRIORITY.0);
}
