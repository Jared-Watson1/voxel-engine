//! Tests of the erosion filter in the sampler (D54). The placeholder atlas has no hydrology
//! (HAND 0 everywhere, which fades the filter out), so these tests give it a synthetic one.

use std::sync::Arc;

use vx_core::{AtlasParams, TerrainParams, WorldConfig, WorldPos};

use super::*;
use crate::atlas::node_direction;
use crate::seed::splitmix64;

const SEED: u64 = 1;
const BASE_VOXEL_M: f64 = 1.0;

/// The design defaults on a 64 cell atlas, as the planet tests use.
fn params() -> PlanetParams {
    PlanetParams {
        atlas: AtlasParams {
            cells_per_face: 64,
            ..AtlasParams::default()
        },
        ..PlanetParams::default()
    }
}

fn with_terrain(f: impl Fn(&mut TerrainParams)) -> PlanetParams {
    let mut p = params();
    f(&mut p.terrain);
    p
}

/// A tangent frame at `dir`.
fn tangents(dir: DVec3) -> (DVec3, DVec3) {
    let helper = if dir.y.abs() < 0.9 {
        DVec3::Y
    } else {
        DVec3::X
    };
    let east = helper.cross(dir).normalize();
    (east, dir.cross(east))
}

/// The placeholder atlas of `params` with a synthetic hydrology written into every node, ghosts
/// included (a function of the direction, so the ghosts agree with the neighbouring faces): HAND
/// the elevation above the sea, the flow down the elevation's gradient with its slope, and a
/// drainage area a decade above a divide's. `flow` replaces the downhill direction and `slope` the
/// slope where given.
fn hydro_atlas_with(
    params: &PlanetParams,
    flow: Option<&dyn Fn(DVec3) -> DVec3>,
    slope: Option<f64>,
) -> Arc<PlanetAtlas> {
    let mut atlas = PlanetAtlas::placeholder(SEED, params);
    let n = atlas.cells_per_face() as i32;
    let r = params.radius_m();
    let cell_m = std::f64::consts::FRAC_PI_2 * r / f64::from(n);
    let divide = 2.0 * crate::erosion_filter::log10_series(cell_m);
    for face in 0..6u8 {
        for j in -1..=n + 1 {
            for i in -1..=n + 1 {
                let dir = node_direction(face, n, i, j);
                let e = atlas.elevation_m(dir);
                let (t1, t2) = tangents(dir);
                let d = 0.25 * cell_m / r;
                let at = |v: DVec3| atlas.elevation_m(v.normalize());
                let g = (t1 * (at(dir + t1 * d) - at(dir - t1 * d))
                    + t2 * (at(dir + t2 * d) - at(dir - t2 * d)))
                    / (2.0 * d * r);
                let (down, s) = match (flow, slope) {
                    (Some(f), Some(s)) => (f(dir), s),
                    _ => {
                        let s = g.length();
                        (if s > 1e-12 { -g / s } else { DVec3::ZERO }, s)
                    }
                };
                let land = e > 0.0;
                let h = &mut atlas.hydro;
                h.hand.set(face, i, j, if land { e as f32 } else { 0.0 });
                h.slope.set(face, i, j, if land { s as f32 } else { 0.0 });
                h.log_area
                    .set(face, i, j, if land { (divide + 1.0) as f32 } else { 0.0 });
                let down = if land { down } else { DVec3::ZERO };
                h.flow_x.set(face, i, j, down.x as f32);
                h.flow_y.set(face, i, j, down.y as f32);
                h.flow_z.set(face, i, j, down.z as f32);
            }
        }
    }
    Arc::new(atlas)
}

fn hydro_atlas(params: &PlanetParams) -> Arc<PlanetAtlas> {
    hydro_atlas_with(params, None, None)
}

fn sampler_on(params: &PlanetParams, atlas: &Arc<PlanetAtlas>) -> PlanetSampler {
    PlanetSampler::new(SEED, params, BASE_VOXEL_M, Arc::clone(atlas))
}

/// A uniformly spread unit direction from a hash.
fn direction(hash: u64) -> DVec3 {
    let a = splitmix64(hash);
    let b = splitmix64(a);
    let c = splitmix64(b);
    let unit = |h: u64| (h >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
    let v = DVec3::new(unit(a), unit(b), unit(c));
    if v.length_squared() < 1e-6 {
        DVec3::Y
    } else {
        v.normalize()
    }
}

/// Land directions of the atlas where the filter engages: above the floor fade and on rough
/// ground.
fn land_directions(s: &PlanetSampler, count: usize, salt: u64) -> Vec<DVec3> {
    let floor = s.params().terrain.erosion_floor_hand_m;
    (0..)
        .map(|k| direction(salt + k))
        .filter(|&d| {
            let e = s.atlas().elevation_m(d);
            e > 2.0 * floor && s.atlas().interpolate(AtlasChannel::Roughness, d) > 0.3
        })
        .take(count)
        .collect()
}

fn config() -> WorldConfig {
    WorldConfig {
        voxel_size_m: BASE_VOXEL_M,
        ..WorldConfig::default()
    }
}

fn surface_key(s: &PlanetSampler, dir: DVec3, level: u8) -> ChunkKey {
    let p = dir * (s.radius_m() + s.grid_height_m(level, dir));
    ChunkKey::containing_at(WorldPos::body_fixed(p), level, &config())
}

fn fill(s: &PlanetSampler, key: ChunkKey) -> Chunk {
    let mut chunk = Chunk::new(key, BASE_VOXEL_M);
    s.fill_chunk(&mut chunk);
    chunk
}

fn checksum(voxels: &[Voxel]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for v in voxels {
        for b in v.to_u16().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// Parameter sets at the defaults and at both ends of every filter range (rule 11).
fn filter_cases() -> Vec<(&'static str, PlanetParams)> {
    vec![
        ("defaults", params()),
        (
            "amplitude max",
            with_terrain(|t| {
                t.erosion_amplitude_m = *TerrainParams::EROSION_AMPLITUDE_RANGE_M.end()
            }),
        ),
        (
            "wavelength min",
            with_terrain(|t| {
                t.erosion_wavelength_m = *TerrainParams::EROSION_WAVELENGTH_RANGE_M.start()
            }),
        ),
        (
            "wavelength max",
            with_terrain(|t| {
                t.erosion_wavelength_m = *TerrainParams::EROSION_WAVELENGTH_RANGE_M.end()
            }),
        ),
        (
            "octaves min",
            with_terrain(|t| t.erosion_octaves = *TerrainParams::EROSION_OCTAVES_RANGE.start()),
        ),
        (
            "octaves max",
            with_terrain(|t| t.erosion_octaves = *TerrainParams::EROSION_OCTAVES_RANGE.end()),
        ),
        ("sharpness 0", with_terrain(|t| t.erosion_sharpness = 0.0)),
        ("sharpness 1", with_terrain(|t| t.erosion_sharpness = 1.0)),
        (
            "slope min",
            with_terrain(|t| t.erosion_slope = *TerrainParams::EROSION_SLOPE_RANGE.start()),
        ),
        (
            "slope max",
            with_terrain(|t| t.erosion_slope = *TerrainParams::EROSION_SLOPE_RANGE.end()),
        ),
        (
            "floor min",
            with_terrain(|t| {
                t.erosion_floor_hand_m = *TerrainParams::EROSION_FLOOR_RANGE_M.start()
            }),
        ),
        (
            "floor max",
            with_terrain(|t| t.erosion_floor_hand_m = *TerrainParams::EROSION_FLOOR_RANGE_M.end()),
        ),
        (
            "relief 0",
            with_terrain(|t| t.relief_noise_m = *TerrainParams::AMPLITUDE_RANGE_M.start()),
        ),
    ]
}

/// Amplitude 0 is the terrain of D48 bit for bit: on the atlas with a hydrology every chunk,
/// node and full detail height equals the one of the plain placeholder (whose hydrology is
/// empty, so the filter cannot engage there whatever the amplitude, and whose chunks
/// `golden_checksum_at_the_defaults` pins); the ridge value is 0.
#[test]
fn zero_amplitude_restores_the_terrain_bit_for_bit() {
    let base = params();
    let off = with_terrain(|t| t.erosion_amplitude_m = 0.0);
    let hydro = hydro_atlas(&off);
    let filtered_off = sampler_on(&off, &hydro);
    let plain = PlanetSampler::new(
        SEED,
        &base,
        BASE_VOXEL_M,
        Arc::new(PlanetAtlas::placeholder(SEED, &base)),
    );
    let on = sampler_on(&base, &hydro_atlas(&base));
    let mut keys = Vec::new();
    for dir in land_directions(&on, 6, 10)
        .into_iter()
        .chain([DVec3::Y, DVec3::new(1.0, 1.0, 0.31).normalize()])
    {
        for level in [0u8, 3, 4] {
            keys.push(surface_key(&plain, dir, level));
        }
    }
    let mut differ = 0;
    for &key in &keys {
        let a = checksum(fill(&filtered_off, key).samples());
        assert_eq!(a, checksum(fill(&plain, key).samples()), "{key:?}");
        differ += usize::from(a != checksum(fill(&on, key).samples()));
    }
    assert!(
        differ > keys.len() / 3,
        "the filter changes land chunks: {differ}"
    );
    for k in 0..4000 {
        let dir = direction(70_000 + k);
        assert_eq!(
            filtered_off.height_m(dir).to_bits(),
            plain.height_m(dir).to_bits()
        );
        for level in [0u8, 5] {
            assert_eq!(
                filtered_off.grid_height_m(level, dir).to_bits(),
                plain.grid_height_m(level, dir).to_bits()
            );
            assert_eq!(filtered_off.ridge_at(level, dir), 0.0);
        }
    }
    let plain_off = PlanetSampler::new(
        SEED,
        &off,
        BASE_VOXEL_M,
        Arc::new(PlanetAtlas::placeholder(SEED, &off)),
    );
    for level in 0..=MAX_LEVEL {
        assert_eq!(
            filtered_off.level_gap_m(level).to_bits(),
            plain_off.level_gap_m(level).to_bits()
        );
        assert_eq!(filtered_off.shell_at_m(level), plain_off.shell_at_m(level));
    }
}

/// The filter moves land by at most `2 A s` (the telescoped bound), moves some of it by metres,
/// and leaves the sea floor away from the coast (HAND 0 at every node around it) alone.
#[test]
fn the_filter_stays_in_its_reach_and_leaves_the_drainage_alone() {
    let on_params = params();
    let atlas = hydro_atlas(&on_params);
    let on = sampler_on(&on_params, &atlas);
    let off = sampler_on(&with_terrain(|t| t.erosion_amplitude_m = 0.0), &atlas);
    let amplitude = on_params.terrain.erosion_amplitude_m;
    let (mut moved, mut land, mut worst) = (0usize, 0usize, 0.0f64);
    for k in 0..20_000 {
        let dir = direction(310_000 + k);
        let e = on.height_m(dir) - off.height_m(dir);
        let share = {
            let p = &on_params.terrain;
            let r = atlas
                .interpolate(AtlasChannel::Roughness, dir)
                .clamp(0.0, 1.0);
            p.plains_roughness + (1.0 - p.plains_roughness) * r
        };
        let (face, x, y) = locate(dir);
        let n0 = f64::from(atlas.cells_per_face());
        let cell_of = |v: f64| atlas_cell(grid_from_gnomonic(v, map_inv_denominator(v)), n0).0;
        let hand = atlas.stencil(AtlasChannel::Hand, 0, face, cell_of(x), cell_of(y));
        if hand.iter().all(|&h| h == 0.0) {
            assert_eq!(e, 0.0, "the drainage moved at {dir}");
            continue;
        }
        if atlas.elevation_m(dir) <= 0.0 {
            continue;
        }
        land += 1;
        // The roughness interpolant overshoots its nodes by at most 9/32 of their range.
        assert!(
            e.abs() <= 2.0 * amplitude * (share + 0.3) + 1e-6,
            "{e} at share {share}"
        );
        worst = worst.max(e.abs());
        moved += usize::from(e.abs() > 1.0);
    }
    println!("land {land}, moved over 1 m {moved}, largest move {worst:.1} m");
    assert!(moved > land / 10, "{moved} of {land}");
}

/// `fill_chunk` equals `sample` at every position with the filter on, at levels 0, 3 and 5.
#[test]
fn fills_equal_samples_with_the_filter() {
    let p = params();
    let s = sampler_on(&p, &hydro_atlas(&p));
    for dir in land_directions(&s, 4, 20) {
        for level in [0u8, 3, 5] {
            let key = surface_key(&s, dir, level);
            let fast = fill(&s, key);
            let mut slow = Chunk::new(key, BASE_VOXEL_M);
            slow.fill_from_with_material(|q| s.sample(q, key.level));
            assert!(fast.samples() == slow.samples(), "{key:?}");
            assert!(fast.has_surface(), "{key:?}");
        }
    }
}

/// The same bytes from 1 and 7 threads sharing a sampler, from another sampler, and through a
/// cache of four tiles that evicts inside every fill.
#[test]
fn the_filter_is_the_same_for_any_thread_count_and_cache_state() {
    let p = params();
    let atlas = hydro_atlas(&p);
    let s = sampler_on(&p, &atlas);
    let keys: Vec<ChunkKey> = land_directions(&s, 6, 30)
        .into_iter()
        .flat_map(|d| [0u8, 3, 5].map(|level| surface_key(&s, d, level)))
        .collect();
    let reference: Vec<u64> = keys
        .iter()
        .map(|&k| checksum(fill(&s, k).samples()))
        .collect();
    for threads in [1usize, 7] {
        let shared = sampler_on(&p, &atlas);
        let got: Vec<Vec<(usize, u64)>> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..threads)
                .map(|t| {
                    let (shared, keys) = (&shared, &keys);
                    scope.spawn(move || {
                        (0..keys.len())
                            .rev()
                            .filter(|i| i % threads == t)
                            .map(|i| (i, checksum(fill(shared, keys[i]).samples())))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            workers.into_iter().map(|w| w.join().unwrap()).collect()
        });
        for (i, c) in got.into_iter().flatten() {
            assert_eq!(c, reference[i], "{threads} threads, key {:?}", keys[i]);
        }
    }
    let tiny = PlanetSampler::with_cache_capacity(SEED, &p, BASE_VOXEL_M, Arc::clone(&atlas), 4);
    for (k, &expected) in keys.iter().zip(&reference).rev() {
        assert_eq!(checksum(fill(&tiny, *k).samples()), expected, "tiny cache");
    }
}

/// The node function is continuous: across the twelve cube edges (directions a nanoradian
/// either side) and along the ground, where 0.25 m steps never jump; the ridge value too. At
/// four times the default depth the step across a cube edge stays under a centimetre: six edges
/// lie in tie planes of OpenSimplex2S, where its analytic gradient (the filter's steering) jumps
/// slightly although its value does not (D27, D29).
#[test]
fn the_filter_is_continuous_across_cube_edges_and_along_the_ground() {
    let p = with_terrain(|t| t.erosion_amplitude_m = 300.0);
    let s = sampler_on(&p, &hydro_atlas(&p));
    let axes = [DVec3::X, DVec3::Y, DVec3::Z];
    let mut worst_edge = 0.0f64;
    for a in 0..3 {
        for b in a + 1..3 {
            let c = 3 - a - b;
            for (sa, sb) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                for k in 0..400 {
                    let t = -0.999 + 1.998 * f64::from(k) / 399.0;
                    let edge = (axes[a] * sa + axes[b] * sb + axes[c] * t).normalize();
                    let across = (axes[a] * sa - axes[b] * sb).normalize() * 1e-9;
                    let d = s.height_m(edge + across) - s.height_m(edge - across);
                    worst_edge = worst_edge.max(d.abs());
                }
            }
        }
    }
    println!("largest step across a cube edge: {worst_edge:.2e} m");
    assert!(worst_edge < 1e-2, "{worst_edge}");
    let step_m = 0.25;
    let (mut worst_step, mut worst_ridge) = (0.0f64, 0.0f64);
    for start in land_directions(&s, 8, 40) {
        let (east, _) = tangents(start);
        let mut last = (s.height_m(start), s.ridge_at(0, start));
        for k in 1..2000 {
            let dir = (start + east * (step_m * f64::from(k) / s.radius_m())).normalize();
            let now = (s.height_m(dir), s.ridge_at(0, dir));
            worst_step = worst_step.max((now.0 - last.0).abs());
            worst_ridge = worst_ridge.max((now.1 - last.1).abs());
            last = now;
        }
    }
    println!(
        "largest height step {worst_step:.3} m and ridge step {worst_ridge:.4} per {step_m} m"
    );
    assert!(worst_step < 2.0, "{worst_step}");
    assert!(worst_ridge < 0.1, "{worst_ridge}");
}

/// With the shape noise off and a uniform atlas flow towards the south, the gullies run along
/// the flow: the filter's offset varies across the flow and hardly along it.
#[test]
fn gullies_follow_the_atlas_flow() {
    let p = with_terrain(|t| t.relief_noise_m = 0.0);
    let south = |d: DVec3| (DVec3::NEG_Y - d * (-d.y)).normalize_or_zero();
    let atlas = hydro_atlas_with(&p, Some(&south), Some(0.4));
    let on = sampler_on(&p, &atlas);
    let off = sampler_on(
        &with_terrain(|t| {
            t.relief_noise_m = 0.0;
            t.erosion_amplitude_m = 0.0;
        }),
        &atlas,
    );
    let offset = |d: DVec3| on.height_m(d) - off.height_m(d);
    let (mut along, mut across, mut points) = (0.0f64, 0.0f64, 0usize);
    let h = 10.0 / on.radius_m();
    for centre in (0..)
        .map(|k| direction(510_000 + k))
        .filter(|&d| atlas.elevation_m(d) > 200.0 && d.y.abs() < 0.8)
        .take(6)
    {
        let flow = south(centre);
        let side = centre.cross(flow).normalize();
        for i in 0..40 {
            for j in 0..40 {
                let at = (centre
                    + flow * ((f64::from(i) - 20.0) * 50.0 / on.radius_m())
                    + side * ((f64::from(j) - 20.0) * 50.0 / on.radius_m()))
                .normalize();
                let e = offset(at);
                let sq = |v: f64| v * v;
                along += sq((offset((at + flow * h).normalize()) - e) / 10.0);
                across += sq((offset((at + side * h).normalize()) - e) / 10.0);
                points += 1;
            }
        }
    }
    let (along, across) = (along / points as f64, across / points as f64);
    println!("mean squared slope of the offset along the flow {along:.5}, across {across:.5}");
    assert!(across > 0.0025, "the gullies have relief: {across}");
    assert!(across > 4.0 * along, "along {along}, across {across}");
}

/// Keys the bounds call air or rock fill uniformly, every height lies inside the shell, the
/// level 0 grid follows the full detail height, and the heights of neighbouring levels differ
/// by less than the level gap (plus the quarter voxel of the planet tests), at the defaults and
/// at both ends of every filter range.
#[test]
fn bounds_and_level_gap_hold_with_the_filter_at_the_range_ends() {
    let count = if cfg!(debug_assertions) { 40 } else { 600 };
    for (name, p) in filter_cases() {
        p.validate().unwrap_or_else(|e| panic!("{name}: {e}"));
        let s = sampler_on(&p, &hydro_atlas(&p));
        // Along the radial line through the surface: the first three keys the bounds call air
        // above it and rock below it fill uniformly, and the surface key is a surface.
        let mut classified = [0usize; 3];
        for dir in land_directions(&s, 3, 50) {
            for level in [0u8, 2, 4, 6] {
                let surface = surface_key(&s, dir, level);
                assert_eq!(s.classify(surface), ChunkClass::Surface, "{name}");
                classified[2] += 1;
                let extent = ChunkKey::at_level(level, 0, 0, 0).extent_m(BASE_VOXEL_M);
                let centre = s.radius_m() + s.grid_height_m(level, dir);
                for (sign, class, uniform) in [
                    (1.0, ChunkClass::Air, Voxel::AIR),
                    (-1.0, ChunkClass::Rock, Voxel::solid(Material::ROCK)),
                ] {
                    let mut found = 0;
                    for step in 1..2000 {
                        let p = dir * (centre + sign * 0.5 * extent * f64::from(step));
                        let key =
                            ChunkKey::containing_at(WorldPos::body_fixed(p), level, &config());
                        if s.classify(key) != class {
                            continue;
                        }
                        let chunk = fill(&s, key);
                        assert!(
                            chunk.samples().iter().all(|v| *v == uniform),
                            "{name}: {key:?} is {class:?} but not uniform"
                        );
                        classified[usize::from(sign < 0.0)] += 1;
                        found += 1;
                        if found == 3 {
                            break;
                        }
                    }
                    assert_eq!(found, 3, "{name}: no {class:?} keys at level {level}");
                }
            }
        }
        let r = s.radius_m();
        let mut worst_grid = 0.0f64;
        for k in 0..count as u64 {
            let dir = direction(610_000 + k);
            let h = s.height_m(dir);
            let (lo, hi) = s.shell_at_m(0);
            assert!(r + h > lo && r + h < hi, "{name}: {h}");
            worst_grid = worst_grid.max((s.grid_height_m(0, dir) - h).abs());
        }
        // At the defaults the 1 m grid follows the full detail as closely as without the filter
        // (`grid_height_follows_the_full_detail_height`); at the range ends 4 m gullies 10 m deep
        // or a mask that saturates at a slope of 0.01 are steeper than the grid can follow.
        assert!(worst_grid.is_finite(), "{name}");
        if name == "defaults" {
            assert!(worst_grid < 0.25, "{name}: level 0 grid {worst_grid}");
        }
        let land = land_directions(&s, count, 700);
        let mut report = Vec::new();
        for level in 1..=MAX_LEVEL {
            let gap = s.level_gap_m(level);
            let voxel = BASE_VOXEL_M * f64::from(1u32 << level);
            let (lo, hi) = s.shell_at_m(level);
            let mut worst = 0.0f64;
            for &dir in &land {
                let g = s.grid_height_m(level, dir);
                assert!(r + g > lo && r + g < hi, "{name} level {level}: {g}");
                worst = worst.max((g - s.grid_height_m(level - 1, dir)).abs());
            }
            report.push(format!("{level}: {:.2}/{:.2}", worst / voxel, gap / voxel));
            assert!(
                worst < gap + 0.25 * voxel,
                "{name} level {level}: {worst} m against a gap of {gap} m"
            );
        }
        println!(
            "{name}: air/rock/surface keys {classified:?}, level 0 grid against full detail {worst_grid:.2} m; level differences/gap in voxels {}",
            report.join(", ")
        );
    }
}

/// Bytes of a few land chunks with the filter at the design defaults on the synthetic
/// hydrology of the 64 cell placeholder of seed 1 (D54). Update only with a deliberate change
/// of the filter.
#[test]
fn golden_erosion_checksum_at_the_defaults() {
    let p = params();
    let s = sampler_on(&p, &hydro_atlas(&p));
    let mut h = 0u64;
    for dir in land_directions(&s, 4, 80) {
        for level in [0u8, 4] {
            h = splitmix64(h ^ checksum(fill(&s, surface_key(&s, dir, level)).samples()));
        }
    }
    println!("golden erosion checksum {h:#018x}");
    assert_eq!(h, GOLDEN_EROSION_CHECKSUM, "the erosion filter changed");
}

/// Pinned by M4.6 workstream E with the filter of D54. Re-pinned 2026-12-23 (M4.8 close): the winds of atlas version 9 move
/// the climate moisture.
const GOLDEN_EROSION_CHECKSUM: u64 = 0x4dcd_caa6_082f_a5a0;

/// The level gap per level with and without the filter, the measured worst difference of
/// neighbouring levels on land, the share of land the filter reaches and its moves, on the
/// cached real atlas of seed 1 at the defaults: `cargo test -p vx_worldgen --release --
/// --ignored --nocapture real_atlas_erosion_gap_and_engagement`.
#[test]
#[ignore = "needs the cached real atlas (a 5 s build otherwise)"]
fn real_atlas_erosion_gap_and_engagement() {
    let p = PlanetParams::default();
    let (atlas, _) = PlanetAtlas::load_or_build(
        PlanetAtlas::default_cache_dir().as_deref(),
        SEED,
        &p,
        4,
        &crate::atlas::AtlasProgress::default(),
    );
    let atlas = Arc::new(atlas);
    let s = sampler_on(&p, &atlas);
    let mut off_params = p;
    off_params.terrain.erosion_amplitude_m = 0.0;
    let off = sampler_on(&off_params, &atlas);
    let land: Vec<DVec3> = (0..)
        .map(|k| direction(900_000 + k))
        .filter(|&d| atlas.elevation_m(d) > 0.0)
        .take(3000)
        .collect();
    for level in 1..=MAX_LEVEL {
        let voxel = BASE_VOXEL_M * f64::from(1u32 << level);
        let mut worst = 0.0f64;
        if level <= 9 {
            for &dir in land.iter().take(1000) {
                worst = worst
                    .max((s.grid_height_m(level, dir) - s.grid_height_m(level - 1, dir)).abs());
            }
        }
        println!(
            "level {level}: gap {:.2} voxels (filter off {:.2}), measured worst {:.2} voxels",
            s.level_gap_m(level) / voxel,
            off.level_gap_m(level) / voxel,
            worst / voxel
        );
    }
    let (mut engaged, mut moved, mut deep) = (0usize, 0usize, 0usize);
    let mut worst = 0.0f64;
    let mut ridges = [0usize; 3];
    for &dir in &land {
        let e = s.height_m(dir) - off.height_m(dir);
        engaged += usize::from(e != 0.0);
        moved += usize::from(e.abs() > 1.0);
        deep += usize::from(e.abs() > 20.0);
        worst = worst.max(e.abs());
        let r = s.ridge_at(0, dir);
        ridges[usize::from(r > -0.1) + usize::from(r > 0.1)] += 1;
    }
    let pct = |n: usize| 100.0 * n as f64 / land.len() as f64;
    println!(
        "land {}: filter engaged on {:.1} %, moved over 1 m on {:.1} %, over 20 m on {:.1} %, largest {worst:.0} m; ridge under -0.1 / between / over 0.1: {:.1} / {:.1} / {:.1} %",
        land.len(),
        pct(engaged),
        pct(moved),
        pct(deep),
        pct(ridges[0]),
        pct(ridges[1]),
        pct(ridges[2])
    );
}

/// Cost of a height tile with the filter at the defaults and without it, on the cached real
/// atlas of seed 1 at levels 0, 3 and 6 (the minimum over repeats, robust to a loaded machine):
/// tiles around land directions with relief, and around uniform directions as `vx_tools
/// bench-chunk` spreads its chunks (mostly sea and plains): `cargo test -p vx_worldgen --release --
/// --ignored --nocapture real_atlas_tile_cost`.
#[test]
#[ignore = "timing on the cached real atlas"]
fn real_atlas_tile_cost() {
    let p = PlanetParams::default();
    let (atlas, _) = PlanetAtlas::load_or_build(
        PlanetAtlas::default_cache_dir().as_deref(),
        SEED,
        &p,
        4,
        &crate::atlas::AtlasProgress::default(),
    );
    let atlas = Arc::new(atlas);
    let on = sampler_on(&p, &atlas);
    let mut off_params = p;
    off_params.terrain.erosion_amplitude_m = 0.0;
    let off = sampler_on(&off_params, &atlas);
    let relief: Vec<DVec3> = (0..)
        .map(|k| direction(1_300_000 + k))
        .filter(|&d| {
            atlas.elevation_m(d) > 300.0 && atlas.interpolate(AtlasChannel::Roughness, d) > 0.4
        })
        .take(16)
        .collect();
    // `bench-chunk` spreads its chunks evenly over the sphere: uniform directions, sea and
    // plains in their natural share.
    let bench: Vec<DVec3> = (0..64).map(|k| direction(1_400_000 + k)).collect();
    for (set, dirs) in [("relief", &relief), ("bench spread", &bench)] {
        for level in [0u8, 3, 6] {
            let keys: Vec<TileKey> = dirs
                .iter()
                .flat_map(|&d| {
                    let lv = on.level(level);
                    let at = on.locate(&lv, d);
                    (0..4).map(move |k| PlanetSampler::tile_key(&lv, at.face, at.i + 4 * k, at.j))
                })
                .collect();
            let time = |s: &PlanetSampler| {
                let lv = s.level(level);
                let mut best = f64::MAX;
                for _ in 0..30 {
                    let t0 = std::time::Instant::now();
                    for &key in &keys {
                        std::hint::black_box(s.compute_tile(&lv, key, &mut CarveMemo::default()));
                    }
                    best = best.min(t0.elapsed().as_secs_f64() / keys.len() as f64);
                }
                best * 1e6
            };
            let (a, b) = (time(&off), time(&on));
            {
                // The hydrology reads alone, per lane group of four nodes.
                let lv = on.level(level);
                let nodes: Vec<(CubeFace, f64, f64)> = keys
                    .iter()
                    .flat_map(|k| {
                        (0..16).map(move |n| {
                            let i = k.ti * TILE + n % TILE;
                            let j = k.tj * TILE + n / TILE;
                            (
                                k.face,
                                node_grid_coordinate(i, lv.cells),
                                node_grid_coordinate(j, lv.cells),
                            )
                        })
                    })
                    .collect();
                let mut best = f64::MAX;
                for _ in 0..30 {
                    let mut memo = StencilMemo::new();
                    let t0 = std::time::Instant::now();
                    for &(face, gx, gy) in &nodes {
                        std::hint::black_box(on.atlas_hydro(face, gx, gy, &mut memo));
                    }
                    best = best.min(t0.elapsed().as_secs_f64() / nodes.len() as f64);
                }
                println!("  hydrology reads {:.0} ns per lane group", best * 4e9);
            }
            println!(
                "{set} level {level}: {a:.2} us per tile without the filter, {b:.2} with (+{:.0} %, +{:.0} ns per lane group)",
                100.0 * (b - a) / a,
                (b - a) * 1e3 / 4.0
            );
        }
    }
}
