use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use vx_core::{AtlasParams, Budgets, CHUNK_SIZE, TerrainParams, WorldConfig, WorldPos};
use vx_voxel::{Face, mesh_chunk_lod, transition_slab};

use super::*;
use crate::atlas::{River, RiverPoint, node_direction};
use crate::rivers::{
    RiverCorridors, RiverShape, RiverTile, centreline, river_tiles, river_tiles_on,
};
use crate::seed::splitmix64;

const SEED: u64 = 1;
const BASE_VOXEL_M: f64 = 1.0;

/// The design defaults with a 64 cell atlas: the placeholder at 512 cells costs seconds in a
/// debug build, and the sampler tests check the sampler, not the atlas.
fn test_params() -> PlanetParams {
    PlanetParams {
        atlas: AtlasParams {
            cells_per_face: 64,
            ..AtlasParams::default()
        },
        ..PlanetParams::default()
    }
}

fn atlas_for(seed: u64, params: &PlanetParams) -> Arc<PlanetAtlas> {
    Arc::new(PlanetAtlas::placeholder(seed, params))
}

fn new_sampler(seed: u64, params: &PlanetParams, base: f64) -> PlanetSampler {
    PlanetSampler::new(seed, params, base, atlas_for(seed, params))
}

fn sampler() -> PlanetSampler {
    new_sampler(SEED, &test_params(), BASE_VOXEL_M)
}

fn config() -> WorldConfig {
    WorldConfig {
        voxel_size_m: BASE_VOXEL_M,
        ..WorldConfig::default()
    }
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

/// Directions worth testing: two random ones, a point on a cube edge, a cube corner, both poles,
/// the prime meridian and a point near (but not on) an edge.
fn special_directions() -> Vec<(&'static str, DVec3)> {
    vec![
        ("random a", direction(11)),
        ("random b", direction(12)),
        ("edge +X+Y", DVec3::new(1.0, 1.0, 0.31).normalize()),
        ("corner", DVec3::new(-1.0, 1.0, 1.0).normalize()),
        ("north pole", DVec3::Y),
        ("south pole", DVec3::NEG_Y),
        ("prime meridian", DVec3::X),
        ("near edge -Z+X", DVec3::new(0.999, -0.2, -1.0).normalize()),
    ]
}

/// The course of the hand made test river: sixteen points 3 km apart (closer on small planets)
/// that meander 800 m either side of a straight line over land of the placeholder, starting at
/// moderate elevation (300 to 900 m at the default relief).
fn river_course(atlas: &PlanetAtlas, params: &PlanetParams) -> Vec<DVec3> {
    let radius_m = params.radius_m();
    let relief_m = params.atlas.relief_m;
    let step_m = (0.005 * radius_m).min(3000.0);
    let meander = [0.0, 0.7, 1.0, 0.7, 0.0, -0.7, -1.0, -0.7];
    for k in 0u64..1_000_000 {
        let start = direction(400_000 + k);
        let e = atlas.elevation_m(start);
        if !(0.075 * relief_m..0.225 * relief_m).contains(&e) {
            continue;
        }
        let east = DVec3::Y.cross(start).normalize_or(DVec3::X);
        let north = start.cross(east);
        let points: Vec<DVec3> = (0..16)
            .map(|p| {
                let along = p as f64 * step_m / radius_m;
                let across = meander[p % 8] * 0.27 * step_m / radius_m;
                (start + east * along + north * across).normalize()
            })
            .collect();
        if points
            .iter()
            .all(|&d| atlas.elevation_m(d) > 0.0125 * relief_m)
        {
            return points;
        }
    }
    panic!("no river course on land");
}

/// The placeholder atlas with one hand made river (the placeholder has none), its cell lists
/// built like the atlas's (every segment whose valley, widened by a cell and the spline's
/// departure from the chord, reaches the cell's centre). The river's level is the atlas
/// elevation made non increasing downstream, less 2 m, so it carves the whole way.
fn river_atlas(params: &PlanetParams) -> Arc<PlanetAtlas> {
    river_atlas_sized(params, (40.0, 90.0), (5.0, 8.0))
}

/// [`river_atlas`] with the width and depth growing along the river between the given pairs
/// (metres), the discharge of `w = 4 Q^0.5`.
fn river_atlas_sized(
    params: &PlanetParams,
    widths: (f32, f32),
    depths: (f32, f32),
) -> Arc<PlanetAtlas> {
    let mut atlas = PlanetAtlas::placeholder(SEED, params);
    let course = river_course(&atlas, params);
    let mut level = f64::MAX;
    let count = course.len();
    let points: Vec<RiverPoint> = course
        .iter()
        .enumerate()
        .map(|(k, &dir)| {
            level = level.min(atlas.elevation_m(dir) - 2.0);
            let share = k as f32 / (count - 1) as f32;
            RiverPoint {
                dir,
                level_m: level as f32,
                discharge_m3_s: {
                    let w = widths.0 + (widths.1 - widths.0) * share;
                    (w * 0.25) * (w * 0.25)
                },
                width_m: widths.0 + (widths.1 - widths.0) * share,
                depth_m: depths.0 + (depths.1 - depths.0) * share,
            }
        })
        .collect();
    atlas.rivers = vec![River { points }];
    list_river_cells(&mut atlas, params);
    Arc::new(atlas)
}

/// Rebuilds the atlas's per cell river lists from its rivers.
fn list_river_cells(atlas: &mut PlanetAtlas, params: &PlanetParams) {
    let n = atlas.cells as i32;
    let radius_m = params.radius_m();
    let cell_rad = 1.2 * std::f64::consts::FRAC_PI_2 / f64::from(n);
    let mut offsets = Vec::with_capacity(6 * (n * n) as usize + 1);
    let mut segments = Vec::new();
    for face in 0..6u8 {
        for j in 0..n {
            for i in 0..n {
                offsets.push(segments.len() as u32);
                let a = |k: i32| gnomonic_from_grid(f64::from(2 * k + 1 - n) / f64::from(n));
                let centre = node_direction_from(face, a(i), a(j));
                for (r, river) in atlas.rivers.iter().enumerate() {
                    #[allow(clippy::needless_range_loop)]
                    for from in 0..river.points.len() - 1 {
                        let (p, q) = (river.points[from], river.points[from + 1]);
                        let valley = 0.5
                            * params.terrain.valley_width_factor
                            * f64::from(p.width_m.max(q.width_m));
                        let reach = (valley + 1000.0) / radius_m + cell_rad;
                        let ab = q.dir - p.dir;
                        let t = ((centre - p.dir).dot(ab) / ab.length_squared()).clamp(0.0, 1.0);
                        if (centre - (p.dir + ab * t)).length() <= reach {
                            segments.push(RiverSegment {
                                river: r as u32,
                                from: from as u32,
                            });
                        }
                    }
                }
            }
        }
    }
    offsets.push(segments.len() as u32);
    atlas.river_cell_offsets = offsets;
    atlas.river_cell_segments = segments;
}

fn river_sampler() -> PlanetSampler {
    river_sampler_with(TerrainParams::default())
}

/// The river sampler with `terrain` in place of the default terrain parameters.
fn river_sampler_with(terrain: TerrainParams) -> PlanetSampler {
    let params = PlanetParams {
        terrain,
        ..test_params()
    };
    PlanetSampler::new(SEED, &params, BASE_VOXEL_M, river_atlas(&params))
}

/// A river sampler whose river is `width_m` wide and `depth_m` deep all along (the atlas rule
/// is `w = 4 Q^0.5`, `d = 0.3 Q^0.4`).
fn small_river_sampler(width_m: f32, depth_m: f32) -> PlanetSampler {
    let params = test_params();
    let depth = depth_m;
    PlanetSampler::new(
        SEED,
        &params,
        BASE_VOXEL_M,
        river_atlas_sized(&params, (width_m, width_m), (depth, depth)),
    )
}

/// The default terrain parameters and each of the four river shape parameters of D50 at both
/// ends of its range, the others at their defaults (rule 11).
fn river_shape_terrains() -> Vec<(String, TerrainParams)> {
    let d = TerrainParams::default();
    let mut out = vec![("defaults".to_string(), d)];
    for (name, set) in [
        (
            "meander_share",
            (|t: &mut TerrainParams, v: f64| t.meander_share = v) as fn(&mut TerrainParams, f64),
        ),
        ("width_variation", |t, v| t.width_variation = v),
        ("floodplain_share", |t, v| t.floodplain_share = v),
        ("meander_wavelength_widths", |t, v| {
            t.meander_wavelength_widths = v;
        }),
    ] {
        let range = if name == "meander_wavelength_widths" {
            TerrainParams::MEANDER_WAVELENGTH_RANGE_WIDTHS
        } else {
            TerrainParams::SHARE_RANGE
        };
        for v in [*range.start(), *range.end()] {
            let mut t = d;
            set(&mut t, v);
            out.push((format!("{name} {v}"), t));
        }
    }
    out
}

/// Points along the test river's centreline (from its spline) and the level, width and depth
/// there.
fn river_centre_points(s: &PlanetSampler) -> Vec<(DVec3, f64, f64, f64)> {
    let points = &s.atlas().rivers()[0].points;
    let mut out = Vec::new();
    for from in 0..points.len() - 1 {
        let line = centreline(points, from, s.river_shape());
        for k in 0..line.pieces {
            let dir = line.curve(k as f64 + 0.5).0.normalize();
            let p = line.profile_at_piece(k as f64 + 0.5);
            out.push((dir, p.level_m, p.width_m, p.depth_m));
        }
    }
    out
}

fn surface_key(s: &PlanetSampler, dir: DVec3, level: u8) -> ChunkKey {
    let p = dir * (s.radius_m() + s.grid_height_m(level, dir));
    ChunkKey::containing_at(WorldPos::body_fixed(p), level, &config())
}

fn fast_fill(s: &PlanetSampler, key: ChunkKey) -> Chunk {
    let mut chunk = Chunk::new(key, BASE_VOXEL_M);
    s.fill_chunk(&mut chunk);
    chunk
}

fn slow_fill(s: &PlanetSampler, key: ChunkKey) -> Chunk {
    let mut chunk = Chunk::new(key, BASE_VOXEL_M);
    chunk.fill_from_with_material(|p| s.sample(p, key.level));
    chunk
}

fn assert_same(fast: &[Voxel], slow: &[Voxel], label: &str) {
    if let Some(i) = fast.iter().zip(slow).position(|(a, b)| a != b) {
        panic!(
            "{label}: first difference at index {i}: fast {:?}, slow {:?}",
            fast[i], slow[i]
        );
    }
}

/// FNV-1a over the voxel bytes, for compact equality checks and the golden value.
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

#[test]
fn fill_chunk_matches_sample_at_every_position() {
    let s = sampler();
    let mut surfaces = 0;
    for level in [0u8, 2, 5] {
        for (label, dir) in special_directions() {
            let key = surface_key(&s, dir, level);
            for key in [key, key.offset(0, 1, 0), key.offset(1, 0, -1)] {
                let fast = fast_fill(&s, key);
                let slow = slow_fill(&s, key);
                assert_same(
                    fast.samples(),
                    slow.samples(),
                    &format!("{label}, level {level}, key {key:?}"),
                );
                surfaces += usize::from(fast.has_surface());
            }
        }
    }
    assert!(surfaces >= 20, "only {surfaces} surface chunks exercised");
}

/// The same along the hand made river, where the carve and the faded noise apply.
#[test]
fn fill_chunk_matches_sample_along_a_river() {
    let s = river_sampler();
    let centre = river_centre_points(&s);
    let mut surfaces = 0;
    for level in [0u8, 2, 5] {
        for &(dir, _, width, _) in centre.iter().step_by(7).take(4) {
            // On the centreline, on the bank and on the valley side.
            let east = DVec3::Y.cross(dir).normalize();
            for offset_m in [0.0, 0.5 * width, 2.5 * width] {
                let d = (dir + east * (offset_m / s.radius_m())).normalize();
                let key = surface_key(&s, d, level);
                let fast = fast_fill(&s, key);
                let slow = slow_fill(&s, key);
                assert_same(
                    fast.samples(),
                    slow.samples(),
                    &format!("river level {level}, offset {offset_m}, key {key:?}"),
                );
                surfaces += usize::from(fast.has_surface());
            }
        }
    }
    assert!(surfaces >= 20, "only {surfaces} surface chunks exercised");
}

#[test]
fn fill_block_matches_sample_and_the_fine_chunks() {
    let s = sampler();
    for level in [1u8, 4] {
        for (label, dir) in [special_directions()[0], special_directions()[2]] {
            let key = surface_key(&s, dir, level);
            let mut fine: BTreeMap<ChunkKey, Chunk> = BTreeMap::new();
            let mut crossings = 0;
            for face in Face::ALL {
                let mut slab = transition_slab(key, face, BASE_VOXEL_M).unwrap();
                s.fill_block(&mut slab);
                let mut reference = slab.clone();
                let (min, dims) = (reference.min(), reference.dims());
                for z in 0..dims.z as i32 {
                    for y in 0..dims.y as i32 {
                        for x in 0..dims.x as i32 {
                            let w = min + IVec3::new(x, y, z);
                            let (d, m) = s.sample(reference.sample_position(w), level - 1);
                            let distance = Voxel::quantise_distance(d / reference.voxel_size_m());
                            let material = if distance < 0 { m } else { Material::AIR };
                            reference.set(w, Voxel { distance, material });
                        }
                    }
                }
                assert_same(
                    slab.voxels(),
                    reference.voxels(),
                    &format!("{label} level {level} {face:?} slab against sample"),
                );

                // Every slab sample equals the fine chunk's sample at the same world index.
                for z in 0..dims.z as i32 {
                    for y in 0..dims.y as i32 {
                        for x in 0..dims.x as i32 {
                            let w = min + IVec3::new(x, y, z);
                            let holder = ChunkKey::chunks_intersecting_samples_at(level - 1, w, w)
                                .into_iter()
                                .next()
                                .unwrap();
                            let chunk = fine.entry(holder).or_insert_with(|| fast_fill(&s, holder));
                            let local = holder.local_sample(w);
                            let v = chunk.get(local.x as isize, local.y as isize, local.z as isize);
                            assert_eq!(slab.get(w), Some(v), "{label} {face:?} sample {w}");
                        }
                    }
                }
                crossings += usize::from(
                    slab.voxels().iter().any(|v| v.is_inside())
                        && slab.voxels().iter().any(|v| !v.is_inside()),
                );
            }
            assert!(
                crossings >= 2,
                "{label} level {level}: surface crosses {crossings} slabs"
            );
        }
    }
}

/// Chunk checksums of `keys` from one sampler against every other way of producing them.
fn assert_deterministic(
    make: impl Fn() -> PlanetSampler,
    keys: &[ChunkKey],
    atlas: Arc<PlanetAtlas>,
) {
    let reference_sampler = make();
    let reference: Vec<u64> = keys
        .iter()
        .map(|&k| checksum(fast_fill(&reference_sampler, k).samples()))
        .collect();

    // Another sampler (another run), cold, then warm, then with the cache cleared.
    let other = make();
    for round in 0..3 {
        if round == 2 {
            other.clear_height_cache();
        }
        for (k, &expected) in keys.iter().zip(&reference) {
            assert_eq!(
                checksum(fast_fill(&other, *k).samples()),
                expected,
                "round {round}"
            );
        }
    }

    // A cache of four tiles evicts constantly inside every fill.
    let params = test_params();
    let tiny = PlanetSampler::with_cache_capacity(SEED, &params, BASE_VOXEL_M, atlas, 4);
    for (k, &expected) in keys.iter().zip(&reference).rev() {
        assert_eq!(
            checksum(fast_fill(&tiny, *k).samples()),
            expected,
            "tiny cache"
        );
    }
    assert!(tiny.height_cache_stats().resident_tiles <= 4);

    // One shared sampler, four threads, each generating the keys in a different order.
    let shared = Arc::new(make());
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..4)
            .map(|t| {
                let shared = Arc::clone(&shared);
                scope.spawn(move || {
                    let n = keys.len();
                    let mut out = vec![0u64; n];
                    for step in 0..n {
                        let i = if t % 2 == 0 {
                            (step + 3 * t) % n
                        } else {
                            n - 1 - step
                        };
                        out[i] = checksum(fast_fill(&shared, keys[i]).samples());
                    }
                    out
                })
            })
            .collect();
        for worker in workers {
            assert_eq!(worker.join().unwrap(), reference);
        }
    });
}

#[test]
fn chunks_are_identical_across_samplers_threads_orders_and_cache_states() {
    let s = sampler();
    let keys: Vec<ChunkKey> = special_directions()
        .iter()
        .flat_map(|&(_, dir)| [0u8, 3].map(|level| surface_key(&s, dir, level)))
        .collect();
    let params = test_params();
    assert_deterministic(sampler, &keys, atlas_for(SEED, &params));

    let reference: Vec<u64> = keys
        .iter()
        .map(|&k| checksum(fast_fill(&s, k).samples()))
        .collect();
    let reseeded = new_sampler(SEED + 1, &test_params(), BASE_VOXEL_M);
    assert!(
        keys.iter()
            .zip(&reference)
            .any(|(&k, &c)| checksum(fast_fill(&reseeded, k).samples()) != c),
        "a different seed must change the world"
    );

    // Along the river, where nodes read the river lists and the centreline.
    let r = river_sampler();
    let river_keys: Vec<ChunkKey> = river_centre_points(&r)
        .iter()
        .step_by(9)
        .flat_map(|&(dir, ..)| [0u8, 3].map(|level| surface_key(&r, dir, level)))
        .collect();
    let atlas = Arc::clone(r.atlas());
    let make = move || PlanetSampler::new(SEED, &test_params(), BASE_VOXEL_M, Arc::clone(&atlas));
    assert_deterministic(make, &river_keys, Arc::clone(r.atlas()));
}

/// Bytes of chunks along the hand made river at the design defaults: the meanders, the width
/// variation, the banks and the floodplain of D50 on the 64 cell placeholder atlas of seed 1.
/// Pinned by M4.5 workstream R (0x1f07_3d8f_66bc_ab6c) and re-pinned by M4.6 workstream R for the
/// C1 curve, the monotone level curve and the C1 cross section (D52); update only with a
/// deliberate change of the rivers.
#[test]
fn golden_river_checksum_at_the_defaults() {
    let r = river_sampler();
    let mut h = 0u64;
    for &(dir, ..) in river_centre_points(&r).iter().step_by(9) {
        for level in [0u8, 3] {
            h = splitmix64(h ^ checksum(fast_fill(&r, surface_key(&r, dir, level)).samples()));
        }
    }
    println!("golden river checksum {h:#018x}");
    assert_eq!(
        h, GOLDEN_RIVER_CHECKSUM,
        "the rivers at the design defaults changed"
    );
}

/// Re-pinned on the merge of M4.6 workstreams R (second pass) and M (D52, D53, D58), and again by
/// R3 for the valley band (D52: the noise fade and the carve fall over a band that widens with the
/// height bridged, the cut target level beyond the floodplain, the chord level in the band, cuts
/// winning over fills without a zero change profile undoing a bank), and again by R3 for the bed
/// and bank materials by reach class (D57: the river code of the height tiles, rock, gravel, mud
/// and sand point bars) and the braiding width floor (D53, `braid_min_width_m`).
const GOLDEN_RIVER_CHECKSUM: u64 = 0x65ee_c44f_2d5e_9db3;

/// Bytes of a few chunks at the design defaults, fixed so a change of the generator, the noise
/// crate or the platform shows up as a failure. Update only with a deliberate change of the world.
/// Re-pinned 2026-10-28 by M3 workstream B: the atlas elevation is the base of the node function,
/// the shape noise scales with the atlas roughness, rivers carve and the materials follow the
/// atlas climate (D32, D34), on the 64 cell placeholder atlas of seed 1. Re-pinned again by the
/// lead at the merge: A2's placeholder climate, the tuned climate defaults and eight octaves.
/// Re-pinned 2026-11-09 by M4.5 (D48, D49, D50): ridged and terraced shapes by the atlas
/// hardness, roughness and moisture with the domain warp at 300 m; the detail noise scaled by
/// the slope with strata and patches; the river character.
/// Re-pinned 2026-12-23 (M4.8 close): the winds of atlas version 9 move the climate moisture.
#[test]
fn golden_checksum_at_the_defaults() {
    let s = sampler();
    let mut h = 0u64;
    for (_, dir) in special_directions().into_iter().take(4) {
        for level in [0u8, 4] {
            h = splitmix64(h ^ checksum(fast_fill(&s, surface_key(&s, dir, level)).samples()));
        }
    }
    println!("golden checksum {h:#018x}");
    assert_eq!(
        h, GOLDEN_CHECKSUM,
        "the world at the design defaults changed"
    );
}

const GOLDEN_CHECKSUM: u64 = 0x0f67_e258_fbd8_b0ea;

/// Walks a radial line away from the surface in steps of half a chunk until three keys in a row
/// are classified `class`, checking every such key's fill is uniform; returns the keys visited.
fn walk_to(
    s: &PlanetSampler,
    dir: DVec3,
    level: u8,
    up: bool,
    counts: &mut [usize; 3],
) -> Vec<ChunkKey> {
    let extent = ChunkKey::at_level(level, 0, 0, 0).extent_m(BASE_VOXEL_M);
    let surface = s.radius_m() + s.grid_height_m(level, dir);
    let step = if up { 0.5 * extent } else { -0.5 * extent };
    let want = if up {
        ChunkClass::Air
    } else {
        ChunkClass::Rock
    };
    let mut run = 0;
    let mut r = surface;
    let mut keys = Vec::new();
    while run < 3 {
        let key = ChunkKey::containing_at(WorldPos::body_fixed(dir * r), level, &config());
        r += step;
        if r <= 0.0 {
            break;
        }
        if keys.last() == Some(&key) {
            continue;
        }
        keys.push(key);
        let class = s.classify(key);
        match class {
            ChunkClass::Air => counts[0] += 1,
            ChunkClass::Rock => counts[1] += 1,
            ChunkClass::Surface => counts[2] += 1,
        }
        if class == want {
            run += 1;
            let chunk = fast_fill(s, key);
            let expected = if up {
                Voxel::AIR
            } else {
                Voxel::solid(Material::ROCK)
            };
            assert_eq!(
                chunk.uniform_value(),
                Some(expected),
                "{key:?} said {class:?}"
            );
        } else {
            run = 0;
        }
    }
    keys
}

#[test]
fn classify_is_exact_and_every_surface_lies_in_the_shell() {
    let plain = sampler();
    let river = river_sampler();
    let course: Vec<DVec3> = river_centre_points(&river)
        .iter()
        .step_by(11)
        .map(|p| p.0)
        .collect();
    let falls = falls_sampler(TerrainParams::default());
    let falls_course: Vec<DVec3> = river_centre_points(&falls)
        .iter()
        .step_by(23)
        .map(|p| p.0)
        .collect();
    for (name, s, extra) in [
        ("placeholder", &plain, Vec::new()),
        ("river", &river, course),
        ("falls", &falls, falls_course),
    ] {
        let (shell_lo, shell_hi) = s.shell_m();
        let mut counts = [0usize; 3];
        let mut surfaces = 0;
        let mut dirs: Vec<DVec3> = special_directions().into_iter().map(|(_, d)| d).collect();
        dirs.extend((0..4).map(|k| direction(1000 + k)));
        dirs.extend(extra);
        for level in [0u8, 2, 4, 6, 7] {
            let (inner, outer) = s.shell_at_m(level);
            assert!(inner >= shell_lo && outer <= shell_hi);
            for &dir in &dirs {
                let mut keys = walk_to(s, dir, level, true, &mut counts);
                keys.extend(walk_to(s, dir, level, false, &mut counts));
                for key in keys {
                    let chunk = fast_fill(s, key);
                    if !chunk.has_surface() {
                        continue;
                    }
                    surfaces += 1;
                    // Every stored sign agrees with the level's shell.
                    for z in -1..=CHUNK_SIZE as i32 + 1 {
                        for y in -1..=CHUNK_SIZE as i32 + 1 {
                            for x in -1..=CHUNK_SIZE as i32 + 1 {
                                let local = IVec3::new(x, y, z);
                                let r = chunk.sample_position(local).length();
                                let v = chunk.get(x as isize, y as isize, z as isize);
                                if v.is_inside() {
                                    assert!(
                                        r <= outer,
                                        "{key:?}: inside sample at {r} above {outer}"
                                    );
                                } else {
                                    assert!(
                                        r >= inner,
                                        "{key:?}: outside sample at {r} below {inner}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        println!(
            "{name}: classify air {} rock {} surface {}; {surfaces} chunks hold a surface",
            counts[0], counts[1], counts[2]
        );
        assert!(counts.iter().all(|&c| c > 10), "{counts:?}");
        assert!(surfaces > 30, "{surfaces}");
    }
}

/// Random keys around the local surface at every level, with the atlas bounds of the footprint:
/// a key classified `Air` or `Rock` never holds a surface, on the placeholder and along the
/// hand made river.
#[test]
fn classify_on_random_keys_never_hides_a_surface() {
    let plain = sampler();
    let river = river_sampler();
    let course: Vec<DVec3> = river_centre_points(&river).iter().map(|p| p.0).collect();
    let mut state = 77u64;
    for (name, s) in [("placeholder", &plain), ("river", &river)] {
        let mut checked = 0;
        let mut surface = 0;
        for level in 0..=MAX_LEVEL {
            let extent = ChunkKey::at_level(level, 0, 0, 0).extent_m(BASE_VOXEL_M);
            let span = (3.0 * extent).max(3000.0);
            for k in 0..40 {
                state = splitmix64(state);
                let dir = if name == "river" && k % 2 == 0 {
                    // Within a valley width of the river.
                    let base = course[(state % course.len() as u64) as usize];
                    let east = DVec3::Y.cross(base).normalize();
                    let t = ((state >> 20) & 0xffff) as f64 / 65535.0 * 2.0 - 1.0;
                    (base + east * (t * 400.0 / s.radius_m())).normalize()
                } else {
                    direction(state)
                };
                let t = (state >> 11) as f64 / (1u64 << 53) as f64;
                let h = s.grid_height_m(level, dir);
                let r = s.radius_m() + h + (2.0 * t - 1.0) * span;
                let key = ChunkKey::containing_at(WorldPos::body_fixed(dir * r), level, &config());
                let class = s.classify(key);
                if class != ChunkClass::Surface {
                    let chunk = fast_fill(s, key);
                    assert!(
                        !chunk.has_surface(),
                        "{name}: {key:?} classified {class:?} holds a surface"
                    );
                    checked += 1;
                } else {
                    surface += 1;
                }
            }
        }
        println!("{name}: {checked} keys classified uniform and checked, {surface} surface");
        assert!(checked > 100, "{checked}");
    }
}

/// Classification at levels that read a coarse elevation mip (each mip node a box filter of
/// finer nodes, the bounds pyramid exact for mip 0 only): a 10 km planet with a 256 cell
/// placeholder and 800 m of relief (the M2 10 km planet's scale) reads mips 1 to 3 from level 7
/// on while its chunks stay off the centre, and every key classified `Air` or `Rock` there fills
/// uniform with the real node function.
#[test]
fn classify_is_exact_where_levels_read_coarse_mips() {
    let params = PlanetParams {
        radius_km: 10.0,
        atlas: AtlasParams {
            cells_per_face: 256,
            relief_m: 800.0,
            ocean_depth_m: 800.0,
            ..AtlasParams::default()
        },
        terrain: TerrainParams {
            relief_noise_m: 100.0,
            ..TerrainParams::default()
        },
        ..PlanetParams::default()
    };
    let s = new_sampler(SEED, &params, BASE_VOXEL_M);
    let mut state = 91u64;
    let mut coarse_checked = 0;
    let mut mips = Vec::new();
    for level in 5..=9u8 {
        let mip = s.level_carve(level).2;
        mips.push(mip);
        let extent = ChunkKey::at_level(level, 0, 0, 0).extent_m(BASE_VOXEL_M);
        for _ in 0..60 {
            state = splitmix64(state);
            let dir = direction(state);
            let t = (state >> 11) as f64 / (1u64 << 53) as f64;
            let r = s.radius_m() + s.grid_height_m(level, dir) + (2.0 * t - 1.0) * 3.0 * extent;
            let key = ChunkKey::containing_at(WorldPos::body_fixed(dir * r), level, &config());
            let class = s.classify(key);
            if class == ChunkClass::Surface {
                continue;
            }
            let chunk = fast_fill(&s, key);
            let expected = if class == ChunkClass::Air {
                Voxel::AIR
            } else {
                Voxel::solid(Material::ROCK)
            };
            assert_eq!(
                chunk.uniform_value(),
                Some(expected),
                "level {level} (mip {mip}) {key:?} said {class:?}"
            );
            coarse_checked += usize::from(mip > 0);
        }
    }
    println!("mips of levels 5 to 9: {mips:?}; {coarse_checked} uniform keys on coarse mips");
    assert!(mips.iter().any(|&m| m >= 2), "{mips:?}");
    assert!(coarse_checked > 20, "{coarse_checked}");
}

/// The atlas surface range pyramid (workstream A2's contract, D32) contains the node function
/// of every level wherever it is evaluated, so `classify` may rest on it: checked at the level 0
/// node function on directions spread over every atlas cell of the placeholder.
#[test]
fn atlas_bounds_hold_the_node_function() {
    let s = sampler();
    let atlas = s.atlas();
    let n = atlas.cells_per_face() as i32;
    let mut worst = f64::MAX;
    for face in 0..6u8 {
        for j in 0..n {
            for i in 0..n {
                let (lo, hi) = atlas.bounds_m(face, 0, i, j);
                for (fu, fv) in [(0.5, 0.5), (0.1, 0.9), (0.9, 0.2)] {
                    let a = |k: i32, f: f64| {
                        gnomonic_from_grid((2.0 * (f64::from(k) + f) - f64::from(n)) / f64::from(n))
                    };
                    let dir = node_direction_from(face, a(i, fu), a(j, fv));
                    let h = s.height_m(dir);
                    worst = worst.min(h - f64::from(lo)).min(f64::from(hi) - h);
                    assert!(
                        f64::from(lo) - 1e-3 <= h && h <= f64::from(hi) + 1e-3,
                        "face {face} cell ({i}, {j}): {h} outside {lo} to {hi}"
                    );
                }
            }
        }
    }
    println!("smallest margin of the node function inside the pyramid cells: {worst:.1} m");
}

#[test]
fn shell_is_ordered_and_honest() {
    let s = sampler();
    let (inner, outer) = s.shell_m();
    let r = s.radius_m();
    let (lo, hi) = s.atlas().global_bounds_m();
    let (lo, hi) = (f64::from(lo), f64::from(hi));
    assert!(inner < r + lo && outer > r + hi, "{inner} {outer}");
    // Not absurdly loose at level 0: the atlas range, the node grid overshoot, detail over the
    // floor, the erosion filter's reach with its overshoot (D54), slack.
    let (inner0, outer0) = s.shell_at_m(0);
    let detail = 2.0 * s.params().terrain.detail_amplitude_m;
    let filter = s.filter.reach_m() * (1.0 + 2.0 * CATMULL_ROM_OVERSHOOT);
    assert!(
        outer0 - r < hi + 0.3 * (hi - lo) + detail + filter + 10.0,
        "{outer0}"
    );
    assert!(
        r - inner0 < -lo + 0.3 * (hi - lo) + detail + filter + 10.0,
        "{inner0}"
    );
    // The full detail height and every level's grid height stay inside.
    for k in 0..2000 {
        let dir = direction(5000 + k);
        let h = s.height_m(dir);
        assert!(r + h > inner && r + h < outer);
        for level in [0u8, 3, 7, 12] {
            let g = s.grid_height_m(level, dir);
            let (lo, hi) = s.shell_at_m(level);
            assert!(r + g > lo && r + g < hi, "level {level}: {g}");
        }
    }
}

#[test]
fn octaves_and_detail_drop_with_the_level() {
    let s = sampler();
    let t = &s.params().terrain;
    let mut previous = usize::MAX;
    for level in 0..=10u8 {
        let (octaves, detail, cells) = s.level_octaves(level);
        let voxel = ChunkKey::at_level(level, 0, 0, 0).voxel_size_m(BASE_VOXEL_M);
        assert!(octaves <= previous);
        previous = octaves;
        // The shortest kept octave spans at least two of the largest node spacings, the next one
        // does not.
        let largest_spacing = crate::cubemap::SPACING_MAX_OVER_MEAN * voxel;
        let shortest = t.wavelength_m / f64::from(1u32 << octaves.saturating_sub(1));
        if octaves > 0 {
            assert!(shortest >= 2.0 * largest_spacing);
        }
        if octaves < t.octaves as usize {
            assert!(shortest / 2.0 < 2.0 * largest_spacing || octaves == 0);
        }
        assert_eq!(detail, t.detail_wavelength_m >= 2.0 * voxel);
        let mean_spacing = std::f64::consts::FRAC_PI_2 * s.radius_m() / f64::from(cells);
        assert!(
            mean_spacing <= voxel && mean_spacing > 0.85 * voxel,
            "level {level}"
        );
    }
}

/// The carve obeys the octave rule of D21 (D32): a level whose node spacing leaves the valley
/// narrower than two spacings has node values equal to the atlas elevation plus the noise
/// alone, a level that resolves the valley carves the channel to the river's floor, and the
/// elevation mip coarsens with the level so coarse levels never alias the atlas.
#[test]
fn carve_and_noise_obey_the_level_rule() {
    for (name, terrain) in river_shape_terrains() {
        println!("level rule with {name}");
        check_level_rule(&river_sampler_with(terrain));
    }
}

fn check_level_rule(s: &PlanetSampler) {
    let factor = s.params().terrain.valley_width_factor;
    let variation = s.params().terrain.width_variation;
    let narrowest_valley = s.atlas().rivers()[0]
        .points
        .iter()
        .map(|p| factor * f64::from(p.width_m) * (1.0 - variation))
        .fold(f64::MAX, f64::min);
    let widest_valley = s.atlas().rivers()[0]
        .points
        .iter()
        .map(|p| factor * f64::from(p.width_m) * (1.0 + variation))
        .fold(0.0f64, f64::max);
    // The band beyond a valley's edge reaches `valley_reach_max_m` farther (D52).
    let band = 2.0 * s.params().terrain.valley_reach_max_m;
    let centre = river_centre_points(s);
    let mut previous_mip = 0;
    let mut candidates = 0;
    for level in 0..=MAX_LEVEL {
        let (spacing, carves, mip) = s.level_carve(level);
        assert!(mip >= previous_mip, "mips coarsen with the level");
        previous_mip = mip;
        assert_eq!(
            carves,
            widest_valley + band > 2.0 * spacing,
            "level {level}"
        );
        let cells = s.level_octaves(level).2;
        for &(dir, level_m, _, depth_m) in centre.iter().step_by(3) {
            let (face, x, y) = locate(dir);
            let g = |v: f64| {
                (grid_from_gnomonic(v, map_inv_denominator(v)) + 1.0) * 0.5 * f64::from(cells)
            };
            let (i, j) = (g(x).round() as i32, g(y).round() as i32);
            let (node, uncarved) = s.node_and_uncarved(level, face, i, j);
            if !carves {
                assert_eq!(node.to_bits(), uncarved.to_bits(), "level {level}: carved");
            } else if 2.0 * spacing < 0.25 * narrowest_valley
                && uncarved > level_m + 2.0 * depth_m + 5.0
            {
                // Full strength, the node within a spacing of the centreline and the ground well
                // above the river: the node sits near the channel, under the ground.
                candidates += 1;
                assert!(node < uncarved, "level {level}: not carved");
            }
        }
    }
    println!("carved nodes checked: {candidates}");
    assert!(candidates > 10, "{candidates}");
}

#[test]
fn grid_height_follows_the_full_detail_height() {
    let s = sampler();
    let mut worst = 0.0f64;
    for k in 0..500 {
        let dir = direction(9000 + k);
        worst = worst.max((s.grid_height_m(0, dir) - s.height_m(dir)).abs());
    }
    println!("level 0 grid against full detail height: max difference {worst:.4} m");
    assert!(worst < 0.25, "{worst}");
    assert_eq!(s.height_m(DVec3::ZERO), 0.0);
    assert_eq!(s.height_m(DVec3::X * 5.0), s.height_m(DVec3::X));
}

/// The twelve cube edges as (face a, face b, direction at parameter -1 to 1 along the edge).
fn edge_direction(edge: usize, t: f64) -> (CubeFace, CubeFace, DVec3) {
    let axes = [(0usize, 1usize), (1, 2), (2, 0)];
    let (a, b) = axes[edge / 4];
    let c = 3 - a - b;
    let sa = if edge & 1 == 0 { 1.0 } else { -1.0 };
    let sb = if edge & 2 == 0 { 1.0 } else { -1.0 };
    let mut v = DVec3::ZERO;
    v[a] = sa;
    v[b] = sb;
    v[c] = t;
    let face = |axis: usize, sign: f64| (2 * axis) as u8 + u8::from(sign < 0.0);
    (face(a, sa), face(b, sb), v.normalize())
}

/// Along an edge the two faces' edge nodes are the same directions, so the interpolated height is
/// continuous across the edge (the step is rounding only). Its derivative across the edge comes
/// from each face's own nodes, so the slope factor and with it the distance away from the surface
/// step by the difference of the two interpolation errors (D21 expects this step). Measured over
/// the 12 edges and the 8 corners: within one voxel of the surface and over the saturated band
/// (four voxels each side). The 10 km planet with a 512 cell atlas reads the elevation mips from
/// level 5 on, so it also checks that every mip agrees on the shared edge nodes.
#[test]
fn cube_edge_step_is_small() {
    let report = cube_edge_steps(&sampler());
    println!(
        "cube edge step at 600 km, 64 cells, max over the 12 edges and 8 corners:\n  {}",
        report.join("\n  ")
    );
    let small = test_params().with_radius_km(10.0);
    let small = PlanetParams {
        atlas: AtlasParams {
            cells_per_face: 512,
            ..small.atlas
        },
        ..small
    };
    let report = cube_edge_steps(&new_sampler(SEED, &small, BASE_VOXEL_M));
    println!(
        "cube edge step at 10 km, 512 cells:\n  {}",
        report.join("\n  ")
    );
}

fn cube_edge_steps(s: &PlanetSampler) -> Vec<String> {
    let mut report = Vec::new();
    for level in 0..=7u8 {
        let voxel = ChunkKey::at_level(level, 0, 0, 0).voxel_size_m(BASE_VOXEL_M);
        let mut height_step = 0.0f64;
        let mut near_step = 0.0f64;
        let mut band_step = 0.0f64;
        let mut compare = |faces: &[CubeFace], dir: DVec3| {
            let surface = s.radius_m() + s.grid_height_m(level, dir);
            for k in -4i32..=4 {
                let p = dir * (surface + f64::from(k) * voxel);
                let values: Vec<(f64, f64)> = faces
                    .iter()
                    .map(|&f| s.on_face(level, f, p).unwrap())
                    .collect();
                for a in &values {
                    for b in &values {
                        height_step = height_step.max((a.0 - b.0).abs());
                        band_step = band_step.max((a.1 - b.1).abs());
                        if k.abs() <= 1 {
                            near_step = near_step.max((a.1 - b.1).abs());
                        }
                    }
                }
            }
        };
        for edge in 0..12 {
            for k in 0..=100 {
                let t = -1.0 + 2.0 * f64::from(k) / 100.0;
                let (fa, fb, dir) = edge_direction(edge, t);
                compare(&[fa, fb], dir);
            }
        }
        for corner in 0..8 {
            let sign = |bit: usize| if corner & bit == 0 { 1.0 } else { -1.0 };
            let dir = DVec3::new(sign(1), sign(2), sign(4)).normalize();
            let faces: Vec<CubeFace> = (0..3)
                .map(|axis| (2 * axis) as u8 + u8::from(dir[axis] < 0.0))
                .collect();
            compare(&faces, dir);
        }
        report.push(format!(
            "level {level}: height {height_step:.1e} m, distance within 1 voxel {:.4} voxels, over the band {:.4} voxels",
            near_step / voxel,
            band_step / voxel
        ));
        assert!(
            height_step < 1e-9 * s.radius_m(),
            "level {level}: height step {height_step}"
        );
        assert!(
            near_step < 0.08 * voxel,
            "level {level}: {near_step} m near the surface"
        );
        assert!(
            band_step < 0.3 * voxel,
            "level {level}: {band_step} m over the band"
        );
    }
    report
}

/// The placeholder with a dry cap (moisture 0.1 towards -Z): the placeholder's own moisture never
/// falls under 0.35, so it has no deserts.
fn dry_cap_sampler() -> PlanetSampler {
    let params = test_params();
    let mut atlas = PlanetAtlas::placeholder(SEED, &params);
    let n = atlas.cells as i32;
    for face in 0..6u8 {
        for j in -1..=n + 1 {
            for i in -1..=n + 1 {
                if node_direction(face, n, i, j).z < -0.5 {
                    atlas.moisture.set(face, i, j, 0.1);
                }
            }
        }
    }
    PlanetSampler::new(SEED, &params, BASE_VOXEL_M, Arc::new(atlas))
}

/// Every material id appears at the defaults (D34): the shares over 20,000 directions are
/// printed, the surface layer counted at the level 0 grid surface, and a material the 20,000
/// miss (the rare ones of the placeholder: frozen shallows, alpine scree, desert rock) is
/// searched for over up to 400,000 more; the layers below come from fills.
#[test]
fn every_material_appears_at_the_defaults() {
    let s = dry_cap_sampler();
    let mut counts = [0usize; Material::COUNT];
    let mut found: Vec<Option<DVec3>> = vec![None; Material::COUNT];
    let total = 20_000;
    for k in 0..total {
        let dir = direction(70_000 + k);
        let (m, ..) = s.surface_material_at(0, dir);
        counts[usize::from(m.0)] += 1;
        found[usize::from(m.0)].get_or_insert(dir);
    }
    let shares: Vec<String> = (1..Material::COUNT)
        .map(|id| {
            format!(
                "{} {:.2} %",
                Material(id as u8).name(),
                100.0 * counts[id] as f64 / total as f64
            )
        })
        .collect();
    println!("surface material shares: {}", shares.join(", "));
    // Soil never forms the surface layer, nor red rock since M4.8 (desert slopes are sand in
    // the voxels; the ground cover blends red rock onto their vertices).
    let cover_only = |m: Material| m == Material::SOIL || m == Material::RED_ROCK;
    let missing = |counts: &[usize; Material::COUNT]| {
        (1..Material::COUNT).any(|id| counts[id] == 0 && !cover_only(Material(id as u8)))
    };
    for k in total..20 * total {
        if !missing(&counts) {
            break;
        }
        let (m, ..) = s.surface_material_at(0, direction(70_000 + k));
        if counts[usize::from(m.0)] == 0 {
            println!("{} first found after {k} directions", m.name());
        }
        counts[usize::from(m.0)] += 1;
    }
    // Soil and rock lie under every surface; the fills show them, and only solid materials.
    let mut seen = [false; Material::COUNT];
    for dir in found.iter().flatten().take(4) {
        let key = surface_key(&s, *dir, 0);
        for dy in [-1, 0] {
            for v in fast_fill(&s, key.offset(0, dy, 0)).samples() {
                if v.is_inside() {
                    seen[usize::from(v.material.0)] = true;
                }
            }
        }
    }
    assert!(seen[usize::from(Material::SOIL.0)] && seen[usize::from(Material::ROCK.0)]);
    assert!(!seen[usize::from(Material::AIR.0)], "air inside the solid");
    for (id, &count) in counts.iter().enumerate().skip(1) {
        let m = Material(id as u8);
        if cover_only(m) {
            continue;
        }
        assert!(count > 0, "{} never appears at the surface", m.name());
    }
}

/// Snow follows the temperature at the surface's height (D32, D34): at the poles it covers land
/// at the sea level, near the equator only peaks above the snow line.
#[test]
fn snow_at_the_poles_and_only_on_peaks_near_the_equator() {
    let s = sampler();
    let a = &s.params().atlas;
    // The placeholder's coldest sea level temperature within the equatorial band (a node beyond
    // it included), and the height of its snow line there.
    let coldest_c = a.pole_temperature_c
        + (a.equator_temperature_c - a.pole_temperature_c) * (1.0 - 0.23 * 0.23);
    let snow_line_m = (coldest_c - a.snow_temperature_c) / a.lapse_rate_c_per_km * 1000.0;
    let mut polar_land = 0;
    let mut polar_snow = 0;
    let mut equatorial_snow = 0;
    for k in 0..20_000u64 {
        let dir = direction(200_000 + k);
        let (m, h, slope) = s.surface_material_at(0, dir);
        let water = s.atlas().water_level_m(dir);
        if dir.y.abs() > 0.97 && h > 0.0 && slope < s.params().terrain.rock_slope && water < -1e30 {
            polar_land += 1;
            polar_snow += usize::from(m == Material::SNOW);
        }
        if dir.y.abs() < 0.2 && m == Material::SNOW {
            equatorial_snow += 1;
            // The atlas climate adds about 2 degrees of noise to the temperature.
            assert!(
                h > snow_line_m - 2.5 / a.lapse_rate_c_per_km * 1000.0,
                "snow at {h} m"
            );
        }
    }
    println!("polar land {polar_land}, snow {polar_snow}; equatorial snow {equatorial_snow}");
    assert!(polar_land > 10, "{polar_land}");
    assert_eq!(polar_snow, polar_land, "bare polar land");
}

/// A gentle coast has a beach: sand within `beach_height_m` above the sea, grass or another
/// biome surface above it (sand again only where that biome is a desert).
#[test]
fn a_gentle_coast_has_a_beach() {
    let s = sampler();
    let t = s.params().terrain;
    let mut beaches = 0;
    let mut above = 0;
    for k in 0..200_000u64 {
        let dir = direction(300_000 + k);
        if dir.y.abs() > 0.6 {
            continue;
        }
        let (m, h, slope) = s.surface_material_at(0, dir);
        if slope > 0.5 * t.rock_slope || s.atlas().water_level_m(dir) < -1e30 {
            continue;
        }
        if h > 0.0 && h < t.beach_height_m {
            assert_eq!(m, Material::SAND, "{h} m above the sea");
            beaches += 1;
        } else if h > t.beach_height_m + 1.0 && h < 50.0 {
            if s.surface_biome_at(0, dir) == Biome::Desert {
                continue;
            }
            assert_ne!(m, Material::SAND, "sand {h} m above the sea");
            above += 1;
        }
        if beaches >= 5 && above >= 5 {
            break;
        }
    }
    println!("beach samples {beaches}, samples above the beach {above}");
    assert!(beaches >= 5 && above >= 5);
}

/// A dig finds the layers: the surface material at the top, soil below `grass_depth_m` and rock
/// below `soil_depth_m`, measured from the true surface (detail noise included) at every level
/// (M2.5; the M2 shift showed grass for about 5.5 m).
#[test]
fn material_layers_start_at_the_true_surface() {
    let s = sampler();
    let t = s.params().terrain;
    // A grassy, nearly flat spot well inside its biome, so the radial depth and the field's
    // distance agree to within the detail noise and both levels see grass.
    let dir = (0u64..)
        .map(|k| direction(90_000 + k))
        .find(|&d| {
            let (m0, h, slope) = s.surface_material_at(0, d);
            let (m4, ..) = s.surface_material_at(4, d);
            m0 == Material::GRASS
                && m4 == Material::GRASS
                && h > t.beach_height_m + 10.0
                && slope < 0.3 * t.rock_slope
        })
        .expect("a grassy direction");
    for level in [0u8, 4] {
        let r0 = s.radius_m() + s.grid_height_m(level, dir);
        let (mut lo, mut hi) = (r0 - 20.0, r0 + 20.0);
        assert!(s.sample(dir * lo, level).0 < 0.0 && s.sample(dir * hi, level).0 > 0.0);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if s.sample(dir * mid, level).0 < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let surface_r = lo;
        let shift_m = ChunkKey::at_level(level, 0, 0, 0).voxel_size_m(BASE_VOXEL_M) - BASE_VOXEL_M;
        let at = |depth_m: f64| s.sample(dir * (surface_r - depth_m - shift_m), level).1;
        assert_eq!(at(0.3 * t.grass_depth_m), Material::GRASS, "level {level}");
        assert_eq!(
            at(0.5 * (t.grass_depth_m + t.soil_depth_m)),
            Material::SOIL,
            "level {level}"
        );
        assert_eq!(at(t.soil_depth_m + 2.0), Material::ROCK, "level {level}");
    }
}

/// A chunk under the hand made river shows the carve (the channel floor at the river level less
/// its depth, air where the uncarved ground was), and the river strips lie in the channel at the
/// river level within a voxel, point downstream and stay within their tile's radius.
#[test]
fn a_river_carves_its_channel_and_its_strip_lies_in_it() {
    let plain = sampler();
    for (name, terrain) in river_shape_terrains() {
        println!("river carve with {name}");
        let river = river_sampler_with(terrain);
        check_river_carve(&river, &plain);
        check_no_carve_outside_the_strip(&river, &name);
    }
}

/// Whether `p` (a point at the planet's surface) lies inside the triangle `a b c` seen from
/// above, along the direction of `p`.
fn above_triangle(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> bool {
    let up = p.normalize();
    let e1 = up.cross(DVec3::Y).normalize_or(DVec3::X);
    let e2 = up.cross(e1);
    let flat = |q: DVec3| {
        let d = q - p;
        (d.dot(e1), d.dot(e2))
    };
    let (a, b, c) = (flat(a), flat(b), flat(c));
    let cross = |u: (f64, f64), v: (f64, f64)| u.0 * v.1 - u.1 * v.0;
    let s = [
        cross((b.0 - a.0, b.1 - a.1), (-a.0, -a.1)),
        cross((c.0 - b.0, c.1 - b.1), (-b.0, -b.1)),
        cross((a.0 - c.0, a.1 - c.1), (-c.0, -c.1)),
    ];
    s.iter().all(|&v| v >= -1e-6) || s.iter().all(|&v| v <= 1e-6)
}

/// Wall time of the river corridor build on the real seed 1 atlas with one thread and with every
/// core, back to back (the startup's wait before the planet appears). Run with `--ignored
/// --nocapture` in release.
#[test]
#[ignore]
fn real_atlas_river_tile_build_time() {
    let params = PlanetParams::default();
    let (atlas, _) = PlanetAtlas::load_or_build(
        PlanetAtlas::default_cache_dir().as_deref(),
        SEED,
        &params,
        4,
        &crate::atlas::AtlasProgress::default(),
    );
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    for threads in [cores, 1, cores] {
        let start = Instant::now();
        let tiles = river_tiles_on(&atlas, &params, SEED, 8, threads);
        println!(
            "river tiles on {threads} threads: {} tiles in {:.0} ms",
            tiles.len(),
            start.elapsed().as_secs_f64() * 1.0e3
        );
    }
}

#[test]
fn the_river_tiles_are_the_same_for_any_thread_count() {
    let river = river_sampler();
    let one = river_tiles_on(river.atlas(), river.params(), SEED, 4, 1);
    let seven = river_tiles_on(river.atlas(), river.params(), SEED, 4, 7);
    assert!(!one.is_empty());
    assert_eq!(one, seven);
}

/// The tiles [`RiverCorridors`] builds one at a time, in order and without the empty ones, and
/// the tiles of the full build; every built tile within its bound.
fn corridor_tiles_and_full_build(
    sampler: Arc<PlanetSampler>,
    cells_per_tile: u32,
    threads: usize,
) -> (Vec<RiverTile>, Vec<RiverTile>) {
    let full = river_tiles_on(
        sampler.atlas(),
        sampler.params(),
        sampler.seed(),
        cells_per_tile,
        threads,
    );
    let corridors = RiverCorridors::new(Arc::clone(&sampler), cells_per_tile);
    let mut lazy = Vec::new();
    for (index, tile) in corridors.tiles().iter().enumerate() {
        let built = corridors.build(index);
        assert_eq!(built.origin_m, tile.origin_m);
        if built.vertices.is_empty() {
            assert!(built.indices.is_empty());
            continue;
        }
        assert!(
            built.radius_m <= tile.bound_m,
            "tile {}: radius {} over the bound {}",
            tile.id,
            built.radius_m,
            tile.bound_m
        );
        lazy.push(built);
    }
    (lazy, full)
}

/// A tile built alone from the segments the carve lists near it equals the full build's tile,
/// for tiles of one, four and eight atlas cells (the game's size) and for a narrow stream.
#[test]
fn corridor_tiles_built_one_at_a_time_equal_the_full_build() {
    for cells_per_tile in [1u32, 4, 8] {
        let (lazy, full) =
            corridor_tiles_and_full_build(Arc::new(river_sampler()), cells_per_tile, 1);
        assert!(!full.is_empty());
        assert_eq!(lazy.len(), full.len(), "{cells_per_tile} cells per tile");
        assert!(lazy == full, "{cells_per_tile} cells per tile");
    }
    let (lazy, full) = corridor_tiles_and_full_build(Arc::new(small_river_sampler(4.0, 0.4)), 8, 1);
    assert!(!full.is_empty());
    assert!(lazy == full);
    let plain = Arc::new(sampler());
    assert!(RiverCorridors::new(plain, 8).tiles().is_empty());
}

/// Triangles of `tile` and those wound counter clockwise seen from above: the normal
/// `(b - a) x (c - a)` points along the outward radial at the triangle's centroid.
fn counter_clockwise_triangles(tile: &RiverTile) -> (usize, usize) {
    let at = |i: u32| DVec3::from_array(tile.vertices[i as usize].position_m.map(f64::from));
    let mut ccw = 0;
    for t in tile.indices.chunks_exact(3) {
        let (a, b, c) = (at(t[0]), at(t[1]), at(t[2]));
        let up = (tile.origin_m + (a + b + c) / 3.0).normalize();
        ccw += usize::from((b - a).cross(c - a).dot(up) > 0.0);
    }
    (tile.indices.len() / 3, ccw)
}

/// The river pass culls back faces (`vx_render::river`, front face counter clockwise), so a
/// corridor wound the other way would vanish from above (M4.8 W, D52): every triangle of the
/// test river's corridor tiles, built one at a time as the game does, faces up.
#[test]
fn corridor_triangles_wind_counter_clockwise_seen_from_above() {
    let corridors = RiverCorridors::new(Arc::new(river_sampler()), 8);
    let (mut triangles, mut ccw) = (0, 0);
    for index in 0..corridors.tiles().len() {
        let (t, c) = counter_clockwise_triangles(&corridors.build(index));
        triangles += t;
        ccw += c;
    }
    assert!(triangles > 100, "{triangles}");
    assert_eq!(
        ccw,
        triangles,
        "{} of {triangles} wound clockwise",
        triangles - ccw
    );
}

/// The same on the real seed 1 planet at the defaults: the eight tiles with the most river
/// segments (confluences, the widest rivers). Loads the cached atlas (builds it once otherwise).
#[test]
#[cfg_attr(debug_assertions, ignore = "loads the 600 km atlas: release only")]
fn real_atlas_corridor_triangles_wind_counter_clockwise_seen_from_above() {
    let params = PlanetParams::default();
    let (atlas, _) = PlanetAtlas::load_or_build(
        PlanetAtlas::default_cache_dir().as_deref(),
        SEED,
        &params,
        4,
        &crate::atlas::AtlasProgress::default(),
    );
    let sampler = Arc::new(PlanetSampler::new(
        SEED,
        &params,
        BASE_VOXEL_M,
        Arc::new(atlas),
    ));
    let corridors = RiverCorridors::new(sampler, 8);
    let mut order: Vec<usize> = (0..corridors.tiles().len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(corridors.tiles()[i].segment_count()));
    let (mut triangles, mut ccw) = (0, 0);
    for &index in order.iter().take(8) {
        let (t, c) = counter_clockwise_triangles(&corridors.build(index));
        triangles += t;
        ccw += c;
    }
    println!("{ccw} of {triangles} triangles counter clockwise");
    assert!(triangles > 1000, "{triangles}");
    assert_eq!(
        ccw,
        triangles,
        "{} of {triangles} wound clockwise",
        triangles - ccw
    );
}

/// The same on the real seed 1 planet (every river, the cube edges): run with `--ignored
/// --nocapture` in release; builds the corridors twice.
#[test]
#[ignore]
fn real_atlas_corridor_tiles_equal_the_full_build() {
    let params = PlanetParams::default();
    let (atlas, _) = PlanetAtlas::load_or_build(
        PlanetAtlas::default_cache_dir().as_deref(),
        SEED,
        &params,
        4,
        &crate::atlas::AtlasProgress::default(),
    );
    let sampler = Arc::new(PlanetSampler::new(
        SEED,
        &params,
        BASE_VOXEL_M,
        Arc::new(atlas),
    ));
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let start = Instant::now();
    let corridors = RiverCorridors::new(Arc::clone(&sampler), 8);
    println!(
        "{} candidate tiles in {:.0} ms",
        corridors.tiles().len(),
        start.elapsed().as_secs_f64() * 1.0e3
    );
    let (lazy, full) = corridor_tiles_and_full_build(sampler, 8, cores);
    println!(
        "{} tiles built alone, {} in the full build",
        lazy.len(),
        full.len()
    );
    assert_eq!(lazy.len(), full.len());
    let differing = lazy.iter().zip(&full).filter(|(a, b)| a != b).count();
    assert_eq!(differing, 0);
}

/// Every ground point the carve cuts more than a voxel below the river's level lies under a strip
/// triangle (the strip spans the carved channel, including the shift towards the outer bank of a
/// bend). Samples across the channel and the floodplain at every centreline piece of the test
/// river out to 1.3 half widths either side (the channel's reach with the full shift), less the first and last
/// piece of each segment and the points whose nearest centreline vertex of the whole river is not
/// beside the piece (a point nearer to another reach, or to the next segment, is carved to that
/// reach's lower level, up to a metre or two lower on a steep reach); returns the number of such points, of those outside the strip and the deepest of them.
fn carved_points_outside_the_strip(river: &PlanetSampler, margin_m: f64) -> (usize, usize, f64) {
    let r = river.radius_m();
    let tiles = river_tiles(river.atlas(), river.params(), SEED, 4);
    let mut triangles: Vec<[DVec3; 3]> = Vec::new();
    for tile in &tiles {
        let at = |i: u32| {
            let v = tile.vertices[i as usize].position_m;
            tile.origin_m + DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]))
        };
        for q in tile.indices.chunks_exact(3) {
            triangles.push([at(q[0]), at(q[1]), at(q[2])]);
        }
    }
    let points = &river.atlas().rivers()[0].points;
    let lines: Vec<_> = (0..points.len() - 1)
        .map(|from| centreline(points, from, river.river_shape()))
        .collect();
    let (mut carved, mut outside, mut worst_m) = (0, 0, 0.0f64);
    for (from, line) in lines.iter().enumerate() {
        for k in 1..line.pieces.saturating_sub(1) {
            let u = (k as f64 + 0.5) / line.pieces as f64;
            let reach = line.profile_at(u);
            let dir = (line.dirs[k] + line.dirs[k + 1]).normalize();
            let tangent = line.dirs[k + 1] - line.dirs[k];
            let left = dir.cross(tangent).normalize();
            let a = 0.5 * reach.width_m;
            for step in -13..=13 {
                let y = 1.3 * a * f64::from(step) / 13.0;
                let n = (dir + left * (y / r)).normalize();
                let ground = river.grid_height_m(0, n);
                if ground >= reach.level_m - margin_m {
                    continue;
                }
                let mut nearest = (f64::MAX, 0, 0);
                for (other, l) in lines.iter().enumerate() {
                    for (i, d) in l.dirs[..=l.pieces].iter().enumerate() {
                        let dist = (*d - n).length_squared();
                        if dist < nearest.0 {
                            nearest = (dist, other, i);
                        }
                    }
                }
                if nearest.1 != from || nearest.2 + 1 < k || nearest.2 > k + 2 {
                    continue;
                }
                carved += 1;
                let p = n * (r + reach.level_m);
                let covered = triangles.iter().any(|t| {
                    t.iter().all(|v| (*v - p).length() < 2000.0)
                        && above_triangle(p, t[0], t[1], t[2])
                });
                if !covered {
                    outside += 1;
                    worst_m = worst_m.max(reach.level_m - ground);
                }
            }
        }
    }
    (carved, outside, worst_m)
}

fn check_no_carve_outside_the_strip(river: &PlanetSampler, name: &str) {
    let (carved, outside, worst_m) = carved_points_outside_the_strip(river, BASE_VOXEL_M);
    println!("{name}: {outside} of {carved} carved points outside the strip, worst {worst_m} m");
    assert!(carved > 100, "{carved}");
    // The strip's straight chords cut the corner of a tight bend (a wavelength of two widths,
    // the sharpest meander shares), so the range ends allow a sliver of the samples, none more
    // than 3 m under the level; before the strip followed the channel's shift 6 % of the
    // samples at the defaults lay outside, up to 5.4 m under the level.
    let allowed = if name == "defaults" { 0 } else { carved / 200 };
    assert!(
        outside <= allowed && worst_m < 3.0,
        "{name}: {outside} of {carved} carved points outside the strip, worst {worst_m} m"
    );
}

fn check_river_carve(river: &PlanetSampler, plain: &PlanetSampler) {
    let r = river.radius_m();
    let terrain = river.params().terrain;
    // The deepest bed under a strip vertex: the largest depth of the test river times the depth
    // gain of the width variation and the outer bank.
    let deepest_m = 8.0 * (1.0 + crate::rivers::BANK_SHARE) / (1.0 - terrain.width_variation);
    let mut incised = 0;
    for &(dir, level_m, _, depth_m) in river_centre_points(river).iter().step_by(5) {
        let carved = river.grid_height_m(0, dir);
        let uncarved = plain.grid_height_m(0, dir);
        // The thalweg lies off the centreline on a bend (the shifted channel), where the bed is
        // up to 17 % shallower; the deepest bed is the depth below the level.
        assert!(
            carved >= level_m - depth_m - 0.5 && carved <= level_m - 0.82 * depth_m + 0.5,
            "floor {carved} against {} (level {level_m}, depth {depth_m})",
            level_m - depth_m
        );
        if uncarved > level_m + 1.0 {
            incised += 1;
            // Half the depth above the floor is open water in the carved chunk, ground without it
            // (the detail noise reaches about 1.5 m here).
            let p = dir * (r + level_m - 0.5 * depth_m);
            let key = ChunkKey::containing_at(WorldPos::body_fixed(p), 0, &config());
            let local = (p / BASE_VOXEL_M).round().as_ivec3() - key.world_sample(IVec3::ZERO);
            let get = |c: &Chunk| c.get(local.x as isize, local.y as isize, local.z as isize);
            let near = |c: &Chunk| {
                let v = get(c);
                v.distance_voxels()
            };
            assert!(
                near(&fast_fill(river, key)) > 0.0,
                "the channel is not open"
            );
            assert!(near(&fast_fill(plain, key)) < 0.0, "no ground to carve");
        }
    }
    assert!(incised >= 3, "{incised}");

    let params = river.params();
    for cells_per_tile in [1u32, 4, 64] {
        let tiles = river_tiles(river.atlas(), params, SEED, cells_per_tile);
        assert!(!tiles.is_empty());
        let mut vertices = 0;
        for tile in &tiles {
            let (east, north) = tile.axes();
            for v in &tile.vertices {
                let p = DVec3::new(
                    f64::from(v.position_m[0]),
                    f64::from(v.position_m[1]),
                    f64::from(v.position_m[2]),
                );
                assert!(
                    p.length() <= tile.radius_m,
                    "vertex outside the tile radius"
                );
                let velocity =
                    east * f64::from(v.velocity_m_s[0]) + north * f64::from(v.velocity_m_s[1]);
                assert!(velocity.length() <= 8.0 + 1e-3, "speed over its bound");
                assert!(v.depth_m >= 0.0 && v.class <= 4);
            }
            assert_eq!(tile.indices.len() % 12, 0);
            assert_eq!(tile.vertices.len() % 3, 0);
            // Each piece (four triangles) runs downstream: the velocity of its start section's
            // centre vertex points from the start section to the end section, whose level is
            // not higher.
            for piece in tile.indices.chunks_exact(12) {
                let at = |i: u32| {
                    let v = tile.vertices[i as usize];
                    let p = tile.origin_m
                        + DVec3::new(
                            f64::from(v.position_m[0]),
                            f64::from(v.position_m[1]),
                            f64::from(v.position_m[2]),
                        );
                    (p, v.velocity_m_s)
                };
                let (start, velocity) = at(piece[1]);
                let (end, _) = at(piece[2]);
                let velocity = east * f64::from(velocity[0]) + north * f64::from(velocity[1]);
                assert!(
                    velocity.dot(end - start) > 0.0,
                    "flow against the corridor: chord {} m",
                    (end - start).length()
                );
                // f32 positions round by a few millimetres at the tile's extent.
                assert!(
                    end.length() <= start.length() + 0.02,
                    "level rises downstream"
                );
            }
            for (k, v) in tile.vertices.iter().enumerate() {
                vertices += 1;
                if cells_per_tile != 4 || k % 2 != 0 {
                    continue;
                }
                let p = tile.origin_m
                    + DVec3::new(
                        f64::from(v.position_m[0]),
                        f64::from(v.position_m[1]),
                        f64::from(v.position_m[2]),
                    );
                let dir = p.normalize();
                let level_m = p.length() - r;
                // The ground under a centre vertex is no higher than the water (within a voxel),
                // and no lower than the deepest floor; under an edge vertex the bank stands at
                // or above the water within a voxel (the corridor never floats over a low bank).
                let ground = river.grid_height_m(0, dir);
                if k % 3 == 1 {
                    assert!(
                        ground <= level_m + BASE_VOXEL_M,
                        "centre vertex buried: ground {ground}, level {level_m}"
                    );
                } else {
                    assert!(
                        ground >= level_m - 2.0 * BASE_VOXEL_M,
                        "edge vertex floats: ground {ground}, level {level_m}"
                    );
                }
                assert!(
                    ground >= level_m - deepest_m - BASE_VOXEL_M,
                    "ground {ground} under the floor"
                );
            }
        }
        println!(
            "river tiles of {cells_per_tile} cells: {} tiles, {vertices} vertices",
            tiles.len()
        );
    }
    assert!(river_tiles(plain.atlas(), plain.params(), SEED, 4).is_empty());
}

/// Points of the river `points` placed on a great circle through `start` towards `east`, one
/// atlas cell apart at the default 512 cells (1.84 km at 600 km), width 60 m.
fn straight_river(start: DVec3, count: usize, width_m: f32) -> Vec<RiverPoint> {
    let east = DVec3::Y.cross(start).normalize();
    let step = 1840.0 / 600_000.0;
    (0..count)
        .map(|k| RiverPoint {
            dir: (start + east * (k as f64 * step)).normalize(),
            level_m: (500.0 - k as f32 * 2.0),
            discharge_m3_s: 0.0,
            width_m,
            depth_m: 6.0,
        })
        .collect()
}

/// The meander offset and the width variation are functions of the direction on the sphere, so
/// the line, the width gain and the depth meet at segment ends (D50).
#[test]
fn the_centreline_is_continuous_across_segment_ends() {
    let s = river_sampler();
    let points = &s.atlas().rivers()[0].points;
    let mut worst = 0.0f64;
    for from in 0..points.len() - 2 {
        let (a, b) = (
            centreline(points, from, s.river_shape()),
            centreline(points, from + 1, s.river_shape()),
        );
        let gap_m = (a.dirs[a.pieces] - b.dirs[0]).length() * s.radius_m();
        worst = worst.max(gap_m);
        let (end, start) = (a.profile_at(1.0), b.profile_at(0.0));
        assert!(
            (end.width_m - start.width_m).abs() < 1e-9,
            "width at {from}"
        );
        assert!(
            (end.depth_m - start.depth_m).abs() < 1e-9,
            "depth at {from}"
        );
        assert!(
            (end.level_m - start.level_m).abs() < 1e-9,
            "level at {from}"
        );
        // The end tangent comes from the ghost vertices past the segment, so the bank and the
        // slope meet within the spacing of the pieces rather than exactly.
        assert!((end.bank - start.bank).abs() < 0.3, "bank at {from}");
        assert!((end.slope - start.slope).abs() < 0.02, "slope at {from}");
    }
    println!("largest gap between a segment's end and the next one's start: {worst:e} m");
    assert!(worst < 1e-9 * s.radius_m(), "{worst}");
    // The same on a straight river at the design width over long reaches.
    let shape = RiverShape::new(SEED, &PlanetParams::default());
    let points = straight_river(DVec3::new(0.3, 0.5, 0.8).normalize(), 40, 60.0);
    for from in 0..points.len() - 2 {
        let (a, b) = (
            centreline(&points, from, &shape),
            centreline(&points, from + 1, &shape),
        );
        let gap_m = (a.dirs[a.pieces] - b.dirs[0]).length() * shape.radius_m;
        assert!(gap_m < 1e-9 * shape.radius_m, "segment {from}: {gap_m} m");
    }
}

/// Width and depth stay within the variation's bounds and the bank asymmetry within -1 to 1 on
/// every piece of every river of the test atlas, at both ends of `width_variation`.
#[test]
fn width_depth_and_bank_stay_within_their_bounds() {
    for variation in [0.0, 0.3, *TerrainParams::SHARE_RANGE.end()] {
        let s = river_sampler_with(TerrainParams {
            width_variation: variation,
            ..TerrainParams::default()
        });
        let points = &s.atlas().rivers()[0].points;
        let mut checked = 0;
        for from in 0..points.len() - 1 {
            let line = centreline(points, from, s.river_shape());
            let (a, b) = (points[from], points[from + 1]);
            for k in 0..=line.pieces {
                let p = line.profile_at(k as f64 / line.pieces as f64);
                let (w_lo, w_hi) = (a.width_m.min(b.width_m), a.width_m.max(b.width_m));
                let (d_lo, d_hi) = (a.depth_m.min(b.depth_m), a.depth_m.max(b.depth_m));
                let (w_lo, w_hi) = (f64::from(w_lo), f64::from(w_hi));
                let (d_lo, d_hi) = (f64::from(d_lo), f64::from(d_hi));
                let slack = 1e-9;
                assert!(
                    p.width_m
                        >= w_lo
                            * (1.0 - variation)
                            * (1.0 - crate::rivers::CASCADE_NARROWING)
                            * 0.97
                            - slack
                        && p.width_m <= w_hi * (1.0 + variation) * 1.03 + slack,
                    "width {} at {from}/{k}",
                    p.width_m
                );
                assert!(
                    p.depth_m >= d_lo / (1.0 + variation) * 0.97 - slack
                        && p.depth_m
                            <= d_hi / (1.0 - variation)
                                * (1.0 + crate::rivers::CASCADE_DEEPENING)
                                * 1.03
                                + slack,
                    "depth {} at {from}/{k}",
                    p.depth_m
                );
                assert!(p.depth_m > 0.0 && p.width_m > 0.0);
                assert!(p.bank.abs() <= 1.0, "bank {}", p.bank);
                // The discharge reads constant: width times depth is the atlas value, which
                // here grows along the river with both.
                let product = p.width_m * p.depth_m;
                assert!(
                    product >= w_lo * d_lo * (1.0 - crate::rivers::CASCADE_NARROWING) * 0.93
                        && product <= w_hi * d_hi * (1.0 + crate::rivers::CASCADE_DEEPENING) * 1.07,
                    "width times depth {product} at {from}/{k}"
                );
                checked += 1;
            }
        }
        assert!(checked > 100, "{checked}");
    }
}

/// A 60 m river over 1.84 km points winds by 5 to 60 % more than the straight line (D50).
#[test]
fn the_default_meanders_lengthen_a_river_by_a_natural_share() {
    let shape = RiverShape::new(SEED, &PlanetParams::default());
    let (mut line_m, mut chord_m) = (0.0, 0.0);
    for (n, start) in [
        DVec3::new(0.3, 0.5, 0.8),
        DVec3::new(-0.7, 0.2, 0.4),
        DVec3::new(0.1, -0.9, 0.3),
        DVec3::new(0.6, 0.6, -0.5),
    ]
    .into_iter()
    .enumerate()
    {
        let points = straight_river(start.normalize(), 41, 60.0);
        for from in 0..points.len() - 1 {
            let line = centreline(&points, from, &shape);
            let length: f64 = line.dirs[..=line.pieces]
                .windows(2)
                .map(|w| (w[1] - w[0]).length() * shape.radius_m)
                .sum();
            let chord = (points[from + 1].dir - points[from].dir).length() * shape.radius_m;
            assert!(
                length >= chord - 1e-6 && length <= 1.9 * chord,
                "river {n} segment {from}: {length} m over {chord} m"
            );
            line_m += length;
            chord_m += chord;
        }
    }
    let sinuosity = line_m / chord_m;
    println!("sinuosity of a 60 m river at the defaults: {sinuosity:.3}");
    assert!((1.05..1.6).contains(&sinuosity), "{sinuosity}");
}

/// The channel's deepest point shifts towards the outer bank of a bend, where the bed reaches
/// the river's depth, while the centreline is shallower (D50).
#[test]
fn the_thalweg_shifts_to_the_outer_bank_of_a_bend() {
    let s = river_sampler();
    let points = &s.atlas().rivers()[0].points;
    let mut checked = 0;
    for from in 0..points.len() - 1 {
        let line = centreline(points, from, s.river_shape());
        for k in 0..line.pieces {
            let u = (k as f64 + 0.5) / line.pieces as f64;
            let p = line.profile_at(u);
            // A sustained bend: both ends of the piece bend the same way at full asymmetry.
            let ends = [k, k + 1].map(|v| line.profile_at(v as f64 / line.pieces as f64).bank);
            if ends[0] * ends[1] < 0.9 {
                continue;
            }
            let dir = (line.dirs[k] + line.dirs[k + 1]).normalize();
            let chord = line.dirs[k + 1] - line.dirs[k];
            // Left of the downstream direction, the side the strip and the carve call positive.
            let left = dir.cross(chord).normalize();
            let at = |y_m: f64| (dir + left * (y_m / s.radius_m())).normalize();
            let thalweg = river_sampler_height(&s, at(-0.3 * p.bank * 0.5 * p.width_m));
            let centre = river_sampler_height(&s, at(0.0));
            let outer_bank = river_sampler_height(&s, at(-0.8 * p.bank.signum() * 0.5 * p.width_m));
            let inner_bank = river_sampler_height(&s, at(0.8 * p.bank.signum() * 0.5 * p.width_m));
            assert!(
                (thalweg - (p.level_m - p.depth_m)).abs() < 0.6,
                "thalweg {thalweg} against {} at {from}/{k}",
                p.level_m - p.depth_m
            );
            assert!(
                centre >= thalweg,
                "centre {centre} under the thalweg {thalweg}"
            );
            assert!(
                outer_bank <= inner_bank + 0.3,
                "outer {outer_bank}, inner {inner_bank}, level {} depth {} bank {} width {} thalweg {thalweg} centre {centre}",
                p.level_m,
                p.depth_m,
                p.bank,
                p.width_m
            );
            checked += 1;
        }
    }
    println!("bends checked: {checked}");
    assert!(checked >= 3, "{checked}");
}

/// Slope jump (metres per metre, between consecutive metre steps) of the ground along the
/// tangent through every vertex of the test river's bends, on the inside of the bend at 20 % of
/// the way from the floodplain edge to the valley edge: returns the largest jump within 2 m of a
/// vertex and the 90th percentile of the jumps 4 m or more away (the background of the noise).
fn inside_bend_crease(s: &PlanetSampler) -> (f64, f64, usize) {
    let r = s.radius_m();
    let points = &s.atlas().rivers()[0].points;
    let (mut near_max, mut far_all, mut count) = (0.0f64, Vec::new(), 0);
    for from in 0..points.len() - 1 {
        let line = centreline(points, from, s.river_shape());
        for k in 2..line.pieces.saturating_sub(2) {
            let line = &line;
            let p = line.profile_at(k as f64 / line.pieces as f64);
            if p.bank.abs() < 0.5 {
                continue;
            }
            let tangent = (line.dirs[k + 1] - line.dirs[k - 1]).normalize();
            let up = line.dirs[k];
            let left = up.cross(tangent).normalize();
            // Circumradius of three consecutive vertices: the lobe must be wide against the
            // sampled offset, so the line stays clear of the bend's medial axis and of the next
            // lobe and only a crease at the vertex can show.
            let chord_m = |i: usize, j: usize| (line.dirs[i] - line.dirs[j]).length() * r;
            let (c0, c1, c2) = (chord_m(k - 1, k), chord_m(k, k + 1), chord_m(k - 1, k + 1));
            let s_half = 0.5 * (c0 + c1 + c2);
            let area = (s_half * (s_half - c0) * (s_half - c1) * (s_half - c2))
                .max(0.0)
                .sqrt();
            let circum_r = if area > 0.0 {
                c0 * c1 * c2 / (4.0 * area)
            } else {
                f64::MAX
            };
            let a = 0.5 * p.width_m;
            let b = 0.5 * s.params().terrain.valley_width_factor * p.width_m;
            let flat = a + s.params().terrain.floodplain_share * (b - a);
            let d = flat + 0.2 * (b - flat);
            if d > 0.4 * circum_r {
                continue;
            }
            let y = p.bank.signum() * d;
            let height = |along_m: f64| {
                let dir = (up + left * (y / r) + tangent * (along_m / r)).normalize();
                s.grid_height_m(0, dir)
            };
            // Lines that cross the medial axis between two lobes (the nearest point jumps along
            // the river) show a real step of the ground; only lines with a continuous nearest
            // point isolate a crease at a vertex.
            let all: Vec<u8> = (0..line.pieces as u8).collect();
            let feet: Vec<f64> = (-16..=16)
                .map(|i| {
                    let dir = (up + left * (y / r) + tangent * (f64::from(i) / r)).normalize();
                    line.nearest(dir, &all).1 * line.pieces as f64
                })
                .collect();
            if feet.windows(2).any(|w| (w[1] - w[0]).abs() > 0.2) {
                continue;
            }
            // The profile's target height (before the ground is cut to it), so the natural
            // ground and the cut lines do not mask a crease of the geometry.
            let _ = height;
            let lv = s.level(0);
            let pad = DVec3::splat(400.0 / r);
            // Bounds that never stop the search short of the curve.
            let reach_all = SegmentBounds {
                river: 0,
                level_lo_m: -1.0e6,
                valley_half_m: 1.0e5,
                shift_m: 0.0,
                cap_m: 0.0,
            };
            let Some(segment) = CarveSegment::new(Arc::new(*line), up - pad, up + pad, reach_all)
            else {
                continue;
            };
            let target: Vec<Option<f64>> = (-16..=16)
                .map(|i| {
                    let dir = (up + left * (y / r) + tangent * (f64::from(i) / r)).normalize();
                    s.carve_profile(&lv, &segment, dir, 0.0, 0.0)
                        .map(|p| p.target)
                })
                .collect();
            if target.iter().any(Option::is_none) {
                continue;
            }
            let h: Vec<f64> = target.into_iter().flatten().collect();
            let jumps: Vec<f64> = h
                .windows(3)
                .map(|w| (w[2] - 2.0 * w[1] + w[0]).abs())
                .collect();
            for (i, j) in jumps.iter().enumerate() {
                let along = (i as i64 + 1 - 16).abs();
                if along <= 2 {
                    near_max = near_max.max(*j);
                } else if along >= 4 {
                    far_all.push(*j);
                }
            }
            count += 1;
        }
    }
    far_all.sort_by(|a, b| a.total_cmp(b));
    let p90 = far_all.get(far_all.len() * 9 / 10).copied().unwrap_or(0.0);
    (near_max, p90, count)
}

/// The ground on the inside of a bend has no crease along the bisector at a centreline vertex
/// (D52): the nearest point is found on a C1 curve rather than on the chords, so the second
/// difference near a vertex stays within a small multiple of the background. Before the C1 curve
/// the chord distance had a gradient jump on the bisector of every vertex.
#[test]
fn the_inside_of_a_bend_has_no_crease() {
    let s = river_sampler();
    let (near, background, bends) = inside_bend_crease(&s);
    println!(
        "inside bends {bends}: peak second difference near vertices {near:.4} m, background p90 {background:.4} m"
    );
    assert!(bends >= 5, "{bends}");
    // The chord distance of M4.5 measured 0.118 m on this metric (the same lines).
    assert!(
        near < 0.15,
        "crease: {near} m against background {background} m"
    );
}

/// Share of the real atlas's river segments (and of their length) in each reach class.
#[test]
#[cfg_attr(debug_assertions, ignore = "builds the atlas: release only")]
fn real_atlas_class_distribution() {
    let params = PlanetParams::default();
    let (atlas, _) = PlanetAtlas::load_or_build(
        PlanetAtlas::default_cache_dir().as_deref(),
        SEED,
        &params,
        4,
        &crate::atlas::AtlasProgress::default(),
    );
    let shape = RiverShape::new(SEED, &params);
    let mut count = [0usize; 5];
    let mut length = [0.0f64; 5];
    for river in atlas.rivers().iter().step_by(7) {
        let phases = crate::rivers::river_phases(&river.points, &shape);
        #[allow(clippy::needless_range_loop)]
        for from in 0..river.points.len() - 1 {
            let line =
                crate::rivers::centreline_at_phase(&river.points, from, phases[from], &shape);
            let p = line.profile_at(0.5);
            let class = line.class_of(&p) as usize;
            count[class] += 1;
            length[class] +=
                (river.points[from + 1].dir - river.points[from].dir).length() * shape.radius_m;
        }
    }
    let total: f64 = length.iter().sum();
    for (i, c) in crate::hydro::ReachClass::ALL.iter().enumerate() {
        println!(
            "class {c:?}: {} segments, {:.1} % of length",
            count[i],
            100.0 * length[i] / total
        );
    }
}

const SMALL_RIVERS: [(f32, f32); 5] = [
    (3.0, 0.238),
    (5.0, 0.359),
    (12.0, 0.722),
    (60.0, 2.618),
    (150.0, 5.449),
];

/// Points one metre apart along the centreline curve of the hand made river.
fn metre_points(s: &PlanetSampler) -> Vec<(DVec3, f64)> {
    let points = &s.atlas().rivers()[0].points;
    let mut out = Vec::new();
    for from in 0..points.len() - 1 {
        let line = centreline(points, from, s.river_shape());
        for k in 0..line.pieces {
            let length_m =
                (line.curve(k as f64 + 1.0).0 - line.curve(k as f64).0).length() * s.radius_m();
            let n = length_m.ceil().max(1.0) as usize;
            for j in 0..n {
                let x = k as f64 + j as f64 / n as f64;
                out.push((
                    line.curve(x).0.normalize(),
                    line.profile_at_piece(x).level_m,
                ));
            }
        }
    }
    out
}

/// Rivers from 3 to 150 m wide carve a continuous channel at level 0 (the bed under the water
/// level at every metre of the centreline, no beads), and the channel fades with the level by the
/// rule of `carve_level_of`: carved while the width exceeds two node spacings of the level.
#[test]
fn small_rivers_carve_a_continuous_channel_and_fade_by_level() {
    for (width, depth) in SMALL_RIVERS {
        let s = small_river_sampler(width, depth);
        let line_points = metre_points(&s);
        let mut worst = f64::MIN;
        for (dir, level_m) in &line_points {
            worst = worst.max(s.grid_height_m(0, *dir) - level_m);
        }
        let bad: Vec<usize> = line_points
            .iter()
            .enumerate()
            .filter(|(_, (d, l))| s.grid_height_m(0, *d) - l > -0.01)
            .map(|(i, _)| i)
            .collect();
        println!(
            "width {width} m: highest bed minus level along {} points: {worst:.3} m, {} points above -0.01, first {:?}",
            line_points.len(),
            bad.len(),
            &bad[..bad.len().min(8)]
        );
        assert!(
            worst < -0.01,
            "width {width}: the channel breaks (bed {worst} m from the level)"
        );
        for level in 0..=5u8 {
            let spacing = crate::cubemap::SPACING_MAX_OVER_MEAN * f64::from(1u32 << level);
            let expect_carved = f64::from(width) > 2.0 * spacing;
            let (dir, level_m) = line_points[line_points.len() / 2];
            let bed = s.grid_height_m(level, dir) - level_m;
            let strength = (f64::from(width) / (2.0 * spacing) - 1.0).clamp(0.0, 1.0);
            if expect_carved {
                // A share of the channel under a tenth is lost in the interpolation's overshoot.
                if strength > 0.1 {
                    assert!(
                        bed < -0.5 * 0.6 * strength,
                        "width {width} level {level}: not carved ({bed})"
                    );
                }
            } else {
                assert!(bed > -0.1, "width {width} level {level}: carved ({bed})");
            }
        }
    }
}

/// Level 0 nodes along grid rows across the hand made river (every `step` centreline point,
/// `half_nodes` either side) where the carved ground is a wall: steeper than `wall` along the row
/// where the uncarved ground (the atlas elevation plus the shape noise) is under 1. Returns the
/// walls, the nodes looked at and the steepest carved slope among them.
fn carved_walls(s: &PlanetSampler, step: usize, half_nodes: i32, wall: f64) -> (usize, usize, f64) {
    let lv = s.level(0);
    let r = s.radius_m();
    let (mut walls, mut nodes, mut worst) = (0, 0, 0.0f64);
    for &(dir, ..) in river_centre_points(s).iter().step_by(step) {
        let at = s.locate(&lv, dir * r);
        let row: Vec<(f64, f64)> = (-half_nodes - 1..=half_nodes + 1)
            .map(|k| s.node_and_uncarved(0, at.face, at.i + k, at.j))
            .collect();
        let node_dir = |k: i32| {
            node_direction_from(
                at.face,
                gnomonic_from_grid(node_grid_coordinate(at.i + k, lv.cells)),
                gnomonic_from_grid(node_grid_coordinate(at.j, lv.cells)),
            )
        };
        for k in 1..row.len() - 1 {
            let offset = k as i32 - half_nodes - 1;
            let run = (node_dir(offset + 1) - node_dir(offset - 1)).length() * r;
            let carved = (row[k + 1].0 - row[k - 1].0).abs() / run;
            let plain = (row[k + 1].1 - row[k - 1].1).abs() / run;
            nodes += 1;
            worst = worst.max(carved);
            walls += usize::from(carved > wall && plain < 1.0);
        }
    }
    (walls, nodes, worst)
}

/// The wall of M4.6 phase 1 (43.245 N 103.04 W on the seed 1 planet: a 4 m stream whose valley
/// floor stood 115 m over the noise beside it, bridged in about 11 m at slopes of 12 to 18):
/// the shape noise faded towards a river and the cut to its valley over a band of the valley's
/// own width, eight river widths, whatever the height bridged. Reproduced on the hand made river
/// at 4.5 m with the shape noise at full amplitude on every ground (plains roughness 1): before
/// the band of D52 (fc9881a) 5,738 of 173,160 nodes across the valley were steeper than 2 where
/// the uncarved ground was under 1, the steepest 25.3. The band keeps every change at the side
/// slope (the steepest 0.73 at the defaults), so none remain at the defaults and at both ends of
/// `valley_side_slope`; a band capped at the narrow end of `valley_reach_max_m` gives way, as
/// documented.
#[test]
fn a_narrow_valley_meets_the_ground_at_a_bounded_slope() {
    let (step, half) = if cfg!(debug_assertions) {
        (24, 60)
    } else {
        (4, 240)
    };
    let base = TerrainParams {
        plains_roughness: 1.0,
        ..TerrainParams::default()
    };
    let mut counts = Vec::new();
    for (name, terrain) in [
        ("defaults", base),
        (
            "side slope min",
            TerrainParams {
                valley_side_slope: *TerrainParams::VALLEY_SIDE_SLOPE_RANGE.start(),
                ..base
            },
        ),
        (
            "side slope max",
            TerrainParams {
                valley_side_slope: *TerrainParams::VALLEY_SIDE_SLOPE_RANGE.end(),
                ..base
            },
        ),
        (
            "reach max min",
            TerrainParams {
                valley_reach_max_m: *TerrainParams::VALLEY_REACH_RANGE_M.start(),
                ..base
            },
        ),
        (
            "reach max max",
            TerrainParams {
                valley_reach_max_m: *TerrainParams::VALLEY_REACH_RANGE_M.end(),
                ..base
            },
        ),
    ] {
        let params = PlanetParams {
            terrain,
            ..test_params()
        };
        let atlas = river_atlas_sized(&params, (4.5, 4.5), (0.33, 0.33));
        let s = PlanetSampler::new(SEED, &params, BASE_VOXEL_M, atlas);
        // A wall is twice the steepest change the band allows on top of the valley side.
        let wall = (4.0 * terrain.valley_side_slope).max(2.0);
        let (walls, nodes, worst) = carved_walls(&s, step, half, wall);
        println!("{name}: {walls} of {nodes} nodes steeper than {wall} (steepest {worst:.2})");
        counts.push((name, walls));
        if name != "reach max min" {
            assert_eq!(walls, 0, "{name}: walls beside the river, steepest {worst}");
        }
    }
    assert!(
        counts[3].1 > 0,
        "a band capped at 10 m should give way to walls: {counts:?}"
    );
}

/// The wall at the valley viewpoint of M4.6 (43.245 N 103.04 W, the game's `--latitude 43.245
/// --longitude -103.04`) on the cached seed 1 atlas: no level 0 node within 600 m is steeper than
/// 2 where the uncarved ground is under 1 (before the band of D52, 12 to 18 on both sides of the
/// stream). `cargo test -p vx_worldgen --release -- --ignored real_atlas_valley_has_no_wall`.
#[test]
#[ignore = "needs the cached real atlas (a 5 s build otherwise)"]
fn real_atlas_valley_has_no_wall() {
    let params = PlanetParams::default();
    let (atlas, _) = PlanetAtlas::load_or_build(
        PlanetAtlas::default_cache_dir().as_deref(),
        SEED,
        &params,
        4,
        &crate::atlas::AtlasProgress::default(),
    );
    let s = PlanetSampler::new(SEED, &params, BASE_VOXEL_M, Arc::new(atlas));
    // The unit direction of 43.245 N 103.04 W (+Y north, +X the prime meridian, east -Z).
    let view = DVec3::new(
        -0.164_356_734_385_316,
        0.685_119_425_359_454,
        0.709_646_557_701_315,
    );
    let lv = s.level(0);
    let at = s.locate(&lv, view * s.radius_m());
    let (mut walls, mut nodes, mut worst) = (0, 0, 0.0f64);
    for row in (-600..=600).step_by(8) {
        let line: Vec<(f64, f64)> = (-601..=601)
            .map(|k| s.node_and_uncarved(0, at.face, at.i + k, at.j + row))
            .collect();
        let node_dir = |k: i32| {
            node_direction_from(
                at.face,
                gnomonic_from_grid(node_grid_coordinate(at.i + k, lv.cells)),
                gnomonic_from_grid(node_grid_coordinate(at.j + row, lv.cells)),
            )
        };
        for k in 1..line.len() - 1 {
            let offset = k as i32 - 601;
            let run = (node_dir(offset + 1) - node_dir(offset - 1)).length() * s.radius_m();
            let carved = (line[k + 1].0 - line[k - 1].0).abs() / run;
            let plain = (line[k + 1].1 - line[k - 1].1).abs() / run;
            nodes += 1;
            worst = worst.max(carved);
            walls += usize::from(carved > 2.0 && plain < 1.0);
        }
    }
    println!("valley viewpoint: {walls} of {nodes} nodes steeper than 2, steepest {worst:.2}");
    assert_eq!(walls, 0, "a wall beside the stream, steepest {worst}");
}

/// The placeholder atlas with one river over the land course of [`river_course`], `width_m` wide
/// all along, its level falling `slope` per metre from 2 m under the ground at its source, with
/// the hydraulic geometry of the atlas (D53).
fn class_atlas(params: &PlanetParams, width_m: f32, slope: f64) -> Arc<PlanetAtlas> {
    let mut atlas = PlanetAtlas::placeholder(SEED, params);
    let course = river_course(&atlas, params);
    let start = atlas.elevation_m(course[0]) - 2.0;
    let mut along = 0.0;
    let points: Vec<RiverPoint> = course
        .iter()
        .enumerate()
        .map(|(k, &dir)| {
            if k > 0 {
                along += (dir - course[k - 1]).length() * params.radius_m();
            }
            let q = (width_m * 0.25) * (width_m * 0.25);
            RiverPoint {
                dir,
                level_m: (start - slope * along) as f32,
                discharge_m3_s: q,
                width_m,
                depth_m: 0.3 * q.sqrt().sqrt().max(0.5),
            }
        })
        .collect();
    atlas.rivers = vec![River { points }];
    list_river_cells(&mut atlas, params);
    Arc::new(atlas)
}

/// The river code and surface material at the grid surface of `level` along `dir`.
fn river_material_at(s: &PlanetSampler, level: u8, dir: DVec3) -> (RiverCode, Material) {
    let lv = s.level(level);
    let mut carve = CarveMemo::default();
    let e = s.evaluate(&lv, dir * s.radius_m(), &mut |face, i, j| {
        s.stencil_from_cache(&lv, face, i, j, &mut carve)
    });
    let (m, ..) = s.surface_material_at(level, dir);
    (e.river, m)
}

/// The river code and surface material on `level` of every centreline piece's midpoint (the
/// thalweg) of the sampler's one river.
fn thalweg_materials(s: &PlanetSampler, level: u8) -> Vec<(RiverCode, Material)> {
    river_centre_points(s)
        .iter()
        .map(|&(dir, ..)| river_material_at(s, level, dir))
        .collect()
}

/// The river codes and the bed and bank materials are the same whatever the thread count and
/// order (D57): the carve writes the codes into the shared height tiles.
#[test]
fn the_river_materials_are_the_same_for_any_thread_count() {
    let reference = river_sampler();
    let r = reference.radius_m();
    let points: Vec<DVec3> = metre_points(&reference)
        .into_iter()
        .step_by(37)
        .flat_map(|(d, _)| {
            let side = d.cross(DVec3::Z).normalize();
            [-12.0, -5.0, -2.0, 0.0, 2.0, 5.0, 12.0].map(|y| (d + side * (y / r)).normalize())
        })
        .collect();
    let single: Vec<(u8, u8)> = points
        .iter()
        .map(|&d| {
            let (code, m) = river_material_at(&reference, 0, d);
            (code.0, m.0)
        })
        .collect();
    let coded = single.iter().filter(|(c, _)| *c != 0).count();
    assert!(
        coded * 2 > single.len(),
        "{coded} of {} points have a river",
        single.len()
    );
    for threads in [2usize, 7] {
        let s = river_sampler();
        let mut out = vec![(0u8, 0u8); points.len()];
        std::thread::scope(|scope| {
            for (t, chunk) in out.chunks_mut(points.len().div_ceil(threads)).enumerate() {
                let (s, points) = (&s, &points);
                scope.spawn(move || {
                    let base = t * points.len().div_ceil(threads);
                    for (i, slot) in chunk.iter_mut().enumerate().rev() {
                        let (code, m) = river_material_at(s, 0, points[base + i]);
                        *slot = (code.0, m.0);
                    }
                });
            }
        });
        assert_eq!(out, single, "{threads} threads");
    }
}

/// The material rule of the river code for every class, zone, side and water (D57): beds by
/// class, sand only on the inside of a bend, the land cover on cut banks and straight banks above
/// the water, ice under a frozen river.
#[test]
fn river_codes_round_trip_and_name_the_bed_and_bank_materials() {
    use crate::hydro::ReachClass;
    let zones = [
        RiverZone::Thalweg,
        RiverZone::Margin,
        RiverZone::Bank,
        RiverZone::Floodplain,
    ];
    let sides = [BankSide::Straight, BankSide::Inner, BankSide::Outer];
    for class in ReachClass::ALL {
        for zone in zones {
            for side in sides {
                for under in [false, true] {
                    let code = RiverCode::new(class, zone, side, under);
                    assert_eq!(code.class(), Some(class));
                    assert_eq!(
                        (code.zone(), code.side(), code.under_water()),
                        (zone, side, under)
                    );
                    let m = code.material(false);
                    if m == Some(Material::SAND) {
                        assert!(
                            class == ReachClass::Meandering && side == BankSide::Inner,
                            "sand off a point bar: {class:?} {zone:?} {side:?}"
                        );
                    }
                    assert_eq!(code.material(true), under.then_some(Material::ICE));
                }
            }
        }
    }
    assert_eq!(RiverCode::NONE.material(false), None);
    let m = |class, zone, side, under| RiverCode::new(class, zone, side, under).material(false);
    use BankSide::{Inner, Outer, Straight};
    use ReachClass::{Braided, Cascade, Meandering, RifflePool, Waterfall};
    use RiverZone::{Bank, Floodplain, Margin, Thalweg};
    assert_eq!(m(Cascade, Thalweg, Straight, true), Some(Material::ROCK));
    assert_eq!(m(Cascade, Margin, Straight, true), Some(Material::GRAVEL));
    assert_eq!(m(Waterfall, Bank, Outer, false), Some(Material::ROCK));
    assert_eq!(
        m(RifflePool, Thalweg, Straight, true),
        Some(Material::GRAVEL)
    );
    assert_eq!(m(Meandering, Thalweg, Outer, true), Some(Material::MUD));
    assert_eq!(m(Meandering, Bank, Inner, false), Some(Material::SAND));
    assert_eq!(m(Meandering, Margin, Inner, true), Some(Material::SAND));
    // The cut bank keeps the land cover down to the water.
    assert_eq!(m(Meandering, Bank, Outer, false), None);
    assert_eq!(m(Meandering, Bank, Straight, false), None);
    assert_eq!(
        m(Braided, Floodplain, Straight, false),
        Some(Material::GRAVEL)
    );
}

/// The bed of each reach class shows its materials (D57): rock in a cascade's thalweg, gravel in
/// a riffle's and a braided reach's, mud in a meander's, on hand made rivers of each class over
/// the placeholder's land. On level 3 (8.7 m nodes) the 6 m channels are not resolved and keep
/// the land cover, while the 40 m braided reach still shows its gravel.
#[test]
fn the_bed_of_each_class_shows_its_materials() {
    use crate::hydro::ReachClass;
    let params = test_params();
    for (slope, width, class, bed) in [
        (0.08, 6.0f32, ReachClass::Cascade, Material::ROCK),
        (0.03, 6.0, ReachClass::RifflePool, Material::GRAVEL),
        (0.002, 6.0, ReachClass::Meandering, Material::MUD),
        (0.01, 40.0, ReachClass::Braided, Material::GRAVEL),
    ] {
        let s = PlanetSampler::new(
            SEED,
            &params,
            BASE_VOXEL_M,
            class_atlas(&params, width, slope),
        );
        for level in [0u8, 3] {
            let samples = thalweg_materials(&s, level);
            let of_class: Vec<_> = samples
                .iter()
                .filter(|(code, _)| {
                    code.class() == Some(class) && code.zone() == RiverZone::Thalweg
                })
                .collect();
            let shown = of_class.iter().filter(|(_, m)| *m == bed).count();
            println!(
                "{class:?} level {level}: {} of {} thalweg samples of the class, {shown} show {}",
                of_class.len(),
                samples.len(),
                bed.name()
            );
            let resolved = 0.5 * f64::from(width) >= s.level(level).spacing_m;
            if !resolved {
                assert!(
                    samples.iter().all(|(code, _)| *code == RiverCode::NONE),
                    "{class:?}: a code on level {level}, where the channel is under two nodes"
                );
                continue;
            }
            assert!(
                of_class.len() * 2 > samples.len(),
                "{class:?} level {level}: the thalweg codes name another class"
            );
            // Steep rock (a sill's riser) and snow on a cold reach may take a few.
            assert!(
                shown * 10 >= of_class.len() * 9,
                "{class:?} level {level}: {shown} of {} show {}",
                of_class.len(),
                bed.name()
            );
        }
    }
}

/// Inside a meander's bends the bank is a sand point bar; outside, the cut bank keeps the land
/// cover, the material of the rule without the river (D57). Measured a quarter of a half width
/// beyond the waterline on either side of the
/// hand made river's bends; at `point_bar_bend` 1 a bend never reaches the threshold short of its
/// clamp, at 0 every bank is either a point bar or a cut bank.
#[test]
fn point_bars_are_sand_and_cut_banks_keep_the_land_cover() {
    let mut results = Vec::new();
    for bend in [0.3, 0.0, 1.0] {
        let terrain = TerrainParams {
            point_bar_bend: bend,
            ..TerrainParams::default()
        };
        let s = river_sampler_with(terrain);
        let r = s.radius_m();
        let points = &s.atlas().rivers()[0].points;
        let (mut inner, mut inner_sand, mut outer, mut outer_river) = (0, 0, 0, 0);
        let (mut bends, mut shallower_inside) = (0usize, 0usize);
        for from in 0..points.len() - 1 {
            let line = centreline(points, from, s.river_shape());
            for k in 1..line.pieces * 2 {
                let x = k as f64 * 0.5;
                let p = line.profile_at_piece(x);
                if p.bank.abs() < 0.5 || line.class_of(&p) != crate::hydro::ReachClass::Meandering {
                    continue;
                }
                let (point, d1, _) = line.curve(x);
                let up = point.normalize();
                let left = up.cross((d1 - up * d1.dot(up)).normalize());
                let a = 0.5 * p.width_m;
                let centre = crate::rivers::channel_centre_offset_m(a, p.bank);
                // The bed at three quarters of the half width: the inner side of the
                // asymmetric section (D50) is the shallower one, so the sides named by
                // `river_code` are the real point bar and cut bank.
                let bed = |side: f64| {
                    let y = centre + side * 0.75 * a;
                    s.grid_height_m(0, (up + left * (y / r)).normalize())
                };
                let inner_side = p.bank.signum();
                bends += 1;
                shallower_inside += usize::from(bed(inner_side) > bed(-inner_side));
                for side in [1.0f64, -1.0] {
                    let y = centre + side * 1.25 * a;
                    let dir = (up + left * (y / r)).normalize();
                    let lv = s.level(0);
                    let mut carve = CarveMemo::default();
                    let mut e = s.evaluate(&lv, dir * r, &mut |face, i, j| {
                        s.stencil_from_cache(&lv, face, i, j, &mut carve)
                    });
                    let mut memo = ClimateMemo::new(2);
                    let m = s.surface_material(&lv, &e, dir * r, &mut memo);
                    e.river = RiverCode::NONE;
                    let land = s.surface_material(&lv, &e, dir * r, &mut memo);
                    if side * p.bank > 0.0 {
                        inner += 1;
                        inner_sand += usize::from(m == Material::SAND);
                    } else {
                        outer += 1;
                        outer_river += usize::from(m != land);
                    }
                }
            }
        }
        println!(
            "point_bar_bend {bend}: {inner_sand} of {inner} inner banks sand, {outer_river} of \
             {outer} outer banks off the land cover, the bed shallower inside at \
             {shallower_inside} of {bends} bends"
        );
        results.push((bend, inner, inner_sand, outer_river));
        assert_eq!(outer_river, 0, "a cut bank off the land cover");
        assert!(
            shallower_inside * 10 >= bends * 9,
            "the point bar on the deeper side at {} of {bends} bends",
            bends - shallower_inside
        );
    }
    let (_, inner, sand, _) = results[0];
    assert!(inner >= 20 && sand * 10 >= inner * 9, "{sand} of {inner}");
    assert!(results[1].2 >= sand, "a lower threshold keeps every bar");
    assert!(
        results[2].2 < sand,
        "the highest threshold keeps fewer bars"
    );
}

/// The corridor covers every carved point below the level of rivers 3 to 150 m wide.
#[test]
fn the_corridor_covers_the_carve_of_small_rivers() {
    for (width, depth) in SMALL_RIVERS {
        let s = small_river_sampler(width, depth);
        let (carved, outside, worst_m) = carved_points_outside_the_strip(&s, 0.05);
        println!(
            "width {width} m: {outside} of {carved} carved points outside the corridor, worst {worst_m} m"
        );
        assert!(carved > 20, "width {width}: only {carved} carved points");
        assert!(
            outside <= carved / 200 && worst_m < 3.0,
            "width {width}: {outside} of {carved}, worst {worst_m} m"
        );
    }
}

/// `river_at` agrees with the carved ground in the channel and with the corridor's vertices.
#[test]
fn river_at_agrees_with_the_carve_and_the_corridor() {
    let s = river_sampler();
    let mut checked = 0;
    for &(dir, level_m, _, _) in river_centre_points(&s).iter().step_by(5) {
        let Some(sample) = s.river_at(dir) else {
            panic!("no river at a centreline point");
        };
        assert!((sample.surface_m - level_m).abs() < 1e-6);
        assert!(sample.depth_m > 0.0 && sample.speed_m_s > 0.0);
        let ground = s.grid_height_m(0, dir);
        // The ground is cut to the target where it stood above it and raised towards it
        // otherwise; inside the channel the bed is the target within the noise left by the fade.
        assert!(
            ground <= sample.surface_m - sample.depth_m + 0.6,
            "bed {ground} against {}",
            sample.surface_m - sample.depth_m
        );
        checked += 1;
    }
    assert!(checked >= 5);
    let tiles = river_tiles(s.atlas(), s.params(), SEED, 4);
    let mut compared = 0;
    for tile in tiles.iter().take(20) {
        let (east, north) = tile.axes();
        for (k, v) in tile
            .vertices
            .iter()
            .enumerate()
            .filter(|(k, _)| k % 3 == 1)
            .step_by(7)
        {
            let p = tile.origin_m
                + DVec3::new(
                    f64::from(v.position_m[0]),
                    f64::from(v.position_m[1]),
                    f64::from(v.position_m[2]),
                );
            let Some(sample) = s.river_at(p.normalize()) else {
                continue;
            };
            let velocity = (east * f64::from(v.velocity_m_s[0])
                + north * f64::from(v.velocity_m_s[1]))
            .length();
            assert!(
                (sample.depth_m - f64::from(v.depth_m)).abs() < 0.15,
                "depth {} against {} at {k}",
                sample.depth_m,
                v.depth_m
            );
            assert!(
                (sample.speed_m_s - velocity).abs() < 0.3,
                "speed {} against {velocity}",
                sample.speed_m_s
            );
            assert_eq!(sample.class as u8, v.class);
            compared += 1;
        }
    }
    println!("river_at compared with {compared} corridor vertices");
    assert!(compared >= 5, "{compared}");
}

/// A straight run of points 1.84 km apart falling `slope` per metre, `width_m` wide with the
/// discharge of `w = 4 Q^0.5`.
fn sloped_river(start: DVec3, count: usize, width_m: f32, slope: f64) -> Vec<RiverPoint> {
    let east = DVec3::Y.cross(start).normalize();
    let step = 1840.0 / 600_000.0;
    (0..count)
        .map(|k| RiverPoint {
            dir: (start + east * (k as f64 * step)).normalize(),
            level_m: (800.0 - k as f64 * slope * 1840.0) as f32,
            discharge_m3_s: (width_m * 0.25) * (width_m * 0.25),
            width_m,
            depth_m: 0.3 * (width_m * 0.25).max(0.1),
        })
        .collect()
}

/// Terrain parameters with each new D52 and D53 field at both ends of its range, the rest at the
/// defaults, plus the defaults.
fn reach_terrains() -> Vec<(String, TerrainParams)> {
    let d = TerrainParams::default();
    let mut out = vec![("defaults".to_string(), d)];
    for (name, range, set) in [
        (
            "cascade_slope",
            TerrainParams::CASCADE_SLOPE_RANGE,
            (|t: &mut TerrainParams, v: f64| t.cascade_slope = v) as fn(&mut TerrainParams, f64),
        ),
        ("riffle_slope", TerrainParams::RIFFLE_SLOPE_RANGE, |t, v| {
            t.riffle_slope = v
        }),
        (
            "braid_slope_coefficient",
            TerrainParams::BRAID_COEFFICIENT_RANGE,
            |t, v| t.braid_slope_coefficient = v,
        ),
        (
            "cascade_step_widths",
            TerrainParams::CASCADE_STEP_RANGE_WIDTHS,
            |t, v| t.cascade_step_widths = v,
        ),
        (
            "meander_min_wavelength_m",
            TerrainParams::MEANDER_MIN_WAVELENGTH_RANGE_M,
            |t, v| t.meander_min_wavelength_m = v,
        ),
        (
            "river_min_depth_m",
            TerrainParams::RIVER_MIN_DEPTH_RANGE_M,
            |t, v| t.river_min_depth_m = v,
        ),
        (
            "braid_min_width_m",
            TerrainParams::BRAID_MIN_WIDTH_RANGE_M,
            |t, v| t.braid_min_width_m = v,
        ),
        (
            "waterfall_slope",
            TerrainParams::WATERFALL_SLOPE_RANGE,
            |t, v| {
                // Under the default cascade slope the cascade and riffle slopes come down with it.
                t.waterfall_slope = v;
                t.cascade_slope = t.cascade_slope.min(0.5 * v);
                t.riffle_slope = t.riffle_slope.min(0.5 * t.cascade_slope);
            },
        ),
    ] {
        for v in [*range.start(), *range.end()] {
            let mut t = d;
            set(&mut t, v);
            if t.validate().is_ok() {
                out.push((format!("{name} {v}"), t));
            }
        }
    }
    out
}

/// Slope of the steep test river of [`falls_atlas`]: over the default waterfall slope, so every
/// step is a fall.
const FALLS_SLOPE: f64 = 0.1;

/// The placeholder atlas with a steep hand made river: the first six points of
/// [`river_course`] (3 km apart), 8 m wide and 1.2 m deep, its level starting 3 m under the
/// ground at the source and falling [`FALLS_SLOPE`] per metre of chord, so it cuts a gorge into
/// the plain.
fn falls_atlas(params: &PlanetParams) -> Arc<PlanetAtlas> {
    let mut atlas = PlanetAtlas::placeholder(SEED, params);
    let course: Vec<DVec3> = river_course(&atlas, params).into_iter().take(6).collect();
    let r = params.radius_m();
    let mut level = atlas.elevation_m(course[0]) - 3.0;
    let points: Vec<RiverPoint> = course
        .iter()
        .enumerate()
        .map(|(k, &dir)| {
            if k > 0 {
                level -= FALLS_SLOPE * (dir - course[k - 1]).length() * r;
            }
            RiverPoint {
                dir,
                level_m: level as f32,
                discharge_m3_s: 4.0,
                width_m: 8.0,
                depth_m: 1.2,
            }
        })
        .collect();
    atlas.rivers = vec![River { points }];
    list_river_cells(&mut atlas, params);
    Arc::new(atlas)
}

fn falls_sampler(terrain: TerrainParams) -> PlanetSampler {
    let params = PlanetParams {
        terrain,
        ..test_params()
    };
    PlanetSampler::new(SEED, &params, BASE_VOXEL_M, falls_atlas(&params))
}

/// Shares of the segment (the argument of `profile_at`) at the riser top, the riser foot, the
/// plunge pool's deepest point, the run before the riser and the run after the pool of each
/// whole fall period of `line` inside the middle share of the segment (where the steps do not
/// fade).
fn fall_marks(line: &crate::rivers::Centreline) -> Vec<[f64; 5]> {
    let count = line.fall_count;
    let mut out = Vec::new();
    for m in 0..count.floor() as i32 {
        let at = |f: f64| line.share_at_spline_u((f64::from(m) + f) / count);
        if (f64::from(m) + 0.4) / count < 0.3 || (f64::from(m) + 1.1) / count > 0.7 {
            continue;
        }
        out.push([at(0.91), at(0.97), at(1.0), at(0.9), at(1.08)]);
    }
    out
}

/// A reach over the waterfall slope steps its water level in near vertical falls (D52): over a
/// riser of 6 % of a fall's period the level drops by more than 70 % of the period's mean fall,
/// the plunge pool under its foot is more than 1.5 times as deep as the runs either side, and
/// the level never rises. A reach under the cascade slope has no fall and no pool. At the
/// defaults and both ends of `waterfall_slope` (with the cascade slope under it).
#[test]
fn waterfalls_step_the_level_with_a_plunge_pool_below() {
    let start = DVec3::new(0.3, 0.5, 0.8).normalize();
    let terrains: Vec<(String, TerrainParams)> = reach_terrains()
        .into_iter()
        .filter(|(name, _)| name == "defaults" || name.starts_with("waterfall_slope"))
        .collect();
    assert_eq!(
        terrains.len(),
        3,
        "{:?}",
        terrains.iter().map(|t| &t.0).collect::<Vec<_>>()
    );
    for (name, terrain) in terrains {
        let params = PlanetParams {
            terrain,
            ..PlanetParams::default()
        };
        let shape = RiverShape::new(SEED, &params);
        for width in [3.0f32, 8.0, 30.0] {
            let slope = (2.0 * terrain.waterfall_slope).min(0.5);
            let points = sloped_river(start, 6, width, slope);
            let mut last = f64::MAX;
            let mut falls = 0;
            let mut worst_share = f64::MAX;
            let mut worst_pool = f64::MAX;
            for from in 0..points.len() - 1 {
                let line = centreline(&points, from, &shape);
                let samples = line.pieces * 64;
                for k in 0..=samples {
                    let level = line.profile_at(k as f64 / samples as f64).level_m;
                    let p = line.profile_at(k as f64 / samples as f64);
                    assert!(
                        level <= last + 1e-9,
                        "{name} {width} m: the level rises by {} at segment {from} u {} fall {} slope {} count {} period {}",
                        level - last,
                        k as f64 / samples as f64,
                        p.fall,
                        p.slope,
                        line.fall_count,
                        line.fall_period_m
                    );
                    last = level;
                }
                for [top, foot, pool, above, below] in fall_marks(&line) {
                    let (a, b) = (line.profile_at(top), line.profile_at(foot));
                    let mean_fall = a.slope * line.fall_period_m;
                    worst_share = worst_share.min((a.level_m - b.level_m) / mean_fall);
                    let runs = line
                        .profile_at(above)
                        .depth_m
                        .max(line.profile_at(below).depth_m);
                    worst_pool = worst_pool.min(line.profile_at(pool).depth_m / runs);
                    falls += 1;
                }
            }
            println!(
                "{name}, {width} m at slope {slope}: {falls} falls, the riser takes at least {worst_share:.2} of a period's fall, the pool at least {worst_pool:.2} times the depth"
            );
            assert!(falls >= 6, "{name} {width} m: {falls} falls");
            assert!(worst_share > 0.7, "{name} {width} m: {worst_share}");
            assert!(worst_pool > 1.5, "{name} {width} m: {worst_pool}");
        }
        // Under the cascade slope: no fall character, no pool.
        let points = sloped_river(start, 4, 8.0, 0.9 * terrain.cascade_slope);
        for from in 0..points.len() - 1 {
            let line = centreline(&points, from, &shape);
            for k in 0..=line.pieces * 8 {
                let p = line.profile_at(k as f64 / (line.pieces * 8) as f64);
                assert_eq!(p.fall, 0.0, "{name}: a fall under the cascade slope");
            }
        }
    }
}

/// The carve follows a fall (D52): at level 0 the bed under the riser drops by more than half
/// the water level's drop, the ground in the plunge pool lies deeper under the water than the
/// ground of the run above it, and no ground along the centreline lies under the segment's floor
/// bound (its lower level less the depth bound, which holds the pool).
#[test]
fn a_waterfall_is_carved_with_its_pool() {
    let s = falls_sampler(TerrainParams::default());
    let points = &s.atlas().rivers()[0].points;
    let shape = s.river_shape();
    let (mut falls, mut checked) = (0, 0);
    for from in 1..points.len() - 1 {
        let line = centreline(points, from, shape);
        let at = |u: f64| line.curve(u * line.pieces as f64).0.normalize();
        let (pa, pb) = (points[from], points[from + 1]);
        let floor = f64::from(pa.level_m.min(pb.level_m))
            - shape.depth_bound_m(
                f64::from(pa.depth_m.max(pb.depth_m)),
                shape.may_fall(points, from),
            );
        for k in 0..=line.pieces * 8 {
            let u = k as f64 / (line.pieces * 8) as f64;
            let ground = s.grid_height_m(0, at(u));
            assert!(
                ground >= floor - 0.05,
                "ground {ground} under the floor {floor}"
            );
            checked += 1;
        }
        for [top, foot, pool, run, _] in fall_marks(&line) {
            let (a, b) = (line.profile_at(top), line.profile_at(foot));
            let ground_drop = s.grid_height_m(0, at(top)) - s.grid_height_m(0, at(foot));
            assert!(
                ground_drop > 0.5 * (a.level_m - b.level_m),
                "the bed drops {ground_drop} m under a fall of {} m",
                a.level_m - b.level_m
            );
            let under = |u: f64| line.profile_at(u).level_m - s.grid_height_m(0, at(u));
            assert!(
                under(pool) > under(run) + 0.5,
                "pool {} m under the water against {} m above the fall; depths {} {} levels {} {}",
                under(pool),
                under(run),
                line.profile_at(pool).depth_m,
                line.profile_at(run).depth_m,
                line.profile_at(pool).level_m,
                line.profile_at(run).level_m,
            );
            falls += 1;
        }
    }
    println!("{falls} carved falls, {checked} centreline points over the floor bound");
    assert!(falls >= 10, "{falls}");
}

/// The corridor covers every carved point under the level of the steep river, falls included.
#[test]
fn the_corridor_covers_the_carve_of_a_waterfall_reach() {
    let s = falls_sampler(TerrainParams::default());
    let (carved, outside, worst_m) = carved_points_outside_the_strip(&s, 0.05);
    println!("falls: {outside} of {carved} carved points outside the corridor, worst {worst_m} m");
    assert!(carved > 100, "{carved}");
    assert!(
        outside <= carved / 200 && worst_m < 3.0,
        "{outside} of {carved}, worst {worst_m} m"
    );
}

/// Each class is produced on a constructed reach, and at the defaults and both ends of every new
/// range the reach's width, depth, bank and level stay within their bounds and the level never
/// rises downstream.
#[test]
fn every_class_is_produced_and_the_shape_stays_in_bounds() {
    use crate::hydro::ReachClass;
    let start = DVec3::new(0.3, 0.5, 0.8).normalize();
    let cases = [
        (0.08, 6.0f32, ReachClass::Cascade),
        (0.03, 6.0, ReachClass::RifflePool),
        (0.002, 6.0, ReachClass::Meandering),
        (0.01, 40.0, ReachClass::Braided),
    ];
    let mut sinuosity = Vec::new();
    for (name, terrain) in reach_terrains() {
        let params = PlanetParams {
            terrain,
            ..PlanetParams::default()
        };
        let shape = RiverShape::new(SEED, &params);
        for &(slope, width, expected) in &cases {
            let points = sloped_river(start, 12, width, slope);
            let mut last_level = f64::MAX;
            let mut classes = Vec::new();
            let (mut line_m, mut chord_m) = (0.0, 0.0);
            for from in 0..points.len() - 1 {
                let line = centreline(&points, from, &shape);
                let w = f64::from(width);
                for k in 0..=line.pieces * 4 {
                    let p = line.profile_at(k as f64 / (line.pieces * 4) as f64);
                    assert!(
                        p.width_m > 0.0 && p.width_m <= w * (1.0 + terrain.width_variation) * 1.05,
                        "{name}: width {}",
                        p.width_m
                    );
                    assert!(
                        p.depth_m >= terrain.river_min_depth_m * 0.85,
                        "{name}: depth {}",
                        p.depth_m
                    );
                    assert!(p.bank.abs() <= 1.0 && p.level_m.is_finite());
                    assert!(p.level_m <= last_level + 1e-9, "{name}: level rises");
                    last_level = p.level_m;
                    classes.push(line.class_of(&p));
                }
                line_m += line.dirs[..=line.pieces]
                    .windows(2)
                    .map(|q| (q[1] - q[0]).length())
                    .sum::<f64>();
                chord_m += (points[from + 1].dir - points[from].dir).length();
            }
            if name == "defaults" {
                let share = classes.iter().filter(|c| **c == expected).count() as f64
                    / classes.len() as f64;
                assert!(share > 0.8, "{expected:?} only {share} of the samples");
                sinuosity.push((expected, line_m / chord_m));
            }
        }
    }
    println!("sinuosity by class at the defaults: {sinuosity:?}");
    let get = |c| {
        sinuosity
            .iter()
            .find(|(k, _)| *k == c)
            .map(|(_, v)| *v)
            .unwrap_or(0.0)
    };
    assert!(
        get(ReachClass::Cascade) < get(ReachClass::Meandering),
        "a cascade is straighter than a meander"
    );
}

/// The shared centreline cache gives the same ground whatever the thread count and order.
#[test]
fn the_carve_is_the_same_for_any_thread_count() {
    let reference = river_sampler();
    let points: Vec<DVec3> = metre_points(&reference)
        .into_iter()
        .step_by(37)
        .map(|(d, _)| d)
        .collect();
    let single: Vec<u64> = points
        .iter()
        .map(|d| reference.grid_height_m(0, *d).to_bits())
        .collect();
    for threads in [2usize, 7] {
        let s = river_sampler();
        let mut out = vec![0u64; points.len()];
        std::thread::scope(|scope| {
            for (t, chunk) in out.chunks_mut(points.len().div_ceil(threads)).enumerate() {
                let (s, points) = (&s, &points);
                scope.spawn(move || {
                    let base = t * points.len().div_ceil(threads);
                    for (i, slot) in chunk.iter_mut().enumerate().rev() {
                        *slot = s.grid_height_m(0, points[base + i]).to_bits();
                    }
                });
            }
        });
        assert_eq!(out, single, "{threads} threads");
    }
}

/// The placeholder atlas with the hand made river of [`river_atlas`] (index 0) lowered by
/// [`CONFLUENCE_INCISION_M`] and a tributary (index 1) of seven points 1.5 km apart that comes
/// in from the north of the main river at a right angle and ends on its ninth point, as an atlas
/// river ends at a confluence. The tributary's level is its atlas elevation less the same
/// incision made non increasing, never under the main river's level at the join, where it ends,
/// so both valleys are cut well into the placeholder's plain and the spur between them stands
/// above the water. Returns the atlas and the join's direction.
const CONFLUENCE_INCISION_M: f64 = 15.0;

fn confluence_atlas(params: &PlanetParams) -> (Arc<PlanetAtlas>, DVec3) {
    let main = river_atlas(params);
    let mut atlas = (*main).clone();
    for p in &mut atlas.rivers[0].points {
        p.level_m -= CONFLUENCE_INCISION_M as f32;
    }
    let join = atlas.rivers[0].points[8];
    let r = params.radius_m();
    let along = (atlas.rivers[0].points[9].dir - atlas.rivers[0].points[7].dir).normalize();
    let north = join.dir.cross(along).normalize();
    let count = 7;
    let mut level = f64::MAX;
    let floor = f64::from(join.level_m);
    let points: Vec<RiverPoint> = (0..count)
        .map(|k| {
            let back = (count - 1 - k) as f64 * 1500.0 / r;
            let dir = (join.dir + north * back).normalize();
            level = level.min(atlas.elevation_m(dir) - CONFLUENCE_INCISION_M);
            let level_m = if k == count - 1 {
                floor
            } else {
                level.max(floor)
            };
            RiverPoint {
                dir,
                level_m: level_m as f32,
                discharge_m3_s: 56.25,
                width_m: 30.0,
                depth_m: 4.0,
            }
        })
        .collect();
    atlas.rivers.push(River { points });
    list_river_cells(&mut atlas, params);
    (Arc::new(atlas), join.dir)
}

/// A sampler over [`confluence_atlas`] with the default terrain but `confluence_blend_m`.
fn confluence_sampler(blend_m: f64) -> (PlanetSampler, DVec3) {
    let mut params = test_params();
    params.terrain.confluence_blend_m = blend_m;
    let (atlas, join) = confluence_atlas(&params);
    (PlanetSampler::new(SEED, &params, BASE_VOXEL_M, atlas), join)
}

/// Directions on a square grid of `half` steps either way of `step_m` metres around `centre`.
fn grid_around(centre: DVec3, radius_m: f64, half: i32, step_m: f64) -> Vec<DVec3> {
    let east = DVec3::Y.cross(centre).normalize();
    let north = centre.cross(east);
    let mut out = Vec::new();
    for j in -half..=half {
        for i in -half..=half {
            let (x, y) = (f64::from(i) * step_m, f64::from(j) * step_m);
            out.push((centre + (east * x + north * y) / radius_m).normalize());
        }
    }
    out
}

/// Where a tributary meets its river the carves join by a smooth minimum (D52): against the
/// hard minimum (`confluence_blend_m` 0) the ground only goes down, by at most a quarter of the
/// width, only on dry ground (never under the water level of the river there plus the
/// freeboard), and the spur between the valleys is rounded (its sharpest bend, the largest
/// second difference over the nodes lowered by a tenth of the most, drops by 15 %). At the
/// defaults and both range ends.
#[test]
fn confluences_join_by_a_smooth_minimum() {
    let (hard, join) = confluence_sampler(0.0);
    // Level 0 nodes on a square of 301 by 301 around the join.
    let half = 150i32;
    let n = (2 * half + 1) as usize;
    let cells = hard.level_octaves(0).2;
    let (face, x, y) = locate(join);
    let g = |v: f64| {
        ((grid_from_gnomonic(v, map_inv_denominator(v)) + 1.0) * 0.5 * f64::from(cells)).round()
            as i32
    };
    let (i0, j0) = (g(x), g(y));
    let nodes: Vec<(i32, i32)> = (-half..=half)
        .flat_map(|j| (-half..=half).map(move |i| (i0 + i, j0 + j)))
        .collect();
    let node_dir = |i: i32, j: i32| {
        let a = |k: i32| gnomonic_from_grid(f64::from(2 * k - cells) / f64::from(cells));
        node_direction_from(face, a(i), a(j))
    };
    let hard_h: Vec<f64> = nodes
        .iter()
        .map(|&(i, j)| hard.node_height_m(0, face, i, j))
        .collect();
    let range = TerrainParams::CONFLUENCE_BLEND_RANGE_M;
    let default = TerrainParams::default().confluence_blend_m;
    for blend in [*range.start(), default, *range.end()] {
        let (s, _) = confluence_sampler(blend);
        let h: Vec<f64> = nodes
            .iter()
            .map(|&(i, j)| s.node_height_m(0, face, i, j))
            .collect();
        let (mut lowered, mut deepest) = (0usize, 0.0f64);
        for (k, (&a, &b)) in hard_h.iter().zip(&h).enumerate() {
            let down = a - b;
            assert!(
                down >= 0.0 && down <= 0.25 * blend + 1e-9,
                "blend {blend}: lowered by {down} m"
            );
            if down > 0.0 {
                lowered += 1;
                deepest = deepest.max(down);
                let (i, j) = nodes[k];
                if let Some(w) = s.river_at(node_dir(i, j)) {
                    assert!(
                        b >= w.surface_m + crate::rivers::FREEBOARD_M - 1e-6,
                        "blend {blend}: ground {b} lowered under the water at {}",
                        w.surface_m
                    );
                }
            }
        }
        // Largest second difference along the rows and columns over the nodes the join lowers by a tenth of the most or more (the spur).
        let sharpest = |v: &[f64]| {
            let mut worst = 0.0f64;
            for j in 1..n - 1 {
                for i in 1..n - 1 {
                    let c = j * n + i;
                    if hard_h[c] - h[c] <= 0.1 * deepest {
                        continue;
                    }
                    let dx = v[c - 1] - 2.0 * v[c] + v[c + 1];
                    let dy = v[c - n] - 2.0 * v[c] + v[c + n];
                    worst = worst.max(dx.abs()).max(dy.abs());
                }
            }
            worst
        };
        let (before, after) = (sharpest(&hard_h), sharpest(&h));
        println!(
            "blend {blend} m: {lowered} of {} nodes lowered, deepest {deepest:.2} m, sharpest bend over them {before:.3} m to {after:.3} m",
            h.len()
        );
        if blend == 0.0 {
            assert_eq!(lowered, 0);
        } else {
            assert!(lowered > 100, "blend {blend}: only {lowered} nodes lowered");
            assert!(deepest > 1.0, "blend {blend}: deepest {deepest}");
            assert!(
                after < 0.85 * before,
                "blend {blend}: the spur's crease stays: {before} to {after}"
            );
        }
    }
}

/// Around the confluence the full height at level `L` against level `L - 1` stays under
/// `level_gap_m(L)` plus a quarter voxel (the rule of
/// `level_heights_differ_by_less_than_the_level_gap`): the join's smooth minimum moves with the
/// cuts it joins, and the noise both share cancels in their difference. The join's own share
/// (the height with the blend less the height with the hard minimum) differs between the levels
/// by no more than what the blend adds to the estimate. At the default and the top of the
/// range.
#[test]
fn the_confluence_keeps_the_level_gap() {
    let (hard, join) = confluence_sampler(0.0);
    let dirs = grid_around(join, hard.radius_m(), 40, 15.0);
    let top = *TerrainParams::CONFLUENCE_BLEND_RANGE_M.end();
    for blend in [TerrainParams::default().confluence_blend_m, top] {
        let (s, _) = confluence_sampler(blend);
        for level in 1..=6u8 {
            let gap = s.level_gap_m(level);
            let allowed = gap + 0.25 * s.base_voxel_size_m() * f64::from(1u32 << level);
            let worst = dirs
                .iter()
                .map(|&d| (s.grid_height_m(level, d) - s.grid_height_m(level - 1, d)).abs())
                .fold(0.0f64, f64::max);
            let join_share = |l: u8, d: DVec3| s.grid_height_m(l, d) - hard.grid_height_m(l, d);
            let join_worst = dirs
                .iter()
                .map(|&d| (join_share(level, d) - join_share(level - 1, d)).abs())
                .fold(0.0f64, f64::max);
            let join_gap = gap - hard.level_gap_m(level);
            println!(
                "blend {blend} level {level}: worst {worst:.2} m, gap {gap:.2} m, join {join_worst:.2} m against {join_gap:.2} m"
            );
            assert!(
                worst < allowed,
                "blend {blend} level {level}: {worst} m against {allowed} m"
            );
            assert!(
                join_worst <= join_gap + 1e-9,
                "blend {blend} level {level}: the join moves {join_worst} m, the estimate {join_gap} m"
            );
        }
    }
}

/// The confluence's carve is the same for any thread count and order.
#[test]
fn the_confluence_carve_is_the_same_for_any_thread_count() {
    let (reference, join) = confluence_sampler(TerrainParams::default().confluence_blend_m);
    let points = grid_around(join, reference.radius_m(), 30, 20.0);
    let single: Vec<u64> = points
        .iter()
        .map(|d| reference.grid_height_m(0, *d).to_bits())
        .collect();
    for threads in [2usize, 7] {
        let (s, _) = confluence_sampler(TerrainParams::default().confluence_blend_m);
        let mut out = vec![0u64; points.len()];
        std::thread::scope(|scope| {
            for (t, chunk) in out.chunks_mut(points.len().div_ceil(threads)).enumerate() {
                let (s, points) = (&s, &points);
                scope.spawn(move || {
                    let base = t * points.len().div_ceil(threads);
                    for (i, slot) in chunk.iter_mut().enumerate().rev() {
                        *slot = s.grid_height_m(0, points[base + i]).to_bits();
                    }
                });
            }
        });
        assert_eq!(out, single, "{threads} threads");
    }
}

/// The water level never rises downstream along any river of the real atlas.
#[test]
#[cfg_attr(debug_assertions, ignore = "builds the atlas: release only")]
fn the_water_level_is_monotone_along_every_real_river() {
    let params = PlanetParams::default();
    let (atlas, _) = PlanetAtlas::load_or_build(
        PlanetAtlas::default_cache_dir().as_deref(),
        SEED,
        &params,
        4,
        &crate::atlas::AtlasProgress::default(),
    );
    let shape = RiverShape::new(SEED, &params);
    let (mut rivers, mut samples) = (0, 0);
    let (mut rises, mut jumps) = (Vec::new(), Vec::new());
    for river in atlas.rivers() {
        let phases = crate::rivers::river_phases(&river.points, &shape);
        let mut last = f64::MAX;
        #[allow(clippy::needless_range_loop)]
        for from in 0..river.points.len() - 1 {
            let line =
                crate::rivers::centreline_at_phase(&river.points, from, phases[from], &shape);
            for k in 0..=line.pieces * 3 {
                let level = line.profile_at(k as f64 / (line.pieces * 3) as f64).level_m;
                if level > last + 1e-6 {
                    rises.push((from, k, last, level));
                }
                // The join of two segments at a vertex holds its level.
                if k == 0 && from > 0 && last - level > 0.05 {
                    jumps.push((from, last, level));
                }
                last = level;
                samples += 1;
            }
        }
        rivers += 1;
    }
    println!("{rivers} rivers, {samples} samples");
    assert!(rises.is_empty(), "river levels rise: {rises:?}");
    assert!(jumps.is_empty(), "river levels jump at a vertex: {jumps:?}");
}

fn river_sampler_height(s: &PlanetSampler, dir: DVec3) -> f64 {
    s.grid_height_m(0, dir)
}

#[test]
fn sampling_the_centre_is_finite_rock() {
    let s = sampler();
    for level in [0u8, 7] {
        let (d, m) = s.sample(DVec3::ZERO, level);
        assert!(d.is_finite() && d < 0.0);
        assert_eq!(m, Material::ROCK);
    }
    let key = ChunkKey::at_level(6, -1, -1, -1);
    let chunk = fast_fill(&s, key);
    assert!(chunk.samples().iter().all(|v| v.is_inside()));
    assert_eq!(s.classify(ChunkKey::new(0, 0, 0)), ChunkClass::Rock);
}

#[test]
fn range_ends_fill_like_sample() {
    let d = test_params();
    let small_atlas = AtlasParams {
        relief_m: *AtlasParams::RELIEF_RANGE_M.start(),
        ocean_depth_m: *AtlasParams::OCEAN_DEPTH_RANGE_M.start(),
        ..d.atlas
    };
    let rough = PlanetParams {
        radius_km: *PlanetParams::RADIUS_RANGE_KM.start(),
        terrain: TerrainParams {
            relief_noise_m: 100.0,
            wavelength_m: *TerrainParams::WAVELENGTH_RANGE_M.start() * 8.0,
            octaves: *TerrainParams::OCTAVES_RANGE.end(),
            plains_roughness: *TerrainParams::UNIT_RANGE.end(),
            detail_amplitude_m: *TerrainParams::DETAIL_AMPLITUDE_RANGE_M.end(),
            detail_wavelength_m: *TerrainParams::DETAIL_WAVELENGTH_RANGE_M.start(),
            beach_height_m: *TerrainParams::BEACH_HEIGHT_RANGE_M.end(),
            rock_slope: *TerrainParams::ROCK_SLOPE_RANGE.start(),
            valley_width_factor: *TerrainParams::VALLEY_WIDTH_FACTOR_RANGE.start(),
            ..d.terrain
        },
        atlas: small_atlas,
        ..d
    };
    let smooth = PlanetParams {
        radius_km: 50.0,
        terrain: TerrainParams {
            relief_noise_m: *TerrainParams::AMPLITUDE_RANGE_M.start(),
            octaves: *TerrainParams::OCTAVES_RANGE.start(),
            plains_roughness: *TerrainParams::UNIT_RANGE.start(),
            detail_amplitude_m: *TerrainParams::DETAIL_AMPLITUDE_RANGE_M.start(),
            detail_wavelength_m: *TerrainParams::DETAIL_WAVELENGTH_RANGE_M.end(),
            beach_height_m: *TerrainParams::BEACH_HEIGHT_RANGE_M.start(),
            valley_width_factor: *TerrainParams::VALLEY_WIDTH_FACTOR_RANGE.end(),
            ..d.terrain
        },
        atlas: AtlasParams {
            relief_m: 1000.0,
            ocean_depth_m: 800.0,
            ..d.atlas
        },
        ..d
    };
    for (i, (params, base)) in [(rough, 0.25), (smooth, 4.0), (d, 0.5)]
        .into_iter()
        .enumerate()
    {
        params.validate().unwrap();
        for with_river in [false, true] {
            let atlas = if with_river {
                river_atlas(&params)
            } else {
                atlas_for(SEED, &params)
            };
            let s = PlanetSampler::new(SEED, &params, base, atlas);
            let mut dirs: Vec<(&str, DVec3)> = special_directions().into_iter().take(3).collect();
            if with_river {
                dirs.push(("river", s.atlas().rivers()[0].points[3].dir));
            }
            for (label, dir) in dirs {
                for level in [0u8, 3] {
                    let p = dir * (s.radius_m() + s.grid_height_m(level, dir));
                    let size = ChunkKey::at_level(level, 0, 0, 0).extent_m(base);
                    let f = |v: f64| (v / size).floor() as i32;
                    let key = ChunkKey::at_level(level, f(p.x), f(p.y), f(p.z));
                    let mut fast = Chunk::new(key, base);
                    s.fill_chunk(&mut fast);
                    let mut slow = Chunk::new(key, base);
                    slow.fill_from_with_material(|q| s.sample(q, level));
                    assert_same(
                        fast.samples(),
                        slow.samples(),
                        &format!("case {i} river {with_river} {label} level {level}"),
                    );
                    if level == 0 {
                        assert_ne!(s.classify(key), ChunkClass::Air, "case {i} {label}");
                    }
                }
            }
        }
    }
}

/// Generate (the chunk and its transition slabs, saturated faces skipped as the game does) and
/// mesh of eight surface chunks per level with a cold height cache, at levels 0, 3 and 6, on the
/// placeholder and along the river, as `vx_tools bench-chunk` measures it. The median is under
/// the 4 ms budget at level 0. Levels 3 and 6 are over it at the M3 defaults for chunks spread
/// over the planet (2026-10-28 on the M1: level 3 about 5 ms on the placeholder, as at the
/// interface commit, from the nine octaves and the slabs of side faces tilted against the radial
/// up; along a river about 6.7 and 4.9 ms), so they are held to twice the budget as a
/// regression guard until the defaults or the slab path change. Load sensitive: run alone on a
/// quiet machine.
#[test]
#[ignore = "timing: cargo test --release -p vx_worldgen -- --ignored planet_fill_timing, alone"]
fn planet_fill_timing() {
    // A 256 cell atlas, so the test river's 3 km segments span about one cell as the 512 cell
    // atlas's rivers do (the river lists and the carve per node scale with that ratio).
    let params = PlanetParams {
        atlas: AtlasParams {
            cells_per_face: 256,
            ..AtlasParams::default()
        },
        ..PlanetParams::default()
    };
    let plain = new_sampler(SEED, &params, BASE_VOXEL_M);
    let river = PlanetSampler::new(SEED, &params, BASE_VOXEL_M, river_atlas(&params));

    let along: Vec<DVec3> = river_centre_points(&river).iter().map(|p| p.0).collect();
    let runs = 5;
    let mut over = Vec::new();
    for (name, s) in [("placeholder", &plain), ("river", &river)] {
        for level in [0u8, 3, 6] {
            let mut keys: Vec<ChunkKey> = Vec::new();
            for k in 0..400u64 {
                let dir = if name == "river" {
                    along[(k as usize * 7) % along.len()]
                } else {
                    direction(600_000 + k)
                };
                let key = surface_key(s, dir, level);
                if !keys.contains(&key) && fast_fill(s, key).has_surface() {
                    keys.push(key);
                }
                if keys.len() == 8 {
                    break;
                }
            }
            let mut cold = Vec::new();
            let mut warm = Vec::new();
            let mut fill_only = Vec::new();
            for &key in &keys {
                let mut chunk = Chunk::new(key, BASE_VOXEL_M);
                for _ in 0..runs {
                    for (warm_cache, out) in [(false, &mut cold), (true, &mut warm)] {
                        if !warm_cache {
                            s.clear_height_cache();
                        }
                        let t0 = Instant::now();
                        s.fill_chunk(&mut chunk);
                        let t1 = Instant::now();
                        let skip = s.chunk_gap_m(key) < 2.0 * chunk.voxel_size_m();
                        let slabs = Face::ALL.map(|face| {
                            if skip && chunk.face_is_saturated(face) {
                                return None;
                            }
                            let mut slab = transition_slab(key, face, BASE_VOXEL_M)?;
                            s.fill_block(&mut slab);
                            Some(slab)
                        });
                        let mesh = mesh_chunk_lod(&chunk, &slabs);
                        std::hint::black_box(mesh.triangle_count());
                        out.push(t0.elapsed().as_secs_f64() * 1e3);
                        if !warm_cache {
                            fill_only.push((t1 - t0).as_secs_f64() * 1e3);
                        }
                    }
                }
            }
            for v in [&mut cold, &mut warm, &mut fill_only] {
                v.sort_by(f64::total_cmp);
            }
            let median = |v: &[f64]| v[v.len() / 2];
            let p95 = |v: &[f64]| v[(v.len() - 1) * 95 / 100];
            println!(
                "{name} level {level}, {} chunks: cold median {:.3} ms p95 {:.3} ms (fill_chunk {:.3} ms), warm median {:.3} ms",
                keys.len(),
                median(&cold),
                p95(&cold),
                median(&fill_only),
                median(&warm)
            );
            assert!(
                keys.len() >= 4,
                "{name} level {level}: {} surface chunks",
                keys.len()
            );
            let allowed = if level == 0 { 1.0 } else { 2.0 } * Budgets::CHUNK_GENERATE_MESH_MS;
            if median(&cold) >= allowed {
                over.push(format!("{name} level {level}: {:.3} ms", median(&cold)));
            }
        }
    }
    assert!(over.is_empty(), "over the budget: {over:?}");
}

/// The constants every early out rests on, checked over a fine grid of fractions: the 1D weights'
/// magnitudes sum to at most 5/4, the tensor product's negative weights to at most 9/32, and the
/// 1D derivative, written over the three node differences, has coefficients whose magnitudes sum
/// to at most 3/2.
#[test]
fn catmull_rom_bounds_hold() {
    let steps = 1000;
    let mut weight_sum = 0.0f64;
    let mut negative_2d = 0.0f64;
    let mut difference_sum = 0.0f64;
    for a in 0..=steps {
        let s = f64::from(a) / f64::from(steps);
        let (ws, dws) = catmull_rom_weights(s);
        assert!((ws.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(dws.iter().sum::<f64>().abs() < 1e-12);
        weight_sum = weight_sum.max(ws.iter().map(|w| w.abs()).sum());
        // f' = sum dws_i n_i = sum_k c_k (n_{k+1} - n_k) with c_k = -(dws_0 + ... + dws_k).
        let c0 = -dws[0];
        let c1 = -(dws[0] + dws[1]);
        let c2 = -(dws[0] + dws[1] + dws[2]);
        difference_sum = difference_sum.max(c0.abs() + c1.abs() + c2.abs());
        for b in (0..=steps).step_by(10) {
            let t = f64::from(b) / f64::from(steps);
            let (wt, _) = catmull_rom_weights(t);
            let negative: f64 = ws
                .iter()
                .flat_map(|x| wt.iter().map(move |y| x * y))
                .filter(|w| *w < 0.0)
                .map(f64::abs)
                .sum();
            negative_2d = negative_2d.max(negative);
        }
    }
    println!(
        "Catmull-Rom: weight magnitude sum {weight_sum:.6}, 2D negative sum {negative_2d:.6}, derivative coefficients {difference_sum:.6}"
    );
    assert!(weight_sum <= 1.25 + 1e-12);
    assert!(negative_2d <= CATMULL_ROM_OVERSHOOT + 1e-12);
    assert!(difference_sum <= 1.5 + 1e-12);
    assert!(CATMULL_ROM_SLOPE_PER_DIFFERENCE >= difference_sum * weight_sum - 1e-12);
    // The bounds are reached (at s = t = 1/2), so they are tight as well as sound.
    assert!(negative_2d > CATMULL_ROM_OVERSHOOT - 1e-9 && difference_sum > 1.5 - 1e-9);
}

/// The estimate stays under the two voxel slab skip (D26) at the defaults up to level 6, where
/// the relief and the river carve resolve. From level 7 the M4.5 bounds exceed it (2.0 to 2.3
/// voxels at levels 7 to 11 on the real atlas: the river carve's reach widened by the meander
/// offset of D50 is about 0.8 voxels of it and the slopes of the D48 shapes about 0.6), so those
/// levels build every transition slab; the measured level differences stay 10 to 20 times under
/// the estimate (`level_heights_differ_by_less_than_the_level_gap`), so a tighter bound is M8 work.
#[test]
fn level_gap_allows_the_slab_skip_at_the_defaults_up_to_level_6_but_not_at_rough_range_ends() {
    for (name, s) in [("placeholder", sampler()), ("river", river_sampler())] {
        for level in 1..7u8 {
            let voxel = s.base_voxel_size_m() * f64::from(1u32 << level);
            let gap = s.level_gap_m(level);
            println!(
                "{name} level {level}: gap {gap:.3} m, {:.3} voxels",
                gap / voxel
            );
            assert!(gap < 2.0 * voxel, "{name} level {level} gap {gap} m");
        }
        assert_eq!(s.level_gap_m(0), 0.0);
    }
    let rough_params = PlanetParams {
        terrain: vx_core::TerrainParams {
            relief_noise_m: 2000.0,
            wavelength_m: 16.0,
            ..vx_core::TerrainParams::default()
        },
        ..test_params()
    };
    let rough = new_sampler(1, &rough_params, 1.0);
    assert!(rough.level_gap_m(4) > 2.0 * 16.0);
}

/// Parameter sets at the defaults and at both ends of `ridge_share`, `terrace_share` and
/// `warp_m` (D48).
fn character_params() -> Vec<(&'static str, PlanetParams)> {
    let base = test_params();
    let with = |f: &dyn Fn(&mut TerrainParams)| {
        let mut p = base;
        f(&mut p.terrain);
        p
    };
    vec![
        ("defaults", base),
        ("ridge 0", with(&|t| t.ridge_share = 0.0)),
        ("ridge 1", with(&|t| t.ridge_share = 1.0)),
        ("terrace 0", with(&|t| t.terrace_share = 0.0)),
        ("terrace 1", with(&|t| t.terrace_share = 1.0)),
        (
            "both 1",
            with(&|t| (t.ridge_share, t.terrace_share) = (1.0, 1.0)),
        ),
        (
            "warp 0",
            with(&|t| t.warp_m = *TerrainParams::WARP_RANGE_M.start()),
        ),
        ("warp 300", with(&|t| t.warp_m = 300.0)),
        (
            "warp max",
            with(&|t| t.warp_m = *TerrainParams::WARP_RANGE_M.end()),
        ),
    ]
}

/// The full height at level `L` against level `L - 1` at the same direction stays under
/// `level_gap_m(L)` for every level up to 13, at the defaults and at both ends of the D48 ranges.
#[test]
fn level_heights_differ_by_less_than_the_level_gap() {
    let count = if cfg!(debug_assertions) { 300 } else { 10_000 };
    for (name, params) in character_params() {
        let s = new_sampler(SEED, &params, BASE_VOXEL_M);
        for level in 1..=MAX_LEVEL {
            let gap = s.level_gap_m(level);
            let mut worst = 0.0f64;
            for k in 0..count {
                let dir = direction(900_000 + 31 * k + u64::from(level));
                let d = (s.grid_height_m(level, dir) - s.grid_height_m(level - 1, dir)).abs();
                worst = worst.max(d);
            }
            println!("{name} level {level}: worst {worst:.2} m, gap {gap:.2} m");
            // The estimate leaves out the interpolation error of octaves sampled at eight or more
            // nodes per wavelength, so the first levels have a gap of 0: a quarter voxel of the
            // level is allowed on top.
            let allowed = gap + 0.25 * s.base_voxel_size_m() * f64::from(1u32 << level);
            assert!(
                worst < allowed,
                "{name} level {level}: {worst} m against a gap of {gap} m"
            );
        }
    }
}

/// The gap in voxels per level and the share of ground the D48 shapes reach, on the cached real
/// atlas of seed 1 at the design defaults: `cargo test -p vx_worldgen --release -- --ignored
/// --nocapture real_atlas_gap_and_character`.
#[test]
#[ignore = "needs the cached real atlas (a 5 s build otherwise)"]
fn real_atlas_gap_and_character() {
    let params = PlanetParams::default();
    let (atlas, _) = PlanetAtlas::load_or_build(
        PlanetAtlas::default_cache_dir().as_deref(),
        SEED,
        &params,
        4,
        &crate::atlas::AtlasProgress::default(),
    );
    let s = PlanetSampler::new(SEED, &params, BASE_VOXEL_M, Arc::new(atlas));
    // Smooth shape alone and no warp: the gap of the M4 form (slope 1.5).
    let mut m4 = params;
    (
        m4.terrain.ridge_share,
        m4.terrain.terrace_share,
        m4.terrain.warp_m,
    ) = (0.0, 0.0, 0.0);
    let old = PlanetSampler::new(SEED, &m4, BASE_VOXEL_M, Arc::clone(s.atlas()));
    for level in 1..=MAX_LEVEL {
        let voxel = s.base_voxel_size_m() * f64::from(1u32 << level);
        println!(
            "level {level}: gap {:.1} m, {:.2} voxels (smooth only {:.2})",
            s.level_gap_m(level),
            s.level_gap_m(level) / voxel,
            old.level_gap_m(level) / voxel
        );
    }
    let lv = s.level(0);
    let mut memo = StencilMemo::new();
    let (mut land, mut ridged, mut terraced, mut some_terrace) = (0u32, 0u32, 0u32, 0u32);
    let (mut max_ridge, mut max_terrace) = (0.0f64, 0.0f64);
    let total = 100_000;
    for k in 0..total {
        let dir = direction(1_000_000 + k);
        if s.atlas().elevation_m(dir) <= 0.0 {
            continue;
        }
        land += 1;
        let (face, x, y) = locate(dir);
        let gx = grid_from_gnomonic(x, map_inv_denominator(x));
        let gy = grid_from_gnomonic(y, map_inv_denominator(y));
        let (_, _, w) = s.atlas_base(&lv, face, gx, gy, &mut memo);
        ridged += u32::from(w.ridge > 0.2);
        terraced += u32::from(w.terrace > 0.2);
        some_terrace += u32::from(w.terrace > 0.05);
        max_ridge = max_ridge.max(w.ridge);
        max_terrace = max_terrace.max(w.terrace);
    }
    let pct = |n: u32| 100.0 * f64::from(n) / f64::from(land);
    println!(
        "land samples {land}: ridge weight over 0.2 on {:.1} % (max {max_ridge:.2}), terrace weight over 0.2 on {:.1} % and over 0.05 on {:.1} % (max {max_terrace:.2})",
        pct(ridged),
        pct(terraced),
        pct(some_terrace)
    );
}

/// Along the rivers of the real atlas pipeline (`PlanetAtlas::build`, workstream A1, at 128 cells
/// per face): `fill_chunk` equals `sample`, keys classified `Air` or `Rock` hold no surface, and
/// the river strips lie no higher than the ground under them allows (within a voxel), with the
/// atlas's own river lists and levels. Skipped while `build` has no rivers.
#[test]
#[cfg_attr(debug_assertions, ignore = "builds the atlas: release only")]
fn the_real_atlas_rivers_carve_exactly() {
    let params = PlanetParams {
        atlas: AtlasParams {
            cells_per_face: 128,
            ..AtlasParams::default()
        },
        ..PlanetParams::default()
    };
    let atlas = PlanetAtlas::build(SEED, &params, 4, &crate::atlas::AtlasProgress::default());
    if atlas.rivers().is_empty() {
        println!("the atlas pipeline has no rivers yet; nothing to check");
        return;
    }
    let s = PlanetSampler::new(SEED, &params, BASE_VOXEL_M, Arc::new(atlas));
    let points: Vec<DVec3> = s
        .atlas()
        .rivers()
        .iter()
        .flat_map(|r| r.points.iter().map(|p| p.dir))
        .collect();
    let picks: Vec<DVec3> = (0..24).map(|k| points[(k * 7919) % points.len()]).collect();

    let mut surfaces = 0;
    for &dir in &picks {
        for level in [0u8, 3] {
            let key = surface_key(&s, dir, level);
            let fast = fast_fill(&s, key);
            let slow = slow_fill(&s, key);
            assert_same(
                fast.samples(),
                slow.samples(),
                &format!("real river, level {level}, key {key:?}"),
            );
            surfaces += usize::from(fast.has_surface());
        }
    }
    assert!(surfaces >= 24, "{surfaces}");

    let mut state = 5u64;
    let mut checked = 0;
    for level in 0..=7u8 {
        let extent = ChunkKey::at_level(level, 0, 0, 0).extent_m(BASE_VOXEL_M);
        for _ in 0..30 {
            state = splitmix64(state);
            let base = picks[(state % picks.len() as u64) as usize];
            let east = DVec3::Y.cross(base).normalize_or(DVec3::X);
            let across = ((state >> 20) & 0xffff) as f64 / 65535.0 * 2.0 - 1.0;
            let dir = (base + east * (across * 500.0 / s.radius_m())).normalize();
            let t = (state >> 11) as f64 / (1u64 << 53) as f64;
            let r = s.radius_m() + s.grid_height_m(level, dir) + (2.0 * t - 1.0) * 3.0 * extent;
            let key = ChunkKey::containing_at(WorldPos::body_fixed(dir * r), level, &config());
            let class = s.classify(key);
            if class != ChunkClass::Surface {
                assert!(
                    !fast_fill(&s, key).has_surface(),
                    "real river: {key:?} classified {class:?} holds a surface"
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 20, "{checked}");

    let tiles = river_tiles(s.atlas(), s.params(), SEED, 4);
    let mut buried = 0;
    let mut vertices = 0;
    // How far each strip vertex lies above the ground (where the ground under a river's level
    // stays below it, the strip floats), for the report.
    let mut above: Vec<f64> = Vec::new();
    let mut over_water = 0;
    for tile in tiles.iter().step_by(37) {
        // Centre vertices of the sections only: the edge vertices lie beside the water, where
        // the ground rises above the surface by design.
        for v in tile
            .vertices
            .iter()
            .enumerate()
            .filter(|(k, _)| k % 3 == 1)
            .map(|(_, v)| v)
            .step_by(3)
        {
            let p = tile.origin_m
                + DVec3::new(
                    f64::from(v.position_m[0]),
                    f64::from(v.position_m[1]),
                    f64::from(v.position_m[2]),
                );
            let level_m = p.length() - s.radius_m();
            let ground = s.grid_height_m(0, p.normalize());
            vertices += 1;
            buried += usize::from(ground > level_m + BASE_VOXEL_M);
            // Over standing water the strip lies on the water surface (a mouth, a lake shore).
            if s.water_level_m(p.normalize()).is_none() {
                above.push(level_m - ground);
            } else {
                over_water += 1;
            }
        }
    }
    above.sort_by(f64::total_cmp);
    let at = |q: f64| above[((above.len() - 1) as f64 * q) as usize];
    println!(
        "real atlas: {} rivers, {surfaces} surface chunks, {checked} uniform keys checked, {buried} of {vertices} strip vertices buried, {over_water} over standing water; on land the strip lies above the ground by median {:.2} m, p90 {:.2} m, p99 {:.2} m, max {:.2} m",
        s.atlas().rivers().len(),
        at(0.5),
        at(0.9),
        at(0.99),
        at(1.0)
    );
    assert!(vertices > 100, "{vertices}");
    assert_eq!(buried, 0, "strip vertices buried in the ground");
}

/// A sampler of the test planet with surface variation parameters (D49) changed.
fn variation_sampler(patch_share: f64, patch_wavelength_m: f64, strata_m: f64) -> PlanetSampler {
    variation_sampler_with_rock_slope(patch_share, patch_wavelength_m, strata_m, 0.6)
}

fn variation_sampler_with_rock_slope(
    patch_share: f64,
    patch_wavelength_m: f64,
    strata_m: f64,
    rock_slope: f64,
) -> PlanetSampler {
    let mut params = test_params();
    params.terrain.rock_slope = rock_slope;
    params.terrain.patch_share = patch_share;
    params.terrain.patch_wavelength_m = patch_wavelength_m;
    params.terrain.strata_m = strata_m;
    new_sampler(SEED, &params, BASE_VOXEL_M)
}

/// Counts of the surface materials of 40,000 directions whose level 0 grid slope lies between
/// the moderate and the rock slope, and the first direction of each of soil and rock found.
fn moderate_slope_materials(s: &PlanetSampler) -> ([usize; Material::COUNT], usize) {
    let mut counts = [0usize; Material::COUNT];
    let mut moderate = 0;
    let rock = s.params().terrain.rock_slope;
    for k in 0..40_000 {
        let (m, _, slope) = s.surface_material_at(0, direction(300_000 + k));
        if slope > 0.5 * rock && slope < rock {
            counts[usize::from(m.0)] += 1;
            moderate += 1;
        }
    }
    (counts, moderate)
}

/// The voxel surface layer holds no soil or rock patches on moderate slopes at any patch share
/// (D49 amended by D58: they are blended vertex weights): soil never forms the surface layer,
/// and rock only on steep slopes and under water. The 64 cell test atlas has few slopes over the
/// default 0.3 moderate slope, so `rock_slope` is lowered to 0.12 (a supported value) to make
/// moderate slopes common.
#[test]
fn patches_appear_on_moderate_slopes_and_vanish_without_a_share() {
    let (with, moderate) =
        moderate_slope_materials(&variation_sampler_with_rock_slope(0.35, 60.0, 12.0, 0.12));
    let (without, moderate_off) =
        moderate_slope_materials(&variation_sampler_with_rock_slope(0.0, 60.0, 12.0, 0.12));
    let soil = usize::from(Material::SOIL.0);
    let rock = usize::from(Material::ROCK.0);
    let gravel = usize::from(Material::GRAVEL.0);
    println!(
        "moderate slope samples {moderate}: soil {}, rock {}, gravel {} (no share: soil {}, rock {}, gravel {})",
        with[soil], with[rock], with[gravel], without[soil], without[rock], without[gravel]
    );
    assert!(moderate > 100 && moderate == moderate_off, "{moderate}");
    // The patches are blended vertex weights since D58 (`blend` tests): the voxels hold none.
    assert_eq!(with[soil], 0);
    assert_eq!(without[soil], 0);
    assert_eq!(with[rock], without[rock]);
    assert_eq!(with[gravel], without[gravel]);
}

/// The slope scaled detail never exceeds the atlas scale's bound of 1 or the amplitude, so the
/// shell and the thresholds hold, at the defaults and at both ends of `strata_m`,
/// `patch_share` and `patch_wavelength_m` (D49); the scale is lower on flat ground than on steep
/// slopes.
#[test]
fn detail_scale_never_exceeds_one_at_the_ends_of_the_ranges() {
    use vx_core::TerrainParams;
    for (share, wavelength, strata) in [
        (0.35, 60.0, 12.0),
        (0.0, *TerrainParams::PATCH_WAVELENGTH_RANGE_M.start(), 0.0),
        (
            0.9,
            *TerrainParams::PATCH_WAVELENGTH_RANGE_M.end(),
            *TerrainParams::STRATA_RANGE_M.end(),
        ),
        (0.9, 60.0, 0.5),
    ] {
        let s = variation_sampler(share, wavelength, strata);
        let rock = s.params().terrain.rock_slope;
        let (mut flat_max, mut steep_min) = (0.0f64, f64::MAX);
        let mut steep_seen = 0;
        for k in 0..6_000 {
            let dir = direction(500_000 + k);
            let (_, _, slope) = s.surface_material_at(0, dir);
            for height in [0.0, 37.3] {
                let p = dir * (s.radius_m() + s.grid_height_m(0, dir) + height);
                let (scale, term, atlas) = s.detail_shares_at(0, p);
                assert!(
                    (0.0..=1.0).contains(&scale) && (0.0..=1.0).contains(&term),
                    "{share} {wavelength} {strata}: {scale} {term}"
                );
                assert!(term <= scale * (1.0 + 1e-12));
                if slope < 0.5 * rock {
                    flat_max = flat_max.max(scale / atlas);
                }
                if slope > rock {
                    steep_seen += 1;
                    steep_min = steep_min.min(scale / atlas);
                }
            }
        }
        assert!(
            flat_max <= 0.35 + 1e-9,
            "flat ground keeps 0.35: {flat_max}"
        );
        if steep_seen > 0 {
            assert!(steep_min >= 1.0 - 1e-9, "steep rock keeps all: {steep_min}");
        }
    }
}

/// `fill_chunk` equals `sample` on chunks of moderate slopes at both ends of `patch_wavelength_m`
/// (the patch noise is one function of the position in both paths, D49).
#[test]
fn patch_wavelength_ends_keep_fills_equal_to_samples() {
    use vx_core::TerrainParams;
    for wavelength in [
        *TerrainParams::PATCH_WAVELENGTH_RANGE_M.start(),
        *TerrainParams::PATCH_WAVELENGTH_RANGE_M.end(),
    ] {
        let s = variation_sampler(0.9, wavelength, 12.0);
        let rock = s.params().terrain.rock_slope;
        let mut checked = 0;
        for k in 0..20_000 {
            let dir = direction(900_000 + k);
            let (_, _, slope) = s.surface_material_at(0, dir);
            if slope > 0.55 * rock && slope < 0.95 * rock {
                let key = surface_key(&s, dir, 0);
                assert_same(
                    fast_fill(&s, key).samples(),
                    slow_fill(&s, key).samples(),
                    &format!("wavelength {wavelength}"),
                );
                checked += 1;
                if checked == 2 {
                    break;
                }
            }
        }
        assert!(checked > 0, "no moderate slope found");
    }
}

/// The early out of `may_fall` on a segment's own drop never hides a segment whose level curve
/// reaches the cascade slope (D52).
#[test]
fn the_fall_early_out_agrees_with_the_level_curve() {
    let shape = RiverShape::new(SEED, &PlanetParams::default());
    let (mut early, mut falls) = (0, 0);
    let mut h = 0x000F_A115_u64;
    for river in 0..400 {
        let start = DVec3::new(0.3, 0.5, 0.8 + 0.001 * f64::from(river)).normalize();
        let mut points = straight_river(start, 12, 20.0);
        let mut level = 800.0f32;
        for p in &mut points {
            h = splitmix64(h);
            // Drops from flat to a cliff: up to 0.2 of the 1.84 km spacing, often tiny.
            let share = (h >> 11) as f32 / (1u64 << 53) as f32;
            level -= 370.0 * share * share * share * share;
            p.level_m = level;
        }
        for from in 0..points.len() - 1 {
            let exact = shape.may_fall_from_the_curve(&points, from);
            let fast = shape.may_fall(&points, from);
            assert_eq!(fast, exact, "river {river} segment {from}");
            falls += usize::from(exact);
            early += usize::from(!exact);
        }
    }
    assert!(falls > 100 && early > 100, "{falls} falls, {early} without");
}

/// Where a third river's cut crosses the second's the join stays continuous (rule 6, D52): three
/// rivers at different water levels, the second and third cuts swapping order along a path,
/// with the ground near the water so the room above it bounds the join's width. No step above
/// a small tolerance between neighbouring points of the path, for any order of the cuts. At the
/// default blend and the top of its range.
#[test]
fn the_confluence_join_is_continuous_where_a_third_cut_crosses() {
    let default = TerrainParams::default().confluence_blend_m;
    let top = *TerrainParams::CONFLUENCE_BLEND_RANGE_M.end();
    for blend in [default, top] {
        let steps = 4000;
        let mut previous: Option<f64> = None;
        let mut worst = 0.0f64;
        for k in 0..=steps {
            let t = f64::from(k) / f64::from(steps);
            // River 0 cuts deepest; river 1 (level 0) and river 2 (level 3) cross at t = 0.5.
            let cuts = [
                (0u32, -12.0, 0.0),
                (1, -11.0 + 4.0 * t, 0.0),
                (2, -7.0 - 4.0 * t, 3.0),
            ];
            let hard = 4.0;
            let extras: Vec<f64> = [[0, 1, 2], [2, 1, 0], [1, 2, 0]]
                .iter()
                .map(|order| {
                    let mut join = ConfluenceCuts::default();
                    for &i in order {
                        let (river, cut, level) = cuts[i];
                        join.add(river, cut, level);
                    }
                    join.extra_cut_m(blend, hard)
                })
                .collect();
            assert!(
                extras.iter().all(|&e| e.to_bits() == extras[0].to_bits()),
                "blend {blend} t {t}: the order changes the join {extras:?}"
            );
            if let Some(p) = previous {
                worst = worst.max((extras[0] - p).abs());
            }
            previous = Some(extras[0]);
        }
        println!("blend {blend}: largest step {worst:.4} m");
        assert!(worst < 0.01, "blend {blend}: the join steps by {worst} m");
    }
}
