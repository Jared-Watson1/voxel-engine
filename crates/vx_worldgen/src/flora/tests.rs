use std::sync::{Arc, OnceLock};
use std::time::Instant;

use glam::DVec3;
use vx_core::{AtlasParams, FloraParams, PlanetParams, WorldConfig, WorldPos};
use vx_voxel::{Brush, BrushOp, BrushShape, Chunk, ChunkKey, Material};

use super::scatter::{Ground, Placed, Rules, Site};
use super::stand::{cover_at, density_at};
use super::*;
use crate::PlanetAtlas;
use crate::seed::splitmix64;

const SEED: u64 = 1;
const BASE_VOXEL_M: f64 = 1.0;

fn params() -> PlanetParams {
    PlanetParams {
        atlas: AtlasParams {
            cells_per_face: 64,
            ..AtlasParams::default()
        },
        ..PlanetParams::default()
    }
}

fn new_sampler(capacity_tiles: usize) -> PlanetSampler {
    let p = params();
    PlanetSampler::with_cache_capacity(
        SEED,
        &p,
        BASE_VOXEL_M,
        Arc::new(PlanetAtlas::placeholder(SEED, &p)),
        capacity_tiles,
    )
}

fn sampler() -> &'static PlanetSampler {
    static S: OnceLock<PlanetSampler> = OnceLock::new();
    S.get_or_init(|| new_sampler(65_536))
}

fn flora() -> &'static Flora {
    static F: OnceLock<Flora> = OnceLock::new();
    F.get_or_init(|| Flora::new(SEED, &FloraParams::default()))
}

fn config() -> WorldConfig {
    WorldConfig {
        voxel_size_m: BASE_VOXEL_M,
        ..WorldConfig::default()
    }
}

fn direction(hash: u64) -> DVec3 {
    let a = splitmix64(hash);
    let b = splitmix64(a);
    let c = splitmix64(b);
    let unit = |h: u64| (h >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
    DVec3::new(unit(a), unit(b), unit(c)).normalize_or(DVec3::Y)
}

/// A direction on land where `want` holds for the site of the level 0 surface.
fn find_site(want: impl Fn(&Site) -> bool) -> DVec3 {
    let s = sampler();
    let rules = Rules::new(s, flora().params());
    let mut memo = crate::ground::GroundMemo::new();
    for k in 0..200_000u64 {
        let d = direction(k ^ 0xF10A);
        let p = d * (s.radius_m() + s.height_m(d));
        let site = rules.site(s, p, 0.0, None, &mut memo);
        if want(&site) {
            return d;
        }
    }
    panic!("no site found on the test planet");
}

/// A temperate forest direction.
fn forest() -> DVec3 {
    static D: OnceLock<DVec3> = OnceLock::new();
    *D.get_or_init(|| {
        let rules = Rules::new(sampler(), flora().params());
        // In a closed stand of the stand field (D71), not one of its clearings.
        find_site(|s| {
            matches!(s.ground, Ground::Grass(0))
                && (6.0..16.0).contains(&s.temperature_c)
                && s.moisture > 0.65
                && super::stand::stand_at(s.p.normalize(), s, &rules).canopy > 0.8
        })
    })
}

/// The level `level` key holding the surface along `dir` and its neighbours within `reach`.
fn keys_around(dir: DVec3, level: u8, reach: i32) -> Vec<ChunkKey> {
    let s = sampler();
    let p = dir * (s.radius_m() + s.height_m(dir));
    let key = ChunkKey::containing_at(WorldPos::body_fixed(p), level, &config());
    let mut out = Vec::new();
    for dz in -reach..=reach {
        for dy in -reach..=reach {
            for dx in -reach..=reach {
                out.push(key.offset(dx, dy, dz));
            }
        }
    }
    out
}

/// The chunk at `key` as its generate job leaves it: filled, then the edits applied.
fn chunk(s: &PlanetSampler, key: ChunkKey, edits: &[Brush]) -> Chunk {
    let mut c = Chunk::new(key, BASE_VOXEL_M);
    s.fill_chunk(&mut c);
    for b in edits {
        b.apply(&mut c);
    }
    c
}

fn placed_by(f: &Flora, s: &PlanetSampler, key: ChunkKey, edits: &[Brush]) -> Vec<Placed> {
    let mut stats = ScatterStats::default();
    f.placed(s, &chunk(s, key, edits), BASE_VOXEL_M, edits, &mut stats)
}

fn placed(s: &PlanetSampler, key: ChunkKey, edits: &[Brush]) -> Vec<Placed> {
    placed_by(flora(), s, key, edits)
}

/// The bits of a placed list, sorted, for comparing sets.
fn bits(list: &[Placed]) -> Vec<([u64; 3], u8, u8, u8)> {
    let mut out: Vec<_> = list
        .iter()
        .map(|p| {
            (
                [p.p.x.to_bits(), p.p.y.to_bits(), p.p.z.to_bits()],
                p.model,
                p.yaw,
                p.scale,
            )
        })
        .collect();
    out.sort_unstable();
    out
}

#[test]
fn models_are_deterministic_per_seed_and_differ_between_seeds() {
    let again = Flora::new(SEED, &FloraParams::default());
    assert_eq!(flora().models(), again.models());
    let other = Flora::new(SEED + 1, &FloraParams::default());
    assert_eq!(flora().models().len(), other.models().len());
    let differ = flora()
        .models()
        .iter()
        .zip(other.models())
        .filter(|(a, b)| a.lods[0] != b.lods[0])
        .count();
    assert!(
        differ > flora().models().len() / 2,
        "only {differ} models differ"
    );
}

#[test]
fn every_model_has_faces_and_each_coarser_level_has_fewer() {
    let f = flora();
    let variants = f.params().variants as usize;
    let expected: usize = Species::ALL.iter().map(|s| s.kinds() * variants).sum();
    assert_eq!(f.models().len(), expected);
    for (i, m) in f.models().iter().enumerate() {
        assert!(
            !m.lods.is_empty() && m.lods[0].triangles() > 0,
            "model {i} is empty"
        );
        assert!(m.lods.len() <= m.species.lods());
        for pair in m.lods.windows(2) {
            assert!(
                pair[1].triangles() <= pair[0].triangles(),
                "{:?} {}: a coarser level has more faces",
                m.species,
                m.variant
            );
        }
        assert!(m.height_m > 0.0 && m.radius_m > 0.0);
        assert_eq!(
            usize::from(f.model_index(m.species, usize::from(m.kind), usize::from(m.variant))),
            i
        );
    }
    // Natural proportions (D63): tall conifers, broadleaf trees of several metres, knee high
    // grass.
    let tallest = |s: Species| {
        f.models()
            .iter()
            .filter(|m| m.species == s)
            .map(|m| m.height_m)
            .fold(0.0, f64::max)
    };
    assert!((15.0..26.0).contains(&tallest(Species::Conifer)));
    assert!((10.0..16.0).contains(&tallest(Species::Broadleaf)));
    assert!(tallest(Species::Grass) < 1.0);
    // The full detail trees stay within a few thousand triangles (the frame budget, D59).
    let heaviest = f
        .models()
        .iter()
        .map(|m| m.lods[0].triangles())
        .max()
        .unwrap();
    assert!(heaviest < 12_000, "heaviest model {heaviest} triangles");
}

#[test]
fn a_forest_chunk_grows_trees_and_ground_plants() {
    let s = sampler();
    let mut by_layer = [0usize; 4];
    for key in keys_around(forest(), 0, 1) {
        for p in placed(s, key, &[]) {
            by_layer[p.layer as usize] += 1;
        }
    }
    assert!(by_layer[Layer::Tree as usize] > 20, "{by_layer:?}");
    assert!(by_layer[Layer::Ground as usize] > 200, "{by_layer:?}");
}

#[test]
fn the_scatter_is_the_same_for_any_thread_count_cache_and_visit_order() {
    let keys = keys_around(forest(), 0, 1);
    let reference: Vec<Vec<Placed>> = {
        let s = new_sampler(65_536);
        keys.iter().map(|&k| placed(&s, k, &[])).collect()
    };
    assert!(reference.iter().map(Vec::len).sum::<usize>() > 0);
    for capacity in [4, 65_536] {
        let s = new_sampler(capacity);
        let mut order: Vec<usize> = (0..keys.len()).collect();
        order.sort_by_key(|&i| splitmix64(i as u64 ^ capacity as u64));
        let results: Vec<(usize, Vec<Placed>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = order
                .chunks(order.len().div_ceil(7))
                .map(|part| {
                    let s = &s;
                    let keys = &keys;
                    scope.spawn(move || {
                        part.iter()
                            .map(|&i| (i, placed(s, keys[i], &[])))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        });
        for (i, list) in results {
            assert_eq!(
                list, reference[i],
                "key {:?} with {capacity} tiles",
                keys[i]
            );
        }
    }
}

#[test]
fn a_parent_scatters_exactly_what_its_children_do() {
    let s = sampler();
    let params = flora().params();
    let mut compared = 0;
    for parent in keys_around(forest(), 1, 1) {
        let level = u32::from(parent.level);
        let shared = |p: &Placed| params.max_levels[p.layer as usize] >= level;
        let from_parent: Vec<Placed> = placed(s, parent, &[]).into_iter().filter(shared).collect();
        let from_children: Vec<Placed> = parent
            .children()
            .unwrap()
            .iter()
            .flat_map(|&c| placed(s, c, &[]))
            .filter(shared)
            .collect();
        assert_eq!(
            bits(&from_parent),
            bits(&from_children),
            "parent {parent:?}"
        );
        compared += from_parent.len();
    }
    assert!(compared > 0);
}

#[test]
fn the_far_levels_scatter_the_kept_share_of_the_same_trees() {
    // M4.8 V: a chunk above the trees' own levels holds exactly its children's trees whose
    // thinning roll is under the level's share, with the same place, model, yaw and scale, so
    // a tree does not move when its chunk's level or its representation changes.
    let s = sampler();
    let f = flora();
    let mut compared = 0;
    for level in [3u8, 4] {
        let keep = f.level_keep(u32::from(level));
        assert!(
            keep > 0.0 && keep <= f.level_keep(u32::from(level) - 1),
            "{level}"
        );
        for parent in keys_around(forest(), level, 0) {
            let started = Instant::now();
            let from_parent = placed(s, parent, &[]);
            eprintln!(
                "level {level}: {} far trees in {:.1} ms",
                from_parent.len(),
                started.elapsed().as_secs_f64() * 1e3
            );
            assert!(from_parent.iter().all(|p| p.layer == Layer::Tree));
            let from_children: Vec<Placed> = parent
                .children()
                .unwrap()
                .iter()
                .flat_map(|&c| placed(s, c, &[]))
                .filter(|p| p.layer == Layer::Tree && vx_core::flora::thin_roll(p.yaw) < keep)
                .collect();
            assert_eq!(
                bits(&from_parent),
                bits(&from_children),
                "parent {parent:?}"
            );
            compared += from_parent.len();
        }
    }
    assert!(compared > 0);
    assert_eq!(f.level_keep(5), 0.0);
}

#[test]
fn neighbouring_chunks_share_out_the_candidates_without_doubles() {
    let s = sampler();
    let mut all: Vec<Placed> = Vec::new();
    for key in keys_around(forest(), 0, 1) {
        let (lo, hi) = key.bounds_m(BASE_VOXEL_M);
        for p in placed(s, key, &[]) {
            assert!(p.p.cmpge(lo).all() && p.p.cmplt(hi).all());
            all.push(p);
        }
    }
    let b = bits(&all);
    let mut unique = b.clone();
    unique.dedup();
    assert_eq!(unique.len(), b.len(), "an instance was emitted twice");
}

#[test]
fn nothing_grows_under_water_on_snow_ice_beach_or_steep_rock() {
    let s = sampler();
    let rules = Rules::new(s, flora().params());
    let mut memo = crate::ground::GroundMemo::new();
    let mut checked = 0;
    let mut mismatched = 0;
    for k in 0..400u64 {
        let d = direction(k ^ 0x5CA7);
        for key in keys_around(d, 0, 0) {
            for p in placed(s, key, &[]) {
                let site = rules.site(s, p.p, 0.0, None, &mut memo);
                let up = p.p.normalize();
                if let Some(level) = s.water_level_m(up) {
                    assert!(site.altitude_m >= level, "under water at {:?}", p.p);
                }
                // The site at slope 0: what does not depend on the slope (steep rock is the
                // sampler's material check below).
                assert!(
                    !matches!(site.ground, Ground::Water | Ground::Snow | Ground::Beach),
                    "{:?} at {:?}",
                    site.ground,
                    p.p
                );
                checked += 1;
                // The sampler's own surface layer under the plant (D34).
                let material = s.sample(p.p - up * 0.4, 0).1;
                let species = flora().models()[usize::from(p.model)].species;
                let bare = [
                    Material::SNOW,
                    Material::ICE,
                    Material::BASALT,
                    Material::MUD,
                ];
                if bare.contains(&material)
                    || (material == Material::ROCK && species != Species::Boulder)
                    || (material == Material::SAND
                        && !matches!(species, Species::Cactus | Species::Boulder | Species::Shrub))
                {
                    mismatched += 1;
                }
            }
        }
    }
    assert!(checked > 100, "only {checked} instances checked");
    // Borders where the direct node function and the node grid disagree on a threshold.
    eprintln!("{mismatched} of {checked} on bare ground");
    assert!(
        mismatched * 200 <= checked,
        "{mismatched} of {checked} on bare ground"
    );
}

#[test]
fn tree_density_rises_with_moisture_and_falls_above_the_tree_line() {
    let rules = Rules::new(sampler(), flora().params());
    let site = |t: f64, m: f64, growing: f64| Site {
        mud: false,
        p: DVec3::Y,
        slope: 0.05,
        altitude_m: 100.0,
        temperature_c: t,
        growing_c: growing,
        moisture: m,
        ground: Ground::Grass(0),
        ridge: 0.0,
    };
    let mut last = 0.0;
    for m in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0] {
        let d = rules.tree_potential(&site(10.0, m, 15.0));
        assert!(d >= last, "density falls with moisture at {m}");
        last = d;
    }
    assert!(last > 0.8);
    assert!(rules.tree_potential(&site(10.0, 0.0, 15.0)) < 0.05);
    let line = flora().params().tree_line_c;
    assert_eq!(rules.tree_potential(&site(2.0, 0.9, line - 2.0)), 0.0);
    assert!(rules.tree_potential(&site(2.0, 0.9, line + 2.0)) > 0.8);
    let mut steep = site(10.0, 0.9, 15.0);
    steep.slope = 0.59;
    assert!(rules.tree_potential(&steep) < 0.01);
    let mut snow = site(10.0, 0.9, 15.0);
    snow.ground = Ground::Snow;
    assert_eq!(rules.tree_potential(&snow), 0.0);
    // The erosion filter's spurs thin a half open wood, its gullies thicken it (D54).
    let (mut spur, mut gully) = (site(10.0, 0.45, 15.0), site(10.0, 0.45, 15.0));
    (spur.ridge, gully.ridge) = (1.0, -1.0);
    let open = rules.tree_potential(&site(10.0, 0.45, 15.0));
    assert!(rules.tree_potential(&spur) < open && open < rules.tree_potential(&gully));
}

#[test]
fn an_edit_clears_the_plants_it_reaches() {
    let s = sampler();
    let key = keys_around(forest(), 0, 0)[0];
    let before = placed(s, key, &[]);
    assert!(!before.is_empty());
    let centre = before[before.len() / 2].p;
    let brush = Brush {
        shape: BrushShape::Sphere {
            centre: WorldPos::body_fixed(centre),
            radius_m: 4.0,
        },
        op: BrushOp::Dig,
    };
    let after = placed(s, key, &[brush]);
    assert!(after.len() < before.len());
    assert!(after.iter().all(|p| (p.p - centre).length() > 4.0));
}

#[test]
fn packed_instances_round_trip_their_place() {
    let s = sampler();
    let key = keys_around(forest(), 0, 0)[0];
    let list = placed(s, key, &[]);
    let packed = super::scatter::pack(key, BASE_VOXEL_M, &list);
    let origin = key.origin_m(BASE_VOXEL_M);
    for (p, q) in list.iter().zip(&packed) {
        let local = DVec3::from_array(q.position_voxels());
        let back = origin + local * key.voxel_size_m(BASE_VOXEL_M);
        assert!((back - p.p).length() < 1.0e-3);
        assert_eq!(q.model(), p.model);
    }
}

/// The far canopy's density skips the fields that cannot reach it (M4.8 perf): the same bits as
/// the full cover's, with and without band limiting, inside and outside the forests.
#[test]
fn the_density_alone_equals_the_density_of_the_full_cover() {
    let s = sampler();
    let rules = Rules::new(s, flora().params());
    let mut memo = crate::ground::GroundMemo::new();
    let (mut bare, mut wooded) = (0, 0);
    for k in 0..20_000u64 {
        let d = direction(k ^ 0xDE45);
        let p = d * (s.radius_m() + s.height_m(d));
        let site = rules.site(s, p, 0.3 * (k % 4) as f64, None, &mut memo);
        for spacing_m in [0.0, 1.0, 16.0, 128.0, 1024.0] {
            let full = cover_at(d, &site, &rules, spacing_m);
            let alone = density_at(d, &site, &rules, spacing_m);
            assert_eq!(alone.to_bits(), full.density.to_bits(), "{k} {spacing_m}");
            if full.canopy > 0.0 {
                wooded += 1;
            } else {
                bare += 1;
            }
        }
    }
    assert!(bare > 1000 && wooded > 1000, "{bare} bare, {wooded} wooded");
}

#[test]
fn the_canopy_follows_the_tree_density_and_is_shared_on_chunk_faces() {
    let s = sampler();
    let rules = Rules::new(s, flora().params());
    let mut memo = crate::ground::GroundMemo::new();
    let d = forest();
    let p = d * (s.radius_m() + s.height_m(d));
    let site = rules.site(s, p, 0.0, Some(d), &mut memo);
    assert!(rules.canopy(&site, 0.0) > 0.5);
    // The blend writes it into the mesh (the seam tests of the blend compare it across faces).
    for level in [0u8, 3] {
        let key = ChunkKey::containing_at(WorldPos::body_fixed(p), level, &config());
        let mesh = crate::mesh_surface_chunk(
            s,
            &chunk(s, key, &[]),
            &[None, None, None, None, None, None],
        );
        let covered = mesh.vertices.iter().filter(|v| v.canopy() > 7).count();
        assert!(
            covered * 2 > mesh.vertices.len(),
            "level {level}: {covered} of {} vertices under a canopy",
            mesh.vertices.len()
        );
    }
}

#[test]
fn the_range_ends_of_every_parameter_build_and_scatter() {
    let s = sampler();
    let key = keys_around(forest(), 0, 0)[0];
    let count = |params: &FloraParams| placed_by(&Flora::new(SEED, params), s, key, &[]).len();
    let base = FloraParams {
        variants: 1,
        ..FloraParams::default()
    };
    for voxel_m in [
        *FloraParams::VOXEL_RANGE_M.start(),
        *FloraParams::VOXEL_RANGE_M.end(),
    ] {
        let f = Flora::new(SEED, &FloraParams { voxel_m, ..base });
        assert!(f.models().iter().all(|m| m.lods[0].triangles() > 0));
    }
    let f = Flora::new(
        SEED,
        &FloraParams {
            variants: 8,
            ..FloraParams::default()
        },
    );
    assert_eq!(
        f.models().len(),
        8 * Species::ALL.iter().map(|s| s.kinds()).sum::<usize>()
    );
    assert_eq!(count(&FloraParams { cover: 0.0, ..base }), 0);
    assert!(count(&FloraParams { cover: 2.0, ..base }) >= count(&base));
    for end in [0, 1] {
        let spacing_m = FloraParams::SPACING_RANGES_M
            .clone()
            .map(|r| if end == 0 { *r.start() } else { *r.end() });
        let n = count(&FloraParams { spacing_m, ..base });
        if end == 0 {
            assert!(n > count(&base));
        }
        let level = [
            *FloraParams::LEVEL_RANGE.start(),
            *FloraParams::LEVEL_RANGE.end(),
        ][end];
        count(&FloraParams {
            max_levels: [level; 4],
            ..base
        });
    }
    let trees = |tree_line_c: f64| {
        let f = Flora::new(
            SEED,
            &FloraParams {
                tree_line_c,
                ..base
            },
        );
        placed_by(&f, s, key, &[])
            .iter()
            .filter(|p| p.layer == Layer::Tree)
            .count()
    };
    assert!(
        trees(*FloraParams::TREE_LINE_RANGE_C.end())
            <= trees(*FloraParams::TREE_LINE_RANGE_C.start())
    );
    for season_amplitude_c in [
        *FloraParams::SEASON_RANGE_C.start(),
        *FloraParams::SEASON_RANGE_C.end(),
    ] {
        count(&FloraParams {
            season_amplitude_c,
            ..base
        });
    }
    let steep = count(&FloraParams {
        slope_share: *FloraParams::SLOPE_SHARE_RANGE.start(),
        ..base
    });
    let gentle = count(&FloraParams {
        slope_share: *FloraParams::SLOPE_SHARE_RANGE.end(),
        ..base
    });
    assert!(steep <= gentle);
    // The stand field's parameters (D71) at both ends of their ranges; no clearings at all
    // leave at least as many trees in the forest as the widest.
    let with_trees = |params: &FloraParams| {
        placed_by(&Flora::new(SEED, params), s, key, &[])
            .iter()
            .filter(|p| p.layer == Layer::Tree)
            .count()
    };
    for end in [0, 1] {
        let pick = |r: &std::ops::RangeInclusive<f64>| if end == 0 { *r.start() } else { *r.end() };
        with_trees(&FloraParams {
            stand_scale_m: pick(&FloraParams::STAND_SCALE_RANGE_M),
            disturbance_scale_m: pick(&FloraParams::DISTURBANCE_SCALE_RANGE_M),
            max_age_scale: pick(&FloraParams::MAX_AGE_SCALE_RANGE),
            ..base
        });
    }
    let clearings = |clearing_share: f64| {
        with_trees(&FloraParams {
            clearing_share,
            ..base
        })
    };
    assert!(
        clearings(*FloraParams::CLEARING_SHARE_RANGE.start())
            >= clearings(*FloraParams::CLEARING_SHARE_RANGE.end())
    );
    // At level 1 the default's shrubs and ground plants are gone, at level 6 everything.
    assert!(
        placed(s, key.parent(), &[])
            .iter()
            .all(|p| matches!(p.layer, Layer::Tree | Layer::Boulder))
    );
    let mut coarse = key;
    for _ in 0..6 {
        coarse = coarse.parent();
    }
    assert!(placed(s, coarse, &[]).is_empty());
}

#[test]
fn print_model_sizes_and_scatter_cost() {
    let start = Instant::now();
    let f = Flora::new(SEED, &FloraParams::default());
    eprintln!(
        "built {} models in {:.0} ms",
        f.models().len(),
        start.elapsed().as_secs_f64() * 1e3
    );
    for m in f.models() {
        let tris: Vec<String> = m.lods.iter().map(|l| l.triangles().to_string()).collect();
        eprintln!(
            "{:?} kind {} variant {}: h {:.1} m r {:.1} m sink {:.1} m tris {}",
            m.species,
            m.kind,
            m.variant,
            m.height_m,
            m.radius_m,
            m.sink_m,
            tris.join("/")
        );
    }
    // As the game runs it: the chunk's fill first (which caches its level's tiles), then the
    // scatter on surface chunks only; the least of repeated runs, so other load does not count.
    let s = new_sampler(65_536);
    let least = |runs: usize, f: &mut dyn FnMut()| {
        (0..runs)
            .map(|_| {
                let start = Instant::now();
                f();
                start.elapsed().as_secs_f64() * 1e3
            })
            .fold(f64::MAX, f64::min)
    };
    for level in [0u8, 1, 2] {
        let mut stats = ScatterStats::default();
        let (mut fill_ms, mut scatter_ms, mut surface) = (0.0, 0.0, 0);
        for key in keys_around(forest(), level, 1) {
            let mut c = vx_voxel::Chunk::new(key, BASE_VOXEL_M);
            s.clear_height_cache();
            let filled = least(1, &mut || s.fill_chunk(&mut c));
            if !c.has_surface() {
                continue;
            }
            surface += 1;
            fill_ms += filled;
            scatter_ms += least(5, &mut || {
                stats = ScatterStats::default();
                f.placed(&s, &c, BASE_VOXEL_M, &[], &mut stats);
            });
        }
        let n = f64::from(surface.max(1));
        eprintln!(
            "level {level}: cold fill {:.3} ms, warm scatter {:.3} ms per surface key ({surface}), last {stats:?}",
            fill_ms / n,
            scatter_ms / n
        );
    }
}

/// The instances of `key` from `f`'s scatter looking `extra_margin_m` farther around the chunk
/// than the game's.
fn placed_looking_farther(
    f: &Flora,
    s: &PlanetSampler,
    key: ChunkKey,
    extra_margin_m: f64,
) -> Vec<Placed> {
    let c = chunk(s, key, &[]);
    let mut stats = ScatterStats::default();
    scatter::Scatter {
        sampler: s,
        flora: f,
        chunk: &c,
        base_voxel_m: BASE_VOXEL_M,
        edits: &[],
        extra_margin_m,
    }
    .run(&mut stats)
}

#[test]
fn a_chunk_scatters_the_same_however_far_around_it_the_scatter_looks() {
    let s = sampler();
    let rules = Rules::new(s, flora().params());
    let mut memo = crate::ground::GroundMemo::new();
    let mut keys = keys_around(forest(), 0, 1);
    // Barren ground, where boulders crowd the shrubs and ground plants.
    let mut sites = 0;
    for k in 0..200_000u64 {
        let d = direction(k ^ 0x00B0_1DE5);
        let p = d * (s.radius_m() + s.height_m(d));
        let site = rules.site(s, p, 0.0, None, &mut memo);
        if matches!(site.ground, Ground::Gravel | Ground::Grass(2)) {
            keys.extend(keys_around(d, 0, 1));
            sites += 1;
            if sites == 3 {
                break;
            }
        }
    }
    // The design default and the densest the parameters allow, where every layer's margin
    // holds plants that exclude others across the chunk's faces.
    let crowded = Flora::new(
        SEED,
        &FloraParams {
            spacing_m: FloraParams::SPACING_RANGES_M.map(|r| *r.start()),
            cover: *FloraParams::COVER_RANGE.end(),
            ..FloraParams::default()
        },
    );
    for f in [flora(), &crowded] {
        let (mut compared, mut boulders, mut differing) = (0, 0, Vec::new());
        for &key in &keys {
            let near = placed_looking_farther(f, s, key, 0.0);
            let far = placed_looking_farther(f, s, key, 12.0);
            compared += near.len();
            boulders += near.iter().filter(|p| p.layer == Layer::Boulder).count();
            for p in &near {
                assert!(p.exclusion_m <= scatter::max_exclusion_m(p.layer), "{p:?}");
            }
            if bits(&near) != bits(&far) {
                differing.push((key, near.len(), far.len()));
            }
        }
        eprintln!(
            "{compared} instances, {boulders} boulders, {} differ",
            differing.len()
        );
        assert!(
            compared > 1000 && boulders > 10,
            "{compared} instances, {boulders} boulders"
        );
        assert!(differing.is_empty(), "chunks differ: {differing:?}");
    }
}

#[test]
fn each_layer_looks_as_far_as_the_later_layers_reach() {
    use scatter::{layer_margins_m, max_exclusion_m, own_m};
    for mask in 0..16u32 {
        let active: [bool; 4] = std::array::from_fn(|l| mask & (1 << l) != 0);
        let margins = layer_margins_m(active);
        for (k, &earlier) in Layer::ALL.iter().enumerate() {
            let later: Vec<Layer> = Layer::ALL[k + 1..]
                .iter()
                .copied()
                .filter(|l| active[*l as usize])
                .collect();
            if !active[k] || later.is_empty() {
                assert_eq!(margins[k], 0.0, "{active:?}");
                continue;
            }
            // A candidate of a later layer anywhere in its own widened box finds every plant
            // of this layer that could exclude it inside this layer's box.
            for l in later {
                let reach = max_exclusion_m(earlier) + own_m(l);
                assert!(
                    margins[k] >= margins[l as usize] + reach,
                    "{active:?} {k} {l:?}"
                );
            }
        }
    }
    // The tree pass looks past the boulder pass by the boulder's reach to the trees.
    let all = layer_margins_m([true; 4]);
    assert!(all[0] > all[1] + 1.5 && all[1] > all[2] + 3.0, "{all:?}");
}

/// A tree the stand field accepts on the scatter's tree grid (D71), in a square's tangent frame.
#[derive(Debug, Clone, Copy)]
struct SquareTree {
    /// Metres east and north of the square's centre, in its tangent frame.
    at: (f64, f64),
    species: Species,
    age: f64,
    height_m: f64,
}

/// The trees over a square of `side_m` around `dir`, from the scatter's own candidates and
/// acceptance (the stand field, the species, the size by age), without the chunks: the tree
/// layer is the first, so no other layer excludes a tree. The sites are at slope 0. Also the
/// forest support of each 50 m cell's candidates, averaged.
fn square_trees(dir: DVec3, side_m: f64) -> (Vec<SquareTree>, Vec<f64>) {
    let s = sampler();
    let f = flora();
    let params = f.params();
    let rules = Rules::new(s, params);
    let mut memo = crate::ground::GroundMemo::new();
    let centre = dir * (s.radius_m() + s.height_m(dir));
    let east = DVec3::Y.cross(dir).normalize_or(DVec3::X);
    let north = dir.cross(east);
    let half = 0.5 * side_m;
    let cells_per_side = (side_m / 50.0) as usize;
    let mut support = vec![(0.0, 0usize); cells_per_side * cells_per_side];
    let n = scatter::cells(s.radius_m(), params.spacing_m[Layer::Tree as usize]);
    let layer_seed = crate::seed::derive_seed64(SEED, crate::seed::STREAM_SCATTER);
    let reach = DVec3::splat(half + 50.0);
    let mut trees = Vec::new();
    for (face, i_lo, i_hi, j_lo, j_hi) in scatter::cell_ranges(centre - reach, centre + reach, n) {
        for j in j_lo..=j_hi {
            for i in i_lo..=i_hi {
                let (d, hash) = scatter::candidate(layer_seed, n, face, i, j);
                if d.dot(dir) < 0.99 {
                    continue;
                }
                let p = d * (s.radius_m() + s.height_m(d));
                let at = ((p - centre).dot(east), (p - centre).dot(north));
                if at.0.abs() >= half || at.1.abs() >= half {
                    continue;
                }
                let site = rules.site(s, p, 0.0, None, &mut memo);
                let cell = ((at.1 + half) / 50.0) as usize * cells_per_side
                    + ((at.0 + half) / 50.0) as usize;
                if matches!(site.ground, Ground::Grass(_)) {
                    support[cell].0 += rules.forest_support(&site);
                }
                support[cell].1 += 1;
                let stand = super::stand::stand_at(d, &site, &rules);
                if super::grid::nth(hash, 2) >= f64::from(stand.density) {
                    continue;
                }
                let species = [Species::Conifer, Species::Broadleaf, Species::Acacia]
                    [super::stand::species_of(&stand, super::grid::nth(hash, 3))];
                let variants = params.variants as usize;
                let (scale, variant) = scatter::tree_size(
                    f64::from(stand.age),
                    species,
                    hash,
                    variants,
                    params.max_age_scale,
                );
                let model = &f.models()[usize::from(f.model_index(species, 0, variant))];
                trees.push(SquareTree {
                    at,
                    species,
                    age: f64::from(stand.age),
                    height_m: model.height_m * scale * (0.45 + 0.55 * rules.tree_line(&site)),
                });
            }
        }
    }
    let support = support
        .iter()
        .map(|&(sum, count)| sum / count.max(1) as f64)
        .collect();
    (trees, support)
}

/// The trees of a 4 km square of temperate wet ground where conifers and broadleaf trees both
/// grow, and the forest support of its 50 m cells.
fn mixed_forest_square() -> &'static (Vec<SquareTree>, Vec<f64>) {
    static SQ: OnceLock<(Vec<SquareTree>, Vec<f64>)> = OnceLock::new();
    SQ.get_or_init(|| {
        let rules = Rules::new(sampler(), flora().params());
        let dir = find_site(|s| {
            let (conifer, _) = rules.tree_shares(s);
            matches!(s.ground, Ground::Grass(0))
                && (0.3..0.7).contains(&conifer)
                && s.moisture > 0.65
                && rules.forest_support(s) > 0.95
        });
        let start = Instant::now();
        let out = square_trees(dir, 4000.0);
        eprintln!(
            "{} trees over 4 km at {dir} in {:.1} s",
            out.0.len(),
            start.elapsed().as_secs_f64()
        );
        out
    })
}

#[test]
fn stands_cluster_into_forests_and_clearings() {
    let (trees, support) = mixed_forest_square();
    let per_side = (support.len() as f64).sqrt() as usize;
    let mut counts = vec![0usize; support.len()];
    for t in trees {
        let cell =
            ((t.at.1 + 2000.0) / 50.0) as usize * per_side + ((t.at.0 + 2000.0) / 50.0) as usize;
        counts[cell] += 1;
    }
    // The cells of temperate wet ground: where the climate alone would close the forest.
    let wet: Vec<f64> = counts
        .iter()
        .zip(support)
        .filter(|&(_, &s)| s > 0.8)
        .map(|(&c, _)| c as f64)
        .collect();
    assert!(
        wet.len() * 2 > counts.len(),
        "{} wet cells of {}",
        wet.len(),
        counts.len()
    );
    let mean = wet.iter().sum::<f64>() / wet.len() as f64;
    let var = wet.iter().map(|c| (c - mean) * (c - mean)).sum::<f64>() / wet.len() as f64;
    let cv = var.sqrt() / mean;
    let empty = wet.iter().filter(|&&c| c == 0.0).count() as f64 / wet.len() as f64;
    eprintln!(
        "{} wet cells, mean {mean:.1} trees per 50 m cell, coefficient of variation {cv:.2}, {:.1} % empty",
        wet.len(),
        100.0 * empty
    );
    assert!(cv > 0.8, "coefficient of variation {cv}");
    assert!(empty >= 0.1, "empty share {empty}");
}

#[test]
fn species_cluster() {
    let (trees, _) = mixed_forest_square();
    // Nearest neighbours through 25 m buckets.
    let key = |at: (f64, f64)| {
        (
            ((at.0 + 2000.0) / 25.0) as i64,
            ((at.1 + 2000.0) / 25.0) as i64,
        )
    };
    let mut buckets: std::collections::BTreeMap<(i64, i64), Vec<usize>> = Default::default();
    for (k, t) in trees.iter().enumerate() {
        buckets.entry(key(t.at)).or_default().push(k);
    }
    let (mut same, mut pairs) = (0usize, 0usize);
    let mut seen = [0usize; 3];
    for (k, t) in trees.iter().enumerate() {
        let (bx, by) = key(t.at);
        let mut best = (f64::MAX, usize::MAX);
        for dy in -1..=1 {
            for dx in -1..=1 {
                for &o in buckets
                    .get(&(bx + dx, by + dy))
                    .map_or(&[][..], Vec::as_slice)
                {
                    if o == k {
                        continue;
                    }
                    let (ex, ey) = (trees[o].at.0 - t.at.0, trees[o].at.1 - t.at.1);
                    let d = (ex * ex + ey * ey).sqrt();
                    if d < best.0 {
                        best = (d, o);
                    }
                }
            }
        }
        if best.1 == usize::MAX {
            continue;
        }
        pairs += 1;
        same += usize::from(trees[best.1].species == t.species);
        seen[t.species as usize] += 1;
    }
    let share = same as f64 / pairs.max(1) as f64;
    eprintln!(
        "{pairs} trees with a neighbour, {:.1} % of the same species, by species {seen:?}",
        100.0 * share
    );
    // Both species grow in the square.
    assert!(seen[0] * 10 > pairs && seen[1] * 10 > pairs, "{seen:?}");
    assert!(share > 0.7, "same species share {share}");
}

#[test]
fn tree_height_follows_stand_age() {
    let (trees, _) = mixed_forest_square();
    let mean = |lo: f64, hi: f64| {
        let (sum, n) = trees
            .iter()
            .filter(|t| t.species == Species::Broadleaf && (lo..hi).contains(&t.age))
            .fold((0.0, 0usize), |(s, n), t| (s + t.height_m, n + 1));
        (sum / n.max(1) as f64, n)
    };
    let (young, n_young) = mean(0.0, 0.35);
    let (old, n_old) = mean(0.7, 1.01);
    let tallest = trees.iter().map(|t| t.height_m).fold(0.0, f64::max);
    eprintln!(
        "broadleaf: young stands {young:.1} m ({n_young}), old stands {old:.1} m ({n_old}), tallest tree {tallest:.1} m"
    );
    assert!(n_young > 20 && n_old > 20, "{n_young} young, {n_old} old");
    assert!(old > 1.4 * young, "old {old} m, young {young} m");
    // A few large individuals stand over the old stands.
    let max_model = flora()
        .models()
        .iter()
        .filter(|m| m.species == Species::Conifer || m.species == Species::Broadleaf)
        .map(|m| m.height_m)
        .fold(0.0, f64::max);
    assert!(
        tallest > max_model,
        "tallest {tallest} m, largest model {max_model} m"
    );
    // Size rises with age for any tree's own values.
    let params = flora().params();
    for k in 0..200u64 {
        let h = splitmix64(k);
        let (young, _) = scatter::tree_size(0.1, Species::Conifer, h, 3, params.max_age_scale);
        let (old, _) = scatter::tree_size(0.9, Species::Conifer, h, 3, params.max_age_scale);
        assert!(old > young);
    }
}

#[test]
fn scatter_is_deterministic_across_threads() {
    // A forest edge: the chunks around the nearest place east of a forest where the stand's
    // canopy changes from closed to open.
    let s = sampler();
    let rules = Rules::new(s, flora().params());
    let mut memo = crate::ground::GroundMemo::new();
    let base = forest();
    let east = DVec3::Y.cross(base).normalize();
    let mut canopy_at = |d: DVec3| {
        let p = d * (s.radius_m() + s.height_m(d));
        let site = rules.site(s, p, 0.0, None, &mut memo);
        super::stand::stand_at(d, &site, &rules).canopy
    };
    let inside = canopy_at(base) > 0.5;
    let mut edge = None;
    for k in 1..400 {
        let d = (base + east * (10.0 * k as f64 / s.radius_m())).normalize();
        if (canopy_at(d) > 0.5) != inside {
            edge = Some(d);
            break;
        }
    }
    let edge = edge.expect("a forest edge within 4 km");
    let keys = keys_around(edge, 0, 1);
    let reference: Vec<Vec<Placed>> = keys.iter().map(|&k| placed(s, k, &[])).collect();
    let trees: usize = reference
        .iter()
        .flatten()
        .filter(|p| p.layer == Layer::Tree)
        .count();
    assert!(trees > 0);
    let fresh = new_sampler(8);
    let results: Vec<(usize, Vec<Placed>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|t| {
                let fresh = &fresh;
                let keys = &keys;
                scope.spawn(move || {
                    (0..keys.len())
                        .rev()
                        .filter(|i| i % 4 == t)
                        .map(|i| (i, placed(fresh, keys[i], &[])))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    assert_eq!(results.len(), keys.len());
    for (i, list) in results {
        assert_eq!(list, reference[i], "key {:?}", keys[i]);
    }
}

#[test]
fn stands_never_place_trees_on_rock_water_or_snow() {
    let s = sampler();
    let rules = Rules::new(s, flora().params());
    let mut memo = crate::ground::GroundMemo::new();
    // The field itself: no density off grass and desert sand, none on slopes past the limit.
    let mut mosaic = [0usize; 2];
    for k in 0..12_000u64 {
        let d = direction(k ^ 0x57A4D);
        let p = d * (s.radius_m() + s.height_m(d));
        let mut site = rules.site(s, p, 0.0, None, &mut memo);
        let stand = super::stand::stand_at(d, &site, &rules);
        if matches!(
            site.ground,
            Ground::Water | Ground::Rock | Ground::Snow | Ground::Beach | Ground::Gravel
        ) {
            assert_eq!(stand.density, 0.0, "{:?}", site.ground);
        }
        // Where the climate half supports a forest (a biome border, the tree line), the land is
        // a mosaic of forest and open ground, not a thin even wood ending in a line.
        if matches!(site.ground, Ground::Grass(_))
            && (0.3..0.7).contains(&rules.forest_support(&site))
        {
            mosaic[usize::from(stand.canopy > 0.05)] += 1;
        }
        site.slope = rules.plant_slope() * 1.01;
        assert_eq!(super::stand::stand_at(d, &site, &rules).density, 0.0);
    }
    eprintln!(
        "half supported sites: {} open, {} forest",
        mosaic[0], mosaic[1]
    );
    assert!(mosaic[0] > 10 && mosaic[1] > 10, "{mosaic:?}");
    // The scatter: no tree on water, snow, ice, beach or rock, within the tolerance of the
    // borders where the direct node function and the node grid disagree (as for every layer).
    let (mut checked, mut mismatched) = (0, 0);
    for k in 0..400u64 {
        let d = direction(k ^ 0x7EE5);
        for key in keys_around(d, 0, 0) {
            for p in placed(s, key, &[]) {
                if p.layer != Layer::Tree {
                    continue;
                }
                let up = p.p.normalize();
                let site = rules.site(s, p.p, 0.0, None, &mut memo);
                if let Some(level) = s.water_level_m(up) {
                    assert!(site.altitude_m >= level, "under water at {:?}", p.p);
                }
                assert!(
                    !matches!(site.ground, Ground::Water | Ground::Snow | Ground::Beach),
                    "{:?}",
                    site.ground
                );
                checked += 1;
                let material = s.sample(p.p - up * 0.4, 0).1;
                if [
                    Material::SNOW,
                    Material::ICE,
                    Material::ROCK,
                    Material::BASALT,
                ]
                .contains(&material)
                {
                    mismatched += 1;
                }
            }
        }
    }
    eprintln!("{mismatched} of {checked} trees on rock, snow or ice");
    assert!(checked > 50, "only {checked} trees");
    assert!(mismatched * 200 <= checked, "{mismatched} of {checked}");
}

/// The far canopy a level's mesh draws at `d`: the quantised canopy of the four vertices of the
/// level's lattice around `d` (spacing `spacing_m` on the dominant face plane, the shape of the
/// voxel grid), interpolated as the rasteriser does. `site` is held fixed so only the stand
/// field moves; `filter_m` is the spacing the canopy is band limited for (0 unfiltered).
fn drawn_canopy(
    rules: &Rules,
    site: &Site,
    d: DVec3,
    radius_m: f64,
    spacing_m: f64,
    filter_m: f64,
) -> f64 {
    let q = d * radius_m;
    let a = q.abs().max_position();
    let (b, c) = ((a + 1) % 3, (a + 2) % 3);
    let (u, v) = (q[b] / spacing_m, q[c] / spacing_m);
    let (u0, v0) = (u.floor(), v.floor());
    let (fu, fv) = (u - u0, v - v0);
    let at = |du: f64, dv: f64| {
        let mut n = q;
        n[b] = (u0 + du) * spacing_m;
        n[c] = (v0 + dv) * spacing_m;
        let mut s = *site;
        s.p = n.normalize() * radius_m;
        (rules.canopy(&s, filter_m) * f64::from(vx_core::mesh::MAX_CANOPY)).round()
    };
    let (c00, c10, c01, c11) = (at(0.0, 0.0), at(1.0, 0.0), at(0.0, 1.0), at(1.0, 1.0));
    let bottom = c00 + (c10 - c00) * fu;
    let top = c01 + (c11 - c01) * fu;
    bottom + (top - bottom) * fv
}

/// Rule 6 for the far canopy (D59, D71) over a forest's mosaic of groves, clearings and edges
/// at levels 0 to 8 (vertices 1 to 256 m apart; the terrain pass draws the canopy beyond 1 km,
/// on levels 3 to 8 and coarser): every level draws the same mean cover as level 0 within half
/// a canopy step, so nothing pops as a whole when a chunk changes level, and what a level draws
/// at a place follows the mean of the full detail field over the level's filter footprint (four
/// vertex spacings, the shortest wavelength the band limit keeps) within 2.5 steps on average
/// and better than the unfiltered field from level 5 on, over 800 places in a 30 km square around
/// a forest at the defaults. Unfiltered, the 50 to 400 m octaves of the grove and
/// stand fields are point sampled 32 to 256 m apart, and each level draws different groves.
#[test]
fn the_far_canopy_is_continuous_across_levels() {
    let s = sampler();
    let rules = Rules::new(s, flora().params());
    let mut memo = crate::ground::GroundMemo::new();
    let base = forest();
    let r = s.radius_m();
    let site = rules.site(s, base * (r + s.height_m(base)), 0.0, Some(base), &mut memo);
    let east = DVec3::Y.cross(base).normalize();
    let north = base.cross(east);
    let points: Vec<DVec3> = (0..800u64)
        .map(|k| {
            let h = splitmix64(k ^ 0xCA90);
            let unit = |x: u64| (x & 0xFFFF) as f64 / 65_535.0 * 2.0 - 1.0;
            (base + (east * unit(h) + north * unit(h >> 16)) * (15000.0 / r)).normalize()
        })
        .collect();
    let max = f64::from(vx_core::mesh::MAX_CANOPY);
    // The mean of the full detail field over a square of `width_m` around `d`.
    let footprint = |d: DVec3, width_m: f64| {
        let q = d * r;
        let a = q.abs().max_position();
        let (b, c) = ((a + 1) % 3, (a + 2) % 3);
        let n = 12;
        let mut sum = 0.0;
        for i in 0..n {
            for j in 0..n {
                let mut x = q;
                x[b] += ((f64::from(i) + 0.5) / f64::from(n) - 0.5) * width_m;
                x[c] += ((f64::from(j) + 0.5) / f64::from(n) - 0.5) * width_m;
                let mut st = site;
                st.p = x.normalize() * r;
                sum += rules.canopy(&st, 0.0) * max;
            }
        }
        sum / f64::from(n * n)
    };
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let mut level0 = 0.0;
    let mut covered = 0;
    for level in 0..=8u8 {
        let spacing = BASE_VOXEL_M * f64::from(1u32 << level);
        let filtered: Vec<f64> = points
            .iter()
            .map(|&d| drawn_canopy(&rules, &site, d, r, spacing, spacing))
            .collect();
        let raw: Vec<f64> = points
            .iter()
            .map(|&d| drawn_canopy(&rules, &site, d, r, spacing, 0.0))
            .collect();
        let truth: Vec<f64> = points
            .iter()
            .map(|&d| footprint(d, 4.0 * spacing))
            .collect();
        let error = |v: &[f64]| {
            let e: Vec<f64> = v.iter().zip(&truth).map(|(a, b)| (a - b).abs()).collect();
            mean(&e)
        };
        let (m, e_filtered, e_raw) = (mean(&filtered), error(&filtered), error(&raw));
        if level == 0 {
            level0 = m;
            covered = filtered.iter().filter(|&&c| c > 0.0).count();
        }
        eprintln!(
            "level {level}: mean {m:.2} steps (level 0 {level0:.2}, unfiltered {:.2}), from the \
             footprint mean {e_filtered:.2} steps filtered, {e_raw:.2} unfiltered",
            mean(&raw)
        );
        assert!(
            (m - level0).abs() < 0.5,
            "level {level}: mean {m} against {level0}"
        );
        assert!(e_filtered < 2.5, "level {level}: {e_filtered}");
        if level >= 5 {
            assert!(
                e_filtered < e_raw,
                "level {level}: {e_filtered} against {e_raw}"
            );
        }
    }
    assert!(
        covered > 50,
        "{covered} of {} points under trees",
        points.len()
    );
}
