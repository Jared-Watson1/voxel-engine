use std::sync::{Arc, OnceLock};
use std::time::Instant;

use glam::DVec3;
use vx_core::{AtlasParams, FloraParams, PlanetParams, WorldConfig, WorldPos};
use vx_voxel::{Brush, BrushOp, BrushShape, Chunk, ChunkKey, Material};

use super::scatter::{Ground, Placed, Rules, Site};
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
        find_site(|s| {
            matches!(s.ground, Ground::Grass(0))
                && (6.0..16.0).contains(&s.temperature_c)
                && s.moisture > 0.65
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
        let d = rules.tree_density(&site(10.0, m, 15.0));
        assert!(d >= last, "density falls with moisture at {m}");
        last = d;
    }
    assert!(last > 0.8);
    assert!(rules.tree_density(&site(10.0, 0.0, 15.0)) < 0.05);
    let line = flora().params().tree_line_c;
    assert_eq!(rules.tree_density(&site(2.0, 0.9, line - 2.0)), 0.0);
    assert!(rules.tree_density(&site(2.0, 0.9, line + 2.0)) > 0.8);
    let mut steep = site(10.0, 0.9, 15.0);
    steep.slope = 0.59;
    assert!(rules.tree_density(&steep) < 0.01);
    let mut snow = site(10.0, 0.9, 15.0);
    snow.ground = Ground::Snow;
    assert_eq!(rules.tree_density(&snow), 0.0);
    // The erosion filter's spurs thin a half open wood, its gullies thicken it (D54).
    let (mut spur, mut gully) = (site(10.0, 0.45, 15.0), site(10.0, 0.45, 15.0));
    (spur.ridge, gully.ridge) = (1.0, -1.0);
    let open = rules.tree_density(&site(10.0, 0.45, 15.0));
    assert!(rules.tree_density(&spur) < open && open < rules.tree_density(&gully));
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

#[test]
fn the_canopy_follows_the_tree_density_and_is_shared_on_chunk_faces() {
    let s = sampler();
    let rules = Rules::new(s, flora().params());
    let mut memo = crate::ground::GroundMemo::new();
    let d = forest();
    let p = d * (s.radius_m() + s.height_m(d));
    let site = rules.site(s, p, 0.0, Some(d), &mut memo);
    assert!(rules.canopy(&site) > 0.5);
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
