//! The ground of lakes and salt flats (D56, D62) on a placeholder atlas with one of each.

use std::sync::Arc;

use vx_core::{AtlasParams, TerrainParams, WorldConfig, WorldPos};
use vx_voxel::{mesh_chunk_lod, transition_slab};

use super::*;
use crate::atlas::{HydroData, placeholder};
use crate::hydro::{LakeRecord, LakeType};
use crate::mesh_surface_chunk;
use crate::seed::splitmix64;

const SEED: u64 = 1;
const CELLS: u32 = 64;
/// Nodes on a side of each lake.
const SIDE: i32 = 5;
/// Metres of water over the atlas bed.
const DEPTH_M: f32 = 6.0;

fn params(terrain: TerrainParams) -> PlanetParams {
    PlanetParams {
        atlas: AtlasParams {
            cells_per_face: CELLS,
            ..AtlasParams::default()
        },
        terrain,
        ..PlanetParams::default()
    }
}

struct Site {
    face: CubeFace,
    i: i32,
    j: i32,
    level_m: f64,
}

/// The placeholder atlas with an open lake, a frozen one and a playa, each `SIDE` nodes square on
/// rough ground, under the lowest node around it.
fn lake_sampler(terrain: TerrainParams) -> (PlanetSampler, [Site; 3]) {
    let p = params(terrain);
    let base = PlanetAtlas::placeholder(SEED, &p);
    let mut elevation = base.elevation.clone();
    let mut water = base.water_level.clone();
    let mut hydro = HydroData::empty(CELLS);
    let mut sites = Vec::new();
    'search: for face in 0..6u8 {
        let mut j = 2;
        while j + SIDE + 2 < CELLS as i32 {
            let mut i = 2;
            while i + SIDE + 2 < CELLS as i32 {
                let ring: Vec<f32> = (-1..=SIDE)
                    .flat_map(|dj| (-1..=SIDE).map(move |di| (di, dj)))
                    .map(|(di, dj)| base.elevation.get(face, i + di, j + dj))
                    .collect();
                let low = ring.iter().fold(f32::MAX, |a, &b| a.min(b));
                if low < 30.0 {
                    i += 1;
                    continue;
                }
                let id = sites.len() as u32;
                let kind =
                    [LakeType::FloodBasin, LakeType::FloodBasin, LakeType::Playa][sites.len()];
                for dj in 0..SIDE {
                    for di in 0..SIDE {
                        elevation.set(face, i + di, j + dj, low - DEPTH_M);
                        if id == 0 {
                            water.set(face, i + di, j + dj, low);
                        }
                        let k = elevation.index(face, i + di, j + dj);
                        hydro.lake_id[k] = id;
                    }
                }
                hydro.lakes.push(LakeRecord {
                    level_m: low,
                    area_m2: 1.0e9,
                    outlet_vertex: u32::MAX,
                    inflow_m3_s: 1.0,
                    catchment_m2: 1.0e10,
                    kind,
                });
                sites.push(Site {
                    face,
                    i,
                    j,
                    level_m: f64::from(low),
                });
                if sites.len() == 3 {
                    break 'search;
                }
                i += SIDE + 4;
            }
            j += SIDE + 4;
        }
    }
    let atlas = placeholder::finish(
        SEED,
        &p,
        p.radius_m(),
        CELLS,
        elevation,
        water,
        base.roughness.clone(),
        base.hardness.clone(),
        base.temperature.clone(),
        base.moisture.clone(),
        base.coast_distance.clone(),
        base.biome.clone(),
        Vec::new(),
        hydro,
    );
    let sites: [Site; 3] = sites.try_into().ok().expect("three places for a lake");
    (PlanetSampler::new(SEED, &p, 1.0, Arc::new(atlas)), sites)
}

/// The direction `u`, `v` atlas cells from the site's first node.
fn at(site: &Site, u: f64, v: f64) -> DVec3 {
    let n = f64::from(CELLS);
    let a = |k: i32, f: f64| gnomonic_from_grid((2.0 * (f64::from(k) + f) - n) / n);
    node_direction_from(site.face, a(site.i, u), a(site.j, v))
}

/// The defaults and both ends of every range of the lake ground.
fn terrains() -> Vec<(String, TerrainParams)> {
    let d = TerrainParams::default();
    let mut out = vec![("defaults".to_owned(), d)];
    let mut add = |name: &str, set: &dyn Fn(&mut TerrainParams, f64), ends: [f64; 2]| {
        for v in ends {
            let mut t = d;
            set(&mut t, v);
            out.push((format!("{name} {v}"), t));
        }
    };
    let ends = |r: std::ops::RangeInclusive<f64>| [*r.start(), *r.end()];
    add(
        "bed noise",
        &|t, v| t.lake_bed_noise = v,
        ends(TerrainParams::UNIT_RANGE),
    );
    add(
        "shelf",
        &|t, v| t.lake_shelf_m = v,
        ends(TerrainParams::LAKE_SHELF_RANGE_M),
    );
    add(
        "drop",
        &|t, v| t.lake_drop_m = v,
        ends(TerrainParams::LAKE_DROP_RANGE_M),
    );
    add(
        "beach",
        &|t, v| t.lake_beach_height_m = v,
        ends(TerrainParams::BEACH_HEIGHT_RANGE_M),
    );
    out
}

/// Places over the lakes and the two cells around them.
fn places() -> impl Iterator<Item = (f64, f64)> {
    let steps = (SIDE + 4) * 8;
    (0..=steps).flat_map(move |a| {
        (0..=steps).map(move |b| (f64::from(a) / 8.0 - 2.5, f64::from(b) / 8.0 - 2.5))
    })
}

#[test]
fn a_frozen_lake_is_level_ground_of_ice_and_snow() {
    for (name, t) in terrains() {
        let (s, [_, ice, _]) = lake_sampler(t);
        let last = f64::from(SIDE - 1);
        let mut level = 0;
        for (u, v) in
            places().filter(|&(u, v)| u > 0.1 && v > 0.1 && u < last - 0.1 && v < last - 0.1)
        {
            let d = at(&ice, u, v);
            assert_eq!(s.water_level_m(d), None, "{name}");
            for lod in [0u8, 3] {
                let (m, h, _) = s.surface_material_at(lod, d);
                assert!(
                    h > ice.level_m - 0.02 - 0.5 * t.lake_bed_noise,
                    "{name}: {h} under the ice {}",
                    ice.level_m
                );
                if h < ice.level_m + 0.1 {
                    level += 1;
                    assert!(matches!(m, Material::ICE | Material::SNOW), "{name}: {m:?}");
                }
            }
        }
        // The noise at full strength leaves islands.
        assert!(
            level > 1000 || t.lake_bed_noise == 1.0,
            "{name}: {level} level places"
        );
    }
}

#[test]
fn a_salt_flat_is_level_and_bright() {
    let (s, [_, _, salt]) = lake_sampler(TerrainParams::default());
    for (u, v) in places().filter(|&(u, v)| (1.0..3.0).contains(&u) && (1.0..3.0).contains(&v)) {
        let (m, h, _) = s.surface_material_at(0, at(&salt, u, v));
        assert_eq!(m, Material::SNOW, "at {u} {v}");
        assert!((h - salt.level_m).abs() < 3.0, "{h} for {}", salt.level_m);
    }
}

/// Standing water ends where no corner of the atlas cell has any: the ground is over the level
/// all along that border, at the levels that follow the atlas, so no water is cut off.
#[test]
fn the_ground_closes_the_lake_at_the_border_of_its_cells() {
    for (name, t) in terrains() {
        let (s, [lake, ice, _]) = lake_sampler(t);
        for site in [&lake, &ice] {
            let last = f64::from(SIDE);
            for k in 0..=600 {
                let a = f64::from(k) / 600.0 * (last + 1.0) - 1.0;
                for (u, v) in [(a, -1.0), (a, last), (-1.0, a), (last, a)] {
                    let h = s.height_m(at(site, u, v));
                    assert!(
                        h > site.level_m + 0.99,
                        "{name}: {h} at the border of a lake at {}",
                        site.level_m
                    );
                }
            }
        }
    }
}

#[test]
fn the_bed_is_calm_and_drops_beyond_the_shelf() {
    let bed = |t: TerrainParams| {
        let (s, [lake, _, _]) = lake_sampler(t);
        let depths: Vec<f64> = places()
            .filter(|&(u, v)| u > 0.0 && v > 0.0 && u < 4.0 && v < 4.0)
            .map(|(u, v)| lake.level_m - s.height_m(at(&lake, u, v)))
            .collect();
        let dry = depths.iter().filter(|&&d| d < 0.0).count() as f64 / depths.len() as f64;
        (dry, depths.iter().sum::<f64>() / depths.len() as f64)
    };
    let d = TerrainParams::default();
    let (dry, depth) = bed(d);
    let (rough_dry, _) = bed(TerrainParams {
        lake_bed_noise: 1.0,
        ..d
    });
    let (_, plain) = bed(TerrainParams {
        lake_drop_m: 0.0,
        ..d
    });
    println!(
        "dry share {dry:.3}, with the noise of the land {rough_dry:.3}; depth {depth:.1} m, without a drop {plain:.1} m"
    );
    assert!(dry < 0.05 && rough_dry > 2.0 * dry, "{dry} {rough_dry}");
    assert!(depth > plain + 0.4 * d.lake_drop_m, "{depth} {plain}");
}

/// The node function is continuous over the lakes and the cells around them: no step at the
/// border of an atlas cell.
#[test]
fn the_ground_has_no_step_over_a_lake() {
    let (s, sites) = lake_sampler(TerrainParams::default());
    for site in &sites {
        for border in -2..=SIDE + 1 {
            for k in 0..=100 {
                let a = f64::from(k) / 100.0 * f64::from(SIDE + 3) - 2.0;
                let b = f64::from(border);
                for (p, q) in [
                    ((b - 1e-7, a), (b + 1e-7, a)),
                    ((a, b - 1e-7), (a, b + 1e-7)),
                ] {
                    let step = s.height_m(at(site, p.0, p.1)) - s.height_m(at(site, q.0, q.1));
                    assert!(step.abs() < 0.01, "a step of {step} m at {p:?}");
                }
            }
        }
    }
}

#[test]
fn classification_never_hides_the_ground_of_a_lake() {
    let config = WorldConfig {
        voxel_size_m: 1.0,
        ..WorldConfig::default()
    };
    for (name, t) in terrains() {
        let (s, sites) = lake_sampler(t);
        let mut state = 5u64;
        let mut hidden = 0;
        for level in [0u8, 2, 4, 6, 8, 10, 12] {
            for site in &sites {
                for _ in 0..12 {
                    state = splitmix64(state);
                    let f = |h: u64| (h & 0xffff) as f64 / 65535.0;
                    let span = f64::from(SIDE + 1);
                    let d = at(site, f(state) * span - 1.0, f(state >> 16) * span - 1.0);
                    let extent = ChunkKey::at_level(level, 0, 0, 0).extent_m(1.0);
                    let h = s.grid_height_m(level, d) + (f(state >> 32) - 0.5) * 3.0 * extent;
                    let p = d * (s.radius_m() + h);
                    let key = ChunkKey::containing_at(WorldPos::body_fixed(p), level, &config);
                    if s.classify(key) != ChunkClass::Surface {
                        let mut chunk = Chunk::new(key, 1.0);
                        s.fill_chunk(&mut chunk);
                        assert!(!chunk.has_surface(), "{name}: {key:?} hides a surface");
                        hidden += 1;
                    }
                }
            }
        }
        assert!(hidden > 8, "{name}: {hidden}");
    }
}

/// The surface of ice carries the radial up, so the quantised distances do not ripple it.
#[test]
fn the_normals_of_ice_are_level() {
    let config = WorldConfig {
        voxel_size_m: 1.0,
        ..WorldConfig::default()
    };
    let (s, [_, ice, _]) = lake_sampler(TerrainParams::default());
    let d = at(&ice, 2.0, 2.0);
    for level in [0u8, 3, 5] {
        let p = d * (s.radius_m() + ice.level_m);
        let key = ChunkKey::containing_at(WorldPos::body_fixed(p), level, &config);
        let mut chunk = Chunk::new(key, 1.0);
        s.fill_chunk(&mut chunk);
        let slabs = vx_voxel::Face::ALL.map(|f| {
            let mut slab = transition_slab(key, f, 1.0)?;
            s.fill_block(&mut slab);
            Some(slab)
        });
        let raw = mesh_chunk_lod(&chunk, &slabs);
        let mesh = mesh_surface_chunk(&s, &chunk, &slabs);
        let tilt = |v: &vx_core::PackedVertex| {
            let w = v.words[1];
            let n =
                vx_core::mesh::decode_octahedral([(w >> 16) as u8 as i8, (w >> 24) as u8 as i8]);
            n.as_dvec3().dot(d).clamp(-1.0, 1.0).acos().to_degrees()
        };
        let worst = |m: &vx_voxel::PackedMesh| m.vertices.iter().map(tilt).fold(0.0, f64::max);
        println!(
            "level {level}: {} vertices, tilt {:.2} degrees, raw {:.2}",
            mesh.vertices.len(),
            worst(&mesh),
            worst(&raw)
        );
        assert!(!mesh.vertices.is_empty());
        assert!(worst(&mesh) < 1.0, "{}", worst(&mesh));
    }
}
