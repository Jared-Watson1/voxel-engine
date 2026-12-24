//! The synthetic placeholder atlas (fBm elevation with the sea level at the ocean fraction, the
//! real climate and biome table, no rivers) and `finish`, the assembly of an atlas from complete
//! channels shared with the pipeline. Owned by M3 workstream A2.

use vx_core::{PlanetParams, TerrainParams};

use crate::seed::{derive_seed, splitmix64};
use crate::simplex::{LANES, open_simplex_2s_3d};

use super::biomes;
use super::climate::Climate;
use super::pyramid::{
    BoundsPyramid, CATMULL_ROM_OVERSHOOT, FaceGrids, NodeIdentity, fill_ghosts_nearest, river_cells,
};
use super::{HydroData, PlanetAtlas, River, node_direction};
use crate::geology::Geology;

/// Seed stream of the placeholder's continent noise (the real pipeline has its own streams).
const STREAM_PLACEHOLDER: u64 = 0x30;

/// Smallest mip of the elevation, in cells per face edge.
pub(crate) const MIN_MIP_CELLS: u32 = 8;

pub(crate) fn build(seed: u64, params: &PlanetParams) -> PlanetAtlas {
    // The key hashes the configured parameters; the shape follows the effective relief (D69).
    let key = super::file::cache_key(seed, params);
    let effective = super::pipeline::effective_params(params);
    let params = &effective;
    let n = params.atlas.cells_per_face.max(2);
    let radius_m = params.radius_m();
    let atlas = &params.atlas;
    let noise_seed = derive_seed(seed, STREAM_PLACEHOLDER);
    let identity = NodeIdentity::new(n);

    // Continents: five octaves of OpenSimplex2S over the sphere, the largest about a quarter of
    // the circumference, shaped so lowlands are flat and mountains sharp.
    let mut elevation = FaceGrids::new(n, 0.0);
    let scale = 2.5;
    for face in 0..6u8 {
        for j in 0..=n as i32 {
            let mut i = 0i32;
            while i <= n as i32 {
                let dirs: [glam::DVec3; LANES] = std::array::from_fn(|l| {
                    node_direction(face, n as i32, (i + l as i32).min(n as i32), j)
                });
                let mut sum = [0.0f64; LANES];
                let mut amplitude = 1.0;
                let mut frequency = scale;
                let mut norm = 0.0;
                for octave in 0..5 {
                    let v = open_simplex_2s_3d(
                        noise_seed + octave,
                        dirs.map(|d| d.x * frequency),
                        dirs.map(|d| d.y * frequency),
                        dirs.map(|d| d.z * frequency),
                    );
                    for (acc, value) in sum.iter_mut().zip(v) {
                        *acc += amplitude * f64::from(value);
                    }
                    norm += amplitude;
                    amplitude *= 0.5;
                    frequency *= 2.0;
                }
                for (l, total) in sum.iter().enumerate() {
                    let ii = i + l as i32;
                    if ii > n as i32 {
                        break;
                    }
                    let x = (total / norm).clamp(-1.0, 1.0);
                    // Signed square sharpens the peaks and flattens the basins.
                    let shaped = 0.5 * x + 0.5 * x * x.abs();
                    elevation.set(face, ii, j, shaped as f32);
                }
                i += LANES as i32;
            }
        }
    }

    // Sea level at the ocean fraction quantile of the interior nodes, then metres.
    let mut sorted: Vec<f32> = elevation.interior();
    sorted.sort_by(f32::total_cmp);
    let q = ((atlas.ocean_fraction * sorted.len() as f64) as usize).min(sorted.len() - 1);
    let sea = sorted[q];
    let top = sorted[sorted.len() - 1];
    let bottom = sorted[0];
    let up = if top > sea {
        atlas.relief_m as f32 / (top - sea)
    } else {
        1.0
    };
    let down = if sea > bottom {
        atlas.ocean_depth_m as f32 / (sea - bottom)
    } else {
        1.0
    };
    for v in elevation.data.iter_mut() {
        let d = *v - sea;
        *v = if d >= 0.0 { d * up } else { d * down };
    }
    identity.sync(&mut elevation.data);

    let mut water_level = FaceGrids::new(n, super::PlanetAtlas::NO_WATER);
    let mut roughness = FaceGrids::new(n, 0.5);
    let mut hardness = FaceGrids::new(n, 0.5);
    for slot in 0..identity.vertex.len() {
        let (face, i, j) = identity.decode(slot);
        let e = f64::from(elevation.get(face, i, j));
        let r = ((e / atlas.relief_m).clamp(0.0, 1.0)).sqrt();
        let h = (splitmix64(seed ^ ((face as u64) << 48) ^ ((i + 2) as u64) << 24 ^ (j + 2) as u64)
            & 0xffff) as f64
            / 65535.0;
        roughness.set(face, i, j, r as f32);
        hardness.set(face, i, j, (0.3 + 0.4 * h) as f32);
        if e <= 0.0 {
            water_level.set(face, i, j, 0.0);
        }
    }
    let climate = Climate::compute(&elevation, &water_level, &[], params, seed);
    let biome = biomes::classify(&elevation, &climate.temperature, &climate.moisture, params);

    let mut atlas = finish(
        seed,
        params,
        radius_m,
        n,
        elevation,
        water_level,
        roughness,
        hardness,
        climate.temperature,
        climate.moisture,
        climate.coast_distance,
        biome,
        Vec::new(),
        {
            let mut hydro = HydroData::empty(n);
            hydro.precipitation = climate.precipitation.clone();
            hydro
        },
    );
    atlas.key = key;
    atlas
}

/// The reach of the shape and detail noise above and below a node of roughness `roughness`: the
/// shape amplitude, widened by the Catmull-Rom overshoot of values that span twice the
/// amplitude, plus the detail amplitude.
pub(crate) fn noise_reach_m(terrain: &TerrainParams, roughness: f32) -> f32 {
    let r = f64::from(roughness).clamp(0.0, 1.0);
    let amplitude =
        terrain.relief_noise_m * (terrain.plains_roughness + (1.0 - terrain.plains_roughness) * r);
    (amplitude * (1.0 + 2.0 * f64::from(CATMULL_ROM_OVERSHOOT)) + terrain.detail_amplitude_m) as f32
}

/// Assembles an atlas from complete channels (interior nodes; ghost rings are rebuilt here):
/// equalises the nodes that cube edges share, fills the ghost rings, builds the elevation mips,
/// the river lists of every cell and the surface range pyramid (with the carve of the rivers
/// and the noise reach), and the GPU water layers. Shared by the placeholder and the pipeline.
///
/// `biome` has the layout of [`FaceGrids::data`] (`6 (n + 3)^2` entries). The climate comes from
/// `Climate::compute` and the biome ids from `biomes::classify`, both on the final elevation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish(
    seed: u64,
    params: &PlanetParams,
    radius_m: f64,
    n: u32,
    elevation: FaceGrids,
    water_level: FaceGrids,
    roughness: FaceGrids,
    hardness: FaceGrids,
    temperature: FaceGrids,
    moisture: FaceGrids,
    coast: FaceGrids,
    biome: Vec<u8>,
    rivers: Vec<River>,
    hydro: HydroData,
) -> PlanetAtlas {
    finish_with_geology(
        seed,
        params,
        radius_m,
        n,
        [
            elevation,
            water_level,
            roughness,
            hardness,
            temperature,
            moisture,
            coast,
        ],
        biome,
        rivers,
        hydro,
        None,
    )
}

/// [`finish`] with the geology of the pipeline (D67); `None` gives the uniform geology of the
/// placeholder. The seven grids are elevation, water level, roughness, hardness, temperature,
/// moisture and coast distance.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_with_geology(
    seed: u64,
    params: &PlanetParams,
    radius_m: f64,
    n: u32,
    grids: [FaceGrids; 7],
    mut biome: Vec<u8>,
    rivers: Vec<River>,
    mut hydro: HydroData,
    geology: Option<Geology>,
) -> PlanetAtlas {
    let [
        mut elevation,
        mut water_level,
        mut roughness,
        mut hardness,
        mut temperature,
        mut moisture,
        mut coast,
    ] = grids;
    assert_eq!(biome.len(), elevation.data.len(), "biome channel size");
    let identity = NodeIdentity::new(n);
    for g in [
        &mut elevation,
        &mut water_level,
        &mut roughness,
        &mut hardness,
        &mut temperature,
        &mut moisture,
        &mut coast,
    ] {
        identity.sync(&mut g.data);
    }
    identity.sync(&mut biome);
    for g in [
        &mut hydro.log_area,
        &mut hydro.flow_x,
        &mut hydro.flow_y,
        &mut hydro.flow_z,
        &mut hydro.slope,
        &mut hydro.hand,
        &mut hydro.precipitation,
        &mut hydro.discharge,
    ] {
        identity.sync(&mut g.data);
        g.fill_ghosts();
    }
    identity.sync(&mut hydro.strahler);
    identity.sync(&mut hydro.lake_id);
    fill_ghosts_nearest(&mut hydro.strahler, n);
    fill_ghosts_nearest(&mut hydro.lake_id, n);
    let points: usize = rivers.iter().map(|r| r.points.len()).sum();
    let shaped = hydro.river_mix.len() == points
        && hydro.river_offsets.len() == rivers.len() + 1
        && hydro
            .river_offsets
            .windows(2)
            .zip(&rivers)
            .all(|(w, r)| (w[1] - w[0]) as usize == r.points.len());
    if !shaped {
        hydro.river_mix = vec![Default::default(); points];
        hydro.river_offsets = std::iter::once(0)
            .chain(rivers.iter().scan(0u32, |acc, r| {
                *acc += r.points.len() as u32;
                Some(*acc)
            }))
            .collect();
    }
    for g in [
        &mut elevation,
        &mut roughness,
        &mut hardness,
        &mut temperature,
        &mut moisture,
        &mut coast,
    ] {
        g.fill_ghosts();
    }
    // Water levels and biomes are piecewise constant: ghosts copy the neighbouring face's
    // nearest node, never an interpolant (which would mix in the no water marker).
    fill_ghosts_nearest(&mut water_level.data, n);
    fill_ghosts_nearest(&mut biome, n);

    let mut mips = vec![elevation.clone()];
    while let Some(next) = mips
        .last()
        .filter(|m| m.cells / 2 >= MIN_MIP_CELLS)
        .map(FaceGrids::half)
    {
        mips.push(next);
    }

    let t = &params.terrain;
    let mut reach = FaceGrids::new(n, 0.0);
    for (r, rough) in reach.data.iter_mut().zip(&roughness.data) {
        *r = noise_reach_m(t, *rough);
    }
    // The sampler deepens the bed of a lake and raises a frozen or dry one to its level (D56).
    for ((r, &id), &e) in reach
        .data
        .iter_mut()
        .zip(&hydro.lake_id)
        .zip(&elevation.data)
    {
        if let Some(lake) = hydro.lakes.get(id as usize) {
            *r += (t.lake_drop_m as f32).max((lake.level_m - e).abs()) * 1.001 + 1.0;
        }
    }
    let geology = geology.unwrap_or_else(|| {
        let land: Vec<bool> = elevation.data.iter().map(|&e| e > 0.0).collect();
        Geology::uniform(n, radius_m, &land, seed)
    });
    // The landmarks widen the bounds inside their footprints only (D68): the pyramid is built
    // over the ground without what they wrote (the sampler's near height is the interpolant of
    // that ground plus the height terms), lowered and raised by each term's own bounds.
    let landmarks = (!geology.landmarks.is_empty())
        .then(|| crate::landmark::reach_grid(&geology.landmarks, n, radius_m));
    let ground = match &landmarks {
        Some(_) => {
            let mut g = elevation.clone();
            for (e, w) in g.data.iter_mut().zip(&geology.landmark_m.data) {
                *e -= *w;
            }
            g
        }
        None => elevation.clone(),
    };
    let cells = river_cells(&rivers, t.valley_width_factor, radius_m, n);
    let (carve_depth, carve_floor): (&[f32], &[f32]) = if cells.offsets.is_empty() {
        (&[], &[])
    } else {
        (&cells.depth_m, &cells.floor_m)
    };
    let bounds = BoundsPyramid::build(
        &ground,
        &reach,
        carve_depth,
        carve_floor,
        landmarks.as_ref().map(|(d, u)| (d, u)),
    );
    let water_level_layers = water_level.interior();

    PlanetAtlas {
        key: super::file::cache_key(seed, params),
        radius_m,
        cells: n,
        elevation,
        water_level,
        roughness,
        hardness,
        temperature,
        moisture,
        coast_distance: coast,
        biome,
        elevation_mips: mips,
        bounds,
        rivers,
        river_cell_offsets: cells.offsets,
        river_cell_segments: cells.segments,
        lakes: hydro.lakes.len(),
        hydro,
        water_level_layers,
        geology,
    }
}

#[cfg(test)]
mod tests {
    use glam::DVec3;
    use vx_core::AtlasParams;

    use super::super::{Biome, RiverPoint, locate};
    use super::*;

    fn params(cells: u32) -> PlanetParams {
        PlanetParams {
            atlas: AtlasParams {
                cells_per_face: cells,
                ..AtlasParams::default()
            },
            ..PlanetParams::default()
        }
    }

    /// `finish` again on the channels of an atlas, with `rivers`.
    fn refinish(base: &PlanetAtlas, p: &PlanetParams, rivers: Vec<River>) -> PlanetAtlas {
        finish(
            1,
            p,
            base.radius_m,
            base.cells,
            base.elevation.clone(),
            base.water_level.clone(),
            base.roughness.clone(),
            base.hardness.clone(),
            base.temperature.clone(),
            base.moisture.clone(),
            base.coast_distance.clone(),
            base.biome.clone(),
            rivers,
            base.hydro.clone(),
        )
    }

    fn straight_river(from_y: f64, points: usize, step: f64, width_m: f32, depth_m: f32) -> River {
        River {
            points: (0..points)
                .map(|k| RiverPoint {
                    dir: DVec3::new(1.0, from_y, -(k as f64) * step).normalize(),
                    level_m: 100.0 - 2.0 * k as f32,
                    discharge_m3_s: 0.0,
                    width_m,
                    depth_m,
                })
                .collect(),
        }
    }

    #[test]
    fn odd_and_tiny_grid_sizes_work_end_to_end() {
        for n in [2u32, 3, 5, 9, 21] {
            let p = params(n);
            let atlas = PlanetAtlas::placeholder(1, &p);
            assert_eq!(atlas.cells_per_face(), n);
            let mut bytes = Vec::new();
            atlas.write_to(&mut bytes).unwrap();
            let back = PlanetAtlas::read_from(&mut bytes.as_slice(), atlas.key()).unwrap();
            assert!(back == atlas, "round trip at {n} cells");
            let stats = atlas.stats();
            assert!(
                stats.land_fraction > 0.0 && stats.land_fraction < 1.0,
                "{stats:?}"
            );
            let d = DVec3::new(0.2, -0.5, 0.7);
            let s = atlas.sample(d);
            assert!(s.elevation_m.is_finite());
            assert!(atlas.nearest_land(d, 0.0).is_finite());
            let (lo, hi) = atlas.global_bounds_m();
            assert!(lo < hi);
            assert!(refinish(&atlas, &p, Vec::new()) == atlas);
        }
    }

    #[test]
    fn finish_is_idempotent_on_its_own_output() {
        let p = params(64);
        let a = PlanetAtlas::placeholder(1, &p);
        let b = refinish(&a, &p, Vec::new());
        assert!(a == b);
    }

    #[test]
    fn every_land_node_has_a_land_biome_and_every_sea_node_is_ocean() {
        let p = params(64);
        let atlas = PlanetAtlas::placeholder(3, &p);
        let n = atlas.cells as i32;
        let mut seen = [false; Biome::COUNT];
        for face in 0..6u8 {
            for j in 0..=n {
                for i in 0..=n {
                    let e = atlas.elevation.get(face, i, j);
                    let k = atlas.elevation.index(face, i, j);
                    let b = Biome::from_u8(atlas.biome[k]);
                    seen[b as usize] = true;
                    if e > 0.0 {
                        assert_ne!(b, Biome::Ocean, "land node {face}/{i}/{j}");
                        assert_eq!(atlas.water_level.data[k], PlanetAtlas::NO_WATER);
                    } else {
                        assert_eq!(b, Biome::Ocean, "sea node {face}/{i}/{j}");
                        assert_eq!(atlas.water_level.data[k], 0.0);
                    }
                }
            }
        }
        // Ghost rings carry a real biome too.
        assert!(atlas.biome.iter().all(|&b| usize::from(b) < Biome::COUNT));
        let stats = atlas.stats();
        println!(
            "placeholder biomes: {:?}",
            Biome::ALL
                .iter()
                .map(|b| (
                    b.name(),
                    (stats.biome_fractions[*b as usize] * 1000.0).round() / 10.0
                ))
                .collect::<Vec<_>>()
        );
        let present = seen.iter().filter(|&&s| s).count();
        assert!(present >= 6, "{present} biomes present: {seen:?}");
    }

    #[test]
    fn bounds_contain_every_nodes_surface_range_at_every_mip() {
        let p = params(64);
        let atlas = PlanetAtlas::placeholder(2, &p);
        let n = atlas.cells as i32;
        let mips = (atlas.bounds.levels.len()) as u8;
        assert!(mips >= 7, "64 cells reach one cell per face: {mips}");
        for face in 0..6u8 {
            for j in 0..=n {
                for i in 0..=n {
                    let e = atlas.elevation.get(face, i, j);
                    let reach = noise_reach_m(&p.terrain, atlas.roughness.get(face, i, j));
                    for mip in 0..mips {
                        // The cells whose 4 x 4 stencil holds this node.
                        for cj in (j - 2).max(0)..=(j + 1).min(n - 1) {
                            for ci in (i - 2).max(0)..=(i + 1).min(n - 1) {
                                let (lo, hi) = atlas.bounds_m(face, mip, ci >> mip, cj >> mip);
                                assert!(
                                    lo <= e - reach && e + reach <= hi,
                                    "node {face}/{i}/{j} mip {mip}: {e} +- {reach} outside {lo}..{hi}"
                                );
                            }
                        }
                    }
                }
            }
        }
        // The interpolant itself, everywhere, at every pyramid level.
        for k in 0..4000u64 {
            let h = splitmix64(k);
            let d = DVec3::new(
                (h & 0xffff) as f64 / 32768.0 - 1.0,
                ((h >> 16) & 0xffff) as f64 / 32768.0 - 1.0,
                ((h >> 32) & 0xffff) as f64 / 32768.0 - 1.0,
            );
            if d.length_squared() < 1e-4 {
                continue;
            }
            let (face, x, y) = locate(d);
            let u = super::super::grid_u(x, atlas.cells).floor() as i32;
            let v = super::super::grid_u(y, atlas.cells).floor() as i32;
            let (ci, cj) = (u.clamp(0, n - 1), v.clamp(0, n - 1));
            let e = atlas.elevation_m(d) as f32;
            for mip in 0..mips {
                let (lo, hi) = atlas.bounds_m(face, mip, ci >> mip, cj >> mip);
                assert!(lo <= e && e <= hi, "{e} outside {lo}..{hi} at mip {mip}");
            }
        }
        let (lo, hi) = atlas.global_bounds_m();
        let s = atlas.stats();
        assert!(f64::from(lo) < s.min_elevation_m && f64::from(hi) > s.max_elevation_m);
    }

    /// An atlas of flat high ground at 1,000 m with no noise reach beyond the plains share, so
    /// the bounds show nothing but the rivers.
    fn flat_atlas(base: &PlanetAtlas, p: &PlanetParams, rivers: Vec<River>) -> PlanetAtlas {
        let n = base.cells;
        finish(
            2,
            p,
            base.radius_m,
            n,
            FaceGrids::new(n, 1000.0),
            FaceGrids::new(n, PlanetAtlas::NO_WATER),
            FaceGrids::new(n, 0.0),
            base.hardness.clone(),
            base.temperature.clone(),
            base.moisture.clone(),
            base.coast_distance.clone(),
            vec![Biome::Temperate as u8; base.biome.len()],
            rivers,
            HydroData::empty(n),
        )
    }

    #[test]
    fn rivers_widen_the_bounds_downwards_and_list_the_cells_their_valley_crosses() {
        let p = params(64);
        let template = PlanetAtlas::placeholder(2, &p);
        let base = flat_atlas(&template, &p, Vec::new());
        assert!(base.river_cell_offsets.is_empty());
        let river = straight_river(0.1, 12, 0.01, 1_000.0, 30.0);
        let atlas = flat_atlas(&template, &p, vec![river.clone()]);
        let n = atlas.cells as i32;
        // The river runs along face 0; its segments are listed in the cells around them and
        // nowhere far away.
        let (face, x, y) = locate(river.points[5].dir);
        assert_eq!(face, 0);
        let (ci, cj) = (
            (super::super::grid_u(x, 64).floor() as i32).clamp(0, n - 1),
            (super::super::grid_u(y, 64).floor() as i32).clamp(0, n - 1),
        );
        let here = atlas.rivers_near(face, ci, cj);
        assert!(
            here.iter()
                .any(|s| s.river == 0 && (4..=5).contains(&s.from)),
            "{here:?}"
        );
        assert!(atlas.rivers_near(face, (ci + 30).min(n - 1), cj).is_empty());
        assert!(atlas.rivers_near(1, 5, 5).is_empty());
        assert!(atlas.rivers_near(face, -1, 0).is_empty());
        let total: usize = (0..6u8)
            .flat_map(|f| (0..n).flat_map(move |j| (0..n).map(move |i| (f, i, j))))
            .map(|(f, i, j)| atlas.rivers_near(f, i, j).len())
            .sum();
        assert_eq!(total, atlas.river_cell_segments.len());
        assert!(
            total >= 11,
            "every segment lists at least its own cell: {total}"
        );
        // Over flat ground the bounds of a listed cell reach the channel floor less the noise
        // reach, and cells away from the river keep the bounds of the riverless atlas.
        let reach = noise_reach_m(&p.terrain, 0.0);
        let (base_lo, base_hi) = base.bounds_m(face, 0, ci, cj);
        assert_eq!((base_lo, base_hi), (1000.0 - reach, 1000.0 + reach));
        let (lo, hi) = atlas.bounds_m(face, 0, ci, cj);
        let floor = river.points[5].level_m - river.points[5].depth_m;
        assert!(lo <= floor - reach, "{lo} {floor} {reach}");
        assert!(lo < base_lo - 800.0);
        assert_eq!(hi, base_hi);
        let far = (ci + 30).min(n - 1);
        assert_eq!(
            atlas.bounds_m(face, 0, far, cj),
            base.bounds_m(face, 0, far, cj)
        );
        // The coarser levels and the global bounds carry the channel too.
        assert!(atlas.bounds_m(face, 3, ci >> 3, cj >> 3).0 <= lo);
        assert!(atlas.global_bounds_m().0 <= floor - reach);
        // A deep channel below the sea level pulls the bounds down to its floor.
        let mut deep = river.clone();
        for point in &mut deep.points {
            point.depth_m = 400.0;
            point.level_m = -900.0;
        }
        let deep_atlas = flat_atlas(&template, &p, vec![deep]);
        let (deep_lo, _) = deep_atlas.bounds_m(face, 0, ci, cj);
        assert_eq!(deep_lo, -1300.0 - reach);
    }

    /// A lake on land: a direction over its bed is moved off it to a dry node, even though the
    /// bed lies above the beach height.
    #[test]
    fn nearest_land_is_never_a_lake_bed() {
        let p = params(64);
        let mut atlas = PlanetAtlas::placeholder(4, &p);
        let (face, i, j) = (0..6u8)
            .flat_map(|f| (8..56).flat_map(move |j| (8..56).map(move |i| (f, i, j))))
            .find(|&(f, i, j)| atlas.elevation.get(f, i, j) > 200.0)
            .expect("land at 200 m");
        for (di, dj) in (-1..=1).flat_map(|dj| (-1..=1).map(move |di| (di, dj))) {
            let level = atlas.elevation.get(face, i + di, j + dj) + 20.0;
            atlas.water_level.set(face, i + di, j + dj, level);
        }
        let bed = node_direction(face, 64, i, j);
        assert!(atlas.elevation_m(bed) > 3.0);
        let found = atlas.nearest_land(bed, 3.0);
        let (f, x, y) = locate(found);
        let (fi, fj) = atlas.elevation.nearest_node(x, y);
        assert_eq!(atlas.water_level.get(f, fi, fj), PlanetAtlas::NO_WATER);
        assert!((fi - i).abs() == 2 || (fj - j).abs() == 2, "({fi}, {fj})");
    }

    /// An island and a continent in an empty sea: the island is the nearest land of a point beside
    /// it, the start goes on to the continent (D73). Without a continent there is none to find.
    #[test]
    fn nearest_mainland_passes_an_island_by() {
        let p = params(64);
        let mut atlas = PlanetAtlas::placeholder(4, &p);
        for face in 0..6u8 {
            for (i, j) in (0..=64).flat_map(|j| (0..=64).map(move |i| (i, j))) {
                let island = face == 0 && (30..33).contains(&i) && (30..33).contains(&j);
                let continent = face == 0 && (45..64).contains(&i) && (20..45).contains(&j);
                let e = if island || continent { 100.0 } else { -100.0 };
                atlas.elevation.set(face, i, j, e);
                atlas.water_level.set(face, i, j, PlanetAtlas::NO_WATER);
            }
        }
        let beside = node_direction(0, 64, 28, 31);
        let node = |d: DVec3| {
            let (f, x, y) = locate(d);
            let (i, j) = atlas.elevation.nearest_node(x, y);
            (f, i, j)
        };
        assert_eq!(node(atlas.nearest_land(beside, 3.0)), (0, 30, 31));
        for from in [beside, node_direction(0, 64, 31, 31)] {
            let (f, i, _) = node(atlas.nearest_mainland(from, 3.0).unwrap());
            assert_eq!((f, i), (0, 45));
        }
        let inland = node_direction(0, 64, 55, 30);
        assert_eq!(
            atlas.nearest_mainland(inland, 3.0),
            Some(inland.normalize())
        );
        assert_eq!(atlas.nearest_mainland(inland, 200.0), None);
    }

    #[test]
    fn nearest_land_returns_land_and_the_direction_itself_on_land() {
        let p = params(64);
        let atlas = PlanetAtlas::placeholder(4, &p);
        for k in 0..400u64 {
            let h = splitmix64(k + 17);
            let d = DVec3::new(
                (h & 0xffff) as f64 / 32768.0 - 1.0,
                ((h >> 16) & 0xffff) as f64 / 32768.0 - 1.0,
                ((h >> 32) & 0xffff) as f64 / 32768.0 - 1.0,
            );
            if d.length_squared() < 1e-4 {
                continue;
            }
            for above in [0.0, 3.0] {
                let found = atlas.nearest_land(d, above);
                assert!((found.length() - 1.0).abs() < 1e-12);
                let dry = atlas.water_level_m(d) == f64::from(PlanetAtlas::NO_WATER);
                if atlas.elevation_m(d) > above && dry {
                    assert_eq!(found, d.normalize());
                } else {
                    let (face, x, y) = locate(found);
                    let (i, j) = atlas.elevation.nearest_node(x, y);
                    assert!(f64::from(atlas.elevation.get(face, i, j)) > above);
                    // The same direction twice gives the same node, and nothing closer exists
                    // among all nodes.
                    assert_eq!(atlas.nearest_land(d, above), found);
                    let n = atlas.cells as i32;
                    let want = d.normalize();
                    let best = (0..6u8)
                        .flat_map(|f| (0..=n).flat_map(move |j| (0..=n).map(move |i| (f, i, j))))
                        .filter(|&(f, i, j)| {
                            f64::from(atlas.elevation.get(f, i, j)) > above
                                && atlas.water_level.get(f, i, j) == PlanetAtlas::NO_WATER
                        })
                        .map(|(f, i, j)| (node_direction(f, n, i, j) - want).length())
                        .fold(f64::MAX, f64::min);
                    assert!(
                        ((found - want).length() - best).abs() < 1e-9,
                        "{} vs {best}",
                        (found - want).length()
                    );
                }
            }
        }
        // A planet without land above the threshold returns the direction.
        let d = DVec3::new(0.3, 0.2, 0.9).normalize();
        assert!((atlas.nearest_land(d, 1.0e9) - d).length() < 1e-12);
    }

    #[test]
    fn sample_agrees_with_the_single_channel_lookups() {
        let p = params(64);
        let atlas = PlanetAtlas::placeholder(6, &p);
        for k in 0..200u64 {
            let h = splitmix64(k + 99);
            let d = DVec3::new(
                (h & 0xffff) as f64 / 32768.0 - 1.0,
                ((h >> 16) & 0xffff) as f64 / 32768.0 - 1.0,
                ((h >> 32) & 0xffff) as f64 / 32768.0 - 1.0,
            );
            if d.length_squared() < 1e-4 {
                continue;
            }
            let s = atlas.sample(d);
            assert_eq!(s.elevation_m, atlas.elevation_m(d));
            assert_eq!(s.water_level_m, atlas.water_level_m(d));
            assert_eq!(s.biome, atlas.biome_at(d));
            use super::super::AtlasChannel;
            assert_eq!(
                s.temperature_c,
                atlas.interpolate(AtlasChannel::Temperature, d)
            );
        }
    }

    #[test]
    fn the_placeholder_is_cheap_at_64_cells_and_the_ghosts_of_water_are_never_garbage() {
        let p = params(64);
        let start = std::time::Instant::now();
        let atlas = PlanetAtlas::placeholder(1, &p);
        println!("placeholder at 64 cells: {:?}", start.elapsed());
        assert!(
            atlas
                .water_level
                .data
                .iter()
                .all(|&v| v == 0.0 || v == PlanetAtlas::NO_WATER)
        );
        let stats = atlas.stats();
        assert!(stats.continents >= 1);
        assert!(
            (stats.land_fraction - (1.0 - p.atlas.ocean_fraction)).abs() < 0.03,
            "{stats:?}"
        );
    }

    /// Prints the land moisture deciles and the biome shares of the placeholder, for tuning the
    /// biome table (`cargo test -p vx_worldgen -- --ignored --nocapture climate_report`).
    #[test]
    #[ignore]
    fn climate_report() {
        for seed in 1..=4u64 {
            let p = params(128);
            let atlas = PlanetAtlas::placeholder(seed, &p);
            let n = atlas.cells as i32;
            let mut moisture: Vec<f32> = Vec::new();
            let mut temperature: Vec<f32> = Vec::new();
            for face in 0..6u8 {
                for j in 0..=n {
                    for i in 0..=n {
                        if atlas.elevation.get(face, i, j) > 0.0 {
                            moisture.push(atlas.moisture.get(face, i, j));
                            temperature.push(atlas.temperature.get(face, i, j));
                        }
                    }
                }
            }
            moisture.sort_by(f32::total_cmp);
            temperature.sort_by(f32::total_cmp);
            let decile = |v: &[f32]| -> Vec<f32> {
                (0..=10)
                    .map(|k| v[(k * (v.len() - 1)) / 10])
                    .map(|x| (x * 100.0).round() / 100.0)
                    .collect()
            };
            let stats = atlas.stats();
            println!("seed {seed}: continents {}", stats.continents);
            println!("  land moisture deciles {:?}", decile(&moisture));
            println!("  land temperature deciles {:?}", decile(&temperature));
            let land = stats.land_fraction;
            println!(
                "  biome share of land {:?}",
                Biome::ALL
                    .iter()
                    .skip(1)
                    .map(|b| (
                        b.name(),
                        (stats.biome_fractions[*b as usize] / land * 1000.0).round() / 10.0
                    ))
                    .collect::<Vec<_>>()
            );
        }
    }

    /// Release timing of `finish` and of a file round trip at the design default of 512 cells
    /// (`cargo test --release -p vx_worldgen -- --ignored --nocapture finish_and_file_at_512`).
    #[test]
    #[ignore]
    fn finish_and_file_at_512_cells() {
        use std::time::Instant;
        let p = params(512);
        let t = Instant::now();
        let base = PlanetAtlas::placeholder(1, &p);
        println!("placeholder total at 512 cells: {:?}", t.elapsed());
        let rivers: Vec<River> = (0..150)
            .map(|k| {
                let a = splitmix64(k);
                let start = DVec3::new(
                    (a & 0xffff) as f64 / 32768.0 - 1.0,
                    ((a >> 16) & 0xffff) as f64 / 32768.0 - 1.0,
                    ((a >> 32) & 0xffff) as f64 / 32768.0 - 1.0,
                )
                .normalize_or(DVec3::X);
                let tangent = start.cross(DVec3::Y).normalize_or(DVec3::Z);
                River {
                    points: (0..200)
                        .map(|s| RiverPoint {
                            dir: (start + tangent * (s as f64 * 0.0028)).normalize(),
                            level_m: 500.0 - s as f32,
                            discharge_m3_s: 0.0,
                            width_m: 60.0 + s as f32 * 0.5,
                            depth_m: 6.0 + s as f32 * 0.05,
                        })
                        .collect(),
                }
            })
            .collect();
        let t = Instant::now();
        let with_rivers = refinish(&base, &p, rivers);
        println!(
            "finish at 512 cells with {} rivers, {} listed segments: {:?}",
            with_rivers.rivers.len(),
            with_rivers.river_cell_segments.len(),
            t.elapsed()
        );
        let t = Instant::now();
        let again = refinish(&base, &p, Vec::new());
        println!("finish at 512 cells without rivers: {:?}", t.elapsed());
        assert!(again == base);
        let small = params(64);
        let t = Instant::now();
        let _ = PlanetAtlas::placeholder(1, &small);
        println!("placeholder at 64 cells: {:?}", t.elapsed());
        let dir = std::env::temp_dir().join(format!("vx_atlas_bench_{}", std::process::id()));
        let progress = super::super::AtlasProgress::default();
        let (built, first) = PlanetAtlas::load_or_build(Some(&dir), 1, &p, 7, &progress);
        let file = std::fs::metadata(super::super::file::cache_path(&dir, built.key())).unwrap();
        println!(
            "load_or_build at 512 cells: build {:.0} ms (cached {}), file {} bytes",
            first.total_ms,
            first.cached,
            file.len()
        );
        let (loaded, second) = PlanetAtlas::load_or_build(Some(&dir), 1, &p, 7, &progress);
        println!(
            "load_or_build at 512 cells: load {:.0} ms (cached {})",
            second.total_ms, second.cached
        );
        assert!(second.cached && loaded == built);
        let _ = std::fs::remove_dir_all(&dir);
        let mut bytes = Vec::new();
        let t = Instant::now();
        with_rivers.write_to(&mut bytes).unwrap();
        println!("write {} bytes: {:?}", bytes.len(), t.elapsed());
        let t = Instant::now();
        let back = PlanetAtlas::read_from(&mut bytes.as_slice(), with_rivers.key()).unwrap();
        println!("read: {:?}", t.elapsed());
        assert!(back == with_rivers);
        let t = Instant::now();
        let stats = base.stats();
        println!("stats: {:?} {stats:?}", t.elapsed());
        let grid = super::super::climate::ClimateGrid::new(512);
        let t = Instant::now();
        let _ = NodeIdentity::new(512);
        println!("node identity: {:?}", t.elapsed());
        let t = Instant::now();
        let _ = grid.temperature(&base.elevation, &p, 1);
        println!("temperature: {:?}", t.elapsed());
        let t = Instant::now();
        let _ = grid.moisture(&base.elevation, &base.water_level, &[], &p);
        println!("moisture: {:?}", t.elapsed());
        let t = Instant::now();
        let _ = grid.coast_distance(&base.elevation, &p);
        println!("coast distance: {:?}", t.elapsed());
        let t = Instant::now();
        let _ = biomes::classify(&base.elevation, &base.temperature, &base.moisture, &p);
        println!("biome classification: {:?}", t.elapsed());
        let (mut total, mut worst, mut count) =
            (std::time::Duration::ZERO, std::time::Duration::ZERO, 0);
        for k in 0..400u64 {
            let h = splitmix64(k + 5);
            let d = DVec3::new(
                (h & 0xffff) as f64 / 32768.0 - 1.0,
                ((h >> 16) & 0xffff) as f64 / 32768.0 - 1.0,
                ((h >> 32) & 0xffff) as f64 / 32768.0 - 1.0,
            );
            if d.length_squared() < 1e-4 || base.elevation_m(d) > 3.0 {
                continue;
            }
            let t = Instant::now();
            let _ = base.nearest_land(d, 3.0);
            let e = t.elapsed();
            total += e;
            worst = worst.max(e);
            count += 1;
        }
        println!(
            "nearest_land over {count} ocean directions: mean {:?}, worst {worst:?}",
            total / count.max(1)
        );
    }
}
