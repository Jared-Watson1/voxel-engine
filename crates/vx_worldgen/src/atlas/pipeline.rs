//! The atlas pipeline of D31 in order: the sphere graph, plates, crust and uplift, the stream power
//! solve, the final surface with lakes and rivers, the roughness, the climate and biomes, and the
//! shared `finish` (ghost rings, mips, bounds, river cell lists, the GPU water layers).

use std::time::Instant;

use glam::DVec3;
use vx_core::PlanetParams;

use super::drainage::{self, Surface, quantile_level};
use super::erosion::{self, ErosionSettings};
use super::graph::{NONE, SphereGraph, distances_from, par_chunks};
use super::placeholder::{self, biome_of};
use super::{
    AtlasProgress, AtlasReport, AtlasStage, Biome, FaceGrids, PlanetAtlas, locate, plates, rivers,
};

impl PlanetAtlas {
    /// [`PlanetAtlas::build`] with the wall time of every stage.
    pub fn build_with_report(
        seed: u64,
        params: &PlanetParams,
        threads: usize,
        progress: &AtlasProgress,
    ) -> (PlanetAtlas, AtlasReport) {
        build(seed, params, threads.max(1), progress)
    }

    /// The plates, boundary classes and uplift of the tectonic stage alone, for the viewer.
    pub fn tectonics(seed: u64, params: &PlanetParams, threads: usize) -> TectonicsView {
        let threads = threads.max(1);
        let cells = params.atlas.cells_per_face.max(2);
        let graph = SphereGraph::new(cells, params.radius_m(), seed, threads);
        let tectonics = plates::build(&graph, seed, params, threads);
        TectonicsView { graph, tectonics }
    }
}

/// The tectonic stage's per vertex output, looked up by direction.
pub struct TectonicsView {
    graph: SphereGraph,
    tectonics: plates::Tectonics,
}

impl TectonicsView {
    pub fn plate_count(&self) -> usize {
        self.tectonics.plates.count()
    }

    /// Share of the surface on continental plates.
    pub fn continental_share(&self) -> f64 {
        self.tectonics.plates.continental_share()
    }

    /// Plate id of the nearest vertex.
    pub fn plate_at(&self, dir: DVec3) -> u8 {
        self.tectonics.plates.plate[self.graph.vertex_near(dir) as usize]
    }

    pub fn is_continental(&self, plate: u8) -> bool {
        self.tectonics.plates.continental[usize::from(plate)]
    }

    /// Boundary class of the nearest vertex: 0 none, 1 convergent, 2 divergent, 3 transform.
    pub fn boundary_at(&self, dir: DVec3) -> u8 {
        self.tectonics.boundary[self.graph.vertex_near(dir) as usize]
    }

    /// Uplift rate of the nearest vertex as a share of the reference rate.
    pub fn uplift_at(&self, dir: DVec3) -> f64 {
        self.tectonics.uplift[self.graph.vertex_near(dir) as usize]
    }
}

fn build(
    seed: u64,
    params: &PlanetParams,
    threads: usize,
    progress: &AtlasProgress,
) -> (PlanetAtlas, AtlasReport) {
    profiling::scope!("atlas build");
    let start = Instant::now();
    let mut stage_ms: Vec<(AtlasStage, f64)> = Vec::new();
    let mut lap = Instant::now();
    let mut end_stage = |stage: AtlasStage, lap: &mut Instant| {
        stage_ms.push((stage, lap.elapsed().as_secs_f64() * 1.0e3));
        *lap = Instant::now();
    };
    let cells = params.atlas.cells_per_face.max(2);
    let radius_m = params.radius_m();

    progress.set(AtlasStage::Plates, 0);
    let (graph, plates) = {
        profiling::scope!("atlas plates");
        let graph = SphereGraph::new(cells, radius_m, seed, threads);
        let plates = plates::assign_plates(&graph, seed, params, threads);
        (graph, plates)
    };
    end_stage(AtlasStage::Plates, &mut lap);

    progress.set(AtlasStage::Uplift, 0);
    let fields = {
        profiling::scope!("atlas uplift");
        plates::crust_and_uplift(&graph, &plates, seed, params, threads)
    };
    drop(plates);
    end_stage(AtlasStage::Uplift, &mut lap);

    progress.set(AtlasStage::Erosion, 0);
    let eroded = {
        profiling::scope!("atlas erosion");
        // The provisional sea level puts `ocean_fraction` of the vertices under the sea once the
        // uplift has raised the arcs and hotspots out of it (land stays land: erosion stops at
        // the sea level), so the final sea level moves little.
        let relief = params.atlas.relief_m;
        let raised: Vec<f64> = fields
            .crust_m
            .iter()
            .zip(&fields.sea_uplift)
            .map(|(c, u)| c + u * relief)
            .collect();
        let sea_level = quantile_level(&raised, params.atlas.ocean_fraction);
        drop(raised);
        let mut h: Vec<f64> = fields.crust_m.iter().map(|c| c - sea_level).collect();
        erosion::erode(
            &graph,
            &mut h,
            &fields,
            &ErosionSettings {
                steps: params.atlas.erosion_steps,
                strength: params.atlas.erosion_strength,
                relief_m: relief,
            },
            threads,
            progress,
        );
        h
    };
    end_stage(AtlasStage::Erosion, &mut lap);

    progress.set(AtlasStage::Drainage, 0);
    let (surface, rivers, roughness) = {
        profiling::scope!("atlas drainage");
        let mut eroded = eroded;
        for (h, s) in eroded.iter_mut().zip(&fields.subsidence_m) {
            *h -= s;
        }
        let surface = drainage::finalise(&graph, eroded, params, seed, threads);
        progress.set(AtlasStage::Drainage, 50);
        let rivers = rivers::trace(&graph, &surface, params);
        let roughness = drainage::roughness(&graph, &surface, &fields.hardness, params, threads);
        (surface, rivers, roughness)
    };
    end_stage(AtlasStage::Drainage, &mut lap);

    progress.set(AtlasStage::Climate, 0);
    let to_f32 = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };
    let elevation = graph.to_face_grids(&to_f32(&surface.elevation), 0.0, threads);
    let water_level = graph.to_face_grids(&water_levels(&surface), PlanetAtlas::NO_WATER, threads);
    // Climate and biomes: a latitude stand in with the shape of M3 workstream A2's
    // `climate::Climate::compute(&elevation, &water_level, &rivers, params, seed)` and
    // `biomes::classify(&elevation, &temperature, &moisture, params)`, which replace these calls.
    let climate = {
        profiling::scope!("atlas climate");
        InterimClimate::compute(&graph, &surface, &elevation, params, threads)
    };
    end_stage(AtlasStage::Climate, &mut lap);

    progress.set(AtlasStage::Biomes, 0);
    let biome = {
        profiling::scope!("atlas biomes");
        interim_biomes(&elevation, &climate.temperature, &climate.moisture, params)
    };
    end_stage(AtlasStage::Biomes, &mut lap);

    progress.set(AtlasStage::Finishing, 0);
    let atlas = {
        profiling::scope!("atlas finish");
        let roughness = graph.to_face_grids(&to_f32(&roughness), 0.0, threads);
        let hardness = graph.to_face_grids(&to_f32(&fields.hardness), 0.0, threads);
        let lakes = surface.lake_level_m.len();
        drop(surface);
        drop(graph);
        placeholder::finish(
            seed,
            params,
            radius_m,
            cells,
            elevation,
            water_level,
            roughness,
            hardness,
            climate.temperature,
            climate.moisture,
            climate.coast_distance,
            biome,
            rivers,
            lakes,
        )
    };
    end_stage(AtlasStage::Finishing, &mut lap);
    progress.set(AtlasStage::Done, 100);
    let total_ms = start.elapsed().as_secs_f64() * 1.0e3;
    (
        atlas,
        AtlasReport {
            cached: false,
            total_ms,
            stage_ms,
        },
    )
}

/// The water level per vertex: 0 on the sea, the lake level on lakes, none elsewhere.
fn water_levels(surface: &Surface) -> Vec<f32> {
    (0..surface.elevation.len())
        .map(|v| {
            if surface.sea[v] {
                0.0
            } else if surface.lake[v] != NONE {
                surface.lake_level_m[surface.lake[v] as usize] as f32
            } else {
                PlanetAtlas::NO_WATER
            }
        })
        .collect()
}

/// The latitude climate standing in for M3 workstream A2's climate stage, in its layout (interior
/// nodes set, ghosts left for `finish`).
struct InterimClimate {
    temperature: FaceGrids,
    moisture: FaceGrids,
    coast_distance: FaceGrids,
}

impl InterimClimate {
    /// Temperature from the latitude and the lapse rate, moisture from the latitude and the
    /// distance to the coast (along the graph from the sea vertices).
    fn compute(
        graph: &SphereGraph,
        surface: &Surface,
        elevation: &FaceGrids,
        params: &PlanetParams,
        threads: usize,
    ) -> Self {
        let sea = &surface.sea;
        let sources: Vec<u32> = (0..graph.len())
            .filter(|&v| sea[v] && graph.neighbours_of(v).0.iter().any(|&u| !sea[u as usize]))
            .map(|v| v as u32)
            .collect();
        let (dist, _) = distances_from(graph, &sources, f64::INFINITY, |_, b| !sea[b]);
        let coast: Vec<f32> = dist
            .iter()
            .zip(sea)
            .map(|(&d, &s)| {
                if s {
                    0.0
                } else if d.is_finite() {
                    d as f32
                } else {
                    graph.radius_m as f32
                }
            })
            .collect();
        let coast_distance = graph.to_face_grids(&coast, 0.0, threads);

        let a = &params.atlas;
        let n = elevation.cells as i32;
        let mut temperature = FaceGrids::new(elevation.cells, 0.0);
        let mut moisture = FaceGrids::new(elevation.cells, 1.0);
        let stride = elevation.stride();
        let face_len = stride * stride;
        let range_m = a.moisture_range_km * 1000.0;
        for (grid, is_temperature) in [(&mut temperature, true), (&mut moisture, false)] {
            par_chunks(threads.min(6), &mut grid.data, face_len, |start, out| {
                for (fo, data) in out.chunks_mut(face_len).enumerate() {
                    let face = (start / face_len + fo) as u8;
                    for j in 0..=n {
                        for i in 0..=n {
                            let d = super::node_direction(face, n, i, j);
                            let e = f64::from(elevation.get(face, i, j));
                            let lat_sin = d.y.clamp(-1.0, 1.0);
                            let cos2 = 1.0 - lat_sin * lat_sin;
                            let k = (j + 1) as usize * stride + (i + 1) as usize;
                            data[k] = if is_temperature {
                                let sea_level_c = a.pole_temperature_c
                                    + (a.equator_temperature_c - a.pole_temperature_c) * cos2;
                                (sea_level_c - a.lapse_rate_c_per_km * e.max(0.0) / 1000.0) as f32
                            } else if e <= 0.0 {
                                1.0
                            } else {
                                let band = 0.35 + 0.65 * cos2 * (1.0 - 0.5 * lat_sin.abs());
                                let inland = f64::from(coast_distance.get(face, i, j)) / range_m;
                                (band * (0.45 + 0.55 / (1.0 + inland))).clamp(0.0, 1.0) as f32
                            };
                        }
                    }
                }
            });
        }
        Self {
            temperature,
            moisture,
            coast_distance,
        }
    }
}

/// Biome ids in the ghost inclusive face grid layout from the placeholder's table (A2 replaces
/// it); a ghost node takes the biome of the vertex nearest its direction.
fn interim_biomes(
    elevation: &FaceGrids,
    temperature: &FaceGrids,
    moisture: &FaceGrids,
    params: &PlanetParams,
) -> Vec<u8> {
    let n = elevation.cells as i32;
    let snow = params.atlas.snow_temperature_c;
    let mut biome = vec![Biome::Ocean as u8; elevation.data.len()];
    let at = |face: u8, i: i32, j: i32| -> u8 {
        biome_of(
            f64::from(elevation.get(face, i, j)),
            f64::from(temperature.get(face, i, j)),
            f64::from(moisture.get(face, i, j)),
            snow,
        ) as u8
    };
    for face in 0..6u8 {
        for j in 0..=n {
            for i in 0..=n {
                biome[elevation.index(face, i, j)] = at(face, i, j);
            }
        }
    }
    for face in 0..6u8 {
        for j in -1..=n + 1 {
            for i in -1..=n + 1 {
                if i >= 0 && j >= 0 && i <= n && j <= n {
                    continue;
                }
                let d = super::node_direction(face, n, i, j);
                let (f, x, y) = locate(d);
                let (ni, nj) = elevation.nearest_node(x, y);
                biome[elevation.index(face, i, j)] = biome[elevation.index(f, ni, nj)];
            }
        }
    }
    biome
}

#[cfg(test)]
mod tests {
    use std::sync::OnceLock;

    use super::*;
    use crate::seed::splitmix64;
    use vx_core::AtlasParams;

    fn params(cells: u32) -> PlanetParams {
        PlanetParams {
            atlas: AtlasParams {
                cells_per_face: cells,
                ..AtlasParams::default()
            },
            ..PlanetParams::default()
        }
    }

    /// The atlas at 128 cells and the defaults, built once for the tests that only read it.
    fn shared() -> &'static (PlanetAtlas, AtlasReport) {
        static ATLAS: OnceLock<(PlanetAtlas, AtlasReport)> = OnceLock::new();
        ATLAS.get_or_init(|| {
            PlanetAtlas::build_with_report(1, &params(128), 7, &AtlasProgress::default())
        })
    }

    /// A hash of every bit the atlas holds: channels, biomes, mips, bounds, rivers and lists.
    fn fingerprint(atlas: &PlanetAtlas) -> u64 {
        let mut h = 0u64;
        let mut mix = |x: u64| h = splitmix64(h ^ x);
        let grid = |g: &FaceGrids, mix: &mut dyn FnMut(u64)| {
            mix(u64::from(g.cells));
            for &x in &g.data {
                mix(u64::from(x.to_bits()));
            }
        };
        for g in [
            &atlas.elevation,
            &atlas.water_level,
            &atlas.roughness,
            &atlas.hardness,
            &atlas.temperature,
            &atlas.moisture,
            &atlas.coast_distance,
        ] {
            grid(g, &mut mix);
        }
        for g in &atlas.elevation_mips {
            grid(g, &mut mix);
        }
        for &b in &atlas.biome {
            mix(u64::from(b));
        }
        for level in &atlas.bounds.levels {
            for (lo, hi) in level.lo.iter().zip(&level.hi) {
                mix(u64::from(lo.to_bits()) << 32 | u64::from(hi.to_bits()));
            }
        }
        for river in &atlas.rivers {
            mix(river.points.len() as u64);
            for p in &river.points {
                mix(p.dir.x.to_bits());
                mix(p.dir.y.to_bits());
                mix(p.dir.z.to_bits());
                mix(u64::from(p.level_m.to_bits()));
                mix(u64::from(p.width_m.to_bits()) << 32 | u64::from(p.depth_m.to_bits()));
            }
        }
        for &o in &atlas.river_cell_offsets {
            mix(u64::from(o));
        }
        for s in &atlas.river_cell_segments {
            mix(u64::from(s.river) << 32 | u64::from(s.from));
        }
        mix(atlas.lakes as u64);
        for &w in &atlas.water_level_layers {
            mix(u64::from(w.to_bits()));
        }
        h
    }

    #[test]
    fn atlas_is_byte_identical_across_thread_counts_and_runs() {
        let p = params(128);
        let reference = fingerprint(&shared().0);
        for threads in [1usize, 3, 7] {
            let (atlas, _) =
                PlanetAtlas::build_with_report(1, &p, threads, &AtlasProgress::default());
            assert_eq!(fingerprint(&atlas), reference, "{threads} threads");
            assert!(atlas == shared().0);
        }
        let other = PlanetAtlas::build(2, &p, 7, &AtlasProgress::default());
        assert_ne!(fingerprint(&other), reference, "the seed changes the atlas");
    }

    #[test]
    fn atlas_stats_at_the_defaults() {
        let (atlas, report) = shared();
        let stats = atlas.stats();
        println!("stats at 128 cells: {stats:?}");
        println!(
            "stages: {:?}, total {:.0} ms",
            report.stage_ms, report.total_ms
        );
        let target = 1.0 - AtlasParams::default().ocean_fraction;
        assert!(
            (stats.land_fraction - target).abs() < 0.02,
            "land {} vs {target}",
            stats.land_fraction
        );
        assert!(stats.continents >= 3, "{} continents", stats.continents);
        // At 128 cells a vertex drains about 54 km^2, over the 40 km^2 river threshold, so the
        // threshold of 2.5 vertex areas applies (135 km^2) and the count is far above 100; at
        // 512 cells (3.4 km^2 per vertex) the 40 km^2 threshold applies.
        assert!(stats.rivers >= 100, "{} rivers", stats.rivers);
        let max = AtlasParams::default().relief_m;
        assert!(
            (stats.max_elevation_m - max).abs() < 1.0,
            "{}",
            stats.max_elevation_m
        );
        assert!(stats.min_elevation_m < -1000.0);
        for g in [
            &atlas.elevation,
            &atlas.roughness,
            &atlas.temperature,
            &atlas.moisture,
        ] {
            assert!(g.data.iter().all(|x| x.is_finite()));
        }
        for r in &atlas.roughness.interior() {
            assert!((0.0..=1.0).contains(r));
        }
    }

    #[test]
    fn every_land_vertex_drains_to_the_sea_or_a_lake_and_areas_add_up() {
        let p = params(64);
        let graph = SphereGraph::new(64, p.radius_m(), 3, 3);
        let plates = plates::assign_plates(&graph, 3, &p, 3);
        let f = plates::crust_and_uplift(&graph, &plates, 3, &p, 3);
        let sea_level = quantile_level(&f.crust_m, p.atlas.ocean_fraction);
        let mut h: Vec<f64> = f.crust_m.iter().map(|c| c - sea_level).collect();
        let settings = ErosionSettings {
            steps: p.atlas.erosion_steps,
            strength: p.atlas.erosion_strength,
            relief_m: p.atlas.relief_m,
        };
        erosion::erode(&graph, &mut h, &f, &settings, 3, &AtlasProgress::default());
        let s = drainage::finalise(&graph, h, &p, 3, 3);
        let net = &s.network;
        let land: Vec<usize> = (0..graph.len()).filter(|&v| !s.sea[v]).collect();
        assert_eq!(net.stack.len(), land.len());
        for &v in &land {
            let mut x = v;
            let mut steps = 0;
            // Downhill on the filled surface to the sea (lakes drain through their spill point).
            while !s.sea[x] {
                let r = net.receiver[x];
                assert_ne!(r, NONE, "land vertex {x} has no receiver");
                assert!(s.fill[r as usize] < s.fill[x] || s.sea[r as usize]);
                x = r as usize;
                steps += 1;
                assert!(steps <= land.len());
            }
            // No undrained pit on land: a vertex under its fill level is on a lake.
            if s.fill[v] > s.elevation[v] {
                assert_ne!(s.lake[v], NONE, "an undrained pit at {v}");
            }
        }
        let land_area: f64 = land.iter().map(|&v| graph.area_m2[v]).sum();
        let drained: f64 = (0..graph.len())
            .filter(|&v| s.sea[v])
            .map(|v| net.area_m2[v] - graph.area_m2[v])
            .sum();
        assert!((drained - land_area).abs() < 1e-6 * land_area);

        let rivers = rivers::trace(&graph, &s, &p);
        assert!(!rivers.is_empty());
        let threshold = rivers::threshold_m2(&graph, &p);
        for river in &rivers {
            assert!(river.points.len() >= 2);
            for pair in river.points.windows(2) {
                assert!(
                    pair[1].level_m <= pair[0].level_m,
                    "river levels rise downstream"
                );
                assert!(pair[0].width_m > 0.0 && pair[0].depth_m > 0.0);
            }
            // The last point is the sea, a lake or a vertex continuing another river.
            let last = river.points.last().unwrap();
            let v = graph.vertex_near(last.dir) as usize;
            let ends = s.sea[v] || s.lake[v] != NONE || net.area_m2[v] >= threshold;
            assert!(ends, "a river ends nowhere at {v}");
            if s.sea[v] {
                assert_eq!(last.level_m, 0.0);
            }
        }
    }

    #[test]
    fn range_ends_build() {
        type Edit = fn(&mut AtlasParams);
        let cases: [(&str, Edit); 13] = [
            ("4 plates", |a| a.plate_count = 4),
            ("64 plates", |a| a.plate_count = 64),
            ("no ocean", |a| a.ocean_fraction = 0.0),
            ("most ocean", |a| a.ocean_fraction = 0.95),
            ("no erosion steps", |a| a.erosion_steps = 0),
            ("no erosion", |a| a.erosion_strength = 0.0),
            ("full erosion", |a| a.erosion_strength = 1.0),
            ("small rivers", |a| a.river_area_km2 = 1.0),
            ("huge rivers", |a| a.river_area_km2 = 1.0e6),
            ("low relief", |a| a.relief_m = 100.0),
            ("high relief", |a| a.relief_m = 12_000.0),
            ("shallow ocean", |a| a.ocean_depth_m = 100.0),
            ("deep ocean", |a| a.ocean_depth_m = 10_000.0),
        ];
        for (name, edit) in cases {
            let mut p = params(64);
            edit(&mut p.atlas);
            p.atlas.erosion_steps = p.atlas.erosion_steps.min(24);
            let atlas = PlanetAtlas::build(5, &p, 2, &AtlasProgress::default());
            let stats = atlas.stats();
            println!("{name}: {stats:?}");
            let target = 1.0 - p.atlas.ocean_fraction;
            assert!(
                (stats.land_fraction - target).abs() < 0.02,
                "{name}: {stats:?}"
            );
            assert!(atlas.elevation.data.iter().all(|x| x.is_finite()), "{name}");
            assert!(stats.max_elevation_m <= p.atlas.relief_m + 1.0, "{name}");
            assert!(stats.max_elevation_m > 0.5 * p.atlas.relief_m, "{name}");
        }
        for radius_km in [10.0, 6000.0] {
            let mut p = params(64);
            p.radius_km = radius_km;
            p.atlas.erosion_steps = 24;
            let stats = PlanetAtlas::build(1, &p, 2, &AtlasProgress::default()).stats();
            println!("radius {radius_km} km: {stats:?}");
            assert!((stats.land_fraction - 0.38).abs() < 0.02);
        }
    }

    /// The top of the step range: the diffusion share per step and the network refresh at a tiny
    /// step size.
    #[test]
    fn most_erosion_steps_build() {
        let mut p = params(64);
        p.atlas.erosion_steps = 2000;
        let atlas = PlanetAtlas::build(5, &p, 3, &AtlasProgress::default());
        let stats = atlas.stats();
        println!("2000 steps: {stats:?}");
        assert!((stats.land_fraction - 0.38).abs() < 0.02, "{stats:?}");
        assert!(atlas.elevation.data.iter().all(|x| x.is_finite()));
        assert!(stats.rivers > 0 && stats.continents >= 1);
    }

    #[test]
    #[ignore = "timing, run in release: cargo test -p vx_worldgen --release -- --ignored"]
    fn build_at_128_cells_is_fast() {
        let p = params(128);
        let mut best = f64::MAX;
        for _ in 0..3 {
            let t0 = Instant::now();
            let (_, report) = PlanetAtlas::build_with_report(1, &p, 7, &AtlasProgress::default());
            best = best.min(t0.elapsed().as_secs_f64() * 1e3);
            println!(
                "128 cells, 7 threads: {:.0} ms {:?}",
                report.total_ms, report.stage_ms
            );
        }
        assert!(best < 2000.0, "{best} ms");
    }
}
