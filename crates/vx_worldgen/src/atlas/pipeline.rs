//! The atlas pipeline of D31 in order: the sphere graph, plates, crust and uplift, the stream power
//! solve, the final surface with lakes and rivers, the roughness, the climate and biomes, and the
//! shared `finish` (ghost rings, mips, bounds, river cell lists, the GPU water layers).

use std::time::Instant;

use glam::DVec3;
use vx_core::PlanetParams;

use super::Biome;
use super::FaceGrids;
use super::climate::ClimateGrid;
use super::drainage::{self, Surface, quantile_level};
use super::erosion::{self, ErosionSettings};
use super::graph::{NONE, SphereGraph};
use super::placeholder;
use super::{
    AtlasProgress, AtlasReport, AtlasStage, HydroData, PlanetAtlas, hydrology, lakes, plates,
    rivers,
};
use crate::geology::{self, Events, Geology, Province, TectonicFields, VertexTectonics};
use crate::hydro::LakeType;
use crate::landmark::{
    self, AtlasView, ElevationGrid, Landmark, LandmarkTable, RecipeStage, ViewHydro,
};
use crate::seed::{STREAM_PROVINCES, derive_seed64};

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
    /// Number of tectonic plates.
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

    /// Whether `plate` is continental crust rather than oceanic.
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

/// `params` with the atlas inputs the planet's physics sets (D69): the relief after the gravity
/// ([`PlanetParams::effective_relief_m`]) and the erosion strength after the age
/// ([`PlanetParams::effective_erosion_strength`]). Both are the configured values bit for bit at
/// the reference gravity and age, so the default world is unchanged.
pub(crate) fn effective_params(params: &PlanetParams) -> PlanetParams {
    let mut out = *params;
    out.atlas.relief_m = params.effective_relief_m();
    out.atlas.erosion_strength = params.effective_erosion_strength();
    out
}

fn build(
    seed: u64,
    params: &PlanetParams,
    threads: usize,
    progress: &AtlasProgress,
) -> (PlanetAtlas, AtlasReport) {
    profiling::scope!("atlas build");
    // The cache key hashes the configured parameters, not the effective ones.
    let key = super::file::cache_key(seed, params);
    let effective = effective_params(params);
    let params = &effective;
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
    // The tectonic fields the geology keeps (D67).
    let tectonics = {
        let poles: Vec<(DVec3, f64)> = plates
            .pole
            .iter()
            .zip(&plates.rate)
            .map(|(&p, &r)| (p, r))
            .collect();
        let hotspots =
            geology::events::hotspots(&graph, &fields.hotspots, &plates.plate, &poles, seed);
        VertexTectonics {
            plate: plates.plate.clone(),
            continental: plates
                .plate
                .iter()
                .map(|&p| plates.continental[usize::from(p)])
                .collect(),
            class: fields.nearest_class.clone(),
            distance_m: fields.boundary_distance_m.clone(),
            uplift: fields.uplift.iter().map(|&u| u as f32).collect(),
            hotspots,
            reach_m: fields.reach_m as f32,
        }
    };
    drop(plates);
    end_stage(AtlasStage::Uplift, &mut lap);

    let climate_grid = ClimateGrid::new(cells).with_winds(seed);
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
        let mut rain = |h: &[f64]| -> Vec<f64> {
            // The land is scaled to `relief_m` as `finalise` does, so the orography is in
            // the metres the final surface has.
            let top = h.iter().copied().fold(0.0f64, f64::max);
            let scale = if top > 0.0 { relief / top } else { 1.0 };
            let metres: Vec<f32> = h
                .iter()
                .map(|&x| {
                    if x > 0.0 {
                        (x * scale) as f32
                    } else {
                        x as f32
                    }
                })
                .collect();
            let grid = graph.to_face_grids(&metres, 0.0, threads);
            let p = climate_grid.precipitation_without_sources(&grid, params);
            graph.vertex_values(&p).into_iter().map(f64::from).collect()
        };
        erosion::erode(
            &graph,
            &mut h,
            &fields,
            &ErosionSettings {
                steps: params.atlas.erosion_steps,
                strength: params.atlas.erosion_strength,
                relief_m: relief,
                uplift_scale: params.tectonic_activity,
                precipitation_share: params.atlas.precipitation_erosion,
            },
            threads,
            progress,
            Some(&mut rain),
        );
        h
    };
    end_stage(AtlasStage::Erosion, &mut lap);

    progress.set(AtlasStage::Drainage, 0);
    let (mut surface, mut geo) = {
        profiling::scope!("atlas drainage");
        let mut eroded = eroded;
        for (h, s) in eroded.iter_mut().zip(&fields.subsidence_m) {
            *h -= s;
        }
        let shaped = drainage::shape(&graph, eroded, params, seed, threads);
        // Provinces and events on the shaped surface, then the pre hydrology landmarks written
        // into it before the drainage, so rivers route around them (D67, D68).
        let (province, provinces) =
            geology::assign_provinces(&graph, &tectonics, &shaped, params, seed, threads);
        let events = geology::events::events(&graph, &tectonics, &shaped, params, seed);
        let mut geo = BuildGeology {
            elevation: shaped,
            contribution: vec![0.0; graph.len()],
            province,
            provinces,
            events,
            placed: Vec::new(),
        };
        geo.stage(
            RecipeStage::PreHydrology,
            &graph,
            &tectonics,
            &fields.hardness,
            None,
            None,
            &[],
            params,
            seed,
        );
        let formed = std::mem::take(&mut geo.elevation);
        let before: Vec<f64> = if geo.placed.is_empty() {
            Vec::new()
        } else {
            formed.clone()
        };
        let surface = drainage::drain(&graph, formed, threads);
        // A pit the drainage fills inside a landmark (a bowl smaller than two atlas cells) is
        // filled in the atlas only: the fill joins the landmark channel, so the near levels,
        // which replace that channel with the recipe's own term, keep the bowl (D68).
        geo.keep_raised(&before, &surface.elevation);
        (surface, geo)
    };
    end_stage(AtlasStage::Drainage, &mut lap);

    progress.set(AtlasStage::Climate, 0);
    let to_f32 = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };
    // The climate with the rivers of the full basins and no lakes: the rain and the warmth the
    // water balance of the lakes needs (D56).
    let (mut air, dry_precipitation, dry_temperature) = {
        profiling::scope!("atlas climate");
        let elevation = graph.to_face_grids(&to_f32(&surface.elevation), 0.0, threads);
        let (rivers, _) = rivers::trace(&graph, &surface, params);
        let mut air = climate_grid.air(&elevation, params);
        air.sweep(&climate_grid, None, &rivers);
        let (_, precipitation) = air.channels(&climate_grid, params);
        let temperature = climate_grid.temperature(&elevation, params, seed);
        (
            air,
            graph.vertex_values(&precipitation),
            graph.vertex_values(&temperature),
        )
    };
    end_stage(AtlasStage::Climate, &mut lap);

    let (rivers, river_vertices, roughness) = {
        profiling::scope!("atlas lakes and rivers");
        let before = surface.elevation.clone();
        lakes::balance(
            &graph,
            &mut surface,
            &lakes::Climate {
                precipitation_m: &dry_precipitation,
                temperature_c: &dry_temperature,
                params,
            },
            &geo.placed,
        );
        geo.keep_raised(&before, &surface.elevation);
        let (mut rivers, mut river_vertices) = rivers::trace(&graph, &surface, params);
        // Fresh lava carries no streams: river heads on young shields and lava fields start at
        // the edge of the fresh flows (D68).
        landmark::trim_permeable_heads(&mut rivers, &mut river_vertices, &graph, &geo.placed);
        let mut roughness =
            drainage::roughness(&graph, &surface, &fields.hardness, params, threads);
        // Old worlds are smoother and young ones rougher (D69); exactly 1 at the reference age,
        // where the channel is left untouched. The power is deterministic (D5).
        let power = params.roughness_exponent();
        if power != 1.0 {
            for r in &mut roughness {
                *r = hydrology::pow_det(*r, power).clamp(0.0, 1.0);
            }
        }
        (rivers, river_vertices, roughness)
    };
    end_stage(AtlasStage::Drainage, &mut lap);

    let mut elevation = graph.to_face_grids(&to_f32(&surface.elevation), 0.0, threads);
    let mut vertex_water = water_levels(&surface);
    let mut water_level = graph.to_face_grids(&vertex_water, PlanetAtlas::NO_WATER, threads);
    let climate = {
        profiling::scope!("atlas climate");
        // The air goes on from its state before the balance; its paths over the few pits the
        // balance filled keep the elevation they were built with.
        air.sweep(&climate_grid, Some(&water_level), &rivers);
        let (moisture, precipitation) = air.channels(&climate_grid, params);
        super::climate::Climate {
            temperature: climate_grid.temperature(&elevation, params, seed),
            moisture,
            coast_distance: climate_grid.coast_distance(&elevation, params),
            precipitation,
        }
    };
    drop(air);
    end_stage(AtlasStage::Climate, &mut lap);

    progress.set(AtlasStage::Biomes, 0);
    let biome = {
        profiling::scope!("atlas biomes");
        super::biomes::classify(&elevation, &climate.temperature, &climate.moisture, params)
    };
    end_stage(AtlasStage::Biomes, &mut lap);

    progress.set(AtlasStage::Hydrology, 0);
    let mut rivers = rivers;
    let hydro = {
        profiling::scope!("atlas hydrology");
        let precipitation_m = graph.vertex_values(&climate.precipitation);
        let temperature_c = graph.vertex_values(&climate.temperature);
        let h = hydrology::compute(&hydrology::Inputs {
            graph: &graph,
            surface: &surface,
            precipitation_m: &precipitation_m,
            temperature_c: &temperature_c,
            threshold_m2: rivers::threshold_m2(&graph, params),
            params,
        });
        let mut river_mix = Vec::new();
        let mut river_offsets = vec![0u32];
        for (river, ids) in rivers.iter_mut().zip(&river_vertices) {
            for (point, &v) in river.points.iter_mut().zip(ids) {
                point.discharge_m3_s = h.discharge[v as usize] as f32;
                river_mix.push(h.vertex_mix[v as usize]);
            }
            river_offsets.push(river_mix.len() as u32);
        }
        rivers::apply_hydraulic_geometry(&mut rivers, params);
        // The post hydrology landmarks read the drainage, the climate and the rivers (with their
        // discharge and hydraulic geometry) and write their large form into the stored elevation
        // (D68); the climate, biomes and river courses are not recomputed.
        let moisture = graph.vertex_values(&climate.moisture);
        geo.elevation = std::mem::take(&mut surface.elevation);
        let before: Vec<f64> = geo.contribution.clone();
        let written = geo.stage(
            RecipeStage::PostHydrology,
            &graph,
            &tectonics,
            &fields.hardness,
            Some(&mut vertex_water),
            Some(ViewHydro {
                log_area: &h.log_area,
                discharge: &h.discharge,
                strahler: &h.strahler,
                lake: &h.lake_id,
                temperature_c: &temperature_c,
                moisture: &moisture,
                network: &surface.network,
                fill: &surface.fill,
                sea: &surface.sea,
                river_threshold_m2: rivers::threshold_m2(&graph, params),
            }),
            &rivers,
            params,
            seed,
        );
        surface.elevation = std::mem::take(&mut geo.elevation);
        if written {
            elevation = graph.to_face_grids(&to_f32(&surface.elevation), 0.0, threads);
            water_level = graph.to_face_grids(&vertex_water, PlanetAtlas::NO_WATER, threads);
            // A river through a form that lowered its valley (a glacial trough, a karst plain)
            // follows the new floor: each point's level moves by what the stage wrote at its
            // vertex, then stays non increasing downstream (D52, D68).
            for (river, ids) in rivers.iter_mut().zip(&river_vertices) {
                let mut last = f32::MAX;
                let mut above = NONE;
                for (point, &id) in river.points.iter_mut().zip(ids) {
                    // The end point stands for the vertex below: the sea or a lake, whose level
                    // the stage leaves, or the river it joins, which moves with its own vertex.
                    let v = if id == above {
                        surface.network.receiver[id as usize]
                    } else {
                        id
                    };
                    above = id;
                    let still = surface.sea[v as usize] || surface.lake[v as usize] != NONE;
                    let dh = if still {
                        0.0
                    } else {
                        geo.contribution[v as usize] - before[v as usize]
                    };
                    if dh != 0.0 {
                        point.level_m = (f64::from(point.level_m) + dh) as f32;
                    }
                    point.level_m = point.level_m.min(last);
                    last = point.level_m;
                }
            }
        }
        let grid = |values: &[f32]| graph.to_face_grids(values, 0.0, threads);
        let discharge: Vec<f32> = h.discharge.iter().map(|&q| q as f32).collect();
        let lake_ids = graph.to_face_grids(
            &h.lake_id
                .iter()
                .map(|&l| if l == NONE { -1.0 } else { l as f32 })
                .collect::<Vec<f32>>(),
            -1.0,
            threads,
        );
        let strahler = graph.to_face_grids(
            &h.strahler
                .iter()
                .map(|&o| f32::from(o))
                .collect::<Vec<f32>>(),
            0.0,
            threads,
        );
        HydroData {
            log_area: grid(&h.log_area),
            flow_x: grid(&h.flow[0]),
            flow_y: grid(&h.flow[1]),
            flow_z: grid(&h.flow[2]),
            slope: grid(&h.slope),
            hand: grid(&h.hand),
            precipitation: climate.precipitation.clone(),
            discharge: grid(&discharge),
            strahler: strahler.data.iter().map(|&o| o as u8).collect(),
            lake_id: lake_ids
                .data
                .iter()
                .map(|&l| if l < 0.0 { NONE } else { l as u32 })
                .collect(),
            lakes: h.lakes,
            lake_outlet_dirs: h.lake_outlet_dirs,
            lake_mix: h.lake_mix,
            river_mix,
            river_offsets,
        }
    };
    end_stage(AtlasStage::Hydrology, &mut lap);

    progress.set(AtlasStage::Finishing, 0);
    let mut atlas = {
        profiling::scope!("atlas finish");
        let roughness = graph.to_face_grids(&to_f32(&roughness), 0.0, threads);
        let hardness = graph.to_face_grids(&to_f32(&fields.hardness), 0.0, threads);
        let ice: Vec<bool> = graph
            .vertex_values(&FaceGrids {
                cells,
                data: biome.iter().map(|&b| f32::from(b)).collect(),
            })
            .iter()
            .map(|&b| b as u8 == Biome::Ice as u8)
            .collect();
        geo.events.ice = geology::events::ice_caps(&graph.dirs, &graph.area_m2, &ice);
        let geology = Geology {
            tectonics: TectonicFields::from_vertices(&graph, &tectonics, threads),
            province: geology::byte_grid(&graph, &geo.province, threads),
            provinces: geo.provinces,
            events: geo.events,
            landmarks: LandmarkTable::new(geo.placed, cells, radius_m),
            landmark_m: geology::scalar_grid(&graph, &to_f32(&geo.contribution), threads),
        };
        drop(surface);
        drop(graph);
        placeholder::finish_with_geology(
            seed,
            params,
            radius_m,
            cells,
            [
                elevation,
                water_level,
                roughness,
                hardness,
                climate.temperature,
                climate.moisture,
                climate.coast_distance,
            ],
            biome,
            rivers,
            hydro,
            Some(geology),
        )
    };
    atlas.key = key;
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

/// The geology while the atlas builds: the per vertex elevation the recipes write into, what
/// they wrote, the provinces (recipes add intrusions) and the placed landmarks.
struct BuildGeology {
    elevation: Vec<f64>,
    contribution: Vec<f64>,
    province: Vec<u8>,
    provinces: Vec<Province>,
    events: Events,
    placed: Vec<Landmark>,
}

impl BuildGeology {
    /// Adds what a stage after the landmarks raised inside them to their channel.
    fn keep_raised(&mut self, before: &[f64], after: &[f64]) {
        for ((c, b), a) in self.contribution.iter_mut().zip(before).zip(after) {
            if a > b && *c != 0.0 {
                *c += a - b;
            }
        }
    }

    /// Places and writes the landmarks of `stage`; whether any was placed.
    #[allow(clippy::too_many_arguments)]
    fn stage(
        &mut self,
        stage: RecipeStage,
        graph: &SphereGraph,
        tectonics: &VertexTectonics,
        hardness: &[f64],
        water: Option<&mut [f32]>,
        hydro: Option<ViewHydro<'_>>,
        rivers: &[super::River],
        params: &PlanetParams,
        seed: u64,
    ) -> bool {
        let fresh = {
            let view = AtlasView {
                graph,
                elevation_m: &self.elevation,
                tectonics,
                province: &self.province,
                provinces: &self.provinces,
                hardness,
                events: &self.events,
                hydro,
                rivers,
            };
            landmark::run_stage(stage, &view, params, seed, &mut self.placed)
        };
        let mut grid = ElevationGrid {
            graph,
            elevation: &mut self.elevation,
            contribution: &mut self.contribution,
            province: &mut self.province,
            provinces: &mut self.provinces,
            seed: derive_seed64(seed, STREAM_PROVINCES ^ 0x1A7 ^ stage as u64),
            water,
        };
        landmark::write_stage(&mut grid, &fresh);
        !fresh.is_empty()
    }
}

/// The water level per vertex: 0 on the sea, the lake level on open lakes, none elsewhere, on
/// playas and on frozen lakes, whose surface is ground.
fn water_levels(surface: &Surface) -> Vec<f32> {
    (0..surface.elevation.len())
        .map(|v| {
            if surface.sea[v] {
                0.0
            } else if surface.lake[v] != NONE {
                let lake = &surface.lakes[surface.lake[v] as usize];
                if lake.kind == LakeType::Playa || lake.frozen {
                    PlanetAtlas::NO_WATER
                } else {
                    lake.level_m as f32
                }
            } else {
                PlanetAtlas::NO_WATER
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, OnceLock};

    use super::*;
    use crate::atlas::ATLAS_VERSION;
    use crate::seed::splitmix64;
    use vx_core::{AtlasParams, TerrainParams};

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

    /// No crater landmark lies wholly under the sea: some of its rim or its peak stands over it.
    #[test]
    fn every_crater_landmark_stands_over_the_sea() {
        let atlas = &shared().0;
        let mut craters = 0;
        for l in atlas.landmarks().landmarks() {
            if l.kind != crate::LandmarkKind::Crater {
                continue;
            }
            craters += 1;
            let (east, north) = l.frame();
            let mut top = f64::MIN;
            for i in -12..=12 {
                for j in -12..=12 {
                    let (x, y) = (f64::from(i) / 12.0, f64::from(j) / 12.0);
                    let q = l.dir * atlas.radius_m() + (east * x + north * y) * l.footprint_m;
                    top = top.max(atlas.elevation_m(q.normalize()));
                }
            }
            assert!(top > 0.0, "crater {} tops out at {top:.0} m", l.id);
        }
        println!("{craters} craters");
        assert!(craters > 0);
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
            &atlas.hydro.log_area,
            &atlas.hydro.flow_x,
            &atlas.hydro.flow_y,
            &atlas.hydro.flow_z,
            &atlas.hydro.slope,
            &atlas.hydro.hand,
            &atlas.hydro.precipitation,
            &atlas.hydro.discharge,
        ] {
            grid(g, &mut mix);
        }
        for &s in &atlas.hydro.strahler {
            mix(u64::from(s));
        }
        for &l in &atlas.hydro.lake_id {
            mix(u64::from(l));
        }
        for (l, (d, m)) in atlas.hydro.lakes.iter().zip(
            atlas
                .hydro
                .lake_outlet_dirs
                .iter()
                .zip(&atlas.hydro.lake_mix),
        ) {
            mix(u64::from(l.level_m.to_bits()) << 32 | u64::from(l.area_m2.to_bits()));
            mix(u64::from(l.inflow_m3_s.to_bits()) << 32 | u64::from(l.catchment_m2.to_bits()));
            mix(u64::from(l.outlet_vertex) << 8 | l.kind as u64);
            mix(d.x.to_bits() ^ d.y.to_bits().rotate_left(21) ^ d.z.to_bits().rotate_left(42));
            mix(u64::from(m.sediment) << 24
                | u64::from(m.glacial) << 16
                | u64::from(m.tannin) << 8
                | u64::from(m.algae));
        }
        for m in &atlas.hydro.river_mix {
            mix(u64::from(m.sediment) << 24
                | u64::from(m.glacial) << 16
                | u64::from(m.tannin) << 8
                | u64::from(m.algae));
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
                mix(u64::from(p.level_m.to_bits()) << 32 | u64::from(p.discharge_m3_s.to_bits()));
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
        let geo = &atlas.geology;
        for g in [
            &geo.landmark_m,
            &geo.tectonics.distance,
            &geo.tectonics.uplift,
        ] {
            grid(g, &mut mix);
        }
        for bytes in [
            &geo.province,
            &geo.tectonics.plate,
            &geo.tectonics.continental,
            &geo.tectonics.class,
        ] {
            for &b in bytes.iter() {
                mix(u64::from(b));
            }
        }
        for w in geo.encode_records() {
            mix(u64::from(w));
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

    /// The output of the pipeline (128 cells) and of the placeholder (64 cells) at seed 1 and the
    /// defaults, per [`ATLAS_VERSION`]. A failure means the atlas changed: bump the version so
    /// cached files are rebuilt, then add the printed fingerprints for it here.
    #[test]
    fn the_version_is_pinned_to_the_output() {
        const PINNED: &[(u32, u64, u64)] = &[
            (3, 0x204a_6f12_e27f_18bf, 0x8b30_4943_d92a_c06b),
            (4, 0x700d_e561_eeb7_94b1, 0x8b30_4943_d92a_c06b),
            (5, 0xe478_2c90_ee65_cd0e, 0x44f6_9f17_ee53_e79b),
            (6, 0x1acc_209d_4cb8_c30b, 0x1b28_efb4_30a0_4a1f),
            (7, 0xb3e9_062a_7f74_9bce, 0x1b28_efb4_30a0_4a1f),
            (8, 0x7d73_8028_9733_187d, 0x1b28_efb4_30a0_4a1f),
            (9, 0x1fc5_c6a2_d078_d442, 0x2811_4025_5cb7_b32d),
            (10, 0xd16d_aa30_244c_b5bf, 0x2811_4025_5cb7_b32d),
        ];
        let built = fingerprint(&shared().0);
        let placeholder = fingerprint(&PlanetAtlas::placeholder(1, &params(64)));
        println!(
            "ATLAS_VERSION {ATLAS_VERSION}: build {built:#018x}, placeholder {placeholder:#018x}"
        );
        let pinned = PINNED.iter().find(|p| p.0 == ATLAS_VERSION);
        assert_eq!(
            pinned,
            Some(&(ATLAS_VERSION, built, placeholder)),
            "the atlas output changed: bump ATLAS_VERSION and pin the new fingerprints"
        );
    }

    /// Checks that every river that ends in a lake ends at the lake's level, and returns how many
    /// do: into open water, ice and salt.
    fn check_river_ends(atlas: &PlanetAtlas) -> [usize; 3] {
        let mut ends = [0usize; 3];
        for (r, river) in atlas.rivers().iter().enumerate() {
            let last = river.points.last().expect("a river has points");
            let Some(id) = atlas.lake_at(last.dir) else {
                continue;
            };
            let lake = &atlas.lake_table()[id as usize];
            let off = last.level_m - lake.level_m;
            assert!(off.abs() < 0.01, "river {r} ends {off} m off {lake:?}");
            ends[if lake.kind == LakeType::Playa {
                2
            } else {
                usize::from(atlas.lake_is_frozen(id))
            }] += 1;
        }
        ends
    }

    #[test]
    fn rivers_end_at_the_level_of_their_lake() {
        let ends = check_river_ends(&shared().0);
        println!("rivers into water, ice and salt: {ends:?}");
        assert!(ends.iter().sum::<usize>() > 0);
    }

    #[test]
    #[ignore = "two atlases at the default resolution, about 40 s"]
    fn rivers_end_at_the_level_of_their_lake_at_full_size() {
        let small = PlanetParams {
            radius_km: 300.0,
            ..PlanetParams::default()
        };
        for (seed, p) in [(1, PlanetParams::default()), (12, small)] {
            let atlas = PlanetAtlas::build(seed, &p, 7, &AtlasProgress::default());
            let ends = check_river_ends(&atlas);
            println!("seed {seed}: rivers into water, ice and salt: {ends:?}");
            assert!(ends[0] > 0 && ends[1] > 0);
        }
    }

    /// The provinces tile the planet, several settings appear, neighbouring provinces carry
    /// different columns and every kept channel is in range (D67).
    #[test]
    fn provinces_cover_the_land_and_columns_vary() {
        let (atlas, _) = shared();
        let geo = &atlas.geology;
        let provinces = &geo.provinces;
        assert!(provinces.len() >= 8, "{} provinces", provinces.len());
        assert!(provinces.len() <= crate::geology::MAX_PROVINCES);
        for (k, p) in provinces.iter().enumerate() {
            assert_eq!(usize::from(p.id), k);
            assert!(p.rock_column.bands.len() >= 2);
            assert!(p.age_myr >= 0.0 && f64::from(p.age_myr) <= 4500.0);
        }
        assert!(
            geo.province
                .iter()
                .all(|&p| usize::from(p) < provinces.len())
        );
        let mut kinds: Vec<_> = provinces.iter().map(|p| p.kind).collect();
        kinds.sort();
        kinds.dedup();
        assert!(kinds.len() >= 4, "{kinds:?}");
        let n = atlas.cells as i32;
        let (mut pairs, mut differ) = (0, 0);
        for face in 0..6u8 {
            for j in 0..n {
                for i in 0..n {
                    let a = geo.province[atlas.elevation.index(face, i, j)];
                    let b = geo.province[atlas.elevation.index(face, i + 1, j)];
                    if a != b {
                        pairs += 1;
                        let (ca, cb) = (
                            &provinces[usize::from(a)].rock_column,
                            &provinces[usize::from(b)].rock_column,
                        );
                        if ca.bands != cb.bands {
                            differ += 1;
                        }
                    }
                }
            }
        }
        assert!(
            pairs > 0 && differ == pairs,
            "{differ} of {pairs} borders differ"
        );
        assert!(geo.tectonics.class.iter().all(|&c| c <= 3));
        assert!(geo.tectonics.distance.data.iter().all(|d| d.is_finite()));
        assert!(!geo.tectonics.hotspots.is_empty());
        assert!(!geo.events.volcanoes.is_empty());
    }

    /// The kept plate ids agree with the tectonic stage the viewer rebuilds.
    #[test]
    fn tectonic_fields_match_the_viewer_rebuild() {
        let (atlas, _) = shared();
        let view = PlanetAtlas::tectonics(1, &params(128), 3);
        let fields = atlas.tectonic_fields();
        let (mut same, mut total) = (0, 0);
        for k in 0..4000u64 {
            let h = splitmix64(k);
            let u = |x: u64| (x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
            let d = DVec3::new(u(h), u(splitmix64(h)), u(splitmix64(h ^ 1))).normalize_or(DVec3::Y);
            total += 1;
            let s = fields.sample(d);
            if s.plate == view.plate_at(d) {
                same += 1;
            }
            assert_eq!(s.continental, view.is_continental(s.plate));
        }
        assert!(same * 100 >= total * 98, "{same} of {total}");
    }

    /// The geology survives the cache file.
    #[test]
    fn the_geology_survives_a_round_trip() {
        let (atlas, _) = shared();
        let mut bytes = Vec::new();
        atlas.write_to(&mut bytes).unwrap();
        let back = PlanetAtlas::read_from(&mut bytes.as_slice(), atlas.key()).unwrap();
        assert!(back.geology == atlas.geology);
        assert!(back == *atlas);
    }

    #[test]
    fn the_hydrology_channels_are_consistent() {
        let (atlas, _) = shared();
        let h = &atlas.hydro;
        assert_eq!(h.lakes.len(), atlas.lakes);
        assert_eq!(h.lake_outlet_dirs.len(), atlas.lakes);
        assert!(atlas.lakes > 0);
        for g in [
            &h.log_area,
            &h.flow_x,
            &h.slope,
            &h.hand,
            &h.precipitation,
            &h.discharge,
        ] {
            assert!(g.data.iter().all(|x| x.is_finite()));
        }
        assert!(h.hand.interior().iter().all(|&x| x >= 0.0));
        assert!(h.slope.interior().iter().all(|&x| x >= 0.0));
        let precipitation = &h.precipitation.interior();
        let (lo, hi) = precipitation
            .iter()
            .fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        println!("precipitation {lo} to {hi} m");
        assert!(lo > 0.0 && hi <= 1.3 * AtlasParams::default().precipitation_m as f32);
        // Discharge never falls along a river, and is the sum of the rain upstream.
        let mut points = 0;
        for (i, river) in atlas.rivers.iter().enumerate() {
            for pair in river.points.windows(2) {
                assert!(
                    pair[1].discharge_m3_s >= pair[0].discharge_m3_s * (1.0 - 1e-5),
                    "river {i}"
                );
            }
            assert!(river.points[0].discharge_m3_s > 0.0);
            points += river.points.len();
        }
        assert_eq!(h.river_mix.len(), points);
        assert_eq!(h.river_offsets.len(), atlas.rivers.len() + 1);
        // A lake's outlet lies outside it and its inflow is at least its own rain.
        for (id, lake) in h.lakes.iter().enumerate() {
            assert!(
                lake.area_m2 > 0.0 && lake.catchment_m2 >= lake.area_m2 * (1.0 - 1e-5),
                "lake {id}: {lake:?}"
            );
            assert!(lake.inflow_m3_s > 0.0, "lake {id}");
            if let Some(dir) = atlas.lake_outlet_dir(id as u32) {
                assert_ne!(atlas.lake_at(dir), Some(id as u32));
            }
        }
        // Nodes of a lake carry its id and its water level.
        let n = atlas.cells as i32;
        let mut checked = 0;
        for face in 0..6u8 {
            for j in (0..=n).step_by(3) {
                for i in (0..=n).step_by(3) {
                    let k = atlas.elevation.index(face, i, j);
                    let id = h.lake_id[k];
                    if id != u32::MAX {
                        let level = atlas.water_level.get(face, i, j);
                        let lake = &h.lakes[id as usize];
                        if lake.kind == LakeType::Playa || atlas.lake_is_frozen(id) {
                            assert_eq!(level, PlanetAtlas::NO_WATER);
                        } else {
                            assert!((level - lake.level_m).abs() < 1e-3);
                        }
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 0);
        // The stream network has orders and the trunk rivers are of higher order than sources.
        let max_order = h.strahler.iter().copied().max().unwrap_or(0);
        assert!(max_order >= 3, "{max_order}");
        let hand_max = h.hand.interior().iter().copied().fold(0.0f32, f32::max);
        assert!(hand_max > 100.0);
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
            uplift_scale: 1.0,
            precipitation_share: p.atlas.precipitation_erosion,
        };
        erosion::erode(
            &graph,
            &mut h,
            &f,
            &settings,
            3,
            &AtlasProgress::default(),
            None,
        );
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

        let (rivers, _) = rivers::trace(&graph, &s, &p);
        assert!(!rivers.is_empty());
        let threshold = rivers::threshold_m2(&graph, &p);
        for river in &rivers {
            assert!(river.points.len() >= 2);
            for pair in river.points.windows(2) {
                assert!(
                    pair[1].level_m <= pair[0].level_m,
                    "river levels rise downstream"
                );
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

    /// The erosion at 64 cells: the surface after the solve for a precipitation share and a rain
    /// source.
    fn eroded(share: f64, rain: Option<erosion::RainFn<'_>>) -> Vec<f64> {
        let mut p = params(64);
        p.atlas.precipitation_erosion = share;
        let graph = SphereGraph::new(64, p.radius_m(), 3, 3);
        let plates = plates::assign_plates(&graph, 3, &p, 3);
        let f = plates::crust_and_uplift(&graph, &plates, 3, &p, 3);
        let sea_level = quantile_level(&f.crust_m, p.atlas.ocean_fraction);
        let mut h: Vec<f64> = f.crust_m.iter().map(|c| c - sea_level).collect();
        let settings = ErosionSettings {
            steps: 48,
            strength: p.atlas.erosion_strength,
            relief_m: p.atlas.relief_m,
            uplift_scale: 1.0,
            precipitation_share: share,
        };
        erosion::erode(
            &graph,
            &mut h,
            &f,
            &settings,
            3,
            &AtlasProgress::default(),
            rain,
        );
        h
    }

    #[test]
    fn a_zero_precipitation_share_is_the_uniform_rain_solve_bit_for_bit() {
        let plain = eroded(0.0, None);
        let mut never = |_: &[f64]| -> Vec<f64> { panic!("asked for rain at a share of 0") };
        let with_source = eroded(0.0, Some(&mut never));
        assert!(plain == with_source);
        // A share over 0 with a rain source moves the surface; without a source it does not.
        let mut asked = 0;
        let mut rain = |h: &[f64]| -> Vec<f64> {
            asked += 1;
            // Wet where high: the ranges incise faster than the plains.
            h.iter().map(|&x| 0.2 + x.max(0.0) / 1000.0).collect()
        };
        let wet = eroded(0.6, Some(&mut rain));
        assert_eq!(
            asked, 3,
            "refreshed at a quarter, a half and three quarters"
        );
        assert!(wet != plain);
        assert!(wet.iter().all(|x| x.is_finite()));
        assert!(eroded(0.6, None) == plain);
    }

    #[test]
    fn hydraulic_geometry_follows_the_discharge_and_the_caps() {
        let mut p = params(64);
        let mut rivers = vec![super::super::River {
            points: [0.5f32, 1.3, 100.0, 1.0e4, 1.0e7]
                .iter()
                .map(|&q| super::super::RiverPoint {
                    dir: DVec3::X,
                    level_m: 0.0,
                    discharge_m3_s: q,
                    width_m: 0.0,
                    depth_m: 0.0,
                })
                .collect(),
        }];
        for (cap_w, cap_d) in [
            (
                *TerrainParams::RIVER_WIDTH_RANGE_M.start(),
                *TerrainParams::RIVER_DEPTH_RANGE_M.start(),
            ),
            (150.0, 25.0),
            (
                *TerrainParams::RIVER_WIDTH_RANGE_M.end(),
                *TerrainParams::RIVER_DEPTH_RANGE_M.end(),
            ),
        ] {
            p.terrain.river_width_cap_m = cap_w;
            p.terrain.river_depth_cap_m = cap_d;
            rivers::apply_hydraulic_geometry(&mut rivers, &p);
            let pts = &rivers[0].points;
            for pair in pts.windows(2) {
                assert!(pair[1].width_m >= pair[0].width_m && pair[1].depth_m >= pair[0].depth_m);
            }
            for pt in pts {
                assert!(f64::from(pt.width_m) <= cap_w * (1.0 + 1e-6));
                assert!(f64::from(pt.depth_m) <= cap_d * (1.0 + 1e-6));
            }
            if cap_w == 150.0 {
                assert!((f64::from(pts[1].width_m) - 4.0 * 1.3f64.sqrt()).abs() < 1e-4);
                assert!((f64::from(pts[2].width_m) - 40.0).abs() < 1e-4);
                assert!((f64::from(pts[2].depth_m) - 0.3 * 6.309_573_444_8).abs() < 1e-4);
                assert_eq!(pts[4].width_m, 150.0);
                assert_eq!(pts[4].depth_m, 25.0);
            }
        }
    }

    #[test]
    fn range_ends_build() {
        type Edit = fn(&mut AtlasParams);
        let cases: [(&str, Edit); 21] = [
            ("lakes full", |a| a.lake_evaporation = 0.0),
            ("lakes dry", |a| {
                a.lake_evaporation = *AtlasParams::LAKE_EVAPORATION_RANGE.end();
                a.lake_runoff_share = *AtlasParams::LAKE_RUNOFF_SHARE_RANGE.start();
            }),
            ("wide salt flats", |a| {
                a.lake_evaporation = *AtlasParams::LAKE_EVAPORATION_RANGE.end();
                a.playa_share = *AtlasParams::PLAYA_SHARE_RANGE.end();
            }),
            ("no salt flats", |a| a.playa_share = 0.0),
            ("dry", |a| {
                a.precipitation_m = *AtlasParams::PRECIPITATION_RANGE_M.start()
            }),
            ("wet", |a| {
                a.precipitation_m = *AtlasParams::PRECIPITATION_RANGE_M.end()
            }),
            ("uniform rain erosion", |a| a.precipitation_erosion = 0.0),
            ("rain erosion only", |a| a.precipitation_erosion = 1.0),
            ("4 plates", |a| a.plate_count = 4),
            ("64 plates", |a| a.plate_count = 64),
            ("no ocean", |a| a.ocean_fraction = 0.0),
            ("most ocean", |a| a.ocean_fraction = 0.95),
            ("no erosion steps", |a| a.erosion_steps = 0),
            ("no erosion", |a| a.erosion_strength = 0.0),
            ("full erosion", |a| a.erosion_strength = 1.0),
            ("small rivers", |a| a.river_area_km2 = 1.0e-4),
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

    /// Mean land elevation over the relief and mean land roughness of an atlas.
    fn land_shape(atlas: &PlanetAtlas) -> (f64, f64) {
        let elevation = atlas.elevation.interior();
        let roughness = atlas.roughness.interior();
        let (mut e, mut r, mut n) = (0.0f64, 0.0f64, 0usize);
        for (&h, &x) in elevation.iter().zip(&roughness) {
            if h > 0.0 {
                e += f64::from(h);
                r += f64::from(x);
                n += 1;
            }
        }
        let n = n.max(1) as f64;
        let top = elevation.iter().copied().fold(0.0f32, f32::max).max(1.0);
        (e / n / f64::from(top), r / n)
    }

    /// Each planet preset, and gravity at both ends of its range (D69): the atlas builds with
    /// its land fraction, its highest land at the effective relief, and that land inside the
    /// shell of every octree level, which stays under the top of the atmosphere.
    #[test]
    fn presets_build_and_respect_the_shells() {
        let mut cases: Vec<(String, PlanetParams)> =
            ["default", "light-dry-old", "heavy-wet-young"]
                .iter()
                .map(|name| (name.to_string(), PlanetParams::load_preset(name).unwrap()))
                .collect();
        for g in [
            *PlanetParams::SURFACE_GRAVITY_RANGE_M_S2.start(),
            *PlanetParams::SURFACE_GRAVITY_RANGE_M_S2.end(),
        ] {
            let p = PlanetParams {
                surface_gravity_m_s2: g,
                ..PlanetParams::default()
            };
            cases.push((format!("gravity {g}"), p));
        }
        // The ends of the age and activity ranges (rule 11), and the youngest, most active world.
        let ages = PlanetParams::AGE_RANGE_GYR;
        let activities = PlanetParams::TECTONIC_ACTIVITY_RANGE;
        for (age_gyr, tectonic_activity) in [
            (*ages.start(), 1.0),
            (*ages.end(), 1.0),
            (4.5, *activities.start()),
            (4.5, *activities.end()),
            (*ages.start(), *activities.end()),
        ] {
            let p = PlanetParams {
                age_gyr,
                tectonic_activity,
                ..PlanetParams::default()
            };
            cases.push((format!("age {age_gyr} activity {tectonic_activity}"), p));
        }
        let mut shapes = Vec::new();
        for (name, mut p) in cases {
            p.atlas.cells_per_face = 64;
            p.atlas.erosion_steps = 24;
            let atlas = Arc::new(PlanetAtlas::build(5, &p, 2, &AtlasProgress::default()));
            let stats = atlas.stats();
            let relief = p.effective_relief_m();
            let shape = land_shape(&atlas);
            println!("{name}: relief {relief:.0} m, shape {shape:?}, {stats:?}");
            shapes.push((name.clone(), shape));
            let target = 1.0 - p.atlas.ocean_fraction;
            assert!(
                (stats.land_fraction - target).abs() < 0.02,
                "{name}: {stats:?}"
            );
            assert!(
                (stats.max_elevation_m - relief).abs() < 1.0,
                "{name}: {} vs {relief}",
                stats.max_elevation_m
            );
            assert!(relief <= PlanetParams::RELIEF_SHELL_SHARE * p.radius_m());
            let sampler = crate::PlanetSampler::new(5, &p, 1.0, Arc::clone(&atlas));
            let radius = p.radius_m();
            let (lo, hi) = atlas.global_bounds_m();
            for level in 0..14u8 {
                let (inner, outer) = sampler.shell_at_m(level);
                assert!(
                    inner < radius + f64::from(lo) && radius + f64::from(hi) < outer,
                    "{name}: level {level} shell {inner}..{outer} misses {lo}..{hi}"
                );
            }
            let (_, outer) = sampler.shell_m();
            let top = p.atmosphere.top_m(radius);
            assert!(
                outer - radius < 0.5 * top,
                "{name}: shell {} m against an atmosphere top of {top} m",
                outer - radius
            );
        }
        let shape = |name: &str| shapes.iter().find(|(n, _)| n == name).unwrap().1;
        // The old world is smoother than the young one.
        assert!(shape("light-dry-old").1 < shape("heavy-wet-young").1);
        assert!(shape("age 10 activity 1").1 < shape("age 0.5 activity 1").1);
    }

    #[test]
    fn the_river_geometry_ranges_build_and_bound_the_rivers() {
        type Edit = fn(&mut TerrainParams);
        let cases: [(&str, Edit); 6] = [
            ("narrowest", |t| {
                t.river_width_coeff = *TerrainParams::RIVER_WIDTH_COEFF_RANGE.start()
            }),
            ("widest", |t| {
                t.river_width_coeff = *TerrainParams::RIVER_WIDTH_COEFF_RANGE.end()
            }),
            ("shallowest", |t| {
                t.river_depth_coeff = *TerrainParams::RIVER_DEPTH_COEFF_RANGE.start()
            }),
            ("deepest", |t| {
                t.river_depth_coeff = *TerrainParams::RIVER_DEPTH_COEFF_RANGE.end()
            }),
            ("least depth cap", |t| {
                t.river_depth_cap_m = *TerrainParams::RIVER_DEPTH_RANGE_M.start()
            }),
            ("most depth cap", |t| {
                t.river_depth_cap_m = *TerrainParams::RIVER_DEPTH_RANGE_M.end()
            }),
        ];
        for (name, edit) in cases {
            let mut p = params(64);
            p.atlas.erosion_steps = 24;
            edit(&mut p.terrain);
            let atlas = PlanetAtlas::build(5, &p, 2, &AtlasProgress::default());
            let t = &p.terrain;
            let mut seen = 0;
            for pt in atlas.rivers.iter().flat_map(|r| &r.points) {
                assert!(pt.width_m.is_finite() && pt.depth_m.is_finite(), "{name}");
                assert!(
                    f64::from(pt.width_m) <= t.river_width_cap_m * (1.0 + 1e-6),
                    "{name}"
                );
                assert!(
                    f64::from(pt.depth_m) <= t.river_depth_cap_m * (1.0 + 1e-6),
                    "{name}"
                );
                seen += 1;
            }
            assert!(seen > 0, "{name}");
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
