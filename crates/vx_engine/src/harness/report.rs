//! The benchmark report of an automated run, built from plain data: [`BenchInputs`] holds every
//! number as it stood when the measurement ended and [`bench_report`] turns it into lines. The
//! keys and their order are pinned in `bench_keys.txt`.

use glam::DVec3;
use vx_core::{Budgets, PlanetParams, QualityPreset, StageStats, WorldConfig};
use vx_render::{CullStats, GpuInfo, GpuMemory, PoolStats, VegetationStats};
use vx_worldgen::AtlasReport;

use crate::args::EngineArgs;
use crate::control::geometry as nav;
use crate::harness::bench_line::{BenchLine, fixed};
use crate::harness::peaks::BenchPeaks;
use crate::harness::stats::Summary;
use crate::scene::world::{COVERAGE_RANGE_M, VIEW_COMMIT_RANGE_M, WorldStats};
use crate::ship::FleetStats;

/// The world's part of the report, absent while no world has started.
pub struct WorldInputs {
    pub config: WorldConfig,
    pub planet: PlanetParams,
    pub stats: WorldStats,
}

/// The river tile set's counters.
#[derive(Debug, Default, Clone, Copy)]
pub struct RiverCounts {
    pub tiles: usize,
    pub drawn: usize,
    pub resident: usize,
    pub upload_failures: usize,
    pub uploads: u64,
    pub evictions: u64,
    pub builds: u64,
}

/// The counters of `--river-walk`, all 0 without one.
#[derive(Debug, Default, Clone, Copy)]
pub struct RiverWalkCounts {
    pub points_passed: u32,
    pub across_error_mean_m: f64,
    pub samples: u32,
    pub outside_samples: u32,
}

/// Everything the report reads.
pub struct BenchInputs {
    pub args: EngineArgs,
    pub summary: Summary,
    pub peaks: BenchPeaks,
    pub world: Option<WorldInputs>,
    pub pool: PoolStats,
    pub memory: GpuMemory,
    pub cull: CullStats,
    pub vegetation: VegetationStats,
    /// The generate and mesh job stages.
    pub generate: StageStats,
    pub mesh: StageStats,
    pub workers: usize,
    pub gpu: GpuInfo,
    /// Width and height of the window's surface and of the scene passes, pixels.
    pub surface_size: (u32, u32),
    pub scene_size: (u32, u32),
    pub render_scale: f64,
    pub dynamic_resolution: bool,
    /// The walker's feet in body fixed metres, the end of the walked distance.
    pub feet_m: DVec3,
    pub atlas_report: Option<AtlasReport>,
    pub rivers: RiverCounts,
    pub river_walk: RiverWalkCounts,
    /// The BENCH-SHADOW line, from `ShadowBench::report`.
    pub shadow: BenchLine,
    pub ships: FleetStats,
    pub ships_drawn: u32,
    /// The game's own lines (`Game::bench_lines`).
    pub game_lines: Vec<BenchLine>,
}

/// The report's lines in the order they print: the game's come after BENCH-STREAM. The planet line
/// needs a world; the engine's others are always there.
pub fn bench_report(i: &BenchInputs) -> Vec<BenchLine> {
    let mut lines = vec![frame_line(i), stream_line(i)];
    lines.extend(i.game_lines.iter().cloned());
    lines.extend(
        i.world
            .as_ref()
            .map(|w| planet_line(i.args.planet.as_deref(), &w.planet)),
    );
    lines.extend([i.shadow.clone(), vegetation_line(i), surface_map_line(i)]);
    lines.extend((i.ships.count > 0).then(|| ships_line(i)));
    lines
}

/// The ships at the end of the run and their mean cost over it.
fn ships_line(i: &BenchInputs) -> BenchLine {
    let ships = &i.peaks.ships;
    let mut line = BenchLine::new("BENCH-SHIPS");
    line.push("count", i.ships.count)
        .push("drawn", i.ships_drawn)
        .push("faces", i.ships.faces)
        .push("bytes", i.memory.ship_bytes)
        .push(
            "main_ms_mean",
            fixed(ships.main_ms_sum / f64::from(ships.frames.max(1)), 3),
        )
        .push("main_ms_max", fixed(ships.main_ms_max, 3))
        .push(
            "shadow_ms_mean",
            fixed(gpu_mean(&i.peaks, ships.shadow_ms_sum), 3),
        )
        .push(
            "light_ms_mean",
            fixed(gpu_mean(&i.peaks, ships.light_ms_sum), 3),
        )
        .push("ship_step_max_ms", fixed(ships.step_ms_max, 3))
        .push("ship_ground_max_ms", fixed(ships.ground_ms_max, 3))
        .push("ship_plan_max_ms", fixed(ships.plan_ms_max, 3))
        .push("ship_upload_max_ms", fixed(i.ships.upload_ms_max, 3))
        .push("ship_frames_over", ships.over_budget)
        .push("worst_steps", ships.worst.steps)
        .push("worst_step_ms", fixed(ships.worst.step_ms, 3))
        .push("worst_ground_ms", fixed(ships.worst.ground_ms, 3))
        .push("worst_plan_ms", fixed(ships.worst.plan_ms, 3))
        .push("worst_upload_ms", fixed(ships.worst.upload_ms, 3))
        .push("worst_rest_ms", fixed(ships.worst.rest_ms(), 3))
        .push(
            "worst_waited_ms",
            fixed(ships.worst_waited_ms.unwrap_or(f64::NAN), 3),
        )
        .push("worst_jobs_running", ships.worst_jobs_running)
        .push("ship_frames_over_own", ships.over_budget_own)
        .push("ship_own_max_ms", fixed(ships.own_ms_max, 3));
    line
}

fn frame_line(i: &BenchInputs) -> BenchLine {
    let summary = &i.summary;
    let peaks = &i.peaks;
    let config = i.world.as_ref().map(|w| w.config);
    let planet = i.world.as_ref().map(|w| w.planet);
    let no_stats = WorldStats::default();
    let stats = i.world.as_ref().map_or(&no_stats, |w| &w.stats);
    let gpu_mean = |sum: f64| gpu_mean(peaks, sum);
    let long_frame_mean = |sum: f64| sum / f64::from(peaks.long_frames.max(1));
    let drawn_per_level = stats
        .lod
        .drawn_per_level
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join("/");
    let walk_m = peaks.walk_start_m.map_or(0.0, |start| {
        let radius_m = planet.map_or(0.0, |p| p.radius_m());
        nav::surface_distance_m(start, i.feet_m, radius_m)
    });
    let walk_grounded_pct =
        100.0 * f64::from(peaks.walk_grounded_frames) / f64::from(peaks.walk_frames.max(1));
    let river_walk_outside_pct = 100.0 * f64::from(i.river_walk.outside_samples)
        / f64::from((i.river_walk.samples + i.river_walk.outside_samples).max(1));
    let render_scale_mean = peaks.render_scale_sum / f64::from(peaks.render_scale_frames.max(1));
    let (width, height) = i.surface_size;
    let (scene_width, scene_height) = i.scene_size;

    let mut line = BenchLine::new("BENCH");
    line.push("voxel_size_m", config.map_or(f64::NAN, |c| c.voxel_size_m))
        .push("radius_km", planet.map_or(f64::NAN, |p| p.radius_km))
        .push("lod_levels", config.map_or(0, |c| c.lod_levels))
        .push(
            "lod_radius_chunks",
            config.map_or(f64::NAN, |c| c.lod_radius_chunks),
        )
        .push("seed", config.map_or(0, |c| c.seed))
        .push("resolution", format!("{width}x{height}"))
        .push("present_mode", &i.gpu.present_mode)
        .push("adapter", format!("\"{}\"", i.gpu.adapter))
        .push("workers", i.workers)
        .push("descent", i.args.descent)
        .push("descent_top_km", i.args.descent_top_km)
        .push("flight_km", i.args.flight_km.unwrap_or(0.0))
        .push("flight_speed_m_s", i.args.flight_speed_m_s)
        .push("edit_test", i.args.edit_test)
        .push("edits", peaks.edits)
        .push("frames", summary.frames)
        .push("seconds", fixed(summary.seconds, 1))
        .push("frame_ms_mean", fixed(summary.frame_ms_mean, 3))
        .push("frame_ms_p50", fixed(summary.frame_ms_p50, 3))
        .push("frame_ms_p99", fixed(summary.frame_ms_p99, 3))
        .push("frame_ms_max", fixed(summary.frame_ms_max, 3))
        .push("fps", fixed(summary.fps, 1))
        .push("cpu_ms_mean", fixed(summary.cpu_ms_mean, 3))
        .push("cpu_ms_max", fixed(peaks.cpu_ms_max, 3))
        .push("triangles_visible", i.cull.triangles)
        .push("triangles_visible_max", peaks.triangles_max)
        .push("chunks_visible", i.cull.visible_chunks)
        .push("chunks_visible_max", peaks.visible_max)
        .push("nodes", stats.nodes)
        .push("meshes_resident", stats.meshed)
        .push("drawn_per_level", drawn_per_level)
        .push("voxel_mb", fixed(stats.voxel_bytes as f64 / 1.0e6, 1))
        .push(
            "voxel_mb_peak",
            fixed(stats.voxel_bytes_peak as f64 / 1.0e6, 1),
        )
        .push(
            "gpu_vertex_mb",
            fixed(i.pool.vertex_bytes_used as f64 / 1.0e6, 1),
        )
        .push(
            "gpu_index_mb",
            fixed(i.pool.index_bytes_used as f64 / 1.0e6, 1),
        )
        .push("gpu_pool_mb", fixed(i.pool.gpu_bytes() as f64 / 1.0e6, 1))
        .push(
            "upload_mb_frame_peak",
            fixed(stats.upload_bytes_peak as f64 / 1.0e6, 2),
        )
        .push("queue_peak", stats.queued_peak)
        .push("generate_ms_mean", fixed(i.generate.mean_ms, 3))
        .push("generate_ms_max", fixed(i.generate.max_ms, 3))
        .push("mesh_ms_mean", fixed(i.mesh.mean_ms, 3))
        .push("mesh_ms_max", fixed(i.mesh.max_ms, 3))
        .push("generated", stats.generated_total)
        .push("meshed", stats.meshed_total)
        .push("uploaded", stats.uploaded_total)
        .push("upload_failures", stats.upload_failures)
        .push("splits", stats.lod.splits_total)
        .push("merges", stats.lod.merges_total)
        .push("lod_ms_max", fixed(stats.lod_ms_max, 3))
        .push("rebases", stats.rebases)
        .push("rebase_ms_max", fixed(stats.rebase_ms_max, 3))
        .push("world_update_ms_max", fixed(stats.update_ms_max, 3))
        .push("gpu_ms_mean", fixed(gpu_mean(peaks.gpu_total_ms_sum), 3))
        .push("gpu_ms_max", fixed(peaks.gpu_total_ms_max, 3))
        .push(
            "gpu_terrain_ms_mean",
            fixed(gpu_mean(peaks.gpu_terrain_ms_sum), 3),
        )
        .push(
            "gpu_sky_lighting_ms_mean",
            fixed(gpu_mean(peaks.gpu_sky_ms_sum), 3),
        )
        .push("gpu_sky_lighting_ms_max", fixed(peaks.gpu_sky_ms_max, 3))
        .push("gpu_spikes", peaks.gpu_spikes)
        .push("long_frames", peaks.long_frames)
        .push(
            "long_frame_cpu_ms_mean",
            fixed(long_frame_mean(peaks.long_frame_cpu_ms_sum), 1),
        )
        .push(
            "long_frame_acquire_ms_mean",
            fixed(long_frame_mean(peaks.long_frame_acquire_ms_sum), 1),
        )
        .push("walk_m", fixed(walk_m, 1))
        .push("walk_grounded_pct", fixed(walk_grounded_pct, 1))
        .push(
            "walk_penetration_m_max",
            fixed(peaks.walk_penetration_m_max, 3),
        )
        .push("atlas_cells", planet.map_or(0, |p| p.atlas.cells_per_face))
        .push(
            "atlas_ms",
            fixed(i.atlas_report.as_ref().map_or(0.0, |r| r.total_ms), 0),
        )
        .push(
            "atlas_cached",
            i.atlas_report.as_ref().is_some_and(|r| r.cached),
        )
        .push(
            "gpu_river_depth_ms_mean",
            fixed(gpu_mean(peaks.gpu_river_depth_ms_sum), 3),
        )
        .push(
            "gpu_river_depth_ms_max",
            fixed(peaks.gpu_river_depth_ms_max, 3),
        )
        .push("river_tiles", i.rivers.tiles)
        .push("river_tiles_drawn", i.rivers.drawn)
        .push("river_tiles_resident", i.rivers.resident)
        .push("river_upload_failures", i.rivers.upload_failures)
        .push("river_uploads", i.rivers.uploads)
        .push("river_evictions", i.rivers.evictions)
        .push("river_builds", i.rivers.builds)
        .push(
            "gpu_water_mb",
            fixed(i.memory.water.total() as f64 / 1.0e6, 1),
        )
        .push(
            "gpu_frame_targets_mb",
            fixed(i.memory.frame_target_bytes as f64 / 1.0e6, 1),
        )
        .push(
            "gpu_frame_resources_mb",
            fixed(i.memory.frame_resources_bytes() as f64 / 1.0e6, 1),
        )
        .push(
            "gpu_cull_ms_mean",
            fixed(gpu_mean(peaks.gpu_cull_ms_sum), 3),
        )
        .push(
            "gpu_shadow_ms_mean",
            fixed(gpu_mean(peaks.gpu_shadow_ms_sum), 3),
        )
        .push("gpu_ao_ms_mean", fixed(gpu_mean(peaks.gpu_ao_ms_sum), 3))
        .push(
            "gpu_post_ms_mean",
            fixed(gpu_mean(peaks.gpu_post_ms_sum), 3),
        )
        .push(
            "gpu_lighting_ms_mean",
            fixed(gpu_mean(peaks.gpu_lighting_ms_sum), 3),
        )
        .push(
            "gpu_ambient_ms_mean",
            fixed(gpu_mean(peaks.gpu_ambient_ms_sum), 3),
        )
        .push("full_res_lighting", i.args.full_res_lighting)
        .push(
            "gpu_sky_and_post_ms_mean",
            fixed(gpu_mean(peaks.gpu_sky_and_post_ms_sum), 3),
        )
        .push(
            "gpu_sky_and_post_ms_max",
            fixed(peaks.gpu_sky_and_post_ms_max, 3),
        )
        .push("no_shadows", i.args.no_shadows)
        .push("no_ao", i.args.no_ao)
        .push("no_bloom", i.args.no_bloom)
        .push("no_water", i.args.no_water)
        .push("auto_exposure", i.args.auto_exposure)
        .push("river_walk", i.args.river_walk)
        .push("river_walk_points", i.river_walk.points_passed)
        .push(
            "river_walk_across_error_m",
            fixed(i.river_walk.across_error_mean_m, 1),
        )
        .push("river_walk_outside_pct", fixed(river_walk_outside_pct, 1))
        .push(
            "quality",
            config
                .and_then(|c| c.quality)
                .map_or("none", QualityPreset::name),
        )
        .push("render_scale", fixed(i.render_scale, 2))
        .push("render_scale_mean", fixed(render_scale_mean, 3))
        .push("scene_resolution", format!("{scene_width}x{scene_height}"))
        .push("dynamic_resolution", i.dynamic_resolution)
        .push("render_scale_changes", peaks.render_scale_changes)
        .push("adapter_type", &i.gpu.device_type)
        .push("river_missing_frames", peaks.river_coverage.missing)
        .push("river_coverage_samples", peaks.river_coverage.samples)
        .push(
            "river_coverage_frames_with_river",
            peaks.river_coverage.samples_with_river,
        )
        .push(
            "river_coverage_pct_mean",
            fixed(peaks.river_coverage.mean_pct(), 3),
        );
    line
}

/// How well streaming kept up with the camera (M4.8 S).
fn stream_line(i: &BenchInputs) -> BenchLine {
    let p = &i.peaks.stream;
    let n = f64::from(p.samples.max(1));
    let frames = i.summary.frames;
    let config = i.world.as_ref().map(|w| w.config);
    let no_stats = WorldStats::default();
    let stats = i.world.as_ref().map_or(&no_stats, |w| &w.stats);

    let mut line = BenchLine::new("BENCH-STREAM");
    line.push("flight_fast", i.args.flight_fast)
        .push("fast_speed_m_s", i.args.fast_speed_m_s)
        .push("fast_height_m", i.args.fast_height_m)
        .push("fast_seconds", i.args.fast_seconds)
        .push("frames", frames)
        .push("frames_over_target", p.frames_over_target)
        .push(
            "frames_over_target_pct",
            fixed(
                100.0 * f64::from(p.frames_over_target) / frames.max(1) as f64,
                2,
            ),
        )
        .push("speed_m_s_mean", fixed(p.speed_sum / n, 1))
        .push("coarse_share_mean", fixed(p.coarse_share_sum / n, 4))
        .push("coarse_share_max", fixed(p.coarse_share_max, 4))
        .push("coarse_leaves_max", p.coarse_leaves_max)
        .push("coverage_range_m", COVERAGE_RANGE_M)
        .push("view_commits", stats.view_commits)
        .push("pops", stats.pops)
        .push("view_commit_range_m", VIEW_COMMIT_RANGE_M)
        .push("jobs_queued_mean", fixed(p.jobs_queued_sum / n, 1))
        .push("jobs_queued_max", p.jobs_queued_max)
        .push("uploads_queued_mean", fixed(p.uploads_queued_sum / n, 1))
        .push("uploads_queued_max", p.uploads_queued_max)
        .push("generate_queued_end", i.generate.queued)
        .push("mesh_queued_end", i.mesh.queued)
        .push("generate_cancelled", i.generate.cancelled)
        .push("mesh_cancelled", i.mesh.cancelled)
        .push("reranked", stats.reranked_total)
        .push("lod_lead_s", config.map_or(0.0, |c| c.lod_lead_s))
        .push("lod_fade_s", config.map_or(0.0, |c| c.lod_fade_s))
        .push("lod_ms_mean", fixed(p.lod_ms_sum / n, 3))
        .push("world_update_ms_mean", fixed(p.world_ms_sum / n, 3))
        .push("fading_max", p.fading_max)
        .push("ghosts_max", p.ghosts_max);
    line
}

/// The planet's physical character (D69): the preset and what it sets.
fn planet_line(preset: Option<&str>, p: &PlanetParams) -> BenchLine {
    let mut line = BenchLine::new("BENCH-PLANET");
    line.push("planet", preset.unwrap_or("system"))
        .push("radius_km", p.radius_km)
        .push("gravity_m_s2", p.surface_gravity_m_s2)
        .push("relief_m", fixed(p.effective_relief_m(), 0))
        .push("age_gyr", p.age_gyr)
        .push("tectonic_activity", p.tectonic_activity)
        .push("ocean_fraction", p.atlas.ocean_fraction)
        .push("precipitation_m", p.atlas.precipitation_m)
        .push(
            "atmosphere_top_km",
            fixed(p.atmosphere.top_m(p.radius_m()) / 1000.0, 1),
        );
    line
}

fn vegetation_line(i: &BenchInputs) -> BenchLine {
    let no_stats = WorldStats::default();
    let stats = i.world.as_ref().map_or(&no_stats, |w| &w.stats);

    let mut line = BenchLine::new("BENCH-VEGETATION");
    line.push("no_vegetation", i.args.no_vegetation)
        .push("drawn_instances", i.vegetation.drawn_instances)
        .push("drawn_triangles", i.vegetation.drawn_triangles)
        .push("resident_instances", i.vegetation.instances)
        .push("batches", i.vegetation.batches)
        .push("draws_per_view", i.vegetation.draws)
        .push(
            "gpu_vegetation_mb",
            fixed(i.memory.vegetation_bytes as f64 / 1.0e6, 1),
        )
        .push(
            "gpu_vegetation_cull_ms_mean",
            fixed(gpu_mean(&i.peaks, i.peaks.gpu_vegetation_cull_ms_sum), 3),
        )
        .push("scatter_ms_last", fixed(stats.last_scatter_ms, 3))
        .push("scatter_ms_max", fixed(stats.scatter_ms_max, 3))
        .push("instance_upload_failures", stats.instance_upload_failures)
        .push("no_impostors", i.args.no_impostors)
        .push("drawn_impostors", i.vegetation.drawn_impostors)
        .push("impostor_models", i.vegetation.impostor_models);
    line
}

fn surface_map_line(i: &BenchInputs) -> BenchLine {
    let mut line = BenchLine::new("BENCH-SURFACE-MAP");
    line.push("no_surface_map", i.args.no_surface_map)
        .push(
            "gpu_surface_map_mb",
            fixed(i.memory.surface_map_bytes as f64 / 1.0e6, 1),
        )
        .push(
            "budget_mb",
            fixed(Budgets::GPU_SURFACE_MAP_BYTES as f64 / 1.0e6, 1),
        );
    line
}

/// Mean of a GPU pass time summed over the readbacks.
fn gpu_mean(peaks: &BenchPeaks, sum: f64) -> f64 {
    sum / f64::from(peaks.gpu_samples.max(1))
}

#[cfg(test)]
impl BenchInputs {
    /// A run with a world and a planet, on the default flags and without a line of the game's.
    fn sample() -> Self {
        Self {
            args: EngineArgs::parse_with(std::iter::empty(), "", &mut |_, _| Ok(false))
                .expect("no flags to reject")
                .expect("no help flag"),
            summary: Summary {
                frames: 1621,
                seconds: 20.0,
                frame_ms_mean: 12.34,
                frame_ms_p50: 11.622,
                frame_ms_p99: 17.299,
                frame_ms_max: 18.389,
                fps: 81.0,
                cpu_ms_mean: 2.577,
            },
            peaks: BenchPeaks::default(),
            world: Some(WorldInputs {
                config: WorldConfig::default(),
                planet: PlanetParams::default(),
                stats: WorldStats::default(),
            }),
            pool: PoolStats::default(),
            memory: GpuMemory::default(),
            cull: CullStats::default(),
            vegetation: VegetationStats::default(),
            generate: StageStats::default(),
            mesh: StageStats::default(),
            workers: 15,
            gpu: GpuInfo {
                adapter: "AMD Radeon 860M Graphics (RADV KRACKAN1)".into(),
                backend: "Vulkan".into(),
                present_mode: "AutoVsync".into(),
                surface_format: "Bgra8UnormSrgb".into(),
                device_type: "IntegratedGpu".into(),
                adapter_kind: vx_core::AdapterKind::Integrated,
            },
            surface_size: (1920, 1080),
            scene_size: (1920, 1080),
            render_scale: 1.0,
            dynamic_resolution: false,
            feet_m: DVec3::ZERO,
            atlas_report: None,
            rivers: RiverCounts::default(),
            river_walk: RiverWalkCounts::default(),
            shadow: crate::scene::shadows::ShadowBench::default().report(),
            ships: FleetStats::default(),
            ships_drawn: 0,
            game_lines: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::peaks::ShipPeaks;
    use crate::ship::Spent;

    #[test]
    fn report_keeps_its_keys_in_order() {
        let lines = bench_report(&BenchInputs::sample());
        let got: Vec<String> = lines
            .iter()
            .map(|l| format!("{} {}", l.tag(), l.keys().collect::<Vec<_>>().join(" ")))
            .collect();
        let want: Vec<&str> = include_str!("bench_keys.txt").lines().collect();
        assert_eq!(got, want);
    }

    #[test]
    fn report_leaves_out_the_lines_without_a_source() {
        let inputs = BenchInputs {
            world: None,
            ..BenchInputs::sample()
        };
        let tags: Vec<&str> = bench_report(&inputs).iter().map(BenchLine::tag).collect();
        assert_eq!(
            tags,
            [
                "BENCH",
                "BENCH-STREAM",
                "BENCH-SHADOW",
                "BENCH-VEGETATION",
                "BENCH-SURFACE-MAP"
            ]
        );
    }

    #[test]
    fn a_game_with_ships_ends_with_their_line() {
        let mut inputs = BenchInputs::sample();
        inputs.ships = FleetStats {
            count: 2,
            faces: 300,
            upload_ms_max: 0.6,
            ..FleetStats::default()
        };
        inputs.ships_drawn = 1;
        inputs.peaks.gpu_samples = 2;
        inputs.peaks.ships = ShipPeaks {
            frames: 4,
            main_ms_sum: 2.0,
            main_ms_max: 0.9,
            step_ms_max: 0.7,
            ground_ms_max: 0.1,
            plan_ms_max: 0.3,
            over_budget: 1,
            worst: Spent {
                main_ms: 0.9,
                step_ms: 0.4,
                ground_ms: 0.1,
                plan_ms: 0.2,
                upload_ms: 0.0,
                steps: 8,
            },
            worst_waited_ms: Some(0.05),
            worst_jobs_running: 7,
            over_budget_own: 0,
            own_ms_max: 0.85,
            shadow_ms_sum: 0.5,
            light_ms_sum: 1.0,
        };
        let lines = bench_report(&inputs);
        let line = lines.last().unwrap();
        assert_eq!(
            line.to_string(),
            format!(
                "BENCH-SHIPS count=2 drawn=1 faces=300 bytes={} main_ms_mean=0.500 \
                 main_ms_max=0.900 shadow_ms_mean=0.250 light_ms_mean=0.500 \
                 ship_step_max_ms=0.700 ship_ground_max_ms=0.100 \
                 ship_plan_max_ms=0.300 ship_upload_max_ms=0.600 ship_frames_over=1 \
                 worst_steps=8 worst_step_ms=0.400 worst_ground_ms=0.100 worst_plan_ms=0.200 \
                 worst_upload_ms=0.000 worst_rest_ms=0.200 worst_waited_ms=0.050 \
                 worst_jobs_running=7 ship_frames_over_own=0 ship_own_max_ms=0.850",
                inputs.memory.ship_bytes
            )
        );
    }

    #[test]
    fn the_lines_of_the_game_follow_the_stream_line() {
        let inputs = BenchInputs {
            game_lines: vec![BenchLine::new("BENCH-A"), BenchLine::new("BENCH-B")],
            ..BenchInputs::sample()
        };
        let lines = bench_report(&inputs);
        let tags: Vec<&str> = lines.iter().take(5).map(BenchLine::tag).collect();
        assert_eq!(
            tags,
            [
                "BENCH",
                "BENCH-STREAM",
                "BENCH-A",
                "BENCH-B",
                "BENCH-PLANET"
            ]
        );
    }
}
