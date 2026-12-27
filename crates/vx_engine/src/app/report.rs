//! What a frame and a run report: the budgets, the overlay, the long frame log and the BENCH
//! lines.

use vx_core::{BudgetUse, Budgets, QualityPreset};
use vx_worldgen::AtlasStage;

use super::Running;
use crate::args::EngineArgs;
use crate::harness::bench_line::BenchLine;
use crate::harness::flight::Flight;
use crate::harness::report::{
    BenchInputs, RiverCounts, RiverWalkCounts, WorldInputs, bench_report,
};
use crate::harness::stats::Summary;
use crate::scene::PlanetScene;
use crate::scene::resolution::ResolutionState;
use crate::scene::rivers::RiverSet;
use crate::scene::sky::clock_text;
use crate::scene::world::{STAGE_GENERATE, STAGE_MESH};
use crate::ship::FleetStats;
use crate::ui::overlay::OverlayData;

impl Running {
    /// Names where a long frame went: the sections of this frame's CPU work, the wait for the
    /// swapchain image, and what the world did (uploads, octree, rebase, jobs finished).
    pub(super) fn log_long_frame(&self, frame_ms: f64, cpu_ms: f64, acquire_ms: f64) {
        let s = &self.sections;
        let world = self.scene.as_ref().map(PlanetScene::stats);
        let gpu = self
            .renderer
            .gpu_timings()
            .map_or(f64::NAN, |t| t.total_ms());
        tracing::warn!(
            "long frame {frame_ms:.1} ms: cpu {cpu_ms:.1} (polls {:.1}, update {:.1}, game {:.1}, \
             egui {:.1}, draw list {:.1}, render {:.1}), acquire {acquire_ms:.1}; world update {:.1} ms, \
             upload {:.2} MB in {:.1} ms, {} queued, lod max {:.1}, rebases {}, rebase max {:.1}; \
             last gpu {gpu:.1} ms; frame {}",
            s.polls_ms,
            s.update_ms,
            s.game_ms,
            s.egui_ms,
            s.draw_list_ms,
            s.render_ms,
            world.map_or(0.0, |w| w.update_ms),
            world.map_or(0.0, |w| w.upload_bytes_frame as f64 / 1.0e6),
            world.map_or(0.0, |w| w.upload_ms_frame),
            world.map_or(0, |w| w.upload_queued),
            world.map_or(0.0, |w| w.lod_ms_max),
            world.map_or(0, |w| w.rebases),
            world.map_or(0.0, |w| w.rebase_ms_max),
            self.frame_index,
        );
        tracing::warn!(
            "camera {:.1} m from the centre, {} mode, feet {:.1} {:.1} {:.1}, speed {:.2} m/s, grounded {}",
            self.view.camera.position.m.length(),
            self.view.player.mode.name(),
            self.view.player.feet().m.x,
            self.view.player.feet().m.y,
            self.view.player.feet().m.z,
            self.view.player.speed_m_s(),
            self.view.player.grounded
        );
    }

    pub(super) fn budget_uses(&self, cpu_ms: f64) -> Vec<BudgetUse> {
        let mut uses = vec![
            BudgetUse::ms("frame", self.samples.mean_frame_ms(), Budgets::FRAME_MS),
            BudgetUse::ms("main thread", cpu_ms, Budgets::MAIN_THREAD_MS),
        ];
        if let Some(scene) = &self.scene {
            let s = scene.stats();
            let generate = self.jobs.stats(STAGE_GENERATE).mean_ms;
            let mesh = self.jobs.stats(STAGE_MESH).mean_ms;
            uses.push(BudgetUse::ms(
                "generate + mesh",
                generate + mesh,
                Budgets::CHUNK_GENERATE_MESH_MS,
            ));
            uses.push(BudgetUse::bytes(
                "voxel memory",
                s.voxel_bytes,
                Budgets::RESIDENT_VOXEL_BYTES,
            ));
            uses.push(BudgetUse::bytes(
                "upload per frame",
                s.upload_bytes_frame,
                Budgets::UPLOAD_BYTES_PER_FRAME,
            ));
        }
        let memory = self.renderer.gpu_memory();
        uses.push(BudgetUse::bytes(
            "gpu terrain memory",
            memory.terrain_bytes,
            Budgets::GPU_TERRAIN_BYTES,
        ));
        uses.push(BudgetUse::bytes(
            "gpu water memory",
            memory.water.total(),
            Budgets::GPU_WATER_BYTES,
        ));
        uses.push(BudgetUse::bytes(
            "gpu frame targets",
            memory.frame_target_bytes,
            Budgets::GPU_FRAME_TARGET_BYTES,
        ));
        uses.push(BudgetUse::bytes(
            "gpu frame resources",
            memory.frame_resources_bytes(),
            Budgets::GPU_FRAME_RESOURCES_BYTES,
        ));
        let ships = self.ships.stats();
        if ships.count > 0 {
            uses.push(BudgetUse::bytes(
                "gpu ship memory",
                memory.ship_bytes,
                Budgets::GPU_SHIP_BYTES,
            ));
            uses.push(BudgetUse::ms(
                "ships, main thread",
                ships.spent.main_ms,
                Budgets::SHIP_MAIN_MS,
            ));
        }
        uses.push(BudgetUse::bytes(
            "gpu hologram memory",
            self.hologram.gpu_bytes(),
            Budgets::GPU_HOLOGRAM_BYTES,
        ));
        if let Some(c) = self.renderer.cull_stats() {
            uses.push(BudgetUse::count(
                "triangles on screen",
                u64::from(c.triangles),
                Budgets::TERRAIN_TRIANGLES_ON_SCREEN,
            ));
        }
        // The latest readback in every run, so the overlay and the debug checks see the passes
        // outside measurements too (D46).
        if let Some(t) = self.renderer.gpu_timings() {
            uses.push(BudgetUse::ms("gpu cull", t.cull_ms(), Budgets::CULL_MS));
            uses.push(BudgetUse::ms(
                "gpu shadows",
                t.shadow_ms(),
                Budgets::SHADOW_MS,
            ));
            if let Some(ms) = t.pass_ms("terrain") {
                uses.push(BudgetUse::ms("gpu terrain", ms, Budgets::TERRAIN_DRAW_MS));
            }
            uses.push(BudgetUse::ms(
                "gpu river depth",
                t.river_depth_ms(),
                Budgets::RIVER_DEPTH_MS,
            ));
            if ships.count > 0 {
                uses.push(BudgetUse::ms(
                    "gpu ships (shadow + light)",
                    t.ship_shadow_ms() + t.ship_light_ms(),
                    Budgets::SHIP_GPU_MS,
                ));
            }
            // Timed only while it is held.
            if let Some(ms) = t.pass_ms("hologram") {
                uses.push(BudgetUse::ms("gpu hologram", ms, Budgets::HOLOGRAM_GPU_MS));
            }
            uses.push(BudgetUse::ms("gpu ao", t.ao_ms(), Budgets::AO_MS));
            // The water is shaded inside the lighting pass (D42); `--no-water` separates it.
            uses.push(BudgetUse::ms(
                "gpu sky + lighting (water inside)",
                t.sky_and_lighting_ms(),
                Budgets::SKY_AND_LIGHTING_MS + Budgets::WATER_MS,
            ));
            uses.push(BudgetUse::ms("gpu post", t.post_ms(), Budgets::POST_MS));
            uses.push(BudgetUse::ms(
                "gpu sky + post",
                t.sky_and_post_ms(),
                Budgets::SKY_AND_POST_MS,
            ));
        }
        uses
    }

    /// What the startup thread is doing while there is no world yet.
    pub(super) fn startup_status(&self) -> Option<String> {
        if self.scene.is_some() {
            return None;
        }
        if let Some(e) = &self.world_error {
            return Some(format!("startup failed: {e}"));
        }
        let stage = self.atlas_progress.stage();
        let percent = self.atlas_progress.percent();
        Some(if stage == AtlasStage::Done {
            "Loading the planet".to_string()
        } else if stage == AtlasStage::Plates && percent == 0 {
            // The cache is read before a build starts; a build leaves this state within moments.
            "Loading the planet atlas".to_string()
        } else {
            format!(
                "Generating the planet atlas: {} {} %",
                stage.name(),
                percent
            )
        })
    }

    /// The scene's river tiles, or an empty set before there is a scene.
    fn rivers(&self) -> &RiverSet {
        self.scene
            .as_ref()
            .map_or(&self.no_rivers, PlanetScene::rivers)
    }

    /// The overlay's rows about the ships, none before a game has spawned one.
    fn ship_rows(&self) -> Vec<(&'static str, String)> {
        let FleetStats {
            count,
            faces,
            spent,
            ..
        } = self.ships.stats();
        if count == 0 {
            return Vec::new();
        }
        let drawn = self.renderer.ship_stats().drawn;
        let megabytes = self.renderer.gpu_memory().ship_bytes as f64 / 1.0e6;
        let mut rows = vec![(
            "ships",
            format!(
                "{count}, {drawn} drawn, {faces} faces, {megabytes:.1} MB, {:.2} ms",
                spent.main_ms
            ),
        )];
        if let Some(id) = self.view.aboard() {
            let seat = match self.view.seat() {
                Some((_, seat)) => format!(", in seat {seat}"),
                None => String::new(),
            };
            let name = self.ships.model(id).map_or("", |m| &m.name);
            rows.push(("aboard", format!("{name} ({}){seat}", id.0)));
            let room = self.ships.room_name(id, self.view.camera.position.m);
            rows.push(("room", room.unwrap_or("none").to_string()));
        }
        rows
    }

    pub(super) fn overlay_data(
        &self,
        args: &EngineArgs,
        game_rows: Vec<(&'static str, String)>,
        controls: &'static str,
    ) -> OverlayData {
        let info = self.renderer.info();
        let (w, h) = self.renderer.surface_size();
        let config = self.scene.as_ref().map(|w| *w.config());
        let cpu_ms_max = if args.automated() {
            self.peaks.cpu_ms_max
        } else {
            self.samples.max_cpu_ms()
        };
        let rivers = self.rivers();
        OverlayData {
            frame_ms: self.samples.mean_frame_ms(),
            cpu_ms: self.samples.mean_cpu_ms(),
            cpu_ms_max,
            sections: self.sections,
            camera_m: self.view.camera.position.m,
            speed_m_s: self.view.camera.speed_m_s,
            altitude_m: self
                .scene
                .as_ref()
                .map_or(0.0, |w| w.altitude_m(self.view.camera.position.m)),
            voxel_size_m: config.map(|c| c.voxel_size_m),
            lod: config.map(|c| (c.lod_levels, c.lod_radius_chunks)),
            planet_radius_km: self.scene.as_ref().map(|w| w.planet().radius_km),
            planet: self.scene.as_ref().map(|w| {
                let p = w.planet();
                format!(
                    "{}, gravity {} m/s^2, relief {:.0} m, age {} Gyr, activity {}",
                    args.planet.as_deref().unwrap_or("system.ron"),
                    p.surface_gravity_m_s2,
                    p.effective_relief_m(),
                    p.age_gyr,
                    p.tectonic_activity
                )
            }),
            seed: config.map(|c| c.seed),
            time: self.scene.as_ref().map_or_else(String::new, |scene| {
                let sky = scene.sky();
                format!(
                    "{} local, warp {}x, t = {:.0} s",
                    clock_text(sky.local_time(self.view.camera.position.m)),
                    sky.warp(),
                    sky.time_s()
                )
            }),
            exposure: self.exposure.label(self.renderer.exposure_readout()),
            air: self.scene.as_ref().and_then(PlanetScene::air_label),
            gpu_timings: self.renderer.gpu_timings(),
            workers: self.jobs.worker_count(),
            world: self.scene.as_ref().map(|w| w.stats().clone()),
            pool: Some(self.renderer.pool_stats()),
            gpu_memory: Some(self.renderer.gpu_memory()),
            cull: self.renderer.cull_stats(),
            budgets: self.budget_uses(self.samples.mean_cpu_ms()),
            atlas: self.atlas_stats.clone(),
            vegetation: Some({
                let v = self.renderer.vegetation_stats();
                let w = self.scene.as_ref().map(|w| w.stats());
                format!(
                    "vegetation: {} of {} k instances in {} batches, {} drawn ({:.2} M triangles, {} frames old), scatter {:.2} ms (max {:.2}), {} uploads refused",
                    v.instances / 1000,
                    v.instance_capacity / 1000,
                    v.batches,
                    v.drawn_instances,
                    v.drawn_triangles as f64 / 1.0e6,
                    v.frames_old,
                    w.map_or(0.0, |s| s.last_scatter_ms),
                    w.map_or(0.0, |s| s.scatter_ms_max),
                    w.map_or(0, |s| s.instance_upload_failures),
                )
            }),
            rivers: Some(format!(
                "rivers: {} of {} tiles resident, {} drawn, {} vertices{}",
                rivers.resident_count(),
                rivers.tile_count(),
                rivers.visible_count(),
                rivers.vertex_count(),
                if rivers.upload_failures() > 0 {
                    format!(", {} uploads refused", rivers.upload_failures())
                } else {
                    String::new()
                }
            )),
            ship_rows: self.ship_rows(),
            game_rows,
            controls,
            flight_progress: self.view.flight.as_ref().map(Flight::progress),
            adapter: format!("{} ({})", info.adapter, info.backend),
            present_mode: info.present_mode.clone(),
            resolution: (w, h),
            scene: {
                let (sw, sh) = self.renderer.scene_size();
                let dynamic = self.dynamic_resolution.map_or_else(String::new, |d| {
                    let state = match d.state() {
                        ResolutionState::NoGpuTimings => "no GPU timings, scale held".into(),
                        ResolutionState::Settling => "settling".into(),
                        ResolutionState::Tracking { gpu_ms } => format!("gpu {gpu_ms:.1} ms"),
                        ResolutionState::FixedBound { fixed_ms } => {
                            format!("fixed passes {fixed_ms:.1} ms over the target, scale held")
                        }
                    };
                    format!(", dynamic to {:.1} ms ({state})", d.target_ms())
                });
                format!(
                    "quality {}, render scale {:.2}, {sw}x{sh}{dynamic}",
                    config
                        .and_then(|c| c.quality)
                        .map_or("loading", QualityPreset::name),
                    self.renderer.render_scale()
                )
            },
            shader_error: self.shader_error.clone(),
            world_error: self.world_error.clone(),
            last_capture: self.last_capture.clone(),
            profiler: crate::harness::profiler::status(),
        }
    }

    /// Adds one measured frame to the streaming measures (M4.8 S).
    pub(super) fn record_stream(&mut self, frame_ms: f64) {
        let p = &mut self.peaks.stream;
        if frame_ms > Budgets::FRAME_MS {
            p.frames_over_target += 1;
        }
        let Some(scene) = &self.scene else {
            return;
        };
        let s = scene.stats();
        let jobs = self.jobs.queued_total();
        p.samples += 1;
        p.jobs_queued_sum += jobs as f64;
        p.jobs_queued_max = p.jobs_queued_max.max(jobs);
        p.uploads_queued_sum += s.upload_queued as f64;
        p.uploads_queued_max = p.uploads_queued_max.max(s.upload_queued);
        p.coarse_share_sum += s.coverage.coarse_area_share;
        p.coarse_share_max = p.coarse_share_max.max(s.coverage.coarse_area_share);
        p.coarse_leaves_max = p.coarse_leaves_max.max(s.coverage.coarse_leaves);
        p.speed_sum += s.speed_m_s;
        p.lod_ms_sum += s.lod_ms;
        p.world_ms_sum += s.update_ms;
        p.fading_max = p.fading_max.max(s.fading);
        p.ghosts_max = p.ghosts_max.max(s.ghosts);
    }

    /// Everything the report of this run is built from, as it stands now.
    fn bench_inputs(
        &self,
        args: &EngineArgs,
        summary: Summary,
        game_lines: Vec<BenchLine>,
    ) -> BenchInputs {
        let rivers = self.rivers();
        let (river_uploads, river_evictions) = rivers.churn();
        BenchInputs {
            args: args.clone(),
            summary,
            peaks: self.peaks,
            world: self.scene.as_ref().map(|w| WorldInputs {
                config: *w.config(),
                planet: *w.planet(),
                stats: w.stats().clone(),
            }),
            pool: self.renderer.pool_stats(),
            memory: self.renderer.gpu_memory(),
            cull: self.renderer.cull_stats().unwrap_or_default(),
            vegetation: self.renderer.vegetation_stats(),
            generate: self.jobs.stats(STAGE_GENERATE),
            mesh: self.jobs.stats(STAGE_MESH),
            workers: self.jobs.worker_count(),
            gpu: self.renderer.info().clone(),
            surface_size: self.renderer.surface_size(),
            scene_size: self.renderer.scene_size(),
            render_scale: self.renderer.render_scale(),
            dynamic_resolution: self.dynamic_resolution.is_some(),
            feet_m: self.view.player.feet().m,
            atlas_report: self.atlas_report.clone(),
            rivers: RiverCounts {
                tiles: rivers.tile_count(),
                drawn: rivers.visible_count(),
                resident: rivers.resident_count(),
                upload_failures: rivers.upload_failures(),
                uploads: river_uploads,
                evictions: river_evictions,
                builds: rivers.build_count(),
            },
            river_walk: self
                .river_walk
                .as_ref()
                .map_or_else(RiverWalkCounts::default, |w| RiverWalkCounts {
                    points_passed: w.points_passed,
                    across_error_mean_m: w.across_error_mean_m(),
                    samples: w.samples,
                    outside_samples: w.outside_samples,
                }),
            shadow: self.shadow_bench.report(),
            ships: self.ships.stats(),
            ships_drawn: self.renderer.ship_stats().drawn,
            game_lines,
        }
    }

    pub(super) fn report_bench(&self, args: &EngineArgs, game_lines: Vec<BenchLine>) {
        let Some(summary) = Summary::from_samples(&self.bench_samples) else {
            tracing::error!("benchmark collected no frames");
            return;
        };
        for line in bench_report(&self.bench_inputs(args, summary, game_lines)) {
            println!("{line}");
        }
    }
}
