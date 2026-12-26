//! What a frame and a run report: the budgets, the overlay, the long frame log, the BENCH lines
//! and the HUD.

use std::time::Instant;

use glam::DVec3;
use vx_core::{BudgetUse, Budgets, QualityPreset};
use vx_voxel::{BrushOp, DISTANCE_UNITS_PER_VOXEL};
use vx_worldgen::AtlasStage;

use super::Running;
use crate::discovery::Seen;
use crate::hud::{self, HudData, HudLandmark, HudWaypoint};
use vx_engine::args::EngineArgs;
use vx_engine::control::geometry as nav;
use vx_engine::control::player::PlayerMode;
use vx_engine::harness::flight::Flight;
use vx_engine::harness::report::{
    BenchInputs, DiscoveryCounts, RiverCounts, RiverWalkCounts, WorldInputs, bench_report,
};
use vx_engine::harness::stats::Summary;
use vx_engine::scene::PlanetScene;
use vx_engine::scene::resolution::ResolutionState;
use vx_engine::scene::rivers::RiverSet;
use vx_engine::scene::sky::{Sky, clock_text};
use vx_engine::scene::world::{STAGE_GENERATE, STAGE_MESH};
use vx_engine::ui::markers::distance_text;
use vx_engine::ui::overlay::OverlayData;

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
            "long frame {frame_ms:.1} ms: cpu {cpu_ms:.1} (polls {:.1}, update {:.1}, egui {:.1}, \
             draw list {:.1}, render {:.1}), acquire {acquire_ms:.1}; world update {:.1} ms, \
             upload {:.2} MB in {:.1} ms, {} queued, lod max {:.1}, rebases {}, rebase max {:.1}; \
             last gpu {gpu:.1} ms; frame {}",
            s.polls_ms,
            s.update_ms,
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
            self.camera.position.m.length(),
            self.player.mode.name(),
            self.player.feet.m.x,
            self.player.feet.m.y,
            self.player.feet.m.z,
            self.player.speed_m_s(),
            self.player.grounded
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
    fn startup_status(&self) -> Option<String> {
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

    pub(super) fn overlay_data(&self, args: &EngineArgs) -> OverlayData {
        let info = self.renderer.info();
        let (w, h) = self.renderer.surface_size();
        let config = self.scene.as_ref().map(|w| *w.config());
        let brush = match self.brush.op {
            BrushOp::Dig => format!("dig, {:.0} voxels", self.brush.radius_voxels),
            BrushOp::Place(m) => {
                format!("place {}, {:.0} voxels", m.name(), self.brush.radius_voxels)
            }
        };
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
            camera_m: self.camera.position.m,
            speed_m_s: self.camera.speed_m_s,
            altitude_m: self
                .scene
                .as_ref()
                .map_or(0.0, |w| w.altitude_m(self.camera.position.m)),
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
                    clock_text(sky.local_time(self.camera.position.m)),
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
            brush,
            flight_progress: self.flight.as_ref().map(Flight::progress),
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
            profiler: vx_engine::harness::profiler::status(),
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
    fn bench_inputs(&self, args: &EngineArgs, summary: Summary) -> BenchInputs {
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
            feet_m: self.player.feet.m,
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
            discovery: self.discovery.as_ref().map(|d| {
                let (sighted, found) = d.counts();
                DiscoveryCounts {
                    landmarks: d.table().entries().len(),
                    sighted,
                    found,
                    update_us_sum: d.update_us_sum,
                    update_us_max: d.update_us_max,
                    updates: d.updates,
                    hud_us_mean: d.hud_us_mean(),
                    hud_us_max: d.hud_us_max(),
                }
            }),
        }
    }

    pub(super) fn report_bench(&self, args: &EngineArgs) {
        let Some(summary) = Summary::from_samples(&self.bench_samples) else {
            tracing::error!("benchmark collected no frames");
            return;
        };
        for line in bench_report(&self.bench_inputs(args, summary)) {
            println!("{line}");
        }
    }
}

/// The game's part: what its HUD shows.
impl Running {
    pub(super) fn hud_data(&self) -> HudData {
        let camera_m = self.camera.position.m;
        let (w, h) = self.renderer.surface_size();
        let view_proj = self.camera.view_proj();
        let radius_m = self.scene.as_ref().map_or(0.0, |w| w.planet().radius_m());
        let from = match self.player.mode {
            PlayerMode::Walk => self.player.feet.m,
            PlayerMode::Fly => camera_m,
        };
        let waypoints = self
            .waypoints
            .iter()
            .enumerate()
            .map(|(i, p)| HudWaypoint {
                name: p.name.clone(),
                marker: nav::project(view_proj, camera_m, p.position.m, w, h),
                bearing_deg: nav::bearing_deg(from, p.position.m),
                distance_m: match self.player.mode {
                    PlayerMode::Walk => nav::surface_distance_m(from, p.position.m, radius_m),
                    PlayerMode::Fly => (p.position.m - from).length(),
                },
                active: self.waypoints.active() == Some(i),
            })
            .collect();
        let brush = match self.brush.op {
            BrushOp::Dig => format!("dig {:.0}", self.brush.radius_voxels),
            BrushOp::Place(m) => format!("place {} {:.0}", m.name(), self.brush.radius_voxels),
        };
        let (landmarks, notice, landmark_list) = self.hud_landmarks(from, radius_m, w, h);
        let sky = self.scene.as_ref().map(PlanetScene::sky);
        HudData {
            mode: self.player.mode.name(),
            grounded: self.player.grounded,
            heading_deg: nav::heading_deg(camera_m, self.camera.forward()),
            speed_m_s: self.camera.speed_m_s,
            speed_scale: self.camera.speed_scale,
            altitude_m: self.scene.as_ref().map_or(0.0, |w| {
                // On foot the eye's clearance from the nearest terrain, while the resident field
                // can measure it (its samples saturate a few voxels out); in flight, or beyond
                // that, the height over the sampler's surface.
                let clearance_m = w.distance_m_at(camera_m);
                let saturation_m = (f64::from(i8::MAX) - 1.0) / f64::from(DISTANCE_UNITS_PER_VOXEL)
                    * w.config().voxel_size_m;
                if self.player.mode == PlayerMode::Walk && clearance_m < saturation_m {
                    clearance_m
                } else {
                    w.altitude_m(camera_m)
                }
            }),
            elevation_m: camera_m.length() - radius_m,
            time_text: sky.map_or_else(String::new, |s| clock_text(s.local_time(camera_m))),
            warp: sky.map_or(1.0, Sky::warp),
            brush,
            waypoints,
            landmarks,
            notice,
            landmark_list,
            cursor_captured: self.cursor_captured,
            pixels_per_point: self.egui_ctx.pixels_per_point(),
            status: self.startup_status(),
        }
    }

    /// Sighted landmarks as faint markers, the newest discovery notice, and the list of sighted
    /// and found landmarks when it is open (D70).
    fn hud_landmarks(
        &self,
        from: DVec3,
        radius_m: f64,
        w: u32,
        h: u32,
    ) -> (
        Vec<HudLandmark>,
        Option<hud::HudNotice>,
        Option<Vec<String>>,
    ) {
        let Some(d) = &self.discovery else {
            return (Vec::new(), None, None);
        };
        let begin = Instant::now();
        let camera_m = self.camera.position.m;
        let view_proj = self.camera.view_proj();
        let distance = |p: DVec3| match self.player.mode {
            PlayerMode::Walk => nav::surface_distance_m(from, p, radius_m),
            PlayerMode::Fly => (p - from).length(),
        };
        let mut markers = Vec::new();
        let mut list = d.show_list.then(Vec::new);
        for (e, seen) in d.log() {
            let top = e.dir * (radius_m + e.top_m());
            if seen == Seen::Sighted {
                markers.push(HudLandmark {
                    name: e.name.clone(),
                    marker: nav::project(view_proj, camera_m, top, w, h),
                    bearing_deg: nav::bearing_deg(from, top),
                    distance_m: distance(top),
                });
            }
            if let Some(list) = &mut list {
                list.push(format!(
                    "{:<8} {} ({}) {}",
                    if seen == Seen::Found {
                        "found"
                    } else {
                        "sighted"
                    },
                    e.name,
                    e.kind.name(),
                    distance_text(distance(top))
                ));
            }
        }
        if let Some(list) = &mut list {
            let (sighted, found) = d.counts();
            list.insert(
                0,
                format!(
                    "Landmarks: {found} found, {sighted} sighted of {}",
                    d.table().entries().len()
                ),
            );
        }
        let now_s = self.started.elapsed().as_secs_f64();
        let notice = d.notice(now_s).map(|(n, left)| hud::HudNotice {
            text: n.text.clone(),
            found: n.found,
            fade: left as f32,
        });
        d.record_hud_us(begin.elapsed().as_secs_f64() * 1.0e6);
        (markers, notice, list)
    }
}
