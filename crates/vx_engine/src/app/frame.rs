//! One frame: polls, update, egui, draw, the measurement and the course of an automated run.

use std::time::Instant;

use glam::{DVec3, Vec3};
use vx_core::{Budgets, FixedStep};
use vx_render::{EguiFrame, FrameInput, FrameStatus, PlanetView};

use super::Running;
use crate::args::EngineArgs;
use crate::control::ViewController;
use crate::control::camera::{FlyCamera, MoveInput};
use crate::control::player::{self, PlayerMode, STEP_S};
use crate::game::Game;
use crate::harness::flight::Flight;
use crate::harness::peaks::BenchPeaks;
use crate::harness::stats::FrameSections;
use crate::harness::{
    Automation, AutomationAction, AutomationInputs, CAPTURE_TIMEOUT_S, capture, scripted,
};
use crate::scene::PlanetScene;
use crate::scene::resolution::FrameGpuTime;
use crate::scene::shadows::shadow_light;
use crate::scene::sky::Sky;
use crate::ship::Ships;
use crate::ui::overlay;

/// At most this many GPU spikes are logged with their pass breakdown per run.
const GPU_SPIKE_LOG_LIMIT: u32 = 24;

/// A measured frame this long is logged with its sections, so a rare stall names its cause
/// instead of hiding in the maximum.
const LONG_FRAME_MS: f64 = 2.0 * Budgets::FRAME_MS;

/// A ship with screens this near has its instruments drawn.
const PANEL_RANGE_M: f64 = 6.0;

/// The fixed steps of one frame. The keys at its start hold for all of them.
struct Steps {
    left: u32,
    input: MoveInput,
}

impl Steps {
    /// Takes the steps that `dt_s` of real time covers from the clock.
    fn begin(clock: &mut FixedStep, dt_s: f64, view: &ViewController) -> Self {
        Self {
            left: clock.advance(dt_s),
            input: view.input,
        }
    }

    /// Runs the engine's part of the next step: the ships' (D81), then the walker's, in walk mode
    /// with a world and without a scripted flight. `false` when the frame has no step left; after
    /// `true` the game's part of the step is due.
    fn run_next(
        &mut self,
        view: &mut ViewController,
        ships: &mut Ships,
        scene: Option<&PlanetScene>,
    ) -> bool {
        if self.left == 0 {
            return false;
        }
        self.left -= 1;
        let ground = scene.map(|scene| |p: DVec3| scene.distance_m_at(p));
        let ground = ground.as_ref().map(|g| g as &dyn Fn(DVec3) -> f64);
        ships.step(STEP_S, &view.player, ground);
        if let (Some(scene), Some(ground)) = (scene, ground)
            && view.flight.is_none()
            && view.player.mode == PlayerMode::Walk
        {
            let g_m_s2 = scene.planet().surface_gravity_m_s2;
            view.step_walker(self.input, STEP_S, g_m_s2, ships, ground);
        }
        true
    }
}

impl Running {
    /// Runs one frame. Returns an exit code when automation has finished.
    pub(super) fn frame<G: Game>(&mut self, game: &mut G, args: &EngineArgs) -> Option<i32> {
        profiling::scope!("frame");
        let frame_start = Instant::now();
        let dt_s = (frame_start - self.last_frame).as_secs_f64();
        self.last_frame = frame_start;
        self.frame_index += 1;

        let ms_since = |t: Instant| t.elapsed().as_secs_f64() * 1.0e3;
        // The input hooks since the last frame ran outside of it and are in no other section.
        let mut sections = FrameSections::default();
        self.take_game_ms(&mut sections);
        self.poll_files(args);
        self.poll_startup(game, args);
        self.ships.poll(&self.jobs, dt_s, &mut self.renderer);
        sections.polls_ms = ms_since(frame_start) - self.take_game_ms(&mut sections);

        let update_start = Instant::now();
        {
            profiling::scope!("update");
            let (w, h) = self.renderer.surface_size();
            self.view.camera.projection.aspect = w as f32 / h as f32;
            if let Some(scene) = &mut self.scene {
                scene.advance_sky(dt_s);
            }
            self.scripted_walk(args);
            let mut steps = Steps::begin(&mut self.fixed_step, dt_s, &self.view);
            while steps.run_next(&mut self.view, &mut self.ships, self.scene.as_ref()) {
                self.hook(args, |ctx| game.fixed_update(ctx, STEP_S));
            }
            self.ships.begin_frame(self.fixed_step.alpha());
            self.update_camera(dt_s);
            let measuring = matches!(self.automation, Automation::Measuring { .. });
            if let Some(scene) = &mut self.scene {
                if measuring && args.walk_test {
                    scripted::record_walk(
                        &mut self.peaks,
                        scene,
                        &self.view.player,
                        self.frame_index,
                    );
                }
                scene.update(&self.view.camera, dt_s, &mut self.renderer);
                if measuring && args.edit_test {
                    scripted::scripted_edit(
                        &mut self.peaks,
                        scene,
                        &self.view.camera,
                        args.start_brush_radius_voxels(),
                        self.frame_index,
                    );
                }
            }
            self.hook(args, |ctx| game.update(ctx, dt_s));
        }
        sections.update_ms = ms_since(update_start) - self.take_game_ms(&mut sections);

        let egui_start = Instant::now();
        let raw_input = self.egui_state.take_egui_input(&self.window);
        let overlay_data = self
            .shell
            .show_overlay
            .then(|| self.overlay_data(args, game.overlay_rows(), G::CONTROLS));
        let egui_ctx = self.egui_ctx.clone();
        let full_output = {
            profiling::scope!("egui");
            egui_ctx.run_pass(raw_input, |ctx| {
                self.hook(args, |game_ctx| game.ui(game_ctx, ctx));
                if let Some(d) = &overlay_data {
                    overlay::draw(ctx, d);
                }
            })
        };
        self.egui_state
            .handle_platform_output(&self.window, full_output.platform_output);
        let pixels_per_point = full_output.pixels_per_point;
        let primitives = self
            .egui_ctx
            .tessellate(full_output.shapes, pixels_per_point);
        let panel = self.draw_panel(game, args);
        sections.egui_ms = ms_since(egui_start) - self.take_game_ms(&mut sections);

        let draw_list_start = Instant::now();
        let camera_m = self.view.camera.position.m;
        let (camera_offset_m, planet) = match &self.scene {
            Some(scene) => (
                (camera_m - scene.origin()).as_vec3(),
                PlanetView {
                    centre_m: (-camera_m).as_vec3(),
                    radius_m: scene.planet().radius_m() as f32,
                    occluder_radius_m: scene.occluder_radius_m() as f32,
                },
            ),
            None => (Vec3::ZERO, PlanetView::default()),
        };
        let sky = self.scene.as_ref().map(PlanetScene::sky);
        let sun = sky.map_or_else(vx_render::SunLight::default, Sky::sun_light);
        let moon = sky.and_then(|sky| sky.moon_light(camera_m));
        let night = sky.map_or_else(vx_render::NightView::default, Sky::night_view);
        let shadow =
            self.shadows
                .frame_view(&mut self.renderer, self.scene.as_ref(), &self.view.camera);
        let ship_light = sky
            .and_then(|sky| shadow_light(sky, camera_m))
            .map(|(_, light)| light);
        let ships = self.ships.draws(camera_m);
        sections.draw_list_ms = ms_since(draw_list_start);
        let render_start = Instant::now();
        let rendered = {
            profiling::scope!("render");
            self.renderer.render(FrameInput {
                view_proj: self.view.camera.view_proj(),
                camera_offset_m,
                planet,
                sun,
                moon,
                water: vx_render::WaterView {
                    enabled: self.scene.is_some() && !args.no_water,
                    // Wrapped in f64 to the wave pattern's own period, so the f32 stays exact
                    // and the pattern never jumps.
                    time_s: sky.map_or(0.0, |s| {
                        s.time_s().rem_euclid(vx_render::WATER_TIME_PERIOD_S) as f32
                    }),
                    camera_altitude_m: self
                        .scene
                        .as_ref()
                        .map(|w| camera_m.length() - w.planet().radius_m()),
                    carve_fade: self.scene.as_ref().map(|w| {
                        let c = w.config();
                        vx_render::CarveFade {
                            lod_radius_chunks: c.lod_radius_chunks as f32,
                            coarsest_voxel_m: (c.voxel_size_m
                                * f64::from(1u32 << c.lod_levels.saturating_sub(1).min(31)))
                                as f32,
                            valley_levels_over_channel: vx_worldgen::valley_levels_over_channel(
                                w.planet(),
                            ),
                        }
                    }),
                },
                shadow,
                night,
                exposure: self.exposure.control(),
                ships,
                ship_light: ship_light.filter(|_| !args.no_shadows),
                panel: panel.as_ref().map(|primitives| EguiFrame {
                    primitives,
                    textures_delta: std::mem::take(&mut self.panel_textures),
                    pixels_per_point: 1.0,
                }),
                egui: Some(EguiFrame {
                    primitives: &primitives,
                    textures_delta: full_output.textures_delta,
                    pixels_per_point,
                }),
            })
        };
        self.shadows
            .after_render(rendered.status == FrameStatus::Presented);
        sections.render_ms = ms_since(render_start) - rendered.acquire_ms;
        self.sections = sections;
        let status = rendered.status;
        let cpu_ms = frame_start.elapsed().as_secs_f64() * 1.0e3 - rendered.acquire_ms;
        if status != self.last_status {
            match status {
                FrameStatus::Presented => tracing::info!("presenting frames again"),
                FrameStatus::Skipped(reason) => tracing::info!("skipping frames: {reason}"),
            }
            self.last_status = status;
        }

        if status == FrameStatus::Presented {
            self.samples.push(dt_s * 1.0e3, cpu_ms);
            let coverage = self.renderer.take_river_coverage();
            if matches!(self.automation, Automation::Measuring { .. }) {
                self.peaks
                    .river_coverage
                    .add(&coverage, args.river_walk && !args.no_water);
                self.bench_samples.push(dt_s * 1.0e3, cpu_ms);
                self.peaks.cpu_ms_max = self.peaks.cpu_ms_max.max(cpu_ms);
                self.record_stream(dt_s * 1.0e3);
                let ships = &mut self.peaks.ships;
                let main_ms = self.ships.stats().main_ms;
                ships.frames += 1;
                ships.main_ms_sum += main_ms;
                ships.main_ms_max = ships.main_ms_max.max(main_ms);
                if dt_s * 1.0e3 > LONG_FRAME_MS {
                    self.peaks.long_frames += 1;
                    self.peaks.long_frame_cpu_ms_sum += cpu_ms;
                    self.peaks.long_frame_acquire_ms_sum += rendered.acquire_ms;
                    self.log_long_frame(dt_s * 1.0e3, cpu_ms, rendered.acquire_ms);
                }
                if let Some(c) = self.renderer.cull_stats() {
                    self.peaks.triangles_max = self.peaks.triangles_max.max(c.triangles);
                    self.peaks.visible_max = self.peaks.visible_max.max(c.visible_chunks);
                }
                if let Some(t) = self.renderer.gpu_timings() {
                    let p = &mut self.peaks;
                    let (total, sky) = (t.total_ms(), t.sky_and_lighting_ms());
                    // `frames_old` changes every frame a readback is served; the passes do not.
                    let fresh =
                        self.last_gpu_timings.as_ref().map(|l| &l.passes) != Some(&t.passes);
                    if total > Budgets::FRAME_MS && fresh {
                        p.gpu_spikes += 1;
                        if p.gpu_spike_logs < GPU_SPIKE_LOG_LIMIT {
                            p.gpu_spike_logs += 1;
                            let passes = t
                                .passes
                                .iter()
                                .map(|(name, ms)| format!("{name} {ms:.1}"))
                                .collect::<Vec<_>>()
                                .join(", ");
                            let altitude_m = self
                                .scene
                                .as_ref()
                                .map_or(0.0, |w| w.altitude_m(self.view.camera.position.m));
                            tracing::warn!(
                                "gpu spike {total:.1} ms at {:.1} km: {passes}; frame {}",
                                altitude_m / 1000.0,
                                self.frame_index
                            );
                        }
                    }
                    self.last_gpu_timings = Some(t.clone());
                    self.shadow_bench.record(&t);
                    let p = &mut self.peaks;
                    p.gpu_samples += 1;
                    p.gpu_total_ms_sum += total;
                    p.gpu_terrain_ms_sum += t.pass_ms("terrain").unwrap_or(0.0);
                    p.gpu_sky_ms_sum += sky;
                    let river_depth = t.river_depth_ms();
                    let sky_and_post = t.sky_and_post_ms();
                    p.gpu_river_depth_ms_sum += river_depth;
                    p.gpu_vegetation_cull_ms_sum += t.vegetation_cull_ms();
                    p.gpu_cull_ms_sum += t.cull_ms();
                    p.gpu_shadow_ms_sum += t.shadow_ms();
                    p.gpu_ao_ms_sum += t.ao_ms();
                    p.gpu_post_ms_sum += t.post_ms();
                    p.gpu_lighting_ms_sum += t.pass_ms("lighting").unwrap_or(0.0);
                    p.gpu_ambient_ms_sum += t.pass_ms("lighting ambient").unwrap_or(0.0);
                    p.gpu_sky_and_post_ms_sum += sky_and_post;
                    p.ships.shadow_ms_sum += t.ship_shadow_ms();
                    p.ships.light_ms_sum += t.ship_light_ms();
                    p.gpu_total_ms_max = p.gpu_total_ms_max.max(total);
                    p.gpu_sky_ms_max = p.gpu_sky_ms_max.max(sky);
                    p.gpu_river_depth_ms_max = p.gpu_river_depth_ms_max.max(river_depth);
                    p.gpu_sky_and_post_ms_max = p.gpu_sky_and_post_ms_max.max(sky_and_post);
                }
            }
        }
        if status == FrameStatus::Presented
            && let Some(dynamic) = &mut self.dynamic_resolution
        {
            // Only the scene's passes follow the render scale; the fixed ones are its floor.
            let gpu = self.renderer.gpu_timings().map(|t| FrameGpuTime {
                scaled_ms: t.scene_scaled_ms(),
                fixed_ms: t.fixed_ms(),
            });
            if let Some(scale) = dynamic.update(gpu, self.renderer.render_scale()) {
                self.renderer.set_render_scale(scale);
                self.peaks.render_scale_changes += 1;
            }
        }
        if matches!(self.automation, Automation::Measuring { .. }) {
            self.peaks.render_scale_sum += self.renderer.render_scale();
            self.peaks.render_scale_frames += 1;
        }
        let uses = self.budget_uses(cpu_ms);
        let _ = self.budget_monitor.check(&uses);

        if let Some(image) = self.renderer.poll_capture() {
            let path = self.captures.arrived();
            capture::spawn_write(image, path, self.capture_tx.clone());
        }
        self.start_next_capture();
        let exit = self.poll_captures_and_automation(game, args);
        profiling::finish_frame!();
        exit.or(self.quit.then_some(0))
    }

    /// Counts the hooks run since the last call as the game's section and returns their
    /// milliseconds, for the section around them to leave out.
    fn take_game_ms(&mut self, sections: &mut FrameSections) -> f64 {
        let ms = std::mem::take(&mut self.game_ms);
        sections.game_ms += ms;
        ms
    }

    /// Lets the game draw its instruments while a ship with screens is near (D90). `None` leaves
    /// their texture as it is; what egui changed of its own textures then waits for the next time,
    /// because it says so only once.
    fn draw_panel<G: Game>(
        &mut self,
        game: &mut G,
        args: &EngineArgs,
    ) -> Option<Vec<egui::ClippedPrimitive>> {
        let eye_m = self.view.camera.position.m;
        if !self.ships.screens_near(eye_m, PANEL_RANGE_M) {
            return None;
        }
        profiling::scope!("panel");
        let (w, h) = vx_render::PANEL_SIZE;
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(w as f32, h as f32),
            )),
            time: Some(self.started.elapsed().as_secs_f64()),
            ..Default::default()
        };
        let mut drawn = false;
        let panel_ctx = self.panel_ctx.clone();
        let output = panel_ctx.run_pass(input, |ctx| {
            drawn = self.hook(args, |game_ctx| game.panel(game_ctx, ctx));
        });
        self.panel_textures.append(output.textures_delta);
        drawn.then(|| panel_ctx.tessellate(output.shapes, output.pixels_per_point))
    }

    /// Moves the camera: along the scripted flight, to the eye of the walker or by the keys.
    fn update_camera(&mut self, dt_s: f64) {
        let measuring = matches!(self.automation, Automation::Measuring { .. });
        // A passenger stays with the ship while the world is built again.
        if self.view.flight.is_none() && self.view.aboard().is_some() {
            self.view.follow_ships(&self.ships);
            return;
        }
        let Some(scene) = &self.scene else {
            return;
        };
        if let Some(flight) = &mut self.view.flight {
            // The flight holds its start pose until measuring begins, so streaming settles there.
            let sampler = scene.sampler();
            let (position, target) = flight.advance(if measuring { dt_s } else { 0.0 }, |dir| {
                sampler.height_m(dir)
            });
            let speed_scale = self.view.camera.speed_scale;
            self.view.camera = FlyCamera::looking_at(position, target, self.view.camera.projection);
            self.view.camera.speed_scale = speed_scale;
        } else {
            match self.view.player.mode {
                PlayerMode::Walk => {
                    self.view.follow_ships(&self.ships);
                }
                PlayerMode::Fly => {
                    let altitude = scene.altitude_m(self.view.camera.position.m);
                    self.view.camera.update(self.view.input, dt_s, altitude);
                    // Automated runs keep the M2 start pose for comparable numbers and captures.
                    if self.view.fly_clearance {
                        let field = |p: DVec3| scene.distance_m_at(p);
                        let before = self.view.camera.position.m;
                        let cleared = player::keep_clear(before, player::FLY_CLEARANCE_M, &field);
                        if cleared != before {
                            self.view.camera.cancel_velocity_against(cleared - before);
                        }
                        self.view.camera.position.m = cleared;
                    }
                }
            }
        }
    }

    /// `--walk-test`: the scripted input of a measured frame, along the river with `--river-walk`.
    fn scripted_walk(&mut self, args: &EngineArgs) {
        let Automation::Measuring { since } = self.automation else {
            return;
        };
        if !args.walk_test || self.view.player.mode != PlayerMode::Walk {
            return;
        }
        let t_s = since.elapsed().as_secs_f64();
        if let (Some(walk), Some(scene)) = (&mut self.river_walk, &self.scene) {
            scripted::steer_river_walk(
                walk,
                &mut self.river_walk_heading,
                scene.sampler(),
                self.view.player.feet().m,
                self.frame_index,
                &mut self.view.camera,
            );
        }
        self.view.input = scripted::scripted_walk(t_s);
    }

    fn poll_captures_and_automation<G: Game>(
        &mut self,
        game: &G,
        args: &EngineArgs,
    ) -> Option<i32> {
        while let Ok(outcome) = self.capture_rx.try_recv() {
            match outcome {
                Ok(path) => {
                    tracing::info!("screenshot saved to {}", path.display());
                    self.last_capture = Some(path.display().to_string());
                }
                Err(e) => {
                    tracing::error!("screenshot failed: {e}");
                    self.last_capture = Some(format!("failed: {e}"));
                }
            }
            self.captures.written();
            self.automation = self.automation.capture_written();
        }

        if !args.automated() {
            return None;
        }
        let before = self.automation;
        let now = Instant::now();
        let readout = self.renderer.exposure_readout();
        let scene = self.scene.as_ref();
        let inputs = AutomationInputs {
            started: self.started,
            world_since: self.world_since,
            has_world: scene.is_some(),
            world_failed: self.world_error.is_some(),
            settled: before == Automation::WaitingForWorld
                && scene.is_some_and(|scene| ready_to_measure(scene, &self.ships)),
            rivers_pending: scene.is_some_and(PlanetScene::rivers_pending),
            exposure_settled: self.exposure.settled(readout),
            bench_seconds: args.bench_seconds,
            has_flight: self.view.flight.is_some(),
            flight_done: self.view.flight.as_ref().is_some_and(Flight::done),
            has_screenshot: args.screenshot.is_some(),
            scripted: args.scripted,
            // A picture of the last stage is on its way before the run ends.
            finished: self.script_finished && self.captures.is_idle(),
        };
        let (after, action) = before.advance(now, &inputs);
        self.automation = after;
        match (before, after) {
            (Automation::WaitingForWorld, Automation::WarmingUp { .. }) => {
                if inputs.settle_timed_out(now) {
                    tracing::warn!("initial streaming did not settle; measuring anyway");
                }
                tracing::info!(
                    "world settled after {:.1} s; warming up",
                    (now - self.started).as_secs_f64()
                );
            }
            (
                Automation::WarmingUp { since },
                Automation::Measuring { .. } | Automation::Capturing { .. },
            ) => tracing::info!(
                "{} after {:.1} s of warm up",
                self.exposure.label(readout),
                (now - since).as_secs_f64()
            ),
            _ => {}
        }
        match action {
            AutomationAction::None => None,
            AutomationAction::StartMeasuring => {
                self.bench_samples.clear();
                self.peaks = BenchPeaks::default();
                if let Some(scene) = &mut self.scene {
                    scene.reset_peaks();
                }
                None
            }
            AutomationAction::Report => {
                self.report_bench(args, game.bench_lines());
                None
            }
            AutomationAction::Capture => {
                self.request_capture(args.screenshot.clone());
                None
            }
            AutomationAction::Exit(code) => {
                match before {
                    Automation::WaitingForWorld => {
                        tracing::error!("automated run aborted: the world failed to start");
                    }
                    Automation::Writing { .. } => tracing::error!(
                        "no frame presented in {CAPTURE_TIMEOUT_S} s (window occluded, display \
                         asleep?); exiting without the screenshot"
                    ),
                    _ => {}
                }
                Some(code)
            }
        }
    }
}

/// Everything a measurement or a script waits for before it starts: the planet around the view
/// has streamed in and the ships spawned so far are built. Whatever else must be there is added
/// here.
fn ready_to_measure(scene: &PlanetScene, ships: &Ships) -> bool {
    scene.is_settled() && ships.settled()
}

#[cfg(test)]
mod tests {
    use vx_core::{Projection, WorldPos};

    use super::*;
    use crate::control::player::{MAX_STEPS_PER_FRAME, Player};
    use crate::harness::flight::FastFlight;
    use crate::scene::tests::scene;

    /// Automated runs hold the sky at warp 0 and the walk test still walks.
    #[test]
    fn the_walker_steps_while_the_sky_is_held() {
        let mut scene = scene();
        scene.sky_mut().set_warp(0.0);
        let sky_s = scene.sky().time_s();
        let ground = scene.planet().radius_m() + scene.sampler().height_m(DVec3::Y);
        let eye = DVec3::Y * (ground + player::BODY_RADIUS_M + player::EYE_ABOVE_FEET_M);
        let position = WorldPos::body_fixed(eye);
        let projection = Projection {
            fov_y_rad: 1.0,
            aspect: 1.5,
            near_m: 0.05,
        };
        let camera = FlyCamera::looking_at(position, eye + DVec3::X, projection);
        let mut walker = Player::new(PlayerMode::Walk, position);
        walker.stand_under_eye(eye, &crate::control::geometry::radial_up);
        let start = walker.feet().m;
        let mut view = ViewController::new(camera, walker, true);
        view.input.forward = true;

        let mut ships = Ships::new(true);
        let mut clock = FixedStep::new(STEP_S, MAX_STEPS_PER_FRAME);
        let mut count = 0;
        for _ in 0..60 {
            scene.advance_sky(1.0 / 60.0);
            let mut steps = Steps::begin(&mut clock, 1.0 / 60.0, &view);
            while steps.run_next(&mut view, &mut ships, Some(&scene)) {
                count += 1;
            }
        }
        assert!((119..=121).contains(&count), "{count} steps");
        let walked = (view.player.feet().m - start).length();
        assert!(walked > 1.0, "walked {walked} m");
        assert_eq!(scene.sky().time_s(), sky_s);

        // The clock goes on for the game while the walker does not: without a world, flying, or
        // on a scripted flight, which leaves the walk mode as it is.
        let feet = view.player.feet().m;
        let mut steps = Steps::begin(&mut clock, 1.0 / 30.0, &view);
        assert!(steps.run_next(&mut view, &mut ships, None));
        view.player.mode = PlayerMode::Fly;
        assert!(steps.run_next(&mut view, &mut ships, Some(&scene)));
        view.player.mode = PlayerMode::Walk;
        let flight = FastFlight::new(ground, DVec3::Y, DVec3::X, 300.0, 300.0, 30.0);
        view.flight = Some(Flight::Fast(flight));
        assert!(steps.run_next(&mut view, &mut ships, Some(&scene)));
        assert_eq!(view.player.feet().m, feet);
    }
}
