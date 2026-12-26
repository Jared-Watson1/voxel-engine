//! Taking what the startup thread built: a new or edited world, the camera placed in it, and the
//! hot reload of configs and shaders.

use std::sync::Arc;
use std::time::Instant;

use glam::DVec3;
use vx_core::{QualityPreset, WorldConfig, WorldPos};
use vx_render::SHADER_FILES;
use vx_worldgen::RockColumn;

use super::Running;
use super::startup::{
    Startup, direction_at, parse_config, parse_system, rock_palette, spawn_startup,
};
use crate::discovery::DiscoveryState;
use vx_engine::args::EngineArgs;
use vx_engine::control::camera::FlyCamera;
use vx_engine::control::geometry::tangent_axes;
use vx_engine::harness::flight::{Descent, EYE_HEIGHT_M, FastFlight, Flight, SurfaceLoop};
use vx_engine::scene::resolution::DynamicResolution;
use vx_engine::scene::sky::Sky;
use vx_engine::scene::{PlanetScene, SceneParts};

/// Local solar time at the start when none is given (a low morning sun).
const START_TIME_OF_DAY: f64 = 0.3;
/// Start pitch below the horizon when `--pitch` is not given.
const START_PITCH_DEG: f64 = -1.7;

impl Running {
    pub(super) fn poll_files(&mut self, args: &EngineArgs) {
        let Some(watcher) = &self.watcher else { return };
        for event in watcher.poll() {
            let contents = match event.contents {
                Ok(c) => c,
                Err(e) => {
                    tracing::error!("reading {}: {e}", event.path.display());
                    continue;
                }
            };
            if let Some(file) = SHADER_FILES
                .iter()
                .find(|f| event.path == self.shader_dir.join(f))
            {
                let result = self.renderer.reload_shader(file, &contents);
                self.reload_shader(file, result);
            } else if event.path == self.world_path || event.path == self.system_path {
                // A changed planet needs its atlas (loaded or built off the main thread, D9), so
                // a config edit runs the startup thread again; it delivers through `poll_startup`
                // and an unchanged world or planet is kept there.
                let parsed = if event.path == self.world_path {
                    parse_config(&contents, args, self.automatic_quality).map(|_| ())
                } else {
                    // The preset is read and applied again on the startup thread.
                    parse_system(&contents, args, None).map(|_| ())
                };
                match parsed {
                    Ok(()) => {
                        tracing::info!("config changed, reloading on the startup thread");
                        spawn_startup(
                            args,
                            self.automatic_quality,
                            &self.world_path,
                            &self.system_path,
                            self.startup_tx.clone(),
                            Arc::clone(&self.atlas_progress),
                            self.renderer.supports_bc(),
                        );
                    }
                    Err(e) => {
                        tracing::error!("config rejected, keeping the current world: {e}");
                        self.world_error = Some(e);
                    }
                }
            }
        }
    }

    fn reload_shader(&mut self, name: &str, result: Result<(), String>) {
        match result {
            Ok(()) => {
                tracing::info!("{name} shader reloaded");
                self.shader_error = None;
            }
            Err(e) => {
                tracing::error!("{name} shader rejected, keeping the previous pipeline: {e}");
                self.shader_error = Some(e);
            }
        }
    }

    pub(super) fn poll_startup(&mut self, args: &EngineArgs) {
        if let Some(scene) = &mut self.scene
            && scene.poll_pending(&mut self.renderer)
        {
            self.world_since = Some(Instant::now());
        }
        while let Ok(result) = self.startup_rx.try_recv() {
            match result {
                Ok(startup) => {
                    tracing::info!(
                        "config and {} material layers ({:.1} MB with mips) loaded in {:.1} ms",
                        startup.textures.layer_count(),
                        startup.textures.bytes() as f64 / 1.0e6,
                        startup.load_ms
                    );
                    tracing::info!(
                        "planet atlas {} in {:.0} ms ({} cells per face)",
                        if startup.atlas_report.cached {
                            "loaded"
                        } else {
                            "built"
                        },
                        startup.atlas_report.total_ms,
                        startup.atlas.cells_per_face()
                    );
                    self.renderer.set_material_textures(&startup.textures);
                    // The province columns per pixel (D67); the planet stub column of phase 0
                    // stays the fallback inside the renderer.
                    self.renderer
                        .set_rock_palette(&rock_palette(&RockColumn::for_planet(
                            startup.config.seed,
                            startup.system.planet.params.radius_m(),
                        )));
                    self.renderer.set_rock_provinces(&startup.rock_provinces);
                    self.renderer.set_star_catalogue(&startup.stars);
                    self.renderer
                        .set_vegetation_models(&startup.vegetation_models);
                    let stats = &startup.atlas_stats;
                    self.atlas_stats = Some(format!(
                        "atlas {} cells, {} in {:.0} ms: land {:.0} %, {} continents, {} rivers, {} lakes, {:.0} to {:.0} m",
                        startup.atlas.cells_per_face(),
                        if startup.atlas_report.cached {
                            "loaded"
                        } else {
                            "built"
                        },
                        startup.atlas_report.total_ms,
                        100.0 * stats.land_fraction,
                        stats.continents,
                        stats.rivers,
                        stats.lakes,
                        stats.min_elevation_m,
                        stats.max_elevation_m
                    ));
                    self.atlas_report = Some(startup.atlas_report.clone());
                    let (config, system) = (startup.config, startup.system);
                    self.replace_world(startup, args);
                    // Automated runs hold the sun where --time-of-day put it, so screenshots and
                    // GPU measurements do not depend on how long streaming took.
                    let warp = args.warp.or(args.automated().then_some(0.0));
                    if let Some(warp) = warp
                        && let Some(scene) = &mut self.scene
                    {
                        scene.sky_mut().set_warp(warp);
                    }
                    let radius_m = system.planet.params.radius_m();
                    let up = self.camera.up();
                    let flight = if args.flight_fast {
                        Some(Flight::Fast(FastFlight::new(
                            radius_m,
                            up,
                            self.camera.forward(),
                            args.fast_speed_m_s,
                            args.fast_height_m,
                            args.fast_seconds,
                        )))
                    } else if args.descent {
                        Some(Flight::Descent(Descent::new(
                            radius_m,
                            up,
                            self.camera.forward(),
                            args.descent_top_km * 1000.0,
                            args.descent_climb_s,
                        )))
                    } else {
                        args.flight_km.map(|km| {
                            Flight::Loop(SurfaceLoop::new(
                                radius_m,
                                up,
                                km * 1000.0,
                                args.flight_speed_m_s,
                                config.chunk_extent_m(),
                            ))
                        })
                    };
                    if let Some(flight) = &flight {
                        tracing::info!("scripted flight of {:.0} s", flight.duration_s());
                    }
                    self.flight = flight;
                }
                Err(e) => {
                    tracing::error!("startup failed: {e}");
                    self.world_error = Some(e);
                }
            }
        }
    }

    /// Applies the resolved quality: the render scale (or dynamic resolution from it), the
    /// upscale's sharpening and whether ambient occlusion runs (`--no-ao` wins), M4.7. A reload
    /// that keeps the running world's quality and display fields keeps the render scale dynamic
    /// resolution reached and its controller.
    fn apply_display(&mut self, config: &WorldConfig, args: &EngineArgs) {
        let display = config.display;
        self.renderer
            .set_upscale_sharpness(display.upscale_sharpness);
        self.renderer
            .set_ao_enabled(!args.no_ao && config.lighting.ambient_occlusion);
        let unchanged = self
            .scene
            .as_ref()
            .is_some_and(|w| w.config().quality == config.quality && w.config().display == display);
        if !unchanged {
            self.renderer.set_render_scale(display.render_scale);
            let has_timings = self.renderer.has_gpu_timings();
            self.dynamic_resolution = display
                .dynamic_resolution
                .then(|| DynamicResolution::new(display.frame_time_target_ms, has_timings));
        }
        let (w, h) = self.renderer.scene_size();
        let dynamic = if display.dynamic_resolution {
            format!(", dynamic to {:.1} ms", display.frame_time_target_ms)
        } else {
            String::new()
        };
        tracing::info!(
            "quality {}: render scale {:.2} ({w}x{h}){dynamic}, lod radius {}, shadows {} x {}, \
             vegetation {} m, ao {}, bloom {}",
            config.quality.unwrap_or(QualityPreset::High),
            self.renderer.render_scale(),
            config.lod_radius_chunks,
            config.lighting.shadow_cascades,
            config.lighting.shadow_map_size,
            config.lighting.vegetation_range_m,
            config.lighting.ambient_occlusion && !args.no_ao,
            config.lighting.bloom_intensity,
        );
    }

    fn replace_world(&mut self, startup: Startup, args: &EngineArgs) {
        let Startup {
            config,
            system,
            sampler,
            water_map,
            spawn_dir,
            rivers,
            surface_map,
            river_walk,
            flora,
            discovery,
            ..
        } = startup;
        let planet = system.planet.params;
        // The star system can change on its own (a hot edit of the orbit or the moon).
        if let Some(scene) = &mut self.scene {
            scene.set_system(system);
        }
        self.renderer
            .set_vegetation_params(&vx_engine::scene::vegetation::params(
                &config,
                &if args.no_impostors {
                    vx_core::LightingParams {
                        impostor_range_m: 0.0,
                        canopy_relief: 0.0,
                        ..config.lighting
                    }
                } else {
                    config.lighting
                },
                &planet,
            ));
        self.apply_display(&config, args);
        let mut running_sky = None;
        if let Some(mut old) = self.scene.take() {
            if old.matches(&config, &planet) {
                // Lighting and atmosphere edits change only how the world is drawn.
                self.renderer
                    .set_post_params(&self.exposure.post_params(&config.lighting));
                self.renderer.set_ao_params(&config.lighting);
                self.renderer.set_lighting_params(&config.lighting);
                self.renderer.set_surface_params(&config.lighting);
                if old.planet().atmosphere != planet.atmosphere {
                    self.renderer
                        .set_atmosphere(&planet.atmosphere, planet.radius_m());
                }
                old.set_look(&config, &planet);
                self.scene = Some(old);
                return;
            }
            old.release(&mut self.renderer);
            running_sky = Some(old.into_sky());
            tracing::info!("world or planet config changed, rebuilding the world");
        }
        self.renderer
            .set_atmosphere(&planet.atmosphere, planet.radius_m());
        self.renderer
            .set_post_params(&self.exposure.post_params(&config.lighting));
        self.renderer.set_ao_params(&config.lighting);
        self.renderer.set_lighting_params(&config.lighting);
        self.renderer.set_surface_params(&config.lighting);
        self.renderer.set_water_level_map(&water_map);
        let mut scene = PlanetScene::new(
            SceneParts {
                config,
                sampler,
                flora,
                discovery,
                sky: running_sky.unwrap_or_else(|| Sky::new(system)),
                jobs: self.jobs.clone(),
                rivers,
                surface_map: (!args.no_surface_map).then_some(surface_map),
                weather: args.weather,
            },
            self.camera.position.m,
        );
        if !self.camera_placed {
            // The configured heading belongs to the configured place seen from the ground (D73);
            // a start that moved to another continent faces the sun.
            let kept = system.start.filter(|s| {
                args.altitude_km.is_none()
                    && args.latitude_deg.is_none()
                    && args.longitude_deg.is_none()
                    && direction_at(s.latitude_deg, s.longitude_deg).dot(spawn_dir) > 1.0 - 1.0e-12
            });
            let heading_deg = args.heading_deg.or(kept.map(|s| s.heading_deg));
            self.place_camera(&mut scene, spawn_dir, heading_deg);
        }
        self.river_walk = river_walk;
        let mut state = DiscoveryState::new(Arc::clone(scene.discovery()));
        state.show_list = self.landmark_list_at_start;
        self.discovery = Some(state);
        self.scene = Some(scene);
        self.world_since = Some(Instant::now());
        self.world_error = None;
    }

    /// Stands on the surface at `dir` (from [`spawn_direction`]), at the requested local time,
    /// facing `heading_deg`, or the sun along the horizon (in the morning, the sunrise).
    fn place_camera(&mut self, scene: &mut PlanetScene, dir: DVec3, heading_deg: Option<f64>) {
        let time_of_day = self.start_time_of_day.unwrap_or(START_TIME_OF_DAY);
        scene.sky_mut().set_local_time(dir, time_of_day);
        let radius = scene.planet().radius_m();
        let ground = radius + scene.sampler().height_m(dir);
        let sun = scene.sky().snapshot().sun_direction;
        let heading = match heading_deg {
            Some(deg) => {
                let (east, north) = tangent_axes(dir);
                let h = deg.to_radians();
                (north * h.cos() + east * h.sin()).normalize_or(east)
            }
            None => (sun - dir * sun.dot(dir)).normalize_or(tangent_axes(dir).0),
        };
        let (eye, target) = match self.start_altitude_km {
            // High up, looking at a point beside the planet centre so the lit limb is in view,
            // or along the heading at the given pitch when one is asked for (a low aerial view).
            Some(km) => {
                let eye = dir * (ground + km * 1000.0);
                match self.start_pitch_deg {
                    Some(pitch_deg) => {
                        let pitch = pitch_deg.to_radians();
                        (
                            eye,
                            eye + heading * (100.0 * pitch.cos()) + dir * (100.0 * pitch.sin()),
                        )
                    }
                    None => (eye, heading * (0.6 * radius)),
                }
            }
            None => {
                let eye = dir * (ground + EYE_HEIGHT_M);
                let pitch = self.start_pitch_deg.unwrap_or(START_PITCH_DEG).to_radians();
                (
                    eye,
                    eye + heading * (100.0 * pitch.cos()) + dir * (100.0 * pitch.sin()),
                )
            }
        };
        self.camera =
            FlyCamera::looking_at(WorldPos::body_fixed(eye), target, self.camera.projection);
        scene.set_origin(eye);
        self.camera_placed = true;
        self.player.stand_under_eye(eye);
        if self.waypoints.is_empty() {
            self.waypoints
                .add("Start", WorldPos::body_fixed(dir * ground));
        }
    }
}
