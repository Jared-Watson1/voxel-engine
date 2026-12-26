//! The app: the window, its events and the state every part of a frame shares.

mod frame;
mod install;
mod report;
mod startup;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Instant;

use glam::DVec3;
use vx_core::{BudgetMonitor, FileWatcher, JobSystem, Projection, QualityPreset, WorldPos};
use vx_render::{FrameStatus, GpuTimings, RenderSettings, Renderer, SHADER_FILES};
use vx_voxel::{BrushOp, Material};
use vx_worldgen::{AtlasProgress, AtlasReport};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{
    DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent,
};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

use crate::args::GameArgs;
use crate::discovery::{DiscoveryState, Event as DiscoveryEvent};
use crate::waypoints::Waypoints;
use startup::{Startup, spawn_startup};
use vx_engine::args::EngineArgs;
use vx_engine::control::camera::{FlyCamera, MoveInput};
use vx_engine::control::player::{Player, PlayerMode};
use vx_engine::harness::Automation;
use vx_engine::harness::capture::{self, CaptureOutcome};
use vx_engine::harness::flight::Flight;
use vx_engine::harness::peaks::BenchPeaks;
use vx_engine::harness::river_walk::RiverWalk;
use vx_engine::harness::stats::{FrameSamples, FrameSections};
use vx_engine::scene::PlanetScene;
use vx_engine::scene::edits::{
    BRUSH_RADIUS_MAX_VOXELS, BRUSH_RADIUS_MIN_VOXELS, BRUSH_REACH_CHUNKS, apply_brush_along_view,
};
use vx_engine::scene::exposure::Exposure;
use vx_engine::scene::resolution::DynamicResolution;
use vx_engine::scene::rivers::RiverSet;
use vx_engine::scene::shadows::{ShadowBench, Shadows};
use vx_engine::scene::world::STAGE_NAMES;

const FOV_Y_RAD: f32 = std::f32::consts::FRAC_PI_3;
const NEAR_PLANE_M: f32 = 0.05;
/// Pixel scroll deltas (trackpads) per scroll line.
const PIXELS_PER_SCROLL_LINE: f64 = 40.0;
/// Exposure change per key press in stops.
const EXPOSURE_STEP_EV: f32 = 0.5;

pub struct App {
    args: EngineArgs,
    game_args: GameArgs,
    running: Option<Running>,
    exit_code: i32,
}

impl App {
    pub fn new(args: EngineArgs, game_args: GameArgs) -> Self {
        Self {
            args,
            game_args,
            running: None,
            exit_code: 0,
        }
    }

    pub fn exit_code(&self) -> i32 {
        self.exit_code
    }
}

struct Running {
    window: Arc<Window>,
    renderer: Renderer,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    camera: FlyCamera,
    camera_placed: bool,
    player: Player,
    waypoints: Waypoints,
    /// The landmarks sighted and found this session (D70).
    discovery: Option<DiscoveryState>,
    input: MoveInput,
    looking: bool,
    cursor_captured: bool,
    show_hud: bool,
    /// `--landmark-list`: open the list of landmarks of each new world.
    landmark_list_at_start: bool,
    show_overlay: bool,
    fly_clearance: bool,
    world_path: PathBuf,
    system_path: PathBuf,
    shader_dir: PathBuf,
    watcher: Option<FileWatcher>,
    jobs: JobSystem,
    startup_tx: Sender<Result<Startup, String>>,
    startup_rx: Receiver<Result<Startup, String>>,
    /// Progress of the atlas build on the startup thread, for the HUD.
    atlas_progress: Arc<AtlasProgress>,
    atlas_report: Option<AtlasReport>,
    atlas_stats: Option<String>,
    /// The planet with its sky, water and air, once the startup thread has handed it over.
    scene: Option<PlanetScene>,
    /// The empty set [`Running::rivers`] falls back to.
    no_rivers: RiverSet,
    exposure: Exposure,
    start_time_of_day: Option<f64>,
    start_altitude_km: Option<f64>,
    start_pitch_deg: Option<f64>,
    /// `--river-walk`: the river the walk follows, from the startup thread.
    river_walk: Option<RiverWalk>,
    /// `--river-walk`: the last steering heading, refreshed every few frames.
    river_walk_heading: Option<DVec3>,
    world_error: Option<String>,
    shader_error: Option<String>,
    brush: BrushSettings,
    flight: Option<Flight>,
    budget_monitor: BudgetMonitor,
    last_frame: Instant,
    started: Instant,
    /// When the current world was created or, later, its river corridors arrived, for the settle
    /// timeout of automated runs.
    world_since: Option<Instant>,
    frame_index: u64,
    samples: FrameSamples,
    bench_samples: FrameSamples,
    peaks: BenchPeaks,
    sections: FrameSections,
    automation: Automation,
    capture_tx: Sender<CaptureOutcome>,
    capture_rx: Receiver<CaptureOutcome>,
    capture_path: Option<PathBuf>,
    last_capture: Option<String>,
    last_status: FrameStatus,
    /// The GPU timings counted last frame, so a readback served for several frames counts once.
    last_gpu_timings: Option<GpuTimings>,
    /// The sun's shadow cascades between frames (D37).
    shadows: Shadows,
    shadow_bench: ShadowBench,
    /// The preset used when neither `world.ron` nor `--quality` names one (M4.7): High for an
    /// automated run, else the adapter's ([`EngineArgs::fallback_quality`]).
    automatic_quality: QualityPreset,
    /// Dynamic resolution, when `display.dynamic_resolution` is on (M4.7).
    dynamic_resolution: Option<DynamicResolution>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.running.is_some() {
            return;
        }
        match Running::new(event_loop, &self.args, &self.game_args) {
            Ok(running) => self.running = Some(running),
            Err(e) => {
                tracing::error!("startup failed: {e:#}");
                self.exit_code = 1;
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(running) = &mut self.running else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => running.renderer.resize(size.width, size.height),
            WindowEvent::RedrawRequested => {
                if let Some(code) = running.frame(&self.args) {
                    self.exit_code = code;
                    event_loop.exit();
                }
            }
            // Measurement and capture runs ignore input so the camera stays where it was placed.
            _ if self.args.automated() => {}
            event => running.input_event(event_loop, event),
        }
    }

    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if let (Some(running), DeviceEvent::MouseMotion { delta }) = (&mut self.running, event)
            && (running.looking || running.cursor_captured)
            && !self.args.automated()
        {
            running.camera.look(delta.0, delta.1);
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(running) = &self.running {
            running.window.request_redraw();
        }
    }

    /// Drops the window, the GPU surface and egui's clipboard while the event loop still holds
    /// the display connection; dropped after `run_app` returns, the clipboard's thread writes to a
    /// closed Wayland connection and the process dies with a segmentation fault on every quit.
    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        self.running = None;
    }
}

impl Running {
    fn input_event(&mut self, event_loop: &ActiveEventLoop, event: WindowEvent) {
        // egui consumes every Tab for focus navigation, so the waypoint key is read before it.
        if let WindowEvent::KeyboardInput { event: key, .. } = &event
            && key.physical_key == PhysicalKey::Code(KeyCode::Tab)
        {
            if key.state == ElementState::Pressed && !key.repeat {
                self.waypoints.cycle();
            }
            return;
        }
        let response = self.egui_state.on_window_event(&self.window, &event);
        match event {
            WindowEvent::KeyboardInput { event, .. } if !response.consumed => {
                let pressed = event.state == ElementState::Pressed;
                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::Escape if pressed && !event.repeat => {
                            if self.cursor_captured {
                                self.set_cursor_captured(false);
                            } else {
                                event_loop.exit();
                            }
                        }
                        KeyCode::KeyV if pressed && !event.repeat => self.toggle_mode(),
                        KeyCode::KeyN if pressed && !event.repeat => self.drop_waypoint(),
                        KeyCode::Backspace if pressed && !event.repeat => {
                            self.waypoints.remove_active();
                        }
                        KeyCode::KeyH if pressed && !event.repeat => self.show_hud = !self.show_hud,
                        KeyCode::KeyL if pressed && !event.repeat => {
                            if let Some(d) = &mut self.discovery {
                                d.show_list = !d.show_list;
                            }
                        }
                        KeyCode::F3 if pressed && !event.repeat => {
                            self.show_overlay = !self.show_overlay;
                        }
                        KeyCode::F12 if pressed && !event.repeat => self.request_capture(None),
                        KeyCode::KeyB if pressed && !event.repeat => {
                            self.brush.op = match self.brush.op {
                                BrushOp::Dig => BrushOp::Place(Material::ROCK),
                                BrushOp::Place(_) => BrushOp::Dig,
                            };
                        }
                        KeyCode::BracketLeft if pressed => {
                            self.brush.radius_voxels =
                                (self.brush.radius_voxels - 1.0).max(BRUSH_RADIUS_MIN_VOXELS);
                        }
                        KeyCode::BracketRight if pressed => {
                            self.brush.radius_voxels =
                                (self.brush.radius_voxels + 1.0).min(BRUSH_RADIUS_MAX_VOXELS);
                        }
                        KeyCode::Comma if pressed && !event.repeat => {
                            if let Some(scene) = &mut self.scene {
                                scene.sky_mut().step_warp(-1);
                            }
                        }
                        KeyCode::Period if pressed && !event.repeat => {
                            if let Some(scene) = &mut self.scene {
                                scene.sky_mut().step_warp(1);
                            }
                        }
                        KeyCode::Minus if pressed => self.exposure.step(-EXPOSURE_STEP_EV),
                        KeyCode::Equal if pressed => self.exposure.step(EXPOSURE_STEP_EV),
                        _ => self.set_key(code, pressed),
                    }
                }
            }
            WindowEvent::MouseInput {
                button: MouseButton::Right,
                state,
                ..
            } => {
                self.looking = state == ElementState::Pressed && !response.consumed;
            }
            WindowEvent::MouseInput {
                button: MouseButton::Left,
                state: ElementState::Pressed,
                ..
            } if !response.consumed => {
                if self.cursor_captured || self.looking {
                    if let Some(scene) = &mut self.scene {
                        let brush = self.brush;
                        apply_brush_along_view(
                            scene,
                            &self.camera,
                            brush.op,
                            brush.radius_voxels,
                            0.0,
                        );
                    }
                } else {
                    self.set_cursor_captured(true);
                }
            }
            WindowEvent::MouseWheel { delta, .. } if !response.consumed => {
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => f64::from(y),
                    MouseScrollDelta::PixelDelta(p) => p.y / PIXELS_PER_SCROLL_LINE,
                };
                self.camera.scroll(lines);
            }
            WindowEvent::Focused(false) => {
                self.input = MoveInput::default();
                self.looking = false;
                self.set_cursor_captured(false);
            }
            _ => {}
        }
    }

    fn new(
        event_loop: &ActiveEventLoop,
        args: &EngineArgs,
        game_args: &GameArgs,
    ) -> anyhow::Result<Self> {
        let attributes = Window::default_attributes()
            .with_title("Voxel Engine")
            .with_inner_size(PhysicalSize::new(args.width, args.height));
        let window = Arc::new(event_loop.create_window(attributes)?);
        let mut renderer = Renderer::new(
            window.clone(),
            RenderSettings {
                vsync: args.vsync,
                pools: Default::default(),
            },
        )?;
        renderer.set_ao_enabled(!args.no_ao);
        renderer.set_vegetation_enabled(!args.no_vegetation);
        let (automatic_quality, reason) = args.fallback_quality(renderer.info().adapter_kind);
        tracing::info!(
            "quality preset {automatic_quality} unless --quality or world.ron names one: {reason} \
             (the {} adapter {})",
            renderer.info().device_type,
            renderer.info().adapter
        );
        if args.full_res_lighting {
            renderer.force_full_res_lighting();
        }

        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );

        let assets = args.assets_dir.clone();
        let world_path = assets.join("config/world.ron");
        let system_path = assets.join("config/system.ron");
        let shader_dir = assets.join("shaders");
        let mut watched: Vec<PathBuf> = SHADER_FILES.iter().map(|f| shader_dir.join(f)).collect();
        watched.push(world_path.clone());
        watched.push(system_path.clone());
        let watcher = match FileWatcher::new(&watched) {
            Ok(w) => Some(w),
            Err(e) => {
                tracing::warn!("hot reload disabled, file watcher failed: {e}");
                None
            }
        };

        let workers = args
            .workers
            .unwrap_or_else(JobSystem::default_worker_count)
            .max(1);
        let jobs = JobSystem::new(workers, &STAGE_NAMES);
        tracing::info!("job system with {workers} workers");

        let (startup_tx, startup_rx) = channel();
        let atlas_progress = Arc::new(AtlasProgress::default());
        spawn_startup(
            args,
            automatic_quality,
            &world_path,
            &system_path,
            startup_tx.clone(),
            Arc::clone(&atlas_progress),
            renderer.supports_bc(),
        );
        let (capture_tx, capture_rx) = channel();

        let (w, h) = renderer.surface_size();
        let camera = FlyCamera::looking_at(
            WorldPos::body_fixed(DVec3::new(0.0, 20_000.0, 0.0)),
            DVec3::new(100.0, 20_000.0, 0.0),
            Projection {
                fov_y_rad: FOV_Y_RAD,
                aspect: w as f32 / h as f32,
                near_m: NEAR_PLANE_M,
            },
        );

        Ok(Self {
            window,
            renderer,
            egui_ctx,
            egui_state,
            camera,
            camera_placed: false,
            input: MoveInput::default(),
            looking: false,
            world_path,
            system_path,
            shader_dir,
            watcher,
            jobs,
            startup_tx,
            startup_rx,
            atlas_progress,
            atlas_report: None,
            atlas_stats: None,
            scene: None,
            no_rivers: RiverSet::default(),
            exposure: args.exposure(),
            start_time_of_day: args.time_of_day,
            start_altitude_km: args.altitude_km,
            world_error: None,
            shader_error: None,
            brush: BrushSettings {
                op: BrushOp::Dig,
                radius_voxels: args.start_brush_radius_voxels(),
            },
            flight: None,
            budget_monitor: BudgetMonitor::new(),
            last_frame: Instant::now(),
            started: Instant::now(),
            world_since: None,
            frame_index: 0,
            samples: FrameSamples::with_capacity(240),
            bench_samples: FrameSamples::with_capacity(100_000),
            peaks: BenchPeaks::default(),
            sections: FrameSections::default(),
            automation: Automation::WaitingForWorld,
            capture_tx,
            capture_rx,
            capture_path: None,
            last_capture: None,
            last_status: FrameStatus::Presented,
            last_gpu_timings: None,
            shadows: Shadows::new(!args.no_shadows),
            shadow_bench: ShadowBench::default(),
            automatic_quality,
            dynamic_resolution: None,
            start_pitch_deg: args.pitch_deg,
            river_walk: None,
            river_walk_heading: None,
            player: Player::new(
                if args.walk || args.walk_test {
                    PlayerMode::Walk
                } else if args.automated() || args.altitude_km.is_some() {
                    PlayerMode::Fly
                } else {
                    PlayerMode::Walk
                },
                WorldPos::body_fixed(DVec3::ZERO),
            ),
            waypoints: Waypoints::default(),
            discovery: None,
            cursor_captured: false,
            fly_clearance: !args.automated(),
            show_hud: !game_args.no_hud,
            landmark_list_at_start: game_args.landmark_list,
            show_overlay: args.automated() && !args.no_overlay,
        })
    }

    fn set_key(&mut self, code: KeyCode, pressed: bool) {
        let input = &mut self.input;
        match code {
            KeyCode::KeyW => input.forward = pressed,
            KeyCode::KeyS => input.back = pressed,
            KeyCode::KeyA => input.left = pressed,
            KeyCode::KeyD => input.right = pressed,
            KeyCode::Space | KeyCode::KeyE => input.up = pressed,
            KeyCode::KeyQ | KeyCode::KeyC => input.down = pressed,
            KeyCode::ShiftLeft | KeyCode::ShiftRight => input.boost = pressed,
            KeyCode::ControlLeft | KeyCode::ControlRight => input.slow = pressed,
            _ => {}
        }
    }

    /// Locks and hides the cursor (a left click) or frees it (Esc, focus loss).
    fn set_cursor_captured(&mut self, captured: bool) {
        if captured == self.cursor_captured {
            return;
        }
        let mode = if captured {
            CursorGrabMode::Locked
        } else {
            CursorGrabMode::None
        };
        // Locked is what macOS and Wayland support, Confined what Windows and X11 support (D1).
        if let Err(e) = self.window.set_cursor_grab(mode)
            && (!captured
                || self
                    .window
                    .set_cursor_grab(CursorGrabMode::Confined)
                    .is_err())
        {
            tracing::warn!("cursor grab {mode:?} unavailable: {e}");
            return;
        }
        self.window.set_cursor_visible(!captured);
        self.cursor_captured = captured;
    }

    /// Switches between the fly camera and the walker. Leaving flight drops the character from
    /// the eye position; leaving the ground keeps the eye where it is.
    fn toggle_mode(&mut self) {
        if self.flight.is_some() {
            return;
        }
        self.player.mode = match self.player.mode {
            PlayerMode::Fly => {
                self.player.stand_under_eye(self.camera.position.m);
                PlayerMode::Walk
            }
            PlayerMode::Walk => PlayerMode::Fly,
        };
    }

    fn request_capture(&mut self, path: Option<PathBuf>) {
        let path = path.unwrap_or_else(capture::default_path);
        match self.renderer.request_capture() {
            Ok(()) => self.capture_path = Some(path),
            Err(e) => tracing::error!("screenshot unavailable: {e}"),
        }
    }
}

// The game's part: the brush in the player's hand, the waypoints and the discoveries. Its key
// bindings are in `Running::input_event`, its HUD data in `report`.

#[derive(Debug, Clone, Copy)]
struct BrushSettings {
    op: BrushOp,
    radius_voxels: f64,
}

impl Running {
    /// Sighted and found landmarks (D70): found ones become named waypoints. An automated run
    /// starts once the world has settled, so a notice is still showing at its screenshot.
    fn update_discovery(&mut self, args: &EngineArgs) {
        if args.automated() && self.automation == Automation::WaitingForWorld {
            return;
        }
        let (Some(scene), Some(discovery)) = (&self.scene, &mut self.discovery) else {
            return;
        };
        let eye = self.camera.position.m;
        let now_s = self.started.elapsed().as_secs_f64();
        for event in discovery.update(eye, scene.sampler().atlas(), now_s) {
            match event {
                DiscoveryEvent::Found(id) => {
                    let e = &discovery.table().entries()[id as usize];
                    let radius_m = discovery.table().radius_m();
                    tracing::info!("found {} ({}, rank {})", e.name, e.kind.name(), e.rank);
                    self.waypoints.add(
                        e.name.clone(),
                        WorldPos::body_fixed(e.dir * (radius_m + e.top_m())),
                    );
                }
                DiscoveryEvent::Sighted(id) => {
                    let e = &discovery.table().entries()[id as usize];
                    tracing::info!("sighted {} ({}, rank {})", e.name, e.kind.name(), e.rank);
                }
            }
        }
    }

    /// Drops a waypoint at the aimed surface point within the brush reach, or at the feet.
    fn drop_waypoint(&mut self) {
        let Some(scene) = &self.scene else {
            return;
        };
        let reach = BRUSH_REACH_CHUNKS * scene.config().chunk_extent_m();
        let direction = self.camera.forward();
        let at = scene
            .raycast(self.camera.position, direction, reach)
            .unwrap_or(match self.player.mode {
                PlayerMode::Walk => self.player.feet.m,
                PlayerMode::Fly => self.camera.position.m,
            });
        self.waypoints.drop_at(WorldPos::body_fixed(at));
    }
}
