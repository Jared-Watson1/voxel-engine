//! The app: the window, its events and the state every part of a frame shares.

mod frame;
mod install;
pub(crate) mod motion;
mod report;
mod startup;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Instant;

use glam::DVec3;
use vx_core::{
    BudgetMonitor, FileWatcher, FixedStep, JobSystem, Projection, QualityPreset, WorldPos,
};
use vx_render::{FrameStatus, GpuTimings, RenderSettings, Renderer, SHADER_FILES};
use vx_worldgen::{AtlasProgress, AtlasReport};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{
    DeviceEvent, DeviceId, ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent,
};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

use crate::args::EngineArgs;
use crate::control::ViewController;
use crate::control::camera::FlyCamera;
use crate::control::player::{MAX_STEPS_PER_FRAME, Player, PlayerMode, STEP_S};
use crate::game::{Ctx, Game, Handled, InputEvent, Shell};
use crate::harness::Automation;
use crate::harness::capture::{CaptureOutcome, CaptureQueue};
use crate::harness::peaks::BenchPeaks;
use crate::harness::river_walk::RiverWalk;
use crate::harness::stats::{FrameSamples, FrameSections};
use crate::hologram::Hologram;
use crate::scene::PlanetScene;
use crate::scene::exposure::Exposure;
use crate::scene::resolution::DynamicResolution;
use crate::scene::rivers::RiverSet;
use crate::scene::shadows::{ShadowBench, Shadows};
use crate::scene::world::STAGE_NAMES;
use crate::ship::Ships;
use startup::{Startup, spawn_startup};

const FOV_Y_RAD: f32 = std::f32::consts::FRAC_PI_3;
const NEAR_PLANE_M: f32 = 0.05;
/// Pixel scroll deltas (trackpads) per scroll line.
const PIXELS_PER_SCROLL_LINE: f64 = 40.0;

pub struct App<G: Game> {
    args: EngineArgs,
    /// The game's options until [`Game::init`] takes them.
    game_args: G::Args,
    running: Option<(Running, G)>,
    exit_code: i32,
}

impl<G: Game> App<G> {
    pub fn new(args: EngineArgs, game_args: G::Args) -> Self {
        let desc = G::scene(&args, &game_args);
        Self {
            args: EngineArgs {
                scripted: G::scripted(&game_args),
                ..args.with_scene(desc)
            },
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
    /// The egui context of the instruments (D90) and its texture changes not yet drawn.
    panel_ctx: egui::Context,
    panel_textures: egui::TexturesDelta,
    /// The instruments as they were drawn last, until a frame has shown them: the game draws them
    /// again only once they change, and the surface may skip a frame.
    panel_waiting: Option<Vec<egui::ClippedPrimitive>>,
    /// When the instruments were drawn last, in seconds since `started`.
    panel_drawn_s: f64,
    view: ViewController,
    /// The ships, which outlive a rebuilt world.
    ships: Ships,
    hologram: Hologram,
    camera_placed: bool,
    shell: Shell,
    /// What the window's cursor is, which follows `Shell::cursor_captured`.
    cursor_grabbed: bool,
    /// A hook asked to leave the loop.
    quit: bool,
    /// The time spent in hooks since it was last taken, for `FrameSections::game_ms`.
    game_ms: f64,
    /// The clock of the walker's steps and of [`Game::fixed_update`], in real time.
    fixed_step: FixedStep,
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
    captures: CaptureQueue,
    /// The game asked to end its scripted run.
    script_finished: bool,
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

impl<G: Game> ApplicationHandler for App<G> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.running.is_some() {
            return;
        }
        match Running::new(event_loop, &self.args, G::TITLE) {
            Ok(mut running) => {
                let game_args = std::mem::take(&mut self.game_args);
                let game = running.hook(&self.args, |ctx| G::init(ctx, game_args));
                self.running = Some((running, game));
            }
            Err(e) => {
                tracing::error!("startup failed: {e:#}");
                self.exit_code = 1;
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some((running, game)) = &mut self.running else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => running.renderer.resize(size.width, size.height),
            WindowEvent::RedrawRequested => {
                if let Some(code) = running.frame(game, &self.args) {
                    self.exit_code = code;
                    event_loop.exit();
                }
            }
            // Measurement and capture runs ignore input so the camera stays where it was placed.
            _ if self.args.automated() => {}
            event => {
                running.input_event(game, &self.args, event);
                if running.quit {
                    event_loop.exit();
                }
            }
        }
    }

    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if let (
            Some((running, game)),
            DeviceEvent::MouseMotion {
                delta: (dx_px, dy_px),
            },
        ) = (&mut self.running, event)
            && (running.shell.looking || running.shell.cursor_captured)
            && !self.args.automated()
        {
            let look = InputEvent::Look { dx_px, dy_px };
            if running.hook(&self.args, |ctx| game.input(ctx, &look)) == Handled::No {
                running.view.camera.look(dx_px, dy_px);
            }
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some((running, _)) = &self.running {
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
    /// Runs a hook of the game and serves what it asked of the window and the loop.
    fn hook<R>(&mut self, args: &EngineArgs, hook: impl FnOnce(&mut Ctx) -> R) -> R {
        let begin = Instant::now();
        self.shell.now_s = self.started.elapsed().as_secs_f64();
        self.shell.settled = self.automation != Automation::WaitingForWorld;
        self.shell.status = self.startup_status();
        let result = hook(&mut Ctx {
            scene: self.scene.as_mut(),
            view: &mut self.view,
            ships: &mut self.ships,
            hologram: &mut self.hologram,
            renderer: &mut self.renderer,
            jobs: &self.jobs,
            args,
            shell: &mut self.shell,
        });
        self.game_ms += begin.elapsed().as_secs_f64() * 1.0e3;
        self.serve_shell();
        result
    }

    fn serve_shell(&mut self) {
        let asked = self.shell.take_requests();
        self.quit |= asked.quit;
        if asked.capture {
            self.request_capture(None);
        }
        if asked.capture_to.is_some() {
            self.request_capture(asked.capture_to);
        }
        self.script_finished |= asked.finished;
        if asked.exposure_step_ev != 0.0 {
            self.exposure.step(asked.exposure_step_ev);
        }
        self.apply_cursor_capture();
    }

    fn input_event<G: Game>(&mut self, game: &mut G, args: &EngineArgs, event: WindowEvent) {
        // egui consumes every Tab for focus navigation, so the game reads it before egui, which
        // never sees it.
        if let WindowEvent::KeyboardInput { event: key, .. } = &event
            && key.physical_key == PhysicalKey::Code(KeyCode::Tab)
        {
            self.key_event(game, args, key);
            return;
        }
        let response = self.egui_state.on_window_event(&self.window, &event);
        match event {
            WindowEvent::KeyboardInput { event: key, .. } if !response.consumed => {
                self.key_event(game, args, &key);
            }
            WindowEvent::MouseInput { button, state, .. } => {
                let pressed = state == ElementState::Pressed;
                if button == MouseButton::Right {
                    self.shell.looking = pressed && !response.consumed;
                }
                if !response.consumed {
                    let click = InputEvent::Click { button, pressed };
                    self.hook(args, |ctx| game.input(ctx, &click));
                }
            }
            WindowEvent::MouseWheel { delta, .. } if !response.consumed => {
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => f64::from(y),
                    MouseScrollDelta::PixelDelta(p) => p.y / PIXELS_PER_SCROLL_LINE,
                };
                let scroll = InputEvent::Scroll { lines };
                if self.hook(args, |ctx| game.input(ctx, &scroll)) == Handled::No {
                    self.view.camera.scroll(lines);
                }
            }
            WindowEvent::Focused(false) => {
                self.view.release_keys();
                self.shell.looking = false;
                self.shell.cursor_captured = false;
                self.apply_cursor_capture();
                self.hook(args, |ctx| game.input(ctx, &InputEvent::FocusLost));
            }
            _ => {}
        }
    }

    /// Offers a key to the game; one it leaves drives the view.
    fn key_event<G: Game>(&mut self, game: &mut G, args: &EngineArgs, key: &KeyEvent) {
        let PhysicalKey::Code(code) = key.physical_key else {
            return;
        };
        let pressed = key.state == ElementState::Pressed;
        let event = InputEvent::Key {
            code,
            pressed,
            repeat: key.repeat,
        };
        // A repeat holds nothing new. After sitting down it would hold again what was let go.
        if self.hook(args, |ctx| game.input(ctx, &event)) == Handled::No && !key.repeat {
            self.view.set_key(code, pressed);
        }
    }

    fn new(event_loop: &ActiveEventLoop, args: &EngineArgs, title: &str) -> anyhow::Result<Self> {
        let attributes = Window::default_attributes()
            .with_title(title)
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
        let player = Player::new(
            if args.walk || args.walk_test {
                PlayerMode::Walk
            } else if args.automated() || args.altitude_km.is_some() {
                PlayerMode::Fly
            } else {
                PlayerMode::Walk
            },
            WorldPos::body_fixed(DVec3::ZERO),
        );

        Ok(Self {
            window,
            renderer,
            egui_ctx,
            egui_state,
            panel_ctx: egui::Context::default(),
            panel_textures: egui::TexturesDelta::default(),
            panel_waiting: None,
            panel_drawn_s: f64::NEG_INFINITY,
            view: ViewController::new(camera, player, !args.automated()),
            ships: Ships::new(!args.no_ships),
            hologram: Hologram::default(),
            camera_placed: false,
            shell: Shell {
                show_overlay: args.automated() && !args.no_overlay,
                automated: args.automated(),
                ..Default::default()
            },
            cursor_grabbed: false,
            quit: false,
            game_ms: 0.0,
            fixed_step: FixedStep::new(STEP_S, MAX_STEPS_PER_FRAME),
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
            captures: CaptureQueue::default(),
            script_finished: false,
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
        })
    }

    /// Locks and hides the cursor or frees it, as the shell asks. The shell reads the window's
    /// true state again after a grab the window refused.
    fn apply_cursor_capture(&mut self) {
        let captured = self.shell.cursor_captured;
        if captured == self.cursor_grabbed {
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
            self.shell.cursor_captured = self.cursor_grabbed;
            return;
        }
        self.window.set_cursor_visible(!captured);
        self.cursor_grabbed = captured;
    }

    fn request_capture(&mut self, path: Option<PathBuf>) {
        self.captures.push(path);
        self.start_next_capture();
    }

    /// Hands the oldest waiting screenshot to the renderer when it is free.
    fn start_next_capture(&mut self) {
        let renderer = &mut self.renderer;
        self.captures.start_next(|| renderer.request_capture());
    }
}
