use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Instant;

use glam::{DVec3, Vec3};
use vx_core::{
    BudgetMonitor, BudgetUse, Budgets, FileWatcher, JobSystem, PlanetParams, Projection,
    QualityPreset, WorldConfig, WorldPos,
};
use vx_render::{
    EguiFrame, FrameInput, FrameStatus, GpuTimings, MaterialTextures, PlanetView,
    PreparedMaterialTextures, PreparedStarCatalogue, RenderSettings, Renderer, SHADER_FILES,
};
use vx_universe::{StartPlace, SystemConfig};
use vx_voxel::{Brush, BrushOp, BrushShape, DISTANCE_UNITS_PER_VOXEL, Material};
use vx_worldgen::{
    AtlasProgress, AtlasReport, AtlasStage, AtlasStats, PlanetAtlas, PlanetSampler, RiverCorridors,
    RockColumn, material_roughness, material_textures,
};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{
    DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent,
};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

use crate::args::Args;
use crate::camera::{FlyCamera, MoveInput};
use crate::capture::{self, CaptureOutcome};
use crate::discovery::{DiscoveryState, Event as DiscoveryEvent, Seen};
use crate::exposure::{self, Exposure};
use crate::flight::{Descent, EYE_HEIGHT_M, FastFlight, Flight, SurfaceLoop, tangent_axes};
use crate::hud::{self, HudData, HudLandmark, HudWaypoint};
use crate::local_air::LocalAir;
use crate::nav::{self, Waypoints};
use crate::overlay::{self, OverlayData};
use crate::player::{self, Player, PlayerMode};
use crate::resolution::{DynamicResolution, FrameGpuTime, ResolutionState};
use crate::river_walk::RiverWalk;
use crate::rivers::{RIVER_TILE_CELLS, RiverCull, RiverSet};
use crate::shadows::{ShadowBench, Shadows};
use crate::sky::{Sky, clock_text, star_records};
use crate::stats::{FrameSamples, Summary};
use crate::water_looks::WaterLooks;
use crate::world::{STAGE_GENERATE, STAGE_MESH, STAGE_NAMES, StreamView, World};

const FOV_Y_RAD: f32 = std::f32::consts::FRAC_PI_3;
const NEAR_PLANE_M: f32 = 0.05;
/// Seconds of rendering after the world settles before measurements or captures start.
const WARMUP_S: f64 = 2.0;
/// Longest wait for the initial streaming to settle, from the world's creation, before an
/// automated run proceeds anyway.
const SETTLE_TIMEOUT_S: f64 = 60.0;
/// Longest wait for the startup thread (config, material textures, atlas, river tiles) to hand
/// over the world; on a loaded machine the textures alone take tens of seconds.
const STARTUP_TIMEOUT_S: f64 = 600.0;
/// Longest wait for a screenshot's frame; an occluded window (a sleeping display) presents no
/// frame, and the run must still print its BENCH line and exit.
const CAPTURE_TIMEOUT_S: f64 = 15.0;
/// Pixel scroll deltas (trackpads) per scroll line.
const PIXELS_PER_SCROLL_LINE: f64 = 40.0;
/// Edge length of the generated material textures in texels.
const MATERIAL_TEXTURE_SIZE: u32 = 512;
// The terrain shader has a weight varying for material ids 0 to 12 only; a new material needs one
// more there first.
const _: () = assert!(Material::COUNT <= vx_render::TERRAIN_MATERIAL_IDS);
/// Brush radius in voxels at startup; `[` and `]` change it.
const BRUSH_RADIUS_VOXELS: f64 = 3.0;
const BRUSH_RADIUS_MIN_VOXELS: f64 = 1.0;
const BRUSH_RADIUS_MAX_VOXELS: f64 = 16.0;
/// Reach of the brush pick ray in chunk extents.
const BRUSH_REACH_CHUNKS: f64 = 8.0;
/// Frames between scripted brushes in `--edit-test`.
const EDIT_TEST_INTERVAL_FRAMES: u64 = 30;
/// Start position: latitude in degrees, local solar time when none is given (a low morning sun)
/// and the eye height above the terrain.
const START_LATITUDE_DEG: f64 = 25.0;
const START_TIME_OF_DAY: f64 = 0.3;
/// Start pitch below the horizon when `--pitch` is not given.
const START_PITCH_DEG: f64 = -1.7;
/// `--river-walk`: frames between samples of the river function for the heading.
const RIVER_WALK_STEER_FRAMES: u64 = 6;
/// `--river-walk`: pitch of the view along the bank, degrees.
const RIVER_WALK_PITCH_DEG: f64 = -12.0;
/// `--walk-test`: sprint on alternate spans of this length, a jump pulse every few seconds.
const WALK_TEST_SPRINT_SPAN_S: f64 = 5.0;
const WALK_TEST_JUMP_EVERY_S: f64 = 3.0;
const WALK_TEST_JUMP_HOLD_S: f64 = 0.1;
/// Exposure change per key press in stops.
const EXPOSURE_STEP_EV: f32 = 0.5;

pub struct App {
    args: Args,
    running: Option<Running>,
    exit_code: i32,
}

impl App {
    pub fn new(args: Args) -> Self {
        Self {
            args,
            running: None,
            exit_code: 0,
        }
    }

    pub fn exit_code(&self) -> i32 {
        self.exit_code
    }
}

/// The planet's river corridors, built a tile at a time near the camera (D52), and the looks of
/// the water bodies (D57), whose palette the corridor vertices index; made on the startup thread.
type RiverWater = (Arc<RiverCorridors>, Arc<WaterLooks>);

/// The renderer's form of a planet's rock column (M4.8, `rock_tint` in `terrain.wgsl`).
fn rock_palette(column: &RockColumn) -> vx_render::RockPalette {
    vx_render::RockPalette {
        bands: column
            .bands
            .iter()
            .map(|b| (b.colour, b.thickness_m as f32))
            .collect(),
        datum_radius_m: column.datum_radius_m as f32,
        warp_m: column.warp_m as f32,
        warp_wavelength_m: column.warp_wavelength_m as f32,
        warp_axis: column.warp_axis.as_vec3().to_array(),
        edge_m: column.edge_m as f32,
        dip: column.dip as f32,
        dip_axis: column.dip_axis.as_vec3().to_array(),
    }
}

/// The renderer's form of the atlas's provinces and their columns (D67): copies of the
/// province grid and the columns, made on the startup thread (rule 3).
fn rock_provinces(atlas: &PlanetAtlas) -> vx_render::RockProvinces {
    vx_render::RockProvinces {
        cells: atlas.cells_per_face(),
        ids: atlas.province_layers(),
        columns: atlas
            .provinces()
            .iter()
            .map(|p| rock_palette(&p.rock_column))
            .collect(),
        radius_m: atlas.radius_m() as f32,
    }
}

/// Everything loaded off the main thread at startup (D9).
struct Startup {
    config: WorldConfig,
    system: SystemConfig,
    textures: PreparedMaterialTextures,
    /// The seeded star catalogue, bucketed here so the main thread only copies it (D43, rule 3).
    stars: PreparedStarCatalogue,
    /// The planet atlas, loaded from the cache or built on the startup thread (D31).
    atlas: Arc<PlanetAtlas>,
    atlas_report: AtlasReport,
    atlas_stats: AtlasStats,
    /// The provinces the terrain pass colours rock by (D67).
    rock_provinces: vx_render::RockProvinces,
    /// Everything else derived from the atlas is built on the startup thread too, so the world
    /// swap does no heavy work on the main thread (rule 3): the sampler (its constructor walks
    /// every river), the GPU water map, the spawn direction (a ring search when the start is at
    /// sea).
    sampler: Arc<PlanetSampler>,
    water_map: vx_render::WaterLevelMap,
    spawn_dir: DVec3,
    /// The river corridors in the renderer's vertex (D52) with the looks of the water bodies
    /// (D57), built on the startup thread after this result is sent, so the planet appears
    /// without waiting for them (34 s on one thread for the seed 1 planet).
    rivers: Receiver<RiverWater>,
    /// The planet surface map (M4.8 A), loaded or baked on the startup thread after the
    /// corridors; nothing arrives with `--no-surface-map`.
    surface_map: Receiver<vx_render::SurfaceMap>,
    /// `--river-walk`: the river beside the spawn, whose bank `spawn_dir` stands on.
    river_walk: Option<RiverWalk>,
    /// The vegetation's models and scatter rules (D59), and the models packed for the GPU.
    flora: Arc<vx_worldgen::Flora>,
    vegetation_models: vx_render::PreparedVegetationModels,
    /// The planet's landmarks scored, named and ranked (D70).
    discovery: Arc<vx_worldgen::Discovery>,
    load_ms: f64,
}

/// Automation state for `--bench-seconds`, `--flight-km` and `--screenshot`.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Automation {
    WaitingForWorld,
    WarmingUp { since: Instant },
    Measuring { since: Instant },
    Capturing { since: Instant },
    Writing { since: Instant },
    Done,
}

#[derive(Debug, Clone, Copy)]
struct BrushSettings {
    op: BrushOp,
    radius_voxels: f64,
}

/// Main thread time of each part of the last frame, in milliseconds.
#[derive(Debug, Default, Clone, Copy)]
pub struct FrameSections {
    pub polls_ms: f64,
    pub update_ms: f64,
    pub egui_ms: f64,
    pub draw_list_ms: f64,
    pub render_ms: f64,
}

#[derive(Debug, Default, Clone, Copy)]
struct BenchPeaks {
    cpu_ms_max: f64,
    triangles_max: u32,
    visible_max: u32,
    edits: u64,
    /// Sums and maxima of the GPU pass times read back during the measurement.
    gpu_samples: u32,
    gpu_total_ms_sum: f64,
    gpu_terrain_ms_sum: f64,
    gpu_sky_ms_sum: f64,
    gpu_river_depth_ms_sum: f64,
    gpu_vegetation_cull_ms_sum: f64,
    gpu_cull_ms_sum: f64,
    gpu_shadow_ms_sum: f64,
    gpu_ao_ms_sum: f64,
    gpu_post_ms_sum: f64,
    gpu_lighting_ms_sum: f64,
    gpu_ambient_ms_sum: f64,
    gpu_sky_and_post_ms_sum: f64,
    gpu_total_ms_max: f64,
    gpu_sky_ms_max: f64,
    gpu_river_depth_ms_max: f64,
    gpu_sky_and_post_ms_max: f64,
    /// Frames over `LONG_FRAME_MS` during the measurement, and where the longest one went.
    long_frames: u32,
    long_frame_cpu_ms_sum: f64,
    long_frame_acquire_ms_sum: f64,
    /// GPU frames over the frame budget during the measurement, with the longest pass of each.
    gpu_spikes: u32,
    gpu_spike_logs: u32,
    /// `--walk-test`: where the walk started, frames on and off the ground, and how far the
    /// feet ever sank into the field.
    walk_start_m: Option<DVec3>,
    walk_frames: u32,
    walk_grounded_frames: u32,
    walk_penetration_m_max: f64,
    /// The render scale summed over the measured frames, and how often dynamic resolution
    /// changed it (M4.7).
    render_scale_sum: f64,
    render_scale_frames: u32,
    render_scale_changes: u32,
    /// River pixels per frame read back from the lighting pass (M4.8 W).
    river_coverage: crate::river_coverage::RiverCoverageTrack,
    /// Streaming measures (M4.8 S): frames over `Budgets::FRAME_MS`, the queued jobs and uploads
    /// summed over the measured frames with their peaks, the coverage share summed and its peak,
    /// and the samples taken.
    stream: StreamPeaks,
}

#[derive(Debug, Default, Clone, Copy)]
struct StreamPeaks {
    frames_over_target: u32,
    samples: u32,
    jobs_queued_sum: f64,
    jobs_queued_max: usize,
    uploads_queued_sum: f64,
    uploads_queued_max: usize,
    coarse_share_sum: f64,
    coarse_share_max: f64,
    coarse_leaves_max: usize,
    speed_sum: f64,
    /// Main thread milliseconds of the octree's update and of the whole world update, summed.
    lod_ms_sum: f64,
    world_ms_sum: f64,
    fading_max: usize,
    ghosts_max: usize,
}

/// At most this many GPU spikes are logged with their pass breakdown per run.
const GPU_SPIKE_LOG_LIMIT: u32 = 24;

/// A measured frame this long is logged with its sections, so a rare stall names its cause
/// instead of hiding in the maximum.
const LONG_FRAME_MS: f64 = 2.0 * Budgets::FRAME_MS;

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
    show_overlay: bool,
    fly_clearance: bool,
    world_path: PathBuf,
    system_path: PathBuf,
    shader_dir: PathBuf,
    watcher: Option<FileWatcher>,
    jobs: JobSystem,
    startup_tx: Sender<Result<Startup, String>>,
    startup_rx: Receiver<Result<Startup, String>>,
    /// The river corridors and water looks of the current world while the startup thread still
    /// builds them.
    pending_rivers: Option<Receiver<RiverWater>>,
    /// The surface map until it arrives from the startup thread (M4.8 A).
    pending_surface_map: Option<Receiver<vx_render::SurfaceMap>>,
    /// Progress of the atlas build on the startup thread, for the HUD.
    atlas_progress: Arc<AtlasProgress>,
    atlas_report: Option<AtlasReport>,
    atlas_stats: Option<String>,
    rivers: RiverSet,
    world: Option<World>,
    sky: Option<Sky>,
    exposure: Exposure,
    /// The local air at the camera (D60).
    air: LocalAir,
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
    /// automated run, else the adapter's ([`Args::fallback_quality`]).
    automatic_quality: QualityPreset,
    /// Dynamic resolution, when `display.dynamic_resolution` is on (M4.7).
    dynamic_resolution: Option<DynamicResolution>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.running.is_some() {
            return;
        }
        match Running::new(event_loop, &self.args) {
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
                            if let Some(sky) = &mut self.sky {
                                sky.step_warp(-1);
                            }
                        }
                        KeyCode::Period if pressed && !event.repeat => {
                            if let Some(sky) = &mut self.sky {
                                sky.step_warp(1);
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
                    let op = self.brush.op;
                    self.apply_brush_along_view(op, 0.0);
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

    fn new(event_loop: &ActiveEventLoop, args: &Args) -> anyhow::Result<Self> {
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
            pending_rivers: None,
            pending_surface_map: None,
            atlas_progress,
            atlas_report: None,
            atlas_stats: None,
            rivers: RiverSet::default(),
            world: None,
            sky: None,
            exposure: Exposure::from_args(args),
            air: LocalAir::new(args.weather),
            start_time_of_day: args.time_of_day,
            start_altitude_km: args.altitude_km,
            world_error: None,
            shader_error: None,
            brush: BrushSettings {
                op: BrushOp::Dig,
                radius_voxels: args
                    .brush_radius_voxels
                    .unwrap_or(BRUSH_RADIUS_VOXELS)
                    .clamp(BRUSH_RADIUS_MIN_VOXELS, BRUSH_RADIUS_MAX_VOXELS),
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
            show_hud: !args.no_hud,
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

    /// Sighted and found landmarks (D70): found ones become named waypoints. An automated run
    /// starts once the world has settled, so a notice is still showing at its screenshot.
    fn update_discovery(&mut self, args: &Args) {
        if args.automated() && self.automation == Automation::WaitingForWorld {
            return;
        }
        let (Some(world), Some(discovery)) = (&self.world, &mut self.discovery) else {
            return;
        };
        let eye = self.camera.position.m;
        let now_s = self.started.elapsed().as_secs_f64();
        for event in discovery.update(eye, world.sampler().atlas(), now_s) {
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
        let Some(world) = &self.world else {
            return;
        };
        let reach = BRUSH_REACH_CHUNKS * world.config().chunk_extent_m();
        let direction = self.camera.forward();
        let at = world
            .raycast(self.camera.position, direction, reach)
            .unwrap_or(match self.player.mode {
                PlayerMode::Walk => self.player.feet.m,
                PlayerMode::Fly => self.camera.position.m,
            });
        self.waypoints.drop_at(WorldPos::body_fixed(at));
    }

    fn request_capture(&mut self, path: Option<PathBuf>) {
        let path = path.unwrap_or_else(capture::default_path);
        match self.renderer.request_capture() {
            Ok(()) => self.capture_path = Some(path),
            Err(e) => tracing::error!("screenshot unavailable: {e}"),
        }
    }

    /// Picks the surface along the view direction and applies the brush there. A dig is centred
    /// on the hit; a place is pulled back by half a radius so the blob sits on the surface.
    /// `side_offset_radii` shifts the centre along the camera's right axis in brush radii.
    fn apply_brush_along_view(&mut self, op: BrushOp, side_offset_radii: f64) -> usize {
        let Some(world) = &mut self.world else {
            return 0;
        };
        let config = *world.config();
        let direction = self.camera.orientation() * DVec3::NEG_Z;
        let right = self.camera.orientation() * DVec3::X;
        let reach = BRUSH_REACH_CHUNKS * config.chunk_extent_m();
        let Some(hit) = world.raycast(self.camera.position, direction, reach) else {
            return 0;
        };
        let radius_m = self.brush.radius_voxels * config.voxel_size_m;
        let centre = match op {
            BrushOp::Dig => hit,
            BrushOp::Place(_) => hit - direction * (0.5 * radius_m),
        } + right * (side_offset_radii * radius_m);
        let brush = Brush {
            shape: BrushShape::Sphere {
                centre: WorldPos::body_fixed(centre),
                radius_m,
            },
            op,
        };
        world.apply_brush(&brush)
    }

    /// Runs one frame. Returns an exit code when automation has finished.
    fn frame(&mut self, args: &Args) -> Option<i32> {
        profiling::scope!("frame");
        let frame_start = Instant::now();
        let dt_s = (frame_start - self.last_frame).as_secs_f64();
        self.last_frame = frame_start;
        self.frame_index += 1;

        let ms_since = |t: Instant| t.elapsed().as_secs_f64() * 1.0e3;
        self.poll_files(args);
        self.poll_startup(args);
        let mut sections = FrameSections {
            polls_ms: ms_since(frame_start),
            ..Default::default()
        };

        // The sphere the terrain never dips below, for the terrain and river horizon tests.
        let occluder_radius_m = self
            .world
            .as_ref()
            .map_or(0.0, |world| world.sampler().shell_m().0);
        let update_start = Instant::now();
        {
            profiling::scope!("update");
            let (w, h) = self.renderer.surface_size();
            self.camera.projection.aspect = w as f32 / h as f32;
            if let Some(sky) = &mut self.sky {
                sky.advance(dt_s);
            }
            self.scripted_walk(args);
            self.update_camera(dt_s);
            self.record_walk(args);
            if let Some(world) = &mut self.world {
                let rebases_before = world.stats().rebases;
                let view = StreamView::new(
                    self.camera.forward(),
                    f64::from(self.camera.projection.fov_y_rad),
                    f64::from(self.camera.projection.aspect),
                );
                world.update(self.camera.position, view, &mut self.renderer);
                let rebased = world.stats().rebases != rebases_before;
                let cull = RiverCull::new(
                    self.camera.position.m,
                    self.camera.view_proj(),
                    occluder_radius_m,
                );
                self.rivers
                    .update(&cull, world.origin(), rebased, &mut self.renderer);
            }
            if let (Some(world), Some(sky)) = (&self.world, &self.sky) {
                let air = self.air.update(world, sky, self.camera.position.m, dt_s);
                self.renderer.set_air(&air);
            }
            self.scripted_edit(args);
            self.update_discovery(args);
        }
        sections.update_ms = ms_since(update_start);

        let egui_start = Instant::now();
        let raw_input = self.egui_state.take_egui_input(&self.window);
        let overlay_data = self.show_overlay.then(|| self.overlay_data(args));
        let hud_data = self.show_hud.then(|| self.hud_data());
        let full_output = {
            profiling::scope!("egui");
            self.egui_ctx.run_pass(raw_input, |ctx| {
                if let Some(d) = &hud_data {
                    hud::draw(ctx, d);
                }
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
        sections.egui_ms = ms_since(egui_start);

        let draw_list_start = Instant::now();
        let camera_m = self.camera.position.m;
        let (camera_offset_m, planet) = match &self.world {
            Some(world) => (
                (camera_m - world.origin()).as_vec3(),
                PlanetView {
                    centre_m: (-camera_m).as_vec3(),
                    radius_m: world.planet().radius_m() as f32,
                    occluder_radius_m: occluder_radius_m as f32,
                },
            ),
            None => (Vec3::ZERO, PlanetView::default()),
        };
        let sun = self
            .sky
            .as_ref()
            .map_or_else(vx_render::SunLight::default, Sky::sun_light);
        let moon = self.sky.as_ref().and_then(|sky| sky.moon_light(camera_m));
        let night = self
            .sky
            .as_ref()
            .map_or_else(vx_render::NightView::default, Sky::night_view);
        let shadow = self.shadows.frame_view(
            &mut self.renderer,
            self.world.as_ref(),
            self.sky.as_ref(),
            &self.camera,
        );
        sections.draw_list_ms = ms_since(draw_list_start);
        let render_start = Instant::now();
        let rendered = {
            profiling::scope!("render");
            self.renderer.render(FrameInput {
                view_proj: self.camera.view_proj(),
                camera_offset_m,
                planet,
                sun,
                moon,
                water: vx_render::WaterView {
                    enabled: self.world.is_some() && !args.no_water,
                    // Wrapped in f64 to the wave pattern's own period, so the f32 stays exact
                    // and the pattern never jumps.
                    time_s: self.sky.as_ref().map_or(0.0, |s| {
                        s.time_s().rem_euclid(vx_render::WATER_TIME_PERIOD_S) as f32
                    }),
                    camera_altitude_m: self
                        .world
                        .as_ref()
                        .map(|w| camera_m.length() - w.planet().radius_m()),
                    carve_fade: self.world.as_ref().map(|w| {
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
                                .world
                                .as_ref()
                                .map_or(0.0, |w| w.altitude_m(self.camera.position.m));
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
            let path = self
                .capture_path
                .take()
                .unwrap_or_else(capture::default_path);
            capture::spawn_write(image, path, self.capture_tx.clone());
        }
        let exit = self.poll_captures_and_automation(args);
        profiling::finish_frame!();
        exit
    }

    /// Names where a long frame went: the sections of this frame's CPU work, the wait for the
    /// swapchain image, and what the world did (uploads, octree, rebase, jobs finished).
    fn log_long_frame(&self, frame_ms: f64, cpu_ms: f64, acquire_ms: f64) {
        let s = &self.sections;
        let world = self.world.as_ref().map(World::stats);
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

    fn update_camera(&mut self, dt_s: f64) {
        let measuring = matches!(self.automation, Automation::Measuring { .. });
        let Some(world) = &self.world else {
            return;
        };
        if let Some(flight) = &mut self.flight {
            // The flight holds its start pose until measuring begins, so streaming settles there.
            let sampler = world.sampler();
            let (position, target) = flight.advance(if measuring { dt_s } else { 0.0 }, |dir| {
                sampler.height_m(dir)
            });
            let speed_scale = self.camera.speed_scale;
            self.camera = FlyCamera::looking_at(position, target, self.camera.projection);
            self.camera.speed_scale = speed_scale;
        } else {
            let field = |p: DVec3| world.distance_m_at(p);
            match self.player.mode {
                PlayerMode::Walk => {
                    profiling::scope!("player");
                    let g = world.planet().surface_gravity_m_s2;
                    self.player
                        .advance(self.input, self.camera.forward(), dt_s, g, &field);
                    self.camera.position.m = self.player.eye_m();
                    let altitude = world.altitude_m(self.camera.position.m);
                    self.camera.stop();
                    self.camera.update(MoveInput::default(), dt_s, altitude);
                    self.camera.speed_m_s = self.player.speed_m_s();
                }
                PlayerMode::Fly => {
                    let altitude = world.altitude_m(self.camera.position.m);
                    self.camera.update(self.input, dt_s, altitude);
                    // Automated runs keep the M2 start pose for comparable numbers and captures.
                    if self.fly_clearance {
                        let before = self.camera.position.m;
                        let cleared = player::keep_clear(before, player::FLY_CLEARANCE_M, &field);
                        if cleared != before {
                            self.camera.cancel_velocity_against(cleared - before);
                        }
                        self.camera.position.m = cleared;
                    }
                }
            }
        }
    }

    fn hud_data(&self) -> HudData {
        let camera_m = self.camera.position.m;
        let (w, h) = self.renderer.surface_size();
        let view_proj = self.camera.view_proj();
        let radius_m = self.world.as_ref().map_or(0.0, |w| w.planet().radius_m());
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
        HudData {
            mode: self.player.mode.name(),
            grounded: self.player.grounded,
            heading_deg: nav::heading_deg(camera_m, self.camera.forward()),
            speed_m_s: self.camera.speed_m_s,
            speed_scale: self.camera.speed_scale,
            altitude_m: self.world.as_ref().map_or(0.0, |w| {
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
            time_text: self
                .sky
                .as_ref()
                .map_or_else(String::new, |s| clock_text(s.local_time(camera_m))),
            warp: self.sky.as_ref().map_or(1.0, Sky::warp),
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
                    hud::distance_text(distance(top))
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

    /// What the startup thread is doing while there is no world yet.
    fn startup_status(&self) -> Option<String> {
        if self.world.is_some() {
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

    /// `--walk-test`: walk forward along the view, sprinting on alternate spans and jumping
    /// every few seconds, so the walker meets real terrain and chunk borders during a measurement.
    fn scripted_walk(&mut self, args: &Args) {
        let Automation::Measuring { since } = self.automation else {
            return;
        };
        if !args.walk_test || self.player.mode != PlayerMode::Walk {
            return;
        }
        let t = since.elapsed().as_secs_f64();
        self.steer_river_walk();
        self.input = MoveInput {
            forward: true,
            boost: (t / WALK_TEST_SPRINT_SPAN_S).floor().rem_euclid(2.0) == 1.0,
            up: t.rem_euclid(WALK_TEST_JUMP_EVERY_S) < WALK_TEST_JUMP_HOLD_S,
            ..Default::default()
        };
    }

    /// `--river-walk`: turns the view along the river, downstream along the bank, a little down
    /// so the water stays in the frame. The river function is sampled every few frames.
    fn steer_river_walk(&mut self) {
        let (Some(walk), Some(world)) = (&mut self.river_walk, &self.world) else {
            return;
        };
        let feet = self.player.feet.m.normalize_or_zero();
        if self.river_walk_heading.is_none()
            || self.frame_index.is_multiple_of(RIVER_WALK_STEER_FRAMES)
        {
            self.river_walk_heading = walk.steer(world.sampler(), feet);
        }
        if let Some(heading) = self.river_walk_heading {
            let pitch = RIVER_WALK_PITCH_DEG.to_radians();
            self.camera.face(heading * pitch.cos() + feet * pitch.sin());
        }
    }

    fn record_walk(&mut self, args: &Args) {
        if !args.walk_test || !matches!(self.automation, Automation::Measuring { .. }) {
            return;
        }
        let Some(world) = &self.world else {
            return;
        };
        let feet = self.player.feet.m;
        if self.frame_index.is_multiple_of(300) {
            tracing::info!(
                "walk test: feet {:.1} {:.1} {:.1}, speed {:.2} m/s, grounded {}, clearance {:.2} m",
                feet.x,
                feet.y,
                feet.z,
                self.player.speed_m_s(),
                self.player.grounded,
                world.distance_m_at(feet) - player::BODY_RADIUS_M
            );
        }
        let p = &mut self.peaks;
        p.walk_start_m.get_or_insert(feet);
        p.walk_frames += 1;
        p.walk_grounded_frames += u32::from(self.player.grounded);
        let penetration_m = player::BODY_RADIUS_M - world.distance_m_at(feet);
        p.walk_penetration_m_max = p.walk_penetration_m_max.max(penetration_m);
    }

    fn scripted_edit(&mut self, args: &Args) {
        if !args.edit_test
            || !matches!(self.automation, Automation::Measuring { .. })
            || !self.frame_index.is_multiple_of(EDIT_TEST_INTERVAL_FRAMES)
        {
            return;
        }
        // Three digs deepen a crater, then one place builds a rock pile two radii to the right.
        let (op, side) = if (self.frame_index / EDIT_TEST_INTERVAL_FRAMES).is_multiple_of(4) {
            (BrushOp::Place(Material::ROCK), 2.0)
        } else {
            (BrushOp::Dig, 0.0)
        };
        if self.apply_brush_along_view(op, side) > 0 {
            self.peaks.edits += 1;
        }
    }

    fn budget_uses(&self, cpu_ms: f64) -> Vec<BudgetUse> {
        let mut uses = vec![
            BudgetUse::ms("frame", self.samples.mean_frame_ms(), Budgets::FRAME_MS),
            BudgetUse::ms("main thread", cpu_ms, Budgets::MAIN_THREAD_MS),
        ];
        if let Some(world) = &self.world {
            let s = world.stats();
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

    fn poll_files(&mut self, args: &Args) {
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

    fn poll_startup(&mut self, args: &Args) {
        if let Some(rx) = &self.pending_surface_map {
            match rx.try_recv() {
                Ok(map) => {
                    self.renderer.set_surface_map(&map);
                    self.pending_surface_map = None;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    tracing::error!("the surface map was not built");
                    self.pending_surface_map = None;
                }
            }
        }
        if let Some(rx) = &self.pending_rivers {
            match rx.try_recv() {
                Ok((corridors, looks)) => {
                    looks.install(&mut self.renderer);
                    self.rivers = RiverSet::from_corridors(corridors, looks, self.jobs.clone());
                    self.pending_rivers = None;
                    self.world_since = Some(Instant::now());
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    tracing::error!("the river corridors were not indexed");
                    self.pending_rivers = None;
                }
            }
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
                        && let Some(sky) = &mut self.sky
                    {
                        sky.set_warp(warp);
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
    fn apply_display(&mut self, config: &WorldConfig, args: &Args) {
        let display = config.display;
        self.renderer
            .set_upscale_sharpness(display.upscale_sharpness);
        self.renderer
            .set_ao_enabled(!args.no_ao && config.lighting.ambient_occlusion);
        let unchanged = self
            .world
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

    fn replace_world(&mut self, startup: Startup, args: &Args) {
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
        // The star system can change on its own (a hot edit of the orbit or the moon); the new
        // sky keeps the running clock and warp so the sun does not jump.
        if self.sky.as_ref().is_none_or(|s| *s.config() != system) {
            let previous = self.sky.as_ref().map(|s| (s.time_s(), s.warp()));
            let mut sky = Sky::new(system);
            if let Some((time_s, warp)) = previous {
                sky.set_time_s(time_s);
                sky.set_warp(warp);
            }
            self.sky = Some(sky);
        }
        self.renderer
            .set_vegetation_params(&crate::vegetation::params(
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
                &planet.flora,
            ));
        self.apply_display(&config, args);
        if let Some(mut old) = self.world.take() {
            if old.config_matches(&config) && old.planet_matches(&planet) {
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
                old.set_look(config.lighting, planet.atmosphere);
                old.set_display(config.quality, config.display);
                self.world = Some(old);
                return;
            }
            old.release(&mut self.renderer);
            self.rivers.release(&mut self.renderer);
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
        let mut world = World::new(config, sampler, self.jobs.clone(), self.camera.position.m);
        world.set_flora(flora);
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
            self.place_camera(&mut world, spawn_dir, heading_deg);
        }
        self.air.reset();
        self.rivers = RiverSet::default();
        self.pending_rivers = Some(rivers);
        self.pending_surface_map = (!args.no_surface_map).then_some(surface_map);
        self.river_walk = river_walk;
        let mut state = DiscoveryState::new(discovery);
        state.show_list = args.landmark_list;
        self.discovery = Some(state);
        self.world = Some(world);
        self.world_since = Some(Instant::now());
        self.world_error = None;
    }

    /// Stands on the surface at `dir` (from [`spawn_direction`]), at the requested local time,
    /// facing `heading_deg`, or the sun along the horizon (in the morning, the sunrise).
    fn place_camera(&mut self, world: &mut World, dir: DVec3, heading_deg: Option<f64>) {
        if let Some(sky) = &mut self.sky {
            let time_of_day = self.start_time_of_day.unwrap_or(START_TIME_OF_DAY);
            sky.set_local_time(dir, time_of_day);
        }
        let radius = world.planet().radius_m();
        let ground = radius + world.sampler().height_m(dir);
        let sun = self
            .sky
            .as_ref()
            .map_or(tangent_axes(dir).0, |s| s.snapshot().sun_direction);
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
        world.set_origin(eye);
        self.camera_placed = true;
        self.player.stand_under_eye(eye);
        if self.waypoints.is_empty() {
            self.waypoints
                .add("Start", WorldPos::body_fixed(dir * ground));
        }
    }

    fn overlay_data(&self, args: &Args) -> OverlayData {
        let info = self.renderer.info();
        let (w, h) = self.renderer.surface_size();
        let config = self.world.as_ref().map(|w| *w.config());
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
        OverlayData {
            frame_ms: self.samples.mean_frame_ms(),
            cpu_ms: self.samples.mean_cpu_ms(),
            cpu_ms_max,
            sections: self.sections,
            camera_m: self.camera.position.m,
            speed_m_s: self.camera.speed_m_s,
            altitude_m: self
                .world
                .as_ref()
                .map_or(0.0, |w| w.altitude_m(self.camera.position.m)),
            voxel_size_m: config.map(|c| c.voxel_size_m),
            lod: config.map(|c| (c.lod_levels, c.lod_radius_chunks)),
            planet_radius_km: self.world.as_ref().map(|w| w.planet().radius_km),
            planet: self.world.as_ref().map(|w| {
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
            time: self.sky.as_ref().map_or_else(String::new, |sky| {
                format!(
                    "{} local, warp {}x, t = {:.0} s",
                    clock_text(sky.local_time(self.camera.position.m)),
                    sky.warp(),
                    sky.time_s()
                )
            }),
            exposure: self.exposure.label(self.renderer.exposure_readout()),
            air: self.world.as_ref().and_then(|w| self.air.label(w)),
            gpu_timings: self.renderer.gpu_timings(),
            workers: self.jobs.worker_count(),
            world: self.world.as_ref().map(|w| w.stats().clone()),
            pool: Some(self.renderer.pool_stats()),
            gpu_memory: Some(self.renderer.gpu_memory()),
            cull: self.renderer.cull_stats(),
            budgets: self.budget_uses(self.samples.mean_cpu_ms()),
            atlas: self.atlas_stats.clone(),
            vegetation: Some({
                let v = self.renderer.vegetation_stats();
                let w = self.world.as_ref().map(|w| w.stats());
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
                self.rivers.resident_count(),
                self.rivers.tile_count(),
                self.rivers.visible_count(),
                self.rivers.vertex_count(),
                if self.rivers.upload_failures() > 0 {
                    format!(", {} uploads refused", self.rivers.upload_failures())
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
            profiler: crate::profiler::status(),
        }
    }

    fn poll_captures_and_automation(&mut self, args: &Args) -> Option<i32> {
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
            if matches!(self.automation, Automation::Writing { .. }) {
                self.automation = Automation::Done;
            }
        }

        if !args.automated() {
            return None;
        }
        match self.automation {
            // An automated run without a world would wait out the settle timeout and then
            // measure or capture an empty planet: fail at once instead.
            Automation::WaitingForWorld if self.world.is_none() && self.world_error.is_some() => {
                tracing::error!("automated run aborted: the world failed to start");
                Some(1)
            }
            Automation::WaitingForWorld => {
                let settled = self.world.as_ref().is_some_and(World::is_settled)
                    && self.pending_rivers.is_none()
                    && self.pending_surface_map.is_none()
                    && self.rivers.is_complete();
                // The corridors follow the world on the startup thread (over a minute under load),
                // so the settle timeout counts once they are in.
                let timed_out = match self.world_since {
                    Some(since) if self.pending_rivers.is_none() => {
                        since.elapsed().as_secs_f64() > SETTLE_TIMEOUT_S
                    }
                    _ => self.started.elapsed().as_secs_f64() > STARTUP_TIMEOUT_S,
                };
                if settled || timed_out {
                    if timed_out {
                        tracing::warn!("initial streaming did not settle; measuring anyway");
                    }
                    tracing::info!(
                        "world settled after {:.1} s; warming up",
                        self.started.elapsed().as_secs_f64()
                    );
                    self.automation = Automation::WarmingUp {
                        since: Instant::now(),
                    };
                }
                None
            }
            Automation::WarmingUp { since } => {
                // An automatic exposure (`--auto-exposure`) also waits for its adaptation.
                let waited_s = since.elapsed().as_secs_f64();
                let readout = self.renderer.exposure_readout();
                let exposed = self.exposure.settled(readout)
                    || waited_s >= WARMUP_S + exposure::SETTLE_TIMEOUT_S;
                if waited_s >= WARMUP_S && exposed {
                    tracing::info!(
                        "{} after {waited_s:.1} s of warm up",
                        self.exposure.label(readout)
                    );
                    self.automation = if args.bench_seconds.is_some() || self.flight.is_some() {
                        self.bench_samples.clear();
                        self.peaks = BenchPeaks::default();
                        if let Some(world) = &mut self.world {
                            world.reset_peaks();
                        }
                        Automation::Measuring {
                            since: Instant::now(),
                        }
                    } else {
                        Automation::Capturing {
                            since: Instant::now(),
                        }
                    };
                }
                None
            }
            Automation::Measuring { since } => {
                let elapsed = since.elapsed().as_secs_f64();
                let time_up = args.bench_seconds.is_some_and(|s| elapsed >= s);
                let flight_done = self.flight.as_ref().is_some_and(Flight::done);
                if time_up || flight_done {
                    self.report_bench(args);
                    self.automation = Automation::Capturing {
                        since: Instant::now(),
                    };
                }
                None
            }
            Automation::Capturing { since } => {
                if let Some(path) = &args.screenshot {
                    self.request_capture(Some(path.clone()));
                    self.automation = Automation::Writing { since };
                    None
                } else {
                    self.automation = Automation::Done;
                    Some(0)
                }
            }
            Automation::Writing { since } => {
                if since.elapsed().as_secs_f64() > CAPTURE_TIMEOUT_S {
                    tracing::error!(
                        "no frame presented in {CAPTURE_TIMEOUT_S} s (window occluded, display \
                         asleep?); exiting without the screenshot"
                    );
                    self.automation = Automation::Done;
                    return Some(1);
                }
                None
            }
            Automation::Done => Some(0),
        }
    }

    /// Adds one measured frame to the streaming measures (M4.8 S).
    fn record_stream(&mut self, frame_ms: f64) {
        let p = &mut self.peaks.stream;
        if frame_ms > Budgets::FRAME_MS {
            p.frames_over_target += 1;
        }
        let Some(world) = &self.world else {
            return;
        };
        let s = world.stats();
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

    /// The BENCH-STREAM line (M4.8 S): how well streaming kept up with the camera.
    fn report_stream(&self, args: &Args, frames: usize) {
        let p = &self.peaks.stream;
        let n = f64::from(p.samples.max(1));
        let stats = self.world.as_ref().map(|w| w.stats().clone());
        let generate = self.jobs.stats(STAGE_GENERATE);
        let mesh = self.jobs.stats(STAGE_MESH);
        println!(
            "BENCH-STREAM flight_fast={} fast_speed_m_s={} fast_height_m={} fast_seconds={} \
             frames={} frames_over_target={} frames_over_target_pct={:.2} speed_m_s_mean={:.1} \
             coarse_share_mean={:.4} coarse_share_max={:.4} coarse_leaves_max={} \
             coverage_range_m={} view_commits={} pops={} view_commit_range_m={} \
             jobs_queued_mean={:.1} jobs_queued_max={} uploads_queued_mean={:.1} \
             uploads_queued_max={} generate_queued_end={} mesh_queued_end={} \
             generate_cancelled={} mesh_cancelled={} reranked={} lod_lead_s={} lod_fade_s={} \
             lod_ms_mean={:.3} world_update_ms_mean={:.3} fading_max={} ghosts_max={}",
            args.flight_fast,
            args.fast_speed_m_s,
            args.fast_height_m,
            args.fast_seconds,
            frames,
            p.frames_over_target,
            100.0 * f64::from(p.frames_over_target) / frames.max(1) as f64,
            p.speed_sum / n,
            p.coarse_share_sum / n,
            p.coarse_share_max,
            p.coarse_leaves_max,
            crate::world::COVERAGE_RANGE_M,
            stats.as_ref().map_or(0, |s| s.view_commits),
            stats.as_ref().map_or(0, |s| s.pops),
            crate::world::VIEW_COMMIT_RANGE_M,
            p.jobs_queued_sum / n,
            p.jobs_queued_max,
            p.uploads_queued_sum / n,
            p.uploads_queued_max,
            generate.queued,
            mesh.queued,
            generate.cancelled,
            mesh.cancelled,
            stats.as_ref().map_or(0, |s| s.reranked_total),
            self.world.as_ref().map_or(0.0, |w| w.config().lod_lead_s),
            self.world.as_ref().map_or(0.0, |w| w.config().lod_fade_s),
            p.lod_ms_sum / n,
            p.world_ms_sum / n,
            p.fading_max,
            p.ghosts_max,
        );
    }

    fn report_bench(&self, args: &Args) {
        let Some(summary) = Summary::from_samples(&self.bench_samples) else {
            tracing::error!("benchmark collected no frames");
            return;
        };
        let (w, h) = self.renderer.surface_size();
        let info = self.renderer.info();
        let config = self.world.as_ref().map(|w| *w.config());
        let stats = self.world.as_ref().map(|w| w.stats().clone());
        let pool = self.renderer.pool_stats();
        let memory = self.renderer.gpu_memory();
        let cull = self.renderer.cull_stats().unwrap_or_default();
        let generate = self.jobs.stats(STAGE_GENERATE);
        let mesh = self.jobs.stats(STAGE_MESH);
        let planet = self.world.as_ref().map(|w| *w.planet());
        let drawn = stats.as_ref().map_or_else(String::new, |s| {
            s.lod
                .drawn_per_level
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join("/")
        });
        let gpu_mean = |sum: f64| sum / f64::from(self.peaks.gpu_samples.max(1));
        let line = format!(
            "BENCH voxel_size_m={} radius_km={} lod_levels={} lod_radius_chunks={} seed={} \
             resolution={}x{} present_mode={} adapter=\"{}\" workers={} descent={} \
             descent_top_km={} flight_km={} flight_speed_m_s={} edit_test={} edits={} frames={} \
             seconds={:.1} frame_ms_mean={:.3} frame_ms_p50={:.3} frame_ms_p99={:.3} \
             frame_ms_max={:.3} fps={:.1} cpu_ms_mean={:.3} cpu_ms_max={:.3} \
             triangles_visible={} triangles_visible_max={} chunks_visible={} chunks_visible_max={} \
             nodes={} meshes_resident={} drawn_per_level={} voxel_mb={:.1} voxel_mb_peak={:.1} \
             gpu_vertex_mb={:.1} gpu_index_mb={:.1} gpu_pool_mb={:.1} upload_mb_frame_peak={:.2} \
             queue_peak={} generate_ms_mean={:.3} generate_ms_max={:.3} mesh_ms_mean={:.3} \
             mesh_ms_max={:.3} generated={} meshed={} uploaded={} upload_failures={} splits={} \
             merges={} lod_ms_max={:.3} rebases={} rebase_ms_max={:.3} world_update_ms_max={:.3} \
             gpu_ms_mean={:.3} gpu_ms_max={:.3} gpu_terrain_ms_mean={:.3} \
             gpu_sky_lighting_ms_mean={:.3} gpu_sky_lighting_ms_max={:.3} gpu_spikes={} \
             long_frames={} long_frame_cpu_ms_mean={:.1} long_frame_acquire_ms_mean={:.1} \
             walk_m={:.1} walk_grounded_pct={:.1} walk_penetration_m_max={:.3} \
             atlas_cells={} atlas_ms={:.0} atlas_cached={} gpu_river_depth_ms_mean={:.3} \
             gpu_river_depth_ms_max={:.3} river_tiles={} river_tiles_drawn={} river_tiles_resident={} \
             river_upload_failures={} river_uploads={} river_evictions={} river_builds={} \
             gpu_water_mb={:.1} \
             gpu_frame_targets_mb={:.1} gpu_frame_resources_mb={:.1} gpu_cull_ms_mean={:.3} \
             gpu_shadow_ms_mean={:.3} gpu_ao_ms_mean={:.3} gpu_post_ms_mean={:.3} \
             gpu_lighting_ms_mean={:.3} gpu_ambient_ms_mean={:.3} full_res_lighting={} \
             gpu_sky_and_post_ms_mean={:.3} gpu_sky_and_post_ms_max={:.3} no_shadows={} no_ao={} \
             no_bloom={} no_water={} auto_exposure={} river_walk={} river_walk_points={} \
             river_walk_across_error_m={:.1} river_walk_outside_pct={:.1} quality={} \
             render_scale={:.2} render_scale_mean={:.3} scene_resolution={}x{} \
             dynamic_resolution={} render_scale_changes={} adapter_type={} river_missing_frames={} \
             river_coverage_samples={} river_coverage_frames_with_river={} \
             river_coverage_pct_mean={:.3}",
            config.map_or(f64::NAN, |c| c.voxel_size_m),
            planet.map_or(f64::NAN, |p| p.radius_km),
            config.map_or(0, |c| c.lod_levels),
            config.map_or(f64::NAN, |c| c.lod_radius_chunks),
            config.map_or(0, |c| c.seed),
            w,
            h,
            info.present_mode,
            info.adapter,
            self.jobs.worker_count(),
            args.descent,
            args.descent_top_km,
            args.flight_km.unwrap_or(0.0),
            args.flight_speed_m_s,
            args.edit_test,
            self.peaks.edits,
            summary.frames,
            summary.seconds,
            summary.frame_ms_mean,
            summary.frame_ms_p50,
            summary.frame_ms_p99,
            summary.frame_ms_max,
            summary.fps,
            summary.cpu_ms_mean,
            self.peaks.cpu_ms_max,
            cull.triangles,
            self.peaks.triangles_max,
            cull.visible_chunks,
            self.peaks.visible_max,
            stats.as_ref().map_or(0, |s| s.nodes),
            stats.as_ref().map_or(0, |s| s.meshed),
            drawn,
            stats.as_ref().map_or(0.0, |s| s.voxel_bytes as f64 / 1.0e6),
            stats
                .as_ref()
                .map_or(0.0, |s| s.voxel_bytes_peak as f64 / 1.0e6),
            pool.vertex_bytes_used as f64 / 1.0e6,
            pool.index_bytes_used as f64 / 1.0e6,
            pool.gpu_bytes() as f64 / 1.0e6,
            stats
                .as_ref()
                .map_or(0.0, |s| s.upload_bytes_peak as f64 / 1.0e6),
            stats.as_ref().map_or(0, |s| s.queued_peak),
            generate.mean_ms,
            generate.max_ms,
            mesh.mean_ms,
            mesh.max_ms,
            stats.as_ref().map_or(0, |s| s.generated_total),
            stats.as_ref().map_or(0, |s| s.meshed_total),
            stats.as_ref().map_or(0, |s| s.uploaded_total),
            stats.as_ref().map_or(0, |s| s.upload_failures),
            stats.as_ref().map_or(0, |s| s.lod.splits_total),
            stats.as_ref().map_or(0, |s| s.lod.merges_total),
            stats.as_ref().map_or(0.0, |s| s.lod_ms_max),
            stats.as_ref().map_or(0, |s| s.rebases),
            stats.as_ref().map_or(0.0, |s| s.rebase_ms_max),
            stats.as_ref().map_or(0.0, |s| s.update_ms_max),
            gpu_mean(self.peaks.gpu_total_ms_sum),
            self.peaks.gpu_total_ms_max,
            gpu_mean(self.peaks.gpu_terrain_ms_sum),
            gpu_mean(self.peaks.gpu_sky_ms_sum),
            self.peaks.gpu_sky_ms_max,
            self.peaks.gpu_spikes,
            self.peaks.long_frames,
            self.peaks.long_frame_cpu_ms_sum / f64::from(self.peaks.long_frames.max(1)),
            self.peaks.long_frame_acquire_ms_sum / f64::from(self.peaks.long_frames.max(1)),
            self.peaks.walk_start_m.map_or(0.0, |start| {
                let radius_m = planet.map_or(0.0, |p| p.radius_m());
                nav::surface_distance_m(start, self.player.feet.m, radius_m)
            }),
            100.0 * f64::from(self.peaks.walk_grounded_frames)
                / f64::from(self.peaks.walk_frames.max(1)),
            self.peaks.walk_penetration_m_max,
            planet.map_or(0, |p| p.atlas.cells_per_face),
            self.atlas_report.as_ref().map_or(0.0, |r| r.total_ms),
            self.atlas_report.as_ref().is_some_and(|r| r.cached),
            gpu_mean(self.peaks.gpu_river_depth_ms_sum),
            self.peaks.gpu_river_depth_ms_max,
            self.rivers.tile_count(),
            self.rivers.visible_count(),
            self.rivers.resident_count(),
            self.rivers.upload_failures(),
            self.rivers.churn().0,
            self.rivers.churn().1,
            self.rivers.build_count(),
            memory.water.total() as f64 / 1.0e6,
            memory.frame_target_bytes as f64 / 1.0e6,
            memory.frame_resources_bytes() as f64 / 1.0e6,
            gpu_mean(self.peaks.gpu_cull_ms_sum),
            gpu_mean(self.peaks.gpu_shadow_ms_sum),
            gpu_mean(self.peaks.gpu_ao_ms_sum),
            gpu_mean(self.peaks.gpu_post_ms_sum),
            gpu_mean(self.peaks.gpu_lighting_ms_sum),
            gpu_mean(self.peaks.gpu_ambient_ms_sum),
            args.full_res_lighting,
            gpu_mean(self.peaks.gpu_sky_and_post_ms_sum),
            self.peaks.gpu_sky_and_post_ms_max,
            args.no_shadows,
            args.no_ao,
            args.no_bloom,
            args.no_water,
            args.auto_exposure,
            args.river_walk,
            self.river_walk.as_ref().map_or(0, |w| w.points_passed),
            self.river_walk
                .as_ref()
                .map_or(0.0, RiverWalk::across_error_mean_m),
            self.river_walk.as_ref().map_or(0.0, |w| {
                100.0 * f64::from(w.outside_samples)
                    / f64::from((w.samples + w.outside_samples).max(1))
            }),
            config
                .and_then(|c| c.quality)
                .map_or("none", QualityPreset::name),
            self.renderer.render_scale(),
            self.peaks.render_scale_sum / f64::from(self.peaks.render_scale_frames.max(1)),
            self.renderer.scene_size().0,
            self.renderer.scene_size().1,
            self.dynamic_resolution.is_some(),
            self.peaks.render_scale_changes,
            info.device_type,
            self.peaks.river_coverage.missing,
            self.peaks.river_coverage.samples,
            self.peaks.river_coverage.samples_with_river,
            self.peaks.river_coverage.mean_pct(),
        );
        println!("{line}");
        self.report_stream(args, summary.frames);
        if let Some(d) = &self.discovery {
            let (sighted, found) = d.counts();
            println!(
                "BENCH-DISCOVERY landmarks={} sighted={sighted} found={found} \
                 update_us_mean={:.2} update_us_max={:.2} hud_us_mean={:.2} hud_us_max={:.2}",
                d.table().entries().len(),
                d.update_us_sum / d.updates.max(1) as f64,
                d.update_us_max,
                d.hud_us_mean(),
                d.hud_us_max(),
            );
        }
        // The planet's physical character (D69): the preset and what it sets.
        if let Some(p) = planet {
            println!(
                "BENCH-PLANET planet={} radius_km={} gravity_m_s2={} relief_m={:.0} age_gyr={} \
                 tectonic_activity={} ocean_fraction={} precipitation_m={} \
                 atmosphere_top_km={:.1}",
                args.planet.as_deref().unwrap_or("system"),
                p.radius_km,
                p.surface_gravity_m_s2,
                p.effective_relief_m(),
                p.age_gyr,
                p.tectonic_activity,
                p.atlas.ocean_fraction,
                p.atlas.precipitation_m,
                p.atmosphere.top_m(p.radius_m()) / 1000.0
            );
        }
        println!("{}", self.shadow_bench.report());
        let vegetation = self.renderer.vegetation_stats();
        println!(
            "BENCH-VEGETATION no_vegetation={} drawn_instances={} drawn_triangles={} \
             resident_instances={} batches={} draws_per_view={} gpu_vegetation_mb={:.1} \
             gpu_vegetation_cull_ms_mean={:.3} scatter_ms_last={:.3} scatter_ms_max={:.3} \
             instance_upload_failures={} no_impostors={} drawn_impostors={} impostor_models={}",
            args.no_vegetation,
            vegetation.drawn_instances,
            vegetation.drawn_triangles,
            vegetation.instances,
            vegetation.batches,
            vegetation.draws,
            memory.vegetation_bytes as f64 / 1.0e6,
            gpu_mean(self.peaks.gpu_vegetation_cull_ms_sum),
            stats.as_ref().map_or(0.0, |s| s.last_scatter_ms),
            stats.as_ref().map_or(0.0, |s| s.scatter_ms_max),
            stats.as_ref().map_or(0, |s| s.instance_upload_failures),
            args.no_impostors,
            vegetation.drawn_impostors,
            vegetation.impostor_models,
        );
        println!(
            "BENCH-SURFACE-MAP no_surface_map={} gpu_surface_map_mb={:.1} budget_mb={:.1}",
            args.no_surface_map,
            memory.surface_map_bytes as f64 / 1.0e6,
            Budgets::GPU_SURFACE_MAP_BYTES as f64 / 1.0e6,
        );
    }
}

/// Wall time of the startup thread's stages, for the log (the startup is the wait before the
/// planet appears).
struct StageTimes {
    last: Instant,
    stages: Vec<(&'static str, f64)>,
}

impl StageTimes {
    fn new() -> Self {
        Self {
            last: Instant::now(),
            stages: Vec::new(),
        }
    }

    fn mark(&mut self, name: &'static str) {
        let now = Instant::now();
        self.stages
            .push((name, (now - self.last).as_secs_f64() * 1.0e3));
        self.last = now;
    }

    fn report(&self) -> String {
        self.stages
            .iter()
            .map(|(name, ms)| format!("{name} {ms:.0} ms"))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// Loads the world and system configs, generates the material textures and the star catalogue
/// and loads or builds the atlas on a thread, so the main thread never reads a file or runs
/// generation (D9).
fn spawn_startup(
    args: &Args,
    automatic_quality: QualityPreset,
    world_path: &std::path::Path,
    system_path: &std::path::Path,
    tx: Sender<Result<Startup, String>>,
    progress: Arc<AtlasProgress>,
    bc: bool,
) {
    let args = args.clone();
    let world_path = world_path.to_path_buf();
    let system_path = system_path.to_path_buf();
    let spawned = std::thread::Builder::new()
        .name("vx-startup".into())
        .spawn(move || {
            let start = Instant::now();
            let mut stages = StageTimes::new();
            let result = (|| {
                let read = |path: &std::path::Path| {
                    std::fs::read_to_string(path)
                        .map_err(|e| format!("reading {}: {e}", path.display()))
                };
                let config = parse_config(&read(&world_path)?, &args, automatic_quality)?;
                let preset = args
                    .planet
                    .as_deref()
                    .map(|name| {
                        PlanetParams::load_preset_from(&args.assets_dir, name)
                            .map_err(|e| format!("planet preset {name}: {e}"))
                    })
                    .transpose()?;
                let system = parse_system(&read(&system_path)?, &args, preset.as_ref())?;
                if let Some(name) = &args.planet {
                    let p = &system.planet.params;
                    tracing::info!(
                        "planet preset {name}: gravity {} m/s^2, relief {:.0} m, age {} Gyr, \
                         activity {}",
                        p.surface_gravity_m_s2,
                        p.effective_relief_m(),
                        p.age_gyr,
                        p.tectonic_activity
                    );
                }
                stages.mark("config");
                let generated = material_textures(config.seed, MATERIAL_TEXTURE_SIZE);
                let layer_means = vx_worldgen::material_layer_means(&generated);
                let textures = MaterialTextures {
                    size: generated.size,
                    layers: generated.layers,
                    roughness: material_roughness().to_vec(),
                }
                .prepare()?;
                stages.mark("textures");
                let stars =
                    PreparedStarCatalogue::new(&star_records(config.seed, &config.lighting));
                stages.mark("stars");
                progress.set(AtlasStage::Plates, 0);
                let cache_dir = if args.no_atlas_cache {
                    None
                } else {
                    args.atlas_dir
                        .clone()
                        .or_else(PlanetAtlas::default_cache_dir)
                };
                let (atlas, atlas_report) = PlanetAtlas::load_or_build(
                    cache_dir.as_deref(),
                    config.seed,
                    &system.planet.params,
                    std::thread::available_parallelism().map_or(1, |n| n.get()),
                    &progress,
                );
                progress.set(AtlasStage::Done, 100);
                stages.mark("atlas");
                let atlas = Arc::new(atlas);
                let params = system.planet.params;
                let atlas_stats = atlas.stats();
                let rock_provinces = rock_provinces(&atlas);
                let sampler = Arc::new(PlanetSampler::new(
                    config.seed,
                    &params,
                    config.voxel_size_m,
                    Arc::clone(&atlas),
                ));
                stages.mark("sampler");
                let water_map = crate::water_looks::water_level_map(&atlas);
                stages.mark("water map");
                let mut spawn_dir = spawn_direction(&args, system.start, &sampler);
                let mut river_walk = None;
                if args.river_walk {
                    match RiverWalk::start(&atlas, spawn_dir, sampler.radius_m()) {
                        Some((walk, bank)) => {
                            tracing::info!(
                                "river walk: start {:.1} km from the requested place",
                                (bank - spawn_dir).length() * sampler.radius_m() / 1000.0
                            );
                            spawn_dir = bank;
                            river_walk = Some(walk);
                        }
                        None => return Err("river walk: no river to walk beside".to_string()),
                    }
                }
                stages.mark("spawn");
                // The far trees each level scatters follow the octree's radius (M4.8 V).
                let flora = Arc::new(
                    vx_worldgen::Flora::new(config.seed, &params.flora)
                        .with_draw_radius(config.lod_radius_chunks, config.voxel_size_m),
                );
                let vegetation_models = crate::vegetation::prepare_models(&flora)?;
                stages.mark("flora");
                let discovery = Arc::new(vx_worldgen::Discovery::new(&atlas, &params, config.seed));
                stages.mark("discovery");
                tracing::info!("startup stages: {}", stages.report());
                let (tiles_tx, tiles_rx) = channel();
                let (map_tx, map_rx) = channel();
                let map_job = (!args.no_surface_map).then_some((layer_means, cache_dir, map_tx));
                let rivers = (Arc::clone(&sampler), tiles_tx, map_job);
                let startup = Startup {
                    config,
                    system,
                    textures,
                    stars,
                    atlas,
                    atlas_report,
                    atlas_stats,
                    rock_provinces,
                    sampler,
                    water_map,
                    spawn_dir,
                    rivers: tiles_rx,
                    surface_map: map_rx,
                    river_walk,
                    flora,
                    vegetation_models,
                    discovery,
                    load_ms: start.elapsed().as_secs_f64() * 1.0e3,
                };
                Ok((startup, rivers))
            })();
            // A closed receiver means the app is shutting down.
            match result {
                Ok((startup, (sampler, tiles_tx, map_job))) => {
                    if tx.send(Ok(startup)).is_err() {
                        return;
                    }
                    let begin = Instant::now();
                    let corridors = RiverCorridors::new(Arc::clone(&sampler), RIVER_TILE_CELLS);
                    let indexed_ms = begin.elapsed().as_secs_f64() * 1.0e3;
                    let looks = WaterLooks::new(sampler.atlas());
                    let (worst, mean) = looks.quantisation_error();
                    let [s, g, t, a] = looks.lake_weights();
                    tracing::info!(
                        "water looks: {} river palette entries, mix error {mean:.1} / 255 mean \
                         and {worst} / 255 at worst; the lakes hold {s:.2} sediment, {g:.2} \
                         glacial, {t:.2} tannin, {a:.2} algae",
                        looks.palette().len()
                    );
                    tracing::info!(
                        "river corridors: {} candidate tiles indexed in {indexed_ms:.0} ms, looks \
                         {:.0} ms more; tiles build near the camera",
                        corridors.tiles().len(),
                        begin.elapsed().as_secs_f64() * 1.0e3 - indexed_ms
                    );
                    let _ = tiles_tx.send((Arc::new(corridors), Arc::new(looks)));
                    if let Some((layer_means, cache_dir, map_tx)) = map_job {
                        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
                        let map = crate::surface_map::load_or_bake(
                            &sampler,
                            layer_means,
                            cache_dir.as_deref(),
                            bc,
                            threads,
                        );
                        let _ = map_tx.send(map);
                    }
                }
                Err(e) => {
                    let _ = tx.send(Err(e));
                }
            }
        });
    if let Err(e) = spawned {
        tracing::error!("could not spawn the startup thread: {e}");
    }
}

/// The direction of a latitude and longitude. Body fixed axes: +Y north, +X the prime meridian,
/// east towards -Z (vx_universe).
fn direction_at(latitude_deg: f64, longitude_deg: f64) -> DVec3 {
    let (lat, lon) = (latitude_deg.to_radians(), longitude_deg.to_radians());
    DVec3::new(lat.cos() * lon.cos(), lat.sin(), -lat.cos() * lon.sin()).normalize()
}

/// The direction the game starts over. A requested latitude and longitude moves to the nearest
/// dry atlas land above the beach (D32) when the true ground there is under the sea or a lake.
/// Without a request it is the configured start place, moved to the nearest continent when it is
/// at sea or on an island (D73). The orbit view (`--altitude`) keeps the direction. Runs on the
/// startup thread (the land search can visit every node of a face).
fn spawn_direction(args: &Args, start: Option<StartPlace>, sampler: &PlanetSampler) -> DVec3 {
    let requested = args.latitude_deg.is_some() || args.longitude_deg.is_some();
    let start = start.filter(|_| !requested);
    let dir = match start {
        Some(s) => direction_at(s.latitude_deg, s.longitude_deg),
        None => direction_at(
            args.latitude_deg.unwrap_or(START_LATITUDE_DEG),
            args.longitude_deg.unwrap_or(0.0),
        ),
    };
    if args.altitude_km.is_some() {
        return dir;
    }
    let above_m = sampler.params().terrain.beach_height_m + 1.0;
    let ground_m = sampler.height_m(dir);
    let flooded = sampler
        .water_level_m(dir)
        .is_some_and(|w| w > ground_m - 1.0);
    let dry = ground_m >= 1.0 && !flooded;
    let atlas = sampler.atlas();
    let mainland = (!requested)
        .then(|| atlas.nearest_mainland(dir, above_m))
        .flatten();
    let land = match mainland {
        Some(land) => land,
        None if dry => return dir,
        None => atlas.nearest_land(dir, above_m),
    };
    // The atlas node under a dry start can be a river or a shore: the start stays where it is
    // when its continent begins within a cell or two.
    let cell = std::f64::consts::FRAC_PI_2 / f64::from(sampler.params().atlas.cells_per_face);
    if dry && (land - dir).length() < 2.0 * cell {
        return dir;
    }
    if (land - dir).length() > 1.0e-9 {
        tracing::info!(
            "start moved to the nearest {}, {:.1} km away",
            if mainland.is_some() {
                "continent"
            } else {
                "land"
            },
            (land - dir).length() * sampler.radius_m() / 1000.0
        );
    }
    land
}

/// Parses the world config text with its quality preset (`--quality`, else the file's, else
/// `automatic`, M4.7) and applies the one run overrides, validating the result.
fn parse_config(text: &str, args: &Args, automatic: QualityPreset) -> Result<WorldConfig, String> {
    let mut config = WorldConfig::from_ron_str_with_quality(text, args.quality, automatic)
        .map_err(|e| e.to_string())?;
    if let Some(r) = args.render_scale {
        config.display.render_scale = r;
    }
    if args.dynamic_resolution {
        config.display.dynamic_resolution = true;
    }
    if let Some(t) = args.frame_time_target_ms {
        config.display.frame_time_target_ms = t;
    }
    if let Some(v) = args.voxel_size_m {
        config.voxel_size_m = v;
    }
    if let Some(s) = args.seed {
        config.seed = s;
    }
    if let Some(r) = args.lod_radius_chunks {
        config.lod_radius_chunks = r;
    }
    if let Some(l) = args.lod_levels {
        config.lod_levels = l;
    }
    if let Some(s) = args.lod_lead_s {
        config.lod_lead_s = s;
    }
    if let Some(s) = args.lod_fade_s {
        config.lod_fade_s = s;
    }
    config.validate().map_err(|e| e.to_string())?;
    Ok(config)
}

/// Parses the system config text, puts the planet preset in place of its planet block (D69) and
/// applies the planet radius override, validating the result (the moon's clearance of the
/// preset's atmosphere and its Hill sphere included).
fn parse_system(
    text: &str,
    args: &Args,
    preset: Option<&PlanetParams>,
) -> Result<SystemConfig, String> {
    let mut system = SystemConfig::from_ron_str(text).map_err(|e| e.to_string())?;
    if let Some(preset) = preset {
        system.planet.params = *preset;
    }
    if let Some(r) = args.radius_km {
        system.planet.params = system.planet.params.with_radius_km(r);
    }
    system.validate().map_err(|e| e.to_string())?;
    Ok(system)
}
