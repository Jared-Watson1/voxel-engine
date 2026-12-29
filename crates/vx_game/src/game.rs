//! The game on the engine: walking and flying over the planet with a brush in hand, waypoints and
//! the landmarks found. Its key bindings are in [`action`].

use std::sync::Arc;
use std::time::Instant;

use glam::DVec3;
use vx_core::WorldPos;
use vx_engine::{
    BRUSH_RADIUS_MAX_VOXELS, BRUSH_RADIUS_MIN_VOXELS, BRUSH_REACH_CHUNKS, BenchLine, Ctx, Game,
    Handled, InputEvent, PlanetScene, PlayerMode, Shell, Sky, apply_brush_along_view, clock_text,
    distance_text, geometry,
};
use vx_voxel::{BrushOp, DISTANCE_UNITS_PER_VOXEL, Material};
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

use crate::aboard::Hauler;
use crate::args::{GameArgs, USAGE};
use crate::discovery::{DiscoveryState, Event as DiscoveryEvent, Seen};
use crate::hud::{self, FlightHud, HudData, HudLandmark, HudWaypoint};
use crate::map::Map;
use crate::script::{Script, Trip};
use crate::waypoints::Waypoints;

/// Exposure change per key press in stops.
const EXPOSURE_STEP_EV: f32 = 0.5;

/// The name of the hauler's waypoint.
const HAULER: &str = "Hauler";
/// The mark of the main ship while a course leads there.
const MAIN_SHIP: &str = "Main ship";

/// What a bound key does.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Action {
    Escape,
    ToggleMode,
    DropWaypoint,
    CycleWaypoint,
    RemoveWaypoint,
    SwitchBrush,
    /// Voxels added to the brush radius.
    StepBrushRadius(f64),
    ToggleHud,
    ToggleMap,
    ToggleLandmarks,
    ToggleOverlay,
    Screenshot,
    /// Steps along the warp speeds.
    StepWarp(i32),
    /// Stops added to the exposure.
    StepExposure(f32),
}

/// The binding of a pressed key. `repeat` is a key held down, which only the brush radius and the
/// exposure follow. The movement keys are the engine's.
fn action(code: KeyCode, repeat: bool) -> Option<Action> {
    let once = match code {
        KeyCode::BracketLeft => return Some(Action::StepBrushRadius(-1.0)),
        KeyCode::BracketRight => return Some(Action::StepBrushRadius(1.0)),
        KeyCode::Minus => return Some(Action::StepExposure(-EXPOSURE_STEP_EV)),
        KeyCode::Equal => return Some(Action::StepExposure(EXPOSURE_STEP_EV)),
        KeyCode::Escape => Action::Escape,
        KeyCode::KeyV => Action::ToggleMode,
        KeyCode::KeyN => Action::DropWaypoint,
        KeyCode::Tab => Action::CycleWaypoint,
        KeyCode::Backspace => Action::RemoveWaypoint,
        KeyCode::KeyB => Action::SwitchBrush,
        KeyCode::KeyH => Action::ToggleHud,
        KeyCode::KeyM => Action::ToggleMap,
        KeyCode::KeyL => Action::ToggleLandmarks,
        KeyCode::F3 => Action::ToggleOverlay,
        KeyCode::F12 => Action::Screenshot,
        KeyCode::Comma => Action::StepWarp(-1),
        KeyCode::Period => Action::StepWarp(1),
        _ => return None,
    };
    (!repeat).then_some(once)
}

/// Whether Alt begins (`true`) or ends the look around in the pilot's seat (D109).
fn looks_freely(event: &InputEvent) -> Option<bool> {
    match *event {
        InputEvent::Key {
            code: KeyCode::AltLeft | KeyCode::AltRight,
            pressed,
            repeat: false,
        } => Some(pressed),
        _ => None,
    }
}

/// Esc frees a captured cursor and quits with a free one.
fn escape(shell: &mut Shell) {
    if shell.cursor_captured {
        shell.cursor_captured = false;
    } else {
        shell.quit = true;
    }
}

/// The brush in the player's hand.
#[derive(Debug, Clone, Copy)]
struct BrushSettings {
    op: BrushOp,
    radius_voxels: f64,
}

impl BrushSettings {
    /// Between digging and placing rock.
    fn switch(&mut self) {
        self.op = match self.op {
            BrushOp::Dig => BrushOp::Place(Material::ROCK),
            BrushOp::Place(_) => BrushOp::Dig,
        };
    }

    fn step_radius(&mut self, voxels: f64) {
        self.radius_voxels =
            (self.radius_voxels + voxels).clamp(BRUSH_RADIUS_MIN_VOXELS, BRUSH_RADIUS_MAX_VOXELS);
    }

    fn overlay_text(&self) -> String {
        match self.op {
            BrushOp::Dig => format!("dig, {:.0} voxels", self.radius_voxels),
            BrushOp::Place(m) => format!("place {}, {:.0} voxels", m.name(), self.radius_voxels),
        }
    }

    fn hud_text(&self) -> String {
        match self.op {
            BrushOp::Dig => format!("dig {:.0}", self.radius_voxels),
            BrushOp::Place(m) => format!("place {} {:.0}", m.name(), self.radius_voxels),
        }
    }
}

/// Far enough for a mark that is only a direction.
const FAR_M: f64 = 1.0e4;

/// How far a mark is from the player: along the ground on foot, straight in the air and in a ship,
/// which may be in orbit over it.
fn way_m(ctx: &Ctx, from: DVec3, to: DVec3, radius_m: f64) -> f64 {
    let on_foot = ctx.view.player.mode == PlayerMode::Walk && ctx.view.aboard().is_none();
    mark_distance_m(on_foot, from, to, radius_m)
}

fn mark_distance_m(on_foot: bool, from: DVec3, to: DVec3, radius_m: f64) -> f64 {
    if on_foot {
        geometry::surface_distance_m(from, to, radius_m)
    } else {
        to.distance(from)
    }
}

/// Marks would hang in the walls of a room; from the seat they show the way.
fn shows_marks(aboard: bool, seated: bool) -> bool {
    seated || !aboard
}

/// The state of a session.
pub struct VoxelGame {
    brush: BrushSettings,
    waypoints: Waypoints,
    /// The landmarks of the current world sighted and found (D70), once there is a world.
    discovery: Option<DiscoveryState>,
    show_hud: bool,
    /// `--landmark-list`: open the list of landmarks of each new world.
    landmark_list_at_start: bool,
    hauler: Hauler,
    map: Map,
    /// `--flight-test` or `--orbit-test`.
    script: Option<Script>,
}

impl Game for VoxelGame {
    type Args = GameArgs;
    const TITLE: &'static str = "Voxel Engine";
    const USAGE: &'static str = USAGE;
    const CONTROLS: &'static str = "RMB look, WASD move, Space/E up, Q/C down, Shift boost, Ctrl slow, scroll speed, LMB brush, B dig/place, [ ] radius, \
         , . time, - = exposure, M map, F12 screenshot; \
         in the pilot's seat: mouse steers, Alt look around, V from behind, R engines, WASD, Space/C up/down, arrows drift, G legs, B turret, L lamps, X computer, 1 2 3 courses, E stand up";

    fn parse_arg(
        args: &mut GameArgs,
        flag: &str,
        rest: &mut dyn Iterator<Item = String>,
    ) -> anyhow::Result<bool> {
        args.take_flag(flag, rest)
    }

    fn scripted(args: &GameArgs) -> bool {
        args.flight_test || args.orbit_test
    }

    fn init(ctx: &mut Ctx, args: GameArgs) -> Self {
        for idle in args.idle_flags(ctx.args.no_ships) {
            tracing::error!("{idle}");
        }
        ctx.hologram.hold(args.map);
        Self::new(args, ctx.args.start_brush_radius_voxels())
    }

    fn scene_ready(&mut self, ctx: &mut Ctx) {
        let Some(scene) = ctx.scene.as_deref() else {
            return;
        };
        // The first world marks its start; the waypoints outlive a rebuilt one.
        if self.discovery.is_none() {
            let eye = ctx.view.camera.position.m;
            let ground = eye - ctx.view.camera.up() * scene.altitude_m(eye);
            self.waypoints.add("Start", WorldPos::body_fixed(ground));
        }
        let mut state = DiscoveryState::new(Arc::clone(scene.discovery()));
        state.show_list = self.landmark_list_at_start;
        self.discovery = Some(state);
        self.hauler.scene_ready(ctx);
    }

    fn input(&mut self, ctx: &mut Ctx, event: &InputEvent) -> Handled {
        if let Some(on) = looks_freely(event) {
            ctx.view.look_freely(on);
            return Handled::Yes;
        }
        match *event {
            // On foot E belongs to the ship; in the air it is the engine's key for up.
            InputEvent::Key {
                code: KeyCode::KeyE,
                pressed: true,
                repeat,
            } if ctx.view.player.mode == PlayerMode::Walk => {
                if !repeat {
                    self.hauler.use_aimed(ctx);
                }
            }
            InputEvent::Key {
                code,
                pressed: true,
                repeat: false,
            } if self.hauler.press(ctx, code) => {}
            InputEvent::Key {
                code,
                pressed: true,
                repeat,
            } => match action(code, repeat) {
                Some(action) => self.act(ctx, action),
                None => return Handled::No,
            },
            InputEvent::Click {
                button: MouseButton::Left,
                pressed: true,
            } => self.click(ctx),
            _ => return Handled::No,
        }
        Handled::Yes
    }

    fn fixed_update(&mut self, ctx: &mut Ctx, dt_s: f64) {
        self.hauler.fixed_update(ctx, dt_s);
        if let Some(script) = &mut self.script {
            script.fixed_update(ctx, &self.hauler);
        }
    }

    /// Sighted and found landmarks (D70): found ones become named waypoints. An automated run
    /// starts once the world has settled, so a notice is still showing at its screenshot.
    fn update(&mut self, ctx: &mut Ctx, dt_s: f64) {
        if let Some(place) = self.hauler.update(ctx, dt_s) {
            self.waypoints.add(HAULER, WorldPos::body_fixed(place));
        } else if let Some(place) = self.hauler.middle_m(ctx) {
            self.waypoints.follow(HAULER, WorldPos::body_fixed(place));
        }
        self.map.update(ctx, &self.hauler);
        if ctx.shell.automated && !ctx.shell.settled {
            return;
        }
        if let Some(script) = &mut self.script {
            script.update(ctx, &mut self.hauler, dt_s);
        }
        let (Some(scene), Some(discovery)) = (ctx.scene.as_deref(), &mut self.discovery) else {
            return;
        };
        let eye = ctx.view.camera.position.m;
        for event in discovery.update(eye, scene.sampler().atlas(), ctx.shell.now_s) {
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

    fn panel(&mut self, ctx: &Ctx, egui: &egui::Context) -> bool {
        self.hauler.panel(ctx, egui)
    }

    fn ui(&mut self, ctx: &Ctx, egui: &egui::Context) {
        if self.show_hud {
            hud::draw(egui, &self.hud_data(ctx, egui.pixels_per_point()));
        }
        self.map.draw(ctx, egui);
    }

    fn overlay_rows(&self) -> Vec<(&'static str, String)> {
        vec![("brush", self.brush.overlay_text())]
    }

    fn bench_lines(&self) -> Vec<BenchLine> {
        let discovery = self.discovery.iter().map(DiscoveryState::bench_line);
        discovery
            .chain(self.script.iter().map(Script::bench_line))
            .collect()
    }
}

impl VoxelGame {
    fn new(mut args: GameArgs, brush_radius_voxels: f64) -> Self {
        if args.flight_test || args.orbit_test {
            // The script starts where a player does.
            args.ship.aboard = Some("outside".into());
            args.ship.at_main_ship = false;
            args.ship.sit = false;
        }
        let trip = if args.orbit_test {
            Some(Trip::Orbit(args.orbit_stage.unwrap_or_default()))
        } else {
            args.flight_test.then_some(Trip::Valley)
        };
        let from_behind = args.ship.chase;
        Self {
            brush: BrushSettings {
                op: BrushOp::Dig,
                radius_voxels: brush_radius_voxels,
            },
            waypoints: Waypoints::default(),
            discovery: None,
            show_hud: !args.no_hud,
            landmark_list_at_start: args.landmark_list,
            hauler: Hauler::new(args.ship),
            map: Map::default(),
            script: trip.map(|trip| {
                Script::new(trip, args.flight_shots, args.flight_log).seen_from_behind(from_behind)
            }),
        }
    }

    fn act(&mut self, ctx: &mut Ctx, action: Action) {
        match action {
            Action::Escape => escape(ctx.shell),
            Action::ToggleMode => ctx.view.toggle_mode(),
            Action::DropWaypoint => self.drop_waypoint(ctx),
            Action::CycleWaypoint => self.waypoints.cycle(),
            Action::RemoveWaypoint => self.waypoints.remove_active(),
            Action::SwitchBrush => self.brush.switch(),
            Action::StepBrushRadius(voxels) => self.brush.step_radius(voxels),
            Action::ToggleMap => ctx.hologram.hold(!ctx.hologram.is_held()),
            Action::ToggleHud => self.show_hud = !self.show_hud,
            Action::ToggleLandmarks => {
                if let Some(d) = &mut self.discovery {
                    d.show_list = !d.show_list;
                }
            }
            Action::ToggleOverlay => ctx.shell.show_overlay = !ctx.shell.show_overlay,
            Action::Screenshot => ctx.shell.capture = true,
            Action::StepWarp(steps) => {
                if let Some(scene) = ctx.scene.as_deref_mut() {
                    scene.sky_mut().step_warp(steps);
                }
            }
            Action::StepExposure(stops) => ctx.shell.exposure_step_ev += stops,
        }
    }

    /// The left button: a brush while the mouse turns the view, else it captures the cursor.
    fn click(&self, ctx: &mut Ctx) {
        if !(ctx.shell.cursor_captured || ctx.shell.looking) {
            ctx.shell.cursor_captured = true;
        } else if ctx.view.aboard().is_some() {
            // The brush works on the ground, which is not in the ship.
        } else if let Some(scene) = ctx.scene.as_deref_mut() {
            let BrushSettings { op, radius_voxels } = self.brush;
            apply_brush_along_view(scene, &ctx.view.camera, op, radius_voxels, 0.0);
        }
    }

    /// Drops a waypoint at the aimed surface point within the brush reach, or at the feet. Not from
    /// a ship: it would hang where the ship was.
    fn drop_waypoint(&mut self, ctx: &Ctx) {
        if ctx.view.aboard().is_some() {
            return;
        }
        let Some(scene) = ctx.scene.as_deref() else {
            return;
        };
        let reach = BRUSH_REACH_CHUNKS * scene.config().chunk_extent_m();
        let (eye, direction) = ctx.view.aim();
        let at = scene
            .raycast(eye, direction, reach)
            .unwrap_or(match ctx.view.player.mode {
                PlayerMode::Walk => ctx.view.player.feet().m,
                PlayerMode::Fly => eye.m,
            });
        self.waypoints.drop_at(WorldPos::body_fixed(at));
    }

    fn hud_data(&self, ctx: &Ctx, pixels_per_point: f32) -> HudData {
        let (camera, player) = (&ctx.view.camera, &ctx.view.player);
        let scene = ctx.scene.as_deref();
        let camera_m = camera.position.m;
        let (w, h) = ctx.renderer.surface_size();
        let view_proj = camera.view_proj();
        let radius_m = scene.map_or(0.0, |w| w.planet().radius_m());
        let from = match player.mode {
            PlayerMode::Walk => player.feet().m,
            PlayerMode::Fly => camera_m,
        };
        // From the seat alone, as the other marks. It lies ahead in a straight line.
        let ahead = (self.hauler.main_ship_ahead_m(ctx)).filter(|_| ctx.view.seat().is_some());
        let ahead = ahead.map(|p| HudWaypoint {
            name: MAIN_SHIP.into(),
            marker: geometry::project(view_proj, camera_m, p, w, h),
            bearing_deg: geometry::bearing_deg(from, p),
            distance_m: p.distance(from),
            active: true,
        });
        let is_ahead = ahead.is_some();
        let aboard = ctx.view.aboard().is_some();
        let shows = shows_marks(aboard, ctx.view.seat().is_some());
        let waypoints = self
            .waypoints
            .iter()
            .enumerate()
            // In the hauler its own mark tells nothing.
            .filter(|(_, p)| shows && !(aboard && p.name == HAULER))
            .map(|(i, p)| HudWaypoint {
                name: p.name.clone(),
                marker: geometry::project(view_proj, camera_m, p.position.m, w, h),
                bearing_deg: geometry::bearing_deg(from, p.position.m),
                distance_m: way_m(ctx, from, p.position.m, radius_m),
                active: !is_ahead && self.waypoints.active() == Some(i),
            })
            .chain(ahead)
            .collect();
        let (landmarks, notice, landmark_list) = self.hud_landmarks(ctx, from, radius_m, w, h);
        let sky = scene.map(PlanetScene::sky);
        HudData {
            mode: player.mode.name(),
            grounded: player.grounded,
            heading_deg: geometry::heading_deg(camera_m, camera.forward()),
            speed_m_s: camera.speed_m_s,
            speed_scale: camera.speed_scale,
            altitude_m: scene.map_or(0.0, |w| {
                // On foot the eye's clearance from the nearest terrain, while the resident field
                // can measure it (its samples saturate a few voxels out); in flight, or beyond
                // that, the height over the sampler's surface.
                let clearance_m = w.distance_m_at(camera_m);
                let saturation_m = (f64::from(i8::MAX) - 1.0) / f64::from(DISTANCE_UNITS_PER_VOXEL)
                    * w.config().voxel_size_m;
                if player.mode == PlayerMode::Walk && clearance_m < saturation_m {
                    clearance_m
                } else {
                    w.altitude_m(camera_m)
                }
            }),
            elevation_m: camera_m.length() - radius_m,
            time_text: sky.map_or_else(String::new, |s| clock_text(s.local_time(camera_m))),
            warp: sky.map_or(1.0, Sky::warp),
            brush: self.brush.hud_text(),
            waypoints,
            landmarks,
            notice,
            landmark_list,
            prompts: self.hauler.prompts(ctx),
            aboard: ctx.view.aboard().is_some(),
            on_ground: self.hauler.seen().is_some_and(|s| s.on_ground || s.afloat),
            seated: ctx.view.seat().is_some(),
            chasing: ctx.view.is_chasing(),
            flight: self.hauler.flying(ctx).map(|ship| {
                FlightHud::new(&ship, ctx.view.is_chasing(), |dir| {
                    geometry::project(view_proj, camera_m, camera_m + dir * FAR_M, w, h)
                })
            }),
            course: self.hauler.course_line(ctx),
            map_held: ctx.hologram.is_held(),
            cursor_captured: ctx.shell.cursor_captured,
            pixels_per_point,
            status: ctx.shell.status.clone(),
        }
    }

    /// Sighted landmarks as faint markers, the newest discovery notice, and the list of sighted
    /// and found landmarks when it is open (D70).
    fn hud_landmarks(
        &self,
        ctx: &Ctx,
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
        let camera_m = ctx.view.camera.position.m;
        let view_proj = ctx.view.camera.view_proj();
        let distance = |p: DVec3| way_m(ctx, from, p, radius_m);
        let shows = shows_marks(ctx.view.aboard().is_some(), ctx.view.seat().is_some());
        let mut markers = Vec::new();
        let mut list = d.show_list.then(Vec::new);
        for (e, seen) in d.log() {
            let top = e.dir * (radius_m + e.top_m());
            if shows && seen == Seen::Sighted {
                markers.push(HudLandmark {
                    name: e.name.clone(),
                    marker: geometry::project(view_proj, camera_m, top, w, h),
                    bearing_deg: geometry::bearing_deg(from, top),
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
        let notice = d.notice(ctx.shell.now_s).map(|(n, left)| hud::HudNotice {
            text: n.text.clone(),
            found: n.found,
            fade: left as f32,
        });
        d.record_hud_us(begin.elapsed().as_secs_f64() * 1.0e6);
        (markers, notice, list)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pilot::{Pilot, Wish};

    #[test]
    fn a_key_held_down_acts_once() {
        for (code, want) in [
            (KeyCode::KeyV, Action::ToggleMode),
            (KeyCode::KeyN, Action::DropWaypoint),
            (KeyCode::Tab, Action::CycleWaypoint),
            (KeyCode::Backspace, Action::RemoveWaypoint),
            (KeyCode::KeyB, Action::SwitchBrush),
            (KeyCode::KeyH, Action::ToggleHud),
            (KeyCode::KeyM, Action::ToggleMap),
            (KeyCode::KeyL, Action::ToggleLandmarks),
            (KeyCode::F3, Action::ToggleOverlay),
            (KeyCode::F12, Action::Screenshot),
            (KeyCode::Comma, Action::StepWarp(-1)),
            (KeyCode::Period, Action::StepWarp(1)),
            (KeyCode::Escape, Action::Escape),
        ] {
            assert_eq!(action(code, false), Some(want), "{code:?}");
            assert_eq!(action(code, true), None, "{code:?} repeated");
        }
    }

    #[test]
    fn the_brush_radius_and_the_exposure_follow_a_held_key() {
        for (code, want) in [
            (KeyCode::BracketLeft, Action::StepBrushRadius(-1.0)),
            (KeyCode::BracketRight, Action::StepBrushRadius(1.0)),
            (KeyCode::Minus, Action::StepExposure(-EXPOSURE_STEP_EV)),
            (KeyCode::Equal, Action::StepExposure(EXPOSURE_STEP_EV)),
        ] {
            assert_eq!(action(code, false), Some(want), "{code:?}");
            assert_eq!(action(code, true), Some(want), "{code:?} repeated");
        }
    }

    /// The movement keys stay unbound, so the engine's defaults move the view.
    #[test]
    fn the_movement_keys_are_the_engines() {
        for code in [
            KeyCode::KeyW,
            KeyCode::KeyA,
            KeyCode::KeyS,
            KeyCode::KeyD,
            KeyCode::KeyE,
            KeyCode::KeyQ,
            KeyCode::KeyC,
            KeyCode::Space,
            KeyCode::ShiftLeft,
            KeyCode::ControlLeft,
        ] {
            assert_eq!(action(code, false), None, "{code:?}");
        }
    }

    #[test]
    fn v_in_the_seat_changes_the_view_and_on_foot_the_mode() {
        let seen = crate::pilot::tests::parked();
        let mut pilot = Pilot::default();
        assert_eq!(pilot.press(KeyCode::KeyV, &seen), Some(Some(Wish::Chase)));
        // Nothing in the seat's rules sees the key on foot.
        assert_eq!(action(KeyCode::KeyV, false), Some(Action::ToggleMode));
        assert_eq!(action(KeyCode::KeyV, true), None);
    }

    /// The view ends it by itself with the focus of the window and the seat.
    #[test]
    fn alt_looks_freely_while_it_is_held() {
        let alt = |code, pressed, repeat| {
            looks_freely(&InputEvent::Key {
                code,
                pressed,
                repeat,
            })
        };
        for code in [KeyCode::AltLeft, KeyCode::AltRight] {
            assert_eq!(alt(code, true, false), Some(true));
            assert_eq!(alt(code, false, false), Some(false));
            // One held since before the seat was left begins nothing.
            assert_eq!(alt(code, true, true), None);
        }
        assert_eq!(alt(KeyCode::KeyA, true, false), None);
    }

    #[test]
    fn escape_frees_the_cursor_before_it_quits() {
        let mut shell = Shell {
            cursor_captured: true,
            ..Default::default()
        };
        escape(&mut shell);
        assert!(!shell.cursor_captured && !shell.quit);
        escape(&mut shell);
        assert!(shell.quit);
    }

    #[test]
    fn the_brush_stays_in_its_range_and_names_itself() {
        let mut brush = BrushSettings {
            op: BrushOp::Dig,
            radius_voxels: 3.0,
        };
        assert_eq!(brush.overlay_text(), "dig, 3 voxels");
        brush.switch();
        assert_eq!(brush.overlay_text(), "place rock, 3 voxels");
        assert_eq!(brush.hud_text(), "place rock 3");
        brush.step_radius(-100.0);
        assert_eq!(brush.radius_voxels, BRUSH_RADIUS_MIN_VOXELS);
        brush.step_radius(100.0);
        assert_eq!(brush.radius_voxels, BRUSH_RADIUS_MAX_VOXELS);
        brush.switch();
        assert_eq!(brush.op, BrushOp::Dig);
    }

    #[test]
    fn a_mark_under_a_ship_in_orbit_is_as_far_as_the_ship_is_high() {
        let (up, radius_m) = (DVec3::new(0.0, 0.6, 0.8), 3.0e5);
        let (start, ship) = (up * radius_m, up * (radius_m + 4.0e4));
        assert!((mark_distance_m(false, ship, start, radius_m) - 4.0e4).abs() < 1.0e-6);
        // On foot a hill counts for nothing.
        assert!(mark_distance_m(true, up * (radius_m + 300.0), start, radius_m) < 1.0e-3);
    }

    #[test]
    fn no_mark_hangs_in_a_room() {
        assert!(shows_marks(false, false) && shows_marks(true, true));
        assert!(!shows_marks(true, false));
    }

    #[test]
    fn a_script_starts_on_foot_outside() {
        for test in ["--flight-test", "--orbit-test"] {
            let mut args = GameArgs::default();
            for flag in ["--sit", "--at-main-ship", test] {
                assert!(args.take_flag(flag, &mut std::iter::empty()).unwrap());
            }
            let game = VoxelGame::new(args, 3.0);
            let options = game.hauler.options();
            assert_eq!(options.aboard.as_deref(), Some("outside"));
            assert!(!options.sit && !options.at_main_ship);
        }
    }

    #[test]
    fn there_is_no_discovery_line_without_a_table() {
        let game = VoxelGame::new(GameArgs::default(), 3.0);
        assert!(game.bench_lines().is_empty());
        let rows = game.overlay_rows();
        assert_eq!(rows, [("brush", "dig, 3 voxels".to_string())]);
    }
}
