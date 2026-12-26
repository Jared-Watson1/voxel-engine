//! A second game on the engine, the proof that nothing of `vx_game` is needed to make one (D65):
//! a 10 km planet where every hole dug counts, and a plain box ship to board and fly. The ship
//! code is the engine's: nothing here but the box, its keys and its script.

#[path = "digger/pilot.rs"]
mod pilot;
#[path = "digger/ship.rs"]
mod ship;

use glam::DVec3;
use vx_core::WorldPos;
use vx_engine::ship::model::SpotKind;
use vx_engine::ship::physics::ShipId;
use vx_engine::ship::{Aim, level_pose};
use vx_engine::{
    BenchLine, Ctx, EngineArgs, Game, Handled, InputEvent, PlanetScene, PlayerMode, SceneDesc,
    fixed, geometry,
};
use vx_voxel::{Brush, BrushOp, BrushShape};
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

/// How far away the ground can be dug.
const REACH_M: f64 = 64.0;
/// How far from the player the box stands, and how high its soles start over the ground.
const BOX_AWAY_M: f64 = 10.0;
const DROP_M: f64 = 0.5;

struct Args {
    hole_m: f64,
    fly_test: bool,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            hole_m: 2.0,
            fly_test: false,
        }
    }
}

struct Digger {
    holes: u32,
    radius_m: f64,
    ship: Option<ShipId>,
    placed: bool,
    /// `--fly-test`: the box flies by this script and the player stays out of it.
    script: Option<pilot::Script>,
    /// Its second part.
    trip: Option<pilot::RoundTrip>,
}

impl Game for Digger {
    type Args = Args;
    const TITLE: &'static str = "Digger";
    const USAGE: &'static str = "\
digger: dig holes in a small planet

USAGE: digger [OPTIONS]

OPTIONS:
    --hole-m <m>            radius of a hole, 0.5 to 16 (default 2)
    --seed <n>              another planet (default 7)
    --radius-km <km>        planet radius (default 10)
    --time-of-day <f>       local solar time at the start, fraction of a day (0.25 sunrise)
    --quality <preset>      low, medium, high or ultra
    --size <WxH>            window size in physical pixels (default 1920x1080)
    --screenshot <path>     save a PNG once the world has settled, exit
    --bench-seconds <s>     measure frame times, print the BENCH lines, exit
    --walk-test             walk by script during the measurement
    --fly-test              fly the box by script: up 30 m, 200 m along, down, then
                            by courses to orbit and back; prints BENCH-DIGGER
    --no-overlay            hide the debug overlay of an automated run
    -h, --help              print this help
The other options of the engine work too; `vx_game --help` lists them.

CONTROLS: a left click digs where the view points, hold the right mouse button to look, WASD
walks, Space jumps, Shift sprints, Esc quits. E uses what the view points at: the box's hatch and
its seat, and gets up from the seat. Seated: R starts the engines, W and S speed up and slow down,
A and D turn, Space climbs, C descends, and letting go holds speed and height.";
    const CONTROLS: &'static str = "LMB dig, RMB look, WASD walk, E use the box, R engines, C down";

    fn parse_arg(
        args: &mut Args,
        flag: &str,
        rest: &mut dyn Iterator<Item = String>,
    ) -> anyhow::Result<bool> {
        if flag == "--fly-test" {
            args.fly_test = true;
            return Ok(true);
        }
        if flag != "--hole-m" {
            return Ok(false);
        }
        let hole_m: f64 = rest.next().unwrap_or_default().parse()?;
        anyhow::ensure!(
            (0.5..=16.0).contains(&hole_m),
            "--hole-m must be 0.5 to 16, not {hole_m}"
        );
        args.hole_m = hole_m;
        Ok(true)
    }

    fn scene(_: &EngineArgs, _: &Args) -> SceneDesc {
        SceneDesc {
            seed: Some(7),
            radius_km: Some(10.0),
            lod_levels: Some(8),
        }
    }

    fn scripted(args: &Args) -> bool {
        args.fly_test
    }

    fn init(_: &mut Ctx, args: Args) -> Self {
        Self {
            holes: 0,
            radius_m: args.hole_m,
            ship: None,
            placed: false,
            script: args.fly_test.then(pilot::Script::new),
            trip: None,
        }
    }

    fn scene_ready(&mut self, ctx: &mut Ctx) {
        if ctx.args.no_ships {
            // Nothing to fly.
            ctx.shell.failed |= self.script.is_some();
            ctx.shell.finished |= self.script.is_some();
            return;
        }
        if self.ship.is_none() {
            // Far away until the ground is there to put it on.
            let at = ctx.view.aim().0.m;
            let up = geometry::radial_up(at);
            let away = level_pose(at + up * 1.0e3, up.any_orthonormal_vector());
            self.ship = Some(ctx.ships.spawn(ctx.jobs, ship::model, away));
        }
        ctx.shell.not_yet = !self.placed;
    }

    fn input(&mut self, ctx: &mut Ctx, event: &InputEvent) -> Handled {
        let seated = ctx.view.seat();
        match *event {
            InputEvent::Click {
                button: MouseButton::Left,
                pressed: true,
            } if seated.is_none() => {
                let (eye, direction) = ctx.view.aim();
                if let Some(scene) = ctx.scene.as_deref_mut()
                    && self.dig(scene, eye, direction)
                {
                    self.holes += 1;
                }
            }
            InputEvent::Key {
                code: KeyCode::Escape,
                pressed: true,
                ..
            } => ctx.shell.quit = true,
            InputEvent::Key {
                code: KeyCode::KeyE,
                pressed: true,
                repeat: false,
            } if ctx.view.player.mode == PlayerMode::Walk => self.use_aimed(ctx),
            InputEvent::Key {
                code: KeyCode::KeyR,
                pressed: true,
                repeat: false,
            } if seated.is_some() => {
                let ship = seated.map(|(id, _)| id);
                let low = ship.and_then(|id| ctx.ships.state(id)).is_some_and(|s| {
                    s.afloat > 0.0 || s.hull_on_ground || s.legs.iter().any(|l| l.on_ground)
                });
                if let Some(controls) = ship.and_then(|id| ctx.ships.controls_mut(id)) {
                    // They stop only where nothing can fall.
                    controls.engines = !(controls.engines && low);
                }
            }
            _ => return Handled::No,
        }
        Handled::Yes
    }

    fn fixed_update(&mut self, ctx: &mut Ctx, dt_s: f64) {
        let Some(id) = self.ship.filter(|_| self.placed) else {
            return;
        };
        let Some(state) = ctx.ships.state(id).cloned() else {
            return;
        };
        if let Some(trip) = &mut self.trip {
            let over = ctx.ships.course_over(id);
            if let Some(course) = trip.step(over, &state, dt_s)
                && let Err(why) = ctx.ships.set_course(id, course)
            {
                tracing::error!("no course: {why}");
                ctx.shell.finished = true;
            }
            ctx.shell.finished |= trip.is_over();
            return;
        }
        let seated = ctx.view.seated_in(id);
        let keys = ctx.view.input.axes();
        let Some(controls) = ctx.ships.controls_mut(id) else {
            return;
        };
        match &mut self.script {
            Some(script) if ctx.shell.settled => {
                let up = geometry::radial_up(state.pose.position_m);
                if script.step(&state, (state.height_m, up), dt_s, controls) {
                    if script.landed() {
                        self.trip = Some(pilot::RoundTrip::new(state.pose));
                    } else {
                        ctx.shell.finished = true;
                    }
                }
            }
            Some(_) => {}
            // W and S ask for speed, A and D turn, Space and C climb and descend. Out of the seat
            // no key counts and the ship holds what it was told. The view lets go of the keys
            // when sitting, standing up and losing the focus.
            None if seated => {
                (controls.ahead, controls.turn, controls.up) =
                    (keys.ahead, keys.starboard, keys.up);
            }
            None => (controls.ahead, controls.turn, controls.up) = (0.0, 0.0, 0.0),
        }
    }

    fn update(&mut self, ctx: &mut Ctx, _dt_s: f64) {
        let Some(id) = self.ship else { return };
        if !self.placed && ctx.ships.ready(id) {
            self.placed = self.drop_beside_the_player(ctx, id);
        }
        ctx.shell.not_yet = !self.placed && ctx.ships.error(id).is_none();
    }

    fn ui(&mut self, ctx: &Ctx, egui: &egui::Context) {
        let eye = ctx.view.camera.position.m;
        let text = match ctx.scene.as_deref() {
            Some(scene) => format!(
                "holes {}   altitude {:.0} m",
                self.holes,
                scene.altitude_m(eye)
            ),
            None => ctx.shell.status.clone().unwrap_or_default(),
        };
        egui::Area::new(egui::Id::unique("score"))
            .anchor(egui::Align2::CENTER_TOP, [0.0, 16.0])
            .show(egui, |ui| {
                // Extended: an area keeps the width of its last frame and would wrap a longer text.
                let text = egui::RichText::new(text).size(24.0).strong();
                ui.add(egui::Label::new(text).extend());
            });
    }

    fn bench_lines(&self) -> Vec<BenchLine> {
        let mut line = BenchLine::new("BENCH-DIGGER");
        line.push("holes", self.holes);
        if let Some(script) = &self.script {
            line.push("landed", u8::from(script.landed()))
                .push("touchdown_m_s", fixed(script.touchdown_m_s, 2))
                .push("along_m", fixed(script.along_m, 1))
                .push("highest_m", fixed(script.highest_m, 1));
            let trip = self.trip.as_ref();
            let taken = |s: Option<f64>| fixed(s.unwrap_or(-1.0), 0);
            line.push("orbit_s", taken(trip.and_then(|t| t.up_s)))
                .push("home_s", taken(trip.and_then(|t| t.down_s)))
                .push("orbit_m", fixed(trip.map_or(0.0, |t| t.highest_m), 0))
                .push("home_off_m", fixed(trip.map_or(0.0, |t| t.off_m), 1));
        }
        vec![line]
    }
}

impl Digger {
    /// Uses the spot in view, or gets up from the seat. The hatch stays shut while the engines
    /// run.
    fn use_aimed(&mut self, ctx: &mut Ctx) {
        let engines = self
            .ship
            .and_then(|id| ctx.ships.controls_mut(id))
            .is_some_and(|c| c.engines);
        let allow = |aim: &Aim| !(engines && matches!(aim.what, SpotKind::Door(_)));
        ctx.ships.use_aimed(ctx.view, allow);
    }

    /// Stands the box on the ground ahead of the view, its hatch towards the player, half a metre
    /// over its soles. `false` while the ground there is not yet in.
    fn drop_beside_the_player(&self, ctx: &mut Ctx, id: ShipId) -> bool {
        let Some(scene) = ctx.scene.as_deref() else {
            return false;
        };
        let (eye, view) = ctx.view.aim();
        let up = geometry::radial_up(eye.m);
        let ahead = (view - up * view.dot(up)).normalize_or(up.any_orthonormal_vector());
        let over = WorldPos::body_fixed(eye.m + ahead * BOX_AWAY_M + up * 40.0);
        let Some(ground) = scene.raycast(over, -up, 120.0) else {
            return false;
        };
        // The bow across the player's view puts the starboard hatch towards the player.
        let soles_m = ctx.ships.model(id).map_or(0.0, |m| -m.soles_y_m());
        let origin = ground + up * (soles_m + DROP_M);
        ctx.ships.place(id, level_pose(origin, ahead.cross(up)));
        true
    }

    /// Digs a hole where the ray meets the ground; `false` when it meets none in reach.
    fn dig(&self, scene: &mut PlanetScene, eye: WorldPos, direction: DVec3) -> bool {
        let Some(hit) = scene.raycast(eye, direction, REACH_M) else {
            return false;
        };
        let shape = BrushShape::Sphere {
            centre: WorldPos::body_fixed(hit),
            radius_m: self.radius_m,
        };
        let op = BrushOp::Dig;
        scene.apply_brush(&Brush { shape, op }) > 0
    }
}

fn main() -> anyhow::Result<()> {
    vx_engine::run::<Digger>()
}
