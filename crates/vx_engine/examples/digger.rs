//! A second game on the engine, the proof that nothing of `vx_game` is needed to make one (D65):
//! a 10 km planet where every hole dug counts.

use glam::DVec3;
use vx_core::WorldPos;
use vx_engine::{BenchLine, Ctx, EngineArgs, Game, Handled, InputEvent, PlanetScene, SceneDesc};
use vx_voxel::{Brush, BrushOp, BrushShape};
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

/// How far away the ground can be dug.
const REACH_M: f64 = 64.0;

struct Args {
    hole_m: f64,
}

impl Default for Args {
    fn default() -> Self {
        Self { hole_m: 2.0 }
    }
}

struct Digger {
    holes: u32,
    radius_m: f64,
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
    --no-overlay            hide the debug overlay of an automated run
    -h, --help              print this help
The other options of the engine work too; `vx_game --help` lists them.

CONTROLS: a left click digs where the view points, hold the right mouse button to look, WASD
walks, Space jumps, Shift sprints, Esc quits.";
    const CONTROLS: &'static str = "LMB dig, RMB look, WASD walk, Space jump, Shift sprint";

    fn parse_arg(
        args: &mut Args,
        flag: &str,
        rest: &mut dyn Iterator<Item = String>,
    ) -> anyhow::Result<bool> {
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

    fn init(_: &mut Ctx, args: Args) -> Self {
        Self {
            holes: 0,
            radius_m: args.hole_m,
        }
    }

    fn input(&mut self, ctx: &mut Ctx, event: &InputEvent) -> Handled {
        match *event {
            InputEvent::Click {
                button: MouseButton::Left,
                pressed: true,
            } => {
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
            _ => return Handled::No,
        }
        Handled::Yes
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
        vec![line]
    }
}

impl Digger {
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
