//! What a game is to the engine: a type that implements [`Game`]. The engine owns the window, the
//! loop and the planet; it calls the game's hooks with a [`Ctx`] and serves what they ask for in
//! [`Shell`] (D65).

use std::path::PathBuf;

use vx_core::JobSystem;
use vx_render::Renderer;
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

use crate::args::EngineArgs;
use crate::control::ViewController;
use crate::harness::bench_line::BenchLine;
use crate::hologram::Hologram;
use crate::scene::PlanetScene;
use crate::ship::Ships;

/// A game on the engine. Every hook runs on the main thread, so none reads files or generates
/// (D9). In an automated run no input reaches the game.
pub trait Game: Sized + 'static {
    /// The game's own command line options.
    type Args: Default;
    /// The window's title.
    const TITLE: &'static str;
    /// The text of `--help` and of a rejected flag, the engine's flags included.
    const USAGE: &'static str;
    /// The line of key help at the foot of the debug overlay.
    const CONTROLS: &'static str = "";

    /// Takes a flag the engine does not know, and its value from `rest`; `Ok(false)` rejects it.
    fn parse_arg(
        _args: &mut Self::Args,
        _flag: &str,
        _rest: &mut dyn Iterator<Item = String>,
    ) -> anyhow::Result<bool> {
        Ok(false)
    }

    /// The run is automated by the game's own script: it ignores input, measures at the High
    /// preset and waits for the world to settle, then runs until the game sets
    /// [`Shell::finished`], which prints the report and exits. Read once after parsing.
    fn scripted(_args: &Self::Args) -> bool {
        false
    }

    /// Pictures and measurements use the exposure that players have, the automatic one, unless
    /// `--exposure` fixes it. Without this they are fixed, so that they compare.
    const AUTO_EXPOSURE: bool = false;

    /// The planet the game wants, read once before the window opens.
    fn scene(_engine: &EngineArgs, _args: &Self::Args) -> SceneDesc {
        SceneDesc::default()
    }

    /// The window is open; the planet is still loading, so `ctx.scene` is `None`.
    fn init(ctx: &mut Ctx, args: Self::Args) -> Self;

    /// A new or rebuilt world is in place. The view stands in the first one; after a rebuild the
    /// camera and the feet keep their coordinates, which may lie under the new ground or far
    /// above it. An edit that changes only how the world is drawn does not come here. `--warp`,
    /// the warp 0 of automated runs and a scripted flight are applied after this hook and win over
    /// what it set.
    fn scene_ready(&mut self, _ctx: &mut Ctx) {}

    /// Input that egui took neither for the debug overlay nor for the game's own widgets, which
    /// share one context; Tab and the loss of the focus always come here. [`Handled::No`] leaves a
    /// key, a scroll or a look to the engine: the movement keys move the view, a scroll scales
    /// the fly speed and a look turns the view. The right button makes the mouse look whatever the
    /// answer to its click, unless the hook clears [`Shell::looking`].
    ///
    /// A game that takes over the movement keys calls `ctx.view.release_keys()` at that moment:
    /// the view never sees the release of a key answered with [`Handled::Yes`], so a key held
    /// until then would keep the walker walking. [`ViewController::sit`] and
    /// [`ViewController::stand_up`] do it by themselves.
    fn input(&mut self, _ctx: &mut Ctx, _event: &InputEvent) -> Handled {
        Handled::No
    }

    /// A fixed step of `dt_s`, in real time whatever the warp of the sky. The ships have just taken
    /// the same step (D81) and, in walk mode, the player after them; the camera moves to its eye
    /// after the last step of the frame. The hook also runs before there is a world, in fly mode
    /// and during a scripted flight, when the player takes no step. A frame runs at most 8 steps
    /// and drops the time beyond them. [`Shell::now_s`] is wall time and must not enter a
    /// simulation (rule 8).
    fn fixed_update(&mut self, _ctx: &mut Ctx, _dt_s: f64) {}

    /// Once per frame, after the view moved and the scene streamed around it.
    fn update(&mut self, _ctx: &mut Ctx, _dt_s: f64) {}

    /// Draws the game's interface, under the debug overlay. egui may run it more than once in a
    /// frame, and [`Shell`] is only read here: store a click and act on it in [`Game::update`],
    /// and count nothing per call.
    fn ui(&mut self, _ctx: &Ctx, _egui: &egui::Context) {}

    /// Draws the instruments that the ships' screens show (D90), on a context of its own of 2048 x
    /// 1024 points. Called at most every 45 ms while a ship with screens is within 6 m of the eye;
    /// `false` leaves the texture as it is.
    fn panel(&mut self, _ctx: &Ctx, _egui: &egui::Context) -> bool {
        false
    }

    /// Rows of the debug overlay, each a label and its text.
    fn overlay_rows(&self) -> Vec<(&'static str, String)> {
        Vec::new()
    }

    /// The game's lines of the benchmark report, printed after BENCH-STREAM.
    fn bench_lines(&self) -> Vec<BenchLine> {
        Vec::new()
    }
}

/// What a hook works with.
pub struct Ctx<'a> {
    /// `None` until the startup thread has handed over a world.
    pub scene: Option<&'a mut PlanetScene>,
    pub view: &'a mut ViewController,
    /// The ships, which outlive a rebuilt world.
    pub ships: &'a mut Ships,
    /// The planet in the player's hand (D104), away until the game holds it.
    pub hologram: &'a mut Hologram,
    pub renderer: &'a mut Renderer,
    /// The workers for heavy work (D9), shared with the engine. A game spawns its jobs under
    /// [`STAGE_GAME`](crate::STAGE_GAME), with a `Priority` and a `CancelToken` of `vx_core`.
    pub jobs: &'a JobSystem,
    /// The command line, with the game's [`SceneDesc`] filled in where no flag was given.
    pub args: &'a EngineArgs,
    pub shell: &'a mut Shell,
}

/// What a game may ask of the window and the loop, and what it may know of them. The engine
/// serves a change as soon as the hook that made it returns; [`Game::ui`] only reads.
#[derive(Debug, Default)]
pub struct Shell {
    /// The cursor is locked and hidden and mouse motion turns the view. A grab the window
    /// refuses reads `false` again after the hook.
    pub cursor_captured: bool,
    /// The right mouse button is held, which turns the view as well.
    pub looking: bool,
    pub show_overlay: bool,
    /// Request: leave the loop.
    pub quit: bool,
    /// Request: save a screenshot.
    pub capture: bool,
    /// Request: save a screenshot to this path and go on. Several in a row are taken in turn.
    pub capture_to: Option<PathBuf>,
    /// Request of a scripted run: print the report and exit. Held back while a capture is
    /// still being taken.
    pub finished: bool,
    /// A scripted run did not do what it set out to: the program exits with an error code.
    pub failed: bool,
    /// While set, an automated run waits as it does for the world, up to its time limit: the game
    /// has something of its own to load.
    pub not_yet: bool,
    /// Request: stops to add to the exposure.
    pub exposure_step_ev: f32,
    /// Seconds since the start.
    pub now_s: f64,
    /// A measurement or capture run, which ignores input and exits by itself.
    pub automated: bool,
    /// The world of an automated run has settled or the wait for it is over; always `false` in
    /// an interactive run, which does not wait.
    pub settled: bool,
    /// The progress of the startup while there is no world, or "startup failed: " and the error.
    pub status: Option<String>,
}

/// The requests of one hook.
#[derive(Debug, Default, Clone, PartialEq)]
pub(crate) struct Requests {
    pub(crate) quit: bool,
    pub(crate) capture: bool,
    pub(crate) capture_to: Option<PathBuf>,
    pub(crate) finished: bool,
    pub(crate) exposure_step_ev: f32,
}

impl Shell {
    /// Takes the requests and clears them, so each is served once.
    pub(crate) fn take_requests(&mut self) -> Requests {
        Requests {
            quit: std::mem::take(&mut self.quit),
            capture: std::mem::take(&mut self.capture),
            capture_to: self.capture_to.take(),
            finished: std::mem::take(&mut self.finished),
            exposure_step_ev: std::mem::take(&mut self.exposure_step_ev),
        }
    }
}

/// Input as a game sees it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum InputEvent {
    Key {
        code: KeyCode,
        pressed: bool,
        /// The key is held down and the system repeats it.
        repeat: bool,
    },
    Click {
        button: MouseButton,
        pressed: bool,
    },
    Scroll {
        lines: f64,
    },
    /// The mouse moved while it turns the view; [`Handled::Yes`] keeps the view still.
    Look {
        dx_px: f64,
        dy_px: f64,
    },
    /// The window lost the focus; the engine has released the keys and freed the cursor.
    FocusLost,
}

/// Whether a game took an input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Handled {
    Yes,
    No,
}

/// The planet a game asks for. Each field wins over the config files, also after an edit of them
/// while playing, and loses to its command line flag. The radius applies on top of a `--planet`
/// preset, as `--radius-km` does.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct SceneDesc {
    pub seed: Option<u64>,
    pub radius_km: Option<f64>,
    pub lod_levels: Option<u32>,
}

/// Parses a command line into the engine's and the game's options; `None` for `--help`.
pub fn parse_args<G: Game>(
    it: impl Iterator<Item = String>,
) -> anyhow::Result<Option<(EngineArgs, G::Args)>> {
    let mut game = G::Args::default();
    let engine = EngineArgs::parse_with(it, G::USAGE, &mut |flag, rest| {
        G::parse_arg(&mut game, flag, rest)
    })?;
    Ok(engine.map(|mut engine| {
        engine.auto_exposure |= G::AUTO_EXPOSURE && engine.exposure_ev.is_none();
        (engine, game)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_are_served_once() {
        let mut shell = Shell {
            quit: true,
            capture: true,
            capture_to: Some(PathBuf::from("a.png")),
            finished: true,
            exposure_step_ev: 0.5,
            cursor_captured: true,
            show_overlay: true,
            ..Default::default()
        };
        let asked = shell.take_requests();
        assert_eq!(
            asked,
            Requests {
                quit: true,
                capture: true,
                capture_to: Some(PathBuf::from("a.png")),
                finished: true,
                exposure_step_ev: 0.5
            }
        );
        assert_eq!(shell.take_requests(), Requests::default());
        // The state of the window and the overlay is no request and stays.
        assert!(shell.cursor_captured && shell.show_overlay);
    }

    struct Lives;

    impl Game for Lives {
        type Args = u32;
        const TITLE: &'static str = "Lives";
        const USAGE: &'static str = "lives usage";
        fn parse_arg(
            lives: &mut u32,
            flag: &str,
            rest: &mut dyn Iterator<Item = String>,
        ) -> anyhow::Result<bool> {
            if flag != "--lives" {
                return Ok(false);
            }
            *lives = rest.next().unwrap_or_default().parse()?;
            Ok(true)
        }
        fn scene(_: &EngineArgs, lives: &u32) -> SceneDesc {
            SceneDesc {
                seed: Some(u64::from(*lives)),
                radius_km: Some(10.0),
                lod_levels: Some(8),
            }
        }
        fn init(_: &mut Ctx, _: u32) -> Self {
            Self
        }
    }

    fn parse(s: &str) -> anyhow::Result<Option<(EngineArgs, u32)>> {
        parse_args::<Lives>(s.split_whitespace().map(String::from))
    }

    #[test]
    fn a_picture_has_the_exposure_the_game_asks_for() {
        struct Bright;
        impl Game for Bright {
            type Args = ();
            const TITLE: &'static str = "Bright";
            const USAGE: &'static str = "";
            const AUTO_EXPOSURE: bool = true;
            fn init(_: &mut Ctx, (): ()) -> Self {
                Self
            }
        }
        let automatic = |s: &str| {
            let flags = s.split_whitespace().map(String::from);
            let (args, ()) = parse_args::<Bright>(flags).unwrap().unwrap();
            args.auto_exposure
        };
        assert!(automatic("--screenshot a.png"));
        assert!(!automatic("--screenshot a.png --exposure 1"));
        let (args, _) = parse("--screenshot a.png").unwrap().unwrap();
        assert!(!args.auto_exposure);
    }

    #[test]
    fn a_game_is_scripted_only_when_it_says_so() {
        assert!(!Lives::scripted(&3));
    }

    #[test]
    fn a_flag_wins_over_the_scene_of_the_game() {
        let (args, lives) = parse("--lives 3 --radius-km 50").unwrap().unwrap();
        assert_eq!(lives, 3);
        let desc = Lives::scene(&args, &lives);
        let args = args.with_scene(desc);
        assert_eq!(args.radius_km, Some(50.0));
        assert_eq!((args.seed, args.lod_levels), (Some(3), Some(8)));
        // A game without a wish leaves the config files alone.
        let (args, _) = parse("").unwrap().unwrap();
        let args = args.with_scene(SceneDesc::default());
        assert!(args.radius_km.is_none() && args.seed.is_none() && args.lod_levels.is_none());
    }

    #[test]
    fn a_flag_neither_knows_is_rejected_with_the_usage_of_the_game() {
        let err = parse("--live 3").unwrap_err().to_string();
        assert_eq!(err, "unknown option --live\n\nlives usage");
        assert!(parse("--help").unwrap().is_none());
    }
}
