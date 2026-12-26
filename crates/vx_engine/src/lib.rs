//! The engine of Voxel Engine as a library: the window and its loop, the flags, the view, the
//! planet scene, the debug overlay and the measuring harness that a game builds on (D65). A game
//! implements [`game::Game`] and starts with [`run`].

mod app;
pub mod args;
pub mod control;
pub mod game;
pub mod harness;
pub mod scene;
pub mod ui;

use tracing_subscriber::EnvFilter;
use winit::event_loop::{ControlFlow, EventLoop};

use game::Game;

/// Runs a game: the logs, the command line, the profiler and the event loop until the window
/// closes. An automated run that failed ends the process with its exit code.
pub fn run<G: Game>() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("info,wgpu_core=warn,wgpu_hal=warn,naga=warn")),
        )
        .init();

    let Some((args, game_args)) = game::parse_args::<G>(std::env::args().skip(1))? else {
        println!("{}", G::USAGE);
        return Ok(());
    };

    #[cfg(feature = "profile")]
    let _profiler = harness::profiler::start()?;

    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = app::App::<G>::new(args, game_args);
    event_loop.run_app(&mut app)?;
    match app.exit_code() {
        0 => Ok(()),
        code => std::process::exit(code),
    }
}
