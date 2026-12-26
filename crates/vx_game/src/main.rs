//! Voxel Engine: the binary. Window, input, the app loop, the planet world, the sky clock,
//! camera and debug overlay.

mod app;
mod args;
mod discovery;
mod game;
mod hud;
mod waypoints;

use game::VoxelGame;
use tracing_subscriber::EnvFilter;
use vx_engine::game::parse_args;
use winit::event_loop::{ControlFlow, EventLoop};

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("info,wgpu_core=warn,wgpu_hal=warn,naga=warn")),
        )
        .init();

    let Some((args, game_args)) = parse_args::<VoxelGame>(std::env::args().skip(1))? else {
        println!("{}", args::USAGE);
        return Ok(());
    };

    #[cfg(feature = "profile")]
    let _profiler = vx_engine::harness::profiler::start()?;

    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = app::App::<VoxelGame>::new(args, game_args);
    event_loop.run_app(&mut app)?;
    match app.exit_code() {
        0 => Ok(()),
        code => std::process::exit(code),
    }
}
