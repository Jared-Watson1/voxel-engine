//! Voxel Engine: the binary. Window, input, the app loop, the planet world, the sky clock,
//! camera and debug overlay.

mod app;
mod args;
mod bench_line;
mod camera;
mod capture;
mod discovery;
mod edits;
mod exposure;
mod flight;
mod hud;
mod local_air;
mod nav;
mod overlay;
mod player;
mod profiler;
mod report;
mod resolution;
mod river_coverage;
mod river_walk;
mod rivers;
mod shadows;
mod sky;
mod stats;
mod surface_map;
mod vegetation;
mod water_looks;
mod world;

use tracing_subscriber::EnvFilter;
use winit::event_loop::{ControlFlow, EventLoop};

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("info,wgpu_core=warn,wgpu_hal=warn,naga=warn")),
        )
        .init();

    let Some(args) = args::Args::parse(std::env::args().skip(1))? else {
        println!("{}", args::USAGE);
        return Ok(());
    };

    #[cfg(feature = "profile")]
    let _profiler = profiler::start()?;

    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = app::App::new(args);
    event_loop.run_app(&mut app)?;
    match app.exit_code() {
        0 => Ok(()),
        code => std::process::exit(code),
    }
}
