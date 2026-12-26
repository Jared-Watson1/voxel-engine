//! Voxel Engine: the binary. The game on `vx_engine`: its bindings, brush, waypoints, landmarks and
//! HUD.

mod args;
mod discovery;
mod game;
mod hud;
mod waypoints;

fn main() -> anyhow::Result<()> {
    vx_engine::run::<game::VoxelGame>()
}
