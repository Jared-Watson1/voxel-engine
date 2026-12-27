//! Voxel Engine: the binary. The game on `vx_engine`: its bindings, brush, waypoints, landmarks and
//! HUD.

mod aboard;
mod args;
mod company;
mod courses;
mod discovery;
mod game;
mod hud;
mod map;
mod mothership;
mod pilot;
mod script;
mod ships;
mod waypoints;

fn main() -> anyhow::Result<()> {
    vx_engine::run::<game::VoxelGame>()
}
