//! Voxel Engine: the binary. The game on `vx_engine`: its bindings, brush, waypoints, landmarks and
//! HUD.

mod aboard;
mod args;
mod discovery;
mod game;
mod hud;
mod pilot;
mod script;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "the game flies the ship from the next step on")
)]
mod ships;
mod waypoints;

fn main() -> anyhow::Result<()> {
    vx_engine::run::<game::VoxelGame>()
}
