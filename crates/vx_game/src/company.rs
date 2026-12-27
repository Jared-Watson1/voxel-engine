//! The other ships at the main ship (D107, D108), which hang there for the look.

use glam::DVec3;
use vx_core::Pose;
use vx_engine::Ctx;

/// The ships that hang about the main ship.
#[derive(Debug, Default)]
pub struct Company {}

impl Company {
    /// Keeps the ships about the main ship at `main_ship`, and takes them away without one.
    /// `hatch_m` is where the hauler docks, body fixed.
    pub fn update(&mut self, _ctx: &mut Ctx, _main_ship: Option<Pose>, _hatch_m: Option<DVec3>) {}
}
