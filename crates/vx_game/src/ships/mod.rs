//! The ships of this game (D76, D83): where their files lie, and the numbers that their sheets
//! leave to the game.

pub mod cockpit_shell;
pub mod instruments;
pub mod path;
#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};

/// The folder of the hauler, for `vx_engine::ship::load`, below the folder of the assets.
pub fn hauler_path(assets_dir: &Path) -> PathBuf {
    assets_dir.join("models/hauler")
}

/// The folder of the main ship (D98).
pub fn mothership_path(assets_dir: &Path) -> PathBuf {
    assets_dir.join("models/mothership")
}

/// Numbers of `SpotKind::Game`.
pub mod spot {
    /// The switch by the door for the lamps of the rooms.
    pub const LAMPS: usize = 0;
}

/// Numbers of `Drive::Game`.
pub mod drive {
    /// The ball turret: 0 drawn in, 1 let out below the belly.
    pub const TURRET: usize = 0;
    /// The levers of the switch panel, 0 down, 1 up: flight computer, legs, ball, screen, pump,
    /// cooling, lamps.
    pub const LEVERS: std::ops::Range<usize> = 1..8;
}
