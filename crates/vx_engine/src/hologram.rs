//! The planet in the player's hand (D104 to D106): a small globe with marks and lines before the
//! view. What the marks mean is the game's.

use glam::DVec3;
use vx_render::{HologramMap, HologramView};

pub use vx_render::MarkShape;

/// A mark at a place, body fixed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mark {
    pub at_m: DVec3,
    pub color: [f32; 3],
    /// Half its width as a share of the globe's radius.
    pub size: f32,
    pub shape: MarkShape,
}

/// A line through places, body fixed.
#[derive(Debug, Clone, PartialEq)]
pub struct Line {
    pub points_m: Vec<DVec3>,
    pub color: [f32; 3],
    pub dashed: bool,
}

/// Reached through [`Ctx::hologram`](crate::Ctx::hologram).
#[derive(Debug, Default)]
pub struct Hologram {
    held: bool,
}

impl Hologram {
    /// Holds it up, or puts it away.
    pub fn hold(&mut self, held: bool) {
        self.held = held;
    }

    pub fn is_held(&self) -> bool {
        self.held
    }

    /// What it shows from now on. The globe turns so that the direction `faces` is in view.
    pub fn show(&mut self, _marks: Vec<Mark>, _lines: Vec<Line>, _faces: DVec3) {}

    /// Where a place shows in this frame, in shares of the picture from its upper left corner, and
    /// whether the globe hides it. `None` while it is away.
    pub fn on_screen(&self, _at_m: DVec3) -> Option<([f32; 2], bool)> {
        None
    }

    /// The planet's picture, once it is made.
    pub fn picture(&self) -> Option<&HologramMap> {
        None
    }

    pub(crate) fn view(&self) -> Option<HologramView<'_>> {
        None
    }
}
