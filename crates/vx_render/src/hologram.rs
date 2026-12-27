//! A small hologram of a planet over the finished picture (D104): a globe with marks and lines,
//! drawn with its own brightness whatever the exposure is. It comes in as pixels, points and
//! colours.

use glam::{Quat, Vec3};

/// The planet's picture: six cube faces of `size` by `size` texels, faces and axes as in the
/// surface map. Colours as they show, in sRGB; the last channel is 255 on land and 0 on water.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HologramMap {
    pub size: u32,
    pub texels: Vec<[u8; 4]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkShape {
    Dot,
    Ring,
    Diamond,
    Square,
}

/// A mark, turned to the eye.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HologramMark {
    /// In radii of the planet from its middle, the planet's axes.
    pub at: Vec3,
    pub color: [f32; 3],
    /// Half its width as a share of the globe's radius.
    pub size: f32,
    pub shape: MarkShape,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HologramLine<'a> {
    /// As [`HologramMark::at`].
    pub points: &'a [Vec3],
    pub color: [f32; 3],
    pub dashed: bool,
}

/// The hologram in a frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HologramView<'a> {
    /// Of the globe, in shares of the picture from its upper left corner.
    pub centre: [f32; 2],
    /// Of the globe, as a share of the picture's height.
    pub radius: f32,
    /// From the planet's axes to x right, y up and z to the eye.
    pub rotation: Quat,
    /// 0 to 1 while it opens and closes.
    pub opacity: f32,
    pub marks: &'a [HologramMark],
    pub lines: &'a [HologramLine<'a>],
}

impl HologramView<'_> {
    /// Where a point shows, in shares of a picture `aspect` times as wide as high, and whether the
    /// globe hides it. The hologram has no perspective.
    pub fn project(&self, at: Vec3, aspect: f32) -> ([f32; 2], bool) {
        let p = self.rotation * at;
        let hidden = p.z < 0.0 && p.truncate().length_squared() < 1.0;
        let shown = [
            self.centre[0] + p.x * self.radius / aspect,
            self.centre[1] - p.y * self.radius,
        ];
        (shown, hidden)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_point_behind_the_globe_is_hidden_and_one_beside_it_is_not() {
        let view = HologramView {
            centre: [0.5, 0.6],
            radius: 0.2,
            rotation: Quat::IDENTITY,
            opacity: 1.0,
            marks: &[],
            lines: &[],
        };
        assert_eq!(view.project(Vec3::Z, 2.0), ([0.5, 0.6], false));
        assert!(view.project(Vec3::NEG_Z, 2.0).1);
        let (beside, hidden) = view.project(Vec3::new(1.5, 0.0, -1.0), 2.0);
        assert!((beside[0] - 0.65).abs() < 1.0e-6 && !hidden);
    }
}
