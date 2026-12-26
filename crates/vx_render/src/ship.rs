//! Ships (D76, D77): their meshes in the G-buffer, the lamps, glass and screens after the
//! lighting, and the shadow map fitted to each. Everything comes in as meshes and parameters.

use glam::{Quat, Vec3};

/// Handle of an uploaded ship mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShipHandle(pub u32);

/// Ships drawn in one frame at most; the nearest [`MAX_SHIP_SHADOWS`] cast a shadow.
pub const MAX_SHIPS: usize = 8;
pub const MAX_SHIP_SHADOWS: usize = 2;

/// A ship in a frame.
#[derive(Debug, Clone)]
pub struct ShipDraw {
    pub mesh: ShipHandle,
    /// The ship's origin relative to the camera, metres.
    pub offset_m: Vec3,
    /// Ship axes to body fixed axes.
    pub rotation: Quat,
    /// One per piece of the mesh.
    pub pieces: Vec<PieceDraw>,
    /// Bit per room; the outside is always drawn.
    pub rooms: u64,
    /// 1 lamps on, 0 only the low lights.
    pub lamps: f32,
    /// Illuminance that a light map value of 1 stands for, in the units of `SunLight`.
    pub lamp_scale: f32,
    /// Plants whose foot stands in one of these boxes are not drawn (D91): centre and half size
    /// in ship space.
    pub clear_of_plants: [(Vec3, Vec3); 2],
}

/// A piece's movement from rest in ship space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PieceDraw {
    pub rotation: Quat,
    pub offset_m: Vec3,
    pub visible: bool,
    /// Factor on what its faces glow with, 1 as modelled.
    pub glow: f32,
}

impl Default for PieceDraw {
    fn default() -> Self {
        Self {
            rotation: Quat::IDENTITY,
            offset_m: Vec3::ZERO,
            visible: true,
            glow: 1.0,
        }
    }
}
