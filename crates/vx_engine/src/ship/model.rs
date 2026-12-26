//! A ship as data (D76): voxel grids placed in ship space, the rooms and openings between them,
//! what moves, what the player can use, and the description the physics reads. A [`ShipModel`] comes from
//! the files of an asset (D83) or from code; the engine meshes, lights and collides it.
//!
//! Ship space is that of `vx_physics`: metres, +X starboard, +Y up, -Z ahead.

use glam::{DVec3, UVec3};
use serde::{Deserialize, Serialize};
use vx_physics::ShipDesc;

/// What a voxel is made of.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Paint {
    /// sRGB.
    pub rgb: [u8; 3],
    pub kind: PaintKind,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PaintKind {
    Solid {
        roughness: f32,
    },
    Glass {
        opacity: f32,
    },
    /// Radiance over colour, 0 to 3.9; it also lights what is around it.
    Glow {
        strength: f32,
    },
    /// A glow that goes out with the ship's lamps.
    Lamp {
        strength: f32,
    },
}

/// A block of voxels. Cell 0 is empty, any other value is `paints[value - 1]`.
#[derive(Debug, Clone, PartialEq)]
pub struct PartGrid {
    pub size: UVec3,
    pub paints: Vec<Paint>,
    /// `x + size.x * (y + size.y * z)`.
    pub cells: Vec<u8>,
}

/// The hull and its rooms: the grid that light and collision work on.
#[derive(Debug, Clone, PartialEq)]
pub struct Hull {
    pub grid: PartGrid,
    /// Edge of a cell.
    pub voxel_m: f64,
    /// Corner of cell (0, 0, 0) in ship space.
    pub at_m: DVec3,
    /// 0 outside, else 1 plus the index of the room the empty cell belongs to. The cells of an
    /// outer doorway split: the layers next to the room are the room's, the outermost is 0, so
    /// that a shut door has a lit side and a side in the open. A door between two rooms splits
    /// likewise into the one and the other.
    pub room: Vec<u8>,
    /// Paint of a solid cell's faces that border a room, same coding as the grid; 0 keeps the
    /// cell's own.
    pub inside: Vec<u8>,
}

/// A finer part placed in the ship: furniture, pipes, legs, engines.
#[derive(Debug, Clone, PartialEq)]
pub struct Part {
    pub name: String,
    pub grid: PartGrid,
    pub voxel_m: f64,
    /// Corner of cell (0, 0, 0) in ship space, with its piece at rest.
    pub at_m: DVec3,
    /// Index into [`ShipModel::pieces`].
    pub piece: u16,
    /// Room it stands in, `None` on the outside.
    pub room: Option<u8>,
    /// Blocks the walker and the light. Small things on a wall do not.
    pub solid: bool,
}

/// Something that moves as one; piece 0 is the ship itself and never moves.
#[derive(Debug, Clone, PartialEq)]
pub struct Piece {
    pub name: String,
    /// Applied in order, the first innermost.
    pub motions: Vec<(Drive, Motion)>,
    /// What the walker bumps into, moving with the piece; its parts are then not `solid`.
    pub blocks: Vec<vx_physics::ShipBox>,
}

/// What moves a piece, a share from 0 to 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Drive {
    /// A door of [`ShipModel::doors`], 1 open.
    Door(usize),
    /// A leg of the physics description, 1 stowed.
    LegStowed(usize),
    /// A leg's strut, 1 pressed in by its whole travel.
    LegPressed(usize),
    /// A thruster's swing, 0 at `min_rad`, 1 at `max_rad`.
    Swing(usize),
    /// A value the game sets with `Ships::set_drive`.
    Game(usize),
}

/// The movement of a piece as its drive goes from 0 to 1.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Motion {
    Slide {
        by_m: DVec3,
    },
    Turn {
        pivot_m: DVec3,
        axis: DVec3,
        from_rad: f64,
        to_rad: f64,
    },
    /// Hidden while the drive is under `above`.
    Show {
        above: f64,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Room {
    pub name: String,
    pub min_m: DVec3,
    pub max_m: DVec3,
}

/// A point light that is only baked.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Lamp {
    pub at_m: DVec3,
    /// Linear colour.
    pub colour: [f32; 3],
    pub strength: f32,
    /// Distance at which its light has fallen to half of `strength`.
    pub reach_m: f32,
}

/// A door, with the ramp that comes out under it, if any.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Door {
    pub name: String,
    /// The doorway: closed to the walker and the light until the door is open. The light is baked
    /// with the door shut.
    pub way: vx_physics::ShipBox,
    /// Unit direction out of the ship.
    pub out: DVec3,
    pub ramp: Option<Ramp>,
    pub open_s: f64,
}

/// A walkway from a door's sill down to the ground. It turns about the sill to meet the ground.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Ramp {
    /// Middle of its upper edge, on the floor's level.
    pub top_m: DVec3,
    /// Middle of its lower edge at rest.
    pub foot_m: DVec3,
    pub width_m: f64,
    /// The piece that shows it; the engine adds the turn that meets the ground.
    pub piece: u16,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Seat {
    pub name: String,
    pub eye_m: DVec3,
    /// Unit direction the seat looks in.
    pub facing: DVec3,
    /// Where the feet stand after getting up.
    pub stand_m: DVec3,
}

/// Something the player can look at and use with one key.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Spot {
    pub target: vx_physics::ShipBox,
    pub what: SpotKind,
    /// From how far.
    pub reach_m: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpotKind {
    Door(usize),
    Seat(usize),
    /// Something of the game's own, by its number.
    Game(usize),
}

/// A rectangle that shows a part of the instrument texture (D90).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Screen {
    /// Lower left, lower right, upper right and upper left corner as the viewer sees it.
    pub corners_m: [DVec3; 4],
    /// The part of the texture: left, top, right, bottom, 0 to 1.
    pub uv: [f32; 4],
    pub room: u8,
}

/// A mount that a module can be fitted to later; nothing reads it yet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Slot {
    pub name: String,
    pub at_m: DVec3,
}

/// A whole ship.
#[derive(Debug, Clone, PartialEq)]
pub struct ShipModel {
    pub name: String,
    pub hull: Hull,
    pub parts: Vec<Part>,
    pub pieces: Vec<Piece>,
    pub rooms: Vec<Room>,
    pub lamps: Vec<Lamp>,
    /// The lights that stay with the lamps off.
    pub low_lamps: Vec<Lamp>,
    pub doors: Vec<Door>,
    pub seats: Vec<Seat>,
    pub spots: Vec<Spot>,
    pub screens: Vec<Screen>,
    pub slots: Vec<Slot>,
    pub physics: ShipDesc,
}
