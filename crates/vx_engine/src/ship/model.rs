//! A ship as data (D76): voxel grids placed in ship space, the rooms and openings between them,
//! what moves, what the player can use, and the description the physics reads. A [`ShipModel`] comes from
//! the files of an asset (D83) or from code; the engine meshes, lights and collides it.
//!
//! Ship space is that of `vx_physics`: metres, +X starboard, +Y up, -Z ahead.

use glam::{DQuat, DVec3, UVec3};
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
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PartGrid {
    pub size: UVec3,
    pub paints: Vec<Paint>,
    /// `x + size.x * (y + size.y * z)`.
    pub cells: Vec<u8>,
}

impl PartGrid {
    /// A grid of `size` whose cell at each position is `cell` of it, in the order of `cells`.
    pub fn filled(size: UVec3, paints: Vec<Paint>, cell: impl Fn(UVec3) -> u8) -> Self {
        let mut cells = Vec::with_capacity(size.element_product() as usize);
        for z in 0..size.z {
            for y in 0..size.y {
                cells.extend((0..size.x).map(|x| cell(UVec3::new(x, y, z))));
            }
        }
        Self {
            size,
            paints,
            cells,
        }
    }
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
    /// Corner of cell (0, 0, 0) with its piece at rest, before the piece's [`Rest`].
    pub at_m: DVec3,
    /// Index into [`ShipModel::pieces`].
    pub piece: u16,
    /// Room it stands in, `None` on the outside.
    pub room: Option<u8>,
    /// Blocks the walker and the light. Small things on a wall do not, and what moves cannot.
    pub solid: bool,
    /// The outside of a ship much larger than its rooms, in voxels coarser than the hull's: lit on
    /// its own lattice, and met by neither the walker nor the hull's light. Stands on piece 0.
    pub shell: bool,
}

/// How a piece lies in the ship when it was not drawn along the axes, such as a tilted panel (D100).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Rest {
    /// A unit quaternion, about the ship's origin.
    pub turn: DQuat,
    pub shift_m: DVec3,
}

impl Rest {
    pub fn is_turned(&self) -> bool {
        *self != Self::default()
    }

    pub fn point_out(&self, p: DVec3) -> DVec3 {
        self.turn * p + self.shift_m
    }

    pub fn point_back(&self, p: DVec3) -> DVec3 {
        self.turn.inverse() * (p - self.shift_m)
    }

    /// The box along the ship's axes around the box from `low` to `high` as it lies.
    pub(crate) fn around(&self, low: DVec3, high: DVec3) -> (DVec3, DVec3) {
        let corners = (0..8u8).map(|i| {
            let high_of = [0, 1, 2].map(|k| i >> k & 1 == 1);
            self.point_out(DVec3::select(high_of.into(), high, low))
        });
        corners.fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(a, b), p| {
            (a.min(p), b.max(p))
        })
    }
}

/// Something that moves as one; piece 0 is the ship itself and never moves.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Piece {
    pub name: String,
    /// Applied after the motions, so these run along the piece's own axes, as its blocks lie.
    pub rest: Rest,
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
    /// A thruster's swing, 0 at `min_rad`, 1 at `Swing::full_rad`.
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
    /// Vertical field of view of whoever sits in it, if not that on foot.
    pub view_rad: Option<f64>,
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
    /// Whose faces it lies on, a piece that stands still; its corners are in ship space all the same.
    pub piece: u16,
}

/// Where another ship docks (D99). Two docked ships have their centres in one place, their outward
/// directions against each other and the same up.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Dock {
    /// The door that opens onto it, an index into [`ShipModel::doors`].
    pub door: usize,
    /// Middle of the opening's outer edge, on the level of the floor.
    pub centre_m: DVec3,
    /// Unit directions, at a right angle.
    pub outward: DVec3,
    pub up: DVec3,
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
    pub docks: Vec<Dock>,
    pub seats: Vec<Seat>,
    pub spots: Vec<Spot>,
    pub screens: Vec<Screen>,
    pub slots: Vec<Slot>,
    pub physics: ShipDesc,
}

/// An empty hull of cells of 0.125 m.
impl Default for Hull {
    fn default() -> Self {
        Self {
            grid: PartGrid::default(),
            voxel_m: 0.125,
            at_m: DVec3::ZERO,
            room: Vec::new(),
            inside: Vec::new(),
        }
    }
}

/// A model without hull, rooms or anything else but piece 0, the ship itself.
impl Default for ShipModel {
    fn default() -> Self {
        Self {
            name: String::new(),
            hull: Hull::default(),
            parts: Vec::new(),
            pieces: vec![Piece {
                name: "ship".into(),
                ..Piece::default()
            }],
            rooms: Vec::new(),
            lamps: Vec::new(),
            low_lamps: Vec::new(),
            doors: Vec::new(),
            docks: Vec::new(),
            seats: Vec::new(),
            spots: Vec::new(),
            screens: Vec::new(),
            slots: Vec::new(),
            physics: ShipDesc::default(),
        }
    }
}

impl ShipModel {
    pub(crate) fn rest_of(&self, part: &Part) -> Rest {
        self.pieces[usize::from(part.piece)].rest
    }

    /// Lowest and highest corner of the box around a part at rest.
    pub(crate) fn span_of(&self, part: &Part) -> (DVec3, DVec3) {
        let end = part.at_m + part.grid.size.as_dvec3() * part.voxel_m;
        self.rest_of(part).around(part.at_m, end)
    }

    /// Whether nothing ever moves a piece, so that its parts can be solid.
    pub(crate) fn stands_still(&self, piece: u16) -> bool {
        let is_ramp = |d: &Door| d.ramp.is_some_and(|r| r.piece == piece);
        piece == 0
            || self.pieces[usize::from(piece)].motions.is_empty() && !self.doors.iter().any(is_ramp)
    }

    /// Height of the soles in ship space, legs out and no load; 0 for a ship without legs.
    pub fn soles_y_m(&self) -> f64 {
        let lowest = self.physics.legs.iter().map(|l| l.hip_m.y - l.length_m);
        lowest.reduce(f64::min).unwrap_or(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_grid_is_filled_with_x_fastest() {
        let grid = PartGrid::filled(UVec3::new(2, 2, 2), Vec::new(), |c| {
            (c.x + 2 * c.y + 4 * c.z) as u8
        });
        assert_eq!(grid.cells, [0, 1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn the_soles_are_under_the_lowest_leg() {
        let mut model = ShipModel::default();
        assert_eq!(model.soles_y_m(), 0.0);
        let leg = |hip_y: f64, length_m: f64| vx_physics::Leg {
            hip_m: DVec3::new(0.0, hip_y, 0.0),
            length_m,
            travel_m: 0.2,
            spring_n_m: 1.0e4,
            damping_n_s_m: 1.0e3,
            foot_radius_m: 0.3,
            friction: 0.9,
            deploy_s: 1.0,
        };
        model.physics.legs = vec![leg(0.5, 1.0), leg(1.0, 2.5), leg(0.0, 0.25)];
        assert_eq!(model.soles_y_m(), -1.5);
    }
}
