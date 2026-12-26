//! The ship of the tests: a closed box of one room with a lamp, a screen and, if asked for, a
//! window with its pane, and the ray cast that says where the sun must fall.

use glam::Vec3;
use vx_core::ship_mesh::{FLAG_INSIDE, LIGHT_UV_PER_TEXEL, STRENGTH_ONE, rgb9e5};
use vx_core::{FaceKind, ShipLightMap, ShipMesh, ShipRange, ShipVertex};

/// The room's corners in ship space; its floor is at 0.
pub const ROOM: (Vec3, Vec3) = (Vec3::new(-2.0, 0.0, -2.0), Vec3::new(2.0, 2.5, 2.0));
/// Thickness of the hull.
pub const WALL: f32 = 0.25;
/// The window in the +X wall: from and to in y and z.
pub const WINDOW: ([f32; 2], [f32; 2]) = ([1.0, -0.5], [2.0, 0.5]);
/// Opacity of the window's pane.
pub const PANE: f32 = 51.0 / 255.0;
/// The outside of the hull in sRGB; the room is the same white.
pub const WHITE: [u8; 3] = [230, 230, 230];
/// The cube on the roof, the ship's second piece.
pub const CUBE: (Vec3, Vec3) = (Vec3::new(-0.5, 3.2, -0.5), Vec3::new(0.5, 4.2, 0.5));
pub const RADIUS_M: f32 = 4.5;
/// The screen on the -X wall: its corner and its width along -z.
pub const SCREEN: (Vec3, f32, f32) = (Vec3::new(-1.98, 1.0, 0.8), 1.6, 0.8);

#[derive(Clone, Copy)]
struct Look {
    kind: FaceKind,
    rgb: [u8; 3],
    strength: u8,
    inside: bool,
}

const HULL: Look = Look {
    kind: FaceKind::Solid,
    rgb: WHITE,
    strength: 0,
    inside: false,
};
const IN: Look = Look {
    inside: true,
    ..HULL
};

/// The window's pane as seen from the room.
const PANE_IN: Look = Look {
    kind: FaceKind::Glass,
    rgb: [120, 160, 170],
    strength: (PANE * 255.0 + 0.5) as u8,
    inside: true,
};

#[derive(Default)]
struct Builder {
    vertices: Vec<ShipVertex>,
    indices: Vec<u32>,
    ranges: Vec<ShipRange>,
}

impl Builder {
    /// A rectangle facing along `axis` from corner `lo` to `hi`, which agree on that axis.
    fn face(&mut self, axis: usize, positive: bool, lo: Vec3, hi: Vec3, look: Look) {
        let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
        let first = self.vertices.len() as u32;
        let turn = if positive {
            [(0, 0), (1, 0), (1, 1), (0, 1)]
        } else {
            [(0, 0), (0, 1), (1, 1), (1, 0)]
        };
        for (db, dc) in turn {
            let mut p = lo;
            p[b] = if db == 1 { hi[b] } else { lo[b] };
            p[c] = if dc == 1 { hi[c] } else { lo[c] };
            // The middle of the half of the map of the face's side.
            let texel = if look.inside { 6 } else { 2 } * LIGHT_UV_PER_TEXEL;
            let mut light_uv = [texel, 2 * LIGHT_UV_PER_TEXEL];
            if look.kind == FaceKind::Screen {
                // On +X: left is +z, down is -y.
                light_uv = [65535 * (1 - dc) as u16, 65535 * (1 - db) as u16];
            }
            self.vertices.push(ShipVertex {
                position_m: p.to_array(),
                rgb: look.rgb,
                face: (2 * axis + usize::from(!positive)) as u8,
                kind: look.kind as u8,
                roughness: 200,
                strength: look.strength,
                flags: if look.inside { FLAG_INSIDE } else { 0 },
                light_uv,
            });
        }
        self.indices.extend([0, 1, 2, 0, 2, 3].map(|i| first + i));
    }

    /// The box from `lo` to `hi`, its faces turned out or, for a room, in.
    fn cuboid(&mut self, lo: Vec3, hi: Vec3, out: bool, skip_px: bool, look: Look) {
        for axis in 0..3 {
            for positive in [true, false] {
                if skip_px && axis == 0 && positive {
                    continue;
                }
                let (mut a, mut b) = (lo, hi);
                if positive {
                    a[axis] = hi[axis];
                } else {
                    b[axis] = lo[axis];
                }
                self.face(axis, positive == out, a, b, look);
            }
        }
    }

    /// The +X wall at `x` with the window's hole.
    fn holed(&mut self, x: f32, positive: bool, lo: Vec3, hi: Vec3, look: Look) {
        let ([y0, z0], [y1, z1]) = WINDOW;
        for ((ya, yb), (za, zb)) in [
            ((lo.y, y0), (lo.z, hi.z)),
            ((y1, hi.y), (lo.z, hi.z)),
            ((y0, y1), (lo.z, z0)),
            ((y0, y1), (z1, hi.z)),
        ] {
            let (a, b) = (Vec3::new(x, ya, za), Vec3::new(x, yb, zb));
            self.face(0, positive, a, b, look);
        }
    }

    /// Ends a range with the indices since the last one.
    fn range(&mut self, piece: u16, room: Option<u8>, glass: bool) {
        let first_index = self
            .ranges
            .last()
            .map_or(0, |r| r.first_index + r.index_count);
        self.ranges.push(ShipRange {
            piece,
            room,
            glass,
            grid_corner_m: [-2.25, -0.25, -2.25],
            voxel_m: 0.25,
            first_index,
            index_count: self.indices.len() as u32 - first_index,
        });
    }
}

/// The ship: the hull and its room 0 as piece 0, the cube on the roof as piece 1. The baked map
/// gives the room's faces one unit of the lamps and none of the sky, the hull all of the sky.
pub fn ship(window: bool) -> ShipMesh {
    let mut m = Builder::default();
    let (lo, hi) = ROOM;
    let (out_lo, out_hi) = (lo - WALL, hi + WALL);
    m.cuboid(out_lo, out_hi, true, window, HULL);
    if window {
        m.holed(out_hi.x, true, out_lo, out_hi, HULL);
    }
    m.range(0, None, false);

    m.cuboid(lo, hi, false, window, IN);
    if window {
        m.holed(hi.x, false, lo, hi, IN);
        let ([y0, z0], [y1, z1]) = WINDOW;
        let (a, b) = (Vec3::new(hi.x, y0, z0), Vec3::new(out_hi.x, y1, z1));
        for axis in [1, 2] {
            for positive in [true, false] {
                // The faces of the hole look into it.
                let (mut p, mut q) = (a, b);
                if positive {
                    q[axis] = a[axis];
                } else {
                    p[axis] = b[axis];
                }
                m.face(axis, positive, p, q, IN);
            }
        }
    }
    let lamp = Look {
        kind: FaceKind::Lamp,
        strength: 3 * STRENGTH_ONE,
        ..IN
    };
    let y = hi.y - 0.01;
    m.face(
        1,
        false,
        Vec3::new(-0.3, y, -0.3),
        Vec3::new(0.3, y, 0.3),
        lamp,
    );
    let (corner, width, height) = SCREEN;
    let screen = Look {
        kind: FaceKind::Screen,
        ..IN
    };
    m.face(
        0,
        true,
        corner - Vec3::new(0.0, 0.0, width),
        corner + Vec3::new(0.0, height, 0.0),
        screen,
    );
    m.range(0, Some(0), false);

    m.cuboid(CUBE.0, CUBE.1, true, false, HULL);
    m.range(1, None, false);

    if window {
        let ([y0, z0], [y1, z1]) = WINDOW;
        let x = hi.x + 0.5 * WALL;
        let (a, b) = (Vec3::new(x, y0, z0), Vec3::new(x, y1, z1));
        let glass = Look {
            inside: false,
            ..PANE_IN
        };
        m.face(0, true, a, b, glass);
        m.range(0, None, true);
        m.face(0, false, a, b, PANE_IN);
        m.range(0, Some(0), true);
    }
    let texels = |outside: u32, inside: u32| -> Vec<u32> {
        (0..32)
            .map(|i| if i % 8 < 4 { outside } else { inside })
            .collect()
    };
    ShipMesh {
        vertices: m.vertices,
        indices: m.indices,
        ranges: m.ranges,
        light: ShipLightMap {
            size: (8, 4),
            lamps: texels(0, rgb9e5([1.0, 0.8, 0.6])),
            low: texels(0, 0),
            openness: texels(255, 0).iter().map(|&o| o as u8).collect(),
        },
        pieces: 2,
        centre_m: [0.0, 1.8, 0.0],
        radius_m: RADIUS_M,
    }
}

/// Height of the step of the pane of [`stepped`].
pub const STEP_Y: f32 = 1.5;

/// The ship without a pane, and with one that steps out by half the wall below [`STEP_Y`], as the
/// slanted windows of voxel ships do: its sides towards the room and the top of the step outside.
pub fn stepped() -> [ShipMesh; 2] {
    let mut open = ship(true);
    open.ranges.truncate(open.ranges.len() - 2);
    let mut m = Builder {
        vertices: open.vertices.clone(),
        indices: open.indices.clone(),
        ranges: Vec::new(),
    };
    let first_index = m.indices.len() as u32;
    let ([y0, z0], [y1, z1]) = WINDOW;
    let (near, far) = (ROOM.1.x + 0.03, ROOM.1.x + 0.03 + 0.5 * WALL);
    let at = Vec3::new;
    m.face(0, false, at(near, STEP_Y, z0), at(near, y1, z1), PANE_IN);
    m.face(1, false, at(near, STEP_Y, z0), at(far, STEP_Y, z1), PANE_IN);
    m.face(0, false, at(far, y0, z0), at(far, STEP_Y, z1), PANE_IN);
    let inside = m.indices.len() as u32 - first_index;
    let glass = Look {
        inside: false,
        ..PANE_IN
    };
    let thick = Vec3::X * 0.25 * WALL;
    let (from, to) = (at(near, STEP_Y, z0), at(far, STEP_Y, z1));
    m.face(1, true, from + thick, to + thick, glass);
    let outside = m.indices.len() as u32 - first_index - inside;
    let mut stepped = ShipMesh {
        indices: m.indices,
        vertices: m.vertices,
        ..open.clone()
    };
    for (room, first_index, index_count) in [
        (Some(0), first_index, inside),
        (None, first_index + inside, outside),
    ] {
        stepped.ranges.push(ShipRange {
            room,
            glass: true,
            first_index,
            index_count,
            ..open.ranges[0]
        });
    }
    [open, stepped]
}

/// Where the ray from `from` along `along` enters and leaves the box; `None` past it.
fn crossing(from: Vec3, along: Vec3, lo: Vec3, hi: Vec3) -> Option<(f32, f32)> {
    let (a, b) = ((lo - from) / along, (hi - from) / along);
    let (near, far) = (a.min(b).max_element(), a.max(b).min_element());
    (near <= far && far > 0.0).then_some((near, far))
}

/// Whether the sun along `sun` reaches `at` in the room through the window; `None` within
/// `margin` of the edge of the light.
pub fn sun_in_room(at: Vec3, sun: Vec3, margin: f32) -> Option<bool> {
    let through = |grow: f32| {
        let ([y0, z0], [y1, z1]) = WINDOW;
        [ROOM.1.x, ROOM.1.x + WALL].iter().all(|x| {
            let q = at + sun * ((x - at.x) / sun.x);
            q.y > y0 - grow && q.y < y1 + grow && q.z > z0 - grow && q.z < z1 + grow
        })
    };
    let (sure, possible) = (through(-margin), through(margin));
    (sure == possible).then_some(sure)
}

/// Whether the hull stands between `at` on the ground and the sun; `None` within `margin` of the
/// shadow's edge.
pub fn hull_shades(at: Vec3, sun: Vec3, margin: f32) -> Option<bool> {
    let hit = |grow: f32| {
        let (lo, hi) = (ROOM.0 - WALL - grow, ROOM.1 + WALL + grow);
        crossing(at, sun, lo, hi).is_some()
    };
    let (sure, possible) = (hit(-margin), hit(margin));
    (sure == possible).then_some(sure)
}
