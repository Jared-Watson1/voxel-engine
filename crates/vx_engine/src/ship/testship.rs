//! A box ship for tests and for trying the engine without an asset, and one of the hauler's size
//! for timings.

use glam::{DVec3, UVec3};
use vx_physics::{AirShape, Handling, ShipBox, ShipDesc, Tank};

use super::model::{
    Door, Drive, Hull, Lamp, Motion, Paint, PaintKind, Part, PartGrid, Piece, Ramp, Rest, Room,
    Screen, Seat, ShipModel, Spot, SpotKind,
};

pub(crate) const VOXEL_M: f64 = 0.125;
/// Cells of the hull: 24 wide, 18 high and 52 long inside, walls of 2, a partition of 2 between
/// the front room (16 long) and the back room (34 long).
pub(crate) const SIZE: UVec3 = UVec3::new(28, 22, 56);
pub(crate) const AT_M: DVec3 = DVec3::new(-1.75, 0.0, -3.0);
pub(crate) const FRONT: u8 = 0;
pub(crate) const BACK: u8 = 1;
/// The doorway in the partition: columns, rows and layers of the hull, 1.25 m wide.
pub(crate) const PASSAGE: [std::ops::Range<u32>; 3] = [6..16, 2..18, 18..20];
/// The outer door, starboard in the back room.
pub(crate) const HATCH: [std::ops::Range<u32>; 3] = [26..28, 2..18, 36..46];
/// The window in the port wall of the front room.
pub(crate) const WINDOW: [std::ops::Range<u32>; 3] = [0..2, 10..16, 6..14];

const HULL: u8 = 1;
const INNER: u8 = 2;
const GLASS: u8 = 3;
const PANEL: u8 = 4;

pub(crate) fn solid(rgb: [u8; 3]) -> Paint {
    Paint {
        rgb,
        kind: PaintKind::Solid { roughness: 0.7 },
    }
}

/// Middle of a block of hull cells in ship space, and its half size.
pub(crate) fn block_m(block: &[std::ops::Range<u32>; 3]) -> ShipBox {
    let low = DVec3::from_array([0, 1, 2].map(|k| f64::from(block[k].start)));
    let high = DVec3::from_array([0, 1, 2].map(|k| f64::from(block[k].end)));
    ShipBox {
        centre_m: AT_M + (low + high) * 0.5 * VOXEL_M,
        half_m: (high - low) * 0.5 * VOXEL_M,
    }
}

pub(crate) fn filled(size: UVec3, paints: Vec<Paint>, cell: impl Fn(UVec3) -> u8) -> PartGrid {
    let mut cells = Vec::with_capacity(size.element_product() as usize);
    for z in 0..size.z {
        for y in 0..size.y {
            for x in 0..size.x {
                cells.push(cell(UVec3::new(x, y, z)));
            }
        }
    }
    PartGrid {
        size,
        paints,
        cells,
    }
}

fn within(block: &[std::ops::Range<u32>; 3], c: UVec3) -> bool {
    (0..3).all(|k| block[k].contains(&c[k]))
}

fn part(name: &str, grid: PartGrid, at_m: DVec3, room: Option<u8>, solid: bool) -> Part {
    Part {
        name: name.into(),
        grid,
        voxel_m: 1.0 / 32.0,
        at_m,
        piece: 0,
        room,
        solid,
        shell: false,
    }
}

/// Two rooms with an open passage, a shut outer door with a ramp, a window, one lamp in the back
/// room, a table and a seat.
pub(crate) fn test_ship() -> ShipModel {
    let paints = vec![
        solid([185, 176, 157]),
        solid([200, 190, 160]),
        Paint {
            rgb: [44, 90, 112],
            kind: PaintKind::Glass { opacity: 0.4 },
        },
        solid([90, 80, 60]),
    ];
    let interior =
        |c: UVec3| (2..26).contains(&c.x) && (2..20).contains(&c.y) && (2..54).contains(&c.z);
    let grid = filled(SIZE, paints, |c| {
        if within(&PASSAGE, c) || within(&HATCH, c) {
            0
        } else if within(&WINDOW, c) {
            GLASS
        } else if interior(c) && !PASSAGE[2].contains(&c.z) {
            0
        } else if c.x == 0 && c.y < 8 && c.z > 20 {
            PANEL
        } else {
            HULL
        }
    });
    let room = filled(SIZE, Vec::new(), |c| {
        if within(&HATCH, c) {
            // The doorway's inner layer belongs to the room, the outer one to the outside.
            if c.x == 26 { BACK + 1 } else { 0 }
        } else if within(&PASSAGE, c) {
            BACK + 1
        } else if !interior(c) || PASSAGE[2].contains(&c.z) {
            0
        } else if c.z < 18 {
            FRONT + 1
        } else {
            BACK + 1
        }
    });
    let hull = Hull {
        inside: grid
            .cells
            .iter()
            .map(|&c| u8::from(c == HULL) * INNER)
            .collect(),
        room: room.cells,
        grid,
        voxel_m: VOXEL_M,
        at_m: AT_M,
    };
    let hatch = block_m(&HATCH);
    let sill = hatch.centre_m + DVec3::new(0.125, -hatch.half_m.y, 0.0);
    // A plate of 1/32 m on four legs, 0.75 m high.
    let table = filled(UVec3::new(32, 24, 24), vec![solid([138, 90, 54])], |c| {
        let leg = (c.x < 2 || c.x >= 30) && (c.z < 2 || c.z >= 22);
        u8::from(c.y == 23 || leg)
    });
    let seat = filled(
        UVec3::new(16, 32, 16),
        vec![
            solid([122, 74, 43]),
            Paint {
                rgb: [255, 128, 51],
                kind: PaintKind::Glow { strength: 1.0 },
            },
        ],
        |c| match c {
            _ if c.y == 14 && c.z == 0 => 2,
            _ if c.y < 15 || c.z >= 13 => 1,
            _ => 0,
        },
    );
    let leaf = filled(UVec3::new(4, 64, 40), vec![solid([212, 111, 34])], |_| 1);
    let slope = filled(UVec3::new(64, 2, 40), vec![solid([91, 90, 87])], |_| 1);
    let mut leaf = part(
        "door leaf",
        leaf,
        hatch.centre_m - hatch.half_m + DVec3::X * 0.0625,
        Some(BACK),
        false,
    );
    leaf.piece = 1;
    let mut slope = part(
        "ramp",
        slope,
        sill - DVec3::new(0.0, 0.0625, hatch.half_m.z),
        None,
        false,
    );
    slope.piece = 2;
    let floor_m = AT_M.y + 0.25;
    ShipModel {
        name: "test ship".into(),
        hull,
        parts: vec![
            part(
                "table",
                table,
                DVec3::new(-1.0, floor_m, 1.5),
                Some(BACK),
                true,
            ),
            part(
                "seat",
                seat,
                DVec3::new(0.5, floor_m, -2.0),
                Some(FRONT),
                true,
            ),
            leaf,
            slope,
        ],
        pieces: vec![
            Piece {
                name: "ship".into(),
                rest: Rest::default(),
                motions: Vec::new(),
                blocks: Vec::new(),
            },
            Piece {
                name: "door leaf".into(),
                rest: Rest::default(),
                motions: vec![(
                    Drive::Door(0),
                    Motion::Slide {
                        by_m: DVec3::Z * 1.25,
                    },
                )],
                blocks: Vec::new(),
            },
            Piece {
                name: "ramp".into(),
                rest: Rest::default(),
                motions: vec![
                    (Drive::Door(0), Motion::Show { above: 0.0 }),
                    (
                        Drive::Door(0),
                        Motion::Turn {
                            pivot_m: sill,
                            axis: DVec3::Z,
                            from_rad: 1.4,
                            to_rad: 0.0,
                        },
                    ),
                ],
                blocks: Vec::new(),
            },
        ],
        rooms: vec![
            Room {
                name: "front".into(),
                min_m: AT_M + 0.25,
                max_m: AT_M + DVec3::new(3.25, 2.5, 2.25),
            },
            Room {
                name: "back".into(),
                min_m: AT_M + DVec3::new(0.25, 0.25, 2.5),
                max_m: AT_M + DVec3::new(3.25, 2.5, 6.75),
            },
        ],
        lamps: vec![Lamp {
            at_m: DVec3::new(0.0, 2.2, 1.0),
            colour: [1.0, 0.85, 0.65],
            strength: 1.2,
            reach_m: 1.25,
        }],
        low_lamps: vec![Lamp {
            at_m: DVec3::new(0.0, 2.2, 3.0),
            colour: [1.0, 0.36, 0.2],
            strength: 0.4,
            reach_m: 1.25,
        }],
        doors: vec![Door {
            name: "hatch".into(),
            way: hatch,
            out: DVec3::X,
            ramp: Some(Ramp {
                top_m: sill,
                foot_m: sill + DVec3::X * 2.0,
                width_m: 1.25,
                piece: 2,
            }),
            open_s: 1.0,
        }],
        docks: Vec::new(),
        seats: vec![Seat {
            name: "pilot".into(),
            eye_m: DVec3::new(0.75, floor_m + 1.2, -1.75),
            facing: DVec3::NEG_Z,
            view_rad: Some(66f64.to_radians()),
            stand_m: DVec3::new(0.0, floor_m, -1.75),
        }],
        spots: vec![Spot {
            target: hatch,
            what: SpotKind::Door(0),
            reach_m: 2.0,
        }],
        screens: vec![Screen {
            corners_m: [
                DVec3::new(-0.5, 1.0, -2.7),
                DVec3::new(0.5, 1.0, -2.7),
                DVec3::new(0.5, 1.5, -2.72),
                DVec3::new(-0.5, 1.5, -2.72),
            ],
            uv: [0.0, 0.0, 0.5, 1.0],
            room: FRONT,
            piece: 0,
        }],
        slots: Vec::new(),
        physics: physics(),
    }
}

/// The test ship with its passage walled up.
#[cfg(test)]
pub(crate) fn without_passage(mut model: ShipModel) -> ShipModel {
    for z in PASSAGE[2].clone() {
        for y in PASSAGE[1].clone() {
            for x in PASSAGE[0].clone() {
                let i = (x + SIZE.x * (y + SIZE.y * z)) as usize;
                model.hull.grid.cells[i] = HULL;
                model.hull.inside[i] = INNER;
                model.hull.room[i] = 0;
            }
        }
    }
    model
}

/// The test ship with a wall for a window.
#[cfg(test)]
pub(crate) fn without_window(mut model: ShipModel) -> ShipModel {
    for cell in model.hull.grid.cells.iter_mut().filter(|c| **c == GLASS) {
        *cell = HULL;
    }
    model
}

fn physics() -> ShipDesc {
    ShipDesc {
        dry_mass_kg: 8000.0,
        centre_of_mass_m: DVec3::new(0.0, 1.0, 0.0),
        inertia_half_m: DVec3::new(1.75, 1.4, 3.5),
        hull: Vec::new(),
        thrusters: Vec::new(),
        legs: Vec::new(),
        air: AirShape {
            drag_area_m2: DVec3::splat(10.0),
            lift_area_m2: 0.0,
            centre_m: DVec3::ZERO,
            spin_damping_n_m_s: 0.0,
        },
        floats: Vec::new(),
        tank: Tank {
            capacity_kg: 100.0,
            centre_m: DVec3::ZERO,
            burn_kg_n_s: 0.0,
            reserve_thrust: 0.0,
        },
        hold_m: DVec3::ZERO,
        handling: Handling {
            cruise_m_s: 50.0,
            boost_m_s: 80.0,
            hover_m_s: 10.0,
            hover_below_m: 20.0,
            climb_m_s: 10.0,
            accel_m_s2: 5.0,
            turn_rad_s: 1.0,
            lean_rad: 0.3,
            hard_landing_m_s: 4.0,
            fast: None,
            by_hand: Default::default(),
        },
    }
}

/// The test ship with a hull, four legs whose soles are 0.9 m under its origin, and four engines
/// that push up with twice its weight.
#[cfg(test)]
pub(crate) fn flying_ship() -> ShipModel {
    let mut model = test_ship();
    let at = |y: f64| {
        [(-1.5, -2.5), (1.5, -2.5), (-1.5, 3.5), (1.5, 3.5)].map(|(x, z)| DVec3::new(x, y, z))
    };
    let physics = &mut model.physics;
    physics.centre_of_mass_m.z = 0.5;
    physics.hull = vec![ShipBox {
        centre_m: AT_M + SIZE.as_dvec3() * 0.5 * VOXEL_M,
        half_m: SIZE.as_dvec3() * 0.5 * VOXEL_M,
    }];
    physics.legs = at(0.5)
        .map(|hip_m| vx_physics::Leg {
            hip_m,
            length_m: 1.4,
            travel_m: 0.35,
            spring_n_m: 132_000.0,
            damping_n_s_m: 20_000.0,
            foot_radius_m: 0.3,
            friction: 0.9,
            deploy_s: 1.0,
        })
        .to_vec();
    physics.thrusters = at(0.5)
        .map(|position_m| vx_physics::Thruster {
            position_m,
            direction: DVec3::Y,
            max_n: 40_000.0,
            response_s: 0.1,
            swing: None,
            main: true,
        })
        .to_vec();
    model
}

/// Half of the gap between two docked test ships, where neither has a floor.
#[cfg(test)]
pub(crate) const GAP_M: f64 = 0.0625;
/// Cells of the test station's collar along its way out: 4.75 m.
#[cfg(test)]
const COLLAR: u32 = 38;

/// The flying ship with a dock at its hatch.
#[cfg(test)]
pub(crate) fn docking_ship() -> ShipModel {
    let mut model = flying_ship();
    let hatch = block_m(&HATCH);
    model.docks = vec![super::model::Dock {
        door: 0,
        centre_m: hatch.centre_m + DVec3::new(hatch.half_m.x + GAP_M, -hatch.half_m.y, 0.0),
        outward: DVec3::X,
        up: DVec3::Y,
    }];
    model
}

/// The test ship as a thing that only stands, with a collar of 4.75 m as a room of its own and a
/// dock at the end of it. The door is at the collar's outer end or between collar and ship.
#[cfg(test)]
pub(crate) fn station_ship(door_outside: bool) -> ShipModel {
    let mut model = test_ship();
    let size = UVec3::new(SIZE.x + COLLAR, SIZE.y, SIZE.z);
    let collar = model.rooms.len() as u8 + 1;
    let old = model.hull.clone();
    let [_, high, wide] = HATCH;
    let opening = |c: UVec3| high.contains(&c.y) && wide.contains(&c.z);
    let around = |c: UVec3| c.y < high.end + 2 && (wide.start - 2..wide.end + 2).contains(&c.z);
    let index = |c: UVec3| (c.x + SIZE.x * (c.y + SIZE.y * c.z)) as usize;
    let within = |c: UVec3| c.x < SIZE.x;
    let grid = filled(size, old.grid.paints.clone(), |c| match () {
        _ if within(c) => old.grid.cells[index(c)],
        _ if around(c) && !opening(c) => HULL,
        _ => 0,
    });
    let first = if door_outside { SIZE.x - 2 } else { SIZE.x - 1 };
    let last = if door_outside { size.x - 1 } else { size.x };
    let room = filled(size, Vec::new(), |c| match () {
        _ if opening(c) && (first..last).contains(&c.x) => collar,
        _ if within(c) => old.room[index(c)],
        _ => 0,
    });
    model.hull.inside = (grid.cells.iter())
        .map(|&c| u8::from(c == HULL) * INNER)
        .collect();
    model.hull.grid = grid;
    model.hull.room = room.cells;
    let hatch = block_m(&HATCH);
    let length_m = f64::from(COLLAR) * VOXEL_M;
    let low = hatch.centre_m + DVec3::new(hatch.half_m.x, -hatch.half_m.y, -hatch.half_m.z);
    model.rooms.push(Room {
        name: "collar".into(),
        min_m: low,
        max_m: low + DVec3::new(length_m, 2.0 * hatch.half_m.y, 2.0 * hatch.half_m.z),
    });
    // Neither ramp nor its piece, the last of each.
    model.parts.pop();
    model.pieces.pop();
    model.doors[0].ramp = None;
    if door_outside {
        model.doors[0].way.centre_m.x += length_m;
        model.spots[0].target.centre_m.x += length_m;
        if let Some(leaf) = model.parts.last_mut() {
            leaf.at_m.x += length_m;
        }
    }
    model.docks = vec![super::model::Dock {
        door: 0,
        centre_m: DVec3::new(low.x + length_m + GAP_M, low.y, hatch.centre_m.z),
        outward: DVec3::X,
        up: DVec3::Y,
    }];
    model
}

/// The door of [`with_port_door`] in the back room: columns, rows and layers of the hull.
#[cfg(test)]
pub(crate) const PORT_DOOR: [std::ops::Range<u32>; 3] = [0..2, 2..18, 24..34];

/// A ship with a second door, to port, that has neither a ramp nor a dock.
#[cfg(test)]
pub(crate) fn with_port_door(mut model: ShipModel) -> ShipModel {
    let [across, high, along] = PORT_DOOR;
    let size = model.hull.grid.size;
    for (x, y, z) in along.flat_map(|z| {
        let (across, high) = (across.clone(), high.clone());
        high.flat_map(move |y| across.clone().map(move |x| (x, y, z)))
    }) {
        let i = (x + size.x * (y + size.y * z)) as usize;
        model.hull.grid.cells[i] = 0;
        model.hull.inside[i] = 0;
        model.hull.room[i] = if x == 1 { BACK + 1 } else { 0 };
    }
    model.doors.push(Door {
        name: "port door".into(),
        way: block_m(&PORT_DOOR),
        out: DVec3::NEG_X,
        ramp: None,
        open_s: 1.0,
    });
    model
}

/// A ship of the hauler's size: 132 x 66 x 152 hull cells with five rooms, 63 parts of 1/32 m
/// voxels, 27 paints, 20 lamps, and a skin of plates that keeps the faces from merging too well.
#[cfg(test)]
pub(crate) fn big_ship() -> ShipModel {
    let size = UVec3::new(132, 66, 152);
    let paints: Vec<Paint> = (0..27u8)
        .map(|i| match i {
            25 => Paint {
                rgb: [44, 90, 112],
                kind: PaintKind::Glass { opacity: 0.4 },
            },
            26 => Paint {
                rgb: [255, 220, 170],
                kind: PaintKind::Lamp { strength: 1.5 },
            },
            _ => solid([90 + 6 * i, 100 + 4 * i, 200 - 5 * i]),
        })
        .collect();
    // The body with its rooms, two engine pods beside it and a belly below.
    let body = |c: UVec3| (44..88).contains(&c.x) && (20..46).contains(&c.y) && c.z < 130;
    let pod = |c: UVec3| {
        let near = |x: f64| {
            let (dx, dy) = (f64::from(c.x) + 0.5 - x, f64::from(c.y) + 0.5 - 34.0);
            dx.hypot(dy) < 15.0
        };
        (40..150).contains(&c.z) && (near(20.0) || near(112.0))
    };
    let belly =
        |c: UVec3| (50..82).contains(&c.x) && (8..20).contains(&c.y) && (10..120).contains(&c.z);
    let wing =
        |c: UVec3| (30..36).contains(&c.y) && (60..110).contains(&c.z) && (30..102).contains(&c.x);
    let room_of = |c: UVec3| {
        let wall = c.z % 26 < 2 || c.z >= 128;
        let open = (52..62).contains(&c.x) && c.y < 40 && c.z > 2 && c.z < 128;
        let inside = (47..85).contains(&c.x) && (23..43).contains(&c.y);
        (inside && (!wall || open)).then(|| (c.z / 26).min(4) as u8 + 1)
    };
    let grid = filled(size, paints.clone(), |c| {
        if room_of(c).is_some() {
            0
        } else if body(c) {
            if c.y > 32 && c.y < 38 && c.z % 26 > 8 && c.z % 26 < 16 {
                26
            } else {
                1 + ((c.x / 7 + c.y / 5 * 3 + c.z / 9 * 5) % 12) as u8
            }
        } else if pod(c) || belly(c) || wing(c) {
            1 + ((c.x / 6 + c.y / 6 * 5 + c.z / 11 * 7) % 24) as u8
        } else {
            0
        }
    });
    let room = filled(size, Vec::new(), |c| room_of(c).unwrap_or(0));
    let at_m = DVec3::new(-8.25, 0.0, 0.0);
    let base = test_ship();
    let mut parts = Vec::new();
    for i in 0..63u32 {
        // A block of drawers, knobs and pipes, with every eighth row set back.
        let size = UVec3::new(40 + i % 5 * 8, 32 + i % 7 * 8, 24 + i % 3 * 16);
        let grid = filled(size, paints.clone(), |c| {
            let set_back = c.y % 8 == 0 || c.x % 13 == 0;
            let deep = c.z < 2 && set_back;
            let knob = c.z < 2 && (c.x % 6 < 2 && c.y % 8 > 4 || c.y % 11 == 3);
            match () {
                _ if deep || (c.z < 2 && !knob) => 0,
                _ if c.y % 23 == 7 && c.z < 4 => 27,
                _ => 1 + ((c.x / 9 + c.y / 8 * 3 + i) % 25) as u8,
            }
        });
        let (room, at) = if i < 48 {
            let room = i % 5;
            let slot = i / 5;
            let x = if slot % 2 == 0 { 47.0 } else { 70.0 };
            let z = f64::from(room * 26 + 3 + slot / 2 * 4);
            (Some(room as u8), DVec3::new(x, 23.0, z))
        } else {
            let k = i - 48;
            let x = if k % 2 == 0 { 30.0 } else { 90.0 };
            (None, DVec3::new(x, 8.0, f64::from(10 + k * 8)))
        };
        parts.push(part("fitting", grid, at_m + at * VOXEL_M, room, i % 3 != 2));
    }
    let lamps: Vec<Lamp> = (0..20)
        .map(|i| Lamp {
            at_m: at_m
                + DVec3::new(
                    if i % 2 == 0 { 56.0 } else { 76.0 },
                    42.0,
                    f64::from(i / 2) * 12.6 + 6.0,
                ) * VOXEL_M,
            colour: [1.0, 0.85, 0.65],
            strength: 1.1,
            reach_m: 1.3,
        })
        .collect();
    ShipModel {
        name: "big ship".into(),
        hull: Hull {
            inside: vec![0; room.cells.len()],
            grid,
            voxel_m: VOXEL_M,
            at_m,
            room: room.cells,
        },
        parts,
        pieces: vec![base.pieces[0].clone()],
        rooms: vec![base.rooms[0].clone(); 5],
        low_lamps: lamps
            .iter()
            .step_by(2)
            .map(|l| Lamp {
                strength: 0.4,
                ..*l
            })
            .collect(),
        lamps,
        doors: Vec::new(),
        screens: Vec::new(),
        ..base
    }
}
