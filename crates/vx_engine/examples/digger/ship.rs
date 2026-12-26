//! A plain box of one room, 5 x 3 x 6 m, as data: a door with a ramp, a seat, a window and four
//! fixed engines on the corners. Ship space: +X starboard, +Y up, -Z ahead, the origin on the
//! centre line, mid length, at the hull's floor.

use std::ops::Range;

use glam::{DVec3, UVec3};
use vx_engine::ship::model::{
    Door, Drive, Hull, Lamp, Motion, Paint, PaintKind, Part, PartGrid, Piece, Ramp, Room, Seat,
    ShipModel, Spot, SpotKind,
};
use vx_engine::ship::physics::{AirShape, Handling, Leg, ShipBox, ShipDesc, Tank, Thruster};

/// How far the soles are under the origin with the legs out.
pub const SOLE_M: f64 = 0.5;
const VOXEL_M: f64 = 0.125;
const SIZE: UVec3 = UVec3::new(40, 24, 48);
const AT_M: DVec3 = DVec3::new(-2.5, 0.0, -3.0);
const FLOOR_M: f64 = 0.25;
type Cells = [Range<u32>; 3];
/// The doorway in the starboard wall, 1.25 m wide, and the window in the nose.
const HATCH: Cells = [38..40, 2..18, 24..34];
const WINDOW: Cells = [10..30, 10..18, 0..2];
const HULL: u8 = 1;
const INNER: u8 = 2;
const GLASS: u8 = 3;

fn paint(rgb: [u8; 3]) -> Paint {
    Paint {
        rgb,
        kind: PaintKind::Solid { roughness: 0.7 },
    }
}

fn grid(size: UVec3, paints: Vec<Paint>, cell: impl Fn(UVec3) -> u8) -> PartGrid {
    let mut cells = Vec::new();
    for z in 0..size.z {
        for y in 0..size.y {
            cells.extend((0..size.x).map(|x| cell(UVec3::new(x, y, z))));
        }
    }
    PartGrid {
        size,
        paints,
        cells,
    }
}

fn within(block: &Cells, c: UVec3) -> bool {
    (0..3).all(|k| block[k].contains(&c[k]))
}

fn block_m(block: &Cells) -> ShipBox {
    let end =
        |f: fn(&Range<u32>) -> u32| DVec3::from_array([0, 1, 2].map(|k| f64::from(f(&block[k]))));
    let (low, high) = (end(|r| r.start), end(|r| r.end));
    ShipBox {
        centre_m: AT_M + (low + high) * (0.5 * VOXEL_M),
        half_m: (high - low) * (0.5 * VOXEL_M),
    }
}

fn part(name: &str, size: UVec3, rgb: [u8; 3], at_m: DVec3, piece: u16, solid: bool) -> Part {
    let grid = grid(size, vec![paint(rgb)], |c| {
        // The seat is a bench with a back; everything else is full.
        u8::from(name != "seat" || c.y < 15 || c.z >= 13)
    });
    let room = (piece != 2).then_some(0);
    Part {
        name: name.into(),
        grid,
        voxel_m: 1.0 / 32.0,
        at_m,
        piece,
        room,
        solid,
    }
}

fn piece(name: &str, motions: Vec<(Drive, Motion)>) -> Piece {
    Piece {
        name: name.into(),
        motions,
        blocks: Vec::new(),
    }
}

pub fn model() -> ShipModel {
    let paints = vec![
        paint([185, 176, 157]),
        paint([200, 190, 160]),
        Paint {
            rgb: [44, 90, 112],
            kind: PaintKind::Glass { opacity: 0.4 },
        },
    ];
    let inside =
        |c: UVec3| (2..38).contains(&c.x) && (2..22).contains(&c.y) && (2..46).contains(&c.z);
    let hull_grid = grid(SIZE, paints, |c| match () {
        _ if within(&HATCH, c) || inside(c) => 0,
        _ if within(&WINDOW, c) => GLASS,
        _ => HULL,
    });
    // The doorway's inner layer belongs to the room, the outer one to the outside.
    let room = grid(SIZE, Vec::new(), |c| {
        u8::from(inside(c) || (within(&HATCH, c) && c.x == 38))
    });
    let hull = Hull {
        inside: hull_grid
            .cells
            .iter()
            .map(|&c| u8::from(c == HULL) * INNER)
            .collect(),
        room: room.cells,
        grid: hull_grid,
        voxel_m: VOXEL_M,
        at_m: AT_M,
    };
    let hatch = block_m(&HATCH);
    let sill = hatch.centre_m + DVec3::new(0.125, -hatch.half_m.y, 0.0);
    let seat_box = ShipBox {
        centre_m: DVec3::new(0.0, 0.75, -2.25),
        half_m: DVec3::new(0.3, 0.5, 0.3),
    };
    let leaf = part(
        "door leaf",
        UVec3::new(4, 64, 40),
        [212, 111, 34],
        hatch.centre_m - hatch.half_m + DVec3::X * 0.0625,
        1,
        false,
    );
    let ramp = part(
        "ramp",
        UVec3::new(64, 2, 40),
        [91, 90, 87],
        sill - DVec3::new(0.0, 0.0625, hatch.half_m.z),
        2,
        false,
    );
    let seat = part(
        "seat",
        UVec3::new(16, 32, 16),
        [122, 74, 43],
        DVec3::new(-0.25, FLOOR_M, -2.5),
        0,
        true,
    );
    let lamp = |strength| Lamp {
        at_m: DVec3::new(0.0, 2.5, 0.0),
        colour: [1.0, 0.85, 0.65],
        strength,
        reach_m: 1.5,
    };
    ShipModel {
        name: "box".into(),
        hull,
        parts: vec![seat, leaf, ramp],
        pieces: vec![
            piece("ship", Vec::new()),
            piece(
                "door leaf",
                vec![(
                    Drive::Door(0),
                    Motion::Slide {
                        by_m: DVec3::Z * 1.25,
                    },
                )],
            ),
            piece(
                "ramp",
                vec![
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
            ),
        ],
        rooms: vec![Room {
            name: "cabin".into(),
            min_m: AT_M + 0.25,
            max_m: AT_M + DVec3::new(4.75, 2.75, 5.75),
        }],
        lamps: vec![lamp(1.2)],
        low_lamps: vec![lamp(0.3)],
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
        seats: vec![Seat {
            name: "pilot".into(),
            eye_m: DVec3::new(0.0, FLOOR_M + 1.2, -2.25),
            facing: DVec3::NEG_Z,
            stand_m: DVec3::new(0.0, FLOOR_M, -1.4),
        }],
        spots: vec![
            Spot {
                target: hatch,
                what: SpotKind::Door(0),
                reach_m: 2.0,
            },
            Spot {
                target: seat_box,
                what: SpotKind::Seat(0),
                reach_m: 2.5,
            },
        ],
        screens: Vec::new(),
        slots: Vec::new(),
        physics: physics(),
    }
}

/// 2 t. The engines push up and sideways by 0.2 rad, both port ones to starboard and both
/// starboard ones to port: lifting a diagonal pair harder turns the box about its up axis and
/// nothing else.
fn physics() -> ShipDesc {
    let hull = ShipBox {
        centre_m: DVec3::new(0.0, 1.5, 0.0),
        half_m: DVec3::new(2.5, 1.5, 3.0),
    };
    let corners = [(-2.0, -2.5), (2.0, -2.5), (-2.0, 2.5), (2.0, 2.5)];
    let engine = |(x, z): (f64, f64)| Thruster {
        position_m: DVec3::new(x, 1.5, z),
        direction: DVec3::new(-x.signum() * 0.2_f64.sin(), 0.2_f64.cos(), 0.0),
        max_n: 10_000.0,
        response_s: 0.2,
        swing: None,
        main: true,
    };
    let leg = |(x, z): (f64, f64)| Leg {
        hip_m: DVec3::new(x, 0.5, z),
        length_m: 0.5 + SOLE_M,
        travel_m: 0.4,
        spring_n_m: 4.0e4,
        damping_n_s_m: 2.7e3,
        foot_radius_m: 0.3,
        friction: 0.9,
        deploy_s: 1.0,
    };
    ShipDesc {
        dry_mass_kg: 1900.0,
        centre_of_mass_m: hull.centre_m,
        inertia_half_m: hull.half_m,
        hull: vec![hull],
        thrusters: corners.map(engine).to_vec(),
        legs: corners.map(leg).to_vec(),
        air: AirShape {
            drag_area_m2: DVec3::new(6.0, 10.0, 4.0),
            lift_area_m2: 0.0,
            centre_m: hull.centre_m,
            spin_damping_n_m_s: 5.0e3,
        },
        floats: vec![hull],
        tank: Tank {
            capacity_kg: 100.0,
            centre_m: hull.centre_m,
            burn_kg_n_s: 0.0,
        },
        hold_m: hull.centre_m,
        handling: Handling {
            cruise_m_s: 40.0,
            boost_m_s: 60.0,
            hover_m_s: 15.0,
            hover_below_m: 100.0,
            climb_m_s: 8.0,
            accel_m_s2: 4.0,
            turn_rad_s: 0.6,
            lean_rad: 0.45,
            hard_landing_m_s: 4.0,
        },
    }
}
