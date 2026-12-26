//! A plain box of one room, 5 x 3 x 6 m, as data: a door with a ramp, a seat, a window and four
//! fixed engines on the corners. Ship space: +X starboard, +Y up, -Z ahead, the origin on the
//! centre line, mid length, at the hull's floor.

use std::ops::Range;

use glam::{DVec3, UVec3};
use vx_engine::ship::model::{
    Door, Drive, Hull, Lamp, Motion, Paint, PaintKind, Part, PartGrid, Piece, Ramp, Room, Seat,
    ShipModel, Spot, SpotKind,
};
use vx_engine::ship::physics::{
    AirShape, FastFlight, Handling, Leg, ShipBox, ShipDesc, Tank, Thruster,
};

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

fn within(block: &Cells, c: UVec3) -> bool {
    (0..3).all(|k| block[k].contains(&c[k]))
}

fn part(name: &str, size: [u32; 3], rgb: [u8; 3], at_m: DVec3, piece: u16, solid: bool) -> Part {
    let grid = PartGrid::filled(UVec3::from(size), vec![paint(rgb)], |c| {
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
        shell: false,
    }
}

fn bx(centre: [f64; 3], half: [f64; 3]) -> ShipBox {
    ShipBox {
        centre_m: DVec3::from(centre),
        half_m: DVec3::from(half),
    }
}

fn spot(target: ShipBox, what: SpotKind, reach_m: f64) -> Spot {
    Spot {
        target,
        what,
        reach_m,
    }
}

fn piece(name: &str, motions: Vec<(Drive, Motion)>) -> Piece {
    let name = name.into();
    Piece {
        name,
        motions,
        ..Default::default()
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
    let hull_grid = PartGrid::filled(SIZE, paints, |c| match () {
        _ if within(&HATCH, c) || inside(c) => 0,
        _ if within(&WINDOW, c) => GLASS,
        _ => HULL,
    });
    // The doorway's inner layer belongs to the room, the outer one to the outside.
    let room = PartGrid::filled(SIZE, Vec::new(), |c| {
        u8::from(inside(c) || (within(&HATCH, c) && c.x == 38))
    });
    let inner = |&c: &u8| u8::from(c == HULL) * INNER;
    let hull = Hull {
        inside: hull_grid.cells.iter().map(inner).collect(),
        room: room.cells,
        grid: hull_grid,
        voxel_m: VOXEL_M,
        at_m: AT_M,
    };
    let hatch = bx([2.375, 1.25, 0.625], [0.125, 1.0, 0.625]);
    let sill = hatch.centre_m + DVec3::new(0.125, -1.0, 0.0);
    let door_at = hatch.centre_m - hatch.half_m + DVec3::X * 0.0625;
    let ramp_at = sill - DVec3::new(0.0, 0.0625, 0.625);
    let seat_at = DVec3::new(-0.25, FLOOR_M, -2.5);
    let parts = vec![
        part("seat", [16, 32, 16], [122, 74, 43], seat_at, 0, true),
        part("door leaf", [4, 64, 40], [212, 111, 34], door_at, 1, false),
        part("ramp", [64, 2, 40], [91, 90, 87], ramp_at, 2, false),
    ];
    let lamp = Lamp {
        at_m: DVec3::new(0.0, 2.5, 0.0),
        colour: [1.0, 0.85, 0.65],
        strength: 1.2,
        reach_m: 1.5,
    };
    ShipModel {
        name: "box".into(),
        hull,
        parts,
        pieces: vec![
            Piece::default(),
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
        lamps: vec![lamp],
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
            view_rad: None,
            stand_m: DVec3::new(0.0, FLOOR_M, -1.4),
        }],
        spots: vec![
            spot(hatch, SpotKind::Door(0), 2.0),
            spot(
                bx([0.0, 0.75, -2.25], [0.3, 0.5, 0.3]),
                SpotKind::Seat(0),
                2.5,
            ),
        ],
        physics: physics(),
        ..Default::default()
    }
}

/// 2 t with a full tank. The engines push up and sideways by 0.2 rad, both port ones to starboard and both
/// starboard ones to port: lifting a diagonal pair harder turns the box about its up axis and
/// nothing else. The soles are 0.5 m under the origin.
fn physics() -> ShipDesc {
    let hull = bx([0.0, 1.5, 0.0], [2.5, 1.5, 3.0]);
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
        length_m: 1.0,
        travel_m: 0.4,
        spring_n_m: 4.0e4,
        damping_n_s_m: 2.7e3,
        foot_radius_m: 0.3,
        friction: 0.9,
        deploy_s: 1.0,
    };
    ShipDesc {
        dry_mass_kg: 1800.0,
        centre_of_mass_m: hull.centre_m,
        inertia_half_m: hull.half_m,
        hull: vec![hull],
        floats: vec![hull],
        thrusters: corners.map(engine).to_vec(),
        legs: corners.map(leg).to_vec(),
        air: AirShape {
            drag_area_m2: DVec3::new(6.0, 10.0, 4.0),
            centre_m: hull.centre_m,
            spin_damping_n_m_s: 5.0e3,
            ..Default::default()
        },
        hold_m: hull.centre_m,
        tank: Tank {
            capacity_kg: 200.0,
            centre_m: hull.centre_m,
            burn_kg_n_s: 5.0e-6,
            // Enough to carry the box with nothing in the tank.
            reserve_thrust: 0.6,
        },
        // Half of the thrust with a full tank; an orbit of the digger's planet needs
        // some 300 m/s.
        handling: Handling {
            fast: Some(FastFlight {
                accel_m_s2: 10.0,
                top_m_s: 1000.0,
            }),
            ..Handling::default()
        },
    }
}
