use std::collections::HashSet;

use glam::{DQuat, DVec3};
use vx_engine::ship::build::{BuiltShip, build};
use vx_engine::ship::check::inspect;
use vx_engine::ship::model::{Drive, Motion, PartGrid, Piece, ShipModel, SpotKind};
use vx_engine::ship::physics::ShipBox;

use super::cockpit_shell::{SCREENS, SHEET};
use super::*;

const G: f64 = 9.81;
/// Edge of a hull voxel, the unit of the walk below.
const VOX_M: f64 = 0.125;

fn hauler() -> ShipModel {
    let assets = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets"));
    vx_engine::ship::load(&hauler_path(assets)).unwrap()
}

/// Dry, a full tank and a full hold.
fn laden_kg(ship: &ShipModel) -> f64 {
    ship.physics.dry_mass_kg + ship.physics.tank.capacity_kg + 12_000.0
}

/// The warnings also tell of rooms that are open with the door shut and of parts in walls.
#[test]
fn the_hauler_keeps_its_budget_and_has_no_flaw() {
    let report = inspect(&hauler(), 4).unwrap();
    assert_eq!(report.warnings, Vec::<String>::new());
    assert!(report.faces() < 30_000, "{}", report.faces());
    for (name, most) in [("ball", 2500), ("drum", 1200), ("net", 500)] {
        let cost = report.costs.iter().find(|c| c.name == name).unwrap();
        assert!(cost.faces < most, "{name}: {}", cost.faces);
    }
}

#[test]
fn the_parts_of_the_sheet_have_the_numbers_the_game_uses() {
    let ship = hauler();
    let names: Vec<_> = ship.rooms.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(names, ["cockpit", "crew", "passage", "hold", "engine"]);
    let spots: Vec<_> = ship.spots.iter().map(|s| s.what).collect();
    let door = SpotKind::Door(0);
    let lamps = SpotKind::Game(spot::LAMPS);
    assert_eq!(spots, [door, door, door, door, SpotKind::Seat(0), lamps]);

    let turret = ship.pieces.iter().find(|p| p.name == "turret").unwrap();
    let out = Motion::Slide {
        by_m: DVec3::new(0.0, -1.0625, 0.0),
    };
    assert_eq!(turret.motions, [(Drive::Game(drive::TURRET), out)]);
    assert_eq!(turret.blocks.len(), 1);

    let levers = ship.pieces.iter().filter(|p| p.name.starts_with("lever "));
    let drives: Vec<_> = levers.flat_map(|p| &p.motions).map(|m| m.0).collect();
    let expected: Vec<_> = drive::LEVERS.map(Drive::Game).collect();
    assert_eq!(drives, expected);

    // Each leg and engine moves the pieces that stand where the physics has it.
    for (i, leg) in ship.physics.legs.iter().enumerate() {
        let feet = ship.pieces.iter().filter(|p| {
            let drives = |d| p.motions.iter().any(|m| m.0 == d);
            drives(Drive::LegStowed(i)) && drives(Drive::LegPressed(i))
        });
        let feet: Vec<_> = feet.collect();
        assert_eq!(feet.len(), 1);
        let away = feet[0].blocks[0].centre_m - leg.hip_m;
        assert!(away.x.hypot(away.z) < 0.1, "leg {i}: {away}");
    }
    for (i, engine) in ship.physics.thrusters.iter().enumerate() {
        let turns = ship.pieces.iter().flat_map(|p| &p.motions);
        let pivots: Vec<_> = turns
            .filter_map(|m| match *m {
                (Drive::Swing(n), Motion::Turn { pivot_m, .. }) if n == i => Some(pivot_m),
                _ => None,
            })
            .collect();
        assert_eq!(pivots.len(), usize::from(engine.main), "thruster {i}");
        assert_eq!(engine.swing.is_some(), engine.main);
        assert!(pivots.iter().all(|p| *p == engine.position_m));
    }
}

#[test]
fn the_screens_show_their_places_of_the_instrument_texture() {
    let ship = hauler();
    assert_eq!(ship.screens.len(), SCREENS.len());
    for (i, (screen, (name, [x, y, w, h]))) in ship.screens.iter().zip(SCREENS).enumerate() {
        let of = |texel: u32, axis: usize| texel as f32 / SHEET[axis] as f32;
        let uv = [of(x, 0), of(y, 1), of(x + w, 0), of(y + h, 1)];
        assert_eq!(screen.uv, uv, "{name}");
        assert!(x + w <= SHEET[0] && y + h <= SHEET[1], "{name}");
        for (other, [ox, oy, ow, oh]) in &SCREENS[..i] {
            let apart = x + w <= *ox || ox + ow <= x || y + h <= *oy || oy + oh <= y;
            assert!(apart, "{name} lies on {other}");
        }
        let [a, b, c, _] = screen.corners_m;
        let drawn = a.distance(b) / b.distance(c);
        let texels = f64::from(w) / f64::from(h);
        assert!(
            (drawn / texels - 1.0).abs() < 0.02,
            "{name}: {drawn} for {texels}"
        );
    }
}

#[test]
fn the_screens_lie_on_the_panels_before_the_pilot() {
    let ship = hauler();
    let seat = &ship.seats[0];
    for (screen, (name, _)) in ship.screens.iter().zip(SCREENS) {
        let piece = &ship.pieces[usize::from(screen.piece)];
        assert!(piece.rest.is_turned(), "{name} lies on {}", piece.name);
        let [a, b, c, _] = screen.corners_m;
        let to_eye = seat.eye_m - 0.5 * (a + c);
        let faces = (b - a).cross(c - b).normalize().dot(to_eye.normalize());
        assert!(faces > 0.5, "{name} looks away from the pilot: {faces}");
        // Below the horizon by more than half the way to the lower edge of the view.
        let down = (-to_eye.y).atan2(to_eye.x.hypot(to_eye.z)).abs();
        assert!(down > 0.25, "{name} stands in the view: {down}");
    }
}

/// CARGO and TIME, the lowest rows of the two screens, as the pilot first looks at 1920 x 1080.
#[test]
fn the_last_rows_of_the_screens_are_in_the_first_picture() {
    let ship = hauler();
    let seat = &ship.seats[0];
    let ahead = seat.facing;
    let right = ahead.cross(DVec3::Y).normalize();
    let up = right.cross(ahead);
    let half = (0.5 * seat.view_rad.unwrap()).tan();
    // Lower edge of the row as a share of the canvas, by the sizes in `screens`.
    for (name, lower_edge) in [("ship", 226.0 / 241.0), ("map", 241.0 / 271.0)] {
        let index = SCREENS.iter().position(|s| s.0 == name).unwrap();
        let [low_left, low_right, up_right, up_left] = ship.screens[index].corners_m;
        for (high, low) in [(up_left, low_left), (up_right, low_right)] {
            let to = high.lerp(low, lower_edge) - seat.eye_m;
            let scale = 540.0 / half / to.dot(ahead);
            let x = 960.0 + scale * to.dot(right);
            let y = 540.0 - scale * to.dot(up);
            println!("{name}: {x:.0}, {y:.0}");
            assert!((0.0..1920.0).contains(&x) && y < 1080.0, "{name}: {x}, {y}");
        }
    }
}

#[test]
fn the_engines_lift_the_laden_ship_and_push_it_past_180_m_s() {
    let ship = hauler();
    let p = &ship.physics;
    let engines: Vec<_> = p.thrusters.iter().filter(|t| t.main).collect();
    assert_eq!((engines.len(), p.thrusters.len()), (4, 12));
    let thrust_n: f64 = engines.iter().map(|t| t.max_n).sum();
    let weight_n = laden_kg(&ship) * G;
    assert_eq!(laden_kg(&ship), 50_400.0);
    assert!(thrust_n > 1.3 * weight_n);
    // The engines carry the whole weight, as slow as the wings do nothing, and push with the rest.
    let ahead_n = (thrust_n.powi(2) - weight_n.powi(2)).sqrt();
    let speed_m_s = (2.0 * ahead_n / (1.225 * p.air.drag_area_m2.z)).sqrt();
    assert!(speed_m_s > 180.0, "{speed_m_s}");
    // Upright engines lift through the centre of mass.
    let middle = engines.iter().map(|t| t.position_m).sum::<DVec3>() / 4.0;
    assert!((middle.z - p.centre_of_mass_m.z).abs() < 0.1, "{middle}");
    // A pitch, a roll or a turn by the jets pushes the ship nowhere.
    let jets = p.thrusters.iter().filter(|t| !t.main);
    assert_eq!(
        jets.map(|t| t.direction * t.max_n).sum::<DVec3>(),
        DVec3::ZERO
    );
}

#[test]
fn a_full_tank_hovers_for_146_minutes_and_the_reserve_carries_full_loads() {
    let p = hauler().physics;
    let fast = p.handling.fast.unwrap();
    assert_eq!((fast.accel_m_s2, fast.top_m_s), (100.0, 8000.0));
    let thrust_n: f64 = p.thrusters.iter().filter(|t| t.main).map(|t| t.max_n).sum();
    assert_eq!(thrust_n, 4_500_000.0);
    // 30 % carries even a full tank and a full hold (D97).
    let reserve_n = p.tank.reserve_thrust * thrust_n;
    assert!((reserve_n - 1_350_000.0).abs() < 1e-3);
    assert!(reserve_n > 1.05 * G * (p.dry_mass_kg + p.tank.capacity_kg + 12_000.0));
    // The mass falls as exp(-g burn t).
    let empty = (p.dry_mass_kg + p.tank.capacity_kg) / p.dry_mass_kg;
    let minutes = empty.ln() / (G * p.tank.burn_kg_n_s) / 60.0;
    assert!((minutes - 146.4).abs() < 0.1, "{minutes}");
}

#[test]
fn the_legs_sink_15_cm_and_stand_on_the_drawn_soles() {
    let p = hauler().physics;
    let mass_kg = p.dry_mass_kg + p.tank.capacity_kg;
    let spring: f64 = p.legs.iter().map(|l| l.spring_n_m).sum();
    let sink_m = mass_kg * G / spring;
    assert!((sink_m - 0.15).abs() < 0.001, "{sink_m}");
    let laden_m = (mass_kg + 12_000.0) * G / spring;
    for leg in &p.legs {
        assert!(laden_m < leg.travel_m);
        assert_eq!(leg.hip_m.y - leg.length_m, -4.0 * VOX_M);
        let critical = 2.0 * (leg.spring_n_m * mass_kg / 4.0).sqrt();
        assert!((leg.damping_n_s_m / critical - 0.6).abs() < 0.001);
    }
}

#[test]
fn the_laden_ship_floats_with_its_sill_20_cm_over_the_water() {
    let ship = hauler();
    let [float] = &ship.physics.floats[..] else {
        panic!("one float");
    };
    let area_m2 = 4.0 * float.half_m.x * float.half_m.z;
    let water_m = float.centre_m.y - float.half_m.y + laden_kg(&ship) / 1000.0 / area_m2;
    let sill = ship.doors[0].ramp.unwrap().top_m.y;
    assert!(sill - water_m > 0.2, "sill {sill}, water {water_m}");
}

#[derive(Clone, Copy)]
struct Pose {
    shut: bool,
    /// 0 drawn in, 1 let out.
    turret: f64,
}

/// How far the turret's drive has moved a piece.
fn turret_way(piece: &Piece, share: f64) -> DVec3 {
    let ways = piece.motions.iter().map(|m| match *m {
        (Drive::Game(drive::TURRET), Motion::Slide { by_m }) => by_m * share,
        _ => DVec3::ZERO,
    });
    ways.sum()
}

/// Whether the middle of a hull voxel is taken: by the hull and what stands in it, by a piece, by
/// the ground, by the ramp, or by the leaf of a shut door.
fn taken(ship: &ShipModel, built: &BuiltShip, pose: Pose, cell: [i32; 3]) -> bool {
    let p = DVec3::from_array(cell.map(|c| (f64::from(c) + 0.5) * VOX_M));
    let door = &ship.doors[0];
    let ramp = door.ramp.unwrap();
    let along = (p.x - ramp.foot_m.x) / (ramp.top_m.x - ramp.foot_m.x);
    let slope_m = ramp.foot_m.y + along * (ramp.top_m.y - ramp.foot_m.y);
    let on_ramp = (0.0..=1.0).contains(&along)
        && (p.z - ramp.foot_m.z).abs() < 0.5 * ramp.width_m
        && p.y < slope_m;
    let holds = |b: &ShipBox| b.holds(p);
    p.y < ramp.foot_m.y
        || on_ramp
        || built.field.distance_m(p) < 0.0
        || ship.pieces.iter().any(|piece| {
            let moved = p - turret_way(piece, pose.turret);
            piece.blocks.iter().any(|b| b.holds(moved))
        })
        || (pose.shut && holds(&door.way))
}

/// Where a body `wide` voxels wide and 1.75 m tall gets to from the foot of the ramp with steps of 0.25 m, as the
/// low corner of the body in hull voxels (fit.js of the mockups).
fn walk(ship: &ShipModel, built: &BuiltShip, pose: Pose, wide: i32) -> HashSet<[i32; 3]> {
    const TALL: i32 = 14;
    let (low, high) = ([-24, -5, -6], [58, 40, 126]);
    let size = [0, 1, 2].map(|k| high[k] - low[k]);
    let index = |c: [i32; 3]| {
        let c = [0, 1, 2].map(|k| c[k] - low[k]);
        let within = (0..3).all(|k| (0..size[k]).contains(&c[k]));
        within.then(|| (c[0] + size[0] * (c[1] + size[1] * c[2])) as usize)
    };
    let mut full = Vec::new();
    for z in low[2]..high[2] {
        for y in low[1]..high[1] {
            full.extend((low[0]..high[0]).map(|x| taken(ship, built, pose, [x, y, z])));
        }
    }
    let full = |x, y, z| index([x, y, z]).is_none_or(|i| full[i]);
    let square = |x, z| (0..wide * wide).map(move |i| (x + i % wide, z + i / wide));
    let stands = |[x, y, z]: [i32; 3]| {
        square(x, z).all(|(x, z)| (y..y + TALL).all(|y| !full(x, y, z)))
            && square(x, z).any(|(x, z)| full(x, y - 1, z))
    };
    let start = [50, -4, 38];
    assert!(stands(start));
    let mut seen = HashSet::from([start]);
    let mut open = vec![start];
    while let Some([x, y, z]) = open.pop() {
        for (x, z) in [(x + 1, z), (x - 1, z), (x, z + 1), (x, z - 1)] {
            let next = (y - 2..=y + 2)
                .rev()
                .map(|y| [x, y, z])
                .find(|&c| stands(c));
            open.extend(next.filter(|&c| seen.insert(c)));
        }
    }
    seen
}

#[test]
fn a_body_walks_from_the_ramp_to_every_room_and_to_the_seat() {
    let ship = hauler();
    let built = build(&ship, 4).unwrap();
    // 0.875 m for the body, and a way of 1 m past the ball or over it.
    for (turret, wide) in [(0.0, 7), (1.0, 7), (1.0, 8)] {
        let middle = |c: &[i32; 3]| {
            let half = 0.5 * f64::from(wide);
            let [x, y, z] = c.map(f64::from);
            DVec3::new(x + half, y + 0.5, z + half) * VOX_M
        };
        let inside = |c: &[i32; 3]| built.field.room_at(middle(c));
        let pose = |shut| Pose { shut, turret };

        let been = walk(&ship, &built, pose(false), wide);
        for (i, room) in ship.rooms.iter().enumerate() {
            let places = been.iter().filter(|c| inside(c) == Some(i as u8)).count();
            let of = format!("{}, {wide} wide, turret {turret}", room.name);
            assert!(places > 10, "{of}: {places}");
        }
        let stand = ship.seats[0].stand_m;
        let nearest = been.iter().map(|c| (middle(c) - stand).length());
        assert!(nearest.fold(f64::MAX, f64::min) < 0.15);

        let been = walk(&ship, &built, pose(true), wide);
        assert!(been.len() > 100, "around the ship");
        let through = been.iter().any(|c| inside(c).is_some());
        assert!(!through, "through the shut door");
    }
}

/// Corners of all filled voxels of a piece's parts, as drawn.
fn corners(ship: &ShipModel, piece: usize) -> Vec<DVec3> {
    let parts = ship.parts.iter().filter(|p| usize::from(p.piece) == piece);
    parts
        .flat_map(|p| grid_corners(&p.grid, p.at_m, p.voxel_m))
        .collect()
}

fn grid_corners(grid: &PartGrid, at_m: DVec3, voxel_m: f64) -> Vec<DVec3> {
    let [w, h] = [grid.size.x as usize, grid.size.y as usize];
    let filled = grid.cells.iter().enumerate().filter(|c| *c.1 != 0);
    let low =
        filled.map(|(i, _)| DVec3::new((i % w) as f64, (i / w % h) as f64, (i / (w * h)) as f64));
    low.flat_map(|c| {
        let of = |k: u32, bit: u32| f64::from(k >> bit & 1);
        (0..8).map(move |k| at_m + (c + DVec3::new(of(k, 0), of(k, 1), of(k, 2))) * voxel_m)
    })
    .collect()
}

#[test]
fn the_boxes_of_the_physics_hold_the_engines_whichever_way_they_point() {
    let ship = hauler();
    let hull = &ship.physics.hull;
    for (i, engine) in ship
        .physics
        .thrusters
        .iter()
        .enumerate()
        .filter(|t| t.1.main)
    {
        let turns = |p: &Piece| p.motions.iter().any(|m| m.0 == Drive::Swing(i));
        let piece = ship.pieces.iter().position(turns).unwrap();
        let drawn = corners(&ship, piece);
        assert!(drawn.len() > 1000);
        // The drawing has the engines level, which is -90 degrees.
        for swing_deg in [-90.0f64, -60.0, -30.0, 0.0, 15.0, 30.0] {
            let turn = DQuat::from_rotation_x((swing_deg + 90.0).to_radians());
            for p in &drawn {
                let p = engine.position_m + turn * (*p - engine.position_m);
                let held = hull.iter().any(|b| b.distance_m(p) < 1e-6);
                assert!(held, "engine {i} at {swing_deg}: {}", p / VOX_M);
            }
        }
    }
}

/// With its legs in and the ball drawn in, what the ship lies on is in the boxes.
#[test]
fn the_boxes_of_the_physics_hold_the_body_and_the_stowed_legs() {
    let ship = hauler();
    let mut body = grid_corners(&ship.hull.grid, ship.hull.at_m, ship.hull.voxel_m);
    body.extend(corners(&ship, 0));
    for (i, piece) in ship.pieces.iter().enumerate() {
        let stowed = piece.motions.iter().find_map(|m| match *m {
            (Drive::LegStowed(_), Motion::Slide { by_m }) => Some(by_m),
            _ => None,
        });
        if let Some(by_m) = stowed {
            body.extend(corners(&ship, i).iter().map(|p| *p + by_m));
        } else if piece.name == "turret" {
            body.extend(corners(&ship, i));
        }
    }
    // The mast and the lamps on the roof stick out.
    for p in body.iter().filter(|p| p.y < 39.0 * VOX_M) {
        let held = ship.physics.hull.iter().any(|b| b.distance_m(*p) < 1e-6);
        assert!(held, "{}", *p / VOX_M);
    }
}

#[test]
fn an_engine_turns_as_far_as_its_thruster_and_starts_at_its_least() {
    let ship = hauler();
    let mut turned = 0;
    for (d, motion) in ship.pieces.iter().flat_map(|p| &p.motions) {
        let (
            Drive::Swing(i),
            Motion::Turn {
                axis,
                from_rad,
                to_rad,
                ..
            },
        ) = (*d, *motion)
        else {
            continue;
        };
        let engine = &ship.physics.thrusters[i];
        let swing = engine.swing.unwrap();
        assert_eq!(axis, swing.axis);
        // Drawn level: the least swing pushes ahead.
        assert_eq!(from_rad, 0.0);
        let least = DQuat::from_axis_angle(swing.axis, swing.min_rad) * engine.direction;
        assert!(least.distance(DVec3::NEG_Z) < 1e-9, "{least}");
        assert!((to_rad - (swing.full_rad() - swing.min_rad)).abs() < 1e-9);
        // A pilot who looks to steer brakes with the nose ahead (D110).
        let back = DQuat::from_axis_angle(swing.axis, swing.most_rad(true)) * engine.direction;
        assert!(back.distance(DVec3::Z) < 1e-9, "{back}");
        assert!(swing.most_rad(false) < 31.0_f64.to_radians());
        turned += 1;
    }
    assert_eq!(turned, 4);
}

/// Two jets at a time, by the numbers that their names in the sheet have. +X is starboard, +Y up
/// and -Z ahead, so a turn about +X lifts the nose and one about +Y takes it to port.
#[test]
fn the_jets_turn_the_ship_as_their_names_say() {
    let p = hauler().physics;
    let pair = |a: usize, b: usize| {
        let load = [a, b].map(|i| {
            let t = &p.thrusters[i];
            let force = t.direction * t.max_n;
            (force, (t.position_m - p.centre_of_mass_m).cross(force))
        });
        (load[0].0 + load[1].0, load[0].1 + load[1].1)
    };
    for (what, a, b, axis) in [
        ("nose to starboard, tail to port", 4, 7, DVec3::NEG_Y),
        ("nose to port, tail to starboard", 5, 6, DVec3::Y),
        ("nose port up, tail port down", 8, 10, DVec3::X),
        (
            "nose starboard down, tail starboard up",
            9,
            11,
            DVec3::NEG_X,
        ),
        ("nose port up, nose starboard down", 8, 9, DVec3::NEG_Z),
        ("tail port down, tail starboard up", 10, 11, DVec3::Z),
    ] {
        let (force, torque) = pair(a, b);
        assert_eq!(force, DVec3::ZERO, "{what}");
        let along = torque.dot(axis);
        assert!(along > 50_000.0, "{what}: {torque}");
        assert!(
            (torque - axis * along).length() < 1e-6 * along,
            "{what}: {torque}"
        );
    }
    for (what, a, b, way) in [
        ("to starboard", 4, 6, DVec3::X),
        ("to port", 5, 7, DVec3::NEG_X),
    ] {
        let (force, torque) = pair(a, b);
        assert_eq!(force, way * 24_000.0, "{what}");
        assert!(torque.length() < 1e-6 * 24_000.0, "{what}: {torque}");
    }
}
