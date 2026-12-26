use std::collections::HashSet;

use glam::DVec3;
use vx_engine::ship::build::{BuiltShip, build};
use vx_engine::ship::check::inspect;
use vx_engine::ship::model::{Drive, Motion, ShipModel, SpotKind};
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
        // The mockup's canvases stretch by as much on their quads, the warning lights by 11 %.
        assert!(
            (drawn / texels - 1.0).abs() < 0.12,
            "{name}: {drawn} for {texels}"
        );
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
fn a_full_tank_hovers_for_40_minutes() {
    let p = hauler().physics;
    // The mass falls as exp(-g burn t).
    let empty = (p.dry_mass_kg + p.tank.capacity_kg) / p.dry_mass_kg;
    let minutes = empty.ln() / (G * p.tank.burn_kg_n_s) / 60.0;
    assert!((minutes - 40.0).abs() < 0.1, "{minutes}");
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

/// Whether the middle of a hull voxel is taken: by the hull and what stands in it, by a piece at
/// rest, by the ground, by the ramp, or by the leaf of a shut door.
fn taken(ship: &ShipModel, built: &BuiltShip, shut: bool, cell: [i32; 3]) -> bool {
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
        || ship.pieces.iter().flat_map(|p| &p.blocks).any(holds)
        || (shut && holds(&door.way))
}

/// Where a body of 0.875 by 1.75 m gets to from the foot of the ramp with steps of 0.25 m, as the
/// low corner of the body in hull voxels (fit.js of the mockups).
fn walk(ship: &ShipModel, built: &BuiltShip, shut: bool) -> HashSet<[i32; 3]> {
    const WIDE: i32 = 7;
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
            full.extend((low[0]..high[0]).map(|x| taken(ship, built, shut, [x, y, z])));
        }
    }
    let full = |x, y, z| index([x, y, z]).is_none_or(|i| full[i]);
    let square = |x, z| (0..WIDE * WIDE).map(move |i| (x + i % WIDE, z + i / WIDE));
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
    let middle = |c: &[i32; 3]| {
        DVec3::new(
            f64::from(c[0]) + 3.5,
            f64::from(c[1]) + 0.5,
            f64::from(c[2]) + 3.5,
        ) * VOX_M
    };
    let inside = |c: &[i32; 3]| built.field.room_at(middle(c));

    let been = walk(&ship, &built, false);
    for (i, room) in ship.rooms.iter().enumerate() {
        let places = been.iter().filter(|c| inside(c) == Some(i as u8)).count();
        assert!(places > 10, "{}: {places}", room.name);
    }
    let stand = ship.seats[0].stand_m;
    let nearest = been.iter().map(|c| (middle(c) - stand).length());
    assert!(nearest.fold(f64::MAX, f64::min) < 0.15);

    let been = walk(&ship, &built, true);
    assert!(been.len() > 100, "around the ship");
    assert!(
        been.iter().all(|c| inside(c).is_none()),
        "through the shut door"
    );
}
