//! The main ship and the hauler at its hatch, as they ship (D98, D99).

use std::path::Path;

use glam::{DQuat, DVec3};
use vx_core::{Budgets, Pose, WorldPos};
use vx_physics::{Course, ShipBox};

use super::build::{BuiltShip, build};
use super::check::inspect;
use super::course::CourseOver;
use super::dock::{Docking, docked_at};
use super::flight::tests::Rig;
use super::level_pose;
use super::load;
use super::model::ShipModel;
use super::trial::{Meshes, Trial, jobs, standing, wait};
use crate::control::camera::MoveInput;
use crate::control::player::{BODY_RADIUS_M, STEP_S};
use crate::scene::tests::scene;

const VOXEL_M: f64 = 0.125;

pub(super) fn asset(name: &str) -> ShipModel {
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/models");
    load(&models.join(name)).unwrap()
}

/// The main ship high over the ground with the hauler docked, both doors shut, and the walker at
/// `start` in the main ship's space.
fn trial(start: DVec3) -> Trial {
    let up = DVec3::Y * 200.0;
    let low = standing(0.0, 0.0);
    let pose = Pose::body_fixed(low.point_out(up), low.orientation);
    let mut t = Trial::of(|| asset("mothership"), pose);
    t.floor_m = 0.0;
    let jobs = jobs();
    let hauler = t.ships.spawn(&jobs, || asset("hauler"), pose);
    wait(&mut t.ships, &jobs, &mut Meshes::default());
    t.ships.dock_now(hauler, t.id);
    let feet = pose.point_out(start + DVec3::Y * (BODY_RADIUS_M + 0.01));
    t.view
        .place(WorldPos::body_fixed(feet), pose.dir_out(DVec3::NEG_X));
    t.steps(60, MoveInput::default());
    t
}

fn at(x: f64, z: f64) -> DVec3 {
    DVec3::new(x, 0.0, z) * VOXEL_M
}

/// Most the feet may be off the floor, metres.
const FLAT_M: f64 = 0.01;
/// The plane between the docks, in hull voxels.
const PLANE: f64 = 72.5;

/// Walks to a place given in hull voxels, with the floor under the feet all the way.
fn walk(t: &mut Trial, x: f64, z: f64) {
    let to = at(x, z);
    for _ in 0..1500 {
        let way = (to - t.feet()) * DVec3::new(1.0, 0.0, 1.0);
        if way.length() < 0.08 {
            return;
        }
        t.face(way);
        t.step(MoveInput {
            forward: true,
            ..Default::default()
        });
        let feet = t.feet();
        let height = feet.y - BODY_RADIUS_M;
        assert!(height.abs() < FLAT_M, "{height} m at {}", feet / VOXEL_M);
        assert!(t.view.player.grounded, "no floor at {}", feet / VOXEL_M);
    }
    panic!("stuck at {} on the way to {to}", t.feet() / VOXEL_M);
}

/// Without the hauler and so low that the hatch opens (D99): the main ship's own floor bears up to
/// the plane.
#[test]
fn the_collar_has_a_floor_from_the_haulers_place_to_the_corridor() {
    let mut t = trial(at(0.0, 70.0));
    let hauler = t.ships.ships[1].id;
    t.ships.remove(hauler);
    let mut low = t.pose();
    low.position_m = low.point_out(DVec3::NEG_Y * 140.0);
    t.ships.place(t.id, low);
    t.steps(1, MoveInput::default());
    t.ships.set_door(t.id, 0, true);
    t.steps(300, MoveInput::default());
    walk(&mut t, PLANE - 1.0, 70.0);
    walk(&mut t, 0.0, 70.0);
}

#[test]
fn the_corridor_is_walked_from_the_hatch_to_the_cabin() {
    let mut t = trial(at(60.0, 70.0));
    for (x, z) in [(0.0, 70.0), (0.0, 125.5), (20.0, 125.5), (20.0, 134.0)] {
        walk(&mut t, x, z);
    }
    let deck = t.ships.deck(t.id).unwrap();
    assert_eq!(deck.room_at(t.feet()), Some(1), "in the cabin");
    // The way back, and both ends of the corridor.
    for (x, z) in [(20.0, 125.5), (0.0, 125.5), (0.0, 188.0), (0.0, 10.0)] {
        walk(&mut t, x, z);
    }
}

#[test]
fn a_walker_goes_through_the_collar_into_the_docked_hauler_and_back() {
    let mut t = trial(at(0.0, 70.0));
    // The hauler is the second ship.
    let hauler = t.ships.ships[1].id;
    t.ships.set_door(t.id, 0, true);
    t.ships.set_door(hauler, 0, true);
    t.steps(600, MoveInput::default());
    assert_eq!((t.ships.door(t.id, 0), t.ships.door(hauler, 0)), (1.0, 1.0));
    for _ in 0..2 {
        walk(&mut t, 86.0, 70.0);
        assert_eq!(t.view.aboard(), Some(hauler));
        walk(&mut t, 0.0, 70.0);
        assert_eq!(t.view.aboard(), Some(t.id));
    }
}

#[test]
fn the_shut_hatch_stops_the_walker_in_the_collar() {
    let mut t = trial(at(50.0, 70.0));
    t.face(DVec3::X);
    let input = MoveInput {
        forward: true,
        ..Default::default()
    };
    t.steps(300, input);
    let x = t.feet().x / VOXEL_M;
    assert!((60.0..67.5).contains(&x), "stopped at {x}");
}

/// The place that the drawing's `STATION.dock` gives, but for the half cell that the turn adds
/// across.
#[test]
fn the_docked_hauler_lies_as_drawn() {
    let at = docked_at(&asset("hauler").docks[0], &asset("mothership").docks[0]);
    for (from, to) in [
        ([20.5, 14.0, 42.0], [72.5, 0.0, 70.0]),
        ([0.0, 0.0, 0.0], [93.0, -14.0, 112.0]),
    ] {
        let got = at.point_out(DVec3::from(from) * VOXEL_M) / VOXEL_M;
        assert!(got.distance(to.into()) < 1e-9, "{got} for {to:?}");
    }
    assert!(at.dir_out(DVec3::NEG_Z).distance(DVec3::Z) < 1e-12);
}

/// Lower bound of the distance between the box `a`, turned and then moved, and `b`: the widest gap
/// along a face normal of either or an edge of both.
fn gap_m(a: &ShipBox, turn: DQuat, shift: DVec3, b: &ShipBox) -> f64 {
    let own = DVec3::AXES.map(|axis| turn * axis);
    let edges = own
        .into_iter()
        .flat_map(|u| DVec3::AXES.map(|v| u.cross(v).normalize_or_zero()));
    let way = turn * a.centre_m + shift - b.centre_m;
    own.into_iter()
        .chain(DVec3::AXES)
        .chain(edges)
        .map(|n| {
            let reach = own[0].dot(n).abs() * a.half_m.x
                + own[1].dot(n).abs() * a.half_m.y
                + own[2].dot(n).abs() * a.half_m.z;
            way.dot(n).abs() - reach - b.half_m.dot(n.abs())
        })
        .fold(f64::NEG_INFINITY, f64::max)
}

/// A hauler is caught up to 0.5 m and 2 degrees off its docked place (D99): it must not touch the
/// main ship before.
#[test]
fn the_coarse_hulls_leave_room_for_a_hauler_that_arrives_off_its_place() {
    let (hauler, main) = (asset("hauler"), asset("mothership"));
    let (own, other) = (hauler.docks[0], main.docks[0]);
    let docked_turn = docked_at(&own, &other).orientation;
    let mut least = (f64::INFINITY, String::new());
    for i in 0..27 {
        let axis = DVec3::new(f64::from(i % 3), f64::from(i / 3 % 3), f64::from(i / 9)) - 1.0;
        let off = DQuat::from_scaled_axis(axis.normalize_or_zero() * 2f64.to_radians());
        // It turns about its dock.
        let turn = off * docked_turn;
        let shift = other.centre_m - turn * own.centre_m;
        for a in &hauler.physics.hull {
            for b in &main.physics.hull {
                let gap = gap_m(a, turn, shift, b);
                if gap < least.0 {
                    least = (gap, format!("{a:?} and {b:?}, turned about {axis}"));
                }
            }
        }
    }
    println!("least gap {:.3} m: {}", least.0, least.1);
    assert!(least.0 >= 0.5, "{} m between {}", least.0, least.1);
}

/// The pilot leaves the main ship, and the hulls keep their distance on the way.
#[test]
fn the_hauler_undocks_from_the_main_ship() {
    let mut t = trial(at(0.0, 70.0));
    let hauler = t.ships.ships[1].id;
    for ship in [t.id, hauler] {
        t.ships.set_door(ship, 0, true);
    }
    t.steps(300, MoveInput::default());
    walk(&mut t, 86.0, 70.0);
    t.view.sit(&t.ships, hauler, 0);
    t.steps(100, MoveInput::default());
    assert_eq!(t.ships.undock(hauler), Ok(()));
    let (own, main) = (
        asset("hauler").physics.hull,
        asset("mothership").physics.hull,
    );
    let mut least_m = f64::INFINITY;
    let mut steps = 0;
    while t.ships.docking(hauler).is_some() {
        t.steps(1, MoveInput::default());
        steps += 1;
        assert!(steps < 2000, "never out");
        if t.ships.docking(hauler) != Some(Docking::Leaving) || steps % 60 != 0 {
            continue;
        }
        assert_eq!((t.ships.door(t.id, 0), t.ships.door(hauler, 0)), (0.0, 0.0));
        let (outer, pose) = (t.pose(), t.ships.state(hauler).unwrap().pose);
        let turn = outer.orientation.inverse() * pose.orientation;
        let shift = outer.point_in(pose.position_m);
        let gaps = own
            .iter()
            .flat_map(|a| main.iter().map(move |b| gap_m(a, turn, shift, b)));
        let gap = gaps.fold(f64::INFINITY, f64::min);
        least_m = least_m.min(gap);
    }
    println!("least gap on the way out {least_m:.3} m");
    assert!((0.5..100.0).contains(&least_m), "{least_m}");
    assert_eq!(t.view.seat(), Some((hauler, 0)));
}

/// Middle of every voxel of the shell, with its size.
fn shell_cells(model: &ShipModel) -> Vec<(DVec3, f64)> {
    let shell = model.parts.iter().find(|p| p.shell).unwrap();
    let size = shell.grid.size;
    let mut cells = Vec::new();
    for z in 0..size.z {
        for y in 0..size.y {
            for x in 0..size.x {
                if shell.grid.cells[(x + size.x * (y + size.y * z)) as usize] != 0 {
                    let middle = DVec3::new(f64::from(x), f64::from(y), f64::from(z)) + 0.5;
                    cells.push((shell.at_m + middle * shell.voxel_m, shell.voxel_m));
                }
            }
        }
    }
    cells
}

#[test]
fn the_outside_is_nowhere_in_the_rooms_and_the_field_covers_the_rooms_alone() {
    let model = asset("mothership");
    let hull = &model.hull;
    let size = hull.grid.size;
    let mut looked_at = 0;
    for (middle, voxel_m) in shell_cells(&model) {
        let low = ((middle - voxel_m * 0.5 - hull.at_m) / hull.voxel_m).round();
        if low.cmplt(DVec3::splat(-3.0)).any() || low.cmpge(size.as_dvec3()).any() {
            continue;
        }
        looked_at += 1;
        for (x, y, z) in (0..64).map(|i| (i % 4, i / 4 % 4, i / 16)) {
            let c = low + DVec3::new(f64::from(x), f64::from(y), f64::from(z));
            if c.cmplt(DVec3::ZERO).any() || c.cmpge(size.as_dvec3()).any() {
                continue;
            }
            let c = c.as_uvec3();
            let i = (c.x + size.x * (c.y + size.y * c.z)) as usize;
            assert!(hull.room[i] == 0 && hull.grid.cells[i] == 0, "at {c}");
        }
    }
    assert!(looked_at > 50, "{looked_at}");
    let warnings = inspect(&model, 4).unwrap().warnings;
    assert!(
        !warnings.iter().any(|w| w.contains("open to")),
        "{warnings:?}"
    );
}

#[test]
fn both_ships_fit_the_budget() {
    let built: Vec<BuiltShip> = ["hauler", "mothership"]
        .into_iter()
        .map(|name| {
            let start = std::time::Instant::now();
            let built = build(&asset(name), 4).unwrap();
            println!(
                "{name}: {} bytes, built in {:.2} s",
                built.mesh.bytes(),
                start.elapsed().as_secs_f64()
            );
            built
        })
        .collect();
    let bytes: u64 = built.iter().map(|b| b.mesh.bytes() as u64).sum();
    assert!(bytes < Budgets::GPU_SHIP_BYTES as u64, "{bytes}");
}

#[test]
fn it_only_stands() {
    let model = asset("mothership");
    assert!(model.physics.legs.is_empty() && model.physics.thrusters.is_empty());
    assert!(super::fleet::stands_only(&model.physics));
    assert!(model.doors[0].ramp.is_none());
}

/// The hauler flies a course to the hatch over real terrain, is caught, takes on fuel and goes home
/// with both doors shut.
#[test]
fn the_hauler_comes_by_a_course_is_filled_and_goes_home() {
    let mut rig = Rig::over(scene(), || asset("hauler"), 4.0);
    let id = rig.id;
    rig.until("asleep", |r| r.state().asleep);
    let home = rig.state().pose;
    let up = rig.up;
    let ahead = home.dir_out(DVec3::NEG_Z);
    let berth = level_pose(home.position_m + up * 20_000.0, ahead);
    let jobs = jobs();
    let main = (rig.ships).spawn(&jobs, || asset("mothership"), berth);
    wait(&mut rig.ships, &jobs, &mut Meshes::default());
    rig.ships.begin_frame(0.0);
    rig.view.sit(&rig.ships, id, 0);
    let from_m = berth.dir_out(DVec3::X * 100.0);
    let pose = rig.ships.docking_pose(id, 0, main, 0).unwrap();
    let fly = |rig: &mut Rig, course| {
        rig.ships.set_course(id, course).unwrap();
        let mut last_m_s = 0.0;
        for step in 0.. {
            if rig.ships.course(id).is_none() {
                println!("{:.0} s, {last_m_s:.3} m/s", f64::from(step) * STEP_S);
                break;
            }
            last_m_s = rig.state().velocity_m_s.length();
            rig.steps(1);
            assert!(step < 120 * 400, "{:?}", rig.state());
            if rig.state().waits_for_ground {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        assert_eq!(rig.ships.course_over(id), Some(CourseOver::Arrived));
        last_m_s
    };
    let arrival_m_s = fly(&mut rig, Course::Meet { pose, from_m });
    assert!(arrival_m_s < 0.2, "{arrival_m_s}");
    rig.until("held", |r| r.ships.docking(id) == Some(Docking::Docked));
    for ship in [id, main] {
        rig.ships.set_door(ship, 0, true);
    }
    // 200 kg/s, while the doors open.
    let before_kg = rig.state().fuel_kg;
    let capacity_kg = asset("hauler").physics.tank.capacity_kg;
    assert!(before_kg < capacity_kg - 100.0, "{before_kg}");
    let missing_kg = capacity_kg - before_kg;
    rig.ships.add_fuel(id, 50.0);
    assert!((rig.state().fuel_kg - before_kg - 50.0).abs() < 1.0e-6);
    for _ in 0..(missing_kg / 200.0 / STEP_S) as u32 + 240 {
        rig.ships.add_fuel(id, 200.0 * STEP_S);
        rig.steps(1);
        assert_eq!(rig.state().pose, pose);
        assert_eq!(rig.ships.docking(id), Some(Docking::Docked));
    }
    assert_eq!(rig.state().fuel_kg, capacity_kg);
    assert_eq!((rig.ships.door(id, 0), rig.ships.door(main, 0)), (1.0, 1.0));
    let land = Course::Land {
        at_m: home.position_m,
        ahead,
    };
    fly(&mut rig, land);
    assert_eq!((rig.ships.door(id, 0), rig.ships.door(main, 0)), (0.0, 0.0));
    let off_m = rig.state().pose.position_m.distance(home.position_m);
    assert!(off_m < 1.0, "{off_m}");
    assert_eq!(rig.view.seat(), Some((id, 0)));

    // Put to its place with the engines off and the player far below, it is held there too.
    rig.view.stand_up(&rig.ships);
    let feet = home.point_out(DVec3::new(20.0, 3.0, 0.0));
    rig.view.place(WorldPos::body_fixed(feet), ahead);
    rig.ships.controls_mut(id).unwrap().engines = false;
    rig.ships.place(id, pose);
    rig.until("held", |r| r.ships.docking(id) == Some(Docking::Docked));
    assert_eq!((rig.state().pose, rig.view.aboard()), (pose, None));

    // An undocking that is called off, then one by hand: with the engines on it comes to rest.
    rig.ships.undock(id).unwrap();
    assert_eq!(rig.ships.docking(id), Some(Docking::Closing));
    rig.ships.stay_docked(id);
    rig.steps(200);
    assert_eq!(rig.ships.docking(id), Some(Docking::Docked));
    rig.ships.controls_mut(id).unwrap().engines = true;
    rig.ships.undock(id).unwrap();
    rig.until("out", |r| r.ships.docking(id).is_none());
    rig.steps(120 * 10);
    let (off_m, m_s) = (
        rig.state().pose.position_m.distance(pose.position_m),
        rig.state().velocity_m_s.length(),
    );
    println!("{off_m:.2} m out, {m_s:.4} m/s");
    assert!((10.0..15.0).contains(&off_m) && m_s < 0.05);
}
