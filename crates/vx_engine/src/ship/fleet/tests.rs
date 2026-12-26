use super::*;
use crate::control::player::{Player, PlayerMode, STEP_S};
use crate::ship::testship::test_ship;
use crate::ship::trial::{Meshes, R, Sphere, Trial, jobs, standing, wait};
use vx_core::WorldPos;

fn outside() -> Player {
    Player::new(PlayerMode::Walk, WorldPos::body_fixed(DVec3::X * R))
}

#[test]
fn a_ship_is_there_when_built_and_keeps_what_was_set_before() {
    let jobs = jobs();
    let mut ships = Ships::new(true);
    let mut meshes = Meshes::default();
    let id = ships.spawn(&jobs, test_ship, standing(0.9, 0.0));
    assert!(!ships.ready(id) && !ships.settled());
    ships.set_door(id, 0, true);
    wait(&mut ships, &jobs, &mut meshes);
    assert!(ships.ready(id) && meshes.uploaded == 1);
    assert_eq!(ships.state(id).unwrap().fuel_kg, 100.0);
    assert!(ships.facts(id).unwrap().faces > 0);
    for _ in 0..130 {
        ships.step(STEP_S, &outside(), DVec3::X * R, Some(&Sphere));
    }
    assert_eq!(ships.door(id, 0), 1.0);
    ships.remove(id);
    ships.poll(&jobs, 0.01, &mut meshes);
    assert_eq!(meshes.freed, [ShipHandle(1)]);
    assert_eq!(ships.stats().count, 0);
}

/// A mesh of several frames' worth: the ship is there with its last byte, and one taken away on the
/// way leaves nothing on the GPU.
#[test]
fn a_mesh_is_copied_over_frames() {
    let jobs = jobs();
    let mut ships = Ships::new(true);
    let mut meshes = Meshes {
        parts: 3,
        ..Default::default()
    };
    let id = ships.spawn(&jobs, test_ship, standing(0.9, 0.0));
    while meshes.uploaded == 0 {
        ships.poll(&jobs, 0.01, &mut meshes);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    for part in 0..3 {
        assert!(!ships.ready(id) && !ships.settled(), "part {part}");
        ships.poll(&jobs, 0.01, &mut meshes);
    }
    assert!(ships.ready(id));

    let id = ships.spawn(&jobs, test_ship, standing(0.9, 0.0));
    while meshes.uploaded == 1 {
        ships.poll(&jobs, 0.01, &mut meshes);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    ships.remove(id);
    assert_eq!(ships.to_drop.len(), 1, "its build is kept for a job");
    ships.poll(&jobs, 0.01, &mut meshes);
    assert_eq!(meshes.freed, [ShipHandle(2)]);
    assert!(ships.to_drop.is_empty());
}

#[test]
fn a_failed_build_says_why() {
    let jobs = jobs();
    let mut ships = Ships::new(true);
    let mut meshes = Meshes::default();
    let lost = ships.spawn(&jobs, || panic!("a broken model"), standing(0.9, 0.0));
    wait(&mut ships, &jobs, &mut meshes);
    assert!(ships.error(lost).is_some());
    assert!(!ships.ready(lost) && meshes.uploaded == 0);
}

#[test]
fn a_changed_asset_replaces_the_ship_in_place_and_a_broken_one_does_not() {
    let dir = std::env::temp_dir().join(format!("vx-fleet-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/test_asset/box");
    let sheet = std::fs::read_to_string(source.join("sheet.ron")).unwrap();
    std::fs::copy(source.join("art.vxm"), dir.join("art.vxm")).unwrap();
    std::fs::write(dir.join("sheet.ron"), &sheet).unwrap();
    let jobs = jobs();
    let mut ships = Ships::new(true);
    let mut meshes = Meshes::default();
    let pose = standing(0.9, 0.0);
    let id = ships.spawn_asset(&jobs, &dir, pose);
    wait(&mut ships, &jobs, &mut meshes);
    ships.set_door(id, 0, true);
    for _ in 0..1200 {
        ships.step(STEP_S, &outside(), DVec3::X * R, Some(&Sphere));
    }
    let mut change = |text: &str, meshes: &mut Meshes, done: &dyn Fn(&Ships, &Meshes) -> bool| {
        std::fs::write(dir.join("sheet.ron"), text).unwrap();
        for _ in 0..6000 {
            ships.poll(&jobs, 0.01, meshes);
            if done(&ships, meshes) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        panic!("the change was not taken up");
    };
    change(&format!("{sheet}\n// two\n"), &mut meshes, &|_, m| {
        m.uploaded == 2 && !m.freed.is_empty()
    });
    assert_eq!(meshes.freed, [ShipHandle(1)]);
    change("no sheet at all", &mut meshes, &|s, _| {
        s.error(id).is_some()
    });
    assert_eq!(meshes.freed.len(), 1);
    assert!(ships.ready(id));
    assert_eq!(ships.door(id, 0), 1.0);
    assert_eq!(ships.state(id).unwrap().pose, pose);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_picture_shows_the_ship_between_its_steps() {
    let start = standing(0.9, 0.0);
    let mut t = Trial::new(start);
    let mut next = start;
    next.position_m += DVec3::X * 1.5;
    t.ships.fly_to(t.id, next);
    t.ships.step(STEP_S, &outside(), DVec3::X * R, None);
    t.ships.begin_frame(0.25);
    let moved = t.ships.pose(t.id).unwrap().position_m - start.position_m;
    assert!((moved.x - 0.375).abs() < 1.0e-9);

    // Placed, it is there at once and at rest.
    t.ships.place(t.id, start);
    t.ships.begin_frame(0.7);
    assert_eq!(t.ships.pose(t.id), Some(start));
}

#[test]
fn rooms_are_drawn_from_near_and_nothing_with_no_ships() {
    let mut t = Trial::new(standing(0.9, 0.0));
    let at = t.pose().position_m;
    let up = at.normalize();
    t.ships.set_glow(t.id, 1, 0.5);
    t.ships.set_lamps(t.id, false);
    let near = t.ships.draws(at + up * 30.0)[0].clone();
    assert_ne!(near.rooms, 0);
    assert_eq!(
        (near.pieces.len(), near.pieces[1].glow, near.lamps),
        (3, 0.5, 0.0)
    );
    assert!(!near.pieces[2].visible, "the ramp is in");
    assert_eq!(t.ships.draws(at + up * 200.0)[0].rooms, 0);
    assert!(t.ships.screens_near(at + up * 5.0, 6.0));
    assert!(!t.ships.screens_near(at + up * 20.0, 6.0));
    let mut hidden = Ships::new(false);
    hidden.ships = std::mem::take(&mut t.ships.ships);
    assert!(hidden.draws(at).is_empty());
}

/// The leaf slides 1.25 m on its door's drive.
#[test]
fn a_held_drive_moves_its_piece_and_lets_go() {
    let mut t = Trial::new(standing(0.9, 0.0));
    let eye = t.pose().position_m;
    let mut slid = |share: Option<f64>| {
        t.ships.hold_drive(t.id, Drive::Door(0), share);
        t.ships.begin_frame(0.0);
        t.ships.draws(eye)[0].pieces[1].offset_m.z
    };
    assert_eq!(slid(Some(0.5)), 0.625);
    assert_eq!(slid(None), 0.0);
}

#[test]
fn a_level_pose_points_its_bow_ahead() {
    let origin = DVec3::new(3.0, 4.0, -5.0) * 100.0;
    let ahead = DVec3::new(1.0, 0.2, 0.4);
    let pose = level_pose(origin, ahead);
    let up = origin.normalize();
    assert!(pose.dir_out(DVec3::Y).distance(up) < 1.0e-12);
    let bow = pose.dir_out(DVec3::NEG_Z);
    assert!(bow.dot(up).abs() < 1.0e-12 && bow.dot(ahead) > 0.0);
    assert!(up.cross(ahead).dot(bow).abs() < 1.0e-9);
    // Straight down there is no bow to point, but still a pose.
    assert!(level_pose(origin, -up).orientation.is_finite());
}

/// What the trials of the walker need beyond the public functions.
impl Ships {
    /// Changes the model alone, as a reload that keeps the hull would.
    pub(crate) fn edit_model(&mut self, id: ShipId, edit: impl FnOnce(&mut ShipModel)) {
        if let Some(body) = self.get_mut(id).and_then(|s| s.body.as_mut()) {
            edit(&mut body.model);
        }
    }

    pub(crate) fn radius_m(&self, id: ShipId) -> f64 {
        let body = self.get(id).and_then(|s| s.body.as_ref());
        body.map_or(0.0, |b| b.radius_m)
    }
}
