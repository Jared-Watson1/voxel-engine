use vx_physics::Controls;

use super::*;
use crate::control::camera::MoveInput;
use crate::control::player::{BODY_RADIUS_M, STEP_S};
use crate::ship::flight::tests::Rig;
use crate::ship::level_pose;
use crate::ship::model::SpotKind;
use crate::ship::testship::{docking_ship, station_ship, with_port_door};
use crate::ship::trial::{Meshes, SILL_M, Trial, jobs, standing, wait};

/// Height of the feet over the floor of either test ship at rest.
const FEET_Y: f64 = SILL_M + BODY_RADIUS_M;
/// Middle of the hatch in either ship's space.
const HATCH_Z: f64 = 2.125;
/// The station's own hatch is as far out in the flying ship's space, and its room begins here.
const STATION_ROOM_X: f64 = 1.75 + 2.0 * 0.0625 + 4.75 + 0.25;

/// The flying ship held at the station high over the planet, with the walker in it.
struct Docked {
    t: Trial,
    station: ShipId,
}

pub(crate) fn spawn_station(ships: &mut Ships, pose: Pose, door_outside: bool) -> ShipId {
    let jobs = jobs();
    let id = ships.spawn(&jobs, move || station_ship(door_outside), pose);
    wait(ships, &jobs, &mut Meshes::default());
    ships.begin_frame(0.0);
    id
}

impl Ships {
    /// Puts `ship` to the first dock of `other` with its own first one, held there.
    pub(crate) fn dock_now(&mut self, ship: ShipId, other: ShipId) {
        let docked = self.docking_pose(ship, 0, other, 0).unwrap();
        self.place(ship, docked);
        self.links.push(Link {
            ship,
            dock: 0,
            other,
            other_dock: 0,
            way: Way::Held,
            leaves: false,
            in_the_way: false,
            at: compose(&inverse(&self.state(other).unwrap().pose), &docked),
        });
    }
}

impl Docked {
    /// 362 km up, the station turned by `turn_rad` about its up.
    fn new(door_outside: bool, turn_rad: f64) -> Self {
        let mut pose = standing(0.9, 0.0);
        let up = pose.position_m.normalize();
        pose.position_m += up * 362_000.0;
        pose.orientation = level_pose(pose.position_m, pose.dir_out(DVec3::NEG_Z)).orientation;
        let mut t = Trial::of(docking_ship, pose);
        let turned = DQuat::from_axis_angle(up, turn_rad) * pose.orientation;
        let at = Pose::body_fixed(pose.position_m + up * 50.0, turned);
        let station = spawn_station(&mut t.ships, at, door_outside);
        t.ships.dock_now(t.id, station);
        t.view.sit(&t.ships, t.id, 0);
        t.view.stand_up(&t.ships);
        t.steps(100, MoveInput::default());
        Self { t, station }
    }

    fn doors(&mut self, open: bool) {
        for id in [self.t.id, self.station] {
            self.t.ships.set_door(id, 0, open);
        }
        self.t.steps(130, MoveInput::default());
    }

    fn shares(&self) -> [f64; 2] {
        [self.t.id, self.station].map(|id| self.t.ships.door(id, 0))
    }

    fn go(&mut self, x: f64, z: f64) {
        assert!(self.t.walk_to(x, z, false), "stuck at {}", self.t.feet());
    }

    /// Before the hatch of the flying ship.
    fn go_to_the_hatch(&mut self) {
        for (x, z) in [(-0.375, -1.4), (-0.375, 0.1), (0.3, 0.7), (0.6, HATCH_Z)] {
            self.go(x, z);
        }
    }

    fn camera(&self) -> DVec3 {
        self.t.view.camera.forward()
    }
}

#[test]
fn docked_ships_face_each_other_with_one_up() {
    let its = Dock {
        door: 0,
        centre_m: DVec3::new(2.5, 1.0, -3.0),
        outward: DVec3::new(0.6, 0.0, 0.8),
        up: DVec3::Y,
    };
    let other = Dock {
        door: 0,
        centre_m: DVec3::new(-9.0, 4.0, 60.0),
        outward: DVec3::NEG_Z,
        up: DVec3::Y,
    };
    let at = docked_at(&its, &other);
    assert!(at.point_out(its.centre_m).distance(other.centre_m) < 1.0e-12);
    assert!(at.dir_out(its.outward).distance(-other.outward) < 1.0e-12);
    assert!(at.dir_out(its.up).distance(other.up) < 1.0e-12);
    assert!((at.orientation.length() - 1.0).abs() < 1.0e-12);
    let back = compose(&inverse(&at), &at);
    assert!(back.position_m.length() < 1.0e-12 && back.orientation.w.abs() > 1.0 - 1.0e-12);
}

/// How the walker crosses.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Pace {
    Walk,
    Sprint,
    Jump,
    Slant,
}

/// The worst of a way between the ships.
#[derive(Debug, Default)]
struct Seen {
    crossings: u32,
    /// Change of the eye's step in the step that changes ship, and in any other.
    crossing_m: f64,
    jerk_m: f64,
    turn_rad: f64,
    /// Of the feet over or under the floor.
    off_floor_m: f64,
    lowest_m: f64,
}

fn cross(d: &mut Docked, how: Pace, to_x: f64) -> Seen {
    let mut seen = Seen {
        lowest_m: f64::INFINITY,
        ..Seen::default()
    };
    let out = (to_x - d.t.feet().x).signum();
    let aside = if how == Pace::Slant { 0.12 } else { 0.0 };
    d.t.face(DVec3::new(out, 0.0, aside).normalize());
    d.t.steps(1, MoveInput::default());
    let look = d.camera();
    let mut last: Option<(DVec3, DVec3)> = None;
    for step in 0..1500 {
        if (to_x - d.t.feet().x) * out <= 0.0 {
            d.t.steps(120, MoveInput::default());
            return seen;
        }
        let before = d.t.view.aboard();
        d.t.step(MoveInput {
            forward: true,
            boost: matches!(how, Pace::Sprint | Pace::Jump),
            up: how == Pace::Jump && step % 100 < 50,
            ..Default::default()
        });
        assert!(d.t.view.aboard().is_some(), "{how:?} at {}", d.t.feet());
        let eye = d.t.view.camera.position.m;
        let crossed = d.t.view.aboard() != before;
        seen.crossings += u32::from(crossed);
        if let Some((from, way)) = last {
            let jerk = (eye - from - way).length();
            let worst = if crossed {
                &mut seen.crossing_m
            } else {
                &mut seen.jerk_m
            };
            *worst = worst.max(jerk);
        }
        last = Some((eye, last.map_or(DVec3::ZERO, |(from, _)| eye - from)));
        seen.turn_rad = seen.turn_rad.max(look.cross(d.camera()).length());
        let height = d.t.feet().y - FEET_Y;
        seen.lowest_m = seen.lowest_m.min(height);
        if how != Pace::Jump {
            assert!(d.t.view.player.grounded, "{how:?} at {}", d.t.feet());
            seen.off_floor_m = seen.off_floor_m.max(height.abs());
        }
    }
    panic!("{how:?}: stuck at {}", d.t.feet());
}

#[test]
fn a_walker_crosses_and_comes_back() {
    for (door_outside, turn_rad) in [(true, 0.0), (false, 0.7), (true, -2.3)] {
        let mut d = Docked::new(door_outside, turn_rad);
        d.doors(true);
        assert_eq!(d.shares(), [1.0; 2]);
        d.go_to_the_hatch();
        for how in [Pace::Walk, Pace::Sprint, Pace::Jump, Pace::Slant] {
            for (to_x, there) in [(STATION_ROOM_X + 0.7, d.station), (0.6, d.t.id)] {
                let seen = cross(&mut d, how, to_x);
                println!("{door_outside} {turn_rad} {how:?}: {seen:?}");
                assert_eq!((seen.crossings, d.t.view.aboard()), (1, Some(there)));
                assert!(seen.crossing_m < 1.0e-3, "{how:?}: {seen:?}");
                assert!(seen.turn_rad < 0.01_f64.to_radians(), "{how:?}: {seen:?}");
                assert!(seen.lowest_m > -1.0e-3, "{how:?}: {seen:?}");
                assert!(seen.off_floor_m < 1.0e-3, "{how:?}: {seen:?}");
            }
            d.go(0.6, HATCH_Z);
        }
    }
}

#[test]
fn nobody_who_stands_between_the_ships_moves_or_changes_ship() {
    let mut d = Docked::new(true, 1.1);
    d.doors(true);
    d.go_to_the_hatch();
    let plane_x = 1.75 + 0.0625;
    for x in [plane_x, plane_x + 0.3, plane_x - 0.3] {
        assert!(d.t.walk_to(x, HATCH_Z, false), "{}", d.t.feet());
        let (feet, ship) = (d.t.view.player.local_feet_m(), d.t.view.aboard());
        let look = d.camera();
        d.t.steps(600, MoveInput::default());
        assert_eq!(d.t.view.player.local_feet_m(), feet);
        assert_eq!(d.t.view.aboard(), ship);
        assert!(look.cross(d.camera()).length() < 1.0e-9);
    }
}

/// The player goes nowhere, but the two ships are put 30 km further, past any distance at which the
/// scene takes a new render origin.
#[test]
fn standing_still_across_a_move_of_the_render_origin() {
    let mut d = Docked::new(true, 0.4);
    d.doors(true);
    d.go_to_the_hatch();
    for x in [1.75, 2.1] {
        assert!(d.t.walk_to(x, HATCH_Z, false), "{}", d.t.feet());
        let look = d.t.view.camera.local_forward();
        let ship = d.t.view.aboard();
        let feet = d.t.view.player.local_feet_m();
        for _ in 0..5 {
            let mut pose = d.t.ships.state(d.station).unwrap().pose;
            pose.position_m += pose.dir_out(DVec3::new(0.6, 0.0, 0.8)) * 30_000.0;
            d.t.ships.place(d.station, pose);
            let docked = d.t.ships.docking_pose(d.t.id, 0, d.station, 0).unwrap();
            assert_eq!(d.t.pose().position_m, docked.position_m);
            for _ in 0..3 {
                d.t.frame(MoveInput::default(), 0.013);
                assert_eq!(d.t.view.aboard(), ship);
                assert_eq!(d.t.view.player.local_feet_m(), feet);
                assert!(look.distance(d.t.view.camera.local_forward()) < 1.0e-9);
                // In the picture the eye is where it is in both ships, to a tenth of a millimetre.
                let camera = d.t.view.camera.position.m;
                let draws = d.t.ships.draws(camera).to_vec();
                for (id, draw) in [d.t.id, d.station].into_iter().zip(draws) {
                    let state = d.t.ships.state(id).unwrap().pose;
                    let eye = state.point_in(d.t.view.player.eye_m()).as_vec3();
                    let off = draw.offset_m + draw.rotation * eye;
                    assert!(off.length() < 1.0e-4, "{off}");
                }
            }
        }
    }
}

#[test]
fn the_hatch_stays_open_for_someone_in_it() {
    let mut d = Docked::new(false, 0.0);
    d.doors(true);
    assert_eq!(d.t.ships.docking(d.t.id), Some(Docking::Docked));
    // In the flying ship's doorway, on the plane, in the collar, in the station's doorway.
    d.go_to_the_hatch();
    for x in [1.6, 1.81, 4.0, STATION_ROOM_X - 0.1] {
        assert!(d.t.walk_to(x, HATCH_Z, false), "{}", d.t.feet());
        assert_eq!(d.t.ships.undock(d.t.id), Err(InTheWay), "at {x}");
        d.t.steps(240, MoveInput::default());
        assert_eq!(d.shares(), [1.0; 2], "at {x}");
        assert_eq!(d.t.ships.docked(d.t.id), Some(d.station));
    }
    // A door that is shut by hand opens again only for whoever is in its own way.
    d.go(1.6, HATCH_Z);
    d.t.ships.set_door(d.t.id, 0, false);
    d.t.steps(240, MoveInput::default());
    assert_eq!(d.shares(), [1.0; 2]);

    // Stepping into the collar while the doors shut calls the undocking off.
    let mut d = Docked::new(true, 0.0);
    d.doors(true);
    d.go_to_the_hatch();
    d.go(STATION_ROOM_X + 0.7, HATCH_Z);
    d.t.steps(1, MoveInput::default());
    assert_eq!(d.t.ships.undock(d.t.id), Ok(()));
    d.t.face(DVec3::NEG_X);
    let walk = MoveInput {
        forward: true,
        ..Default::default()
    };
    d.t.steps(2, walk);
    assert_eq!(d.t.ships.docking(d.t.id), Some(Docking::Closing));
    d.t.steps(60, walk);
    assert_eq!(d.t.ships.docking(d.t.id), Some(Docking::Docked));
    d.t.steps(120, MoveInput::default());
    assert_eq!(d.shares(), [1.0; 2]);
}

/// Pressed against a door as it shuts from within the ship, nobody stops the undocking.
#[test]
fn a_sprinter_against_the_shutting_door_stays_aboard() {
    let mut d = Docked::new(true, 0.0);
    d.doors(true);
    d.go_to_the_hatch();
    d.t.steps(1, MoveInput::default());
    assert_eq!(d.t.ships.undock(d.t.id), Ok(()));
    d.t.steps(2, MoveInput::default());
    d.t.face(DVec3::X);
    let sprint = MoveInput {
        forward: true,
        boost: true,
        ..Default::default()
    };
    d.t.steps(1500, sprint);
    assert_eq!(d.t.view.aboard(), Some(d.t.id));
    assert!(d.t.feet().x < 1.5 && d.t.view.player.grounded);
    assert_eq!((d.t.ships.docking(d.t.id), d.shares()), (None, [0.0; 2]));
}

/// A ramp is neither drawn nor walked on while docked, and comes out as ever on the ground.
#[test]
fn the_ramp_stays_in_while_docked() {
    let mut d = Docked::new(true, 0.0);
    for open in [true, false, true] {
        d.t.ships.set_door(d.t.id, 0, open);
        for _ in 0..130 {
            d.t.step(MoveInput::default());
            let eye = d.t.pose().position_m;
            assert!(!d.t.ships.draws(eye)[0].pieces[2].visible);
            let deck = d.t.ships.deck(d.t.id).unwrap();
            assert!(deck.ramp_bounds().is_none());
        }
        assert_eq!(d.t.ships.door(d.t.id, 0), f64::from(u8::from(open)));
    }
    // The station is taken away under the open door: shut at once, and no ramp.
    d.t.ships.remove(d.station);
    d.t.steps(1, MoveInput::default());
    assert_eq!(d.t.ships.docking(d.t.id), None);
    assert_eq!(d.t.ships.door(d.t.id, 0), 0.0);

    let mut t = Trial::of(docking_ship, standing(0.9, 0.0));
    t.open();
    let eye = t.pose().position_m;
    assert!(t.ships.draws(eye)[0].pieces[2].visible);
    assert!(t.ships.deck(t.id).unwrap().ramp_bounds().is_some());
}

/// Whoever gets out where no walk can goes back to where they stood.
#[test]
fn a_walker_whom_neither_ship_has_goes_back() {
    let mut d = Docked::new(true, 0.0);
    d.doors(true);
    d.go_to_the_hatch();
    d.go(3.0, HATCH_Z);
    let station = d.t.ships.state(d.station).unwrap().pose;
    let stood = d.t.view.player.local_feet_m();
    let into = Pose::body_fixed(DVec3::Z * 2.5, DQuat::IDENTITY);
    d.t.view.player.cross(d.station, station, &into);
    d.t.steps(120, MoveInput::default());
    assert_eq!(d.t.view.aboard(), Some(d.station));
    assert!(d.t.view.player.local_feet_m().distance(stood) < 1.0e-3);
    assert!(d.t.view.player.grounded);
}

/// In the back room of a station with a second door, open to port, with a ship at its dock.
fn at_a_second_door(pose: Pose) -> Trial {
    let mut t = Trial::of(|| with_port_door(station_ship(true)), pose);
    let jobs = jobs();
    let mut away = pose;
    away.position_m *= 1.01;
    let ship = t.ships.spawn(&jobs, docking_ship, away);
    wait(&mut t.ships, &jobs, &mut Meshes::default());
    t.ships.dock_now(ship, t.id);
    for (ship, door) in [(ship, 0), (t.id, 0), (t.id, 1)] {
        t.ships.set_door(ship, door, true);
    }
    t.view.sit(&t.ships, t.id, 0);
    t.view.stand_up(&t.ships);
    t.steps(130, MoveInput::default());
    assert_eq!(t.ships.door(t.id, 1), 1.0);
    for (x, z) in [(-0.375, -1.4), (-0.375, 0.1), (-1.0, 0.625)] {
        assert!(t.walk_to(x, z, false), "stuck at {}", t.feet());
    }
    t
}

/// A docked ship on the ground keeps nobody in: its second door leads out, and in again.
#[test]
fn a_second_door_leads_out_of_a_docked_ship_on_the_ground() {
    let mut t = at_a_second_door(standing(0.3, 0.0));
    assert!(t.walk_to(-5.0, 0.625, false), "stuck at {}", t.feet());
    assert!(t.on_ground() && t.view.player.grounded);
    let over_m = t.view.player.feet().m.length() - crate::ship::trial::R;
    assert!((over_m - BODY_RADIUS_M).abs() < 0.01, "{over_m}");
    assert!(t.walk_to(-1.0, 0.625, false), "stuck at {}", t.feet());
    assert_eq!(t.view.aboard(), Some(t.id));
    assert!((t.feet().y - FEET_Y).abs() < 1.0e-3, "{}", t.feet());
}

/// High up the same door leads nowhere.
#[test]
fn a_second_door_in_orbit_lets_nobody_out() {
    let mut pose = standing(0.9, 0.0);
    pose.position_m += pose.position_m.normalize() * 362_000.0;
    let mut t = at_a_second_door(pose);
    assert!(!t.walk_to(-5.0, 0.625, false));
    assert_eq!(t.view.aboard(), Some(t.id));
    assert!(t.feet().x > -2.5, "{}", t.feet());
}

/// The other ship is gone, or the own one is put elsewhere, while somebody is in the hatch.
#[test]
fn a_door_that_shuts_at_once_leaves_whoever_is_in_it_inside() {
    for (door_outside, x) in [(true, 1.55), (true, 1.8), (true, 2.0), (false, 4.0)] {
        for removed in [true, false] {
            let mut d = Docked::new(door_outside, 0.0);
            d.doors(true);
            d.go_to_the_hatch();
            assert!(d.t.walk_to(x, HATCH_Z, false), "{}", d.t.feet());
            let ship = d.t.view.aboard().unwrap();
            let other = if ship == d.station { d.t.id } else { d.station };
            // Without the trial where its own ship goes.
            if removed && other == d.station {
                d.t.ships.remove(other);
            } else {
                let mut away = d.t.pose();
                away.position_m = away.point_out(DVec3::Y * 500.0);
                d.t.ships.place(d.t.id, away);
            }
            let eye = d.t.view.player.local_eye_m();
            d.t.steps(1, MoveInput::default());
            let glided = d.t.view.player.local_eye_m().distance(eye);
            assert!(glided < 0.05, "a jump of {glided} m");
            d.t.steps(240, MoveInput::default());
            assert_eq!(
                (d.t.view.aboard(), d.t.ships.door(ship, 0)),
                (Some(ship), 0.0)
            );
            let deck = d.t.ships.deck(ship).unwrap();
            let feet = d.t.view.player.local_feet_m();
            assert!(deck.room_at(feet).is_some(), "{x}: {feet}");
            assert!((feet.y - FEET_Y).abs() < 1.0e-3, "{x}: {feet}");
        }
    }
}

#[test]
fn the_pilot_stays_in_the_seat_while_the_ship_leaves() {
    let mut d = Docked::new(true, 0.8);
    d.t.view.sit(&d.t.ships, d.t.id, 0);
    d.t.steps(100, MoveInput::default());
    let eye = d.t.view.player.local_eye_m();
    let look = d.t.view.camera.local_forward();
    assert_eq!(d.t.ships.undock(d.t.id), Ok(()));
    let from = d.t.pose().position_m;
    let mut steps = 0;
    while d.t.ships.docking(d.t.id).is_some() {
        d.t.steps(1, MoveInput::default());
        steps += 1;
        assert!(steps < 1500, "never out");
        assert_eq!(d.t.view.seat(), Some((d.t.id, 0)));
        assert_eq!(d.t.view.player.local_eye_m(), eye);
        assert!(look.distance(d.t.view.camera.local_forward()) < 1.0e-9);
    }
    assert!((9.99..10.02).contains(&d.t.pose().position_m.distance(from)));
}

#[test]
fn the_hatch_of_the_other_ship_is_not_used_through_a_shut_door() {
    let mut d = Docked::new(true, 0.0);
    d.go_to_the_hatch();
    d.go(1.0, HATCH_Z);
    d.t.face(DVec3::X);
    let aim = d.t.ships.aim(&d.t.view).unwrap();
    assert_eq!((aim.ship, aim.what), (d.t.id, SpotKind::Door(0)));
    // With the own door open, the station's is next.
    d.t.ships.set_door(d.t.id, 0, true);
    d.t.steps(130, MoveInput::default());
    d.t.ships.edit_model(d.t.id, |m| m.spots.clear());
    assert_eq!(d.t.ships.aim(&d.t.view).map(|a| a.ship), Some(d.station));
    d.t.ships.set_door(d.t.id, 0, false);
    d.t.steps(130, MoveInput::default());
    let aim = d.t.ships.aim(&d.t.view);
    assert!(aim.is_none(), "{aim:?} {:?} at {}", d.shares(), d.t.feet());
}

/// A flying ship and a station 3 km over real terrain, moved by the physics.
pub(crate) struct Flight {
    pub rig: Rig,
    pub station: ShipId,
    pub docked: Pose,
}

impl Flight {
    fn new() -> Self {
        Self::of(docking_ship)
    }

    pub(crate) fn of(model: impl FnOnce() -> ShipModel + Send + 'static) -> Self {
        Self::over(model, 3_000.0)
    }

    pub(crate) fn over(model: impl FnOnce() -> ShipModel + Send + 'static, height_m: f64) -> Self {
        let mut rig = Rig::over(crate::scene::tests::scene(), model, 1.4);
        let mut pose = rig.state().pose;
        pose.position_m += rig.up * height_m;
        let station = spawn_station(&mut rig.ships, pose, true);
        let docked = rig.ships.docking_pose(rig.id, 0, station, 0).unwrap();
        Self {
            rig,
            station,
            docked,
        }
    }

    /// The ship with its engines on, `off_m` from its docked place in the station's space, turned
    /// about its dock and moving; true when it is caught in the next step.
    pub(crate) fn is_caught(&mut self, off_m: DVec3, turn: DQuat, velocity_m_s: DVec3) -> bool {
        let outer = self.rig.ships.state(self.station).unwrap().pose;
        let centre = self.rig.ships.dock_of(self.rig.id, 0).unwrap().centre_m;
        let orientation =
            (outer.orientation * turn * outer.orientation.inverse()) * self.docked.orientation;
        let at = self.docked.point_out(centre) + outer.dir_out(off_m);
        let pose = Pose::body_fixed(at - orientation * centre, orientation);
        self.rig.launch(pose, outer.dir_out(velocity_m_s));
        self.engines(true);
        self.rig.steps(1);
        self.rig.ships.docking(self.rig.id).is_some()
    }

    /// The same at its docked place, turning at `spin_rad_s` about its up.
    fn is_caught_turning(&mut self, spin_rad_s: f64) -> bool {
        self.rig.launch(self.docked, DVec3::ZERO);
        let flown = self.rig.ships.get(self.rig.id).unwrap().flown.unwrap();
        let physics = &mut self.rig.ships.physics;
        let centre = physics.ship(flown).unwrap().centre_of_mass_m;
        // A pair of pushes that only turns, first to see how much one does.
        let mut turn = |impulse_n_s: f64| {
            for side in [-1.0, 1.0] {
                let at = self.docked.point_out(centre + DVec3::X * side);
                let push = self.docked.dir_out(DVec3::NEG_Z * side * impulse_n_s);
                physics.push(flown, push, at);
            }
            physics.ship(flown).unwrap().spin_rad_s.length()
        };
        let one = turn(1.0);
        turn(spin_rad_s / one - 1.0);
        self.engines(true);
        self.rig.steps(1);
        self.rig.ships.docking(self.rig.id).is_some()
    }

    fn engines(&mut self, on: bool) {
        *self.rig.ships.controls_mut(self.rig.id).unwrap() = Controls {
            engines: on,
            ..Default::default()
        };
    }
}

#[test]
fn captured_softly() {
    let mut f = Flight::new();
    let id = f.rig.id;
    let turn = |deg: f64| DQuat::from_axis_angle(DVec3::new(0.48, 0.6, 0.64), deg.to_radians());
    for (off_m, turned, velocity_m_s) in [
        (
            DVec3::new(0.3, 0.2, -0.25),
            1.8,
            DVec3::new(0.1, 0.0, -0.12),
        ),
        (DVec3::new(0.45, 0.0, 0.0), -1.0, DVec3::NEG_X * 0.18),
        (DVec3::ZERO, 0.0, DVec3::ZERO),
    ] {
        assert!(f.is_caught(off_m, turn(turned), velocity_m_s), "{off_m}");
        let mut last = f.rig.state().pose;
        let (mut most_m, mut most_rad, mut jerk_m) = (0.0_f64, 0.0_f64, 0.0_f64);
        let mut way = f.rig.state().velocity_m_s * STEP_S;
        let mut steps = 1;
        while f.rig.ships.docking(id) == Some(Docking::Arriving) {
            assert_eq!(f.rig.ships.docked(id), None);
            f.rig.steps(1);
            steps += 1;
            let now = f.rig.state().pose;
            let step = now.position_m - last.position_m;
            most_m = most_m.max(step.length());
            jerk_m = jerk_m.max((step - way).length());
            most_rad = most_rad.max(last.orientation.angle_between(now.orientation));
            (last, way) = (now, step);
        }
        println!("caught: {steps} steps, {most_m:.5} m, {most_rad:.6} rad, jerk {jerk_m:.6} m");
        assert!((239..=242).contains(&steps), "{steps}");
        assert!(most_m < 0.005, "{most_m}");
        assert!(jerk_m < 2.0e-4, "{jerk_m}");
        assert!(most_rad < 1.0e-3, "{most_rad}");
        assert_eq!(f.rig.ships.docked(id), Some(f.station));
        assert_eq!(f.rig.state().pose, f.docked);
        assert_eq!(f.rig.state().mode, FlightMode::Docked);
        // Held whatever the pilot does.
        f.rig.ships.controls_mut(id).unwrap().up = 1.0;
        f.rig.steps(240);
        assert_eq!(f.rig.state().pose, f.docked);
        assert_eq!(f.rig.state().velocity_m_s, DVec3::ZERO);
    }
}

#[test]
fn a_ship_too_far_too_fast_or_too_much_turned_flies_on() {
    let mut f = Flight::new();
    let still = (DQuat::IDENTITY, DVec3::ZERO);
    assert!(!f.is_caught(DVec3::X * 0.51, still.0, still.1));
    assert!(!f.is_caught(DVec3::ZERO, still.0, DVec3::Z * 0.25));
    let turn = DQuat::from_axis_angle(DVec3::Y, 2.1_f64.to_radians());
    assert!(!f.is_caught(DVec3::ZERO, turn, still.1));
    assert!(!f.is_caught_turning(2.5_f64.to_radians()));
    assert!(f.is_caught_turning(1.5_f64.to_radians()));
    // And one that is taken elsewhere leaves its dock.
    assert!(f.is_caught(DVec3::ZERO, still.0, still.1));
    f.rig.steps(300);
    assert_eq!(f.rig.ships.docked(f.rig.id), Some(f.station));
    let mut away = f.docked;
    away.position_m += f.rig.up * 200.0;
    f.rig.ships.place(f.rig.id, away);
    f.engines(false);
    f.rig.steps(30);
    assert_eq!(f.rig.ships.docking(f.rig.id), None);
    assert!(
        f.rig.state().velocity_m_s.length() > 1.0,
        "it does not fall"
    );
}

#[test]
fn a_door_in_space_opens_only_docked() {
    let mut f = Flight::new();
    let id = f.rig.id;
    let open = |f: &mut Flight| {
        for ship in [id, f.station] {
            f.rig.ships.set_door(ship, 0, true);
        }
        f.rig.steps(130);
        [id, f.station].map(|ship| f.rig.ships.door(ship, 0))
    };
    assert!(!f.is_caught(DVec3::X * 20.0, DQuat::IDENTITY, DVec3::ZERO));
    assert_eq!(open(&mut f), [0.0; 2]);
    assert!(!f.rig.ships.door_may_open(id, 0));
    assert!(f.is_caught(DVec3::X * 0.2, DQuat::IDENTITY, DVec3::ZERO));
    assert_eq!(open(&mut f), [0.0; 2], "while it is drawn in");
    f.rig.steps(130);
    assert!(f.rig.ships.door_may_open(id, 0) && f.rig.ships.door_may_open(f.station, 0));
    assert_eq!(open(&mut f), [1.0; 2]);

    // On the ground as before.
    let mut rig = Rig::over(crate::scene::tests::scene(), docking_ship, 1.1);
    rig.until("asleep", |r| r.state().asleep);
    rig.ships.set_door(id, 0, true);
    rig.steps(130);
    assert_eq!(rig.ships.door(id, 0), 1.0);
}

#[test]
fn an_undocked_ship_is_pushed_off_and_given_back() {
    let mut f = Flight::new();
    let id = f.rig.id;
    assert!(f.is_caught(DVec3::ZERO, DQuat::IDENTITY, DVec3::ZERO));
    f.rig.steps(250);
    for ship in [id, f.station] {
        f.rig.ships.set_door(ship, 0, true);
    }
    f.rig.steps(130);
    assert_eq!(f.rig.ships.undock(id), Ok(()));
    let station = f.rig.ships.state(f.station).unwrap().pose;
    let out = station.dir_out(DVec3::X);
    // Nothing the pilot holds counts until it is given back.
    f.rig.ships.controls_mut(id).unwrap().ahead = 1.0;
    let (mut steps, mut last) = (0, f.rig.state().pose);
    while f.rig.ships.docking(id).is_some() {
        f.rig.steps(1);
        steps += 1;
        let now = f.rig.state().pose;
        if f.rig.ships.docking(id) == Some(Docking::Closing) {
            assert_eq!(now, f.docked);
        } else {
            assert_eq!(f.rig.ships.door(id, 0), 0.0);
            assert_eq!(f.rig.ships.door(f.station, 0), 0.0);
        }
        let step = now.position_m - last.position_m;
        assert!(step.length() < 1.001 * STEP_S, "{step}");
        assert!(step.cross(out).length() < 1.0e-7, "{step}");
        assert_eq!(now.orientation, f.docked.orientation);
        last = now;
        assert!(steps < 2000, "never out");
    }
    let gone = (last.position_m - f.docked.position_m).dot(out);
    println!("given back {gone:.3} m out after {steps} steps");
    assert!((10.0..10.01).contains(&gone), "{gone}");
    let velocity = f.rig.state().velocity_m_s;
    assert!(velocity.distance(out) < 1.0e-9, "{velocity}");
    f.rig.steps(120);
    assert_ne!(f.rig.state().mode, FlightMode::Docked);
    assert!(f.rig.state().pose.position_m.distance(last.position_m) > 0.3);
}

#[test]
fn a_new_world_leaves_a_docked_ship_and_its_doors_alone() {
    let mut f = Flight::new();
    let id = f.rig.id;
    assert!(f.is_caught(DVec3::ZERO, DQuat::IDENTITY, DVec3::ZERO));
    f.rig.steps(250);
    for ship in [id, f.station] {
        f.rig.ships.set_door(ship, 0, true);
    }
    f.rig.steps(130);
    let is_as_before = |f: &Flight| {
        assert_eq!(f.rig.state().pose, f.docked);
        assert_eq!(f.rig.ships.docking(id), Some(Docking::Docked));
        assert_eq!([id, f.station].map(|s| f.rig.ships.door(s, 0)), [1.0; 2]);
    };
    f.rig.ships.change_worlds();
    let scene = f.rig.scene.take();
    for _ in 0..60 {
        f.rig.steps(1);
        is_as_before(&f);
    }
    f.rig.scene = scene;
    for _ in 0..240 {
        f.rig.steps(1);
        is_as_before(&f);
    }
}

/// Neither a new world nor a short fall shuts a door; the air does.
#[test]
fn a_short_loss_of_the_ground_leaves_a_door_open() {
    let mut rig = Rig::over(crate::scene::tests::scene(), docking_ship, 1.1);
    let id = rig.id;
    rig.until("asleep", |r| r.state().asleep);
    rig.ships.set_door(id, 0, true);
    rig.steps(130);
    // To rest again; the longest time off the ground on the way.
    let settle = |rig: &mut Rig| {
        let longest_s = std::cell::Cell::new(0.0_f64);
        rig.steps(1);
        rig.until("asleep again", |r| {
            assert_eq!(r.ships.door(id, 0), 1.0);
            longest_s.set(longest_s.get().max(r.ships.get(id).unwrap().clear_s));
            r.state().asleep
        });
        longest_s.get()
    };
    rig.ships.change_worlds();
    let scene = rig.scene.take();
    rig.steps(60);
    rig.scene = scene;
    let new_world_s = settle(&mut rig);

    let mut pose = rig.state().pose;
    pose.position_m += rig.up * 0.6;
    rig.ships.place(id, pose);
    let fall_s = settle(&mut rig);
    println!("off the ground: {new_world_s:.3} s in a new world, {fall_s:.3} s in a fall");
    assert!((0.1..OFF_THE_GROUND_S).contains(&fall_s), "{fall_s}");

    pose.position_m += rig.up * 60.0;
    rig.ships.place(id, pose);
    rig.until("in the air", |r| r.ships.get(id).unwrap().clear_s > 0.0);
    rig.steps(200);
    assert_eq!(rig.ships.door(id, 0), 0.0);
}
