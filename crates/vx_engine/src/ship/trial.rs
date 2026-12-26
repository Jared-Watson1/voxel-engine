//! A test ship on a sphere planet with a walker, stepped the way the app steps a frame.

use glam::{DQuat, DVec3};
use vx_core::{FixedStep, JobSystem, Pose, Projection, WorldPos};
use vx_physics::ShipId;
use vx_render::{CheckedShip, ShipHandle};

use super::aboard::walk;
use super::around::Terrain;
use super::fleet::{ShipMeshes, Ships, level_pose};
use super::model::ShipModel;
use super::testship::test_ship;
use crate::app::motion::{Ground, Mover, Moving, run_steps};
use crate::control::ViewController;
use crate::control::camera::{FlyCamera, MoveInput};
use crate::control::player::{Footing, MAX_STEPS_PER_FRAME, Player, PlayerMode, STEP_S};
use crate::scene::world::STAGE_NAMES;

/// The planet's radius.
pub(crate) const R: f64 = 10_000.0;
pub(crate) const G: f64 = 9.81;
/// The sill of the test ship over its origin.
pub(crate) const SILL_M: f64 = 0.25;

pub(crate) fn sphere(p: DVec3) -> f64 {
    p.length() - R
}

/// Stands in for the renderer.
#[derive(Default)]
pub(crate) struct Meshes {
    pub uploaded: u32,
    pub freed: Vec<ShipHandle>,
    /// Calls that a mesh takes to be whole, and those so far.
    pub parts: u32,
    pub filled: u32,
}

impl ShipMeshes for Meshes {
    fn begin(&mut self, _: &CheckedShip) -> ShipHandle {
        self.uploaded += 1;
        self.filled = 0;
        ShipHandle(self.uploaded)
    }

    fn fill(&mut self, _: ShipHandle, _: &CheckedShip, _: usize) -> bool {
        self.filled += 1;
        self.filled >= self.parts
    }

    fn free(&mut self, handle: ShipHandle) {
        self.freed.push(handle);
    }
}

pub(crate) fn jobs() -> JobSystem {
    JobSystem::new(2, &STAGE_NAMES)
}

/// Polls until every build is done.
pub(crate) fn wait(ships: &mut Ships, jobs: &JobSystem, meshes: &mut Meshes) {
    for _ in 0..12_000 {
        ships.poll(jobs, 0.01, meshes);
        if ships.ships.iter().all(|s| !s.is_coming()) {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    panic!("the ship was not built in a minute");
}

/// What a walk came to at its worst.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Worst {
    /// Turn of the walker's up in one step.
    pub up_turn_rad: f64,
    /// How much further the eye went in a step than the step before, metres.
    pub eye_jerk_m: f64,
    /// Steps that crossed the border between ship and ground.
    pub crossings: u32,
    /// From where the eye was after a crossing to where the same step ends without the border.
    pub crossing_m: f64,
    /// Turn of the view in a crossing.
    pub crossing_rad: f64,
}

pub(crate) struct Trial {
    pub ships: Ships,
    pub view: ViewController,
    pub id: ShipId,
    pub worst: Worst,
    pub ground: Box<dyn Ground>,
    /// Height of the ship's floor over its origin.
    pub floor_m: f64,
    /// Where the ship goes, by the time flown.
    pub path: Option<Path>,
    flown_s: f64,
    clock: FixedStep,
    before: Before,
    last_step: DVec3,
}

pub(crate) type Path = Box<dyn Fn(f64) -> Pose>;

/// The walker before a step.
struct Before {
    player: Player,
    heading: DVec3,
    view: DVec3,
}

/// The planet of most trials.
pub(crate) struct Sphere;

impl Ground for Sphere {
    fn distance_m(&self, p: DVec3) -> f64 {
        sphere(p)
    }

    fn gravity_m_s2(&self) -> f64 {
        G
    }

    fn terrain(&self) -> Option<Terrain<'_>> {
        None
    }
}

impl Mover for Trial {
    fn moving(&mut self) -> Moving<'_> {
        Moving {
            clock: &mut self.clock,
            view: &mut self.view,
            ships: &mut self.ships,
            ground: Some(&*self.ground),
        }
    }

    fn game_step(&mut self) {
        self.measure();
        self.never_under_the_floor();
        self.before = self.now();
        if let Some(path) = &self.path {
            self.flown_s += STEP_S;
            self.ships.fly_to(self.id, path(self.flown_s));
        }
    }
}

/// The pose of the test ship with its sill `sill_m` over the ground, leaning by `roll` to
/// starboard.
pub(crate) fn standing(sill_m: f64, roll_rad: f64) -> Pose {
    // Off every axis, so that no frame agrees with another by chance.
    let up = DVec3::new(0.48, 0.6, 0.64);
    let level = level_pose(up * R, DVec3::new(0.3, -0.2, 0.9));
    let orientation = level.orientation * DQuat::from_rotation_z(-roll_rad);
    let pose = Pose::body_fixed(up * R, orientation);
    let sill = pose.point_out(DVec3::new(1.75, SILL_M, 2.125));
    Pose::body_fixed(up * (2.0 * R + sill_m - sill.length()), orientation)
}

impl Trial {
    /// The ship at `pose` with the walker outside, 5 m to starboard of the hatch.
    pub fn new(pose: Pose) -> Self {
        Self::of(test_ship, pose)
    }

    pub fn of(model: impl FnOnce() -> ShipModel + Send + 'static, pose: Pose) -> Self {
        let jobs = jobs();
        let mut ships = Ships::new(true);
        let id = ships.spawn(&jobs, model, pose);
        wait(&mut ships, &jobs, &mut Meshes::default());
        ships.begin_frame(0.0);
        let start = pose.point_out(DVec3::new(6.0, 0.0, 2.125)).normalize() * (R + 0.4);
        let feet = WorldPos::body_fixed(start);
        let projection = Projection {
            fov_y_rad: 1.0,
            aspect: 1.5,
            near_m: 0.05,
        };
        let mut view = ViewController::new(
            FlyCamera::looking_at(feet, DVec3::ZERO, projection),
            Player::new(PlayerMode::Walk, feet),
            true,
        );
        view.place(feet, pose.dir_out(DVec3::NEG_X));
        let before = Before {
            player: view.player.clone(),
            heading: DVec3::X,
            view: DVec3::X,
        };
        Self {
            ships,
            view,
            id,
            ground: Box::new(Sphere),
            floor_m: SILL_M,
            path: None,
            flown_s: 0.0,
            clock: FixedStep::new(STEP_S, MAX_STEPS_PER_FRAME),
            before,
            worst: Worst::default(),
            last_step: DVec3::ZERO,
        }
    }

    pub fn open(&mut self) {
        self.ships.set_door(self.id, 0, true);
        self.steps(130, MoveInput::default());
        assert_eq!(self.ships.door(self.id, 0), 1.0);
    }

    pub fn pose(&self) -> Pose {
        self.ships.state(self.id).unwrap().pose
    }

    /// The feet in ship space.
    pub fn feet(&self) -> DVec3 {
        self.pose().point_in(self.view.player.feet().m)
    }

    pub fn on_ground(&self) -> bool {
        self.view.player.footing() == Footing::Ground
    }

    /// A frame of one step.
    pub fn step(&mut self, input: MoveInput) {
        self.frame(input, STEP_S);
    }

    /// A frame of the app without its renderer.
    pub fn frame(&mut self, input: MoveInput, dt_s: f64) {
        self.view.input = input;
        self.before = self.now();
        run_steps(self, dt_s);
    }

    fn now(&self) -> Before {
        Before {
            player: self.view.player.clone(),
            heading: self.view.camera.local_forward(),
            view: self.view.camera.forward(),
        }
    }

    /// Compares what a step came to with where the same step ends without the border between
    /// ship and ground.
    fn measure(&mut self) {
        let ground = |p: DVec3| self.ground.distance_m(p);
        let player = &self.view.player;
        let before = &self.before;
        let step = player.eye_m() - before.player.eye_m();
        let worst = &mut self.worst;
        let turn = before.player.up().cross(player.up()).length();
        worst.up_turn_rad = worst.up_turn_rad.max(turn);
        worst.eye_jerk_m = worst.eye_jerk_m.max((step - self.last_step).length());
        self.last_step = step;
        let aboard = |p: &Player| p.footing() != Footing::Ground;
        if aboard(player) != aboard(&before.player) {
            let mut twin = before.player.clone();
            if let Some(state) = self.ships.state(self.id) {
                twin.carry(state.pose);
            }
            let forces = (STEP_S, self.ground.gravity_m_s2());
            walk(
                &mut twin,
                self.view.input,
                before.heading,
                forces,
                &self.ships,
                &ground,
            );
            worst.crossings += 1;
            worst.crossing_m = worst.crossing_m.max(twin.eye_m().distance(player.eye_m()));
            let view = before.view.cross(self.view.camera.forward()).length();
            worst.crossing_rad = worst.crossing_rad.max(view);
        }
    }

    fn never_under_the_floor(&self) {
        let feet = self.feet();
        assert!(feet.is_finite());
        let deck = self.ships.deck(self.id).unwrap();
        if deck.room_at(feet).is_some() {
            assert!(
                feet.y > self.floor_m + 0.4 - 2.0e-3,
                "under the floor: {feet}"
            );
        }
        // On a slope the feet stand lower over the ground, measured along its normal.
        let height = self.ground.distance_m(self.view.player.feet().m);
        assert!(height > 0.3, "in the ground: {height}");
    }

    pub fn steps(&mut self, count: u32, input: MoveInput) {
        for _ in 0..count {
            self.step(input);
        }
    }

    pub fn face(&mut self, ship_direction: DVec3) {
        let direction = self.pose().dir_out(ship_direction);
        self.view.camera.face(direction);
    }

    /// Walks straight to `x`, `z` in ship space; false when it is not there in 10 s.
    pub fn walk_to(&mut self, x: f64, z: f64, sprint: bool) -> bool {
        let input = MoveInput {
            forward: true,
            boost: sprint,
            ..Default::default()
        };
        for _ in 0..1200 {
            let way = DVec3::new(x, 0.0, z) - self.feet() * DVec3::new(1.0, 0.0, 1.0);
            if way.length() < 0.08 {
                self.steps(120, MoveInput::default());
                return true;
            }
            self.face(way);
            self.step(input);
        }
        false
    }
}
