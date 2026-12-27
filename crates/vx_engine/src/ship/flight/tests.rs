use glam::DQuat;
use vx_core::{FixedStep, Projection, WorldPos};
use vx_voxel::{Brush, BrushOp, BrushShape};

use super::*;
use crate::app::motion::{Mover, Moving, run_steps};
use crate::control::ViewController;
use crate::control::camera::FlyCamera;
use crate::control::geometry::radial_up;
use crate::control::player::{BODY_RADIUS_M, MAX_STEPS_PER_FRAME, STEP_S};
use crate::scene::PlanetScene;
use crate::scene::tests::scene;
use crate::ship::fleet::level_pose;
use crate::ship::model::ShipModel;
use crate::ship::testship::{flying_ship, test_ship};
use crate::ship::trial::{Meshes, jobs, wait};

/// The soles under the origin of the flying ship.
const SOLES_M: f64 = 0.9;

/// A ship and a player over a real terrain, moved as the app moves them.
pub(crate) struct Rig {
    pub scene: Option<PlanetScene>,
    pub ships: Ships,
    pub view: ViewController,
    clock: FixedStep,
    pub id: ShipId,
    pub up: DVec3,
}

impl Mover for Rig {
    fn moving(&mut self) -> Moving<'_> {
        Moving {
            clock: &mut self.clock,
            view: &mut self.view,
            ships: &mut self.ships,
            ground: self.scene.as_ref().map(|s| s as &dyn Ground),
        }
    }

    fn game_step(&mut self) {}
}

impl Rig {
    /// The ship `height_m` over a gentle slope with the player beside it.
    fn new(height_m: f64) -> Self {
        Self::over(scene(), flying_ship, SOLES_M + height_m)
    }

    /// A ship of `model` with its origin `height_m` over a gentle slope of `scene`.
    pub fn over(
        scene: PlanetScene,
        model: impl FnOnce() -> ShipModel + Send + 'static,
        height_m: f64,
    ) -> Self {
        let sampler = scene.sampler();
        let r = sampler.radius_m();
        let up = (0..4000)
            .map(|i| {
                let a = f64::from(i) * 0.01;
                DVec3::new(a.cos(), 0.3 * (0.7 * a).sin(), a.sin()).normalize()
            })
            .find(|&up| {
                let h = sampler.height_m(up);
                let (x, z) = up.any_orthonormal_pair();
                let level = [x, -x, z, -z]
                    .iter()
                    .all(|d| (sampler.height_m((up * r + *d * 6.0).normalize()) - h).abs() < 0.6);
                h > 20.0 && level && sampler.river_at(up).is_none()
            })
            .expect("level land");
        Self::above(scene, model, up, height_m)
    }

    /// The same over a place in the direction `up`, which the caller knows to be level.
    pub fn above(
        scene: PlanetScene,
        model: impl FnOnce() -> ShipModel + Send + 'static,
        up: DVec3,
        height_m: f64,
    ) -> Self {
        let sampler = scene.sampler();
        let r = sampler.radius_m();
        let ground = r + sampler.height_m(up);
        let jobs = jobs();
        let mut ships = Ships::new(true);
        let pose = level_pose(up * (ground + height_m), up.any_orthonormal_vector());
        let id = ships.spawn(&jobs, model, pose);
        wait(&mut ships, &jobs, &mut Meshes::default());
        let aside = radial_up(pose.point_out(DVec3::X * 15.0));
        let feet = aside * (r + sampler.height_m(aside) + BODY_RADIUS_M + 0.1);
        let projection = Projection {
            fov_y_rad: 1.0,
            aspect: 1.5,
            near_m: 0.05,
        };
        let feet = WorldPos::body_fixed(feet);
        let mut view = ViewController::new(
            FlyCamera::looking_at(feet, DVec3::ZERO, projection),
            Player::new(PlayerMode::Walk, feet),
            true,
        );
        view.place(feet, -aside.any_orthonormal_vector());
        Self {
            scene: Some(scene),
            ships,
            view,
            clock: FixedStep::new(STEP_S, MAX_STEPS_PER_FRAME),
            id,
            up,
        }
    }

    pub fn state(&self) -> &vx_physics::ShipState {
        self.ships.state(self.id).unwrap()
    }

    pub fn steps(&mut self, count: u32) {
        for _ in 0..count {
            run_steps(self, STEP_S);
        }
    }

    /// Steps until `done`, with time for the jobs, at most a minute of either.
    pub fn until(&mut self, what: &str, done: impl Fn(&Self) -> bool) {
        let begin = Instant::now();
        for _ in 0..200_000 {
            if done(self) {
                return;
            }
            self.steps(1);
            if self.state().waits_for_ground {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert!(begin.elapsed().as_secs() < 120, "never {what}");
        }
        panic!("never {what}: {:?}", self.state());
    }

    pub fn launch(&mut self, pose: Pose, velocity_m_s: DVec3) {
        self.ships.place(self.id, pose);
        let ship = self.ships.get(self.id).unwrap();
        self.ships
            .physics
            .place(ship.flown.unwrap(), pose, velocity_m_s);
    }

    /// Until the ship has its ground, which it asks for in the first step.
    pub fn lift_off(&mut self) {
        self.steps(1);
        self.until("in the air", |r| !r.state().waits_for_ground);
    }

    fn sit(&mut self) {
        self.view.sit(&self.ships, self.id, 0);
        assert_eq!(self.view.aboard(), Some(self.id));
    }

    /// Of the ship's origin over the generated ground.
    pub fn height_m(&self) -> f64 {
        let scene = self.scene.as_ref().unwrap();
        scene.terrain().above_ground_m(self.state().pose.position_m)
    }
}

#[test]
fn a_ship_waits_for_its_ground_and_then_stands_on_it() {
    let mut rig = Rig::new(0.5);
    let start = rig.state().pose;
    assert_eq!(rig.ships.globe(), None);
    rig.steps(1);
    assert!(rig.ships.globe().is_some());
    assert!(rig.state().waits_for_ground && !rig.ships.settled());
    assert_eq!(rig.state().pose, start);
    rig.until("asleep", |r| r.state().asleep);
    assert!(rig.ships.settled());
    assert!(
        rig.state().legs.iter().all(|l| l.on_ground),
        "{:?}",
        rig.state()
    );
    assert!((0.4..1.6).contains(&rig.height_m()), "{}", rig.height_m());
    let here = rig.state().pose;
    rig.steps(600);
    assert_eq!(rig.state().pose, here);
}

/// An automated run measures once the ships are settled: not between a ship's delivery, or its
/// move, and the step that looks for its ground.
#[test]
fn a_ship_is_not_settled_before_it_has_looked_for_its_ground() {
    let mut rig = Rig::new(0.2);
    assert!(!rig.ships.settled());
    rig.until("asleep", |r| r.state().asleep && r.ships.settled());
    let pose = rig.state().pose;
    rig.ships.place(rig.id, pose);
    assert!(!rig.ships.settled());
    rig.until("settled", |r| r.ships.settled());
}

#[test]
fn a_thing_that_only_stands_is_settled_wherever_it_is_put() {
    let mut rig = Rig::new(0.2);
    let jobs = jobs();
    let mut pose = rig.state().pose;
    pose.position_m += rig.up * 1_000.0;
    let thing = rig.ships.spawn(&jobs, test_ship, pose);
    wait(&mut rig.ships, &jobs, &mut Meshes::default());
    rig.until("settled", |r| r.ships.settled());
    for _ in 0..2 {
        rig.steps(3);
        pose.position_m += rig.up * 5.0;
        rig.ships.place(thing, pose);
        assert!(!rig.ships.state(thing).unwrap().waits_for_ground);
        rig.steps(3);
        assert!(rig.ships.settled());
        assert_eq!(rig.ships.state(thing).unwrap().pose, pose);
    }
}

#[test]
fn a_dig_under_a_sleeping_ship_lowers_it() {
    let mut rig = Rig::new(0.2);
    rig.until("asleep", |r| r.state().asleep);
    let before = rig.state().pose.position_m.length();
    let centre = rig.state().pose.point_out(DVec3::new(0.0, -SOLES_M, 0.5));
    let brush = Brush {
        shape: BrushShape::Sphere {
            centre: WorldPos::body_fixed(centre),
            radius_m: 8.0,
        },
        op: BrushOp::Dig,
    };
    rig.scene.as_mut().unwrap().apply_brush(&brush);
    rig.until("awake", |r| !r.state().asleep);
    rig.until("asleep again", |r| r.state().asleep);
    let fell = before - rig.state().pose.position_m.length();
    assert!((2.0..9.0).contains(&fell), "{fell}");
}

/// The player goes 5 km away, the ground is dropped, and comes back.
#[test]
fn a_parked_ship_stands_where_it_stood() {
    let mut rig = Rig::new(0.2);
    rig.until("asleep", |r| r.state().asleep);
    let (pose, home) = (rig.state().pose, rig.view.camera.position);
    let id = rig.id;
    let covered = |r: &Rig| {
        let place = r.ships.get(id).unwrap().place(home.m).unwrap();
        r.ships
            .ground
            .covers(&place, &r.scene.as_ref().unwrap().terrain())
    };
    rig.view.player.mode = PlayerMode::Fly;
    rig.view.camera.position.m = home.m + rig.up * 5_000.0;
    rig.steps(800);
    assert!(!covered(&rig), "the ground is still there");
    assert!(rig.state().asleep && !rig.state().waits_for_ground);
    rig.view.camera.position = home;
    let begin = Instant::now();
    while !covered(&rig) {
        rig.steps(1);
        std::thread::sleep(std::time::Duration::from_millis(1));
        assert!(begin.elapsed().as_secs() < 60);
    }
    rig.steps(300);
    assert_eq!(rig.state().pose, pose);
    assert!(rig.state().asleep);
    // It is no monument: the controls wake it.
    let controls = rig.ships.controls_mut(id).unwrap();
    (controls.engines, controls.computer, controls.up) = (true, false, 1.0);
    rig.steps(240);
    assert!(rig.height_m() > 2.0, "{}", rig.height_m());
}

/// What happens to a parked ship reaches it however far the player is.
#[test]
fn a_parked_ship_far_from_the_player_still_wakes() {
    for what in ["controls", "dig", "another ship"] {
        let mut rig = Rig::new(0.2);
        rig.until("asleep", |r| r.state().asleep);
        let pose = rig.state().pose;
        rig.view.player.mode = PlayerMode::Fly;
        rig.view.camera.position.m += rig.up * 5_000.0;
        rig.steps(800);
        assert!(rig.ships.get(rig.id).unwrap().parked.is_some());
        match what {
            "controls" => {
                let controls = rig.ships.controls_mut(rig.id).unwrap();
                (controls.engines, controls.computer, controls.up) = (true, false, 1.0);
            }
            "dig" => {
                rig.scene.as_mut().unwrap().apply_brush(&Brush {
                    shape: BrushShape::Sphere {
                        centre: WorldPos::body_fixed(
                            pose.point_out(DVec3::new(0.0, -SOLES_M, 0.5)),
                        ),
                        radius_m: 8.0,
                    },
                    op: BrushOp::Dig,
                });
            }
            _ => {
                let jobs = jobs();
                let mut over = pose;
                over.position_m += rig.up * 12.0;
                rig.ships.spawn(&jobs, flying_ship, over);
                wait(&mut rig.ships, &jobs, &mut Meshes::default());
            }
        }
        rig.until(what, |r| {
            r.state().pose.position_m.distance(pose.position_m) > 0.01
        });
    }
}

#[test]
fn fuel_for_a_parked_ship_wakes_it_and_it_parks_again() {
    let mut rig = Rig::new(0.2);
    let id = rig.id;
    rig.until("asleep", |r| r.state().asleep);
    let place = rig.state().pose.position_m;
    rig.view.player.mode = PlayerMode::Fly;
    rig.view.camera.position.m += rig.up * 5_000.0;
    let is_parked = |r: &Rig| r.ships.get(id).unwrap().parked.is_some();
    rig.until("parked", is_parked);
    rig.ships.add_fuel(id, 10.0);
    rig.until("awake", |r| !is_parked(r));
    rig.until("parked again", |r| is_parked(r) && r.state().asleep);
    assert!(rig.state().pose.position_m.distance(place) < 0.01);
}

#[test]
fn a_thing_that_only_stands_takes_no_fuel() {
    let mut rig = Rig::over(scene(), test_ship, 1.0);
    let before = rig.state().clone();
    rig.ships.add_fuel(rig.id, 10.0);
    assert_eq!(rig.state(), &before);
    assert!(!rig.ships.get(rig.id).unwrap().disturbed);
}

/// The planet that the ships report is the one they fly round, also while a new one is made.
#[test]
fn there_is_no_globe_between_two_worlds() {
    let mut rig = Rig::new(0.2);
    rig.steps(1);
    assert!(rig.ships.globe().is_some());
    rig.ships.change_worlds();
    assert_eq!(rig.ships.globe(), None);
    rig.steps(1);
    assert!(rig.ships.globe().is_some());
}

/// In the air with the pilot in the seat, the world is built again.
#[test]
fn a_new_world_holds_a_ship_in_flight_until_its_ground_is_there() {
    let mut rig = Rig::new(40.0);
    rig.lift_off();
    rig.sit();
    let mut pose = rig.state().pose;
    let velocity = pose.dir_out(DVec3::new(0.0, 5.0, -30.0));
    rig.launch(pose, velocity);
    rig.steps(20);
    pose = rig.state().pose;
    let velocity = rig.state().velocity_m_s;
    assert!(velocity.length() > 25.0);

    rig.ships.change_worlds();
    rig.scene = None;
    rig.steps(50);
    assert_eq!(rig.state().pose, pose);
    assert!(rig.state().waits_for_ground);
    rig.scene = Some(scene());
    rig.steps(1);
    assert_eq!(rig.state().pose, pose);
    assert_eq!(rig.view.seat(), Some((rig.id, 0)));
    rig.until("on its way", |r| !r.state().waits_for_ground);
    let kept = rig.state().velocity_m_s.distance(velocity);
    assert!(kept < 0.5, "{kept}");
    rig.until("away", |r| {
        r.state().pose.position_m.distance(pose.position_m) > 3.0
    });
    assert_eq!(rig.view.seat(), Some((rig.id, 0)));
}

/// A ship that is deep in the ground of a new world comes up; one that stood goes down to it.
#[test]
fn a_new_world_puts_a_parked_ship_on_its_ground() {
    for off_m in [-30.0, 25.0] {
        let mut rig = Rig::new(0.2);
        rig.until("asleep", |r| r.state().asleep);
        let ship = rig.ships.get_mut(rig.id).unwrap();
        ship.state.pose.position_m += rig.up * off_m;
        rig.ships.change_worlds();
        rig.steps(1);
        rig.until("asleep on the new ground", |r| r.state().asleep);
        assert!(
            (0.3..1.8).contains(&rig.height_m()),
            "{off_m}: {}",
            rig.height_m()
        );
    }
}

/// A free fall at 180 m/s with somebody standing aboard, over a move of the render origin, and
/// what a frame of eight steps costs.
#[test]
fn nobody_drifts_in_a_fast_ship_and_a_frame_is_cheap() {
    let mut rig = Rig::new(250.0);
    rig.lift_off();
    rig.sit();
    rig.steps(120);
    rig.view.stand_up(&rig.ships);
    rig.steps(240);
    let pose = rig.state().pose;
    let pose = Pose::body_fixed(
        rig.up * (pose.position_m.length() + 200.0),
        pose.orientation,
    );
    rig.launch(pose, pose.dir_out(DVec3::new(0.0, 25.0, -180.0)));
    rig.steps(2);
    let feet = rig.view.player.local_feet_m();
    let (mut spent_ms, mut most_ms, mut eye_off) = (0.0, 0.0_f64, 0.0_f64);
    for frame in 0..45 {
        if frame == 20 {
            let here = rig.view.camera.position.m;
            rig.scene.as_mut().unwrap().set_origin(here);
        }
        run_steps(&mut rig, 8.0 * STEP_S);
        let eye = rig.view.camera.position.m;
        let in_ship = rig.ships.pose(rig.id).unwrap().point_in(eye);
        eye_off = eye_off.max(in_ship.distance(rig.view.player.local_eye_m()));
        rig.ships.draws(eye);
        let ms = rig.ships.stats().spent.main_ms;
        spent_ms += ms;
        most_ms = most_ms.max(ms);
        std::thread::sleep(std::time::Duration::from_millis(4));
    }
    let way = rig.state().pose.position_m.distance(pose.position_m);
    println!(
        "{way:.0} m flown, eye {eye_off:.1e} m off; eight steps {:.3} ms, most {most_ms:.3} ms",
        spent_ms / 45.0
    );
    assert!(way > 400.0, "{way}");
    assert_eq!(rig.view.player.local_feet_m(), feet);
    assert!(eye_off < 1.0e-6);
}

/// Over land at 180 m/s, low enough that the ship's sphere is in the chunks of the surface all the
/// way, with the jobs in real time: the ground is always there before the ship.
#[test]
fn a_low_pass_never_waits_for_its_ground() {
    let mut rig = Rig::new(20.0);
    rig.lift_off();
    let sampler = std::sync::Arc::clone(rig.scene.as_ref().unwrap().sampler());
    let r = sampler.radius_m();
    // The way that rises and falls the least.
    let ahead = |p: DVec3, way: DVec3, m: f64| radial_up(radial_up(p) * r + way * m);
    let (x, z) = rig.up.any_orthonormal_pair();
    let bumps = |way: DVec3| {
        let heights = (0..100).map(|i| sampler.height_m(ahead(rig.up, way, 10.0 * f64::from(i))));
        let (low, high) = heights.fold((f64::MAX, f64::MIN), |(l, h), m| (l.min(m), h.max(m)));
        high - low
    };
    let way = (0..32)
        .map(|i| f64::from(i) * std::f64::consts::TAU / 32.0)
        .map(|a| x * a.cos() + z * a.sin())
        .min_by(|a, b| bumps(*a).total_cmp(&bumps(*b)))
        .unwrap();
    let flown = rig.ships.get(rig.id).unwrap().flown.unwrap();
    let mut speed_m_s = 0.0_f64;
    let (mut way_m, mut held, mut over_surface, mut steps) = (0.0, 0, 0, 0);
    let begin = Instant::now();
    while way_m < 900.0 {
        // A pilot who speeds up with 60 m/s2 and follows the land 15 m up.
        speed_m_s = (speed_m_s + 60.0 * 8.0 * STEP_S).min(180.0);
        let pose = rig.state().pose;
        let p = pose.position_m;
        let up = radial_up(p);
        let along = (way - up * way.dot(up)).normalize();
        let highest = (0..12)
            .map(|i| sampler.height_m(ahead(p, along, 10.0 * f64::from(i))))
            .fold(f64::MIN, f64::max);
        let climb = 2.0 * (r + highest + 15.0 - p.length());
        let velocity = along * speed_m_s + up * climb.clamp(-60.0, 60.0);
        rig.ships.physics.place(flown, pose, velocity);
        for _ in 0..8 {
            rig.steps(1);
            steps += 1;
            held += u32::from(rig.state().waits_for_ground);
            let place = rig.ships.get(rig.id).unwrap().place(p).unwrap();
            let terrain = rig.scene.as_ref().unwrap().terrain();
            over_surface += u32::from(rig.ships.ground.reaches_surface(&place, &terrain));
        }
        way_m += rig.state().pose.position_m.distance(p);
        // The clock on the wall is the jobs' only chance.
        let due = std::time::Duration::from_secs_f64(f64::from(steps) * STEP_S);
        std::thread::sleep(due.saturating_sub(begin.elapsed()));
        assert!(steps < 2_000, "{way_m} m");
    }
    println!("{way_m:.0} m in {steps} steps, {held} held, {over_surface} in chunks of the surface");
    assert_eq!(held, 0);
    assert!(
        speed_m_s == 180.0 && over_surface > steps * 3 / 4,
        "{over_surface} of {steps}"
    );
}

/// New art changes nothing of a flight; a new sheet keeps the pose, the way, the load and the
/// controls.
#[test]
fn a_ship_built_again_flies_on() {
    let mut rig = Rig::new(60.0);
    rig.lift_off();
    let pose = rig.state().pose;
    rig.launch(pose, pose.dir_out(DVec3::new(0.0, 10.0, -40.0)));
    let controls = rig.ships.controls_mut(rig.id).unwrap();
    (controls.engines, controls.computer, controls.up) = (true, false, 0.4);
    controls.gear_down = false;
    rig.steps(30);
    let flown = rig.ships.get(rig.id).unwrap().flown.unwrap();
    rig.ships.physics.load(flown, 60.0, 500.0);
    rig.steps(5);
    let jobs = jobs();
    for heavier in [false, true] {
        rig.lift_off();
        let was = rig.state().clone();
        let ship = rig.ships.get_mut(rig.id).unwrap();
        ship.building = Some(super::super::delivery::start_build(
            &jobs,
            None,
            move || {
                let mut model = flying_ship();
                model.physics.dry_mass_kg += if heavier { 100.0 } else { 0.0 };
                Ok(model)
            },
        ));
        wait(&mut rig.ships, &jobs, &mut Meshes::default());
        let now = rig.state();
        assert_eq!((now.pose, now.velocity_m_s), (was.pose, was.velocity_m_s));
        assert_eq!(
            (now.fuel_kg, now.cargo_kg, now.mode),
            (was.fuel_kg, was.cargo_kg, was.mode)
        );
        assert!(!now.waits_for_ground);
        if !heavier {
            assert_eq!(*now, was);
        }
        rig.steps(5);
        assert!(rig.state().pose.position_m.distance(was.pose.position_m) > 1.0);
        assert_eq!(rig.state().mode, was.mode);
    }
}

/// The legs of the state turn the pieces they drive, without a door or a held drive.
#[test]
fn stowing_the_legs_moves_their_pieces() {
    let mut rig = Rig::new(60.0);
    rig.lift_off();
    let ship = rig.ships.get_mut(rig.id).unwrap();
    let model = &mut ship.body.as_mut().unwrap().model;
    model.pieces[1].motions = vec![(
        crate::ship::model::Drive::LegStowed(0),
        crate::ship::model::Motion::Slide { by_m: DVec3::Y },
    )];
    rig.ships.controls_mut(rig.id).unwrap().gear_down = false;
    rig.steps(60);
    let slid = rig.ships.get(rig.id).unwrap().body.as_ref().unwrap().pieces[1]
        .offset_m
        .y;
    let stowed = 1.0 - rig.state().legs[0].out;
    assert!((0.3..0.7).contains(&stowed), "{stowed}");
    assert_eq!(slid, stowed);
}

/// The doorway is asked for the passenger where they stand in the ship, not where the ship was.
#[test]
fn a_passenger_in_the_doorway_holds_the_door_of_a_fast_ship() {
    use crate::ship::trial::{Trial, standing};
    let start = standing(0.9, 0.0);
    let mut t = Trial::new(start);
    t.open();
    assert!(
        t.walk_to(5.0, 2.125, false) && t.walk_to(1.6, 2.125, false),
        "{}",
        t.feet()
    );
    // 15 m a step to the side: a step's way is far more than the doorway.
    let way = start.dir_out(DVec3::X) * 1_800.0;
    t.path = Some(Box::new(move |s| {
        Pose::body_fixed(
            start.position_m + way * s,
            DQuat::IDENTITY * start.orientation,
        )
    }));
    t.steps(3, Default::default());
    t.ships.set_door(t.id, 0, false);
    t.steps(20, Default::default());
    assert_eq!(t.view.aboard(), Some(t.id));
    assert!(t.ships.door(t.id, 0) > 0.95, "{}", t.ships.door(t.id, 0));
}

/// Off a ship at 50 m/s the walker flies on with its speed, and no picture jumps.
#[test]
fn stepping_off_a_moving_ship_keeps_its_speed_and_the_eye_smooth() {
    use crate::ship::trial::{Trial, standing};
    let mut start = standing(0.9, 0.0);
    let up = start.position_m.normalize();
    start.position_m += up * 100.0;
    let mut t = Trial::new(start);
    t.open();
    t.view.sit(&t.ships, t.id, 0);
    t.view.stand_up(&t.ships);
    t.steps(120, Default::default());
    for (x, z) in [(-0.375, -1.4), (-0.375, 0.1), (0.3, 0.7), (0.9, 2.125)] {
        assert!(t.walk_to(x, z, false), "{}", t.feet());
    }
    let velocity = start.dir_out(DVec3::NEG_Z) * 50.0;
    t.path = Some(Box::new(move |s| {
        Pose::body_fixed(start.position_m + velocity * s, start.orientation)
    }));
    t.steps(10, Default::default());
    let mut last: Option<(DVec3, f64)> = None;
    let (mut jump, mut out_s) = (0.0_f64, 0.0);
    for frame in 0..400_u32 {
        let dt_s = 0.004 + 0.009 * f64::from(frame % 5) / 4.0;
        t.view.camera.face(start.dir_out(DVec3::X));
        t.frame(
            crate::control::camera::MoveInput {
                forward: true,
                ..Default::default()
            },
            dt_s,
        );
        // Against the ship's way the eye goes no faster than somebody who walks and falls.
        let eye = t.view.camera.position.m;
        if let Some((before, _)) = last {
            let own = eye - before - velocity * dt_s;
            jump = jump.max(own.length() - (4.5 + 9.81 * out_s) * dt_s);
        }
        last = Some((eye, dt_s));
        if t.on_ground() {
            out_s += dt_s;
        }
        if out_s > 1.0 {
            break;
        }
    }
    assert!(out_s > 1.0, "still aboard: {}", t.feet());
    println!("the eye jumps by {jump:.4} m at most");
    assert!(jump < 0.03, "{jump}");
    let flown = t.view.player.feet().m;
    t.steps(1, Default::default());
    let speed = (t.view.player.feet().m - flown) / STEP_S;
    assert!(
        (speed.dot(velocity.normalize()) - 50.0).abs() < 0.5,
        "{speed}"
    );
}

/// The job that makes ground ahead ends with the next one and with the world.
#[test]
fn ground_is_made_ahead_until_the_next_job_or_another_world() {
    let mut rig = Rig::new(150.0);
    rig.lift_off();
    let controls = rig.ships.controls_mut(rig.id).unwrap();
    (controls.engines, controls.ahead) = (true, 1.0);
    let first = rig.ships.tiles_job.clone();
    rig.steps(240);
    let last = rig.ships.tiles_job.clone();
    assert!(first.is_cancelled() && !last.is_cancelled());
    rig.ships.change_worlds();
    assert!(last.is_cancelled());
}

/// The waits are told only while somebody watches.
#[test]
fn the_waits_are_told_to_who_watches() {
    let mut rig = Rig::new(150.0);
    rig.steps(2);
    rig.ships.draws(DVec3::ZERO);
    assert_eq!(rig.ships.stats().spent.waited_ms, None);
    rig.ships.watch_waits(true);
    rig.steps(2);
    rig.ships.draws(DVec3::ZERO);
    let waited_ms = rig.ships.stats().spent.waited_ms;
    assert_eq!(waited_ms.is_some(), cfg!(target_os = "linux"));
    assert!(waited_ms.is_none_or(|ms| ms >= 0.0));
}
