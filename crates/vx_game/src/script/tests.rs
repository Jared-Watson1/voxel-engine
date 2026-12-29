//! The flights of the scripts without a window: the hauler of the assets in the physics alone, over a
//! planet that turns, with the pilot's own rules between keys and ship. What the player does
//! on foot takes its time here, with nobody in the seat.

use std::f64::consts::TAU;
use std::sync::Arc;

use glam::{DQuat, DVec3, Vec3};
use vx_core::{PlanetParams, Pose};
use vx_engine::hologram::squeezed;
use vx_engine::ship::model::{ShipModel, SpotKind};
use vx_engine::ship::physics::{
    Controls, Course, CourseEnd, FlightMode, Globe, Ground, GroundKey, Phase, Physics, Progress,
    ShipId, ShipState, Surroundings,
};
use vx_engine::ship::{CourseOver, level_pose};
use vx_engine::{MoveInput, geometry};
use vx_worldgen::{AtlasProgress, PlanetAtlas, PlanetSampler};
use winit::keyboard::KeyCode;

use super::goals::{Found, Goal, Search};
use super::helm::Helm;
use super::measure::{CourseRun, Results};
use super::{
    MAP_S, Script, Stage, Step, Trip, in_orbit_at, level_way, no_way, nose_off_deg, patience_s,
    trips,
};
use crate::aboard::{Player, see};
use crate::courses::{self, Destination, Places, Press};
use crate::mothership::{LINES_UP_M, NOT_YET, berth};
use crate::pilot::{Pilot, Seen};

const STEP_S: f64 = 1.0 / 120.0;
/// Steps to a picture.
const STEPS: u32 = 2;
/// For what a walker does that has no time of its own.
const WALK_S: f64 = 4.0;

const GLOBE: Globe = Globe {
    radius_m: 3.0e5,
    mu_m3_s2: 9.81 * 3.0e5 * 3.0e5,
    spin_rad_s: DVec3::new(0.0, TAU / 3600.0, 0.0),
    clear_m: 8554.0,
    free_m: 25_000.0,
};

/// A smooth dry planet, or the land of a world on it.
struct Planet {
    land: Option<PlanetSampler>,
}

impl Planet {
    /// Of the ground over the radius along `up`, coarse for a ship far away.
    fn ground_m(&self, up: DVec3, far: bool) -> f64 {
        self.land.as_ref().map_or(0.0, |land| match far {
            true => land.atlas().elevation_m(up),
            false => land.height_m(up),
        })
    }

    /// Ground around a place, in cells of a hundredth of its width.
    fn ground_under(&self, up: DVec3, wide_m: f64) -> Option<Ground> {
        const SIDE: u32 = 101;
        let origin = up * (GLOBE.radius_m + self.ground_m(up, false));
        let (x, z) = geometry::tangent_axes(up);
        let place = |i: u32| (f64::from(i) / f64::from(SIDE - 1) - 0.5) * wide_m;
        let vertices: Vec<Vec3> = (0..SIDE * SIDE)
            .map(|i| (origin + x * place(i % SIDE) - z * place(i / SIDE)).normalize())
            .map(|p| (p * (GLOBE.radius_m + self.ground_m(p, false)) - origin).as_vec3())
            .collect();
        let cells = (0..SIDE * SIDE).filter(|i| i % SIDE < SIDE - 1 && i / SIDE < SIDE - 1);
        let triangles: Vec<[u32; 3]> = cells
            .flat_map(|i| [[i, i + SIDE, i + 1], [i + 1, i + SIDE, i + SIDE + 1]])
            .collect();
        Ground::build(origin, &vertices, &triangles)
    }
}

impl Surroundings for Planet {
    fn gravity_m_s2(&self, p_m: DVec3, v_m_s: DVec3) -> DVec3 {
        let r = p_m.length();
        let spin = GLOBE.spin_rad_s;
        let turning = spin.cross(p_m).cross(spin) + 2.0 * v_m_s.cross(spin);
        let share = ((r - GLOBE.radius_m - 2000.0) / 23_000.0).clamp(0.0, 1.0);
        let share = share * share * (3.0 - 2.0 * share);
        p_m * (-GLOBE.mu_m3_s2 / (r * r * r)) + turning * share
    }

    fn air_density_kg_m3(&self, p_m: DVec3) -> f64 {
        1.225 * (-(p_m.length() - GLOBE.radius_m) / 2400.0).exp()
    }

    fn above_water_m(&self, p_m: DVec3) -> Option<f64> {
        let water_m = self.land.as_ref()?.water_level_m(p_m)?;
        Some(p_m.length() - GLOBE.radius_m - water_m)
    }

    fn above_ground_m(&self, p_m: DVec3) -> f64 {
        let over_m = p_m.length() - GLOBE.radius_m;
        let rough_m = over_m - self.ground_m(p_m, true);
        if rough_m > 3000.0 {
            rough_m
        } else {
            over_m - self.ground_m(p_m, false)
        }
    }

    fn globe(&self) -> Option<Globe> {
        Some(GLOBE)
    }
}

/// Stands for the main ship, which has no body here.
const MAIN_SHIP: ShipId = ShipId(99);

struct Rig {
    planet: Planet,
    physics: Physics,
    id: ShipId,
    model: ShipModel,
    pilot: Pilot,
    keys: MoveInput,
    seated: bool,
    home: Pose,
    /// The hauler's place at the main ship and the course there, once that ship is there.
    main_ship: Option<(Pose, Course)>,
    /// Where it goes by itself, and how the last course ended.
    heading_for: Option<Destination>,
    ended: Option<(Destination, CourseOver)>,
    results: Results,
    t: f64,
    since_print_s: f64,
}

impl Rig {
    /// The hauler on its legs at the start of the shipped world.
    fn new(land: Option<PlanetSampler>) -> Self {
        let assets = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets");
        let model = vx_engine::ship::load(&crate::ships::hauler_path(&assets)).unwrap();
        let (sin, cos) = 34.1277_f64.to_radians().sin_cos();
        let (sin_l, cos_l) = 84.7024_f64.to_radians().sin_cos();
        let up = DVec3::new(cos * cos_l, sin, -cos * sin_l);
        let planet = Planet { land };
        let up = planet.land.as_ref().map_or(up, |land| {
            let start = up * GLOBE.radius_m;
            let mut search = Search::default();
            loop {
                match search.look(Goal::Flat, start, land) {
                    Found::At(place) => return place.normalize(),
                    Found::NotYet => {}
                    Found::Nothing => panic!("no level ground at the start"),
                }
            }
        });
        let home = up * (GLOBE.radius_m + planet.ground_m(up, false) + 0.4);
        let pose = level_pose(home, DVec3::NEG_Y);
        let mut physics = Physics::new();
        physics.set_ground(GroundKey([0; 4]), planet.ground_under(up, 200.0));
        let id = physics.add_ship(model.physics.clone(), pose);
        Self {
            planet,
            physics,
            id,
            model,
            pilot: Pilot::default(),
            keys: MoveInput::default(),
            seated: false,
            home: pose,
            main_ship: None,
            heading_for: None,
            ended: None,
            results: Results::default(),
            t: 0.0,
            since_print_s: 0.0,
        }
    }

    fn state(&self) -> &ShipState {
        self.physics.ship(self.id).unwrap()
    }

    fn seen(&self) -> Seen {
        let player = Player {
            aboard: true,
            seated: self.seated,
        };
        see(self.state(), &self.model, Some(GLOBE), player, 0.0)
    }

    fn controls(&mut self) -> Controls {
        *self.physics.controls_mut(self.id).unwrap()
    }

    /// The key of a destination, as the hauler takes it.
    fn choose(&mut self, to: Destination) {
        let places = Places {
            ship_m: self.state().pose.position_m,
            valley: Some(self.home),
            main_ship: self.main_ship.map(|(_, course)| course).ok_or(NOT_YET),
        };
        match courses::press(to, self.heading_for, &places, &self.seen()) {
            Press::End => self.physics.end_course(self.id),
            Press::Refused(why) => panic!("{why}"),
            Press::Go(course) => {
                self.leave_the_dock();
                let set = self.physics.set_course(self.id, course, &self.planet);
                set.unwrap_or_else(|why| panic!("{why}"));
                self.heading_for = Some(to);
                self.pilot
                    .begin_course(matches!(course, Course::Land { .. }));
                self.keys = MoveInput::default();
                // The engine starts them before it asks the physics.
                let controls = self.physics.controls_mut(self.id).unwrap();
                (controls.engines, controls.computer) = (true, true);
            }
        }
    }

    /// What `Ships` does with the controls before a step on a course.
    fn lead_course(&mut self) {
        let state = self.physics.ship(self.id).unwrap();
        let (Some(progress), height_m) = (state.course, state.height_m) else {
            return;
        };
        let lands =
            matches!(progress.course, Course::Land { .. }) && progress.phase >= Phase::Brake;
        let controls = self.physics.controls_mut(self.id).unwrap();
        controls.gear_down = if lands && height_m < 200.0 {
            true
        } else if height_m > if lands { 250.0 } else { 20.0 } {
            false
        } else {
            controls.gear_down
        };
    }

    /// Hangs the main ship of the assets at its place.
    fn with_main_ship(mut self) -> Self {
        let assets = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets");
        let main = vx_engine::ship::load(&crate::ships::mothership_path(&assets)).unwrap();
        let at = berth(&GLOBE, self.home.position_m).unwrap();
        let (its, dock) = (self.model.docks[0], main.docks[0]);
        // The docks face each other, both on the starboard side: half a turn about the up.
        assert_eq!((its.outward, dock.outward), (DVec3::X, DVec3::X));
        let turn = at.orientation * DQuat::from_rotation_y(std::f64::consts::PI);
        let docked = Pose::body_fixed(at.point_out(dock.centre_m) - turn * its.centre_m, turn);
        let from_m = at.dir_out(dock.outward) * LINES_UP_M;
        let course = Course::Meet {
            pose: docked,
            from_m,
        };
        self.main_ship = Some((docked, course));
        self
    }

    /// What `Ships` does at a dock: catches the ship within 0.5 m, 0.2 m/s and 2 degrees.
    fn catch(&mut self) {
        let Some((docked, _)) = self.main_ship else {
            return;
        };
        let state = self.state();
        let turned = state.pose.orientation.angle_between(docked.orientation);
        let centre = self.model.docks[0].centre_m;
        let off_m = state.pose.point_out(centre) - docked.point_out(centre);
        let is_near = off_m.length() < 0.5 && turned < 2.0_f64.to_radians();
        let is_wanted = (state.course).is_some_and(|c| matches!(c.course, Course::Meet { .. }));
        if is_wanted && is_near && state.velocity_m_s.length() < 0.2 {
            self.physics.dock(self.id, docked);
        }
    }

    /// Pushed off and 10 m out.
    fn leave_the_dock(&mut self) {
        if let (Some((docked, _)), FlightMode::Docked) = (self.main_ship, self.state().mode) {
            let out = docked.dir_out(DVec3::NEG_X);
            let pose = Pose::body_fixed(docked.position_m + out * 10.0, docked.orientation);
            self.physics.undock(self.id, out);
            self.physics.place(self.id, pose, out);
        }
    }

    fn follow_course(&mut self, dt_s: f64) {
        let Some(to) = self.heading_for else { return };
        if self.state().course.is_none() {
            let end = self.state().course_end.unwrap_or(CourseEnd::TakenBack);
            self.heading_for = None;
            self.ended = Some((to, end.into()));
        }
        let state = self.physics.ship(self.id).unwrap();
        let (now, ended) = (self.heading_for, self.ended);
        let looked = (self.results).look_at_course(now, ended, state, Some(GLOBE), dt_s);
        if let Err(why) = looked {
            println!("{why}");
        }
    }

    fn hold(&mut self, key: KeyCode, held: bool) {
        match key {
            KeyCode::KeyW => self.keys.forward = held,
            KeyCode::KeyS => self.keys.back = held,
            KeyCode::KeyA => self.keys.left = held,
            KeyCode::KeyD => self.keys.right = held,
            KeyCode::Space => self.keys.up = held,
            KeyCode::KeyC => self.keys.down = held,
            _ => panic!("the script holds {key:?}"),
        }
    }

    fn frame(&mut self) -> f64 {
        let dt_s = STEP_S * f64::from(STEPS);
        let seen = self.seen();
        let hard_m_s = self.model.physics.handling.hard_landing_m_s;
        let now = self.controls();
        let controls = (self.pilot).update(&self.keys, &seen, &now, hard_m_s, dt_s);
        *self.physics.controls_mut(self.id).unwrap() = controls;
        for _ in 0..STEPS {
            self.lead_course();
            self.physics.step(STEP_S, &self.planet);
            let state = self.physics.ship(self.id).unwrap();
            self.results.touch(state);
            self.catch();
        }
        if self.state().mode == FlightMode::Docked {
            let fuel_kg = self.state().fuel_kg + 200.0 * dt_s;
            self.physics.load(self.id, fuel_kg, 0.0);
        }
        self.follow_course(dt_s);
        self.t += dt_s;
        self.since_print_s += dt_s;
        dt_s
    }

    /// Along the ground from the start.
    fn off_m(&self) -> f64 {
        geometry::surface_distance_m(
            self.home.position_m,
            self.state().pose.position_m,
            GLOBE.radius_m,
        )
    }

    /// The line on the map goes from the ship to its goal, and is long enough to see.
    fn look_at_the_way_ahead(&self, name: &str) {
        let way = self.physics.way_ahead(self.id);
        let radii = |p: &DVec3| p.normalize() * squeezed(p.length(), GLOBE.radius_m);
        let long: f64 = way
            .windows(2)
            .map(|w| radii(&w[0]).distance(radii(&w[1])))
            .sum();
        println!(
            "{name}: a line of {long:.2} radii, {:.2} done",
            seen_share(self.state())
        );
        // Between the valley, the orbit and the main ship over it the rest of a way is short; the one
        // straight there and back is what the pictures are for.
        let is_direct = self.results.courses[0].to == Destination::MainShip;
        let least = if is_direct { 0.35 } else { 0.05 };
        assert!(long > least, "{name}: {long}");
        assert!(way[0].distance(self.state().pose.position_m) < 1.0);
        let goal = match self.state().course.unwrap().course {
            Course::Meet { pose, .. } => pose.position_m,
            _ => self.home.position_m,
        };
        assert!(way.last().unwrap().distance(goal) < 100.0, "{name}");
    }

    fn print(&mut self, what: &str) {
        self.since_print_s = 0.0;
        let state = self.state();
        let up = geometry::radial_up(state.pose.position_m);
        let climb = state.velocity_m_s.dot(up);
        println!(
            "{:6.1} s  {:9.1} m up  {:7.1} m/s  climb {climb:7.1}  {:9.1} m off  {:6.0} kg  {:?}  {what}",
            self.t,
            state.height_m,
            state.velocity_m_s.length(),
            self.off_m(),
            state.fuel_kg,
            state.mode,
        );
    }

    /// Does a step as the script does; what is done on foot only takes its time.
    fn take(&mut self, step: &Step, in_orbit: bool) {
        let mut helm = Helm::default();
        let begin = self.t;
        let to = matches!(step, Step::Fly(..)).then_some(self.home.position_m);
        let name = format!("{step:?}");
        loop {
            let spent_s = self.t - begin;
            assert!(spent_s <= patience_s(step), "{step:?} takes too long");
            let seen = self.seen();
            assert!(!in_orbit || seen.mode == FlightMode::Orbit, "{step:?}");
            let done = match step {
                Step::Climb(_)
                | Step::Rise
                | Step::Orbit
                | Step::Sink(_)
                | Step::Fly(..)
                | Step::Land => {
                    let dt_s = STEP_S * f64::from(STEPS);
                    let stick = helm.take(step, self.state(), &seen, to, dt_s);
                    for (key, held) in stick.keys {
                        self.hold(key, held);
                    }
                    stick.there
                }
                Step::Press(key) if let Some(to) = Destination::of(*key) => {
                    assert!(self.seated);
                    if seen.mode == FlightMode::Docked {
                        let capacity_kg = self.model.physics.tank.capacity_kg;
                        self.results.short_kg = Some(capacity_kg - seen.fuel_kg);
                    }
                    self.choose(to);
                    true
                }
                Step::Arrive(to) => match self.heading_for {
                    Some(on_way) => {
                        assert_eq!(on_way, *to);
                        false
                    }
                    None => {
                        assert_eq!(self.ended, Some((*to, CourseOver::Arrived)));
                        true
                    }
                },
                Step::Press(key) => {
                    assert!(self.pilot.press(*key, &seen).is_some());
                    true
                }
                Step::Use(SpotKind::Seat(_)) => {
                    self.seated = true;
                    self.keys = MoveInput::default();
                    true
                }
                Step::StandUp => {
                    self.seated = false;
                    self.keys = MoveInput::default();
                    true
                }
                Step::Running => seen.mode != FlightMode::Off && spent_s > 1.0,
                Step::RunDown => seen.mode == FlightMode::Off && seen.thrust < 0.01,
                Step::InOrbit => {
                    assert_eq!(seen.mode, FlightMode::Orbit);
                    true
                }
                Step::Wait(s) | Step::Still(s) | Step::Creep(s) => spent_s >= *s,
                Step::Close(near_m) => {
                    assert_eq!(self.heading_for, Some(Destination::MainShip));
                    let (docked, _) = self.main_ship.unwrap();
                    self.state().pose.position_m.distance(docked.position_m) < *near_m
                }
                Step::Share(share) => {
                    let done = seen_share(self.state());
                    // A share that is over before its step would show another part of the way.
                    assert!(spent_s > 0.0 || done < *share, "{step:?} at {done}");
                    done >= *share
                }
                Step::Shot(name)
                    if name.contains("the-way-home") || name.contains("to-the-main") =>
                {
                    self.look_at_the_way_ahead(name);
                    true
                }
                Step::Over(to) if spent_s >= WALK_S => {
                    assert_eq!(seen.mode, FlightMode::Docked);
                    let aboard = if to.x < 72.5 / 8.0 {
                        MAIN_SHIP
                    } else {
                        self.id
                    };
                    self.results.at_the_hatch(Some(aboard), self.id, MAIN_SHIP);
                    true
                }
                Step::Shot(_) | Step::Map(false) => true,
                Step::Map(true) => spent_s >= MAP_S,
                _ => spent_s >= WALK_S,
            };
            self.frame();
            if done {
                break;
            }
            if self.since_print_s > 10.0 {
                self.print(&name);
            }
        }
        self.print(&format!("{name} done"));
    }
}

/// Of the course that the ship is on.
fn seen_share(state: &ShipState) -> f64 {
    state.course.expect("the ship is on no course").done
}

/// Flies all of `--orbit-test`.
fn to_orbit_and_home(mut rig: Rig) {
    let steps = trips::orbit_by_hand();
    for (now, step) in steps.iter().enumerate() {
        rig.take(step, in_orbit_at(&steps, now));
        let state = rig.state();
        match step {
            Step::Land => {
                assert!(rig.off_m() < 50.0, "{} m off", rig.off_m());
                assert_eq!(state.touchdowns, 1);
                assert!(state.touchdown_m_s < 2.0 && !state.hull_on_ground);
            }
            Step::Orbit => assert!(state.height_m > GLOBE.free_m && state.height_m < 80_000.0),
            _ => {}
        }
    }
    assert!(rig.state().fuel_kg > 0.5 * rig.model.physics.tank.capacity_kg);
}

#[test]
fn the_keys_of_the_script_fly_to_orbit_and_home() {
    to_orbit_and_home(Rig::new(None));
}

#[test]
fn a_trip_that_misses_a_goal_fails() {
    type Spoil = fn(&mut Results);
    let mut script = Script::new(Trip::Orbit(Stage::Hand), None, None);
    script.results.slope_deg = 9.0;
    script.results.landed_off_m = 4000.0;
    script.results.drift_max_m = 5.0e-4;
    let good = script.results.clone();
    assert_eq!(script.missed(), None);
    let misses: [(Spoil, &str); 8] = [
        (|r| r.drift_max_m = 2.0e-3, "a drift of 2.000 mm"),
        (|r| r.landed_off_m = 6000.0, "landed 6000 m off"),
        (|r| r.hard_landings = 1, "a hard landing"),
        (|r| r.floor_misses = 3, "3 frames without a floor"),
        (|r| r.afloat = true, "down on the water"),
        (|r| r.slope_deg = 10.5, "a lean of 10.5 degrees"),
        (|r| r.hull_on_ground = true, "the hull on the ground"),
        (|r| r.orbit_misses = 2, "2 frames out of the orbit"),
    ];
    for (spoil, told) in misses {
        script.trip = Trip::Orbit(Stage::Hand);
        script.results = good.clone();
        spoil(&mut script.results);
        assert_eq!(script.missed().as_deref(), Some(told));
        // The first flight only reports.
        script.trip = Trip::Valley;
        assert_eq!(script.missed(), None);
    }
}

#[test]
fn a_walker_without_a_way_says_where_it_stands() {
    let assets = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets");
    let model = vx_engine::ship::load(&crate::ships::hauler_path(&assets)).unwrap();
    let stand = model.seats[0].stand_m;
    assert_eq!(
        no_way(stand, true, &model.rooms),
        "there is no way from [1.500, 1.750, 2.562] in ship space, on the ground, in cockpit"
    );
    let out = no_way(stand + DVec3::Y * 9.0, false, &model.rooms);
    assert!(out.ends_with("off the ground, in no room"), "{out}");
}

#[test]
fn the_orbit_has_to_last_from_its_step_to_the_look_at_it() {
    let steps = trips::orbit_by_hand();
    let place = |step: Step| steps.iter().position(|s| *s == step).unwrap();
    let (orbit, look) = (place(Step::Orbit), place(Step::InOrbit));
    assert!(orbit + 1 < look);
    for now in 0..=steps.len() {
        assert_eq!(in_orbit_at(&steps, now), (orbit + 1..=look).contains(&now));
    }
}

/// The same over the shipped world, whose atlas comes from the cache or is built: worth a run before
/// one of `--orbit-test`, which takes longer by far.
#[test]
#[ignore = "needs the atlas of the shipped world"]
fn the_keys_of_the_script_fly_over_the_shipped_world() {
    to_orbit_and_home(Rig::new(Some(shipped_world())));
}

fn shipped_world() -> PlanetSampler {
    let planet = PlanetParams::default().with_radius_km(300.0);
    let dir = PlanetAtlas::default_cache_dir();
    let progress = AtlasProgress::default();
    let (atlas, _) = PlanetAtlas::load_or_build(dir.as_deref(), 12, &planet, 4, &progress);
    PlanetSampler::new(12, &planet, 1.0, Arc::new(atlas))
}

/// Flies all of `--orbit-test` in the stage that goes by the keys of the courses.
fn by_courses(mut rig: Rig, stage: Stage) -> Results {
    let steps = match stage {
        Stage::All => trips::whole_trip(),
        Stage::Courses => trips::orbit_by_courses(),
        Stage::Direct => trips::straight_to_the_main_ship(),
        Stage::Hand | Stage::View => panic!("not by the courses alone"),
    };
    for (now, step) in steps.iter().enumerate() {
        rig.take(step, in_orbit_at(&steps, now));
        // Nobody walks here whose drift could be measured.
        if let Some(run) = rig.results.courses.last_mut() {
            run.drift_m = Some(0.0);
        }
    }
    let state = rig.state();
    let off_m = state.pose.position_m.distance(rig.home.position_m);
    println!("{}", rig.results.trip_line(stage.name()));
    assert!(off_m < stage.home_within_m(), "{off_m} m off");
    let nose_deg = nose_off_deg(&rig.home, &state.pose);
    assert!(nose_deg < stage.nose_within_deg(), "{nose_deg}");
    assert_eq!(state.touchdowns, 1);
    assert_eq!(state.mode, FlightMode::Off);
    let wanted = stage.courses();
    assert_eq!(rig.results.missed_courses(wanted), Vec::<String>::new());
    assert!(!rig.results.hull_on_ground);
    println!("{stage:?}: {:.1} minutes in all", rig.t / 60.0);
    assert_eq!(rig.results.progress_falls, 0);
    if stage == Stage::All {
        assert_eq!(rig.results.missed_visit(), Vec::<String>::new());
    }
    rig.results
}

/// To orbit, to the main ship as it ships and home, with every goal of the trip but its times.
#[test]
fn the_whole_trip_keeps_its_goals() {
    by_courses(Rig::new(None).with_main_ship(), Stage::All);
}

#[test]
fn a_trip_straight_to_the_main_ship_docks_and_comes_home() {
    let results = by_courses(Rig::new(None).with_main_ship(), Stage::Direct);
    assert!(results.courses[0].from_ground && !results.courses[1].from_ground);
}

#[test]
fn the_courses_keep_their_times() {
    for stage in [Stage::All, Stage::Direct] {
        let results = by_courses(Rig::new(None).with_main_ship(), stage);
        assert_eq!(results.late_courses(), Vec::<String>::new(), "{stage:?}");
    }
}

/// Worth a run before one of the game, see above.
#[test]
#[ignore = "needs the atlas of the shipped world"]
fn the_whole_trip_over_the_shipped_world() {
    by_courses(Rig::new(Some(shipped_world())).with_main_ship(), Stage::All);
}

#[test]
fn the_courses_fly_to_orbit_and_home() {
    by_courses(Rig::new(None), Stage::Courses);
}

/// Up from the seat and down again as each phase begins, to orbit and back.
#[test]
fn whoever_stands_up_or_sits_down_in_any_phase_leaves_a_course_alone() {
    let mut rig = Rig::new(None);
    rig.seated = true;
    rig.frame();
    for to in [Destination::Orbit, Destination::Valley] {
        rig.choose(to);
        let begin = rig.t;
        let mut phases = Vec::new();
        while rig.heading_for.is_some() {
            rig.frame();
            let Some(phase) = rig.state().course.map(|p| p.phase) else {
                continue;
            };
            if phases.last() != Some(&phase) {
                phases.push(phase);
                for seated in [false, true] {
                    rig.seated = seated;
                    for _ in 0..30 {
                        rig.frame();
                        let is_going = rig.heading_for == Some(to);
                        // The last phase may be over within the second.
                        assert!(is_going || phase == Phase::Settle, "{phase:?}");
                    }
                }
            }
            assert!(rig.t - begin < 600.0, "{phases:?}");
        }
        println!("{to:?}: {phases:?}");
        assert_eq!(rig.ended, Some((to, CourseOver::Arrived)));
        assert!(phases.len() >= 3, "{phases:?}");
    }
}

#[test]
fn a_key_takes_the_ship_from_a_course() {
    let mut rig = Rig::new(None);
    rig.seated = true;
    rig.frame();
    rig.choose(Destination::Orbit);
    while rig.state().height_m < 1500.0 {
        rig.frame();
        assert!(rig.heading_for.is_some() && rig.t < 120.0);
    }
    // Neither R nor the legs' key ends it or stops the engines.
    let seen = rig.seen();
    for key in [KeyCode::KeyR, KeyCode::KeyG, KeyCode::KeyX] {
        rig.pilot.press(key, &seen);
        rig.frame();
        assert!(rig.heading_for.is_some() && rig.controls().engines);
    }
    let (before, legs) = (rig.state().velocity_m_s, rig.controls().gear_down);
    rig.keys.right = true;
    let dt_s = rig.frame();
    assert_eq!(rig.ended, Some((Destination::Orbit, CourseOver::TakenBack)));
    let change_m_s2 = (rig.state().velocity_m_s - before).length() / dt_s;
    assert!(change_m_s2 < 60.0, "{change_m_s2}");
    for _ in 0..120 {
        rig.frame();
        let now = rig.controls();
        assert!(now.engines && now.computer && now.gear_down == legs);
        assert_ne!(rig.state().mode, FlightMode::Off);
    }
    // The key of the course that runs ends it too.
    rig.keys.right = false;
    rig.choose(Destination::Orbit);
    rig.frame();
    rig.choose(Destination::Orbit);
    rig.frame();
    assert_eq!(rig.ended, Some((Destination::Orbit, CourseOver::TakenBack)));
    assert!(rig.controls().engines);
}

#[test]
fn a_course_taken_back_on_purpose_does_not_count() {
    let rig = Rig::new(None);
    let state = rig.state();
    let to = Destination::Valley;
    let mut results = Results::default();
    let look = |results: &mut Results, now, over: Option<CourseOver>| {
        results.look_at_course(now, over.map(|over| (to, over)), state, Some(GLOBE), 0.5)
    };
    assert_eq!(look(&mut results, Some(to), None), Ok(()));
    results.gives_back = true;
    // Until the ship has let go of it.
    assert_eq!(look(&mut results, Some(to), None), Ok(()));
    assert_eq!(
        look(&mut results, None, Some(CourseOver::TakenBack)),
        Ok(())
    );
    assert!(results.missed_courses(&[]).is_empty());
    // The next one counts again.
    assert_eq!(look(&mut results, Some(to), None), Ok(()));
    assert!(look(&mut results, None, Some(CourseOver::TakenBack)).is_err());
}

#[test]
fn a_course_that_does_not_arrive_fails_the_run() {
    let rig = Rig::new(None);
    let state = rig.state();
    let to = Destination::Orbit;
    let look = |results: &mut Results, now, over: Option<CourseOver>| {
        results.look_at_course(now, over.map(|over| (to, over)), state, Some(GLOBE), 0.5)
    };
    for over in [
        CourseOver::TakenBack,
        CourseOver::CannotLand,
        CourseOver::SomeoneInTheWay,
    ] {
        let mut results = Results::default();
        assert_eq!(look(&mut results, None, None), Ok(()));
        assert_eq!(look(&mut results, Some(to), None), Ok(()));
        assert!(look(&mut results, None, Some(over)).is_err());
        assert!(!results.missed_courses(&[to]).is_empty());
    }
    let mut script = Script::new(Trip::Orbit(Stage::Courses), None, None);
    let r = &mut script.results;
    look(r, Some(to), None).unwrap();
    look(r, None, Some(CourseOver::Arrived)).unwrap();
    assert_eq!(r.courses[0].seconds, 1.0);
    let told = script.missed().unwrap();
    assert!(told.contains("courses to [Orbit]") && told.contains("no drift"));
    let first = script.results.courses[0].clone();
    script.results.courses = [to, Destination::Valley]
        .map(|to| CourseRun {
            to,
            drift_m: Some(0.0),
            arrival_m_s: 0.9,
            orbit_m: Some(43_000.0),
            seconds: 90.0,
            ..first.clone()
        })
        .into();
    assert_eq!(script.missed().as_deref(), Some("never in orbit"));
    script.results.in_orbit_after(91.0);
    let told = script.missed();
    assert_eq!(told.as_deref(), Some("91 s from lift off into orbit"));
    script.results.in_orbit_after(89.0);
    assert_eq!(script.missed(), None);
    script.results.landed_off_m = 11.0;
    assert_eq!(script.missed().as_deref(), Some("landed 11 m off"));
    script.results.landed_off_m = 9.0;
    script.results.nose_off_deg = 6.0;
    let told = script.missed();
    assert_eq!(told.as_deref(), Some("the bow 6.0 degrees off"));
    script.results.nose_off_deg = 4.0;
    script.results.courses[0].orbit_m = Some(45_000.0);
    script.results.courses[1].arrival_m_s = 1.2;
    let told = script.missed();
    let wanted = "an orbit 45.0 km up, 1.20 m/s at the river valley";
    assert_eq!(told.as_deref(), Some(wanted));
    let line = script.bench_line().to_string();
    assert!(line.contains("orbit_course_s=90.0") && line.contains("valley_course_drift_mm=0.000"));
}

/// Worth a run before one of the game, see above.
#[test]
#[ignore = "needs the atlas of the shipped world"]
fn the_courses_fly_over_the_shipped_world() {
    by_courses(Rig::new(Some(shipped_world())), Stage::Courses);
}

#[test]
fn the_whole_trip_fails_on_each_of_its_goals() {
    type Spoil = fn(&mut Results);
    let run = |to, seconds, arrival_m_s| CourseRun {
        to,
        over: Some(CourseOver::Arrived),
        from_ground: to == Destination::Orbit,
        seconds,
        done_percent: 99,
        full_kg: 0.0,
        fuel_kg: 0.0,
        drift_m: Some(0.0),
        arrival_m_s,
        orbit_m: None,
        frame_max_s: 0.0,
    };
    let mut script = Script::new(Trip::Orbit(Stage::All), None, None);
    let r = &mut script.results;
    r.courses = vec![
        run(Destination::Orbit, 90.0, 0.5),
        run(Destination::MainShip, 180.0, 0.2),
        run(Destination::Valley, 300.0, 0.9),
    ];
    r.in_orbit_after(85.0);
    let hauler = ShipId(1);
    for (aboard, came_back) in [
        (Some(hauler), false),
        (Some(MAIN_SHIP), false),
        (None, false),
        (Some(hauler), true),
    ] {
        r.at_the_hatch(aboard, hauler, MAIN_SHIP);
        assert_eq!(r.came_back, came_back, "{aboard:?}");
    }
    r.short_kg = Some(0.9);
    let good = r.clone();
    assert_eq!(script.missed(), None);
    let misses: [(Spoil, &str); 12] = [
        (|r| r.in_orbit_after(91.0), "91 s from lift off into orbit"),
        (|r| r.courses[0].seconds = 91.0, "91 s to orbit"),
        (|r| r.courses[1].seconds = 181.0, "181 s to the main ship"),
        (
            |r| r.courses[2].seconds = 301.0,
            "301 s to the river valley",
        ),
        (|r| r.progress_falls = 2, "the share done fell 2 times"),
        (|r| r.courses[1].arrival_m_s = 0.25, "0.25 m/s at the dock"),
        (|r| r.drift_max_m = 1.5e-3, "a drift of 1.500 mm"),
        (|r| r.landed_off_m = 11.0, "landed 11 m off"),
        (|r| r.crossed = false, "never in the main ship"),
        (|r| r.came_back = false, "never back from the main ship"),
        (|r| r.short_kg = Some(40.0), "40 kg short of a full tank"),
        (|r| r.short_kg = None, "never sent home from the dock"),
    ];
    for (spoil, told) in misses {
        script.results = good.clone();
        spoil(&mut script.results);
        assert_eq!(script.missed().as_deref(), Some(told));
    }
    let line = script.bench_line().to_string();
    let at = |key: &str| line.find(key).unwrap();
    assert!(at("valley_course_arrival_m_s") < at("main_course_s=180.0"));
    assert!(at("orbit_course_frame_max_ms") < at("came_back=1"));
    assert!(line.ends_with("direct_course_s=-1.0 progress_falls=0"));
}

#[test]
fn a_trip_straight_to_the_main_ship_has_its_own_goals() {
    let run = |to, from_ground, seconds| CourseRun {
        to,
        over: Some(CourseOver::Arrived),
        from_ground,
        seconds,
        done_percent: 99,
        full_kg: 0.0,
        fuel_kg: 0.0,
        drift_m: Some(0.0),
        arrival_m_s: 0.2,
        orbit_m: None,
        frame_max_s: 0.0,
    };
    let mut script = Script::new(Trip::Orbit(Stage::Direct), None, None);
    script.results.courses = vec![
        run(Destination::MainShip, true, 240.0),
        run(Destination::Valley, false, 300.0),
    ];
    // Neither an orbit nor a walk through the main ship belongs to it.
    assert_eq!(script.missed(), None);
    let line = script.bench_line().to_string();
    assert!(line.ends_with("direct_course_s=240.0 progress_falls=0"));
    script.results.courses[0].seconds = 241.0;
    assert_eq!(script.missed().as_deref(), Some("241 s to the main ship"));
}

#[test]
fn a_share_that_falls_is_counted_but_not_where_the_next_course_begins() {
    let rig = Rig::new(None);
    let mut state = rig.state().clone();
    let mut results = Results::default();
    let (orbit, valley) = (Destination::Orbit, Destination::Valley);
    let mut look = |to, done, over: Option<CourseOver>| {
        state.course = Some(Progress {
            course: Course::Orbit { height_m: 4.0e4 },
            phase: Phase::Go,
            left_s: 60.0,
            left_m: 1.0e5,
            done,
        });
        let ended = over.map(|over| (orbit, over));
        let looked = results.look_at_course(to, ended, &state, Some(GLOBE), 0.5);
        looked.map(|()| results.progress_falls)
    };
    for (done, falls) in [
        (0.0, 0),
        (0.5, 0),
        (0.501, 0),
        (0.5, 0),
        (0.49, 1),
        (0.6, 1),
    ] {
        assert_eq!(look(Some(orbit), done, None), Ok(falls), "{done}");
    }
    let arrived = Some(CourseOver::Arrived);
    assert_eq!(look(None, 1.0, arrived), Ok(1));
    assert_eq!(look(Some(valley), 0.0, arrived), Ok(1));
}

#[test]
fn the_way_on_a_deck_follows_the_deck_of_a_ship_on_its_nose() {
    let position_m = DVec3::new(0.0, 6.6e5, 0.0);
    for degrees in [0.0, 40.0, 83.0, 180.0] {
        let turn = DQuat::from_rotation_x(f64::to_radians(degrees));
        let ship = Pose::body_fixed(position_m, turn);
        let (feet, to) = (DVec3::new(1.0, 0.4, 2.0), DVec3::new(-2.0, 0.0, 6.0));
        let way = level_way(ship.point_out(feet), ship.point_out(to), Some(ship));
        assert!(ship.dir_in(way).distance(DVec3::new(-3.0, 0.0, 4.0)) < 1.0e-6);
    }
}
