//! The flights of the scripts without a window: the hauler of the assets in the physics alone, over a
//! planet that turns, with the pilot's own rules between keys and ship. What the player does
//! on foot takes its time here, with nobody in the seat.

use std::f64::consts::TAU;
use std::sync::Arc;

use glam::{DVec3, Vec3};
use vx_core::PlanetParams;
use vx_engine::ship::level_pose;
use vx_engine::ship::model::{ShipModel, SpotKind};
use vx_engine::ship::physics::{
    FlightMode, Globe, Ground, GroundKey, Physics, ShipId, ShipState, Surroundings,
};
use vx_engine::{MoveInput, geometry};
use vx_worldgen::{AtlasProgress, PlanetAtlas, PlanetSampler};
use winit::keyboard::KeyCode;

use super::goals::{Found, Goal, Search};
use super::helm::Helm;
use super::measure::Results;
use super::{Script, Stage, Step, Trip, in_orbit_at, no_way, patience_s, trips};
use crate::aboard::{Player, see};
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

struct Rig {
    planet: Planet,
    physics: Physics,
    id: ShipId,
    model: ShipModel,
    pilot: Pilot,
    keys: MoveInput,
    seated: bool,
    home: DVec3,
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
            home,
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
        let controls = self.pilot.update(&self.keys, &seen, hard_m_s, dt_s);
        *self.physics.controls_mut(self.id).unwrap() = controls;
        for _ in 0..STEPS {
            self.physics.step(STEP_S, &self.planet);
        }
        self.t += dt_s;
        self.since_print_s += dt_s;
        dt_s
    }

    /// Along the ground from the start.
    fn off_m(&self) -> f64 {
        geometry::surface_distance_m(self.home, self.state().pose.position_m, GLOBE.radius_m)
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
        let to = matches!(step, Step::Fly(..)).then_some(self.home);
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
                Step::Shot(_) => true,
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
    let planet = PlanetParams::default().with_radius_km(300.0);
    let dir = PlanetAtlas::default_cache_dir();
    let progress = AtlasProgress::default();
    let (atlas, _) = PlanetAtlas::load_or_build(dir.as_deref(), 12, &planet, 4, &progress);
    to_orbit_and_home(Rig::new(Some(PlanetSampler::new(
        12,
        &planet,
        1.0,
        Arc::new(atlas),
    ))));
}
