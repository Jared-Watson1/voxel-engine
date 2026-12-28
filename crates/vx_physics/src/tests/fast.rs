//! The fast law flown by script round a planet that turns.

use super::pilot::{hauler, little_box};
use super::*;
use crate::world::Inside;
use crate::{ByHand, Controls, FastFlight, FlightMode};
use rapier3d_f64::na::RealField;

/// The hauler of the game with the thrust and burn of D102 and the reserve of D97.
pub(super) fn freighter() -> ShipDesc {
    let mut desc = hauler();
    desc.centre_of_mass_m = DVec3::new(0.0, 2.9, 7.6);
    desc.inertia_half_m = DVec3::new(4.5, 1.9, 8.3);
    desc.air = AirShape {
        drag_area_m2: DVec3::new(60.0, 80.0, 10.0),
        lift_area_m2: 30.0,
        centre_m: DVec3::new(0.0, 2.9, 8.6),
        spin_damping_n_m_s: 1.0e5,
    };
    for (i, engine) in desc.thrusters.iter_mut().filter(|t| t.main).enumerate() {
        engine.max_n = 1_125_000.0;
        let side = if i % 2 == 0 { -1.0 } else { 1.0 };
        engine.position_m = DVec3::new(4.25 * side, 4.5, if i < 2 { 2.1 } else { 13.1 });
    }
    desc.thrusters.truncate(4);
    for (x, z, direction) in [
        (-2.6, 0.1, DVec3::X),
        (2.6, 0.1, DVec3::NEG_X),
        (-2.6, 15.1, DVec3::X),
        (2.6, 15.1, DVec3::NEG_X),
        (-2.4, 0.1, DVec3::Y),
        (2.4, 0.1, DVec3::NEG_Y),
        (-2.4, 15.1, DVec3::NEG_Y),
        (2.4, 15.1, DVec3::Y),
    ] {
        desc.thrusters.push(Thruster {
            position_m: DVec3::new(x, 2.9, z),
            direction,
            max_n: 12_000.0,
            response_s: 0.05,
            swing: None,
            main: false,
        });
    }
    desc.tank = Tank {
        capacity_kg: 10_000.0,
        centre_m: DVec3::new(0.0, 1.7, 7.6),
        burn_kg_n_s: 3.5e-6,
        reserve_thrust: 0.3,
    };
    desc.handling.accel_m_s2 = 6.5;
    desc.handling.lean_rad = 0.6;
    desc.handling.fast = Some(FastFlight {
        accel_m_s2: 100.0,
        top_m_s: 8000.0,
    });
    desc.handling.by_hand = ByHand {
        thrust_share: 0.4,
        accel_m_s2: 40.0,
        top_m_s: 6000.0,
        ..ByHand::default()
    };
    desc
}

/// The box of 2 t with engines that only push up, strong enough for an orbit.
pub(super) fn courier() -> ShipDesc {
    let mut desc = little_box();
    for engine in &mut desc.thrusters {
        engine.max_n = 20_000.0;
    }
    desc.air.drag_area_m2 = DVec3::new(3.0, 5.0, 2.0);
    desc.tank.capacity_kg = 400.0;
    desc.tank.burn_kg_n_s = 1.0e-5;
    desc.tank.reserve_thrust = 0.4;
    desc.handling.fast = Some(FastFlight {
        accel_m_s2: 30.0,
        top_m_s: 6000.0,
    });
    desc
}

pub(super) fn ships() -> [(&'static str, ShipDesc); 2] {
    [("freighter", freighter()), ("courier", courier())]
}

/// Over latitude 34, where the bow goes to the north east.
pub(super) fn valley() -> (DVec3, DVec3) {
    (DVec3::new(0.829, 0.559, 0.0), DVec3::new(-0.3, 0.6, -0.8))
}

pub(super) struct Flown {
    pub physics: Physics,
    pub id: ShipId,
    pub t: f64,
    pub name: &'static str,
    pub around: Box<dyn Surroundings>,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Moment {
    pub t: f64,
    pub height: f64,
    pub climb: f64,
    /// Along the ground, and the whole speed over it.
    pub level: f64,
    pub speed: f64,
    /// Against the stars, along the horizon, and what an orbit here has.
    pub star: f64,
    pub round: f64,
    pub accel: DVec3,
    /// Of the ship's up from the planet's.
    pub tilt_deg: f64,
    pub mode: FlightMode,
}

impl Flown {
    pub fn new(name: &'static str, desc: ShipDesc, pose: Pose, velocity: DVec3) -> Self {
        let mut physics = Physics::new();
        let id = physics.add_ship(desc, pose);
        physics.place(id, pose, velocity);
        physics.controls_mut(id).unwrap().gear_down = false;
        Self {
            physics,
            id,
            t: 0.0,
            name,
            around: Box::new(Turning),
        }
    }

    pub fn state(&self) -> &ShipState {
        self.physics.ship(self.id).unwrap()
    }

    pub fn inside(&self) -> Inside {
        self.physics.inside(self.id, &*self.around).unwrap()
    }

    pub fn step(&mut self, controls: Controls) -> Moment {
        let gear_down = self.physics.controls_mut(self.id).unwrap().gear_down;
        *self.physics.controls_mut(self.id).unwrap() = Controls {
            engines: true,
            gear_down,
            ..controls
        };
        let before = self.state().velocity_m_s;
        self.physics.step(DT_S, &*self.around);
        self.t += DT_S;
        let state = self.state();
        assert_finite(state);
        assert!(state.height_m.is_finite());
        let at = state.pose.point_out(state.centre_of_mass_m);
        let up = at.normalize();
        let v = state.velocity_m_s;
        let climb = v.dot(up);
        let level = v - up * climb;
        Moment {
            t: self.t,
            height: at.length() - Turning::GLOBE.radius_m,
            climb,
            level: level.length(),
            speed: v.length(),
            star: (level + Turning::GLOBE.spin_rad_s.cross(at)).length(),
            round: (Turning::GLOBE.mu_m3_s2 / at.length()).sqrt(),
            accel: (v - before) / DT_S,
            tilt_deg: state
                .pose
                .dir_out(DVec3::Y)
                .dot(up)
                .clamp(-1.0, 1.0)
                .acos()
                .to_degrees(),
            mode: state.mode,
        }
    }

    /// Flies until `done`, at most `most_s`, and says every few seconds where the ship is.
    pub fn until(
        &mut self,
        most_s: f64,
        controls: Controls,
        mut done: impl FnMut(&Self, &Moment) -> bool,
    ) -> Moment {
        let steps = (most_s / DT_S).round() as usize;
        let mut last = None;
        for i in 0..steps {
            let now = self.step(controls);
            let ends = done(self, &now);
            if i % 240 == 0 || ends || i + 1 == steps {
                self.print(&now);
            }
            last = Some(now);
            if ends {
                break;
            }
        }
        last.unwrap()
    }

    pub fn print(&self, now: &Moment) {
        // Nothing to say of a ship without fast flight.
        let Some(inside) = self.physics.inside(self.id, &*self.around) else {
            return;
        };
        println!(
            "{} {:6.1} s {:?}: {:8.0} m, climb {:7.1}, level {:7.1}, star {:7.2} of {:7.2}, \
             limit {:6.0}, sink {:6.0}, accel {:5.1}, tilt {:5.1}, off {:5.1}, air {:4.2}, fuel {:.0}",
            self.name,
            now.t,
            now.mode,
            now.height,
            now.climb,
            now.level,
            now.star,
            now.round,
            inside.limits.speed_m_s,
            inside.sink_m_s,
            now.accel.length(),
            now.tilt_deg,
            inside.off_rad.length().to_degrees(),
            inside.air_m_s2 / inside.thrust_m_s2,
            self.state().fuel_kg,
        );
    }
}

pub(super) fn keys(ahead: f64, up: f64) -> Controls {
    Controls {
        ahead,
        up,
        ..Controls::default()
    }
}

#[test]
fn keys_alone_reach_orbit() {
    let (up, ahead) = valley();
    for (name, desc) in ships() {
        let mut ship = Flown::new(name, desc, Turning::at(up, 30.0, ahead), DVec3::ZERO);
        let mut drag = 0.0_f64;
        let mut felt = |ship: &Flown| {
            let inside = ship.inside();
            drag = drag.max(inside.air_m_s2 / inside.thrust_m_s2);
        };
        ship.until(30.0, keys(0.0, 1.0), |s, _| {
            felt(s);
            false
        });
        ship.until(150.0, keys(1.0, 1.0), |s, now| {
            felt(s);
            now.height > 20_000.0
        });
        let end = ship.until(180.0 - ship.t, keys(1.0, 0.0), |s, now| {
            felt(s);
            now.mode == FlightMode::Orbit
        });
        println!("{name}: orbit after {:.1} s, drag at most {drag:.3}", end.t);
        assert_eq!(end.mode, FlightMode::Orbit);
        assert!(end.height > 25_000.0 && drag < 0.3);
    }
}

/// Greatest change of the acceleration over a tenth of a second, per second.
fn jerk(accels: &[DVec3]) -> f64 {
    (accels.windows(13))
        .map(|w| (w[12] - w[0]).length() / (12.0 * DT_S))
        .fold(0.0, f64::max)
}

#[test]
fn a_climb_is_stopped_anywhere() {
    let (up, ahead) = valley();
    for (name, desc) in ships() {
        for (height, climb) in [(40_000.0, 1000.0), (200_000.0, 3400.0)] {
            let pose = Turning::at(up, height, ahead);
            let up = up.normalize();
            let mut ship = Flown::new(name, desc.clone(), pose, up * climb);
            // What the ship does and may do between nine and one tenth of the climb.
            let (mut lost, mut allowed) = (0.0, 0.0);
            let stop = ship.until(200.0, Controls::default(), |s, now| {
                if (0.1..0.9).contains(&(now.climb / climb)) {
                    lost -= now.accel.dot(up) * DT_S;
                    allowed += s.inside().limits.accel_m_s2 * DT_S;
                }
                now.climb < 1.0
            });
            assert_near("share of the braking allowed", lost / allowed, 1.0, 0.1);
            let settled = ship.until(20.0, Controls::default(), |_, _| false);
            assert_near("height after the stop, m", settled.height, stop.height, 3.0);
            let mut off = 0.0_f64;
            ship.until(20.0, Controls::default(), |_, now| {
                off = off.max((now.height - settled.height).abs());
                false
            });
            println!("{name}: height held within {off:.2} m");
            assert!(off < 1.0);
        }
    }
}

#[test]
fn up_is_radial_in_a_stationary_orbit() {
    let globe = Turning::GLOBE;
    let radius = (globe.mu_m3_s2 / globe.spin_rad_s.length_squared()).cbrt();
    let height = radius - globe.radius_m;
    let pose = Turning::at(DVec3::X, height, DVec3::NEG_Z);
    let slow = ShipDesc {
        handling: Handling {
            fast: None,
            ..freighter().handling
        },
        ..freighter()
    };
    for (name, desc) in [ships()[0].clone(), ships()[1].clone(), ("slow", slow)] {
        let fast = desc.handling.fast.is_some();
        for (engines, computer) in [(true, true), (true, false), (false, true)] {
            let mut ship = Flown::new(name, desc.clone(), pose, DVec3::ZERO);
            *ship.physics.controls_mut(ship.id).unwrap() = Controls {
                engines,
                computer,
                ..Controls::default()
            };
            for _ in 0..1200 {
                ship.physics.step(DT_S, &Turning);
                assert_finite(ship.state());
                // The hull reaches a few metres down from the ship's origin.
                assert!((ship.state().height_m - height).abs() < 30.0);
            }
            let mode = ship.state().mode;
            println!(
                "{name}: {height:.0} m, {mode:?}, {:.4} m/s",
                ship.state().velocity_m_s.length()
            );
            if engines && computer && fast {
                assert_eq!(mode, FlightMode::Orbit);
            }
        }
    }
}

/// A ship in an orbit 40 km up over `up` that goes along `ahead`.
pub(super) fn in_orbit(name: &'static str, desc: ShipDesc, (up, ahead): (DVec3, DVec3)) -> Flown {
    let pose = Turning::at(up, 40_000.0, ahead);
    let bow = pose.dir_out(DVec3::NEG_Z);
    let at = pose.position_m;
    let round = (Turning::GLOBE.mu_m3_s2 / at.length()).sqrt();
    let velocity = bow * round - Turning::GLOBE.spin_rad_s.cross(at);
    let mut ship = Flown::new(name, desc, pose, velocity);
    let now = ship.until(60.0, Controls::default(), |_, now| {
        now.mode == FlightMode::Orbit
    });
    assert_eq!(now.mode, FlightMode::Orbit);
    ship
}

/// One lap of an orbit with no key: how far the height went off, and the place at the end from
/// that at the start against the stars. Burns nothing and keeps its energy.
fn lap(what: &str, mut ship: Flown) -> (f64, f64, ShipState) {
    let globe = Turning::GLOBE;
    // Place and velocity against the stars at a time of the turning.
    let star = |state: &ShipState, t: f64| {
        let turn = DQuat::from_rotation_y(globe.spin_rad_s.y * t);
        let at = state.pose.point_out(state.centre_of_mass_m);
        let v = state.velocity_m_s + globe.spin_rad_s.cross(at);
        (turn * at, turn * v)
    };
    let energy = |(at, v): (DVec3, DVec3)| 0.5 * v.length_squared() - globe.mu_m3_s2 / at.length();
    let (t0, first, fuel) = (ship.t, star(ship.state(), ship.t), ship.state().fuel_kg);
    let height = first.0.length();
    let axis_m = -0.5 * globe.mu_m3_s2 / energy(first);
    let lap_s = std::f64::consts::TAU * (axis_m.powi(3) / globe.mu_m3_s2).sqrt();
    let mut off = 0.0_f64;
    while ship.t < t0 + lap_s {
        let now = ship.step(Controls::default());
        assert_eq!(now.mode, FlightMode::Orbit);
        off = off.max((now.height + globe.radius_m - height).abs());
    }
    let last = star(ship.state(), ship.t);
    let (away, gained) = (
        (last.0 - first.0).length(),
        energy(last) / energy(first) - 1.0,
    );
    println!(
        "{} {what}: after {lap_s:.0} s height within {off:.1} m, at the end {:.1} m off, {away:.1} m \
         from the start, energy {gained:.2e}",
        ship.name,
        last.0.length() - height,
    );
    assert!(gained.abs() < 2.0e-4);
    // The last of the trim may still burn a gram.
    assert!(fuel - ship.state().fuel_kg < 1.0e-3);
    (off, away, ship.state().clone())
}

#[test]
fn an_orbit_left_alone_comes_back() {
    let equator = DVec3::new(0.8, 0.0, 0.6);
    let east = DVec3::Y.cross(equator);
    for (what, way) in [
        ("north east", valley()),
        ("east", (equator, east)),
        ("west", (equator, -east)),
        ("over the poles", (equator, DVec3::Y)),
    ] {
        let fly = || lap(what, in_orbit("freighter", freighter(), way));
        let (off, away, end) = fly();
        assert!(off < 200.0 && away < 1000.0);
        if what == "north east" {
            assert_eq!(end, fly().2);
        }
    }
    // Without jets a ship is trimmed less finely: its orbit stays within what is corrected.
    let (off, away, _) = lap("north east", in_orbit("courier", courier(), valley()));
    assert!(off < 500.0 && away < 3000.0);
}

/// The horizon lies 28 degrees down at 40 km: the nose goes down to 10 degrees above it, softly, and
/// up again for a pilot.
#[test]
fn the_nose_goes_down_to_the_horizon_in_an_orbit() {
    let mut ship = in_orbit("freighter", freighter(), valley());
    let down = |ship: &Flown| {
        let pose = ship.state().pose;
        let sine = -(pose.dir_out(DVec3::NEG_Z)).dot(pose.position_m.normalize());
        sine.asin().to_degrees()
    };
    let steady = |ship: &Flown| ship.state().spin_rad_s;
    let fuel = ship.state().fuel_kg;
    let (mut last, mut spin) = (down(&ship), steady(&ship));
    let (mut rate, mut change) = (0.0_f64, 0.0_f64);
    ship.until(30.0, Controls::default(), |s, now| {
        assert_eq!(now.mode, FlightMode::Orbit);
        rate = rate.max((down(s) - last).abs() / DT_S);
        change = change.max((steady(s) - spin).length() / DT_S);
        (last, spin) = (down(s), steady(s));
        false
    });
    println!("nose {last:.2} degrees down, {rate:.2} degrees/s, {change:.4} rad/s2");
    assert_near("nose down, degrees", last, 18.07, 0.3);
    assert!(rate < 3.0 && change < 0.06);
    assert!(fuel - ship.state().fuel_kg < 1.0e-3);
    let now = ship.until(10.0, keys(0.0, 1.0), |_, _| false);
    println!("nose {:.2} degrees down with the key up", down(&ship));
    assert_eq!(now.mode, FlightMode::Fast);
    assert!(down(&ship).abs() < 1.0, "{}", down(&ship));
}

#[test]
fn letting_go_holds_speed_and_height() {
    let (up, ahead) = valley();
    for (name, desc) in ships() {
        for (height, runs_s) in [(5000.0, 15.0), (15_000.0, 20.0), (60_000.0, 25.0)] {
            let pose = Turning::at(up, height, ahead);
            let mut ship = Flown::new(name, desc.clone(), pose, DVec3::ZERO);
            ship.until(15.0, Controls::default(), |_, _| false);
            let go = ship.until(runs_s, keys(1.0, 0.0), |_, _| false);
            let end = ship.until(30.0, Controls::default(), |_, _| false);
            println!("{name}: {:.1} to {:.1} m/s", go.level, end.level);
            assert_near("speed held, share", end.level / go.level, 1.0, 0.02);
            assert_near("height held, m", end.height, go.height, 50.0);
        }
    }
}

#[test]
fn the_laws_hand_over_without_a_jerk() {
    let (up, ahead) = valley();
    for (name, desc) in ships() {
        for along in [0.0, 1.0] {
            let pose = Turning::at(up, 300.0, ahead);
            let mut ship = Flown::new(name, desc.clone(), pose, DVec3::ZERO);
            ship.until(10.0, Controls::default(), |_, _| false);
            for (climbs, to) in [(1.0, 3000.0), (-1.0, 600.0)] {
                let (mut accels, mut changes, mut mode) = (Vec::new(), 0, ship.state().mode);
                let end = ship.until(120.0, keys(along, climbs), |_, now| {
                    let fast = now.mode == FlightMode::Fast;
                    changes += u32::from(fast != (mode == FlightMode::Fast));
                    mode = now.mode;
                    if (900.0..1400.0).contains(&now.height) {
                        accels.push(now.accel);
                    }
                    (now.height - to) * climbs > 0.0
                });
                let jerk = jerk(&accels);
                let step = (accels.windows(2))
                    .map(|w| (w[1] - w[0]).length())
                    .fold(0.0, f64::max);
                println!(
                    "{name}: {climbs}: {changes} changes, jerk {jerk:.2} m/s3, step {step:.3} m/s2"
                );
                assert!(step < 1.0);
                assert!((end.height - to) * climbs > 0.0);
                assert!(changes == 1 && jerk < 15.0);
            }
        }
    }
}

/// Lands with the key down held from where the ship is, over ground laid for it.
fn land(ship: &mut Flown, controls: Controls) {
    let under = ship.state().pose.position_m;
    Turning::lay(&mut ship.physics, under);
    ship.physics.controls_mut(ship.id).unwrap().gear_down = true;
    ship.until(200.0, controls, |s, _| s.state().touchdowns > 0);
    let state = ship.state();
    println!(
        "{}: touch down at {:.2} m/s",
        ship.name, state.touchdown_m_s
    );
    assert_eq!(state.touchdowns, 1);
    let hard_m_s = ship
        .physics
        .desc(ship.id)
        .unwrap()
        .handling
        .hard_landing_m_s;
    assert!(state.touchdown_m_s < 0.5 * hard_m_s);
    assert!(!state.hull_on_ground);
}

#[test]
fn back_down_by_hand() {
    for (name, desc) in ships() {
        let mut ship = in_orbit(name, desc, valley());
        let mut over = 0.0_f64;
        ship.until(600.0, keys(-1.0, -1.0), |s, now| {
            if now.mode == FlightMode::Fast {
                let inside = s.inside();
                over = over
                    .max(now.speed / inside.limits.speed_m_s)
                    .max(-now.climb / inside.sink_m_s);
            }
            now.height < 180.0
        });
        println!("{name}: at most {over:.3} of the limits");
        assert!(over < 1.05);
        let hover = ship.until(20.0, Controls::default(), |_, _| false);
        assert_ne!(hover.mode, FlightMode::Fast);
        assert!(hover.speed < 0.5 && hover.height < 200.0);
        land(&mut ship, keys(0.0, -1.0));
    }
}

#[test]
fn an_empty_tank_limps_down() {
    let (up, ahead) = valley();
    for (name, desc) in ships() {
        let pose = Turning::at(up, 60_000.0, ahead);
        let mut ship = Flown::new(name, desc, pose, DVec3::ZERO);
        ship.physics.load(ship.id, 0.0, 0.0);
        ship.until(600.0, keys(0.0, -1.0), |_, now| now.height < 300.0);
        land(&mut ship, keys(0.0, -1.0));
        assert_eq!(ship.state().fuel_kg, 0.0);
    }
}

#[test]
fn half_an_engine_still_flies() {
    let (up, ahead) = valley();
    for (name, desc) in ships() {
        let pose = Turning::at(up, 30.0, ahead);
        let mut ship = Flown::new(name, desc, pose, DVec3::ZERO);
        ship.physics.limit_thruster(ship.id, 0, 0.5);
        let mut off = 0.0_f64;
        // The hull is where it is wished to be while the wish is steady: up to the last turn for
        // the orbit.
        let mut felt = |s: &Flown| {
            let now = s.inside().off_rad;
            off = off.max(now.x.abs()).max(now.z.abs());
        };
        ship.until(30.0, keys(0.0, 1.0), |s, _| {
            felt(s);
            false
        });
        ship.until(150.0, keys(1.0, 1.0), |s, now| {
            felt(s);
            now.height > 20_000.0
        });
        let end = ship.until(300.0, keys(1.0, 0.0), |_, now| {
            now.mode == FlightMode::Orbit
        });
        println!(
            "{name}: off by {:.2} degrees, orbit after {:.1} s",
            off.to_degrees(),
            end.t
        );
        // Without jets nothing but the engines, one of them weak, turns the ship.
        let most = if name == "courier" { 12.0 } else { 5.0 };
        assert!(off.to_degrees() < most);
        assert_eq!(end.mode, FlightMode::Orbit);
    }
}

#[test]
fn a_turn_goes_on_through_the_hand_over() {
    let (up, ahead) = valley();
    for (name, desc) in ships() {
        for (from, climbs) in [(1500.0, -1.0), (700.0, 1.0)] {
            let pose = Turning::at(up, from, ahead);
            let bow = pose.dir_out(DVec3::NEG_Z);
            let mut ship = Flown::new(name, desc.clone(), pose, bow * 60.0);
            let turning = Controls {
                turn: 0.4,
                ..keys(0.0, climbs)
            };
            // Rate of turn, and the step in which the laws change.
            let (mut rates, mut mode, mut change) = (Vec::new(), None, None);
            ship.until(40.0, turning, |s, now| {
                let at = s.state().pose.position_m.normalize();
                rates.push(-s.state().spin_rad_s.dot(at));
                let fast = now.mode == FlightMode::Fast;
                if mode.is_some_and(|m| m != fast) {
                    change = Some(rates.len());
                }
                mode = Some(fast);
                change.is_some_and(|c| rates.len() > c + 360)
            });
            let change = change.unwrap();
            let before = rates[change - 2];
            let (least, most) = (rates[change..].iter())
                .fold((f64::INFINITY, 0.0_f64), |(a, b), r| (a.min(*r), b.max(*r)));
            // The new law may let the ship turn faster or slower, and goes there gently.
            let quickest = (rates[change - 2..].windows(2))
                .map(|w| (w[1] - w[0]).abs() / DT_S)
                .fold(0.0, f64::max);
            println!(
                "{name} {climbs}: {before:.4} rad/s, then {least:.4} to {most:.4}, changes by \
                 {quickest:.3} rad/s2"
            );
            assert!(before > 0.01 && least > 0.4 * before && quickest < 0.3);
        }
    }
}

#[test]
fn low_flight_is_the_same_with_and_without_the_fast_law() {
    let (up, ahead) = valley();
    for (name, desc) in ships() {
        let fly = |fast: Option<FastFlight>| {
            let mut desc = desc.clone();
            desc.handling.fast = fast;
            let mut ship = Flown::new(name, desc, Turning::at(up, 20.0, ahead), DVec3::ZERO);
            let boost = Controls {
                boost: true,
                ..keys(1.0, 0.0)
            };
            let turn = Controls {
                turn: 0.5,
                ..keys(1.0, 0.0)
            };
            let mut states = Vec::new();
            for (seconds, controls) in [
                (6.0, keys(0.5, 1.0)),
                (10.0, boost),
                (5.0, turn),
                (5.0, Controls::default()),
                (10.0, keys(-1.0, -1.0)),
                (4.0, keys(0.0, 1.0)),
            ] {
                let now = ship.until(seconds, controls, |_, now| {
                    assert!(now.height < 200.0);
                    false
                });
                println!("{:.0} m, {:.0} m/s", now.height, now.speed);
                states.push(ship.state().clone());
            }
            states
        };
        assert_eq!(fly(desc.handling.fast), fly(None));
    }
}

#[test]
fn only_boost_goes_past_the_orbit() {
    let mut ship = in_orbit("freighter", freighter(), valley());
    let ahead = keys(1.0, 0.0);
    let kept = ship.until(5.0, ahead, |_, now| now.mode != FlightMode::Orbit);
    assert_eq!(kept.mode, FlightMode::Orbit);
    let boost = Controls {
        boost: true,
        ..ahead
    };
    let past = ship.until(10.0, boost, |_, _| false);
    assert!(past.star > past.round + 100.0);
    let back = ship.until(60.0, ahead, |_, now| now.mode == FlightMode::Orbit);
    assert_eq!(back.mode, FlightMode::Orbit);
    assert_near("speed of the orbit, m/s", back.star, back.round, 0.1);
}

/// The planet with a range across the way: up by `rise` metres per metre from `from_m` on, flat on
/// top for 4 km, and down again.
pub(super) struct Range {
    pub start: DVec3,
    pub ahead: DVec3,
    pub from_m: f64,
    pub rise: f64,
}

impl Range {
    pub const HIGH_M: f64 = 3000.0;

    pub fn height_m(&self, p_m: DVec3) -> f64 {
        let up = p_m.normalize();
        let along = RealField::atan2(up.dot(self.ahead), up.dot(self.start));
        let past_m = along * Turning::GLOBE.radius_m - self.from_m;
        let across_m = 2.0 * Self::HIGH_M / self.rise + 4000.0;
        (self.rise * past_m.min(across_m - past_m)).clamp(0.0, Self::HIGH_M)
    }
}

impl Surroundings for Range {
    fn gravity_m_s2(&self, p_m: DVec3, v_m_s: DVec3) -> DVec3 {
        Turning.gravity_m_s2(p_m, v_m_s)
    }

    fn air_density_kg_m3(&self, p_m: DVec3) -> f64 {
        Turning.air_density_kg_m3(p_m)
    }

    fn above_water_m(&self, _: DVec3) -> Option<f64> {
        None
    }

    fn above_ground_m(&self, p_m: DVec3) -> f64 {
        Turning.above_ground_m(p_m) - self.height_m(p_m)
    }

    fn globe(&self) -> Option<Globe> {
        Some(Globe {
            clear_m: Self::HIGH_M,
            ..Turning::GLOBE
        })
    }
}

/// Height of the lowest corner of the hull over the ground under it.
pub(super) fn clearance_m(ship: &Flown) -> f64 {
    let state = ship.state();
    let desc = ship.physics.desc(ship.id).unwrap();
    let corners = desc.hull.iter().flat_map(|b| {
        (0..8).map(|i| {
            let side = |bit: i32| if i & bit == 0 { -1.0 } else { 1.0 };
            b.centre_m + b.half_m * DVec3::new(side(1), side(2), side(4))
        })
    });
    corners
        .map(|c| ship.around.above_ground_m(state.pose.point_out(c)))
        .fold(f64::INFINITY, f64::min)
}

const SLOPES: [(&str, f64); 5] = [
    ("15", 0.268),
    ("30", 0.577),
    ("45", 1.0),
    ("60", 1.732),
    ("cliff", 1000.0),
];

/// How a ship came over the range or not.
#[derive(Debug, Clone, Copy)]
struct Crossing {
    /// Least clearance and the speed there.
    clear: f64,
    speed: f64,
    slowest: f64,
    changes: u32,
    /// How often a climb turned into a sink or back.
    reversals: u32,
    /// Metres past the foot, and whether the ship came over.
    past: f64,
    over: bool,
}

/// Flies at the limits towards a range `from_m` away until it lies behind.
fn crosses(
    name: &'static str,
    desc: ShipDesc,
    rise: f64,
    (height, from_m): (f64, f64),
    controls: Controls,
) -> Crossing {
    let (up, ahead) = valley();
    let pose = Turning::at(up, height, ahead);
    let bow = pose.dir_out(DVec3::NEG_Z);
    let mut ship = Flown::new(name, desc, pose, bow * 100.0);
    ship.around = Box::new(Range {
        start: up.normalize(),
        ahead: bow,
        from_m,
        rise,
    });
    let speed = ship.inside().limits.speed_m_s;
    ship.physics.place(ship.id, pose, bow * speed);
    let mut found = Crossing {
        clear: f64::INFINITY,
        speed: 0.0,
        slowest: f64::INFINITY,
        changes: 0,
        reversals: 0,
        past: 0.0,
        over: false,
    };
    let (mut mode, mut climbs) = (None, None);
    while ship.t < 200.0 && !found.over && found.clear > 0.0 {
        let now = ship.step(controls);
        let clear = clearance_m(&ship);
        if clear < found.clear {
            (found.clear, found.speed) = (clear, now.speed);
        }
        found.slowest = found.slowest.min(now.level);
        let fast = now.mode == FlightMode::Fast;
        found.changes += u32::from(mode.is_some_and(|m| m != fast));
        mode = Some(fast);
        // A height held while the ship slows down sways by about this much, which is no reversal.
        if now.climb.abs() > 6.0 {
            let up = now.climb > 0.0;
            found.reversals += u32::from(climbs.is_some_and(|c| c != up));
            climbs = Some(up);
        }
        let at = ship.state().pose.position_m.normalize();
        let along = RealField::atan2(at.dot(bow), at.dot(up.normalize()));
        found.past = along * Turning::GLOBE.radius_m - from_m;
        found.over = found.past > Range::HIGH_M / rise + 4000.0;
    }
    found
}

/// Prints and checks flights over all slopes from the given starts.
fn cross_all(
    ships: [(&'static str, ShipDesc); 2],
    starts: &[(f64, f64)],
    ways: &[(&str, Controls)],
    check: impl Fn(&Crossing) -> bool,
) {
    let mut bad = 0;
    for (name, desc) in ships {
        for (what, controls) in ways {
            for (slope, rise) in SLOPES {
                for start in starts {
                    let c = crosses(name, desc.clone(), rise, *start, *controls);
                    println!("{name} {what} {slope} from {start:?} m: {c:.0?}");
                    bad += u32::from(!check(&c));
                }
            }
        }
    }
    assert_eq!(bad, 0);
}

/// Boost held out of fast flight allows a speed at which the ship sinks like any other.
#[test]
fn a_fast_arrival_still_sinks_with_boost_held() {
    let (up, ahead) = valley();
    let pose = Turning::at(up, 1500.0, ahead);
    let bow = pose.dir_out(DVec3::NEG_Z);
    let mut ship = Flown::new("freighter", freighter(), pose, bow * 250.0);
    let boost = Controls {
        boost: true,
        ..keys(1.0, -1.0)
    };
    let low = ship.until(120.0, boost, |_, now| now.height < 250.0);
    let end = ship.until(30.0, boost, |_, now| now.height < 100.0);
    println!("250 to 100 m in {:.1} s", end.t - low.t);
    assert!(end.height < 100.0 && end.t - low.t < 15.0);
}

#[test]
fn a_range_ahead_is_flown_over() {
    let ahead = keys(1.0, 0.0);
    let turns = Controls { turn: 0.1, ..ahead };
    cross_all(
        ships(),
        &[
            (1300.0, 8000.0),
            (1500.0, 8000.0),
            (2500.0, 9000.0),
            (3050.0, 9000.0),
            (6000.0, 15_000.0),
        ],
        &[("ahead", ahead), ("turning", turns)],
        |c| {
            let steady = c.changes <= 1 && c.reversals <= 1;
            c.over && c.clear > 20.0 && c.slowest > 20.0 && steady
        },
    );
}

/// Down over a range the ship may touch the ground, but no faster than it lands.
#[test]
fn a_ship_sinks_gently_onto_a_range() {
    cross_all(
        ships(),
        &[(4000.0, 15_000.0), (7000.0, 10_000.0), (10_000.0, 20_000.0)],
        &[
            ("ahead and down", keys(1.0, -1.0)),
            ("down", keys(0.0, -1.0)),
        ],
        |c| {
            let lands = c.clear <= 5.0 && c.speed < 4.0;
            c.reversals <= 2 && (lands || c.over && c.clear > 5.0)
        },
    );
}

/// A key after a long time in an orbit finds the ship as it flies then, not as it did when it came
/// there: a quarter of a lap on, the way of then leads into the ground.
#[test]
fn keys_after_half_a_lap_go_on_from_there() {
    let boost = Controls {
        boost: true,
        ..keys(1.0, 0.0)
    };
    let starboard = Controls {
        starboard: 1.0,
        ..keys(0.0, 0.0)
    };
    let turn = Controls {
        turn: 1.0,
        ..keys(0.0, 0.0)
    };
    for (name, press, laps) in [
        ("up", keys(0.0, 1.0), 0.5),
        ("up", keys(0.0, 1.0), 1.0),
        ("down", keys(0.0, -1.0), 0.5),
        ("starboard", starboard, 0.5),
        ("turn", turn, 0.5),
        ("boost", boost, 0.5),
    ] {
        let mut ship = in_orbit("freighter", freighter(), valley());
        ship.until(laps * 1326.0, Controls::default(), |_, _| false);
        assert_eq!(ship.state().mode, FlightMode::Orbit);
        let before = ship.step(Controls::default());
        let (mut last, mut jump, mut slowest) = (before.accel, 0.0_f64, f64::INFINITY);
        let velocity = ship.state().velocity_m_s;
        ship.until(5.0, press, |_, now| {
            jump = jump.max((now.accel - last).length());
            last = now.accel;
            slowest = slowest.min(now.level);
            false
        });
        let turned = velocity
            .angle_between(ship.state().velocity_m_s)
            .to_degrees();
        println!(
            "@ {name} after {laps}: level {:.0}, least {slowest:.0} m/s, turned {turned:.1} degrees, \
             accel changes by {jump:.2}",
            before.level
        );
        assert!(slowest > 0.97 * before.level && jump < 1.0 && turned < 15.0);
    }
}

/// The nose goes down with the speed over the ground: a ship that stands still over it beside
/// another stays as it lies.
#[test]
fn an_orbit_that_stands_still_stays_level() {
    let globe = Turning::GLOBE;
    let radius = (globe.mu_m3_s2 / globe.spin_rad_s.length_squared()).cbrt();
    let pose = Turning::at(DVec3::X, radius - globe.radius_m, DVec3::NEG_Z);
    let mut ship = Flown::new("freighter", freighter(), pose, DVec3::ZERO);
    let now = ship.until(60.0, Controls::default(), |_, _| false);
    let tilt = now.tilt_deg;
    println!("@ stands still: {:?}, tilt {tilt:.2} degrees", now.mode);
    assert_eq!(now.mode, FlightMode::Orbit);
    assert!(tilt < 0.5);
}

/// What is left of a drift beside another ship is no way to go: the bow stays where it was until
/// the pilot turns it.
#[test]
fn a_key_beside_the_main_ship_keeps_the_bow() {
    let globe = Turning::GLOBE;
    let radius = (globe.mu_m3_s2 / globe.spin_rad_s.length_squared()).cbrt();
    let turn = Controls {
        turn: 1.0,
        ..keys(0.0, 0.0)
    };
    for (drift, waits_s) in [
        (DVec3::ZERO, 60.0),
        (DVec3::Z, 0.0),
        (DVec3::Z, 60.0),
        (DVec3::Y, 60.0),
        (DVec3::new(0.0, -0.05, 0.05), 5.0),
    ] {
        for (name, press) in [
            ("ahead", keys(1.0, 0.0)),
            ("up", keys(0.0, 1.0)),
            ("turn", turn),
        ] {
            let pose = Turning::at(DVec3::X, radius - globe.radius_m, DVec3::NEG_Z);
            let mut ship = Flown::new("freighter", freighter(), pose, drift);
            ship.until(waits_s.max(DT_S), Controls::default(), |_, _| false);
            let bow = |ship: &Flown| {
                let pose = ship.state().pose;
                let up = pose.position_m.normalize();
                let ahead = pose.dir_out(DVec3::NEG_Z);
                (ahead - up * ahead.dot(up)).normalize()
            };
            let before = bow(&ship);
            let starboard = before.cross(ship.state().pose.position_m.normalize());
            let (mut port, mut aside) = (0.0_f64, 0.0_f64);
            ship.until(5.0, press, |ship, _| {
                let off = bow(ship);
                let angle = off.dot(starboard).atan2(off.dot(before)).to_degrees();
                (port, aside) = (port.min(angle), aside.max(angle));
                false
            });
            println!("@ {name} {drift} after {waits_s} s: bow {port:.2} to {aside:.2} degrees");
            assert!(port > -0.5 && (press.turn > 0.0 || aside < 0.5));
            assert!(press.turn == 0.0 || aside > 1.0);
        }
    }
}

/// Beside the main ship nobody turns the hull but the pilot; round the planet it looks along its
/// way whatever way it lay.
#[test]
fn an_orbit_that_stands_still_keeps_the_heading() {
    let globe = Turning::GLOBE;
    let radius = (globe.mu_m3_s2 / globe.spin_rad_s.length_squared()).cbrt();
    for drift in [
        DVec3::ZERO,
        DVec3::new(0.0, 0.05, 0.05),
        DVec3::Y,
        DVec3::Z,
        DVec3::new(-0.7, 0.7, 0.0),
    ] {
        for (name, bow) in [
            ("north", DVec3::Y),
            ("east", DVec3::NEG_Z),
            ("west", DVec3::Z),
            ("north west", DVec3::new(0.0, 1.0, 1.0).normalize()),
        ] {
            let pose = Turning::at(DVec3::X, radius - globe.radius_m, bow);
            let mut ship = Flown::new("freighter", freighter(), pose, drift);
            let mut turned = 0.0_f64;
            let now = ship.until(60.0, Controls::default(), |ship, _| {
                let hull = ship.state().pose.orientation;
                let off = hull.angle_between(pose.orientation).to_degrees();
                turned = turned.max(off);
                false
            });
            println!(
                "@ {name}, drift {drift}: turned {turned:.2} degrees, {:?}",
                now.mode
            );
            assert!(turned < 1.0);
            assert_eq!(now.mode, FlightMode::Orbit);
        }
    }
    // Lower down it turns to its way, and slowly.
    let spin = globe.spin_rad_s.length();
    let pace = |r: f64| (globe.mu_m3_s2 / r).sqrt() - spin * r;
    let (mut low, mut high) = (globe.radius_m, radius);
    for _ in 0..60 {
        let middle = 0.5 * (low + high);
        if pace(middle) > 175.0 {
            low = middle;
        } else {
            high = middle;
        }
    }
    let pose = Turning::at(DVec3::X, low - globe.radius_m, DVec3::Y);
    let mut ship = Flown::new("freighter", freighter(), pose, DVec3::NEG_Z * 175.0);
    let mut spin = 0.0_f64;
    ship.until(120.0, Controls::default(), |ship, _| {
        spin = spin.max(ship.state().spin_rad_s.length());
        false
    });
    let state = ship.state();
    let bow = state.pose.dir_out(DVec3::NEG_Z);
    let up = state.pose.position_m.normalize();
    let off = (bow - up * bow.dot(up)).angle_between(state.velocity_m_s);
    println!(
        "@ at 175 m/s: {:.2} degrees off the way, turned at most {spin:.3} rad/s",
        off.to_degrees()
    );
    assert!(off.to_degrees() < 1.0 && spin < 0.1);
    // At 40 km, laid across its way at first.
    let (up, ahead) = valley();
    let pose = Turning::at(up, 40_000.0, ahead);
    let at = pose.position_m;
    let velocity = pose.dir_out(DVec3::NEG_Z) * (globe.mu_m3_s2 / at.length()).sqrt()
        - globe.spin_rad_s.cross(at);
    let aside = Turning::at(up, 40_000.0, pose.dir_out(DVec3::X));
    let mut ship = Flown::new("freighter", freighter(), aside, velocity);
    let mut off = 0.0_f64;
    ship.until(60.0, Controls::default(), |_, _| false);
    ship.until(1326.0, Controls::default(), |ship, _| {
        let state = ship.state();
        let at = state.pose.point_out(state.centre_of_mass_m);
        let up = at.normalize();
        let star = state.velocity_m_s + globe.spin_rad_s.cross(at);
        let level = |v: DVec3| (v - up * v.dot(up)).normalize();
        let bow = level(state.pose.dir_out(DVec3::NEG_Z));
        off = off.max(bow.angle_between(level(star)).to_degrees());
        false
    });
    println!("@ a lap at 40 km: the bow at most {off:.2} degrees off the way");
    assert!(off < 1.0);
}

/// What a key leaves of speed beside the main ship is taken back whichever way it goes, also
/// across the way of the orbit, and the hull stays as it lies.
#[test]
fn a_ship_let_go_beside_the_main_ship_stands() {
    let globe = Turning::GLOBE;
    let radius = (globe.mu_m3_s2 / globe.spin_rad_s.length_squared()).cbrt();
    for (name, drift) in [
        ("north", DVec3::Y),
        ("south", DVec3::NEG_Y),
        ("east", DVec3::NEG_Z),
        ("up", DVec3::X),
        ("east and up", 1.6 * (DVec3::NEG_Z + DVec3::X)),
        ("west and down", 1.6 * (DVec3::Z + DVec3::NEG_X)),
        ("north, faster", 12.0 * DVec3::Y),
    ] {
        for bow in [DVec3::NEG_Z, DVec3::Y] {
            let pose = Turning::at(DVec3::X, radius - globe.radius_m, bow);
            let mut ship = Flown::new("freighter", freighter(), pose, drift);
            let mut turned = 0.0_f64;
            let now = ship.until(60.0, Controls::default(), |ship, _| {
                let hull = ship.state().pose.orientation;
                turned = turned.max(hull.angle_between(pose.orientation).to_degrees());
                false
            });
            let state = ship.state();
            let main = (freighter().thrusters.iter().zip(&state.thrusters))
                .filter(|(t, _)| t.main)
                .fold(0.0_f64, |most, (_, now)| most.max(now.thrust));
            println!(
                "@ {name}, bow {bow}: {:.3} m/s, {:.1} m off, turned {turned:.2} degrees, thrust \
                 {main:.4}, {:?}",
                now.speed,
                state.pose.position_m.distance(pose.position_m),
                now.mode
            );
            assert!(now.speed < 0.05 && turned < 1.0 && main < 1.0e-3);
            assert_eq!(now.mode, FlightMode::Orbit);
        }
    }
}

/// What an orbit that boost leaves, or a turn in one, does: the pushes against the flight, the times
/// that the push along it changed its side, and the range of the speed over the last 20 s.
fn leaves_orbit(ship: &mut Flown, seconds: f64, keys: Controls) -> (f64, u32, [f64; 2], Moment) {
    let from_s = ship.t;
    let (mut back, mut turns, mut side) = (0.0_f64, 0, 0.0_f64);
    let mut last = [f64::INFINITY, 0.0_f64];
    let now = ship.until(seconds, keys, |s, now| {
        let up = s.state().pose.position_m.normalize();
        let level = s.state().velocity_m_s.reject_from_normalized(up);
        let along = now.accel.dot(level.normalize());
        back = back.max(-along);
        if along.abs() > 2.0 {
            turns += u32::from(side * along < 0.0);
            side = along;
        }
        if now.t > from_s + seconds - 20.0 {
            last = [last[0].min(now.speed), last[1].max(now.speed)];
        }
        false
    });
    println!(
        "@ {}: back by {back:.2} m/s2, {turns} turns of the push, {last:.0?} m/s, climb {:.1}, \
         {:.0} m up, star {:.0} of {:.0}",
        ship.name, now.climb, now.height, now.star, now.round
    );
    (back, turns, last, now)
}

/// Boost ends at the speed at which the engines still hold the height, and stays there.
#[test]
fn boost_out_of_an_orbit_settles() {
    let keys = Controls {
        ahead: 1.0,
        boost: true,
        ..Controls::default()
    };
    for (cargo_kg, half) in [(0.0, false), (12_000.0, false), (0.0, true)] {
        println!("@ {cargo_kg} kg aboard, one engine at half {half}");
        let mut ship = in_orbit("freighter", freighter(), valley());
        ship.physics.load(ship.id, 10_000.0, cargo_kg);
        if half {
            ship.physics.limit_thruster(ship.id, 0, 0.5);
        }
        let start_m = ship.state().height_m;
        let (_, turns, last, now) = leaves_orbit(&mut ship, 120.0, keys);
        assert_eq!(turns, 0);
        assert!(last[1] - last[0] < 5.0 && now.climb.abs() < 1.0, "{last:?}");
        assert!((now.height - start_m).abs() < 200.0);
        // The keys let go: one braking down to the orbit there (D94).
        let (_, turns, _, now) = leaves_orbit(&mut ship, 60.0, Controls::default());
        assert!(turns == 0 && (now.star - now.round).abs() < 5.0);
    }
}

/// Against the spin an orbit is far faster over the ground, and no less an orbit.
#[test]
fn a_turn_in_an_orbit_against_the_spin_brakes_nothing() {
    let mut desc = freighter();
    desc.handling.fast.as_mut().unwrap().accel_m_s2 = 10.0;
    let up = DVec3::X;
    let west = up.cross(Turning::GLOBE.spin_rad_s).normalize();
    for keys in [
        Controls {
            turn: 1.0,
            ..Controls::default()
        },
        Controls {
            ahead: 1.0,
            boost: true,
            ..Controls::default()
        },
    ] {
        let mut ship = in_orbit("ten west", desc.clone(), (up, west));
        let begin = ship.step(Controls::default());
        let (back, _, _, now) = leaves_orbit(&mut ship, 30.0, keys);
        println!("@ level {:.0} then {:.0}", begin.level, now.level);
        // The turn takes a little trim of the orbit.
        assert!(back < 3.0 && now.level > begin.level - 5.0);
    }
}
