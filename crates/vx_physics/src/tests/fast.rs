//! The fast law flown by script round a planet that turns.

use super::pilot::{hauler, little_box};
use super::*;
use crate::world::Inside;
use crate::{Controls, FastFlight, FlightMode};

/// The hauler of the game with the thrust and burn of D96 and the reserve of D97.
fn freighter() -> ShipDesc {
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
        engine.max_n = 450_000.0;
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
        burn_kg_n_s: 5.27e-6,
        reserve_thrust: 0.3,
    };
    desc.handling.accel_m_s2 = 6.5;
    desc.handling.lean_rad = 0.6;
    desc.handling.fast = Some(FastFlight {
        accel_m_s2: 40.0,
        top_m_s: 6000.0,
    });
    desc
}

/// The box of 2 t with engines that only push up, strong enough for an orbit.
fn courier() -> ShipDesc {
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

fn ships() -> [(&'static str, ShipDesc); 2] {
    [("freighter", freighter()), ("courier", courier())]
}

/// Over latitude 34, where the bow goes to the north east.
fn valley() -> (DVec3, DVec3) {
    (DVec3::new(0.829, 0.559, 0.0), DVec3::new(-0.3, 0.6, -0.8))
}

struct Flown {
    physics: Physics,
    id: ShipId,
    t: f64,
    name: &'static str,
}

#[derive(Debug, Clone, Copy)]
struct Moment {
    t: f64,
    height: f64,
    climb: f64,
    /// Along the ground, and the whole speed over it.
    level: f64,
    speed: f64,
    /// Against the stars, along the horizon, and what an orbit here has.
    star: f64,
    round: f64,
    accel: DVec3,
    /// Of the ship's up from the planet's.
    tilt_deg: f64,
    mode: FlightMode,
}

impl Flown {
    fn new(name: &'static str, desc: ShipDesc, pose: Pose, velocity: DVec3) -> Self {
        let mut physics = Physics::new();
        let id = physics.add_ship(desc, pose);
        physics.place(id, pose, velocity);
        physics.controls_mut(id).unwrap().gear_down = false;
        Self {
            physics,
            id,
            t: 0.0,
            name,
        }
    }

    fn state(&self) -> &ShipState {
        self.physics.ship(self.id).unwrap()
    }

    fn inside(&self) -> Inside {
        self.physics.inside(self.id, &Turning).unwrap()
    }

    fn step(&mut self, controls: Controls) -> Moment {
        let gear_down = self.physics.controls_mut(self.id).unwrap().gear_down;
        *self.physics.controls_mut(self.id).unwrap() = Controls {
            engines: true,
            gear_down,
            ..controls
        };
        let before = self.state().velocity_m_s;
        self.physics.step(DT_S, &Turning);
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
    fn until(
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

    fn print(&self, now: &Moment) {
        let inside = self.inside();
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

fn keys(ahead: f64, up: f64) -> Controls {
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
            assert_near(
                "height after the stop, m",
                settled.height,
                stop.height,
                150.0,
            );
            let mut off = 0.0_f64;
            ship.until(20.0, Controls::default(), |_, now| {
                off = off.max((now.height - settled.height).abs());
                false
            });
            println!("{name}: height held within {off:.2} m");
            assert!(off < 20.0);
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

/// A ship in an orbit 40 km up that goes north east over the valley.
fn in_orbit(name: &'static str, desc: ShipDesc) -> Flown {
    let (up, ahead) = valley();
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

#[test]
fn an_orbit_left_alone_comes_back() {
    let globe = Turning::GLOBE;
    // Place and velocity against the stars at a time of the turning.
    let star = |state: &ShipState, t: f64| {
        let turn = DQuat::from_rotation_y(globe.spin_rad_s.y * t);
        let at = state.pose.point_out(state.centre_of_mass_m);
        let v = state.velocity_m_s + globe.spin_rad_s.cross(at);
        (turn * at, turn * v)
    };
    let energy = |(at, v): (DVec3, DVec3)| 0.5 * v.length_squared() - globe.mu_m3_s2 / at.length();
    let lap = || {
        let mut ship = in_orbit("freighter", freighter());
        let (t0, first, fuel) = (ship.t, star(ship.state(), ship.t), ship.state().fuel_kg);
        let lap_s = std::f64::consts::TAU * (first.0.length().powi(3) / globe.mu_m3_s2).sqrt();
        let height = first.0.length();
        let mut off = 0.0_f64;
        while ship.t < t0 + lap_s {
            let now = ship.step(Controls::default());
            assert_eq!(now.mode, FlightMode::Orbit);
            off = off.max((now.height + globe.radius_m - height).abs());
        }
        let last = star(ship.state(), ship.t);
        println!(
            "after {lap_s:.0} s: height within {off:.1} m, {:.1} m from the start, energy {:.2e}",
            (last.0 - first.0).length(),
            energy(last) / energy(first) - 1.0
        );
        assert!(off < 200.0);
        assert!((energy(last) / energy(first) - 1.0).abs() < 1.0e-4);
        assert!((last.0 - first.0).length() < 1000.0);
        assert_eq!(ship.state().fuel_kg, fuel);
        ship.state().clone()
    };
    assert_eq!(lap(), lap());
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
                println!("{name}: {climbs}: {changes} changes, jerk {jerk:.2} m/s3");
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
    assert!(
        state.touchdown_m_s
            < 0.5
                * ship
                    .physics
                    .desc(ship.id)
                    .unwrap()
                    .handling
                    .hard_landing_m_s
    );
    assert!(!state.hull_on_ground);
}

#[test]
fn back_down_by_hand() {
    for (name, desc) in ships() {
        let mut ship = in_orbit(name, desc);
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
    let pose = Turning::at(up, 30.0, ahead);
    let mut ship = Flown::new("freighter", freighter(), pose, DVec3::ZERO);
    ship.physics.limit_thruster(ship.id, 0, 0.5);
    let mut off = 0.0_f64;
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
    let end = ship.until(180.0, keys(1.0, 0.0), |_, now| {
        now.mode == FlightMode::Orbit
    });
    println!(
        "off by {:.2} degrees, orbit after {:.1} s",
        off.to_degrees(),
        end.t
    );
    assert!(off.to_degrees() < 5.0);
    assert_eq!(end.mode, FlightMode::Orbit);
}

#[test]
fn only_boost_goes_past_the_orbit() {
    let mut ship = in_orbit("freighter", freighter());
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
