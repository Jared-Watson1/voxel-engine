//! The flight computer flown by script.

use super::*;
use crate::{Controls, FlightMode, Swing};

/// A freighter of 38.4 t with a full tank: four engines on the shoulders that turn from 90
/// degrees ahead to 30 degrees back, eight small jets and four legs. Its origin is at the nose.
fn hauler() -> ShipDesc {
    let engine = |x: f64, z: f64| Thruster {
        position_m: DVec3::new(x, 3.9, z),
        direction: DVec3::Y,
        max_n: 185_000.0,
        response_s: 0.3,
        swing: Some(Swing {
            axis: DVec3::X,
            min_rad: -90.0_f64.to_radians(),
            max_rad: 30.0_f64.to_radians(),
            rate_rad_s: 1.0,
        }),
        main: true,
    };
    let jet = |x: f64, z: f64, direction: DVec3| Thruster {
        position_m: DVec3::new(x, 2.4, z),
        direction,
        max_n: 12_000.0,
        response_s: 0.05,
        swing: None,
        main: false,
    };
    let mut thrusters = Vec::new();
    for z in [4.0, 11.2] {
        thrusters.extend([engine(-4.2, z), engine(4.2, z)]);
    }
    for z in [0.8, 14.8] {
        for side in [-1.0, 1.0] {
            thrusters.push(jet(2.5 * side, z, DVec3::X * -side));
            thrusters.push(jet(2.5 * side, z, DVec3::Y));
        }
    }
    let legs = [(-2.4, 3.0), (2.4, 3.0), (-2.4, 12.4), (2.4, 12.4)].map(|(x, z)| Leg {
        hip_m: DVec3::new(x, 1.0, z),
        length_m: 1.5,
        travel_m: 0.35,
        spring_n_m: 6.28e5,
        damping_n_s_m: 9.3e4,
        foot_radius_m: 0.4,
        friction: 0.9,
        deploy_s: 2.0,
    });
    let body = |x: f64, y: f64, half: DVec3| ShipBox {
        centre_m: DVec3::new(x, y, 7.8),
        half_m: half,
    };
    let middle = DVec3::new(0.0, 2.4, 7.6);
    ShipDesc {
        dry_mass_kg: 28_400.0,
        centre_of_mass_m: middle,
        inertia_half_m: DVec3::new(3.0, 1.5, 7.5),
        hull: vec![
            body(0.0, 2.475, DVec3::new(2.6, 1.625, 7.8)),
            body(0.0, 3.9, DVec3::new(5.0, 0.6, 5.0)),
        ],
        thrusters,
        legs: legs.to_vec(),
        air: AirShape {
            drag_area_m2: DVec3::new(60.0, 80.0, 10.0),
            lift_area_m2: 20.0,
            centre_m: middle + DVec3::Z,
            spin_damping_n_m_s: 2.0e5,
        },
        floats: vec![body(0.0, 2.475, DVec3::new(2.6, 1.625, 7.8))],
        tank: Tank {
            capacity_kg: 10_000.0,
            centre_m: middle,
            burn_kg_n_s: 1.1e-5,
        },
        hold_m: DVec3::new(0.0, 2.6, 8.6),
        handling: Handling {
            cruise_m_s: 90.0,
            boost_m_s: 180.0,
            hover_m_s: 25.0,
            hover_below_m: 200.0,
            climb_m_s: 20.0,
            accel_m_s2: 5.0,
            turn_rad_s: 0.5,
            lean_rad: 0.5,
            hard_landing_m_s: 4.0,
        },
    }
}

/// A box of 2 t with four fixed engines, canted sideways in turns so that it can yaw.
fn little_box() -> ShipDesc {
    let hull = ShipBox {
        centre_m: DVec3::new(0.0, 1.5, 0.0),
        half_m: DVec3::new(2.5, 1.5, 3.0),
    };
    let mut desc = boxy();
    let cant = |side: f64| DVec3::new(side * 0.2_f64.sin(), 0.2_f64.cos(), 0.0);
    // Left ones push right and right ones left: two across from each other turn the box and
    // cancel in every other way.
    let corners = [
        (-2.0, -2.5, 1.0),
        (2.0, -2.5, -1.0),
        (-2.0, 2.5, 1.0),
        (2.0, 2.5, -1.0),
    ];
    desc.dry_mass_kg = 1900.0;
    desc.tank.capacity_kg = 100.0;
    desc.inertia_half_m = hull.half_m;
    desc.hull = vec![hull];
    desc.floats = vec![hull];
    desc.thrusters = corners
        .map(|(x, z, side)| Thruster {
            position_m: DVec3::new(x, 1.5, z),
            direction: cant(side),
            max_n: 10_000.0,
            response_s: 0.2,
            swing: None,
            main: true,
        })
        .to_vec();
    desc.legs = corners
        .map(|(x, z, _)| Leg {
            hip_m: DVec3::new(x, 0.5, z),
            length_m: 1.0,
            travel_m: 0.4,
            spring_n_m: 4.0e4,
            damping_n_s_m: 2.7e3,
            foot_radius_m: 0.3,
            friction: 0.9,
            deploy_s: 1.0,
        })
        .to_vec();
    desc.air = AirShape {
        drag_area_m2: DVec3::new(6.0, 10.0, 4.0),
        lift_area_m2: 0.0,
        centre_m: hull.centre_m,
        spin_damping_n_m_s: 5.0e3,
    };
    desc.handling = Handling {
        cruise_m_s: 40.0,
        boost_m_s: 60.0,
        hover_m_s: 15.0,
        hover_below_m: 100.0,
        climb_m_s: 8.0,
        accel_m_s2: 4.0,
        turn_rad_s: 0.6,
        lean_rad: 0.45,
        hard_landing_m_s: 4.0,
    };
    desc
}

/// The ship after a step, in the site's axes.
#[derive(Debug, Clone)]
struct Sample {
    t: f64,
    at: DVec3,
    velocity: DVec3,
    tilt_deg: f64,
    /// Of the nose to starboard of -Z.
    heading_deg: f64,
    felt: DVec3,
    mode: FlightMode,
    thrusts: Vec<f64>,
}

struct Pilot {
    physics: Physics,
    id: ShipId,
    site: Site,
    t: f64,
}

/// What happened while the controls stood still.
struct Track(Vec<Sample>);

impl Pilot {
    fn aboard(desc: ShipDesc, site: Site, start: Pose) -> Self {
        let mut physics = Physics::new();
        let id = physics.add_ship(desc, start);
        physics.controls_mut(id).unwrap().engines = true;
        Self {
            physics,
            id,
            site,
            t: 0.0,
        }
    }

    /// In the air at rest, once the ship has found its balance.
    fn hovering(desc: ShipDesc, site: Site, height_m: f64) -> Self {
        let mut pilot = Self::aboard(desc, site, site.above(height_m));
        pilot.fly(8.0, |_| {});
        pilot
    }

    fn state(&self) -> &ShipState {
        self.physics.ship(self.id).unwrap()
    }

    /// Flies with controls that `set` changes from released ones.
    fn fly(&mut self, seconds: f64, set: impl Fn(&mut Controls)) -> Track {
        self.fly_until(seconds, set, |_| false)
    }

    fn fly_until(
        &mut self,
        most_s: f64,
        set: impl Fn(&mut Controls),
        done: impl Fn(&ShipState) -> bool,
    ) -> Track {
        let gear_down = self.physics.controls_mut(self.id).unwrap().gear_down;
        let mut controls = Controls {
            engines: true,
            gear_down,
            ..Controls::default()
        };
        set(&mut controls);
        *self.physics.controls_mut(self.id).unwrap() = controls;
        let mut samples = Vec::new();
        for _ in 0..(most_s / DT_S).round() as usize {
            self.physics.step(DT_S, &self.site);
            self.t += DT_S;
            let state = self.physics.ship(self.id).unwrap();
            assert_finite(state);
            samples.push(self.sample(state));
            if done(state) {
                break;
            }
        }
        Track(samples)
    }

    fn sample(&self, state: &ShipState) -> Sample {
        let site = &self.site.pose;
        let nose = site.dir_in(state.pose.dir_out(DVec3::NEG_Z));
        let upright = state.pose.dir_out(DVec3::Y).dot(self.site.up());
        Sample {
            t: self.t,
            at: site.point_in(state.pose.point_out(state.centre_of_mass_m)),
            velocity: site.dir_in(state.velocity_m_s),
            tilt_deg: upright.clamp(-1.0, 1.0).acos().to_degrees(),
            heading_deg: nose.x.atan2(-nose.z).to_degrees(),
            felt: state.felt_m_s2,
            mode: state.mode,
            thrusts: state.thrusters.iter().map(|t| t.thrust).collect(),
        }
    }
}

impl Track {
    fn last(&self) -> &Sample {
        self.0.last().unwrap()
    }

    fn most(&self, what: impl Fn(&Sample) -> f64) -> f64 {
        self.0.iter().map(what).fold(f64::NEG_INFINITY, f64::max)
    }

    fn least(&self, what: impl Fn(&Sample) -> f64) -> f64 {
        -self.most(|s| -what(s))
    }

    fn seconds(&self) -> f64 {
        self.0.len() as f64 * DT_S
    }

    /// Greatest felt acceleration beside the weight, and jerk over a tenth of a second.
    fn ride(&self) -> (f64, f64) {
        let felt = self.most(|s| (s.felt - DVec3::Y * G).length());
        let jerk = self
            .0
            .windows(13)
            .map(|w| (w[12].felt - w[0].felt).length() / (12.0 * DT_S))
            .fold(0.0, f64::max);
        (felt, jerk)
    }

    fn report(&self, what: &str) {
        let (felt, jerk) = self.ride();
        println!(
            "| {what} | {:.1} s | tilt {:.1} | felt {felt:.2} | jerk {jerk:.1} |",
            self.seconds(),
            self.most(|s| s.tilt_deg),
        );
    }
}

fn level_speed(s: &Sample) -> f64 {
    s.velocity.with_y(0.0).length()
}

fn planet() -> Site {
    Site {
        density: 1.2,
        ..Site::planet()
    }
}

fn both() -> [(&'static str, ShipDesc); 2] {
    [("hauler", hauler()), ("box", little_box())]
}

#[test]
fn a_lift_off_ends_in_a_steady_hover() {
    for (name, desc) in both() {
        let site = planet();
        let mut pilot = Pilot::aboard(desc, site, site.above(0.5));
        site.lay(&mut pilot.physics, |_, _| 0.0);
        let parked = pilot.fly(4.0, |_| {});
        assert_eq!(parked.last().mode, FlightMode::Landed);
        assert!(pilot.state().asleep);
        let start = parked.last().at.y;
        let rise = pilot.fly(1.0, |c| c.up = 1.0);
        rise.report(&format!("{name}: space for 1 s"));
        let rise = pilot.fly(14.0, |_| {});
        rise.report(&format!("{name}: rise to 5 m"));
        assert_near("height reached, m", rise.last().at.y - start, 5.0, 0.3);
        let over = rise.most(|s| s.at.y) - rise.last().at.y;
        println!("overshoot {over:.3} m");
        let hover = pilot.fly(30.0, |_| {});
        hover.report(&format!("{name}: hover"));
        let first = &hover.0[0];
        let off = hover.most(|s| (s.at - first.at).length());
        let turned = hover.most(|s| (s.heading_deg - first.heading_deg).abs());
        println!(
            "{name}: off {off:.4} m, tilt {:.3}, turned {turned:.3} degrees",
            hover.most(|s| s.tilt_deg)
        );
        assert!(off < 0.2 && turned < 0.5 && hover.most(|s| s.tilt_deg) < 0.5);
        // How often a thrust turns from rising to falling or back, by more than a hundredth of
        // a percent.
        for i in 0..first.thrusts.len() {
            let mut turns = 0;
            let (mut low, mut high, mut rising) = (first.thrusts[i], first.thrusts[i], None);
            for s in &hover.0 {
                let now = s.thrusts[i];
                (low, high) = (low.min(now), high.max(now));
                if now < high - 1.0e-4 && rising != Some(false) {
                    (rising, low, turns) = (Some(false), now, turns + 1);
                } else if now > low + 1.0e-4 && rising != Some(true) {
                    (rising, high, turns) = (Some(true), now, turns + 1);
                }
            }
            let span = hover.most(|s| s.thrusts[i]) - hover.least(|s| s.thrusts[i]);
            println!("{name}: thruster {i} turns {turns} times in 30 s, within {span:.6}");
            assert!(turns < 120);
        }
    }
}

#[test]
fn a_dash_ends_without_a_swing_back() {
    for (name, desc) in both() {
        let cruise = desc.handling.cruise_m_s;
        let mut pilot = Pilot::hovering(desc, planet(), 400.0);
        let dash = pilot.fly_until(
            60.0,
            |c| c.ahead = 1.0,
            |s| s.velocity_m_s.length() > 0.99 * cruise,
        );
        dash.report(&format!("{name}: to {cruise} m/s"));
        assert!(dash.seconds() < 40.0);
        let hold = pilot.fly(10.0, |_| {});
        hold.report(&format!("{name}: cruise released"));
        assert_near("speed held, m/s", level_speed(hold.last()), cruise, 2.0);
        assert_near("height held, m", hold.last().at.y, dash.0[0].at.y, 1.0);
        let from = hold.last().at;
        let stop = pilot.fly_until(60.0, |c| c.ahead = -1.0, |s| s.velocity_m_s.length() < 1.0);
        let end = pilot.fly(15.0, |_| {});
        stop.report(&format!("{name}: stop"));
        end.report(&format!("{name}: stand"));
        let way = (stop.last().at - from).length();
        let far = stop
            .0
            .iter()
            .chain(&end.0)
            .map(|s| from.z - s.at.z)
            .fold(0.0, f64::max);
        let back = far - (from.z - end.last().at.z);
        println!(
            "{name}: stopped in {way:.0} m, swing back {back:.2} m, speed at last {:.3}",
            level_speed(end.last())
        );
        assert!(way < 1200.0 && back < 5.0);
        assert!(level_speed(end.last()) < 0.1);
    }
}

#[test]
fn a_turn_keeps_the_height() {
    // The turn ends with the key let go early by the angle it takes to run out.
    for (name, desc, speed, height, early) in [
        ("hauler", hauler(), 25.0, 100.0, 8.0),
        ("hauler", hauler(), 90.0, 400.0, 3.0),
        ("box", little_box(), 0.0, 50.0, 34.0),
        ("box", little_box(), 15.0, 50.0, 10.0),
    ] {
        let mut pilot = Pilot::hovering(desc, planet(), height);
        let on = if speed > 0.0 { 1.0 } else { 0.0 };
        pilot.fly(35.0, |c| c.ahead = on);
        let ahead = if speed > 80.0 { 0.0 } else { on };
        let before = pilot.fly(5.0, |c| c.ahead = ahead).last().clone();
        assert_near(
            "speed before the turn, m/s",
            level_speed(&before),
            speed,
            1.5,
        );
        let nose = pilot.site.pose.orientation;
        let turn = pilot.fly_until(
            60.0,
            |c| {
                c.ahead = ahead;
                c.turn = 1.0;
            },
            |s| {
                let nose = nose.inverse() * s.pose.dir_out(DVec3::NEG_Z);
                nose.x.atan2(-nose.z).to_degrees() > 90.0 - early
            },
        );
        turn.report(&format!("{name}: 90 degrees at {speed} m/s"));
        let after = pilot.fly(8.0, |c| c.ahead = ahead);
        after.report(&format!("{name}: out of the turn"));
        let low = turn.least(|s| s.at.y).min(after.least(|s| s.at.y));
        let high = turn.most(|s| s.at.y).max(after.most(|s| s.at.y));
        println!(
            "{name}: height {:.2} to {:.2} m, heading {:.1}, speed {:.2}",
            low - before.at.y,
            high - before.at.y,
            after.last().heading_deg,
            level_speed(after.last())
        );
        assert!(before.at.y - low < 2.0 && high - before.at.y < 2.0);
        assert!((after.last().heading_deg - 90.0).abs() < 5.0);
        let still = pilot.fly(3.0, |c| c.ahead = ahead);
        let drift = still.last().heading_deg - after.last().heading_deg;
        assert_near("heading held, degrees", drift, 0.0, 0.5);
        assert_near(
            "speed after the turn, m/s",
            level_speed(still.last()),
            speed,
            1.5,
        );
    }
}

/// Descends with C held from `height_m` over the ground given, which the ship is told as `told`,
/// until it sleeps, and returns the pilot and the way down.
fn land(
    name: &str,
    desc: ShipDesc,
    site: Site,
    ground: impl Fn(f64, f64) -> f64,
    height_m: f64,
    cargo_kg: f64,
) -> (Pilot, Track) {
    let mut pilot = Pilot::aboard(desc, site, site.above(height_m));
    site.lay(&mut pilot.physics, ground);
    let fuel = pilot.state().fuel_kg;
    pilot.physics.load(pilot.id, fuel, cargo_kg);
    pilot.fly(6.0, |_| {});
    let down = pilot.fly_until(120.0, |c| c.up = -1.0, |s| s.touchdowns > 0);
    down.report(&format!("{name}: down from {height_m} m"));
    let rest = pilot.fly_until(20.0, |c| c.up = -1.0, |s| s.asleep);
    rest.report(&format!("{name}: settle"));
    let state = pilot.state();
    println!(
        "{name}: touch {:.3} m/s, asleep after {:.1} s {}, tilt {:.2}, mode {:?}",
        state.touchdown_m_s,
        rest.seconds(),
        state.asleep,
        rest.last().tilt_deg,
        state.mode
    );
    assert!(state.asleep && rest.seconds() < 10.0, "{state:?}");
    assert_eq!(state.mode, FlightMode::Landed);
    assert!(state.touchdown_m_s < 1.2);
    assert_eq!(state.touchdowns, 1);
    (pilot, down)
}

#[test]
fn a_held_descent_lands_softly() {
    for (name, desc) in both() {
        // 10 degrees up to the nose, and across.
        let slope = 10.0_f64.to_radians().tan();
        land(name, desc.clone(), planet(), |_, _| 0.0, 60.0, 0.0);
        land(name, desc.clone(), planet(), |_, z| -slope * z, 30.0, 0.0);
        land(name, desc.clone(), planet(), |x, _| slope * x, 30.0, 0.0);
        // The ground the ship is told of is wrong by more than a metre either way.
        for told in [(|_, _| 1.5) as fn(f64, f64) -> f64, |_, _| -1.5] {
            let site = Site { told, ..planet() };
            land(name, desc.clone(), site, |_, _| 0.0, 60.0, 0.0);
        }
    }
    land(
        "full hauler",
        hauler(),
        planet(),
        |_, _| 0.0,
        60.0,
        12_000.0,
    );
}

#[test]
fn it_lands_on_water_and_lifts_off_again() {
    for (name, desc) in both() {
        let site = Site {
            water_m: Some(0.0),
            told: |_, _| -30.0,
            ..planet()
        };
        let mut pilot = Pilot::aboard(desc, site, site.above(40.0));
        pilot.fly(6.0, |_| {});
        let down = pilot.fly_until(60.0, |c| c.up = -1.0, |s| s.asleep);
        down.report(&format!("{name}: down to the water, to sleep"));
        let state = pilot.state();
        println!(
            "{name}: touch {:.3} m/s, afloat {:.3}",
            state.touchdown_m_s, state.afloat
        );
        assert!(state.asleep && state.afloat > 0.01 && state.touchdown_m_s < 1.2);
        assert_eq!(state.mode, FlightMode::Landed);
        let low = down.last().at.y;
        pilot.fly(1.0, |c| c.up = 1.0);
        let up = pilot.fly(15.0, |_| {});
        up.report(&format!("{name}: up from the water"));
        assert_near(
            "height over the water line, m",
            up.last().at.y - low,
            5.0,
            0.4,
        );
    }
}

#[test]
fn a_full_ship_hovers_and_keeps_its_height_in_a_dash() {
    let mut pilot = Pilot::aboard(hauler(), planet(), planet().above(100.0));
    pilot.physics.load(pilot.id, 10_000.0, 12_000.0);
    assert_eq!(pilot.state().mass_kg, 50_400.0);
    let before = pilot.fly(8.0, |_| {}).last().at.y;
    let dash = pilot.fly(15.0, |c| c.ahead = 1.0);
    dash.report("full hauler: 15 s ahead");
    let stop = pilot.fly(20.0, |_| {});
    stop.report("full hauler: stop");
    for track in [&dash, &stop] {
        assert!(track.most(|s| (s.at.y - before).abs()) < 1.0);
    }
    assert!(level_speed(dash.last()) > 20.0 && level_speed(stop.last()) < 0.1);
}

#[test]
fn a_weak_engine_does_not_flip_it() {
    for (name, desc) in both() {
        let mut pilot = Pilot::hovering(desc, planet(), 100.0);
        let before = pilot.fly(0.1, |_| {}).last().at;
        pilot.physics.limit_thruster(pilot.id, 1, 0.5);
        let after = pilot.fly(15.0, |_| {});
        after.report(&format!("{name}: engine 1 falls to half"));
        let off = after.most(|s| (s.at - before).length());
        println!(
            "{name}: off {off:.2} m, at last {:.2} m",
            (after.last().at - before).length()
        );
        assert!(after.most(|s| s.tilt_deg) < 10.0 && off < 3.0);
        let turn = pilot.fly(10.0, |c| {
            c.ahead = 1.0;
            c.turn = 1.0;
        });
        turn.report(&format!("{name}: and flies a turn with it"));
        assert!(turn.most(|s| s.tilt_deg) < 35.0);
        assert!(turn.most(|s| (s.at.y - before.y).abs()) < 5.0);
    }
}

#[test]
fn a_push_is_taken_back_without_a_key() {
    for (name, desc) in both() {
        let mut pilot = Pilot::hovering(desc, planet(), 60.0);
        let before = pilot.fly(0.1, |_| {}).last().clone();
        let mass = pilot.state().mass_kg;
        let centre = pilot.state().centre_of_mass_m;
        let at = (pilot.state().pose).point_out(centre + DVec3::new(0.0, 0.3, 0.5));
        let push = pilot.site.pose.dir_out(DVec3::new(8.0, -3.0, 2.0)) * mass;
        pilot.physics.push(pilot.id, push, at);
        let after = pilot.fly(25.0, |_| {});
        after.report(&format!("{name}: pushed at 8.8 m/s"));
        let last = after.last();
        println!(
            "{name}: comes to rest {:.1} m away, {:.2} m lower at most, speed {:.4}",
            (last.at - before.at).length(),
            before.at.y - after.least(|s| s.at.y),
            last.velocity.length()
        );
        assert!(last.velocity.length() < 0.05 && last.tilt_deg < 0.5);
    }
}

#[test]
fn a_slope_ahead_is_climbed_or_kept_away_from() {
    // 40 degrees from 1,500 m ahead on, and a wall of 70 degrees.
    let cases: [(&str, fn(f64, f64) -> f64); 2] = [
        ("40 degrees", |_, z| 0.8391 * (-z - 1500.0).max(0.0)),
        ("70 degrees", |_, z| 2.7475 * (-z - 1500.0).max(0.0)),
    ];
    for (name, desc, height) in [
        ("hauler", hauler(), 230.0),
        ("hauler", hauler(), 30.0),
        ("box", little_box(), 60.0),
    ] {
        for (slope, told) in cases {
            let site = Site { told, ..planet() };
            let mut pilot = Pilot::hovering(desc.clone(), site, height);
            // Starts at full speed.
            let speed = if height > 200.0 {
                90.0
            } else {
                25.0_f64.min(desc.handling.hover_m_s)
            };
            let state = pilot.state().clone();
            let ahead = site.pose.dir_out(DVec3::NEG_Z);
            let pose = state.pose;
            pilot.physics.place(pilot.id, pose, ahead * speed);
            pilot.fly(2.0, |c| c.ahead = 1.0);
            let way = pilot.fly(150.0, |c| c.ahead = 1.0);
            way.report(&format!("{name}: {speed} m/s at a slope of {slope}"));
            // The hull within its half diagonal of the ground, beside the slope.
            let clear = way.least(|s| s.at.y - told(s.at.x, s.at.z));
            let last = way.last();
            println!(
                "{name}: clear by {clear:.1} m, at last {:.0} m ahead, {:.0} m up, {:.1} m/s",
                -last.at.z,
                last.at.y,
                last.velocity.length()
            );
            assert!(clear > 3.0);
            assert_eq!(pilot.state().touchdowns, 0);
        }
    }
}
