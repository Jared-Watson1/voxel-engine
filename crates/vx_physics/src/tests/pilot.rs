//! Two ships and a pilot that flies them by script, for the tests of the flight computer.

use super::*;
use crate::{Controls, FlightMode, Swing};

/// A freighter of 38.4 t with a full tank: four engines on the shoulders that turn from 90
/// degrees ahead to 30 degrees back, or 90 for a pilot who steers by a direction, eight small jets and four legs. Its origin is at the nose.
pub fn hauler() -> ShipDesc {
    let engine = |x: f64, z: f64| Thruster {
        position_m: DVec3::new(x, 3.9, z),
        direction: DVec3::Y,
        max_n: 185_000.0,
        response_s: 0.3,
        swing: Some(Swing {
            axis: DVec3::X,
            min_rad: -90.0_f64.to_radians(),
            max_rad: 30.0_f64.to_radians(),
            steered_max_rad: Some(90.0_f64.to_radians()),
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
            reserve_thrust: 0.0,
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
            fast: None,
            by_hand: Default::default(),
        },
    }
}

/// A box of 2 t with four fixed engines, canted sideways in turns so that it can yaw.
pub fn little_box() -> ShipDesc {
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
        fast: None,
        by_hand: Default::default(),
    };
    desc
}

/// The ship after a step, in the site's axes.
#[derive(Debug, Clone)]
pub struct Sample {
    pub t: f64,
    pub at: DVec3,
    pub velocity: DVec3,
    pub tilt_deg: f64,
    /// Of the nose to starboard of -Z.
    pub heading_deg: f64,
    pub felt: DVec3,
    pub mode: FlightMode,
    pub thrusts: Vec<f64>,
}

pub struct Pilot {
    pub physics: Physics,
    pub id: ShipId,
    pub site: Site,
    t: f64,
}

/// What happened while the controls stood still.
pub struct Track(pub Vec<Sample>);

impl Pilot {
    pub fn aboard(desc: ShipDesc, site: Site, start: Pose) -> Self {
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
    pub fn hovering(desc: ShipDesc, site: Site, height_m: f64) -> Self {
        let mut pilot = Self::aboard(desc, site, site.above(height_m));
        pilot.fly(8.0, |_| {});
        pilot
    }

    pub fn state(&self) -> &ShipState {
        self.physics.ship(self.id).unwrap()
    }

    /// Flies with controls that `set` changes from released ones.
    pub fn fly(&mut self, seconds: f64, set: impl Fn(&mut Controls)) -> Track {
        self.fly_until(seconds, set, |_| false)
    }

    pub fn fly_until(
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
    pub fn last(&self) -> &Sample {
        self.0.last().unwrap()
    }

    pub fn most(&self, what: impl Fn(&Sample) -> f64) -> f64 {
        self.0.iter().map(what).fold(f64::NEG_INFINITY, f64::max)
    }

    pub fn least(&self, what: impl Fn(&Sample) -> f64) -> f64 {
        -self.most(|s| -what(s))
    }

    pub fn seconds(&self) -> f64 {
        self.0.len() as f64 * DT_S
    }

    /// Greatest felt acceleration beside the weight, and jerk over a tenth of a second.
    pub fn ride(&self) -> (f64, f64) {
        let felt = self.most(|s| (s.felt - DVec3::Y * G).length());
        let jerk = self
            .0
            .windows(13)
            .map(|w| (w[12].felt - w[0].felt).length() / (12.0 * DT_S))
            .fold(0.0, f64::max);
        (felt, jerk)
    }

    pub fn report(&self, what: &str) {
        let (felt, jerk) = self.ride();
        println!(
            "| {what} | {:.1} s | tilt {:.1} | felt {felt:.2} | jerk {jerk:.1} |",
            self.seconds(),
            self.most(|s| s.tilt_deg),
        );
    }
}

pub fn level_speed(s: &Sample) -> f64 {
    s.velocity.with_y(0.0).length()
}

pub fn planet() -> Site {
    Site {
        density: 1.2,
        ..Site::planet()
    }
}

pub fn both() -> [(&'static str, ShipDesc); 2] {
    [("hauler", hauler()), ("box", little_box())]
}
