//! The scripts of `--fly-test`: a flight by the controls, then one by courses.

use glam::DVec3;
use vx_core::Pose;
use vx_engine::ship::CourseOver;
use vx_engine::ship::physics::{Controls, Course, ShipState};

/// The way along, which the script flies, and the height it climbs to.
const ALONG_M: f64 = 200.0;
const CLIMB_M: f64 = 30.0;
/// Where the script lets go of the forward key: the ship runs out in about this much more.
const BRAKE_FROM_M: f64 = 61.0;
/// A flight that takes longer than this is given up.
const LIMIT_S: f64 = 240.0;
/// The orbit that the ship flies to by itself, how long it stays there, and the time after which
/// the way there or back is given up. The land counts as 9.1 km high on a planet this small, and
/// just above that the box finds no orbit.
const ORBIT_M: f64 = 20_000.0;
const STAY_S: f64 = 5.0;
const COURSE_LIMIT_S: f64 = 600.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Lift,
    Along,
    Brake,
    Down,
    Landed,
    GivenUp,
}

/// Up to 30 m, 200 m along, down: what `--fly-test` flies, by the controls a pilot has.
#[derive(Debug, Clone)]
pub struct Script {
    phase: Phase,
    from: DVec3,
    touchdowns: u32,
    flown_s: f64,
    pub highest_m: f64,
    pub along_m: f64,
    pub touchdown_m_s: f64,
}

impl Script {
    pub fn new() -> Self {
        Self {
            phase: Phase::Lift,
            from: DVec3::ZERO,
            touchdowns: u32::MAX,
            flown_s: 0.0,
            highest_m: 0.0,
            along_m: 0.0,
            touchdown_m_s: 0.0,
        }
    }

    pub fn landed(&self) -> bool {
        self.phase == Phase::Landed
    }

    /// One fixed step. `height_m` is the soles' height over the ground and `up` the direction
    /// away from the planet. Returns whether the flight is over, landed or given up.
    pub fn step(
        &mut self,
        state: &ShipState,
        (height_m, up): (f64, DVec3),
        dt_s: f64,
        c: &mut Controls,
    ) -> bool {
        if self.touchdowns == u32::MAX {
            (self.from, self.touchdowns) = (state.pose.position_m, state.touchdowns);
        }
        self.flown_s += dt_s;
        self.highest_m = self.highest_m.max(height_m);
        let way = state.pose.position_m - self.from;
        let level_m = way - up * way.dot(up);
        self.along_m = level_m.length();
        let level_speed = (state.velocity_m_s - up * state.velocity_m_s.dot(up)).length();
        match self.phase {
            Phase::Lift => {
                (c.engines, c.up) = (true, 1.0);
                if height_m >= CLIMB_M {
                    self.phase = Phase::Along;
                }
            }
            Phase::Along => {
                (c.up, c.ahead) = (0.0, 1.0);
                if self.along_m >= ALONG_M - BRAKE_FROM_M {
                    self.phase = Phase::Brake;
                }
            }
            Phase::Brake => {
                c.ahead = -1.0;
                if level_speed < 1.0 {
                    (c.ahead, self.phase) = (0.0, Phase::Down);
                }
            }
            Phase::Down => {
                c.up = -1.0;
                if state.touchdowns > self.touchdowns && state.asleep {
                    (c.up, c.engines) = (0.0, false);
                    self.touchdown_m_s = state.touchdown_m_s;
                    self.phase = Phase::Landed;
                }
            }
            Phase::Landed | Phase::GivenUp => {}
        }
        if self.flown_s > LIMIT_S && self.phase != Phase::Landed {
            (self.phase, c.engines) = (Phase::GivenUp, false);
        }
        matches!(self.phase, Phase::Landed | Phase::GivenUp)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Leg {
    Start,
    Up,
    Stay,
    Down,
    Over,
}

/// To orbit and back to where the ship stands, by courses.
#[derive(Debug, Clone)]
pub struct RoundTrip {
    leg: Leg,
    leg_s: f64,
    home: Pose,
    /// Seconds that the ways up and down took, once the ship arrived.
    pub up_s: Option<f64>,
    pub down_s: Option<f64>,
    pub highest_m: f64,
    /// From where the ship stood to where it stands.
    pub off_m: f64,
}

impl RoundTrip {
    pub fn new(home: Pose) -> Self {
        Self {
            leg: Leg::Start,
            leg_s: 0.0,
            home,
            up_s: None,
            down_s: None,
            highest_m: 0.0,
            off_m: 0.0,
        }
    }

    pub fn is_over(&self) -> bool {
        self.leg == Leg::Over
    }

    /// One fixed step. `over` is how the last course ended, `None` while the ship is on one.
    /// Returns the course to set now.
    pub fn step(
        &mut self,
        over: Option<CourseOver>,
        state: &ShipState,
        dt_s: f64,
    ) -> Option<Course> {
        self.leg_s += dt_s;
        let from = self.home.position_m;
        let height_m = state.pose.position_m.length() - from.length();
        self.highest_m = self.highest_m.max(height_m);
        self.off_m = state.pose.position_m.distance(from);
        let has_arrived = over == Some(CourseOver::Arrived);
        let (next, course) = match self.leg {
            Leg::Start => {
                let height_m = ORBIT_M;
                (Leg::Up, Some(Course::Orbit { height_m }))
            }
            Leg::Up if has_arrived => {
                self.up_s = Some(self.leg_s);
                (Leg::Stay, None)
            }
            Leg::Stay if self.leg_s >= STAY_S => {
                let ahead = self.home.dir_out(DVec3::NEG_Z);
                (Leg::Down, Some(Course::Land { at_m: from, ahead }))
            }
            Leg::Down if has_arrived => {
                self.down_s = Some(self.leg_s);
                (Leg::Over, None)
            }
            Leg::Up | Leg::Down if over.is_some() || self.leg_s > COURSE_LIMIT_S => {
                (Leg::Over, None)
            }
            _ => return None,
        };
        (self.leg, self.leg_s) = (next, 0.0);
        course
    }
}

#[cfg(test)]
mod tests {
    use glam::{DQuat, Vec3};
    use vx_engine::ship::physics::{Globe, Ground, GroundKey, Physics, ShipId, Surroundings};

    use super::*;
    use crate::ship::model;

    const DT_S: f64 = 1.0 / 120.0;
    /// The soles under the origin.
    fn sole_m() -> f64 {
        -model().soles_y_m()
    }

    /// Flat ground at y = 0 under the normal gravity and sea level air.
    struct Flat;

    impl Surroundings for Flat {
        fn gravity_m_s2(&self, _: DVec3, _: DVec3) -> DVec3 {
            DVec3::new(0.0, -9.81, 0.0)
        }

        fn air_density_kg_m3(&self, _: DVec3) -> f64 {
            1.2
        }

        fn above_water_m(&self, _: DVec3) -> Option<f64> {
            None
        }

        fn above_ground_m(&self, p_m: DVec3) -> f64 {
            p_m.y
        }
    }

    /// The box half a metre over flat ground, at rest on its legs.
    fn on_the_ground() -> (Physics, ShipId) {
        let mut physics = Physics::new();
        // 10 x 10 patches of 100 m, wound counterclockwise seen from above.
        for i in 0..100 {
            let (x0, z0) = (f64::from(i % 10 - 5) * 100.0, f64::from(i / 10 - 5) * 100.0);
            let vertex = |k: u32| Vec3::new((k % 2) as f32 * 100.0, 0.0, (k / 2) as f32 * 100.0);
            let vertices: Vec<Vec3> = (0..4).map(vertex).collect();
            let ground = Ground::build(DVec3::new(x0, 0.0, z0), &vertices, &[[0, 2, 1], [1, 2, 3]]);
            physics.set_ground(GroundKey([i, 0, 0, 0]), ground);
        }
        let pose = Pose::body_fixed(DVec3::new(0.0, sole_m() + 0.5, 0.0), DQuat::IDENTITY);
        let id = physics.add_ship(model().physics, pose);
        for _ in 0..(10.0 / DT_S) as usize {
            physics.step(DT_S, &Flat);
        }
        assert!(physics.ship(id).unwrap().asleep, "{:?}", physics.ship(id));
        (physics, id)
    }

    fn heading_deg(state: &ShipState) -> f64 {
        let nose = state.pose.dir_out(DVec3::NEG_Z);
        nose.x.atan2(-nose.z).to_degrees()
    }

    #[test]
    fn the_script_flies_up_along_and_down() {
        let (mut physics, id) = on_the_ground();
        let mut script = Script::new();
        for _ in 0..(LIMIT_S / DT_S) as usize + 10 {
            let state = physics.ship(id).unwrap().clone();
            let height = state.pose.position_m.y - sole_m();
            let done = script.step(
                &state,
                (height, DVec3::Y),
                DT_S,
                physics.controls_mut(id).unwrap(),
            );
            if done {
                break;
            }
            physics.step(DT_S, &Flat);
            let now = physics.ship(id).unwrap();
            assert!(now.pose.position_m.is_finite() && now.pose.orientation.is_finite());
        }
        println!(
            "landed {}, along {:.1} m, highest {:.1} m, touchdown {:.2} m/s",
            script.landed(),
            script.along_m,
            script.highest_m,
            script.touchdown_m_s
        );
        assert!(script.landed());
        assert!(
            (190.0..215.0).contains(&script.along_m),
            "{}",
            script.along_m
        );
        assert!(script.highest_m >= CLIMB_M - 1.0, "{}", script.highest_m);
        assert!(script.touchdown_m_s < 2.0, "{}", script.touchdown_m_s);
    }

    /// The canted engines give the box authority about its up axis with no jets.
    #[test]
    fn the_box_turns_in_the_air_and_stays_level() {
        let (mut physics, id) = on_the_ground();
        let fly = |physics: &mut Physics, seconds: f64, set: &dyn Fn(&mut Controls)| {
            let c = physics.controls_mut(id).unwrap();
            *c = Controls {
                engines: true,
                ..Controls::default()
            };
            set(c);
            for _ in 0..(seconds / DT_S) as usize {
                physics.step(DT_S, &Flat);
            }
        };
        fly(&mut physics, 6.0, &|c| c.up = 1.0);
        fly(&mut physics, 4.0, &|_| {});
        let before = physics.ship(id).unwrap().clone();
        fly(&mut physics, 6.0, &|c| c.turn = 1.0);
        let after = physics.ship(id).unwrap();
        let turned = heading_deg(after) - heading_deg(&before);
        let tilt = after
            .pose
            .dir_out(DVec3::Y)
            .angle_between(DVec3::Y)
            .to_degrees();
        println!("turned {turned:.1} degrees, tilt {tilt:.1}");
        assert!(turned > 10.0, "{turned}");
        assert!(tilt < 10.0, "{tilt}");
        assert!(after.pose.position_m.y > 10.0);
    }

    /// Force and torque of the engines at the thrusts given, about the centre of mass.
    fn pushes(thrusts: [f64; 4]) -> (DVec3, DVec3) {
        let desc = model().physics;
        let mut load = (DVec3::ZERO, DVec3::ZERO);
        for (t, thrust) in desc.thrusters.iter().zip(thrusts) {
            let force = t.direction * t.max_n * thrust;
            load.0 += force;
            load.1 += (t.position_m - desc.centre_of_mass_m).cross(force);
        }
        load
    }

    #[test]
    fn the_canted_engines_turn_the_box_and_nothing_else() {
        let (force, torque) = pushes([0.5; 4]);
        assert!(force.x.abs() < 1e-9 && force.z.abs() < 1e-9 && torque.length() < 1e-9);
        // The diagonal pair of the near port and the far starboard engine.
        let (force, torque) = pushes([1.0, 0.5, 0.5, 1.0]);
        println!("force {force}, torque {torque}");
        assert!(force.x.abs() < 1e-9 && force.z.abs() < 1e-9);
        assert!(torque.x.abs() < 1e-9 && torque.z.abs() < 1e-9);
        // Two engines of 10 kN at 0.2 rad, each 2.5 m ahead or astern of the middle, 2 m out.
        assert!(torque.y.abs() > 2.0 * 5_000.0 * 0.2_f64.sin() * 2.5 * 0.99);
    }

    #[test]
    fn the_box_is_a_valid_ship_and_rests_on_its_legs() {
        let model = model();
        vx_engine::ship::build::build(&model, 1).unwrap();
        let (physics, id) = on_the_ground();
        let state = physics.ship(id).unwrap();
        println!("{:?} {:.3} m/s", state.mode, state.touchdown_m_s);
        assert!(state.legs.iter().all(|l| l.on_ground));
        // The struts give a little under the weight, which is 20 kN on four springs of 40 kN/m.
        assert!((0.3..sole_m()).contains(&state.pose.position_m.y));
    }

    /// The digger's planet without hills: 10 km, turning once in a day, with thin air.
    struct Round;

    const RADIUS_M: f64 = 10_000.0;
    const PULL_M3_S2: f64 = 9.81 * RADIUS_M * RADIUS_M;

    impl Surroundings for Round {
        fn gravity_m_s2(&self, p: DVec3, _: DVec3) -> DVec3 {
            -p * (PULL_M3_S2 / p.length().powi(3))
        }

        fn air_density_kg_m3(&self, p: DVec3) -> f64 {
            1.2 * (-(p.length() - RADIUS_M) / 100.0).exp()
        }

        fn above_water_m(&self, _: DVec3) -> Option<f64> {
            None
        }

        fn above_ground_m(&self, p: DVec3) -> f64 {
            p.length() - RADIUS_M
        }

        fn globe(&self) -> Option<Globe> {
            Some(Globe {
                radius_m: RADIUS_M,
                mu_m3_s2: PULL_M3_S2,
                spin_rad_s: DVec3::ZERO,
                clear_m: 9_147.0,
                free_m: 9_147.0,
            })
        }
    }

    #[test]
    fn the_box_flies_to_orbit_and_home_by_courses() {
        let mut physics = Physics::new();
        // A floor of 400 m around the pole; the planet bends away by 2 m at its corners.
        let vertex = |k: u32| Vec3::new((k % 2) as f32 * 400.0, 0.0, (k / 2) as f32 * 400.0);
        let vertices: Vec<Vec3> = (0..4).map(vertex).collect();
        let corner = DVec3::new(-200.0, RADIUS_M, -200.0);
        let floor = Ground::build(corner, &vertices, &[[0, 2, 1], [1, 2, 3]]);
        physics.set_ground(GroundKey([0; 4]), floor);
        let home = Pose::body_fixed(DVec3::Y * (RADIUS_M + sole_m()), DQuat::IDENTITY);
        let id = physics.add_ship(model().physics, home);
        let mut trip = RoundTrip::new(home);
        for _ in 0..(2.5 * COURSE_LIMIT_S / DT_S) as usize {
            let state = physics.ship(id).unwrap().clone();
            let over = state.course_end.filter(|_| state.course.is_none());
            if let Some(course) = trip.step(over.map(CourseOver::from), &state, DT_S) {
                physics.controls_mut(id).unwrap().engines = true;
                physics.set_course(id, course, &Round).unwrap();
            }
            if trip.is_over() {
                break;
            }
            physics.step(DT_S, &Round);
        }
        let fuel_kg = physics.ship(id).unwrap().fuel_kg;
        println!("{trip:?}, {fuel_kg:.0} kg left");
        assert!(trip.up_s.is_some() && trip.down_s.is_some());
        assert!((trip.highest_m - ORBIT_M).abs() < 500.0 && trip.off_m < 1.0);
    }
}
