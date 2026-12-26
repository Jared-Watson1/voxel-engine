//! What the player's keys ask of the box while seated, and the script of `--fly-test`.

use glam::DVec3;
use vx_engine::ship::physics::{Controls, ShipState};
use winit::keyboard::KeyCode;

/// The way along, which the script flies, and the height it climbs to.
const ALONG_M: f64 = 200.0;
const CLIMB_M: f64 = 30.0;
/// Where the script lets go of the forward key: the ship runs out in about this much more.
const BRAKE_FROM_M: f64 = 30.0;
/// A flight that takes longer than this is given up.
const LIMIT_S: f64 = 240.0;

/// The movement keys that are down.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Held {
    ahead: bool,
    back: bool,
    left: bool,
    right: bool,
    up: bool,
    down: bool,
}

impl Held {
    /// Takes a key; `false` if it is not one of the flight keys.
    pub fn set(&mut self, code: KeyCode, down: bool) -> bool {
        let key = match code {
            KeyCode::KeyW => &mut self.ahead,
            KeyCode::KeyS => &mut self.back,
            KeyCode::KeyA => &mut self.left,
            KeyCode::KeyD => &mut self.right,
            KeyCode::Space => &mut self.up,
            KeyCode::KeyC => &mut self.down,
            _ => return false,
        };
        *key = down;
        true
    }

    /// W and S ask for speed, A and D turn, Space and C climb and descend.
    pub fn apply(&self, controls: &mut Controls) {
        let axis = |plus: bool, minus: bool| f64::from(i8::from(plus) - i8::from(minus));
        controls.ahead = axis(self.ahead, self.back);
        controls.turn = axis(self.right, self.left);
        controls.up = axis(self.up, self.down);
    }
}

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

#[cfg(test)]
mod tests {
    use glam::{DQuat, Vec3};
    use vx_core::Pose;
    use vx_engine::ship::physics::{Ground, GroundKey, Physics, ShipId, Surroundings};

    use super::*;
    use crate::ship::{SOLE_M, model};

    const DT_S: f64 = 1.0 / 120.0;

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
        let pose = Pose::body_fixed(DVec3::new(0.0, SOLE_M + 0.5, 0.0), DQuat::IDENTITY);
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

    /// Needs the flight computer (D78, D88), which is on another branch: run with `--ignored`
    /// once it is merged.
    #[test]
    #[ignore = "needs the flight computer"]
    fn the_script_flies_up_along_and_down() {
        let (mut physics, id) = on_the_ground();
        let mut script = Script::new();
        for _ in 0..(LIMIT_S / DT_S) as usize + 10 {
            let state = physics.ship(id).unwrap().clone();
            let height = state.pose.position_m.y - SOLE_M;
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

    /// The canted engines give the box authority about its up axis with no jets. Needs the
    /// flight computer, like the script.
    #[test]
    #[ignore = "needs the flight computer"]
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
        assert!((0.3..SOLE_M).contains(&state.pose.position_m.y));
    }

    #[test]
    fn the_keys_make_the_axes() {
        let mut held = Held::default();
        assert!(held.set(KeyCode::KeyW, true) && held.set(KeyCode::KeyA, true));
        assert!(held.set(KeyCode::KeyC, true) && !held.set(KeyCode::KeyQ, true));
        let mut c = Controls::default();
        held.apply(&mut c);
        assert_eq!((c.ahead, c.turn, c.up), (1.0, -1.0, -1.0));
        held.set(KeyCode::KeyW, false);
        held.set(KeyCode::KeyS, true);
        held.apply(&mut c);
        assert_eq!(c.ahead, -1.0);
    }
}
