//! The hauler of the game in the hands of a pilot: as with the engines it had before its courses
//! got stronger ones (D93, D97, D102).

use glam::{DQuat, DVec3, Vec3};
use vx_core::Pose;
use vx_physics::{
    ByHand, Controls, FastFlight, FlightMode, Globe, Ground, GroundKey, Physics, ShipDesc, ShipId,
    ShipState, Surroundings,
};

use crate::control::player::STEP_S;
use crate::ship::mothership_tests::asset;

const RADIUS_M: f64 = 3.0e5;
const G: f64 = 9.81;

/// A smooth planet that does not turn, without water.
struct Smooth;

impl Surroundings for Smooth {
    fn gravity_m_s2(&self, p_m: DVec3, _: DVec3) -> DVec3 {
        let r = p_m.length();
        p_m * (-G * RADIUS_M * RADIUS_M / (r * r * r))
    }

    fn air_density_kg_m3(&self, p_m: DVec3) -> f64 {
        1.225 * (-(p_m.length() - RADIUS_M) / 2400.0).exp()
    }

    fn above_water_m(&self, _: DVec3) -> Option<f64> {
        None
    }

    fn above_ground_m(&self, p_m: DVec3) -> f64 {
        p_m.length() - RADIUS_M
    }

    fn globe(&self) -> Option<Globe> {
        Some(Globe {
            radius_m: RADIUS_M,
            mu_m3_s2: G * RADIUS_M * RADIUS_M,
            spin_rad_s: DVec3::ZERO,
            clear_m: 8554.0,
            free_m: 25_000.0,
        })
    }
}

/// What is in a ship, and what is wrong with it.
#[derive(Debug, Clone, Copy)]
struct Load {
    fuel_kg: f64,
    cargo_kg: f64,
    half_an_engine: bool,
}

const LOADS: [Load; 4] = [
    Load {
        fuel_kg: 10_000.0,
        cargo_kg: 0.0,
        half_an_engine: false,
    },
    Load {
        fuel_kg: 10_000.0,
        cargo_kg: 12_000.0,
        half_an_engine: false,
    },
    Load {
        fuel_kg: 0.0,
        cargo_kg: 12_000.0,
        half_an_engine: false,
    },
    Load {
        fuel_kg: 10_000.0,
        cargo_kg: 0.0,
        half_an_engine: true,
    },
];
/// The push up of all engines with that, m/s2, of the sheet before D102.
const OLD_LIFT_M_S2: [f64; 4] = [46.875, 35.714, 13.366, 41.0];

/// The hauler with the engines and limits of the sheet before D102. The burn is the new one, or the
/// two would not weigh the same for long.
fn old(mut desc: ShipDesc) -> ShipDesc {
    for engine in desc.thrusters.iter_mut().filter(|t| t.main) {
        engine.max_n = 450_000.0;
    }
    desc.handling.fast = Some(FastFlight {
        accel_m_s2: 40.0,
        top_m_s: 6000.0,
    });
    // The easy speed (D111) is not part of what is compared.
    let ByHand {
        easy_accel_m_s2,
        easy_m_s,
        ..
    } = desc.handling.by_hand;
    desc.handling.by_hand = ByHand {
        easy_accel_m_s2,
        easy_m_s,
        ..ByHand::default()
    };
    desc
}

struct Flown {
    physics: Physics,
    id: ShipId,
}

impl Flown {
    fn new(desc: ShipDesc, height_m: f64, load: Load, controls: Controls) -> Self {
        let mut physics = Physics::new();
        let pose = Pose::body_fixed(DVec3::Y * (RADIUS_M + height_m), DQuat::IDENTITY);
        let engine = desc.thrusters.iter().position(|t| t.main).unwrap();
        let id = physics.add_ship(desc, pose);
        physics.load(id, load.fuel_kg, load.cargo_kg);
        if load.half_an_engine {
            physics.limit_thruster(id, engine, 0.5);
        }
        *physics.controls_mut(id).unwrap() = controls;
        Self { physics, id }
    }

    fn state(&self) -> &ShipState {
        self.physics.ship(self.id).unwrap()
    }

    fn fly(&mut self, seconds: f64, controls: Controls) {
        *self.physics.controls_mut(self.id).unwrap() = controls;
        for _ in 0..(seconds / STEP_S) as u32 {
            self.physics.step(STEP_S, &Smooth);
        }
    }
}

#[test]
fn full_lift_without_the_computer_is_what_it_was() {
    let up = Controls {
        engines: true,
        computer: false,
        up: 1.0,
        ..Controls::default()
    };
    for (load, was) in LOADS.into_iter().zip(OLD_LIFT_M_S2) {
        for height_m in [60.0, 150.0, 300.0, 3000.0] {
            let mut ship = Flown::new(asset("hauler").physics, height_m, load, up);
            ship.fly(1.5, up);
            let main = |s: &ShipState| {
                let desc = asset("hauler").physics;
                let given = desc.thrusters.iter().zip(&s.thrusters);
                let given = given
                    .filter(|(t, _)| t.main)
                    .map(|(t, now)| t.max_n * now.thrust);
                let mass_kg = desc.dry_mass_kg + s.fuel_kg + s.cargo_kg;
                given.sum::<f64>() / mass_kg
            };
            let lift = main(ship.state());
            println!("{load:?} from {height_m} m: {lift:.2} of {was}");
            assert!(lift < 1.01 * was, "{lift}");
            // A ship with a weak engine holds its balance first.
            assert!(load.half_an_engine || lift > 0.9 * was, "{lift}");
        }
    }
}

/// Low and high, by the computer and without it, with every load.
#[test]
fn the_pilot_flies_as_with_the_old_sheet() {
    let on = Controls {
        engines: true,
        computer: true,
        ..Controls::default()
    };
    let keys = |ahead, up, turn| Controls {
        ahead,
        up,
        turn,
        ..on
    };
    let boost = Controls {
        boost: true,
        ..keys(1.0, 0.0, 0.0)
    };
    let low = [
        (8.0, keys(0.5, 1.0, 0.0)),
        (10.0, boost),
        (6.0, keys(1.0, 0.0, 0.5)),
        (15.0, keys(-1.0, -1.0, 0.0)),
    ];
    let high = [
        (40.0, keys(1.0, 1.0, 0.0)),
        (20.0, boost),
        (10.0, on),
        (30.0, keys(0.0, -1.0, 0.0)),
    ];
    let by_hand = Controls {
        computer: false,
        ..keys(0.3, 0.6, 0.0)
    };
    let manual = [(3.0, by_hand)];
    for load in LOADS {
        for (height_m, keys) in [
            (60.0, &low[..]),
            (600.0, &high[..]),
            (6000.0, &high[..]),
            (150.0, &manual[..]),
        ] {
            let desc = asset("hauler").physics;
            let mut now = Flown::new(desc.clone(), height_m, load, on);
            let mut then = Flown::new(old(desc), height_m, load, on);
            for (seconds, controls) in keys {
                now.fly(*seconds, *controls);
                then.fly(*seconds, *controls);
                let (a, b) = (now.state(), then.state());
                let off_m = a.pose.position_m.distance(b.pose.position_m);
                let off_m_s = a.velocity_m_s.distance(b.velocity_m_s);
                println!(
                    "{load:?} from {height_m} m: {:.0} m up, {:.0} m/s, {off_m:.4} m and {off_m_s:.4} m/s off",
                    a.height_m,
                    a.velocity_m_s.length()
                );
                assert_eq!(a.mode, b.mode);
                // The allocator rounds otherwise with other numbers for the same thrust.
                assert!(off_m < 5.0 && off_m_s < 0.2);
            }
        }
    }
}

/// Dry and with all its crates it sets down by hand (D97).
#[test]
fn a_dry_and_laden_ship_sets_down_gently() {
    let down = Controls {
        engines: true,
        computer: true,
        gear_down: true,
        up: -1.0,
        ..Controls::default()
    };
    let desc = asset("hauler").physics;
    let hard_m_s = desc.handling.hard_landing_m_s;
    for height_m in [100.0, 3000.0] {
        let mut ship = Flown::new(desc.clone(), height_m, LOADS[2], down);
        let corners = [
            [-100.0, -100.0],
            [-100.0, 100.0],
            [100.0, 100.0],
            [100.0, -100.0],
        ];
        let corners = corners.map(|[x, z]: [f32; 2]| Vec3::new(x, 0.0, z));
        let ground = Ground::build(DVec3::Y * RADIUS_M, &corners, &[[0, 1, 2], [0, 2, 3]]);
        ship.physics.set_ground(GroundKey([0; 4]), ground);
        for _ in 0..(400.0 / STEP_S) as u32 {
            if ship.state().mode == FlightMode::Landed {
                break;
            }
            ship.fly(STEP_S, down);
        }
        let state = ship.state();
        println!("from {height_m} m: down at {:.2} m/s", state.touchdown_m_s);
        assert_eq!(state.mode, FlightMode::Landed);
        assert!(state.touchdown_m_s > 0.0 && state.touchdown_m_s < hard_m_s);
    }
}
