//! The physics against answers known from elsewhere, at the origin and on the surface of a
//! 300 km planet, where down is not -Y.

mod ahead;
mod aim;
mod computer;
mod course;
mod easy;
mod fast;
mod flight;
mod ground;
mod pilot;
mod rescue;
mod rest;
mod steered;
mod under;
mod water;

use glam::{DQuat, DVec3, Vec3};
use vx_core::Pose;

use crate::{
    AirShape, Globe, Ground, GroundKey, Handling, Leg, Physics, ShipBox, ShipDesc, ShipId,
    ShipState, Surroundings, Tank, Thruster,
};

pub const DT_S: f64 = 1.0 / 120.0;
pub const G: f64 = 9.81;
/// Height of the test ship's origin over flat ground when its legs are out without a load.
pub const SOLE_M: f64 = 1.0;

/// A place with its own up, and what surrounds it.
#[derive(Clone, Copy)]
pub struct Site {
    pub pose: Pose,
    pub gravity: f64,
    pub density: f64,
    /// Height of the water over the site's origin.
    pub water_m: Option<f64>,
    /// Height of the ground by x and z that the ships are told, which may differ from the patches
    /// laid.
    pub told: fn(f64, f64) -> f64,
}

impl Site {
    pub fn origin() -> Self {
        Self {
            pose: Pose::body_fixed(DVec3::ZERO, DQuat::IDENTITY),
            gravity: G,
            density: 0.0,
            water_m: None,
            told: |_, _| 0.0,
        }
    }

    pub fn planet() -> Self {
        let up = DVec3::new(0.48, -0.6, 0.64);
        Self {
            pose: Pose::body_fixed(up * 3.0e5, DQuat::from_rotation_arc(DVec3::Y, up)),
            ..Self::origin()
        }
    }

    pub fn both() -> [Self; 2] {
        [Self::origin(), Self::planet()]
    }

    pub fn up(&self) -> DVec3 {
        self.pose.dir_out(DVec3::Y)
    }

    /// A pose given in the site's own axes.
    pub fn at(&self, position_m: DVec3, turn: DQuat) -> Pose {
        Pose::body_fixed(
            self.pose.point_out(position_m),
            self.pose.orientation * turn,
        )
    }

    pub fn above(&self, height_m: f64) -> Pose {
        self.at(DVec3::Y * height_m, DQuat::IDENTITY)
    }

    pub fn height_m(&self, state: &ShipState) -> f64 {
        self.pose.point_in(state.pose.position_m).y
    }

    /// Ground of 4 x 4 patches, 32 m wide with triangles of 1 m, from a height by x and z.
    pub fn lay(&self, physics: &mut Physics, height: impl Fn(f64, f64) -> f64) {
        for i in 0..16 {
            self.lay_patch(physics, i, &height);
        }
    }

    /// Ground as the ships are told it, 200 m wide from `from_m` ahead of the origin back to 200 m
    /// behind it, in cells of 2 by 4 m.
    pub fn lay_strip(&self, physics: &mut Physics, from_m: f64) {
        for k in 0..((from_m + 200.0) / 128.0).ceil() as i32 {
            let z0 = f64::from(k) * 128.0 - from_m;
            let mut vertices = Vec::new();
            let mut triangles = Vec::new();
            for i in 0..65_u32 * 51 {
                let (x, z) = (f64::from(i % 51) * 4.0 - 100.0, f64::from(i / 51) * 2.0);
                let local = DVec3::new(x, (self.told)(x, z0 + z), z);
                vertices.push(self.pose.dir_out(local).as_vec3());
                if i % 51 < 50 && i / 51 < 64 {
                    triangles.push([i, i + 51, i + 1]);
                    triangles.push([i + 1, i + 51, i + 52]);
                }
            }
            let origin = self.pose.point_out(DVec3::new(0.0, 0.0, z0));
            let ground = Ground::build(origin, &vertices, &triangles);
            physics.set_ground(GroundKey([k, 1, 0, 0]), ground);
        }
    }

    /// Ground as the ships are told it, in cells of 2 m on patches of 128 m: those from the first to
    /// the second of `x` and of `z`.
    pub fn lay_area(&self, physics: &mut Physics, x: (i32, i32), z: (i32, i32)) {
        self.lay_cells(physics, 2.0, x, z);
    }

    /// The same in cells of `cell_m` on patches of 64 cells.
    pub fn lay_cells(&self, physics: &mut Physics, cell_m: f64, x: (i32, i32), z: (i32, i32)) {
        for (i, k) in (x.0..x.1).flat_map(|i| (z.0..z.1).map(move |k| (i, k))) {
            let corner = DVec3::new(f64::from(i), 0.0, f64::from(k)) * (64.0 * cell_m);
            let mut vertices = Vec::new();
            let mut triangles = Vec::new();
            for a in 0..65_u32 * 65 {
                let (x, z) = (f64::from(a % 65) * cell_m, f64::from(a / 65) * cell_m);
                let y = (self.told)(corner.x + x, corner.z + z);
                vertices.push(self.pose.dir_out(DVec3::new(x, y, z)).as_vec3());
                if a % 65 < 64 && a / 65 < 64 {
                    triangles.push([a, a + 65, a + 1]);
                    triangles.push([a + 1, a + 65, a + 66]);
                }
            }
            let ground = Ground::build(self.pose.point_out(corner), &vertices, &triangles);
            physics.set_ground(GroundKey([i, k, 2, 0]), ground);
        }
    }

    /// Level ground of 4 by 4 km in cells of 100 m.
    pub fn lay_wide(&self, physics: &mut Physics) {
        let mut vertices = Vec::new();
        let mut triangles = Vec::new();
        for i in 0..41_u32 * 41 {
            let (x, z) = (i % 41, i / 41);
            let local = DVec3::new(f64::from(x) - 20.0, 0.0, f64::from(z) - 20.0) * 100.0;
            vertices.push(self.pose.dir_out(local).as_vec3());
            if x < 40 && z < 40 {
                triangles.push([i, i + 41, i + 1]);
                triangles.push([i + 1, i + 41, i + 42]);
            }
        }
        let ground = Ground::build(self.pose.position_m, &vertices, &triangles);
        physics.set_ground(GroundKey([99, 0, 0, 0]), ground);
    }

    pub fn lay_patch(&self, physics: &mut Physics, i: i32, height: &impl Fn(f64, f64) -> f64) {
        let (x0, z0) = (f64::from(i % 4 - 2) * 32.0, f64::from(i / 4 - 2) * 32.0);
        let origin = self.pose.point_out(DVec3::new(x0, 0.0, z0));
        let mut vertices = Vec::new();
        for z in 0..=32 {
            for x in 0..=32 {
                let (x, z) = (f64::from(x), f64::from(z));
                let local = DVec3::new(x, height(x0 + x, z0 + z), z);
                vertices.push(self.pose.dir_out(local).as_vec3());
            }
        }
        let mut triangles = Vec::new();
        for z in 0..32 {
            for x in 0..32 {
                let a = z * 33 + x;
                triangles.push([a, a + 33, a + 1]);
                triangles.push([a + 1, a + 33, a + 34]);
            }
        }
        physics.set_ground(
            GroundKey([i, 0, 0, 0]),
            Ground::build(origin, &vertices, &triangles),
        );
    }
}

impl Surroundings for Site {
    fn gravity_m_s2(&self, _: DVec3, _: DVec3) -> DVec3 {
        self.up() * -self.gravity
    }

    fn air_density_kg_m3(&self, _: DVec3) -> f64 {
        self.density
    }

    fn above_water_m(&self, p_m: DVec3) -> Option<f64> {
        self.water_m.map(|w| self.pose.point_in(p_m).y - w)
    }

    fn above_ground_m(&self, p_m: DVec3) -> f64 {
        let p = self.pose.point_in(p_m);
        p.y - (self.told)(p.x, p.z)
    }
}

/// A planet of 300 km that turns once an hour about +Y, smooth and dry, with air (D92).
#[derive(Clone, Copy)]
pub struct Turning;

impl Turning {
    pub const GLOBE: Globe = Globe {
        radius_m: 3.0e5,
        mu_m3_s2: G * 3.0e5 * 3.0e5,
        spin_rad_s: DVec3::new(0.0, std::f64::consts::TAU / 3600.0, 0.0),
        clear_m: 0.0,
        free_m: 25_000.0,
    };

    /// Level at a height with the bow along `ahead`.
    pub fn at(up: DVec3, height_m: f64, ahead: DVec3) -> Pose {
        let up = up.normalize();
        let aft = -(ahead - up * ahead.dot(up)).normalize();
        let turn = glam::DMat3::from_cols(up.cross(aft), up, aft);
        Pose::body_fixed(
            up * (Self::GLOBE.radius_m + height_m),
            DQuat::from_mat3(&turn),
        )
    }

    /// Ground 1.6 km wide under a place, bent like the planet.
    pub fn lay(physics: &mut Physics, under: DVec3) {
        let up = under.normalize();
        let origin = up * Self::GLOBE.radius_m;
        let x = up.any_orthonormal_vector();
        let z = x.cross(up);
        let mut vertices = Vec::new();
        let mut triangles = Vec::new();
        for i in 0..65_u32 * 65 {
            let (a, c) = (f64::from(i % 65) - 32.0, f64::from(i / 65) - 32.0);
            let at = origin + (x * a + z * c) * 25.0;
            vertices.push((at.normalize() * Self::GLOBE.radius_m - origin).as_vec3());
            if i % 65 < 64 && i / 65 < 64 {
                triangles.push([i, i + 65, i + 1]);
                triangles.push([i + 1, i + 65, i + 66]);
            }
        }
        let ground = Ground::build(origin, &vertices, &triangles);
        physics.set_ground(GroundKey([7, 7, 7, 7]), ground);
    }
}

impl Surroundings for Turning {
    fn gravity_m_s2(&self, p_m: DVec3, v_m_s: DVec3) -> DVec3 {
        let r = p_m.length();
        let spin = Self::GLOBE.spin_rad_s;
        let turning = -spin.cross(spin.cross(p_m)) - 2.0 * spin.cross(v_m_s);
        let share = ((r - Self::GLOBE.radius_m - 2000.0) / 23_000.0).clamp(0.0, 1.0);
        let share = share * share * (3.0 - 2.0 * share);
        p_m * (-Self::GLOBE.mu_m3_s2 / (r * r * r)) + turning * share
    }

    fn air_density_kg_m3(&self, p_m: DVec3) -> f64 {
        1.225 * (-(p_m.length() - Self::GLOBE.radius_m) / 2400.0).exp()
    }

    fn above_water_m(&self, _: DVec3) -> Option<f64> {
        None
    }

    fn above_ground_m(&self, p_m: DVec3) -> f64 {
        p_m.length() - Self::GLOBE.radius_m
    }

    fn globe(&self) -> Option<Globe> {
        Some(Self::GLOBE)
    }
}

/// A box of 30 t, 5 m wide, 3 m high and 12 m long on four legs, with four main thrusters that
/// push up and burn nothing.
pub fn boxy() -> ShipDesc {
    let hull = ShipBox {
        centre_m: DVec3::new(0.0, 1.5, 0.0),
        half_m: DVec3::new(2.5, 1.5, 6.0),
    };
    let corners = [(-2.0, -4.5), (2.0, -4.5), (-2.0, 4.5), (2.0, 4.5)];
    ShipDesc {
        dry_mass_kg: 30_000.0,
        centre_of_mass_m: hull.centre_m,
        inertia_half_m: hull.half_m,
        hull: vec![hull],
        thrusters: corners
            .map(|(x, z)| Thruster {
                position_m: DVec3::new(x, 1.5, z),
                direction: DVec3::Y,
                max_n: 150_000.0,
                response_s: 0.2,
                swing: None,
                main: true,
            })
            .to_vec(),
        legs: corners
            .map(|(x, z)| Leg {
                hip_m: DVec3::new(x, 0.5, z),
                length_m: 0.5 + SOLE_M,
                travel_m: 0.5,
                spring_n_m: 3.0e5,
                damping_n_s_m: 5.0e4,
                foot_radius_m: 0.4,
                friction: 0.8,
                deploy_s: 2.0,
            })
            .to_vec(),
        air: AirShape {
            drag_area_m2: DVec3::new(30.0, 60.0, 15.0),
            lift_area_m2: 0.0,
            centre_m: hull.centre_m,
            spin_damping_n_m_s: 0.0,
        },
        floats: vec![hull],
        tank: Tank {
            capacity_kg: 4000.0,
            centre_m: hull.centre_m,
            burn_kg_n_s: 0.0,
            reserve_thrust: 0.0,
        },
        hold_m: hull.centre_m,
        handling: Handling {
            cruise_m_s: 100.0,
            boost_m_s: 200.0,
            hover_m_s: 10.0,
            hover_below_m: 30.0,
            climb_m_s: 10.0,
            accel_m_s2: 5.0,
            turn_rad_s: 0.5,
            lean_rad: 0.4,
            hard_landing_m_s: 3.0,
            fast: None,
            by_hand: Default::default(),
        },
    }
}

/// A world with the one ship. If it burns nothing its tank shrinks to a gram, so that it weighs
/// its dry mass and does not refill on the ground.
pub fn with_ship(mut desc: ShipDesc, pose: Pose) -> (Physics, ShipId) {
    if desc.tank.burn_kg_n_s == 0.0 {
        desc.tank.capacity_kg = 1.0e-3;
    }
    let mut physics = Physics::new();
    let id = physics.add_ship(desc, pose);
    (physics, id)
}

pub fn run(physics: &mut Physics, site: &Site, seconds: f64) {
    for _ in 0..(seconds / DT_S).round() as usize {
        physics.step(DT_S, site);
    }
}

/// Runs until the ship sleeps and returns the seconds it took.
pub fn run_to_sleep(physics: &mut Physics, id: ShipId, site: &Site, most_s: f64) -> f64 {
    let mut t = 0.0;
    while !physics.ship(id).unwrap().asleep {
        assert!(
            t < most_s,
            "still awake after {t} s: {:?}",
            physics.ship(id)
        );
        physics.step(DT_S, site);
        t += DT_S;
    }
    t
}

pub fn assert_near(what: &str, measured: f64, expected: f64, tolerance: f64) {
    println!("{what}: measured {measured:.6}, expected {expected:.6}, within {tolerance}");
    assert!(
        (measured - expected).abs() <= tolerance,
        "{what}: {measured} is not {expected} within {tolerance}"
    );
}

pub fn assert_finite(state: &ShipState) {
    assert!(
        state.pose.position_m.is_finite()
            && state.pose.orientation.is_finite()
            && state.velocity_m_s.is_finite()
            && state.spin_rad_s.is_finite()
            && state.felt_m_s2.is_finite(),
        "{state:?}"
    );
}

#[test]
fn a_patch_of_ground_can_come_from_a_job() {
    fn crosses_threads<T: Send + 'static>() {}
    crosses_threads::<Ground>();
}

#[test]
fn a_patch_without_usable_triangles_is_no_ground() {
    let corners = [Vec3::ZERO, Vec3::X, Vec3::new(2.0, 0.0, 0.0), Vec3::NAN];
    assert!(Ground::build(DVec3::ZERO, &[], &[]).is_none());
    assert!(Ground::build(DVec3::ZERO, &corners, &[[0, 1, 2], [0, 1, 3], [0, 1, 9]]).is_none());
}
