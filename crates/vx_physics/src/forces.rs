//! What acts on a ship besides its contacts: its weight, thrusters, air and water.

use glam::{DMat3, DVec3};
use vx_core::Pose;

use crate::ground::turn_about;
use crate::{AirShape, Controls, ShipBox, ShipDesc, Surroundings, Thruster, ThrusterState};

/// Air at sea level, to which `AirShape::spin_damping_n_m_s` refers.
const SEA_LEVEL_DENSITY_KG_M3: f64 = 1.225;
const WATER_DENSITY_KG_M3: f64 = 1000.0;
/// The most of a speed or turn that drag may take away in one step, which keeps an impact at
/// any speed stable.
const MAX_DRAGGED_SHARE: f64 = 0.5;
/// Columns of a float box along its longer and its shorter side.
const COLUMNS: [usize; 2] = [4, 2];
/// Drag coefficient of a blunt box in water.
const WATER_DRAG: f64 = 1.0;
/// Rates at which water slows what it wets, per second: up and down by the waves the hull makes,
/// and sideways by its skin. They end the bobbing and the drift that the drag, which falls with
/// the square of the speed, leaves over.
const WAVE_DAMPING_PER_S: f64 = 1.5;
const SKIN_DAMPING_PER_S: f64 = 0.3;
/// A thrust or swing this close to its target is there.
const SETTLED: f64 = 1.0e-4;

/// Mass, centre of mass and inertia of a ship with what it carries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Weight {
    pub mass_kg: f64,
    /// In ship space.
    pub centre_m: DVec3,
    /// About the centre of mass along the ship's axes.
    pub inertia: DMat3,
    inverse_inertia: DMat3,
    /// Centre of mass and inverse inertia in the outer frame, for the pose of the step.
    centre_out_m: DVec3,
    inverse_inertia_out: DMat3,
}

impl Weight {
    pub fn new(desc: &ShipDesc, fuel_kg: f64, cargo_kg: f64, pose: &Pose) -> Self {
        let parts = [
            (desc.dry_mass_kg, desc.centre_of_mass_m),
            (fuel_kg, desc.tank.centre_m),
            (cargo_kg, desc.hold_m),
        ];
        let mass_kg: f64 = parts.iter().map(|p| p.0).sum();
        let centre_m = parts.iter().map(|p| p.1 * p.0).sum::<DVec3>() / mass_kg;
        let sq = desc.inertia_half_m * desc.inertia_half_m;
        let mut inertia = DMat3::from_diagonal(
            DVec3::new(sq.y + sq.z, sq.z + sq.x, sq.x + sq.y) * (desc.dry_mass_kg / 3.0),
        );
        for (mass, at) in parts {
            let d = at - centre_m;
            let outer = DMat3::from_cols(d * d.x, d * d.y, d * d.z);
            inertia += (DMat3::from_diagonal(DVec3::splat(d.length_squared())) - outer) * mass;
        }
        let mut weight = Self {
            mass_kg,
            centre_m,
            inertia,
            inverse_inertia: inertia.inverse(),
            centre_out_m: DVec3::ZERO,
            inverse_inertia_out: DMat3::ZERO,
        };
        weight.turn_to(pose);
        weight
    }

    /// Follows the ship to a new pose.
    pub fn turn_to(&mut self, pose: &Pose) {
        let turn = DMat3::from_quat(pose.orientation);
        self.centre_out_m = pose.point_out(self.centre_m);
        self.inverse_inertia_out = turn * self.inverse_inertia * turn.transpose();
    }

    pub fn centre_out_m(&self) -> DVec3 {
        self.centre_out_m
    }

    /// Change of the turn rate by an angular impulse about the centre of mass.
    pub fn spin_from(&self, impulse_n_m_s: DVec3) -> DVec3 {
        self.inverse_inertia_out * impulse_n_m_s
    }

    /// The mass that a push at `at_m` along the unit vector `dir` meets.
    pub fn mass_at(&self, at_m: DVec3, dir: DVec3) -> f64 {
        let lever = (at_m - self.centre_out_m).cross(dir);
        1.0 / (1.0 / self.mass_kg + lever.dot(self.spin_from(lever)))
    }
}

/// A ship at the start of a step, as the forces see it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Moment {
    pub pose: Pose,
    pub weight: Weight,
    pub velocity_m_s: DVec3,
    pub spin_rad_s: DVec3,
    pub dt_s: f64,
}

impl Moment {
    /// Velocity of the point of the ship at `p_m`.
    pub fn velocity_at(&self, p_m: DVec3) -> DVec3 {
        self.velocity_m_s + self.spin_rad_s.cross(p_m - self.weight.centre_out_m)
    }
}

/// Sum of the forces on a ship and of their torque about its centre of mass, outer axes.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Load {
    pub force_n: DVec3,
    pub torque_n_m: DVec3,
}

impl Load {
    pub fn push(&mut self, force_n: DVec3, at_m: DVec3, weight: &Weight) {
        self.force_n += force_n;
        self.torque_n_m += (at_m - weight.centre_out_m).cross(force_n);
    }
}

/// What a thruster is told to do; it follows with its response and rate.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct ThrusterTarget {
    /// Share of its greatest thrust.
    pub thrust: f64,
    pub swing_rad: f64,
}

/// The place of the flight computer (D88): turns the controls into a target per thruster.
/// `limits` is the share that each thruster still gives. Until the computer is there, `up` opens
/// all main thrusters alike.
pub(crate) fn steer(
    desc: &ShipDesc,
    controls: &Controls,
    limits: &[f64],
    targets: &mut [ThrusterTarget],
) {
    let up = if controls.up.is_finite() {
        controls.up.clamp(0.0, 1.0)
    } else {
        0.0
    };
    for ((thruster, target), limit) in desc.thrusters.iter().zip(targets).zip(limits) {
        *target = ThrusterTarget {
            thrust: if thruster.main { up.min(*limit) } else { 0.0 },
            swing_rad: 0.0,
        };
    }
}

/// Moves a thruster towards its target for one step.
pub(crate) fn follow(
    thruster: &Thruster,
    state: &mut ThrusterState,
    target: ThrusterTarget,
    dt_s: f64,
) {
    let thrust = target.thrust.clamp(0.0, 1.0);
    state.thrust += (thrust - state.thrust) * dt_s / (dt_s + thruster.response_s.max(0.0));
    if (thrust - state.thrust).abs() < SETTLED {
        state.thrust = thrust;
    }
    if let Some(swing) = &thruster.swing {
        let wanted = target.swing_rad.clamp(swing.min_rad, swing.max_rad);
        let step = swing.rate_rad_s * dt_s;
        state.swing_rad += (wanted - state.swing_rad).clamp(-step, step);
    }
}

/// Whether a thruster gives nothing, is to give nothing and has ended its swing.
pub(crate) fn is_idle(thruster: &Thruster, state: &ThrusterState, target: ThrusterTarget) -> bool {
    let swung = thruster
        .swing
        .is_none_or(|s| state.swing_rad == target.swing_rad.clamp(s.min_rad, s.max_rad));
    state.thrust == 0.0 && target.thrust == 0.0 && swung
}

/// The force of a thruster in ship axes.
pub(crate) fn thrust_n(thruster: &Thruster, state: &ThrusterState) -> DVec3 {
    let direction = match &thruster.swing {
        Some(swing) => turn_about(swing.axis, state.swing_rad) * thruster.direction,
        None => thruster.direction,
    };
    direction * (thruster.max_n * state.thrust)
}

/// Drag, lift and the damping of a turn.
pub(crate) fn air(shape: &AirShape, density_kg_m3: f64, now: &Moment, load: &mut Load) {
    if density_kg_m3 <= 0.0 {
        return;
    }
    let (pose, weight, dt_s) = (&now.pose, &now.weight, now.dt_s);
    let centre = pose.point_out(shape.centre_m);
    let v = pose.dir_in(now.velocity_at(centre));
    let speed = v.length();
    if speed > 0.0 {
        let most = MAX_DRAGGED_SHARE * weight.mass_at(centre, pose.dir_out(v / speed)) / dt_s;
        let drag = shape.drag_area_m2 * (0.5 * density_kg_m3 * speed);
        let mut force = -v * drag.min(DVec3::splat(most));
        // Lift stands across the flow in the ship's plane of symmetry. With s and c the sine and
        // cosine of the angle of attack it follows s * c: the slope of a small angle, nothing
        // for a flow from straight below.
        let flow = (v.y * v.y + v.z * v.z).sqrt();
        if flow > 0.0 {
            let lift = 0.5 * density_kg_m3 * shape.lift_area_m2 * v.y * v.z;
            let most = most * flow;
            force += DVec3::new(0.0, -v.z, v.y) / flow * lift.clamp(-most, most);
        }
        load.push(pose.dir_out(force), centre, weight);
    }
    let spin = now.spin_rad_s;
    if spin != DVec3::ZERO {
        let axis = spin.normalize();
        let most = MAX_DRAGGED_SHARE / (axis.dot(weight.spin_from(axis)) * dt_s);
        let damping = shape.spin_damping_n_m_s * density_kg_m3 / SEA_LEVEL_DENSITY_KG_M3;
        load.torque_n_m -= spin * damping.min(most);
    }
}

/// Buoyancy and drag of the float boxes; returns the share of their volume under water.
/// `gravity` is the acceleration at the ship.
pub(crate) fn water(
    floats: &[ShipBox],
    around: &dyn Surroundings,
    gravity: DVec3,
    now: &Moment,
    load: &mut Load,
) -> f64 {
    let g = gravity.length();
    if g <= 0.0 {
        return 0.0;
    }
    let (pose, weight) = (&now.pose, &now.weight);
    let up = -gravity / g;
    let up_in = pose.dir_in(up);
    let columns = (COLUMNS[0] * COLUMNS[1] * floats.len()) as f64;
    let (mut volume, mut wet_volume) = (0.0, 0.0);
    for float in floats {
        let half = float.half_m;
        volume += 8.0 * half.element_product();
        // Far above the water there is nothing to ask column by column.
        if around
            .above_water_m(pose.point_out(float.centre_m))
            .is_some_and(|h| h > 2.0 * half.length())
        {
            continue;
        }
        let [nx, nz] = if half.z >= half.x {
            [COLUMNS[1], COLUMNS[0]]
        } else {
            COLUMNS
        };
        let column = DVec3::new(half.x / nx as f64, half.y, half.z / nz as f64);
        // Half the height of a column in the world, whichever way the ship lies.
        let reach = column.dot(up_in.abs());
        for i in 0..nx * nz {
            let (x, z) = ((i % nx) as f64, (i / nx) as f64);
            let centre = float.centre_m
                + DVec3::new(
                    (2.0 * x + 1.0) * column.x - half.x,
                    0.0,
                    (2.0 * z + 1.0) * column.z - half.z,
                );
            let Some(above) = around.above_water_m(pose.point_out(centre)) else {
                continue;
            };
            let wet = ((reach - above) / (2.0 * reach)).clamp(0.0, 1.0);
            if wet <= 0.0 {
                continue;
            }
            let displaced_m3 = 8.0 * column.element_product() * wet;
            wet_volume += displaced_m3;
            // The middle of the wet part of the column.
            let at = pose.point_out(centre - DVec3::Y * (up_in.y * half.y * (1.0 - wet)));
            load.push(up * (WATER_DENSITY_KG_M3 * g * displaced_m3), at, weight);

            let v = pose.dir_in(now.velocity_at(at));
            let speed = v.length();
            if speed <= 0.0 {
                continue;
            }
            let faces = 4.0
                * DVec3::new(
                    half.y * half.z / (nx * nz) as f64,
                    column.x * column.z,
                    half.x * half.y / (nx * nz) as f64,
                );
            let blunt = faces * (0.5 * WATER_DENSITY_KG_M3 * WATER_DRAG * speed * wet);
            let rate = DVec3::splat(SKIN_DAMPING_PER_S)
                + up_in.abs() * (WAVE_DAMPING_PER_S - SKIN_DAMPING_PER_S);
            let damping = blunt + rate * (WATER_DENSITY_KG_M3 * displaced_m3);
            let along = pose.dir_out(v / speed);
            let most = MAX_DRAGGED_SHARE * weight.mass_at(at, along) / (columns * now.dt_s);
            load.push(
                pose.dir_out(-v * damping.min(DVec3::splat(most))),
                at,
                weight,
            );
        }
    }
    if volume > 0.0 {
        wet_volume / volume
    } else {
        0.0
    }
}
