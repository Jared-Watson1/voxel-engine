//! The plain description of a ship that the physics reads (D76, D78). Ship space is right handed
//! in metres: +X starboard, +Y up, -Z ahead, the same axes as a camera's view space.

use glam::DVec3;
use serde::{Deserialize, Serialize};

/// A box along the ship's axes.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct ShipBox {
    pub centre_m: DVec3,
    pub half_m: DVec3,
}

/// Everything the physics knows of a ship.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShipDesc {
    /// Mass without fuel and cargo.
    pub dry_mass_kg: f64,
    /// Centre of the dry mass.
    pub centre_of_mass_m: DVec3,
    /// The uniform box around the centre of mass whose inertia the dry ship has.
    pub inertia_half_m: DVec3,
    /// What the ground meets when the legs do not hold the ship.
    pub hull: Vec<ShipBox>,
    pub thrusters: Vec<Thruster>,
    pub legs: Vec<Leg>,
    pub air: AirShape,
    /// Closed volumes that push water away.
    pub floats: Vec<ShipBox>,
    pub tank: Tank,
    /// Centre of the cargo.
    pub hold_m: DVec3,
    pub handling: Handling,
}

/// A ton with its centre at the origin and nothing fitted: a ship names only what it has.
impl Default for ShipDesc {
    fn default() -> Self {
        Self {
            dry_mass_kg: 1000.0,
            centre_of_mass_m: DVec3::ZERO,
            inertia_half_m: DVec3::ONE,
            hull: Vec::new(),
            thrusters: Vec::new(),
            legs: Vec::new(),
            air: AirShape::default(),
            floats: Vec::new(),
            tank: Tank::default(),
            hold_m: DVec3::ZERO,
            handling: Handling::default(),
        }
    }
}

/// An engine or a small manoeuvring jet; it pushes the ship along `direction`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Thruster {
    pub position_m: DVec3,
    /// Unit direction of the force at a swing of zero.
    pub direction: DVec3,
    pub max_n: f64,
    /// Seconds to follow a change of thrust to 63 %.
    pub response_s: f64,
    /// For an engine that turns.
    pub swing: Option<Swing>,
    /// Runs only with the engines on and burns fuel at the tank's rate. A jet with `false` is
    /// there for turning and drifting and burns nothing.
    pub main: bool,
}

/// The turn of an engine about `axis` through its position, right handed.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Swing {
    pub axis: DVec3,
    pub min_rad: f64,
    pub max_rad: f64,
    /// Takes the place of `max_rad` while a pilot steers the ship by a direction (D110).
    #[serde(default)]
    pub steered_max_rad: Option<f64>,
    pub rate_rad_s: f64,
}

impl Swing {
    /// How far the engine turns now.
    pub fn most_rad(&self, steered: bool) -> f64 {
        (self.steered_max_rad.filter(|_| steered)).unwrap_or(self.max_rad)
    }

    /// How far it ever turns.
    pub fn full_rad(&self) -> f64 {
        (self.steered_max_rad).map_or(self.max_rad, |most| most.max(self.max_rad))
    }
}

/// A spring strut with a flat foot (D82).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Leg {
    /// Top of the strut.
    pub hip_m: DVec3,
    /// Hip to the sole along -Y with the leg out and no load.
    pub length_m: f64,
    /// How far the strut gives before it is solid.
    pub travel_m: f64,
    pub spring_n_m: f64,
    pub damping_n_s_m: f64,
    pub foot_radius_m: f64,
    pub friction: f64,
    /// Seconds to put the leg out or in.
    pub deploy_s: f64,
}

/// Drag and lift: `force = 1/2 rho v^2 * area`, by axis.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct AirShape {
    /// Drag coefficient times area seen along each axis.
    pub drag_area_m2: DVec3,
    /// Lift coefficient times area for a small angle of attack, per radian.
    pub lift_area_m2: f64,
    /// Where the air pushes, behind the centre of mass for a ship that steadies itself.
    pub centre_m: DVec3,
    /// Damping of a turn by the air, N m s per rad at sea level density.
    pub spin_damping_n_m_s: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Tank {
    pub capacity_kg: f64,
    pub centre_m: DVec3,
    /// Fuel burned per newton second of a main thruster.
    pub burn_kg_n_s: f64,
    /// Share of their thrust that the main thrusters keep with an empty tank (D97).
    #[serde(default)]
    pub reserve_thrust: f64,
}

/// What the flight computer may ask of the ship.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Handling {
    /// Greatest speed over the ground asked for in the air, ahead and with boost.
    pub cruise_m_s: f64,
    pub boost_m_s: f64,
    /// Greatest speed asked for below `Handling::hover_below_m`.
    pub hover_m_s: f64,
    /// Height over the ground under which the computer hovers.
    pub hover_below_m: f64,
    pub climb_m_s: f64,
    /// Greatest acceleration asked for along the ground.
    pub accel_m_s2: f64,
    pub turn_rad_s: f64,
    /// Greatest lean of the ship. A ship whose thrusters push only upwards moves by leaning.
    pub lean_rad: f64,
    /// Touchdown speed above which the ship reports a hard landing.
    pub hard_landing_m_s: f64,
    /// `None` for a ship that never leaves the calm law.
    #[serde(default)]
    pub fast: Option<FastFlight>,
    /// What a pilot gets of a ship whose courses use more. All of it unless the sheet says
    /// otherwise.
    #[serde(default)]
    pub by_hand: ByHand,
}

/// Flight high above the ground (D93).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FastFlight {
    pub accel_m_s2: f64,
    /// Greatest speed over the ground.
    pub top_m_s: f64,
}

/// The limits of flight by hand in a ship with more thrust than suits the keys (D93, D102).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ByHand {
    /// Share of their greatest thrust that the main thrusters keep to. An empty tank and damage
    /// take theirs from that.
    pub thrust_share: f64,
    /// These replace the ones of [`FastFlight`] where they are lower.
    pub accel_m_s2: f64,
    pub top_m_s: f64,
    /// In fast flight below the lowest orbit a ship gathers speed so gently, and only up to that
    /// speed, unless the pilot boosts (D111).
    pub easy_accel_m_s2: f64,
    pub easy_m_s: f64,
}

impl Default for ByHand {
    fn default() -> Self {
        Self {
            thrust_share: 1.0,
            accel_m_s2: f64::INFINITY,
            top_m_s: f64::INFINITY,
            easy_accel_m_s2: f64::INFINITY,
            easy_m_s: f64::INFINITY,
        }
    }
}

/// A small calm ship: 40 m/s at most, 15 m/s near the ground, gentle turns.
impl Default for Handling {
    fn default() -> Self {
        Self {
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
            by_hand: ByHand::default(),
        }
    }
}

/// A tank of 100 kg that burns nothing.
impl Default for Tank {
    fn default() -> Self {
        Self {
            capacity_kg: 100.0,
            centre_m: DVec3::ZERO,
            burn_kg_n_s: 0.0,
            reserve_thrust: 0.0,
        }
    }
}

impl Handling {
    /// The same with every value a flight computer can work with: what is not a number or too
    /// small to divide by becomes the least that flies.
    pub(crate) fn checked(self) -> Self {
        let at_least = |value: f64, least: f64| {
            if value.is_finite() {
                value.max(least)
            } else {
                least
            }
        };
        Self {
            cruise_m_s: at_least(self.cruise_m_s, 1.0),
            boost_m_s: at_least(self.boost_m_s, 1.0),
            hover_m_s: at_least(self.hover_m_s, 1.0),
            hover_below_m: at_least(self.hover_below_m, 1.0),
            climb_m_s: at_least(self.climb_m_s, 1.0),
            accel_m_s2: at_least(self.accel_m_s2, 0.5),
            turn_rad_s: at_least(self.turn_rad_s, 0.0),
            lean_rad: at_least(self.lean_rad, 0.05).min(1.2),
            hard_landing_m_s: at_least(self.hard_landing_m_s, 0.0),
            fast: self.fast.map(|f| FastFlight {
                accel_m_s2: at_least(f.accel_m_s2, 0.5),
                top_m_s: at_least(f.top_m_s, 1.0),
            }),
            by_hand: self.by_hand.checked(),
        }
    }
}

impl ByHand {
    /// A value that is no number does not limit.
    fn checked(self) -> Self {
        let or_all = |value: f64, least: f64, all: f64| {
            if value.is_nan() {
                all
            } else {
                value.max(least)
            }
        };
        Self {
            thrust_share: or_all(self.thrust_share, 0.01, 1.0).min(1.0),
            accel_m_s2: or_all(self.accel_m_s2, 0.5, f64::INFINITY),
            top_m_s: or_all(self.top_m_s, 1.0, f64::INFINITY),
            easy_accel_m_s2: or_all(self.easy_accel_m_s2, 0.5, f64::INFINITY),
            easy_m_s: or_all(self.easy_m_s, 1.0, f64::INFINITY),
        }
    }
}

impl ShipBox {
    /// Signed distance from `p` to the box, negative inside.
    pub fn distance_m(&self, p: DVec3) -> f64 {
        let q = (p - self.centre_m).abs() - self.half_m;
        q.max(DVec3::ZERO).length() + q.max_element().min(0.0)
    }

    pub fn holds(&self, p: DVec3) -> bool {
        self.distance_m(p) <= 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_distance_to_a_box_is_signed() {
        let b = ShipBox {
            centre_m: DVec3::X,
            half_m: DVec3::new(1.0, 2.0, 3.0),
        };
        assert_eq!(b.distance_m(DVec3::X), -1.0);
        assert_eq!(b.distance_m(DVec3::new(5.0, 6.0, 0.0)), 5.0);
        assert!(b.holds(DVec3::new(2.0, 2.0, 3.0)));
    }
}
