//! The planet as the ships feel it (D89): gravity, air, water and the height of the ground.

use std::sync::Arc;

use glam::DVec3;
use vx_core::{JobSystem, PlanetParams, WorldConfig};
use vx_physics::Surroundings;
use vx_worldgen::PlanetSampler;

use crate::scene::edits::EditLog;

const SEA_LEVEL_DENSITY_KG_M3: f64 = 1.225;
/// A river counts up to where its bank stands this high over its water: beyond, land may lie
/// lower than the river without being wet.
const BANK_M: f64 = 4.0;

/// Looks at the field that bring a height onto its surface.
const SURFACE_LOOKS: u32 = 3;
/// Least change of the field per metre of height that still points to the surface.
const MIN_RISE: f64 = 0.2;
const MAX_CORRECTION_M: f64 = 2.0;

/// Points this near a ship's origin have the ship's water.
const SHIP_REACH_M: f64 = 40.0;

/// What the flight reads of a scene.
pub(crate) struct Terrain<'a> {
    pub sampler: &'a Arc<PlanetSampler>,
    pub planet: &'a PlanetParams,
    pub config: &'a WorldConfig,
    pub edits: &'a EditLog,
    pub jobs: &'a JobSystem,
}

impl Terrain<'_> {
    /// Height of `p` over the ground straight below, without edits. The sampler's height alone
    /// leaves out the fine detail of the field that the chunks hold, so the height is brought
    /// onto the field's surface: a ship lands by this and stands on the chunks. Cheap where the
    /// sampler's tiles are warm, about ten times as dear where a fast ship reaches new ones.
    pub fn above_ground_m(&self, p: DVec3) -> f64 {
        let up = p.normalize_or_zero();
        let off = |r: f64| self.sampler.sample(up * r, 0).0;
        let mut last = self.sampler.radius_m() + self.sampler.height_m(p);
        let mut last_off = off(last);
        let mut ground = last - last_off;
        for _ in 0..SURFACE_LOOKS {
            let now_off = off(ground);
            let rise = (now_off - last_off) / (ground - last);
            (last, last_off) = (ground, now_off);
            // Along a cliff the field hardly changes with the height.
            if now_off.abs() < 0.01 || !(MIN_RISE..=2.0).contains(&rise) {
                break;
            }
            ground -= (now_off / rise).clamp(-MAX_CORRECTION_M, MAX_CORRECTION_M);
        }
        p.length() - ground
    }

    /// Distance of the water's surface over or under `p` from the planet's centre.
    pub fn water_radius_m(&self, p: DVec3) -> Option<f64> {
        let river = self.sampler.river_at(p).filter(|r| r.depth_m > -BANK_M);
        let standing = self.sampler.water_level_m(p);
        let level = standing.into_iter().chain(river.map(|r| r.surface_m));
        level.reduce(f64::max).map(|h| h + self.sampler.radius_m())
    }
}

/// The surroundings of one step.
pub(crate) struct Around<'a> {
    terrain: &'a Terrain<'a>,
    /// The water of each ship: its place and the radius of the surface there. The physics asks at
    /// many points of a ship, and a ship is small against the bend of the surface.
    waters: &'a [(DVec3, Option<f64>)],
    scale_height_m: f64,
}

impl<'a> Around<'a> {
    pub fn new(terrain: &'a Terrain<'a>, waters: &'a [(DVec3, Option<f64>)]) -> Self {
        let air = &terrain.planet.atmosphere;
        let depth_m = air.height_fraction * terrain.planet.radius_m();
        Self {
            terrain,
            waters,
            scale_height_m: depth_m * air.rayleigh_scale_height_fraction,
        }
    }
}

/// The exponential function for air densities. The one of the standard library may differ in its
/// last bits between machines, and a flight must not (rule 8).
fn exp(x: f64) -> f64 {
    let small = x.clamp(-40.0, 40.0) / 1024.0;
    let mut power = 1.0 + small * (1.0 + small / 2.0 * (1.0 + small / 3.0 * (1.0 + small / 4.0)));
    for _ in 0..10 {
        power *= power;
    }
    power
}

impl Surroundings for Around<'_> {
    fn gravity_m_s2(&self, p_m: DVec3, _: DVec3) -> DVec3 {
        let planet = self.terrain.planet;
        let share = planet.radius_m() / p_m.length().max(1.0);
        p_m.normalize_or_zero() * -(planet.surface_gravity_m_s2 * share * share)
    }

    fn air_density_kg_m3(&self, p_m: DVec3) -> f64 {
        let height_m = p_m.length() - self.terrain.planet.radius_m();
        SEA_LEVEL_DENSITY_KG_M3 * exp(-height_m / self.scale_height_m)
    }

    fn above_water_m(&self, p_m: DVec3) -> Option<f64> {
        let far = |w: &&(DVec3, Option<f64>)| w.0.distance_squared(p_m);
        let near = self.waters.iter().min_by(|a, b| far(a).total_cmp(&far(b)));
        let radius_m = match near {
            Some(near) if far(&near) < SHIP_REACH_M * SHIP_REACH_M => near.1,
            // A look ahead of the ship, where other water may lie.
            _ => self.terrain.water_radius_m(p_m),
        };
        Some(p_m.length() - radius_m?)
    }

    fn above_ground_m(&self, p_m: DVec3) -> f64 {
        self.terrain.above_ground_m(p_m)
    }
}

#[cfg(test)]
mod tests;
