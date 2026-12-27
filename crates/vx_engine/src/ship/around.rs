//! The planet as the ships feel it (D89): gravity, air, water and the height of the ground.

use std::f64::consts::TAU;
use std::ops::RangeInclusive;
use std::sync::Arc;

use glam::DVec3;
use vx_core::{CancelToken, JobSystem, PlanetParams, WorldConfig};
use vx_physics::{Globe, Surroundings};
use vx_worldgen::PlanetSampler;

use crate::scene::edits::EditLog;

const SEA_LEVEL_DENSITY_KG_M3: f64 = 1.225;
/// A river counts up to where its bank stands this high over its water: beyond, land may lie
/// lower than the river without being wet.
const BANK_M: f64 = 4.0;

/// Looks at the field that bring a height onto its surface.
const SURFACE_LOOKS: u32 = 4;
/// Least and greatest change of the field per metre of height that still points to the surface.
const RISE: RangeInclusive<f64> = 0.2..=2.0;
const MAX_CORRECTION_M: f64 = 2.0;
/// This near the field a height is on the surface.
const ON_SURFACE_M: f64 = 0.01;

/// Ground is read in voxels of at most this share of its distance, up to [`COARSE_VOXEL_M`]. The
/// surfaces of the levels agree within decimetres there, and the sampler's tiles of a coarse level
/// are few and serve many looks, while every look at level 0 meets new ones.
const VOXEL_PER_M: f64 = 1.0 / 64.0;
const COARSE_VOXEL_M: f64 = 16.0;
/// A ship lower than this reads the ground under it at level 0.
const EXACT_BELOW_M: f64 = 500.0;
/// Over this height the ground is read in voxels of [`FAR_VOXEL_M`] and rivers are left out, with
/// a blend from the lower height on.
const FAR_M: RangeInclusive<f64> = 2_500.0..=3_000.0;
const FAR_VOXEL_M: f64 = 64.0;

/// The turning of the planet acts in full from here up (D92), at the design default of 30 km of
/// air. Thinner air lowers it in proportion, but never under the highest ground.
const FREE_M: f64 = 25_000.0;
const FREE_SHARE_OF_AIR: f64 = 25.0 / 30.0;
/// Share of that height under which nothing of it is felt.
const HELD_SHARE: f64 = 2.0 / 25.0;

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
    /// Height of `p` over the ground straight below, without edits, on the surface of the field
    /// that the chunks hold: a ship lands by this and stands on the chunks.
    pub fn above_ground_m(&self, p: DVec3) -> f64 {
        p.length() - ground_radius_m(self.sampler, p.normalize_or_zero(), 0)
    }

    /// [`roughly_above_ground_m`] of the scene's planet.
    pub fn roughly_above_ground_m(&self, p: DVec3) -> f64 {
        roughly_above_ground_m(self.sampler, p)
    }

    /// Distance of the water's surface over or under `p` from the planet's centre.
    pub fn water_radius_m(&self, p: DVec3) -> Option<f64> {
        water_radius_m(self.sampler, p)
    }
}

impl Terrain<'_> {
    /// The planet as a thing to orbit (D92).
    pub fn globe(&self) -> Globe {
        let planet = self.planet;
        let radius_m = planet.radius_m();
        let ground_m = self.sampler.shell_at_m(0).1 - radius_m;
        let air_m = planet.atmosphere.top_m(radius_m);
        Globe {
            radius_m,
            mu_m3_s2: planet.gm_m3_s2(),
            // A planet with a positive period turns from +X towards -Z.
            spin_rad_s: DVec3::Y * (TAU / planet.rotation_period_s),
            clear_m: ground_m.max(self.edits.highest_m() - radius_m),
            free_m: (FREE_SHARE_OF_AIR * air_m).min(FREE_M).max(ground_m),
        }
    }
}

/// [`Terrain::water_radius_m`] of a sampler.
fn water_radius_m(sampler: &PlanetSampler, p: DVec3) -> Option<f64> {
    let river = (roughly_above_ground_m(sampler, p) < *FAR_M.end())
        .then(|| sampler.river_at(p))
        .flatten()
        .filter(|r| r.depth_m > -BANK_M);
    let standing = sampler.water_level_m(p);
    let level = standing.into_iter().chain(river.map(|r| r.surface_m));
    level.reduce(f64::max).map(|h| h + sampler.radius_m())
}

/// Distance of the surface of a level along `up` from the planet's centre. Between two heights the
/// field of the bare ground rises evenly, so two looks from the atlas's height find it; the detail
/// noise takes one or two more. Where that fails, along a cliff or a landmark, the search starts at
/// the sampler's own height, which is dear in a river valley.
fn ground_radius_m(sampler: &PlanetSampler, up: DVec3, level: u8) -> f64 {
    let near = sampler.radius_m() + sampler.atlas().elevation_m(up);
    surface_from(sampler, up, level, near, f64::INFINITY).unwrap_or_else(|_| {
        let near = sampler.radius_m() + sampler.height_m(up);
        surface_from(sampler, up, level, near, MAX_CORRECTION_M).unwrap_or_else(|best| best)
    })
}

/// Walks from the radius `near` to the surface, by at most `first_m` in the first correction. The
/// error is the best radius found.
fn surface_from(
    sampler: &PlanetSampler,
    up: DVec3,
    level: u8,
    near: f64,
    first_m: f64,
) -> Result<f64, f64> {
    let off = |r: f64| sampler.sample(up * r, level).0;
    let (mut last, mut last_off) = (near, off(near));
    if last_off.abs() < ON_SURFACE_M {
        return Ok(near);
    }
    let mut ground = last - last_off;
    let mut most_m = first_m;
    for _ in 0..SURFACE_LOOKS {
        let now_off = off(ground);
        if now_off.abs() < ON_SURFACE_M {
            return Ok(ground);
        }
        let rise = (now_off - last_off) / (ground - last);
        // Along a cliff the field hardly changes with the height.
        if !RISE.contains(&rise) {
            break;
        }
        (last, last_off) = (ground, now_off);
        ground -= (now_off / rise).clamp(-most_m, most_m);
        most_m = MAX_CORRECTION_M;
    }
    Err(ground)
}

/// Height over the smoothed ground of the atlas, off by up to some 200 m at a landmark. It costs
/// next to nothing.
fn roughly_above_ground_m(sampler: &PlanetSampler, p: DVec3) -> f64 {
    p.length() - sampler.radius_m() - sampler.atlas().elevation_m(p)
}

/// The coarsest level whose voxels are no larger than `voxel_m`.
fn level_of(sampler: &PlanetSampler, voxel_m: f64) -> u8 {
    let mut level = 0;
    let mut next_m = 2.0 * sampler.base_voxel_size_m();
    while next_m <= voxel_m {
        next_m *= 2.0;
        level += 1;
    }
    level
}

/// Height of `p` over the ground as a ship `away_m` from it sees it: the nearer the ship is to `p`
/// and to the ground, the finer.
fn seen_above_ground_m(sampler: &PlanetSampler, p: DVec3, away_m: f64) -> f64 {
    let rough_m = roughly_above_ground_m(sampler, p);
    let up = p.normalize_or_zero();
    let above =
        |voxel_m: f64| p.length() - ground_radius_m(sampler, up, level_of(sampler, voxel_m));
    let near = || {
        let seen_m = away_m.max(rough_m - EXACT_BELOW_M);
        above((seen_m * VOXEL_PER_M).min(COARSE_VOXEL_M))
    };
    let far = || above(FAR_VOXEL_M);
    let share = (rough_m - FAR_M.start()) / (FAR_M.end() - FAR_M.start());
    if share <= 0.0 {
        near()
    } else if share >= 1.0 {
        far()
    } else {
        near() * (1.0 - share) + far() * share
    }
}

/// Makes the tiles of ground that these points will be measured in, `away_m` from their ship. They
/// are made once and kept, and hold the same whoever makes them. Ends early once `token` is
/// cancelled.
pub(crate) fn make_ground(sampler: &PlanetSampler, points: &[(DVec3, f64)], token: &CancelToken) {
    for &(p, away_m) in points {
        if token.is_cancelled() {
            return;
        }
        seen_above_ground_m(sampler, p, away_m);
        water_radius_m(sampler, p);
    }
}

/// The planet without what lies on it, for questions between two steps too.
#[derive(Clone)]
pub(crate) struct Sky {
    sampler: Arc<PlanetSampler>,
    scale_height_m: f64,
    globe: Globe,
}

impl Sky {
    pub fn new(terrain: &Terrain) -> Self {
        let air = &terrain.planet.atmosphere;
        let depth_m = air.height_fraction * terrain.planet.radius_m();
        Self {
            sampler: Arc::clone(terrain.sampler),
            scale_height_m: depth_m * air.rayleigh_scale_height_fraction,
            globe: terrain.globe(),
        }
    }

    pub fn globe(&self) -> Globe {
        self.globe
    }
}

/// The surroundings of the ships at one moment.
pub(crate) struct Around<'a> {
    sky: &'a Sky,
    /// The water of each ship: its place and the radius of the surface there. The physics asks at
    /// many points of a ship, and a ship is small against the bend of the surface.
    waters: &'a [(DVec3, Option<f64>)],
}

impl<'a> Around<'a> {
    pub fn new(sky: &'a Sky, waters: &'a [(DVec3, Option<f64>)]) -> Self {
        Self { sky, waters }
    }

    /// The water of the ship nearest to `p` and its distance.
    fn nearest_ship(&self, p: DVec3) -> Option<(f64, Option<f64>)> {
        let ships = self.waters.iter().map(|w| (w.0.distance_squared(p), w.1));
        let (far_sq, water) = ships.min_by(|a, b| a.0.total_cmp(&b.0))?;
        Some((far_sq.sqrt(), water))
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
    fn gravity_m_s2(&self, p_m: DVec3, v_m_s: DVec3) -> DVec3 {
        let globe = &self.sky.globe;
        let r = p_m.length().max(1.0);
        let pull = p_m * (-globe.mu_m3_s2 / (r * r * r));
        let from_m = HELD_SHARE * globe.free_m;
        let share = ((r - globe.radius_m - from_m) / (globe.free_m - from_m)).clamp(0.0, 1.0);
        let share = share * share * (3.0 - 2.0 * share);
        // Centrifugal and Coriolis acceleration.
        let turning = globe.spin_rad_s.cross(p_m).cross(globe.spin_rad_s)
            + 2.0 * v_m_s.cross(globe.spin_rad_s);
        pull + share * turning
    }

    fn globe(&self) -> Option<Globe> {
        Some(self.sky.globe)
    }

    fn air_density_kg_m3(&self, p_m: DVec3) -> f64 {
        let height_m = p_m.length() - self.sky.globe.radius_m;
        SEA_LEVEL_DENSITY_KG_M3 * exp(-height_m / self.sky.scale_height_m)
    }

    fn above_water_m(&self, p_m: DVec3) -> Option<f64> {
        let radius_m = match self.nearest_ship(p_m) {
            Some((away_m, water)) if away_m < SHIP_REACH_M => water,
            // A look ahead of the ship, where other water may lie.
            _ => water_radius_m(&self.sky.sampler, p_m),
        };
        Some(p_m.length() - radius_m?)
    }

    fn above_ground_m(&self, p_m: DVec3) -> f64 {
        let away_m = self.nearest_ship(p_m).map_or(f64::INFINITY, |(m, _)| m);
        seen_above_ground_m(&self.sky.sampler, p_m, away_m)
    }
}

#[cfg(test)]
mod tests;
