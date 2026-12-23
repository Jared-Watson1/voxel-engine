//! The stand field (D71, amending D59): where the climate lets trees grow, how many stand there,
//! how old they are and which species they are, as a pure function of the direction, the site
//! and the seed (D5).
//!
//! The climate gives a closed forest support (the ground moisture against a threshold rising
//! with the warmth, the tree line, the slope, the D54 ridge value). A two octave stand noise at
//! `FloraParams::stand_scale_m`, mapped to a nearly uniform value, splits the land: where the
//! support is full, all but `FloraParams::clearing_share` of it is forest; where the support is
//! partial, a proportionally smaller share is, so dry ground and ground near the tree line hold
//! groves and lone trees instead of a thin even spread. Inside a forest the density rises from
//! open woodland at the edge to a closed core, broken by groves at a quarter of the stand scale.
//! A disturbance field at `FloraParams::disturbance_scale_m` (fire, windthrow) and slides on
//! steep ground clear patches and leave young regrowth around them. The age follows a slow
//! noise and the disturbance; the species follow the climate's shares through a selector at half
//! the stand scale, so neighbouring trees share their species. After the patch and gap dynamics
//! of forest ecology (Watt 1947; Turner 1989 on disturbance patches), as a static field.

use glam::DVec3;

use super::grid::{fbm2, smoothstep, value_noise};
use super::scatter::{Ground, Rules, Site};
use crate::seed::{STREAM_STAND, derive_seed64};

/// Tree species a stand mixes: conifer, broadleaf, acacia (cacti follow the desert sand).
pub(crate) const STAND_SPECIES: usize = 3;

/// Half width of a forest edge in the stand value (0 to 1): about 25 m at the default stand
/// scale, where the value changes by about 1 over 400 to 500 m.
const EDGE_U: f64 = 0.03;
/// Stand values over the edge threshold where the open woodland of a forest's fringe ends and
/// where the closed core begins.
const WOODLAND_U: f64 = 0.25;
const CORE_U: f64 = 0.6;
/// Density of the open woodland of a forest's fringe over the closed core's, between its groves.
const OPEN_WOODLAND: f64 = 0.1;
/// Share of the land the recent disturbance patches clear (fire, windthrow), and the share
/// the regrowth around them covers (the patches included).
const RECENT_SHARE: f64 = 0.1;
const YOUNG_SHARE: f64 = 0.3;
/// Density of lone trees outside the forests where the climate supports some but not a closed
/// forest (dry ground, high ground near the tree line); the meadows of wet forest land hold none.
const LONE: f64 = 0.03;
/// Acceptance of a tree in a closed forest at cover 1 (D59: a 7 m grid at 0.92 leaves gaps
/// between crowns).
pub(crate) const CLOSED: f64 = 0.92;
/// Wavelengths of the groves, the age and the species patches over the stand scale.
const GROVE_SCALE: f64 = 0.25;
const AGE_SCALE: f64 = 0.8;
const SPECIES_SCALE: f64 = 0.5;
/// Wavelength of the slide patches over the disturbance scale.
const SLIDE_SCALE: f64 = 0.1;
/// Gain of the rational map from [`fbm2`] to a nearly uniform value: fitted to 40,000 samples,
/// the map's distribution is within 0.04 of uniform everywhere.
const UNIFORM_GAIN: f64 = 3.5;

/// The seeds of the stand fields, derived once per world.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StandSeeds {
    stand: u64,
    grove: u64,
    disturbance: u64,
    slide: u64,
    age: u64,
    species: u64,
}

impl StandSeeds {
    pub(crate) fn new(seed: u64) -> Self {
        let s = |k: u64| derive_seed64(seed, STREAM_STAND + k);
        Self {
            stand: s(0),
            grove: s(0) ^ 0x0067_726f_7665,
            disturbance: s(1),
            slide: s(1) ^ 0x0073_6c69_6465,
            age: s(2),
            species: s(3),
        }
    }
}

/// The forest at one place.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Stand {
    /// Acceptance probability of a tree candidate there (the scatter's tree density).
    pub(crate) density: f32,
    /// 0 for a fresh regrowth to 1 for an old stand.
    pub(crate) age: f32,
    /// Shares of conifer, broadleaf and acacia among the trees, summing to 1.
    pub(crate) species_mix: [f32; STAND_SPECIES],
    /// The species selector, nearly uniform in 0 to 1 and the same for neighbouring trees.
    pub(crate) pick: f32,
    /// Closed forest over the ground, 0 to 1: the shade the ground plants thin under.
    pub(crate) canopy: f32,
    /// 1 on a forest's mantle (the band just outside its edge) and in a recent disturbance,
    /// where shrubs crowd.
    pub(crate) edge: f32,
}

impl Stand {
    /// Nothing grows.
    pub(crate) const BARE: Stand = Stand {
        density: 0.0,
        age: 0.0,
        species_mix: [0.0, 1.0, 0.0],
        pick: 0.5,
        canopy: 0.0,
        edge: 0.0,
    };
}

/// A value of [`fbm2`] or [`value_noise`] times `gain` mapped to 0 to 1 by a rational sigmoid
/// (square roots only, D5).
#[inline]
fn uniform(n: f64, gain: f64) -> f64 {
    let r = gain * n;
    0.5 + 0.5 * r / (1.0 + r * r).sqrt()
}

/// What the cover of trees is at a place, without the age and species.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Cover {
    /// Acceptance probability of a tree candidate.
    pub(crate) density: f64,
    /// Closed forest over the ground, 0 to 1.
    pub(crate) canopy: f64,
    pub(crate) edge: f64,
    /// 0 to 1: regrowth after a disturbance.
    young: f64,
    /// 0 to 1: recently cleared.
    recent: f64,
    /// Position in the forest, 0 at the edge to 1 in the core.
    interior: f64,
}

impl Cover {
    const NONE: Cover = Cover {
        density: 0.0,
        canopy: 0.0,
        edge: 0.0,
        young: 0.0,
        recent: 0.0,
        interior: 0.0,
    };
}

/// The cover of trees along the unit direction `dir` at `site`: the density the scatter accepts
/// tree candidates against and the closed canopy the far terrain draws.
pub(crate) fn cover_at(dir: DVec3, site: &Site, rules: &Rules) -> Cover {
    let params = rules.params();
    let cover = params.cover;
    match site.ground {
        Ground::Grass(_) => {
            let seeds = rules.stand_seeds();
            // The place on the mean sphere, so a vertex of a coarse chunk and a plant on the
            // level 0 surface read the same stand.
            let q = dir * rules.radius_m();
            let support = rules.forest_support(site);
            let savanna = rules.savanna(site, support);
            let slope = rules.slope_factor(site.slope);
            if support <= 0.0 {
                return Cover {
                    density: cover * savanna * slope,
                    ..Cover::NONE
                };
            }
            let u = uniform(fbm2(seeds.stand, q, params.stand_scale_m), UNIFORM_GAIN);
            let threshold = 1.0 - support * (1.0 - params.clearing_share);
            let forest = smoothstep(threshold - EDGE_U, threshold + EDGE_U, u);
            let interior = smoothstep(threshold + WOODLAND_U, threshold + CORE_U, u);
            let grove = uniform(
                fbm2(seeds.grove, q, GROVE_SCALE * params.stand_scale_m),
                UNIFORM_GAIN,
            );
            let groves = smoothstep(0.6, 0.8, grove);
            let d = uniform(
                fbm2(seeds.disturbance, q, params.disturbance_scale_m),
                UNIFORM_GAIN,
            );
            let steep = smoothstep(0.45, 0.9, site.slope / rules.plant_slope());
            let slide = if steep > 0.0 {
                let n = value_noise(seeds.slide, q / (SLIDE_SCALE * params.disturbance_scale_m));
                steep * smoothstep(0.62, 0.75, uniform(n, 2.6))
            } else {
                0.0
            };
            let recent =
                smoothstep(1.0 - RECENT_SHARE - 0.01, 1.0 - RECENT_SHARE + 0.01, d).max(slide);
            let young = smoothstep(1.0 - YOUNG_SHARE, 1.0 - RECENT_SHARE, d).max(slide);
            let closed = interior.max(groves);
            let canopy = forest * (OPEN_WOODLAND + (1.0 - OPEN_WOODLAND) * closed) * (1.0 - recent);
            let lone = LONE
                * smoothstep(0.02, 0.2, support)
                * (1.0 - smoothstep(0.5, 0.9, support))
                * (1.0 - forest);
            let mantle = smoothstep(threshold - 0.12, threshold - EDGE_U, u)
                * (1.0 - smoothstep(threshold, threshold + 2.0 * EDGE_U, u))
                * smoothstep(0.05, 0.3, support);
            Cover {
                density: cover * (CLOSED * canopy + lone + savanna) * slope,
                canopy: canopy * slope,
                edge: mantle.max(recent * support),
                young,
                recent,
                interior,
            }
        }
        Ground::Sand => {
            let hot = smoothstep(16.0, 22.0, site.temperature_c);
            Cover {
                density: cover * 0.05 * hot * rules.slope_factor(site.slope),
                ..Cover::NONE
            }
        }
        _ => Cover::NONE,
    }
}

/// The stand along the unit direction `dir` at `site`: the tree density, the age, the species
/// mix and selector, the canopy and the edge. Pure (D5): the same for every chunk, level, thread
/// and visit order.
pub(crate) fn stand_at(dir: DVec3, site: &Site, rules: &Rules) -> Stand {
    let c = cover_at(dir, site, rules);
    if c.density <= 0.0 && c.edge <= 0.0 && c.canopy <= 0.0 {
        return Stand::BARE;
    }
    let params = rules.params();
    let seeds = rules.stand_seeds();
    let q = dir * rules.radius_m();
    let a = uniform(
        fbm2(seeds.age, q, AGE_SCALE * params.stand_scale_m),
        UNIFORM_GAIN,
    );
    // Old in the cores of undisturbed stands, young in the regrowth and on the edges.
    let age = (0.2 + 0.8 * a) * (0.75 + 0.25 * c.interior) * (1.0 - 0.75 * c.young.max(c.recent));
    let (conifer, acacia) = rules.tree_shares(site);
    let mix = [
        conifer,
        (1.0 - conifer) * (1.0 - acacia),
        (1.0 - conifer) * acacia,
    ];
    let pick = uniform(
        fbm2(seeds.species, q, SPECIES_SCALE * params.stand_scale_m),
        UNIFORM_GAIN,
    );
    Stand {
        density: c.density as f32,
        age: age.clamp(0.0, 1.0) as f32,
        species_mix: mix.map(|m| m as f32),
        pick: pick as f32,
        canopy: c.canopy as f32,
        edge: c.edge as f32,
    }
}

/// The species index into the mix for a tree with the per tree value `own` (0 to 1): the stand's
/// selector, blurred by a tenth so stands mix a little where two species meet.
pub(crate) fn species_of(stand: &Stand, own: f64) -> usize {
    let t = (f64::from(stand.pick) + 0.1 * (own - 0.5)).clamp(0.0, 1.0 - 1.0e-9);
    let mut sum = 0.0;
    for (k, &m) in stand.species_mix.iter().enumerate() {
        sum += f64::from(m);
        if t < sum {
            return k;
        }
    }
    // Rounding of the shares: the last species with a share.
    stand
        .species_mix
        .iter()
        .rposition(|&m| m > 0.0)
        .unwrap_or(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_uniform_map_spreads_the_noise_evenly() {
        let mut values: Vec<f64> = (0..20_000u64)
            .map(|k| {
                let h = crate::seed::splitmix64(k);
                let p = DVec3::new(
                    (h & 0xFFFF) as f64,
                    ((h >> 16) & 0xFFFF) as f64,
                    ((h >> 32) & 0xFFFF) as f64,
                ) * 0.0137;
                uniform(fbm2(7, p, 1.0), UNIFORM_GAIN)
            })
            .collect();
        values.sort_by(f64::total_cmp);
        let n = values.len() as f64;
        let worst = values
            .iter()
            .enumerate()
            .map(|(i, v)| (v - (i as f64 + 0.5) / n).abs())
            .fold(0.0, f64::max);
        assert!(worst < 0.06, "{worst}");
    }
}
