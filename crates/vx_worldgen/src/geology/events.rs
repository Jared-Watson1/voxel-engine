//! Event lists of the geology layer (D67): volcano centres with their type and age, impact
//! craters with their diameter and age, and the ice caps. Pure functions of the seed, the planet
//! parameters and the tectonic fields; the landform recipes (D68, phase 2) turn them into
//! landmarks.
//!
//! Calibration (order of magnitude, to be cited when the volcano and crater recipes are built):
//! arc volcanoes stand 50 to 100 km apart behind the trench; craters follow a cumulative size
//! distribution `N(>D) ~ D^-2`, a thick atmosphere screens the small impactors and erosion
//! removes the old ones, so a light, dry, old world with thin air keeps many; crater size for a
//! given impact falls slowly with gravity (`g^-0.2`, pi scaling); erosion erases a crater in a
//! time that grows with its diameter and falls with the rain and the air (`crater_wear`).

use glam::DVec3;
use vx_core::PlanetParams;

use crate::atlas::SphereGraph;
use crate::atlas::hydrology::pow_det;
use crate::rock::Draw;
use crate::seed::{STREAM_EVENTS, derive_seed64};

use super::tectonics::{BoundaryClass, Hotspot, VertexTectonics};

/// Radius at which the spacings below hold; they scale with the radius.
const REFERENCE_RADIUS_M: f64 = 600_000.0;
/// Spacing of arc volcanoes along a convergent boundary at 600 km.
const ARC_SPACING_M: f64 = 90_000.0;
/// Distance band behind a convergent boundary where arc volcanoes stand, at 600 km.
const ARC_DISTANCE_M: (f32, f32) = (20_000.0, 75_000.0);
/// Least uplift share of an arc volcano's vertex.
const ARC_MIN_UPLIFT: f32 = 0.25;
/// Most arc volcanoes at a tectonic activity of 1.
const ARC_MAX: f64 = 24.0;
/// Spacing and count of rift fissures at 600 km and an activity of 1.
const FISSURE_SPACING_M: f64 = 150_000.0;
const FISSURE_MAX: f64 = 8.0;
/// Distance from a divergent boundary within which a rift fissure opens, at 600 km.
const FISSURE_DISTANCE_M: f32 = 25_000.0;
/// Track points of a hotspot that carry a (dead) shield volcano besides the active one.
const SHIELD_TRACK_POINTS: usize = 3;
/// Points of a hotspot track and the plate turn per step (radians per unit of Euler rate):
/// 0.05 rad (30 km at 600 km) per 10 Myr at a rate of 1.
pub(crate) const TRACK_POINTS: usize = 6;
const TRACK_TURN_PER_STEP: f64 = 0.05;
/// Hotspot age range, millions of years.
const HOTSPOT_AGE_MYR: (f64, f64) = (5.0, 90.0);
/// Craters of at least [`CRATER_MIN_DIAMETER_M`] a 600 km planet collects per Gyr at a
/// `crater_flux` of 1, before erosion removes any. Lunar maria collect a few times more
/// (Neukum, Ivanov and Hartmann 2001); the value is kept low so that the surviving craters are
/// the large, readable ones a planet's landmarks draw from (doubled when the craters under the sea
/// stopped counting as landmarks).
const CRATERS_PER_GYR: f64 = 1_200.0;
/// Earth's green Rayleigh optical depth (the default of `AtmosphereParams`).
const EARTH_RAYLEIGH_GREEN: f64 = 0.1085;
/// Smallest crater diameter listed under no air and the largest as a share of the radius,
/// metres; a thick atmosphere breaks up the small impactors, so the smallest listed diameter
/// grows with the square root of the Rayleigh column over Earth's.
const CRATER_MIN_DIAMETER_M: f64 = 1_500.0;
const CRATER_MAX_DIAMETER_SHARE: f64 = 0.2;
/// Most craters listed whatever the age.
const CRATER_MAX: usize = 400;
/// Exponent of crater size on gravity (pi scaling of the transient crater, about `g^-0.2`).
const CRATER_GRAVITY_EXPONENT: f64 = 0.2;
/// Time erosion takes to erase a crater one kilometre across on an Earth like world, Myr; the
/// time grows with the diameter (the depth grows with it). Calibrated on Earth's craters:
/// Meteor Crater (1.2 km, 50 kyr) fresh, the Ries (24 km, 15 Myr) a clear ring, Manicouagan
/// (about 100 km, 214 Myr) a worn ring lake, Vredefort (about 300 km, 2 Gyr) only its roots.
const ERASE_MYR_PER_KM: f64 = 5.0;
/// Least and most surface wear rate over Earth's (see [`surface_wear_rate`]).
const WEAR_RATE_RANGE: (f64, f64) = (0.003, 6.0);
/// Wear above which a crater is no longer listed.
const CRATER_MAX_WEAR: f64 = 0.9;

/// How fast the surface of a planet with `params` wears its landforms down, over Earth's: the
/// rain over the default's (`atlas.precipitation_m` over 3 m) times the air column (the green
/// Rayleigh depth over Earth's; wind and frost need air, and rain needs a column that holds
/// water). A thin dry sky keeps craters and cones sharp for billions of years (Mars), a thick wet
/// one erases them in millions (Earth's tropics).
pub(crate) fn surface_wear_rate(params: &PlanetParams) -> f64 {
    let water = params.atlas.precipitation_m / 3.0;
    let air = params.atmosphere.rayleigh_optical_depth[1] / EARTH_RAYLEIGH_GREEN;
    (water * air).clamp(WEAR_RATE_RANGE.0, WEAR_RATE_RANGE.1)
}

/// Wear of a crater `diameter_m` across that formed `age_myr` ago: 0 fresh, 1 erased.
pub(crate) fn crater_wear(diameter_m: f64, age_myr: f64, params: &PlanetParams) -> f64 {
    let erase = ERASE_MYR_PER_KM * (diameter_m * 1.0e-3) / surface_wear_rate(params);
    (age_myr / erase.max(1.0e-6)).clamp(0.0, 1.0)
}

/// The kind of a volcano, from its tectonic setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum VolcanoKind {
    /// A broad basaltic shield over a hotspot.
    Shield = 0,
    /// A steep stratovolcano of a subduction arc.
    Strato = 1,
    /// Fissure vents and flood lava of a rift.
    Fissure = 2,
}

impl VolcanoKind {
    /// The kind stored as `v`; unknown values read as [`VolcanoKind::Shield`].
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Strato,
            2 => Self::Fissure,
            _ => Self::Shield,
        }
    }
}

/// A volcano centre.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Volcano {
    /// Unit direction, body fixed frame.
    pub dir: DVec3,
    /// Its setting.
    pub kind: VolcanoKind,
    /// Time since its last activity, millions of years (0 is active).
    pub age_myr: f32,
    /// Relative size, 0 to 1.
    pub strength: f32,
}

/// An impact crater.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Crater {
    /// Unit direction of the centre, body fixed frame.
    pub dir: DVec3,
    /// Rim to rim diameter, metres.
    pub diameter_m: f32,
    /// Time since the impact, millions of years.
    pub age_myr: f32,
}

/// An ice cap: the ice biome of one hemisphere as a cap around its area weighted centre.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IceCap {
    /// Unit direction of the cap's centre.
    pub dir: DVec3,
    /// Angular radius of a cap of the same area, radians.
    pub angular_radius: f32,
    /// Share of the planet's surface under it.
    pub share: f32,
}

/// The event lists of a planet.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Events {
    /// Volcano centres: arc stratovolcanoes, hotspot shields (the active one first, then the
    /// dead ones along its track), rift fissures.
    pub volcanoes: Vec<Volcano>,
    /// Impact craters in seed order.
    pub craters: Vec<Crater>,
    /// Ice caps, at most one per hemisphere.
    pub ice: Vec<IceCap>,
}

/// The hotspot list with ages, strengths and tracks for the hotspot directions of the uplift
/// stage, carried by the plates under them.
pub(crate) fn hotspots(
    graph: &SphereGraph,
    dirs: &[DVec3],
    plate: &[u8],
    poles: &[(DVec3, f64)],
    seed: u64,
) -> Vec<Hotspot> {
    let mut draw = Draw(derive_seed64(seed, STREAM_EVENTS));
    dirs.iter()
        .map(|&dir| {
            let age_myr = draw.range(HOTSPOT_AGE_MYR.0, HOTSPOT_AGE_MYR.1) as f32;
            let strength = draw.range(0.6, 1.0) as f32;
            let p = usize::from(plate[graph.vertex_near(dir) as usize]);
            let (pole, rate) = poles.get(p).copied().unwrap_or((DVec3::Z, 0.0));
            // The plate run backwards: small rotation steps about its pole, renormalised (no
            // trigonometry, D13).
            let mut track = Vec::with_capacity(TRACK_POINTS);
            let mut v = dir;
            let steps = 8;
            let turn = -rate * TRACK_TURN_PER_STEP / f64::from(steps);
            for _ in 0..TRACK_POINTS {
                for _ in 0..steps {
                    v = (v + turn * pole.cross(v)).normalize();
                }
                track.push(v);
            }
            Hotspot {
                dir,
                age_myr,
                strength,
                track,
            }
        })
        .collect()
}

/// Greedy selection of the vertices in `order` (best first) at least `spacing_m` apart, at most
/// `max` of them.
fn spaced(graph: &SphereGraph, order: &[u32], spacing_m: f64, max: usize) -> Vec<u32> {
    let cos_limit = 1.0 - 0.5 * (spacing_m / graph.radius_m) * (spacing_m / graph.radius_m);
    let mut out: Vec<u32> = Vec::new();
    for &v in order {
        if out.len() >= max {
            break;
        }
        let d = graph.dirs[v as usize];
        if out
            .iter()
            .all(|&u| graph.dirs[u as usize].dot(d) < cos_limit)
        {
            out.push(v);
        }
    }
    out
}

/// Volcanoes and craters (the ice caps come after the climate, [`ice_caps`]).
pub(crate) fn events(
    graph: &SphereGraph,
    t: &VertexTectonics,
    elevation_m: &[f64],
    params: &PlanetParams,
    seed: u64,
) -> Events {
    let scale = graph.radius_m / REFERENCE_RADIUS_M;
    let activity = params.tectonic_activity;
    let mut draw = Draw(derive_seed64(seed, STREAM_EVENTS ^ 0x5157));
    let mut volcanoes = Vec::new();

    // Arc stratovolcanoes: behind convergent boundaries where the uplift is strong.
    let mut arc: Vec<u32> = (0..graph.len() as u32)
        .filter(|&v| {
            let v = v as usize;
            t.class[v] == BoundaryClass::Convergent as u8
                && t.uplift[v] >= ARC_MIN_UPLIFT
                && (ARC_DISTANCE_M.0 * scale as f32..=ARC_DISTANCE_M.1 * scale as f32)
                    .contains(&t.distance_m[v])
        })
        .collect();
    arc.sort_by(|&a, &b| {
        t.uplift[b as usize]
            .total_cmp(&t.uplift[a as usize])
            .then(a.cmp(&b))
    });
    let arc_max = (ARC_MAX * activity).round() as usize;
    for v in spaced(graph, &arc, ARC_SPACING_M * scale, arc_max) {
        volcanoes.push(Volcano {
            dir: graph.dirs[v as usize],
            kind: VolcanoKind::Strato,
            age_myr: draw.range(0.0, 3.0) as f32,
            strength: t.uplift[v as usize].clamp(0.0, 1.0),
        });
    }

    // Hotspot shields: the active one over the plume, dead ones along the track.
    for h in &t.hotspots {
        volcanoes.push(Volcano {
            dir: h.dir,
            kind: VolcanoKind::Shield,
            age_myr: 0.0,
            strength: h.strength,
        });
        for (k, &d) in h.track.iter().take(SHIELD_TRACK_POINTS).enumerate() {
            volcanoes.push(Volcano {
                dir: d,
                kind: VolcanoKind::Shield,
                age_myr: Hotspot::TRACK_STEP_MYR * (k as f32 + 1.0),
                strength: h.strength * (0.85 - 0.15 * k as f32),
            });
        }
    }

    // Rift fissures: next to divergent boundaries on land.
    let rift: Vec<u32> = (0..graph.len() as u32)
        .filter(|&v| {
            let v = v as usize;
            t.class[v] == BoundaryClass::Divergent as u8
                && t.continental[v]
                && elevation_m[v] > 0.0
                && t.distance_m[v] <= FISSURE_DISTANCE_M * scale as f32
        })
        .collect();
    let fissure_max = (FISSURE_MAX * activity).round() as usize;
    for v in spaced(graph, &rift, FISSURE_SPACING_M * scale, fissure_max) {
        volcanoes.push(Volcano {
            dir: graph.dirs[v as usize],
            kind: VolcanoKind::Fissure,
            age_myr: draw.range(0.0, 10.0) as f32,
            strength: draw.range(0.3, 0.8) as f32,
        });
    }

    // Craters: the impacts over the surface age on a power law of sizes, kept while erosion
    // has not erased them (D68): many on old, dry, thin aired worlds, few and worn on wet ones.
    let tau = (params.atmosphere.rayleigh_optical_depth[1] / EARTH_RAYLEIGH_GREEN).max(0.0);
    let impacts = (CRATERS_PER_GYR * params.atlas.crater_flux * params.age_gyr * scale * scale)
        .round() as usize;
    let gravity = pow_det(
        PlanetParams::REFERENCE_GRAVITY_M_S2 / params.surface_gravity_m_s2,
        CRATER_GRAVITY_EXPONENT,
    );
    let min_d = CRATER_MIN_DIAMETER_M * tau.max(1.0).sqrt() * gravity;
    let max_d = CRATER_MAX_DIAMETER_SHARE * graph.radius_m;
    let mut craters = Vec::new();
    for _ in 0..impacts {
        let dir = draw.direction();
        // Cumulative N(>D) ~ D^-2 (the slope of the lunar production function between 1 and
        // 100 km, Neukum et al. 2001): D = D_min / sqrt(u).
        let u = draw.range(1.0e-4, 1.0);
        let d = (min_d / u.sqrt()).min(max_d);
        let age = draw.unit() * params.age_gyr * 1000.0;
        if craters.len() < CRATER_MAX && crater_wear(d, age, params) < CRATER_MAX_WEAR {
            craters.push(Crater {
                dir,
                diameter_m: d as f32,
                age_myr: age as f32,
            });
        }
    }
    Events {
        volcanoes,
        craters,
        ice: Vec::new(),
    }
}

/// The ice caps from per vertex ice flags and areas: per hemisphere (by the body y axis, north) the
/// area weighted mean direction of the ice and a cap of the same area.
pub(crate) fn ice_caps(dirs: &[DVec3], area_m2: &[f64], ice: &[bool]) -> Vec<IceCap> {
    let sphere: f64 = area_m2.iter().sum();
    let mut caps = Vec::new();
    for north in [true, false] {
        let mut sum = DVec3::ZERO;
        let mut area = 0.0;
        for ((d, a), &i) in dirs.iter().zip(area_m2).zip(ice) {
            if i && (d.y >= 0.0) == north {
                sum += *d * *a;
                area += a;
            }
        }
        if area <= 0.0 || sphere <= 0.0 {
            continue;
        }
        let share = area / sphere;
        // A cap of solid angle 2 pi (1 - cos r) covers the share 4 pi share: cos r = 1 - 2 share,
        // and the half angle form 2 sin(r / 2) = sqrt(2 (1 - cos r)) = 2 sqrt(share) gives r by
        // the chord without an inverse trigonometric call: r ~ chord (1 + chord^2 / 24).
        let chord = 2.0 * share.sqrt();
        let r = chord * (1.0 + chord * chord / 24.0);
        caps.push(IceCap {
            dir: sum.normalize_or(if north { DVec3::Y } else { DVec3::NEG_Y }),
            angular_radius: r as f32,
            share: share as f32,
        });
    }
    caps
}
