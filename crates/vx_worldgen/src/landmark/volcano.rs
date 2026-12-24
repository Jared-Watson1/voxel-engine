//! The volcano recipe (D68, R2): basaltic shields on hotspot tracks, steep stratocones behind
//! convergent boundaries, fissure ridges with lava fields on divergent rifts; summit calderas
//! and craters, breached cones, radial dissection with age.
//!
//! Process: a hotspot under a moving plate builds a broad shield of fluid basalt over the
//! plume, then the plate carries it away and the next one grows beside it, so a chain ages
//! from a fresh shield with a summit caldera and dark flows to low, dissected, vegetated ones
//! cut by amphitheatre valleys (the Hawaiian chain). Subduction melts feed viscous andesite
//! that stacks lava and ash into steep cones; a cone may collapse into a caldera that holds a
//! lake where the climate is wet (Crater Lake), or lose a flank to a landslide and keep a
//! horseshoe crater (Mount St Helens). Rifts erupt from fissures: a line of spatter cones over
//! sheets of flood lava (Laki). Rain and frost then cut radial gullies whose depth grows with
//! age and with the planet's wear rate (`geology::events::surface_wear_rate`); the snow line of
//! the climate caps tall summits (the terrain's material rule keeps snow over the recipe's
//! rock, see `PlanetSampler::landmark_material`).
//!
//! Gravity (D69): an edifice stands until the stress at its base reaches the strength of the
//! crust, so the height scales with `1 / g` like the relief; the flanks of a shield spread
//! further than the height grows, so the height over the width falls on a light world
//! (Olympus Mons on Mars at 0.38 g: about 22 km over a 600 km base, about 1:27; Mauna Loa about
//! 9 km from the sea floor over 120 km, about 1:13). Taken here as height over basal radius
//! `0.11 (g / g_ref)^0.5` for shields and `0.17 (g / g_ref)^0.5` for cones. Every summit stays
//! under the level shell limit (`RELIEF_SHELL_SHARE` of the radius) and within 1.25 times the
//! effective relief above its base (plus the sea's depth for an oceanic shield).
//!
//! Calibration:
//! - Shields about twenty times wider than tall, Mauna Loa 120 km across and about 9 km from the
//!   sea floor, calderas a twentieth (Mauna Loa, 6 by 3 km) to an eighth (Olympus Mons, 80 by
//!   60 km, 3 km deep) of the base, Olympus Mons' basal escarpment up to 8 km tall
//!   (<https://en.wikipedia.org/wiki/Shield_volcano>, <https://en.wikipedia.org/wiki/Olympus_Mons>).
//! - Composite cones: many grow to a critical height of about 1,200 m and widen, some grow into
//!   large cones (Grosse et al. 2009, Geology 37 (7), 651 to 654; Grosse et al. 2014, Bull.
//!   Volcanol., <https://link.springer.com/doi/10.1007/s00445-013-0784-4>); regular cones
//!   steepen towards the summit, an exponential like profile (Karatson et al. 2010, JVGR 193,
//!   171 to 181, <https://ui.adsabs.harvard.edu/abs/2010JVGR..193..171K>). Upper flanks held to
//!   0.75 of `PlanetParams::max_stable_slope`. Summit craters a few hundred metres deep (Fuji
//!   about 250 m); collapse calderas about a third of the cone's base wide (Mazama's caldera,
//!   8 by 10 km, 1.2 km deep), from general volcanology, not checked online.
//! - Dissection: young Hawaiian shields keep smooth flanks for a few hundred thousand years,
//!   Kauai at about 5 Myr is cut into valleys a kilometre deep; andesite cones are gullied
//!   within a few hundred thousand years (general volcanology, not checked online).
//!
//! Stage: pre hydrology, so rivers route around the cones and calderas hold lakes.
//!
//! [`LandmarkParams::values`] layout: 0 type (0 shield, 1 cone, 2 fissure), 1 height of the
//! main edifice above the base (m; for a fissure its cones), 2 basal radius (m; for a fissure
//! the half width of its lava field), 3 age (Myr), 4 caldera or crater radius over the basal
//! radius, 5 caldera depth (m), 6 edifice count (a shield chain, or a fissure's cones), 7 and 8
//! the chain, breach or rift axis as a unit vector in the east and north frame, 9 the spacing
//! of a chain (m; for a fissure its length, for a cone the breach length over the radius, 0
//! none), 10 the dissection time scale (Myr: dissection is `age / (age + scale)`), 11 the rock
//! family, 12 the cone profile exponent (a multiple of 0.5; for a shield the ice's carving, 0 none
//! to 1), 13 the basal escarpment drop over
//! the flank height there (0 none), 14 the elongation along the axis, 15 the foot level of the
//! edifice relative to the sea level (m: the mean ground around its foot, so an ocean shield
//! rises from the sea floor; absolute because a landmark's base is read after earlier recipes
//! of the stage wrote their forms). For a fissure slot 4 holds the lava thickness (m) and slot
//! 5 is unused.

use glam::{DVec2, DVec3};
use vx_core::PlanetParams;
use vx_voxel::Material;

use crate::atlas::hydrology::pow_det;
use crate::geology::Hotspot;
use crate::geology::events::{VolcanoKind, surface_wear_rate};
use crate::rock::{Draw, RockFamily};
use crate::seed::splitmix64;
use crate::simplex::open_simplex_2s_3d;

use super::{
    AtlasView, ElevationGrid, Landmark, LandmarkKind, LandmarkParams, LandmarkSite, MaterialQuery,
    Recipe, RecipeStage, TermPoint,
};

/// The volcano recipe.
pub struct Volcano;

/// Radius at which the counts and spacings hold.
const REFERENCE_RADIUS_M: f64 = 600_000.0;
/// Most volcanoes on a 600 km planet at density 1.
const MAX_COUNT: f64 = 24.0;
/// Most cones and fissures among the candidates on a 600 km planet (the shields of the hotspots
/// always compete), so the kinds mix.
const MAX_CONES: f64 = 14.0;
const MAX_FISSURES: f64 = 6.0;
/// Least spacing between two volcano landmarks at 600 km, metres.
const MIN_SPACING_M: f64 = 20_000.0;
/// Height over basal radius at the reference gravity: shields and cones.
const SHIELD_ASPECT: f64 = 0.11;
const CONE_ASPECT: f64 = 0.17;
/// Exponent of the aspect on gravity over the reference.
const ASPECT_GRAVITY_EXPONENT: f64 = 0.5;
/// Share of `volcano_height_m` a cone reaches at full strength.
const CONE_HEIGHT_SHARE: f64 = 0.5;
/// Most a form rises over its nominal height (flow lobes and the blend with the ground).
const OVERSHOOT: f64 = 1.0 + 2.0 * LOBE_HEIGHT + 0.25 * BLEND_SHARE + 0.01;
/// Most edifices of a shield chain.
const MAX_CHAIN: usize = 4;
/// Dissection time scales at Earth's wear rate, Myr.
const SHIELD_DISSECTION_MYR: f64 = 3.0;
const CONE_DISSECTION_MYR: f64 = 0.6;
const FISSURE_DISSECTION_MYR: f64 = 2.0;
/// Most basal radius as a share of the planet radius.
const MAX_RADIUS_SHARE: f64 = 0.22;
/// The most the foot level raises the ground under an edifice, over the height.
const LEVEL_LIMIT: f64 = 0.1;
/// Width of the smooth maximum of the edifice and the ground, over the height.
const BLEND_SHARE: f64 = 0.04;
/// Ring of the foot level, in basal radii, and its sample count.
const FOOT_RING: f64 = 0.9;
const FOOT_SAMPLES: usize = 16;
/// Main valleys around a cone 14 km in radius, as the azimuth frequency of their noise.
const VALLEYS: f64 = 6.0;
/// Crater over basal radius above which a cone's summit is a collapse caldera, and its life
/// over the dissection time scale (the 1.2 Myr old Valles caldera still has its ring).
const COLLAPSE_SHARE: f64 = 0.15;
const CALDERA_OVER_DISSECTION: f64 = 12.0;
/// Thickness of the lava and ash the material rule lays over the edifice, metres: over a coarse
/// voxel, so the risers of the far levels show no soil from under it.
const BLANKET_M: f64 = 8.0;
/// Gully depth at full dissection over the height.
const GULLY_DEPTH: f64 = 0.1;
/// Dissection of a shield under ice at full carving: outlet glaciers cut a shield within a glacial
/// cycle or two, whatever its age (the ice capped shields of Iceland).
const ICE_DISSECTION: f64 = 0.35;
/// Degrees Celsius under the snow temperature, at half the shield's height, at which the ice's
/// carving is full.
const ICE_FULL_C: f64 = 8.0;
/// Relief of the lava on a flank: per octave the wavelength across the slope in metres and the
/// amplitude over the height. Flows, their levees and the gullies between them; three times as
/// long downslope as across.
const FLANK_OCTAVES: [(f64, f64); 3] = [(2_600.0, 0.009), (1_000.0, 0.004), (420.0, 0.0018)];
const FLANK_STRETCH: f64 = 3.0;
/// Cinder cones: one at most per cell of this many metres, the most a cone rises over the
/// shield's height and in metres, and its radius over its height (scoria rests at about 30
/// degrees, and wears to less).
const CINDER_CELL_M: f64 = 2_400.0;
const CINDER_SHARE: f64 = 0.05;
const CINDER_MAX_M: f64 = 190.0;
const CINDER_ASPECT: f64 = 2.4;
/// Most a cone's radius is over its height times the aspect.
const CINDER_RADIUS_SPREAD: f64 = 1.25;
/// Ranges (radii of the shield) between which cones stand.
const CINDER_RANGE: std::ops::Range<f64> = 0.22..0.88;
/// Chance of a cone in a cell on the rift zone's axis and far from it, and the zone's half width
/// over the shield's radius (the cones of Mauna Kea and Kohala line their rift zones).
const CINDER_ON_AXIS: f64 = 0.75;
const CINDER_OFF_AXIS: f64 = 0.06;
const CINDER_ZONE: f64 = 0.12;
/// Height of fresh flow lobes over the height (shields).
const LOBE_HEIGHT: f64 = 0.012;

#[inline(always)]
fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `x^p` for `p` a multiple of 0.5 between 0.5 and 8, without `powf` (D13).
#[inline(always)]
fn half_power(x: f64, p: f64) -> f64 {
    let whole = p.floor();
    let mut out = 1.0;
    let mut e = 0.0;
    while e < whole {
        out *= x;
        e += 1.0;
    }
    if p - whole > 0.25 {
        out *= x.max(0.0).sqrt();
    }
    out
}

/// The kind stored in a landmark.
fn kind_of(lm: &Landmark) -> VolcanoKind {
    VolcanoKind::from_u8(lm.params.values[0] as u8)
}

/// Dissection of an edifice `age_myr` old with time scale `scale_myr`: 0 fresh to 1.
#[inline(always)]
fn dissection(age_myr: f64, scale_myr: f64) -> f64 {
    age_myr / (age_myr + scale_myr.max(1.0e-6))
}

/// One edifice of a landmark in its frame.
#[derive(Debug, Clone, Copy)]
struct Edifice {
    centre: DVec2,
    height: f64,
    radius: f64,
    dissection: f64,
}

/// The values every evaluation reads.
struct Form {
    kind: VolcanoKind,
    height: f64,
    radius: f64,
    age: f64,
    caldera: f64,
    caldera_depth: f64,
    count: usize,
    axis: DVec2,
    spacing: f64,
    scale: f64,
    exponent: f64,
    scarp: f64,
    elongation: f64,
    breach: f64,
    ice: f64,
    lava: f64,
    foot: f64,
    seed: u64,
}

impl Form {
    fn of(lm: &Landmark) -> Self {
        let v = &lm.params.values;
        let mut axis = DVec2::new(f64::from(v[7]), f64::from(v[8]));
        if axis.length_squared() < 1.0e-9 {
            axis = DVec2::X;
        }
        let kind = kind_of(lm);
        let fissure = kind == VolcanoKind::Fissure;
        let cone = kind == VolcanoKind::Strato;
        Self {
            kind,
            height: f64::from(v[1]).max(1.0),
            radius: f64::from(v[2]).max(10.0),
            age: f64::from(v[3]).max(0.0),
            caldera: if fissure { 0.0 } else { f64::from(v[4]) },
            caldera_depth: f64::from(v[5]),
            count: (v[6] as usize).clamp(1, 8),
            axis: axis.normalize(),
            spacing: if cone { 0.0 } else { f64::from(v[9]) },
            scale: f64::from(v[10]),
            exponent: f64::from(v[12]).clamp(1.0, 4.0),
            scarp: f64::from(v[13]),
            elongation: f64::from(v[14]).max(1.0),
            breach: if cone { f64::from(v[9]) } else { 0.0 },
            ice: if kind == VolcanoKind::Shield {
                f64::from(v[12]).clamp(0.0, 1.0)
            } else {
                0.0
            },
            lava: if fissure { f64::from(v[4]) } else { 0.0 },
            foot: f64::from(v[15]),
            seed: lm.params.seed,
        }
    }

    /// The edifice `k` of a shield chain (k = 0 the active one at the centre) or of a cone.
    fn edifice(&self, k: usize) -> Edifice {
        let age = self.age + f64::from(Hotspot::TRACK_STEP_MYR) * k as f64;
        let d = dissection(age, self.scale);
        let shrink = 1.0 - 0.12 * k as f64;
        Edifice {
            centre: self.axis * (self.spacing * k as f64),
            // Old edifices subside and wear down.
            height: self.height * shrink * (1.0 - 0.35 * d),
            radius: self.radius * (1.0 - 0.05 * k as f64),
            dissection: d,
        }
    }

    /// Noise lanes at a point of an edifice `radius` wide: 0 the main valleys and 3 their
    /// tributaries (narrow in azimuth, long in range, so they run downslope and widen; both
    /// wander by a warp), 1 the flow lobes, 2 the caldera outline.
    fn noise(&self, k: usize, unit: DVec2, r: f64, radius: f64) -> [f64; 4] {
        let seed = (splitmix64(self.seed ^ k as u64) & 0x7fff_ffff) as i32;
        let q = unit * r;
        let w = open_simplex_2s_3d(
            seed ^ 0x2C6F,
            [q.x * 3.0, q.x * 3.0, q.x * 9.0, q.x * 9.0],
            [q.y * 3.0, q.y * 3.0, q.y * 9.0, q.y * 9.0],
            [5.0, 53.0, 71.0, 97.0],
        );
        let u = unit
            + DVec2::new(f64::from(w[0]), f64::from(w[1])) * 0.12
            + DVec2::new(f64::from(w[2]), f64::from(w[3])) * 0.04;
        // More valleys on a wider edifice, though each is wider as well.
        let f = (VALLEYS * (radius / 14_000.0).sqrt()).clamp(4.0, 16.0);
        let n = open_simplex_2s_3d(
            seed,
            [u.x * f, unit.x * 4.0, unit.x * 1.5, u.x * 2.3 * f],
            [u.y * f, unit.y * 4.0, unit.y * 1.5, u.y * 2.3 * f],
            [r * 0.8, r * 2.0 + 17.0, 31.0, r * 1.2 + 61.0],
        );
        [
            f64::from(n[0]),
            f64::from(n[1]),
            f64::from(n[2]),
            f64::from(n[3]),
        ]
    }

    /// Noise of a lava field's lobate edge at `rho` half widths along `unit`.
    fn edge_noise(&self, unit: DVec2, rho: f64) -> f64 {
        let seed = (splitmix64(self.seed ^ 9) & 0x7fff_ffff) as i32;
        let p = unit * (2.5 * rho);
        f64::from(open_simplex_2s_3d(seed, [p.x; 4], [p.y; 4], [47.0; 4])[0])
    }

    /// Whether the summit collapsed into a caldera (Crater Lake) and not a mere vent crater.
    fn collapsed(&self) -> bool {
        self.kind == VolcanoKind::Strato && self.caldera > COLLAPSE_SHARE
    }

    /// Local coordinates of `p` about an edifice, with the elongation along the axis.
    fn local(&self, p: DVec2, e: &Edifice) -> (DVec2, DVec2, f64) {
        let q = p - e.centre;
        let along = q.dot(self.axis) / self.elongation;
        let across = q.perp_dot(self.axis);
        let s = DVec2::new(along, across);
        let len = s.length();
        let unit = if len > 1.0e-6 { s / len } else { DVec2::X };
        (q, unit, len / e.radius.max(1.0))
    }

    /// Relative profile of a shield (1 at the summit, 0 at the foot) with its basal escarpment.
    fn shield_profile(&self, r: f64) -> f64 {
        if r >= 1.0 {
            return 0.0;
        }
        let x = 1.0 - r * r;
        let p = x * x.sqrt();
        if self.scarp > 0.0 {
            // Olympus Mons style: the flank stops at a cliff and an aureole of low lobes
            // continues beyond it.
            let at = 0.75;
            let drop = smoothstep(at - 0.015, at + 0.015, r);
            p * (1.0 - drop * self.scarp)
        } else {
            p
        }
    }

    /// Relative profile of a cone: concave, steepest under the summit.
    fn cone_profile(&self, r: f64) -> f64 {
        if r >= 1.0 {
            return 0.0;
        }
        // A rounded summit over the first percent.
        let rr = (r * r + 1.0e-4).sqrt() - 1.0e-2;
        half_power((1.0 - rr.max(0.0)).max(0.0), self.exponent)
    }

    /// Height of edifice `k` above the base at `p` (metres), and its relative height (0 to 1).
    /// `spacing_m` is the grid the form is sampled on: details it cannot hold are left out.
    fn edifice_height(&self, k: usize, p: DVec2, spacing_m: f64) -> (f64, f64) {
        let e = self.edifice(k);
        let (q, unit, r) = self.local(p, &e);
        if r >= 1.0 {
            return (0.0, 0.0);
        }
        let n = self.noise(k, unit, r, e.radius);
        let rel = match self.kind {
            VolcanoKind::Shield => self.shield_profile(r),
            _ => self.cone_profile(r),
        };
        let mut h = e.height * rel;
        // Fresh flow lobes on shields.
        if self.kind == VolcanoKind::Shield && e.dissection < 0.3 {
            let fresh = 1.0 - e.dissection / 0.3;
            h += fresh * LOBE_HEIGHT * e.height * n[1] * 4.0 * r * (1.0 - r);
        }
        // Radial gullies, deepest on the middle flanks, deeper with age.
        let carved = e.dissection.max(ICE_DISSECTION * self.ice);
        if carved > 0.02 {
            let cut = |x: f64, width: f64| {
                let v = (1.0 - x.abs() / width).max(0.0);
                0.5 * v * (1.0 + v)
            };
            let envelope = (4.0 * r * (1.0 - r)).clamp(0.0, 1.0);
            let valleys = cut(n[0], 0.5) + 0.3 * cut(n[3], 0.4);
            h -= carved * GULLY_DEPTH * e.height * envelope * valleys;
        }
        if self.kind == VolcanoKind::Shield {
            h += self.flank_relief(k, &e, unit, r, spacing_m);
            h = h.max(self.cinder_cones(k, &e, q, r, h, spacing_m));
        }
        // The summit caldera or crater, flat floored, on edifices still fresh enough to keep it.
        // A collapse caldera, kilometres wide, outlasts the gullies' time scale many times.
        let wear = if self.collapsed() {
            let ages = e.dissection / (1.0 - e.dissection).max(1.0e-6);
            ages / (ages + CALDERA_OVER_DISSECTION)
        } else {
            e.dissection
        };
        if self.caldera > 0.0 && wear < 0.6 {
            let keep = 1.0 - smoothstep(0.35, 0.6, wear);
            let rc = self.caldera * e.radius;
            let rim_rel = match self.kind {
                VolcanoKind::Shield => self.shield_profile(self.caldera),
                _ => self.cone_profile(self.caldera),
            };
            let mut pit_q = q;
            let mut floor = e.height * rim_rel - self.caldera_depth * keep;
            // A breached cone: the crater opens down one flank along the axis.
            if self.breach > 0.0 && k == 0 {
                let along = q.dot(self.axis).clamp(0.0, self.breach * e.radius);
                pit_q = q - self.axis * along;
                floor -= along * (e.height / e.radius) * self.exponent * 0.8;
            }
            let rho = pit_q.length() / rc.max(1.0) * (1.0 + 0.12 * n[2] + 0.06 * n[1]);
            let pit = 1.0 - smoothstep(0.8, 1.0, rho);
            h -= pit * (h - floor).max(0.0);
            if self.collapsed() {
                // A younger cone on the caldera floor, an island where a lake stands (Wizard
                // Island).
                let c = self.axis * (0.35 * rc);
                let t = 1.0 - (q - c).length() / (0.32 * rc).max(1.0);
                if t > 0.0 {
                    h += 0.7 * self.caldera_depth * keep * t.min(0.88);
                }
            }
        }
        (h, (h / e.height).clamp(0.0, 1.0))
    }

    /// The relief of the lava on a shield's flank at range `r` (radii) along `unit`, metres: a band limited
    /// noise in azimuth and range, long downslope, fading at the foot and the summit.
    fn flank_relief(&self, k: usize, e: &Edifice, unit: DVec2, r: f64, spacing_m: f64) -> f64 {
        let envelope = smoothstep(0.03, 0.15, r) * (1.0 - smoothstep(0.85, 1.0, r));
        if envelope <= 0.0 {
            return 0.0;
        }
        let seed = (splitmix64(self.seed ^ 0xF1A4 ^ k as u64) & 0x7fff_ffff) as i32;
        // Azimuth as a point of a ring half way down the flank, so a wave is its length across
        // there, narrower above and wider below, and never tears; the range runs up the ring's axis.
        let spread = 2.0 * r;
        let radial = r * e.radius;
        let mut out = 0.0;
        for (octave, (wavelength, amplitude)) in FLANK_OCTAVES.into_iter().enumerate() {
            // Whole where the grid has five nodes to the wave, gone at two and a half.
            let across = wavelength * spread;
            let keep = 1.0 - smoothstep(0.2 * across, 0.4 * across, spacing_m);
            if keep <= 0.0 {
                continue;
            }
            let s = unit * (0.5 * e.radius / wavelength);
            let n = f64::from(
                open_simplex_2s_3d(
                    seed.wrapping_add(octave as i32),
                    [s.x; 4],
                    [s.y; 4],
                    [radial / (wavelength * FLANK_STRETCH); 4],
                )[0],
            );
            // Rounded ridges with creases between them, as flows lie side by side.
            out += keep * amplitude * spread.min(1.0) * (1.0 - 2.0 * n.abs());
        }
        out * envelope * e.height
    }

    /// The top of the cinder cone at `q` over the edifice whose surface there is `ground`, or
    /// `ground` where none stands: hashed cells, denser along the rift zone.
    fn cinder_cones(
        &self,
        k: usize,
        e: &Edifice,
        q: DVec2,
        r: f64,
        ground: f64,
        spacing_m: f64,
    ) -> f64 {
        // Away from the ring of cones by more than a cone's radius, or on a grid too coarse for the
        // largest cone, there is nothing to look for.
        let reach = CINDER_MAX_M * CINDER_ASPECT * CINDER_RADIUS_SPREAD;
        let margin = reach / e.radius;
        if r < CINDER_RANGE.start - margin
            || r > CINDER_RANGE.end + margin
            || spacing_m >= 0.5 * reach
        {
            return ground;
        }
        let cell = (q / CINDER_CELL_M).floor();
        let mut top = ground;
        for dy in -1..=1 {
            for dx in -1..=1 {
                let c = cell + DVec2::new(f64::from(dx), f64::from(dy));
                let key = (c.x as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ (c.y as i64 as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
                let mut draw = Draw(splitmix64(self.seed ^ 0xC1DE ^ (k as u64) << 40 ^ key));
                let at =
                    (c + DVec2::new(draw.range(0.2, 0.8), draw.range(0.2, 0.8))) * CINDER_CELL_M;
                let zone = at.perp_dot(self.axis).abs() / (CINDER_ZONE * e.radius);
                let on = 1.0 - smoothstep(0.4, 1.0, zone);
                let chance = CINDER_OFF_AXIS + (CINDER_ON_AXIS - CINDER_OFF_AXIS) * on;
                if draw.unit() >= chance {
                    continue;
                }
                let height = (CINDER_SHARE * e.height).min(CINDER_MAX_M) * draw.range(0.35, 1.0);
                let radius = height * CINDER_ASPECT * draw.range(0.9, CINDER_RADIUS_SPREAD);
                let t = (q - at).length() / radius;
                // The centre's range in the elongated metric of `local`, as `r` is.
                let rel = DVec2::new(at.dot(self.axis) / self.elongation, at.perp_dot(self.axis))
                    .length()
                    / e.radius;
                if t >= 1.0 || !CINDER_RANGE.contains(&rel) {
                    continue;
                }
                // A straight flank to a rounded rim, and a bowl a third as deep as the cone inside.
                let flank = 1.0 - t;
                let bowl = 0.62 + 1.6 * t * t;
                let shape = flank.min(bowl).min(0.8) / 0.8;
                // Whole on fine grids, gone where the grid has under two nodes to the radius.
                let keep = 1.0 - smoothstep(0.25 * radius, 0.5 * radius, spacing_m);
                top = top.max(ground + height * shape * keep);
            }
        }
        top
    }

    /// A fissure's height above the ground (metres): a lava field with lobate fronts, a spatter
    /// rampart along the fissure and a row of cones.
    fn fissure_height(&self, p: DVec2) -> (f64, f64) {
        let half_len = 0.5 * self.spacing;
        let x = p.dot(self.axis);
        let y = p.perp_dot(self.axis);
        let len = p.length();
        let unit = if len > 1.0e-6 { p / len } else { DVec2::X };
        let ex = (x.abs() - half_len).max(0.0);
        let rho = ((ex * ex + y * y).sqrt()) / self.radius.max(1.0);
        let edge = self.edge_noise(unit, len / self.radius.max(1.0));
        let thickness = self.lava;
        let front = 1.0 - smoothstep(0.93, 1.0, rho + 0.12 * edge);
        let mut h = thickness * front;
        // The spatter rampart along the fissure.
        if x.abs() < half_len {
            let w = 250.0;
            let t = (1.0 - y.abs() / w).max(0.0);
            let ends = 1.0 - smoothstep(half_len - 2_000.0, half_len, x.abs());
            h += 0.2 * self.height * t * t * ends;
        }
        // The cones along the fissure.
        let mut draw = Draw(splitmix64(self.seed ^ 0xF155));
        let mut rel = front * 0.1;
        for k in 0..self.count {
            let along =
                -half_len + self.spacing * (k as f64 + draw.range(0.25, 0.75)) / self.count as f64;
            let off = draw.range(-150.0, 150.0);
            let ch = self.height * draw.range(0.4, 1.0);
            let cr = ch / CONE_ASPECT * 0.5;
            let c = self.axis * along + DVec2::new(-self.axis.y, self.axis.x) * off;
            let r = (p - c).length() / cr;
            if r < 1.0 {
                let mut hc = ch * (1.0 - r) * (1.0 - r);
                // A crater in each cone.
                let pit = 1.0 - smoothstep(0.16, 0.22, r);
                let floor = ch * 0.75;
                hc -= pit * (hc - floor).max(0.0);
                if hc > h {
                    h = hc;
                }
                rel = rel.max(hc / ch);
            }
        }
        (h, rel)
    }

    /// The form's height above its foot, its relative height, and how far inside the edifices
    /// the point lies (1 within 0.6 radii, 0 at the foot), and the dissection of the edifice
    /// that stands highest there.
    fn shape(&self, p: DVec2, spacing_m: f64) -> (f64, f64, f64, f64) {
        if self.kind == VolcanoKind::Fissure {
            let (h, rel) = self.fissure_height(p);
            return (h, rel, 0.0, dissection(self.age, self.scale));
        }
        let mut best = (0.0f64, 0.0f64, dissection(self.age, self.scale));
        let mut core = 0.0f64;
        for k in 0..self.count {
            let (h, rel) = self.edifice_height(k, p, spacing_m);
            let e = self.edifice(k);
            if h > best.0 {
                best = (h, rel, e.dissection);
            }
            let (_, _, r) = self.local(p, &e);
            core = core.max(1.0 - smoothstep(0.6, 1.0, r));
        }
        (best.0, best.1, core, best.2)
    }

    /// The far reach of the form from the centre, metres.
    fn reach_m(&self) -> f64 {
        match self.kind {
            VolcanoKind::Fissure => 0.5 * self.spacing + self.radius * 1.15,
            _ => self.spacing * (self.count as f64 - 1.0) + self.radius * self.elongation * 1.02,
        }
    }
}

/// Dissection under which fresh lava is too permeable to carry streams.
const PERMEABLE_DISSECTION: f64 = 0.4;

/// Whether the ground at unit direction `dir` is fresh lava of `lm` that carries no streams:
/// young basalt shields and lava fields are so permeable (open joints, rubbly flow tops) that
/// rain sinks in and the flanks have no permanent streams (Mauna Loa and Kilauea today); streams
/// appear as weathering seals the surface and dissection begins (Kohala, Kauai). From general
/// hydrology of Hawaii, not checked online. Cones of andesite, with ash beds, shed water and keep
/// theirs.
pub(crate) fn sheds_no_streams(lm: &Landmark, dir: DVec3, radius_m: f64) -> bool {
    if lm.kind != LandmarkKind::Volcano || dir.dot(lm.dir) <= 0.0 {
        return false;
    }
    let f = Form::of(lm);
    let at = lm.term_point(dir, radius_m, f64::from(lm.base_m));
    if at.distance_m >= lm.footprint_m {
        return false;
    }
    let p = DVec2::new(at.east_m, at.north_m);
    match f.kind {
        VolcanoKind::Shield => (0..f.count).any(|k| {
            let e = f.edifice(k);
            let (_, _, r) = f.local(p, &e);
            r < 0.95 && e.dissection < PERMEABLE_DISSECTION
        }),
        VolcanoKind::Fissure => {
            dissection(f.age, f.scale) < PERMEABLE_DISSECTION && f.fissure_height(p).0 > 1.0
        }
        VolcanoKind::Strato => false,
    }
}

/// The tallest edifice whose foot stands at `base_m` on a planet: its summit stays under the
/// effective relief, the highest the land reaches (which the level shells already hold), so a
/// volcano is the planet's highest mountain at most and as tall as the gravity lets the crust
/// carry (Olympus Mons on Mars, Mauna Kea from the sea floor on Earth). `params` are the
/// effective ones the atlas pipeline hands the recipes, whose `relief_m` already carries the
/// gravity (D69). Within the landmarks' height range budget as well
/// ([`super::height_range_budget_m`]), over the edifice's height bounds per metre of height.
fn height_cap_m(params: &PlanetParams, base_m: f64) -> f64 {
    let budget = super::height_range_budget_m(params) / (OVERSHOOT + LEVEL_LIMIT + BLEND_SHARE);
    ((params.atlas.relief_m - 1.0 - base_m) / OVERSHOOT)
        .min(budget)
        .max(0.0)
}

/// The rift axis at vertex `v`: perpendicular to the gradient of the distance to the boundary,
/// in the tangent frame `(east, north)` of `dir`.
fn rift_axis(view: &AtlasView<'_>, v: usize, east: DVec3, north: DVec3) -> DVec2 {
    let d0 = view.boundary_distance_m(v);
    let mut g = DVec2::ZERO;
    for &u in view.neighbours(v) {
        let du = view.boundary_distance_m(u as usize) - d0;
        let t = view.dir(u as usize) - view.dir(v);
        g += DVec2::new(t.dot(east), t.dot(north)) * du;
    }
    if g.length_squared() < 1.0e-18 {
        return DVec2::X;
    }
    let g = g.normalize();
    DVec2::new(-g.y, g.x)
}

/// The mean atlas elevation on a ring of `ring_m` around `dir`: the foot level of an edifice.
fn foot_level(view: &AtlasView<'_>, dir: DVec3, ring_m: f64) -> f64 {
    let (east, north) = frame_of(dir);
    // Unit vectors around the circle from a rotation by a fixed step (no trigonometry, D13):
    // the step's cosine and sine for 16 samples.
    const C: f64 = 0.923_879_532_511_286_7;
    const S: f64 = 0.382_683_432_365_089_8;
    let mut u = DVec2::X;
    let mut sum = 0.0;
    for _ in 0..FOOT_SAMPLES {
        let p = dir * view.radius_m() + (east * u.x + north * u.y) * ring_m;
        sum += view.elevation_m(view.vertex_near(p.normalize()));
        u = DVec2::new(C * u.x - S * u.y, S * u.x + C * u.y);
    }
    sum / FOOT_SAMPLES as f64
}

/// The tangent frame of `dir` as [`Landmark::frame`] builds it.
fn frame_of(dir: DVec3) -> (DVec3, DVec3) {
    let lm = Landmark {
        id: 0,
        kind: LandmarkKind::Volcano,
        dir,
        footprint_m: 0.0,
        base_m: 0.0,
        score: 0.0,
        params: LandmarkParams::default(),
    };
    lm.frame()
}

impl Recipe for Volcano {
    fn kind(&self) -> LandmarkKind {
        LandmarkKind::Volcano
    }

    fn stage(&self) -> RecipeStage {
        RecipeStage::PreHydrology
    }

    fn max_count(&self, params: &PlanetParams) -> usize {
        let s = params.radius_m() / REFERENCE_RADIUS_M;
        ((MAX_COUNT * s * s).round() as usize).max(1)
    }

    fn min_spacing_m(&self, params: &PlanetParams) -> f64 {
        MIN_SPACING_M * params.radius_m() / REFERENCE_RADIUS_M
    }

    fn candidates(
        &self,
        view: &AtlasView<'_>,
        params: &PlanetParams,
        seed: u64,
    ) -> Vec<LandmarkSite> {
        let g_ratio = params.surface_gravity_m_s2 / PlanetParams::REFERENCE_GRAVITY_M_S2;
        let gravity = 1.0 / g_ratio;
        let aspect_g = pow_det(g_ratio, ASPECT_GRAVITY_EXPONENT);
        let wear = surface_wear_rate(params);
        let max_radius = MAX_RADIUS_SHARE * view.radius_m();
        let top = params.atlas.volcano_height_m * gravity;
        let mut out = Vec::new();

        // Shield chains on the hotspots.
        for (k, h) in view.hotspots().iter().enumerate() {
            let v = view.vertex_near(h.dir);
            let base = view.elevation_m(v);
            let mut draw = Draw(splitmix64(seed ^ 0x5417 ^ (k as u64) << 20));
            let aspect = SHIELD_ASPECT * aspect_g * draw.range(0.85, 1.15);
            let wanted = top * (0.55 + 0.45 * f64::from(h.strength));
            let foot = foot_level(view, h.dir, FOOT_RING * (wanted / aspect).min(max_radius));
            let height = wanted.min(height_cap_m(params, foot));
            if height < 200.0 {
                continue;
            }
            let radius = (height / aspect).min(max_radius);
            let (east, north) = frame_of(h.dir);
            let (axis, spacing, count) = match h.track.first() {
                Some(&t) => {
                    let off = t - h.dir;
                    let a = DVec2::new(off.dot(east), off.dot(north));
                    let spacing = a.length() * view.radius_m();
                    let count = (1 + h.track.len()).min(MAX_CHAIN);
                    (a.normalize_or(DVec2::X), spacing, count)
                }
                None => (DVec2::X, 0.0, 1),
            };
            // Chains of shields far apart compared with their size become separate islands;
            // keep the chain within two radii so the landmark stays one place.
            let count = if spacing > 0.0 {
                count.min(1 + (2.0 * radius / spacing).floor() as usize)
            } else {
                1
            };
            let caldera = draw.range(0.04, 0.09) * (1.0 + 0.5 * (gravity - 1.0).clamp(0.0, 1.0));
            let caldera_depth = (height * draw.range(0.03, 0.08)).max(60.0);
            let scarp = if gravity > 1.5 && draw.unit() < 0.7 * ((gravity - 1.5) / 1.0).min(1.0) {
                draw.range(0.6, 0.9)
            } else {
                0.0
            };
            // Ice carves the shields whose upper half lies under the snow line, near the poles or
            // high enough anywhere.
            let ice = {
                let a = &params.atlas;
                let cos2 = 1.0 - h.dir.y * h.dir.y;
                let sea =
                    a.pole_temperature_c + (a.equator_temperature_c - a.pole_temperature_c) * cos2;
                let half = (foot.max(0.0) + 0.5 * height) * 1.0e-3;
                let below = a.snow_temperature_c - (sea - a.lapse_rate_c_per_km * half);
                (below / ICE_FULL_C).clamp(0.0, 1.0)
            };
            let mut values = [0.0f32; 16];
            values[0] = f32::from(VolcanoKind::Shield as u8);
            values[1] = height as f32;
            values[2] = radius as f32;
            values[3] = 0.0;
            values[4] = caldera as f32;
            values[5] = caldera_depth as f32;
            values[6] = count as f32;
            values[7] = axis.x as f32;
            values[8] = axis.y as f32;
            values[9] = spacing as f32;
            values[10] = (SHIELD_DISSECTION_MYR / wear) as f32;
            values[11] = f32::from(RockFamily::Basalt as u8);
            values[12] = ice as f32;
            values[13] = scarp as f32;
            values[14] = draw.range(1.0, 1.35) as f32;
            values[15] = foot as f32;
            let lm = Form {
                kind: VolcanoKind::Shield,
                height,
                radius,
                age: 0.0,
                caldera,
                caldera_depth,
                count,
                axis,
                spacing,
                scale: 1.0,
                exponent: 2.0,
                scarp,
                elongation: f64::from(values[14]),
                breach: 0.0,
                ice: 0.0,
                lava: 0.0,
                foot: 0.0,
                seed: 0,
            };
            let land = if base > 0.0 { 0.3 } else { 0.0 };
            out.push(LandmarkSite {
                dir: h.dir,
                footprint_m: lm.reach_m(),
                score: (1.0 + land + 0.2 * f64::from(h.strength)) as f32,
                params: LandmarkParams {
                    seed: splitmix64(seed ^ 0x5E1D ^ k as u64),
                    values,
                },
            });
        }

        // Cones and fissures from the event list, the best of each kind.
        let mut cones: Vec<LandmarkSite> = Vec::new();
        let mut fissures: Vec<LandmarkSite> = Vec::new();
        for (k, e) in view.events().volcanoes.iter().enumerate() {
            if e.kind == VolcanoKind::Shield {
                continue;
            }
            let v = view.vertex_near(e.dir);
            let base = view.elevation_m(v);
            let mut draw = Draw(splitmix64(
                seed ^ (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            ));
            let strength = f64::from(e.strength);
            let age = f64::from(e.age_myr);
            let mut values = [0.0f32; 16];
            values[3] = age as f32;
            let (east, north) = frame_of(e.dir);
            let (footprint, score) = if e.kind == VolcanoKind::Strato {
                if base < -200.0 {
                    continue;
                }
                let aspect = CONE_ASPECT * aspect_g * draw.range(0.85, 1.2);
                let wanted =
                    top * CONE_HEIGHT_SHARE * (0.6 + 0.4 * strength) * draw.range(0.8, 1.1);
                let foot = foot_level(view, e.dir, FOOT_RING * (wanted / aspect).min(max_radius));
                let height = wanted.min(height_cap_m(params, foot));
                if height < 300.0 {
                    continue;
                }
                let radius = (height / aspect).min(max_radius);
                values[15] = foot as f32;
                let exponent = (0.75 * params.max_stable_slope() * radius / height).clamp(1.5, 3.0);
                let exponent = (exponent * 2.0).round() * 0.5;
                // Old cones collapse into calderas more often.
                let collapse = draw.unit() < 0.2 + 0.1 * age;
                let (caldera, depth, breach) = if collapse {
                    (draw.range(0.22, 0.32), height * draw.range(0.25, 0.4), 0.0)
                } else {
                    let breach = if draw.unit() < 0.3 {
                        draw.range(0.35, 0.6)
                    } else {
                        0.0
                    };
                    (
                        draw.range(0.04, 0.08),
                        height * draw.range(0.05, 0.09),
                        breach,
                    )
                };
                let mut axis = DVec2::new(draw.range(-1.0, 1.0), draw.range(-1.0, 1.0));
                if axis.length_squared() < 1.0e-6 {
                    axis = DVec2::X;
                }
                let axis = axis.normalize();
                values[0] = f32::from(VolcanoKind::Strato as u8);
                values[1] = height as f32;
                values[2] = radius as f32;
                values[4] = caldera as f32;
                values[5] = depth as f32;
                values[6] = 1.0;
                values[7] = axis.x as f32;
                values[8] = axis.y as f32;
                values[10] = (CONE_DISSECTION_MYR / wear) as f32;
                values[11] = f32::from(RockFamily::Andesite as u8);
                values[12] = exponent as f32;
                values[14] = draw.range(1.0, 1.15) as f32;
                values[9] = breach as f32;
                (
                    radius * f64::from(values[14]) * 1.02,
                    0.5 + 0.4 * strength * draw.range(0.7, 1.0),
                )
            } else {
                // A fissure along the rift.
                let scale = view.radius_m() / REFERENCE_RADIUS_M;
                let length = draw.range(18_000.0, 45_000.0) * scale;
                let half_width = draw.range(5_000.0, 12_000.0) * scale;
                // The lava and its cones share the room under the relief: the field drapes the
                // ground, so the room is taken at the site with a margin for its slopes.
                let room = 0.4 * height_cap_m(params, base);
                let cone = (draw.range(120.0, 380.0) * gravity.sqrt()).min(room);
                let axis = rift_axis(view, v, east, north);
                values[0] = f32::from(VolcanoKind::Fissure as u8);
                values[1] = cone as f32;
                values[2] = half_width as f32;
                values[6] = (3.0 + draw.unit() * 5.0).floor() as f32;
                values[7] = axis.x as f32;
                values[8] = axis.y as f32;
                values[9] = length as f32;
                values[10] = (FISSURE_DISSECTION_MYR / wear) as f32;
                values[11] = f32::from(RockFamily::Basalt as u8);
                values[4] = (draw.range(25.0, 90.0) * (0.5 + 0.5 * strength)).min(room) as f32;
                (0.5 * length + half_width * 1.15, 0.3 + 0.3 * strength)
            };
            let list = if e.kind == VolcanoKind::Strato {
                &mut cones
            } else {
                &mut fissures
            };
            list.push(LandmarkSite {
                dir: e.dir,
                footprint_m: footprint,
                score: score as f32,
                params: LandmarkParams {
                    seed: splitmix64(seed ^ 0x7C0E ^ (k as u64) << 8),
                    values,
                },
            });
        }
        let s = view.radius_m() / REFERENCE_RADIUS_M;
        for (mut list, max) in [(cones, MAX_CONES), (fissures, MAX_FISSURES)] {
            list.sort_by(|a, b| b.score.total_cmp(&a.score));
            list.truncate(((max * s * s).round() as usize).max(1));
            out.extend(list);
        }
        out
    }

    fn write_elevation(&self, grid: &mut ElevationGrid<'_>, lm: &Landmark) {
        let f = Form::of(lm);
        let mut raised = Vec::new();
        for v in grid.nodes_within(lm.dir, lm.footprint_m) {
            let at = lm.term_point(grid.dir(v), grid.radius_m(), grid.ground_m(v));
            let dh = self.height_term(lm, &at);
            grid.add_m(v, dh);
            if dh > 0.05 * f.height.max(f.lava) {
                raised.push(v);
            }
        }
        // The edifice is a province of its own lava: basalt for shields and fissures, layered
        // andesite and tuff for cones.
        let family = RockFamily::from_u8(lm.params.values[11] as u8).unwrap_or(RockFamily::Basalt);
        let datum = f64::from(lm.base_m) + f.height;
        if let Some(id) = grid.add_intrusion(family, lm.dir, datum, f.age as f32) {
            for v in raised {
                grid.set_province(v, id);
            }
        }
    }

    fn height_term(&self, lm: &Landmark, at: &TermPoint) -> f64 {
        if at.distance_m >= lm.footprint_m {
            return 0.0;
        }
        let f = Form::of(lm);
        let p = DVec2::new(at.east_m, at.north_m);
        let (h, _, inside, _) = f.shape(p, at.spacing_m);
        let t = (at.distance_m / lm.footprint_m - 0.92) / 0.08;
        let fade = 1.0 - smoothstep(0.0, 1.0, t);
        let (lo, hi) = self.height_bounds_m(lm);
        if f.kind == VolcanoKind::Fissure {
            // Lava drapes the ground it flows over.
            return (h * fade).clamp(lo, hi);
        }
        // The edifice stands on its foot level, which the ground meets at the foot: an ocean
        // shield rises from the sea floor, a cone on a slope from the mean ground around it.
        let foot = f.foot;
        let raise = (foot - at.ground_m).min(LEVEL_LIMIT * f.height);
        let target = at.ground_m + inside * raise + h;
        let k = BLEND_SHARE * f.height * inside;
        let h_max = target.max(at.ground_m);
        let blend = if k > 0.0 {
            let x = (k - (target - at.ground_m).abs()).max(0.0) / k;
            x * x * k * 0.25
        } else {
            0.0
        };
        ((h_max + blend - at.ground_m) * fade).clamp(lo, hi)
    }

    fn height_bounds_m(&self, lm: &Landmark) -> (f64, f64) {
        let f = Form::of(lm);
        if f.kind == VolcanoKind::Fissure {
            return (0.0, f.height * 1.3 + f.lava * 1.2);
        }
        (0.0, f.height * (OVERSHOOT + LEVEL_LIMIT + BLEND_SHARE))
    }

    fn material_term(&self, lm: &Landmark, q: &MaterialQuery) -> Option<Material> {
        if q.depth_m > BLANKET_M {
            return None;
        }
        let f = Form::of(lm);
        let p = DVec2::new(q.at.east_m, q.at.north_m);
        let (h, rel, _, d) = f.shape(p, q.at.spacing_m);
        if h <= 0.5 {
            return None;
        }
        let r = p.length() / f.radius;
        let unit = p.normalize_or(DVec2::X);
        // Streaks down the flank (two widths), patches, and the patches of a lava field.
        let n = {
            let s = (f.seed & 0x7fff_ffff) as i32;
            let (x, y) = (p / 400.0, p / 2_500.0);
            let k = (f.radius / 14_000.0).sqrt().clamp(0.5, 3.0);
            let (a, b) = (unit * (9.0 * k), unit * (26.0 * k));
            open_simplex_2s_3d(
                s,
                [a.x, b.x, x.x, y.x],
                [a.y, b.y, x.y, y.y],
                [r * 1.2, r * 2.0 + 13.0, 7.0, 0.5],
            )
            .map(f64::from)
        };
        // Fresh flows run from the summit in tongues that part downslope, over a share of the
        // flanks that shrinks with age; beside them lie older, greyer flows, and between those the
        // ground already carries soil and plants.
        let lava = || {
            let fresh = (1.0 - d / 0.25).clamp(0.0, 1.0);
            if f.kind == VolcanoKind::Fissure {
                1.4 * fresh - 0.55 - n[3]
            } else {
                let cover = fresh * 0.75 * (1.15 - 1.1 * r) - 0.8 * (1.0 - fresh);
                cover - (0.6 * n[0] + 0.35 * n[1] + 0.12 * n[2])
            }
        };
        let ragged = 0.2 * n[0] + 0.12 * n[1] + 0.05 * n[2];
        match f.kind {
            // Fresh lava: dark basalt the plants have not yet taken.
            VolcanoKind::Shield | VolcanoKind::Fissure if d < 0.25 && rel > 0.02 => {
                let fresh = lava();
                if fresh > 0.3 {
                    Some(Material::BASALT)
                } else if fresh > 0.0 {
                    Some(Material::ROCK)
                } else {
                    None
                }
            }
            // A fresh cone's upper slopes are loose ash and scoria.
            VolcanoKind::Strato if d < 0.35 && rel > 0.45 + ragged => Some(Material::GRAVEL),
            VolcanoKind::Strato if rel > 0.75 + ragged => Some(Material::ROCK),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn landmark(kind: VolcanoKind, height: f64, radius: f64, age: f64) -> Landmark {
        let mut values = [0.0f32; 16];
        values[0] = f32::from(kind as u8);
        values[1] = height as f32;
        values[2] = radius as f32;
        values[3] = age as f32;
        values[4] = if kind == VolcanoKind::Fissure {
            60.0
        } else {
            0.06
        };
        values[5] = (0.06 * height) as f32;
        values[6] = 1.0;
        values[7] = 1.0;
        values[9] = if kind == VolcanoKind::Fissure {
            30_000.0
        } else {
            0.0
        };
        values[10] = 1.0;
        values[11] = f32::from(RockFamily::Basalt as u8);
        values[12] = 2.5;
        values[14] = 1.0;
        values[15] = 500.0;
        let f = Form::of(&Landmark {
            id: 0,
            kind: LandmarkKind::Volcano,
            dir: DVec3::Z,
            footprint_m: 1.0,
            base_m: 0.0,
            score: 1.0,
            params: LandmarkParams { seed: 3, values },
        });
        Landmark {
            id: 0,
            kind: LandmarkKind::Volcano,
            dir: DVec3::new(0.4, 0.5, 0.77).normalize(),
            footprint_m: f.reach_m(),
            base_m: 500.0,
            score: 1.0,
            params: LandmarkParams { seed: 3, values },
        }
    }

    fn at(lm: &Landmark, east_m: f64, ground_m: f64) -> TermPoint {
        let r = 600_000.0;
        let (e, _) = lm.frame();
        let p = lm.dir * r + e * east_m;
        lm.term_point(p.normalize(), r, ground_m)
    }

    /// Each kind rises over its base, has a summit depression where it has a caldera, fades to
    /// zero inside its footprint and stays inside its bounds, continuously.
    #[test]
    fn each_kind_rises_and_fades_inside_its_footprint() {
        let v = Volcano;
        for (kind, height, radius) in [
            (VolcanoKind::Shield, 4_000.0, 36_000.0),
            (VolcanoKind::Strato, 2_500.0, 14_000.0),
            (VolcanoKind::Fissure, 300.0, 8_000.0),
        ] {
            let lm = landmark(kind, height, radius, 0.0);
            let (lo, hi) = v.height_bounds_m(&lm);
            let mut top = 0.0f64;
            let step = lm.footprint_m / 5000.0;
            let mut last = v.height_term(&lm, &at(&lm, -5500.0 * step, 500.0));
            for k in -5500..=5500 {
                let x = step * f64::from(k);
                let h = v.height_term(&lm, &at(&lm, x, 500.0));
                assert!(h >= lo && h <= hi, "{kind:?} {x}: {h}");
                if x.abs() >= lm.footprint_m {
                    assert_eq!(h, 0.0);
                }
                assert!(
                    (h - last).abs() < 0.03 * height + 10.0,
                    "{kind:?} step at {x}: {last} to {h}"
                );
                top = top.max(h);
                last = h;
            }
            // A fissure's cones vary from 0.4 to 1 of its height and stand off its line.
            let least = if kind == VolcanoKind::Fissure {
                0.35
            } else {
                0.8
            };
            assert!(top > least * height, "{kind:?}: top {top} of {height}");
            if kind != VolcanoKind::Fissure {
                let centre = v.height_term(&lm, &at(&lm, 0.0, 500.0));
                assert!(centre < top - 0.5 * 0.06 * height, "{kind:?}: no caldera");
            }
        }
    }

    /// No cinder cone is cut off: along rays through the cones of elongated shields the surface has
    /// no step steeper than a cone's own flank, and a cone fades over the grid spacings instead of
    /// vanishing between two levels.
    #[test]
    fn cinder_cones_are_whole_on_elongated_shields_and_fade_with_the_grid() {
        let (mut cones, mut worst, mut fading) = (0, 0.0f64, 0.0f64);
        for seed in 0..60 {
            let mut lm = landmark(VolcanoKind::Shield, 3800.0, 34_000.0, 0.0);
            lm.params.values[12] = 0.0;
            lm.params.values[14] = 1.35;
            lm.params.seed = seed;
            let f = Form::of(&lm);
            let e = f.edifice(0);
            for across in -4..=4 {
                let cone = |x: f64, spacing: f64| {
                    let p = f.axis * x + f.axis.perp() * (f64::from(across) * 300.0);
                    let (q, _, r) = f.local(p, &e);
                    f.cinder_cones(0, &e, q, r, 0.0, spacing)
                };
                let mut last = 0.0;
                for k in 0..6000 {
                    let h = cone(f64::from(k) * 5.0, 1.0);
                    worst = worst.max((h - last).abs());
                    cones += usize::from(h > 0.0 && last == 0.0);
                    last = h;
                    fading = fading.max(h - cone(f64::from(k) * 5.0, 91.0) - 0.6 * h);
                }
            }
        }
        println!("{cones} cones, worst step {worst:.1} m over 5 m, worst loss {fading:.1} m");
        assert!(cones > 100);
        assert!(worst < 5.0, "a cone is cut: {worst} m over 5 m");
        // A cone that is large against the grid keeps its height just past the old hard limit.
        let mut lm = landmark(VolcanoKind::Shield, 3800.0, 34_000.0, 0.0);
        lm.params.values[12] = 0.0;
        let f = Form::of(&lm);
        let e = f.edifice(0);
        let (mut below, mut above) = (0.0f64, 0.0f64);
        for i in -120..120 {
            for j in -120..120 {
                let p = DVec2::new(f64::from(i), f64::from(j)) * 250.0;
                let (q, _, r) = f.local(p, &e);
                below += f.cinder_cones(0, &e, q, r, 0.0, 89.0);
                above += f.cinder_cones(0, &e, q, r, 0.0, 91.0);
            }
        }
        println!("sum at 89 m {below:.0}, at 91 m {above:.0}");
        assert!(
            below > 0.0 && above > 0.9 * below,
            "{above} against {below}"
        );
    }

    /// A shield's flank carries relief on a fine grid that a coarse grid leaves out, and ice cuts
    /// it far deeper than the lava alone.
    #[test]
    fn a_shields_flank_has_relief_and_ice_carves_it() {
        let roughness = |ice: f32, spacing: f64| {
            let mut lm = landmark(VolcanoKind::Shield, 3000.0, 40_000.0, 0.0);
            lm.params.values[12] = ice;
            let f = Form::of(&lm);
            // The mean square step round a ring at half the radius, where a cone of revolution has
            // none.
            let n = 720;
            let at = |k: usize| {
                // Around the square about the summit, drawn onto the ring.
                let k = k % 720;
                let t = (k % 180) as f64 / 90.0 - 1.0;
                let p = [(1.0, t), (-t, 1.0), (-1.0, -t), (t, -1.0)][k / 180];
                f.shape(DVec2::from(p).normalize() * 20_000.0, spacing).0
            };
            let sum: f64 = (0..n as usize)
                .map(|k| at(k + 1) - at(k))
                .map(|d| d * d)
                .sum();
            (sum / f64::from(n)).sqrt()
        };
        let (fine, coarse, ice) = (
            roughness(0.0, 8.0),
            roughness(0.0, 4_000.0),
            roughness(1.0, 8.0),
        );
        println!("rms step: lava {fine:.2} m, coarse grid {coarse:.2} m, ice {ice:.2} m");
        assert!(fine > 2.0 && fine > 3.0 * coarse, "{fine} against {coarse}");
        assert!(ice > 1.5 * fine, "{ice} against {fine}");
    }

    /// The same shield is taller and gentler on a light world: the height grows with `1 / g`
    /// and the width faster.
    #[test]
    fn shields_are_larger_and_gentler_on_light_worlds() {
        let aspect = |g: f64| {
            SHIELD_ASPECT
                * pow_det(
                    g / PlanetParams::REFERENCE_GRAVITY_M_S2,
                    ASPECT_GRAVITY_EXPONENT,
                )
        };
        let earth = PlanetParams::default();
        let light =
            crate::atlas::effective_params(&PlanetParams::load_preset("light-dry-old").unwrap());
        assert!(aspect(3.7) < 0.7 * aspect(9.81));
        assert!(height_cap_m(&light, 1000.0) > height_cap_m(&earth, 1000.0));
        assert!(1000.0 + OVERSHOOT * height_cap_m(&light, 1000.0) < light.atlas.relief_m);
        assert!(light.atlas.relief_m <= PlanetParams::RELIEF_SHELL_SHARE * light.radius_m() + 1.0);
    }

    /// Dissection cuts gullies into an old cone: its flank is lower on average than a fresh one's.
    #[test]
    fn old_cones_are_dissected() {
        let v = Volcano;
        let fresh = landmark(VolcanoKind::Strato, 2_500.0, 14_000.0, 0.0);
        let old = landmark(VolcanoKind::Strato, 2_500.0, 14_000.0, 3.0);
        let (e, n) = fresh.frame();
        let mut sum = [0.0, 0.0];
        let mut dip = 0.0f64;
        for k in 0..720 {
            let a = DVec2::new(
                ((k as f64) * 0.37).fract() * 2.0 - 1.0,
                ((k as f64) * 0.61).fract() * 2.0 - 1.0,
            )
            .normalize_or(DVec2::X)
                * 7_000.0;
            let p = (fresh.dir * 600_000.0 + e * a.x + n * a.y).normalize();
            let f = v.height_term(&fresh, &fresh.term_point(p, 600_000.0, 500.0));
            let o = v.height_term(&old, &old.term_point(p, 600_000.0, 500.0));
            sum[0] += f;
            sum[1] += o;
            dip = dip.max(f - o);
        }
        assert!(sum[1] < sum[0], "{sum:?}");
        assert!(dip > 50.0, "{dip}");
    }
}
