//! The impact crater recipe (D68, R2): bowls, complex craters with terraced walls and central
//! peaks, and peak ring basins, with raised rims and ejecta aprons, worn by the planet's rain
//! and air.
//!
//! Process: an impact excavates a transient cavity about a third as deep as it is wide; in a
//! small crater the walls slide back into a bowl about a fifth as deep as wide with a raised,
//! overturned rim and a blanket of ejecta thinning with the cube of the distance. Above a
//! transition diameter the cavity collapses under gravity: the walls slump into terraces, the
//! floor rebounds into a central peak and the crater becomes shallow and flat floored; some
//! eight times above the transition the peak gives way to a ring of massifs. The transition
//! scales with `1 / g`, so a light world keeps bowls where a heavy one has terraced craters.
//! Rain, frost and wind then lower the rim, fill the floor and strip the ejecta; a wet crater
//! below its rim holds a lake (the hydrology fills the depression and the water balance decides
//! its level, see `landmark::lakes`).
//!
//! The crater list comes from the geology's events (`geology::events`): the count follows the
//! surface age and the impact flux, sizes a power law `N(>D) ~ D^-2`, and erosion removes a
//! crater in a time that grows with its diameter and falls with the rain and the air column
//! (`crater_wear`), so old, dry, thin aired worlds keep many and wet young ones a few worn rings.
//!
//! Calibration:
//! - Simple to complex transition: about 15 to 20 km on the Moon, 3 to 8 km on Mars (Pike 1980,
//!   "Control of crater morphology by gravity and target type: Mars, Earth, Moon", LPSC 11,
//!   <https://ntrs.nasa.gov/citations/19800069060>), 2 to 4 km on Earth; inversely proportional
//!   to gravity. Taken as 3 km at 9.81 m/s^2 (18 km at the Moon's 1.62, 7.9 km at Mars' 3.71).
//! - Depth: simple craters about 0.2 of the diameter, complex craters `d ~ D^0.3` (Pike 1977,
//!   "Size dependence in the shape of fresh impact craters on the Moon",
//!   <https://ntrs.nasa.gov/citations/19780057837>; `h = 1.044 D^0.301` km for lunar complex
//!   floors), continued from the transition so the two laws meet.
//! - Rim height about 0.036 of the diameter for simple craters, `D^0.4` above the transition
//!   (Pike 1977). Ejecta thickness falling as the cube of the distance from the centre to about
//!   2.3 crater radii (McGetchin, Settle and Head 1973, from general literature, not checked
//!   online in this session).
//! - Central peaks a third to a half of the depth high and a fifth of the diameter across; peak
//!   rings at half the rim diameter (Baker et al. 2011, from general literature, not checked
//!   online), from about eight transition diameters (lunar peak ring basins from about 140 km).
//!
//! Stage: pre hydrology, so rivers flow around the rims and fill the bowls.
//!
//! [`LandmarkParams::values`] layout: 0 rim diameter (m), 1 age (Myr), 2 wear (0 fresh to 1
//! erased), 3 form (0 bowl, 1 central peak, 2 peak ring), 4 fresh depth below the base (m), 5
//! fresh rim height (m), 6 terrace count, 7 central peak or ring height (m), 8 rim scallop
//! amplitude (share of the radius), 9 ray strength (0 none), 10 floor radius over the rim
//! radius, 11 transition diameter (m), 12 ejecta reach (crater radii), 13 central peak radius
//! over the rim radius, 14 and 15 the downrange direction of the impact in the east and north
//! frame.

use glam::DVec2;
use vx_core::PlanetParams;
use vx_voxel::Material;

use crate::atlas::hydrology::pow_det;
use crate::geology::events::crater_wear;
use crate::rock::Draw;
use crate::seed::splitmix64;
use crate::simplex::open_simplex_2s_3d;

use super::{
    AtlasView, Landmark, LandmarkKind, LandmarkParams, LandmarkSite, MaterialQuery, Recipe,
    RecipeStage, TermPoint,
};

/// The crater recipe.
pub struct Crater;

/// Radius at which the counts hold; counts scale with the area.
const REFERENCE_RADIUS_M: f64 = 600_000.0;
/// Most craters on a 600 km planet at density 1.
const MAX_COUNT: f64 = 60.0;
/// Least spacing between two craters, metres (footprints never overlap anyway).
const MIN_SPACING_M: f64 = 2_000.0;
/// Simple to complex transition diameter at the reference gravity, metres (Pike 1980).
const TRANSITION_AT_REFERENCE_M: f64 = 3_000.0;
/// Depth over diameter of a fresh simple crater (Pike 1977).
const SIMPLE_DEPTH: f64 = 0.2;
/// Exponent of the complex depth on the diameter (Pike 1977, 0.301).
const COMPLEX_DEPTH_EXPONENT: f64 = 0.3;
/// Rim height over diameter of a fresh simple crater and the complex exponent (Pike 1977).
const SIMPLE_RIM: f64 = 0.036;
const COMPLEX_RIM_EXPONENT: f64 = 0.4;
/// Peak rings from this many transition diameters.
const PEAK_RING_OVER_TRANSITION: f64 = 8.0;
/// Radius of the peak ring over the rim radius.
const PEAK_RING_SHARE: f64 = 0.5;
/// Continuous ejecta reach in crater radii for a fresh crater (McGetchin et al. 1973).
const EJECTA_REACH: f64 = 2.3;
/// Footprint over the ejecta reach: room for the downrange lobe of an oblique impact.
const FOOTPRINT_OVER_REACH: f64 = 1.3;
/// Share of the interior levelled to the base (so the floor is flat on sloping ground), and
/// the most metres of the ground's departure from the base it removes, over the depth.
const LEVEL_SHARE: f64 = 0.85;
const LEVEL_LIMIT: f64 = 0.3;
/// Smallest crater worth a landmark: below a third of an atlas cell the form is noise.
const MIN_DIAMETER_OVER_SPACING: f64 = 0.6;
/// The crater's height range over its depth, from [`Recipe::height_bounds_m`] at the largest
/// rim and peak shares.
const RANGE_OVER_DEPTH: f64 = 3.2;

/// The deepest crater a planet keeps: the land's relief, and the landmarks' height range
/// budget ([`super::height_range_budget_m`]). `params` are the effective ones of the atlas
/// pipeline (D69).
fn depth_cap_m(params: &PlanetParams) -> f64 {
    params
        .atlas
        .relief_m
        .min(super::height_range_budget_m(params) / RANGE_OVER_DEPTH)
}

/// Least height above the sea level of an inland crater's floor, metres.
const FLOOR_ABOVE_SEA_M: f64 = 15.0;
/// Thickness of the surface materials a crater lays down, metres: over a coarse voxel, so the
/// risers of the far levels show no ground from under it.
const BLANKET_M: f64 = 8.0;
/// Wear above which a crater is not placed.
const MAX_WEAR: f64 = 0.85;

#[inline(always)]
fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The crater transition diameter on a planet with `params`, metres.
pub(crate) fn transition_diameter_m(params: &PlanetParams) -> f64 {
    TRANSITION_AT_REFERENCE_M * PlanetParams::REFERENCE_GRAVITY_M_S2 / params.surface_gravity_m_s2
}

/// Fresh depth and rim height of a crater `d` across with transition `dt`, metres.
pub(crate) fn fresh_depth_and_rim_m(d: f64, dt: f64) -> (f64, f64) {
    if d <= dt {
        (SIMPLE_DEPTH * d, SIMPLE_RIM * d)
    } else {
        let ratio = d / dt;
        (
            SIMPLE_DEPTH * dt * pow_det(ratio, COMPLEX_DEPTH_EXPONENT),
            SIMPLE_RIM * dt * pow_det(ratio, COMPLEX_RIM_EXPONENT),
        )
    }
}

/// The per landmark values the profile reads, unpacked once per evaluation.
struct Form {
    radius: f64,
    wear: f64,
    form: u32,
    depth: f64,
    rim: f64,
    terraces: f64,
    peak: f64,
    scallop: f64,
    rays: f64,
    floor: f64,
    reach: f64,
    peak_radius: f64,
    downrange: DVec2,
    seed: i32,
}

impl Form {
    fn of(lm: &Landmark) -> Self {
        let v = &lm.params.values;
        let wear = f64::from(v[2]).clamp(0.0, 1.0);
        Self {
            radius: (0.5 * f64::from(v[0])).max(1.0),
            wear,
            form: v[3] as u32,
            depth: f64::from(v[4]) * (1.0 - 0.6 * wear),
            rim: f64::from(v[5]) * (1.0 - 0.85 * wear),
            terraces: f64::from(v[6]),
            peak: f64::from(v[7]) * (1.0 - 0.6 * wear),
            scallop: f64::from(v[8]),
            rays: f64::from(v[9]),
            floor: f64::from(v[10]),
            reach: f64::from(v[12]).max(1.1),
            peak_radius: f64::from(v[13]).max(0.01),
            downrange: DVec2::new(f64::from(v[14]), f64::from(v[15])),
            seed: (lm.params.seed & 0x7fff_ffff) as i32,
        }
    }

    /// Noise lanes at the point: 0 the rim scallop (by azimuth), 1 the central massifs, 2 the
    /// rays (narrow in azimuth, long in range), 3 the terrace wobble, 4 the fine scallop, 5 the
    /// rim height and terrace strength (by azimuth), 6 the ragged edge of the ejecta, 7 the
    /// crags of the central massifs.
    fn noise(&self, unit: DVec2, r: f64) -> [f64; 8] {
        let n = open_simplex_2s_3d(
            self.seed,
            [unit.x * 1.3, unit.x * 3.0 * r, unit.x * 7.0, unit.x * 2.2],
            [unit.y * 1.3, unit.y * 3.0 * r, unit.y * 7.0, unit.y * 2.2],
            [0.0, 11.0, r * 0.12 + 23.0, r * 1.5 + 37.0],
        );
        let q = unit * r;
        let m = open_simplex_2s_3d(
            self.seed ^ 0x51AB,
            [unit.x * 4.5, unit.x * 2.6, q.x * 9.0, q.x * 14.0],
            [unit.y * 4.5, unit.y * 2.6, q.y * 9.0, q.y * 14.0],
            [3.0, 19.0, 29.0, 41.0],
        );
        let mut out = [0.0; 8];
        for l in 0..4 {
            out[l] = f64::from(n[l]);
            out[l + 4] = f64::from(m[l]);
        }
        out
    }

    /// The radial unit vector and the normalised distance (1 at the rim crest) with the scallop.
    fn place(&self, at: &TermPoint) -> (DVec2, f64, [f64; 8]) {
        let p = DVec2::new(at.east_m, at.north_m);
        let len = p.length();
        let unit = if len > 1.0e-6 { p / len } else { DVec2::X };
        let r0 = len / self.radius;
        let n = self.noise(unit, r0);
        (unit, r0 * (1.0 + self.scallop * (n[0] + 0.45 * n[4])), n)
    }

    /// Height of the crater form over the base at normalised distance `r`, metres.
    fn profile(&self, unit: DVec2, r: f64, n: &[f64; 8]) -> f64 {
        let w = self.wear;
        // The rim crest rises and dips around the crater.
        let rim = self.rim * (1.0 + 0.3 * n[5]);
        if r >= 1.0 {
            // Structural uplift and ejecta: the cube law, zero at the reach, longer downrange.
            let reach = self.reach * (1.0 + 0.25 * unit.dot(self.downrange));
            let inv = |x: f64| 1.0 / (x * x * x);
            let fall = ((inv(r) - inv(reach)) / (1.0 - inv(reach))).max(0.0);
            // Worn rims slump outwards: a softer fall.
            let fall = fall * (1.0 - w) + fall.sqrt() * fall * w;
            return rim * fall;
        }
        let span = self.depth + rim;
        let mut z = if self.form == 0 {
            // A bowl; wear fills the bottom flat.
            let e = r * r;
            let flat = e * (1.0 - w) + e * e * w;
            -self.depth + span * flat
        } else {
            let t = ((r - self.floor) / (1.0 - self.floor)).clamp(0.0, 1.0);
            // Slump blocks: the benches wander, merge and die out along the wall.
            let t = (t + 0.4 * n[3] * t * (1.0 - t)).clamp(0.0, 1.0);
            // Terraces: benches and risers, softened by wear.
            let k = self.terraces.max(1.0);
            let s = t * k;
            let step = s.floor();
            let f = s - step;
            let f4 = f * f * f * f;
            let stair = ((step + f4) / k).min(1.0);
            let strength = 0.8 * (1.0 - 1.5 * w).max(0.0) * (0.75 + 0.6 * n[5]).clamp(0.2, 1.0);
            let t = t + (stair - t) * strength;
            // Walls steepen towards the rim.
            let wall = t * (0.45 + 0.55 * t);
            -self.depth + span * wall
        };
        if self.form == 1 {
            let q = r / self.peak_radius;
            if q < 1.0 {
                let b = (1.0 - q * q) * (1.0 - q * q);
                z += self.peak * b * (0.85 + 0.3 * n[1] + 0.25 * n[7]).clamp(0.45, 1.2);
            }
        } else if self.form == 2 {
            let q = (r - PEAK_RING_SHARE) / (0.6 * self.peak_radius);
            if q.abs() < 1.0 {
                let b = (1.0 - q * q) * (1.0 - q * q);
                z += self.peak * b * (0.6 + 0.5 * n[1] + 0.25 * n[7]).clamp(0.05, 1.2);
            }
        }
        z
    }
}

impl Crater {
    /// The crater's height term without the footprint cut, metres.
    fn term(&self, lm: &Landmark, at: &TermPoint) -> f64 {
        let f = Form::of(lm);
        let (unit, r, n) = f.place(at);
        let z = f.profile(unit, r, &n);
        // Inside the rim the form stands on the base, so the floor is level on sloping ground.
        let limit = LEVEL_LIMIT * f.depth.max(1.0);
        let level = (f64::from(lm.base_m) - at.ground_m).clamp(-limit, limit);
        z + LEVEL_SHARE * (1.0 - smoothstep(0.7, 1.3, r)) * level
    }
}

impl Recipe for Crater {
    fn kind(&self) -> LandmarkKind {
        LandmarkKind::Crater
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
        let dt = transition_diameter_m(params);
        let largest = view
            .events()
            .craters
            .iter()
            .map(|c| f64::from(c.diameter_m))
            .fold(1.0, f64::max);
        let mut out = Vec::new();
        for (k, c) in view.events().craters.iter().enumerate() {
            let d = f64::from(c.diameter_m);
            if d < MIN_DIAMETER_OVER_SPACING * view.spacing_m() {
                continue;
            }
            let age = f64::from(c.age_myr);
            let wear = crater_wear(d, age, params);
            if wear > MAX_WEAR {
                continue;
            }
            let h = splitmix64(seed ^ (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut draw = Draw(h);
            let (depth, rim) = fresh_depth_and_rim_m(d, dt);
            // A deep crater on a very light world: no deeper than the land is high, nor than
            // the level shells that bound every form allow. The rim keeps its share.
            let cap = depth_cap_m(params);
            let (depth, rim) = if depth > cap {
                (cap, rim * cap / depth)
            } else {
                (depth, rim)
            };
            let ratio = d / dt;
            let form = if ratio <= 1.0 {
                0.0
            } else if ratio < PEAK_RING_OVER_TRANSITION {
                1.0
            } else {
                2.0
            };
            // Terraces: one per doubling above the transition, up to six.
            let mut terraces = 0.0;
            let mut x = ratio;
            while x > 1.0 && terraces < 6.0 {
                terraces += 1.0;
                x *= 0.5;
            }
            let peak = if form > 0.0 {
                depth * draw.range(0.3, 0.55)
            } else {
                0.0
            };
            let floor = if form > 0.0 {
                (0.35 + 0.25 * (1.0 - 1.0 / ratio)).min(0.62) * draw.range(0.92, 1.08)
            } else {
                0.0
            };
            let scallop = if form > 0.0 {
                draw.range(0.03, 0.07)
            } else {
                draw.range(0.01, 0.03)
            };
            let mut downrange = DVec2::new(draw.range(-1.0, 1.0), draw.range(-1.0, 1.0));
            if downrange.length_squared() < 1.0e-6 {
                downrange = DVec2::X;
            }
            // An oblique impact throws its ejecta downrange; most impacts strike at 30 to 60
            // degrees, so the asymmetry is usually slight.
            let downrange = downrange.normalize() * draw.range(0.0, 1.0);
            // Rays fade within about a billion years on airless worlds and much faster under
            // air (they are a thin bright veneer).
            let rays = ((0.3 - wear) / 0.3).clamp(0.0, 1.0) * draw.range(0.6, 1.0);
            let reach = EJECTA_REACH * (1.0 - 0.35 * wear);
            let v0 = view.vertex_near(c.dir);
            let ground = view.elevation_m(v0);
            // The sea takes the blow of a small impact, and its young crust keeps no old scar: a
            // crater whose rim stays under the water is no landmark.
            if ground + rim * (1.0 - 0.85 * wear) <= 0.0 {
                continue;
            }
            let land = ground > 0.0;
            let size = (d / largest).sqrt();
            let score = size * (1.0 - 0.7 * wear) * if land { 1.0 } else { 0.35 };
            let mut values = [0.0f32; 16];
            values[0] = d as f32;
            values[1] = age as f32;
            values[2] = wear as f32;
            values[3] = form as f32;
            values[4] = depth as f32;
            values[5] = rim as f32;
            values[6] = terraces as f32;
            values[7] = peak as f32;
            values[8] = scallop as f32;
            values[9] = rays as f32;
            values[10] = floor as f32;
            values[11] = dt as f32;
            values[12] = reach as f32;
            values[13] = draw.range(0.14, 0.22) as f32;
            values[14] = downrange.x as f32;
            values[15] = downrange.y as f32;
            out.push(LandmarkSite {
                dir: c.dir,
                footprint_m: 0.5 * d * reach * FOOTPRINT_OVER_REACH,
                score: score as f32,
                params: LandmarkParams {
                    seed: splitmix64(h ^ 0x0C2A_7E25),
                    values,
                },
            });
        }
        out
    }

    fn height_term(&self, lm: &Landmark, at: &TermPoint) -> f64 {
        if at.distance_m >= lm.footprint_m {
            return 0.0;
        }
        let (lo, hi) = self.height_bounds_m(lm);
        // The reach already brings the form to zero; the fade guards the downrange lobe.
        let t = (at.distance_m / lm.footprint_m - 0.9) / 0.1;
        let fade = 1.0 - smoothstep(0.0, 1.0, t);
        let h = (self.term(lm, at) * fade).clamp(lo, hi);
        if lm.base_m > 0.0 {
            // The atlas takes every node below the sea level for the sea, connected or not: an
            // inland crater floor stops just above it and its basin holds a lake at its water
            // balance, or none, instead of a sea.
            h.max(FLOOR_ABOVE_SEA_M.min(at.ground_m) - at.ground_m)
        } else {
            h
        }
    }

    fn height_bounds_m(&self, lm: &Landmark) -> (f64, f64) {
        let v = &lm.params.values;
        let depth = f64::from(v[4]);
        let rim = f64::from(v[5]);
        let peak = f64::from(v[7]);
        let level = LEVEL_LIMIT * depth.max(1.0);
        (-(depth + level + rim), rim * 1.2 + level + peak * 1.2 + rim)
    }

    fn material_term(&self, lm: &Landmark, q: &MaterialQuery) -> Option<Material> {
        if q.depth_m > BLANKET_M {
            return None;
        }
        let f = Form::of(lm);
        let (_, r, n) = f.place(&q.at);
        // Blocky ejecta on the rim of a fresh crater, bright rays beyond it.
        if f.wear < 0.4 && r > 0.97 {
            // Whole at the crest, breaking up into rays that thin out to the reach; without
            // rays the blanket ends on its ragged edge.
            let u = ((r - 1.0) / (1.25 * f.reach - 1.0)).max(0.0);
            let near = (u / 0.2).min(1.0);
            let cut = -1.3 + 1.6 * near + 0.7 * u + 3.0 * (1.0 - f.rays) * u;
            if u < 1.0 && n[2] + 0.4 * n[6] > cut {
                return Some(Material::GRAVEL);
            }
        }
        if f.wear < 0.25 && r < 0.97 && q.slope > 0.45 {
            return Some(Material::ROCK);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;

    fn crater(d: f64, wear: f32, g: f64) -> Landmark {
        let params = PlanetParams {
            surface_gravity_m_s2: g,
            ..PlanetParams::default()
        };
        let dt = transition_diameter_m(&params);
        let (depth, rim) = fresh_depth_and_rim_m(d, dt);
        let ratio = d / dt;
        let mut values = [0.0f32; 16];
        values[0] = d as f32;
        values[2] = wear;
        values[3] = if ratio <= 1.0 {
            0.0
        } else if ratio < PEAK_RING_OVER_TRANSITION {
            1.0
        } else {
            2.0
        };
        values[4] = depth as f32;
        values[5] = rim as f32;
        values[6] = 3.0;
        values[7] = (0.45 * depth) as f32;
        values[8] = 0.04;
        values[10] = 0.5;
        values[11] = dt as f32;
        values[12] = EJECTA_REACH as f32;
        values[13] = 0.18;
        Landmark {
            id: 0,
            kind: LandmarkKind::Crater,
            dir: DVec3::new(0.2, -0.3, 0.9).normalize(),
            footprint_m: 0.5 * d * EJECTA_REACH * FOOTPRINT_OVER_REACH,
            base_m: 5000.0,
            score: 1.0,
            params: LandmarkParams { seed: 5, values },
        }
    }

    fn at(lm: &Landmark, east_m: f64, north_m: f64) -> TermPoint {
        let r = 600_000.0;
        let (e, n) = lm.frame();
        let p = lm.dir * r + e * east_m + n * north_m;
        lm.term_point(p.normalize(), r, 5000.0)
    }

    /// The transition follows `1 / g`: a 10 km crater is a complex crater at Earth's gravity and
    /// a bowl at the Moon's; depth over diameter is 0.2 for bowls and falls above.
    #[test]
    fn the_transition_scales_with_inverse_gravity() {
        let earth = transition_diameter_m(&PlanetParams::default());
        let moon = transition_diameter_m(&PlanetParams {
            surface_gravity_m_s2: 1.62,
            ..PlanetParams::default()
        });
        assert!((earth - 3_000.0).abs() < 1.0);
        assert!((15_000.0..20_000.0).contains(&moon), "{moon}");
        let (d_small, _) = fresh_depth_and_rim_m(2_000.0, earth);
        assert!((d_small / 2_000.0 - 0.2).abs() < 1e-9);
        let (d_big, _) = fresh_depth_and_rim_m(60_000.0, earth);
        assert!(d_big / 60_000.0 < 0.05, "{}", d_big / 60_000.0);
    }

    /// A fresh crater is a depression with a raised rim and fades to zero inside its footprint;
    /// a worn one is shallower with a lower rim. Continuous along a transect.
    #[test]
    fn the_crater_is_a_bowl_with_a_rim_and_wears_down() {
        let c = Crater;
        for (d, g) in [(2_500.0, 9.81), (20_000.0, 9.81), (40_000.0, 1.62)] {
            let fresh = crater(d, 0.0, g);
            let worn = crater(d, 0.7, g);
            let centre_f = c.height_term(&fresh, &at(&fresh, 1.0, 0.0));
            let centre_w = c.height_term(&worn, &at(&worn, 1.0, 0.0));
            let rim_f = c.height_term(&fresh, &at(&fresh, 0.5 * d, 0.0));
            let rim_w = c.height_term(&worn, &at(&worn, 0.5 * d, 0.0));
            assert!(rim_f > 0.0 && rim_w < rim_f, "{d}: rim {rim_f} {rim_w}");
            // The central peak may stand on the floor; compare a floor point.
            let floor_f = c.height_term(&fresh, &at(&fresh, 0.3 * d, 0.0));
            let floor_w = c.height_term(&worn, &at(&worn, 0.3 * d, 0.0));
            assert!(floor_f < -0.02 * d.min(10_000.0), "{d}: floor {floor_f}");
            assert!(
                floor_w > floor_f,
                "{d}: worn floor {floor_w} over {floor_f}"
            );
            let _ = (centre_f, centre_w);
            let (lo, hi) = c.height_bounds_m(&fresh);
            let mut last = c.height_term(&fresh, &at(&fresh, 0.0, 0.0));
            let step = fresh.footprint_m / 4000.0;
            for k in 1..=4400 {
                let x = step * f64::from(k);
                let h = c.height_term(&fresh, &at(&fresh, x, 0.0));
                assert!(h >= lo && h <= hi);
                if x >= fresh.footprint_m {
                    assert_eq!(h, 0.0);
                }
                assert!(
                    (h - last).abs() < 0.02 * d + 5.0,
                    "{d}: step at {x}: {last} to {h}"
                );
                last = h;
            }
        }
    }

    /// Wear follows the planet: the same crater is fresher on a dry thin aired world.
    #[test]
    fn wear_is_slower_on_dry_thin_aired_worlds() {
        let earth = PlanetParams::default();
        let mut dry = PlanetParams::default();
        dry.atlas.precipitation_m = 0.4;
        dry.atmosphere.rayleigh_optical_depth = [0.01, 0.0245, 0.06];
        let a = crater_wear(10_000.0, 30.0, &earth);
        let b = crater_wear(10_000.0, 30.0, &dry);
        assert!(a > 0.5 && b < 0.05, "{a} {b}");
    }
}
