//! The karst recipe (D68): limestone dissolved by water into towers, cones, sinkholes, cenotes
//! and pavements.
//!
//! Process: rain made acid by soil carbon dioxide dissolves limestone along its joints. Where
//! the climate is warm and wet, dissolution is fast and the ground water table near the surface:
//! the rock between widening joints is left as hills. While the base level is high and the
//! limestone thick, closed depressions (cockpits, dolines) sink between cone shaped hills on a
//! common rock base (fengcong, cone or cockpit karst); once the depressions reach the water table
//! and coalesce, a river's alluvial plain spreads between isolated steep towers (fenglin, tower
//! karst: Guilin, Ha Long Bay drowned by the sea). On flat young limestone near the sea, roofs
//! over the water table collapse into sinkholes with water at their foot (cenotes: Yucatan).
//! Dry or cold limestone dissolves slowly: bare pavements of clints between grikes along the
//! joints, a few dolines, no towers.
//!
//! Fires on provinces whose rock column holds limestone or marble (the [`crate::RockColumn`]
//! families) on low to middling, gentle land; the climate (temperature and moisture from the
//! post hydrology view) sets the style, the uplift and the elevation the stage between cones and
//! towers, the column's limestone share the density.
//!
//! Calibration, with sources:
//! - Fenglin towers have near vertical sides and base diameters under 1.5 times their height;
//!   fengcong hills are cones with gentler slopes on a common base with deep depressions
//!   between; whether plains or depressions lie between the peaks separates the two (Xu et al.
//!   2019, "Differentiating tower karst (fenglin) and cockpit karst (fengcong) using DEM
//!   contour, slope and centroid", Remote Sensing 11, 1950; Huang, Deng and Day 2014,
//!   Environmental Earth Sciences; UNESCO South China Karst nomination). Towers near Guilin and
//!   Yangshuo stand about 100 to 200 m over the plain (general geomorphology, not checked against
//!   a primary source in this session): 50 to 300 m here, scaled by gravity (D69).
//! - Dolines: metres to tens of metres across and deep (Geological Survey Ireland, enclosed
//!   depressions), sinkholes to over 100 m across and tens of metres deep (NCKRI); cenotes tens
//!   of metres across with open water (Yucatan; Wikipedia "Cenote"). Doline radii 15 to 120 m
//!   here, depth a fifth to a half of the radius; cenote radii 20 to 60 m.
//! - Limestone pavements: clints 0.5 to 2 m wide between grikes 1 to 2 m deep (general
//!   geomorphology); grikes here are 1.2 m wide (a voxel) at a 4 to 7 m spacing.
//! - Tower steepness: a base radius at least `0.6 / (max_stable_slope / 0.839)` heights
//!   ([`PlanetParams::max_stable_slope`]), so heavy worlds grow squatter towers.
//!
//! Stage: post hydrology (made by water). Cenotes are centred on atlas nodes and hold water at
//! the water table through [`Recipe::water_bodies`].
//!
//! [`LandmarkParams::values`] layout: 0 the wet share (0 dry or cold pavement karst, 1 humid
//! tropical), 1 the plain level (m above the sea level), 2 the field radius (m), 3 the hill
//! spacing (m), 4 the hill height (m), 5 the hill base radius (m), 6 the tower presence (0 to 1),
//! 7 the cone share (0 towers on a plain, 1 cones with cockpits), 8 the doline density (0 to 1),
//! 9 the doline radius (m), 10 and 11 the joint grain as a unit vector (east, north), 12 the
//! water table (m above the sea level), 13 the cenote radius (m, 0 without cenotes; the first
//! cenote lies at the centre, an atlas node), 14 and 15 the second cenote's local metres east and
//! north (both 0 without one; also an atlas node).

use glam::DVec2;
use vx_core::PlanetParams;
use vx_voxel::Material;

use super::{
    AtlasView, Landmark, LandmarkKind, LandmarkParams, LandmarkSite, LandmarkWater, MaterialQuery,
    Recipe, RecipeStage, TermPoint, local_dir, snap_to_node,
};
use crate::rock::{Draw, RockFamily};
use crate::seed::splitmix64;
use crate::simplex::open_simplex_2s_3d;

/// The karst recipe.
pub struct Karst;

/// Radius at which the counts and spacings hold.
const REFERENCE_RADIUS_M: f64 = 600_000.0;
/// Most karst fields on a 600 km planet at density 1.
const MAX_COUNT: f64 = 6.0;
/// Least spacing between two karst fields at 600 km, metres.
const MIN_SPACING_M: f64 = 120_000.0;
/// Least share of the rock column's thickness in limestone or marble.
const MIN_LIMESTONE: f64 = 0.2;
/// Elevation band of the field as a share of the effective relief.
const ELEVATION_SHARE: (f64, f64) = (0.003, 0.35);
/// Steepest atlas slope at the centre.
const MAX_SLOPE: f64 = 0.06;
/// Field radius limits, metres.
const FIELD_M: (f64, f64) = (4_000.0, 10_000.0);
/// Hill height limits at the reference gravity, metres.
const HILL_M: (f64, f64) = (50.0, 300.0);
/// Hill spacing over hill height.
const SPACING_OVER_HEIGHT: (f64, f64) = (1.8, 3.2);
/// Base radius over height of a tower at the reference stable slope.
const TOWER_RADIUS_OVER_HEIGHT: (f64, f64) = (0.55, 0.75);
/// Gravity's cap on the hill height factor (D69).
const GRAVITY_CAP: f64 = 2.0;
/// Temperature and moisture of the humid tropical style: the wet share ramps over these.
const WARM_C: (f64, f64) = (10.0, 22.0);
const WET: (f64, f64) = (0.35, 0.7);
/// Grikes: width, depth and the clint spacing range, metres.
const GRIKE_WIDTH_M: f64 = 1.2;
const GRIKE_DEPTH_M: f64 = 1.5;
const GRIKE_SPACING_M: (f64, f64) = (4.0, 7.0);
/// Size of the pavement patches, metres.
const PAVEMENT_PATCH_M: f64 = 160.0;
/// Depth of a cenote's floor under the water table and of the water table under the plain,
/// metres.
const CENOTE_DEPTH_M: f64 = 25.0;
const WATER_TABLE_M: (f64, f64) = (6.0, 18.0);
/// Distance from a cenote's centre where its water ends whatever the ground, metres.
const CENOTE_REACH_M: f64 = 900.0;
/// Least height of the ground above the water table outside the cenotes, metres: wet sediment
/// fills the depressions to there.
const DRY_ABOVE_TABLE_M: f64 = 1.5;
/// The plain keeps this share of the ground's departure from its level.
const PLAIN_KEEP: f64 = 0.15;

fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Polynomial smooth maximum.
fn smooth_max(a: f64, b: f64, k: f64) -> f64 {
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.max(b) + h * h * k * 0.25
}

/// A uniform value in [0, 1) from a hash.
fn unit(h: u64) -> f64 {
    (h >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// Hash of a cell of a grid layer.
fn cell_hash(seed: u64, layer: u64, i: i64, j: i64) -> u64 {
    splitmix64(
        seed ^ layer.wrapping_mul(0xA24B_AED4_963E_E407)
            ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (j as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F),
    )
}

/// The decoded values.
struct Field {
    wet: f64,
    plain: f64,
    radius: f64,
    spacing: f64,
    height: f64,
    hill_radius: f64,
    towers: f64,
    cones: f64,
    dolines: f64,
    doline_radius: f64,
    grain: DVec2,
    water_table: f64,
    cenote: f64,
}

impl Field {
    fn of(lm: &Landmark) -> Self {
        let v = &lm.params.values;
        let f = |k: usize| f64::from(v[k]);
        let grain = DVec2::new(f(10), f(11)).try_normalize().unwrap_or(DVec2::X);
        Self {
            wet: f(0).clamp(0.0, 1.0),
            plain: f(1),
            radius: f(2).max(100.0),
            spacing: f(3).max(10.0),
            height: f(4).max(0.0),
            // At most a 2.1th of the spacing, so the 3 x 3 cells hold every hill's lobes.
            hill_radius: f(5).max(1.0).min(f(3).max(10.0) / 2.1),
            towers: f(6).clamp(0.0, 1.0),
            cones: f(7).clamp(0.0, 1.0),
            dolines: f(8).clamp(0.0, 1.0),
            doline_radius: f(9).max(1.0),
            grain,
            water_table: f(12),
            cenote: f(13).max(0.0),
        }
    }

    /// `p` in the joint grain's frame.
    fn grain_frame(&self, p: DVec2) -> DVec2 {
        DVec2::new(p.dot(self.grain), p.perp_dot(self.grain))
    }

    /// The relative hill height (0 to 1 of the field's height) at `p`, the highest over the
    /// hills of the 3 x 3 cells around it, and the nearest hill's normalised distance. `lobes`
    /// (about -0.3 to 0.3) widens or narrows every hill by direction: buttresses, re-entrants and
    /// flutes on the walls.
    fn hills(&self, seed: u64, p: DVec2, presence: f64, lobes: f64) -> (f64, f64) {
        let q = self.grain_frame(p) / self.spacing;
        let (ci, cj) = (q.x.floor() as i64, q.y.floor() as i64);
        let mut best = 0.0f64;
        let mut nearest = f64::MAX;
        for dj in -1..=1 {
            for di in -1..=1 {
                let (i, j) = (ci + di, cj + dj);
                let h = cell_hash(seed, 1, i, j);
                if unit(h) >= presence {
                    continue;
                }
                let mut d = Draw(h);
                let centre = DVec2::new(
                    i as f64 + 0.5 + draw_jitter(&mut d),
                    j as f64 + 0.5 + draw_jitter(&mut d),
                );
                let size = d.range(0.7, 1.25);
                let tall = d.range(0.45, 1.15);
                // Elongated along the joint grain.
                let stretch = d.range(1.0, 1.5);
                let k = 2 + 2 * (d.unit() * 3.0).floor().min(2.0) as u32;
                let peak = d.range(0.0, 0.55);
                let off = (q - centre) * self.spacing;
                let r = (off.x * off.x / (stretch * stretch) + off.y * off.y * stretch).sqrt()
                    / (self.hill_radius * size * (1.0 + lobes));
                nearest = nearest.min(r);
                if r >= 1.0 {
                    continue;
                }
                // A tower: near vertical walls under a rounded top (sqrt(1 - r^k), k 4 to 8),
                // some with a peaked summit; a cone: 1 - r^1.5.
                let mut rk = 1.0;
                for _ in 0..k {
                    rk *= r;
                }
                let cone = 1.0 - r * r.sqrt();
                let tower = (1.0 - rk).max(0.0).sqrt();
                let tower = tower + (cone * tower - tower) * peak;
                let shape = tower + (cone - tower) * self.cones;
                best = best.max(tall * shape);
            }
        }
        (best, nearest)
    }

    /// The depth (positive metres) of the dolines at `p`.
    fn dolines(&self, seed: u64, p: DVec2) -> f64 {
        if self.dolines <= 0.0 {
            return 0.0;
        }
        let cell = self.doline_radius * 5.0;
        let q = p / cell;
        let (ci, cj) = (q.x.floor() as i64, q.y.floor() as i64);
        let mut depth = 0.0f64;
        for dj in -1..=1 {
            for di in -1..=1 {
                let (i, j) = (ci + di, cj + dj);
                let h = cell_hash(seed, 2, i, j);
                if unit(h) >= self.dolines {
                    continue;
                }
                let mut d = Draw(h);
                let centre = DVec2::new(
                    i as f64 + 0.5 + draw_jitter(&mut d),
                    j as f64 + 0.5 + draw_jitter(&mut d),
                );
                let radius = self.doline_radius * d.range(0.5, 1.4);
                let r = (q - centre).length() * cell / radius;
                if r >= 1.0 {
                    continue;
                }
                let deep = radius * d.range(0.2, 0.5);
                // Steep collapse dolines in the wet tropics, bowls on dry ground.
                let r2 = r * r;
                let bowl = (1.0 - r2) * (1.0 - r2);
                let collapse = 1.0 - r2 * r2 * r2;
                depth = depth.max(deep * (bowl + (collapse - bowl) * self.wet));
            }
        }
        depth
    }

    /// The cenotes' local centres.
    fn cenotes(&self, lm: &Landmark) -> [Option<DVec2>; 2] {
        if self.cenote <= 0.0 {
            return [None, None];
        }
        let v = &lm.params.values;
        let a = DVec2::new(f64::from(v[14]), f64::from(v[15]));
        // The first at the centre (an atlas node), the second (if any) stored.
        [Some(DVec2::ZERO), (a.length_squared() > 0.0).then_some(a)]
    }

    /// The grike depth at `p` on a pavement patch.
    fn grikes(&self, seed: u64, p: DVec2) -> f64 {
        let dry = 1.0 - self.wet;
        if dry <= 0.05 {
            return 0.0;
        }
        let q = p / PAVEMENT_PATCH_M;
        let h = cell_hash(seed, 3, q.x.floor() as i64, q.y.floor() as i64);
        if unit(h) >= 0.6 * dry {
            return 0.0;
        }
        let mut d = Draw(h);
        let spacing = d.range(GRIKE_SPACING_M.0, GRIKE_SPACING_M.1);
        let g = self.grain_frame(p);
        // Two joint sets, the second about perpendicular to the first.
        let cross = DVec2::new(g.x, g.y + 0.2 * g.x);
        let groove = |x: f64, s: f64| {
            let f = (x / s).rem_euclid(1.0);
            let dist = (f - 0.5).abs() * s;
            (1.0 - dist / (0.5 * GRIKE_WIDTH_M)).clamp(0.0, 1.0)
        };
        // Patch edges fade over a tenth of the patch.
        let local = q - q.floor();
        let edge = local.x.min(1.0 - local.x).min(local.y.min(1.0 - local.y));
        let fade = smoothstep(0.0, 0.1, edge);
        GRIKE_DEPTH_M * groove(g.x, spacing).max(groove(cross.y, spacing * 1.3)) * fade
    }
}

/// Four noise values at `p` (each about -1 to 1): the hills' lobes (a wavelength of three hill
/// radii) and flutes (a fifth of a radius), the groups of hills (a fifth of the field) and the
/// field's edge (half the field).
fn noise(seed: u64, p: DVec2, hill_radius: f64, field: f64) -> [f64; 4] {
    let s = (seed & 0x7fff_ffff) as i32;
    let f = [
        1.0 / (3.0 * hill_radius),
        1.0 / (0.2 * hill_radius),
        5.0 / field,
        2.0 / field,
    ];
    let n = open_simplex_2s_3d(
        s,
        [p.x * f[0], p.x * f[1], p.x * f[2], p.x * f[3]],
        [p.y * f[0], p.y * f[1], p.y * f[2], p.y * f[3]],
        [0.0, 17.3, 41.9, 73.1],
    );
    [
        f64::from(n[0]),
        f64::from(n[1]),
        f64::from(n[2]),
        f64::from(n[3]),
    ]
}

/// A jitter of a hill or doline centre inside its cell, at most a quarter cell, so the 3 x 3
/// cells around a point hold every hill that reaches it.
fn draw_jitter(d: &mut Draw) -> f64 {
    d.range(-0.25, 0.25)
}

/// The share of `column`'s thickness in soluble rock (limestone, marble).
fn limestone_share(column: &crate::RockColumn) -> f64 {
    let total: f64 = column.bands.iter().map(|b| b.thickness_m).sum();
    if total <= 0.0 {
        return 0.0;
    }
    column
        .bands
        .iter()
        .filter(|b| matches!(b.family, RockFamily::Limestone | RockFamily::Marble))
        .map(|b| b.thickness_m)
        .sum::<f64>()
        / total
}

impl Recipe for Karst {
    fn kind(&self) -> LandmarkKind {
        LandmarkKind::Karst
    }

    fn stage(&self) -> RecipeStage {
        RecipeStage::PostHydrology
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
        let relief = params.effective_relief_m();
        let gravity =
            (PlanetParams::REFERENCE_GRAVITY_M_S2 / params.surface_gravity_m_s2).min(GRAVITY_CAP);
        let squat =
            (PlanetParams::STABLE_SLOPE_AT_REFERENCE / params.max_stable_slope()).clamp(0.5, 3.0);
        let radius_m = view.radius_m();
        let reach = view.boundary_reach_m();
        let mut out = Vec::new();
        // The vertex whose field last reached each one: a field spans tens of thousands on a small
        // planet, too many to look through a list of them.
        let mut reached_from = vec![usize::MAX; view.vertex_count()];
        for v in 0..view.vertex_count() {
            let h = splitmix64(seed ^ (v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            if unit(h) >= 0.08 {
                continue;
            }
            let Some((temp, moisture)) = view.climate(v) else {
                return out;
            };
            let e = view.elevation_m(v);
            if !view.continental(v)
                || e < ELEVATION_SHARE.0 * relief
                || e > ELEVATION_SHARE.1 * relief
                || temp < -8.0
            {
                continue;
            }
            let slope = view.slope(v);
            if slope > MAX_SLOPE {
                continue;
            }
            let share = limestone_share(&view.province(v).rock_column);
            if share < MIN_LIMESTONE {
                continue;
            }
            let here = view.drainage(v);
            if here.is_some_and(|d| d.lake || d.strahler > 0) {
                continue;
            }
            let mut draw = Draw(h);
            let field =
                (FIELD_M.0 + (FIELD_M.1 - FIELD_M.0) * share.min(1.0)) * draw.range(0.75, 1.1);
            // No lake inside the field (its level is not moved).
            let ring = (field / view.spacing_m()).ceil() as usize;
            let mut lake = false;
            let mut frontier = vec![v];
            reached_from[v] = v;
            for _ in 0..ring {
                let mut next = Vec::new();
                for &u in &frontier {
                    for &n in view.neighbours(u) {
                        let n = n as usize;
                        if reached_from[n] == v {
                            continue;
                        }
                        reached_from[n] = v;
                        if view.drainage(n).is_some_and(|d| d.lake) {
                            lake = true;
                        }
                        next.push(n);
                    }
                }
                frontier = next;
                if lake {
                    break;
                }
            }
            if lake {
                continue;
            }
            let wet = smoothstep(WARM_C.0, WARM_C.1, temp) * smoothstep(WET.0, WET.1, moisture);
            // The stage: cones on uplifted or high limestone, towers on a low plain near the
            // base level, a cenote plain on flat young ground near the sea.
            let uplift = view.uplift(v).clamp(0.0, 1.0);
            let high = (e / (0.15 * relief)).min(1.0);
            let cones = (0.6 * uplift + 0.6 * high).clamp(0.0, 1.0) * draw.range(0.7, 1.2);
            let cones = cones.min(1.0);
            let coastal = 1.0 - (view.boundary_distance_m(v) / reach).min(1.0);
            let flat = 1.0 - slope / MAX_SLOPE;
            let cenote_plain = wet * flat * (1.0 - high) * draw.unit();
            let towers = (wet * share.min(0.6) / 0.6 * (1.0 - 0.7 * cenote_plain)).min(1.0) * 0.85;
            let height = (HILL_M.0
                + (HILL_M.1 - HILL_M.0) * draw.unit() * (0.4 + 0.6 * share.min(1.0)))
                * gravity;
            let height = height.min(0.1 * relief.max(1_000.0));
            let hill_radius = height
                * draw.range(TOWER_RADIUS_OVER_HEIGHT.0, TOWER_RADIUS_OVER_HEIGHT.1)
                * squat
                * (1.0 + 0.9 * cones);
            let spacing = (height * draw.range(SPACING_OVER_HEIGHT.0, SPACING_OVER_HEIGHT.1))
                .max(hill_radius * 1.5 * (1.0 - 0.3 * cones));
            let dolines = (0.15 + 0.5 * wet * (1.0 - towers * (1.0 - cones))) * share.min(1.0)
                + 0.1 * (1.0 - wet);
            let doline_radius = draw.range(15.0, 70.0) * (1.0 + wet);
            let mut grain = DVec2::new(draw.range(-1.0, 1.0), draw.range(-1.0, 1.0));
            if grain.length_squared() < 1.0e-6 {
                grain = DVec2::X;
            }
            let grain = grain.normalize();
            let plain = e - draw.range(0.0, 10.0);
            let water_table = plain - draw.range(WATER_TABLE_M.0, WATER_TABLE_M.1);
            let has_cenotes = wet > 0.3 && (cenote_plain > 0.25 || draw.unit() < 0.4);
            let cenote = if has_cenotes {
                draw.range(20.0, 60.0)
            } else {
                0.0
            };
            // The centre on an atlas node (the first cenote's water); a second cenote on a node
            // one or two cells away when the field is a cenote plain.
            let centre = snap_to_node(view.dir(v), view.cells());
            let mut values = [0.0f32; 16];
            values[0] = wet as f32;
            values[1] = plain as f32;
            values[2] = field as f32;
            values[3] = spacing as f32;
            values[4] = height as f32;
            values[5] = hill_radius as f32;
            values[6] = towers as f32;
            values[7] = cones as f32;
            values[8] = dolines.min(1.0) as f32;
            values[9] = doline_radius as f32;
            values[10] = grain.x as f32;
            values[11] = grain.y as f32;
            values[12] = water_table as f32;
            values[13] = cenote as f32;
            if has_cenotes && cenote_plain > 0.25 {
                let nbr = view.neighbours(v);
                let u = nbr[(draw.unit() * nbr.len() as f64) as usize % nbr.len()] as usize;
                let second = snap_to_node(view.dir(u), view.cells());
                if (second - centre).length() > 1.0e-9 {
                    let probe = Landmark {
                        id: 0,
                        kind: LandmarkKind::Karst,
                        dir: centre,
                        footprint_m: 0.0,
                        base_m: 0.0,
                        score: 0.0,
                        params: LandmarkParams::default(),
                    };
                    let at = probe.term_point(second, radius_m, 0.0);
                    if at.distance_m < 0.7 * field {
                        values[14] = at.east_m as f32;
                        values[15] = at.north_m as f32;
                    }
                }
            }
            let score = share.min(1.0)
                * (0.35 + 0.65 * wet)
                * (0.5 + 0.5 * flat)
                * (0.7 + 0.3 * coastal)
                * (0.6 + 0.4 * draw.unit());
            out.push(LandmarkSite {
                dir: centre,
                footprint_m: field,
                score: score as f32,
                params: LandmarkParams {
                    seed: splitmix64(h ^ 0x4B41_5253),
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
        let f = Field::of(lm);
        let seed = lm.params.seed;
        let p = DVec2::new(at.east_m, at.north_m);
        let ground = at.ground_m;
        // The field fades out over its outer quarter: fewer hills, the plain back to the land.
        let inner = 1.0 - smoothstep(0.7 * f.radius, 0.97 * f.radius, at.distance_m);
        // The alluvial plain between towers (and the common base of cones, flattened less).
        let flatten = f.wet * (1.0 - 0.5 * f.cones) * inner;
        let plain = f.plain + (ground - f.plain) * PLAIN_KEEP;
        let mut surface = ground + (plain - ground) * flatten;
        // Closed depressions.
        surface -= f.dolines(seed, p) * inner;
        let n = noise(seed, p, f.hill_radius, f.radius);
        // Groups and gaps of hills, and a ragged field edge.
        let edge = 1.0
            - smoothstep(
                0.6 * f.radius,
                0.97 * f.radius,
                at.distance_m * (1.0 - 0.3 * n[3]),
            );
        let groups = smoothstep(-0.45, 0.25, n[2]);
        // Crags: two finer octaves of the walls and a broken summit surface, evaluated only where
        // hills can stand.
        let crag = if f.towers > 0.0 {
            let s = ((seed >> 32) & 0x7fff_ffff) as i32;
            let (a, b) = (1.0 / (0.07 * f.hill_radius), 1.0 / (0.025 * f.hill_radius));
            let c = open_simplex_2s_3d(
                s,
                [p.x * a, p.x * b, p.x * a * 0.5, 0.0],
                [p.y * a, p.y * b, p.y * a * 0.5, 0.0],
                [3.7, 9.1, 21.3, 0.0],
            );
            [f64::from(c[0]), f64::from(c[1]), f64::from(c[2])]
        } else {
            [0.0; 3]
        };
        let lobes =
            (0.22 * n[0] + 0.07 * n[1] + 0.04 * crag[0] + 0.015 * crag[1]).clamp(-0.25, 0.3);
        let (mut hill, nearest) = f.hills(seed, p, f.towers * edge * groups, lobes);
        // Cockpits: the common base of a cone field sinks between the cones.
        if f.cones > 0.0 && f.towers > 0.0 {
            let open = smoothstep(0.9, 1.6, nearest);
            surface -= 0.25 * f.height * f.cones * f.towers * open * inner;
        }
        // In the wet style every depression ends on the sediment at the water table, so the
        // cenotes alone hold open water; on dry limestone the table lies deep.
        let fill = if f.cenote > 0.0 { 1.0 } else { f.wet };
        let dry = f.water_table + DRY_ABOVE_TABLE_M;
        surface += (dry - surface).max(0.0) * inner * fill;
        if f.cenote > 0.0 {
            for c in f.cenotes(lm).into_iter().flatten() {
                let r = (p - c).length() / f.cenote;
                // No hill stands on a cenote.
                hill *= smoothstep(1.5, 3.0, r);
                if r < 1.0 {
                    let floor = f.water_table - CENOTE_DEPTH_M;
                    let shaft = 1.0 - smoothstep(0.8, 1.0, r);
                    surface = surface.min(surface + (floor - surface) * shaft);
                }
            }
        }
        surface -= f.grikes(seed, p) * inner;
        if hill > 0.0 {
            let base = f.plain.min(surface.max(f.plain - f.height));
            let top = base + f.height * hill * (1.0 + 0.06 * crag[2]);
            surface = smooth_max(surface, top, 0.04 * f.height + 1.0);
        }
        let (lo, hi) = self.height_bounds_m(lm);
        (surface - ground).clamp(lo, hi)
    }

    fn height_bounds_m(&self, lm: &Landmark) -> (f64, f64) {
        let f = Field::of(lm);
        let doline = f.doline_radius * 1.4 * 0.5;
        let lo =
            -(f.height * 2.0 + doline + CENOTE_DEPTH_M + WATER_TABLE_M.1 + GRIKE_DEPTH_M + 50.0);
        (lo, f.height * 2.3 + 50.0)
    }

    fn material_term(&self, lm: &Landmark, q: &MaterialQuery) -> Option<Material> {
        if q.depth_m > 4.0 {
            return None;
        }
        let f = Field::of(lm);
        let p = DVec2::new(q.at.east_m, q.at.north_m);
        // Bare limestone on tower walls and in cenote shafts; pavements bare; in the wet tropics
        // the gentler shoulders and tops of the hills keep a skin of soil and green.
        if q.slope > 1.2 {
            return Some(Material::ROCK);
        }
        if f.wet > 0.5 && f.towers > 0.0 && q.at.ground_m > f.plain + 0.3 * f.height {
            return Some(Material::GRASS);
        }
        if f.cenote > 0.0 {
            for c in f.cenotes(lm).into_iter().flatten() {
                if (p - c).length() < f.cenote * 1.05 {
                    return Some(Material::ROCK);
                }
            }
        }
        if f.grikes(lm.params.seed, p) > 0.0
            || (f.wet < 0.5 && q.slope < 0.15 && {
                let pq = p / PAVEMENT_PATCH_M;
                let h = cell_hash(lm.params.seed, 3, pq.x.floor() as i64, pq.y.floor() as i64);
                unit(h) < 0.6 * (1.0 - f.wet)
            })
        {
            return Some(Material::ROCK);
        }
        // Soil gathers on the floors of the wet dolines: green, not the beach the low ground
        // near a water level would get.
        if f.wet > 0.5 && q.slope < 0.6 && q.at.ground_m < f.plain - 2.0 {
            return Some(Material::GRASS);
        }
        None
    }

    fn water_bodies(&self, lm: &Landmark, radius_m: f64) -> Vec<LandmarkWater> {
        let f = Field::of(lm);
        f.cenotes(lm)
            .into_iter()
            .flatten()
            .map(|c| LandmarkWater {
                dir: local_dir(lm, c.x, c.y, radius_m),
                level_m: f.water_table,
                allowance_m: 2.4 * CENOTE_DEPTH_M,
                reach_m: CENOTE_REACH_M,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;

    fn landmark(seed: u64, wet: f32, cones: f32, cenote: f32) -> Landmark {
        let mut values = [0.0f32; 16];
        values[0] = wet;
        values[1] = 100.0;
        values[2] = 6_000.0;
        values[3] = 450.0;
        values[4] = 180.0;
        values[5] = 120.0;
        values[6] = 0.8;
        values[7] = cones;
        values[8] = 0.4;
        values[9] = 40.0;
        values[10] = 0.8;
        values[11] = 0.6;
        values[12] = 88.0;
        values[13] = cenote;
        values[14] = 1_500.0;
        values[15] = 300.0;
        Landmark {
            id: 0,
            kind: LandmarkKind::Karst,
            dir: DVec3::new(-0.2, 0.5, 0.84).normalize(),
            footprint_m: 6_000.0,
            base_m: 100.0,
            score: 1.0,
            params: LandmarkParams { seed, values },
        }
    }

    fn surface(lm: &Landmark, x: f64, y: f64, ground: f64) -> f64 {
        let r = 600_000.0;
        let at = lm.term_point(local_dir(lm, x, y, r), r, ground);
        ground + Karst.height_term(lm, &at)
    }

    /// Wet towers rise steeply over a flat plain: along a transect the surface spends most of
    /// its length near the plain and reaches over two thirds of the height somewhere, with
    /// slopes over 2 on the walls.
    #[test]
    fn wet_towers_rise_steeply_from_a_plain() {
        let lm = landmark(4, 1.0, 0.0, 0.0);
        let mut near_plain = 0;
        let mut top = f64::MIN;
        let mut steep = 0;
        let mut last: Option<f64> = None;
        let n = 3_000;
        for k in 0..n {
            let x = -3_000.0 + 2.0 * f64::from(k);
            let s = surface(&lm, x, 200.0, 105.0 + 0.002 * x);
            if (s - 100.0).abs() < 8.0 {
                near_plain += 1;
            }
            top = top.max(s);
            if last.is_some_and(|prev| ((s - prev) / 2.0f64).abs() > 2.0) {
                steep += 1;
            }
            last = Some(s);
        }
        assert!(near_plain > n / 3, "{near_plain}");
        assert!(top > 100.0 + 0.66 * 180.0, "{top}");
        assert!(steep > 5, "{steep}");
    }

    /// Dry karst grows no towers: pavements and dolines only, within a few tens of metres of
    /// the ground.
    #[test]
    fn dry_karst_is_pavement_and_dolines() {
        let mut lm = landmark(4, 0.0, 0.0, 0.0);
        lm.params.values[6] = 0.0;
        let mut grikes = 0;
        for k in 0..4_000 {
            let x = -2_000.0 + f64::from(k);
            let g = 140.0;
            let s = surface(&lm, x, 50.0, g);
            assert!(s <= g + 0.01, "{x}: {s}");
            assert!(s > g - 80.0, "{x}: {s}");
            if g - s > 0.5 && g - s <= GRIKE_DEPTH_M + 0.01 {
                grikes += 1;
            }
        }
        assert!(grikes > 50, "{grikes}");
    }

    /// The cenote drops below the water table at its centre and holds water there.
    #[test]
    fn cenotes_reach_the_water_table() {
        let lm = landmark(9, 1.0, 0.0, 40.0);
        let s = surface(&lm, 0.0, 0.0, 104.0);
        assert!(s < 88.0 - 5.0, "{s}");
        let w = Karst.water_bodies(&lm, 600_000.0);
        assert_eq!(w.len(), 2);
        assert!(w.iter().all(|b| b.level_m == 88.0));
    }

    /// Outside the cenotes no ground of the field's inside lies under the water table, so a
    /// doline or a cockpit never shows a ring of water around a dry floor.
    #[test]
    fn only_the_cenotes_lie_under_the_water_table() {
        for cones in [0.0, 1.0] {
            let lm = landmark(9, 1.0, cones, 40.0);
            for k in 0..8_000 {
                let x = -4_000.0 + f64::from(k);
                let y = 60.0;
                let s = surface(&lm, x, y, 104.0);
                assert!(s > 88.0, "{x}: {s}");
            }
        }
    }

    /// Continuous and bounded along a transect, zero at the footprint.
    #[test]
    fn the_term_is_continuous_and_bounded() {
        for (wet, cones) in [(1.0, 0.0), (1.0, 1.0), (0.2, 0.3)] {
            let lm = landmark(2, wet, cones, 30.0);
            let (lo, hi) = Karst.height_bounds_m(&lm);
            let r = 600_000.0;
            let mut last: Option<f64> = None;
            for k in 0..12_000 {
                let x = -6_000.0 + f64::from(k);
                let at = lm.term_point(local_dir(&lm, x, 37.0, r), r, 110.0);
                let h = Karst.height_term(&lm, &at);
                assert!(h >= lo && h <= hi);
                if let Some(p) = last {
                    // Tower walls are near vertical: a step of up to a tower height over 1 m
                    // is allowed only inside the field.
                    if x.abs() > 0.97 * 6_000.0 {
                        assert!((h - p).abs() < 1.0, "{x}");
                    }
                }
                last = Some(h);
            }
        }
    }

    /// Two seeds place different hills.
    #[test]
    fn two_seeds_differ() {
        let a = landmark(1, 1.0, 0.0, 0.0);
        let b = landmark(2, 1.0, 0.0, 0.0);
        let mut diff = 0;
        for k in 0..200 {
            let x = -2_000.0 + 20.0 * f64::from(k);
            if (surface(&a, x, 0.0, 100.0) - surface(&b, x, 0.0, 100.0)).abs() > 20.0 {
                diff += 1;
            }
        }
        assert!(diff > 20, "{diff}");
    }
}
