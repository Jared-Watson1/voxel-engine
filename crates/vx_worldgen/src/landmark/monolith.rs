//! The monolith recipe (D68, the phase 1 proving recipe): a lone dome or inselberg of hard rock
//! rising sharply from a worn plain.
//!
//! Process: a body of rock much harder than its surroundings (a granite pluton, a massive
//! arkose or conglomerate) sits under a plain that weathering and wash have lowered for a long
//! time; the soft rock goes, the hard body stays as a steep sided dome (a bornhardt) with a thin
//! apron of scree at its foot. Widely jointed rock leaves one smooth whaleback (Uluru, Sugarloaf
//! Mountain); closely jointed rock splits into a cluster of domes (Kata Tjuta) and leaves tors of
//! corestones on the summit. Fires where the crust is continental, old and stable (a shield, or
//! a platform or basin with massive beds), far from plate boundaries, on low flat land.
//!
//! Calibration (from general geomorphology, not checked against sources in this session; to be
//! cited by the phase 2 review): bornhardts stand 50 to 700 m over their plains (Uluru 348 m and
//! 3.6 by 1.9 km, Kata Tjuta 546 m over 22 km^2 of domes, Spitzkoppe about 700 m), sides of 50 to
//! 90 degrees, so a width of three to six heights; gravity scales the height like the relief
//! (D69, `(g_ref / g)` capped at twice the configured height).
//!
//! Stage: pre hydrology, so the drainage of the plain routes around the dome.
//!
//! [`LandmarkParams::values`] layout: 0 height (m), 1 radius (m), 2 elongation (1 to 1.8), 3 and
//! 4 the long axis as a unit vector in the east and north frame, 5 the wall exponent (steeper
//! for larger), 6 the dome count (1 to 5), 7 the joint spacing (m), 8 the tor share (0 smooth
//! dome, up to 1 a summit of corestones), 9 the rock family (`RockFamily as u8`), 10 the flank
//! fluting amplitude (share of the radius), 11 the age (Myr).

use glam::{DVec2, DVec3};
use vx_core::PlanetParams;
use vx_voxel::Material;

use crate::geology::ProvinceKind;
use crate::rock::{Draw, RockFamily};
use crate::seed::splitmix64;
use crate::simplex::open_simplex_2s_3d;

use super::{
    AtlasView, ElevationGrid, Landmark, LandmarkKind, LandmarkParams, LandmarkSite, MaterialQuery,
    Recipe, RecipeStage, SdfBounds, SdfTerm, TermPoint, write_height_terms,
};

/// The monolith recipe.
pub struct Monolith;

/// Radius at which the counts and spacings hold; counts scale with the area.
const REFERENCE_RADIUS_M: f64 = 600_000.0;
/// Most monoliths on a 600 km planet at density 1.
const MAX_COUNT: f64 = 5.0;
/// Least spacing between two monoliths at 600 km, metres.
const MIN_SPACING_M: f64 = 60_000.0;
/// Share of the vertices considered as candidates (a seeded thinning, so candidates spread).
const CANDIDATE_SHARE: f64 = 0.04;
/// Plain conditions: steepest atlas slope to a neighbour, elevation band as a share of the
/// relief, least distance to a plate boundary as a share of its reach, most uplift.
const PLAIN_SLOPE: f64 = 0.04;
const PLAIN_ELEVATION: (f64, f64) = (0.01, 0.4);
const INTERIOR_SHARE: f64 = 0.5;
const PLAIN_UPLIFT: f64 = 0.35;
/// Radius over height range of the domes (a width of 3.2 to 6.4 heights).
const RADIUS_OVER_HEIGHT: (f64, f64) = (1.6, 3.2);
/// Least dome radius, metres: below it a dome falls between the atlas nodes entirely.
const MIN_RADIUS_M: f64 = 500.0;
/// Footprint over radius: the domes of a cluster spread to 1.35 radii, the apron to 1.3 of a
/// dome.
const FOOTPRINT_OVER_RADIUS: f64 = 1.9;
/// Height of the scree apron as a share of the height, and its outer reach in dome radii.
const APRON_SHARE: f64 = 0.05;
const APRON_REACH: f64 = 1.35;
/// Width of the smooth maximum between the dome and the ground, as a share of the height.
const BLEND_SHARE: f64 = 0.06;
/// The most the term may raise the ground beyond the height, as a share of it (the ground
/// under the dome can lie below its base).
const GROUND_ALLOWANCE: f64 = 0.5;
/// Factor on the configured height that gravity may reach (D69).
const GRAVITY_CAP: f64 = 2.0;
/// Corestones of a tor: count range and their size over the joint spacing.
const TOR_STONES: (u64, u64) = (3, 7);
const TOR_SIZE_OVER_JOINT: (f64, f64) = (0.35, 0.7);

/// One dome of the cluster in the landmark's frame.
#[derive(Debug, Clone, Copy)]
struct Dome {
    centre: DVec2,
    radius: f64,
    height: f64,
}

/// The domes of a landmark, a pure function of its parameters: the main dome at the centre,
/// the others around it, smaller and lower.
fn domes(lm: &Landmark) -> ([Dome; 5], usize) {
    let v = &lm.params.values;
    let radius = f64::from(v[1]);
    let height = f64::from(v[0]);
    let count = (v[6] as usize).clamp(1, 5);
    let mut draw = Draw(splitmix64(lm.params.seed ^ 0xD0E5));
    let mut out = [Dome {
        centre: DVec2::ZERO,
        radius,
        height,
    }; 5];
    if count > 1 {
        out[0].radius = radius * 0.6;
        for d in out.iter_mut().take(count).skip(1) {
            let mut offset = DVec2::new(draw.range(-1.0, 1.0), draw.range(-1.0, 1.0));
            if offset.length_squared() < 1.0e-6 {
                offset = DVec2::X;
            }
            let along = draw.range(0.45, 0.8) * radius;
            *d = Dome {
                centre: offset.normalize() * along,
                radius: radius * draw.range(0.32, 0.55),
                height: height * draw.range(0.55, 0.9),
            };
        }
    }
    (out, count)
}

/// The dome profile at normalised distance `r` (1 at the foot): a rounded top on near
/// vertical walls, `sqrt(1 - r^k)`, then the scree apron.
fn profile(r: f64, k: f64) -> f64 {
    let dome = if r < 1.0 {
        // r^k for k in 2 to 8 without powf (D13): k is quantised to even integers by the recipe.
        let mut rk = 1.0;
        let mut e = 0;
        while (e as f64) < k {
            rk *= r;
            e += 1;
        }
        (1.0 - rk).max(0.0).sqrt()
    } else {
        0.0
    };
    let t = ((r - 0.85) / (APRON_REACH - 0.85)).clamp(0.0, 1.0);
    let apron = APRON_SHARE * (1.0 - t * t * (3.0 - 2.0 * t));
    dome.max(apron)
}

/// Polynomial smooth maximum of `a` and `b` with width `k`.
fn smooth_max(a: f64, b: f64, k: f64) -> f64 {
    if k <= 0.0 {
        return a.max(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.max(b) + h * h * k * 0.25
}

impl Monolith {
    /// The normalised distance of `at` from the nearest dome's foot (below 1 on a dome) and the
    /// relative height of the form there (0 to 1 of the landmark's height).
    fn shape(&self, lm: &Landmark, at: &TermPoint) -> (f64, f64) {
        let v = &lm.params.values;
        let axis = DVec2::new(f64::from(v[3]), f64::from(v[4]));
        let elongation = f64::from(v[2]).max(1.0);
        let k = f64::from(v[5]);
        let flute = f64::from(v[10]);
        let height = f64::from(v[0]).max(1.0);
        let p = DVec2::new(at.east_m, at.north_m);
        // Fluting: vertical gullies down the walls, a noise of the direction at about ten
        // flutes around a dome.
        let n = if flute > 0.0 {
            let f = 10.0 / f64::from(v[1]).max(1.0) * 600_000.0;
            let d = at.dir * f;
            f64::from(
                open_simplex_2s_3d(
                    (lm.params.seed & 0x7fff_ffff) as i32,
                    [d.x; 4],
                    [d.y; 4],
                    [d.z; 4],
                )[0],
            )
        } else {
            0.0
        };
        let (cluster, count) = domes(lm);
        let mut best_r = f64::MAX;
        let mut best_h = 0.0f64;
        for d in cluster.iter().take(count) {
            let q = p - d.centre;
            let u = q.dot(axis) / elongation;
            let w = q.perp_dot(axis) * elongation;
            let r = (u * u + w * w).sqrt() / d.radius.max(1.0) * (1.0 + flute * n);
            best_r = best_r.min(r);
            best_h = best_h.max(d.height / height * profile(r, k));
        }
        (best_r, best_h)
    }
}

impl Recipe for Monolith {
    fn kind(&self) -> LandmarkKind {
        LandmarkKind::Monolith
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
        let relief = params.effective_relief_m();
        let gravity =
            (PlanetParams::REFERENCE_GRAVITY_M_S2 / params.surface_gravity_m_s2).min(GRAVITY_CAP);
        let top = params.atlas.monolith_height_m * gravity;
        let reach = view.boundary_reach_m();
        let mut out = Vec::new();
        for v in 0..view.vertex_count() {
            let h = splitmix64(seed ^ (v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            if (h >> 11) as f64 * (1.0 / (1u64 << 53) as f64) >= CANDIDATE_SHARE {
                continue;
            }
            let e = view.elevation_m(v);
            if !view.continental(v)
                || e < PLAIN_ELEVATION.0 * relief
                || e > PLAIN_ELEVATION.1 * relief
                || view.boundary_distance_m(v) < INTERIOR_SHARE * reach
                || view.uplift(v) > PLAIN_UPLIFT
            {
                continue;
            }
            let slope = view.slope(v);
            if slope > PLAIN_SLOPE {
                continue;
            }
            let province = view.province(v);
            let (kind_weight, families): (f64, &[(RockFamily, f64)]) = match province.kind {
                ProvinceKind::Shield => (
                    1.0,
                    &[
                        (RockFamily::Granite, 4.0),
                        (RockFamily::Gneiss, 1.0),
                        (RockFamily::Quartzite, 1.0),
                    ],
                ),
                ProvinceKind::Platform => (
                    0.7,
                    &[
                        (RockFamily::RedSandstone, 3.0),
                        (RockFamily::Sandstone, 2.0),
                        (RockFamily::Conglomerate, 2.0),
                    ],
                ),
                ProvinceKind::Basin => (
                    0.4,
                    &[
                        (RockFamily::Conglomerate, 2.0),
                        (RockFamily::RedSandstone, 1.0),
                    ],
                ),
                _ => continue,
            };
            let mut draw = Draw(h);
            let flatness = 1.0 - slope / PLAIN_SLOPE;
            let age = (f64::from(province.age_myr) / 3000.0).min(1.0);
            let score = kind_weight
                * (0.4 + 0.6 * flatness)
                * (0.6 + 0.4 * age)
                * (0.5 + 0.5 * draw.unit());
            let family = draw.pick(families);
            let (j0, j1) = family.joint_range_m();
            let joint = draw.range(j0, j1);
            // Close joints split the body into a cluster and leave tors; wide ones one dome.
            let closeness = 1.0 - (joint - j0) / (j1 - j0).max(1.0e-9);
            let count = if closeness < 0.4 {
                1.0
            } else {
                2.0 + (draw.unit() * 4.0).floor().min(3.0)
            };
            let height = top * draw.range(0.4, 1.0);
            let radius =
                (height * draw.range(RADIUS_OVER_HEIGHT.0, RADIUS_OVER_HEIGHT.1)).max(MIN_RADIUS_M);
            let mut axis = DVec2::new(draw.range(-1.0, 1.0), draw.range(-1.0, 1.0));
            if axis.length_squared() < 1.0e-6 {
                axis = DVec2::X;
            }
            let axis = axis.normalize();
            // Even exponents 2 to 8: steeper walls in harder, more massive rock.
            let k = 2.0 * (1.0 + (draw.unit() * 4.0).floor().min(3.0));
            let mut values = [0.0f32; 16];
            values[0] = height as f32;
            values[1] = radius as f32;
            values[2] = draw.range(1.0, 1.8) as f32;
            values[3] = axis.x as f32;
            values[4] = axis.y as f32;
            values[5] = k as f32;
            values[6] = count as f32;
            values[7] = joint as f32;
            values[8] = if closeness > 0.6 {
                draw.range(0.5, 1.0) as f32
            } else {
                0.0
            };
            values[9] = f32::from(family as u8);
            values[10] = draw.range(0.0, 0.06) as f32;
            values[11] = province.age_myr;
            out.push(LandmarkSite {
                dir: view.dir(v),
                footprint_m: radius * FOOTPRINT_OVER_RADIUS,
                score: (score * (0.4 + 0.6 * height / top)) as f32,
                params: LandmarkParams {
                    seed: splitmix64(h ^ 0x4D4F_4E4F),
                    values,
                },
            });
        }
        out
    }

    fn write_elevation(&self, grid: &mut ElevationGrid<'_>, lm: &Landmark) {
        write_height_terms(self, grid, lm);
        // The hard body is a province of its own rock, so the terrain pass colours the dome by
        // it.
        let family = RockFamily::from_u8(lm.params.values[9] as u8).unwrap_or(RockFamily::Granite);
        let datum = f64::from(lm.base_m) + f64::from(lm.params.values[0]);
        if let Some(id) = grid.add_intrusion(family, lm.dir, datum, lm.params.values[11]) {
            let reach = f64::from(lm.params.values[1]) * 1.1;
            for v in grid.nodes_within(lm.dir, reach) {
                grid.set_province(v, id);
            }
        }
    }

    fn height_term(&self, lm: &Landmark, at: &TermPoint) -> f64 {
        if at.distance_m >= lm.footprint_m {
            return 0.0;
        }
        let height = f64::from(lm.params.values[0]);
        let radius = f64::from(lm.params.values[1]).max(1.0);
        let (_, rel) = self.shape(lm, at);
        let target = f64::from(lm.base_m) + height * rel;
        let raised = smooth_max(at.ground_m, target, BLEND_SHARE * height) - at.ground_m;
        // Fades to zero before the footprint, so the term is continuous where it stops.
        let t = ((at.distance_m / radius - 1.45) / (FOOTPRINT_OVER_RADIUS - 0.05 - 1.45))
            .clamp(0.0, 1.0);
        let fade = 1.0 - t * t * (3.0 - 2.0 * t);
        (raised * fade).clamp(0.0, height * (1.0 + GROUND_ALLOWANCE))
    }

    fn height_bounds_m(&self, lm: &Landmark) -> (f64, f64) {
        (
            0.0,
            f64::from(lm.params.values[0]) * (1.0 + GROUND_ALLOWANCE),
        )
    }

    fn sdf_bounds(&self, lm: &Landmark) -> Option<SdfBounds> {
        let tor = f64::from(lm.params.values[8]);
        if tor <= 0.0 {
            return None;
        }
        let joint = f64::from(lm.params.values[7]);
        let height = f64::from(lm.params.values[0]);
        Some(SdfBounds {
            centre: DVec3::new(0.0, 0.0, height),
            radius_m: 4.0 * joint + 8.0,
        })
    }

    fn sdf_term(&self, lm: &Landmark, local: DVec3) -> Option<SdfTerm> {
        let tor = f64::from(lm.params.values[8]);
        if tor <= 0.0 {
            return None;
        }
        let joint = f64::from(lm.params.values[7]);
        let height = f64::from(lm.params.values[0]);
        let mut draw = Draw(splitmix64(lm.params.seed ^ 0x7012));
        let stones = TOR_STONES.0 + (draw.unit() * (TOR_STONES.1 - TOR_STONES.0) as f64) as u64;
        let mut d = f64::MAX;
        let mut z = height;
        for k in 0..stones {
            let size = joint * draw.range(TOR_SIZE_OVER_JOINT.0, TOR_SIZE_OVER_JOINT.1) * tor;
            let spread = if k == 0 { 0.0 } else { 1.6 * joint };
            let offset = DVec2::new(draw.range(-1.0, 1.0), draw.range(-1.0, 1.0)) * spread;
            let mut turn = DVec2::new(draw.range(-1.0, 1.0), draw.range(-1.0, 1.0));
            if turn.length_squared() < 1.0e-6 {
                turn = DVec2::X;
            }
            let turn = turn.normalize();
            // Stacked: every third stone sits on the previous one, the others on the summit.
            let base = if k % 3 == 2 { z } else { height - 0.3 * size };
            let centre = DVec3::new(offset.x, offset.y, base + size * 0.8);
            z = centre.z + size * 0.8;
            let q = local - centre;
            let qx = q.x * turn.x + q.y * turn.y;
            let qy = -q.x * turn.y + q.y * turn.x;
            let half = DVec3::new(size, size * draw.range(0.6, 1.0), size * 0.8);
            let round = 0.3 * size;
            let e = DVec3::new(qx.abs(), qy.abs(), q.z.abs()) - half + DVec3::splat(round);
            let outside = e.max(DVec3::ZERO).length();
            let inside = e.x.max(e.y).max(e.z).min(0.0);
            d = d.min(outside + inside - round);
        }
        Some(SdfTerm::Union(d))
    }

    fn material_term(&self, lm: &Landmark, q: &MaterialQuery) -> Option<Material> {
        if q.in_sdf {
            return Some(Material::ROCK);
        }
        let (r, _) = self.shape(lm, &q.at);
        if r < 0.97 {
            Some(Material::ROCK)
        } else if r < APRON_REACH && q.depth_m < 1.0 {
            Some(Material::GRAVEL)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn landmark(seed: u64, count: f32, tor: f32) -> Landmark {
        let mut values = [0.0f32; 16];
        values[0] = 400.0;
        values[1] = 1500.0;
        values[2] = 1.3;
        values[3] = 0.6;
        values[4] = 0.8;
        values[5] = 4.0;
        values[6] = count;
        values[7] = 12.0;
        values[8] = tor;
        values[9] = RockFamily::Granite as u8 as f32;
        values[10] = 0.03;
        Landmark {
            id: 0,
            kind: LandmarkKind::Monolith,
            dir: DVec3::new(0.3, 0.4, 0.866).normalize(),
            footprint_m: 1500.0 * FOOTPRINT_OVER_RADIUS,
            base_m: 200.0,
            score: 1.0,
            params: LandmarkParams { seed, values },
        }
    }

    fn at(lm: &Landmark, east_m: f64, north_m: f64, ground_m: f64) -> TermPoint {
        let r = 600_000.0;
        let (e, n) = lm.frame();
        let p = lm.dir * r + e * east_m + n * north_m;
        lm.term_point(p.normalize(), r, ground_m)
    }

    /// The term rises to the height at the centre over a plain at the base, falls to zero before
    /// the footprint, stays inside its bounds and is continuous along a transect.
    #[test]
    fn the_dome_rises_to_its_height_and_fades_inside_its_footprint() {
        let m = Monolith;
        for count in [1.0, 4.0] {
            let lm = landmark(7, count, 0.0);
            let top = m.height_term(&lm, &at(&lm, 0.0, 0.0, 200.0));
            assert!(top > 0.9 * 400.0 && top <= 400.0 * 1.06, "{count}: {top}");
            let (lo, hi) = m.height_bounds_m(&lm);
            let mut last = top;
            for k in 1..=4000 {
                let x = f64::from(k);
                let h = m.height_term(&lm, &at(&lm, x, 0.0, 200.0));
                assert!(h >= lo && h <= hi);
                if x >= lm.footprint_m {
                    assert_eq!(h, 0.0, "{x}");
                }
                assert!(
                    (h - last).abs() < 60.0,
                    "{count} step at {x}: {last} to {h}"
                );
                last = h;
            }
        }
    }

    /// The tor's distance term is negative on the summit and positive at the bounds' surface.
    #[test]
    fn the_tor_sits_on_the_summit_inside_its_bounds() {
        let m = Monolith;
        let lm = landmark(9, 1.0, 1.0);
        let b = m.sdf_bounds(&lm).expect("a tor has bounds");
        let Some(SdfTerm::Union(d)) = m.sdf_term(&lm, DVec3::new(0.0, 0.0, 400.0 + 2.0)) else {
            panic!("a union");
        };
        assert!(d < 0.0, "{d}");
        for dir in [DVec3::X, DVec3::Y, DVec3::Z, DVec3::NEG_X, DVec3::NEG_Y] {
            let p = b.centre + dir * b.radius_m;
            let Some(SdfTerm::Union(d)) = m.sdf_term(&lm, p) else {
                panic!("a union");
            };
            assert!(d > 2.0, "{dir}: {d}");
        }
    }
}
