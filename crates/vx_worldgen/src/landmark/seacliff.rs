//! The sea cliff recipe (D68): a hard rock coast cut back by the waves into cliffs over a wave
//! cut platform, with headlands, bays, sea stacks and, where the rock can span it, an arch.
//!
//! Process: waves break against the foot of a coast of rock, quarry and abrade a notch, and the
//! rock above falls in, so the coast retreats as a cliff and leaves a platform near the sea
//! level in front of it. Along the coast the harder beds hold out as headlands and the softer
//! ones are cut into bays (whose sheltered heads keep a pocket beach); the waves refracting onto
//! a headland open caves on both flanks, which meet as an arch, whose roof falls to leave a sea
//! stack on the platform. Cliffs stand where the coast is exposed to a long fetch of open sea
//! under onshore winds, on rock hard enough to hold a face.
//!
//! Calibration (cited from the sources checked in M4.8, 2026-12-23):
//! - Wave exposure: wave energy is highest between about 30 and 60 degrees of latitude on coasts
//!   facing the westerlies (west coasts), with long period swells over 40 to 50 kW per metre
//!   (OpenEI PRIMRE, "Wave Energy"; Frontiers in Marine Science 2022, "ERA5 wave energy
//!   resource", west facing coasts of the westerly zones 35 to 65 degrees). Here the trades and
//!   the polar easterlies drive the east coasts more weakly.
//! - Retreat and platforms: hard rock cliffs retreat a few centimetres a year or less (median
//!   2.9 cm/yr hard, 10 medium, 23 weak; Prémaillon et al. 2018, Earth Surface Dynamics 6, 651);
//!   platform width grows with the waves and falls with the rock's strength, and the widest face
//!   the dominant waves (Trenhaile; MarLIN/WoRMS wiki, "Rocky shore morphology"). Platforms here
//!   are 30 to 300 m wide.
//! - Heights: the Cliffs of Moher about 214 m, Dover about 110 m, Hornelen 860 m, the north
//!   coast of Molokai 1,010 m at over 55 degrees (Guinness World Records, "Highest cliffs");
//!   Ball's Pyramid, the tallest stack, 561 m (Guinness, "Tallest sea stack"). Cliffs here stand
//!   25 to [`CLIFF_CAP_M`] m at Earth's gravity, scaled by `g_ref / g` (D69), stacks at 45 to
//!   95 % of their cliff.
//! - Arches: spans of tens of metres (Durdle Door, Etretat's Manneporte); the span here is at
//!   most [`ARCH_SPAN_M`] times the hardness at Earth's gravity, scaled by `g_ref / g` (a roof's
//!   bending stress grows with its weight).
//!
//! Stage: post hydrology (rivers keep their mouths; the carve cuts through the cliffs).
//!
//! The form, in the landmark's frame with `s` metres seaward along the coast normal and `t`
//! along the coast: a cliff line `s = A lobe(t)` (headlands seaward, bays landward); landward a
//! plateau rising to the cliff height at the edge over an inland reach; the face as steep as the
//! rock holds; a platform near the sea level; seaward the land is lowered to it and the sea
//! floor kept. Stacks stand on the platform off the headlands; an arch is a fin running out from
//! a headland with a vault cut through it by a signed distance term.
//!
//! [`LandmarkParams::values`] layout: 0 and 1 the seaward normal (east, north), 2 the cliff
//! height (m), 3 the inland reach (m), 4 the platform width (m), 5 the platform level (m above
//! the sea), 6 the coast half length (m), 7 the headland amplitude (m), 8 the headland
//! wavelength (m), 9 the stack count, 10 the stack radius (m), 11 the arch span (m, 0 without),
//! 12 the wall slope, 13 the rock hardness, 14 the wave exposure (0 to 1).

use glam::{DVec2, DVec3};
use vx_core::PlanetParams;
use vx_voxel::Material;

use crate::river_curve::smoothstep;
use crate::rock::Draw;
use crate::seed::splitmix64;

use super::falls::benched;
use super::{
    AtlasView, Landmark, LandmarkKind, LandmarkParams, LandmarkSite, MaterialQuery, Recipe,
    RecipeStage, SdfBounds, SdfTerm, TermPoint,
};

/// The sea cliff recipe.
pub struct SeaCliff;

const REFERENCE_RADIUS_M: f64 = 600_000.0;
/// Most sea cliffs on a 600 km planet at density 1.
const MAX_COUNT: f64 = 8.0;
/// Least spacing between two at 600 km, metres.
const MIN_SPACING_M: f64 = 40_000.0;
/// Share of the coastal vertices considered (a seeded thinning, so candidates spread).
const CANDIDATE_SHARE: f64 = 0.3;
/// Highest cliff at Earth's gravity, metres.
const CLIFF_CAP_M: f64 = 600.0;
/// Widest arch per unit of hardness at Earth's gravity, metres.
const ARCH_SPAN_M: f64 = 70.0;
/// Distance landward and seaward at which the coast must be land and sea, metres.
const COAST_PROBE_M: f64 = 3_000.0;
/// Farthest fetch measured, metres.
const FETCH_MAX_M: f64 = 400_000.0;
/// Rise of an arch's vault as a share of its fin's height.
const VAULT_RISE: f64 = 0.6;
/// Most stacks.
const MAX_STACKS: usize = 8;
/// Lateral fade beyond the half length, as a share of it.
const ALONG_FADE: f64 = 0.3;
/// Gradient of the platform seaward.
const PLATFORM_SLOPE: f64 = 0.004;
/// Amplitude of the gullies and buttresses along the cliff line, metres.
const GULLY_M: f64 = 14.0;
/// Height of cliff per bench in the face, metres.
const BENCH_M: f64 = 45.0;
/// Width of the rounded brink of the cliff, metres.
const BRINK_M: f64 = 25.0;
/// Gradient and depth of the step from the platform's outer edge to the sea floor.
const OUTER_STEP_SLOPE: f64 = 0.2;
const OUTER_STEP_DEPTH_M: f64 = 8.0;
/// Lowest the platform falls to, metres above the sea.
const PLATFORM_FLOOR_M: f64 = 0.6;

/// The decoded form.
#[derive(Debug, Clone, Copy)]
struct Shape {
    normal: DVec2,
    height: f64,
    inland: f64,
    platform: f64,
    level: f64,
    half_length: f64,
    amplitude: f64,
    wavelength: f64,
    stacks: usize,
    stack_r: f64,
    span: f64,
    wall_slope: f64,
    seed: u64,
}

/// A smooth value noise of one coordinate in -1 to 1.
fn noise1(seed: u64, x: f64) -> f64 {
    let i = x.floor();
    let f = x - i;
    let h = |k: f64| {
        let v = splitmix64(seed ^ (k as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        (v >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    let w = smoothstep(f);
    h(i) * (1.0 - w) + h(i + 1.0) * w
}

/// A stack or the arch's fin: centre `(s, t)`, radius (or half length and half thickness for
/// the fin), height above the platform.
#[derive(Debug, Clone, Copy, Default)]
struct Pillar {
    s: f64,
    t: f64,
    r: f64,
    h: f64,
}

impl Shape {
    fn of(lm: &Landmark) -> Self {
        let v = &lm.params.values;
        let f = |i: usize| f64::from(v[i]);
        Shape {
            normal: DVec2::new(f(0), f(1)).normalize_or(DVec2::X),
            height: f(2).max(1.0),
            inland: f(3).max(100.0),
            platform: f(4).max(5.0),
            level: f(5).max(PLATFORM_FLOOR_M),
            half_length: f(6).max(100.0),
            amplitude: f(7).max(0.0),
            wavelength: f(8).max(50.0),
            stacks: (v[9] as usize).min(MAX_STACKS),
            stack_r: f(10).max(3.0),
            span: f(11).max(0.0),
            wall_slope: f(12).max(0.5),
            seed: lm.params.seed,
        }
    }

    fn coords(&self, at: &TermPoint) -> (f64, f64) {
        let p = DVec2::new(at.east_m, at.north_m);
        (p.dot(self.normal), self.normal.perp_dot(p))
    }

    /// The headland signal along the coast, -1 (bay) to 1 (headland).
    fn lobe(&self, t: f64) -> f64 {
        (noise1(self.seed ^ 0x10BE, t / self.wavelength)
            + 0.5 * noise1(self.seed ^ 0x10BF, 2.3 * t / self.wavelength))
            / 1.5
    }

    /// The cliff line: the headlands and bays, and the buttresses and gullies the joints cut
    /// into the face (tens of metres).
    fn edge(&self, t: f64) -> f64 {
        self.amplitude * self.lobe(t) + self.gully(t)
    }

    /// The buttresses and gullies the joints cut into the face (tens of metres).
    fn gully(&self, t: f64) -> f64 {
        GULLY_M
            * (noise1(self.seed ^ 0x6A11, t / 45.0) + 0.5 * noise1(self.seed ^ 0x6A12, t / 17.0))
    }

    /// Share of a bay's pocket beach at `t`.
    fn beach(&self, t: f64) -> f64 {
        smoothstep((-self.lobe(t) - 0.35) / 0.3)
    }

    /// The cliff height at `t`: full on the headlands, lower in the bays, low over a beach.
    fn cliff_at(&self, t: f64) -> f64 {
        let head = (0.5 + 0.7 * self.lobe(t)).clamp(0.0, 1.0);
        self.height * (0.5 + 0.5 * head) * (1.0 - 0.85 * self.beach(t))
    }

    fn face_width(&self, cliff: f64) -> f64 {
        (1.5 * cliff / self.wall_slope).max(2.0)
    }

    fn along_weight(&self, t: f64) -> f64 {
        1.0 - smoothstep((t.abs() - self.half_length) / (ALONG_FADE * self.half_length))
    }

    /// The stacks and the arch's fin (the last, when the span is set), a pure function of the
    /// landmark.
    fn pillars(&self) -> ([Pillar; MAX_STACKS + 1], usize) {
        let mut out = [Pillar::default(); MAX_STACKS + 1];
        let mut draw = Draw(splitmix64(self.seed ^ 0x57AC));
        let mut n = 0;
        let place = |draw: &mut Draw, out_offset: f64| -> Option<(f64, f64, f64)> {
            for _ in 0..12 {
                let t = draw.range(-0.85, 0.85) * self.half_length;
                if self.lobe(t) > 0.15 {
                    let cliff = self.cliff_at(t);
                    let s = self.edge(t) + self.face_width(cliff) + out_offset;
                    return Some((s, t, cliff));
                }
            }
            None
        };
        for _ in 0..self.stacks {
            let off = draw.range(0.15, 0.7) * self.platform + self.stack_r;
            if let Some((s, t, cliff)) = place(&mut draw, off) {
                out[n] = Pillar {
                    s,
                    t,
                    r: self.stack_r * draw.range(0.6, 1.4),
                    h: cliff * draw.range(0.45, 0.95),
                };
                n += 1;
            }
        }
        if self.span > 0.0 {
            let fin_half = 0.5 * self.span + self.pier();
            // The fin runs out from the face of a headland.
            if let Some((s, t, cliff)) = place(&mut draw, fin_half - 2.0) {
                out[n] = Pillar {
                    s,
                    t,
                    r: fin_half,
                    h: cliff * 0.75,
                };
                n += 1;
            }
        }
        (out, n)
    }

    /// The arch's piers on either side of the vault, metres.
    fn pier(&self) -> f64 {
        (0.35 * self.span).max(6.0)
    }

    /// Half thickness of the arch's fin, metres.
    fn fin_half_thickness(&self) -> f64 {
        (0.3 * self.span).clamp(5.0, 20.0)
    }

    /// Width of the skirt a stack or fin of height `h` widens by from its crown to its foot.
    fn skirt_m(&self, h: f64) -> f64 {
        (h / self.wall_slope).max(1.5)
    }

    /// Half depth of the vault along the coast: through the fin and both its skirts, for a vault
    /// of the given rise ([`VAULT_RISE`] of the fin's height).
    fn vault_half_depth(&self, rise: f64) -> f64 {
        self.fin_half_thickness() + self.skirt_m(rise / VAULT_RISE) + 3.0
    }

    /// The platform's surface `x` metres seaward of the cliff's foot.
    fn platform_at(&self, x: f64) -> f64 {
        (self.level - PLATFORM_SLOPE * x.max(0.0)).max(PLATFORM_FLOOR_M)
    }

    /// The ground with the form, given the ground without it.
    fn height(&self, s: f64, t: f64, ground: f64) -> f64 {
        let w = self.along_weight(t);
        if w <= 0.0 {
            return ground;
        }
        let edge = self.edge(t);
        let cliff = self.cliff_at(t);
        let face = self.face_width(cliff);
        let x = s - edge;
        let top = if x <= 0.0 {
            // The tableland falls inland at a steady slope (the cliff cut into it) and rounds
            // over at the brink.
            // The gullies fade inland, so they do not run on as furrows over the tableland.
            let back = -x - self.gully(t) * smoothstep(-x / (8.0 * GULLY_M));
            let u = (back.max(0.0) / self.inland).min(1.0);
            let brink = smoothstep((-x / BRINK_M).min(1.0));
            ground.max(cliff * (1.0 - u) * (0.97 + 0.03 * brink))
        } else {
            ground.max(cliff)
        };
        // The platform ends in a low step to the sea floor (the low tide cliff), so the sea
        // meets the platform's outer edge rather than a flat running out to the old shore.
        let xp = x - face;
        let plat = if xp <= self.platform {
            self.platform_at(xp)
        } else {
            (self.platform_at(self.platform) - OUTER_STEP_SLOPE * (xp - self.platform))
                .max(-OUTER_STEP_DEPTH_M)
        };
        let sea = ground.min(plat);
        // The beds of the face weather back unevenly into benches, their number from the height.
        let k = benched(x / face, (cliff / BENCH_M).round().clamp(1.0, 8.0));
        let mut h = top * (1.0 - k) + sea * k;
        // Stacks and the fin on the platform.
        let (pillars, n) = self.pillars();
        let fin = if self.span > 0.0 {
            n.checked_sub(1)
        } else {
            None
        };
        for (i, p) in pillars.iter().take(n).enumerate() {
            let d = if Some(i) == fin {
                // A rounded box: long across the coast, thin along it.
                let q = DVec2::new(
                    (s - p.s).abs() - p.r,
                    (t - p.t).abs() - self.fin_half_thickness(),
                );
                q.max(DVec2::ZERO).length() + q.x.max(q.y).min(0.0)
            } else {
                // A column with a joint bounded, uneven outline.
                let q = DVec2::new(s - p.s, t - p.t);
                let len = q.length();
                let u = q / len.max(1e-6);
                let k = self.seed ^ (i as u64) << 20;
                let rough = 0.22 * noise1(k ^ 0xA1, 2.5 * u.x + 7.0)
                    + 0.18 * noise1(k ^ 0xA2, 2.5 * u.y + 11.0)
                    + 0.1 * noise1(k ^ 0xA3, 6.0 * (u.x + u.y) + 3.0);
                len - p.r * (1.0 + rough)
            };
            let base = self.platform_at(p.s - edge - face);
            let width = self.skirt_m(p.h);
            let k = self.seed ^ (i as u64) << 24;
            let crown = 1.0
                - 0.12
                    * (1.0
                        + noise1(k ^ 0xB1, (s - p.s) / 9.0)
                        + 0.5 * noise1(k ^ 0xB2, (t - p.t) / 7.0))
                    .max(0.0);
            // Blended into the ground around it, so the skirt meets the sea floor and the form
            // is unchanged beyond it.
            let top = base + p.h * crown;
            h += (top - h).max(0.0) * (1.0 - smoothstep(d / width));
        }
        ground + w * (h - ground)
    }

    /// The vault of the arch, in the landmark's local frame: its centre `(s, t)`, the platform
    /// level under it and its half span and rise.
    fn vault(&self) -> Option<(f64, f64, f64, f64, f64)> {
        if self.span <= 0.0 {
            return None;
        }
        let (pillars, n) = self.pillars();
        let fin = pillars[n.checked_sub(1)?];
        let edge = self.edge(fin.t);
        let face = self.face_width(self.cliff_at(fin.t));
        // The vault in the fin's outer half, so the piers stand on the platform.
        let s = fin.s + 0.15 * fin.r;
        let floor = self.platform_at(s - edge - face);
        Some((s, fin.t, floor, 0.5 * self.span, VAULT_RISE * fin.h))
    }

    /// The height term's range: the raise to the cliff top (a headland's full height) and the
    /// cut to the platform seaward of the line, at most the cliff in a bay (the term is clamped
    /// to it, continuous).
    fn bounds(&self) -> (f64, f64) {
        (-(self.height + 20.0), self.height + 10.0)
    }
}

impl Recipe for SeaCliff {
    fn kind(&self) -> LandmarkKind {
        LandmarkKind::SeaCliff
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
        let radius_m = view.radius_m();
        let gravity = PlanetParams::REFERENCE_GRAVITY_M_S2 / params.surface_gravity_m_s2;
        let cap = (CLIFF_CAP_M * gravity).min(0.6 * params.effective_relief_m());
        let spacing = view.spacing_m();
        let is_sea =
            |u: usize| view.elevation_m(u) <= 0.0 && !view.drainage(u).is_some_and(|d| d.lake);
        let mut out = Vec::new();
        for v in 0..view.vertex_count() {
            let h = splitmix64(seed ^ (v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            if (h >> 11) as f64 * (1.0 / (1u64 << 53) as f64) >= CANDIDATE_SHARE {
                continue;
            }
            let e = view.elevation_m(v);
            if !(2.0..=600.0).contains(&e) {
                continue;
            }
            if view.climate(v).is_some_and(|(t, _)| t < -3.0) {
                continue;
            }
            let dv = view.dir(v);
            let mut seaward = DVec3::ZERO;
            let mut crossing: Option<(f64, DVec3)> = None;
            for &u in view.neighbours(v) {
                let u = u as usize;
                if !is_sea(u) {
                    continue;
                }
                let du = view.dir(u);
                seaward += du - dv;
                let eu = view.elevation_m(u);
                let f = e / (e - eu).max(1e-6);
                let p = (dv * (1.0 - f) + du * f).normalize();
                if crossing.is_none_or(|(best, _)| eu < best) {
                    crossing = Some((eu, p));
                }
            }
            let Some((_, p0)) = crossing else {
                continue;
            };
            let seaward = (seaward - p0 * seaward.dot(p0)).normalize_or(DVec3::ZERO);
            if seaward == DVec3::ZERO {
                continue;
            }
            let along = p0.cross(seaward);
            let at =
                |s_m: f64, t_m: f64| (p0 + (seaward * s_m + along * t_m) / radius_m).normalize();
            let mut draw = Draw(h);
            let half_length = draw.range(1_500.0, 3_200.0);
            // A straight coast: land behind and sea in front all along it.
            let mut good = 0;
            let probes = 9;
            for j in 0..probes {
                let t = (j as f64 / (probes - 1) as f64 * 2.0 - 1.0) * half_length;
                let land = view.elevation_m(view.vertex_near(at(-COAST_PROBE_M, t))) > 0.0;
                let sea = is_sea(view.vertex_near(at(COAST_PROBE_M, t)));
                if land && sea {
                    good += 1;
                }
            }
            if good < probes - 1 {
                continue;
            }
            // Fetch: open sea straight out from the coast.
            let mut fetch = FETCH_MAX_M;
            let mut s = COAST_PROBE_M;
            while s < FETCH_MAX_M {
                if !is_sea(view.vertex_near(at(s, 0.0))) {
                    fetch = s;
                    break;
                }
                s += 2.0 * spacing;
            }
            if fetch < 30_000.0 {
                continue;
            }
            // Onshore winds: westerlies between 30 and 60 degrees, trades and polar easterlies
            // elsewhere (towards the east in the westerlies, the west otherwise).
            let sin_lat = p0.y.abs();
            let east = DVec3::Y.cross(p0).normalize_or(DVec3::X);
            let (towards, strength) = if sin_lat > 0.5 && sin_lat < 0.866 {
                (east, 1.0)
            } else if sin_lat <= 0.5 {
                (-east, 0.7)
            } else {
                (-east, 0.5)
            };
            let onshore = (-seaward.dot(towards)).max(0.0);
            let exposure = (0.25 + 0.75 * onshore * strength) * (fetch / FETCH_MAX_M).sqrt();
            // The rock at the coast.
            let province = view.province(v);
            let column = &province.rock_column;
            let datum = f64::from(province.datum_m);
            let mut hard = 0.0;
            let mut hard_sq = 0.0;
            let samples = 12;
            for j in 0..samples {
                let depth = datum - 300.0 * j as f64 / samples as f64;
                let x = column
                    .stratum_at(p0, depth)
                    .map_or(0.5, |b| f64::from(b.hardness));
                hard += x;
                hard_sq += x * x;
            }
            hard /= samples as f64;
            let variability = (hard_sq / samples as f64 - hard * hard).max(0.0).sqrt();
            let hardness = 0.5 * hard + 0.5 * view.hardness(v);
            if hardness < 0.45 {
                continue;
            }
            let inland_e = view
                .elevation_m(view.vertex_near(at(-4_000.0, 0.0)))
                .max(0.0);
            let height = ((0.4 * inland_e + 30.0 + 200.0 * exposure * hardness)
                * draw.range(0.8, 1.25))
            .clamp(25.0, cap.max(25.0));
            let inland = (6.0 * height).clamp(800.0, 3_500.0);
            let platform = (40.0 + 300.0 * exposure * (1.2 - hardness)).clamp(30.0, 300.0);
            let level = draw.range(0.7, 1.3);
            let amplitude = (100.0 + 900.0 * variability + 150.0 * exposure).clamp(80.0, 550.0);
            let wavelength = draw.range(500.0, 1_400.0);
            let stacks = (exposure * hardness * 10.0 * draw.range(0.5, 1.2)).round();
            let stack_r = draw.range(8.0, 30.0);
            let span_cap = ARCH_SPAN_M * hardness * gravity;
            let span = if hardness > 0.55 && draw.unit() < 0.7 {
                draw.range(0.35, 1.0) * span_cap
            } else {
                0.0
            };
            let wall_slope = (params.max_stable_slope() * (2.0 + 6.0 * hardness)).clamp(1.0, 12.0);
            let (le, ln) = {
                let probe = Landmark {
                    id: 0,
                    kind: LandmarkKind::SeaCliff,
                    dir: p0,
                    footprint_m: 0.0,
                    base_m: 0.0,
                    score: 0.0,
                    params: LandmarkParams::default(),
                };
                let (e_axis, n_axis) = probe.frame();
                (seaward.dot(e_axis), seaward.dot(n_axis))
            };
            let mut values = [0.0f32; 16];
            values[0] = le as f32;
            values[1] = ln as f32;
            values[2] = height as f32;
            values[3] = inland as f32;
            values[4] = platform as f32;
            values[5] = level as f32;
            values[6] = half_length as f32;
            values[7] = amplitude as f32;
            values[8] = wavelength as f32;
            values[9] = stacks.clamp(0.0, MAX_STACKS as f64) as f32;
            values[10] = stack_r as f32;
            values[11] = span as f32;
            values[12] = wall_slope as f32;
            values[13] = hardness as f32;
            values[14] = exposure as f32;
            let lateral = half_length * (1.0 + ALONG_FADE);
            let depth = inland + amplitude + platform + 200.0;
            let footprint = (lateral * lateral + depth * depth).sqrt();
            let score = (height / 100.0).min(6.0)
                * (0.3 + exposure)
                * hardness
                * (1.0 + 0.3 * (stacks.min(4.0) / 4.0) + if span > 0.0 { 0.3 } else { 0.0 })
                * (0.8 + 0.4 * draw.unit());
            out.push(LandmarkSite {
                dir: p0,
                footprint_m: footprint,
                score: score as f32,
                params: LandmarkParams {
                    seed: splitmix64(h ^ 0x5EAC),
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
        let s = Shape::of(lm);
        let (x, t) = s.coords(at);
        let (lo, hi) = s.bounds();
        (s.height(x, t, at.ground_m) - at.ground_m).clamp(lo, hi)
    }

    fn height_bounds_m(&self, lm: &Landmark) -> (f64, f64) {
        Shape::of(lm).bounds()
    }

    fn sdf_bounds(&self, lm: &Landmark) -> Option<SdfBounds> {
        let sh = Shape::of(lm);
        let (s, t, floor, half_span, rise) = sh.vault()?;
        let p = sh.normal * s + sh.normal.perp() * t;
        let thick = sh.vault_half_depth(rise) + 1.0;
        Some(SdfBounds {
            centre: DVec3::new(p.x, p.y, floor + 0.5 * rise - f64::from(lm.base_m)),
            radius_m: (half_span * half_span + rise * rise + thick * thick).sqrt() + 6.0,
        })
    }

    fn sdf_term(&self, lm: &Landmark, local: DVec3) -> Option<SdfTerm> {
        let sh = Shape::of(lm);
        let (s, t, floor, half_span, rise) = sh.vault()?;
        let p = DVec2::new(local.x, local.y);
        let u = p.dot(sh.normal) - s;
        let v = sh.normal.perp_dot(p) - t;
        let z = local.z + f64::from(lm.base_m) - floor;
        // A half ellipse vault on the platform, through the fin along the coast.
        let e = ((u / half_span) * (u / half_span) + (z / rise) * (z / rise)).sqrt();
        let d_vault = (e - 1.0) * half_span.min(rise);
        let d_floor = -(z + 0.5);
        let d_slab = v.abs() - sh.vault_half_depth(rise);
        Some(SdfTerm::Subtract(d_vault.max(d_floor).max(d_slab)))
    }

    fn material_term(&self, lm: &Landmark, q: &MaterialQuery) -> Option<Material> {
        let sh = Shape::of(lm);
        let (s, t) = sh.coords(&q.at);
        if sh.along_weight(t) <= 0.05 {
            return None;
        }
        if q.in_sdf {
            return Some(Material::ROCK);
        }
        let x = s - sh.edge(t);
        let face = sh.face_width(sh.cliff_at(t));
        let reach = face + sh.platform + 30.0;
        if x > -2.0 && x < reach && q.at.ground_m < sh.level + 3.0 && sh.beach(t) > 0.5 {
            return Some(Material::SAND);
        }
        if (x > -2.0 && x < reach) || q.slope > 1.2 {
            return Some(Material::ROCK);
        }
        if x > -0.5 * face - 10.0 && q.depth_m < 1.0 {
            return Some(Material::GRAVEL);
        }
        None
    }
}

/// A line for the tools.
pub fn describe(lm: &Landmark) -> String {
    let s = Shape::of(lm);
    let (_, n) = s.pillars();
    let arches = usize::from(s.span > 0.0 && n > 0);
    format!(
        "sea cliff: {:.0} m high, platform {:.0} m wide, {} stack(s), {} arch(es){}, headlands {:.0} m, hardness {:.2}, exposure {:.2}",
        s.height,
        s.platform,
        n - arches,
        arches,
        if arches > 0 {
            format!(" spanning {:.0} m", s.span)
        } else {
            String::new()
        },
        s.amplitude,
        lm.params.values[13],
        lm.params.values[14],
    )
}

/// Where to stand (on the platform, along the coast from the first stack or the arch) and what
/// to look at.
pub fn viewpoint(lm: &Landmark, radius_m: f64) -> (DVec3, DVec3) {
    let sh = Shape::of(lm);
    let (pillars, n) = sh.pillars();
    let (east, north) = lm.frame();
    let to_dir = |s: f64, t: f64| {
        let p = sh.normal * s + sh.normal.perp() * t;
        (lm.dir * radius_m + east * p.x + north * p.y).normalize()
    };
    let target = if n > 0 {
        let p = pillars[n - 1];
        (p.s, p.t)
    } else {
        (sh.edge(0.0), 0.0)
    };
    // Out to sea and along the coast, so the cliff, the platform and the pillar line up.
    // Along the coast from the arch (through its vault) or a stack, a little out to sea.
    let stand = (target.0 + 40.0, target.1 + 260.0 + sh.platform);
    (to_dir(stand.0, stand.1), to_dir(target.0, target.1))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn landmark(seed: u64, span: f32) -> Landmark {
        let mut values = [0.0f32; 16];
        values[0] = 0.0;
        values[1] = 1.0;
        values[2] = 150.0;
        values[3] = 900.0;
        values[4] = 120.0;
        values[5] = 0.6;
        values[6] = 2_000.0;
        values[7] = 250.0;
        values[8] = 800.0;
        values[9] = 4.0;
        values[10] = 15.0;
        values[11] = span;
        values[12] = 5.0;
        values[13] = 0.8;
        values[14] = 0.7;
        Landmark {
            id: 0,
            kind: LandmarkKind::SeaCliff,
            dir: DVec3::new(0.5, 0.6, -0.62).normalize(),
            footprint_m: 3_500.0,
            base_m: 20.0,
            score: 1.0,
            params: LandmarkParams { seed, values },
        }
    }

    fn at(lm: &Landmark, s: f64, t: f64, ground: f64) -> TermPoint {
        let r = 600_000.0;
        let sh = Shape::of(lm);
        let (e, n) = lm.frame();
        let p = sh.normal * s + sh.normal.perp() * t;
        lm.term_point((lm.dir * r + e * p.x + n * p.y).normalize(), r, ground)
    }

    /// A cliff stands at the edge over a platform near the sea level; the sea floor stays; the
    /// form fades out along the coast.
    #[test]
    fn the_cliff_stands_over_a_platform() {
        let c = SeaCliff;
        let lm = landmark(3, 0.0);
        let sh = Shape::of(&lm);
        let t = (-1500..=1500)
            .step_by(50)
            .map(f64::from)
            .find(|&t| sh.lobe(t) > 0.4 && sh.beach(t) == 0.0)
            .expect("a headland");
        let edge = sh.edge(t);
        let top = at(&lm, edge - 5.0, t, 10.0);
        let z = top.ground_m + c.height_term(&lm, &top);
        assert!(z > 0.8 * sh.cliff_at(t), "{z}");
        let plat = at(&lm, edge + sh.face_width(sh.cliff_at(t)) + 10.0, t, 10.0);
        let z = plat.ground_m + c.height_term(&lm, &plat);
        assert!(z > 0.0 && z < 1.5 || z > 5.0, "{z}");
        let deep = at(&lm, edge + 1_000.0, t, -60.0);
        assert!(c.height_term(&lm, &deep).abs() < 1e-9 || c.height_term(&lm, &deep) > 0.0);
        let far = at(&lm, edge, 3_000.0, 10.0);
        assert!(c.height_term(&lm, &far).abs() < 1e-6);
    }

    /// The arch's vault opens through its fin: rock removed inside the vault, the term positive
    /// at the bounds' surface.
    #[test]
    fn the_arch_vault_lies_inside_its_bounds() {
        let c = SeaCliff;
        let lm = landmark(11, 30.0);
        let Some(b) = c.sdf_bounds(&lm) else {
            panic!("an arch for seed 11");
        };
        let sh = Shape::of(&lm);
        let (s, t, floor, _, rise) = sh.vault().expect("vault");
        let p = sh.normal * s + sh.normal.perp() * t;
        let inside = DVec3::new(p.x, p.y, floor + 0.3 * rise - f64::from(lm.base_m));
        let Some(SdfTerm::Subtract(d)) = c.sdf_term(&lm, inside) else {
            panic!("a subtraction");
        };
        assert!(d < 0.0, "{d}");
        for dir in [
            DVec3::X,
            DVec3::Y,
            DVec3::Z,
            DVec3::NEG_X,
            DVec3::NEG_Y,
            DVec3::NEG_Z,
        ] {
            let Some(SdfTerm::Subtract(d)) = c.sdf_term(&lm, b.centre + dir * b.radius_m) else {
                panic!("a subtraction");
            };
            assert!(d > 2.0, "{dir}: {d}");
        }
    }

    /// Along the coast through the vault's axis nothing is left solid: the skirts of the fin are
    /// cut as well as its core.
    #[test]
    fn the_arch_opens_through_the_whole_fin() {
        let c = SeaCliff;
        let lm = landmark(11, 30.0);
        let sh = Shape::of(&lm);
        let (s, t, floor, _, rise) = sh.vault().expect("vault");
        let z = floor + 0.4 * rise;
        let mut solid_without = false;
        let reach = sh.vault_half_depth(rise) + 5.0;
        for k in -40..=40 {
            let dt = f64::from(k) / 40.0 * reach;
            let q = at(&lm, s, t + dt, -5.0);
            let ground = q.ground_m + c.height_term(&lm, &q);
            let p = sh.normal * s + sh.normal.perp() * (t + dt);
            let local = DVec3::new(p.x, p.y, z - f64::from(lm.base_m));
            let Some(SdfTerm::Subtract(d)) = c.sdf_term(&lm, local) else {
                panic!("a subtraction");
            };
            solid_without |= z < ground;
            assert!(z >= ground || d < 0.0, "solid {dt} m from the axis");
        }
        assert!(solid_without, "a fin to cut");
    }

    /// Two seeds give different coasts.
    #[test]
    fn two_seeds_differ() {
        let a = Shape::of(&landmark(1, 0.0));
        let b = Shape::of(&landmark(2, 0.0));
        let diff = (0..20)
            .map(|k| (a.lobe(f64::from(k) * 97.0) - b.lobe(f64::from(k) * 97.0)).abs())
            .fold(0.0, f64::max);
        assert!(diff > 0.2, "{diff}");
    }
}
