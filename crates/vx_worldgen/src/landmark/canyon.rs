//! The incised canyon recipe (D68, R1): a large river holding its level while layered rock rises
//! around it cuts a gorge whose walls step into cliffs and benches by the strata.
//!
//! Process: where a plateau of flat lying strata is uplifted across the course of a large river,
//! the river keeps its level by cutting down as fast as the land rises (antecedence) and the
//! walls retreat by the rule of [`super::profile`]: cliffs in the hard bands, slopes of debris
//! in the soft ones, benches where a soft band rests on a hard one. The depth is the uplift the
//! river has kept pace with: it follows the uplift field and the discharge (a river cuts at a
//! rate that grows with its discharge and slope, the stream power law, Whipple and Tucker 1999,
//! "Dynamics of the stream power river incision model", JGR 104(B8), 17661 to 17674, so a small
//! river on the same uplift cuts a shallower gorge). Tributaries cut side canyons that join the
//! main one at its floor. Dry climates keep cliffs sharp and slopes bare; wet ones round the
//! slopes and widen the canyon. Gravity limits the height of an unbroken cliff and the angle of
//! the slopes ([`vx_core::PlanetParams::max_stable_slope`]), so a light world's canyon is
//! narrower and stands in taller tiers.
//!
//! Calibration: the Grand Canyon is about 1.8 km deep and 6 to 29 km from rim to rim (a mean
//! wall slope of about 0.2), with cliffs of the Redwall Limestone (500 to 800 ft) and Coconino
//! Sandstone (57 to over 600 ft) and benches on the Tonto Platform and the Esplanade (National
//! Park Service, <https://home.nps.gov/grca/learn/nature/geologicformations.htm>; University of
//! Rhode Island, <https://web.uri.edu/geofieldtrip/?p=46>); the Fish River Canyon is about
//! 550 m deep. `AtlasParams::canyon_depth_m` (1,500) is the depth at full uplift and discharge.
//! The mean wall slope is two to three times the Grand Canyon's, so that a gorge fits an upwarp
//! the size of this small planet's river reaches with land left beyond its rims; it rises with
//! the column's hardness (gorges in hard rock are narrow) and with
//! dryness; these factors are tuning against the two examples, not a measured law.
//!
//! The upwarp: the land rises to its full height over the middle of a long oval along the river
//! and falls smoothly to the plain at its outline, as the Kaibab Plateau does across the
//! Colorado's course, so the river enters low country, sinks between walls that grow to the
//! full depth and comes out again. The strata stay level (the column has one plane), so the
//! flanks bevel them under their soil.
//!
//! How the form meets the river: the term raises the land around the river and leaves the
//! floor (the river's valley as the carve makes it, plus its meander belt) as it is, so the
//! river and the carve, which run after the height terms, keep their levels: the water flows at
//! the bottom by construction. Rivers that cross the plateau elsewhere are cut through by their
//! own carve.
//!
//! Stage: post hydrology (the canyon follows the drained river network).
//!
//! # Values
//!
//! [`LandmarkParams::values`]: 0 the river's level plane at the centre `F0` (metres above the
//! sea level); 1 to 15 a bit stream of 24 bit words ([`super::profile::BitWriter`]) that
//! continues in bits 16 to 63 of [`LandmarkParams::seed`] (bits 0 to 15 seed the wall noise):
//! the depth (12 bits, metres), the floor half width (10 bits, 2 m steps), the plane's east and
//! north gradients (12 bits each, signed, `GRADIENT_MAX`), the wall style (mean slope, soft
//! slope, cliff slope, cliff limit, dryness), the bands, the plateau's half length and half width
//! (100 m steps) and the noise share, then the river as knots on the tangent plane (the centre
//! knot and 6 bit deltas of [`KNOT_STEP_M`] to the others, upstream first) and up to three
//! tributaries (junction knot, floor gradient, floor half width, knots).

use std::cell::RefCell;
use std::rc::Rc;

use glam::{DVec2, DVec3};
use vx_core::PlanetParams;
use vx_voxel::Material;

use crate::atlas::hydrology::log10_det;
use crate::geology::ProvinceKind;
use crate::seed::splitmix64;
use crate::simplex::open_simplex_2s_3d;

use super::profile::{
    Band, BitReader, BitWriter, WallProfile, WallStyle, dequantise, hash_unit, layered_column,
    quantise, read_bands, smooth_min, smooth01, stained, wall_material, write_bands,
};
use super::{
    AtlasView, ElevationGrid, Landmark, LandmarkKind, LandmarkParams, LandmarkSite, MaterialQuery,
    Recipe, RecipeStage, TermPoint,
};

/// The canyon recipe.
pub struct Canyon;

/// Radius at which counts and spacings hold.
const REFERENCE_RADIUS_M: f64 = 600_000.0;
/// Most canyons on a 600 km planet at density 1.
const MAX_COUNT: f64 = 4.0;
/// Least spacing of two canyons at 600 km, metres.
const MIN_SPACING_M: f64 = 120_000.0;
/// Least discharge of a canyon's river, m^3/s, and the discharge at which it cuts at the full
/// rate.
const MIN_DISCHARGE_M3_S: f64 = 40.0;
const FULL_DISCHARGE_M3_S: f64 = 1500.0;
/// Least level of the river above the sea, metres: a river near its base level cannot incise.
const MIN_LEVEL_M: f64 = 150.0;
/// Least depth worth a canyon, metres.
const MIN_DEPTH_M: f64 = 200.0;
/// Most knots of the main river and of a tributary (whole path).
const MAX_KNOTS: usize = 13;
const MAX_SIDE_DELTAS: usize = 3;
/// Least knots on each side of the centre.
const MIN_SIDE_KNOTS: usize = 3;
/// Quantisation of the knot deltas, metres (6 bit signed steps: up to 3.1 km; the error does not
/// add up along the river and stays inside the floor's margin).
const KNOT_STEP_M: f64 = 100.0;
const DELTA_BITS: usize = 6;
/// Largest plane gradient stored (rise over run).
const GRADIENT_MAX: f64 = 0.02;
/// Largest distance of a river level from the fitted plane a site keeps, metres.
const PLANE_RESIDUAL_M: f64 = 40.0;
/// Margin of the upwarp inside the river's end knots, and of its full height beyond the rim,
/// metres.
const END_MARGIN_M: f64 = 1200.0;
const SIDE_MARGIN_M: f64 = 1000.0;
/// Cliff height at the reference gravity, metres, and its range (see [`super::profile`]).
const CLIFF_LIMIT_M: f64 = 250.0;
/// Share of the upwarp's half axes over which it stands at its full height; the land falls to
/// the plain over the rest.
const FLAT_SHARE: f64 = 0.5;
/// How far the lobes of the upwarp's outline reach beyond its half axes (a share of them).
const LOBE_REACH: f64 = 0.14;
/// Subdivisions per spline span of the river polylines.
const SPAN_PIECES: usize = 6;
/// Run over which the walls rise out of the floor's own ground, metres.
const FOOT_M: f64 = 150.0;
/// How far a surface point may lie under the wall and still count as wall, metres.
const ON_WALL_M: f64 = 12.0;
/// Width of the smooth minimum joining a side canyon to the main one, metres.
const JOIN_M: f64 = 60.0;
/// Factor on the configured depth that gravity may reach (D69).
const GRAVITY_CAP: f64 = 2.0;

/// The decoded landmark: everything the terms read, built once per thread.
#[derive(Debug, Clone)]
struct Form {
    depth: f64,
    floor_half: f64,
    f0: f64,
    ge: f64,
    gn: f64,
    dryness: f64,
    bands: Vec<Band>,
    half_length: f64,
    half_width: f64,
    noise_share: f64,
    /// The main river's polyline, upstream first.
    main: Vec<DVec2>,
    /// Chord axis of the upwarp (unit, east and north).
    axis: DVec2,
    sides: Vec<Side>,
    profile: WallProfile,
    run_total: f64,
    noise_seed: i32,
}

#[derive(Debug, Clone)]
struct Side {
    /// Polyline from the junction upstream.
    line: Vec<DVec2>,
    /// Floor level at the junction above the main plane, metres, and its rise per metre.
    gradient: f64,
    floor_half: f64,
}

/// Everything a site stores, before packing.
#[derive(Debug, Clone, PartialEq)]
struct Spec {
    f0: f64,
    depth: f64,
    floor_half: f64,
    ge: f64,
    gn: f64,
    mean_slope: f64,
    soft_slope: f64,
    cliff_slope: f64,
    cliff_limit: f64,
    dryness: f64,
    bands: Vec<Band>,
    half_length: f64,
    half_width: f64,
    noise_share: f64,
    /// Knots on the tangent plane (metres), upstream first, `centre` the one at the origin.
    knots: Vec<DVec2>,
    centre: usize,
    /// Tributaries: junction knot index, floor gradient, floor half width, knots upstream of
    /// the junction.
    sides: Vec<(usize, f64, f64, Vec<DVec2>)>,
}

/// Quantised deltas from `from` along `points` with error feedback: the positions as stored.
fn quantised_chain(from: DVec2, points: &[DVec2]) -> (Vec<(i64, i64)>, Vec<DVec2>) {
    let lim = (1i64 << (DELTA_BITS - 1)) - 1;
    let mut at = from;
    let mut deltas = Vec::new();
    let mut out = Vec::new();
    for &p in points {
        let d = (p - at) / KNOT_STEP_M;
        let q = (
            (d.x.round() as i64).clamp(-lim, lim),
            (d.y.round() as i64).clamp(-lim, lim),
        );
        at += DVec2::new(q.0 as f64, q.1 as f64) * KNOT_STEP_M;
        deltas.push(q);
        out.push(at);
    }
    (deltas, out)
}

impl Spec {
    /// Packs into the landmark values and seed; the spec as stored (quantised) comes back with
    /// them, `None` when the main river does not fit.
    fn pack(&self, noise_seed: u64) -> Option<(LandmarkParams, Spec)> {
        let mut w = BitWriter::new(15 + 2);
        let mut stored = self.clone();
        w.push(quantise(self.depth, 0.0, 4095.0, 12), 12);
        stored.depth = dequantise(quantise(self.depth, 0.0, 4095.0, 12), 0.0, 4095.0, 12);
        w.push(quantise(self.floor_half, 0.0, 2046.0, 10), 10);
        stored.floor_half = dequantise(quantise(self.floor_half, 0.0, 2046.0, 10), 0.0, 2046.0, 10);
        let g = |x: f64| (x / GRADIENT_MAX * 2047.0).round().clamp(-2047.0, 2047.0) as i64;
        w.push_signed(g(self.ge), 12);
        w.push_signed(g(self.gn), 12);
        stored.ge = g(self.ge) as f64 / 2047.0 * GRADIENT_MAX;
        stored.gn = g(self.gn) as f64 / 2047.0 * GRADIENT_MAX;
        let mut q = |x: f64, lo: f64, hi: f64, bits: usize, slot: &mut f64| {
            let v = quantise(x, lo, hi, bits);
            w.push(v, bits);
            *slot = dequantise(v, lo, hi, bits);
        };
        q(self.mean_slope, 0.05, 1.5, 7, &mut stored.mean_slope);
        q(self.soft_slope, 0.2, 2.5, 6, &mut stored.soft_slope);
        q(self.cliff_slope, 1.5, 14.0, 6, &mut stored.cliff_slope);
        q(self.cliff_limit, 40.0, 1100.0, 6, &mut stored.cliff_limit);
        q(self.dryness, 0.0, 1.0, 4, &mut stored.dryness);
        q(self.half_length, 0.0, 25_500.0, 8, &mut stored.half_length);
        q(self.half_width, 0.0, 12_700.0, 7, &mut stored.half_width);
        q(self.noise_share, 0.0, 0.4, 5, &mut stored.noise_share);
        write_bands(&mut w, &self.bands);
        // The main river: count, centre, then deltas outwards from the centre.
        let n = self.knots.len();
        if !(3..=MAX_KNOTS).contains(&n) || self.centre >= n {
            return None;
        }
        w.push(n as u64, 4);
        w.push(self.centre as u64, 4);
        let up: Vec<DVec2> = self.knots[..self.centre].iter().rev().copied().collect();
        let down: Vec<DVec2> = self.knots[self.centre + 1..].to_vec();
        let (du, qu) = quantised_chain(DVec2::ZERO, &up);
        let (dd, qd) = quantised_chain(DVec2::ZERO, &down);
        for (a, b) in du.iter().chain(&dd) {
            w.push_signed(*a, DELTA_BITS);
            w.push_signed(*b, DELTA_BITS);
        }
        let mut knots: Vec<DVec2> = qu.into_iter().rev().collect();
        knots.push(DVec2::ZERO);
        knots.extend(qd);
        stored.knots = knots;
        // Tributaries while they fit.
        let side_bits = |k: usize| 4 + 2 + 6 + 6 + 2 * DELTA_BITS * k;
        let fits: Vec<&(usize, f64, f64, Vec<DVec2>)> = {
            let mut room = w.free().saturating_sub(2);
            self.sides
                .iter()
                .take(3)
                .filter(|s| {
                    let need = side_bits(s.3.len().min(MAX_SIDE_DELTAS));
                    if !s.3.is_empty() && need <= room {
                        room -= need;
                        true
                    } else {
                        false
                    }
                })
                .collect()
        };
        w.push(fits.len() as u64, 2);
        stored.sides.clear();
        for (j, grad, half, line) in fits {
            let k = line.len().min(MAX_SIDE_DELTAS);
            w.push(*j as u64, 4);
            w.push((k - 1) as u64, 2);
            let gq = quantise(*grad, 0.0, 0.05, 6);
            w.push(gq, 6);
            let hq = quantise(*half, 0.0, 1575.0, 6);
            w.push(hq, 6);
            let start = stored.knots[*j];
            let (ds, qs) = quantised_chain(start, &line[..k]);
            for (a, b) in ds {
                w.push_signed(a, DELTA_BITS);
                w.push_signed(b, DELTA_BITS);
            }
            stored.sides.push((
                *j,
                dequantise(gq, 0.0, 0.05, 6),
                dequantise(hq, 0.0, 1575.0, 6),
                qs,
            ));
        }
        let words = w.into_values();
        let mut values = [0.0f32; 16];
        values[0] = self.f0 as f32;
        stored.f0 = f64::from(values[0]);
        values[1..16].copy_from_slice(&words[..15]);
        let tail = u64::from(words[15] as u32) | (u64::from(words[16] as u32) << 24);
        let seed = (noise_seed & 0xFFFF) | (tail << 16);
        Some((LandmarkParams { seed, values }, stored))
    }

    /// Reads what [`Spec::pack`] stored.
    fn unpack(params: &LandmarkParams) -> Spec {
        let tail = params.seed >> 16;
        let mut words: Vec<f32> = params.values[1..16].to_vec();
        words.push((tail & 0xFF_FFFF) as f32);
        words.push(((tail >> 24) & 0xFF_FFFF) as f32);
        let mut r = BitReader::new(&words);
        let depth = dequantise(r.pull(12), 0.0, 4095.0, 12);
        let floor_half = dequantise(r.pull(10), 0.0, 2046.0, 10);
        let ge = r.pull_signed(12) as f64 / 2047.0 * GRADIENT_MAX;
        let gn = r.pull_signed(12) as f64 / 2047.0 * GRADIENT_MAX;
        let mut q = |lo: f64, hi: f64, bits: usize| dequantise(r.pull(bits), lo, hi, bits);
        let mean_slope = q(0.05, 1.5, 7);
        let soft_slope = q(0.2, 2.5, 6);
        let cliff_slope = q(1.5, 14.0, 6);
        let cliff_limit = q(40.0, 1100.0, 6);
        let dryness = q(0.0, 1.0, 4);
        let half_length = q(0.0, 25_500.0, 8);
        let half_width = q(0.0, 12_700.0, 7);
        let noise_share = q(0.0, 0.4, 5);
        let bands = read_bands(&mut r);
        let n = (r.pull(4) as usize).max(1);
        let centre = (r.pull(4) as usize).min(n - 1);
        let chain = |from: DVec2, count: usize, r: &mut BitReader| {
            let mut at = from;
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                let a = r.pull_signed(DELTA_BITS) as f64;
                let b = r.pull_signed(DELTA_BITS) as f64;
                at += DVec2::new(a, b) * KNOT_STEP_M;
                out.push(at);
            }
            out
        };
        let up = chain(DVec2::ZERO, centre, &mut r);
        let down = chain(DVec2::ZERO, n - 1 - centre, &mut r);
        let mut knots: Vec<DVec2> = up.into_iter().rev().collect();
        knots.push(DVec2::ZERO);
        knots.extend(down);
        let count = r.pull(2) as usize;
        let mut sides = Vec::new();
        for _ in 0..count {
            let j = (r.pull(4) as usize).min(knots.len() - 1);
            let k = r.pull(2) as usize + 1;
            let grad = dequantise(r.pull(6), 0.0, 0.05, 6);
            let half = dequantise(r.pull(6), 0.0, 1575.0, 6);
            let line = chain(knots[j], k, &mut r);
            sides.push((j, grad, half, line));
        }
        Spec {
            f0: f64::from(params.values[0]),
            depth,
            floor_half,
            ge,
            gn,
            mean_slope,
            soft_slope,
            cliff_slope,
            cliff_limit,
            dryness,
            bands,
            half_length,
            half_width,
            noise_share,
            knots,
            centre,
            sides,
        }
    }

    fn style(&self) -> WallStyle {
        WallStyle {
            cliff_slope: self.cliff_slope,
            soft_slope: self.soft_slope,
            cliff_limit_m: self.cliff_limit,
            mean_slope: self.mean_slope,
            span_m: self.depth.max(1.0),
            span_from_m: 0.0,
        }
    }
}

/// A Catmull-Rom polyline through `knots` (ends repeated), `SPAN_PIECES` pieces per span.
fn spline(knots: &[DVec2]) -> Vec<DVec2> {
    let n = knots.len();
    if n < 2 {
        return knots.to_vec();
    }
    let at = |i: isize| knots[i.clamp(0, n as isize - 1) as usize];
    let mut out = Vec::with_capacity((n - 1) * SPAN_PIECES + 1);
    for s in 0..n - 1 {
        let (p0, p1, p2, p3) = (
            at(s as isize - 1),
            at(s as isize),
            at(s as isize + 1),
            at(s as isize + 2),
        );
        for k in 0..SPAN_PIECES {
            let t = k as f64 / SPAN_PIECES as f64;
            let t2 = t * t;
            let t3 = t2 * t;
            out.push(
                0.5 * ((2.0 * p1)
                    + (p2 - p0) * t
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                    + (3.0 * p1 - p0 - 3.0 * p2 + p3) * t3),
            );
        }
    }
    out.push(knots[n - 1]);
    out
}

/// Distance from `p` to the polyline and the arc length of the nearest point.
fn nearest(line: &[DVec2], p: DVec2) -> (f64, f64) {
    let mut best = (f64::MAX, 0.0);
    let mut arc = 0.0;
    for w in line.windows(2) {
        let (a, b) = (w[0], w[1]);
        let ab = b - a;
        let len2 = ab.length_squared();
        let t = if len2 > 0.0 {
            ((p - a).dot(ab) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let d = (a + ab * t - p).length();
        let len = len2.sqrt();
        if d < best.0 {
            best = (d, arc + t * len);
        }
        arc += len;
    }
    if line.len() == 1 {
        best = ((line[0] - p).length(), 0.0);
    }
    best
}

/// A decoded form by its seed key and value bits.
type CachedForm = (u64, [u32; 16], Rc<Form>);

thread_local! {
    static FORMS: RefCell<Vec<CachedForm>> = const { RefCell::new(Vec::new()) };
}

impl Canyon {
    fn form(&self, lm: &Landmark) -> Rc<Form> {
        let bits = lm.params.values.map(f32::to_bits);
        let key = lm.params.seed;
        FORMS.with(|cell| {
            if let Some((_, _, f)) = cell
                .borrow()
                .iter()
                .find(|(k, b, _)| *k == key && *b == bits)
            {
                return Rc::clone(f);
            }
            let f = Rc::new(build_form(&Spec::unpack(&lm.params), lm.params.seed));
            let mut list = cell.borrow_mut();
            if list.len() >= 8 {
                list.remove(0);
            }
            list.push((key, bits, Rc::clone(&f)));
            f
        })
    }

    /// The height of the canyon's walls at tangent plane position `p`, metres above the river
    /// plane: 0 on the floor, climbing through the strata away from the river and its
    /// tributaries without end (the upwarp cuts it off at the rim). With it the distance from
    /// `p` to the nearest floor, 0 or less on one.
    fn wall_m(&self, f: &Form, p: DVec2) -> (f64, f64) {
        // Wall noise on three scales, from the wall's own width (spurs and amphitheatres) to a
        // few tens of metres. It depends on the position only: a noise that read the height the
        // wall reaches would jump across each cliff, where that height changes faster than the
        // run.
        let l1 = (0.5 * f.run_total).max(700.0);
        let (l2, l3) = (260.0, 70.0);
        let n = open_simplex_2s_3d(
            f.noise_seed,
            [p.x / l1, p.x / l2 + 13.1, p.x / l3 - 7.7, 0.0],
            [p.y / l1, p.y / l2 - 3.3, p.y / l3 + 2.9, 0.0],
            [0.0; 4],
        );
        let delta = f.noise_share * f.run_total * f64::from(n[0])
            + 0.12 * l2 * f64::from(n[1])
            + 0.1 * l3 * f64::from(n[2]);
        let climb = |z0: f64, r: f64| {
            if r <= 0.0 {
                z0
            } else {
                f.profile
                    .climb(z0, (r + delta * smooth01(r / 300.0)).max(0.0))
            }
        };
        let (d_main, _) = nearest(&f.main, p);
        let mut outside = d_main - f.floor_half;
        let mut wall = climb(0.0, outside);
        for s in &f.sides {
            let (d, arc) = nearest(&s.line, p);
            wall = smooth_min(wall, climb(arc * s.gradient, d - s.floor_half), JOIN_M);
            outside = outside.min(d - s.floor_half);
        }
        (wall, outside)
    }

    /// How far the upwarp lifts the land at tangent plane position `p`, metres: the full depth
    /// over the middle, falling smoothly to 0 at a lobed outline.
    fn lift_m(&self, f: &Form, p: DVec2) -> f64 {
        let w = f.half_width.max(1.0);
        let u = p.dot(f.axis) / f.half_length.max(1.0);
        let v = p.perp_dot(f.axis) / w;
        let rho = plateau_rho(u, v);
        if rho >= 1.0 + LOBE_REACH {
            return 0.0;
        }
        let lobes = open_simplex_2s_3d(
            f.noise_seed ^ 0x5A5A,
            [p.x / (0.8 * w), p.x / (0.3 * w), 0.0, 0.0],
            [p.y / (0.8 * w), p.y / (0.3 * w), 0.0, 0.0],
            [0.0, 3.0, 0.0, 0.0],
        );
        let lobe = LOBE_REACH * (0.7 * f64::from(lobes[0]) + 0.3 * f64::from(lobes[1]));
        f.depth * smooth01((1.0 + lobe - rho) / (1.0 - FLAT_SHARE))
    }

    /// The canyon's surface at `at`, metres above the sea level: the ground lifted by the upwarp
    /// where the canyon's walls stand higher than it, the walls elsewhere.
    fn evaluate(&self, f: &Form, at: &TermPoint) -> f64 {
        let p = DVec2::new(at.east_m, at.north_m);
        let lift = self.lift_m(f, p);
        if lift <= 0.0 {
            return at.ground_m;
        }
        let (wall, outside) = self.wall_m(f, p);
        // The floor keeps its ground even where that lies under the river's plane (the fit
        // leaves up to `PLANE_RESIDUAL_M`): filled to the plane it would stand over the river
        // as a terrace the carve cuts a trench through.
        let foot = smooth01(outside / FOOT_M);
        at.ground_m + (f.plane_m(p) + wall - at.ground_m).clamp(0.0, lift) * foot
    }
}

impl Form {
    /// The river's level plane at `p`, metres above the sea level.
    fn plane_m(&self, p: DVec2) -> f64 {
        self.f0 + self.ge * p.x + self.gn * p.y
    }
}

fn build_form(spec: &Spec, seed: u64) -> Form {
    let style = spec.style();
    let profile = WallProfile::new(&spec.bands, &style, -400.0, spec.depth + 900.0);
    let run_total = profile.run_at(spec.depth) - profile.run_at(0.0);
    let main = spline(&spec.knots);
    let first = *spec.knots.first().unwrap_or(&DVec2::ZERO);
    let last = *spec.knots.last().unwrap_or(&DVec2::X);
    let axis = (last - first).normalize_or(DVec2::X);
    let sides = spec
        .sides
        .iter()
        .map(|(j, grad, half, line)| {
            let mut knots = vec![spec.knots[*j]];
            knots.extend(line.iter().copied());
            Side {
                line: spline(&knots),
                gradient: *grad,
                floor_half: *half,
            }
        })
        .collect();
    Form {
        depth: spec.depth,
        floor_half: spec.floor_half,
        f0: spec.f0,
        ge: spec.ge,
        gn: spec.gn,
        dryness: spec.dryness,
        bands: spec.bands.clone(),
        half_length: spec.half_length,
        half_width: spec.half_width,
        noise_share: spec.noise_share,
        main,
        axis,
        sides,
        profile,
        run_total,
        noise_seed: (seed & 0x7FFF) as i32,
    }
}

/// Valley half width the carve gives a river of width `w` plus its meander reach (see
/// `crate::rivers::RiverShape`), metres.
fn river_floor_half_m(params: &PlanetParams, w: f64) -> f64 {
    let t = &params.terrain;
    let valley = 0.5 * t.valley_width_factor * w * (1.0 + t.width_variation);
    let wavelength = (t.meander_wavelength_widths * w).max(t.meander_min_wavelength_m);
    let ratio = wavelength / (11.0 * w.max(1.0));
    let meander = (t.meander_share * 0.5 * t.valley_width_factor * w).min(1.6 * w * ratio * ratio);
    valley + meander + 70.0
}

fn river_width_m(params: &PlanetParams, q: f64) -> f64 {
    let t = &params.terrain;
    (t.river_width_coeff * q.max(0.0).sqrt()).min(t.river_width_cap_m)
}

/// The tangent plane position of unit direction `d` around `centre` (frame `east`, `north`).
fn local(radius_m: f64, east: DVec3, north: DVec3, d: DVec3) -> DVec2 {
    DVec2::new(radius_m * d.dot(east), radius_m * d.dot(north))
}

/// The tangent frame of a landmark at `dir` (as [`Landmark::frame`]).
fn frame_at(dir: DVec3) -> (DVec3, DVec3) {
    Landmark {
        id: 0,
        kind: LandmarkKind::Canyon,
        dir,
        footprint_m: 0.0,
        base_m: 0.0,
        score: 0.0,
        params: LandmarkParams::default(),
    }
    .frame()
}

/// The host column's bands scaled so one cycle of the sequence is about `cycle_m` thick (never
/// thinner than the host's), as the recipe stores them.
pub(crate) fn formation_bands(column: &crate::rock::RockColumn, cycle_m: f64) -> Vec<Band> {
    let host = column.cycle_m().max(1.0);
    let thickest = column
        .bands
        .iter()
        .map(|b| b.thickness_m)
        .fold(1.0, f64::max);
    let scale = (cycle_m / host).clamp(1.0, super::profile::MAX_BAND_M / thickest);
    column
        .bands
        .iter()
        .take(super::profile::MAX_BANDS)
        .map(|b| Band::quantised(b.thickness_m * scale, f64::from(b.hardness)))
        .collect()
}

/// The host column's bands as the recipe stores them and the host band of each.
pub(crate) fn host_bands(column: &crate::rock::RockColumn) -> (Vec<Band>, Vec<usize>) {
    let bands: Vec<Band> = column
        .bands
        .iter()
        .take(super::profile::MAX_BANDS)
        .map(|b| Band::quantised(b.thickness_m, f64::from(b.hardness)))
        .collect();
    let index = (0..bands.len()).collect();
    (bands, index)
}

impl Recipe for Canyon {
    fn kind(&self) -> LandmarkKind {
        LandmarkKind::Canyon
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
        let radius = view.radius_m();
        let gravity_ratio = PlanetParams::REFERENCE_GRAVITY_M_S2 / params.surface_gravity_m_s2;
        let top = params.atlas.canyon_depth_m * gravity_ratio.min(GRAVITY_CAP);
        let relief = params.effective_relief_m();
        let stable = params.max_stable_slope();
        let mut out = Vec::new();
        for v in 0..view.vertex_count() {
            if !view.is_river(v) || !view.continental(v) {
                continue;
            }
            let Some(dr) = view.drainage(v) else {
                continue;
            };
            let q = dr.discharge_m3_s;
            if q < MIN_DISCHARGE_M3_S {
                continue;
            }
            let Some(level) = view.river_level_m(v) else {
                continue;
            };
            if level < MIN_LEVEL_M {
                continue;
            }
            let province = view.province(v);
            let kind_weight = match province.kind {
                ProvinceKind::Platform => 1.0,
                ProvinceKind::VolcanicPlateau => 0.8,
                ProvinceKind::Basin => 0.6,
                ProvinceKind::Rift => 0.4,
                ProvinceKind::Shield => 0.3,
                _ => continue,
            };
            let col = &province.rock_column;
            if col.dip > 0.03 || col.bands.len() < 2 {
                continue;
            }
            // The main river through the site: upstream and downstream knots.
            let mut up = Vec::new();
            let mut at = v;
            while up.len() < MAX_KNOTS / 2 {
                match view.upstream_main(at) {
                    Some(u) => {
                        up.push(u);
                        at = u;
                    }
                    None => break,
                }
            }
            let mut down = Vec::new();
            at = v;
            while down.len() < MAX_KNOTS / 2 {
                match view.downstream(at) {
                    Some(d) if view.is_river(d) && view.upstream_main(d) == Some(at) => {
                        down.push(d);
                        at = d;
                    }
                    _ => break,
                }
            }
            if up.len() < MIN_SIDE_KNOTS || down.len() < MIN_SIDE_KNOTS {
                continue;
            }
            let dir = view.dir(v);
            let (east, north) = frame_at(dir);
            let path: Vec<usize> = up
                .iter()
                .rev()
                .copied()
                .chain([v])
                .chain(down.iter().copied())
                .collect();
            let centre = up.len();
            let knots: Vec<DVec2> = path
                .iter()
                .map(|&k| local(radius, east, north, view.dir(k)))
                .collect();
            // The river's level plane by least squares over the knots.
            let levels: Vec<f64> = path
                .iter()
                .map(|&k| view.river_level_m(k).unwrap_or(level))
                .collect();
            let Some((f0, ge, gn)) = fit_plane(&knots, &levels) else {
                continue;
            };
            if ge.abs() > GRADIENT_MAX || gn.abs() > GRADIENT_MAX {
                continue;
            }
            let residual = knots
                .iter()
                .zip(&levels)
                .map(|(k, l)| (f0 + ge * k.x + gn * k.y - l).abs())
                .fold(0.0, f64::max);
            if residual > PLANE_RESIDUAL_M {
                continue;
            }
            // The walls stand in the climate of the land around the river: river vertices feed
            // the air and read wetter, so the moisture is the mean over the dry land within two
            // rings.
            let moisture = regional_moisture(view, v);
            let dryness = (1.0 - moisture).clamp(0.0, 1.0);
            let uplift = view.uplift(v);
            let up_share = (0.35 + 0.65 * (uplift / 0.6)).clamp(0.35, 1.0);
            let q_share = 0.45
                + 0.55
                    * (log10_det(q / MIN_DISCHARGE_M3_S)
                        / log10_det(FULL_DISCHARGE_M3_S / MIN_DISCHARGE_M3_S))
                    .clamp(0.0, 1.0);
            let h = splitmix64(seed ^ (v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let jitter = 0.85 + 0.3 * hash_unit(h);
            let ground_max = path
                .iter()
                .flat_map(|&k| {
                    view.neighbours(k)
                        .iter()
                        .map(|&u| view.elevation_m(u as usize))
                })
                .fold(level, f64::max);
            let room = 0.92 * relief - ground_max;
            let depth = (top * up_share * q_share * jitter).min(room);
            if depth < MIN_DEPTH_M {
                continue;
            }
            // The province's beds at formation scale: the sequence repeats two to four times
            // down the walls, so each hard bed of the sequence stands as one of a few great
            // cliffs (the Grand Canyon shows about a dozen formations 50 to 250 m thick).
            let cycles = 2.0 + 2.0 * hash_unit(h ^ 0xC1C1);
            let bands = formation_bands(col, depth / cycles);
            let hardness = col.mean_hardness();
            let mean_slope =
                ((0.45 + 0.9 * hardness * hardness) * (0.65 + 0.7 * dryness)).clamp(0.2, 1.4);
            let soft_slope = (stable * (0.7 + 0.35 * dryness)).clamp(0.2, 2.5);
            let cliff_slope = ((3.5 + 4.5 * dryness) * gravity_ratio.sqrt()).clamp(2.0, 14.0);
            let cliff_limit = (CLIFF_LIMIT_M * gravity_ratio).clamp(40.0, 1100.0);
            let w = river_width_m(params, q);
            let floor_half = river_floor_half_m(params, w).min(2000.0);
            // The upwarp: inside the river's end knots, beyond the rim by a margin.
            let first = knots[0];
            let last = knots[knots.len() - 1];
            let axis = (last - first).normalize_or(DVec2::X);
            let reach = first.dot(axis).abs().min(last.dot(axis).abs());
            let half_length = reach - END_MARGIN_M;
            let style = WallStyle {
                cliff_slope,
                soft_slope,
                cliff_limit_m: cliff_limit,
                mean_slope,
                span_m: depth,
                span_from_m: 0.0,
            };
            let profile = WallProfile::new(&bands, &style, 0.0, depth + 1.0);
            let run = profile.run_at(depth);
            let half_width = ((floor_half + run + SIDE_MARGIN_M) / FLAT_SHARE)
                .max(half_length)
                .min(12_700.0);
            if half_length < 0.6 * half_width || half_length < 3000.0 {
                continue;
            }
            // Tributaries joining inside the plateau, largest first.
            let mut sides: Vec<(f64, usize, f64, f64, Vec<DVec2>)> = Vec::new();
            for (j, &k) in path.iter().enumerate() {
                let main_up = view.upstream_main(k);
                for &d in view.donors(k) {
                    let d = d as usize;
                    if Some(d) == main_up || !view.is_river(d) {
                        continue;
                    }
                    let Some(dd) = view.drainage(d) else {
                        continue;
                    };
                    let mut line = vec![d];
                    let mut a = d;
                    while line.len() < MAX_SIDE_DELTAS {
                        match view.upstream_main(a) {
                            Some(u) => {
                                line.push(u);
                                a = u;
                            }
                            None => break,
                        }
                    }
                    let pts: Vec<DVec2> = line
                        .iter()
                        .map(|&x| local(radius, east, north, view.dir(x)))
                        .collect();
                    let length: f64 = std::iter::once(knots[j])
                        .chain(pts.iter().copied())
                        .collect::<Vec<_>>()
                        .windows(2)
                        .map(|w| (w[1] - w[0]).length())
                        .sum();
                    let rise = view
                        .river_level_m(*line.last().unwrap_or(&d))
                        .unwrap_or(level)
                        - view.river_level_m(k).unwrap_or(level);
                    let grad = (rise / length.max(1.0)).clamp(0.0, 0.05);
                    let half = river_floor_half_m(params, river_width_m(params, dd.discharge_m3_s))
                        .min(1500.0);
                    sides.push((dd.discharge_m3_s, j, grad, half, pts));
                }
            }
            sides.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let spec = Spec {
                f0,
                depth,
                floor_half,
                ge,
                gn,
                mean_slope,
                soft_slope,
                cliff_slope,
                cliff_limit,
                dryness,
                bands,
                half_length: half_length.min(25_500.0),
                half_width,
                noise_share: 0.14 + 0.16 * (1.0 - dryness),
                knots,
                centre,
                sides: sides.into_iter().map(|s| (s.1, s.2, s.3, s.4)).collect(),
            };
            let Some((params_out, stored)) = spec.pack(h) else {
                continue;
            };
            // Stored knots within reach of the river's own (the quantisation keeps them close).
            let err = stored
                .knots
                .iter()
                .zip(&spec.knots)
                .map(|(a, b)| (*a - *b).length())
                .fold(0.0, f64::max);
            if err > 100.0 {
                continue;
            }
            let form = build_form(&stored, params_out.seed);
            // The farthest point of the superellipse is its corner; the guard fade of the term
            // starts at nine tenths of the footprint, outside the lobes.
            let (hl, hw) = (form.half_length, form.half_width);
            let corner = 0.5f64.sqrt().sqrt() * (hl * hl + hw * hw).sqrt();
            let extent = corner.max(hl).max(hw) * (1.0 + LOBE_REACH) / 0.9 + 100.0;
            let score = kind_weight
                * (depth / top).min(1.0)
                * (0.6 + 0.4 * dryness)
                * (0.8 + 0.2 * hash_unit(h ^ 0x5C0E));
            out.push(LandmarkSite {
                dir,
                footprint_m: extent,
                score: score as f32,
                params: params_out,
            });
        }
        out
    }

    fn write_elevation(&self, grid: &mut ElevationGrid<'_>, lm: &Landmark) {
        super::profile::write_box_filtered(grid, lm, |at| self.height_term(lm, at));
        let spacing = grid.spacing_m();
        let (east, north) = lm.frame();
        let radius = grid.radius_m();
        // The canyon's own column on its plane, so the terrain pass colours the walls with the
        // bands that shaped them.
        let form = self.form(lm);
        let like = grid.vertex_near(lm.dir);
        let host = grid.province_of(like).clone();
        let (_, index) = host_bands(&host.rock_column);
        let column = layered_column(
            &form.bands,
            &host.rock_column,
            &index,
            radius,
            form.f0,
            (form.ge, form.gn),
            (east, north),
        );
        let column = stained(column, form.dryness, lm.params.seed);
        if let Some(id) = grid.add_province(host.kind, column, lm.dir, form.f0, like) {
            for v in grid.nodes_within(lm.dir, lm.footprint_m) {
                let p = local(radius, east, north, grid.dir(v));
                let u = p.dot(form.axis) / form.half_length.max(1.0);
                let w = p.perp_dot(form.axis) / form.half_width.max(1.0);
                if plateau_rho(u, w) < 1.0 + 1.5 * spacing / form.half_width.max(1.0) {
                    grid.set_province(v, id);
                }
            }
        }
    }

    fn height_term(&self, lm: &Landmark, at: &TermPoint) -> f64 {
        if at.distance_m >= lm.footprint_m {
            return 0.0;
        }
        let form = self.form(lm);
        let h = self.evaluate(&form, at);
        // A guard fade over the last tenth of the footprint keeps the term continuous where
        // the sampler stops asking (the plateau ends well inside it).
        let fade = 1.0 - smooth01((at.distance_m / lm.footprint_m - 0.9) / 0.1);
        ((h - at.ground_m) * fade).clamp(0.0, form.depth)
    }

    fn height_bounds_m(&self, lm: &Landmark) -> (f64, f64) {
        (0.0, self.form(lm).depth)
    }

    fn material_term(&self, lm: &Landmark, q: &MaterialQuery) -> Option<Material> {
        let form = self.form(lm);
        let p = DVec2::new(q.at.east_m, q.at.north_m);
        let z = q.at.ground_m - form.plane_m(p);
        // Only the walls: the floor, the rim's plateau and the upwarp's flanks keep the ground
        // of their climate.
        if q.depth_m > 6.0 || z < 3.0 || self.wall_m(&form, p).0 > z + ON_WALL_M {
            return None;
        }
        wall_material(&form.profile, z, q.slope, form.dryness)
    }
}

/// The plateau's outline in units of its half axes: a superellipse of exponent 4, so the rim
/// stays broad into the corners beside the river instead of tapering to a point where the
/// canyon wall and the escarpment would meet in a stepped pyramid.
fn plateau_rho(u: f64, v: f64) -> f64 {
    let (u2, v2) = (u * u, v * v);
    (u2 * u2 + v2 * v2).sqrt().sqrt()
}

/// Mean moisture of the land vertices within two rings of `v` that carry no river, or the
/// moisture at `v` when there are none.
fn regional_moisture(view: &AtlasView<'_>, v: usize) -> f64 {
    let (mut sum, mut n) = (0.0, 0u32);
    let mut ring: Vec<u32> = view.neighbours(v).to_vec();
    for &u in view.neighbours(v) {
        ring.extend_from_slice(view.neighbours(u as usize));
    }
    ring.sort_unstable();
    ring.dedup();
    for u in ring {
        let u = u as usize;
        if u == v || view.is_river(u) {
            continue;
        }
        if let Some((_, m)) = view.climate(u) {
            sum += m;
            n += 1;
        }
    }
    if n > 0 {
        sum / f64::from(n)
    } else {
        view.climate(v).map_or(0.5, |c| c.1)
    }
}

/// The least squares plane `l = f0 + ge x + gn y` through `points` and their values.
fn fit_plane(points: &[DVec2], values: &[f64]) -> Option<(f64, f64, f64)> {
    let n = points.len() as f64;
    if points.len() < 3 {
        return None;
    }
    let mx = points.iter().map(|p| p.x).sum::<f64>() / n;
    let my = points.iter().map(|p| p.y).sum::<f64>() / n;
    let ml = values.iter().sum::<f64>() / n;
    let (mut sxx, mut sxy, mut syy, mut sxl, mut syl) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (p, l) in points.iter().zip(values) {
        let (x, y, z) = (p.x - mx, p.y - my, l - ml);
        sxx += x * x;
        sxy += x * y;
        syy += y * y;
        sxl += x * z;
        syl += y * z;
    }
    let det = sxx * syy - sxy * sxy;
    let (ge, gn) = if det.abs() > 1.0e-6 * (sxx * syy).max(1.0) {
        ((sxl * syy - syl * sxy) / det, (syl * sxx - sxl * sxy) / det)
    } else if sxx + syy > 0.0 {
        // Collinear knots: the gradient along the line only.
        let s = (sxl + syl) / (sxx + syy);
        (
            s * sxx / (sxx + syy).max(1.0e-9),
            s * syy / (sxx + syy).max(1.0e-9),
        )
    } else {
        (0.0, 0.0)
    };
    Some((ml - ge * mx - gn * my, ge, gn))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> Spec {
        let knots: Vec<DVec2> = (0..9)
            .map(|k| {
                let x = (k as f64 - 4.0) * 1800.0;
                let t = x / 5000.0;
                DVec2::new(x, 400.0 * t * (1.0 - t * t / 6.0))
            })
            .collect();
        let shift = knots[4];
        let knots: Vec<DVec2> = knots.iter().map(|k| *k - shift).collect();
        Spec {
            f0: 900.0,
            depth: 1200.0,
            floor_half: 450.0,
            ge: 0.001,
            gn: -0.0005,
            mean_slope: 0.3,
            soft_slope: 0.84,
            cliff_slope: 6.0,
            cliff_limit: 250.0,
            dryness: 0.8,
            bands: vec![
                Band::quantised(40.0, 0.6),
                Band::quantised(30.0, 0.25),
                Band::quantised(60.0, 0.85),
                Band::quantised(20.0, 0.3),
            ],
            half_length: 5500.0,
            half_width: 12_000.0,
            noise_share: 0.1,
            centre: 4,
            sides: vec![(
                5,
                0.004,
                200.0,
                vec![
                    knots[5] + DVec2::new(300.0, 1800.0),
                    knots[5] + DVec2::new(500.0, 3500.0),
                ],
            )],
            knots,
        }
    }

    fn landmark(params: LandmarkParams, footprint: f64) -> Landmark {
        Landmark {
            id: 0,
            kind: LandmarkKind::Canyon,
            dir: DVec3::new(0.2, 0.5, 0.8).normalize(),
            footprint_m: footprint,
            base_m: 900.0,
            score: 1.0,
            params,
        }
    }

    fn at(lm: &Landmark, east: f64, north: f64, ground: f64) -> TermPoint {
        let r = 600_000.0;
        let (e, n) = lm.frame();
        lm.term_point((lm.dir * r + e * east + n * north).normalize(), r, ground)
    }

    #[test]
    fn the_spec_survives_packing() {
        let s = spec();
        let (params, stored) = s.pack(77).expect("fits");
        let back = Spec::unpack(&params);
        assert_eq!(back, stored);
        assert_eq!(back.sides.len(), 1);
        assert!((back.depth - s.depth).abs() < 1.0);
        for (a, b) in back.knots.iter().zip(&s.knots) {
            assert!((*a - *b).length() < 75.0, "{a} {b}");
        }
    }

    /// The floor keeps the ground, the rim stands at the depth over it, the wall between climbs
    /// monotonically on average, and the term is continuous along a transect.
    #[test]
    fn the_canyon_is_deep_at_the_rim_and_leaves_the_floor() {
        let (params, _) = spec().pack(5).expect("fits");
        let lm = landmark(params, 14_000.0);
        let c = Canyon;
        let ground = 905.0;
        assert_eq!(c.height_term(&lm, &at(&lm, 0.0, 0.0, ground)), 0.0);
        let rim = (0..40)
            .map(|k| {
                c.height_term(
                    &lm,
                    &at(&lm, -1500.0, 3000.0 + 100.0 * f64::from(k), ground),
                )
            })
            .fold(0.0, f64::max);
        assert!(rim > 0.95 * 1200.0, "rim {rim}");
        let mut last = 0.0;
        for k in 0..13_000 {
            let y = f64::from(k);
            let h = c.height_term(&lm, &at(&lm, 300.0, y, ground));
            assert!((0.0..=1200.5).contains(&h));
            assert!((h - last).abs() < 25.0, "step at {y}: {last} to {h}");
            last = h;
        }
        assert_eq!(c.height_term(&lm, &at(&lm, 0.0, 13_900.0, ground)), 0.0);
    }

    /// Ground lying under the river's plane is not filled on the floor.
    #[test]
    fn the_floor_is_not_filled_to_the_plane() {
        let (params, stored) = spec().pack(5).expect("fits");
        let lm = landmark(params, 14_000.0);
        for k in 0..20 {
            let y = -0.9 * stored.floor_half + 0.09 * stored.floor_half * f64::from(k);
            assert_eq!(Canyon.height_term(&lm, &at(&lm, 0.0, y, 860.0)), 0.0);
        }
    }

    #[test]
    fn a_side_canyon_cuts_the_plateau_along_its_tributary() {
        let s = spec();
        let (params, stored) = s.pack(5).expect("fits");
        let lm = landmark(params, 14_000.0);
        let c = Canyon;
        let trib = stored.sides[0].3[0];
        let on = c.height_term(&lm, &at(&lm, trib.x, trib.y, 905.0));
        assert!(on < 300.0, "{on}");
    }

    /// Two columns give two different walls: the same depth and climate over a column of thick
    /// hard beds stands in a few tall cliffs, over thin soft beds in a long even slope; a dry
    /// canyon is narrower than a wet one in the same rock.
    #[test]
    fn the_rock_and_the_climate_shape_the_walls() {
        let hard = vec![Band::quantised(120.0, 0.85), Band::quantised(25.0, 0.25)];
        let soft = vec![Band::quantised(12.0, 0.3), Band::quantised(9.0, 0.45)];
        let style = WallStyle {
            cliff_slope: 6.0,
            soft_slope: 0.8,
            cliff_limit_m: 250.0,
            mean_slope: 2.0,
            span_m: 900.0,
            span_from_m: 0.0,
        };
        let steepest = |bands: &[Band]| {
            let p = WallProfile::new(bands, &style, 0.0, 900.0);
            (0..890)
                .map(|z| 1.0 / (p.run_at(f64::from(z) + 1.0) - p.run_at(f64::from(z))))
                .fold(0.0, f64::max)
        };
        assert!(steepest(&hard) > 4.0 * steepest(&soft));
        let width = |mean: f64| {
            let p = WallProfile::new(
                &hard,
                &WallStyle {
                    mean_slope: mean,
                    ..style
                },
                0.0,
                900.0,
            );
            p.run_at(900.0)
        };
        assert!(width(0.15) > 2.0 * width(0.6));
    }

    /// In the sampler: the floor keeps the plain's height (the river's level), the plateau
    /// stands the depth above it at full detail and in the node grids, the atlas holds the
    /// raised plateau, and off the footprint nothing changes.
    #[test]
    fn a_canyon_appears_in_the_sampler_and_the_atlas() {
        use std::sync::Arc;
        let p = PlanetParams {
            atlas: vx_core::AtlasParams {
                cells_per_face: 256,
                ..vx_core::AtlasParams::default()
            },
            ..PlanetParams::default()
        };
        let base = Arc::new(crate::PlanetAtlas::placeholder(1, &p));
        let dir = (0..20_000u64)
            .map(|k| {
                let a = splitmix64(k ^ 0xCA);
                let b = splitmix64(a);
                let c = splitmix64(b);
                let u = |x: u64| (x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
                DVec3::new(u(a), u(b), u(c)).normalize_or(DVec3::Y)
            })
            .find(|&d| {
                let e = base.elevation_m(d);
                (200.0..600.0).contains(&e)
                    && (0..9).all(|k| {
                        let (east, north) = frame_at(d);
                        let (x, y) = (f64::from(k % 3 - 1), f64::from(k / 3 - 1));
                        let q = (d * 600_000.0 + (east * x + north * y) * 7000.0).normalize();
                        (base.elevation_m(q) - e).abs() < 120.0
                    })
            })
            .expect("a plain");
        let mut s = spec();
        s.f0 = base.elevation_m(dir) - 30.0;
        s.ge = 0.0;
        s.gn = 0.0;
        let (params, _) = s.pack(9).expect("fits");
        let with = crate::landmark::atlas_with_landmarks(
            1,
            &p,
            &[(LandmarkKind::Canyon, dir, 14_000.0, params)],
        );
        let sampler = crate::PlanetSampler::new(1, &p, 1.0, Arc::new(with));
        let plain = crate::PlanetSampler::new(1, &p, 1.0, Arc::clone(&base));
        let lm = sampler.atlas().landmarks().landmarks()[0];
        let (east, north) = lm.frame();
        let at_local = |x: f64, y: f64| (dir * 600_000.0 + east * x + north * y).normalize();
        let floor = at_local(0.0, 0.0);
        assert!((sampler.height_m(floor) - plain.height_m(floor)).abs() < 1.0);
        let rim = (0..30)
            .map(|k| {
                let q = at_local(-1500.0, 3500.0 + 100.0 * f64::from(k));
                sampler.height_m(q) - plain.height_m(q)
            })
            .fold(0.0, f64::max);
        assert!(rim > 0.9 * 1200.0, "rim {rim}");
        let q = at_local(-1500.0, 5500.0);
        let top = sampler.height_m(q);
        for level in [0u8, 6] {
            let g = sampler.grid_height_m(level, q);
            assert!(
                (g - top).abs() < 0.05 * 1200.0,
                "level {level}: {g} against {top}"
            );
        }
        let raised = sampler.atlas().elevation_m(q) - base.elevation_m(q);
        assert!(raised > 0.5 * 1200.0, "atlas raised by {raised}");
        let away = at_local(3.0 * 14_000.0, 0.0);
        assert_eq!(
            sampler.height_m(away).to_bits(),
            plain.height_m(away).to_bits()
        );
    }
}
