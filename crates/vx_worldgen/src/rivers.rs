//! River centrelines and surface strips (D32, D33, D50).
//!
//! A river segment's centreline is the Catmull-Rom spline through the river's points (the end
//! points reflected at the source and the mouth), normalised onto the unit sphere and moved
//! sideways by a meander: a seeded smooth noise of the direction on the sphere times a share of
//! the valley half width (D50). The offset is a function of the direction and of the width at the
//! parameter, both continuous across segment ends, so the line is too. The line is sampled at up
//! to `MAX_PIECES` points per segment, spaced by the length and the turn of the curve, so the bends
//! have short chords and soft corners. The planet sampler carves the channel
//! around that polyline and [`river_tiles`] lays the water strip along the same polyline, at the
//! same level and width, so the strip sits inside the channel by construction.
//!
//! Level varies linearly along a segment in the spline parameter, between the values of its two
//! points; levels are non increasing downstream (D31), so the strips are too. Width and depth
//! vary with a second noise of the direction (pools and riffles), stored per sample point and
//! interpolated along the polyline, and each sample carries the signed bank asymmetry from the
//! curvature of the line.

use glam::DVec3;
use vx_core::PlanetParams;

use crate::atlas::{PlanetAtlas, RiverPoint, grid_u, locate, node_direction};
use crate::seed::{STREAM_MEANDER, STREAM_RIVER_WIDTH, derive_seed};
use crate::simplex::{LANES, open_simplex_2s_3d};

/// Most pieces of one segment's centreline; segments that need more (very narrow rivers over long
/// segments) keep their pieces' turn above [`TURN_LIMIT`].
pub(crate) const MAX_PIECES: usize = 96;

/// Scale from the centreline's signed curvature times the width to the bank asymmetry before the
/// clamp to -1 to 1: a bend of four widths radius is a full asymmetry.
pub(crate) const BANK_GAIN: f64 = 4.0;

/// Share of the half width by which the channel's centre moves towards the outer bank at full
/// asymmetry, and by which the depth grows on the outer side and shrinks on the inner side.
pub(crate) const BANK_SHARE: f64 = 0.3;

/// Sideways distance in metres, positive to the left, from a reach's centreline to the centre of
/// its channel: `BANK_SHARE` of the half width times the bank asymmetry, towards the outer bank
/// (a left bend, positive asymmetry, moves the channel to the right). The carve and the water
/// strip both read it, so the strip spans the carved channel.
#[inline(always)]
pub(crate) fn channel_centre_offset_m(half_width_m: f64, bank: f64) -> f64 {
    -BANK_SHARE * bank * half_width_m
}

/// Rise per metre across the floodplain beyond the waterline, so the plain drains.
pub(crate) const FLOODPLAIN_SLOPE: f64 = 0.01;
/// Rise over run of the valley sides beyond the floodplain (D50): the parabola of D32 continued
/// past a flat floor read as a canyon wall from the air (the M4.5 valley screenshot), so the sides
/// are a straight slope of about 19 degrees, under the slope of a half the river gap estimate
/// assumes across the valley.
pub(crate) const VALLEY_SIDE_SLOPE: f64 = 0.35;

/// Gain on the meander noise before the clamp to -1 to 1: the kernel's typical value is a third
/// of its peak, which would leave the default meanders nearly straight (a sinuosity of 1.015
/// against 1.06 with the gain, for a 60 m river over 1.84 km points).
const MEANDER_GAIN: f64 = 2.5;

/// Largest meander amplitude in river widths at the design wavelength of 11 widths, growing with
/// the square of the wavelength: the bends of the gained noise then keep a radius of curvature
/// over about two widths (2.4 at the defaults), so the strips never fold on themselves at the
/// supported range ends.
const MEANDER_CAP_WIDTHS: f64 = 1.6;

/// Wavelength in widths the cap is stated at.
const MEANDER_CAP_WAVELENGTH_WIDTHS: f64 = 11.0;

/// Share of the distance to the line within which the nearest-point parameter blends with the
/// adjacent piece's ([`Centreline::nearest`]).
const FOOT_BLEND_SHARE: f64 = 0.25;

/// The terrain parameters and seeds the river shapes derive from (D50), shared by the carve and
/// the strips so both read the same centreline.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RiverShape {
    pub(crate) radius_m: f64,
    meander_seed: i32,
    width_seed: i32,
    meander_share: f64,
    wavelength_widths: f64,
    pub(crate) width_variation: f64,
    pub(crate) valley_width_factor: f64,
}

impl RiverShape {
    pub(crate) fn new(seed: u64, params: &PlanetParams) -> Self {
        let t = &params.terrain;
        Self {
            radius_m: params.radius_m(),
            meander_seed: derive_seed(seed, STREAM_MEANDER),
            width_seed: derive_seed(seed, STREAM_RIVER_WIDTH),
            meander_share: t.meander_share,
            wavelength_widths: t.meander_wavelength_widths,
            width_variation: t.width_variation,
            valley_width_factor: t.valley_width_factor,
        }
    }

    /// Largest factor the width gets from the variation noise.
    pub(crate) fn width_gain_max(&self) -> f64 {
        1.0 + self.width_variation
    }

    /// Largest factor on the atlas depth: the variation's inverse at its narrowest and the outer
    /// bank's deepening.
    pub(crate) fn depth_gain_max(&self) -> f64 {
        (1.0 + BANK_SHARE) / (1.0 - self.width_variation)
    }

    /// Largest lateral meander offset in metres for a river of width `widest_m`: the share of the
    /// valley half width, capped by [`MEANDER_CAP_WIDTHS`] at the wavelength.
    pub(crate) fn offset_max_m(&self, widest_m: f64) -> f64 {
        let valley = self.meander_share * 0.5 * self.valley_width_factor * widest_m;
        let ratio = self.wavelength_widths / MEANDER_CAP_WAVELENGTH_WIDTHS;
        valley.min(MEANDER_CAP_WIDTHS * widest_m * ratio * ratio)
    }

    /// Largest distance in metres from the (already offset) centreline to the valley edge.
    pub(crate) fn reach_m(&self, widest_m: f64) -> f64 {
        0.5 * widest_m * self.width_gain_max() * (self.valley_width_factor + BANK_SHARE)
    }
}

/// Level, width, depth and bank asymmetry at a place along a centreline.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ReachProfile {
    pub(crate) level_m: f64,
    pub(crate) width_m: f64,
    pub(crate) depth_m: f64,
    /// Signed asymmetry in -1 to 1: positive when the river bends left, so the outer bank is on
    /// the right.
    pub(crate) bank: f64,
}

/// A segment's centreline: `pieces + 1` unit directions from the segment's first point to its
/// second, with the level at both ends and the varied width, depth and bank asymmetry at every
/// direction, and the per piece constants the carve reads.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Centreline {
    pub(crate) dirs: [DVec3; MAX_PIECES + 1],
    pub(crate) pieces: usize,
    level_m: [f64; MAX_PIECES + 1],
    /// Width and depth at each direction: the atlas values interpolated along the segment, the
    /// width times and the depth divided by the variation noise's gain (pools are narrow and
    /// deep, riffles wide and shallow).
    width_m: [f64; MAX_PIECES + 1],
    depth_m: [f64; MAX_PIECES + 1],
    bank: [f64; MAX_PIECES + 1],
    /// `1 / |b - a|^2` per piece, 0 for a degenerate piece.
    pub(crate) inv_len_sq: [f64; MAX_PIECES],
    /// Box of each piece widened by the valley's reach there (unit directions): the nearest
    /// piece of any node in the valley is among the pieces whose box holds the node.
    pub(crate) box_lo: [DVec3; MAX_PIECES],
    pub(crate) box_hi: [DVec3; MAX_PIECES],
}

impl Centreline {
    /// Level, varied width and depth and the bank asymmetry at spline parameter `u` (0 at the
    /// first point, 1 at the second): the per point values interpolated along the polyline.
    #[inline(always)]
    pub(crate) fn profile_at(&self, u: f64) -> ReachProfile {
        let pos = (u * self.pieces as f64).clamp(0.0, self.pieces as f64);
        let k = (pos as usize).min(self.pieces - 1);
        let t = pos - k as f64;
        let between = |v: &[f64; MAX_PIECES + 1]| v[k] + (v[k + 1] - v[k]) * t;
        ReachProfile {
            level_m: between(&self.level_m),
            width_m: between(&self.width_m),
            depth_m: between(&self.depth_m),
            bank: between(&self.bank),
        }
    }

    /// Chord distance (unit sphere) from `n` to piece `k` of the polyline.
    #[inline(always)]
    pub(crate) fn piece_distance(&self, n: DVec3, k: usize) -> f64 {
        let a = self.dirs[k];
        let ab = self.dirs[k + 1] - a;
        let t = ((n - a).dot(ab) * self.inv_len_sq[k]).clamp(0.0, 1.0);
        (n - (a + ab * t)).length()
    }

    /// Squared chord distance (unit sphere) from `n` to the polyline's pieces in `kept` (indices
    /// in increasing order), the spline parameter of the nearest point and the side of the line
    /// `n` lies on (1 left of the downstream direction seen from above, -1 right); the first
    /// nearest piece wins ties.
    ///
    /// Inside a bend the feet on two chords meeting at a vertex lie either side of the vertex by
    /// the same arc, so the nearest foot would jump across the bisector of the corner by twice
    /// that (a step in the level on a steep reach). The parameter is blended with the adjacent
    /// piece's within [`FOOT_BLEND_SHARE`] of the distance of the bisector, where the two feet
    /// average to the vertex.
    #[inline(always)]
    pub(crate) fn nearest(&self, n: DVec3, kept: &[u8]) -> (f64, f64, f64) {
        let foot = |k: usize| -> (f64, f64) {
            let a = self.dirs[k];
            let ab = self.dirs[k + 1] - a;
            let t = ((n - a).dot(ab) * self.inv_len_sq[k]).clamp(0.0, 1.0);
            ((n - (a + ab * t)).length_squared(), t)
        };
        let mut best = (f64::MAX, 0.0);
        let mut best_k = usize::from(kept[0]);
        for &k in kept {
            let k = usize::from(k);
            let (d_sq, t) = foot(k);
            if d_sq < best.0 {
                best = (d_sq, t);
                best_k = k;
            }
        }
        let pieces = self.pieces as f64;
        let mut u = (best_k as f64 + best.1) / pieces;
        let near = best.0.sqrt();
        let mut closer: Option<(f64, f64)> = None;
        for j in [best_k.checked_sub(1), Some(best_k + 1)]
            .into_iter()
            .flatten()
        {
            if j < self.pieces {
                let (d_sq, t) = foot(j);
                if closer.is_none_or(|(c, _)| d_sq < c) {
                    closer = Some((d_sq, (j as f64 + t) / pieces));
                }
            }
        }
        if let Some((d_sq, other)) = closer {
            let gap = d_sq.sqrt() - near;
            let x = (gap / (FOOT_BLEND_SHARE * near + 1e-15)).clamp(0.0, 1.0);
            let weight = 0.5 * (1.0 - x * x * (3.0 - 2.0 * x));
            u += weight * (other - u);
        }
        let a = self.dirs[best_k];
        let ab = self.dirs[best_k + 1] - a;
        let foot_point = a + ab * best.1;
        let side = if (n - foot_point).dot(a.cross(ab)) < 0.0 {
            -1.0
        } else {
            1.0
        };
        (best.0, u, side)
    }
}

/// The four Catmull-Rom control directions of the segment from `points[from]`: its neighbours,
/// or the end points reflected where the river starts or ends.
pub(crate) fn controls(points: &[RiverPoint], from: usize) -> [DVec3; 4] {
    let p1 = points[from].dir;
    let p2 = points[from + 1].dir;
    let p0 = if from > 0 {
        points[from - 1].dir
    } else {
        2.0 * p1 - p2
    };
    let p3 = if from + 2 < points.len() {
        points[from + 2].dir
    } else {
        2.0 * p2 - p1
    };
    [p0, p1, p2, p3]
}

/// The uniform Catmull-Rom spline through `c` at `u` in 0 to 1, normalised.
#[inline(always)]
fn spline(c: &[DVec3; 4], u: f64) -> DVec3 {
    let u2 = u * u;
    let u3 = u2 * u;
    let w0 = 0.5 * (-u3 + 2.0 * u2 - u);
    let w1 = 0.5 * (3.0 * u3 - 5.0 * u2 + 2.0);
    let w2 = 0.5 * (-3.0 * u3 + 4.0 * u2 + u);
    let w3 = 0.5 * (u3 - u2);
    let p = c[0] * w0 + c[1] * w1 + c[2] * w2 + c[3] * w3;
    let len_sq = p.length_squared();
    if len_sq > 0.0 {
        p * (1.0 / len_sq.sqrt())
    } else {
        c[1]
    }
}

/// Unit tangent of the spline at `u` in the tangent plane at `dir` (the spline's point there);
/// zero for a degenerate spline.
fn spline_tangent(c: &[DVec3; 4], u: f64, dir: DVec3) -> DVec3 {
    let u2 = u * u;
    let w0 = 0.5 * (-3.0 * u2 + 4.0 * u - 1.0);
    let w1 = 0.5 * (9.0 * u2 - 10.0 * u);
    let w2 = 0.5 * (-9.0 * u2 + 8.0 * u + 1.0);
    let w3 = 0.5 * (3.0 * u2 - 2.0 * u);
    let d = c[0] * w0 + c[1] * w1 + c[2] * w2 + c[3] * w3;
    (d - dir * d.dot(dir)).normalize_or(DVec3::ZERO)
}

/// Fine samples of the curve used to place the piece vertices: enough per meander wavelength
/// ([`FINE_PER_WAVELENGTH`]) up to this many per segment.
const FINE_MAX: usize = 256;

/// Fine samples per meander wavelength.
const FINE_PER_WAVELENGTH: f64 = 12.0;

/// Largest turn in radians between consecutive chords of the centreline where the curve bends:
/// the chords of a bend are short enough that the corners stay soft.
const TURN_LIMIT: f64 = 0.25;

/// Longest chord in river widths where the curve is straight.
const LENGTH_LIMIT_WIDTHS: f64 = 3.0;

/// Phase of the meander noise at each river point: the river's length from its source in
/// meander wavelengths of the local width (`meander_wavelength_widths` times the width), so
/// the noise has the wavelength of D50 whatever the absolute position and varies smoothly along
/// the river (a noise of the direction scaled by the width would move its argument by thousands
/// of wavelengths per percent of width). Every segment starts at the phase the previous one
/// ends at, so the line is continuous across segment ends.
pub(crate) fn river_phases(points: &[RiverPoint], shape: &RiverShape) -> Vec<f64> {
    let mut phases = Vec::with_capacity(points.len());
    let mut phase = 0.0f64;
    phases.push(phase);
    for pair in points.windows(2) {
        phase += phase_step(&pair[0], &pair[1], shape);
        phases.push(phase);
    }
    phases
}

/// Phase the meander noise advances over the segment from `a` to `b`.
fn phase_step(a: &RiverPoint, b: &RiverPoint, shape: &RiverShape) -> f64 {
    let arc_m = (b.dir - a.dir).length() * shape.radius_m;
    let width_m = 0.5 * (f64::from(a.width_m) + f64::from(b.width_m));
    arc_m / (shape.wavelength_widths * width_m.max(1e-3))
}

/// Unit vector along which the noise phase advances through the 3D kernel, off the lattice axes.
const PHASE_AXIS: DVec3 = DVec3::new(0.6, 0.64, 0.48);

/// Moved directions (the spline plus the meander offset) and the width noise at spline
/// parameters `us` (any real numbers: the spline extends past both ends), in lanes of
/// [`LANES`]. The noise phase is `phase0` at `u = 0` and grows by `phase_span` over the
/// segment; `origin` places the river in the noise field. A lane's value does not depend on the
/// others.
fn curve_samples(
    c: &[DVec3; 4],
    ends: (&RiverPoint, &RiverPoint),
    shape: &RiverShape,
    (phase0, phase_span, origin): (f64, f64, DVec3),
    us: &[f64],
    moved: &mut [DVec3],
    mut variation: Option<&mut [f64]>,
) {
    let (a, b) = ends;
    let n = us.len();
    let mut base = [DVec3::ZERO; FINE_MAX + 3];
    let mut tangent = [DVec3::ZERO; FINE_MAX + 3];
    let mut width_base = [0.0f64; FINE_MAX + 3];
    let mut phase = [0.0f64; FINE_MAX + 3];
    for (i, &u) in us.iter().enumerate() {
        base[i] = if u == 0.0 {
            c[1]
        } else if u == 1.0 {
            c[2]
        } else {
            spline(c, u)
        };
        tangent[i] = spline_tangent(c, u, base[i]);
        width_base[i] = if u <= 0.0 {
            f64::from(a.width_m)
        } else if u >= 1.0 {
            f64::from(b.width_m)
        } else {
            f64::from(a.width_m) + f64::from(b.width_m - a.width_m) * u
        };
        phase[i] = phase0 + phase_span * u;
    }
    let mut meander = [0.0f64; FINE_MAX + 3];
    for first in (0..n).step_by(LANES) {
        let lane = |l: usize| (first + l).min(n - 1);
        let at = |l: usize, factor: f64| origin + PHASE_AXIS * (phase[lane(l)] * factor);
        let m = open_simplex_2s_3d(
            shape.meander_seed,
            std::array::from_fn(|l| at(l, 1.0).x),
            std::array::from_fn(|l| at(l, 1.0).y),
            std::array::from_fn(|l| at(l, 1.0).z),
        );
        for l in 0..LANES.min(n - first) {
            meander[first + l] = (f64::from(m[l]) * MEANDER_GAIN).clamp(-1.0, 1.0);
        }
        if let Some(variation) = variation.as_deref_mut() {
            let w = open_simplex_2s_3d(
                shape.width_seed,
                std::array::from_fn(|l| at(l, 2.0).x),
                std::array::from_fn(|l| at(l, 2.0).y),
                std::array::from_fn(|l| at(l, 2.0).z),
            );
            for l in 0..LANES.min(n - first) {
                variation[first + l] = f64::from(w[l]).clamp(-1.0, 1.0);
            }
        }
    }
    for i in 0..n {
        let lateral = tangent[i].cross(base[i]);
        let shift = shape.offset_max_m(width_base[i]) * meander[i] / shape.radius_m;
        moved[i] = (base[i] + lateral * shift).normalize();
    }
}

/// Twice the tangent of half the turn from chord `t0` to chord `t1` seen from `up` (positive to
/// the left): the turn angle to the order of the bends kept, without a trigonometric call.
fn turn_between(up: DVec3, t0: DVec3, t1: DVec3) -> f64 {
    let denominator = t0.length() * t1.length() + t0.dot(t1);
    if denominator > 1e-300 {
        2.0 * up.dot(t0.cross(t1)) / denominator
    } else {
        0.0
    }
}

/// The centreline of the segment from `points[from]` to `points[from + 1]`, the noise phase
/// computed from the river's start ([`centreline_at_phase`] takes it ready made).
#[cfg(test)]
pub(crate) fn centreline(points: &[RiverPoint], from: usize, shape: &RiverShape) -> Centreline {
    let phases = river_phases(&points[..=from + 1], shape);
    centreline_at_phase(points, from, phases[from], shape)
}

/// The centreline of the segment from `points[from]` to `points[from + 1]` with the meander
/// noise at phase `phase0` at its first point ([`river_phases`]). Pure in its inputs, so the
/// sampler and the strips agree bit for bit.
///
/// The piece vertices lie on the curve (the spline plus the meander) at equal steps of a cost
/// that grows with the chord length over [`LENGTH_LIMIT_WIDTHS`] widths and the turn over
/// [`TURN_LIMIT`], so bends get short pieces and straight reaches long ones, up to
/// [`MAX_PIECES`] in all (the cost is then scaled to fit).
pub(crate) fn centreline_at_phase(
    points: &[RiverPoint],
    from: usize,
    phase0: f64,
    shape: &RiverShape,
) -> Centreline {
    let radius_m = shape.radius_m;
    let c = controls(points, from);
    let ends = (&points[from], &points[from + 1]);
    let (a, b) = (points[from], points[from + 1]);
    let narrow_m = f64::from(a.width_m.min(b.width_m)).max(1e-3);

    let phase_span = phase_step(&a, &b, shape);
    let origin = points[0].dir * 997.0;
    let noise = (phase0, phase_span, origin);

    // Fine pass: sample the curve and measure its cost between samples.
    let arc_m = (c[2] - c[1]).length() * radius_m;
    let fine = ((FINE_PER_WAVELENGTH * arc_m / (shape.wavelength_widths * narrow_m)).ceil()
        as usize)
        .clamp(16, FINE_MAX);
    let mut us = [0.0f64; FINE_MAX + 3];
    let mut moved = [DVec3::ZERO; FINE_MAX + 3];
    for (i, u) in us.iter_mut().enumerate().take(fine + 1) {
        *u = i as f64 / fine as f64;
    }
    curve_samples(
        &c,
        ends,
        shape,
        noise,
        &us[..=fine],
        &mut moved[..=fine],
        None,
    );
    let length_limit_m = LENGTH_LIMIT_WIDTHS * narrow_m;
    let mut turn = [0.0f64; FINE_MAX + 1];
    for i in 1..fine {
        turn[i] = turn_between(moved[i], moved[i] - moved[i - 1], moved[i + 1] - moved[i]).abs();
    }
    let mut cumulative = [0.0f64; FINE_MAX + 1];
    for i in 0..fine {
        let length_m = (moved[i + 1] - moved[i]).length() * radius_m;
        let bend = 0.5 * (turn[i] + turn[i + 1]) / TURN_LIMIT;
        cumulative[i + 1] = cumulative[i] + (length_m / length_limit_m).max(bend);
    }
    let total = cumulative[fine];
    let pieces = (total.ceil().max(1.0) as usize).min(MAX_PIECES);
    let mut step = [0.0f64; MAX_PIECES + 3];
    let mut j = 0;
    for (k, st) in step.iter_mut().enumerate().take(pieces + 1) {
        let target = total * k as f64 / pieces as f64;
        while j + 1 < fine && cumulative[j + 1] < target {
            j += 1;
        }
        let span = cumulative[j + 1] - cumulative[j];
        let frac = if span > 0.0 {
            ((target - cumulative[j]) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        *st = (j as f64 + frac) / fine as f64;
    }
    step[0] = 0.0;
    step[pieces] = 1.0;

    // Final pass at the vertices, and one more either side for the curvature at the ends.
    let n = pieces + 3;
    let mut final_us = [0.0f64; MAX_PIECES + 3];
    for (i, u) in final_us.iter_mut().enumerate().take(n) {
        *u = match i {
            0 => step[0] - (step[1] - step[0]),
            i if i == pieces + 2 => step[pieces] + (step[pieces] - step[pieces - 1]),
            i => step[i - 1],
        };
    }
    let mut moved = [DVec3::ZERO; MAX_PIECES + 3];
    let mut variation = [0.0f64; MAX_PIECES + 3];
    curve_samples(
        &c,
        ends,
        shape,
        noise,
        &final_us[..n],
        &mut moved,
        Some(&mut variation),
    );

    let mut dirs = [c[1]; MAX_PIECES + 1];
    let mut level_v = [0.0f64; MAX_PIECES + 1];
    let mut width_v = [0.0f64; MAX_PIECES + 1];
    let mut depth_v = [0.0f64; MAX_PIECES + 1];
    let mut bank = [0.0f64; MAX_PIECES + 1];
    for k in 0..=pieces {
        let i = k + 1;
        dirs[k] = moved[i];
        let gain = 1.0 + shape.width_variation * variation[i];
        let u = step[k];
        let lerp = |x: f32, y: f32| match u {
            u if u <= 0.0 => f64::from(x),
            u if u >= 1.0 => f64::from(y),
            u => f64::from(x) + f64::from(y - x) * u,
        };
        level_v[k] = lerp(a.level_m, b.level_m);
        width_v[k] = lerp(a.width_m, b.width_m) * gain;
        depth_v[k] = lerp(a.depth_m, b.depth_m) / gain;
        let (t0, t1) = (moved[i] - moved[i - 1], moved[i + 1] - moved[i]);
        let length_m = 0.5 * (t0.length() + t1.length()) * radius_m;
        let curvature = if length_m > 0.0 {
            turn_between(moved[i], t0, t1) / length_m
        } else {
            0.0
        };
        bank[k] = (curvature * width_v[k] * BANK_GAIN).clamp(-1.0, 1.0);
    }
    let mut inv_len_sq = [0.0f64; MAX_PIECES];
    let mut box_lo = [DVec3::ZERO; MAX_PIECES];
    let mut box_hi = [DVec3::ZERO; MAX_PIECES];
    let rad_per_width = 0.5 * (shape.valley_width_factor + BANK_SHARE) / radius_m;
    for k in 0..pieces {
        let len_sq = (dirs[k + 1] - dirs[k]).length_squared();
        inv_len_sq[k] = if len_sq > 0.0 { 1.0 / len_sq } else { 0.0 };
        let pad = DVec3::splat(rad_per_width * width_v[k].max(width_v[k + 1]));
        box_lo[k] = dirs[k].min(dirs[k + 1]) - pad;
        box_hi[k] = dirs[k].max(dirs[k + 1]) + pad;
    }
    Centreline {
        dirs,
        pieces,
        level_m: level_v,
        width_m: width_v,
        depth_m: depth_v,
        bank,
        inv_len_sq,
        box_lo,
        box_hi,
    }
}

/// A vertex of a river strip: position relative to the tile origin in body fixed axes, and the
/// unit downstream direction in the tile's tangent plane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RiverVertex {
    /// Metres from the tile origin in body fixed axes.
    pub position_m: [f32; 3],
    /// Downstream direction along the tile's east and north axes ([`RiverTile::axes`]).
    pub flow: [f32; 2],
}

/// The strips of one region of the planet, with every vertex within `radius_m` of `origin_m`.
#[derive(Debug, Clone, PartialEq)]
pub struct RiverTile {
    /// The tile centre's direction times the planet radius, body fixed metres.
    pub origin_m: DVec3,
    /// Bound on the distance in metres from `origin_m` to every vertex.
    pub radius_m: f64,
    /// Strip vertices, indexed by `indices`.
    pub vertices: Vec<RiverVertex>,
    /// Two counter clockwise triangles (seen from above) per strip piece.
    pub indices: Vec<u32>,
}

impl RiverTile {
    /// The tangent axes the vertex flow refers to: east `normalize(+Y x up)` (towards -Z on the
    /// prime meridian, -Z at the poles) and north `up x east`, `up` the origin's direction.
    pub fn axes(&self) -> (DVec3, DVec3) {
        tangent_axes(self.origin_m.normalize_or(DVec3::Y))
    }
}

fn tangent_axes(up: DVec3) -> (DVec3, DVec3) {
    let east = DVec3::Y.cross(up);
    let east = if east.length_squared() > 1e-18 {
        east.normalize()
    } else {
        DVec3::NEG_Z
    };
    (east, up.cross(east))
}

/// One cross section of a strip: centre direction, unit downstream tangent and half width
/// (radians).
#[derive(Debug, Clone, Copy)]
struct Section {
    dir: DVec3,
    tangent: DVec3,
    half_width_rad: f64,
    /// Offset of the channel's centre from the centreline in radians, positive to the left
    /// ([`channel_centre_offset_m`]).
    centre_offset_rad: f64,
    /// Level of the left and right edge vertices.
    edge_level_m: [f64; 2],
}

/// A strip piece between two consecutive sections of a river, and the tile it falls into.
struct Piece {
    tile: u64,
    river: u32,
    /// Index of the piece along its river, for joining consecutive pieces in a tile.
    seq: u32,
    from: Section,
    to: Section,
}

/// Builds the strips of every river, grouped into tiles of `cells_per_tile` atlas cells per face
/// edge (a piece belongs to the tile holding its upstream section). `seed` is the world seed the
/// meanders derive from, the sampler's. Tiles come in face, row,
/// column order; empty tiles are left out. Positions are computed in f64 and stored relative to
/// the tile origin as f32.
pub fn river_tiles(
    atlas: &PlanetAtlas,
    params: &PlanetParams,
    seed: u64,
    cells_per_tile: u32,
) -> Vec<RiverTile> {
    profiling::scope!("river_tiles");
    let radius_m = params.radius_m();
    let shape = RiverShape::new(seed, params);
    let cells = atlas.cells_per_face();
    let per_tile = cells_per_tile.clamp(1, cells);
    let tiles_per_edge = cells.div_ceil(per_tile);
    let tile_of = |dir: DVec3| -> u64 {
        let (face, x, y) = locate(dir);
        let index = |g: f64| {
            let c = (grid_u(g, cells).floor() as i64).clamp(0, i64::from(cells) - 1);
            (c as u64) / u64::from(per_tile)
        };
        (u64::from(face) * u64::from(tiles_per_edge) + index(y)) * u64::from(tiles_per_edge)
            + index(x)
    };

    let mut pieces: Vec<Piece> = Vec::new();
    for (river_index, river) in atlas.rivers().iter().enumerate() {
        let sections = river_sections(&river.points, &shape);
        for (seq, pair) in sections.windows(2).enumerate() {
            pieces.push(Piece {
                tile: tile_of(pair[0].dir),
                river: river_index as u32,
                seq: seq as u32,
                from: pair[0],
                to: pair[1],
            });
        }
    }
    // Stable: pieces of a tile keep their river and downstream order.
    pieces.sort_by_key(|p| p.tile);

    let mut tiles = Vec::new();
    let mut start = 0;
    while start < pieces.len() {
        let tile = pieces[start].tile;
        let end = start + pieces[start..].partition_point(|p| p.tile == tile);
        tiles.push(build_tile(
            &pieces[start..end],
            tile,
            tiles_per_edge,
            per_tile,
            cells,
            radius_m,
        ));
        start = end;
    }
    tiles
}

/// Pieces either side of a section searched for the nearest point of the centreline to an edge
/// vertex; tight bends put the nearest point a piece or two along.
const EDGE_SEARCH_PIECES: usize = 4;

/// The sections of a river: every centreline point of every segment, the shared points once,
/// with the tangent from the neighbouring points. An edge vertex takes the level of the nearest
/// point of its segment's centreline, as the carve does (D50): on the inside of a tight bend on
/// a steep reach that point lies a little along the river, and the water there must not lie
/// under the ground the carve leaves.
fn river_sections(points: &[RiverPoint], shape: &RiverShape) -> Vec<Section> {
    let radius_m = shape.radius_m;
    let phases = river_phases(points, shape);
    let lines: Vec<Centreline> = (0..points.len().saturating_sub(1))
        .map(|from| centreline_at_phase(points, from, phases[from], shape))
        .collect();
    // (segment, index in the segment, direction, width, bank asymmetry)
    let mut centre: Vec<(usize, usize, DVec3, f64, f64)> = Vec::new();
    for (from, line) in lines.iter().enumerate() {
        let first = if from == 0 { 0 } else { 1 };
        for k in first..=line.pieces {
            let p = line.profile_at(k as f64 / line.pieces as f64);
            centre.push((from, k, line.dirs[k], p.width_m, p.bank));
        }
    }
    let n = centre.len();
    (0..n)
        .map(|k| {
            let (seg, index, dir, width_m, bank) = centre[k];
            let ahead = centre[(k + 1).min(n - 1)].2;
            let behind = centre[k.saturating_sub(1)].2;
            let along = ahead - behind;
            // The downstream direction in the tangent plane at the section.
            let tangent = (along - dir * along.dot(dir)).normalize_or(DVec3::ZERO);
            let half_width_rad = 0.5 * width_m / radius_m;
            let centre_offset_rad = channel_centre_offset_m(0.5 * width_m, bank) / radius_m;
            let line = &lines[seg];
            let left = dir.cross(tangent);
            let edge_level_m = [1.0, -1.0].map(|side| {
                let edge = (dir + left * (centre_offset_rad + side * half_width_rad)).normalize();
                let lo = index.saturating_sub(EDGE_SEARCH_PIECES);
                let hi = (index + EDGE_SEARCH_PIECES).min(line.pieces - 1);
                let mut window = [0u8; 2 * EDGE_SEARCH_PIECES + 1];
                for (slot, k) in window.iter_mut().zip(lo..=hi) {
                    *slot = k as u8;
                }
                let (_, u, _) = line.nearest(edge, &window[..=hi - lo]);
                line.profile_at(u).level_m
            });
            Section {
                dir,
                tangent,
                half_width_rad,
                centre_offset_rad,
                edge_level_m,
            }
        })
        .collect()
}

fn build_tile(
    pieces: &[Piece],
    tile: u64,
    tiles_per_edge: u32,
    per_tile: u32,
    cells: u32,
    radius_m: f64,
) -> RiverTile {
    let per_face = u64::from(tiles_per_edge) * u64::from(tiles_per_edge);
    let face = (tile / per_face) as u8;
    let tj = ((tile % per_face) / u64::from(tiles_per_edge)) as u32;
    let ti = (tile % u64::from(tiles_per_edge)) as u32;
    // The centre of the tile's cell range, in nodes of the atlas grid.
    let centre_node = |t: u32| {
        let lo = t * per_tile;
        let hi = (lo + per_tile).min(cells);
        f64::from(lo + hi) * 0.5
    };
    let up = centre_direction(face, cells, centre_node(ti), centre_node(tj));
    let origin_m = up * radius_m;
    let (east, north) = tangent_axes(up);

    let mut vertices: Vec<RiverVertex> = Vec::with_capacity(4 * pieces.len());
    let mut indices: Vec<u32> = Vec::with_capacity(6 * pieces.len());
    let mut radius_sq = 0.0f64;
    let mut push = |s: &Section, vertices: &mut Vec<RiverVertex>| -> u32 {
        let base = vertices.len() as u32;
        let flow = DVec3::new(s.tangent.dot(east), s.tangent.dot(north), 0.0);
        let flow = flow.normalize_or(DVec3::ZERO);
        // Left of the flow seen from above is `up x tangent`.
        let left = s.dir.cross(s.tangent);
        for (side, level_m) in [1.0, -1.0].into_iter().zip(s.edge_level_m) {
            let dir = (s.dir + left * (s.centre_offset_rad + side * s.half_width_rad)).normalize();
            let p = dir * (radius_m + level_m) - origin_m;
            radius_sq = radius_sq.max(p.length_squared());
            vertices.push(RiverVertex {
                position_m: [p.x as f32, p.y as f32, p.z as f32],
                flow: [flow.x as f32, flow.y as f32],
            });
        }
        base
    };
    let mut last: Option<(u32, u32, u32)> = None;
    for piece in pieces {
        let start = match last {
            Some((river, seq, base)) if river == piece.river && seq + 1 == piece.seq => base,
            _ => push(&piece.from, &mut vertices),
        };
        let end = push(&piece.to, &mut vertices);
        // Sections hold (left, right); left is +side.
        let (l0, r0, l1, r1) = (start, start + 1, end, end + 1);
        indices.extend_from_slice(&[l0, r0, r1, l0, r1, l1]);
        last = Some((piece.river, piece.seq, end));
    }
    // f32 positions round by at most half an ulp of the largest coordinate per axis.
    let radius_m = radius_sq.sqrt() * (1.0 + 1e-6) + 1e-3;
    RiverTile {
        origin_m,
        radius_m,
        vertices,
        indices,
    }
}

/// Unit direction of the point `(u, v)` (in nodes, ghosts excluded) of `face` on a grid of
/// `cells`.
fn centre_direction(face: u8, cells: u32, u: f64, v: f64) -> DVec3 {
    let n = cells as i32;
    let (i, j) = (u.floor() as i32, v.floor() as i32);
    // Between the four nodes around the point, then normalised: the tile origin only has to lie
    // near the tile, not on a node.
    let corner = |di: i32, dj: i32| node_direction(face, n, (i + di).min(n), (j + dj).min(n));
    let (fu, fv) = (u - f64::from(i), v - f64::from(j));
    let d = corner(0, 0) * ((1.0 - fu) * (1.0 - fv))
        + corner(1, 0) * (fu * (1.0 - fv))
        + corner(0, 1) * ((1.0 - fu) * fv)
        + corner(1, 1) * (fu * fv);
    d.normalize()
}
