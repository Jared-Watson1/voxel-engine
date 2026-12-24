//! River centrelines, the river function and the water corridor (D32, D33, D50, D52, D53).
//!
//! A river segment's centreline is the Catmull-Rom spline through the river's points (the end
//! points reflected at the source and the mouth), normalised onto the unit sphere and moved
//! sideways by a meander: a seeded smooth noise of the direction on the sphere times a share of
//! the valley half width (D50). The line is sampled into at most [`MAX_PIECES`] vertices and the
//! vertices are joined by a C1 cubic Hermite curve: the polyline only finds the nearest piece, and
//! the distance to the curve (two Newton steps from the chord foot) gives the lateral coordinate,
//! so the ground has no crease on the inside of a bend (D52). The water level is a monotone cubic
//! through the atlas levels ([`LevelCurve`]), width, depth and bank asymmetry are Catmull-Rom
//! interpolated along the vertices, and everything is evaluated at one parameter along the curve.
//!
//! Slope and discharge select the reach class (D53); the shape parameters blend continuously with
//! the cascade weight of the slope, so no step appears where the class changes.

use std::sync::Arc;

use glam::DVec3;
use vx_core::PlanetParams;

use crate::atlas::{PlanetAtlas, RiverPoint, RiverSegment, grid_u, locate, node_direction};
use crate::cubemap::SPACING_MAX_OVER_MEAN;
use crate::hydro::{ReachClass, WaterMix};
use crate::landmark::Landmark;
use crate::landmark::falls::{self, FallsIndex};
use crate::planet::PlanetSampler;
use crate::river_curve::{
    ClassRule, CrossSection, LevelCurve, catmull_rom, monotone_cubic, quintic_point, smoothstep,
};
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
/// corridor both read it, so the corridor spans the carved channel.
#[inline(always)]
pub(crate) fn channel_centre_offset_m(half_width_m: f64, bank: f64) -> f64 {
    -BANK_SHARE * bank * half_width_m
}

/// Rise per metre across the floodplain beyond the waterline, so the plain drains.
pub(crate) const FLOODPLAIN_SLOPE: f64 = 0.01;

/// Largest slope of a smoothstep over its run: a height `h` faded by a smoothstep over a band of
/// width `t` rises at most `1.5 h / t`.
const SMOOTHSTEP_SLOPE: f64 = 1.5;

/// Height in metres the bank stands above the water beside the channel at the most (the fill
/// target of the cross section): water and ground never share a plane.
pub(crate) const FREEBOARD_M: f64 = 0.25;

/// Newton steps taken to refine the nearest point on the curve.
const NEWTON_STEPS: usize = 7;

/// Share by which a full cascade narrows the channel.
pub(crate) const CASCADE_NARROWING: f64 = 0.25;
/// Share by which a full cascade deepens the channel (width times depth stays near constant).
pub(crate) const CASCADE_DEEPENING: f64 = 0.4;
/// Share of a sill's drop shaped as a step in the water level (the rest stays smooth).
const STEP_SHARE: f64 = 0.6;
/// Share of the segment at each end where the steps fade out, so the level at the atlas points
/// (confluences, lake and sea joins) stays the atlas value.
const STEP_FADE: f64 = 0.2;

/// Cascade sills whose drop one waterfall takes (D52): a fall is a larger single step.
const FALL_SILLS: f64 = 4.0;
/// Fewest falls over a segment, so the level stays monotone where the steps fade in: there the
/// level rises against the smooth curve by the fade's share of the flat run's rise (`FALL_SHARE`
/// of the slope) plus the fade's growth (up to 1.5 / `STEP_FADE` per unit of the spline
/// parameter) times the step's reach above the curve (under half of `FALL_SHARE` of a period's
/// drop), and the fall weight's own change with the slope adds to it. Twelve periods left rises of a
/// few centimetres on one river of the 10,813 of seed 1; fourteen leave none, and more
/// only cost corridor vertices (sixteen fill over half of the river pool).
const MIN_FALLS: f64 = 14.0;
/// Share of a fall's drop shaped as the step (the rest stays smooth between the falls).
const FALL_SHARE: f64 = 0.85;
/// Where in its period a fall's riser starts and its share of the period: a near vertical drop
/// (about 6 m across for a 20 m fall at 150 m apart).
const FALL_RISER_START: f64 = 0.92;
const FALL_RISER: f64 = 0.04;
/// Slope of the level between the falls as a share of the slope the step takes (so the level
/// never stands still).
const FALL_FLAT: f64 = 0.02;
/// Mean of `riser - f` over a fall's period, taken off so the staircase has a zero mean.
const FALL_MEAN: f64 =
    0.5 * FALL_FLAT + (1.0 - FALL_FLAT) * (1.0 - FALL_RISER_START - 0.5 * FALL_RISER) - 0.5;
/// The plunge pool: from this share of the period (inside the riser's foot) over this share,
/// a bump of the depth up to `1 + PLUNGE_DEEPENING` times the channel's.
const PLUNGE_START: f64 = 0.94;
const PLUNGE_LENGTH: f64 = 0.12;
pub(crate) const PLUNGE_DEEPENING: f64 = 1.0;

/// Gain on the meander noise before the clamp to -1 to 1: the kernel's typical value is a third
/// of its peak, which would leave the default meanders nearly straight (a sinuosity of 1.015
/// against 1.06 with the gain, for a 60 m river over 1.84 km points).
const MEANDER_GAIN: f64 = 2.5;

/// Largest meander amplitude in river widths at the design wavelength of 11 widths, growing with
/// the square of the wavelength: the bends of the gained noise then keep a radius of curvature
/// over about two widths (2.4 at the defaults), so the corridor never folds on itself at the
/// supported range ends.
const MEANDER_CAP_WIDTHS: f64 = 1.6;

/// Wavelength in widths the cap is stated at.
const MEANDER_CAP_WAVELENGTH_WIDTHS: f64 = 11.0;

/// Discharge in cubic metres per second of a river point (D51, D53); the single place the
/// river shapes read it.
fn point_discharge_m3_s(p: &RiverPoint) -> f64 {
    f64::from(p.discharge_m3_s)
}

/// The terrain parameters and seeds the river shapes derive from (D50), shared by the carve and
/// the corridor so both read the same centreline.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RiverShape {
    pub(crate) radius_m: f64,
    meander_seed: i32,
    width_seed: i32,
    meander_share: f64,
    wavelength_widths: f64,
    min_wavelength_m: f64,
    pub(crate) width_variation: f64,
    pub(crate) valley_width_factor: f64,
    floodplain_share: f64,
    pub(crate) rule: ClassRule,
    cascade_step_widths: f64,
    pub(crate) min_depth_m: f64,
    /// Valley side slope and the steepest slope of the band beyond the floodplain
    /// (`TerrainParams::valley_side_slope`).
    pub(crate) side_slope: f64,
    /// Widest band in metres (`TerrainParams::valley_reach_max_m`).
    band_max_m: f64,
    /// Width of the smooth minimum joining two rivers' carves (`TerrainParams::confluence_blend_m`).
    pub(crate) confluence_blend_m: f64,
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
            min_wavelength_m: t.meander_min_wavelength_m,
            width_variation: t.width_variation,
            valley_width_factor: t.valley_width_factor,
            floodplain_share: t.floodplain_share,
            rule: ClassRule {
                cascade_slope: t.cascade_slope,
                riffle_slope: t.riffle_slope,
                braid_coefficient: t.braid_slope_coefficient,
                braid_min_width_m: t.braid_min_width_m,
                waterfall_slope: t.waterfall_slope,
            },
            cascade_step_widths: t.cascade_step_widths,
            min_depth_m: t.river_min_depth_m,
            side_slope: t.valley_side_slope,
            band_max_m: t.valley_reach_max_m,
            confluence_blend_m: t.confluence_blend_m,
        }
    }

    /// Width in metres of the band beyond the floodplain over which a valley of base band
    /// `band0_m` (its edge less its floodplain) bridges a height of `bridged_m` (D52): wide enough
    /// that a smoothstep over it never rises faster than the side slope, at most the larger of
    /// `band0_m` and `valley_reach_max_m`. Continuous and non decreasing in the height.
    #[inline(always)]
    pub(crate) fn band_m(&self, band0_m: f64, bridged_m: f64) -> f64 {
        (band0_m + SMOOTHSTEP_SLOPE * bridged_m / self.side_slope).min(band0_m.max(self.band_max_m))
    }

    /// Farthest in metres beyond a valley's edge that its band can reach.
    pub(crate) fn band_reach_m(&self) -> f64 {
        self.band_max_m
    }

    /// Half width in metres of the floodplain the band starts from and the band of a valley
    /// that bridges nothing (its edge less the floodplain), for a river of atlas width
    /// `nominal_width_m` (D52): the floodplain rule of [`RiverShape::cross_section`] on the
    /// nominal width without the variation and the bank shift, but never inside the widest
    /// channel those give. Measured from the centreline, so it does not jump where the nearest
    /// point on the curve jumps between the lobes of a bend (the varied width and the bank do).
    pub(crate) fn band_start_m(&self, nominal_width_m: f64) -> (f64, f64) {
        let a = 0.5 * nominal_width_m;
        let b = (self.valley_width_factor * a).max(a);
        let channel = a * self.width_gain_max() * (1.0 + BANK_SHARE);
        let flat = (a + self.floodplain_share * (b - a)).max(channel);
        (flat, (b - flat).max(0.0))
    }

    /// Meander wavelength in metres of a river `width_m` wide: `meander_wavelength_widths` widths,
    /// not under the floor `meander_min_wavelength_m` (a stream a few metres wide would meander
    /// faster than the centreline's pieces can follow).
    pub(crate) fn wavelength_m(&self, width_m: f64) -> f64 {
        (self.wavelength_widths * width_m).max(self.min_wavelength_m)
    }

    /// The cross section of a reach at sideways distance `y_m` (positive to the left) from its
    /// centreline, with the distance `d` from the channel's centre (which moves towards the outer
    /// bank of a bend, [`channel_centre_offset_m`]): the single description of the ground profile
    /// that the carve, the water corridor and the materials read (D52). The plain is level
    /// `BANK_SHARE |bank|` of the half width beyond the channel (a margin of the unshifted strip
    /// of D50, kept so the banks stay as tuned); the section rolls over from the bank to the
    /// floodplain slope, then ramps to the straight valley side (D50).
    pub(crate) fn cross_section(&self, reach: &ReachProfile, y_m: f64) -> (CrossSection, f64) {
        let a = (0.5 * reach.width_m).max(1e-3);
        let b = 0.5 * self.valley_width_factor * reach.width_m;
        let z = (y_m - channel_centre_offset_m(a, reach.bank)) / a;
        let strip_edge = a * (1.0 + BANK_SHARE * reach.bank.abs());
        let flat = (a + self.floodplain_share * (b - a)).max(strip_edge).min(b);
        let depth_m = reach.depth_m * (1.0 - BANK_SHARE * reach.bank * z.clamp(-1.0, 1.0));
        (
            CrossSection {
                a,
                depth_m,
                flat,
                b,
                floodplain_slope: FLOODPLAIN_SLOPE,
                side_slope: self.side_slope,
            },
            z.abs() * a,
        )
    }

    /// Largest factor the width gets from the variation noise.
    pub(crate) fn width_gain_max(&self) -> f64 {
        1.0 + self.width_variation
    }

    /// Largest factor on the atlas depth: the variation's inverse at its narrowest, the outer
    /// bank's deepening and the cascade's.
    pub(crate) fn depth_gain_max(&self) -> f64 {
        (1.0 + BANK_SHARE) * (1.0 + CASCADE_DEEPENING) / (1.0 - self.width_variation)
    }

    /// Whether the segment from `points[from]` can hold a waterfall (D52): its level curve's
    /// steepest slope reaches the cascade slope, where the fall weight starts (with a relative
    /// margin for the rounding of the sampled slope).
    pub(crate) fn may_fall(&self, points: &[RiverPoint], from: usize) -> bool {
        // The curve's slope is at most 1.5 times the segment's own drop per metre plus its two
        // end tangents, each a harmonic mean with the own drop and so at most twice it: a
        // segment whose own drop is under a sixth of the cascade slope cannot reach it. Most
        // segments end here, before the level curve's chord lengths are computed.
        if let (Some(a), Some(b)) = (points.get(from), points.get(from + 1)) {
            let drop_m = f64::from(a.level_m) - f64::from(b.level_m);
            let chord_m2 = (b.dir - a.dir).length_squared() * self.radius_m * self.radius_m;
            let limit = self.rule.cascade_slope * self.rule.cascade_slope * chord_m2;
            if drop_m <= 0.0 || 36.0 * drop_m * drop_m < 0.999 * limit {
                return false;
            }
        }
        self.steepest_reaches_cascade(points, from)
    }

    /// [`RiverShape::may_fall`] from the level curve alone.
    fn steepest_reaches_cascade(&self, points: &[RiverPoint], from: usize) -> bool {
        let steepest = level_curve(points, from, self.radius_m).max_slope();
        steepest * (1.0 + 1e-9) > self.rule.cascade_slope
    }

    #[cfg(test)]
    pub(crate) fn may_fall_from_the_curve(&self, points: &[RiverPoint], from: usize) -> bool {
        self.steepest_reaches_cascade(points, from)
    }

    /// Largest lateral meander offset in metres for a river of width `widest_m`: the share of the
    /// valley half width, capped by [`MEANDER_CAP_WIDTHS`] at the wavelength.
    pub(crate) fn offset_max_m(&self, widest_m: f64) -> f64 {
        let valley = self.meander_share * 0.5 * self.valley_width_factor * widest_m;
        let ratio = self.wavelength_m(widest_m) / (MEANDER_CAP_WAVELENGTH_WIDTHS * widest_m);
        valley.min(MEANDER_CAP_WIDTHS * widest_m * ratio * ratio)
    }

    /// Largest carved depth in metres of a reach of atlas depth `atlas_depth_m`: the variation,
    /// bank and cascade gains on the atlas depth, or the minimum depth with the bank's deepening;
    /// where the reach may hold a waterfall (`falls`, [`RiverShape::may_fall`]) times a plunge
    /// pool's deepening.
    pub(crate) fn depth_bound_m(&self, atlas_depth_m: f64, falls: bool) -> f64 {
        let pool = if falls { 1.0 + PLUNGE_DEEPENING } else { 1.0 };
        (atlas_depth_m * self.depth_gain_max()).max(self.min_depth_m * (1.0 + BANK_SHARE)) * pool
    }

    /// Largest distance in metres from the (already offset) centreline to the valley edge.
    pub(crate) fn reach_m(&self, widest_m: f64) -> f64 {
        0.5 * widest_m * self.width_gain_max() * (self.valley_width_factor + BANK_SHARE)
    }
}

/// Level, width, depth, bank asymmetry and character at a place along a centreline.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ReachProfile {
    pub(crate) level_m: f64,
    pub(crate) width_m: f64,
    /// Width of the atlas before the variation and the cascade narrowing: the width the carve
    /// strength and the carve level read, so a small stream whose varied width dips under two
    /// node spacings does not break into beads.
    pub(crate) nominal_width_m: f64,
    pub(crate) depth_m: f64,
    /// Signed asymmetry in -1 to 1: positive when the river bends left, so the outer bank is on
    /// the right.
    pub(crate) bank: f64,
    /// Signed curvature of the centreline in 1 / m, positive when the river bends left.
    pub(crate) curvature_per_m: f64,
    /// Valley slope (drop per metre) of the water level.
    pub(crate) slope: f64,
    /// Discharge in cubic metres per second.
    pub(crate) discharge_m3_s: f64,
    /// Share in 0 to 1 of the cascade character.
    pub(crate) cascade: f64,
    /// Share in 0 to 1 of the waterfall character (D52): how much of the cascade's steps are
    /// falls with plunge pools.
    pub(crate) fall: f64,
    /// Share in 0 to 1 of the water falling free over an escarpment fall's lip or churning in its
    /// plunge pool (D68, [`crate::landmark::falls`]): the carve's fill gives way, the class is a
    /// waterfall and the surface runs white.
    pub(crate) free_fall: f64,
}

/// A segment's centreline: `pieces + 1` unit directions from the segment's first point to its
/// second joined by a C1 Hermite curve, with the spline parameter, varied width, depth and bank
/// asymmetry at every vertex (one ghost vertex either side for the curve's end tangents), the
/// level curve and the per piece constants the carve reads.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Centreline {
    pub(crate) dirs: [DVec3; MAX_PIECES + 1],
    pub(crate) pieces: usize,
    /// Chord length of the piece from `ext[i]` to `ext[i + 1]` (unit sphere).
    lens: [f64; MAX_PIECES + 2],
    /// Velocity (unit sphere per unit length) and acceleration at the vertices, ghost indexed:
    /// the quintic Hermite pieces share them at a join, so the curve is C2 there.
    vel: [DVec3; MAX_PIECES + 3],
    acc: [DVec3; MAX_PIECES + 3],
    /// Spline parameter, width, depth and bank at the vertices (ghosts included, index `k + 1`).
    step: [f64; MAX_PIECES + 3],
    width_m: [f64; MAX_PIECES + 3],
    nominal_m: [f64; MAX_PIECES + 3],
    depth_m: [f64; MAX_PIECES + 3],
    bank: [f64; MAX_PIECES + 3],
    curvature: [f64; MAX_PIECES + 3],
    level: LevelCurve,
    discharge_m3_s: [f64; 2],
    /// Meander phase at the segment's start and its growth over the segment.
    phase0: f64,
    phase_span: f64,
    /// Steps of a cascade per unit of the meander phase.
    steps_per_phase: f64,
    cascade_step_widths: f64,
    /// Falls over the segment (per unit of the spline parameter) and the distance between them
    /// in metres along the chord: at least [`MIN_FALLS`], else one per [`FALL_SILLS`] sills.
    pub(crate) fall_count: f64,
    pub(crate) fall_period_m: f64,
    rule: ClassRule,
    /// `1 / |b - a|^2` per piece, 0 for a degenerate piece.
    pub(crate) inv_len_sq: [f64; MAX_PIECES],
    /// Box of each piece widened by the valley's reach there, the widest band beyond it and the
    /// curve's departure from the chord (unit directions): the nearest piece of any node the
    /// carve reaches is among the pieces whose box holds the node.
    pub(crate) box_lo: [DVec3; MAX_PIECES],
    pub(crate) box_hi: [DVec3; MAX_PIECES],
    /// Largest distance of the curve from a chord (unit directions).
    pub(crate) max_bulge: f64,
    /// The segment's two atlas points and the inverse squared length of the chord between them.
    chord: [DVec3; 2],
    inv_chord_sq: f64,
    /// The escarpment fall on this segment and the planet radius (D68): its river level replaces
    /// the level curve and the cascade's steps inside the segment.
    falls: Option<(Landmark, f64)>,
}

impl Centreline {
    /// The escarpment fall on this segment, if any.
    pub(crate) fn falls(&self) -> Option<&Landmark> {
        self.falls.as_ref().map(|(lm, _)| lm)
    }

    /// Value of the per vertex array `v` (ghost indexed) at piece coordinate `x`, Catmull-Rom.
    #[inline(always)]
    fn smooth(&self, v: &[f64; MAX_PIECES + 3], x: f64) -> f64 {
        let (k, t) = self.locate(x);
        catmull_rom(
            &[v[k], v[k + 1], v[k + 2], v[k + 3]],
            &[self.lens[k], self.lens[k + 1], self.lens[k + 2]],
            t,
        )
    }

    /// Piece index and fraction of piece coordinate `x`.
    #[inline(always)]
    fn locate(&self, x: f64) -> (usize, f64) {
        let x = x.clamp(0.0, self.pieces as f64);
        let k = (x as usize).min(self.pieces - 1);
        (k, x - k as f64)
    }

    /// The share `u` in 0 to 1 of the segment (the argument of [`Centreline::profile_at`]) at
    /// which the spline parameter, which the steps of the level are laid out in, is `spline_u`.
    #[cfg(test)]
    pub(crate) fn share_at_spline_u(&self, spline_u: f64) -> f64 {
        let (mut lo, mut hi) = (0.0, self.pieces as f64);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if self.spline_u(mid) < spline_u {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi) / self.pieces as f64
    }

    /// Spline parameter at piece coordinate `x`: monotone and C1.
    #[inline(always)]
    fn spline_u(&self, x: f64) -> f64 {
        let (k, t) = self.locate(x);
        monotone_cubic(
            &[
                self.step[k],
                self.step[k + 1],
                self.step[k + 2],
                self.step[k + 3],
            ],
            &[self.lens[k], self.lens[k + 1], self.lens[k + 2]],
            t,
        )
        .clamp(0.0, 1.0)
    }

    /// Water level at spline parameter `u`: the monotone curve plus the sills of a cascade, a
    /// zero mean monotone staircase (the drop of a sill taken from the smooth fall) that fades out
    /// towards the atlas points, and on steeper reaches the waterfalls (D52) that take over from
    /// the sills with the fall weight: a staircase of fewer, larger steps, each a near vertical
    /// riser taking `FALL_SHARE` of the smooth fall over its period. Then its slope, the cascade
    /// and fall weights and the plunge pool's share in 0 to 1 below a fall's foot.
    #[inline(always)]
    fn level_at(&self, u: f64, width_m: f64) -> (f64, f64, f64, f64, f64) {
        let (z, slope) = self.level.at(u);
        let cascade = self.rule.cascade_weight(slope);
        if cascade <= 0.0 {
            return (z, slope, cascade, 0.0, 0.0);
        }
        let fade = smoothstep(u.min(1.0 - u) / STEP_FADE);
        let fall = self.rule.fall_weight(slope);
        let mut level = z;
        let sills = cascade * (1.0 - fall);
        if sills > 0.0 {
            let phase = self.phase0 + self.phase_span * u;
            let s = phase * self.steps_per_phase;
            let f = s - s.floor();
            let riser = 0.1 * f + 0.9 * smoothstep((f - 0.5) / 0.45);
            let drop_m = slope * self.cascade_step_widths * width_m;
            level -= STEP_SHARE * sills * fade * drop_m * (riser - f);
        }
        let mut pool = 0.0;
        if fall > 0.0 {
            let s = u * self.fall_count;
            let f = s - s.floor();
            let riser =
                FALL_FLAT * f + (1.0 - FALL_FLAT) * smoothstep((f - FALL_RISER_START) / FALL_RISER);
            // The curve read ahead or behind by the step, not the curve less the local slope times
            // the step: the slope changes fast near a steep segment's ends, and that change lifted
            // the level by centimetres downstream.
            let ahead = FALL_SHARE * fall * fade * (riser - f - FALL_MEAN) / self.fall_count;
            level += self.level.at((u + ahead).clamp(0.0, 1.0)).0 - z;
            let t = (f - PLUNGE_START).rem_euclid(1.0) / PLUNGE_LENGTH;
            if t < 1.0 {
                pool = fall * fade * 16.0 * t * t * (1.0 - t) * (1.0 - t);
            }
        }
        (level, slope, cascade, fall, pool)
    }

    /// Level, varied width and depth, bank asymmetry and character at piece fraction `u` (0 at the
    /// first vertex, 1 at the last).
    #[inline(always)]
    pub(crate) fn profile_at(&self, u: f64) -> ReachProfile {
        self.profile_at_piece(u * self.pieces as f64)
    }

    /// [`Centreline::profile_at`] at piece coordinate `x` (0 to `pieces`).
    #[inline(always)]
    pub(crate) fn profile_at_piece(&self, x: f64) -> ReachProfile {
        let u = self.spline_u(x);
        let width_m = self.smooth(&self.width_m, x).max(1e-3);
        let (mut level_m, mut slope, mut cascade, mut fall, mut pool) = self.level_at(u, width_m);
        let mut free_fall = 0.0;
        if let Some((lm, radius_m)) = &self.falls {
            // The fall's level replaces the curve and its steps (which fade out at the segment's
            // ends, where the fall's level gives way to the curve again).
            let (z, s) = self.level.at(u);
            let dir = self.curve(x).0.normalize();
            let r = falls::river_level(lm, dir, *radius_m, z);
            level_m = r.level_m;
            slope = s + (r.slope - s) * r.weight;
            cascade = (self.rule.cascade_weight(s) * (1.0 - r.weight)).max(r.churn);
            fall = r.free_fall.max(fall * (1.0 - r.weight));
            pool *= 1.0 - r.weight;
            free_fall = r.free_fall.max(r.churn);
        }
        let discharge =
            self.discharge_m3_s[0] + (self.discharge_m3_s[1] - self.discharge_m3_s[0]) * u;
        ReachProfile {
            level_m,
            width_m,
            nominal_width_m: self.smooth(&self.nominal_m, x).max(1e-3),
            depth_m: self.smooth(&self.depth_m, x).max(1e-3) * (1.0 + PLUNGE_DEEPENING * pool),
            bank: self.smooth(&self.bank, x).clamp(-1.0, 1.0),
            curvature_per_m: self.smooth(&self.curvature, x),
            slope,
            discharge_m3_s: discharge,
            cascade,
            fall,
            free_fall,
        }
    }

    /// The smooth water level (no sills) at the projection of `n` on the chord between the
    /// segment's atlas points: a level that varies smoothly over the whole valley, where the
    /// nearest point on the meandering curve jumps between the lobes of a bend (its medial axis)
    /// and the level with it (D52).
    #[inline(always)]
    pub(crate) fn chord_level_m(&self, n: DVec3) -> f64 {
        let [a, b] = self.chord;
        let t = ((n - a).dot(b - a) * self.inv_chord_sq).clamp(0.0, 1.0);
        let level = self.level.at(t).0;
        match &self.falls {
            Some((lm, radius_m)) => falls::chord_level(lm, n.normalize(), *radius_m, level),
            None => level,
        }
    }

    /// The class of the reach at profile `p`.
    pub(crate) fn class_of(&self, p: &ReachProfile) -> ReachClass {
        if p.free_fall > 0.3 {
            return ReachClass::Waterfall;
        }
        self.rule
            .class(p.slope, p.discharge_m3_s, p.nominal_width_m)
    }

    /// Point, tangent and second derivative of the centre curve at piece coordinate `x`.
    #[inline(always)]
    pub(crate) fn curve(&self, x: f64) -> (DVec3, DVec3, DVec3) {
        let (k, t) = self.locate(x);
        self.piece_point(k, t)
    }

    /// [`Centreline::curve`] on piece `k` at fraction `t`.
    #[inline(always)]
    fn piece_point(&self, k: usize, t: f64) -> (DVec3, DVec3, DVec3) {
        let l = self.lens[k + 1];
        quintic_point(
            [self.dirs[k], self.dirs[k + 1]],
            [self.vel[k + 1] * l, self.vel[k + 2] * l],
            [self.acc[k + 1] * (l * l), self.acc[k + 2] * (l * l)],
            t,
        )
    }

    /// Chord distance (unit sphere) from `n` to piece `k` of the polyline.
    #[inline(always)]
    pub(crate) fn piece_distance(&self, n: DVec3, k: usize) -> f64 {
        let a = self.dirs[k];
        let ab = self.dirs[k + 1] - a;
        let t = ((n - a).dot(ab) * self.inv_len_sq[k]).clamp(0.0, 1.0);
        (n - (a + ab * t)).length()
    }

    /// Squared distance (unit sphere) from `n` to the centre curve, the piece fraction of the
    /// nearest point and the side of the line `n` lies on (1 left of the downstream direction
    /// seen from above, -1 right). The polyline pieces in `kept` (increasing order) find the
    /// nearest chord piece, then Newton steps on `(C(x) - n) . C'(x)` move the foot along the C1
    /// curve, so the distance and the profile parameter are smooth across vertices and inside
    /// bends up to the radius of curvature.
    #[inline(always)]
    pub(crate) fn nearest(&self, n: DVec3, kept: &[u8]) -> (f64, f64, f64) {
        self.nearest_within(n, kept, f64::MAX)
            .unwrap_or((f64::MAX, 0.0, 1.0))
    }

    /// [`Centreline::nearest`], or `None` without the curve refinement when the nearest chord
    /// piece lies farther than the squared chord distance `limit_sq`.
    #[inline(always)]
    pub(crate) fn nearest_within(
        &self,
        n: DVec3,
        kept: &[u8],
        limit_sq: f64,
    ) -> Option<(f64, f64, f64)> {
        let mut best = (f64::MAX, 0.0);
        let mut best_k = usize::from(kept[0]);
        for &k in kept {
            let k = usize::from(k);
            let a = self.dirs[k];
            let ab = self.dirs[k + 1] - a;
            let t = ((n - a).dot(ab) * self.inv_len_sq[k]).clamp(0.0, 1.0);
            let d_sq = (n - (a + ab * t)).length_squared();
            if d_sq < best.0 {
                best = (d_sq, t);
                best_k = k;
            }
        }
        if best.0 > limit_sq {
            return None;
        }
        let pieces = self.pieces as f64;
        let x0 = best_k as f64 + best.1;
        let mut result = ((self.curve(x0).0 - n).length_squared(), x0);
        // Safeguarded Newton on `(C(x) - n) . C'(x)` inside the pieces around the chord foot: a
        // step that leaves the bracket (or a flat derivative inside a bend) bisects instead.
        let mut lo = (best_k as f64 - 1.0).max(0.0);
        let mut hi = (best_k as f64 + 2.0).min(pieces);
        let mut x = x0;
        for _ in 0..NEWTON_STEPS {
            let (p, d1, d2) = self.curve(x);
            let r = p - n;
            let f = r.dot(d1);
            if f > 0.0 {
                hi = x;
            } else {
                lo = x;
            }
            let speed_sq = d1.length_squared();
            let curvature = speed_sq + r.dot(d2);
            let mut next = if curvature > 0.2 * speed_sq {
                x - f / curvature
            } else {
                0.5 * (lo + hi)
            };
            if next <= lo || next >= hi {
                next = 0.5 * (lo + hi);
            }
            let moved = (next - x).abs();
            x = next;
            let d_sq = (self.curve(x).0 - n).length_squared();
            if d_sq < result.0 {
                result = (d_sq, x);
            }
            if moved < 1e-7 {
                break;
            }
        }
        let (x, d_sq) = (result.1, result.0);
        let (p, d1, _) = self.curve(x);
        let side = if (n - p).dot(p.cross(d1)) < 0.0 {
            -1.0
        } else {
            1.0
        };
        Some((d_sq, x / pieces, side))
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

/// The level curve of the segment from `points[from]` (D52).
pub(crate) fn level_curve(points: &[RiverPoint], from: usize, radius_m: f64) -> LevelCurve {
    let level = |i: Option<usize>| i.and_then(|i| points.get(i)).map(|p| f64::from(p.level_m));
    let len = |i: usize| match (points.get(i), points.get(i + 1)) {
        (Some(a), Some(b)) => (b.dir - a.dir).length() * radius_m,
        _ => 1.0,
    };
    LevelCurve::new(
        [
            level(from.checked_sub(1)),
            level(Some(from)),
            level(Some(from + 1)),
            level(Some(from + 2)),
        ],
        [
            from.checked_sub(1).map_or(1.0, len),
            len(from),
            len(from + 1),
        ],
    )
}

/// The uniform Catmull-Rom spline through `c` at `u` in 0 to 1, normalised.
#[inline(always)]
pub(crate) fn spline(c: &[DVec3; 4], u: f64) -> DVec3 {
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
/// meander wavelengths of the local width ([`RiverShape::wavelength_m`]), so the noise has the
/// wavelength of D50 whatever the absolute position and varies smoothly along the river (a noise
/// of the direction scaled by the width would move its argument by thousands of wavelengths per
/// percent of width). Every segment starts at the phase the previous one ends at, so the line is
/// continuous across segment ends.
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
    arc_m / shape.wavelength_m(width_m.max(1e-3))
}

/// Unit vector along which the noise phase advances through the 3D kernel, off the lattice axes.
const PHASE_AXIS: DVec3 = DVec3::new(0.6, 0.64, 0.48);

/// Everything `curve_samples` reads besides the sample parameters.
struct SegmentInput<'a> {
    c: [DVec3; 4],
    ends: (&'a RiverPoint, &'a RiverPoint),
    shape: &'a RiverShape,
    /// Noise phase at `u = 0`, its growth over the segment and the river's place in the noise.
    noise: (f64, f64, DVec3),
    level: LevelCurve,
    falls: Option<(Landmark, f64)>,
}

/// Moved directions (the spline plus the meander offset) and the width noise at spline
/// parameters `us` (any real numbers: the spline extends past both ends), in lanes of
/// [`LANES`]. The meander amplitude fades with the cascade weight of the slope (a cascade is
/// straight). A lane's value does not depend on the others.
fn curve_samples(
    input: &SegmentInput,
    us: &[f64],
    moved: &mut [DVec3],
    mut variation: Option<&mut [f64]>,
) {
    let SegmentInput {
        c,
        ends,
        shape,
        noise: (phase0, phase_span, origin),
        level,
        falls,
    } = input;
    let (a, b) = *ends;
    let n = us.len();
    let mut base = [DVec3::ZERO; FINE_MAX + 3];
    let mut tangent = [DVec3::ZERO; FINE_MAX + 3];
    let mut width_base = [0.0f64; FINE_MAX + 3];
    let mut phase = [0.0f64; FINE_MAX + 3];
    let mut straight = [1.0f64; FINE_MAX + 3];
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
        straight[i] = 1.0 - shape.rule.cascade_weight(level.at(u).1);
        if let Some((lm, radius_m)) = falls {
            straight[i] *= 1.0 - falls::straightening(lm, base[i], *radius_m);
        }
    }
    let mut meander = [0.0f64; FINE_MAX + 3];
    for first in (0..n).step_by(LANES) {
        let lane = |l: usize| (first + l).min(n - 1);
        let at = |l: usize, factor: f64| *origin + PHASE_AXIS * (phase[lane(l)] * factor);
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
        let shift = shape.offset_max_m(width_base[i]) * meander[i] * straight[i] / shape.radius_m;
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
/// sampler and the corridor agree bit for bit.
///
/// The piece vertices lie on the curve (the spline plus the meander) at equal steps of a cost
/// that grows with the chord length over [`LENGTH_LIMIT_WIDTHS`] widths and the turn over
/// [`TURN_LIMIT`], so bends get short pieces and straight reaches long ones, up to
/// [`MAX_PIECES`] in all (the cost is then scaled to fit).
#[cfg(test)]
pub(crate) fn centreline_at_phase(
    points: &[RiverPoint],
    from: usize,
    phase0: f64,
    shape: &RiverShape,
) -> Centreline {
    centreline_with_falls(points, from, phase0, shape, None)
}

/// [`centreline_at_phase`] for a segment that holds the escarpment fall `falls` (D68): the
/// meander fades out where the fall's level takes over (a river over bedrock at a fall runs
/// straight), and the fall's level replaces the level curve.
pub(crate) fn centreline_with_falls(
    points: &[RiverPoint],
    from: usize,
    phase0: f64,
    shape: &RiverShape,
    falls: Option<Landmark>,
) -> Centreline {
    let radius_m = shape.radius_m;
    let c = controls(points, from);
    let ends = (&points[from], &points[from + 1]);
    let (a, b) = (points[from], points[from + 1]);
    let narrow_m = f64::from(a.width_m.min(b.width_m)).max(1e-3);

    let phase_span = phase_step(&a, &b, shape);
    let origin = points[0].dir * 997.0;
    let level = level_curve(points, from, radius_m);
    let input = SegmentInput {
        c,
        ends,
        shape,
        noise: (phase0, phase_span, origin),
        level,
        falls: falls.map(|lm| (lm, radius_m)),
    };

    // Fine pass: sample the curve and measure its cost between samples.
    let arc_m = (c[2] - c[1]).length() * radius_m;
    let fall_count =
        (phase_span * shape.wavelength_widths / shape.cascade_step_widths / FALL_SILLS)
            .max(MIN_FALLS);
    let fine = ((FINE_PER_WAVELENGTH * arc_m / shape.wavelength_m(narrow_m)).ceil() as usize)
        .clamp(16, FINE_MAX);
    let mut us = [0.0f64; FINE_MAX + 3];
    let mut moved = [DVec3::ZERO; FINE_MAX + 3];
    for (i, u) in us.iter_mut().enumerate().take(fine + 1) {
        *u = i as f64 / fine as f64;
    }
    curve_samples(&input, &us[..=fine], &mut moved[..=fine], None);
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

    // Final pass at the vertices, and one more either side for the curve's end tangents.
    let n = pieces + 3;
    let mut final_us = [0.0f64; MAX_PIECES + 3];
    for (i, u) in final_us.iter_mut().enumerate().take(n) {
        *u = match i {
            0 => step[0] - (step[1] - step[0]),
            i if i == pieces + 2 => step[pieces] + (step[pieces] - step[pieces - 1]),
            i => step[i - 1],
        };
    }
    let mut ext = [c[1]; MAX_PIECES + 3];
    let mut variation = [0.0f64; MAX_PIECES + 3];
    curve_samples(&input, &final_us[..n], &mut ext, Some(&mut variation));

    let mut dirs = [c[1]; MAX_PIECES + 1];
    dirs[..=pieces].copy_from_slice(&ext[1..=pieces + 1]);
    let mut width_v = [0.0f64; MAX_PIECES + 3];
    let mut depth_v = [0.0f64; MAX_PIECES + 3];
    let mut nominal_v = [0.0f64; MAX_PIECES + 3];
    let mut bank = [0.0f64; MAX_PIECES + 3];
    let mut curvature_v = [0.0f64; MAX_PIECES + 3];
    for i in 0..n {
        let u = final_us[i];
        let gain = 1.0 + shape.width_variation * variation[i];
        let lerp = |x: f32, y: f32| match u {
            u if u <= 0.0 => f64::from(x),
            u if u >= 1.0 => f64::from(y),
            u => f64::from(x) + f64::from(y - x) * u,
        };
        let cascade = shape.rule.cascade_weight(level.at(u).1);
        nominal_v[i] = lerp(a.width_m, b.width_m);
        width_v[i] = nominal_v[i] * gain * (1.0 - CASCADE_NARROWING * cascade);
        depth_v[i] = (lerp(a.depth_m, b.depth_m) / gain * (1.0 + CASCADE_DEEPENING * cascade))
            .max(shape.min_depth_m);
    }
    for i in 1..n - 1 {
        let (t0, t1) = (ext[i] - ext[i - 1], ext[i + 1] - ext[i]);
        let length_m = 0.5 * (t0.length() + t1.length()) * radius_m;
        let curvature = if length_m > 0.0 {
            turn_between(ext[i], t0, t1) / length_m
        } else {
            0.0
        };
        bank[i] = (curvature * width_v[i] * BANK_GAIN).clamp(-1.0, 1.0);
        curvature_v[i] = curvature;
    }
    // The bank and curvature at the two ends of the segment come from samples a fixed distance
    // either side of the end, so the neighbouring segments (whose pieces differ in length) agree
    // at the joint.
    for (vertex, centre_u) in [(1usize, 0.0f64), (pieces + 1, 1.0)] {
        let guard_m = (4.0 * nominal_v[vertex]).clamp(20.0, 200.0);
        let du = guard_m / arc_m.max(1.0);
        let probe_us = [centre_u - du, centre_u, centre_u + du];
        let mut probe = [DVec3::ZERO; 3];
        curve_samples(&input, &probe_us, &mut probe, None);
        let (t0, t1) = (probe[1] - probe[0], probe[2] - probe[1]);
        let length_m = 0.5 * (t0.length() + t1.length()) * radius_m;
        let curvature = if length_m > 0.0 {
            turn_between(probe[1], t0, t1) / length_m
        } else {
            0.0
        };
        bank[vertex] = (curvature * width_v[vertex] * BANK_GAIN).clamp(-1.0, 1.0);
        curvature_v[vertex] = curvature;
    }
    bank[0] = bank[1];
    bank[n - 1] = bank[n - 2];
    curvature_v[0] = curvature_v[1];
    curvature_v[n - 1] = curvature_v[n - 2];
    // Past the last real vertex the arrays repeat the ghost so windows near the end stay in range.
    for i in n..MAX_PIECES + 3 {
        ext[i] = ext[n - 1];
        width_v[i] = width_v[n - 1];
        nominal_v[i] = nominal_v[n - 1];
        depth_v[i] = depth_v[n - 1];
        bank[i] = bank[n - 1];
        curvature_v[i] = curvature_v[n - 1];
        final_us[i] = final_us[n - 1];
    }

    let mut lens = [0.0f64; MAX_PIECES + 2];
    for (i, l) in lens.iter_mut().enumerate().take(n - 1) {
        *l = (ext[i + 1] - ext[i]).length();
    }
    for i in n - 1..MAX_PIECES + 2 {
        lens[i] = lens[n - 2];
    }
    let mut vel = [DVec3::ZERO; MAX_PIECES + 3];
    let mut acc = [DVec3::ZERO; MAX_PIECES + 3];
    for i in 1..n - 1 {
        let (l0, l1) = (lens[i - 1].max(1e-300), lens[i].max(1e-300));
        vel[i] = (ext[i + 1] - ext[i - 1]) / (l0 + l1);
        acc[i] = ((ext[i + 1] - ext[i]) / l1 - (ext[i] - ext[i - 1]) / l0) * (2.0 / (l0 + l1));
    }
    vel[0] = vel[1];
    acc[0] = acc[1];
    vel[n - 1] = vel[n - 2];
    acc[n - 1] = acc[n - 2];
    for i in n..MAX_PIECES + 3 {
        vel[i] = vel[n - 1];
        acc[i] = acc[n - 1];
    }
    let mut inv_len_sq = [0.0f64; MAX_PIECES];
    let mut box_lo = [DVec3::ZERO; MAX_PIECES];
    let mut box_hi = [DVec3::ZERO; MAX_PIECES];
    let mut max_bulge = 0.0f64;
    let rad_per_width = 0.5 * (shape.valley_width_factor + BANK_SHARE) / radius_m;
    let band_rad = shape.band_reach_m() / radius_m;
    for k in 0..pieces {
        let (p0, p1) = (ext[k + 1], ext[k + 2]);
        let chord = p1 - p0;
        let l = lens[k + 1];
        let mut bulge = 0.0f64;
        for t in [0.25, 0.5, 0.75] {
            let (q, _, _) = quintic_point(
                [p0, p1],
                [vel[k + 1] * l, vel[k + 2] * l],
                [acc[k + 1] * (l * l), acc[k + 2] * (l * l)],
                t,
            );
            let off = q - (p0 + chord * t);
            bulge = bulge.max(off.length());
        }
        let bulge = 1.3 * bulge;
        max_bulge = max_bulge.max(bulge);
        let len_sq = chord.length_squared();
        inv_len_sq[k] = if len_sq > 0.0 { 1.0 / len_sq } else { 0.0 };
        let pad = DVec3::splat(
            (rad_per_width * width_v[k + 1].max(width_v[k + 2]) + band_rad) * (1.0 + 1e-9)
                + bulge
                + 1e-12,
        );
        box_lo[k] = p0.min(p1) - pad;
        box_hi[k] = p0.max(p1) + pad;
    }
    // The curve's own curvature at the vertices (the mean of the two pieces' end values) can
    // exceed the turn estimate (the Hermite curve bends sharply beside a long piece).
    let mut peak = [0.0f64; MAX_PIECES + 3];
    let mut seen = [0.0f64; MAX_PIECES + 3];
    for k in 0..pieces {
        for (t, vertex) in [(0.0, k), (1.0, k + 1)] {
            let l = lens[k + 1];
            let (_, d1, d2) = quintic_point(
                [dirs[k], dirs[k + 1]],
                [vel[k + 1] * l, vel[k + 2] * l],
                [acc[k + 1] * (l * l), acc[k + 2] * (l * l)],
                t,
            );
            let speed = d1.length();
            let kappa = if speed > 1e-300 {
                d1.cross(d2).length() / (speed * speed * speed) / radius_m
            } else {
                0.0
            };
            peak[vertex + 1] += kappa;
            seen[vertex + 1] += 1.0;
        }
    }
    for i in 1..n - 1 {
        if seen[i] > 0.0 {
            peak[i] /= seen[i];
        }
    }
    for i in 2..n - 2 {
        if i == pieces + 1 {
            continue;
        }
        let sign = if curvature_v[i] < 0.0 { -1.0 } else { 1.0 };
        curvature_v[i] = sign * curvature_v[i].abs().max(peak[i]);
    }
    curvature_v[0] = curvature_v[1];
    curvature_v[n - 1] = curvature_v[n - 2];
    for i in n..MAX_PIECES + 3 {
        curvature_v[i] = curvature_v[n - 1];
    }
    Centreline {
        dirs,
        pieces,
        lens,
        vel,
        acc,
        step: final_us,
        width_m: width_v,
        nominal_m: nominal_v,
        depth_m: depth_v,
        bank,
        curvature: curvature_v,
        level,
        discharge_m3_s: [point_discharge_m3_s(&a), point_discharge_m3_s(&b)],
        phase0,
        phase_span,
        steps_per_phase: shape.wavelength_widths / shape.cascade_step_widths,
        cascade_step_widths: shape.cascade_step_widths,
        fall_count,
        fall_period_m: arc_m / fall_count,
        rule: shape.rule,
        inv_len_sq,
        box_lo,
        box_hi,
        max_bulge,
        chord: [c[1], c[2]],
        inv_chord_sq: {
            let len_sq = (c[2] - c[1]).length_squared();
            if len_sq > 0.0 { 1.0 / len_sq } else { 0.0 }
        },
        falls: falls.map(|lm| (lm, radius_m)),
    }
}

/// A vertex of the water corridor of a river (D52).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RiverVertex {
    /// Metres from the tile origin in body fixed axes; the height is the water surface level
    /// `z_w` of the reach, the same across the corridor.
    pub position_m: [f32; 3],
    /// Surface velocity in metres per second along the tile's east and north axes
    /// ([`RiverTile::axes`]): the downstream direction times the speed at the vertex (zero where
    /// the vertex lies beside the water).
    pub velocity_m_s: [f32; 2],
    /// The reach class, [`ReachClass`] as a `u8`.
    pub class: u8,
    /// Depth of the water under the vertex in metres (the bed's depth below the surface; zero
    /// where the ground stands above the water).
    pub depth_m: f32,
    /// Coarsest level of the octree at which the terrain still carves this reach's valley, for
    /// a base voxel of 1 m (add `log2(base voxel size in metres)` for another base): from a
    /// coarser level the valley is gone from the ground and the water must fade. The channel
    /// itself is carved [`valley_levels_over_channel`] levels finer (M4.8 W).
    pub carve_level: u8,
    /// What the water carries at the section's upstream river point
    /// ([`PlanetAtlas::river_water_mix`]), for the look of the water body (D57).
    pub water_mix: WaterMix,
}

/// The corridors of one region of the planet, with every vertex within `radius_m` of `origin_m`.
#[derive(Debug, Clone, PartialEq)]
pub struct RiverTile {
    /// The tile centre's direction times the planet radius, body fixed metres.
    pub origin_m: DVec3,
    /// Bound on the distance in metres from `origin_m` to every vertex.
    pub radius_m: f64,
    /// Corridor vertices, three per cross section (left, centre, right looking downstream),
    /// indexed by `indices`.
    pub vertices: Vec<RiverVertex>,
    /// Counter clockwise triangles (seen from above), four per corridor piece, fewer where a
    /// bend's inner edge folds back.
    pub indices: Vec<u32>,
}

impl RiverTile {
    /// The tangent axes the vertex velocity refers to: east `normalize(+Y x up)` (towards -Z on
    /// the prime meridian, -Z at the poles) and north `up x east`, `up` the origin's direction.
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

/// Sideways positions of a section's three vertices in half corridor widths from the channel's
/// centre, left (positive) first.
const ACROSS: [f64; 3] = [1.0, 0.0, -1.0];

/// One vertex of a cross section before it is placed in a tile.
#[derive(Debug, Clone, Copy)]
struct SectionVertex {
    position_m: DVec3,
    speed_m_s: f64,
    depth_m: f64,
}

/// One cross section of a corridor: the downstream tangent and three vertices.
#[derive(Debug, Clone, Copy)]
struct Section {
    dir: DVec3,
    tangent: DVec3,
    class: u8,
    carve_level: u8,
    vertices: [SectionVertex; 3],
    /// Index of the river point that starts the section's segment, and that point's water mix.
    point: u32,
    /// Index of the section among its segment's sections ([`segment_sections`]); with `point`
    /// the section's key along its river.
    order: u32,
    water_mix: WaterMix,
}

/// A corridor piece between two consecutive sections of a river, and the tile it falls into.
struct Piece {
    tile: u64,
    river: u32,
    from: Section,
    to: Section,
}

/// Tolerated distance in metres between the corridor's chord and the curve, or the share of the
/// width, whichever is larger.
const CHORD_ERROR_M: f64 = 0.5;
const CHORD_ERROR_WIDTH_SHARE: f64 = 0.08;
/// Longest section spacing in river widths on a reach that is not a cascade (the surface follows
/// the smooth level curve, which changes slowly), and the shortest spacing in metres.
const SECTION_SPACING_WIDTHS: f64 = 6.0;
const SECTION_SPACING_MIN_M: f64 = 6.0;
const SECTION_SPACING_MAX_M: f64 = 400.0;
/// Most sub sections of one piece.
const MAX_SUBDIVISIONS: usize = 48;
/// Most subdivisions of a piece crossing an escarpment fall's arcs and pools (D68).
const FALLS_MAX_SUBDIVISIONS: usize = 512;
/// Share of the radius of curvature the corridor's inner half width stays under, so the inner
/// edge never folds.
const INNER_FOLD_SHARE: f64 = 0.8;
/// Speed bounds in metres per second.
const SPEED_MAX_M_S: f64 = 8.0;

/// Builds the corridors of every river, grouped into tiles of `cells_per_tile` atlas cells per
/// face edge (a piece belongs to the tile holding its upstream section). `seed` is the world
/// seed the meanders derive from, the sampler's. Tiles come in face, row, column order; empty
/// tiles are left out. Positions are computed in f64 and stored relative to the tile origin as
/// f32.
///
/// A corridor lies at the water surface `z_w` of the reach, wider than the channel (to the
/// channel's waterline and a rollover beyond, so a hollow beside the channel floods as a
/// backwater), with three vertices per cross section; the terrain's depth test cuts the shoreline
/// where the ground rises above the surface (D52).
pub fn river_tiles(
    atlas: &PlanetAtlas,
    params: &PlanetParams,
    seed: u64,
    cells_per_tile: u32,
) -> Vec<RiverTile> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    river_tiles_on(atlas, params, seed, cells_per_tile, threads)
}

/// [`river_tiles`] on up to `threads` scoped threads: the rivers' sections and then the tiles are
/// built in parallel, each a function of its river or its pieces alone, and collected in order, so
/// the result does not depend on `threads` (rule 2). One thread took 34 s for the seed 1 planet
/// under load (the corridor curve of D52), the wait before the planet appears.
pub(crate) fn river_tiles_on(
    atlas: &PlanetAtlas,
    params: &PlanetParams,
    seed: u64,
    cells_per_tile: u32,
    threads: usize,
) -> Vec<RiverTile> {
    profiling::scope!("river_tiles");
    let radius_m = params.radius_m();
    let shape = RiverShape::new(seed, params);
    let grid = TileGrid::new(atlas.cells_per_face(), cells_per_tile);
    let falls = FallsIndex::of(atlas);

    let rivers: Vec<usize> = (0..atlas.rivers().len()).collect();
    let sections = par_map(&rivers, threads, |&river_index| {
        let mut sections = river_sections(
            &atlas.rivers()[river_index].points,
            &shape,
            &falls,
            river_index as u32,
        );
        for s in &mut sections {
            s.water_mix = atlas.river_water_mix(river_index, s.point as usize);
        }
        sections
    });
    let mut pieces: Vec<Piece> = Vec::new();
    for (river_index, sections) in sections.iter().enumerate() {
        for pair in sections.windows(2) {
            pieces.push(Piece {
                tile: grid.tile_of(pair[0].dir),
                river: river_index as u32,
                from: pair[0],
                to: pair[1],
            });
        }
    }
    // Stable: pieces of a tile keep their river and downstream order.
    pieces.sort_by_key(|p| p.tile);

    let mut ranges = Vec::new();
    let mut start = 0;
    while start < pieces.len() {
        let tile = pieces[start].tile;
        let end = start + pieces[start..].partition_point(|p| p.tile == tile);
        ranges.push(start..end);
        start = end;
    }
    par_map(&ranges, threads, |range| {
        let tile_pieces = &pieces[range.clone()];
        grid.build(tile_pieces, tile_pieces[0].tile, radius_m)
    })
}

/// `f` over `items` on up to `threads` scoped threads that take items in small batches from a
/// shared counter (the cost per item varies by orders of magnitude), with the results in item
/// order.
fn par_map<T: Sync, U: Send>(items: &[T], threads: usize, f: impl Fn(&T) -> U + Sync) -> Vec<U> {
    const BATCH: usize = 16;
    let threads = threads.clamp(1, items.len().div_ceil(BATCH).max(1));
    if threads == 1 {
        return items.iter().map(f).collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let (f, next) = (&f, &next);
    let mut batches: Vec<(usize, Vec<U>)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(move || {
                    let mut done = Vec::new();
                    loop {
                        let first = next.fetch_add(BATCH, std::sync::atomic::Ordering::Relaxed);
                        if first >= items.len() {
                            return done;
                        }
                        let last = (first + BATCH).min(items.len());
                        done.push((first, items[first..last].iter().map(f).collect()));
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect()
    });
    batches.sort_unstable_by_key(|(first, _)| *first);
    batches
        .into_iter()
        .flat_map(|(_, results)| results)
        .collect()
}

/// Coarsest level (base voxel 1 m) at which a feature `width_m` wide is still carved: the carve
/// keeps a feature from two node spacings (`carve_strength`, spacing
/// `SPACING_MAX_OVER_MEAN * 2^level` m), fully from four. A feature narrower than two spacings
/// of level 0 (2.17 m) is not carved at all and reads level 0.
fn level_carving(width_m: f64) -> u8 {
    let mut level = 0u8;
    while level < 31 && width_m > 2.0 * SPACING_MAX_OVER_MEAN * f64::from(1u32 << (level + 1)) {
        level += 1;
    }
    level
}

/// Width in metres of the valley the carve cuts for a river of atlas width `nominal_width_m` at
/// every node: the floodplain and the band that bridges nothing ([`RiverShape::band_start_m`],
/// the weight of `Profile::weight` in planet.rs). Nodes that bridge taller ground widen the band
/// and carve to coarser levels still.
fn valley_width_m(shape: &RiverShape, nominal_width_m: f64) -> f64 {
    let (flat_m, band0_m) = shape.band_start_m(nominal_width_m);
    2.0 * (flat_m + shape.band_m(band0_m, 0.0))
}

/// Coarsest level (base voxel 1 m) at which the terrain still carves the valley of a river of
/// atlas width `nominal_width_m` (M4.8 W, D52): the corridor's water lives as long as its valley
/// is drawn, over ground too coarse to carve the channel itself (the river pass draws it over
/// that ground, `river.wgsl`). The channel was the measure before M4.8, and the water faded
/// kilometres before its dry valley.
fn carve_level_of(shape: &RiverShape, nominal_width_m: f64) -> u8 {
    level_carving(valley_width_m(shape, nominal_width_m))
}

/// How many levels the valley of a river outlasts its channel in the carve (D52): the ratio of
/// the nominal valley's width to the river's does not depend on the width, so the coarsest level
/// carving the channel is the corridor vertex's [`RiverVertex::carve_level`] less this, or one
/// more; rounded up, so the channel is never taken as carved where it is not.
pub fn valley_levels_over_channel(params: &PlanetParams) -> u8 {
    let shape = RiverShape::new(0, params);
    let ratio = valley_width_m(&shape, 1.0);
    let mut levels = 0u8;
    while levels < 15 && f64::from(1u32 << levels) < ratio {
        levels += 1;
    }
    levels
}

/// Depth averaged speed in metres per second at `x_across` half widths from the channel's centre
/// (0 outside the water): the discharge over the cross section, faster over the thalweg, bounded.
pub(crate) fn speed_at(reach: &ReachProfile, x_across: f64) -> f64 {
    if x_across >= 1.0 {
        return 0.0;
    }
    let mean_depth_m = (2.0 / 3.0 * reach.depth_m).max(0.05);
    let mean = (reach.discharge_m3_s / (reach.width_m * mean_depth_m)).clamp(0.05, SPEED_MAX_M_S);
    (mean * 1.25 * (1.0 - 0.4 * x_across * x_across)).min(SPEED_MAX_M_S)
}

/// The section of a reach at piece coordinate `x` of `line`.
fn section_at(line: &Centreline, x: f64, shape: &RiverShape) -> Section {
    let radius_m = shape.radius_m;
    let (point, first, _) = line.curve(x);
    let dir = point.normalize();
    let tangent = (first - dir * first.dot(dir)).normalize_or(DVec3::ZERO);
    let reach = line.profile_at_piece(x);
    let class = line.class_of(&reach);
    let a = 0.5 * reach.width_m;
    let centre_m = channel_centre_offset_m(a, reach.bank);
    let (cross, _) = shape.cross_section(&reach, centre_m);
    let mut half_m = a + (cross.flat - a).min(a).max(0.0) + centre_m.abs();
    // A sheet falling free has no banks to hide the corridor's margin: it narrows to the channel.
    let sheet = if line.falls().is_some() {
        smoothstep(4.0 * reach.fall)
    } else {
        0.0
    };
    half_m += (a + centre_m.abs() - half_m) * sheet;
    let left = dir.cross(tangent);
    let kappa = reach.curvature_per_m;
    let a_eff = a.max(1e-3);
    let vertices = ACROSS.map(|f| {
        let mut y_m = centre_m + f * half_m;
        // The inner edge of a bend stays inside the radius of curvature.
        if kappa.abs() > 1e-9 && y_m * kappa > 0.0 {
            y_m = y_m.signum() * y_m.abs().min(INNER_FOLD_SHARE / kappa.abs());
        }
        let (section, d) = shape.cross_section(&reach, y_m);
        let bed = section.target(d, 1.0);
        let depth_m = (-bed).max(0.0);
        let x_across = ((y_m - centre_m) / a_eff).abs();
        let mut speed = speed_at(&reach, x_across);
        // Over a fall's lip (and, inside the channel, in its pool) the water runs as fast as the
        // target holds.
        let fast = if x_across < 1.0 {
            reach.free_fall
        } else {
            sheet
        };
        speed += (SPEED_MAX_M_S - speed) * fast;
        let p = (dir + left * (y_m / radius_m)).normalize() * (radius_m + reach.level_m);
        SectionVertex {
            position_m: p,
            speed_m_s: speed,
            depth_m,
        }
    });
    Section {
        dir,
        tangent,
        class: class as u8,
        carve_level: carve_level_of(shape, reach.nominal_width_m),
        vertices,
        point: 0,
        order: 0,
        water_mix: WaterMix::default(),
    }
}

/// The sections of a river: every centreline piece of every segment, subdivided where the curve
/// departs from its chord or the sections would be farther apart than the surface can be
/// trusted to follow `z_w` (a cascade's sills need a spacing of a fraction of a step).
fn river_sections(
    points: &[RiverPoint],
    shape: &RiverShape,
    falls: &FallsIndex,
    river: u32,
) -> Vec<Section> {
    let phases = river_phases(points, shape);
    phases
        .iter()
        .enumerate()
        .take(points.len().saturating_sub(1))
        .flat_map(|(from, &phase)| {
            segment_sections(points, from, phase, shape, falls.get(river, from as u32))
        })
        .collect()
}

/// The sections of the segment from `points[from]` (of meander phase `phase`) that
/// [`river_sections`] lists: for the first segment its upstream end, then the downstream end of
/// every subdivision of every centreline piece. A pure function of the river and `from`, so a
/// tile can be built from the segments near it alone ([`RiverCorridors`]).
fn segment_sections(
    points: &[RiverPoint],
    from: usize,
    phase: f64,
    shape: &RiverShape,
    falls: Option<Landmark>,
) -> Vec<Section> {
    let radius_m = shape.radius_m;
    let mut out: Vec<Section> = Vec::new();
    let line = centreline_with_falls(points, from, phase, shape, falls);
    if from == 0 {
        out.push(section_at(&line, 0.0, shape));
    }
    for k in 0..line.pieces {
        let (start, end) = (line.curve(k as f64).0, line.curve(k as f64 + 1.0).0);
        let length_m = (end - start).length() * radius_m;
        let sag_m = (line.curve(k as f64 + 0.5).0 - 0.5 * (start + end)).length() * radius_m;
        let mid = line.profile_at_piece(k as f64 + 0.5);
        let tolerance_m = CHORD_ERROR_M.max(CHORD_ERROR_WIDTH_SHARE * mid.width_m);
        let by_curve = (sag_m / tolerance_m).sqrt().ceil() as usize;
        let spacing_m = if mid.fall > 0.02 {
            // A fall's riser gets at least three sections.
            (FALL_RISER * line.fall_period_m / 3.0).clamp(1.0, SECTION_SPACING_MAX_M)
        } else if mid.cascade > 0.2 {
            (0.25 * shape.cascade_step_widths * mid.width_m)
                .clamp(SECTION_SPACING_MIN_M, SECTION_SPACING_MAX_M)
        } else {
            (SECTION_SPACING_WIDTHS * mid.width_m)
                .clamp(SECTION_SPACING_MIN_M, SECTION_SPACING_MAX_M)
        };
        // An escarpment fall's arcs and pools get sections a fraction of the arc apart, so the
        // falling sheet follows its curve (D68).
        let fine = line
            .falls()
            .and_then(|lm| falls::section_spacing_m(lm, start, end, radius_m));
        let spacing_m = fine.map_or(spacing_m, |f| spacing_m.min(f));
        let limit = if fine.is_some() {
            FALLS_MAX_SUBDIVISIONS
        } else {
            MAX_SUBDIVISIONS
        };
        let by_length = (length_m / spacing_m).ceil() as usize;
        let n = by_curve.max(by_length).clamp(1, limit);
        for j in 1..=n {
            out.push(section_at(&line, k as f64 + j as f64 / n as f64, shape));
        }
    }
    for (order, s) in out.iter_mut().enumerate() {
        s.point = from as u32;
        s.order = order as u32;
    }
    out
}

/// The tiles of [`river_tiles`]: `per_tile` atlas cells per face edge, numbered face, row and
/// column.
#[derive(Debug, Clone, Copy)]
struct TileGrid {
    cells: u32,
    per_tile: u32,
    tiles_per_edge: u32,
}

impl TileGrid {
    fn new(cells: u32, cells_per_tile: u32) -> Self {
        let per_tile = cells_per_tile.clamp(1, cells);
        Self {
            cells,
            per_tile,
            tiles_per_edge: cells.div_ceil(per_tile),
        }
    }

    fn id(&self, face: u8, ti: u32, tj: u32) -> u64 {
        (u64::from(face) * u64::from(self.tiles_per_edge) + u64::from(tj))
            * u64::from(self.tiles_per_edge)
            + u64::from(ti)
    }

    /// The face and the tile's column and row.
    fn place(&self, tile: u64) -> (u8, u32, u32) {
        let edge = u64::from(self.tiles_per_edge);
        let per_face = edge * edge;
        (
            (tile / per_face) as u8,
            (tile % edge) as u32,
            ((tile % per_face) / edge) as u32,
        )
    }

    /// The tile holding the unit direction `dir`.
    fn tile_of(&self, dir: DVec3) -> u64 {
        let (face, x, y) = locate(dir);
        let index = |g: f64| {
            let c = (grid_u(g, self.cells).floor() as i64).clamp(0, i64::from(self.cells) - 1);
            (c as u32) / self.per_tile
        };
        self.id(face, index(x), index(y))
    }

    /// The cells of tile column or row `t`: `lo..hi`.
    fn cell_range(&self, t: u32) -> (u32, u32) {
        let lo = t * self.per_tile;
        (lo, (lo + self.per_tile).min(self.cells))
    }

    /// The unit direction of the centre of `tile`'s cell range.
    fn centre(&self, tile: u64) -> DVec3 {
        let (face, ti, tj) = self.place(tile);
        let centre_node = |t: u32| {
            let (lo, hi) = self.cell_range(t);
            f64::from(lo + hi) * 0.5
        };
        centre_direction(face, self.cells, centre_node(ti), centre_node(tj))
    }

    /// The tile `tile` of `pieces` (all of them in it, in river and downstream order). A piece
    /// whose upstream section is the previous piece's downstream section shares its vertices.
    fn build(&self, pieces: &[Piece], tile: u64, radius_m: f64) -> RiverTile {
        let up = self.centre(tile);
        build_tile(pieces, up, radius_m)
    }
}

fn build_tile(pieces: &[Piece], up: DVec3, radius_m: f64) -> RiverTile {
    let origin_m = up * radius_m;
    let (east, north) = tangent_axes(up);

    let mut vertices: Vec<RiverVertex> = Vec::with_capacity(6 * pieces.len());
    let mut indices: Vec<u32> = Vec::with_capacity(12 * pieces.len());
    let mut radius_sq = 0.0f64;
    let mut push = |s: &Section, vertices: &mut Vec<RiverVertex>| -> u32 {
        let base = vertices.len() as u32;
        let flow = DVec3::new(s.tangent.dot(east), s.tangent.dot(north), 0.0);
        let flow = flow.normalize_or(DVec3::ZERO);
        for v in &s.vertices {
            let p = v.position_m - origin_m;
            radius_sq = radius_sq.max(p.length_squared());
            vertices.push(RiverVertex {
                position_m: [p.x as f32, p.y as f32, p.z as f32],
                velocity_m_s: [(flow.x * v.speed_m_s) as f32, (flow.y * v.speed_m_s) as f32],
                class: s.class,
                depth_m: v.depth_m as f32,
                carve_level: s.carve_level,
                water_mix: s.water_mix,
            });
        }
        base
    };
    // The river and key of the last piece's downstream section, and its first vertex.
    let mut last: Option<(u32, (u32, u32), u32)> = None;
    for piece in pieces {
        let key = (piece.from.point, piece.from.order);
        let start = match last {
            Some((river, to, base)) if river == piece.river && to == key => base,
            _ => push(&piece.from, &mut vertices),
        };
        let end = push(&piece.to, &mut vertices);
        // Sections hold (left, centre, right); left is +side. The river pass culls back faces
        // (`vx_render::river`), so every triangle must face up: a half piece that is not convex
        // (a short inner edge in a bend) takes its other diagonal, and one whose inner edge
        // folds back over the previous piece (a bend tighter than the section's curvature
        // allows for) keeps only its upward triangle, the rest lying over that piece.
        for side in 0..2 {
            let (a0, b0, a1, b1) = (start + side, start + side + 1, end + side, end + side + 1);
            let up = |t: [u32; 3]| faces_up(origin_m, &vertices, t);
            let diagonals = [[[a0, b0, b1], [a0, b1, a1]], [[a0, b0, a1], [b0, b1, a1]]];
            match diagonals.iter().find(|pair| pair.iter().all(|&t| up(t))) {
                Some(pair) => indices.extend(pair.iter().flatten()),
                None => indices.extend(diagonals[0].iter().filter(|&&t| up(t)).flatten()),
            }
        }
        last = Some((piece.river, (piece.to.point, piece.to.order), end));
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

/// Whether the triangle `t` of `vertices` (relative to `origin_m`, as the GPU reads them) winds
/// counter clockwise seen from above: its normal along the outward radial at its centroid.
fn faces_up(origin_m: DVec3, vertices: &[RiverVertex], t: [u32; 3]) -> bool {
    let [a, b, c] = t.map(|i| DVec3::from_array(vertices[i as usize].position_m.map(f64::from)));
    let up = (origin_m + (a + b + c) / 3.0).normalize_or(DVec3::ZERO);
    (b - a).cross(c - a).dot(up) > 0.0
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

/// A tile of [`RiverCorridors`] before it is built.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorridorTile {
    /// The tile's place in [`river_tiles`]' order (face, row, column).
    pub id: u64,
    /// The origin the built tile will have, body fixed metres.
    pub origin_m: DVec3,
    /// Bound on the distance in metres from `origin_m` to every vertex the tile can hold: the
    /// tile's cells and two more around them, from the lowest to the highest river level, plus a
    /// section spacing and three of the widest channels. Looser than the built tile's radius.
    pub bound_m: f64,
    /// The candidate segments, a range of [`RiverCorridors`]' list.
    segments: (u32, u32),
}

impl CorridorTile {
    /// River segments that may put a piece in the tile.
    pub fn segment_count(&self) -> usize {
        (self.segments.1 - self.segments.0) as usize
    }
}

/// The water corridors of the planet's rivers built one tile at a time (D52): the same tiles as
/// [`river_tiles`] (bit for bit), each from the river segments the sampler's carve lists near
/// its atlas cells, so a game builds the few tiles near the camera instead of every corridor of
/// the planet before the rivers appear (34 s on one thread for the seed 1 planet).
pub struct RiverCorridors {
    sampler: Arc<PlanetSampler>,
    grid: TileGrid,
    tiles: Vec<CorridorTile>,
    /// Every tile's candidate segments, sorted by river and point within a tile.
    segments: Vec<RiverSegment>,
}

impl RiverCorridors {
    /// The tiles of `cells_per_tile` atlas cells per face edge that may hold corridors, for the
    /// rivers of `sampler`'s atlas, meanders and seed. Visits every atlas cell's segment list
    /// once (tens of milliseconds at 600 km); builds nothing.
    pub fn new(sampler: Arc<PlanetSampler>, cells_per_tile: u32) -> Self {
        let atlas = Arc::clone(sampler.atlas());
        let cells = atlas.cells_per_face();
        let grid = TileGrid::new(cells, cells_per_tile);
        let n = cells as i32;
        // A segment is a candidate of every tile whose cells, widened by one cell as the carve
        // gathers them, hold a cell listing it.
        let near_tiles = |c: i32| {
            let lo = ((c - 1).max(0) as u32) / grid.per_tile;
            let hi = ((c + 1).min(n - 1) as u32) / grid.per_tile;
            lo..=hi
        };
        let mut pairs: Vec<(u64, RiverSegment)> = Vec::new();
        for face in 0..6u8 {
            for j in 0..n {
                for i in 0..n {
                    let listed = sampler.rivers_near(face, i, j);
                    if listed.is_empty() {
                        continue;
                    }
                    for tj in near_tiles(j) {
                        for ti in near_tiles(i) {
                            let id = grid.id(face, ti, tj);
                            pairs.extend(listed.iter().map(|&s| (id, s)));
                        }
                    }
                }
            }
        }
        pairs.sort_unstable_by_key(|(id, s)| (*id, s.river, s.from));
        pairs.dedup();

        let radius_m = sampler.radius_m();
        let (low_m, high_m) = atlas.rivers().iter().flat_map(|r| r.points.iter()).fold(
            (0.0f64, 0.0f64),
            |(lo, hi), p| {
                let level = f64::from(p.level_m);
                (lo.min(level), hi.max(level))
            },
        );
        let margin_m =
            SECTION_SPACING_MAX_M + 3.0 * sampler.params().terrain.river_width_cap_m.max(0.0);
        let mut tiles = Vec::new();
        let mut segments = Vec::with_capacity(pairs.len());
        let mut start = 0;
        while start < pairs.len() {
            let id = pairs[start].0;
            let end = start + pairs[start..].partition_point(|(t, _)| *t == id);
            let first = segments.len() as u32;
            segments.extend(pairs[start..end].iter().map(|(_, s)| *s));
            let up = grid.centre(id);
            let origin_m = up * radius_m;
            let (face, ti, tj) = grid.place(id);
            let ((i_lo, i_hi), (j_lo, j_hi)) = (grid.cell_range(ti), grid.cell_range(tj));
            let widen = |lo: u32, hi: u32| (lo.saturating_sub(2), (hi + 2).min(cells));
            let ((i_lo, i_hi), (j_lo, j_hi)) = (widen(i_lo, i_hi), widen(j_lo, j_hi));
            let mut bound_sq = 0.0f64;
            for (i, j) in [(i_lo, j_lo), (i_hi, j_lo), (i_lo, j_hi), (i_hi, j_hi)] {
                let d = node_direction(face, n, i as i32, j as i32);
                for level in [low_m, high_m] {
                    let p = d * (radius_m + level);
                    bound_sq = bound_sq.max((p - origin_m).length_squared());
                }
            }
            tiles.push(CorridorTile {
                id,
                origin_m,
                bound_m: bound_sq.sqrt() + margin_m,
                segments: (first, segments.len() as u32),
            });
            start = end;
        }
        Self {
            sampler,
            grid,
            tiles,
            segments,
        }
    }

    /// The tiles that may hold corridors, in [`river_tiles`]' order. Some build to nothing.
    pub fn tiles(&self) -> &[CorridorTile] {
        &self.tiles
    }

    /// Builds tile `index` of [`RiverCorridors::tiles`]: the tile [`river_tiles`] returns for
    /// the same id, or one without vertices where it has none. Milliseconds per tile: run it as
    /// a job.
    pub fn build(&self, index: usize) -> RiverTile {
        profiling::scope!("river_corridor_tile");
        let tile = &self.tiles[index];
        let candidates = &self.segments[tile.segments.0 as usize..tile.segments.1 as usize];
        let mut pieces: Vec<Piece> = Vec::new();
        // The river, segment and last section of the previous candidate, the upstream end of the
        // next segment's first piece.
        let mut previous: Option<(u32, u32, Section)> = None;
        for segment in candidates {
            let sections = self.sections(segment.river, segment.from);
            let start = if segment.from == 0 {
                None
            } else {
                match previous {
                    Some((river, from, last))
                        if river == segment.river && from + 1 == segment.from =>
                    {
                        Some(last)
                    }
                    _ => self.last_section_before(segment.river, segment.from),
                }
            };
            let chain: Vec<Section> = start.into_iter().chain(sections).collect();
            for pair in chain.windows(2) {
                if self.grid.tile_of(pair[0].dir) == tile.id {
                    pieces.push(Piece {
                        tile: tile.id,
                        river: segment.river,
                        from: pair[0],
                        to: pair[1],
                    });
                }
            }
            previous = chain
                .last()
                .map(|&last| (segment.river, segment.from, last));
        }
        build_tile(&pieces, self.grid.centre(tile.id), self.sampler.radius_m())
    }

    /// The sections of segment `from` of river `river`, with their water mix.
    fn sections(&self, river: u32, from: u32) -> Vec<Section> {
        let atlas = self.sampler.atlas();
        let points = &atlas.rivers()[river as usize].points;
        let phase = self.sampler.river_phase(river, from);
        let mut sections = segment_sections(
            points,
            from as usize,
            phase,
            self.sampler.river_shape(),
            self.sampler.falls_on(river, from),
        );
        for s in &mut sections {
            s.water_mix = atlas.river_water_mix(river as usize, s.point as usize);
        }
        sections
    }

    /// The last section of the nearest segment before `from` of river `river` that has one.
    fn last_section_before(&self, river: u32, from: u32) -> Option<Section> {
        (0..from)
            .rev()
            .find_map(|f| self.sections(river, f).last().copied())
    }
}

#[cfg(test)]
mod par_map_tests {
    use super::par_map;

    #[test]
    fn par_map_keeps_the_order_for_any_thread_count() {
        let items: Vec<u64> = (0..1000).collect();
        let f = |&x: &u64| x.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17);
        let one = par_map(&items, 1, f);
        assert_eq!(one, items.iter().map(f).collect::<Vec<_>>());
        for threads in [2, 7, 64] {
            assert_eq!(par_map(&items, threads, f), one);
        }
        assert!(par_map(&[] as &[u64], 7, f).is_empty());
    }
}

#[cfg(test)]
mod carve_level_tests {
    use super::*;

    /// Share of a feature `width_m` wide kept at `level` (base voxel 1 m), `carve_strength` in
    /// planet.rs.
    fn strength(width_m: f64, level: u8) -> f64 {
        let spacing_m = SPACING_MAX_OVER_MEAN * f64::from(1u32 << level);
        (width_m / (2.0 * spacing_m) - 1.0).clamp(0.0, 1.0)
    }

    /// The water of a river keeps to `32 lod_radius_chunks 2^(carve_level + 1)` metres
    /// (`vx_render::CarveFade`), the first distance the octree may draw voxels of the level after
    /// the carve level. For rivers 4, 10, 63 and 150 m wide that is no nearer than the first
    /// distance at which a level no longer carves the valley (the floodplain and its base band,
    /// the weight of every node on the floodplain), at the defaults and at both ends of the
    /// valley width factor; the channel itself is carved `valley_levels_over_channel` levels
    /// finer, or one finer still. Before M4.8 the water faded with the channel.
    #[test]
    fn water_fades_no_earlier_than_its_valley() {
        let lod_radius_chunks = 4.0;
        let distance_of = |level: u8| 32.0 * lod_radius_chunks * f64::from(1u32 << level);
        let range = vx_core::TerrainParams::VALLEY_WIDTH_FACTOR_RANGE;
        for factor in [*range.start(), 8.0, *range.end()] {
            let mut params = PlanetParams::default();
            params.terrain.valley_width_factor = factor;
            let shape = RiverShape::new(1, &params);
            let over = valley_levels_over_channel(&params);
            for width in [4.0, 10.0, 63.0, 150.0] {
                let level = carve_level_of(&shape, width);
                assert!(level <= 15, "the vertex holds 4 bits: {level}");
                let valley = valley_width_m(&shape, width);
                let stops = (0..32u8)
                    .find(|&l| strength(valley, l) <= 0.0)
                    .expect("a level that no longer carves");
                let keep_m = distance_of(level + 1);
                println!(
                    "factor {factor}, width {width} m: valley {valley:.0} m, carve level {level}, \
                     carve stops at level {stops} ({:.0} m), water kept to {keep_m:.0} m",
                    distance_of(stops)
                );
                assert!(strength(valley, level) > 0.0, "carved at its level");
                assert!(
                    keep_m >= distance_of(stops),
                    "{width} m: faded before its valley"
                );
                let channel = level_carving(width);
                assert!(
                    level >= channel && channel + over >= level && channel + over <= level + 1,
                    "{width} m: channel level {channel}, valley {level}, {over} levels apart"
                );
            }
        }
    }
}
