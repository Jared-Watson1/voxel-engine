//! Curve and profile helpers of the river function (D52, D53): cubic Hermite and monotone
//! interpolation along the centreline, the monotone water level curve, the C1 cross section and
//! the reach class rule. Polynomial and square root arithmetic only (the determinism scan of the
//! crate bans transcendental calls).

use glam::DVec3;

use crate::hydro::ReachClass;

/// Hermite basis `(h00, h10, h01, h11)` at `t` in 0 to 1.
#[inline(always)]
pub(crate) fn hermite_basis(t: f64) -> [f64; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        2.0 * t3 - 3.0 * t2 + 1.0,
        t3 - 2.0 * t2 + t,
        -2.0 * t3 + 3.0 * t2,
        t3 - t2,
    ]
}

/// First derivative of [`hermite_basis`].
#[inline(always)]
pub(crate) fn hermite_d1(t: f64) -> [f64; 4] {
    let t2 = t * t;
    [
        6.0 * t2 - 6.0 * t,
        3.0 * t2 - 4.0 * t + 1.0,
        -6.0 * t2 + 6.0 * t,
        3.0 * t2 - 2.0 * t,
    ]
}

/// Catmull-Rom interpolation of four values at `t` in 0 to 1 between the middle two, the knots
/// `l` = (before, between, after) apart (chord lengths): the tangent per unit length is continuous
/// across the knots whatever the lengths, so a value varies without a kink in space where the
/// pieces change length.
#[inline(always)]
pub(crate) fn catmull_rom(v: &[f64; 4], l: &[f64; 3], t: f64) -> f64 {
    let h = hermite_basis(t);
    let m0 = (v[2] - v[0]) * l[1] / (l[0] + l[1]).max(1e-300);
    let m1 = (v[3] - v[1]) * l[1] / (l[1] + l[2]).max(1e-300);
    h[0] * v[1] + h[1] * m0 + h[2] * v[2] + h[3] * m1
}

/// Monotone cubic (Fritsch and Carlson, harmonic mean of the per length secants) through four
/// values at `t` between the middle two, knots `l` apart: C1 in length across the knots and
/// monotone where the values are.
#[inline(always)]
pub(crate) fn monotone_cubic(v: &[f64; 4], l: &[f64; 3], t: f64) -> f64 {
    let harmonic = |a: f64, b: f64| {
        if a * b > 0.0 {
            2.0 * a * b / (a + b)
        } else {
            0.0
        }
    };
    let secant = |i: usize| (v[i + 1] - v[i]) / l[i].max(1e-300);
    let d1 = harmonic(secant(0), secant(1)) * l[1];
    let d2 = harmonic(secant(1), secant(2)) * l[1];
    let h = hermite_basis(t);
    h[0] * v[1] + h[1] * d1 + h[2] * v[2] + h[3] * d2
}

/// Quintic Hermite point of a piece with end points `p0`, `p1`, first derivatives `v0`, `v1` and
/// second derivatives `a0`, `a1` (all per unit of `t`) at `t` in 0 to 1: the point, the first and
/// the second derivative with respect to `t`. Pieces sharing the vertex data are C2 at the join.
#[inline(always)]
pub(crate) fn quintic_point(
    ends: [DVec3; 2],
    first: [DVec3; 2],
    second: [DVec3; 2],
    t: f64,
) -> (DVec3, DVec3, DVec3) {
    let (t2, t3) = (t * t, t * t * t);
    let (t4, t5) = (t3 * t, t3 * t2);
    let h = [
        1.0 - 10.0 * t3 + 15.0 * t4 - 6.0 * t5,
        t - 6.0 * t3 + 8.0 * t4 - 3.0 * t5,
        0.5 * t2 - 1.5 * t3 + 1.5 * t4 - 0.5 * t5,
        10.0 * t3 - 15.0 * t4 + 6.0 * t5,
        -4.0 * t3 + 7.0 * t4 - 3.0 * t5,
        0.5 * t3 - t4 + 0.5 * t5,
    ];
    let d1 = [
        -30.0 * t2 + 60.0 * t3 - 30.0 * t4,
        1.0 - 18.0 * t2 + 32.0 * t3 - 15.0 * t4,
        t - 4.5 * t2 + 6.0 * t3 - 2.5 * t4,
        30.0 * t2 - 60.0 * t3 + 30.0 * t4,
        -12.0 * t2 + 28.0 * t3 - 15.0 * t4,
        1.5 * t2 - 4.0 * t3 + 2.5 * t4,
    ];
    let d2 = [
        -60.0 * t + 180.0 * t2 - 120.0 * t3,
        -36.0 * t + 96.0 * t2 - 60.0 * t3,
        1.0 - 9.0 * t + 18.0 * t2 - 10.0 * t3,
        60.0 * t - 180.0 * t2 + 120.0 * t3,
        -24.0 * t + 84.0 * t2 - 60.0 * t3,
        3.0 * t - 12.0 * t2 + 10.0 * t3,
    ];
    let mix = |w: &[f64; 6]| {
        ends[0] * w[0]
            + first[0] * w[1]
            + second[0] * w[2]
            + ends[1] * w[3]
            + first[1] * w[4]
            + second[1] * w[5]
    };
    (mix(&h), mix(&d1), mix(&d2))
}

/// Cubic smoothstep on 0 to 1.
#[inline(always)]
pub(crate) fn smoothstep(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// The water surface of one segment as a function of the spline parameter `u` in 0 to 1: a
/// monotone cubic Hermite through the two atlas levels, tangents the harmonic means of the
/// neighbouring secant slopes per metre (so the slope is continuous across segment joints and the
/// level never rises downstream, D52).
#[derive(Debug, Clone, Copy)]
pub(crate) struct LevelCurve {
    pub(crate) level_a: f64,
    pub(crate) level_b: f64,
    /// Tangents per unit `u`, in metres (negative downstream).
    pub(crate) tangent_a: f64,
    pub(crate) tangent_b: f64,
    /// Length of the segment in metres (the chord between its atlas points).
    pub(crate) length_m: f64,
}

impl LevelCurve {
    /// The curve of the segment `i` to `i + 1` of a river's `(level, chord length to the next)`
    /// atlas points. `lengths[i]` is the chord from point `i` to `i + 1`.
    pub(crate) fn new(levels: [Option<f64>; 4], lengths: [f64; 3]) -> Self {
        let (la, lb) = (levels[1].unwrap_or(0.0), levels[2].unwrap_or(0.0));
        let len = lengths[1].max(1e-9);
        let drop_per_m = |hi: f64, lo: f64, l: f64| ((hi - lo) / l.max(1e-9)).max(0.0);
        let own = drop_per_m(la, lb, len);
        let before = levels[0].map(|l0| drop_per_m(l0, la, lengths[0]));
        let after = levels[3].map(|l3| drop_per_m(lb, l3, lengths[2]));
        let mean = |x: f64, y: f64| {
            if x * y > 0.0 {
                2.0 * x * y / (x + y)
            } else {
                0.0
            }
        };
        let slope_a = before.map_or(own, |b| mean(b, own));
        let slope_b = after.map_or(own, |a| mean(own, a));
        Self {
            level_a: la,
            level_b: lb,
            tangent_a: -slope_a * len,
            tangent_b: -slope_b * len,
            length_m: len,
        }
    }

    /// Level and its slope per metre downstream (positive when falling) at `u`.
    #[inline(always)]
    pub(crate) fn at(&self, u: f64) -> (f64, f64) {
        let u = u.clamp(0.0, 1.0);
        let b = hermite_basis(u);
        let d = hermite_d1(u);
        let z = b[0] * self.level_a
            + b[1] * self.tangent_a
            + b[2] * self.level_b
            + b[3] * self.tangent_b;
        let dz = d[0] * self.level_a
            + d[1] * self.tangent_a
            + d[2] * self.level_b
            + d[3] * self.tangent_b;
        (z, (-dz / self.length_m).max(0.0))
    }

    /// The steepest slope per metre [`LevelCurve::at`] gives over the segment: the derivative
    /// of the cubic is a quadratic in `u`, so its extreme lies at an end or at the vertex.
    pub(crate) fn max_slope(&self) -> f64 {
        let (la, lb, ta, tb) = (self.level_a, self.level_b, self.tangent_a, self.tangent_b);
        let a = 6.0 * (la - lb) + 3.0 * (ta + tb);
        let b = -6.0 * (la - lb) - 4.0 * ta - 2.0 * tb;
        let dz = |t: f64| (a * t + b) * t + ta;
        let mut lowest = dz(0.0).min(dz(1.0));
        if a > 0.0 {
            let t = -b / (2.0 * a);
            if (0.0..=1.0).contains(&t) {
                lowest = lowest.min(dz(t));
            }
        }
        (-lowest / self.length_m).max(0.0)
    }
}

/// `x` to the integer power `n` by repeated multiplication (no `powi`, which the determinism
/// scan bans).
pub(crate) fn pow_int(x: f64, n: u32) -> f64 {
    let mut out = 1.0;
    for _ in 0..n {
        out *= x;
    }
    out
}

/// Thresholds of the reach class rule (D53).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ClassRule {
    pub(crate) cascade_slope: f64,
    pub(crate) riffle_slope: f64,
    pub(crate) braid_coefficient: f64,
    pub(crate) braid_min_width_m: f64,
    /// Slope at which every step of a cascade is a waterfall (D52); over `cascade_slope`.
    pub(crate) waterfall_slope: f64,
}

impl ClassRule {
    /// The class of a reach of valley slope `slope` (drop per metre), discharge `q_m3_s` and
    /// atlas width `width_m`: a cascade from the cascade slope; riffle and pool from the riffle
    /// slope; below it braided when `slope > c Q^-0.44`, tested as `slope^25 Q^11 > c^25` (0.44 =
    /// 11 / 25) so no power with a fractional exponent is needed, on a river at least
    /// `braid_min_width_m` wide (the gravel bed the rule holds for); meandering otherwise.
    /// Braiding is tested under the riffle slope so a steep cobble reach is a riffle and pool
    /// sequence rather than braided.
    pub(crate) fn class(&self, slope: f64, q_m3_s: f64, width_m: f64) -> ReachClass {
        if slope >= self.cascade_slope {
            ReachClass::Cascade
        } else if slope >= self.riffle_slope {
            ReachClass::RifflePool
        } else if q_m3_s > 0.0
            && width_m >= self.braid_min_width_m
            && pow_int(slope, 25) * pow_int(q_m3_s, 11) > pow_int(self.braid_coefficient, 25)
        {
            ReachClass::Braided
        } else {
            ReachClass::Meandering
        }
    }

    /// Share in 0 to 1 of the cascade character at `slope`, rising smoothly from the riffle slope
    /// to the cascade slope: the shape parameters blend with it so no step appears where the
    /// class changes along a river.
    pub(crate) fn cascade_weight(&self, slope: f64) -> f64 {
        smoothstep((slope - self.riffle_slope) / (self.cascade_slope - self.riffle_slope))
    }

    /// Share in 0 to 1 of the waterfall character at `slope`, rising smoothly from the cascade
    /// slope (where the cascade weight is already 1) to the waterfall slope.
    pub(crate) fn fall_weight(&self, slope: f64) -> f64 {
        smoothstep((slope - self.cascade_slope) / (self.waterfall_slope - self.cascade_slope))
    }
}

/// The cross section of a reach: the rise of the ground target above the water level at distance
/// `d_m` from the channel centre, built by integrating a slope profile so it is C1 everywhere:
/// the bed parabola of depth `depth_m` inside the half width `a`, then a rollover from the bank
/// slope `2 depth / a` to the floodplain slope over `rollover`, the floodplain slope to the flat
/// edge `flat`, a smooth ramp over `ramp` to the valley side slope, which holds to the valley
/// edge `b`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CrossSection {
    pub(crate) a: f64,
    pub(crate) depth_m: f64,
    pub(crate) flat: f64,
    pub(crate) b: f64,
    pub(crate) floodplain_slope: f64,
    pub(crate) side_slope: f64,
}

impl CrossSection {
    /// Height of the ground target relative to the water level at distance `d_m` (not below the
    /// bed): negative in the channel, rising beyond.
    pub(crate) fn target(&self, d_m: f64, channel_strength: f64) -> f64 {
        let (a, flat) = (self.a, self.flat);
        if d_m <= a {
            let x = d_m / a;
            return self.depth_m * (x * x - 1.0) * channel_strength;
        }
        let (s_f, s_v) = (self.floodplain_slope, self.side_slope);
        let s_b = (2.0 * self.depth_m / a).max(s_f);
        let roll = (flat - a).min(a).max(1e-9);
        let e = d_m - a;
        let mut rise;
        if e <= roll {
            let q = e / roll;
            let one_minus = 1.0 - q;
            rise = s_f * e + (s_b - s_f) * roll * (1.0 - one_minus * one_minus * one_minus) / 3.0;
        } else {
            rise = s_f * roll + (s_b - s_f) * roll / 3.0 + s_f * (e - roll);
        }
        if d_m > flat {
            let ramp = (0.5 * (self.b - flat)).max(1e-9);
            let r = (d_m - flat) / ramp;
            let integral = if r <= 1.0 {
                r * r * r - 0.5 * r * r * r * r
            } else {
                0.5 + (r - 1.0)
            };
            rise += (s_v - s_f) * ramp * integral;
        }
        rise
    }

    /// Height the ground below it is raised to beside the channel: the water level plus the
    /// target's rise limited to a freeboard, so the bank stands above the water (no coplanar
    /// water and ground).
    pub(crate) fn fill(&self, d_m: f64, channel_strength: f64, freeboard_m: f64) -> f64 {
        if d_m <= self.a {
            self.target(d_m, channel_strength)
        } else {
            self.target(d_m, channel_strength).min(freeboard_m)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cross_section_is_c1_everywhere() {
        for (depth, a, factor) in [(5.0f64, 30.0f64, 8.0f64), (0.5, 1.5, 8.0), (6.0, 30.0, 2.0)] {
            let b = factor * a;
            let flat = (a + 0.3 * (b - a)).min(b);
            let cs = CrossSection {
                a,
                depth_m: depth,
                flat,
                b,
                floodplain_slope: 0.01,
                side_slope: 0.35,
            };
            let h = 1e-3;
            let mut prev: Option<f64> = None;
            let mut d = 0.01;
            while d < b {
                let slope = (cs.target(d + h, 1.0) - cs.target(d - h, 1.0)) / (2.0 * h);
                if let Some(p) = prev {
                    assert!(
                        (slope - p).abs() < 0.02 * (1.0 + p.abs()),
                        "d {d} {p} {slope}"
                    );
                }
                prev = Some(slope);
                d += 0.01 * a;
            }
        }
    }

    #[test]
    fn the_level_curve_is_monotone_and_pinned() {
        let c = LevelCurve::new(
            [Some(120.0), Some(100.0), Some(60.0), Some(59.0)],
            [900.0, 1800.0, 1500.0],
        );
        let mut last = f64::MAX;
        for k in 0..=200 {
            let (z, s) = c.at(f64::from(k) / 200.0);
            assert!(z <= last + 1e-9 && s >= 0.0);
            last = z;
        }
        assert!((c.at(0.0).0 - 100.0).abs() < 1e-9 && (c.at(1.0).0 - 60.0).abs() < 1e-9);
    }

    /// `max_slope` is the largest slope `at` gives, for curves whose steepest point lies at
    /// either end or inside the segment.
    #[test]
    fn the_steepest_slope_is_found_exactly() {
        for levels in [
            [Some(120.0), Some(100.0), Some(60.0), Some(59.0)],
            [Some(101.0), Some(100.0), Some(60.0), Some(20.0)],
            [None, Some(100.0), Some(99.0), None],
            [Some(300.0), Some(100.0), Some(99.0), Some(98.0)],
        ] {
            let c = LevelCurve::new(levels, [900.0, 1800.0, 1500.0]);
            let sampled = (0..=10_000)
                .map(|k| c.at(f64::from(k) / 10_000.0).1)
                .fold(0.0f64, f64::max);
            let exact = c.max_slope();
            assert!(
                exact >= sampled - 1e-12 && exact < sampled + 1e-6,
                "{levels:?}: {exact} against {sampled}"
            );
        }
    }

    #[test]
    fn the_class_rule_orders_by_slope() {
        let rule = ClassRule {
            cascade_slope: 0.04,
            riffle_slope: 0.02,
            braid_coefficient: 0.0125,
            braid_min_width_m: 20.0,
            waterfall_slope: 0.08,
        };
        assert_eq!(rule.class(0.1, 1.0, 4.0), ReachClass::Cascade);
        assert_eq!(rule.class(0.0005, 0.5, 3.0), ReachClass::Meandering);
        assert_eq!(rule.class(0.025, 0.01, 1.0), ReachClass::RifflePool);
        assert_eq!(rule.class(0.01, 100.0, 40.0), ReachClass::Braided);
        // 0.0125 * 4^-0.44 = 0.00679
        assert_eq!(rule.class(0.0069, 4.0, 20.0), ReachClass::Braided);
        assert_eq!(rule.class(0.0066, 4.0, 20.0), ReachClass::Meandering);
        // Over the braiding slope but narrower than the gravel plain needs: a meander.
        assert_eq!(rule.class(0.01, 100.0, 19.0), ReachClass::Meandering);
    }
}
