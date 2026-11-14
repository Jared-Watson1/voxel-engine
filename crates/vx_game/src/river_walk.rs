//! `--river-walk` (M4.6): the walk test along the bank of a river, downstream, so a measurement
//! and its screenshots meet the corridor water, the carved channel and the bank materials of the
//! river function (D52, D53, D57).
//!
//! The start is the atlas river point nearest the requested direction that has room downstream,
//! moved onto the left bank. Each steering update follows the atlas points downstream and pulls
//! the walker back towards a fixed distance from the centreline using the river function's own
//! distance across (`PlanetSampler::river_at`), so the walk follows the meanders of the function
//! rather than the chords between atlas points.

use glam::DVec3;
use vx_worldgen::{PlanetAtlas, PlanetSampler};

/// Narrowest river the walk starts beside, metres.
const MIN_WIDTH_M: f32 = 6.0;
/// Atlas points the river must still have downstream of the start.
const MIN_POINTS_AHEAD: usize = 6;
/// Distance from the water's edge to the walked line, metres.
const BANK_OFFSET_M: f64 = 6.0;
/// Weight of the across error, per metre, against the downstream direction in the heading.
const ACROSS_GAIN_PER_M: f64 = 0.08;
/// Largest share of the heading the across correction may take.
const ACROSS_CORRECTION_MAX: f64 = 1.5;
/// A point counts as passed once the walker is this far along its segment.
const PASS_FRACTION: f64 = 0.98;

/// The state of a river walk: the river, the next atlas point downstream and the signed target
/// distance across the centreline (positive to the left looking downstream).
#[derive(Debug, Clone, PartialEq)]
pub struct RiverWalk {
    river: usize,
    next: usize,
    target_across_m: f64,
    /// Samples where the river function answered, and the sum of their distance from the
    /// target line, for the BENCH line.
    pub samples: u32,
    pub across_error_sum_m: f64,
    /// Samples taken outside the river function's reach (steered by the atlas points alone).
    pub outside_samples: u32,
    /// Atlas points passed since the start.
    pub points_passed: u32,
}

impl RiverWalk {
    /// The walk beside the river nearest `dir` and the direction to stand at on its left bank,
    /// or `None` on a planet without a river wide and long enough.
    pub fn start(atlas: &PlanetAtlas, dir: DVec3, radius_m: f64) -> Option<(Self, DVec3)> {
        let mut best: Option<(f64, usize, usize)> = None;
        for (r, river) in atlas.rivers().iter().enumerate() {
            let points = &river.points;
            let room = points.len().saturating_sub(MIN_POINTS_AHEAD);
            for (i, point) in points.iter().enumerate().take(room) {
                if point.width_m < MIN_WIDTH_M {
                    continue;
                }
                let d = (point.dir - dir).length_squared();
                if best.is_none_or(|b| d < b.0) {
                    best = Some((d, r, i));
                }
            }
        }
        let (_, river, index) = best?;
        let points = &atlas.rivers()[river].points;
        let here = points[index].dir;
        let downstream = tangent(here, points[index + 1].dir - here);
        let left = here.cross(downstream).normalize_or_zero();
        let target_across_m = 0.5 * f64::from(points[index].width_m) + BANK_OFFSET_M;
        let bank = (here + left * (target_across_m / radius_m)).normalize();
        let walk = Self {
            river,
            next: index + 1,
            target_across_m,
            samples: 0,
            across_error_sum_m: 0.0,
            outside_samples: 0,
            points_passed: 0,
        };
        Some((walk, bank))
    }

    /// The heading for a walker whose feet are at the unit direction `feet`, along the surface
    /// downstream, or `None` once the river has ended.
    pub fn steer(&mut self, sampler: &PlanetSampler, feet: DVec3) -> Option<DVec3> {
        let points = &sampler.atlas().rivers()[self.river].points;
        while self.next + 1 < points.len() {
            let from = points[self.next - 1].dir;
            let to = points[self.next].dir;
            let segment = tangent(from, to - from);
            let along = (feet - from).dot(segment);
            let length = (to - from).dot(segment);
            if length > 0.0 && along < PASS_FRACTION * length {
                break;
            }
            self.next += 1;
            self.points_passed += 1;
        }
        if self.next + 1 >= points.len() {
            return None;
        }
        let from = points[self.next - 1].dir;
        let downstream = tangent(feet, points[self.next].dir - from);
        let left = feet.cross(downstream).normalize_or_zero();
        let across_m = match sampler.river_at(feet) {
            Some(sample) => {
                self.samples += 1;
                self.across_error_sum_m += (sample.across_m - self.target_across_m).abs();
                sample.across_m
            }
            None => {
                self.outside_samples += 1;
                (feet - from).dot(left) * sampler.radius_m()
            }
        };
        let correction = (ACROSS_GAIN_PER_M * (self.target_across_m - across_m))
            .clamp(-ACROSS_CORRECTION_MAX, ACROSS_CORRECTION_MAX);
        Some((downstream + left * correction).normalize_or(downstream))
    }

    /// Mean distance of the walker from the target line where the river function answered.
    pub fn across_error_mean_m(&self) -> f64 {
        self.across_error_sum_m / f64::from(self.samples.max(1))
    }
}

/// `v` projected onto the tangent plane at the unit direction `at` and normalised.
fn tangent(at: DVec3, v: DVec3) -> DVec3 {
    (v - at * v.dot(at)).normalize_or_zero()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tangent_lies_in_the_plane_and_left_is_left() {
        let at = DVec3::Y;
        let t = tangent(at, DVec3::new(1.0, 0.3, 0.0));
        assert!(t.dot(at).abs() < 1.0e-12);
        assert!((t.length() - 1.0).abs() < 1.0e-12);
        // Up +Y, downstream +X: the left hand side looking downstream is -Z.
        let left = at.cross(t);
        assert!((left - DVec3::NEG_Z).length() < 1.0e-12);
    }
}
