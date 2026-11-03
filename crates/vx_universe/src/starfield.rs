//! The seeded star catalogue (D43): stars fixed in the system axes, so they turn with the
//! planet's rotation in the sky.
//!
//! The catalogue is a pure function of its arguments and uses arithmetic only (no
//! transcendental function, no hash map, no dependence on the thread count; engineering rule 2):
//! directions by rejection sampling in a cube, magnitudes from a piecewise linear inverse of the
//! count law (counts grow about 3.2 times per magnitude), a seeded galactic plane raising the
//! density, temperatures from a table.
//!
//! Interface commit: [`catalogue`] is a stub (todo, workstream N) that returns no stars.

use glam::DVec3;

/// One star of the catalogue.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Star {
    /// Unit direction towards the star in system axes.
    pub direction: DVec3,
    /// Apparent visual magnitude seen from the system.
    pub magnitude: f64,
    /// Effective temperature, for the colour ([`crate::photometry::star_rgb`]).
    pub temperature_k: f64,
}

/// Up to `count` stars no fainter than `magnitude_limit` for `seed`, the same on every machine
/// and run.
///
/// Interface commit: a stub (todo, workstream N) that returns an empty catalogue.
pub fn catalogue(seed: u64, count: usize, magnitude_limit: f64) -> Vec<Star> {
    let _ = (seed, count, magnitude_limit);
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_catalogue_is_the_same_on_every_call() {
        assert_eq!(catalogue(1, 6000, 6.5), catalogue(1, 6000, 6.5));
    }

    #[test]
    #[ignore = "needs the catalogue of workstream N (D43)"]
    fn the_catalogue_holds_unit_directions_within_the_limit() {
        let stars = catalogue(1, 6000, 6.5);
        assert_eq!(stars.len(), 6000);
        for star in &stars {
            assert!((star.direction.length() - 1.0).abs() < 1.0e-12);
            assert!(star.magnitude <= 6.5);
            assert!(star.temperature_k > 1000.0);
        }
    }
}
