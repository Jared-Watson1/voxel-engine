//! The path that a ship above the air falls along when its engines stop (D92, D94).

use std::f64::consts::TAU;

use glam::DVec3;
use vx_engine::ship::physics::Globe;

use super::instruments::OrbitReading;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Round {
    /// The lowest point still to come, over the planet's radius.
    pub lowest_m: f64,
    /// For a path that comes round without meeting the air.
    pub orbit: Option<OrbitReading>,
}

/// Whether a place is so high that a body there falls freely.
pub fn is_free(globe: &Globe, centre_m: DVec3) -> bool {
    centre_m.length() >= globe.radius_m + globe.free_m
}

/// How far a velocity in the frame that turns with the planet is off that of a round orbit at its
/// height.
pub fn off_round_m_s(globe: &Globe, centre_m: DVec3, velocity_m_s: DVec3) -> f64 {
    let up = centre_m.normalize_or(DVec3::Y);
    let v = velocity_m_s + globe.spin_rad_s.cross(centre_m);
    let round_m_s = (globe.mu_m3_s2 / centre_m.length()).sqrt();
    let level = v - up * v.dot(up);
    v.distance(level.normalize_or_zero() * round_m_s)
}

/// The path from a place and a velocity in the frame that turns with the planet. `None` lower than
/// a body falls freely.
pub fn round(globe: &Globe, centre_m: DVec3, velocity_m_s: DVec3) -> Option<Round> {
    if !is_free(globe, centre_m) {
        return None;
    }
    let r = centre_m.length();
    let mu = globe.mu_m3_s2;
    // Relative to the stars.
    let v = velocity_m_s + globe.spin_rad_s.cross(centre_m);
    let energy = 0.5 * v.length_squared() - mu / r;
    let swept_sq = centre_m.cross(v).length_squared();
    let eccentricity = (1.0 + 2.0 * energy * swept_sq / (mu * mu)).max(0.0).sqrt();
    let lowest = swept_sq / (mu * (1.0 + eccentricity));
    if energy >= 0.0 {
        // Away for good, past the lowest point if it climbs.
        let lowest = if v.dot(centre_m) > 0.0 { r } else { lowest };
        return Some(Round {
            lowest_m: lowest - globe.radius_m,
            orbit: None,
        });
    }
    let half_axis_m = -mu / (2.0 * energy);
    let lowest_m = lowest - globe.radius_m;
    Some(Round {
        lowest_m,
        orbit: (lowest_m >= globe.free_m).then(|| OrbitReading {
            height_m: half_axis_m - globe.radius_m,
            period_s: TAU * (half_axis_m * half_axis_m * half_axis_m / mu).sqrt(),
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const R: f64 = 3.0e5;
    const GLOBE: Globe = Globe {
        radius_m: R,
        mu_m3_s2: 9.81 * R * R,
        spin_rad_s: DVec3::new(0.0, TAU / 3600.0, 0.0),
        clear_m: 0.0,
        free_m: 25_000.0,
    };

    /// The path of a ship over the equator that goes at `v` relative to the stars.
    fn path(height_m: f64, v: DVec3) -> Option<Round> {
        let at = DVec3::X * (R + height_m);
        round(&GLOBE, at, v - GLOBE.spin_rad_s.cross(at))
    }

    fn circular_m_s(height_m: f64) -> f64 {
        (GLOBE.mu_m3_s2 / (R + height_m)).sqrt()
    }

    #[test]
    fn a_round_orbit_has_its_height_and_period_either_way_round() {
        let v = circular_m_s(4.0e4);
        for way in [DVec3::Z, DVec3::NEG_Z, DVec3::Y] {
            let round = path(4.0e4, way * v).unwrap();
            let orbit = round.orbit.unwrap();
            assert!((round.lowest_m - 4.0e4).abs() < 1.0);
            assert!((orbit.height_m - 4.0e4).abs() < 1.0);
            assert!((orbit.period_s - TAU * 3.4e5 / v).abs() < 0.01);
            let at = DVec3::X * (R + 4.0e4);
            let off = |v: DVec3| off_round_m_s(&GLOBE, at, v - GLOBE.spin_rad_s.cross(at));
            assert!(off(way * v) < 1.0e-6);
            assert!((off(way * (v - 3.0) + DVec3::X * 4.0) - 5.0).abs() < 1.0e-6);
        }
    }

    #[test]
    fn a_ship_that_stands_over_the_equator_has_the_period_of_the_planet() {
        let r = (GLOBE.mu_m3_s2 / GLOBE.spin_rad_s.length_squared()).cbrt();
        let orbit = round(&GLOBE, DVec3::X * r, DVec3::ZERO).unwrap().orbit;
        assert!((orbit.unwrap().period_s - 3600.0).abs() < 1.0e-6);
    }

    #[test]
    fn a_path_that_is_no_orbit_has_its_lowest_point_alone() {
        let v = circular_m_s(4.0e4);
        // The highest point of a path that touches the radius.
        let (high, low) = (R + 4.0e4, R);
        let touches = (2.0 * GLOBE.mu_m3_s2 * low / (high * (high + low))).sqrt();
        let round = path(4.0e4, DVec3::Z * touches).unwrap();
        assert!(round.lowest_m.abs() < 1.0 && round.orbit.is_none());
        assert!(path(4.0e4, DVec3::Z * 100.0).unwrap().lowest_m < -2.0e5);
        let falls = path(4.0e4, DVec3::ZERO).unwrap();
        assert!((falls.lowest_m + R).abs() < 1.0);
        let leaves = path(4.0e4, DVec3::new(2.0 * v, 0.0, v)).unwrap();
        assert!((leaves.lowest_m - 4.0e4).abs() < 1.0 && leaves.orbit.is_none());
        assert_eq!(path(2.4e4, DVec3::Z * v), None);
    }
}
