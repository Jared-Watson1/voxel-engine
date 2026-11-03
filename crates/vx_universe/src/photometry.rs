//! Photometry of the star and the moon (D43, D44) in the renderer's units: an illuminance is a
//! fraction of the star's illuminance at the planet above the atmosphere, and a colour is linear
//! RGB at 680, 550 and 440 nm (the channels of `AtmosphereParams`) with unit luminance.

use std::f64::consts::PI;

use crate::{MoonConfig, StarConfig, SystemSnapshot};

/// Effective temperature of the Sun (IAU 2015 nominal), where [`star_rgb`] is white.
pub const SOLAR_TEMPERATURE_K: f64 = 5772.0;
/// Stefan-Boltzmann constant, W/(m^2 K^4).
const STEFAN_BOLTZMANN_W_M2_K4: f64 = 5.670_374_419e-8;
/// Second radiation constant `h c / k`, m K.
const PLANCK_C2_M_K: f64 = 1.438_776_877e-2;
/// Wavelengths of the red, green and blue channels.
const CHANNEL_WAVELENGTHS_M: [f64; 3] = [680.0e-9, 550.0e-9, 440.0e-9];
/// Rec. 709 luminance weights of linear RGB.
const LUMINANCE_WEIGHTS: [f64; 3] = [0.2126, 0.7152, 0.0722];
/// Temperatures [`star_rgb`] accepts; outside it the colour is that of the nearest end.
const RGB_TEMPERATURE_RANGE_K: (f64, f64) = (1000.0, 100_000.0);

/// The moon's illuminance at the planet as a fraction of the star's, and its phase angle in
/// radians (0 full, pi new), seen from the planet centre; `(0, 0)` without a moon.
///
/// A Lambert sphere: geometric albedo `2/3` of the configured Bond albedo (0.08 at the default
/// 0.12, D41), so the full moon gives `p (R / d)^2` times the star's illuminance at the moon over
/// that at the planet, and the phase law `(sin a + (pi - a) cos a) / pi`.
pub fn moon_illuminance(snapshot: &SystemSnapshot, moon: &MoonConfig) -> (f64, f64) {
    let Some((centre_m, _)) = snapshot.moon else {
        return (0.0, 0.0);
    };
    let distance_m = centre_m.length();
    if distance_m <= 0.0 {
        return (0.0, 0.0);
    }
    let to_sun = snapshot.sun_direction * snapshot.sun_distance_m - centre_m;
    let to_planet = -centre_m;
    let phase = to_sun
        .cross(to_planet)
        .length()
        .atan2(to_sun.dot(to_planet));
    let geometric_albedo = 2.0 / 3.0 * moon.albedo;
    let size = moon.radius_km * 1000.0 / distance_m;
    let star_at_moon = snapshot.sun_distance_m / to_sun.length();
    let phase_law = (phase.sin() + (PI - phase) * phase.cos()) / PI;
    (
        star_at_moon * star_at_moon * geometric_albedo * size * size * phase_law,
        phase,
    )
}

/// Effective temperature of the star from its luminosity and radius (Stefan-Boltzmann):
/// 5,771 K for the default star (the Sun's 696,000 km against the nominal 695,700 km).
pub fn star_temperature_k(star: &StarConfig) -> f64 {
    let radius_m = star.radius_km * 1000.0;
    let flux = star.luminosity_w / (4.0 * PI * radius_m * radius_m * STEFAN_BOLTZMANN_W_M2_K4);
    flux.sqrt().sqrt()
}

/// Colour of a black body at `temperature_k`: the Planck radiance at the three channel
/// wavelengths over that of the Sun's [`SOLAR_TEMPERATURE_K`], scaled to unit luminance, so the
/// Sun is white and the brightness stays with the illuminance (D44).
pub fn star_rgb(temperature_k: f64) -> [f64; 3] {
    let (lo, hi) = RGB_TEMPERATURE_RANGE_K;
    let t = if temperature_k.is_finite() {
        temperature_k.clamp(lo, hi)
    } else {
        SOLAR_TEMPERATURE_K
    };
    let ratio = CHANNEL_WAVELENGTHS_M.map(|wavelength| {
        let x = |kelvin: f64| PLANCK_C2_M_K / (wavelength * kelvin);
        x(SOLAR_TEMPERATURE_K).exp_m1() / x(t).exp_m1()
    });
    let luminance: f64 = ratio
        .iter()
        .zip(LUMINANCE_WEIGHTS)
        .map(|(c, weight)| c * weight)
        .sum();
    ratio.map(|c| c / luminance)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{DQuat, DVec3};

    const SUN_DISTANCE_M: f64 = 1.495_978_707e11;

    fn snapshot(moon_m: DVec3) -> SystemSnapshot {
        SystemSnapshot {
            time_s: 0.0,
            sun_direction: DVec3::X,
            sun_distance_m: SUN_DISTANCE_M,
            sun_irradiance_w_m2: 1361.0,
            sun_angular_radius_rad: 0.004_65,
            moon: Some((moon_m, 100_000.0)),
            planet_rotation: DQuat::IDENTITY,
            planet_position_m: DVec3::ZERO,
            planet_velocity_m_s: DVec3::ZERO,
        }
    }

    #[test]
    fn the_full_moon_gives_the_geometric_albedo_times_its_solid_angle() {
        let moon = MoonConfig::default();
        let d = moon.orbit.semi_major_axis_km * 1000.0;
        let (full, phase) = moon_illuminance(&snapshot(DVec3::NEG_X * d), &moon);
        let p = 2.0 / 3.0 * moon.albedo;
        let expected = p * (moon.radius_km * 1000.0 / d).powi(2);
        assert!(phase.abs() < 1.0e-9);
        assert!((full / expected - 1.0).abs() < 0.01, "{full} vs {expected}");
        assert!((full - 2.2e-5).abs() < 0.1e-5, "D41's 2.2e-5: {full}");
        let (quarter, phase) = moon_illuminance(&snapshot(DVec3::Z * d), &moon);
        assert!((phase - PI / 2.0).abs() < 1.0e-4);
        assert!((quarter / full - 1.0 / PI).abs() < 1.0e-3);
        let (new, phase) = moon_illuminance(&snapshot(DVec3::X * d), &moon);
        assert!((phase - PI).abs() < 1.0e-9);
        assert!(new.abs() < 1.0e-12);
    }

    #[test]
    fn the_default_star_is_the_sun_and_white() {
        let t = star_temperature_k(&StarConfig::default());
        assert!((t / SOLAR_TEMPERATURE_K - 1.0).abs() < 0.001, "{t}");
        for c in star_rgb(SOLAR_TEMPERATURE_K) {
            assert!((c - 1.0).abs() < 0.01);
        }
        for c in star_rgb(t) {
            assert!((c - 1.0).abs() < 0.01);
        }
    }

    #[test]
    fn cool_stars_are_red_and_hot_stars_blue_at_unit_luminance() {
        let red = star_rgb(3000.0);
        let blue = star_rgb(20_000.0);
        assert!(red[0] > red[1] && red[1] > red[2], "{red:?}");
        assert!(blue[2] > blue[1] && blue[1] > blue[0], "{blue:?}");
        for rgb in [
            red,
            blue,
            star_rgb(1.0),
            star_rgb(1.0e9),
            star_rgb(f64::NAN),
        ] {
            let luminance: f64 = rgb.iter().zip(LUMINANCE_WEIGHTS).map(|(c, w)| c * w).sum();
            assert!((luminance - 1.0).abs() < 1.0e-12, "{rgb:?}");
        }
    }
}
