//! The local air as the renderer draws it (D60): the state of `vx_core::air` turned into the
//! frame's extra haze, height fog, cloud layer and grading, each faded out with the height above
//! the ground so that orbit shows the planet's own air.

use glam::{DVec3, Vec3};
use vx_core::{Air, AirParams, AtmosphereParams};

/// Base periods of the cloud pattern per `AirParams::cloud_scale_m`: the large shapes repeat after
/// 40 of them (120 km at the defaults).
const CLOUD_PERIOD_SCALES: f64 = 40.0;
/// The cloud layer stays under this share of the atmosphere's height, so a small planet's clouds
/// lie in its thin air.
const CLOUD_TOP_FRACTION: f64 = 0.25;
/// Most scale heights by which the haze at high ground is raised to keep its visibility there: a
/// plateau has the haze of the plain, a summit looks down on it.
const HAZE_LIFT_MAX: f64 = 1.4;
/// Heights above the bottom of the fog between which the camera leaves it behind: from high above,
/// the fog of the valley under the camera must not fill every valley to the horizon.
const FOG_LEAVE_M: [f64; 2] = [1000.0, 4000.0];

/// The air of a frame; the default draws the planet's own atmosphere alone.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AirView {
    /// Extinction per metre added to the planet's aerosols at the mean radius.
    pub haze_per_m: f64,
    /// Extinction per metre of the height fog at its bottom, 0 without fog.
    pub fog_per_m: f64,
    /// Altitude of the bottom of the fog above the mean radius.
    pub fog_base_m: f64,
    /// Height over which the fog thins by a factor e.
    pub fog_height_m: f64,
    /// Share of the sky the clouds cover, 0 to 1.
    pub cloud_cover: f64,
    /// How closed the cloud deck is, 0 to 1 (`Air::overcast`).
    pub overcast: f64,
    /// Altitude of the cloud layer above the mean radius.
    pub cloud_altitude_m: f64,
    /// Whether the layer and its shadows are drawn; false keeps the overcast light alone.
    pub cloud_layer: bool,
    /// Share of the direct light a thick cloud blocks.
    pub cloud_shadow: f64,
    /// Camera position in the cloud pattern, in periods, wrapped to 0 to 1.
    pub cloud_origin: Vec3,
    /// Cosine and sine of the turn of the pattern about the planet's axis (the wind).
    pub cloud_turn: [f32; 2],
    /// Pattern periods per metre at the cloud layer.
    pub cloud_periods_per_m: f32,
    /// Per channel gains of the white balance.
    pub white_balance: [f64; 3],
    /// Stops added to the exposure.
    pub exposure_bias_ev: f64,
}

impl Default for AirView {
    fn default() -> Self {
        Self {
            haze_per_m: 0.0,
            fog_per_m: 0.0,
            fog_base_m: 0.0,
            fog_height_m: 40.0,
            cloud_cover: 0.0,
            overcast: 0.0,
            cloud_altitude_m: 1000.0,
            cloud_layer: false,
            cloud_shadow: 0.0,
            cloud_origin: Vec3::ZERO,
            cloud_turn: [1.0, 0.0],
            cloud_periods_per_m: 1.0e-5,
            white_balance: [1.0; 3],
            exposure_bias_ev: 0.0,
        }
    }
}

/// Where and when the air is seen from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AirPlace<'a> {
    /// Camera position relative to the planet centre, body fixed.
    pub camera_m: DVec3,
    /// Height of the camera above the ground beneath it.
    pub height_above_ground_m: f64,
    /// Mean radius of the planet.
    pub radius_m: f64,
    /// The planet's atmosphere.
    pub atmosphere: &'a AtmosphereParams,
    /// Simulation time, which drives the wind.
    pub time_s: f64,
    /// World seed, which places the clouds (D5).
    pub seed: u64,
}

impl AirView {
    /// The view of `air` from `place`.
    pub fn new(air: &Air, params: &AirParams, place: &AirPlace) -> Self {
        let local = params.local_share(place.height_above_ground_m);
        let altitude = place.camera_m.length() - place.radius_m;
        let atmosphere_m = place.atmosphere.height_fraction * place.radius_m;
        let mie_height = place.atmosphere.mie_scale_height_fraction * atmosphere_m;
        let ground = altitude - place.height_above_ground_m;
        let lift = (ground / mie_height).clamp(0.0, HAZE_LIFT_MAX).exp();
        let leave = {
            let t =
                (altitude - air.fog_base_m - FOG_LEAVE_M[0]) / (FOG_LEAVE_M[1] - FOG_LEAVE_M[0]);
            let t = t.clamp(0.0, 1.0);
            1.0 - t * t * (3.0 - 2.0 * t)
        };
        let cloud_altitude_m = air.cloud_base_m.min(CLOUD_TOP_FRACTION * atmosphere_m);
        // The pattern lives on the sphere of the mean radius; the layer's own radius only scales
        // it, so a rising layer keeps its clouds.
        let turn = (params.cloud_wind_m_s * place.time_s / place.radius_m)
            .rem_euclid(std::f64::consts::TAU);
        let periods_per_m = place.radius_m
            / (place.radius_m + cloud_altitude_m)
            / (CLOUD_PERIOD_SCALES * params.cloud_scale_m);
        let (s, c) = turn.sin_cos();
        let p = place.camera_m * periods_per_m;
        let turned = DVec3::new(c * p.x - s * p.z, p.y, s * p.x + c * p.z);
        let origin = turned + seed_offset(place.seed);
        Self {
            haze_per_m: air.haze_per_m(params) * lift * local,
            fog_per_m: air.fog_density_per_m(params) * local * leave,
            fog_base_m: air.fog_base_m,
            fog_height_m: params.fog_height_m,
            cloud_cover: air.cloud_cover * local,
            overcast: air.overcast() * local,
            cloud_altitude_m,
            cloud_layer: params.cloud_layer,
            cloud_shadow: params.cloud_shadow,
            cloud_origin: (origin - origin.floor()).as_vec3(),
            cloud_turn: [c as f32, s as f32],
            cloud_periods_per_m: periods_per_m as f32,
            white_balance: air.white_balance().map(|g| 1.0 + (g - 1.0) * local),
            exposure_bias_ev: air.exposure_bias_ev * local,
        }
    }
}

/// Offset of the cloud pattern in periods for a world seed (SplitMix64 per axis).
fn seed_offset(seed: u64) -> DVec3 {
    let axis = |k: u64| {
        let mut z = seed.wrapping_add(k.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    DVec3::new(axis(1), axis(2), axis(3))
}

#[cfg(test)]
mod tests {
    use super::*;
    use vx_core::{AirSite, PlanetParams, Weather};

    const SITE: AirSite = AirSite {
        temperature_c: 6.0,
        moisture: 0.7,
        precipitation_m: 1.1,
        ground_m: 120.0,
        drainage_height_m: 0.0,
        water: 1.0,
        solar_time: 0.25,
    };

    fn view(weather: Weather, height_m: f64, time_s: f64, seed: u64) -> AirView {
        let (planet, params) = (PlanetParams::default(), AirParams::default());
        let air = Air::forced(weather, &SITE, &params);
        AirView::new(
            &air,
            &params,
            &AirPlace {
                camera_m: DVec3::X * (planet.radius_m() + SITE.ground_m + height_m),
                height_above_ground_m: height_m,
                radius_m: planet.radius_m(),
                atmosphere: &planet.atmosphere,
                time_s,
                seed,
            },
        )
    }

    /// Clear air draws the frame of before D60, and so does any weather seen from orbit.
    #[test]
    fn clear_air_and_orbit_add_nothing() {
        let same = |v: AirView| {
            assert_eq!((v.haze_per_m, v.fog_per_m, v.cloud_cover), (0.0, 0.0, 0.0));
            assert_eq!((v.overcast, v.exposure_bias_ev), (0.0, 0.0));
            assert_eq!(v.white_balance, [1.0; 3]);
        };
        same(view(Weather::Clear, 2.0, 0.0, 1));
        for weather in Weather::ALL {
            same(view(weather, 100_000.0, 0.0, 1));
        }
        same(AirView::default());
    }

    #[test]
    fn the_haze_keeps_its_visibility_on_high_ground() {
        let v = view(Weather::Haze, 2.0, 0.0, 1);
        let mie_height = 720.0;
        let at_ground = v.haze_per_m * (-SITE.ground_m / mie_height).exp();
        let want = vx_core::air::extinction_per_m(10.0) - vx_core::air::extinction_per_m(40.0);
        assert!(
            (at_ground / want - 1.0).abs() < 1.0e-3,
            "{at_ground} {want}"
        );
    }

    #[test]
    fn the_fog_stays_in_its_valley() {
        assert!(view(Weather::Fog, 2.0, 0.0, 1).fog_per_m > 9.0e-3);
        assert_eq!(view(Weather::Fog, 5000.0, 0.0, 1).fog_per_m, 0.0);
    }

    /// The clouds are a function of the seed and the simulation time (D5) and drift at the wind
    /// speed; the pattern never jumps when its coordinates wrap.
    #[test]
    fn the_clouds_are_seeded_and_drift_with_the_wind() {
        let a = view(Weather::Overcast, 2.0, 1000.0, 1);
        assert_eq!(a, view(Weather::Overcast, 2.0, 1000.0, 1));
        assert_ne!(
            a.cloud_origin,
            view(Weather::Overcast, 2.0, 1000.0, 2).cloud_origin
        );
        let mut last = a.cloud_origin;
        for i in 1..=2000 {
            let v = view(Weather::Overcast, 2.0, 1000.0 + 10.0 * f64::from(i), 1);
            let step = v.cloud_origin - last;
            let step = step - step.round();
            // 10 s of a 12 m/s wind over a period of 120 km.
            assert!((step.length() - 1.0e-3).abs() < 1.0e-5, "{step} at {i}");
            assert!(v.cloud_origin.min_element() >= 0.0 && v.cloud_origin.max_element() <= 1.0);
            last = v.cloud_origin;
        }
    }

    #[test]
    fn a_small_planet_keeps_its_clouds_in_its_air() {
        let params = AirParams::default();
        let planet = PlanetParams {
            radius_km: 10.0,
            ..Default::default()
        };
        let air = Air::forced(Weather::Overcast, &SITE, &params);
        let v = AirView::new(
            &air,
            &params,
            &AirPlace {
                camera_m: DVec3::X * planet.radius_m(),
                height_above_ground_m: 2.0,
                radius_m: planet.radius_m(),
                atmosphere: &planet.atmosphere,
                time_s: 0.0,
                seed: 1,
            },
        );
        assert_eq!(v.cloud_altitude_m, 250.0);
    }
}
