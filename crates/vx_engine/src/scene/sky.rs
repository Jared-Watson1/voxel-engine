//! The star system on rails (D24) as the game uses it: the simulation clock with time warp, the
//! sun and the moon in the planet's body fixed axes for the renderer, local solar time, the star
//! catalogue for the renderer and the dominant light of the night (D43).

use glam::{DMat3, DVec3, Vec3};
use vx_core::LightingParams;
use vx_render::{MoonLight, NightView, ShadowLight, StarRecord, SunLight};
use vx_universe::{SimClock, StarSystem, SystemConfig, SystemSnapshot, photometry, starfield};

/// Irradiance that the renderer's sun illuminance of 1.0 stands for: the Sun at 1 AU, W/m^2.
const REFERENCE_IRRADIANCE_W_M2: f64 = 1361.0;
/// Warp steps for the time keys: real time up to a day per 36 s at the 1 h design default day.
pub const WARP_STEPS: [f64; 7] = [0.0, 1.0, 10.0, 60.0, 300.0, 1000.0, 10_000.0];

/// Sun elevation at the camera above which the sun alone drives the shadows and the sky LUTs
/// (D43: the end of nautical twilight).
pub const SUN_DOMINANT_ABOVE_DEG: f64 = -12.0;
/// Sun elevation at the camera below which the moon alone does (D43: the end of astronomical
/// twilight).
pub const MOON_DOMINANT_BELOW_DEG: f64 = -18.0;
/// A shadow light further below the camera's horizon than this lights nothing near the camera
/// (a peak 5 km up on the 600 km planet sees 7.4 degrees past the horizon), so no shadow is cast.
pub const SHADOW_LIGHT_FLOOR_DEG: f64 = -10.0;

/// Which light drives the shadow cascades and the sky LUTs at the camera (D43): the sun alone
/// above [`SUN_DOMINANT_ABOVE_DEG`] of elevation, the moon's LUT set added to the sun's below,
/// its weight rising to 1 by [`MOON_DOMINANT_BELOW_DEG`]. The elevations are read by the tests
/// only.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DominantLight {
    /// Elevation of the sun's centre above the camera's horizon (the plane normal to the radial
    /// up), radians.
    pub sun_elevation_rad: f64,
    /// Elevation of the moon's centre seen from the camera, `None` without a moon.
    pub moon_elevation_rad: Option<f64>,
    /// Weight of the LUTs built for the moon, added to the sun's (D43 as amended): 0 for the
    /// sun alone, 1 for the sun plus all of the moon, a smoothstep in the sun's elevation across
    /// the band; always 0 without a moon (the twilight pair's `MoonLight::light_blend`).
    pub moon_weight: f32,
    /// The light the cascades are fitted to: the sun while `moon_weight` is under a half, the
    /// moon after; `None` when that light is below [`SHADOW_LIGHT_FLOOR_DEG`] or dark (a new
    /// moon), when nothing near the camera is lit by it.
    pub shadow: Option<ShadowLight>,
}

pub struct Sky {
    clock: SimClock,
    system: StarSystem,
    snapshot: SystemSnapshot,
    warp_index: usize,
}

impl Sky {
    pub(crate) fn new(config: SystemConfig) -> Self {
        let clock = SimClock::new(config.start_time_s);
        let system = StarSystem::new(config);
        let snapshot = system.snapshot(clock.time_s());
        Self {
            clock,
            system,
            snapshot,
            warp_index: 1,
        }
    }

    pub(crate) fn config(&self) -> &SystemConfig {
        self.system.config()
    }

    /// The unit direction to the star, body fixed.
    pub fn sun_direction(&self) -> DVec3 {
        self.snapshot.sun_direction
    }

    pub(crate) fn snapshot(&self) -> &SystemSnapshot {
        &self.snapshot
    }

    pub(crate) fn time_s(&self) -> f64 {
        self.clock.time_s()
    }

    pub fn warp(&self) -> f64 {
        self.clock.warp()
    }

    /// Steps the warp up (`+1`) or down (`-1`) through `WARP_STEPS`; the first step pauses.
    pub fn step_warp(&mut self, delta: i32) {
        let last = WARP_STEPS.len() as i32 - 1;
        self.warp_index = (self.warp_index as i32 + delta).clamp(0, last) as usize;
        self.clock.set_warp(WARP_STEPS[self.warp_index]);
    }

    /// Jumps the clock to `time_s` seconds since the epoch.
    pub(crate) fn set_time_s(&mut self, time_s: f64) {
        self.clock.set_time_s(time_s);
        self.snapshot = self.system.snapshot(time_s);
    }

    /// Sets an arbitrary warp (for automation); the warp keys then step from the nearest step.
    pub(crate) fn set_warp(&mut self, warp: f64) {
        self.clock.set_warp(warp);
        self.warp_index = WARP_STEPS
            .iter()
            .enumerate()
            .min_by(|a, b| (a.1 - warp).abs().total_cmp(&(b.1 - warp).abs()))
            .map_or(1, |(i, _)| i);
    }

    pub(crate) fn advance(&mut self, real_dt_s: f64) {
        self.clock.advance(real_dt_s);
        self.snapshot = self.system.snapshot(self.clock.time_s());
    }

    /// Jumps the clock so the local solar time at body fixed `position` is `time_of_day` (0 is
    /// midnight, 0.25 sunrise at the equinox, 0.5 noon), searching forward within one day.
    pub fn set_local_time(&mut self, position: DVec3, time_of_day: f64) {
        let period = self.config().planet.params.rotation_period_s.abs();
        let start = self.clock.time_s();
        let steps = 720;
        let mut best = (f64::INFINITY, start);
        for i in 0..steps {
            let t = start + period * f64::from(i) / f64::from(steps);
            let snapshot = self.system.snapshot(t);
            let d = wrap_half(local_solar_time(&snapshot, position) - time_of_day).abs();
            if d < best.0 {
                best = (d, t);
            }
        }
        self.clock.set_time_s(best.1);
        self.snapshot = self.system.snapshot(best.1);
    }

    /// The star's illuminance at the planet relative to the renderer's unit, the Sun at 1 AU.
    fn sun_relative(&self) -> f64 {
        self.snapshot.sun_irradiance_w_m2 / REFERENCE_IRRADIANCE_W_M2
    }

    /// The sun for the renderer, coloured by the star's temperature (D44): the black body colour
    /// at unit luminance, white for the Sun, times the illuminance at the planet. The LUT terms
    /// and the terrain's sun term both scale by this per channel illuminance.
    pub(crate) fn sun_light(&self) -> SunLight {
        let s = &self.snapshot;
        let colour = photometry::star_rgb(photometry::star_temperature_k(&self.config().star));
        SunLight {
            direction: s.sun_direction.as_vec3(),
            illuminance: Vec3::from(colour.map(|c| c as f32)) * self.sun_relative() as f32,
            angular_radius_rad: s.sun_angular_radius_rad as f32,
        }
    }

    /// The moon relative to the camera at body fixed `camera_m`, with its illuminance by phase
    /// and the dominant light's moon weight as the twilight LUT pair's blend (D43).
    pub(crate) fn moon_light(&self, camera_m: DVec3) -> Option<MoonLight> {
        let moon = self.moon_light_unblended(camera_m)?;
        Some(MoonLight {
            light_blend: self.dominant_light(camera_m).moon_weight,
            ..moon
        })
    }

    /// [`Sky::moon_light`] with the sun's LUTs alone (a blend of 0), which the dominant light
    /// is computed from.
    fn moon_light_unblended(&self, camera_m: DVec3) -> Option<MoonLight> {
        let (centre, radius_m) = self.snapshot.moon?;
        let moon = self.config().moon;
        let albedo = moon.map_or(0.12, |m| m.albedo);
        let (fraction, phase_angle_rad) = moon.map_or((0.0, 0.0), |m| {
            photometry::moon_illuminance(&self.snapshot, &m)
        });
        Some(MoonLight {
            centre_m: (centre - camera_m).as_vec3(),
            radius_m: radius_m as f32,
            albedo: albedo as f32,
            // Sunlight reflected by a grey moon: the sun's colour (D44) at the phase's fraction.
            illuminance: self.sun_light().illuminance * fraction as f32,
            phase_angle_rad: phase_angle_rad as f32,
            light_blend: 0.0,
        })
    }

    /// The rotation that carries the stars (fixed in system axes) into the planet's body fixed
    /// axes at this time (D43), formed in f64.
    pub(crate) fn night_view(&self) -> NightView {
        NightView {
            celestial_to_body: DMat3::from_quat(self.snapshot.planet_rotation.inverse()).as_mat3(),
        }
    }

    pub fn local_time(&self, position: DVec3) -> f64 {
        local_solar_time(&self.snapshot, position)
    }

    /// The dominant light at body fixed `camera_m` (D43), for the shadow cascades and the
    /// twilight LUT pair's blend.
    pub(crate) fn dominant_light(&self, camera_m: DVec3) -> DominantLight {
        let sun = self.sun_light();
        let moon = self.moon_light_unblended(camera_m).map(|m| {
            let to_moon = self.snapshot.moon.map_or(DVec3::Y, |(c, _)| c - camera_m);
            (to_moon.normalize_or(DVec3::Y), m.illuminance)
        });
        dominant_light(
            camera_m.normalize_or(DVec3::Y),
            (self.snapshot.sun_direction, sun.illuminance),
            moon,
        )
    }
}

/// The dominant light for a camera whose radial up is unit `up`, the sun's unit direction and
/// illuminance, and the moon's unit direction from the camera and illuminance if there is one.
fn dominant_light(up: DVec3, sun: (DVec3, Vec3), moon: Option<(DVec3, Vec3)>) -> DominantLight {
    let elevation = |d: DVec3| d.dot(up).clamp(-1.0, 1.0).asin();
    let sun_elevation_rad = elevation(sun.0);
    let moon_elevation_rad = moon.map(|(d, _)| elevation(d));
    let moon_weight = if moon.is_some() {
        let (above, below) = (
            SUN_DOMINANT_ABOVE_DEG.to_radians(),
            MOON_DOMINANT_BELOW_DEG.to_radians(),
        );
        let t = ((above - sun_elevation_rad) / (above - below)).clamp(0.0, 1.0);
        (t * t * (3.0 - 2.0 * t)) as f32
    } else {
        0.0
    };
    let (direction, illuminance, light_elevation) = match moon {
        Some((d, e)) if moon_weight >= 0.5 => (d, e, elevation(d)),
        _ => (sun.0, sun.1, sun_elevation_rad),
    };
    let lit =
        light_elevation >= SHADOW_LIGHT_FLOOR_DEG.to_radians() && illuminance.max_element() > 0.0;
    DominantLight {
        sun_elevation_rad,
        moon_elevation_rad,
        moon_weight,
        shadow: lit.then(|| ShadowLight {
            direction: direction.as_vec3(),
            illuminance,
        }),
    }
}

/// The seeded star catalogue for [`vx_render::PreparedStarCatalogue`] (D43):
/// `lighting.star_count` stars to `lighting.star_magnitude_limit` in system axes, each with its
/// illuminance in the renderer's unit (the Sun at 1 AU) by Pogson's law and its black body colour
/// at unit luminance (D44). A few milliseconds; the startup thread runs it.
pub fn star_records(seed: u64, lighting: &LightingParams) -> Vec<StarRecord> {
    starfield::catalogue(
        seed,
        lighting.star_count as usize,
        lighting.star_magnitude_limit,
    )
    .into_iter()
    .map(|star| StarRecord {
        direction: star.direction.as_vec3().to_array(),
        illuminance: starfield::illuminance(star.magnitude) as f32,
        rgb: photometry::star_rgb(star.temperature_k).map(|c| c as f32),
    })
    .collect()
}

/// Local solar time at body fixed `position` as a fraction of a day (0 midnight, 0.5 noon): the
/// angle about the rotation axis (+Y) from the antisolar meridian, in the sense the surface turns
/// (positive spin about +Y carries a point towards the sun in the morning).
pub fn local_solar_time(snapshot: &SystemSnapshot, position: DVec3) -> f64 {
    let sun = snapshot.sun_direction;
    let s = DVec3::new(sun.x, 0.0, sun.z);
    let p = DVec3::new(position.x, 0.0, position.z);
    if s.length_squared() < 1.0e-18 || p.length_squared() < 1.0e-18 {
        return 0.5;
    }
    // Angle from the point to the sun about +Y, positive when the sun lies ahead in the spin.
    let ahead = p.cross(s).y.atan2(p.dot(s));
    (0.5 - ahead / std::f64::consts::TAU).rem_euclid(1.0)
}

fn wrap_half(x: f64) -> f64 {
    (x + 0.5).rem_euclid(1.0) - 0.5
}

/// Formats a fraction of a day as hours and minutes.
pub fn clock_text(time_of_day: f64) -> String {
    let minutes = (time_of_day.rem_euclid(1.0) * 1440.0).round() as u32 % 1440;
    format!("{:02}:{:02}", minutes / 60, minutes % 60)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DQuat;

    fn snapshot_with_sun(sun: DVec3) -> SystemSnapshot {
        SystemSnapshot {
            time_s: 0.0,
            sun_direction: sun.normalize(),
            sun_distance_m: 1.5e11,
            sun_irradiance_w_m2: 1361.0,
            sun_angular_radius_rad: 0.00465,
            moon: None,
            planet_rotation: DQuat::IDENTITY,
            planet_position_m: DVec3::ZERO,
            planet_velocity_m_s: DVec3::ZERO,
        }
    }

    #[test]
    fn noon_midnight_and_the_morning_side() {
        let s = snapshot_with_sun(DVec3::X);
        assert!((local_solar_time(&s, DVec3::X * 10.0) - 0.5).abs() < 1.0e-12);
        assert!((local_solar_time(&s, DVec3::NEG_X * 10.0) - 0.0).abs() < 1.0e-12);
        // Spin about +Y carries +Z towards +X (a rotation by +90 degrees about Y maps Z to X),
        // so +Z sees the sun rise: morning.
        let rot = DQuat::from_rotation_y(std::f64::consts::FRAC_PI_2);
        assert!((rot * DVec3::Z - DVec3::X).length() < 1.0e-12);
        assert!((local_solar_time(&s, DVec3::Z * 10.0) - 0.25).abs() < 1.0e-12);
        assert!((local_solar_time(&s, DVec3::NEG_Z * 10.0) - 0.75).abs() < 1.0e-12);
    }

    #[test]
    fn the_night_view_undoes_the_planet_rotation_and_the_moon_is_dim() {
        let mut sky = Sky::new(SystemConfig::default());
        sky.set_time_s(1234.5);
        let body = DVec3::new(0.3, 0.8, -0.5).normalize();
        let system = sky.snapshot().planet_rotation * body;
        let back = sky.night_view().celestial_to_body * system.as_vec3();
        assert!((back - body.as_vec3()).length() < 1.0e-5, "{back}");
        let moon = sky
            .moon_light(DVec3::ZERO)
            .expect("the default system has a moon");
        assert!(moon.illuminance.x >= 0.0 && moon.illuminance.x < 1.0e-4);
        assert!((0.0..=std::f32::consts::PI).contains(&moon.phase_angle_rad));
    }

    fn degrees_up(elevation_deg: f64) -> DVec3 {
        let e = elevation_deg.to_radians();
        DVec3::new(e.cos(), e.sin(), 0.0)
    }

    #[test]
    fn the_dominant_light_follows_the_sun_through_twilight() {
        let sun_e = Vec3::ONE;
        let moon_e = Vec3::splat(2.0e-5);
        let up = DVec3::Y;
        let moon_up = Some((degrees_up(40.0), moon_e));
        // Day and civil twilight: the sun alone.
        for sun_deg in [60.0, 0.5, -11.9] {
            let light = dominant_light(up, (degrees_up(sun_deg), sun_e), moon_up);
            assert_eq!(light.moon_weight, 0.0, "{sun_deg}");
            assert!((light.sun_elevation_rad.to_degrees() - sun_deg).abs() < 1.0e-9);
            // Below the shadow floor the sun lights nothing near the camera.
            let casts = sun_deg >= SHADOW_LIGHT_FLOOR_DEG;
            assert_eq!(light.shadow.map(|s| s.illuminance), casts.then_some(sun_e));
        }
        // The band: the moon's weight half way at -15 degrees, the shadow light switching there.
        let mid = dominant_light(up, (degrees_up(-15.0), sun_e), moon_up);
        assert!(
            (mid.moon_weight - 0.5).abs() < 1.0e-6,
            "{}",
            mid.moon_weight
        );
        assert_eq!(mid.shadow.map(|s| s.illuminance), Some(moon_e));
        let early = dominant_light(up, (degrees_up(-13.0), sun_e), moon_up);
        assert!(early.moon_weight > 0.0 && early.moon_weight < 0.5);
        // The sun 13 degrees down lights nothing near the camera: no shadow.
        assert!(early.shadow.is_none());
        let mut last = 0.0;
        for tenth in 0..=80 {
            let deg = -10.0 - f64::from(tenth) * 0.1;
            let w = dominant_light(up, (degrees_up(deg), sun_e), moon_up).moon_weight;
            assert!(w >= last, "the blend never turns back at {deg}");
            last = w;
        }
        // Night: the moon alone, and no shadow while it is below the horizon or new.
        let night = dominant_light(up, (degrees_up(-40.0), sun_e), moon_up);
        assert_eq!(night.moon_weight, 1.0);
        let shadow = night.shadow.expect("the moon casts the shadows");
        assert!((shadow.direction - degrees_up(40.0).as_vec3()).length() < 1.0e-6);
        assert!((night.moon_elevation_rad.unwrap().to_degrees() - 40.0).abs() < 1.0e-9);
        let set = dominant_light(
            up,
            (degrees_up(-40.0), sun_e),
            Some((degrees_up(-20.0), moon_e)),
        );
        assert!(set.shadow.is_none());
        let new = dominant_light(
            up,
            (degrees_up(-40.0), sun_e),
            Some((degrees_up(40.0), Vec3::ZERO)),
        );
        assert!(new.shadow.is_none());
        // Without a moon the sun stays the light, below the horizon casting nothing.
        let moonless = dominant_light(up, (degrees_up(-40.0), sun_e), None);
        assert_eq!(moonless.moon_weight, 0.0);
        assert!(moonless.shadow.is_none() && moonless.moon_elevation_rad.is_none());
    }

    #[test]
    fn the_dominant_light_of_the_sky_uses_the_camera_up() {
        let mut sky = Sky::new(SystemConfig::default());
        sky.set_time_s(777.0);
        let radius = sky.config().planet.params.radius_km * 1000.0;
        let sun = sky.snapshot().sun_direction;
        let noon = sky.dominant_light(sun * radius);
        assert!((noon.sun_elevation_rad - std::f64::consts::FRAC_PI_2).abs() < 1.0e-6);
        assert_eq!(noon.moon_weight, 0.0);
        let midnight = sky.dominant_light(-sun * radius);
        assert_eq!(midnight.moon_weight, 1.0);
        assert!(midnight.moon_elevation_rad.is_some());
    }

    #[test]
    fn star_records_hold_the_catalogue_in_the_renderers_units() {
        let lighting = LightingParams::default();
        let stars = star_records(1, &lighting);
        assert_eq!(stars.len(), lighting.star_count as usize);
        assert_eq!(stars, star_records(1, &lighting));
        for star in &stars {
            let d = Vec3::from_array(star.direction);
            assert!((d.length() - 1.0).abs() < 1.0e-6);
            // Magnitude 6.5 is 4.9e-14 of the Sun; the brightest under a magnitude of -3.5.
            assert!(
                (4.0e-14..6.0e-10).contains(&star.illuminance),
                "{}",
                star.illuminance
            );
            let luminance = 0.2126 * star.rgb[0] + 0.7152 * star.rgb[1] + 0.0722 * star.rgb[2];
            assert!((luminance - 1.0).abs() < 1.0e-4);
        }
        // Sirius (-1.46) is 1.2e-10 of the Sun; the faintest of the default catalogue 4.9e-14.
        let faintest = stars.iter().map(|s| s.illuminance).fold(f32::MAX, f32::min);
        assert!((faintest / 4.9e-14 - 1.0).abs() < 0.05, "{faintest}");
    }

    #[test]
    fn moonlight_takes_the_suns_colour() {
        let mut config = SystemConfig::default();
        config.star.luminosity_w /= 3.0;
        let sky = Sky::new(config);
        let moon = sky.moon_light(DVec3::ZERO).expect("a moon");
        let sun = sky.sun_light().illuminance;
        let ratio = moon.illuminance / sun;
        assert!((ratio.x - ratio.y).abs() <= 1.0e-6 * ratio.x.abs().max(1.0e-30));
        assert!((ratio.y - ratio.z).abs() <= 1.0e-6 * ratio.y.abs().max(1.0e-30));
    }

    #[test]
    fn the_sun_is_white_for_the_sun_and_tinted_for_other_stars() {
        let sky = Sky::new(SystemConfig::default());
        let sun = sky.sun_light().illuminance / sky.sun_relative() as f32;
        for c in sun.to_array() {
            assert!((c - 1.0).abs() < 0.01, "the default star is white: {sun}");
        }
        // A star of a third the Sun's luminosity at the Sun's radius is a cooler K star, about
        // 4,400 K: redder at the same luminance, the brightness staying with the illuminance.
        let mut config = SystemConfig::default();
        config.star.luminosity_w /= 3.0;
        let cool = Sky::new(config);
        let tint = cool.sun_light().illuminance / cool.sun_relative() as f32;
        assert!(tint.x > tint.y && tint.y > tint.z, "{tint}");
        let luminance = 0.2126 * tint.x + 0.7152 * tint.y + 0.0722 * tint.z;
        assert!((luminance - 1.0).abs() < 1.0e-4, "{luminance}");
    }

    #[test]
    fn clock_text_formats_hours_and_minutes() {
        assert_eq!(clock_text(0.25), "06:00");
        assert_eq!(clock_text(0.5 + 1.0 / 1440.0), "12:01");
        assert_eq!(clock_text(1.0), "00:00");
    }
}
