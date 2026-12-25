//! The local air as the renderer draws it (D60): the state of `vx_core::air` turned into the
//! frame's extra haze, height fog, cloud layer and grading, each faded out with the height above
//! the ground so that orbit shows the planet's own air.

use glam::{DVec3, Vec3};
use vx_core::{Air, AirParams, AtmosphereParams};

use crate::atmosphere::haze_at_datum;
use crate::clouds::CloudPattern;

/// Built in copy of `assets/shaders/air.wgsl`, part of the lighting module.
pub(crate) const AIR_WGSL: &str = include_str!("../../../assets/shaders/air.wgsl");

/// Base periods of the cloud pattern per `AirParams::cloud_scale_m`: the large shapes repeat after
/// 40 of them (120 km at the defaults).
const CLOUD_PERIOD_SCALES: f64 = 40.0;
/// The cloud layer rises over the ground by at most this share of the atmosphere's height, so a
/// small planet's clouds lie in its thin air and still over its high ground.
const CLOUD_TOP_FRACTION: f64 = 0.25;
/// Most scale heights by which the haze at high ground is raised to keep its visibility there: a
/// plateau has the haze of the plain, a summit looks down on it.
const HAZE_LIFT_MAX: f64 = 1.4;
/// Stops added to the exposure over a closed cloud deck, whose sunlit top would be metered as a
/// middle grey, and the height above the deck by which they are.
const DECK_TOP_BIAS_EV: f64 = 1.2;
const DECK_TOP_M: f64 = 400.0;
/// Stops a low sun adds to the exposure: the exposure meters the brighter half of the frame (D41),
/// the sky about the sun, while the sky alone lights the ground between the shadows, which came
/// out a stop and a half under its look of the day. A closed deck hides that sky and has its own
/// bias.
const LOW_SUN_BIAS_EV: f64 = 0.5;
/// Sines of the sun's height up to which all of it holds and from which none does.
const LOW_SUN_SINES: [f64; 2] = [0.12, 0.35];
/// Sines of the sun's elevation between which a deck and a fog turn from the dark of the night to
/// the bright grey of the day, whose exposure bias they take on.
const VEIL_DAY_SINES: [f64; 2] = [-0.15, 0.05];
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
    /// Height of the camera above the bottom of the fog.
    pub camera_above_fog_m: f64,
    /// Height over which the fog thins by a factor e.
    pub fog_height_m: f64,
    /// Share of the sky the clouds cover, 0 to 1.
    pub cloud_cover: f64,
    /// Opacity of the cloud layer: it dissolves with the height above the ground, so that its
    /// clouds never shrink under a climbing camera.
    pub cloud_opacity: f64,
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
            camera_above_fog_m: 0.0,
            fog_height_m: 40.0,
            cloud_cover: 0.0,
            cloud_opacity: 0.0,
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

/// Share of the length over which the planet's curve matters, `sqrt(height radius)`, up to which a
/// ray through the fog counts as straight (`fog_depth` in `air.wgsl`).
const FOG_FLAT_SHARE: f64 = 0.5;

impl AirView {
    /// The fog of `AtmosphereFrame::fog` for a camera `camera_radius_m` from the planet centre.
    pub(crate) fn fog_uniform(&self, camera_radius_m: f64) -> [f32; 4] {
        [
            self.fog_per_m as f32,
            (1.0 / self.fog_height_m) as f32,
            self.camera_above_fog_m as f32,
            (FOG_FLAT_SHARE * (self.fog_height_m * camera_radius_m).sqrt()) as f32,
        ]
    }
}

impl AirView {
    /// Whether there is any cloud or closed deck to draw.
    pub(crate) fn draws_clouds(&self) -> bool {
        self.overcast > 0.0
            || (self.cloud_layer && self.cloud_cover > 0.0 && self.cloud_opacity > 0.0)
    }

    /// Whether there is any fog or closed deck, which the pipelines without `WEATHER` leave out.
    pub(crate) fn has_weather(&self) -> bool {
        self.fog_per_m > 0.0 || self.overcast > 0.0
    }

    /// `AtmosphereFrame::cloud`, `cloud_origin` and `cloud_wind` on a planet of `radius_m`.
    pub(crate) fn cloud_uniform(&self, radius_m: f64) -> [[f32; 4]; 3] {
        let opacity = if self.cloud_layer {
            self.cloud_opacity
        } else {
            0.0
        };
        // A closed deck lets no beam through at all.
        let shadow = self.cloud_shadow + (1.0 - self.cloud_shadow) * self.overcast;
        let everywhere = if self.cloud_layer {
            0.0
        } else {
            shadow * self.cloud_cover * self.cloud_opacity
        };
        let threshold = if opacity > 0.0 {
            CloudPattern::get().threshold(self.cloud_cover)
        } else {
            1.0
        };
        let [x, y, z] = self.cloud_origin.to_array();
        [
            [
                (radius_m + self.cloud_altitude_m) as f32,
                threshold as f32,
                opacity as f32,
                self.cloud_periods_per_m,
            ],
            [x, y, z, shadow as f32],
            [
                self.cloud_turn[0],
                self.cloud_turn[1],
                self.overcast as f32,
                everywhere as f32,
            ],
        ]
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
    /// Sine of the sun's elevation at the camera.
    pub sun_height: f64,
    /// The planet's atmosphere.
    pub atmosphere: &'a AtmosphereParams,
    /// Simulation time, which drives the wind.
    pub time_s: f64,
    /// World seed, which places the clouds (D5).
    pub seed: u64,
}

impl AirView {
    /// The view of `air` from `place`: nothing on a planet whose atmosphere scatters no light,
    /// which has no air to hold haze, fog or clouds.
    pub fn new(air: &Air, params: &AirParams, place: &AirPlace) -> Self {
        let a = place.atmosphere;
        if a.mie_scattering_optical_depth <= 0.0
            && a.rayleigh_optical_depth.iter().all(|&tau| tau <= 0.0)
        {
            return Self::default();
        }
        let local = params.local_share(place.height_above_ground_m);
        let altitude = place.camera_m.length() - place.radius_m;
        let atmosphere_m = place.atmosphere.height_fraction * place.radius_m;
        let ground = altitude - place.height_above_ground_m;
        let haze_per_m = haze_at_datum(
            air.haze_per_m(params),
            ground,
            HAZE_LIFT_MAX,
            place.atmosphere,
            place.radius_m,
        );
        let leave = {
            let t =
                (altitude - air.fog_base_m - FOG_LEAVE_M[0]) / (FOG_LEAVE_M[1] - FOG_LEAVE_M[0]);
            let t = t.clamp(0.0, 1.0);
            1.0 - t * t * (3.0 - 2.0 * t)
        };
        let cloud_altitude_m =
            air.ground_m + (air.cloud_base_m - air.ground_m).min(CLOUD_TOP_FRACTION * atmosphere_m);
        let above_deck = {
            let t = ((altitude - cloud_altitude_m) / DECK_TOP_M).clamp(0.0, 1.0);
            air.overcast() * t * t * (3.0 - 2.0 * t)
        };
        let night = {
            let [from, to] = VEIL_DAY_SINES;
            let t = ((place.sun_height - from) / (to - from)).clamp(0.0, 1.0);
            1.0 - t * t * (3.0 - 2.0 * t)
        };
        let low_sun = {
            let [from, to] = LOW_SUN_SINES;
            let t = ((place.sun_height - from) / (to - from)).clamp(0.0, 1.0);
            (1.0 - t * t * (3.0 - 2.0 * t)) * (1.0 - night) * (1.0 - air.overcast())
        };
        let bias_ev = air.exposure_bias_ev(params, 1.0 - night) + LOW_SUN_BIAS_EV * low_sun;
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
            haze_per_m: haze_per_m * local,
            fog_per_m: air.fog_density_per_m(params) * local * leave,
            camera_above_fog_m: altitude - air.fog_base_m,
            fog_height_m: params.fog_height_m,
            cloud_cover: air.cloud_cover,
            cloud_opacity: if air.cloud_cover > 0.0 { local } else { 0.0 },
            overcast: air.overcast() * local,
            cloud_altitude_m,
            cloud_layer: params.cloud_layer,
            cloud_shadow: params.cloud_shadow,
            cloud_origin: (origin - origin.floor()).as_vec3(),
            cloud_turn: [c as f32, s as f32],
            cloud_periods_per_m: periods_per_m as f32,
            white_balance: air.white_balance().map(|g| 1.0 + (g - 1.0) * local),
            exposure_bias_ev: (bias_ev + (DECK_TOP_BIAS_EV - bias_ev) * above_deck) * local,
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
    use bytemuck::Zeroable;
    use vx_core::{AirSite, PlanetParams, Weather};

    use crate::atmosphere::lookup_tests::read_buffer;
    use crate::atmosphere::tests::headless_device;
    use crate::atmosphere::{ATMOSPHERE_WGSL, AtmosphereFrame, Coefficients, ViewUniform};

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
                sun_height: 0.5,
                atmosphere: &planet.atmosphere,
                time_s,
                seed,
            },
        )
    }

    /// Clear air by day draws the frame of before D60, and so does any weather seen from orbit.
    #[test]
    fn clear_air_and_orbit_add_nothing() {
        let same = |v: AirView| {
            assert_eq!(
                (v.haze_per_m, v.fog_per_m, v.cloud_opacity),
                (0.0, 0.0, 0.0)
            );
            assert_eq!(v.cloud_uniform(600_000.0)[0][2], 0.0);
            assert_eq!(v.cloud_uniform(600_000.0)[2][2..], [0.0, 0.0]);
            assert_eq!((v.overcast, v.exposure_bias_ev), (0.0, 0.0));
            assert_eq!(v.white_balance, [1.0; 3]);
        };
        same(view(Weather::Clear, 2.0, 0.0, 1));
        for weather in Weather::ALL {
            same(view(weather, 100_000.0, 0.0, 1));
        }
        same(AirView::default());
    }

    /// The passes leave out what the air does not hold, and nothing more.
    #[test]
    fn each_part_of_the_weather_is_drawn_when_there_is_any() {
        let clear = AirView::default();
        assert!(!clear.draws_clouds() && !clear.has_weather());
        let fair = AirView {
            cloud_cover: 0.01,
            cloud_opacity: 1.0,
            cloud_layer: true,
            ..clear
        };
        assert!(fair.draws_clouds() && !fair.has_weather());
        let fog = AirView {
            fog_per_m: 1.0e-9,
            ..clear
        };
        assert!(!fog.draws_clouds() && fog.has_weather());
        // Without the layer (Low) a closed deck still turns the light grey.
        let deck = AirView {
            cloud_cover: 1.0,
            cloud_opacity: 1.0,
            cloud_layer: false,
            overcast: 1.0e-6,
            ..clear
        };
        assert!(deck.draws_clouds() && deck.has_weather());
    }

    #[test]
    fn the_haze_keeps_its_visibility_on_high_ground() {
        let v = view(Weather::Haze, 2.0, 0.0, 1);
        let planet = PlanetParams::default();
        let hazy = Coefficients::new(&planet.atmosphere, planet.radius_m())
            .with_haze(v.haze_per_m, &planet.atmosphere);
        let at_ground = v.haze_per_m * (-SITE.ground_m * hazy.inv_mie_height_per_m).exp();
        let want = vx_core::air::extinction_per_m(10.0) - vx_core::air::extinction_per_m(40.0);
        assert!(
            (at_ground / want - 1.0).abs() < 1.0e-3,
            "{at_ground} {want}"
        );
    }

    #[test]
    fn the_fog_stays_in_its_valley() {
        let v = view(Weather::Fog, 2.0, 0.0, 1);
        assert!(v.fog_per_m > 9.0e-3 && (v.camera_above_fog_m - 2.0).abs() < 1.0e-6);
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
                sun_height: 0.5,
                atmosphere: &planet.atmosphere,
                time_s: 0.0,
                seed: 1,
            },
        );
        assert_eq!(v.cloud_altitude_m, SITE.ground_m + 250.0);
    }

    /// Whoever stands on the high ground of the smallest planet has the deck overhead, not around
    /// or under them.
    #[test]
    fn a_deck_lies_over_the_high_ground_of_a_small_planet() {
        let planet = PlanetParams {
            radius_km: *PlanetParams::RADIUS_RANGE_KM.start(),
            ..Default::default()
        };
        let params = AirParams::default();
        for ground_m in [0.0, 516.0, 3000.0] {
            let air = Air::forced(Weather::Overcast, &AirSite { ground_m, ..SITE }, &params);
            let place = AirPlace {
                camera_m: DVec3::X * (planet.radius_m() + ground_m + 2.0),
                height_above_ground_m: 2.0,
                radius_m: planet.radius_m(),
                sun_height: 0.5,
                atmosphere: &planet.atmosphere,
                time_s: 0.0,
                seed: 1,
            };
            let v = AirView::new(&air, &params, &place);
            let room = 0.25 * planet.atmosphere.height_fraction * planet.radius_m();
            let over_ground_m = v.cloud_altitude_m - ground_m;
            assert!(over_ground_m <= room + 1.0e-6, "{over_ground_m} of {room}");
            assert!(over_ground_m >= room.min(params.cloud_height_m) - 1.0e-6);
            assert!((v.exposure_bias_ev - air.exposure_bias_ev(&params, 1.0)).abs() < 1.0e-9);
        }
    }

    /// Without anything that scatters light there is no weather either, whatever is forced.
    #[test]
    fn a_planet_without_air_has_no_weather() {
        let mut planet = PlanetParams::default();
        let params = AirParams::default();
        planet.atmosphere.rayleigh_optical_depth = [0.0; 3];
        planet.atmosphere.mie_scattering_optical_depth = 0.0;
        planet.atmosphere.mie_absorption_optical_depth = 0.0;
        planet.atmosphere.ozone_optical_depth = [0.0; 3];
        for weather in Weather::ALL {
            let v = AirView::new(
                &Air::forced(weather, &SITE, &params),
                &params,
                &AirPlace {
                    camera_m: DVec3::X * planet.radius_m(),
                    height_above_ground_m: 2.0,
                    radius_m: planet.radius_m(),
                    sun_height: 0.5,
                    atmosphere: &planet.atmosphere,
                    time_s: 0.0,
                    seed: 1,
                },
            );
            assert_eq!(v, AirView::default());
        }
    }

    /// A deck and a fog brighten the picture by day alone: nights keep the exposure of clear air.
    #[test]
    fn the_bias_of_a_grey_day_ends_with_the_day() {
        let (planet, params) = (PlanetParams::default(), AirParams::default());
        let bias = |weather, sun_height| {
            let place = AirPlace {
                camera_m: DVec3::X * (planet.radius_m() + SITE.ground_m + 2.0),
                height_above_ground_m: 2.0,
                radius_m: planet.radius_m(),
                sun_height,
                atmosphere: &planet.atmosphere,
                time_s: 0.0,
                seed: 1,
            };
            AirView::new(&Air::forced(weather, &SITE, &params), &params, &place).exposure_bias_ev
        };
        let deck = bias(Weather::Overcast, 0.5);
        assert!((deck - params.overcast_bias_ev).abs() < 1.0e-9, "{deck}");
        assert!(bias(Weather::Fog, 0.12) > params.fog_bias_ev);
        assert!(bias(Weather::Overcast, -0.3).abs() < 1.0e-9);
        assert!(bias(Weather::Clear, 0.5) == 0.0);
        let mut last = 0.0;
        for i in 0..=100 {
            let now = bias(Weather::Overcast, -0.2 + 0.003 * f64::from(i));
            assert!((-1.0e-9..0.05).contains(&(now - last)), "{last} to {now}");
            last = now;
        }
    }

    /// A low sun brightens the picture unless a deck closes the sky, the day and the night stay as
    /// they are, and nothing steps on the way.
    #[test]
    fn a_low_sun_lifts_the_exposure_and_the_day_does_not_change() {
        let (planet, params) = (PlanetParams::default(), AirParams::default());
        for weather in [
            Weather::Clear,
            Weather::Haze,
            Weather::Fog,
            Weather::Overcast,
        ] {
            let air = Air::forced(weather, &SITE, &params);
            // What the low sun adds to the weather's own bias, less the share the night takes.
            let bias = |sun_height: f64| {
                let place = AirPlace {
                    camera_m: DVec3::X * (planet.radius_m() + SITE.ground_m + 2.0),
                    height_above_ground_m: 2.0,
                    radius_m: planet.radius_m(),
                    sun_height,
                    atmosphere: &planet.atmosphere,
                    time_s: 0.0,
                    seed: 1,
                };
                AirView::new(&air, &params, &place).exposure_bias_ev
            };
            let day = air.exposure_bias_ev(&params, 1.0);
            for high in [LOW_SUN_SINES[1], 0.5, 1.0] {
                assert!((bias(high) - day).abs() < 1.0e-9, "{weather:?} {high}");
            }
            let lift = LOW_SUN_BIAS_EV * (1.0 - air.overcast());
            assert!((bias(0.1) - day - lift).abs() < 1.0e-9, "{weather:?}");
            let night = air.exposure_bias_ev(&params, 0.0);
            assert!((bias(-0.3) - night).abs() < 1.0e-9, "{weather:?}");
            let mut last = bias(-0.3);
            for i in 1..=1000 {
                let now = bias(-0.3 + 0.0008 * f64::from(i));
                assert!((now - last).abs() < 0.015, "{weather:?} {last} to {now}");
                last = now;
            }
        }
    }

    /// Runs `body`, which fills `out[i]` from `rays[i]`, after the atmosphere's, the shadows' and
    /// the air's shaders with `frame`'s uniforms bound, and returns the output.
    fn run_kernel(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &AtmosphereFrame,
        camera_radius_m: f64,
        rays: &[[f32; 4]],
        body: &str,
    ) -> Vec<[f32; 4]> {
        use wgpu::util::DeviceExt;
        let source = [
            ATMOSPHERE_WGSL,
            crate::shadow::SHADOW_SAMPLE_WGSL,
            AIR_WGSL,
            "@group(2) @binding(6) var<storage, read> sky_sh: SkySh;
             @group(3) @binding(0) var<storage, read> rays: array<vec4<f32>>;
             @group(3) @binding(1) var<storage, read_write> out: array<vec4<f32>>;
             @compute @workgroup_size(1) fn kernel(@builtin(global_invocation_id) id: vec3<u32>) {
                 let i = id.x;",
            body,
            "}",
        ]
        .join("\n");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("air kernel"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("air kernel"),
            layout: None,
            module: &module,
            entry_point: Some("kernel"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffer = |contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage,
            })
        };
        let mut view = ViewUniform::zeroed();
        view.camera[1] = camera_radius_m as f32;
        let uniform = wgpu::BufferUsages::UNIFORM;
        let storage = wgpu::BufferUsages::STORAGE;
        let view = buffer(bytemuck::bytes_of(&view), uniform);
        let frame = buffer(bytemuck::bytes_of(frame), uniform);
        let input = buffer(bytemuck::cast_slice(rays), storage);
        let output = buffer(
            bytemuck::cast_slice(&vec![[0.0f32; 4]; rays.len()]),
            storage | wgpu::BufferUsages::COPY_SRC,
        );
        let group = |index, entries: &[(u32, &wgpu::Buffer)]| {
            let entries: Vec<_> = entries
                .iter()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(index),
                entries: &entries,
            })
        };
        let (shared, io) = (
            group(0, &[(1, &view), (6, &frame)]),
            group(3, &[(0, &input), (1, &output)]),
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &shared, &[]);
            pass.set_bind_group(3, &io, &[]);
            pass.dispatch_workgroups(rays.len() as u32, 1, 1);
        }
        queue.submit([encoder.finish()]);
        read_buffer(device, queue, &output)
    }

    /// The fog's analytic integral against a fine quadrature of the density along the same rays:
    /// up, level, over the horizon and down onto the fog, from in it and above it, near and far.
    /// Unbounded rays agree with the far end of long ones, so a distant shore meets the sky.
    #[test]
    fn the_fog_integral_matches_a_quadrature() {
        let Some((device, queue)) = headless_device(wgpu::Features::empty()) else {
            eprintln!("no GPU adapter available, skipping the fog integral");
            return;
        };
        for (radius_m, fog_height_m, camera_m) in [
            (600_000.0, 40.0, 2.0),
            (600_000.0, 40.0, 200.0),
            (600_000.0, 5.0, 2.0),
            (600_000.0, 500.0, 900.0),
            (10_000.0, 40.0, 30.0),
        ] {
            let air = AirView {
                fog_per_m: 1.0e-3,
                fog_height_m,
                camera_above_fog_m: camera_m,
                ..Default::default()
            };
            let frame = AtmosphereFrame {
                fog: air.fog_uniform(radius_m),
                ..AtmosphereFrame::zeroed()
            };
            let mut rays = Vec::new();
            for mu in [-0.8f64, -0.1, -0.02, -0.004, 0.0, 0.001, 0.02, 0.3, 1.0] {
                for distance in [3.0f64, 300.0, 3000.0, 12_000.0, 1.0e6] {
                    // Stops at the bottom of the fog, where there is ground.
                    let bend = (1.0 - mu * mu) / radius_m;
                    let disc = mu * mu - 2.0 * bend * camera_m;
                    let ground = if mu < 0.0 && disc > 0.0 {
                        2.0 * camera_m / (-mu + disc.sqrt())
                    } else {
                        f64::INFINITY
                    };
                    let t = distance.min(ground);
                    let sin = (1.0 - mu * mu).sqrt();
                    rays.push([sin as f32, mu as f32, 0.0, t as f32]);
                }
            }
            let got = run_kernel(
                &device,
                &queue,
                &frame,
                radius_m,
                &rays,
                "out[i] = vec4<f32>(fog_depth(rays[i].xyz, rays[i].w), 0.0, 0.0, 0.0);",
            );
            for (ray, got) in rays.iter().zip(got) {
                let (mu, t) = (f64::from(ray[1]), f64::from(ray[3]));
                let end = t.min(60_000.0);
                let n = 60_000;
                let dt = end / f64::from(n);
                let want: f64 = (0..n)
                    .map(|i| {
                        let s = (f64::from(i) + 0.5) * dt;
                        let h = camera_m + s * mu + s * s * (1.0 - mu * mu) / (2.0 * radius_m);
                        1.0e-3 * (-h.max(0.0) / fog_height_m).exp() * dt
                    })
                    .sum();
                let got = f64::from(got[0]);
                let error = ((-got).exp() - (-want).exp()).abs();
                assert!(
                    error < 0.02,
                    "radius {radius_m} height {fog_height_m} camera {camera_m} mu {mu} t {t}: \
                     {got} against {want}"
                );
            }
        }
    }
}
