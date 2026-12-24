//! The local air at the camera (D60): samples the climate of the planet atlas a few times a
//! second, eases towards the air it gives in real time and hands the renderer its view of it.

use glam::DVec3;
use vx_core::{Air, AirSite, Weather};
use vx_render::{AirPlace, AirView};
use vx_worldgen::PlanetAtlas;

use crate::sky::Sky;
use crate::world::World;

/// Seconds between two samples of the atlas. One takes a few microseconds, and the air follows
/// with a time constant of tens of seconds.
const SAMPLE_INTERVAL_S: f64 = 0.25;
/// Longest frame the easing follows, so a stall does not step the air.
const MAX_STEP_S: f64 = 0.1;
/// Distances from the ocean within which its damp air reaches the land.
const COAST_M: [f64; 2] = [4000.0, 0.0];
/// Drainage areas (`log10` of square metres) between which a river damps its valley.
const RIVER_LOG_AREA: [f64; 2] = [8.5, 10.0];
/// Height above the drainage over which a river's damp air thins.
const RIVER_REACH_M: f64 = 20.0;

/// The eased air of the camera's place, or nothing before the first sample.
#[derive(Debug, Default)]
pub struct LocalAir {
    /// `--weather`: the state held whatever the climate.
    forced: Option<Weather>,
    now: Option<(Air, Air)>,
    next_sample_s: f64,
}

fn step(edges: [f64; 2], x: f64) -> f64 {
    let t = ((x - edges[0]) / (edges[1] - edges[0])).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// What the atlas knows of the air at unit `dir` at local solar time `solar_time`.
fn site(atlas: &PlanetAtlas, dir: DVec3, solar_time: f64) -> AirSite {
    let climate = atlas.sample(dir);
    let hydro = atlas.hydro_sample(dir);
    let on_water = climate.water_level_m > climate.elevation_m;
    let river = step(RIVER_LOG_AREA, hydro.log10_area_m2) * (-hydro.hand_m / RIVER_REACH_M).exp();
    let water = if on_water {
        1.0
    } else {
        step(COAST_M, climate.coast_distance_m).max(river)
    };
    AirSite {
        temperature_c: climate.temperature_c,
        moisture: climate.moisture,
        precipitation_m: hydro.precipitation_m,
        ground_m: climate.elevation_m.max(climate.water_level_m),
        drainage_height_m: if on_water { 0.0 } else { hydro.hand_m },
        water,
        solar_time,
    }
}

impl LocalAir {
    /// The air of a run, holding `forced` when a state is given.
    pub fn new(forced: Option<Weather>) -> Self {
        Self {
            forced,
            ..Default::default()
        }
    }

    /// Forgets the air of a world that is gone; the next one starts at its own.
    pub fn reset(&mut self) {
        self.now = None;
        self.next_sample_s = 0.0;
    }

    /// Follows the camera for `dt_s` seconds of real time and returns the renderer's view.
    pub fn update(&mut self, world: &World, sky: &Sky, camera_m: DVec3, dt_s: f64) -> AirView {
        let params = &world.config().lighting.air;
        self.next_sample_s -= dt_s;
        let target = match self.now {
            Some((_, target)) if self.next_sample_s > 0.0 => target,
            _ => {
                self.next_sample_s = SAMPLE_INTERVAL_S;
                let at = site(
                    world.sampler().atlas(),
                    camera_m.normalize_or(DVec3::Y),
                    sky.local_time(camera_m),
                );
                match self.forced {
                    Some(weather) => Air::forced(weather, &at, params),
                    None => Air::at(&at, params),
                }
            }
        };
        let air = match self.now {
            Some((air, _)) => air.eased(&target, dt_s.min(MAX_STEP_S), params.ease_s),
            None => target,
        };
        self.now = Some((air, target));
        let planet = world.planet();
        AirView::new(
            &air,
            params,
            &AirPlace {
                camera_m,
                height_above_ground_m: world.altitude_m(camera_m),
                radius_m: planet.radius_m(),
                atmosphere: &planet.atmosphere,
                time_s: sky.time_s(),
                seed: world.config().seed,
            },
        )
    }

    /// The state for the overlay.
    pub fn label(&self, world: &World) -> Option<String> {
        let (air, _) = self.now?;
        let params = &world.config().lighting.air;
        Some(format!(
            "{}{}, visibility {:.1} km, fog {:.2} from {:.0} m, clouds {:.0} % at {:.0} m",
            air.weather(params).name(),
            if self.forced.is_some() {
                " (forced)"
            } else {
                ""
            },
            air.visibility_km,
            air.fog,
            air.fog_base_m,
            100.0 * air.cloud_cover,
            air.cloud_base_m,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vx_core::PlanetParams;

    /// The placeholder atlas is coarse but whole: every site on it is sound, at sea and on land.
    #[test]
    fn every_site_is_sound() {
        let atlas = PlanetAtlas::placeholder(1, &PlanetParams::default());
        let mut wet = 0;
        for i in 0..200 {
            let (y, a) = (1.0 - f64::from(i) / 100.0, f64::from(i) * 2.4);
            let r = (1.0 - y * y).max(0.0).sqrt();
            let s = site(&atlas, DVec3::new(r * a.cos(), y, r * a.sin()), 0.25);
            assert!(
                s.ground_m.abs() < 1.0e5 && s.drainage_height_m >= 0.0,
                "{s:?}"
            );
            assert!((0.0..=1.0).contains(&s.water) && (0.0..=1.0).contains(&s.moisture));
            wet += u32::from(s.water == 1.0);
        }
        assert!((50..200).contains(&wet), "{wet}");
    }
}
