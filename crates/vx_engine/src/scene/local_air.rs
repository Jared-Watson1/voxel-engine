//! The local air at the camera (D60): samples the climate of the planet atlas a few times a
//! second, eases towards the air it gives in real time and hands the renderer its view of it.

use glam::DVec3;
use vx_core::{Air, AirSite, Weather};
use vx_render::{AirPlace, AirView};
use vx_worldgen::{LakeType, PlanetAtlas};

use crate::scene::sky::Sky;
use crate::scene::world::World;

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
    // A frozen lake is ground to the atlas and holds no water level, while its elevation is the
    // bed. The ice is the low ground cold air pools on, but it seals the lake and the river
    // through it: neither adds damp.
    let ice_m = atlas
        .lake_at(dir)
        .and_then(|id| atlas.lake_table().get(id as usize))
        .filter(|lake| !on_water && lake.kind != LakeType::Playa)
        .map(|lake| f64::from(lake.level_m))
        .filter(|&level_m| level_m > climate.elevation_m);
    let river = if ice_m.is_some() {
        0.0
    } else {
        step(RIVER_LOG_AREA, hydro.log10_area_m2) * (-hydro.hand_m / RIVER_REACH_M).exp()
    };
    let water = if on_water {
        1.0
    } else {
        step(COAST_M, climate.coast_distance_m).max(river)
    };
    AirSite {
        temperature_c: climate.temperature_c,
        moisture: climate.moisture,
        precipitation_m: hydro.precipitation_m,
        ground_m: ice_m.unwrap_or(climate.elevation_m.max(climate.water_level_m)),
        drainage_height_m: if on_water || ice_m.is_some() {
            0.0
        } else {
            hydro.hand_m
        },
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
                sun_height: sky
                    .snapshot()
                    .sun_direction
                    .dot(camera_m.normalize_or(DVec3::Y)),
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

    /// The air over a frozen lake rises from the ice, not from the lake's bed, and the ice adds no
    /// damp; the bed of a playa is its ground.
    #[test]
    fn the_air_of_a_frozen_lake_rises_from_its_ice() {
        let params = PlanetParams {
            atlas: vx_core::AtlasParams {
                cells_per_face: 128,
                lake_ice_temperature_c: *vx_core::AtlasParams::TEMPERATURE_RANGE_C.end(),
                ..Default::default()
            },
            ..Default::default()
        };
        let atlas = PlanetAtlas::build(1, &params, 4, &vx_worldgen::AtlasProgress::default());
        let (mut deep, mut wet) = (0, 0);
        atlas.for_each_lake_node(|id, dir| {
            let (lake, bed) = (&atlas.lake_table()[id as usize], atlas.sample(dir));
            let s = site(&atlas, dir, 0.25);
            if lake.kind == LakeType::Playa || !atlas.lake_is_frozen(id) {
                return;
            }
            let level_m = f64::from(lake.level_m);
            assert!((s.ground_m - level_m.max(bed.elevation_m)).abs() < 1.0e-3);
            if level_m > bed.elevation_m {
                assert_eq!(s.drainage_height_m, 0.0);
            }
            deep += u32::from(level_m > bed.elevation_m + 5.0);
            wet += u32::from(s.water == 1.0);
        });
        assert!(deep > 20, "{deep} nodes under deep ice");
        assert!(wet < deep / 10, "{wet} of {deep} count as open water");
    }

    /// A survey for tuning: the weather the climate gives over the land of a real planet by the
    /// hour, foggy valleys beside high ground, the air of some places and the cost of one sample.
    /// `VX_AIR_SEED`, `VX_AIR_RADIUS_KM` and `VX_AIR_AT` (`lat,lon;lat,lon`) choose what.
    #[test]
    #[ignore = "a survey that loads a full atlas and prints"]
    fn survey_the_weather_of_a_planet() {
        use vx_worldgen::AtlasProgress;
        let var = |name: &str, default: &str| std::env::var(name).unwrap_or(default.into());
        let seed = var("VX_AIR_SEED", "12").parse().expect("a seed");
        let planet = PlanetParams {
            radius_km: var("VX_AIR_RADIUS_KM", "300").parse().expect("a radius"),
            ..Default::default()
        };
        let dir = PlanetAtlas::default_cache_dir();
        let (atlas, _) =
            PlanetAtlas::load_or_build(dir.as_deref(), seed, &planet, 4, &AtlasProgress::default());
        let p = vx_core::AirParams::default();
        let at = |lat: f64, lon: f64| {
            let (lat, lon) = (lat.to_radians(), lon.to_radians());
            DVec3::new(lat.cos() * lon.cos(), lat.sin(), -lat.cos() * lon.sin())
        };
        for pair in var("VX_AIR_AT", "34.1277,84.7024").split(';') {
            let (lat, lon) = pair.split_once(',').expect("lat,lon");
            let dir = at(lat.parse().expect("lat"), lon.parse().expect("lon"));
            for hour in [6.0, 7.2, 9.0, 12.0, 18.0] {
                let s = site(&atlas, dir, hour / 24.0);
                println!("{pair} at {hour}: {s:?} {:?}", Air::at(&s, &p));
            }
        }
        let n = 40_000;
        let points: Vec<DVec3> = (0..n)
            .map(|i| {
                let y = 1.0 - 2.0 * (f64::from(i) + 0.5) / f64::from(n);
                let a = f64::from(i) * 2.399_963_229_728_653;
                let r = (1.0 - y * y).sqrt();
                DVec3::new(r * a.cos(), y, r * a.sin())
            })
            .collect();
        let start = std::time::Instant::now();
        let mut sum = 0.0;
        for dir in &points {
            sum += Air::at(&site(&atlas, *dir, 0.27), &p).fog;
        }
        let us = start.elapsed().as_secs_f64() * 1.0e6 / f64::from(n);
        println!("AIR-SAMPLE us={us:.2} mean_fog={:.3}", sum / f64::from(n));
        for hour in [6.0, 7.2, 9.0, 12.0, 15.0, 18.0, 0.0] {
            let (mut land, mut fog, mut haze, mut cover, mut deck) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for dir in &points {
                let s = site(&atlas, *dir, hour / 24.0);
                if atlas.sample(*dir).water_level_m > atlas.sample(*dir).elevation_m {
                    continue;
                }
                let air = Air::at(&s, &p);
                land += 1.0;
                fog += f64::from(u8::from(air.fog > 0.5));
                haze += f64::from(u8::from(air.visibility_km < 20.0));
                cover += air.cloud_cover;
                deck += f64::from(u8::from(air.overcast() > 0.5));
            }
            println!(
                "hour {hour}: land {land}, fog {:.3}, haze {:.3}, mean cover {:.3}, deck {:.3}",
                fog / land,
                haze / land,
                cover / land,
                deck / land
            );
        }
        // Foggy low land by the relief within 8 km.
        let step = 8000.0 / planet.radius_m();
        let mut found: Vec<(f64, DVec3, f64)> = points
            .iter()
            .filter_map(|dir| {
                let s = site(&atlas, *dir, 0.27);
                let fog = Air::at(&s, &p).fog;
                if fog < 0.8 || atlas.sample(*dir).water_level_m > atlas.sample(*dir).elevation_m {
                    return None;
                }
                let (e, f) = dir.any_orthonormal_pair();
                (0..16)
                    .map(|k| {
                        let (s, c) = (f64::from(k) * std::f64::consts::TAU / 16.0).sin_cos();
                        let q = (*dir + (e * c + f * s) * step).normalize();
                        (atlas.sample(q).elevation_m, q)
                    })
                    .max_by(|a, b| a.0.total_cmp(&b.0))
                    .map(|(top, q)| {
                        let up = *dir;
                        let to = (q - up * q.dot(up)).normalize();
                        let north = (DVec3::Y - up * up.y).normalize();
                        let east = north.cross(up);
                        let heading = to.dot(east).atan2(to.dot(north)).to_degrees();
                        (top - s.ground_m, up, heading.rem_euclid(360.0))
                    })
            })
            .collect();
        found.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (rise, d, heading) in found.iter().take(15) {
            println!(
                "fog --latitude {:.4} --longitude {:.4} --heading {heading:.0}, peak {rise:.0} m over it",
                d.y.asin().to_degrees(),
                (-d.z).atan2(d.x).to_degrees()
            );
        }
    }
}
