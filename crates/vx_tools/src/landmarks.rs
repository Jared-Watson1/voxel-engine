//! `vx_tools landmarks`: the planet's landmarks ranked by remarkability (D70), each with its
//! kind, name, score, size and position, and two ready `vx_game` commands that frame it: a near
//! view from beside its footprint and a far view from where it first reads against the sky.
//! Ends with a BENCH-LANDMARKS line of the counts per kind.

use std::sync::Arc;
use std::time::Instant;

use glam::DVec3;
use vx_core::PlanetParams;
use vx_worldgen::{
    AtlasProgress, Discovery, DiscoveryEntry, LandmarkKind, PlanetAtlas, PlanetSampler,
};

use crate::scenic::{heading_deg, lat_lon};

const USAGE: &str = "\
USAGE: vx_tools landmarks [--planet <name>] [--seed <n>] [--radius-km <km>] [--cells <n>]
                          [--top <n>] [--kind <name>] [--atlas-dir <dir>] [--placeholder]

Lists the landmarks of the planet from the most remarkable down (D70): rank, kind, name, score,
relief (rise or depth), footprint, the distance it can be seen from on the ground, compounds,
latitude and longitude, and a near and a far vx_game command framing it. --top limits the list
(default 20, 0 for all), --kind keeps one kind (its lower case name, e.g. monolith, sea cliff).
--planet reads a preset from assets/config/planets/ (D69).";

/// Height of the near view's eye above the terrain, km.
const NEAR_ALTITUDE_KM: f64 = 0.05;
/// The far view stands at this share of the ground visibility distance, within the bounds.
const FAR_SHARE: f64 = 0.6;
const FAR_MIN_M: f64 = 6_000.0;
const FAR_MAX_M: f64 = 25_000.0;
/// Least height of the far view above the terrain, km.
const FAR_MIN_ALTITUDE_KM: f64 = 0.3;
/// Ground below which a viewpoint counts as sea (the start moves to land there).
const LAND_M: f64 = 5.0;
/// Atlas samples along a line of sight.
const SIGHT_SAMPLES: usize = 24;

struct Options {
    planet: Option<String>,
    seed: u64,
    radius_km: Option<f64>,
    cells: Option<u32>,
    top: usize,
    kind: Option<String>,
    atlas_dir: Option<std::path::PathBuf>,
    placeholder: bool,
}

pub fn run(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let mut o = Options {
        planet: None,
        seed: 1,
        radius_km: None,
        cells: None,
        top: 20,
        kind: None,
        atlas_dir: None,
        placeholder: false,
    };
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--placeholder" => {
                o.placeholder = true;
                continue;
            }
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            _ => {}
        }
        let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
        let number = || value.parse::<f64>().map_err(|e| format!("{flag}: {e}"));
        match flag.as_str() {
            "--planet" => o.planet = Some(value.clone()),
            "--seed" => o.seed = number()? as u64,
            "--radius-km" => o.radius_km = Some(number()?),
            "--cells" => o.cells = Some(number()? as u32),
            "--top" => o.top = number()? as usize,
            "--kind" => o.kind = Some(value.to_lowercase()),
            "--atlas-dir" => o.atlas_dir = Some(value.clone().into()),
            other => return Err(format!("unknown option {other}\n\n{USAGE}")),
        }
    }
    if let Some(k) = &o.kind
        && !LandmarkKind::ALL.iter().any(|x| x.name() == k)
    {
        let names: Vec<&str> = LandmarkKind::ALL.iter().map(|k| k.name()).collect();
        return Err(format!("unknown kind {k}; kinds: {}", names.join(", ")));
    }

    let mut planet = match &o.planet {
        Some(name) => PlanetParams::load_preset(name).map_err(|e| format!("planet {name}: {e}"))?,
        None => PlanetParams::default(),
    };
    if let Some(r) = o.radius_km {
        planet = planet.with_radius_km(r);
    }
    if let Some(c) = o.cells {
        planet.atlas.cells_per_face = c;
    }
    planet.validate().map_err(|e| e.to_string())?;
    let atlas = if o.placeholder {
        PlanetAtlas::placeholder(o.seed, &planet)
    } else {
        let dir = o.atlas_dir.clone().or_else(PlanetAtlas::default_cache_dir);
        PlanetAtlas::load_or_build(
            dir.as_deref(),
            o.seed,
            &planet,
            std::thread::available_parallelism().map_or(1, |n| n.get()),
            &AtlasProgress::default(),
        )
        .0
    };
    // The ground the game measures `--altitude` from: the atlas alone is off by the terrain's
    // noise, over 50 m on a steep sea floor, which put viewpoints under the water.
    let atlas = Arc::new(atlas);
    let sampler = PlanetSampler::new(o.seed, &planet, 1.0, Arc::clone(&atlas));
    let begin = Instant::now();
    let discovery = Discovery::new(&atlas, &planet, o.seed);
    let discovery_ms = begin.elapsed().as_secs_f64() * 1.0e3;
    let radius_m = atlas.radius_m();
    let planet_flag = o
        .planet
        .as_ref()
        .map_or_else(String::new, |p| format!(" --planet {p}"));
    let seed_flag = if o.seed == 1 {
        String::new()
    } else {
        format!(" --seed {}", o.seed)
    };

    println!(
        "{} landmarks on seed {} ({}), air visibility {:.1} km, ranked in {discovery_ms:.1} ms",
        discovery.entries().len(),
        o.seed,
        o.planet.as_deref().unwrap_or("default planet"),
        discovery.atmosphere_m() / 1000.0
    );
    let shown = discovery
        .ranked()
        .filter(|e| o.kind.as_deref().is_none_or(|k| e.kind.name() == k));
    let shown: Vec<&DiscoveryEntry> = if o.top == 0 {
        shown.collect()
    } else {
        shown.take(o.top).collect()
    };
    for e in shown {
        let (lat, lon) = lat_lon(e.dir);
        let r = &e.remark;
        let relief = if r.depth_m > r.rise_m {
            format!("depth {:.0} m", r.depth_m)
        } else {
            format!("rise {:.0} m", r.rise_m)
        };
        println!(
            "#{:<3} {:<10} {:<26} score {:5.1}  {relief}, footprint {:.1} km, seen from {:.1} km, \
             contrast {:.2}, {} of its kind, {} compound(s)  at {lat:.4} {lon:.4}",
            e.rank,
            e.kind.name(),
            e.name,
            r.score,
            e.footprint_m / 1000.0,
            r.visibility_m / 1000.0,
            r.contrast,
            r.kind_count,
            r.compounds,
        );
        let near = viewpoint(
            &atlas,
            &sampler,
            e,
            radius_m,
            near_distance_m(e),
            NEAR_ALTITUDE_KM,
        );
        let far_m = far_distance_m(r.visibility_m, e.footprint_m);
        let far_alt_km = (r.rise_m * 0.002).max(FAR_MIN_ALTITUDE_KM);
        let far = viewpoint(&atlas, &sampler, e, radius_m, far_m, far_alt_km);
        let shot = e.name.to_lowercase().replace(' ', "-");
        println!(
            "      near: cargo run --release -p vx_game --{planet_flag}{seed_flag} {near} --no-overlay --screenshot {shot}-near.png"
        );
        println!(
            "      far:  cargo run --release -p vx_game --{planet_flag}{seed_flag} {far} --no-overlay --screenshot {shot}-far.png"
        );
    }

    let mut counts = Vec::new();
    for kind in LandmarkKind::ALL {
        let n = discovery
            .entries()
            .iter()
            .filter(|e| e.kind == kind)
            .count();
        counts.push(format!("{}={n}", kind.name().replace(' ', "_")));
    }
    let top_score = discovery.ranked().next().map_or(0.0, |e| e.remark.score);
    let compounds = discovery
        .entries()
        .iter()
        .filter(|e| e.remark.compounds > 0)
        .count();
    println!(
        "BENCH-LANDMARKS seed={} planet={} radius_km={:.0} cells={} total={} {} compounds={compounds} top_score={top_score:.1} air_visibility_km={:.1} discovery_ms={discovery_ms:.2}",
        o.seed,
        o.planet.as_deref().unwrap_or("default"),
        radius_m / 1000.0,
        atlas.cells_per_face(),
        discovery.entries().len(),
        counts.join(" "),
        discovery.atmosphere_m() / 1000.0,
    );
    Ok(())
}

/// Distance of the near view from the centre: outside the footprint, far enough back that the
/// form's height fits in the view.
fn near_distance_m(e: &DiscoveryEntry) -> f64 {
    (e.footprint_m * 1.4 + 300.0).max(e.remark.rise_m * 2.5)
}

/// Game flags of a view from `distance_m` from the landmark at `altitude_km` above the terrain,
/// facing its centre. The side is the one among twelve with a clear line of sight on the atlas,
/// on land, and the lowest ground (an open foreground); the pitch puts the form's middle at the
/// centre of the view.
fn viewpoint(
    atlas: &PlanetAtlas,
    sampler: &PlanetSampler,
    e: &DiscoveryEntry,
    radius_m: f64,
    distance_m: f64,
    altitude_km: f64,
) -> String {
    let up = e.dir;
    let east = DVec3::Y.cross(up).normalize_or(DVec3::X);
    let north = up.cross(east);
    let target_h = e.base_m.max(0.0) + 0.5 * e.remark.rise_m - 0.3 * e.remark.depth_m;
    let mut best: Option<((bool, bool, f64), DVec3, f64)> = None;
    for k in 0..12 {
        let a = f64::from(k) * std::f64::consts::TAU / 12.0;
        let side = east * a.cos() + north * a.sin();
        let stand = (up * radius_m + side * distance_m).normalize();
        let ground = atlas.elevation_m(stand);
        let eye_h = ground.max(0.0) + altitude_km * 1000.0;
        let clear = clear_sight(atlas, stand, eye_h, e.dir, target_h, radius_m);
        // Lexicographic: clear first, then land, then the lowest ground.
        let key = (clear, ground > LAND_M, -ground);
        let better = match &best {
            None => true,
            Some((b, _, _)) => {
                (key.0, key.1).cmp(&(b.0, b.1)).then(key.2.total_cmp(&b.2))
                    == std::cmp::Ordering::Greater
            }
        };
        if better {
            best = Some((key, stand, eye_h));
        }
    }
    let Some((_, stand, _)) = best else {
        return String::new();
    };
    let ground = sampler.height_m(stand);
    let eye_h = ground.max(0.0) + altitude_km * 1000.0;
    let altitude_km = altitude_arg_km(eye_h, ground);
    let (lat, lon) = lat_lon(stand);
    let heading = heading_deg(stand, e.dir);
    let pitch = ((target_h - eye_h) / distance_m)
        .atan()
        .to_degrees()
        .clamp(-60.0, 30.0);
    format!(
        "--latitude {lat:.4} --longitude {lon:.4} --heading {heading:.0} --altitude {altitude_km:.2} --pitch {pitch:.0}"
    )
}

/// Whether the straight line from the eye `eye_h` above the mean radius at `from` to the point
/// `to_h` above it at `to` clears the atlas ground (the sea counts as ground) at every sample.
fn clear_sight(
    atlas: &PlanetAtlas,
    from: DVec3,
    eye_h: f64,
    to: DVec3,
    to_h: f64,
    radius_m: f64,
) -> bool {
    let a = from * (radius_m + eye_h);
    let b = to * (radius_m + to_h);
    (1..SIGHT_SAMPLES).all(|k| {
        let t = k as f64 / SIGHT_SAMPLES as f64;
        // The last samples fall on the form itself.
        if t > 0.85 {
            return true;
        }
        let p = a.lerp(b, t);
        p.length() - radius_m >= atlas.elevation_m(p).max(0.0)
    })
}

/// The `--altitude` argument for an eye `eye_h_m` above the sea level: the game measures it from
/// the ground, which under an ocean is the sea floor.
fn altitude_arg_km(eye_h_m: f64, ground_m: f64) -> f64 {
    (eye_h_m - ground_m) / 1000.0
}

/// Distance of the far viewpoint: a share of the visibility, at least three footprints out, and
/// never over the cap. A form wider than the cap is seen from its own flank, since the planet's
/// curve and the air hide it from farther out.
fn far_distance_m(visibility_m: f64, footprint_m: f64) -> f64 {
    let least_m = FAR_MIN_M.max(3.0 * footprint_m).min(FAR_MAX_M);
    (visibility_m * FAR_SHARE).clamp(least_m, FAR_MAX_M)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_viewpoint_over_the_sea_stays_above_the_water() {
        assert!((altitude_arg_km(50.0, -3000.0) - 3.05).abs() < 1e-9);
        assert!((altitude_arg_km(350.0, 300.0) - 0.05).abs() < 1e-9);
    }

    #[test]
    fn far_view_of_a_form_wider_than_the_cap_stays_in_sight() {
        let d = far_distance_m(73_600.0, 93_800.0);
        assert!((FAR_MIN_M..=FAR_MAX_M).contains(&d), "{d}");
        let small = far_distance_m(73_600.0, 500.0);
        assert!((FAR_MIN_M..=FAR_MAX_M).contains(&small), "{small}");
    }
}
