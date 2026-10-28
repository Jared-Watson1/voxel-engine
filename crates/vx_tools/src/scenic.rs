//! `vx_tools scenic`: places on the atlas worth standing at, for the milestone screenshots and
//! a spawn choice. Scores every river point by the relief within a radius (snow peaks over a
//! valley) and the river's width, prints the best in latitude and longitude, and the nearest
//! river to a given start.

use glam::DVec3;
use vx_core::PlanetParams;
use vx_worldgen::{AtlasProgress, PlanetAtlas};

const USAGE: &str = "\
USAGE: vx_tools scenic [--radius-km <km>] [--seed <n>] [--cells <n>] [--count <n>]
                       [--latitude <deg> --longitude <deg>] [--placeholder]

Prints the best river valley viewpoints (a wide river with the highest ground within 15 km) as
latitude and longitude for `vx_game --latitude --longitude`, and with a start position the
distance to the nearest river point.";

struct Options {
    radius_km: Option<f64>,
    seed: u64,
    cells: Option<u32>,
    count: usize,
    start: Option<(f64, f64)>,
    placeholder: bool,
}

pub fn run(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let mut options = Options {
        radius_km: None,
        seed: 1,
        cells: None,
        count: 8,
        start: None,
        placeholder: false,
    };
    let (mut lat, mut lon) = (None, None);
    while let Some(flag) = args.next() {
        if flag == "--placeholder" {
            options.placeholder = true;
            continue;
        }
        if flag == "-h" || flag == "--help" {
            println!("{USAGE}");
            return Ok(());
        }
        let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
        let number = || value.parse::<f64>().map_err(|e| format!("{flag}: {e}"));
        match flag.as_str() {
            "--radius-km" => options.radius_km = Some(number()?),
            "--seed" => options.seed = number()? as u64,
            "--cells" => options.cells = Some(number()? as u32),
            "--count" => options.count = number()? as usize,
            "--latitude" => lat = Some(number()?),
            "--longitude" => lon = Some(number()?),
            other => return Err(format!("unknown option {other}\n\n{USAGE}")),
        }
    }
    if let (Some(a), Some(b)) = (lat, lon) {
        options.start = Some((a, b));
    }

    let mut planet = PlanetParams::default();
    if let Some(r) = options.radius_km {
        planet = planet.with_radius_km(r);
    }
    if let Some(c) = options.cells {
        planet.atlas.cells_per_face = c;
    }
    planet.validate().map_err(|e| e.to_string())?;
    let atlas = if options.placeholder {
        PlanetAtlas::placeholder(options.seed, &planet)
    } else {
        let dir = PlanetAtlas::default_cache_dir();
        PlanetAtlas::load_or_build(
            dir.as_deref(),
            options.seed,
            &planet,
            std::thread::available_parallelism().map_or(1, |n| n.get()),
            &AtlasProgress::default(),
        )
        .0
    };
    let radius_m = planet.radius_m();

    // Body fixed axes: +Y north, +X the prime meridian, east towards -Z.
    let lat_lon = |d: DVec3| {
        let d = d.normalize();
        (
            d.y.clamp(-1.0, 1.0).asin().to_degrees(),
            (-d.z).atan2(d.x).to_degrees(),
        )
    };

    if let Some((lat_deg, lon_deg)) = options.start {
        let (lat, lon) = (lat_deg.to_radians(), lon_deg.to_radians());
        let start = DVec3::new(lat.cos() * lon.cos(), lat.sin(), -lat.cos() * lon.sin());
        let mut nearest = f64::MAX;
        for river in atlas.rivers() {
            for p in &river.points {
                nearest = nearest.min((p.dir - start).length() * radius_m);
            }
        }
        println!(
            "start {lat_deg:.3}, {lon_deg:.3}: elevation {:.0} m, nearest river point {:.1} km",
            atlas.elevation_m(start),
            nearest / 1000.0
        );
    }

    // Every river point with its width and the highest atlas elevation within 15 km, sampled on
    // a small ring; the score prefers wide rivers under high ground.
    let ring_m = 15_000.0;
    let mut candidates: Vec<(f64, DVec3, f32, f64, f64)> = Vec::new();
    for river in atlas.rivers() {
        for p in river.points.iter().step_by(3) {
            if f64::from(p.width_m) < 40.0 || f64::from(p.level_m) < 0.0 {
                continue;
            }
            let (east, north) = tangent_axes(p.dir);
            let mut highest = f64::MIN;
            for k in 0..16 {
                let a = f64::from(k) / 16.0 * std::f64::consts::TAU;
                for r in [0.5, 1.0] {
                    let d = (p.dir + (east * a.cos() + north * a.sin()) * (r * ring_m / radius_m))
                        .normalize();
                    highest = highest.max(atlas.elevation_m(d));
                }
            }
            let here = f64::from(p.level_m);
            let relief = highest - here;
            let score = relief + 10.0 * f64::from(p.width_m).sqrt();
            candidates.push((score, p.dir, p.width_m, here, highest));
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("best river valley viewpoints (river level, highest ground within 15 km):");
    let mut shown = 0;
    let mut taken: Vec<DVec3> = Vec::new();
    for (score, dir, width, here, highest) in candidates {
        if taken
            .iter()
            .any(|t| (*t - dir).length() * radius_m < 100_000.0)
        {
            continue;
        }
        taken.push(dir);
        let (lat, lon) = lat_lon(dir);
        println!(
            "  --latitude {lat:.3} --longitude {lon:.3}   river {width:.0} m wide at {here:.0} m, ground to {highest:.0} m (score {score:.0})"
        );
        shown += 1;
        if shown >= options.count {
            break;
        }
    }
    Ok(())
}

fn tangent_axes(up: DVec3) -> (DVec3, DVec3) {
    let east = DVec3::Y.cross(up).normalize_or(DVec3::X);
    let north = up.cross(east).normalize_or(DVec3::Z);
    (east, north)
}
