//! `vx_tools scenic`: places on the atlas worth standing at, for the milestone screenshots and
//! a spawn choice. Scores every river point by the relief within a radius (snow peaks over a
//! valley) and the river's width, moves the viewpoint onto the valley side so the river is in
//! front of the camera, and prints the game flags (latitude, longitude, heading towards the
//! river). `--shore` lists coasts instead, facing the sea. With a start position it also prints
//! the distance to the nearest river point.

use std::sync::Arc;

use glam::DVec3;
use vx_core::PlanetParams;
use vx_worldgen::{AtlasProgress, Flora, FloraSite, PlanetAtlas, PlanetSampler, Species};

const USAGE: &str = "\
USAGE: vx_tools scenic [--radius-km <km>] [--seed <n>] [--cells <n>] [--count <n>] [--shore]
                       [--flora] [--latitude <deg> --longitude <deg>] [--placeholder]

Prints the best river valley viewpoints (a wide river with the highest ground within 15 km) as
game flags: the camera stands on the valley side facing the river. --shore lists coast
viewpoints facing the sea. --flora lists places by their vegetation (D59): broadleaf and
conifer forest, the conifers at the tree line, grassland and dry land. With a start position,
the distance to the nearest river point.";

/// Ring over which the relief around a river point is measured.
const RING_M: f64 = 15_000.0;
/// Candidates closer than this to a better one are left out.
const SPACING_M: f64 = 100_000.0;
/// Shore viewpoints stand between these atlas elevations: the shape noise on plains moves the
/// ground by tens of metres, so a node at a few metres can lie under the sea in the game.
const SHORE_MIN_M: f64 = 25.0;
const SHORE_MAX_M: f64 = 70.0;

struct Options {
    radius_km: Option<f64>,
    seed: u64,
    cells: Option<u32>,
    count: usize,
    start: Option<(f64, f64)>,
    shore: bool,
    flora: bool,
    placeholder: bool,
}

pub fn run(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let mut options = Options {
        radius_km: None,
        seed: 1,
        cells: None,
        count: 8,
        start: None,
        shore: false,
        flora: false,
        placeholder: false,
    };
    let (mut lat, mut lon) = (None, None);
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--placeholder" => {
                options.placeholder = true;
                continue;
            }
            "--flora" => {
                options.flora = true;
                continue;
            }
            "--shore" => {
                options.shore = true;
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

    if let Some((lat_deg, lon_deg)) = options.start {
        let start = direction(lat_deg, lon_deg);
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

    if options.flora {
        let sampler = PlanetSampler::new(options.seed, &planet, 1.0, Arc::new(atlas));
        let flora = Flora::new(options.seed, &planet.flora);
        flora_sites(&sampler, &flora, radius_m, options.count);
    } else if options.shore {
        let sampler = PlanetSampler::new(options.seed, &planet, 1.0, Arc::new(atlas));
        shores(&sampler, radius_m, options.count);
    } else {
        valleys(&atlas, &planet, radius_m, options.count);
    }
    Ok(())
}

/// River points scored by the relief within [`RING_M`] and the river's width; the viewpoint
/// stands on the valley side away from the highest ground and faces it, so the river crosses
/// the foreground under the peaks.
fn valleys(atlas: &PlanetAtlas, planet: &PlanetParams, radius_m: f64, count: usize) {
    let mut candidates: Vec<(f64, DVec3, DVec3, f32, f64, f64)> = Vec::new();
    for river in atlas.rivers() {
        for p in river.points.iter().step_by(3) {
            if f64::from(p.width_m) < 40.0 || f64::from(p.level_m) < 0.0 {
                continue;
            }
            let (east, north) = tangent_axes(p.dir);
            let mut highest = (f64::MIN, east);
            for k in 0..16 {
                let a = f64::from(k) / 16.0 * std::f64::consts::TAU;
                let side = east * a.cos() + north * a.sin();
                for r in [0.5, 1.0] {
                    let d = (p.dir + side * (r * RING_M / radius_m)).normalize();
                    let e = atlas.elevation_m(d);
                    if e > highest.0 {
                        highest = (e, side);
                    }
                }
            }
            let here = f64::from(p.level_m);
            let relief = highest.0 - here;
            let score = relief + 10.0 * f64::from(p.width_m).sqrt();
            // Stand on the valley side opposite the high ground, past the channel.
            let stand_m = 0.5 * f64::from(p.width_m) * planet.terrain.valley_width_factor * 0.6;
            let stand = (p.dir - highest.1 * (stand_m / radius_m)).normalize();
            let peaks = (p.dir + highest.1 * (RING_M / radius_m)).normalize();
            candidates.push((score, stand, peaks, p.width_m, here, highest.0));
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("river valley viewpoints (on the valley side, the river in front, facing the peaks):");
    let mut shown = 0;
    let mut taken: Vec<DVec3> = Vec::new();
    for (score, stand, peaks, width, here, highest) in candidates {
        if taken
            .iter()
            .any(|t| (*t - stand).length() * radius_m < SPACING_M)
        {
            continue;
        }
        taken.push(stand);
        let (lat, lon) = lat_lon(stand);
        let heading = heading_deg(stand, peaks);
        println!(
            "--latitude {lat:.4} --longitude {lon:.4} --heading {heading:.0}   river {width:.0} m wide at {here:.0} m, ground to {highest:.0} m within {:.0} km (score {score:.0})",
            RING_M / 1000.0
        );
        shown += 1;
        if shown >= count {
            break;
        }
    }
}

/// Coast viewpoints: atlas land nodes near the sea, then walked towards the sea on the true
/// terrain (noise included) until the water's edge, standing a little back from it, facing it.
fn shores(sampler: &PlanetSampler, radius_m: f64, count: usize) {
    let atlas = sampler.atlas();
    let n = atlas.cells_per_face() as i32;
    let step = (n / 128).max(1);
    let mut candidates: Vec<(f64, DVec3, DVec3)> = Vec::new();
    for face in 0..6u8 {
        for j in (0..=n).step_by(step as usize) {
            for i in (0..=n).step_by(step as usize) {
                let dir = node_direction(face, n, i, j);
                let e = atlas.elevation_m(dir);
                if !(SHORE_MIN_M..=SHORE_MAX_M).contains(&e) {
                    continue;
                }
                let (east, north) = tangent_axes(dir);
                let cell_m = std::f64::consts::FRAC_PI_2 * radius_m / f64::from(n);
                let mut sea = 0.0;
                let mut towards = DVec3::ZERO;
                for k in 0..16 {
                    let a = f64::from(k) / 16.0 * std::f64::consts::TAU;
                    let side = east * a.cos() + north * a.sin();
                    for r in [1.0, 2.0, 4.0] {
                        let d = (dir + side * (r * cell_m / radius_m)).normalize();
                        if atlas.elevation_m(d) < 0.0 {
                            sea += 1.0;
                            towards += side;
                        }
                    }
                }
                if sea >= 8.0 && towards.length_squared() > 0.0 {
                    // Walk towards the sea on the true terrain in 25 m steps; the viewpoint is
                    // up to a kilometre back from the first point under the water, on ground
                    // above 1.5 m.
                    let towards = towards.normalize();
                    let at = |step: i32| {
                        (dir + towards * (f64::from(step) * 25.0 / radius_m)).normalize()
                    };
                    let Some(edge) = (1..=600).find(|&step| sampler.height_m(at(step)) < 0.0)
                    else {
                        continue;
                    };
                    let Some(stand) = (4..=40)
                        .step_by(2)
                        .map(|back| edge - back)
                        .take_while(|&s| s > 0)
                        .map(at)
                        .find(|&d| sampler.height_m(d) > 1.5)
                    else {
                        continue;
                    };
                    let target = (stand + towards * (2000.0 / radius_m)).normalize();
                    candidates.push((sea, stand, target));
                }
            }
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("shore viewpoints (facing the sea):");
    let mut shown = 0;
    let mut taken: Vec<DVec3> = Vec::new();
    for (sea, stand, target) in candidates {
        if taken
            .iter()
            .any(|t| (*t - stand).length() * radius_m < SPACING_M)
        {
            continue;
        }
        taken.push(stand);
        let (lat, lon) = lat_lon(stand);
        println!(
            "--latitude {lat:.4} --longitude {lon:.4} --heading {:.0}   sea in {sea:.0} of 48 probes",
            heading_deg(stand, target)
        );
        shown += 1;
        if shown >= count {
            break;
        }
    }
}

/// Places by vegetation (D59) over a Fibonacci sphere of directions, on gentle ground, each
/// kind's best first and at least [`SPACING_M`] apart, printed as game flags.
fn flora_sites(sampler: &PlanetSampler, flora: &Flora, radius_m: f64, count: usize) {
    type Want = fn(&FloraSite) -> Option<f64>;
    let kinds: [(&str, Want); 5] = [
        ("broadleaf forest", |s| {
            (s.tree == Species::Broadleaf && s.ground == "grass").then_some(s.tree_cover)
        }),
        ("conifer forest", |s| {
            (s.tree == Species::Conifer && s.ground == "grass").then_some(s.tree_cover)
        }),
        ("conifers at the tree line", |s| {
            (s.tree == Species::Conifer && (0.2..0.7).contains(&s.tree_cover))
                .then_some(1.0 - (s.tree_cover - 0.45).abs())
        }),
        ("grassland", |s| {
            (s.tree_cover < 0.08 && matches!(s.ground, "grass" | "dry grass"))
                .then_some(1.0 - (s.moisture - 0.45).abs())
        }),
        ("dry land", |s| {
            (matches!(s.tree, Species::Acacia | Species::Cactus) && s.tree_cover < 0.6)
                .then_some(s.temperature_c / 40.0)
        }),
    ];
    let samples = 60_000;
    let golden_angle = std::f64::consts::PI * (3.0 - 5.0f64.sqrt());
    let sites: Vec<(DVec3, FloraSite)> = (0..samples)
        .map(|i| {
            let y = 1.0 - 2.0 * (i as f64 + 0.5) / samples as f64;
            let ring = (1.0 - y * y).sqrt();
            let a = golden_angle * i as f64;
            let d = DVec3::new(ring * a.cos(), y, ring * a.sin());
            (d, flora.describe(sampler, d))
        })
        .filter(|(_, s)| s.slope < 0.25 && s.altitude_m > 5.0)
        .collect();
    for (name, want) in kinds {
        let mut scored: Vec<(f64, DVec3, FloraSite)> = sites
            .iter()
            .filter_map(|(d, s)| want(s).map(|score| (score, *d, *s)))
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut kept: Vec<DVec3> = Vec::new();
        println!("{name}:");
        for (_, d, s) in scored {
            if kept.len() >= count {
                break;
            }
            if kept
                .iter()
                .any(|k| (*k - d).length() * radius_m < SPACING_M)
            {
                continue;
            }
            kept.push(d);
            let (lat, lon) = lat_lon(d);
            println!(
                "  --latitude {lat:.3} --longitude {lon:.3}   {:?} cover {:.2}, {}, {:.1} C (growing {:.1}), moisture {:.2}, {:.0} m",
                s.tree,
                s.tree_cover,
                s.ground,
                s.temperature_c,
                s.growing_c,
                s.moisture,
                s.altitude_m
            );
        }
    }
}

/// Body fixed axes: +Y north, +X the prime meridian, east towards -Z.
fn direction(lat_deg: f64, lon_deg: f64) -> DVec3 {
    let (lat, lon) = (lat_deg.to_radians(), lon_deg.to_radians());
    DVec3::new(lat.cos() * lon.cos(), lat.sin(), -lat.cos() * lon.sin())
}

fn lat_lon(d: DVec3) -> (f64, f64) {
    let d = d.normalize();
    (
        d.y.clamp(-1.0, 1.0).asin().to_degrees(),
        (-d.z).atan2(d.x).to_degrees(),
    )
}

/// Heading clockwise from north at `from` towards `to`, degrees in 0 to 360.
fn heading_deg(from: DVec3, to: DVec3) -> f64 {
    let (east, north) = tangent_axes(from);
    let v = to - from * to.dot(from);
    east.dot(v)
        .atan2(north.dot(v))
        .to_degrees()
        .rem_euclid(360.0)
}

fn tangent_axes(up: DVec3) -> (DVec3, DVec3) {
    let east = DVec3::Y.cross(up).normalize_or(DVec3::X);
    let north = up.cross(east).normalize_or(DVec3::Z);
    (east, north)
}

/// Unit direction of node `(i, j)` of `face` on an atlas grid of `cells` cells (the rational
/// cube sphere map of `vx_worldgen`, mirrored here for the shore scan).
fn node_direction(face: u8, cells: i32, i: i32, j: i32) -> DVec3 {
    let grid = |k: i32| f64::from(2 * k - cells) / f64::from(cells);
    let gnomonic = |a: f64| 4.0 * a / (5.0 - a.abs());
    let (x, y) = (gnomonic(grid(i)), gnomonic(grid(j)));
    let major = (face / 2) as usize;
    let sign = if face.is_multiple_of(2) { 1.0 } else { -1.0 };
    let (u, v) = ((major + 1) % 3, (major + 2) % 3);
    let mut q = DVec3::ZERO;
    q[major] = sign;
    q[u] = x;
    q[v] = y;
    q.normalize()
}
