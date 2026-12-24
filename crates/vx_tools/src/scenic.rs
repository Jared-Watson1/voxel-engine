//! `vx_tools scenic`: places on the atlas worth standing at, for the milestone screenshots and
//! a spawn choice. Scores every river point by the relief within a radius (snow peaks over a
//! valley) and the river's width, moves the viewpoint onto the valley side so the river is in
//! front of the camera, and prints the game flags (latitude, longitude, heading towards the
//! river). `--shore` lists coasts instead, facing the sea. With a start position it also prints
//! the distance to the nearest river point.

use std::sync::Arc;

use glam::DVec3;
use vx_core::PlanetParams;
use vx_worldgen::{AtlasProgress, Flora, FloraSite, LakeType, PlanetAtlas, PlanetSampler, Species};

const USAGE: &str = "\
USAGE: vx_tools scenic [--planet <name>] [--radius-km <km>] [--seed <n>] [--cells <n>]
                       [--count <n>] [--shore] [--lakes] [--flora] [--confluences] [--falls]
                       [--latitude <deg> --longitude <deg>]
                       [--placeholder] [--atlas-dir <dir>]

Prints the best river valley viewpoints (a wide river with the highest ground within 15 km) as
game flags: the camera stands on the valley side facing the river. --shore lists coast
viewpoints facing the sea. --lakes lists the largest lakes of every type (D56), each from its
shore and from the air. --flora lists places by their vegetation (D59): broadleaf and
conifer forest, the conifers at the tree line, grassland and dry land. --confluences lists
places where a river joins another, --falls the steepest reaches (D52), both as a view from
300 m up looking down at the place. With a start position,
the distance to the nearest river point. --planet reads a preset from assets/config/planets/
(D69) in place of the design default planet.";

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
    planet: Option<String>,
    atlas_dir: Option<std::path::PathBuf>,
    seed: u64,
    cells: Option<u32>,
    count: usize,
    start: Option<(f64, f64)>,
    shore: bool,
    lakes: bool,
    flora: bool,
    confluences: bool,
    falls: bool,
    placeholder: bool,
}

pub fn run(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let mut options = Options {
        radius_km: None,
        planet: None,
        atlas_dir: None,
        seed: 1,
        cells: None,
        count: 8,
        start: None,
        shore: false,
        lakes: false,
        flora: false,
        confluences: false,
        falls: false,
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
            "--lakes" => {
                options.lakes = true;
                continue;
            }
            "--confluences" => {
                options.confluences = true;
                continue;
            }
            "--falls" => {
                options.falls = true;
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
            "--planet" => options.planet = Some(value.clone()),
            "--atlas-dir" => options.atlas_dir = Some(value.clone().into()),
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

    let mut planet = match &options.planet {
        Some(name) => PlanetParams::load_preset(name).map_err(|e| format!("planet {name}: {e}"))?,
        None => PlanetParams::default(),
    };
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
        let dir = options
            .atlas_dir
            .clone()
            .or_else(PlanetAtlas::default_cache_dir);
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
    } else if options.confluences {
        confluences(&atlas, radius_m, options.count);
    } else if options.falls {
        falls(&atlas, radius_m, options.count);
    } else if options.lakes {
        let sampler = PlanetSampler::new(options.seed, &planet, 1.0, Arc::new(atlas));
        lakes(&sampler, radius_m, options.count);
        marshes(&sampler, radius_m, options.count);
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

/// Farthest shore a lake viewpoint looks for, and its step, metres.
const LAKE_REACH_M: f64 = 40_000.0;
const LAKE_STEP_M: f64 = 25.0;

/// The largest lakes of every type (D56): the atlas temperature, the depth of the atlas bed under
/// the level, and two sets of game flags, standing on the shore across the longest stretch of water
/// from the lake's deepest node and from the air over that shore.
fn lakes(sampler: &PlanetSampler, radius_m: f64, count: usize) {
    let atlas = sampler.atlas();
    let table = atlas.lake_table();
    let mut deepest = vec![(f64::MIN, DVec3::Y); table.len()];
    let mut middle = vec![DVec3::ZERO; table.len()];
    atlas.for_each_lake_node(|lake, dir| {
        let depth = f64::from(table[lake as usize].level_m) - atlas.elevation_m(dir);
        if depth > deepest[lake as usize].0 {
            deepest[lake as usize] = (depth, dir);
        }
        middle[lake as usize] += dir;
    });
    let frozen: Vec<bool> = (0..table.len())
        .map(|id| atlas.lake_is_frozen(id as u32))
        .collect();
    let groups = LakeType::ALL
        .map(|kind| (kind.name(), Some(kind)))
        .into_iter()
        .chain([("frozen", None)]);
    for (name, kind) in groups {
        let mut ids: Vec<usize> = (0..table.len())
            .filter(|&id| kind.map_or(frozen[id], |k| table[id].kind == k && !frozen[id]))
            .collect();
        ids.sort_by(|&a, &b| table[b].area_m2.total_cmp(&table[a].area_m2));
        println!("{name} ({}):", ids.len());
        for &id in ids.iter().take(count) {
            let level = f64::from(table[id].level_m);
            let salt = table[id].kind == LakeType::Playa;
            let (depth, centre) = deepest[id];
            let centre = if salt {
                middle[id].normalize_or(centre)
            } else {
                centre
            };
            let (east, north) = tangent_axes(centre);
            let mut best: Option<(f64, DVec3)> = None;
            for k in 0..16 {
                let a = f64::from(k) / 16.0 * std::f64::consts::TAU;
                let side = east * a.cos() + north * a.sin();
                let mut m = 0.0;
                while m < LAKE_REACH_M {
                    let d = (centre + side * (m / radius_m)).normalize();
                    // A salt flat lies on a floor as level as itself.
                    let ashore = if salt {
                        atlas.lake_at(d) != Some(id as u32)
                    } else {
                        sampler.height_m(d) > level + 1.0
                    };
                    if ashore {
                        break;
                    }
                    m += LAKE_STEP_M;
                }
                if m < LAKE_REACH_M && best.is_none_or(|b| m > b.0) {
                    let stand = centre + side * ((m + LAKE_STEP_M) / radius_m);
                    best = Some((m, stand.normalize()));
                }
            }
            let (across, stand) = best.unwrap_or((0.0, centre));
            let (lat, lon) = lat_lon(stand);
            println!(
                "  --latitude {lat:.4} --longitude {lon:.4} --heading {:.0}   {:.1} km^2 at {level:.0} m, {depth:.0} m deep, {:.1} C, water for {:.1} km",
                heading_deg(stand, centre),
                f64::from(table[id].area_m2) / 1.0e6,
                atlas.sample(centre).temperature_c,
                across / 1.0e3,
            );
        }
    }
}

/// Marsh ground: level, wet and near the drainage at a place and all around it, the wettest first
/// and at least [`SPACING_M`] apart, printed as game flags with the heading down the slope.
fn marshes(sampler: &PlanetSampler, radius_m: f64, count: usize) {
    const PROBE_M: f64 = 250.0;
    let atlas = sampler.atlas();
    let marsh_hand_m = sampler.params().terrain.marsh_hand_m;
    let samples = 200_000;
    let golden_angle = std::f64::consts::PI * (3.0 - 5.0f64.sqrt());
    let mut found: Vec<(f64, DVec3, f64, f64)> = Vec::new();
    for i in 0..samples {
        let y = 1.0 - 2.0 * (i as f64 + 0.5) / samples as f64;
        let ring = (1.0 - y * y).sqrt();
        let a = golden_angle * i as f64;
        let d = DVec3::new(ring * a.cos(), y, ring * a.sin());
        let climate = atlas.sample(d);
        let low = |d: DVec3| atlas.hydro_sample(d).hand_m < 0.5 * marsh_hand_m;
        if climate.moisture < 0.75 || climate.temperature_c < 4.0 || !low(d) {
            continue;
        }
        let here = sampler.height_m(d);
        let (east, north) = tangent_axes(d);
        let ring = [0.0f64, 1.0, 2.0, 3.0].map(|k| {
            let a = k * std::f64::consts::FRAC_PI_2;
            (d + (east * a.cos() + north * a.sin()) * (PROBE_M / radius_m)).normalize()
        });
        let heights = ring.map(|p| sampler.height_m(p));
        let steepest = heights.iter().fold(0.0f64, |m, h| m.max((h - here).abs()));
        if here < 2.0 || steepest > 8.0 || !ring.iter().all(|&p| low(p)) {
            continue;
        }
        let lowest = (0..4).min_by(|&a, &b| heights[a].total_cmp(&heights[b]));
        let heading = heading_deg(d, ring[lowest.unwrap_or(0)]);
        found.push((climate.moisture, d, heading, climate.temperature_c));
    }
    found.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("marsh ({} of {samples} places):", found.len());
    let mut kept: Vec<DVec3> = Vec::new();
    for (moisture, d, heading, temperature_c) in found {
        if kept.len() >= count {
            break;
        }
        if kept
            .iter()
            .all(|k| (*k - d).length() * radius_m >= SPACING_M)
        {
            kept.push(d);
            let (lat, lon) = lat_lon(d);
            println!(
                "  --latitude {lat:.4} --longitude {lon:.4} --heading {heading:.0}   moisture {moisture:.2}, {temperature_c:.1} C"
            );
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
    forest_edges(sampler, flora, radius_m, count, &sites);
}

/// Clearings in wet forest land (D71) facing the nearest forest edge: a site without trees whose
/// probes at 80 to 200 m along one of 16 headings reach a closed stand, printed with the heading
/// towards it.
fn forest_edges(
    sampler: &PlanetSampler,
    flora: &Flora,
    radius_m: f64,
    count: usize,
    sites: &[(DVec3, FloraSite)],
) {
    println!("forest edges (from a clearing):");
    let mut kept: Vec<DVec3> = Vec::new();
    for (d, s) in sites {
        if kept.len() >= count {
            break;
        }
        let wet_clearing = s.tree_cover < 0.02
            && s.ground == "grass"
            && s.moisture > 0.6
            && matches!(s.tree, Species::Broadleaf | Species::Conifer);
        if !wet_clearing
            || kept
                .iter()
                .any(|k| (*k - *d).length() * radius_m < SPACING_M)
        {
            continue;
        }
        let east = DVec3::Y.cross(*d).normalize_or(DVec3::X);
        let north = d.cross(east);
        let found = (0..16).find_map(|k| {
            let a = std::f64::consts::TAU * f64::from(k) / 16.0;
            let towards = east * a.sin() + north * a.cos();
            [80.0, 120.0, 160.0, 200.0].iter().find_map(|&m| {
                let p = (*d + towards * (m / radius_m)).normalize();
                let there = flora.describe(sampler, p);
                (there.tree_cover > 0.7 && there.slope < 0.3).then_some((p, m, there))
            })
        });
        let Some((edge, metres, there)) = found else {
            continue;
        };
        kept.push(*d);
        let (lat, lon) = lat_lon(*d);
        println!(
            "  --latitude {lat:.4} --longitude {lon:.4} --heading {:.0}   {:?} stand of age {:.2} at {metres:.0} m, {:.1} C, moisture {:.2}",
            heading_deg(*d, edge),
            there.tree,
            there.stand_age,
            there.temperature_c,
            there.moisture
        );
    }
}

/// Height in metres above the place from which the confluence and fall views look down.
const OVERVIEW_ALTITUDE_M: f64 = 300.0;
/// Pitch in degrees of those views: from `OVERVIEW_ALTITUDE_M` up, the place lies about
/// `OVERVIEW_ALTITUDE_M / tan(25)` (640 m) ahead.
const OVERVIEW_PITCH_DEG: f64 = -25.0;

/// Prints the game flags of a view from [`OVERVIEW_ALTITUDE_M`] up at `place`, looking along
/// `towards` (a direction near `place`), followed by `note`.
fn print_overview(place: DVec3, towards: DVec3, radius_m: f64, note: &str) {
    let back_m = OVERVIEW_ALTITUDE_M / (-OVERVIEW_PITCH_DEG).to_radians().tan();
    let along = (towards - place * towards.dot(place)).normalize_or(DVec3::X);
    let stand = (place - along * (back_m / radius_m)).normalize();
    let (lat, lon) = lat_lon(stand);
    println!(
        "--latitude {lat:.4} --longitude {lon:.4} --heading {:.0} --altitude {:.1} --pitch {OVERVIEW_PITCH_DEG:.0}   {note}",
        heading_deg(stand, place),
        OVERVIEW_ALTITUDE_M / 1000.0
    );
}

/// Places where a river ends on a point of another (a confluence, D52), the widest pairs first,
/// seen from the tributary's side.
fn confluences(atlas: &PlanetAtlas, radius_m: f64, count: usize) {
    let rivers = atlas.rivers();
    let mut candidates: Vec<(f64, DVec3, DVec3, f32, f32, f32)> = Vec::new();
    for (index, river) in rivers.iter().enumerate() {
        let [.., before, last] = river.points.as_slice() else {
            continue;
        };
        if last.level_m <= 0.0 {
            continue;
        }
        let main = rivers
            .iter()
            .enumerate()
            .filter(|(other, _)| *other != index)
            .find_map(|(_, r)| {
                r.points
                    .iter()
                    .find(|p| (p.dir - last.dir).length() * radius_m < 1.0)
            });
        if let Some(main) = main {
            let score = f64::from(before.width_m.min(main.width_m));
            candidates.push((
                score,
                last.dir,
                before.dir,
                before.width_m,
                main.width_m,
                last.level_m,
            ));
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("confluences (from 300 m up, looking down the tributary at the join):");
    let mut taken: Vec<DVec3> = Vec::new();
    for (_, place, upstream, tributary, main, level) in candidates {
        if taken.len() >= count {
            break;
        }
        if taken
            .iter()
            .any(|t| (*t - place).length() * radius_m < SPACING_M)
        {
            continue;
        }
        taken.push(place);
        let towards = (place + (place - upstream)).normalize();
        print_overview(
            place,
            towards,
            radius_m,
            &format!("tributary {tributary:.0} m into {main:.0} m at {level:.0} m"),
        );
    }
}

/// The steepest river segments above the sea (the falls and cascades of D52, D53), seen from
/// upstream.
fn falls(atlas: &PlanetAtlas, radius_m: f64, count: usize) {
    let mut candidates: Vec<(f64, DVec3, DVec3, f32, f32)> = Vec::new();
    for river in atlas.rivers() {
        for w in river.points.windows(2) {
            let (a, b) = (w[0], w[1]);
            let length_m = (b.dir - a.dir).length() * radius_m;
            if b.level_m <= 0.0 || length_m <= 0.0 {
                continue;
            }
            let slope = f64::from(a.level_m - b.level_m) / length_m;
            let mid = (a.dir + b.dir).normalize();
            candidates.push((slope, mid, b.dir, a.width_m, a.level_m));
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("steepest reaches (from 300 m up, looking downstream):");
    let mut taken: Vec<DVec3> = Vec::new();
    for (slope, place, downstream, width, level) in candidates {
        if taken.len() >= count {
            break;
        }
        if taken
            .iter()
            .any(|t| (*t - place).length() * radius_m < SPACING_M)
        {
            continue;
        }
        taken.push(place);
        print_overview(
            place,
            downstream,
            radius_m,
            &format!(
                "slope {:.1} %, {width:.0} m wide from {level:.0} m",
                100.0 * slope
            ),
        );
    }
}

/// Body fixed axes: +Y north, +X the prime meridian, east towards -Z.
pub(crate) fn direction(lat_deg: f64, lon_deg: f64) -> DVec3 {
    let (lat, lon) = (lat_deg.to_radians(), lon_deg.to_radians());
    DVec3::new(lat.cos() * lon.cos(), lat.sin(), -lat.cos() * lon.sin())
}

pub(crate) fn lat_lon(d: DVec3) -> (f64, f64) {
    let d = d.normalize();
    (
        d.y.clamp(-1.0, 1.0).asin().to_degrees(),
        (-d.z).atan2(d.x).to_degrees(),
    )
}

/// Heading clockwise from north at `from` towards `to`, degrees in 0 to 360.
pub(crate) fn heading_deg(from: DVec3, to: DVec3) -> f64 {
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
