//! `vx_tools atlas`: builds or loads the planet atlas (D31), prints its stage times, statistics
//! and a BENCH-ATLAS line, and writes equirectangular PNGs of its channels (engineering rule 5:
//! the atlas is measured and looked at, not guessed at).

use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::time::Instant;

use glam::DVec3;
use vx_core::PlanetParams;
use vx_worldgen::{
    AtlasProgress, AtlasReport, AtlasSample, AtlasStage, Biome, Discovery, HydroSample, LakeType,
    LandmarkKind, PlanetAtlas, ProvinceKind,
};

const WIDTH: usize = 2048;
const HEIGHT: usize = 1024;

const CHANNELS: [&str; 22] = [
    "elevation",
    "rivers",
    "water",
    "biome",
    "temperature",
    "moisture",
    "roughness",
    "hardness",
    "coast",
    "plates",
    "boundaries",
    "uplift",
    "precipitation",
    "discharge",
    "area",
    "flow",
    "hand",
    "slope",
    "strahler",
    "lakes",
    "provinces",
    "landmarks",
];

struct Options {
    radius_km: Option<f64>,
    /// Planet preset from `assets/config/planets/` (D69) in place of the design default.
    planet: Option<String>,
    seed: u64,
    cells: Option<u32>,
    precipitation_erosion: Option<f64>,
    threads: usize,
    out: PathBuf,
    channel: String,
    cache: bool,
    placeholder: bool,
    /// Centre longitude and latitude and the width of the view in degrees.
    view: (f64, f64, f64),
}

pub fn run(args: impl Iterator<Item = String>) -> Result<(), String> {
    let options = parse(args)?;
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
    if let Some(s) = options.precipitation_erosion {
        planet.atlas.precipitation_erosion = s;
    }
    planet.validate().map_err(|e| e.to_string())?;

    let progress = AtlasProgress::default();
    let wall = Instant::now();
    let (atlas, report) = if options.placeholder {
        let atlas = PlanetAtlas::placeholder(options.seed, &planet);
        let total_ms = wall.elapsed().as_secs_f64() * 1e3;
        (
            atlas,
            AtlasReport {
                cached: false,
                total_ms,
                stage_ms: Vec::new(),
            },
        )
    } else if options.cache {
        let dir = PlanetAtlas::default_cache_dir();
        PlanetAtlas::load_or_build(
            dir.as_deref(),
            options.seed,
            &planet,
            options.threads,
            &progress,
        )
    } else {
        PlanetAtlas::build_with_report(options.seed, &planet, options.threads, &progress)
    };
    let wall_ms = wall.elapsed().as_secs_f64() * 1e3;

    let stats = atlas.stats();
    println!(
        "atlas: radius {} km, {} cells per face, seed {}, {} threads, {} in {:.0} ms (wall {:.0} ms)",
        planet.radius_km,
        atlas.cells_per_face(),
        options.seed,
        options.threads,
        if options.placeholder {
            "placeholder"
        } else if report.cached {
            "loaded"
        } else {
            "built"
        },
        report.total_ms,
        wall_ms
    );
    for (stage, ms) in &report.stage_ms {
        println!("  {:<10} {ms:>9.1} ms", stage.name());
    }
    println!(
        "  land {:.2} %, {} continents, {} rivers, {} lakes, elevation {:.0} to {:.0} m",
        100.0 * stats.land_fraction,
        stats.continents,
        stats.rivers,
        stats.lakes,
        stats.min_elevation_m,
        stats.max_elevation_m
    );
    let biomes: Vec<String> = Biome::ALL
        .iter()
        .map(|b| {
            format!(
                "{} {:.1} %",
                b.name(),
                100.0 * stats.biome_fractions[*b as usize]
            )
        })
        .collect();
    println!("  biomes: {}", biomes.join(", "));
    let points: usize = atlas.rivers().iter().map(|r| r.points.len()).sum();
    let widest = atlas
        .rivers()
        .iter()
        .flat_map(|r| r.points.iter())
        .fold(0.0f32, |w, p| w.max(p.width_m));
    println!("  river points {points}, widest {widest:.0} m");
    let mut decades = [0usize; 5];
    for p in atlas.rivers().iter().flat_map(|r| r.points.iter()) {
        let k = match p.width_m {
            w if w < 1.0 => 0,
            w if w < 10.0 => 1,
            w if w < 100.0 => 2,
            w if w < 150.0 => 3,
            _ => 4,
        };
        decades[k] += 1;
    }
    println!(
        "  river points by width: under 1 m {}, 1 to 10 m {}, 10 to 100 m {}, 100 to 150 m {}, at the cap {}",
        decades[0], decades[1], decades[2], decades[3], decades[4]
    );
    let (mut q_min, mut q_max) = (f32::MAX, 0.0f32);
    for p in atlas.rivers().iter().flat_map(|r| r.points.iter()) {
        q_min = q_min.min(p.discharge_m3_s);
        q_max = q_max.max(p.discharge_m3_s);
    }
    println!("  river discharge {q_min:.2} to {q_max:.0} m^3/s");
    let hy = atlas.hydro_stats();
    println!(
        "  precipitation {:.2} to {:.2} m (land mean {:.2}), max strahler {}, lakes {} (area {:.0} km^2)",
        hy.precipitation_min_m,
        hy.precipitation_max_m,
        hy.land_precipitation_mean_m,
        hy.max_strahler,
        hy.lakes,
        hy.lake_area_km2
    );
    print_lakes(&atlas);
    let mut land = land_elevations(&atlas);
    if !land.is_empty() {
        land.sort_by(f64::total_cmp);
        let at = |p: f64| land[((p * land.len() as f64) as usize).min(land.len() - 1)];
        println!(
            "  land hypsometry: p10 {:.0} m, p50 {:.0} m, p90 {:.0} m, p99 {:.0} m",
            at(0.1),
            at(0.5),
            at(0.9),
            at(0.99)
        );
    }
    let stage = |s: AtlasStage| -> f64 {
        report
            .stage_ms
            .iter()
            .filter(|(st, _)| *st == s)
            .map(|(_, ms)| ms)
            .sum()
    };
    println!(
        "BENCH-ATLAS cells={} radius_km={} seed={} threads={} cached={} total_ms={:.0} plates_ms={:.0} uplift_ms={:.0} erosion_ms={:.0} drainage_ms={:.0} hydrology_ms={:.0} climate_ms={:.0} finish_ms={:.0} land_fraction={:.4} continents={} rivers={} river_points={} lakes={} precipitation_land_mean_m={:.3} max_strahler={}",
        atlas.cells_per_face(),
        planet.radius_km,
        options.seed,
        options.threads,
        report.cached,
        report.total_ms,
        stage(AtlasStage::Plates),
        stage(AtlasStage::Uplift),
        stage(AtlasStage::Erosion),
        stage(AtlasStage::Drainage),
        stage(AtlasStage::Hydrology),
        stage(AtlasStage::Climate) + stage(AtlasStage::Biomes),
        stage(AtlasStage::Finishing),
        stats.land_fraction,
        stats.continents,
        stats.rivers,
        points,
        stats.lakes,
        hy.land_precipitation_mean_m,
        hy.max_strahler
    );

    let wanted: Vec<&str> = if options.channel == "all" {
        CHANNELS.to_vec()
    } else {
        let c = CHANNELS
            .iter()
            .find(|c| **c == options.channel)
            .ok_or_else(|| format!("unknown channel {}", options.channel))?;
        vec![*c]
    };
    if wanted.is_empty() {
        return Ok(());
    }
    std::fs::create_dir_all(&options.out).map_err(|e| e.to_string())?;
    let view = View::new(options.view);
    let t0 = Instant::now();
    let samples = sample_all(&atlas, &view, options.threads);
    let hydro_channels = [
        "precipitation",
        "discharge",
        "area",
        "flow",
        "hand",
        "slope",
        "strahler",
        "lakes",
    ];
    let hydro = wanted
        .iter()
        .any(|c| hydro_channels.contains(c))
        .then(|| sample_hydro(&atlas, &view, options.threads));
    let tectonic_channels = ["plates", "boundaries", "uplift"];
    let tectonics = (!options.placeholder && wanted.iter().any(|c| tectonic_channels.contains(c)))
        .then(|| PlanetAtlas::tectonics(options.seed, &planet, options.threads));
    if let Some(t) = &tectonics {
        println!(
            "  {} plates, continental share {:.3}",
            t.plate_count(),
            t.continental_share()
        );
    }
    let discovery = Discovery::new(&atlas, &planet, options.seed);
    print_geology(&atlas, &discovery);
    for channel in &wanted {
        let image = match *channel {
            "elevation" => elevation_image(&samples, &planet, &view),
            "rivers" => {
                let mut image = elevation_image(&samples, &planet, &view);
                draw_rivers(
                    &mut image,
                    &atlas,
                    &view,
                    0.25 * planet.terrain.river_width_cap_m,
                );
                image
            }
            "water" => map(&samples, |s| {
                if s.water_level_m == 0.0 {
                    [20, 50, 120]
                } else if s.water_level_m > -1.0e30 {
                    [60, 200, 230]
                } else {
                    [70, 70, 70]
                }
            }),
            "biome" => map(&samples, |s| biome_colour(s.biome)),
            "temperature" => map(&samples, |s| ramp_temperature(s.temperature_c)),
            "moisture" => map(&samples, |s| {
                lerp3([150, 110, 60], [30, 140, 60], s.moisture as f32)
            }),
            "roughness" => map(&samples, |s| grey(s.roughness)),
            "hardness" => map(&samples, |s| grey(s.hardness)),
            "coast" => map(&samples, |s| {
                if s.elevation_m <= 0.0 {
                    [20, 50, 120]
                } else {
                    let t = (s.coast_distance_m / 500_000.0).clamp(0.0, 1.0) as f32;
                    lerp3([250, 240, 200], [120, 30, 20], t)
                }
            }),
            "precipitation" | "discharge" | "area" | "flow" | "hand" | "slope" | "strahler"
            | "lakes" => {
                let Some(hy) = &hydro else {
                    continue;
                };
                hydro_image(channel, &samples, hy, &view)
            }
            "provinces" => province_image(&atlas, &view),
            "landmarks" => {
                let mut image = elevation_image(&samples, &planet, &view);
                draw_landmarks(&mut image, &atlas, &discovery, &view);
                image
            }
            "plates" | "boundaries" | "uplift" => {
                let Some(t) = &tectonics else {
                    continue;
                };
                tectonic_image(
                    channel,
                    &view,
                    |d| t.plate_at(d),
                    |p| t.is_continental(p),
                    |d| t.boundary_at(d),
                    |d| t.uplift_at(d),
                )
            }
            _ => unreachable!(),
        };
        let path = options.out.join(format!("{channel}.png"));
        write_png(&path, &image)?;
        println!("wrote {}", path.display());
    }
    println!("images in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    Ok(())
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Options, String> {
    let mut o = Options {
        radius_km: None,
        planet: None,
        seed: 1,
        cells: None,
        precipitation_erosion: None,
        threads: std::thread::available_parallelism().map_or(1, |n| n.get().min(7)),
        out: PathBuf::from("atlas-out"),
        channel: "all".to_string(),
        cache: true,
        placeholder: false,
        view: (0.0, 0.0, 360.0),
    };
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--no-cache" => {
                o.cache = false;
                continue;
            }
            "--placeholder" => {
                o.placeholder = true;
                continue;
            }
            _ => {}
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        let bad = |e: String| format!("bad value for {flag}: {e}");
        match flag.as_str() {
            "--radius-km" => o.radius_km = Some(value.parse().map_err(|e| bad(format!("{e}")))?),
            "--planet" => o.planet = Some(value),
            "--precipitation-erosion" => {
                o.precipitation_erosion = Some(value.parse().map_err(|e| bad(format!("{e}")))?)
            }
            "--seed" => o.seed = value.parse().map_err(|e| bad(format!("{e}")))?,
            "--cells" => o.cells = Some(value.parse().map_err(|e| bad(format!("{e}")))?),
            "--threads" => {
                o.threads = value
                    .parse::<usize>()
                    .map_err(|e| bad(format!("{e}")))?
                    .max(1)
            }
            "--out" => o.out = PathBuf::from(value),
            "--channel" => o.channel = value,
            "--view" => {
                let parts: Vec<f64> = value
                    .split(',')
                    .map(|p| p.trim().parse::<f64>())
                    .collect::<Result<_, _>>()
                    .map_err(|e| bad(format!("{e}")))?;
                if parts.len() != 3 || parts[2] <= 0.0 {
                    return Err(bad("expected <lon>,<lat>,<width degrees>".to_string()));
                }
                o.view = (parts[0], parts[1], parts[2].min(360.0));
            }
            _ => return Err(format!("bad option {flag}")),
        }
    }
    Ok(o)
}

/// The window of the equirectangular image: longitude east of the prime meridian and latitude.
struct View {
    lon0: f64,
    lat0: f64,
    deg_per_px: f64,
}

impl View {
    fn new((lon, lat, width): (f64, f64, f64)) -> Self {
        let deg_per_px = width / WIDTH as f64;
        let half_h = 0.5 * deg_per_px * HEIGHT as f64;
        let lat = lat.clamp(-90.0 + half_h, 90.0 - half_h);
        Self {
            lon0: lon - 0.5 * width,
            lat0: lat + half_h,
            deg_per_px,
        }
    }

    /// Body fixed direction of pixel centre `(x, y)`: +Y north, +X the prime meridian, east
    /// towards -Z.
    fn dir(&self, x: f64, y: f64) -> DVec3 {
        let lon = (self.lon0 + (x + 0.5) * self.deg_per_px).to_radians();
        let lat = (self.lat0 - (y + 0.5) * self.deg_per_px).to_radians();
        DVec3::new(lat.cos() * lon.cos(), lat.sin(), -lat.cos() * lon.sin())
    }

    /// Pixel coordinates of a direction (x may fall outside the image).
    fn pixel(&self, d: DVec3) -> (f64, f64) {
        let lat = d.y.clamp(-1.0, 1.0).asin().to_degrees();
        let mut lon = (-d.z).atan2(d.x).to_degrees();
        while lon < self.lon0 {
            lon += 360.0;
        }
        while lon >= self.lon0 + 360.0 {
            lon -= 360.0;
        }
        (
            (lon - self.lon0) / self.deg_per_px - 0.5,
            (self.lat0 - lat) / self.deg_per_px - 0.5,
        )
    }
}

/// Land elevations at 200,000 directions of a Fibonacci sphere (equal area).
fn land_elevations(atlas: &PlanetAtlas) -> Vec<f64> {
    let n = 200_000;
    let golden = std::f64::consts::PI * (3.0 - 5.0f64.sqrt());
    (0..n)
        .filter_map(|k| {
            let y = 1.0 - (2.0 * k as f64 + 1.0) / n as f64;
            let r = (1.0 - y * y).sqrt();
            let a = golden * k as f64;
            let e = atlas.elevation_m(DVec3::new(r * a.cos(), y, r * a.sin()));
            (e > 0.0).then_some(e)
        })
        .collect()
}

fn sample_all(atlas: &PlanetAtlas, view: &View, threads: usize) -> Vec<AtlasSample> {
    let blank = atlas.sample(DVec3::Y);
    let mut out = vec![blank; WIDTH * HEIGHT];
    let rows_per = HEIGHT.div_ceil(threads.max(1));
    std::thread::scope(|scope| {
        for (chunk_index, chunk) in out.chunks_mut(rows_per * WIDTH).enumerate() {
            scope.spawn(move || {
                for (k, s) in chunk.iter_mut().enumerate() {
                    let y = chunk_index * rows_per + k / WIDTH;
                    let x = k % WIDTH;
                    *s = atlas.sample(view.dir(x as f64, y as f64));
                }
            });
        }
    });
    out
}

fn sample_hydro(atlas: &PlanetAtlas, view: &View, threads: usize) -> Vec<HydroSample> {
    let blank = atlas.hydro_sample(DVec3::Y);
    let mut out = vec![blank; WIDTH * HEIGHT];
    let rows_per = HEIGHT.div_ceil(threads.max(1));
    std::thread::scope(|scope| {
        for (chunk_index, chunk) in out.chunks_mut(rows_per * WIDTH).enumerate() {
            scope.spawn(move || {
                for (k, s) in chunk.iter_mut().enumerate() {
                    let y = chunk_index * rows_per + k / WIDTH;
                    *s = atlas.hydro_sample(view.dir((k % WIDTH) as f64, y as f64));
                }
            });
        }
    });
    out
}

/// One hydrology channel as an image; the ocean is a dark blue in all of them.
fn hydro_image(channel: &str, samples: &[AtlasSample], hy: &[HydroSample], view: &View) -> Image {
    let sea = [20, 40, 90];
    let mut image: Image = Vec::with_capacity(samples.len());
    for (k, (s, h)) in samples.iter().zip(hy).enumerate() {
        if s.elevation_m <= 0.0 {
            image.push(sea);
            continue;
        }
        let colour = match channel {
            "precipitation" => ramp(
                &[
                    (0.0, [150, 110, 60]),
                    (0.4, [220, 200, 120]),
                    (1.0, [90, 170, 90]),
                    (2.0, [40, 110, 200]),
                    (3.0, [120, 60, 200]),
                ],
                h.precipitation_m,
            ),
            "discharge" => {
                let l = (h.discharge_m3_s.max(1.0e-3).log10() + 3.0) / 7.0;
                ramp(
                    &[
                        (0.0, [30, 30, 30]),
                        (0.5, [40, 90, 160]),
                        (1.0, [240, 250, 255]),
                    ],
                    l,
                )
            }
            "area" => ramp(
                &[
                    (5.0, [30, 30, 30]),
                    (8.0, [40, 90, 160]),
                    (12.0, [240, 250, 255]),
                ],
                h.log10_area_m2,
            ),
            "flow" => {
                let d = h.flow_dir;
                if d.length_squared() < 0.5 {
                    [40, 40, 40]
                } else {
                    // East and north components of the flow at the pixel.
                    let dir = view.dir((k % WIDTH) as f64, (k / WIDTH) as f64);
                    let east = DVec3::Y.cross(dir).normalize_or_zero();
                    let north = dir.cross(east);
                    let angle = d.dot(north).atan2(d.dot(east)).to_degrees() + 180.0;
                    hue(angle)
                }
            }
            "hand" => ramp(
                &[
                    (0.0, [40, 90, 200]),
                    (20.0, [90, 170, 90]),
                    (150.0, [200, 190, 110]),
                    (600.0, [240, 240, 240]),
                ],
                h.hand_m,
            ),
            "slope" => grey((h.slope * 8.0).sqrt()),
            "strahler" => ramp(
                &[
                    (0.0, [30, 30, 30]),
                    (1.0, [70, 110, 190]),
                    (3.0, [60, 200, 200]),
                    (6.0, [250, 230, 80]),
                ],
                f64::from(h.strahler),
            ),
            _ => match h.lake {
                Some(id) => {
                    let x = (u64::from(id) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    [
                        (x >> 56) as u8 | 0x40,
                        (x >> 48) as u8 | 0x40,
                        (x >> 40) as u8 | 0x80,
                    ]
                }
                None => [60, 60, 60],
            },
        };
        image.push(colour);
    }
    image
}

fn hue(degrees: f64) -> [u8; 3] {
    let h = degrees.rem_euclid(360.0) / 60.0;
    let x = 1.0 - (h % 2.0 - 1.0).abs();
    let (r, g, b) = match h as u32 {
        0 => (1.0, x, 0.0),
        1 => (x, 1.0, 0.0),
        2 => (0.0, 1.0, x),
        3 => (0.0, x, 1.0),
        4 => (x, 0.0, 1.0),
        _ => (1.0, 0.0, x),
    };
    [(r * 230.0) as u8, (g * 230.0) as u8, (b * 230.0) as u8]
}

type Image = Vec<[u8; 3]>;

fn map(samples: &[AtlasSample], f: impl Fn(&AtlasSample) -> [u8; 3]) -> Image {
    samples.iter().map(f).collect()
}

fn lerp3(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    std::array::from_fn(|k| (f32::from(a[k]) + (f32::from(b[k]) - f32::from(a[k])) * t) as u8)
}

fn grey(v: f64) -> [u8; 3] {
    let g = (v.clamp(0.0, 1.0) * 255.0) as u8;
    [g, g, g]
}

fn ramp(stops: &[(f64, [u8; 3])], x: f64) -> [u8; 3] {
    if x <= stops[0].0 {
        return stops[0].1;
    }
    for w in stops.windows(2) {
        if x <= w[1].0 {
            return lerp3(w[0].1, w[1].1, ((x - w[0].0) / (w[1].0 - w[0].0)) as f32);
        }
    }
    stops[stops.len() - 1].1
}

fn ramp_temperature(c: f64) -> [u8; 3] {
    ramp(
        &[
            (-40.0, [40, 40, 160]),
            (-10.0, [120, 170, 240]),
            (0.0, [235, 235, 235]),
            (15.0, [240, 200, 90]),
            (30.0, [200, 40, 30]),
        ],
        c,
    )
}

/// The lake table by type: how many, how large, and the largest with its place (D56).
fn print_lakes(atlas: &PlanetAtlas) {
    let table = atlas.lake_table();
    for kind in LakeType::ALL {
        let of_kind = || table.iter().enumerate().filter(|(_, l)| l.kind == kind);
        let count = of_kind().count();
        let Some((id, largest)) = of_kind().max_by(|a, b| a.1.area_m2.total_cmp(&b.1.area_m2))
        else {
            continue;
        };
        let area: f64 = of_kind().map(|(_, l)| f64::from(l.area_m2)).sum();
        let (lat, lon) = lake_place(atlas, id as u32);
        println!(
            "  {:<12} {count:>5}, {:>7.0} km^2, largest {:.0} km^2 at {:.0} m, --latitude {lat:.4} --longitude {lon:.4}",
            kind.name(),
            area / 1.0e6,
            largest.area_m2 / 1.0e6,
            largest.level_m,
        );
    }
}

/// Latitude and longitude in degrees of the node of lake `id` deepest under its level.
fn lake_place(atlas: &PlanetAtlas, id: u32) -> (f64, f64) {
    let level = f64::from(atlas.lake_table()[id as usize].level_m);
    let mut best = (f64::MIN, DVec3::Y);
    atlas.for_each_lake_node(|lake, dir| {
        if lake == id {
            let depth = level - atlas.elevation_m(dir);
            if depth > best.0 {
                best = (depth, dir);
            }
        }
    });
    let d = best.1;
    (d.y.asin().to_degrees(), (-d.z).atan2(d.x).to_degrees())
}

/// Hypsometric tints with the sea in blue, lakes in light blue and a hillshade from the pixel
/// neighbours, so belts and valleys read.
fn elevation_image(samples: &[AtlasSample], planet: &PlanetParams, view: &View) -> Image {
    let relief = planet.atlas.relief_m;
    let depth = planet.atlas.ocean_depth_m;
    let metres_per_px = view.deg_per_px.to_radians() * planet.radius_m();
    let mut image = vec![[0u8; 3]; samples.len()];
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let s = &samples[y * WIDTH + x];
            let e = s.elevation_m;
            let colour = if e <= 0.0 {
                ramp(
                    &[
                        (-2.0 * depth, [10, 25, 80]),
                        (-depth, [25, 60, 140]),
                        (-0.2 * depth, [50, 110, 190]),
                        (0.0, [110, 180, 225]),
                    ],
                    e,
                )
            } else if s.water_level_m > e {
                [90, 170, 230]
            } else {
                ramp(
                    &[
                        (0.0, [70, 140, 70]),
                        (0.08 * relief, [120, 165, 85]),
                        (0.25 * relief, [190, 175, 110]),
                        (0.5 * relief, [150, 115, 80]),
                        (0.75 * relief, [175, 170, 165]),
                        (1.0 * relief, [255, 255, 255]),
                    ],
                    e,
                )
            };
            let at = |xx: usize, yy: usize| samples[yy * WIDTH + xx].elevation_m.max(0.0);
            let (xl, xr) = (x.saturating_sub(1), (x + 1).min(WIDTH - 1));
            let (yu, yd) = (y.saturating_sub(1), (y + 1).min(HEIGHT - 1));
            let lat_scale = view.dir(x as f64, y as f64).y.abs().min(0.999);
            let ew = metres_per_px * (1.0 - lat_scale * lat_scale).sqrt().max(0.05);
            let dzdx = (at(xr, y) - at(xl, y)) / (2.0 * ew);
            let dzdy = (at(x, yd) - at(x, yu)) / (2.0 * metres_per_px);
            let shade = if e > 0.0 {
                (1.0 - 6.0 * (dzdx - dzdy)).clamp(0.45, 1.35)
            } else {
                1.0
            };
            image[y * WIDTH + x] = colour.map(|c| (f64::from(c) * shade).clamp(0.0, 255.0) as u8);
        }
    }
    image
}

fn draw_rivers(image: &mut Image, atlas: &PlanetAtlas, view: &View, reference_width: f64) {
    for river in atlas.rivers() {
        for pair in river.points.windows(2) {
            let (x0, y0) = view.pixel(pair[0].dir);
            let (x1, y1) = view.pixel(pair[1].dir);
            if (x1 - x0).abs() > 0.5 * WIDTH as f64 {
                continue;
            }
            let width_px =
                f64::from(pair[0].width_m) / (view.deg_per_px.to_radians() * atlas.radius_m());
            let radius = (0.5 * width_px).clamp(0.0, 3.0);
            // Small rivers fade so the main networks read in a full view.
            let alpha =
                (f64::from(pair[0].width_m) / (4.0 * reference_width)).clamp(0.12, 1.0) as f32;
            let steps = ((x1 - x0).abs().max((y1 - y0).abs()).ceil() as usize).max(1) * 2;
            for k in 0..=steps {
                let t = k as f64 / steps as f64;
                let (x, y) = (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t);
                let r = radius.ceil() as i64;
                for dy in -r..=r {
                    for dx in -r..=r {
                        if (dx * dx + dy * dy) as f64 > radius * radius + 0.25 {
                            continue;
                        }
                        let (px, py) = (x.round() as i64 + dx, y.round() as i64 + dy);
                        if px >= 0 && py >= 0 && (px as usize) < WIDTH && (py as usize) < HEIGHT {
                            let k = py as usize * WIDTH + px as usize;
                            image[k] = lerp3(image[k], [30, 80, 230], alpha);
                        }
                    }
                }
            }
        }
    }
}

fn biome_colour(b: Biome) -> [u8; 3] {
    match b {
        Biome::Ocean => [25, 60, 140],
        Biome::Ice => [235, 245, 255],
        Biome::Tundra => [140, 155, 130],
        Biome::Boreal => [40, 95, 60],
        Biome::Temperate => [70, 165, 60],
        Biome::Grassland => [165, 190, 90],
        Biome::Desert => [230, 210, 150],
        Biome::Savanna => [195, 185, 90],
        Biome::Tropical => [20, 120, 45],
        Biome::Alpine => [150, 140, 135],
    }
}

fn tectonic_image(
    channel: &str,
    view: &View,
    plate_at: impl Fn(DVec3) -> u8,
    is_continental: impl Fn(u8) -> bool,
    boundary_at: impl Fn(DVec3) -> u8,
    uplift_at: impl Fn(DVec3) -> f64,
) -> Image {
    let mut image = vec![[0u8; 3]; WIDTH * HEIGHT];
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let d = view.dir(x as f64, y as f64);
            image[y * WIDTH + x] = match channel {
                "uplift" => ramp(
                    &[
                        (0.0, [0, 0, 0]),
                        (0.1, [90, 20, 20]),
                        (0.5, [220, 60, 20]),
                        (1.0, [255, 230, 120]),
                    ],
                    uplift_at(d),
                ),
                _ => {
                    let p = plate_at(d);
                    let h = (u32::from(p).wrapping_mul(2_654_435_761)) >> 8;
                    let base = [
                        (h & 0xff) as u8,
                        ((h >> 8) & 0xff) as u8,
                        ((h >> 16) & 0xff) as u8,
                    ];
                    let tint = if is_continental(p) { 0.55 } else { 0.2 };
                    let mut c = lerp3(
                        if is_continental(p) {
                            [200, 180, 130]
                        } else {
                            [40, 70, 130]
                        },
                        base,
                        tint,
                    );
                    if channel == "boundaries" {
                        c = match boundary_at(d) {
                            1 => [230, 30, 30],
                            2 => [30, 220, 60],
                            3 => [240, 230, 40],
                            _ => c,
                        };
                    }
                    c
                }
            };
        }
    }
    image
}

/// Latitude and longitude in degrees of a body fixed direction, as the game's flags take them.
fn lat_lon(d: DVec3) -> (f64, f64) {
    let d = d.normalize();
    (
        d.y.clamp(-1.0, 1.0).asin().to_degrees(),
        (-d.z).atan2(d.x).to_degrees(),
    )
}

/// Province and landmark counts, the provinces per kind and every landmark with its position.
fn print_geology(atlas: &PlanetAtlas, discovery: &Discovery) {
    let provinces = atlas.provinces();
    let mut per_kind = [0usize; ProvinceKind::COUNT];
    for p in provinces {
        per_kind[p.kind as usize] += 1;
    }
    let kinds: Vec<String> = ProvinceKind::ALL
        .iter()
        .filter(|k| per_kind[**k as usize] > 0)
        .map(|k| format!("{} {}", per_kind[*k as usize], k.name()))
        .collect();
    println!("  {} provinces: {}", provinces.len(), kinds.join(", "));
    for p in provinces.iter().take(6) {
        let families: Vec<&str> = p
            .rock_column
            .bands
            .iter()
            .map(|b| b.family.name())
            .collect();
        let (lat, lon) = lat_lon(p.centre);
        println!(
            "    province {} {} at {lat:.2} {lon:.2}, {:.0} Myr, datum {:.0} m, dip {:.3}: {}",
            p.id,
            p.kind.name(),
            p.age_myr,
            p.datum_m,
            p.rock_column.dip,
            families.join(" / ")
        );
    }
    let ev = atlas.events();
    println!(
        "  events: {} volcanoes, {} craters, {} ice caps",
        ev.volcanoes.len(),
        ev.craters.len(),
        ev.ice.len()
    );
    let landmarks = atlas.landmarks().landmarks();
    println!("  {} landmarks", landmarks.len());
    for l in landmarks {
        let (lat, lon) = lat_lon(l.dir);
        let entry = &discovery.entries()[l.id as usize];
        println!(
            "    landmark {} {} \"{}\" (rank {}, remarkability {:.1}) at --latitude {lat:.4} --longitude {lon:.4}: footprint {:.0} m, base {:.0} m, relief {:.0} m, recipe score {:.2}",
            l.id,
            l.kind.name(),
            entry.name,
            entry.rank,
            entry.remark.score,
            l.footprint_m,
            l.base_m,
            entry.remark.relief_m,
            l.score
        );
        if l.kind == vx_worldgen::LandmarkKind::Arch {
            print_arch_view(l, atlas.radius_m());
        } else if l.kind == vx_worldgen::LandmarkKind::Glacial {
            let v = &l.params.values;
            let r = atlas.radius_m();
            let at = |k: usize| {
                lat_lon(vx_worldgen::landmark::local_dir(
                    l,
                    f64::from(v[k]),
                    f64::from(v[k + 1]),
                    r,
                ))
            };
            let (hla, hlo) = at(0);
            let (mla, mlo) = at(6);
            let (length, fjord) = vx_worldgen::landmark::glacial::Glacial::summary(l);
            println!(
                "      cirque --latitude {hla:.4} --longitude {hlo:.4} level {:.0} m tarn {:.0} m; mouth --latitude {mla:.4} --longitude {mlo:.4} floor {:.0} m; length {:.1} km{}; half width {:.0} m, wall {:.0} m, {:.1} C",
                v[8],
                v[13],
                v[9],
                length / 1000.0,
                if fjord { ", fjord" } else { "" },
                v[10],
                v[11],
                v[14]
            );
        } else if l.kind == vx_worldgen::LandmarkKind::Karst {
            let v = &l.params.values;
            println!(
                "      wet {:.2}, plain {:.0} m, radius {:.0} m, hills {:.0} m every {:.0} m (radius {:.0} m), towers {:.2}, cones {:.2}, dolines {:.2} r {:.0} m, cenote r {:.0} m",
                v[0], v[1], v[2], v[4], v[3], v[5], v[6], v[7], v[8], v[9], v[13]
            );
        }
        if let Some(detail) = vx_worldgen::landmark::detail(l) {
            println!("      {detail}");
        }
        if let Some((stand, target)) = vx_worldgen::landmark::viewpoint(l, atlas.radius_m()) {
            let (lat, lon) = lat_lon(stand);
            println!(
                "      view: --latitude {lat:.5} --longitude {lon:.5} --heading {:.0}",
                crate::scenic::heading_deg(stand, target)
            );
        }
    }
}

/// An arch's span and opening, and a standpoint across its fin at three openings' distance
/// looking through the window (values layout in `vx_worldgen::landmark::arch`).
fn print_arch_view(l: &vx_worldgen::Landmark, radius_m: f64) {
    let v = &l.params.values;
    let axis = glam::DVec2::new(f64::from(v[3]), f64::from(v[4])).normalize_or(glam::DVec2::X);
    let across = glam::DVec2::new(-axis.y, axis.x);
    let window = axis * f64::from(v[8]);
    let back = 3.0 * f64::from(v[6]).max(20.0);
    let stand = window + across * back;
    let at = l.to_body(DVec3::new(stand.x, stand.y, 0.0), radius_m);
    let (lat, lon) = lat_lon(at);
    let heading = (-across.x).atan2(-across.y).to_degrees().rem_euclid(360.0);
    let far = window + across * 1500.0;
    let (far_lat, far_lon) = lat_lon(l.to_body(DVec3::new(far.x, far.y, 0.0), radius_m));
    println!(
        "      span {:.0} m, opening {:.0} m, fin {:.0} m thick, {} fins; through the window: --walk --latitude {lat:.5} --longitude {lon:.5} --heading {heading:.0}; from 1.5 km: --altitude 0.25 --pitch -8 --latitude {far_lat:.5} --longitude {far_lon:.5} --heading {heading:.0}",
        v[5], v[6], v[2], v[12]
    );
}

/// Provinces: a hue per province from its id over a base per kind, the rock column's top band
/// blended in, borders dark.
fn province_image(atlas: &PlanetAtlas, view: &View) -> Image {
    let provinces = atlas.provinces();
    let mut ids = vec![0u8; WIDTH * HEIGHT];
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            ids[y * WIDTH + x] = atlas.province_at(view.dir(x as f64, y as f64)).id;
        }
    }
    let mut image = vec![[0u8; 3]; WIDTH * HEIGHT];
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let id = ids[y * WIDTH + x];
            let p = &provinces[usize::from(id)];
            let base = match p.kind {
                ProvinceKind::OceanFloor => [30, 50, 110],
                ProvinceKind::Shield => [200, 120, 110],
                ProvinceKind::Platform => [215, 190, 120],
                ProvinceKind::Basin => [140, 170, 110],
                ProvinceKind::Orogen => [150, 100, 170],
                ProvinceKind::Arc => [220, 90, 50],
                ProvinceKind::Rift => [90, 170, 170],
                ProvinceKind::VolcanicPlateau => [80, 80, 80],
                ProvinceKind::Intrusion => [255, 40, 200],
            };
            let rock = p.rock_column.bands.first().map_or([0.0; 3], |b| b.colour);
            let rock = rock.map(|c| (c.clamp(0.0, 1.0).sqrt() * 255.0) as u8);
            let h = u32::from(id).wrapping_mul(2_654_435_761) >> 24;
            let mut c = lerp3(base, rock, 0.3);
            c = lerp3(c, [h as u8, h as u8, h as u8], 0.15);
            let border = (x + 1 < WIDTH && ids[y * WIDTH + x + 1] != id)
                || (y + 1 < HEIGHT && ids[(y + 1) * WIDTH + x] != id);
            image[y * WIDTH + x] = if border { [20, 20, 20] } else { c };
        }
    }
    image
}

/// Colour of a landmark kind on the overlay: a fixed hue per kind id, so a kind added later gets
/// its own colour without a table.
fn kind_colour(kind: LandmarkKind) -> [u8; 3] {
    match kind {
        LandmarkKind::Monolith => [255, 40, 40],
        k => hue(f64::from(k as u8) * 137.508),
    }
}

/// Landmark footprints as circles over the elevation, coloured by kind (printed as a key), with
/// a cross at the centre whose arms grow with the remarkability; the ten most remarkable get a
/// second ring.
fn draw_landmarks(image: &mut Image, atlas: &PlanetAtlas, discovery: &Discovery, view: &View) {
    let radius_m = atlas.radius_m();
    let mut put = |px: i64, py: i64, colour: [u8; 3]| {
        if px >= 0 && py >= 0 && (px as usize) < WIDTH && (py as usize) < HEIGHT {
            image[py as usize * WIDTH + px as usize] = colour;
        }
    };
    let mut key: Vec<String> = Vec::new();
    for e in discovery.ranked().collect::<Vec<_>>().into_iter().rev() {
        let colour = kind_colour(e.kind);
        let label = format!("{} {:?}", e.kind.name(), colour);
        if !key.contains(&label) {
            key.push(label);
        }
        let (cx, cy) = view.pixel(e.dir);
        let r_px = ((e.footprint_m / radius_m).to_degrees() / view.deg_per_px).max(4.0);
        let rings: &[f64] = if e.rank <= 10 { &[1.0, 1.6] } else { &[1.0] };
        for &ring in rings {
            let r = r_px * ring;
            let steps = (r * 8.0).ceil().max(32.0) as usize;
            for k in 0..steps {
                let a = k as f64 / steps as f64 * std::f64::consts::TAU;
                put((cx + r * a.cos()) as i64, (cy + r * a.sin()) as i64, colour);
            }
        }
        let arm = 4 + (f64::from(e.remark.score) / 10.0) as i64;
        for d in -arm..=arm {
            put(cx as i64 + d, cy as i64, colour);
            put(cx as i64, cy as i64 + d, colour);
        }
    }
    if !key.is_empty() {
        println!("  landmark overlay colours: {}", key.join(", "));
    }
}

fn write_png(path: &Path, image: &Image) -> Result<(), String> {
    let file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), WIDTH as u32, HEIGHT as u32);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    let bytes: Vec<u8> = image.iter().flatten().copied().collect();
    writer.write_image_data(&bytes).map_err(|e| e.to_string())?;
    Ok(())
}
