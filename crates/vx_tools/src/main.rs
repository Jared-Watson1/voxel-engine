//! Headless tools: `bench-chunk` measures generate and mesh of single planet chunks on one thread
//! (engineering rule 5), so regressions are numbers; `atlas` builds and views the planet atlas;
//! `model` checks an asset (D83); `landmarks` ranks the planet's landmarks with views of each (D70).

mod atlas_view;
mod landmarks;
mod model;
mod scenic;
mod surface_map_view;

use std::time::Instant;

use std::sync::Arc;

use glam::DVec3;
use vx_core::{Budgets, CHUNK_SIZE, PlanetParams, WorldConfig, WorldPos};
use vx_voxel::{Chunk, ChunkKey, ChunkStore, Face, mesh_chunk_lod, transition_slab};
use vx_worldgen::{
    AtlasProgress, Flora, PlanetAtlas, PlanetSampler, mesh_surface_chunk, river_tiles,
};

const USAGE: &str = "\
vx_tools: Voxel Engine headless tools

USAGE: vx_tools bench-chunk [--radius-km <km>] [--voxel-size <m>] [--seed <n>] [--level <n>]
                            [--runs <n>] [--chunks <n>] [--threads <n>] [--faces] [--rivers]
                            [--atlas-cells <n>] [--placeholder] [--cold-only] [--no-blend]
                            [--borders]
       vx_tools model <asset>...     faces, memory, light, rooms and parts of an asset (tools/asset check)
       vx_tools scenic [--planet <name>] [--radius-km <km>] [--seed <n>] [--count <n>] [--latitude <deg> --longitude <deg>]
       vx_tools landmarks [--planet <name>] [--seed <n>] [--top <n>] [--kind <name>] [--atlas-dir <dir>]
       vx_tools atlas [--planet <name>] [--radius-km <km>] [--seed <n>] [--cells <n>] [--precipitation-erosion <0..1>] [--threads <n>] [--out <dir>]
                      [--channel <name|all>] [--no-cache] [--placeholder]
                      [--view <lon>,<lat>,<width degrees>]
       vx_tools surface-map [--planet <name>] [--seed <n>] [--size <texels>] [--threads <n>] [--out <dir>]
                            [--atlas-dir <dir>] [--view <lon>,<lat>,<width degrees>] [--width <px>]

Generates and meshes surface chunks of the default planet on one thread and prints, per level
(0, 3 and 6 unless --level picks one) and per height cache state (cold: the cache is cleared before
each chunk; warm: the same chunk again), the median and p95 of generate (fill_chunk), the six
transition slabs (transition_slab and fill_block, none at level 0 and none on faces saturated at
the distance clamp), meshing with transition cells and the biome blend (mesh_surface_chunk)
and their total, against the 4 ms budget, then the vegetation scatter on the chunk (D59, not in
the total). Also times the classification of all air and all rock
chunks, classify per call around the surface at levels 0, 3, 6, 9 and 13 (the octree's shell
test, a BENCH-CLASSIFY line each) and the compression of a surface chunk. --faces prints, per chunk with a cold cache, the
chunk's own fill and then every face's slab fill (saturated or not), with the height grid nodes
each computed and the slab's inside sample count. --threads <n> measures the chunks on n threads
at once against one shared sampler, as the game's workers do (the cache is cleared once per run,
every chunk's first measurement of a run is cold); nodes are not reported then. --atlas-cells
sets the atlas resolution (default from the planet parameters) and --placeholder uses the
synthetic placeholder atlas instead of the pipeline and the cache (D31); the atlas report (built or
cached, the stage times) is printed first, then the river strip totals (river_tiles at 2, 4 and 8
cells per tile) when the atlas has rivers. Chunks are spread over the whole sphere; --rivers takes
them along the atlas rivers instead, where the carve of D32 applies (the placeholder has none).
--cold-only measures cold only and skips the classification and uniform chunk timings, so the
process's instruction count (`/usr/bin/time -l`) over two run counts gives a load independent
cost of the cold path per chunk. --no-blend meshes with mesh_chunk_lod alone, without the biome
blend (D45), for an A/B of its cost; --borders takes chunks whose blend changes vertices, its
worst case.

atlas builds (or loads from the cache, unless --no-cache) the planet atlas (D31) at the default
planet (seed 1, --threads up to 7), prints its stage times, statistics, land hypsometry and a
BENCH-ATLAS line, and writes 2048 x 1024 equirectangular PNGs into --out (default atlas-out) of
--channel: elevation, rivers (over the elevation), water, biome, temperature, moisture,
roughness, hardness, coast, plates, boundaries (convergent red, divergent green, transform
yellow), uplift, precipitation, discharge (log scale), area (log drainage area), flow (hue of
the downslope direction), hand, slope, strahler, lakes, or all (the default). --view centres the image on a longitude and latitude
and spans the given width in degrees (360 by default).";

struct Options {
    radius_km: Option<f64>,
    voxel_size_m: Option<f64>,
    seed: Option<u64>,
    level: Option<u8>,
    runs: usize,
    chunks: usize,
    threads: usize,
    faces: bool,
    atlas_cells: Option<u32>,
    placeholder: bool,
    rivers: bool,
    cold_only: bool,
    blend: bool,
    borders: bool,
}

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(command) = args.next() else {
        println!("{USAGE}");
        return;
    };
    if command == "atlas" {
        if let Err(e) = atlas_view::run(args) {
            eprintln!("{e}\n\n{USAGE}");
            std::process::exit(2);
        }
        return;
    }
    if command == "landmarks" {
        if let Err(e) = landmarks::run(args) {
            eprintln!(
                "{e}

{USAGE}"
            );
            std::process::exit(2);
        }
        return;
    }
    if command == "surface-map" {
        if let Err(e) = surface_map_view::run(args) {
            eprintln!("{e}\n\n{USAGE}");
            std::process::exit(2);
        }
        return;
    }
    if command == "model" {
        if let Err(e) = model::run(&args.collect::<Vec<_>>()) {
            eprintln!("{e}");
            std::process::exit(1);
        }
        return;
    }
    if command == "scenic" {
        if let Err(e) = scenic::run(args) {
            eprintln!("{e}\n\n{USAGE}");
            std::process::exit(2);
        }
        return;
    }
    if command != "bench-chunk" {
        eprintln!("unknown command {command}\n\n{USAGE}");
        std::process::exit(2);
    }
    let mut options = Options {
        radius_km: None,
        voxel_size_m: None,
        seed: None,
        level: None,
        runs: 20,
        chunks: 8,
        threads: 1,
        faces: false,
        atlas_cells: None,
        placeholder: false,
        rivers: false,
        cold_only: false,
        blend: true,
        borders: false,
    };
    while let Some(flag) = args.next() {
        if flag == "--faces" {
            options.faces = true;
            continue;
        }
        if flag == "--placeholder" {
            options.placeholder = true;
            continue;
        }
        if flag == "--rivers" {
            options.rivers = true;
            continue;
        }
        if flag == "--cold-only" {
            options.cold_only = true;
            continue;
        }
        if flag == "--no-blend" {
            options.blend = false;
            continue;
        }
        if flag == "--borders" {
            options.borders = true;
            continue;
        }
        let value = args.next();
        let parsed: Result<(), String> = match (flag.as_str(), value) {
            ("--radius-km", Some(v)) => v
                .parse()
                .map(|v| options.radius_km = Some(v))
                .map_err(|e| e.to_string()),
            ("--voxel-size", Some(v)) => v
                .parse()
                .map(|v| options.voxel_size_m = Some(v))
                .map_err(|e| e.to_string()),
            ("--seed", Some(v)) => v
                .parse()
                .map(|v| options.seed = Some(v))
                .map_err(|e| e.to_string()),
            ("--level", Some(v)) => v
                .parse()
                .map(|v| options.level = Some(v))
                .map_err(|e| e.to_string()),
            ("--runs", Some(v)) => v
                .parse()
                .map(|v| options.runs = v)
                .map_err(|e| e.to_string()),
            ("--chunks", Some(v)) => v
                .parse()
                .map(|v| options.chunks = v)
                .map_err(|e| e.to_string()),
            ("--threads", Some(v)) => v
                .parse()
                .map(|v| options.threads = v)
                .map_err(|e| e.to_string()),
            ("--atlas-cells", Some(v)) => v
                .parse()
                .map(|v| options.atlas_cells = Some(v))
                .map_err(|e| e.to_string()),
            _ => {
                eprintln!("bad option {flag}\n\n{USAGE}");
                std::process::exit(2);
            }
        };
        if let Err(e) = parsed {
            eprintln!("bad value for {flag}: {e}");
            std::process::exit(2);
        }
    }
    if let Err(e) = bench_chunk(&options) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

/// Timings of one chunk in milliseconds.
#[derive(Default)]
struct Samples {
    generate: Vec<f64>,
    slabs: Vec<f64>,
    mesh: Vec<f64>,
    total: Vec<f64>,
    /// The vegetation scatter on the chunk's samples (D59), which the game's mesh job runs after
    /// the mesh; not in `total`, so the totals compare with the earlier phases.
    scatter: Vec<f64>,
    triangles: Vec<usize>,
    /// Height grid nodes computed for the chunk and its slabs (cache misses times tile nodes): a
    /// load independent measure of the cold cost. Empty when several threads share the counters.
    nodes: Vec<u64>,
}

impl Samples {
    fn append(&mut self, mut other: Samples) {
        self.generate.append(&mut other.generate);
        self.slabs.append(&mut other.slabs);
        self.mesh.append(&mut other.mesh);
        self.total.append(&mut other.total);
        self.scatter.append(&mut other.scatter);
        self.triangles.append(&mut other.triangles);
        self.nodes.append(&mut other.nodes);
    }
}

fn bench_chunk(options: &Options) -> Result<(), String> {
    let mut config = WorldConfig::default();
    if let Some(v) = options.voxel_size_m {
        config.voxel_size_m = v;
    }
    if let Some(s) = options.seed {
        config.seed = s;
    }
    config.validate().map_err(|e| e.to_string())?;
    let mut planet = PlanetParams::default();
    if let Some(r) = options.radius_km {
        planet = planet.with_radius_km(r);
    }
    if let Some(cells) = options.atlas_cells {
        planet.atlas.cells_per_face = cells;
    }
    planet.validate().map_err(|e| e.to_string())?;
    let progress = AtlasProgress::default();
    let atlas_start = Instant::now();
    let (atlas, atlas_report) = if options.placeholder {
        (PlanetAtlas::placeholder(config.seed, &planet), None)
    } else {
        let dir = PlanetAtlas::default_cache_dir();
        let (atlas, report) = PlanetAtlas::load_or_build(
            dir.as_deref(),
            config.seed,
            &planet,
            std::thread::available_parallelism().map_or(1, |n| n.get()),
            &progress,
        );
        (atlas, Some(report))
    };
    let stats = atlas.stats();
    println!(
        "atlas: {} cells per face, {:.0} ms ({}), land {:.1} %, {} continents, {} rivers, {} lakes, elevation {:.0} to {:.0} m",
        atlas.cells_per_face(),
        atlas_start.elapsed().as_secs_f64() * 1.0e3,
        match &atlas_report {
            Some(r) if r.cached => "cached",
            Some(_) => "built",
            None => "placeholder",
        },
        100.0 * stats.land_fraction,
        stats.continents,
        stats.rivers,
        stats.lakes,
        stats.min_elevation_m,
        stats.max_elevation_m
    );
    if let Some(report) = &atlas_report {
        let stages: Vec<String> = report
            .stage_ms
            .iter()
            .map(|(stage, ms)| format!("{} {ms:.0} ms", stage.name()))
            .collect();
        println!(
            "atlas report: cached {}, total {:.0} ms{}{}",
            report.cached,
            report.total_ms,
            if stages.is_empty() { "" } else { "; " },
            stages.join(", ")
        );
    }
    if options.rivers && atlas.rivers().is_empty() {
        return Err("--rivers needs an atlas with rivers".to_string());
    }
    if !atlas.rivers().is_empty() {
        // The river strips the game uploads (D33), at a few tile sizes.
        for cells_per_tile in [2u32, 4, 8] {
            let t0 = Instant::now();
            let tiles = river_tiles(&atlas, &planet, config.seed, cells_per_tile);
            let built_ms = ms(t0.elapsed());
            let vertices: usize = tiles.iter().map(|t| t.vertices.len()).sum();
            let indices: usize = tiles.iter().map(|t| t.indices.len()).sum();
            let widest = tiles.iter().map(|t| t.radius_m).fold(0.0f64, f64::max);
            let most = tiles.iter().map(|t| t.vertices.len()).max().unwrap_or(0);
            // Vertices a camera at a tile's centre keeps resident when the game uploads the tiles
            // whose bounding sphere comes within RESIDENT_KM (the densest such disc).
            const RESIDENT_KM: f64 = 48.0;
            let densest = tiles
                .iter()
                .map(|centre| {
                    tiles
                        .iter()
                        .filter(|t| {
                            (t.origin_m - centre.origin_m).length() - t.radius_m
                                <= RESIDENT_KM * 1e3
                        })
                        .map(|t| t.vertices.len())
                        .sum::<usize>()
                })
                .max()
                .unwrap_or(0);
            println!(
                "river tiles of {cells_per_tile} cells: {} tiles, {vertices} vertices ({most} in the largest), \
                 {indices} indices, largest radius {:.0} m, densest {RESIDENT_KM} km disc {densest} vertices, \
                 built in {built_ms:.0} ms",
                tiles.len(),
                widest
            );
        }
    }
    let sampler = PlanetSampler::new(config.seed, &planet, config.voxel_size_m, Arc::new(atlas));
    let load = std::process::Command::new("uptime")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    println!("machine: {load}");
    let levels: Vec<u8> = options.level.map_or(vec![0, 3, 6], |l| vec![l]);
    let runs = options.runs.max(1);
    let threads = options.threads.max(1);

    println!(
        "bench-chunk: radius_km={} voxel_size_m={} seed={} runs_each={} threads={threads} blend={}; shell {:.1} to {:.1} m",
        planet.radius_km,
        config.voxel_size_m,
        config.seed,
        runs,
        if options.blend { "on" } else { "off" },
        sampler.shell_m().0,
        sampler.shell_m().1
    );
    let flora = Flora::new(config.seed, &planet.flora);
    for &level in &levels {
        let keys = if options.rivers {
            river_keys(&sampler, &config, level, options.chunks.max(1))
        } else if options.borders {
            border_keys(&sampler, &config, level, options.chunks.max(1))
        } else {
            surface_keys(&sampler, &config, level, options.chunks.max(1))
        };
        let extent = ChunkKey::at_level(level, 0, 0, 0).extent_m(config.voxel_size_m);
        println!(
            "level {level}: voxel {} m, chunk extent {extent} m, {} surface chunks: {keys:?}",
            ChunkKey::at_level(level, 0, 0, 0).voxel_size_m(config.voxel_size_m),
            keys.len()
        );
        let mut cold = Samples::default();
        let mut warm = Samples::default();
        if options.faces {
            for key in &keys {
                diagnose_faces(&sampler, &config, *key);
            }
        }
        if threads == 1 {
            for key in &keys {
                for _ in 0..runs {
                    sampler.clear_height_cache();
                    measure(
                        &sampler,
                        &config,
                        &flora,
                        *key,
                        &mut cold,
                        true,
                        options.blend,
                    );
                    if !options.cold_only {
                        measure(
                            &sampler,
                            &config,
                            &flora,
                            *key,
                            &mut warm,
                            true,
                            options.blend,
                        );
                    }
                }
            }
        } else {
            for _ in 0..runs {
                sampler.clear_height_cache();
                let barrier = std::sync::Barrier::new(threads);
                let (per_thread_cold, per_thread_warm) = std::thread::scope(|scope| {
                    let workers: Vec<_> = (0..threads)
                        .map(|t| {
                            let keys: Vec<ChunkKey> =
                                keys.iter().skip(t).step_by(threads).copied().collect();
                            let (sampler, config, barrier) = (&sampler, &config, &barrier);
                            let flora = &flora;
                            let (cold_only, blend) = (options.cold_only, options.blend);
                            scope.spawn(move || {
                                let mut cold = Samples::default();
                                let mut warm = Samples::default();
                                barrier.wait();
                                for key in &keys {
                                    measure(sampler, config, flora, *key, &mut cold, false, blend);
                                }
                                for key in keys.iter().filter(|_| !cold_only) {
                                    measure(sampler, config, flora, *key, &mut warm, false, blend);
                                }
                                (cold, warm)
                            })
                        })
                        .collect();
                    let mut all_cold = Vec::new();
                    let mut all_warm = Vec::new();
                    for worker in workers {
                        let (c, w) = worker.join().expect("a bench worker panicked");
                        all_cold.push(c);
                        all_warm.push(w);
                    }
                    (all_cold, all_warm)
                });
                for c in per_thread_cold {
                    cold.append(c);
                }
                for w in per_thread_warm {
                    warm.append(w);
                }
            }
        }
        for (label, samples) in [("cold", &mut cold), ("warm", &mut warm)] {
            if samples.total.is_empty() {
                continue;
            }
            report(
                &planet,
                &config,
                level,
                label,
                threads,
                options.blend,
                samples,
            );
        }
    }

    let stats = sampler.height_cache_stats();
    println!(
        "height cache: {} of {} tiles resident ({} KiB), {} hits, {} misses since the last clear",
        stats.resident_tiles,
        stats.capacity_tiles,
        stats.resident_bytes / 1024,
        stats.hits,
        stats.misses
    );

    if options.cold_only {
        return Ok(());
    }
    measure_classify(&sampler, &config, &planet, runs);

    // Uniform chunks: classification decides them without noise.
    let (inner, outer) = sampler.shell_m();
    let air_key = ChunkKey::containing(WorldPos::body_fixed(DVec3::Y * (outer + 1000.0)), &config);
    let rock_key = ChunkKey::containing(
        WorldPos::body_fixed(DVec3::Y * (inner - 1000.0).max(0.0)),
        &config,
    );
    let air = time_fill(&sampler, &config, air_key, runs);
    let rock = time_fill(&sampler, &config, rock_key, runs);
    let key = surface_keys(&sampler, &config, 0, 1)[0];
    let mut chunk = Chunk::for_key(key, &config);
    sampler.fill_chunk(&mut chunk);
    let mut compress = Vec::new();
    let mut bytes = 0;
    for _ in 0..runs {
        let t0 = Instant::now();
        let store = ChunkStore::compress(&chunk);
        compress.push(ms(t0.elapsed()));
        bytes = store.resident_bytes();
    }
    println!(
        "  air chunk generate median {air:.4} ms; rock chunk generate median {rock:.4} ms; \
         compress median {:.3} ms ({bytes} bytes of {} raw)",
        percentile(&mut compress, 0.5),
        (CHUNK_SIZE + 3).pow(3) * 2
    );
    Ok(())
}

fn measure(
    sampler: &PlanetSampler,
    config: &WorldConfig,
    flora: &Flora,
    key: ChunkKey,
    out: &mut Samples,
    count_nodes: bool,
    blend: bool,
) {
    let mut chunk = Chunk::for_key(key, config);
    let misses = sampler.height_cache_stats().misses;
    let t0 = Instant::now();
    sampler.fill_chunk(&mut chunk);
    let t1 = Instant::now();
    // As the game does: faces whose samples all sit at the clamp get no slab (D26).
    let skip_saturated = sampler.chunk_gap_m(key) < 2.0 * chunk.voxel_size_m();
    let slabs = Face::ALL.map(|face| {
        if skip_saturated && chunk.face_is_saturated(face) {
            return None;
        }
        let mut slab = transition_slab(key, face, config.voxel_size_m)?;
        sampler.fill_block(&mut slab);
        Some(slab)
    });
    let t2 = Instant::now();
    // The game's mesh call, the biome blend (D45) included unless switched off for the A/B.
    let mesh = if blend {
        mesh_surface_chunk(sampler, &chunk, &slabs)
    } else {
        mesh_chunk_lod(&chunk, &slabs)
    };
    let t3 = Instant::now();
    flora.scatter(sampler, &chunk, config.voxel_size_m, &[]);
    out.scatter.push(ms(t3.elapsed()));
    out.generate.push(ms(t1 - t0));
    out.slabs.push(ms(t2 - t1));
    out.mesh.push(ms(t3 - t2));
    out.total.push(ms(t3 - t0));
    out.triangles.push(mesh.triangle_count());
    if count_nodes {
        let stats = sampler.height_cache_stats();
        out.nodes
            .push((stats.misses - misses) * stats.tile_nodes as u64);
    }
}

/// Per face slab diagnostics of one chunk with a cold cache: whether the face is saturated, the
/// nodes the slab computed, its fill time and how many of its samples are inside the solid.
fn diagnose_faces(sampler: &PlanetSampler, config: &WorldConfig, key: ChunkKey) {
    sampler.clear_height_cache();
    let mut chunk = Chunk::for_key(key, config);
    let before = sampler.height_cache_stats().misses;
    let t0 = Instant::now();
    sampler.fill_chunk(&mut chunk);
    let chunk_ms = ms(t0.elapsed());
    let stats = sampler.height_cache_stats();
    let chunk_nodes = (stats.misses - before) * stats.tile_nodes as u64;
    let skip_saturated = sampler.chunk_gap_m(key) < 2.0 * chunk.voxel_size_m();
    println!(
        "    {key:?}: chunk {chunk_ms:.3} ms, {chunk_nodes} nodes, has_surface {}, skip allowed {skip_saturated}",
        chunk.has_surface()
    );
    for face in Face::ALL {
        let saturated = chunk.face_is_saturated(face);
        let Some(mut slab) = transition_slab(key, face, config.voxel_size_m) else {
            continue;
        };
        let before = sampler.height_cache_stats().misses;
        let t0 = Instant::now();
        sampler.fill_block(&mut slab);
        let slab_ms = ms(t0.elapsed());
        let stats = sampler.height_cache_stats();
        let nodes = (stats.misses - before) * stats.tile_nodes as u64;
        let inside = slab.voxels().iter().filter(|v| v.is_inside()).count();
        let total = slab.voxels().len();
        println!(
            "      {face:?}: saturated {saturated}, {slab_ms:.3} ms, {nodes} nodes, {inside} of {total} inside"
        );
    }
}

fn report(
    planet: &PlanetParams,
    config: &WorldConfig,
    level: u8,
    cache: &str,
    threads: usize,
    blend: bool,
    s: &mut Samples,
) {
    let blend = if blend { "on" } else { "off" };
    let row = |name: &str, v: &mut Vec<f64>| {
        println!(
            "  {cache} {name:<9} min {:.3} ms  median {:.3} ms  p95 {:.3} ms  max {:.3} ms",
            percentile(v, 0.0),
            percentile(v, 0.5),
            percentile(v, 0.95),
            percentile(v, 1.0)
        );
    };
    row("generate", &mut s.generate);
    row("slabs", &mut s.slabs);
    row("mesh", &mut s.mesh);
    row("total", &mut s.total);
    row("scatter", &mut s.scatter);
    let triangles = s.triangles.iter().sum::<usize>() as f64 / s.triangles.len() as f64;
    let nodes = if s.nodes.is_empty() {
        0.0
    } else {
        s.nodes.iter().sum::<u64>() as f64 / s.nodes.len() as f64
    };
    if !s.nodes.is_empty() {
        println!("  {cache} nodes computed per chunk, slabs included: {nodes:.0} mean");
    }
    println!(
        "BENCH-CHUNK radius_km={} voxel_size_m={} seed={} level={level} cache={cache} \
         threads={threads} blend={blend} \
         generate_ms_p50={:.3} generate_ms_p95={:.3} slabs_ms_p50={:.3} slabs_ms_p95={:.3} \
         mesh_ms_p50={:.3} mesh_ms_p95={:.3} total_ms_p50={:.3} total_ms_p95={:.3} \
         scatter_ms_p50={:.3} scatter_ms_p95={:.3} \
         triangles_mean={triangles:.0} nodes_mean={nodes:.0} budget_ms={}",
        planet.radius_km,
        config.voxel_size_m,
        config.seed,
        percentile(&mut s.generate, 0.5),
        percentile(&mut s.generate, 0.95),
        percentile(&mut s.slabs, 0.5),
        percentile(&mut s.slabs, 0.95),
        percentile(&mut s.mesh, 0.5),
        percentile(&mut s.mesh, 0.95),
        percentile(&mut s.total, 0.5),
        percentile(&mut s.total, 0.95),
        percentile(&mut s.scatter, 0.5),
        percentile(&mut s.scatter, 0.95),
        Budgets::CHUNK_GENERATE_MESH_MS
    );
}

/// Distinct chunks of `level` that hold the surface, found along directions of a Fibonacci
/// sphere from the full detail height.
fn surface_keys(
    sampler: &PlanetSampler,
    config: &WorldConfig,
    level: u8,
    count: usize,
) -> Vec<ChunkKey> {
    let mut keys = Vec::new();
    let golden_angle = std::f64::consts::PI * (3.0 - 5.0f64.sqrt());
    let tries = 64 * count;
    for k in 0..tries {
        // A stride coprime with the point count visits the sphere spread out from the first
        // point on, so the chunks sample every latitude rather than the north pole only.
        let i = (k * 7919) % tries;
        let y = 1.0 - 2.0 * (i as f64 + 0.5) / tries as f64;
        let ring = (1.0 - y * y).sqrt();
        let angle = golden_angle * i as f64;
        let dir = DVec3::new(ring * angle.cos(), y, ring * angle.sin());
        let p = dir * (sampler.radius_m() + sampler.height_m(dir));
        let key = ChunkKey::containing_at(WorldPos::body_fixed(p), level, config);
        if keys.contains(&key) {
            continue;
        }
        let mut chunk = Chunk::for_key(key, config);
        sampler.fill_chunk(&mut chunk);
        if chunk.has_surface() {
            keys.push(key);
            if keys.len() == count {
                break;
            }
        }
    }
    keys
}

/// Distinct chunks of `level` holding the surface whose biome blend (D45) changes some vertex,
/// along the directions of a Fibonacci sphere as in `surface_keys`: the blend's worst case.
fn border_keys(
    sampler: &PlanetSampler,
    config: &WorldConfig,
    level: u8,
    count: usize,
) -> Vec<ChunkKey> {
    let mut keys = Vec::new();
    let golden_angle = std::f64::consts::PI * (3.0 - 5.0f64.sqrt());
    let tries = 1024 * count;
    for k in 0..tries {
        let i = (k * 7919) % tries;
        let y = 1.0 - 2.0 * (i as f64 + 0.5) / tries as f64;
        let ring = (1.0 - y * y).sqrt();
        let angle = golden_angle * i as f64;
        let dir = DVec3::new(ring * angle.cos(), y, ring * angle.sin());
        let p = dir * (sampler.radius_m() + sampler.height_m(dir));
        let key = ChunkKey::containing_at(WorldPos::body_fixed(p), level, config);
        if keys.contains(&key) {
            continue;
        }
        let mut chunk = Chunk::for_key(key, config);
        sampler.fill_chunk(&mut chunk);
        if !chunk.has_surface() {
            continue;
        }
        let meshed = mesh_chunk_lod(&chunk, &std::array::from_fn(|_| None));
        let mut blended = meshed.clone();
        sampler.blend_surface_materials(key, &mut blended);
        if blended != meshed {
            keys.push(key);
            if keys.len() == count {
                break;
            }
        }
    }
    keys
}

/// Distinct chunks of `level` that hold the surface at points of the atlas rivers, visited with a
/// stride coprime with the point count (unless it is a multiple of 7919) so they spread over the
/// planet's rivers.
fn river_keys(
    sampler: &PlanetSampler,
    config: &WorldConfig,
    level: u8,
    count: usize,
) -> Vec<ChunkKey> {
    let points: Vec<DVec3> = sampler
        .atlas()
        .rivers()
        .iter()
        .flat_map(|r| r.points.iter().map(|p| p.dir))
        .collect();
    let mut keys = Vec::new();
    for k in 0..points.len() {
        let dir = points[(k * 7919) % points.len()];
        let p = dir * (sampler.radius_m() + sampler.height_m(dir));
        let key = ChunkKey::containing_at(WorldPos::body_fixed(p), level, config);
        if keys.contains(&key) {
            continue;
        }
        let mut chunk = Chunk::for_key(key, config);
        sampler.fill_chunk(&mut chunk);
        if chunk.has_surface() {
            keys.push(key);
            if keys.len() == count {
                break;
            }
        }
    }
    keys
}

/// The octree's shell test (`PlanetSampler::may_hold_surface`, D32): `classify` per call over keys
/// within three chunk extents of the surface along directions spread over the sphere, at levels
/// 0, 3, 6, 9 and 13 (those the octree can have). Prints a BENCH-CLASSIFY line per level.
fn measure_classify(
    sampler: &PlanetSampler,
    config: &WorldConfig,
    planet: &PlanetParams,
    runs: usize,
) {
    let golden_angle = std::f64::consts::PI * (3.0 - 5.0f64.sqrt());
    let count = 256;
    for level in [0u8, 3, 6, 9, 13] {
        if u32::from(level) >= *WorldConfig::LOD_LEVELS_RANGE.end() {
            continue;
        }
        let extent = ChunkKey::at_level(level, 0, 0, 0).extent_m(config.voxel_size_m);
        let mut keys = Vec::new();
        for i in 0..count {
            let y = 1.0 - 2.0 * (i as f64 + 0.5) / count as f64;
            let ring = (1.0 - y * y).sqrt();
            let angle = golden_angle * i as f64;
            let dir = DVec3::new(ring * angle.cos(), y, ring * angle.sin());
            let surface = sampler.radius_m() + sampler.height_m(dir);
            for k in -3..=3 {
                let p = dir * (surface + f64::from(k) * extent).max(0.0);
                keys.push(ChunkKey::containing_at(
                    WorldPos::body_fixed(p),
                    level,
                    config,
                ));
            }
        }
        let mut surface = 0;
        let mut times = Vec::with_capacity(runs);
        for _ in 0..runs.max(1) {
            surface = 0;
            let t0 = Instant::now();
            for &key in &keys {
                surface += usize::from(std::hint::black_box(sampler.may_hold_surface(key)));
            }
            times.push(ms(t0.elapsed()) * 1e3 / keys.len() as f64);
        }
        let us = percentile(&mut times, 0.5);
        println!(
            "BENCH-CLASSIFY radius_km={} voxel_size_m={} level={level} keys={} surface={surface} us_per_call_p50={us:.3}",
            planet.radius_km,
            config.voxel_size_m,
            keys.len()
        );
    }
}

fn time_fill(sampler: &PlanetSampler, config: &WorldConfig, key: ChunkKey, runs: usize) -> f64 {
    let mut times = Vec::with_capacity(runs);
    for _ in 0..runs {
        let mut chunk = Chunk::for_key(key, config);
        let t0 = Instant::now();
        sampler.fill_chunk(&mut chunk);
        times.push(ms(t0.elapsed()));
    }
    percentile(&mut times, 0.5)
}

fn ms(d: std::time::Duration) -> f64 {
    d.as_secs_f64() * 1.0e3
}

fn percentile(values: &mut [f64], p: f64) -> f64 {
    values.sort_by(f64::total_cmp);
    values[((values.len() - 1) as f64 * p).round() as usize]
}
