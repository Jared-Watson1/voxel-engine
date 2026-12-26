//! `vx_tools surface-map`: bakes the planet surface map (M4.8 A) on the default planet, prints a
//! BENCH-SURFACE-MAP line with the bake times, and writes an equirectangular PNG of a window of it
//! (engineering rule 5: the map is measured and looked at without a GPU).

use std::io::BufWriter;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use glam::DVec3;
use vx_core::PlanetParams;
use vx_worldgen::surface_map::{surface_map_texel_direction, surface_map_texel_of};
use vx_worldgen::{
    AtlasProgress, PlanetAtlas, PlanetSampler, SURFACE_MAP_SIZE, SurfaceMapInputs,
    bake_surface_map, material_layer_means, material_textures,
};

/// The game's material texture size (`vx_engine::app::startup`), whose layer means the bake reads.
const MATERIAL_TEXTURE_SIZE: u32 = 512;

struct Options {
    planet: Option<String>,
    seed: u64,
    size: u32,
    threads: usize,
    out: PathBuf,
    atlas_dir: Option<PathBuf>,
    /// Centre longitude and latitude and the width of the view in degrees.
    view: (f64, f64, f64),
    width_px: usize,
}

pub fn run(args: impl Iterator<Item = String>) -> Result<(), String> {
    let o = parse(args)?;
    let planet = match &o.planet {
        Some(name) => PlanetParams::load_preset(name).map_err(|e| format!("planet {name}: {e}"))?,
        None => PlanetParams::default(),
    };
    planet.validate().map_err(|e| e.to_string())?;
    let dir = o.atlas_dir.clone().or_else(PlanetAtlas::default_cache_dir);
    let (atlas, report) = PlanetAtlas::load_or_build(
        dir.as_deref(),
        o.seed,
        &planet,
        o.threads,
        &AtlasProgress::default(),
    );
    println!(
        "atlas {} in {:.0} ms",
        if report.cached { "loaded" } else { "built" },
        report.total_ms
    );
    let sampler = PlanetSampler::new(o.seed, &planet, 1.0, Arc::new(atlas));
    let begin = Instant::now();
    let textures = material_textures(o.seed, MATERIAL_TEXTURE_SIZE);
    let inputs = SurfaceMapInputs {
        size: o.size,
        layer_means: material_layer_means(&textures),
        threads: o.threads,
    };
    let means_ms = begin.elapsed().as_secs_f64() * 1.0e3;
    let (map, times) = bake_surface_map(&sampler, &inputs);
    println!(
        "BENCH-SURFACE-MAP size={} radius_km={} seed={} threads={} texels_ms={:.0} rivers_ms={:.0} river_texels={} means_ms={:.0}",
        o.size,
        planet.radius_km,
        o.seed,
        o.threads,
        times.texels_ms,
        times.rivers_ms,
        times.river_texels,
        means_ms
    );
    std::fs::create_dir_all(&o.out).map_err(|e| format!("{}: {e}", o.out.display()))?;
    let (lon0, lat0, span) = o.view;
    let w = o.width_px;
    let h = (w / 2).max(1);
    let mut rgb = vec![0u8; w * h * 3];
    let size = map.size;
    for y in 0..h {
        for x in 0..w {
            let lon = lon0 + span * ((x as f64 + 0.5) / w as f64 - 0.5);
            let lat = lat0 - 0.5 * span * ((y as f64 + 0.5) / h as f64 - 0.5);
            let (lat, lon) = (lat.to_radians(), lon.to_radians());
            let d = DVec3::new(lat.cos() * lon.cos(), lat.sin(), -lat.cos() * lon.sin());
            let (face, u, v) = surface_map_texel_of(d, size);
            let i = (u.floor() as i64).clamp(0, i64::from(size) - 1) as usize;
            let j = (v.floor() as i64).clamp(0, i64::from(size) - 1) as usize;
            let t = map.texels[(usize::from(face) * size as usize + j) * size as usize + i];
            rgb[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&t[..3]);
        }
    }
    let path = o.out.join("surface-map.png");
    let file = std::fs::File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), w as u32, h as u32);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder
        .write_header()
        .and_then(|mut wr| wr.write_image_data(&rgb))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    println!("wrote {}", path.display());
    // The texel directions are the bake's own: a round trip pins the PNG to the map's layout.
    debug_assert_eq!(
        surface_map_texel_of(surface_map_texel_direction(0, size, 3, 5), size).0,
        0
    );
    Ok(())
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Options, String> {
    let mut o = Options {
        planet: None,
        seed: 1,
        size: SURFACE_MAP_SIZE,
        threads: std::thread::available_parallelism().map_or(1, |n| n.get().min(7)),
        out: PathBuf::from("surface-map-out"),
        atlas_dir: None,
        view: (0.0, 0.0, 360.0),
        width_px: 2048,
    };
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        let bad = |e: String| format!("bad value for {flag}: {e}");
        match flag.as_str() {
            "--planet" => o.planet = Some(value),
            "--seed" => o.seed = value.parse().map_err(|e| bad(format!("{e}")))?,
            "--size" => o.size = value.parse().map_err(|e| bad(format!("{e}")))?,
            "--threads" => o.threads = value.parse().map_err(|e| bad(format!("{e}")))?,
            "--out" => o.out = PathBuf::from(value),
            "--atlas-dir" => o.atlas_dir = Some(PathBuf::from(value)),
            "--width" => o.width_px = value.parse().map_err(|e| bad(format!("{e}")))?,
            "--view" => {
                let v: Vec<f64> = value
                    .split(',')
                    .map(|s| s.trim().parse::<f64>())
                    .collect::<Result<_, _>>()
                    .map_err(|e| bad(format!("{e}")))?;
                if v.len() != 3 {
                    return Err(bad("expected <lon>,<lat>,<width>".into()));
                }
                o.view = (v[0], v[1], v[2]);
            }
            _ => return Err(format!("unknown flag {flag}")),
        }
    }
    Ok(o)
}
