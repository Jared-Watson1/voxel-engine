//! The planet surface map for the far terrain (M4.8 A): loaded from the atlas cache directory or
//! baked by `vx_worldgen::bake_surface_map` and written there, on the startup thread after the
//! planet appears (D9), then handed to the renderer in the format the device samples.

use std::io::{BufReader, BufWriter};
use std::path::Path;
use std::time::Instant;

use vx_render::SurfaceMap;
use vx_worldgen::{
    PlanetSampler, SURFACE_MAP_SIZE, SurfaceMapInputs, bake_surface_map, surface_map_key,
};

/// The map of `sampler`'s planet: read from `cache_dir` when a file of its key is there, else
/// baked with `threads` workers and written there (a failed write is logged, not fatal). BC1
/// when `bc` (the device samples BC compressed textures), else the RGBA8 form one level down.
pub fn load_or_bake(
    sampler: &PlanetSampler,
    layer_means: Vec<[f32; 3]>,
    cache_dir: Option<&Path>,
    bc: bool,
    threads: usize,
) -> SurfaceMap {
    let inputs = SurfaceMapInputs {
        size: SURFACE_MAP_SIZE,
        layer_means,
        threads,
    };
    let key = surface_map_key(sampler, &inputs);
    let path = cache_dir.map(|d| d.join(format!("{key:016x}.surface")));
    let begin = Instant::now();
    let cached = path.as_deref().and_then(|p| {
        let file = std::fs::File::open(p).ok()?;
        match SurfaceMap::read_from(&mut BufReader::new(file), key) {
            Ok(map) => Some(map),
            Err(e) => {
                tracing::warn!("surface map cache {}: {e}; baking", p.display());
                None
            }
        }
    });
    let map = match cached {
        Some(map) => {
            tracing::info!(
                "surface map loaded in {:.0} ms ({} texels per face, {:.1} MB)",
                begin.elapsed().as_secs_f64() * 1.0e3,
                map.size,
                map.bytes() as f64 / 1.0e6
            );
            map
        }
        None => {
            let (image, times) = bake_surface_map(sampler, &inputs);
            let texel_m =
                (std::f64::consts::FRAC_PI_2 * sampler.radius_m() / f64::from(image.size)) as f32;
            let encode = Instant::now();
            let map = SurfaceMap::encode_bc1(image.size, &image.texels, texel_m);
            tracing::info!(
                "surface map baked: {} texels per face with {threads} threads, texels {:.0} ms, \
                 rivers {:.0} ms ({} texels), BC1 {:.0} ms, {:.1} MB",
                image.size,
                times.texels_ms,
                times.rivers_ms,
                times.river_texels,
                encode.elapsed().as_secs_f64() * 1.0e3,
                map.bytes() as f64 / 1.0e6
            );
            if let Some(p) = &path {
                let written = std::fs::File::create(p)
                    .and_then(|f| map.write_to(&mut BufWriter::new(f), key));
                if let Err(e) = written {
                    tracing::warn!("surface map cache {}: {e}", p.display());
                }
            }
            map
        }
    };
    if bc { map } else { map.to_rgba8_half() }
}
