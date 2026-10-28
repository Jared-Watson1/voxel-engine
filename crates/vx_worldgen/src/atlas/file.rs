//! The atlas cache file and key (D31). Owned by M3 workstream A2 after the interface commit:
//! `write_to` and `read_from` are interface stubs here.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use vx_core::PlanetParams;

use crate::seed::splitmix64;

use super::{ATLAS_VERSION, AtlasKey, AtlasProgress, AtlasReport, PlanetAtlas};

/// Hashes the seed, the version and the bit patterns of every parameter the atlas reads.
pub(crate) fn cache_key(seed: u64, params: &PlanetParams) -> AtlasKey {
    let mut h = splitmix64(seed ^ (u64::from(ATLAS_VERSION) << 32));
    let mut mix = |v: u64| {
        h = splitmix64(h ^ v);
    };
    let f = |x: f64| x.to_bits();
    mix(f(params.radius_km));
    let a = &params.atlas;
    mix(u64::from(a.cells_per_face));
    mix(u64::from(a.plate_count));
    mix(f(a.ocean_fraction));
    mix(f(a.relief_m));
    mix(f(a.ocean_depth_m));
    mix(u64::from(a.erosion_steps));
    mix(f(a.erosion_strength));
    mix(f(a.river_area_km2));
    mix(f(a.equator_temperature_c));
    mix(f(a.pole_temperature_c));
    mix(f(a.lapse_rate_c_per_km));
    mix(f(a.moisture_range_km));
    mix(f(a.snow_temperature_c));
    let t = &params.terrain;
    mix(f(t.relief_noise_m));
    mix(f(t.plains_roughness));
    mix(f(t.detail_amplitude_m));
    mix(f(t.river_width_m));
    mix(f(t.river_depth_m));
    mix(f(t.valley_width_factor));
    AtlasKey(h)
}

pub(crate) fn write_to(_atlas: &PlanetAtlas, _writer: &mut impl Write) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "atlas files are not implemented yet (M3 workstream A2)",
    ))
}

pub(crate) fn read_from(
    _reader: &mut impl Read,
    _expected: AtlasKey,
) -> std::io::Result<PlanetAtlas> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "atlas files are not implemented yet (M3 workstream A2)",
    ))
}

pub(crate) fn default_cache_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("VX_ATLAS_DIR") {
        return Some(PathBuf::from(dir));
    }
    std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache/voxel-engine/atlas"))
}

pub(crate) fn load_or_build(
    cache_dir: Option<&Path>,
    seed: u64,
    params: &PlanetParams,
    threads: usize,
    progress: &AtlasProgress,
) -> (PlanetAtlas, AtlasReport) {
    let start = Instant::now();
    let key = cache_key(seed, params);
    if let Some(dir) = cache_dir {
        let path = dir.join(format!("{:016x}.atlas", key.0));
        if let Ok(mut file) = std::fs::File::open(&path)
            && let Ok(atlas) = PlanetAtlas::read_from(&mut file, key)
        {
            return (
                atlas,
                AtlasReport {
                    cached: true,
                    total_ms: start.elapsed().as_secs_f64() * 1.0e3,
                    stage_ms: Vec::new(),
                },
            );
        }
    }
    let atlas = PlanetAtlas::build(seed, params, threads.max(1), progress);
    let total_ms = start.elapsed().as_secs_f64() * 1.0e3;
    if let Some(dir) = cache_dir {
        // A failed write is a lost cache, never an error for the caller.
        let _ = std::fs::create_dir_all(dir);
        let path = dir.join(format!("{:016x}.atlas", key.0));
        let tmp = dir.join(format!("{:016x}.atlas.tmp", std::process::id()));
        if let Ok(mut file) = std::fs::File::create(&tmp) {
            if atlas.write_to(&mut file).is_ok() {
                let _ = std::fs::rename(&tmp, &path);
            } else {
                let _ = std::fs::remove_file(&tmp);
            }
        }
    }
    (
        atlas,
        AtlasReport {
            cached: false,
            total_ms,
            stage_ms: Vec::new(),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_key_follows_the_seed_the_version_and_the_parameters() {
        let p = PlanetParams::default();
        let a = cache_key(1, &p);
        assert_eq!(a, cache_key(1, &p));
        assert_ne!(a, cache_key(2, &p));
        let mut q = p;
        q.atlas.ocean_fraction += 0.01;
        assert_ne!(a, cache_key(1, &q));
        let mut r = p;
        r.atmosphere.mie_asymmetry = 0.5;
        assert_eq!(a, cache_key(1, &r), "the atmosphere is not an atlas input");
    }
}
