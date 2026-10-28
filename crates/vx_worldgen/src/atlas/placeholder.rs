//! The synthetic placeholder atlas: fBm elevation with the sea level at the ocean fraction,
//! climate from latitude, biomes from the table, no rivers. Owned by M3 workstream A2 after the
//! interface commit; A1's pipeline replaces it as the real `build`.

use vx_core::PlanetParams;

use crate::seed::{derive_seed, splitmix64};
use crate::simplex::{LANES, open_simplex_2s_3d};

use super::pyramid::{BoundsPyramid, FaceGrids};
use super::{Biome, PlanetAtlas, RiverSegment, node_direction};

/// Seed stream of the placeholder's continent noise (the real pipeline has its own streams).
const STREAM_PLACEHOLDER: u64 = 0x30;

/// Smallest mip of the elevation, in cells per face edge.
pub(crate) const MIN_MIP_CELLS: u32 = 8;

pub(crate) fn build(seed: u64, params: &PlanetParams) -> PlanetAtlas {
    let n = params.atlas.cells_per_face.max(2);
    let radius_m = params.radius_m();
    let atlas = &params.atlas;
    let noise_seed = derive_seed(seed, STREAM_PLACEHOLDER);

    // Continents: five octaves of OpenSimplex2S over the sphere, the largest about a quarter of
    // the circumference, shaped so lowlands are flat and mountains sharp.
    let mut elevation = FaceGrids::new(n, 0.0);
    let scale = 2.5;
    for face in 0..6u8 {
        for j in -1..=n as i32 + 1 {
            let mut i = -1i32;
            while i <= n as i32 + 1 {
                let dirs: [glam::DVec3; LANES] = std::array::from_fn(|l| {
                    node_direction(face, n as i32, (i + l as i32).min(n as i32 + 1), j)
                });
                let mut sum = [0.0f64; LANES];
                let mut amplitude = 1.0;
                let mut frequency = scale;
                let mut norm = 0.0;
                for octave in 0..5 {
                    let v = open_simplex_2s_3d(
                        noise_seed + octave,
                        dirs.map(|d| d.x * frequency),
                        dirs.map(|d| d.y * frequency),
                        dirs.map(|d| d.z * frequency),
                    );
                    for (acc, value) in sum.iter_mut().zip(v) {
                        *acc += amplitude * f64::from(value);
                    }
                    norm += amplitude;
                    amplitude *= 0.5;
                    frequency *= 2.0;
                }
                for (l, total) in sum.iter().enumerate() {
                    let ii = i + l as i32;
                    if ii > n as i32 + 1 {
                        break;
                    }
                    let x = (total / norm).clamp(-1.0, 1.0);
                    // Signed square sharpens the peaks and flattens the basins.
                    let shaped = 0.5 * x + 0.5 * x * x.abs();
                    elevation.set(face, ii, j, shaped as f32);
                }
                i += LANES as i32;
            }
        }
    }

    // Sea level at the ocean fraction quantile of the interior nodes, then metres.
    let mut sorted: Vec<f32> = elevation.interior();
    sorted.sort_by(f32::total_cmp);
    let q = ((atlas.ocean_fraction * sorted.len() as f64) as usize).min(sorted.len() - 1);
    let sea = sorted[q];
    let top = sorted[sorted.len() - 1];
    let bottom = sorted[0];
    let up = if top > sea {
        atlas.relief_m as f32 / (top - sea)
    } else {
        1.0
    };
    let down = if sea > bottom {
        atlas.ocean_depth_m as f32 / (sea - bottom)
    } else {
        1.0
    };
    for v in elevation.data.iter_mut() {
        let d = *v - sea;
        *v = if d >= 0.0 { d * up } else { d * down };
    }

    let mut water_level = FaceGrids::new(n, PlanetAtlas::NO_WATER);
    let mut roughness = FaceGrids::new(n, 0.5);
    let mut hardness = FaceGrids::new(n, 0.5);
    let mut temperature = FaceGrids::new(n, 0.0);
    let mut moisture = FaceGrids::new(n, 0.5);
    let mut coast = FaceGrids::new(n, 0.0);
    let mut biome = vec![Biome::Ocean as u8; elevation.data.len()];
    for face in 0..6u8 {
        for j in -1..=n as i32 + 1 {
            for i in -1..=n as i32 + 1 {
                let d = node_direction(face, n as i32, i, j);
                let e = f64::from(elevation.get(face, i, j));
                let lat_sin = d.y.clamp(-1.0, 1.0);
                let cos2 = 1.0 - lat_sin * lat_sin;
                let sea_level_t = atlas.pole_temperature_c
                    + (atlas.equator_temperature_c - atlas.pole_temperature_c) * cos2;
                let t = sea_level_t - atlas.lapse_rate_c_per_km * e.max(0.0) / 1000.0;
                let m = (0.35 + 0.65 * cos2 * (1.0 - 0.5 * lat_sin.abs())).clamp(0.0, 1.0);
                let r = ((e / atlas.relief_m).clamp(0.0, 1.0)).sqrt();
                let h = (splitmix64(
                    seed ^ ((face as u64) << 48) ^ ((i + 2) as u64) << 24 ^ (j + 2) as u64,
                ) & 0xffff) as f64
                    / 65535.0;
                temperature.set(face, i, j, t as f32);
                moisture.set(face, i, j, m as f32);
                roughness.set(face, i, j, r as f32);
                hardness.set(face, i, j, (0.3 + 0.4 * h) as f32);
                coast.set(face, i, j, if e > 0.0 { (e * 50.0) as f32 } else { 0.0 });
                if e <= 0.0 {
                    water_level.set(face, i, j, 0.0);
                }
                let k = elevation.index(face, i, j);
                biome[k] = biome_of(e, t, m, atlas.snow_temperature_c) as u8;
            }
        }
    }

    finish(
        seed,
        params,
        radius_m,
        n,
        elevation,
        water_level,
        roughness,
        hardness,
        temperature,
        moisture,
        coast,
        biome,
        Vec::new(),
        0,
    )
}

/// The Whittaker style table of D31 (A2 may refine the bands).
pub(crate) fn biome_of(elevation_m: f64, temperature_c: f64, moisture: f64, snow_c: f64) -> Biome {
    if elevation_m <= 0.0 {
        return Biome::Ocean;
    }
    if temperature_c < snow_c {
        return Biome::Ice;
    }
    if temperature_c < snow_c + 6.0 {
        return if elevation_m > 1500.0 {
            Biome::Alpine
        } else {
            Biome::Tundra
        };
    }
    if temperature_c < 8.0 {
        return if moisture > 0.3 {
            Biome::Boreal
        } else {
            Biome::Tundra
        };
    }
    if temperature_c < 20.0 {
        return if moisture > 0.45 {
            Biome::Temperate
        } else if moisture > 0.2 {
            Biome::Grassland
        } else {
            Biome::Desert
        };
    }
    if moisture > 0.6 {
        Biome::Tropical
    } else if moisture > 0.25 {
        Biome::Savanna
    } else {
        Biome::Desert
    }
}

/// Assembles an atlas from complete channels: ghost rings, mips, the bounds pyramid, the river
/// cell lists and the GPU water layers. Shared by the placeholder and the pipeline.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish(
    seed: u64,
    params: &PlanetParams,
    radius_m: f64,
    n: u32,
    mut elevation: FaceGrids,
    mut water_level: FaceGrids,
    mut roughness: FaceGrids,
    mut hardness: FaceGrids,
    mut temperature: FaceGrids,
    mut moisture: FaceGrids,
    mut coast: FaceGrids,
    biome: Vec<u8>,
    rivers: Vec<super::River>,
    lakes: usize,
) -> PlanetAtlas {
    for g in [
        &mut elevation,
        &mut roughness,
        &mut hardness,
        &mut temperature,
        &mut moisture,
        &mut coast,
    ] {
        g.fill_ghosts();
    }
    // Water levels are piecewise constant: ghosts take the nearest interior value through the
    // same fill (the interpolant of a constant region is that constant).
    water_level.fill_ghosts();

    let mut mips = vec![elevation.clone()];
    while mips.last().is_some_and(|m| m.cells / 2 >= MIN_MIP_CELLS) {
        let next = mips.last().unwrap().half();
        mips.push(next);
    }

    // Noise reach per node: the shape noise at the node's roughness plus the detail noise.
    let t = &params.terrain;
    let mut reach = FaceGrids::new(n, 0.0);
    for k in 0..reach.data.len() {
        let r = f64::from(roughness.data[k]).clamp(0.0, 1.0);
        let amplitude = t.relief_noise_m * (t.plains_roughness + (1.0 - t.plains_roughness) * r);
        reach.data[k] = (amplitude * 1.5 + t.detail_amplitude_m) as f32;
    }
    // The carve reach is the deepest channel of any river near the node; none in the placeholder,
    // the pipeline widens `low` per cell.
    let low = reach.clone();
    let bounds = BoundsPyramid::build(&elevation, &low, &reach);

    let cells = (n * n) as usize;
    let river_cell_offsets = vec![0u32; 6 * cells + 1];
    let river_cell_segments: Vec<RiverSegment> = Vec::new();
    let water_level_layers = water_level.interior();

    PlanetAtlas {
        key: super::file::cache_key(seed, params),
        radius_m,
        cells: n,
        elevation,
        water_level,
        roughness,
        hardness,
        temperature,
        moisture,
        coast_distance: coast,
        biome,
        elevation_mips: mips,
        bounds,
        rivers,
        river_cell_offsets,
        river_cell_segments,
        lakes,
        water_level_layers,
    }
}
