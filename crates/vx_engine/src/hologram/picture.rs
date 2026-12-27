//! The planet's picture for the hologram (D104), from the atlas: land in the colours of its biomes
//! with shaded relief, the sea by its depth, ice and snow pale.

use glam::DVec3;
use vx_core::CancelToken;
use vx_render::HologramMap;
use vx_worldgen::surface_map::surface_map_texel_direction;
use vx_worldgen::{AtlasChannel, Biome, PlanetAtlas, PlanetSampler};

use crate::control::geometry::tangent_axes;

/// Texels per edge of a face.
pub(super) const SIZE: u32 = 256;

/// Colours as they show, in sRGB.
type Rgb = [f64; 3];

const SHALLOW: Rgb = [44.0, 122.0, 150.0];
const DEEP: Rgb = [5.0, 18.0, 42.0];
const SNOW: Rgb = [226.0, 238.0, 246.0];
/// By [`Biome`]. A node of the sea beside a land texel is a beach.
const LAND: [Rgb; Biome::COUNT] = [
    [176.0, 166.0, 124.0],
    SNOW,
    [142.0, 148.0, 126.0],
    [62.0, 102.0, 76.0],
    [78.0, 134.0, 70.0],
    [138.0, 160.0, 82.0],
    [212.0, 182.0, 122.0],
    [176.0, 162.0, 84.0],
    [42.0, 116.0, 58.0],
    [156.0, 150.0, 142.0],
];
/// How much steeper the ground is shaded than it is.
const RELIEF: f64 = 5.0;
/// Where the light of the relief comes from: east, north and up. From the north west, as on
/// printed maps, else valleys read as ridges.
const LIGHT: DVec3 = DVec3::new(-0.55, 0.55, 0.63);
/// The least and the most of the light on a slope against that on level ground.
const SHADE: [f64; 2] = [0.4, 1.45];
/// Degrees over which the ground turns white below the temperature of snow.
const SNOW_BAND_C: f64 = 4.0;
/// How white frozen lakes and salt flats are: many are a single texel and would be specks.
const PALE_LAKE: f64 = 0.45;

fn mix(a: Rgb, b: Rgb, t: f64) -> Rgb {
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t)
}

/// Six faces of `size` texels per edge; `None` once it is `cancelled`.
pub(super) fn make(
    sampler: &PlanetSampler,
    size: u32,
    cancelled: &CancelToken,
) -> Option<HologramMap> {
    profiling::scope!("hologram picture");
    let atlas = &**sampler.atlas();
    let radius_m = sampler.radius_m();
    let snow_c = sampler.params().atlas.snow_temperature_c;
    // Most of the sea is less deep by far than its trenches.
    let deep_m = f64::from(-0.5 * atlas.global_bounds_m().0).max(1.0);
    let side = size as usize + 2;
    let mut texels = Vec::with_capacity(6 * (size * size) as usize);
    for face in 0..6 {
        // With a ring of the neighbours for the slopes.
        let mut ground = Vec::with_capacity(side * side);
        for j in -1..=size as i32 {
            if cancelled.is_cancelled() {
                return None;
            }
            ground.extend((-1..=size as i32).map(|i| {
                let dir = surface_map_texel_direction(face, size, i, j);
                (dir, atlas.elevation_m(dir))
            }));
        }
        let point = |k: usize| {
            let (dir, height_m) = ground[k];
            dir * (radius_m + RELIEF * height_m.max(0.0))
        };
        for j in 1..=size as usize {
            if cancelled.is_cancelled() {
                return None;
            }
            for i in 1..=size as usize {
                let k = j * side + i;
                let (dir, height_m) = ground[k];
                let water_m = atlas.water_level_m(dir);
                if height_m <= water_m {
                    let depth = ((water_m - height_m) / deep_m).clamp(0.0, 1.0);
                    texels.push(texel(mix(SHALLOW, DEEP, depth.sqrt()), 0));
                    continue;
                }
                // A lake without water is frozen over or a salt flat.
                let is_pale = atlas.lake_at(dir).is_some()
                    && water_m <= f64::from(PlanetAtlas::NO_WATER) * 0.5;
                let quarter = [1, side].map(|step| 0.25 * (ground[k + step].0 - dir));
                let mut colour = land(atlas, dir, quarter);
                let temperature_c = atlas.interpolate(AtlasChannel::Temperature, dir);
                let snow = ((snow_c - temperature_c) / SNOW_BAND_C).clamp(0.0, 1.0);
                colour = mix(
                    colour,
                    SNOW,
                    if is_pale { snow.max(PALE_LAKE) } else { snow },
                );
                let across = point(k + 1) - point(k - 1);
                let along = point(k + side) - point(k - side);
                let light = shade(dir, across.cross(along));
                texels.push(texel(colour.map(|c| c * light), 255));
            }
        }
    }
    Some(HologramMap { size, texels })
}

fn texel(colour: Rgb, land: u8) -> [u8; 4] {
    let [r, g, b] = colour.map(|c| c.round().clamp(0.0, 255.0) as u8);
    [r, g, b, land]
}

/// The mean of the biomes at four places of a texel, `quarter` of which go along its two edges.
fn land(atlas: &PlanetAtlas, dir: DVec3, quarter: [DVec3; 2]) -> Rgb {
    let mut sum = [0.0; 3];
    for (u, v) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        let biome = atlas.biome_at((dir + quarter[0] * u + quarter[1] * v).normalize());
        let colour = LAND[biome as usize];
        sum = std::array::from_fn(|k| sum[k] + 0.25 * colour[k]);
    }
    sum
}

/// The light on ground with this normal, of any length and either way, against level ground.
fn shade(up: DVec3, normal: DVec3) -> f64 {
    let normal = normal.normalize_or(up);
    let normal = normal * normal.dot(up).signum();
    let (east, north) = tangent_axes(up);
    let light = east * LIGHT.x + north * LIGHT.y + up * LIGHT.z;
    (normal.dot(light) / LIGHT.z).clamp(SHADE[0], SHADE[1])
}
