use vx_voxel::Material;

use crate::seed::{STREAM_TEXTURES, derive_seed64, splitmix64};

/// Lattice cells across the image at the coarsest octave; each finer octave doubles it.
const BASE_PERIOD: u32 = 8;
/// Smallest lattice cell in texels. Finer octaves would put most of their variation between
/// adjacent texels, which reads as noise rather than surface detail.
const MIN_CELL_PX: u32 = 4;
/// Amplitude ratio between successive octaves.
const OCTAVE_GAIN: f64 = 0.5;
/// Octaves of the hue variation fractal: broad patches only.
const TINT_OCTAVES: usize = 3;
/// Ridge value (0 to 1) above which a rock vein darkens the surface.
const VEIN_THRESHOLD: f64 = 0.82;
/// Edge of a mosaic cell in texels.
const MOSAIC_CELL_PX: u32 = 4;
/// Broad variation (noise in -1 to 1) below which a texel lies in a hollow, and the further depth
/// over which the hollow deepens to the recipe's full cavity.
const HOLLOW_FROM: f64 = -0.1;
const HOLLOW_DEPTH: f64 = 0.6;
/// Debug colour of the air layer, never visible on a correct mesh.
const AIR_RGBA: [u8; 4] = [255, 0, 255, 255];

/// Procedural material albedo layers (D18): one RGBA8 sRGB image per material id, layer index
/// equal to the id (0 is air and gets a debug colour), all `size` by `size`, row major. The alpha
/// is the openness (D39): 255 on open surface, lower in the hollows and cracks the recipe draws;
/// the terrain shader stores one minus it as the cavity, which dims the ambient light only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaterialTextureSet {
    /// Edge of every layer in texels.
    pub size: u32,
    /// RGBA8 sRGB pixels per layer, row major, `size * size * 4` bytes each; the alpha is the
    /// openness (linear, 255 for none of the ambient light blocked).
    pub layers: Vec<Vec<u8>>,
}

impl MaterialTextureSet {
    /// Number of layers, one per material id.
    pub fn layer_count(&self) -> u32 {
        self.layers.len() as u32
    }

    /// Total bytes of all layers.
    pub fn bytes(&self) -> usize {
        self.layers.iter().map(Vec::len).sum()
    }
}

/// Generates [`vx_voxel::Material::COUNT`] tileable layers from seeded noise. Pure in
/// (seed, size); runs on a worker at startup.
///
/// Every layer is built from value noise on lattices that wrap at the image edge, so the result
/// tiles by construction. Only arithmetic, `floor`, `abs` and `clamp` are used (D5).
pub fn material_textures(seed: u64, size: u32) -> MaterialTextureSet {
    profiling::scope!("material_textures");
    let texture_seed = derive_seed64(seed, STREAM_TEXTURES);
    let layers = (0..Material::COUNT)
        .map(|id| layer(texture_seed, size, Material(id as u8)))
        .collect();
    MaterialTextureSet { size, layers }
}

/// GGX roughness per material id for the lighting pass (D39), one per texture layer: rock 0.8,
/// soil 0.9, grass 0.85, sand 0.7, snow 0.55, ice 0.15, gravel 0.8, basalt 0.65, dry grass 0.85,
/// tundra 0.9, red rock 0.8, mud 0.45, and 1.0 for air, which is never a surface.
pub fn material_roughness() -> [f32; Material::COUNT] {
    std::array::from_fn(|id| match Material(id as u8) {
        Material::ROCK => 0.8,
        Material::SOIL => 0.9,
        Material::GRASS => 0.85,
        Material::SAND => 0.7,
        Material::SNOW => 0.55,
        Material::ICE => 0.15,
        Material::GRAVEL => 0.8,
        Material::BASALT => 0.65,
        Material::DRY_GRASS => 0.85,
        Material::TUNDRA => 0.9,
        Material::RED_ROCK => 0.8,
        Material::MUD => 0.45,
        _ => 1.0,
    })
}

/// Colour recipe of one material, sRGB 0 to 255 per channel.
#[derive(Clone, Copy)]
struct Recipe {
    /// Mean colour.
    base: [f64; 3],
    /// Per channel amplitude of the broad fractal variation (noise in -1 to 1).
    variation: [f64; 3],
    /// Colour added in proportion to a second, coarser fractal mapped to 0 to 1.
    tint: [f64; 3],
    /// Amplitude of the finest lattice, equal on all channels (grain).
    speckle: f64,
    /// Amplitude of the mosaic: one flat value per `MOSAIC_CELL_PX` square with hard edges, the
    /// crisp block face detail of the art direction.
    mosaic: f64,
    /// Darkening along the ridges of a third fractal (rock veins); zero disables it.
    veins: f64,
    /// Share of the ambient light blocked at the bottom of the hollows of the broad variation
    /// (D39): pebbles and grass blades deep, snow and ice nearly smooth.
    cavity: f64,
}

/// Albedo recipes after the art direction (design document, Art direction, amended by D63): the
/// pale cream grey limestone, light sand and bright snow of Lay of the Land and the biome palette
/// of D34 (warm red desert rock, white blue ice, dark basalt, brown mud, grey scree), with the
/// ground covers in natural colours: a meadow green grass, straw dry grass, grey green tundra and
/// a plain brown soil, each near the middle of the moisture palette the terrain pass moves it
/// along (D58), so its multipliers stay near 1. `MEAN_*` in `terrain.wgsl` is the linear form
/// of each cover's base plus half its tint.
fn recipe(material: Material) -> Recipe {
    match material {
        // Bright white blue with faint blue cracks.
        Material::ICE => Recipe {
            base: [200.0, 224.0, 242.0],
            variation: [6.0, 6.0, 4.0],
            tint: [-12.0, -5.0, 3.0],
            speckle: 2.0,
            mosaic: 6.0,
            veins: 16.0,
            cavity: 0.1,
        },
        // Scree of the pale limestone: a slightly warm grey with crisp pebbles.
        Material::GRAVEL => Recipe {
            base: [154.0, 149.0, 138.0],
            variation: [14.0, 13.0, 12.0],
            tint: [8.0, 6.0, 2.0],
            speckle: 7.0,
            mosaic: 14.0,
            veins: 0.0,
            cavity: 0.5,
        },
        // A dark cool grey for the deep sea floor.
        Material::BASALT => Recipe {
            base: [54.0, 56.0, 62.0],
            variation: [8.0, 8.0, 9.0],
            tint: [4.0, 4.0, 6.0],
            speckle: 4.0,
            mosaic: 8.0,
            veins: 14.0,
            cavity: 0.35,
        },
        // Savanna and steppe: straw, greener in broad patches.
        Material::DRY_GRASS => Recipe {
            base: [172.0, 152.0, 92.0],
            variation: [14.0, 14.0, 8.0],
            tint: [-14.0, 10.0, -6.0],
            speckle: 5.0,
            mosaic: 12.0,
            veins: 0.0,
            cavity: 0.4,
        },
        // Grey green moss and heath with paler lichen patches.
        Material::TUNDRA => Recipe {
            base: [118.0, 124.0, 96.0],
            variation: [14.0, 14.0, 12.0],
            tint: [18.0, 12.0, 4.0],
            speckle: 5.0,
            mosaic: 10.0,
            veins: 0.0,
            cavity: 0.4,
        },
        // Warm desert sandstone, banded.
        Material::RED_ROCK => Recipe {
            base: [180.0, 108.0, 70.0],
            variation: [16.0, 12.0, 10.0],
            tint: [12.0, 6.0, 0.0],
            speckle: 4.0,
            mosaic: 12.0,
            veins: 26.0,
            cavity: 0.35,
        },
        // Brown silt of shallow sea and lake floors.
        Material::MUD => Recipe {
            base: [98.0, 80.0, 58.0],
            variation: [10.0, 8.0, 6.0],
            tint: [6.0, 6.0, 4.0],
            speckle: 4.0,
            mosaic: 8.0,
            veins: 0.0,
            cavity: 0.2,
        },
        // A plain brown earth; the terrain pass shades it from pale dry to dark wet (D58).
        Material::SOIL => Recipe {
            base: [124.0, 104.0, 82.0],
            variation: [14.0, 12.0, 9.0],
            tint: [12.0, 8.0, 4.0],
            speckle: 5.0,
            mosaic: 10.0,
            veins: 0.0,
            cavity: 0.35,
        },
        // A meadow green; the terrain pass moves it along the moisture palette (D58, D63).
        Material::GRASS => Recipe {
            base: [92.0, 124.0, 54.0],
            variation: [10.0, 16.0, 6.0],
            tint: [24.0, 14.0, -6.0],
            speckle: 4.0,
            mosaic: 12.0,
            veins: 0.0,
            cavity: 0.45,
        },
        Material::SAND => Recipe {
            base: [214.0, 198.0, 152.0],
            variation: [8.0, 8.0, 7.0],
            tint: [8.0, 5.0, -2.0],
            speckle: 4.0,
            mosaic: 6.0,
            veins: 0.0,
            cavity: 0.15,
        },
        Material::SNOW => Recipe {
            base: [232.0, 237.0, 244.0],
            variation: [5.0, 5.0, 4.0],
            tint: [-6.0, -3.0, 2.0],
            speckle: 3.0,
            mosaic: 4.0,
            veins: 0.0,
            cavity: 0.1,
        },
        _ => Recipe {
            base: [190.0, 184.0, 166.0],
            variation: [14.0, 14.0, 13.0],
            tint: [10.0, 7.0, 2.0],
            speckle: 5.0,
            mosaic: 12.0,
            veins: 34.0,
            cavity: 0.35,
        },
    }
}

fn layer(texture_seed: u64, size: u32, material: Material) -> Vec<u8> {
    let texels = size as usize * size as usize;
    if material == Material::AIR {
        return AIR_RGBA.repeat(texels);
    }
    let recipe = recipe(material);
    let layer_seed = splitmix64(texture_seed ^ (u64::from(material.0) << 56));
    let variation = PeriodicFbm::new(splitmix64(layer_seed ^ 0x11), size, usize::MAX);
    let tint = PeriodicFbm::new(splitmix64(layer_seed ^ 0x22), size, TINT_OCTAVES);
    let veins = (recipe.veins > 0.0)
        .then(|| PeriodicFbm::new(splitmix64(layer_seed ^ 0x33), size, usize::MAX));
    let speckle = PeriodicLattice::new(splitmix64(layer_seed ^ 0x44), (size / 2).max(1));
    // Tiny layers (debug sizes) skip the mosaic: a few cells across would dominate the image.
    let mosaic_period = size / MOSAIC_CELL_PX;
    let mosaic_amplitude = if mosaic_period >= 8 {
        recipe.mosaic
    } else {
        0.0
    };
    let mosaic = PeriodicLattice::new(splitmix64(layer_seed ^ 0x55), mosaic_period.max(1));
    let size_f = f64::from(size);

    let mut out = Vec::with_capacity(texels * 4);
    for y in 0..size {
        for x in 0..size {
            let v = variation.at_texel(x, y);
            let t = tint.at_texel(x, y) * 0.5 + 0.5;
            let s = speckle.at_texel(x, y, size_f);
            let m = mosaic.at_cell(x, y, size_f);
            let crack = veins.as_ref().map_or(0.0, |veins| {
                let ridge = 1.0 - veins.at_texel(x, y).abs();
                let mask = ((ridge - VEIN_THRESHOLD) / (1.0 - VEIN_THRESHOLD)).clamp(0.0, 1.0);
                fade(mask)
            });
            let dark = recipe.veins * crack;
            for ((base, variation), tint) in
                recipe.base.iter().zip(&recipe.variation).zip(&recipe.tint)
            {
                let value =
                    base + variation * v + tint * t + recipe.speckle * s + mosaic_amplitude * m
                        - dark;
                out.push(value.round().clamp(0.0, 255.0) as u8);
            }
            // The middle of a vein is a crack as deep as the deepest hollow.
            let hollow = ((HOLLOW_FROM - v) / HOLLOW_DEPTH).clamp(0.0, 1.0);
            let cavity = recipe.cavity * hollow.max(crack * crack);
            out.push(((1.0 - cavity) * 255.0).round().clamp(0.0, 255.0) as u8);
        }
    }
    out
}

/// Value noise on a square lattice of `period` cells that wraps, so any image whose edge spans a
/// whole number of periods tiles seamlessly.
struct PeriodicLattice {
    period: u32,
    values: Vec<f64>,
}

impl PeriodicLattice {
    fn new(seed: u64, period: u32) -> Self {
        let values = (0..period)
            .flat_map(|j| {
                (0..period)
                    .map(move |i| unit(splitmix64(seed ^ (u64::from(j) << 32 | u64::from(i)))))
            })
            .collect();
        Self { period, values }
    }

    /// Value at texel `(x, y)` of an image `size` texels wide, in -1 to 1.
    fn at_texel(&self, x: u32, y: u32, size: f64) -> f64 {
        let period = f64::from(self.period);
        self.sample(f64::from(x) * period / size, f64::from(y) * period / size)
    }

    /// Value of the lattice cell holding texel `(x, y)`, without interpolation: hard edged
    /// squares.
    fn at_cell(&self, x: u32, y: u32, size: f64) -> f64 {
        let period = f64::from(self.period);
        let i = ((f64::from(x) * period / size).floor() as u32).min(self.period - 1);
        let j = ((f64::from(y) * period / size).floor() as u32).min(self.period - 1);
        self.values[(j * self.period + i) as usize]
    }

    /// Value at lattice coordinates `(u, v)` in cells, both at least zero.
    fn sample(&self, u: f64, v: f64) -> f64 {
        let cu = u.floor();
        let cv = v.floor();
        let fu = fade(u - cu);
        let fv = fade(v - cv);
        let p = self.period;
        let i0 = (cu as u32) % p;
        let i1 = (i0 + 1) % p;
        let j0 = (cv as u32) % p;
        let j1 = (j0 + 1) % p;
        let at = |i: u32, j: u32| self.values[(j * p + i) as usize];
        let top = at(i0, j0) + (at(i1, j0) - at(i0, j0)) * fu;
        let bottom = at(i0, j1) + (at(i1, j1) - at(i0, j1)) * fu;
        top + (bottom - top) * fv
    }
}

/// Octaves of [`PeriodicLattice`] from `BASE_PERIOD` cells up to cells of `MIN_CELL_PX` texels,
/// normalised to -1 to 1.
struct PeriodicFbm {
    size: f64,
    octaves: Vec<(PeriodicLattice, f64)>,
    norm: f64,
}

impl PeriodicFbm {
    fn new(seed: u64, size: u32, max_octaves: usize) -> Self {
        let mut octaves = Vec::new();
        let mut period = BASE_PERIOD.min((size / MIN_CELL_PX).max(1));
        let mut amplitude = 1.0;
        let mut norm = 0.0;
        loop {
            let octave = octaves.len() as u64;
            octaves.push((
                PeriodicLattice::new(splitmix64(seed ^ octave), period),
                amplitude,
            ));
            norm += amplitude;
            if octaves.len() >= max_octaves || period.saturating_mul(2 * MIN_CELL_PX) > size {
                break;
            }
            period *= 2;
            amplitude *= OCTAVE_GAIN;
        }
        Self {
            size: f64::from(size),
            octaves,
            norm,
        }
    }

    fn at_texel(&self, x: u32, y: u32) -> f64 {
        let sum: f64 = self
            .octaves
            .iter()
            .map(|(lattice, amplitude)| amplitude * lattice.at_texel(x, y, self.size))
            .sum();
        sum / self.norm
    }
}

/// Maps a hash to -1 to 1 from its top 53 bits.
fn unit(hash: u64) -> f64 {
    (hash >> 11) as f64 * (2.0 / (1u64 << 53) as f64) - 1.0
}

/// Quintic smoothstep (Perlin, "Improving noise", 2002): zero first and second derivatives at
/// both ends, so lattice cell borders stay invisible.
fn fade(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;

    /// Upper bound on the mean per channel difference across a seam: a seam is gentle.
    const SEAM_MEAN_TOLERANCE: f64 = 12.0;

    /// Largest per channel difference between any two texels `step` apart along `axis` (0 for x,
    /// 1 for y), and the mean of the differences across the wrap when `step` is `size - 1`.
    fn adjacent_differences(layer: &[u8], size: u32, axis: usize, step: u32) -> (i32, f64) {
        let mut max = 0;
        let mut sum = 0.0;
        let mut count = 0.0;
        for j in 0..size {
            for i in 0..size - step {
                let (a, b) = if axis == 0 {
                    (texel(layer, size, i, j), texel(layer, size, i + step, j))
                } else {
                    (texel(layer, size, j, i), texel(layer, size, j, i + step))
                };
                for c in 0..3 {
                    let d = (a[c] - b[c]).abs();
                    max = max.max(d);
                    sum += f64::from(d);
                    count += 1.0;
                }
            }
        }
        (max, sum / count)
    }

    fn texel(layer: &[u8], size: u32, x: u32, y: u32) -> [i32; 4] {
        let i = ((y * size + x) * 4) as usize;
        [
            i32::from(layer[i]),
            i32::from(layer[i + 1]),
            i32::from(layer[i + 2]),
            i32::from(layer[i + 3]),
        ]
    }

    /// Mean luminance per material after the art direction: basalt and mud darkest, then soil,
    /// grass, moss and red rock, dry grass and scree, pale limestone, light sand, ice and snow
    /// (D34).
    fn expected_luminance(material: Material) -> std::ops::RangeInclusive<f64> {
        match material {
            Material::BASALT => 0.15..=0.3,
            Material::MUD => 0.25..=0.42,
            Material::SOIL => 0.3..=0.45,
            Material::GRASS => 0.42..=0.6,
            Material::TUNDRA => 0.42..=0.6,
            Material::RED_ROCK => 0.42..=0.6,
            Material::DRY_GRASS => 0.5..=0.7,
            Material::GRAVEL => 0.5..=0.7,
            Material::ROCK => 0.62..=0.8,
            Material::SAND => 0.7..=0.85,
            Material::ICE => 0.8..=0.95,
            Material::SNOW => 0.85..=0.97,
            _ => 0.0..=1.0,
        }
    }

    /// Grass is green and rock pale (D63 retired the saturated Lay of the Land green; the
    /// terrain pass sets the hue by moisture).
    #[test]
    fn grass_is_green_and_rock_is_pale() {
        let set = material_textures(1, 64);
        let mean = |id: Material| {
            let layer = &set.layers[usize::from(id.0)];
            let mut sum = [0.0f64; 3];
            for px in layer.chunks_exact(4) {
                for c in 0..3 {
                    sum[c] += f64::from(px[c]);
                }
            }
            sum.map(|v| v / (layer.len() / 4) as f64)
        };
        let grass = mean(Material::GRASS);
        assert!(
            grass[1] > 1.15 * grass[0] && grass[1] > 2.0 * grass[2],
            "{grass:?}"
        );
        let rock = mean(Material::ROCK);
        let spread = rock.iter().cloned().fold(f64::MIN, f64::max)
            - rock.iter().cloned().fold(f64::MAX, f64::min);
        assert!(spread < 30.0 && rock[0] > rock[2], "{rock:?}");
        assert_eq!(set.layer_count(), Material::COUNT as u32);
    }

    fn mean_luminance(layer: &[u8]) -> f64 {
        let texels = layer.len() / 4;
        let sum: f64 = layer
            .chunks_exact(4)
            .map(|px| {
                0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2])
            })
            .sum();
        sum / (texels as f64 * 255.0)
    }

    #[test]
    fn textures_are_tileable_and_sized() {
        for size in [8u32, 64, 256] {
            let set = material_textures(1, size);
            assert_eq!(set.size, size);
            assert_eq!(set.layer_count(), Material::COUNT as u32);
            assert_eq!(set.bytes(), Material::COUNT * (size * size * 4) as usize);
            for (id, layer) in set.layers.iter().enumerate() {
                assert_eq!(layer.len(), (size * size * 4) as usize, "layer {id}");
                for px in layer.chunks_exact(4) {
                    assert!(px[3] >= 127, "layer {id} openness {}", px[3]);
                    if id == 0 {
                        assert_eq!(px, AIR_RGBA, "layer 0 is magenta");
                    }
                }
                // The seam (left column against right column, top row against bottom row) is
                // no sharper than any interior pair of adjacent texels, and gentle on average.
                for axis in [0, 1] {
                    let (interior_max, _) = adjacent_differences(layer, size, axis, 1);
                    let (seam_max, seam_mean) = adjacent_differences(layer, size, axis, size - 1);
                    assert!(
                        seam_max <= interior_max,
                        "layer {id} size {size} axis {axis}: seam {seam_max} vs interior {interior_max}"
                    );
                    assert!(
                        seam_mean <= SEAM_MEAN_TOLERANCE,
                        "layer {id} size {size} axis {axis}: seam mean {seam_mean}"
                    );
                }
                if id > 0 {
                    let luminance = mean_luminance(layer);
                    let expected = expected_luminance(Material(id as u8));
                    assert!(
                        expected.contains(&luminance),
                        "layer {id} size {size} mean luminance {luminance}, expected {expected:?}"
                    );
                    if size >= 64 {
                        let (min, max) = layer
                            .chunks_exact(4)
                            .fold((255u8, 0u8), |(lo, hi), px| (lo.min(px[1]), hi.max(px[1])));
                        assert!(max - min >= 8, "layer {id} is flat: {min} to {max}");
                    }
                }
            }
        }
    }

    #[test]
    fn textures_are_pure_in_seed_and_size() {
        let a = material_textures(42, 64);
        let b = material_textures(42, 64);
        assert_eq!(a, b);
        let c = material_textures(43, 64);
        assert_ne!(a, c);
        assert_eq!(
            a.layers[0], c.layers[0],
            "the air layer is seed independent"
        );
        let d =
            std::thread::scope(|scope| scope.spawn(|| material_textures(42, 64)).join().unwrap());
        assert_eq!(a, d);
    }

    /// The openness in the alpha (D39): open on most of the surface with hollows and cracks
    /// below it, deepest on gravel and grass, nearly none on snow and ice, and seamless across
    /// the tile edge like the colour.
    #[test]
    fn the_alpha_holds_a_gentle_cavity() {
        let size = 128;
        let set = material_textures(1, size);
        let stats = |id: Material| {
            let layer = &set.layers[usize::from(id.0)];
            let alphas: Vec<f64> = layer.chunks_exact(4).map(|px| f64::from(px[3])).collect();
            let mean = alphas.iter().sum::<f64>() / alphas.len() as f64;
            let min = alphas.iter().copied().fold(f64::MAX, f64::min);
            let open = alphas.iter().filter(|&&a| a == 255.0).count() as f64 / alphas.len() as f64;
            (mean, min, open)
        };
        for id in 1..Material::COUNT {
            let (mean, min, open) = stats(Material(id as u8));
            println!("layer {id}: mean openness {mean:.1}, lowest {min}, {open:.2} open");
        }
        for id in 1..Material::COUNT {
            let (mean, min, open) = stats(Material(id as u8));
            assert!(
                mean > 225.0 && mean < 255.0,
                "layer {id} mean openness {mean}"
            );
            assert!(open > 0.3, "layer {id}: {open} of the texels open");
            assert!(min < 250.0, "layer {id} has hollows: {min}");
        }
        let (gravel, _, _) = stats(Material::GRAVEL);
        let (snow, snow_min, _) = stats(Material::SNOW);
        assert!(gravel < snow, "gravel {gravel} deeper than snow {snow}");
        assert!(
            snow_min >= 255.0 * 0.9 - 1.0,
            "snow stays nearly open: {snow_min}"
        );
        for (id, layer) in set.layers.iter().enumerate() {
            let alpha = |x: u32, y: u32| i32::from(layer[((y * size + x) * 4 + 3) as usize]);
            let seam = (0..size)
                .map(|y| (alpha(0, y) - alpha(size - 1, y)).abs())
                .max()
                .unwrap_or(0);
            let interior = (0..size)
                .flat_map(|y| (0..size - 1).map(move |x| (x, y)))
                .map(|(x, y)| (alpha(x, y) - alpha(x + 1, y)).abs())
                .max()
                .unwrap_or(0);
            assert!(
                seam <= interior.max(1),
                "layer {id}: seam {seam}, interior {interior}"
            );
        }
    }

    #[test]
    fn roughness_follows_the_d39_table() {
        let r = material_roughness();
        assert_eq!(r.len(), material_textures(1, 8).layers.len());
        assert!(r.iter().all(|&v| v > 0.0 && v <= 1.0));
        assert_eq!(r[usize::from(Material::ICE.0)], 0.15);
        assert_eq!(r[usize::from(Material::GRASS.0)], 0.85);
        assert_eq!(r[usize::from(Material::MUD.0)], 0.45);
        assert_eq!(r[usize::from(Material::AIR.0)], 1.0);
        assert!(r[usize::from(Material::SNOW.0)] < r[usize::from(Material::ROCK.0)]);
    }

    #[test]
    fn material_textures_timing() {
        let size = 512;
        let start = Instant::now();
        let set = material_textures(1, size);
        let elapsed = start.elapsed();
        println!(
            "material_textures size {size}: {:.1} ms for {} layers, {} bytes",
            elapsed.as_secs_f64() * 1e3,
            set.layer_count(),
            set.bytes()
        );
    }
}
