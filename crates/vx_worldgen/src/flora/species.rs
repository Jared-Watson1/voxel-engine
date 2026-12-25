//! The species of the first vegetation layer (D59, D63): a parameter set per species, seeded
//! variants within its ranges, a small palette, and a shape function rasterised into a voxel
//! model. Proportions follow nature (a 11 to 24 m tiered conifer, a 7 to 15 m broadleaf with an
//! irregular crown of lobes, 0.7 to 2 m shrubs, knee high grass tufts), with colours per part and
//! a few shades of each, so the vegetation shader's per voxel hash adds the rest. Shapes use
//! arithmetic, `sqrt` and the seeded value noise only (D5).

use glam::DVec3;
use vx_core::flora::{CLASS_FOLIAGE, CLASS_GROUND_TINT};

use super::grid::{VoxelGrid, fbm2, nth, value_noise};
use super::mesh::Paint;
use crate::seed::splitmix64;

/// The scatter layer a species belongs to, in the order the layers claim space (D59).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Layer {
    /// Conifers, broadleaf trees, acacias and cacti.
    Tree = 0,
    /// Loose rocks.
    Boulder = 1,
    /// Bushes.
    Shrub = 2,
    /// Grass tufts and flowers.
    Ground = 3,
}

impl Layer {
    /// Every layer in claim order.
    pub const ALL: [Layer; 4] = [Layer::Tree, Layer::Boulder, Layer::Shrub, Layer::Ground];
}

/// A species of the first vegetation layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Species {
    /// A tiered spruce or fir: cool and boreal forest, and up to the tree line.
    Conifer = 0,
    /// A broadleaf tree with a crown of lobes: temperate and tropical forest.
    Broadleaf,
    /// An umbrella crowned tree of the savanna.
    Acacia,
    /// A columnar cactus of hot deserts.
    Cactus,
    /// A loose rock with lichen.
    Boulder,
    /// A bush.
    Shrub,
    /// A tuft of grass whose colour follows the ground (D58).
    Grass,
    /// A small clump of flowers.
    Flower,
}

/// Material classes of the palettes: the roughness class in bits 0 and 1 and the flags.
const BARK: u8 = 0;
const LEAF: u8 = 1 | CLASS_FOLIAGE;
const ROCK: u8 = 2;
const PETAL: u8 = 3 | CLASS_FOLIAGE;
const BLADE: u8 = 1 | CLASS_FOLIAGE | CLASS_GROUND_TINT;

impl Species {
    /// Number of species.
    pub const COUNT: usize = 8;
    /// Every species in model order.
    pub const ALL: [Species; Self::COUNT] = [
        Species::Conifer,
        Species::Broadleaf,
        Species::Acacia,
        Species::Cactus,
        Species::Boulder,
        Species::Shrub,
        Species::Grass,
        Species::Flower,
    ];

    /// The layer the species is scattered in.
    pub fn layer(self) -> Layer {
        match self {
            Species::Conifer | Species::Broadleaf | Species::Acacia | Species::Cactus => {
                Layer::Tree
            }
            Species::Boulder => Layer::Boulder,
            Species::Shrub => Layer::Shrub,
            Species::Grass | Species::Flower => Layer::Ground,
        }
    }

    /// Colour kinds, each a model of its own: grass for lush grass, dry grass and tundra ground
    /// (the three ground materials, D58), and four petal colours of flowers.
    pub fn kinds(self) -> usize {
        match self {
            Species::Grass => 3,
            Species::Flower => 4,
            _ => 1,
        }
    }

    /// Levels of detail, the first at full detail and each next at twice the voxel.
    pub fn lods(self) -> usize {
        match self {
            Species::Conifer | Species::Broadleaf | Species::Acacia => 6,
            Species::Cactus | Species::Boulder => 4,
            Species::Shrub | Species::Grass | Species::Flower => 3,
        }
    }

    /// The model voxel over `FloraParams::voxel_m`: small plants use half of it.
    pub fn voxel_share(self) -> f64 {
        match self {
            Species::Grass | Species::Flower => 0.5,
            _ => 1.0,
        }
    }

    /// Fine cells out of eight that keep a coarse cell (see `VoxelGrid::downsample`).
    fn keep(self) -> usize {
        match self {
            Species::Boulder | Species::Cactus => 4,
            Species::Grass | Species::Flower => 2,
            _ => 3,
        }
    }
}

/// A rasterised model of one species, kind and variant at full detail.
pub(crate) struct Built {
    pub(crate) grid: VoxelGrid,
    pub(crate) palette: Vec<Paint>,
    /// Palette entries that survive downsampling from two fine cells (trunks, stems, blades).
    pub(crate) structural: Vec<u8>,
    /// Fine cells out of eight that keep a coarse one.
    pub(crate) keep: usize,
}

/// The bounds of a shape in metres around its base centre.
struct Extent {
    half_width_m: f64,
    height_m: f64,
    sink_m: f64,
}

/// sRGB colour scaled by `f` per channel, saturating.
fn tint(rgb: [u8; 3], f: [f64; 3]) -> [u8; 3] {
    std::array::from_fn(|i| (f64::from(rgb[i]) * f[i]).round().clamp(0.0, 255.0) as u8)
}

fn paints(entries: &[([u8; 3], u8)]) -> Vec<Paint> {
    let mut out = vec![Paint {
        rgb: [0; 3],
        class: 0,
    }];
    out.extend(entries.iter().map(|&(rgb, class)| Paint { rgb, class }));
    out
}

/// A point in the unit disc from the stream `h` (rejection, at most 16 tries).
fn disc(h: u64, k: u64) -> (f64, f64) {
    for t in 0..16 {
        let x = nth(h, k * 32 + 2 * t) * 2.0 - 1.0;
        let z = nth(h, k * 32 + 2 * t + 1) * 2.0 - 1.0;
        if x * x + z * z <= 1.0 {
            return (x, z);
        }
    }
    (0.0, 0.0)
}

/// Distance from `p` to the segment `a` to `b` and the parameter of the nearest point.
fn segment_distance(p: DVec3, a: DVec3, b: DVec3) -> (f64, f64) {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_squared().max(1e-12)).clamp(0.0, 1.0);
    ((p - (a + ab * t)).length(), t)
}

/// Builds the model of `species`, colour `kind` and `variant` of `variants` for the world seed,
/// with voxels of `voxel_m`, its grid aligned so `lods` levels downsample exactly.
pub(crate) fn build(
    species: Species,
    kind: usize,
    variant: usize,
    variants: usize,
    seed: u64,
    voxel_m: f64,
) -> Built {
    let h = splitmix64(
        crate::seed::derive_seed64(seed, crate::seed::STREAM_FLORA)
            ^ ((species as u64) << 40)
            ^ ((kind as u64) << 32)
            ^ variant as u64,
    );
    // Variants spread over the species' size range in order, jittered within their share.
    let size = (variant as f64 + 0.25 + 0.5 * nth(h, 0)) / variants as f64;
    let noise = splitmix64(h ^ 0x006e_6f69_7365);
    let (extent, palette, structural, shape): Shape = match species {
        Species::Conifer => conifer(h, noise, size, voxel_m),
        Species::Broadleaf => broadleaf(h, noise, size, voxel_m),
        Species::Acacia => acacia(h, noise, size, voxel_m),
        Species::Cactus => cactus(h, noise, size, voxel_m),
        Species::Boulder => boulder(h, noise, size),
        Species::Shrub => shrub(h, noise, size),
        Species::Grass => grass(h, kind, size, voxel_m),
        Species::Flower => flower(h, kind, size, voxel_m),
    };
    let align = 1usize << (species.lods() - 1);
    let round_up = |cells: f64| -> usize {
        let n = cells.ceil().max(1.0) as usize;
        n.div_ceil(align) * align
    };
    let half = round_up(extent.half_width_m / voxel_m + 1.0);
    let sink = round_up(extent.sink_m / voxel_m);
    let tall = round_up(extent.height_m / voxel_m + 1.0);
    let mut grid = VoxelGrid::new([2 * half, sink + tall, 2 * half], [half, sink, half]);
    grid.fill(voxel_m, |p| {
        if p.y < -extent.sink_m || p.y > extent.height_m {
            0
        } else {
            shape(p)
        }
    });
    Built {
        grid,
        palette,
        structural,
        keep: species.keep(),
    }
}

type Shape = (Extent, Vec<Paint>, Vec<u8>, Box<dyn Fn(DVec3) -> u8>);

/// Smallest radius of a thin part (a trunk, a stem) in voxels: wide enough to cover a cell
/// centre in every layer of cells it crosses, so no part vanishes at a large voxel.
const THIN: f64 = 0.72;

/// A tiered spruce: a tapering trunk through stacked discs of needles whose radius falls to the
/// spire, each disc's rim drooping, darker underneath and lighter on top and at the rim; flat
/// discs keep the greedy faces large.
fn conifer(h: u64, noise: u64, size: f64, voxel_m: f64) -> Shape {
    let height = 11.0 + 13.0 * size;
    let trunk = (0.12 + 0.011 * height).max(THIN * voxel_m);
    let crown_base = height * (0.08 + 0.1 * nth(h, 1));
    let base_radius = height * (0.15 + 0.05 * nth(h, 2));
    let span = height - crown_base;
    // Discs from the crown base up, thinner and closer towards the top.
    let mut layout = Vec::new();
    let mut y = crown_base;
    let mut k = 0u64;
    while y < height - 1.0 && k < 16 {
        let t = (y - crown_base) / span;
        let thickness = (0.75 - 0.4 * t) * (0.85 + 0.3 * nth(h, 10 + k));
        let gap = (0.75 - 0.45 * t) * (0.8 + 0.4 * nth(h, 30 + k));
        let radius = base_radius * (1.0 - t) * (0.88 + 0.24 * nth(h, 50 + k)) + 0.3;
        let sag = (0.25 + 0.3 * nth(h, 70 + k)) * (1.0 - 0.5 * t);
        layout.push((y, thickness, radius, sag));
        y += thickness + gap;
        k += 1;
    }
    let palette = paints(&[
        ([78, 58, 44], BARK),
        ([28, 54, 38], LEAF),
        ([38, 70, 45], LEAF),
        ([54, 90, 52], LEAF),
        ([70, 104, 58], LEAF),
    ]);
    let shape = move |p: DVec3| -> u8 {
        let rho = (p.x * p.x + p.z * p.z).sqrt();
        let lift = p.y.max(0.0) / height;
        if p.y < height * 0.92 && rho < trunk * (1.0 - 0.75 * lift) {
            return 1;
        }
        if p.y > height - 1.2 && rho < 0.12 {
            return 4;
        }
        let jag = 0.12 * fbm2(noise ^ 1, p, 2.2);
        if value_noise(noise ^ 2, p * 0.7) < -0.75 {
            return 0;
        }
        for (k, &(base, thickness, radius, sag)) in layout.iter().enumerate() {
            let r = radius * (1.0 + jag);
            if rho > r {
                continue;
            }
            let s = rho / r;
            let rim = ((s - 0.55) / 0.45).max(0.0);
            let drop = sag * rim * rim;
            let (bottom, top) = (base - drop, base + thickness - drop * 0.6);
            if p.y < bottom || p.y > top {
                continue;
            }
            // One shade per disc, alternating, so a disc's sides merge over its thickness; the
            // top of the rim catches a highlight. The lighting darkens the undersides.
            return if top - p.y < 0.26 && s > 0.82 {
                5
            } else if (k + usize::from(nth(h, 90) > 0.5)) % 3 == 0 {
                2
            } else if k % 2 == 0 {
                3
            } else {
                4
            };
        }
        0
    };
    (
        Extent {
            half_width_m: base_radius * 1.4 + 0.5,
            height_m: height,
            sink_m: 1.6,
        },
        palette,
        vec![1],
        Box::new(shape),
    )
}

/// A broadleaf tree: a trunk forking into a few branches under a crown of noisy lobes, darker
/// below and inside, lighter on top.
fn broadleaf(h: u64, noise: u64, size: f64, voxel_m: f64) -> Shape {
    let height = 7.0 + 8.0 * size;
    let crown_base = height * (0.3 + 0.12 * nth(h, 1));
    let depth = height - crown_base;
    let half_width = depth * (0.55 + 0.2 * nth(h, 2));
    let trunk = (0.12 + 0.018 * height).max(THIN * voxel_m);
    let centre_y = crown_base + depth * 0.5;
    let lobes_n = 5 + (3.0 * nth(h, 3)) as usize;
    let mut lobes = vec![(
        DVec3::new(0.0, centre_y, 0.0),
        DVec3::new(half_width * 0.75, depth * 0.45, half_width * 0.75),
    )];
    for k in 0..lobes_n {
        let (x, z) = disc(h, 20 + k as u64);
        let y = depth * (-0.12 + 0.36 * nth(h, 40 + k as u64));
        let r = half_width * (0.38 + 0.22 * nth(h, 60 + k as u64));
        lobes.push((
            DVec3::new(x * half_width * 0.6, centre_y + y, z * half_width * 0.6),
            DVec3::new(r, r * 0.8, r),
        ));
    }
    let branches: Vec<(DVec3, DVec3)> = lobes
        .iter()
        .skip(1)
        .take(3)
        .map(|&(c, _)| {
            (
                DVec3::new(0.0, crown_base * 0.92, 0.0),
                DVec3::new(c.x * 0.8, c.y - depth * 0.1, c.z * 0.8),
            )
        })
        .collect();
    // Variants differ a little in hue: neutral, yellower and bluer greens.
    let hue = match (nth(h, 5) * 3.0) as usize {
        0 => [1.0, 1.0, 1.0],
        1 => [1.08, 1.0, 0.84],
        _ => [0.9, 1.0, 1.06],
    };
    let palette = paints(&[
        ([92, 80, 66], BARK),
        ([70, 60, 50], BARK),
        (tint([46, 84, 32], hue), LEAF),
        (tint([64, 108, 40], hue), LEAF),
        (tint([86, 132, 50], hue), LEAF),
        (tint([108, 150, 60], hue), LEAF),
    ]);
    let shape = move |p: DVec3| -> u8 {
        let rho = (p.x * p.x + p.z * p.z).sqrt();
        if p.y < crown_base + depth * 0.25 && rho < trunk * (1.0 - 0.3 * (p.y.max(0.0) / height)) {
            return 1;
        }
        for &(a, b) in &branches {
            let (d, t) = segment_distance(p, a, b);
            if d < trunk * (0.75 - 0.4 * t) {
                return 1;
            }
        }
        let wobble = 0.3 * fbm2(noise ^ 1, p, 1.5);
        let mut inside = false;
        let mut core = f64::MAX;
        for &(c, r) in &lobes {
            let q = (p - c) / r;
            let d = q.length_squared() + wobble;
            if d < 1.0 {
                inside = true;
                core = core.min(d);
            }
        }
        if !inside || value_noise(noise ^ 2, p * 0.8) < -0.7 {
            return 0;
        }
        let up = (p.y - crown_base) / depth + 0.08 * value_noise(noise ^ 3, p * 0.6);
        if up < 0.32 || core < 0.35 {
            3
        } else if up > 0.82 && core > 0.6 {
            6
        } else if up > 0.62 {
            5
        } else {
            4
        }
    };
    (
        Extent {
            half_width_m: half_width * 1.5 + 0.5,
            height_m: height,
            sink_m: 1.4,
        },
        palette,
        vec![1, 2],
        Box::new(shape),
    )
}

/// An umbrella crowned acacia: a short trunk forking into leaning limbs under a flat disc of
/// olive leaves.
fn acacia(h: u64, noise: u64, size: f64, voxel_m: f64) -> Shape {
    let height = 5.0 + 4.0 * size;
    let trunk = (0.12 + 0.02 * height).max(THIN * voxel_m);
    let fork = height * (0.4 + 0.15 * nth(h, 1));
    let crown_y = height * 0.82;
    let radius = 2.4 + 2.0 * nth(h, 2) + 0.2 * height;
    let thickness = 0.7 + 0.5 * nth(h, 3);
    let limbs: Vec<(DVec3, DVec3)> = (0..3)
        .map(|k| {
            let (x, z) = disc(h, 30 + k);
            (
                DVec3::new(0.0, fork, 0.0),
                DVec3::new(x * radius * 0.55, crown_y - 0.2, z * radius * 0.55),
            )
        })
        .collect();
    let palette = paints(&[
        ([96, 78, 60], BARK),
        ([74, 60, 48], BARK),
        ([70, 90, 40], LEAF),
        ([90, 110, 48], LEAF),
        ([110, 128, 58], LEAF),
    ]);
    let shape = move |p: DVec3| -> u8 {
        let rho = (p.x * p.x + p.z * p.z).sqrt();
        if p.y < fork + 0.3 && rho < trunk {
            return 1;
        }
        for &(a, b) in &limbs {
            let (d, _) = segment_distance(p, a, b);
            if d < trunk * 0.6 {
                return 1;
            }
        }
        let wobble = 0.3 * fbm2(noise ^ 1, p, 1.2);
        let dy = (p.y - crown_y) / (0.5 * thickness);
        // A flatter underside than top.
        let dy = if dy < 0.0 { dy * 1.6 } else { dy };
        let s = rho / radius;
        if s * s + dy * dy + wobble > 1.0 || value_noise(noise ^ 2, p * 0.9) < -0.7 {
            return 0;
        }
        if dy < -0.3 {
            3
        } else if dy > 0.45 {
            5
        } else {
            4
        }
    };
    (
        Extent {
            half_width_m: radius * 1.35 + 0.5,
            height_m: height + thickness,
            sink_m: 1.2,
        },
        palette,
        vec![1, 2],
        Box::new(shape),
    )
}

/// A columnar cactus with a few arms, ribbed by the parity of its cells.
fn cactus(h: u64, noise: u64, size: f64, voxel_m: f64) -> Shape {
    let height = 2.0 + 4.0 * size;
    let radius = (0.28 + 0.12 * nth(h, 1)).max(THIN * voxel_m / 0.72);
    let arms_n = (3.5 * nth(h, 2)) as usize;
    const AXES: [(f64, f64); 4] = [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)];
    let arms: Vec<(f64, f64, f64, f64, f64)> = (0..arms_n)
        .map(|k| {
            let (ax, az) = AXES[(nth(h, 10 + k as u64) * 4.0) as usize % 4];
            let y = height * (0.32 + 0.25 * nth(h, 20 + k as u64));
            let out = 0.55 + 0.35 * nth(h, 30 + k as u64);
            let up = 0.8 + 1.0 * nth(h, 40 + k as u64);
            (ax, az, y, out, (y + up).min(height - 0.2))
        })
        .collect();
    let palette = paints(&[
        ([62, 100, 56], LEAF & !CLASS_FOLIAGE),
        ([50, 84, 48], LEAF & !CLASS_FOLIAGE),
        ([84, 120, 66], LEAF & !CLASS_FOLIAGE),
        ([226, 206, 104], PETAL),
    ]);
    let shape = move |p: DVec3| -> u8 {
        let rib = |q: DVec3| -> u8 {
            let cell = ((q.x * 4.0).floor() as i64 + (q.z * 4.0).floor() as i64).rem_euclid(3);
            if cell == 0 { 2 } else { 1 }
        };
        let rho = (p.x * p.x + p.z * p.z).sqrt();
        let top = height - radius;
        if (rho < radius && p.y < top) || (p - DVec3::new(0.0, top, 0.0)).length() < radius {
            if p.y > height - 0.12 && value_noise(noise, p * 6.0) > 0.4 {
                return 4;
            }
            return if p.y > top { 3 } else { rib(p) };
        }
        let arm_r = radius * 0.72;
        for &(ax, az, y, out, end) in &arms {
            let elbow = DVec3::new(ax * out, y, az * out);
            let (d1, _) = segment_distance(p, DVec3::new(0.0, y, 0.0), elbow);
            let (d2, _) = segment_distance(p, elbow, DVec3::new(ax * out, end, az * out));
            if d1.min(d2) < arm_r {
                return if p.y > end - 0.1 { 3 } else { rib(p) };
            }
        }
        0
    };
    (
        Extent {
            half_width_m: 1.6,
            height_m: height,
            sink_m: 0.6,
        },
        palette,
        vec![1, 2, 3],
        Box::new(shape),
    )
}

/// A faceted, noise displaced rock, partly sunk, with lichen and moss on its upper faces.
fn boulder(h: u64, noise: u64, size: f64) -> Shape {
    let r = 0.5 + 1.2 * size;
    let axes = DVec3::new(
        r,
        r * (0.55 + 0.25 * nth(h, 1)),
        r * (0.7 + 0.4 * nth(h, 2)),
    );
    let centre = DVec3::new(0.0, axes.y * 0.3, 0.0);
    let cuts: Vec<(DVec3, f64)> = (0..4)
        .map(|k| {
            let (x, z) = disc(h, 50 + k);
            let n = DVec3::new(x, 0.6 * nth(h, 70 + k) - 0.1, z).normalize_or(DVec3::X);
            (n, 0.62 + 0.25 * nth(h, 80 + k))
        })
        .collect();
    let palette = paints(&[
        ([118, 116, 110], ROCK),
        ([100, 98, 94], ROCK),
        ([138, 134, 126], ROCK),
        ([142, 140, 92], ROCK),
        ([92, 108, 62], ROCK),
    ]);
    let shape = move |p: DVec3| -> u8 {
        let q = (p - centre) / axes;
        let mut d = q.length_squared() - 1.0
            + 0.32 * fbm2(noise, p, r * 0.9)
            + 0.08 * value_noise(noise ^ 1, p / (r * 0.22));
        for &(n, at) in &cuts {
            d = d.max(q.dot(n) - at);
        }
        if d > 0.0 {
            return 0;
        }
        let top = q.y + 0.3 * value_noise(noise ^ 2, p * 1.0);
        let shade = value_noise(noise ^ 3, p * 0.8);
        if top > 0.45 && value_noise(noise ^ 4, p * 1.2) > 0.15 {
            if shade > 0.0 { 4 } else { 5 }
        } else if shade > 0.35 {
            3
        } else if shade < -0.3 {
            2
        } else {
            1
        }
    };
    (
        Extent {
            half_width_m: r * 1.35 + 0.3,
            height_m: axes.y * 1.6,
            sink_m: axes.y * 0.9,
        },
        palette,
        Vec::new(),
        Box::new(shape),
    )
}

/// A bush of two or three squashed lobes; some variants carry berries or small white flowers.
fn shrub(h: u64, noise: u64, size: f64) -> Shape {
    let height = 0.7 + 1.3 * size;
    let lobes: Vec<(DVec3, DVec3)> = (0..2 + (2.0 * nth(h, 1)) as u64)
        .map(|k| {
            let (x, z) = disc(h, 10 + k);
            let r = height * (0.42 + 0.18 * nth(h, 20 + k));
            (
                DVec3::new(
                    x * height * 0.35,
                    height * (0.42 + 0.1 * nth(h, 30 + k)),
                    z * height * 0.35,
                ),
                DVec3::new(r * 1.15, r * 0.85, r * 1.15),
            )
        })
        .collect();
    let spots = match (nth(h, 2) * 3.0) as usize {
        0 => None,
        1 => Some([176, 42, 46]),
        _ => Some([232, 230, 236]),
    };
    let palette = paints(&[
        ([84, 66, 52], BARK),
        ([40, 74, 34], LEAF),
        ([54, 92, 40], LEAF),
        ([72, 112, 50], LEAF),
        (spots.unwrap_or([72, 112, 50]), PETAL),
    ]);
    let shape = move |p: DVec3| -> u8 {
        if p.y < 0.0 {
            return if (p.x * p.x + p.z * p.z).sqrt() < 0.06 {
                1
            } else {
                0
            };
        }
        let wobble = 0.3 * fbm2(noise, p, 0.45);
        let mut best = f64::MAX;
        for &(c, r) in &lobes {
            best = best.min(((p - c) / r).length_squared() + wobble);
        }
        if best > 1.0 || value_noise(noise ^ 1, p * 2.5) < -0.7 {
            return 0;
        }
        if spots.is_some() && best > 0.7 && value_noise(noise ^ 2, p * 9.0) > 0.62 {
            return 5;
        }
        let up = p.y / height + 0.1 * value_noise(noise ^ 3, p * 2.0);
        if up < 0.3 || best < 0.4 {
            2
        } else if up > 0.7 {
            4
        } else {
            3
        }
    };
    (
        Extent {
            half_width_m: height * 1.3 + 0.2,
            height_m: height * 1.2,
            sink_m: 0.3,
        },
        palette,
        vec![1],
        Box::new(shape),
    )
}

/// A tuft of thin blades leaning outwards, darker at the base; the kind picks lush grass, dry
/// grass or tundra colours, which the shader tints with the ground moisture (D58).
fn grass(h: u64, kind: usize, size: f64, voxel_m: f64) -> Shape {
    let height = 0.3 + 0.4 * size;
    let blades: Vec<(f64, f64, f64)> = (0..7 + (8.0 * nth(h, 1)) as u64)
        .map(|k| {
            let (x, z) = disc(h, 10 + k);
            (x * 0.2, z * 0.2, height * (0.55 + 0.45 * nth(h, 40 + k)))
        })
        .collect();
    let colours = match kind {
        0 => [[52, 100, 30], [72, 128, 38], [98, 152, 54]],
        1 => [[124, 112, 52], [156, 142, 68], [184, 170, 94]],
        _ => [[90, 102, 70], [112, 124, 86], [134, 138, 102]],
    };
    let palette = paints(&[
        (colours[0], BLADE),
        (colours[1], BLADE),
        (colours[2], BLADE),
    ]);
    // Wide enough that a blade covers a cell centre in every layer of cells it crosses.
    let width = THIN * voxel_m;
    let shape = move |p: DVec3| -> u8 {
        if p.y < -voxel_m {
            return 0;
        }
        for &(x, z, top) in &blades {
            let t = (p.y / top).clamp(0.0, 1.0);
            if p.y > top {
                continue;
            }
            let lean = 0.9 * t * t;
            let (cx, cz) = (x * (1.0 + 2.0 * lean), z * (1.0 + 2.0 * lean));
            let (dx, dz) = (p.x - cx, p.z - cz);
            if dx * dx + dz * dz < width * width {
                return if t < 0.3 {
                    1
                } else if t > 0.72 {
                    3
                } else {
                    2
                };
            }
        }
        0
    };
    (
        Extent {
            half_width_m: 0.8,
            height_m: height,
            sink_m: 0.1,
        },
        palette,
        vec![1, 2, 3],
        Box::new(shape),
    )
}

/// A clump of one to three flowers: stems with a leaf and a cross of petals around a centre.
fn flower(h: u64, kind: usize, size: f64, voxel_m: f64) -> Shape {
    let petals = match kind {
        0 => [236, 232, 218],
        1 => [236, 196, 56],
        2 => [148, 92, 186],
        _ => [204, 56, 52],
    };
    let centre = if kind == 1 {
        [124, 80, 32]
    } else {
        [234, 184, 44]
    };
    let stems: Vec<(f64, f64, f64)> = (0..1 + (3.0 * nth(h, 1)) as u64)
        .map(|k| {
            let (x, z) = disc(h, 10 + k);
            (
                x * 0.12,
                z * 0.12,
                (0.22 + 0.25 * size) * (0.8 + 0.4 * nth(h, 30 + k)),
            )
        })
        .collect();
    let palette = paints(&[([58, 104, 38], LEAF), (petals, PETAL), (centre, PETAL)]);
    let v = voxel_m;
    let shape = move |p: DVec3| -> u8 {
        for &(x, z, top) in &stems {
            let (dx, dz) = (p.x - x, p.z - z);
            let (ax, az) = (dx.abs(), dz.abs());
            if p.y > top - v && p.y < top {
                if ax < 0.5 * v && az < 0.5 * v {
                    return 3;
                }
                if (ax < 0.5 * v && az < 1.5 * v) || (az < 0.5 * v && ax < 1.5 * v) {
                    return 2;
                }
            }
            if p.y < top - v && ax < 0.5 * v && az < 0.5 * v {
                return 1;
            }
            if p.y > 0.25 * top
                && p.y < 0.25 * top + v
                && dx > 0.5 * v
                && dx < 1.5 * v
                && az < 0.5 * v
            {
                return 1;
            }
        }
        0
    };
    (
        Extent {
            half_width_m: 0.4,
            height_m: 0.5 + 0.3 * size,
            sink_m: 0.1,
        },
        palette,
        // The petals keep their colour at the coarse levels, so a drift reads from afar (D74).
        vec![2],
        Box::new(shape),
    )
}
