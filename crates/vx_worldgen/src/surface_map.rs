//! The planet surface map (M4.8 A): a planet wide albedo on the six cube sphere faces that the
//! far terrain levels sample per pixel, so continents, forests, rivers and ranges read from 10 to
//! 100 km and from orbit (D31, D68, the Phase 1b work order).
//!
//! One texel is the mean colour the terrain pass converges to over the texel's footprint once the
//! material textures are fully filtered: the same rules the mesh blend applies per vertex (the
//! surface layer of D34, the ground moisture and the soil, rock, gravel and mud cover of D58, the
//! far canopy of D59 and D71, the ground palette and the rock column of the terrain pass), each
//! material taken as the linear mean of its texture layer times the pass's tint. The inputs are
//! read at the texel's scale: the height grid of the level whose voxel is nearest the texel
//! (`PlanetSampler::grid_surface_at`), the slope and convexity of the texel grid itself, and the
//! far canopy averaged over the stand noise ([`crate::flora::far_canopy_mean_at`]), so nothing
//! finer than a texel aliases into it. The river courses are drawn over it along the meandered
//! centrelines of the river function (D50, D52) with their widths.
//!
//! Texel `(i, j)` of a face of `size` texels lies at the grid coordinates
//! `a = -1 + (i + 0.5) 2 / size` along the face's first minor axis and `(j + 0.5)` along the
//! second (the axes of `cubemap.rs`), so the GPU samples it with `uv = (a + 1) / 2`.
//!
//! Determinism (D5): every texel is a pure function of the sampler, the inputs and its index; the
//! bake splits the faces into blocks that workers take in any order and writes each block to its
//! own slots; the rivers are drawn afterwards in river order on one thread.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use glam::DVec3;
use vx_voxel::Material;

use crate::PlanetSampler;
use crate::atlas::hydrology::pow_det;
use crate::cubemap::{
    CubeFace, face_of, gnomonic_from_grid, grid_from_gnomonic, map_inv_denominator,
    node_direction_from,
};
use crate::flora::far_canopy_mean_at;
use crate::flora::scatter::{Rules as FloraRules, SiteInputs};
use crate::ground::{ExposureInput, GroundMemo};
use crate::planet::{land_biome, land_surface_material};
use crate::rivers::centreline_with_falls;
use crate::rock::RockColumn;
use crate::seed::splitmix64;
use crate::textures::MaterialTextureSet;

/// Version of the bake's rules; part of [`surface_map_key`], so a cached map from older rules is
/// never loaded.
pub const SURFACE_MAP_VERSION: u32 = 2;

/// Design default of the texels per face edge: 460 m texels at the 600 km default, 16.8 MB on
/// the GPU as BC1 with mips (the renderer's `SurfaceMap`).
pub const SURFACE_MAP_SIZE: u32 = 2048;
/// Supported texels per face edge: powers of two, so the mips and the BC1 blocks divide evenly.
pub const SURFACE_MAP_SIZE_RANGE: std::ops::RangeInclusive<u32> = 256..=4096;

/// Texels per block edge a worker bakes at a time: blocks of the face grid keep a worker on the
/// same height tiles.
const BLOCK: u32 = 32;

/// Linear albedo of a river seen from far above (dark water reflecting a hazy sky, tinted by the
/// bed). Tuning without a measured source.
const RIVER_ALBEDO: [f32; 3] = [0.018, 0.032, 0.036];
/// Width under which a river is drawn at this width, keeping its colour's share at its width
/// over it; one texel at the defaults would hide every river under the texel (460 m), so the
/// course stays readable from orbit while a narrow river stays faint. Metres.
const RIVER_MIN_DRAWN_M: f64 = 300.0;
/// Least share of the river colour a drawn river keeps, however narrow.
const RIVER_MIN_SHARE: f64 = 0.6;
/// Steps per drawn width along a river centreline when stamping it.
const RIVER_STEPS_PER_WIDTH: f64 = 3.0;

/// What a bake needs besides the sampler.
#[derive(Debug, Clone)]
pub struct SurfaceMapInputs {
    /// Texels per face edge, a power of two in [`SURFACE_MAP_SIZE_RANGE`].
    pub size: u32,
    /// Linear mean albedo of each material texture layer ([`material_layer_means`]).
    pub layer_means: Vec<[f32; 3]>,
    /// Worker threads (at least 1).
    pub threads: usize,
}

/// A baked map: six faces of `size * size` RGBA8 sRGB texels, face major, row major (rows along
/// the face's second minor axis). The alpha is 255.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SurfaceMapImage {
    /// Texels per face edge.
    pub size: u32,
    /// `6 * size * size` texels.
    pub texels: Vec<[u8; 4]>,
}

/// Timings of a bake, milliseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SurfaceMapTimes {
    /// The texel pass over every face.
    pub texels_ms: f64,
    /// Drawing the river courses.
    pub rivers_ms: f64,
    /// Texels a river covers by at least a tenth.
    pub river_texels: usize,
}

/// The linear mean albedo of every layer of `set` (the colour its mips converge to, since the
/// GPU filters the sRGB layers in linear light).
pub fn material_layer_means(set: &MaterialTextureSet) -> Vec<[f32; 3]> {
    set.layers
        .iter()
        .map(|layer| {
            let mut sum = [0.0f64; 3];
            for px in layer.chunks_exact(4) {
                for c in 0..3 {
                    sum[c] += f64::from(srgb_to_linear(px[c]));
                }
            }
            let n = (layer.len() / 4).max(1) as f64;
            sum.map(|s| (s / n) as f32)
        })
        .collect()
}

/// The cache key of a map: the bake's version, the size, the sampler's seed, base voxel size and
/// planet parameters (their debug form, which prints every field's value) and the layer means.
pub fn surface_map_key(sampler: &PlanetSampler, inputs: &SurfaceMapInputs) -> u64 {
    let mut h = splitmix64(u64::from(SURFACE_MAP_VERSION) ^ (u64::from(inputs.size) << 32));
    let mut mix = |v: u64| h = splitmix64(h ^ v);
    mix(sampler.seed());
    mix(sampler.base_voxel_size_m().to_bits());
    mix(sampler.atlas().key().0);
    for b in format!("{:?}", sampler.params()).bytes() {
        mix(u64::from(b));
    }
    for m in &inputs.layer_means {
        for c in m {
            mix(u64::from(c.to_bits()));
        }
    }
    h
}

/// Bakes the map (see the module documentation). Panics if `inputs.size` is outside the range
/// or not a power of two, or the layer means do not cover every material.
pub fn bake_surface_map(
    sampler: &PlanetSampler,
    inputs: &SurfaceMapInputs,
) -> (SurfaceMapImage, SurfaceMapTimes) {
    profiling::scope!("bake_surface_map");
    let size = inputs.size;
    assert!(
        SURFACE_MAP_SIZE_RANGE.contains(&size) && size.is_power_of_two(),
        "surface map size {size} outside {SURFACE_MAP_SIZE_RANGE:?} or not a power of two"
    );
    assert!(inputs.layer_means.len() >= Material::COUNT);
    let start = Instant::now();
    let baker = Baker::new(sampler, inputs);
    let blocks_per_edge = size / BLOCK;
    let block_count = (6 * blocks_per_edge * blocks_per_edge) as usize;
    let next = AtomicUsize::new(0);
    let done: Mutex<Vec<(usize, Vec<[f32; 3]>)>> = Mutex::new(Vec::with_capacity(block_count));
    std::thread::scope(|scope| {
        for _ in 0..inputs.threads.max(1) {
            scope.spawn(|| {
                let mut worker = baker.worker();
                let mut local = Vec::new();
                loop {
                    let b = next.fetch_add(1, Ordering::Relaxed);
                    if b >= block_count {
                        break;
                    }
                    local.push((b, baker.block(&mut worker, b)));
                }
                if let Ok(mut d) = done.lock() {
                    d.extend(local);
                }
            });
        }
    });
    let mut linear = vec![[0.0f32; 3]; (6 * size * size) as usize];
    let blocks = done.into_inner().unwrap_or_default();
    for (b, texels) in blocks {
        let (face, bi, bj) = block_place(b, blocks_per_edge);
        for (k, rgb) in texels.into_iter().enumerate() {
            let (i, j) = (bi * BLOCK + k as u32 % BLOCK, bj * BLOCK + k as u32 / BLOCK);
            linear[texel_index(size, face, i, j)] = rgb;
        }
    }
    let texels_ms = start.elapsed().as_secs_f64() * 1.0e3;
    let start = Instant::now();
    let river_texels = draw_rivers(sampler, size, inputs.threads, &mut linear);
    let rivers_ms = start.elapsed().as_secs_f64() * 1.0e3;
    let texels = linear
        .iter()
        .map(|c| {
            [
                linear_to_srgb(c[0]),
                linear_to_srgb(c[1]),
                linear_to_srgb(c[2]),
                255,
            ]
        })
        .collect();
    (
        SurfaceMapImage { size, texels },
        SurfaceMapTimes {
            texels_ms,
            rivers_ms,
            river_texels,
        },
    )
}

/// The unit direction of the centre of texel `(i, j)` of `face` on a map of `size` texels per
/// edge; indices one past either end give the ghost texels just across the face's edge.
pub fn surface_map_texel_direction(face: u8, size: u32, i: i32, j: i32) -> DVec3 {
    let a = |k: i32| -1.0 + (f64::from(k) + 0.5) * 2.0 / f64::from(size);
    node_direction_from(face, gnomonic_from_grid(a(i)), gnomonic_from_grid(a(j)))
}

/// The face and the texel coordinates (texel centres at half integers, 0 to `size`) of the
/// direction `dir`: the inverse of [`surface_map_texel_direction`].
pub fn surface_map_texel_of(dir: DVec3, size: u32) -> (u8, f64, f64) {
    let (face, major, pu, pv) = face_of(dir);
    let inv = if major > 0.0 { 1.0 / major } else { 0.0 };
    let (x, y) = (pu * inv, pv * inv);
    let a = grid_from_gnomonic(x, map_inv_denominator(x));
    let b = grid_from_gnomonic(y, map_inv_denominator(y));
    let half = 0.5 * f64::from(size);
    (face, (a + 1.0) * half, (b + 1.0) * half)
}

fn texel_index(size: u32, face: CubeFace, i: u32, j: u32) -> usize {
    ((u64::from(face) * u64::from(size) + u64::from(j)) * u64::from(size) + u64::from(i)) as usize
}

fn block_place(b: usize, blocks_per_edge: u32) -> (CubeFace, u32, u32) {
    let per_face = (blocks_per_edge * blocks_per_edge) as usize;
    let face = (b / per_face) as CubeFace;
    let k = (b % per_face) as u32;
    (face, k % blocks_per_edge, k / blocks_per_edge)
}

/// The constant parts of a bake.
struct Baker<'a> {
    sampler: &'a PlanetSampler,
    size: u32,
    /// The level whose height grid the texels read.
    level: u8,
    flora: FloraRules,
    /// Linear mean albedo per material id.
    means: Vec<[f32; 3]>,
    /// The thickness weighted mean colour (linear) of each province's rock column (D67), by
    /// province id: the colour bare rock converges to over a texel.
    province_rock: Vec<[f32; 3]>,
    radius_m: f64,
    lapse_c_per_m: f64,
    snow_c: f64,
}

/// A worker's caches.
struct Worker {
    grid: crate::planet::CrestGrid,
    ground: GroundMemo,
}

impl<'a> Baker<'a> {
    fn new(sampler: &'a PlanetSampler, inputs: &SurfaceMapInputs) -> Self {
        let params = sampler.params();
        let radius_m = sampler.radius_m();
        let texel_m = std::f64::consts::FRAC_PI_2 * radius_m / f64::from(inputs.size);
        // The level whose voxel is nearest the texel in a ratio.
        let ratio = texel_m / sampler.base_voxel_size_m();
        let mut level = 0u8;
        while level < 20 && f64::from(1u32 << (level + 1)) <= ratio * std::f64::consts::SQRT_2 {
            level += 1;
        }
        Self {
            sampler,
            size: inputs.size,
            level,
            flora: FloraRules::new(sampler, &params.flora),
            means: inputs.layer_means.clone(),
            province_rock: sampler
                .atlas()
                .provinces()
                .iter()
                .map(|p| column_mean(&p.rock_column))
                .collect(),
            radius_m,
            lapse_c_per_m: params.atlas.lapse_rate_c_per_km * 1.0e-3,
            snow_c: params.atlas.snow_temperature_c,
        }
    }

    fn worker(&self) -> Worker {
        Worker {
            grid: self.sampler.crest_grid(self.level),
            ground: GroundMemo::new(),
        }
    }

    /// The linear colours of block `b`, row major.
    fn block(&self, w: &mut Worker, b: usize) -> Vec<[f32; 3]> {
        let (face, bi, bj) = block_place(b, self.size / BLOCK);
        let side = (BLOCK + 2) as usize;
        // Heights and directions with a ghost ring of one texel for the normals.
        let mut dirs = vec![DVec3::ZERO; side * side];
        let mut heights = vec![0.0f64; side * side];
        let mut ridges = vec![0.0f64; side * side];
        for y in 0..side {
            for x in 0..side {
                let i = (bi * BLOCK) as i32 + x as i32 - 1;
                let j = (bj * BLOCK) as i32 + y as i32 - 1;
                let d = surface_map_texel_direction(face, self.size, i, j);
                let (h, ridge) = self.sampler.grid_surface_at(&mut w.grid, d);
                dirs[y * side + x] = d;
                heights[y * side + x] = h;
                ridges[y * side + x] = ridge;
            }
        }
        let point = |k: usize| dirs[k] * (self.radius_m + heights[k]);
        let mut out = Vec::with_capacity((BLOCK * BLOCK) as usize);
        for y in 1..=BLOCK as usize {
            for x in 1..=BLOCK as usize {
                let k = y * side + x;
                let du = point(k + 1) - point(k - 1);
                let dv = point(k + side) - point(k - side);
                let mut n = du.cross(dv).normalize_or(dirs[k]);
                if n.dot(dirs[k]) < 0.0 {
                    n = -n;
                }
                let spacing_m = 0.25 * (du.length() + dv.length());
                let fall = heights[k]
                    - 0.25
                        * (heights[k - 1] + heights[k + 1] + heights[k - side] + heights[k + side]);
                let texel = TexelInput {
                    dir: dirs[k],
                    h_m: heights[k],
                    normal: n,
                    convexity: fall / spacing_m.max(1.0),
                    ridge: ridges[k],
                };
                out.push(self.colour(w, &texel));
            }
        }
        out
    }

    /// The linear colour of one texel.
    fn colour(&self, w: &mut Worker, t: &TexelInput) -> [f32; 3] {
        let s = self.sampler;
        let p = t.dir * (self.radius_m + t.h_m);
        let normal_up = t.normal.dot(t.dir).clamp(1.0e-6, 1.0);
        let slope = (1.0 - normal_up * normal_up).max(0.0).sqrt() / normal_up;
        let material = s.surface_material_of(&w.grid, p, t.h_m, slope, &mut w.ground.climate);
        let point = s.atlas_point_at(p);
        let climate = s.climate_of(&point, &mut w.ground.climate);
        let water = climate.water_m();
        let mean = |m: Material| self.means[usize::from(m.0)];
        if water.is_some_and(|level| t.h_m < level) {
            return mean(material);
        }
        let lift_c = self.lapse_c_per_m * t.h_m.max(0.0);
        let temperature_c = climate.sea_level_c() - lift_c;
        let warmth = smooth_warmth(temperature_c);
        let r = p.length();
        let ground = s.ground_site(
            &point,
            climate.moisture(),
            p,
            r,
            Some(t.normal),
            None,
            &mut w.ground,
        );
        let beach = water.is_some_and(|level| t.h_m < level + s.beach_height_m(level));
        let lake_floor = s.lake_floor_material(&climate, p, t.h_m, 0.0).is_some();
        // The land rule of the sample path (snow, then the biome table) at a 3 by 3 grid of
        // climate offsets of a band either way: the biome and snow line borders blend over about
        // a band to each side, as the mesh blend's ramps do (D45), instead of stepping on the
        // texel grid.
        let land = slope <= s.rock_slope() && !beach && !lake_floor;
        let moderate = slope > s.moderate_slope();
        let mut materials = [(material, 1.0f32); 9];
        if land {
            let tp = &s.params().terrain;
            for (k, slot) in materials.iter_mut().enumerate() {
                let dt = (k % 3) as f64 - 1.0;
                let dm = (k / 3) as f64 - 1.0;
                let temperature = temperature_c + dt * tp.biome_band_c;
                let m = (climate.moisture() + dm * tp.biome_band_moisture).clamp(0.0, 1.0);
                let biome = land_biome(temperature, lift_c, m, self.snow_c);
                *slot = (land_surface_material(biome, moderate), 1.0 / 9.0);
            }
        } else {
            materials = [(material, 0.0); 9];
            materials[0].1 = 1.0;
        }
        // A landmark's own surface (lava, scree, bare rock) takes the ground's place, under the
        // climate's snow, as in the sample path (D68).
        if !matches!(material, Material::SNOW | Material::ICE)
            && let Some(m) = s.landmark_surface_material(p, slope)
        {
            materials = [(m, 0.0); 9];
            materials[0].1 = 1.0;
        }
        let coverable = |m: Material| {
            matches!(
                m,
                Material::GRASS
                    | Material::DRY_GRASS
                    | Material::TUNDRA
                    | Material::SAND
                    | Material::GRAVEL
                    | Material::RED_ROCK
            )
        };
        let covered =
            land && temperature_c >= self.snow_c && materials.iter().any(|m| coverable(m.0));
        let shares = if covered {
            s.cover_shares(
                &ground,
                normal_up,
                || ExposureInput {
                    slope,
                    convexity: t.convexity,
                    ridge: t.ridge,
                },
                || s.exposure_noise(p),
                || s.marsh_noise(p),
            )
        } else {
            Default::default()
        };
        let moisture = PlanetSampler::marsh_moisture(ground.moisture, shares.mud);
        let marsh = shares.mud;
        let palette = ground_palette(moisture.min(0.8) as f32, warmth, marsh as f32);
        let province = usize::from(s.atlas().province_at(t.dir).id);
        let rock_colour = self
            .province_rock
            .get(province)
            .copied()
            .unwrap_or(MEAN_ROCK);
        let tinted = |m: Material| -> [f32; 3] {
            let c = mean(m);
            let g = ground_tint(m, palette, moisture as f32, warmth);
            let k = rock_layer_tint(m, rock_colour);
            [c[0] * g[0] * k[0], c[1] * g[1] * k[1], c[2] * g[2] * k[2]]
        };
        let mut rgb = [0.0f32; 3];
        let mut add = |m: Material, share: f32| {
            if share > 0.0 {
                let c = tinted(m);
                for k in 0..3 {
                    rgb[k] += c[k] * share;
                }
            }
        };
        for (m, weight) in materials {
            if weight <= 0.0 {
                continue;
            }
            if !coverable(m) || shares.total() <= 0.0 {
                add(m, weight);
                continue;
            }
            // Desert rock is the warm red rock (D34), as the mesh blend's cover takes it.
            let rock = if m == Material::SAND {
                Material::RED_ROCK
            } else {
                Material::ROCK
            };
            add(m, weight * (1.0 - shares.total()).max(0.0) as f32);
            add(rock, weight * shares.rock as f32);
            add(Material::SOIL, weight * shares.soil as f32);
            add(Material::GRAVEL, weight * shares.gravel as f32);
            add(Material::MUD, weight * shares.mud as f32);
        }
        let wet = smoothstep(WET_FROM, 1.0, moisture as f32);
        let wet_factor = 1.0 + (WET_ALBEDO - 1.0) * wet;
        let site = self.flora.site_from(SiteInputs {
            p,
            slope,
            altitude_m: t.h_m,
            temperature_c,
            lift_c,
            climate_moisture: climate.moisture(),
            moisture,
            water_m: water,
            lake_floor,
        });
        let canopy = far_canopy_mean_at(t.dir, &site, &self.flora) as f32;
        let leaf = canopy_albedo(moisture as f32, warmth);
        std::array::from_fn(|k| {
            let ground = rgb[k] * wet_factor;
            ground + (leaf[k] - ground) * canopy
        })
    }
}

/// The per texel inputs from the texel grid.
struct TexelInput {
    dir: DVec3,
    h_m: f64,
    normal: DVec3,
    /// Fall below the mean of the four neighbours over the texel spacing.
    convexity: f64,
    ridge: f64,
}

/// The thickness weighted mean of a rock column's band colours.
fn column_mean(column: &RockColumn) -> [f32; 3] {
    let total: f64 = column.bands.iter().map(|b| b.thickness_m.max(0.0)).sum();
    if total <= 0.0 {
        return MEAN_ROCK;
    }
    let mut sum = [0.0f64; 3];
    for b in &column.bands {
        for (s, c) in sum.iter_mut().zip(b.colour) {
            *s += f64::from(c) * b.thickness_m.max(0.0);
        }
    }
    sum.map(|s| (s / total) as f32)
}

/// Draws every river's meandered centreline over the land, `RIVER_MIN_DRAWN_M` wide at least.
/// Workers sample the centrelines of rivers they take in any order; the coverage keeps the
/// largest stamp per texel, which does not depend on the order.
fn draw_rivers(
    sampler: &PlanetSampler,
    size: u32,
    threads: usize,
    linear: &mut [[f32; 3]],
) -> usize {
    let rivers = sampler.atlas().rivers();
    let next = AtomicUsize::new(0);
    let stamps: Mutex<Vec<Vec<Stamp>>> = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            scope.spawn(|| {
                let mut local = Vec::new();
                loop {
                    let r = next.fetch_add(1, Ordering::Relaxed);
                    if r >= rivers.len() {
                        break;
                    }
                    river_stamps(sampler, size, r, &mut local);
                }
                if let Ok(mut s) = stamps.lock() {
                    s.push(local);
                }
            });
        }
    });
    let mut cover = vec![0.0f32; linear.len()];
    for list in stamps.into_inner().unwrap_or_default() {
        for st in list {
            stamp(&mut cover, size, st.dir, st.half_texels, st.share);
        }
    }
    for (rgb, &c) in linear.iter_mut().zip(&cover) {
        if c > 0.0 {
            for k in 0..3 {
                rgb[k] += (RIVER_ALBEDO[k] - rgb[k]) * c;
            }
        }
    }
    cover.iter().filter(|&&c| c >= 0.1).count()
}

/// One disc of a drawn river.
struct Stamp {
    dir: DVec3,
    half_texels: f64,
    share: f32,
}

/// The discs along river `r`'s meandered centreline (D50, D52) at a few per drawn width.
fn river_stamps(sampler: &PlanetSampler, size: u32, r: usize, out: &mut Vec<Stamp>) {
    let radius_m = sampler.radius_m();
    let shape = sampler.river_shape();
    let texel_m = std::f64::consts::FRAC_PI_2 * radius_m / f64::from(size);
    let points = &sampler.atlas().rivers()[r].points;
    for from in 0..points.len().saturating_sub(1) {
        let phase = sampler.river_phase(r as u32, from as u32);
        let falls = sampler.falls_on(r as u32, from as u32);
        let cl = centreline_with_falls(points, from, phase, shape, falls);
        let pieces = cl.pieces as f64;
        let chord_m = (points[from + 1].dir - points[from].dir).length() * radius_m;
        let widest = f64::from(points[from].width_m.max(points[from + 1].width_m));
        let step_m = (widest.max(RIVER_MIN_DRAWN_M) / RIVER_STEPS_PER_WIDTH).min(texel_m * 0.5);
        let steps = ((chord_m * 1.3 / step_m).ceil() as usize).max(2);
        for k in 0..=steps {
            let x = pieces * k as f64 / steps as f64;
            let (c, _, _) = cl.curve(x);
            let width_m = cl.profile_at_piece(x).width_m;
            out.push(Stamp {
                dir: c,
                half_texels: 0.5 * width_m.max(RIVER_MIN_DRAWN_M) / texel_m,
                share: (width_m / RIVER_MIN_DRAWN_M).clamp(RIVER_MIN_SHARE, 1.0) as f32,
            });
        }
    }
}

/// Raises the river coverage around unit direction `dir` to `share` within `half_texels` of it,
/// with a one texel soft edge; a course narrower than a texel covers a share of the texels it
/// crosses equal to its width in texels.
fn stamp(cover: &mut [f32], size: u32, dir: DVec3, half_texels: f64, share: f32) {
    let (face, u, v) = surface_map_texel_of(dir, size);
    let reach = (half_texels + 1.0).ceil() as i64;
    let (ci, cj) = (u.floor() as i64, v.floor() as i64);
    let n = i64::from(size);
    let narrow = (2.0 * half_texels).min(1.0);
    for j in (cj - reach).max(0)..=(cj + reach).min(n - 1) {
        for i in (ci - reach).max(0)..=(ci + reach).min(n - 1) {
            let du = i as f64 + 0.5 - u;
            let dv = j as f64 + 0.5 - v;
            let d = (du * du + dv * dv).sqrt();
            let c = if half_texels >= 0.5 {
                (half_texels + 0.5 - d).clamp(0.0, 1.0)
            } else {
                narrow * (1.0 - d).clamp(0.0, 1.0)
            } as f32
                * share;
            let k = texel_index(size, face, i as u32, j as u32);
            if c > cover[k] {
                cover[k] = c;
            }
        }
    }
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t)
}

/// The warmth class of `ground::warmth_class` over 3 (0 to 1), ramped over a degree either side
/// of each threshold so a texel grid shows no step (the vertices' classes interpolate across a
/// triangle the same way).
fn smooth_warmth(temperature_c: f64) -> f32 {
    let t = temperature_c as f32;
    (smoothstep(3.0, 5.0, t) + smoothstep(13.0, 15.0, t) + smoothstep(22.0, 24.0, t)) / 3.0
}

// The terrain pass's tints (`assets/shaders/terrain.wgsl`, D58, D59, D63, M4.8 C), linear.
const MEAN_ROCK: [f32; 3] = [0.5457, 0.4999, 0.3864];
const MEAN_RED_ROCK: [f32; 3] = [0.4910, 0.1590, 0.0612];
const MEAN_GRAVEL: [f32; 3] = [0.3419, 0.3140, 0.2582];
const RED_ROCK_WARMTH: [f32; 3] = [1.25, 0.88, 0.72];
const SCREE_GREY: f32 = 0.35;
const SCREE_LIGHT: f32 = 1.1;
const MEAN_GRASS: [f32; 3] = [0.1384, 0.2270, 0.0331];
const MEAN_DRY_GRASS: [f32; 3] = [0.3763, 0.3372, 0.0999];
const MEAN_TUNDRA: [f32; 3] = [0.2122, 0.2195, 0.1221];
const MEAN_SOIL: [f32; 3] = [0.2232, 0.1500, 0.0887];
// 0.4342 is a colour of `PALETTE` in terrain.wgsl, not an approximation of log10(e).
#[allow(clippy::approx_constant)]
const PALETTE: [[[f32; 3]; 4]; 4] = [
    [
        [0.2961, 0.2462, 0.1384],
        [0.1878, 0.1812, 0.0887],
        [0.1070, 0.1384, 0.0578],
        [0.0513, 0.0887, 0.0343],
    ],
    [
        [0.4342, 0.3419, 0.1559],
        [0.3050, 0.2623, 0.0931],
        [0.1500, 0.1946, 0.0482],
        [0.0545, 0.1274, 0.0252],
    ],
    [
        [0.5149, 0.3613, 0.1384],
        [0.3712, 0.2789, 0.0844],
        [0.1746, 0.2016, 0.0452],
        [0.0612, 0.1384, 0.0232],
    ],
    [
        [0.5395, 0.3419, 0.1221],
        [0.4020, 0.2874, 0.0802],
        [0.1620, 0.2159, 0.0369],
        [0.0423, 0.1384, 0.0194],
    ],
];
const SALT_TINT: [f32; 3] = [0.94, 0.83, 0.70];
const MARSH_SEDGE: [f32; 3] = [0.2874, 0.2307, 0.0802];
const MARSH_TONE_FROM: f32 = 0.08;
const MARSH_TONE_FULL: f32 = 0.4;
const SOIL_DRY: [f32; 3] = [0.3050, 0.2159, 0.1274];
const SOIL_WET: [f32; 3] = [0.0887, 0.0578, 0.0343];
const SOIL_COLD: [f32; 3] = [0.94, 0.97, 1.04];
const SOIL_HOT: [f32; 3] = [1.1, 0.95, 0.86];
const WET_FROM: f32 = 0.93;
const WET_ALBEDO: f32 = 0.8;
const CANOPY_COLD: [f32; 3] = [0.020, 0.051, 0.019];
const CANOPY_TEMPERATE: [f32; 3] = [0.047, 0.112, 0.019];
const CANOPY_DRY: [f32; 3] = [0.063, 0.092, 0.020];

fn moisture_stops(row: &[[f32; 3]; 4], m: f32) -> [f32; 3] {
    let t = mix3(row[0], row[1], smoothstep(0.1, 0.3, m));
    let t = mix3(t, row[2], smoothstep(0.3, 0.5, m));
    mix3(t, row[3], smoothstep(0.5, 0.8, m))
}

/// `ground_palette` of the terrain pass.
fn ground_palette(m: f32, w: f32, marsh: f32) -> [f32; 3] {
    let x = w.clamp(0.0, 1.0) * 3.0;
    let k = (x.floor() as usize).min(2);
    let c = mix3(
        moisture_stops(&PALETTE[k], m),
        moisture_stops(&PALETTE[k + 1], m),
        x - k as f32,
    );
    mix3(
        c,
        MARSH_SEDGE,
        smoothstep(MARSH_TONE_FROM, MARSH_TONE_FULL, marsh),
    )
}

/// `ground_tint` of the terrain pass.
fn ground_tint(m: Material, palette: [f32; 3], moisture: f32, w: f32) -> [f32; 3] {
    let over = |a: [f32; 3], b: [f32; 3]| std::array::from_fn(|k| a[k] / b[k]);
    match m {
        Material::GRASS => over(palette, MEAN_GRASS),
        Material::DRY_GRASS => over(palette, MEAN_DRY_GRASS),
        Material::TUNDRA => over(palette, MEAN_TUNDRA),
        Material::SNOW => mix3([1.0; 3], SALT_TINT, smoothstep(0.1, 0.4, w)),
        Material::SOIL => {
            let warmth = if w > 0.5 {
                mix3([1.0; 3], SOIL_HOT, w * 2.0 - 1.0)
            } else {
                mix3(SOIL_COLD, [1.0; 3], w * 2.0)
            };
            let c = mix3(SOIL_DRY, SOIL_WET, smoothstep(0.1, 0.9, moisture));
            std::array::from_fn(|k| c[k] * warmth[k] / MEAN_SOIL[k])
        }
        _ => [1.0; 3],
    }
}

/// `rock_layer_tint` of the terrain pass with the column's mean colour.
fn rock_layer_tint(m: Material, rock: [f32; 3]) -> [f32; 3] {
    match m {
        Material::ROCK => std::array::from_fn(|k| rock[k] / MEAN_ROCK[k]),
        Material::RED_ROCK => {
            std::array::from_fn(|k| rock[k] * RED_ROCK_WARMTH[k] / MEAN_RED_ROCK[k])
        }
        Material::GRAVEL => {
            let grey = 0.2126 * rock[0] + 0.7152 * rock[1] + 0.0722 * rock[2];
            std::array::from_fn(|k| {
                (rock[k] + (grey - rock[k]) * SCREE_GREY) * SCREE_LIGHT / MEAN_GRAVEL[k]
            })
        }
        _ => [1.0; 3],
    }
}

/// `canopy_albedo` of the terrain pass.
fn canopy_albedo(m: f32, w: f32) -> [f32; 3] {
    let leaf = mix3(CANOPY_COLD, CANOPY_TEMPERATE, smoothstep(0.0, 0.5, w));
    let dry = (1.0 - smoothstep(0.35, 0.7, m)) * smoothstep(0.5, 1.0, w);
    mix3(leaf, CANOPY_DRY, dry)
}

/// sRGB code to linear, the transfer function of IEC 61966-2-1 (`pow_det`, D5).
fn srgb_to_linear(code: u8) -> f32 {
    let c = f32::from(code) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        pow_det(f64::from((c + 0.055) / 1.055), 2.4) as f32
    }
}

/// Linear to the nearest sRGB code.
fn linear_to_srgb(linear: f32) -> u8 {
    let l = linear.clamp(0.0, 1.0);
    let c = if l <= 0.003_130_8 {
        l * 12.92
    } else {
        1.055 * pow_det(f64::from(l), 1.0 / 2.4) as f32 - 0.055
    };
    (c * 255.0 + 0.5) as u8
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use vx_core::{AtlasParams, PlanetParams};

    use super::*;
    use crate::{PlanetAtlas, material_textures};

    fn sampler() -> PlanetSampler {
        let p = PlanetParams {
            atlas: AtlasParams {
                cells_per_face: 64,
                ..AtlasParams::default()
            },
            ..PlanetParams::default()
        };
        PlanetSampler::new(1, &p, 1.0, Arc::new(PlanetAtlas::placeholder(1, &p)))
    }

    fn inputs(threads: usize) -> SurfaceMapInputs {
        SurfaceMapInputs {
            size: 256,
            layer_means: material_layer_means(&material_textures(1, 32)),
            threads,
        }
    }

    #[test]
    fn the_bake_is_the_same_for_any_thread_count() {
        let s = sampler();
        let (one, _) = bake_surface_map(&s, &inputs(1));
        let (three, _) = bake_surface_map(&s, &inputs(3));
        assert_eq!(one, three);
        assert_eq!(one.texels.len(), 6 * 256 * 256);
    }

    #[test]
    fn texel_directions_and_coordinates_are_inverse() {
        for face in 0..6u8 {
            for (i, j) in [(0, 0), (17, 200), (255, 255), (128, 3)] {
                let d = surface_map_texel_direction(face, 256, i, j);
                let (f, u, v) = surface_map_texel_of(d, 256);
                assert_eq!(f, face);
                assert!((u - (f64::from(i) + 0.5)).abs() < 1.0e-9, "{u} for {i}");
                assert!((v - (f64::from(j) + 0.5)).abs() < 1.0e-9, "{v} for {j}");
            }
        }
    }

    #[test]
    fn the_map_holds_land_sea_and_varied_colours() {
        let s = sampler();
        let (map, _) = bake_surface_map(&s, &inputs(2));
        let mut distinct: Vec<[u8; 4]> = map.texels.clone();
        distinct.sort_unstable();
        distinct.dedup();
        assert!(distinct.len() > 200, "{} distinct colours", distinct.len());
        assert!(map.texels.iter().all(|t| t[3] == 255));
    }

    #[test]
    fn a_river_darkens_the_texels_along_its_course() {
        let mut cover = vec![0.0f32; 6 * 64 * 64];
        let d = surface_map_texel_direction(4, 64, 32, 32);
        stamp(&mut cover, 64, d, 0.1, 1.0);
        let centre = cover[texel_index(64, 4, 32, 32)];
        assert!(
            (centre - 0.2).abs() < 1.0e-6,
            "a 0.2 texel course covers {centre}"
        );
        stamp(&mut cover, 64, d, 2.0, 1.0);
        assert_eq!(cover[texel_index(64, 4, 33, 33)], 1.0);
        assert_eq!(cover[texel_index(64, 4, 40, 32)], 0.0);
    }

    /// The far canopy keeps its colour where the terrain pass hands over to the map (M4.8 V).
    #[test]
    fn the_canopy_colours_are_the_terrain_shaders() {
        let wgsl = include_str!("../../../assets/shaders/terrain.wgsl");
        for (name, colour) in [
            ("CANOPY_COLD", CANOPY_COLD),
            ("CANOPY_TEMPERATE", CANOPY_TEMPERATE),
            ("CANOPY_DRY", CANOPY_DRY),
        ] {
            let start = format!("const {name}: vec3<f32> = vec3<f32>(");
            let rest = wgsl.split(start.as_str()).nth(1).expect("constant");
            let values: Vec<f32> = rest
                .split(')')
                .next()
                .expect("closing bracket")
                .split(',')
                .map(|v| v.trim().parse().expect("number"))
                .collect();
            assert_eq!(values, colour, "{name}");
        }
    }

    #[test]
    fn the_tints_match_the_terrain_pass_means() {
        // Grass over its own mean is the palette colour; the rock column's mean over the rock
        // layer's mean is 1 for the layer's own mean.
        let p = ground_palette(0.4, 0.5, 0.0);
        let g = ground_tint(Material::GRASS, p, 0.4, 0.5);
        for k in 0..3 {
            assert!((MEAN_GRASS[k] * g[k] - p[k]).abs() < 1.0e-6);
        }
        assert_eq!(rock_layer_tint(Material::ROCK, MEAN_ROCK), [1.0; 3]);
        for code in [0u8, 10, 128, 255] {
            assert_eq!(linear_to_srgb(srgb_to_linear(code)), code);
        }
    }
}
