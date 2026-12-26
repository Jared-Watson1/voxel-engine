//! The planet surface map on the GPU (M4.8 A): six faces of a planet wide albedo baked by
//! `vx_worldgen::surface_map` that the far terrain samples per pixel, blending in by the pixel's
//! footprint (`terrain.wgsl`, the `A (M4.8)` blocks). The renderer never depends on the generator:
//! it receives sRGB texels and builds the mips and the block compression here, on the caller's
//! thread (the engine's startup thread, D9).
//!
//! BC1 (8 bytes per 4 x 4 block) holds a 2048 texel map with its mips in 16.8 MB, under
//! [`vx_core::Budgets::GPU_SURFACE_MAP_BYTES`]; an adapter without BC compression gets RGBA8 one
//! level down (1024 texels, 33.6 MB with mips), which keeps the budget at the cost of a coarser
//! map. The encoder is a deterministic range fit on the block's luminance axis: a smooth albedo
//! map at hundreds of metres per texel needs no better.

use std::io::{Read, Write};
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

/// Footprint of a pixel on the ground (metres per pixel, the smaller of its two screen axes) from
/// which the terrain blends the map in, and at which the map has replaced the per vertex
/// materials: about 4 km and 24 km from the camera at 1920 by 1080 with a 60 degree field of
/// view. Under the first the image is the per vertex materials alone; over the second the pass
/// skips the material loop. Tuning from the screenshots of the work order.
pub const SURFACE_MAP_FROM_FOOTPRINT_M: f32 = 4.0;
pub const SURFACE_MAP_FULL_FOOTPRINT_M: f32 = 24.0;

/// Texel layout of a [`SurfaceMap`]'s levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceMapFormat {
    /// BC1 sRGB blocks, 8 bytes per 4 by 4 texels.
    Bc1,
    /// RGBA8 sRGB, 4 bytes per texel.
    Rgba8,
}

/// A surface map ready to upload: the levels from the largest down, each the six faces in face
/// order, rows along the face's second minor axis (`vx_worldgen::surface_map`).
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceMap {
    /// Texels per face edge of the first level.
    pub size: u32,
    pub format: SurfaceMapFormat,
    /// Bytes of each level, all six faces.
    pub levels: Vec<Arc<[u8]>>,
    /// Mean ground length of a texel of the first level in metres (the quarter great circle over
    /// `size`), for the level of detail.
    pub texel_m: f32,
}

/// Smallest level kept: BC1 needs whole 4 by 4 blocks.
const SMALLEST_LEVEL: u32 = 4;
/// Magic and version of the cache file of [`SurfaceMap::write_to`].
const FILE_MAGIC: u64 = 0x5658_5355_5246_4d31;

impl SurfaceMap {
    /// The BC1 map of `texels` (six faces of `size` by `size` sRGB texels, `size` a power of two
    /// of at least 4) with a mip chain averaged in linear light down to 4 texels.
    pub fn encode_bc1(size: u32, texels: &[[u8; 4]], texel_m: f32) -> Self {
        profiling::scope!("SurfaceMap::encode_bc1");
        assert!(size.is_power_of_two() && size >= SMALLEST_LEVEL);
        assert_eq!(texels.len(), 6 * (size * size) as usize);
        let mut levels = Vec::new();
        let mut level: Vec<[u8; 4]> = texels.to_vec();
        let mut s = size;
        loop {
            levels.push(Arc::from(encode_level(&level, s)));
            if s <= SMALLEST_LEVEL {
                break;
            }
            level = downsample(&level, s);
            s /= 2;
        }
        Self {
            size,
            format: SurfaceMapFormat::Bc1,
            levels,
            texel_m,
        }
    }

    /// The RGBA8 form of a BC1 map without its first level, for an adapter without BC
    /// compression (half the resolution, twice the bytes of the BC1 map).
    pub fn to_rgba8_half(&self) -> Self {
        assert_eq!(self.format, SurfaceMapFormat::Bc1);
        let levels = self
            .levels
            .iter()
            .enumerate()
            .skip(1)
            .map(|(k, bytes)| {
                let s = self.size >> k;
                Arc::from(decode_level(bytes, s).concat().as_slice())
            })
            .collect();
        Self {
            size: self.size / 2,
            format: SurfaceMapFormat::Rgba8,
            levels,
            texel_m: self.texel_m * 2.0,
        }
    }

    /// GPU bytes of every level.
    pub fn bytes(&self) -> usize {
        self.levels.iter().map(|l| l.len()).sum()
    }

    /// Writes the map with `key` for [`SurfaceMap::read_from`].
    pub fn write_to(&self, w: &mut impl Write, key: u64) -> std::io::Result<()> {
        let format = match self.format {
            SurfaceMapFormat::Bc1 => 1u32,
            SurfaceMapFormat::Rgba8 => 2,
        };
        w.write_all(&FILE_MAGIC.to_le_bytes())?;
        w.write_all(&key.to_le_bytes())?;
        w.write_all(&self.size.to_le_bytes())?;
        w.write_all(&format.to_le_bytes())?;
        w.write_all(&self.texel_m.to_le_bytes())?;
        w.write_all(&(self.levels.len() as u32).to_le_bytes())?;
        for l in &self.levels {
            w.write_all(&(l.len() as u64).to_le_bytes())?;
            w.write_all(l)?;
        }
        Ok(())
    }

    /// Reads a map written by [`SurfaceMap::write_to`]; an error when the file is short, of
    /// another version or holds another key.
    pub fn read_from(r: &mut impl Read, key: u64) -> std::io::Result<Self> {
        let bad =
            |what: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, what.to_string());
        let mut u64b = [0u8; 8];
        let mut u32b = [0u8; 4];
        r.read_exact(&mut u64b)?;
        if u64::from_le_bytes(u64b) != FILE_MAGIC {
            return Err(bad("not a surface map of this version"));
        }
        r.read_exact(&mut u64b)?;
        if u64::from_le_bytes(u64b) != key {
            return Err(bad("surface map of another key"));
        }
        r.read_exact(&mut u32b)?;
        let size = u32::from_le_bytes(u32b);
        r.read_exact(&mut u32b)?;
        let format = match u32::from_le_bytes(u32b) {
            1 => SurfaceMapFormat::Bc1,
            2 => SurfaceMapFormat::Rgba8,
            _ => return Err(bad("unknown surface map format")),
        };
        r.read_exact(&mut u32b)?;
        let texel_m = f32::from_le_bytes(u32b);
        r.read_exact(&mut u32b)?;
        let count = u32::from_le_bytes(u32b);
        if !size.is_power_of_two() || count > 16 {
            return Err(bad("surface map header out of range"));
        }
        let mut levels = Vec::with_capacity(count as usize);
        for k in 0..count {
            r.read_exact(&mut u64b)?;
            let len = u64::from_le_bytes(u64b) as usize;
            let expected = level_bytes(format, size >> k);
            if len != expected {
                return Err(bad("surface map level of the wrong length"));
            }
            let mut bytes = vec![0u8; len];
            r.read_exact(&mut bytes)?;
            levels.push(Arc::from(bytes));
        }
        Ok(Self {
            size,
            format,
            levels,
            texel_m,
        })
    }
}

/// Bytes of one level of `s` texels per face edge, six faces.
fn level_bytes(format: SurfaceMapFormat, s: u32) -> usize {
    let texels = 6 * (s as usize) * (s as usize);
    match format {
        SurfaceMapFormat::Bc1 => texels / 2,
        SurfaceMapFormat::Rgba8 => texels * 4,
    }
}

/// Matches `struct SurfaceMapParams` in `assets/shaders/terrain.wgsl` (engineering rule 9).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct SurfaceMapUniform {
    /// x: footprint from which the map blends in, y: footprint at which it is full (metres per
    /// pixel). z: ground length of a texel of the first level, metres. w: 1 with a map, else 0.
    pub band: [f32; 4],
}

const _: () = assert!(size_of::<SurfaceMapUniform>() == 16);

impl SurfaceMapUniform {
    pub(crate) fn new(texel_m: f32, enabled: bool) -> Self {
        Self {
            band: [
                SURFACE_MAP_FROM_FOOTPRINT_M,
                SURFACE_MAP_FULL_FOOTPRINT_M,
                texel_m.max(1.0e-3),
                f32::from(u8::from(enabled)),
            ],
        }
    }
}

/// The wgpu format of a map's levels.
pub(crate) fn texture_format(format: SurfaceMapFormat) -> wgpu::TextureFormat {
    match format {
        SurfaceMapFormat::Bc1 => wgpu::TextureFormat::Bc1RgbaUnormSrgb,
        SurfaceMapFormat::Rgba8 => wgpu::TextureFormat::Rgba8UnormSrgb,
    }
}

/// Creates the six layer texture of `map` and writes every level.
pub(crate) fn upload(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    map: &SurfaceMap,
) -> (wgpu::Texture, wgpu::TextureView) {
    let format = texture_format(map.format);
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("surface map"),
        size: wgpu::Extent3d {
            width: map.size,
            height: map.size,
            depth_or_array_layers: 6,
        },
        mip_level_count: map.levels.len() as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (k, bytes) in map.levels.iter().enumerate() {
        let s = map.size >> k;
        let (bytes_per_row, rows) = match map.format {
            SurfaceMapFormat::Bc1 => (s / 4 * 8, s / 4),
            SurfaceMapFormat::Rgba8 => (s * 4, s),
        };
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: k as u32,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(rows),
            },
            wgpu::Extent3d {
                width: s,
                height: s,
                depth_or_array_layers: 6,
            },
        );
    }
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("surface map"),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    (texture, view)
}

/// A 4 by 4 RGBA8 placeholder of six layers bound until a map arrives (the shader skips it).
pub(crate) fn placeholder() -> SurfaceMap {
    SurfaceMap {
        size: 4,
        format: SurfaceMapFormat::Rgba8,
        levels: vec![Arc::from(vec![
            128u8;
            level_bytes(SurfaceMapFormat::Rgba8, 4)
        ])],
        texel_m: 1.0,
    }
}

/// The next level of six faces of `s` texels: 2 by 2 means in linear light.
fn downsample(level: &[[u8; 4]], s: u32) -> Vec<[u8; 4]> {
    let to_linear: [f32; 256] = std::array::from_fn(|c| srgb_to_linear(c as u8));
    let (s, h) = (s as usize, s as usize / 2);
    let mut out = Vec::with_capacity(6 * h * h);
    for face in 0..6 {
        let base = face * s * s;
        for j in 0..h {
            for i in 0..h {
                let mut sum = [0.0f32; 3];
                for (di, dj) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let t = level[base + (2 * j + dj) * s + 2 * i + di];
                    for c in 0..3 {
                        sum[c] += to_linear[usize::from(t[c])];
                    }
                }
                out.push([
                    linear_to_srgb(sum[0] * 0.25),
                    linear_to_srgb(sum[1] * 0.25),
                    linear_to_srgb(sum[2] * 0.25),
                    255,
                ]);
            }
        }
    }
    out
}

/// BC1 blocks of a level, face by face, block rows top to bottom.
fn encode_level(level: &[[u8; 4]], s: u32) -> Vec<u8> {
    let s = s as usize;
    let mut out = Vec::with_capacity(level.len() / 2);
    for face in 0..6 {
        let base = face * s * s;
        for bj in 0..s / 4 {
            for bi in 0..s / 4 {
                let block: [[u8; 4]; 16] =
                    std::array::from_fn(|k| level[base + (bj * 4 + k / 4) * s + bi * 4 + k % 4]);
                out.extend_from_slice(&bc1_encode(&block));
            }
        }
    }
    out
}

/// The RGBA8 texels of a BC1 level, face by face, row major.
fn decode_level(bytes: &[u8], s: u32) -> Vec<[u8; 4]> {
    let s = s as usize;
    let mut out = vec![[0u8; 4]; 6 * s * s];
    let blocks_per_row = s / 4;
    for (b, chunk) in bytes.chunks_exact(8).enumerate() {
        let face = b / (blocks_per_row * blocks_per_row);
        let k = b % (blocks_per_row * blocks_per_row);
        let (bi, bj) = (k % blocks_per_row, k / blocks_per_row);
        let block = bc1_decode(chunk.try_into().unwrap_or([0; 8]));
        for (t, px) in block.iter().enumerate() {
            out[face * s * s + (bj * 4 + t / 4) * s + bi * 4 + t % 4] = *px;
        }
    }
    out
}

fn to565(c: [f32; 3]) -> u16 {
    let r = (c[0].clamp(0.0, 255.0) * 31.0 / 255.0 + 0.5) as u16;
    let g = (c[1].clamp(0.0, 255.0) * 63.0 / 255.0 + 0.5) as u16;
    let b = (c[2].clamp(0.0, 255.0) * 31.0 / 255.0 + 0.5) as u16;
    (r << 11) | (g << 5) | b
}

fn from565(c: u16) -> [u8; 3] {
    let r = ((c >> 11) & 31) as u32;
    let g = ((c >> 5) & 63) as u32;
    let b = (c & 31) as u32;
    [
        ((r << 3) | (r >> 2)) as u8,
        ((g << 2) | (g >> 4)) as u8,
        ((b << 3) | (b >> 2)) as u8,
    ]
}

/// The four colours of a block with end points `c0 > c1` (the opaque mode).
fn palette(c0: u16, c1: u16) -> [[u8; 3]; 4] {
    let (a, b) = (from565(c0), from565(c1));
    let third = |x: u8, y: u8| ((2 * u32::from(x) + u32::from(y)) / 3) as u8;
    [
        a,
        b,
        std::array::from_fn(|k| third(a[k], b[k])),
        std::array::from_fn(|k| third(b[k], a[k])),
    ]
}

/// One BC1 block of 16 sRGB texels (row major): end points at the extremes of the texels'
/// projections on the block's mean to farthest axis (the codes of sRGB values, as the format
/// interpolates them), each texel the nearest of the four colours. Opaque mode always.
pub(crate) fn bc1_encode(px: &[[u8; 4]; 16]) -> [u8; 8] {
    let f = |t: &[u8; 4]| [f32::from(t[0]), f32::from(t[1]), f32::from(t[2])];
    let mut mean = [0.0f32; 3];
    for t in px {
        let c = f(t);
        for k in 0..3 {
            mean[k] += c[k] / 16.0;
        }
    }
    let dist = |a: [f32; 3], b: [f32; 3]| {
        (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
    };
    let far = px
        .iter()
        .map(f)
        .fold((mean, 0.0f32), |(best, d), c| {
            let e = dist(c, mean);
            if e > d { (c, e) } else { (best, d) }
        })
        .0;
    let mut axis = [far[0] - mean[0], far[1] - mean[1], far[2] - mean[2]];
    let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    if len < 1.0e-3 {
        axis = [0.577, 0.577, 0.577];
    } else {
        axis = axis.map(|a| a / len);
    }
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for t in px {
        let c = f(t);
        let d =
            (c[0] - mean[0]) * axis[0] + (c[1] - mean[1]) * axis[1] + (c[2] - mean[2]) * axis[2];
        lo = lo.min(d);
        hi = hi.max(d);
    }
    let at = |d: f32| std::array::from_fn::<f32, 3, _>(|k| mean[k] + axis[k] * d);
    let (mut c0, mut c1) = (to565(at(hi)), to565(at(lo)));
    if c0 < c1 {
        std::mem::swap(&mut c0, &mut c1);
    }
    let mut indices = 0u32;
    if c0 != c1 {
        let colours = palette(c0, c1);
        for (k, t) in px.iter().enumerate() {
            let c = f(t);
            let mut best = (0u32, f32::MAX);
            for (i, p) in colours.iter().enumerate() {
                let e = dist(c, [f32::from(p[0]), f32::from(p[1]), f32::from(p[2])]);
                if e < best.1 {
                    best = (i as u32, e);
                }
            }
            indices |= best.0 << (2 * k);
        }
    }
    let mut out = [0u8; 8];
    out[0..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    out[4..8].copy_from_slice(&indices.to_le_bytes());
    out
}

/// The 16 texels of a BC1 block (row major), in either mode.
pub(crate) fn bc1_decode(block: [u8; 8]) -> [[u8; 4]; 16] {
    let c0 = u16::from_le_bytes([block[0], block[1]]);
    let c1 = u16::from_le_bytes([block[2], block[3]]);
    let indices = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    let colours = if c0 > c1 {
        palette(c0, c1).map(|c| [c[0], c[1], c[2], 255])
    } else {
        let (a, b) = (from565(c0), from565(c1));
        let half: [u8; 3] =
            std::array::from_fn(|k| ((u32::from(a[k]) + u32::from(b[k])) / 2) as u8);
        [
            [a[0], a[1], a[2], 255],
            [b[0], b[1], b[2], 255],
            [half[0], half[1], half[2], 255],
            [0, 0, 0, 0],
        ]
    };
    std::array::from_fn(|k| colours[((indices >> (2 * k)) & 3) as usize])
}

fn srgb_to_linear(code: u8) -> f32 {
    let c = f32::from(code) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(linear: f32) -> u8 {
    let l = linear.clamp(0.0, 1.0);
    let c = if l <= 0.003_130_8 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    };
    (c * 255.0 + 0.5) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(size: u32) -> Vec<[u8; 4]> {
        (0..6 * size * size)
            .map(|k| {
                let i = k % size;
                let j = (k / size) % size;
                let f = k / (size * size);
                [
                    (i * 255 / size) as u8,
                    (j * 255 / size) as u8,
                    (f * 40) as u8,
                    255,
                ]
            })
            .collect()
    }

    #[test]
    fn bc1_keeps_a_smooth_block_within_a_few_codes() {
        let block: [[u8; 4]; 16] =
            std::array::from_fn(|k| [100 + (k as u8) * 2, 120 + (k as u8), 60, 255]);
        let back = bc1_decode(bc1_encode(&block));
        for (a, b) in block.iter().zip(&back) {
            for c in 0..3 {
                assert!(
                    (i32::from(a[c]) - i32::from(b[c])).abs() <= 6,
                    "{a:?} {b:?}"
                );
            }
        }
        let flat = [[37u8, 90, 200, 255]; 16];
        let back = bc1_decode(bc1_encode(&flat));
        for b in back {
            for c in 0..3 {
                assert!((i32::from(flat[0][c]) - i32::from(b[c])).abs() <= 4);
            }
        }
    }

    #[test]
    fn the_chain_runs_down_to_four_texels_and_fits_the_budget() {
        let map = SurfaceMap::encode_bc1(64, &gradient(64), 10.0);
        assert_eq!(map.levels.len(), 5);
        for (k, l) in map.levels.iter().enumerate() {
            assert_eq!(l.len(), level_bytes(SurfaceMapFormat::Bc1, 64 >> k));
        }
        // 2048 texels as BC1 with mips, and the RGBA8 fallback one level down.
        let bc1: usize = (0..10)
            .map(|k| level_bytes(SurfaceMapFormat::Bc1, 2048 >> k))
            .sum();
        let rgba: usize = (0..9)
            .map(|k| level_bytes(SurfaceMapFormat::Rgba8, 1024 >> k))
            .sum();
        assert!(bc1 <= vx_core::Budgets::GPU_SURFACE_MAP_BYTES, "{bc1}");
        assert!(rgba <= vx_core::Budgets::GPU_SURFACE_MAP_BYTES, "{rgba}");
        let half = map.to_rgba8_half();
        assert_eq!(half.size, 32);
        assert_eq!(half.levels.len(), 4);
        assert_eq!(
            half.levels[0].len(),
            level_bytes(SurfaceMapFormat::Rgba8, 32)
        );
    }

    #[test]
    fn a_map_round_trips_through_its_file() {
        let map = SurfaceMap::encode_bc1(16, &gradient(16), 3.0);
        let mut bytes = Vec::new();
        map.write_to(&mut bytes, 42).expect("writes to memory");
        let back = SurfaceMap::read_from(&mut bytes.as_slice(), 42).expect("reads back");
        assert_eq!(back, map);
        assert!(SurfaceMap::read_from(&mut bytes.as_slice(), 43).is_err());
        assert!(SurfaceMap::read_from(&mut &bytes[..bytes.len() - 1], 42).is_err());
    }

    #[test]
    fn the_uniform_matches_the_wgsl() {
        let (size, offsets) = crate::atmosphere::tests::wgsl_struct_layout(
            crate::terrain::TERRAIN_WGSL,
            "SurfaceMapParams",
        );
        assert_eq!(size as usize, size_of::<SurfaceMapUniform>());
        assert_eq!(offsets, vec![0]);
    }
}
