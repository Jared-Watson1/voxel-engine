//! The night sky's inputs (D43): the star catalogue as the renderer receives it, bucketed on six
//! face grids of the celestial (system) axes into the storage buffer the lighting pass reads at
//! group 3 binding 10 through `night.wgsl`, and the rotation that turns the stars with the planet
//! ([`NightView`]).
//!
//! The buffer is an array of four word quads, read by `night.wgsl`:
//!
//! - quad 0: the number of entries (0 for no catalogue, which the 16 byte stub also reads as),
//!   the seed of the moon's albedo pattern, the cells along a face edge, the margin in radians
//!   (f32 bits); quad 1: the factor that undoes the light's scale (f32 bits), three unused;
//! - one word per bucket from quad 2 on, four per quad: the first entry in the high 24 bits and
//!   the count in the low 8; bucket `b` is cell `(i, j)` of face `f` at `b = (f * n + j) * n + i`
//!   for `n` cells along an edge;
//! - one quad per entry: the unit direction in celestial axes as f32 bits and the illuminance
//!   times the colour as a shared exponent RGB9E5 word, scaled so the brightest channel of the
//!   catalogue sits near the top of the format.
//!
//! A face is the major axis of the direction ([`face_uv`]); the cell is the gnomonic coordinate
//! on that face split in `n`. A star goes into every cell, on every face, that comes within the
//! margin of it, so the sky reads the one cell its ray falls in and still finds every star within
//! the margin: no star is cut at a cell or cube edge, none is counted twice. The footprint in
//! `night.wgsl` is cut at three sigma with sigma at most a third of the margin.
//!
//! D43 planned four cells of 32 x 32 face grids visited per pixel; that measured 1.3 ms for an
//! all sky night at 1080p on the M1 (the dependent loads more than the arithmetic). One cell of a
//! 128 x 128 grid with the margin copies measured 0.18 ms with the default catalogue and 0.44 ms
//! with 50,000 stars, most of it the rotation and the face lookup every sky pixel pays (a 256
//! grid saved 0.02 ms for three times the memory). By day the lookup is skipped on uniforms
//! (`STAR_DAY_GATE_HEIGHT` in `night.wgsl`).

use std::sync::atomic::{AtomicU64, Ordering};

use glam::{Mat3, Vec3};
use wgpu::util::DeviceExt;

/// Generations of every star buffer, so no two buffers share one and a swap is never missed.
static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);

/// Built in copy of `assets/shaders/night.wgsl`, part of the lighting module.
pub(crate) const NIGHT_WGSL: &str = include_str!("../../../assets/shaders/night.wgsl");

/// Cells along each edge of a face grid: about 3 entries per star with the margin copies, 666 KiB
/// for the default 6,000 stars, at most a handful per cell.
pub(crate) const FACE_CELLS: usize = 128;
/// How near a star a cell must come to hold it, in radians: three times the widest footprint
/// sigma, which `night.wgsl` clamps to a third of this. At the default 60 degree field of view
/// the footprint is unclamped from about 670 rows up (`pixel_rad`, the length of the ray's screen
/// derivative, is about 1.4 times the pixel's angle).
pub(crate) const MARGIN_RAD: f32 = 3.0e-3;
/// Quads before the bucket words.
pub(crate) const HEADER_QUADS: usize = 2;
/// Most entries one bucket holds (the 8 bit count).
const MAX_PER_BUCKET: usize = 255;
/// Points on the margin's circle whose projections bound the cells it touches.
const MARGIN_SAMPLES: usize = 24;
/// The RGB9E5 format: mantissa bits, exponent bias, largest exponent.
const RGB9E5_MANTISSA_BITS: i32 = 9;
const RGB9E5_BIAS: i32 = 15;
const RGB9E5_MAX_EXPONENT: i32 = 31;

/// One star for [`crate::Renderer::set_star_catalogue`], from `vx_universe::starfield`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StarRecord {
    /// Unit direction towards the star in celestial (system) axes.
    pub direction: [f32; 3],
    /// Illuminance above the atmosphere in the renderer's units (1 is the Sun at 1 AU).
    pub illuminance: f32,
    /// Linear colour with unit luminance (`vx_universe::photometry::star_rgb`).
    pub rgb: [f32; 3],
}

/// The sky's orientation for one frame (D43).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NightView {
    /// Rotation from celestial (system) axes to the planet's body fixed axes, the inverse of
    /// `SystemSnapshot::planet_rotation`, computed in f64 by the caller.
    pub celestial_to_body: Mat3,
}

impl Default for NightView {
    fn default() -> Self {
        Self {
            celestial_to_body: Mat3::IDENTITY,
        }
    }
}

/// The face of unit `d` (the major axis twice, plus one when negative, ties to the earlier axis)
/// and its gnomonic coordinates on that face in `[-1, 1]`, as `star_bucket` in `night.wgsl`.
#[cfg(test)]
pub(crate) fn face_uv(d: Vec3) -> (usize, f32, f32) {
    let a = d.abs();
    if a.x >= a.y && a.x >= a.z {
        (usize::from(d.x < 0.0), d.y / a.x, d.z / a.x)
    } else if a.y >= a.z {
        (2 + usize::from(d.y < 0.0), d.z / a.y, d.x / a.y)
    } else {
        (4 + usize::from(d.z < 0.0), d.x / a.z, d.y / a.z)
    }
}

/// The gnomonic coordinates of `d` on the plane of `face`, `None` when `d` points away from it.
fn project(d: Vec3, face: usize) -> Option<(f32, f32)> {
    let c = d.to_array();
    let axis = face / 2;
    let major = if face.is_multiple_of(2) {
        c[axis]
    } else {
        -c[axis]
    };
    if major <= 0.0 {
        return None;
    }
    let (u_axis, v_axis) = [(1, 2), (2, 0), (0, 1)][axis];
    Some((c[u_axis] / major, c[v_axis] / major))
}

/// The cell of gnomonic coordinate `u` among `cells`, clamped onto the face.
fn cell(u: f32, cells: usize) -> usize {
    (((u + 1.0) * (0.5 * cells as f32)).floor().max(0.0) as usize).min(cells - 1)
}

/// The bucket of `face` and gnomonic `(u, v)` on a grid of `cells` along an edge.
#[cfg(test)]
pub(crate) fn bucket(face: usize, u: f32, v: f32, cells: usize) -> usize {
    (face * cells + cell(v, cells)) * cells + cell(u, cells)
}

/// Every bucket, on every face, that comes within `margin_rad` of unit `d`, in face order: the
/// cells under the bounding box of the projected margin circle, widened by a tenth of a cell.
pub(crate) fn buckets_near(d: Vec3, cells: usize, margin_rad: f32) -> Vec<usize> {
    let (e1, e2) = d.any_orthonormal_pair();
    let (sin_m, cos_m) = margin_rad.sin_cos();
    let ring: [Vec3; MARGIN_SAMPLES] = std::array::from_fn(|k| {
        let (sin_phi, cos_phi) =
            (std::f32::consts::TAU * k as f32 / MARGIN_SAMPLES as f32).sin_cos();
        d * cos_m + (e1 * cos_phi + e2 * sin_phi) * sin_m
    });
    let pad = 0.2 / cells as f32;
    let mut out = Vec::new();
    for face in 0..6 {
        // Every direction of a face lies within 54.7 degrees of its axis, so a star further
        // than 60 degrees from the axis is not within the margin of the face.
        let axis = d.to_array()[face / 2];
        if (if face.is_multiple_of(2) { axis } else { -axis }) < 0.5 {
            continue;
        }
        let (mut lo, mut hi) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
        let mut in_front = true;
        for &p in &ring {
            let Some((u, v)) = project(p, face) else {
                in_front = false;
                break;
            };
            lo = [lo[0].min(u), lo[1].min(v)];
            hi = [hi[0].max(u), hi[1].max(v)];
        }
        if !in_front
            || lo[0] - pad > 1.0
            || lo[1] - pad > 1.0
            || hi[0] + pad < -1.0
            || hi[1] + pad < -1.0
        {
            continue;
        }
        let (i0, i1) = (cell(lo[0] - pad, cells), cell(hi[0] + pad, cells));
        let (j0, j1) = (cell(lo[1] - pad, cells), cell(hi[1] + pad, cells));
        for j in j0..=j1 {
            for i in i0..=i1 {
                out.push((face * cells + j) * cells + i);
            }
        }
    }
    out
}

/// The RGB9E5 shared exponent word of `rgb` (non negative, at most 65408), red in the low bits.
pub(crate) fn rgb9e5(rgb: [f32; 3]) -> u32 {
    let max = rgb.iter().copied().fold(0.0_f32, f32::max);
    if max <= 0.0 || !max.is_finite() {
        return 0;
    }
    let floor_log2 = ((max.to_bits() >> 23) & 0xff) as i32 - 127;
    let mut exponent = (floor_log2 + 1 + RGB9E5_BIAS).clamp(0, RGB9E5_MAX_EXPONENT);
    let scale =
        |e: i32| f32::from_bits(((e - RGB9E5_BIAS - RGB9E5_MANTISSA_BITS + 127) as u32) << 23);
    let limit = (1 << RGB9E5_MANTISSA_BITS) - 1;
    if (max / scale(exponent)).round() as i32 > limit && exponent < RGB9E5_MAX_EXPONENT {
        exponent += 1;
    }
    let s = scale(exponent);
    let m = rgb.map(|c| ((c.max(0.0) / s).round() as u32).min(limit as u32));
    m[0] | (m[1] << 9) | (m[2] << 18) | ((exponent as u32) << 27)
}

/// The colour of an RGB9E5 word, as `star_light` in `night.wgsl`.
#[cfg(test)]
pub(crate) fn rgb9e5_decode(word: u32) -> [f32; 3] {
    let exponent = (word >> 27) as i32;
    let s = f32::from_bits(((exponent - RGB9E5_BIAS - RGB9E5_MANTISSA_BITS + 127) as u32) << 23);
    [word & 511, (word >> 9) & 511, (word >> 18) & 511].map(|m| m as f32 * s)
}

/// FNV-1a over the catalogue's directions and illuminances: the moon's albedo pattern follows
/// the catalogue, itself a pure function of the world seed, so the seed reaches the shader
/// without a new input. The colours are left out: `star_rgb` uses `exp_m1`, whose last bit may
/// differ between platforms, and one bit would change the whole pattern (rule 2).
fn catalogue_hash(stars: &[StarRecord]) -> u32 {
    let mut hash: u32 = 0x811c_9dc5;
    for star in stars {
        let [x, y, z] = star.direction;
        for word in [x, y, z, star.illuminance] {
            for byte in word.to_bits().to_le_bytes() {
                hash = (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193);
            }
        }
    }
    hash
}

/// The buffer words for `stars` on a grid of `cells` along a face edge with `margin_rad`, in the
/// layout of the module documentation. Stars whose direction is not finite and non zero, or
/// with no light, are left out; a bucket past [`MAX_PER_BUCKET`] keeps its brightest entries.
pub(crate) fn bucket_words(stars: &[StarRecord], cells: usize, margin_rad: f32) -> Vec<u32> {
    let buckets = 6 * cells * cells;
    let mut kept: Vec<(Vec3, [f32; 3])> = Vec::new();
    for star in stars {
        let d = Vec3::from_array(star.direction);
        let light = star.rgb.map(|c| c * star.illuminance);
        let length = d.length();
        if !length.is_finite()
            || length <= 0.0
            || !light.iter().all(|c| c.is_finite() && *c >= 0.0)
            || light.iter().all(|&c| c <= 0.0)
        {
            continue;
        }
        kept.push((d / length, light));
    }
    let brightest = kept
        .iter()
        .flat_map(|(_, light)| light.iter().copied())
        .fold(0.0_f32, f32::max);
    // A power of two that puts the brightest channel at 2^14, inside RGB9E5's top exponent.
    let shift = if brightest > 0.0 {
        14 - (((brightest.to_bits() >> 23) & 0xff) as i32 - 127)
    } else {
        0
    }
    .clamp(-126, 126);
    let to_format = f32::from_bits(((shift + 127) as u32) << 23);
    let from_format = f32::from_bits(((127 - shift) as u32) << 23);

    let mut placed: Vec<(usize, usize)> = Vec::new();
    for (index, (d, _)) in kept.iter().enumerate() {
        placed.extend(
            buckets_near(*d, cells, margin_rad)
                .into_iter()
                .map(|b| (b, index)),
        );
    }
    // Stable, so a bucket keeps the catalogue's order.
    placed.sort_by_key(|&(b, _)| b);
    let mut entries: Vec<usize> = Vec::with_capacity(placed.len());
    let mut bucket_words = vec![0u32; buckets];
    let mut at = 0;
    while at < placed.len() {
        let b = placed[at].0;
        let end = at + placed[at..].iter().take_while(|(c, _)| *c == b).count();
        let mut members: Vec<usize> = placed[at..end].iter().map(|&(_, i)| i).collect();
        if members.len() > MAX_PER_BUCKET {
            let luminance = |i: usize| {
                let [r, g, b] = kept[i].1;
                0.2126 * r + 0.7152 * g + 0.0722 * b
            };
            members.sort_by(|&a, &b| luminance(b).total_cmp(&luminance(a)));
            members.truncate(MAX_PER_BUCKET);
            members.sort_unstable();
        }
        bucket_words[b] = ((entries.len() as u32) << 8) | members.len() as u32;
        entries.extend(members);
        at = end;
    }

    let mut words = vec![0u32; 4 * HEADER_QUADS + buckets.div_ceil(4) * 4];
    words[0] = entries.len() as u32;
    words[1] = catalogue_hash(stars);
    words[2] = cells as u32;
    words[3] = margin_rad.to_bits();
    words[4] = from_format.to_bits();
    words[4 * HEADER_QUADS..4 * HEADER_QUADS + buckets].copy_from_slice(&bucket_words);
    for index in entries {
        let (d, light) = kept[index];
        words.extend([
            d.x.to_bits(),
            d.y.to_bits(),
            d.z.to_bits(),
            rgb9e5(light.map(|c| c * to_format)),
        ]);
    }
    words
}

/// Index of the first entry quad for a grid of `cells` along an edge.
#[cfg(test)]
pub(crate) fn entries_base_quad(cells: usize) -> usize {
    HEADER_QUADS + (6 * cells * cells).div_ceil(4)
}

/// The star catalogue bucketed for the GPU in the layout of the module documentation (D43),
/// ready for [`crate::Renderer::set_star_catalogue`]. Bucketing is pure CPU work with no device
/// (about 43 ms in a debug build and a few in release for the default 6,000 stars), so it belongs
/// on a worker thread (D9); the renderer only copies the result into a buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedStarCatalogue {
    words: Vec<u32>,
}

impl PreparedStarCatalogue {
    /// Buckets `stars` on six face grids of [`FACE_CELLS`] cells along an edge, each star copied
    /// into every cell within [`MARGIN_RAD`] of it. Stars whose direction is not finite and non
    /// zero, or with no light, are left out.
    pub fn new(stars: &[StarRecord]) -> Self {
        Self::on(stars, FACE_CELLS, MARGIN_RAD)
    }

    /// [`PreparedStarCatalogue::new`] on a grid of `cells` along an edge with `margin_rad`.
    pub(crate) fn on(stars: &[StarRecord], cells: usize, margin_rad: f32) -> Self {
        profiling::scope!("star buckets");
        Self {
            words: bucket_words(stars, cells, margin_rad),
        }
    }

    /// Bucket entries: about three per star with the margin copies.
    pub fn entries(&self) -> usize {
        self.words[0] as usize
    }

    /// Bytes of the GPU buffer the catalogue fills.
    pub fn bytes(&self) -> usize {
        self.words.len() * size_of::<u32>()
    }
}

/// The star buckets on the GPU.
pub(crate) struct StarBuffer {
    buffer: wgpu::Buffer,
    /// Changes whenever the buffer is replaced, so the lighting rebuilds its bind group.
    generation: u64,
}

impl StarBuffer {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        Self {
            // Zeros: a header announcing no entries, which `night.wgsl` reads as an empty sky.
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("star buckets (empty)"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            generation: NEXT_GENERATION.fetch_add(1, Ordering::Relaxed),
        }
    }

    /// Buckets `stars` on the calling thread and uploads them, replacing the previous catalogue
    /// (the tests' path; the game prepares the catalogue on its startup thread).
    #[cfg(test)]
    pub(crate) fn set_catalogue(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        stars: &[StarRecord],
    ) {
        self.set_catalogue_on(device, queue, stars, FACE_CELLS, MARGIN_RAD);
    }

    /// [`StarBuffer::set_catalogue`] on a grid of `cells` along an edge with `margin_rad`.
    #[cfg(test)]
    pub(crate) fn set_catalogue_on(
        &mut self,
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        stars: &[StarRecord],
        cells: usize,
        margin_rad: f32,
    ) {
        self.set_prepared(device, &PreparedStarCatalogue::on(stars, cells, margin_rad));
    }

    /// Bytes of the buffer, the 16 byte stub until a catalogue arrives (D46).
    pub(crate) fn bytes(&self) -> usize {
        self.buffer.size() as usize
    }

    /// Copies a prepared catalogue into a new buffer, replacing the previous one.
    pub(crate) fn set_prepared(
        &mut self,
        device: &wgpu::Device,
        catalogue: &PreparedStarCatalogue,
    ) {
        profiling::scope!("star upload");
        self.buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("star buckets"),
            contents: bytemuck::cast_slice(&catalogue.words),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        self.generation = NEXT_GENERATION.fetch_add(1, Ordering::Relaxed);
        tracing::debug!(
            entries = catalogue.entries(),
            bytes = catalogue.bytes(),
            "star catalogue uploaded"
        );
    }

    pub(crate) fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }
}

#[cfg(test)]
pub(crate) mod tests;
