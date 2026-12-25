//! The pattern of the cloud layer (D60): a tiling volume of gradient noise the lighting samples
//! where rays cross the layer, and the table that turns a cloud cover into the noise value over
//! which there is cloud. A volume rather than a map of the sphere, so the clouds have no poles and
//! no seams. Only how the sky is drawn follows from it, never the world.

use std::sync::OnceLock;

/// Texels along each axis of the pattern.
const SIZE: usize = 64;
/// Lattice cells along each axis of the pattern's two octaves.
const CELLS: [usize; 2] = [8, 16];
/// How often each octave of the clouds repeats the pattern per base period, and its weight;
/// `CLOUD_OCTAVES` in `air.wgsl` holds the same values. Integers, so coordinates wrapped to one
/// period stay exact.
const OCTAVES: [(f64, f64); 4] = [(1.0, 0.32), (7.0, 0.42), (37.0, 0.18), (151.0, 0.08)];
/// Noise range over which a cloud's edge turns opaque, `CLOUD_EDGE` in `air.wgsl`.
const EDGE: f64 = 0.05;
/// Bounds of the pattern's values, by which the shader skips the small octaves; `CLOUD_RANGE` in
/// `air.wgsl`.
#[cfg(test)]
const RANGE: [f64; 2] = [0.06, 0.92];
/// Covers from which the threshold moves on past the table, so that no hole is left at 1 and no
/// wisp at 0.
const CLOSING: f64 = 0.85;
/// Points the table is measured on.
const TABLE_POINTS: usize = 1 << 15;
const TABLE: usize = 64;

pub(crate) struct CloudPattern {
    /// Mip levels from [`SIZE`] texels down to 1, x fastest.
    mips: Vec<Vec<u8>>,
    /// Noise value exceeded by a share `i / TABLE` of the sky.
    exceeded: [f32; TABLE + 1],
}

fn hash(x: usize, y: usize, z: usize, salt: u64) -> u64 {
    let mut h = (x as u64) | (y as u64) << 20 | (z as u64) << 40;
    h = (h ^ salt).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// Perlin's improved gradient noise with period `cells` at `p` in cells, about -1 to 1.
fn gradient_noise(p: [f32; 3], cells: usize, salt: u64) -> f32 {
    let base = p.map(|v| v.floor());
    let f = [p[0] - base[0], p[1] - base[1], p[2] - base[2]];
    let fade = f.map(|t| t * t * t * (t * (t * 6.0 - 15.0) + 10.0));
    let mut sum = 0.0;
    for corner in 0..8usize {
        let o = [corner & 1, corner >> 1 & 1, corner >> 2];
        let c: [usize; 3] = std::array::from_fn(|i| (base[i] as usize + o[i]) % cells);
        let d: [f32; 3] = std::array::from_fn(|i| f[i] - o[i] as f32);
        // The twelve edge directions of a cube.
        let g = hash(c[0], c[1], c[2], salt) % 12;
        let (a, b) = match g / 4 {
            0 => (d[0], d[1]),
            1 => (d[0], d[2]),
            _ => (d[1], d[2]),
        };
        let dot = if g & 1 == 0 { a } else { -a } + if g & 2 == 0 { b } else { -b };
        let w: f32 = (0..3)
            .map(|i| if o[i] == 1 { fade[i] } else { 1.0 - fade[i] })
            .product();
        sum += w * dot;
    }
    sum
}

impl CloudPattern {
    /// The pattern, made on first use.
    pub(crate) fn get() -> &'static Self {
        static PATTERN: OnceLock<CloudPattern> = OnceLock::new();
        PATTERN.get_or_init(Self::new)
    }

    /// Starts making the pattern on a thread of its own, while the renderer waits for its device.
    pub(crate) fn warm() {
        let made = std::thread::Builder::new()
            .name("vx-clouds".into())
            .spawn(|| {
                let start = std::time::Instant::now();
                Self::get();
                tracing::info!("cloud pattern made in {:.1?}", start.elapsed());
            });
        if let Err(e) = made {
            tracing::warn!("the cloud pattern is made on first use: {e}");
        }
    }

    fn new() -> Self {
        let mut texels = Vec::with_capacity(SIZE * SIZE * SIZE);
        for i in 0..SIZE * SIZE * SIZE {
            let at = [i % SIZE, i / SIZE % SIZE, i / (SIZE * SIZE)];
            let octave = |k: usize| {
                let p = at.map(|v| (v as f32 + 0.5) * CELLS[k] as f32 / SIZE as f32);
                gradient_noise(p, CELLS[k], k as u64)
            };
            let n = 0.5 + 0.5 * (0.75 * octave(0) + 0.35 * octave(1));
            texels.push((n.clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        let mut mips = vec![texels];
        let mut size = SIZE;
        while size > 1 {
            let last = &mips[mips.len() - 1];
            let half = size / 2;
            let mut next = Vec::with_capacity(half * half * half);
            for i in 0..half * half * half {
                let at = [i % half * 2, i / half % half * 2, i / (half * half) * 2];
                let sum: u32 = (0..8)
                    .map(|c| {
                        let (x, y, z) = (at[0] + (c & 1), at[1] + (c >> 1 & 1), at[2] + (c >> 2));
                        u32::from(last[x + size * (y + size * z)])
                    })
                    .sum();
                next.push((sum as f32 / 8.0).round() as u8);
            }
            mips.push(next);
            size = half;
        }
        let mut pattern = Self {
            mips,
            exceeded: [0.0; TABLE + 1],
        };
        // A Weyl sequence in three dimensions fills the period evenly.
        let g = 1.220_744_084_605_76_f64;
        let mut values: Vec<f32> = (0..TABLE_POINTS)
            .map(|i| {
                let i = i as f64 + 0.5;
                pattern.sample([i / g % 1.0, i / (g * g) % 1.0, i / (g * g * g) % 1.0]) as f32
            })
            .collect();
        values.sort_by(|a, b| b.total_cmp(a));
        pattern.exceeded =
            std::array::from_fn(|i| values[(i * TABLE_POINTS / TABLE).min(TABLE_POINTS - 1)]);
        pattern
    }

    /// The clouds' noise at `p` in base periods, as `cloud_layer` in `air.wgsl` samples it.
    fn sample(&self, p: [f64; 3]) -> f64 {
        OCTAVES
            .iter()
            .map(|(frequency, weight)| {
                let q = p.map(|v| (v * frequency).rem_euclid(1.0) * SIZE as f64 - 0.5);
                let base = q.map(f64::floor);
                (0..8)
                    .map(|corner| {
                        let o = [corner & 1, corner >> 1 & 1, corner >> 2];
                        let at: [usize; 3] = std::array::from_fn(|i| {
                            (base[i] as i64 + o[i]).rem_euclid(SIZE as i64) as usize
                        });
                        let w: f64 = (0..3)
                            .map(|i| {
                                let f = q[i] - base[i];
                                if o[i] == 1 { f } else { 1.0 - f }
                            })
                            .product();
                        w * f64::from(self.mips[0][at[0] + SIZE * (at[1] + SIZE * at[2])])
                    })
                    .sum::<f64>()
                    * weight
                    / 255.0
            })
            .sum()
    }

    /// The noise value at which the edge of the clouds begins for them to cover the share `cover`
    /// of the sky. Falls steadily with the cover.
    pub(crate) fn threshold(&self, cover: f64) -> f64 {
        let cover = cover.clamp(0.0, 1.0);
        let x = cover * TABLE as f64;
        let i = (x as usize).min(TABLE - 1);
        let (a, b) = (f64::from(self.exceeded[i]), f64::from(self.exceeded[i + 1]));
        let closing = ((cover - CLOSING) / (1.0 - CLOSING)).max(0.0);
        let clearing = ((1.0 - CLOSING - cover) / (1.0 - CLOSING)).max(0.0);
        a + (b - a) * (x - i as f64) - 0.5 * EDGE - EDGE * closing + EDGE * clearing
    }

    /// Uploads the pattern.
    pub(crate) fn texture(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
        let extent = |size: usize| wgpu::Extent3d {
            width: size as u32,
            height: size as u32,
            depth_or_array_layers: size as u32,
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cloud pattern"),
            size: extent(SIZE),
            mip_level_count: self.mips.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (level, texels) in self.mips.iter().enumerate() {
            let size = SIZE >> level;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: level as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                texels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size as u32),
                    rows_per_image: Some(size as u32),
                },
                extent(size),
            );
        }
        texture.create_view(&wgpu::TextureViewDescriptor::default())
    }
}

/// The repeating trilinear sampler of the pattern.
pub(crate) fn sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("cloud pattern"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        address_mode_w: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The clouds cover the share of the sky asked for, from none at 0 to no hole at 1.
    #[test]
    fn the_threshold_gives_the_cover() {
        let pattern = CloudPattern::get();
        let g = 1.220_744_084_605_76_f64;
        let values: Vec<f64> = (0..20_000)
            .map(|i| {
                let i = f64::from(i) + 0.25;
                pattern.sample([i / g % 1.0, i / (g * g) % 1.0, i / (g * g * g) % 1.0])
            })
            .collect();
        let mut last = f64::INFINITY;
        for i in 0..=20 {
            let cover = f64::from(i) / 20.0;
            let from = pattern.threshold(cover);
            assert!(from < last, "{from} at {cover}");
            last = from;
            let got = values
                .iter()
                .map(|n| ((n - from) / EDGE).clamp(0.0, 1.0))
                .sum::<f64>()
                / values.len() as f64;
            assert!((got - cover).abs() < 0.06, "{got} for {cover}");
        }
        assert!(values.iter().all(|n| *n < pattern.threshold(0.0)));
        let whole = pattern.threshold(1.0) + EDGE;
        let open = values.iter().filter(|n| **n < whole).count();
        assert!(open * 1000 < values.len(), "{open} holes in a full deck");
    }

    #[test]
    fn the_shader_samples_the_same_octaves() {
        let source = crate::air::AIR_WGSL;
        let list = |f: fn(&(f64, f64)) -> f64| {
            let values: Vec<String> = OCTAVES.iter().map(|o| format!("{:?}", f(o))).collect();
            values.join(", ")
        };
        for line in [
            format!("CLOUD_PERIODS: vec4<f32> = vec4<f32>({});", list(|o| o.0)),
            format!("CLOUD_WEIGHTS: vec4<f32> = vec4<f32>({});", list(|o| o.1)),
            format!("CLOUD_EDGE: f32 = {EDGE:?};"),
            format!("CLOUD_TEXELS: f32 = {SIZE}.0;"),
            format!(
                "CLOUD_RANGE: vec2<f32> = vec2<f32>({:?}, {:?});",
                RANGE[0], RANGE[1]
            ),
        ] {
            assert!(source.contains(&line), "{line}");
        }
        let texels = &CloudPattern::get().mips[0];
        for (share, value) in [texels.iter().min(), texels.iter().max()].iter().zip(RANGE) {
            let got = f64::from(*share.expect("texels")) / 255.0;
            assert!((got - value).abs() < 0.02, "{got} for {value}");
        }
        assert!((OCTAVES.iter().map(|o| o.1).sum::<f64>() - 1.0).abs() < 1.0e-12);
    }
}
