//! The shape noise of the planet's height (D21, D32): seeded fBm of the unit direction scaled by
//! the radius, shaped like the M1 heightfield, which the sampler scales by the atlas roughness
//! and adds to the atlas elevation, plus the 3D detail noise.
//!
//! The fractal is summed here octave by octave (one noise evaluation per octave, each with its own
//! seed) and normalised by the amplitude sum of all octaves, so dropping the short octaves at a
//! coarse level removes them and changes nothing else (the noise crate's own fBm renormalises when
//! the octave count changes).
//!
//! The height octaves use OpenSimplex2S, the smooth variant, and the detail noise the fast
//! OpenSimplex2 (the M1 kernel), both through the vendored four lane kernels in `crate::simplex`,
//! bit identical to fastnoise-lite's. The fast OpenSimplex2 3D kernel of fastnoise-lite 1.1.1
//! adds only one of two equally distant second lattice points where two offsets tie, so it jumps
//! by up to 0.5 % of its amplitude across the tie planes (measured by
//! `noise_kernels_are_continuous_where_offsets_tie`). Its rotation is symmetric in x, y and z, so
//! six of the twelve cube edges (where two components are equal) lie inside such planes at every
//! octave: about 0.5 m steps of the default height along those edges. OpenSimplex2S is continuous
//! there. The detail noise keeps the fast kernel (its steps are about 1.5 cm at the default 3 m
//! amplitude).

use glam::DVec3;
use vx_core::TerrainParams;

use crate::seed::{STREAM_DETAIL, STREAM_HEIGHT, STREAM_PATCH, derive_seed};
use crate::simplex::{LANES, open_simplex_2_3d, open_simplex_2s_3d};

/// Lacunarity and gain of the height fractal (as M1), set here so a change of the noise crate's
/// defaults cannot change a world (D5).
pub(crate) const LACUNARITY: f64 = 2.0;
pub(crate) const GAIN: f64 = 0.5;

/// Weight `w` of the signed square term in the shaping `(1 - w) n + w n |n|` (as M1): lowlands
/// flatten towards the base height while hills keep the full amplitude.
pub(crate) const HILL_SHARPNESS: f64 = 0.5;

/// Gain of the patch noise before it is clamped to `+-1`. The raw kernel rarely exceeds 0.9 and
/// reaches 0.65 on about 3 % of the surface, so the patch thresholds (0.65 to 1.075) would leave
/// almost no patches; the gain brings the covered share near `patch_share` (D49).
pub(crate) const PATCH_GAIN: f64 = 2.0;

/// Most octaves [`TerrainParams::OCTAVES_RANGE`] allows.
const MAX_OCTAVES: usize = 12;

pub(crate) struct HeightNoise {
    octaves: Vec<Octave>,
    inv_amplitude_sum: f64,
    base_height_m: f64,
    amplitude_m: f64,
    detail_seed: i32,
    inv_detail_wavelength: f64,
    detail_wavelength_m: f64,
    detail_amplitude_m: f64,
    patch_seed: i32,
    inv_patch_wavelength: f64,
}

struct Octave {
    seed: i32,
    amplitude: f64,
    /// Noise coordinate per unit of direction: radius over the octave's wavelength.
    scale: f64,
    wavelength_m: f64,
}

impl HeightNoise {
    pub(crate) fn new(seed: u64, terrain: &TerrainParams, radius_m: f64) -> Self {
        let height_seed = derive_seed(seed, STREAM_HEIGHT);
        let count = (terrain.octaves as usize).min(MAX_OCTAVES);
        let mut octaves = Vec::with_capacity(count);
        let mut amplitude = 1.0;
        let mut frequency = 1.0;
        let mut amplitude_sum = 0.0;
        for k in 0..count {
            octaves.push(Octave {
                // `derive_seed` stays below 2^30, so adding the octave index cannot overflow.
                seed: height_seed + k as i32,
                amplitude,
                scale: radius_m / terrain.wavelength_m * frequency,
                wavelength_m: terrain.wavelength_m / frequency,
            });
            amplitude_sum += amplitude;
            amplitude *= GAIN;
            frequency *= LACUNARITY;
        }
        Self {
            octaves,
            inv_amplitude_sum: if amplitude_sum > 0.0 {
                1.0 / amplitude_sum
            } else {
                0.0
            },
            base_height_m: 0.0,
            amplitude_m: terrain.relief_noise_m,
            detail_seed: derive_seed(seed, STREAM_DETAIL),
            inv_detail_wavelength: 1.0 / terrain.detail_wavelength_m,
            detail_wavelength_m: terrain.detail_wavelength_m,
            detail_amplitude_m: terrain.detail_amplitude_m,
            patch_seed: derive_seed(seed, STREAM_PATCH),
            inv_patch_wavelength: 1.0 / terrain.patch_wavelength_m,
        }
    }

    pub(crate) fn octave_count(&self) -> usize {
        self.octaves.len()
    }

    /// Octaves whose wavelength is at least `min_wavelength_m`: a prefix, since wavelengths
    /// shrink with the octave index.
    pub(crate) fn octaves_at_least(&self, min_wavelength_m: f64) -> usize {
        self.octaves
            .iter()
            .take_while(|o| o.wavelength_m >= min_wavelength_m)
            .count()
    }

    /// Height in metres an octave of wavelength under `spacing_m` times `samples_per_wavelength`
    /// can move, weighted by `weight(wavelength / spacing)`: the octave's share of the normalised
    /// sum times the amplitude and the hill shaping's largest slope (`1 + HILL_SHARPNESS`).
    pub(crate) fn weighted_octave_height_m(
        &self,
        spacing_m: f64,
        weight: impl Fn(f64) -> f64,
    ) -> f64 {
        let share: f64 = self
            .octaves
            .iter()
            .map(|o| o.amplitude * weight(o.wavelength_m / spacing_m))
            .sum();
        share * self.inv_amplitude_sum * self.amplitude_m * (1.0 + HILL_SHARPNESS)
    }

    /// Height above the mean radius along the unit direction `dir`, from the first `octaves`
    /// octaves. Always within `base_height_m +- amplitude_m`. The same bits as the lane of
    /// [`HeightNoise::height_lanes`] holding `dir`.
    #[inline]
    pub(crate) fn height(&self, dir: DVec3, octaves: usize) -> f64 {
        self.height_lanes([dir; LANES], octaves)[0]
    }

    /// [`HeightNoise::height`] at `LANES` unit directions at once: the per lane arithmetic is
    /// the same, in the same order, so the result of a lane does not depend on the others.
    #[inline]
    pub(crate) fn height_lanes(&self, dirs: [DVec3; LANES], octaves: usize) -> [f64; LANES] {
        let mut sum = [0.0f64; LANES];
        for o in &self.octaves[..octaves] {
            let n = open_simplex_2s_3d(
                o.seed,
                dirs.map(|d| d.x * o.scale),
                dirs.map(|d| d.y * o.scale),
                dirs.map(|d| d.z * o.scale),
            );
            for l in 0..LANES {
                sum[l] += o.amplitude * f64::from(n[l]);
            }
        }
        sum.map(|sum| {
            let n = sum * self.inv_amplitude_sum;
            let shaped = (1.0 - HILL_SHARPNESS) * n + HILL_SHARPNESS * n * n.abs();
            self.base_height_m + self.amplitude_m * shaped.clamp(-1.0, 1.0)
        })
    }

    pub(crate) fn detail_amplitude_m(&self) -> f64 {
        self.detail_amplitude_m
    }

    pub(crate) fn detail_wavelength_m(&self) -> f64 {
        self.detail_wavelength_m
    }

    /// The M1 detail noise at `p` (body fixed metres), within `+-detail_amplitude_m`. The same
    /// bits as the lane of [`HeightNoise::detail_lanes`] holding `p`.
    #[inline]
    pub(crate) fn detail(&self, p: DVec3) -> f64 {
        self.detail_lanes([p; LANES])[0]
    }

    /// The surface patch noise at `p` (body fixed metres), within `+-1` (D49): the fast
    /// OpenSimplex2 kernel at `p` over the patch wavelength with its own seed, times
    /// [`PATCH_GAIN`] and clamped. A pure function
    /// of `p`, so a fill and a single sample agree bit for bit.
    #[inline]
    pub(crate) fn patch(&self, p: DVec3) -> f64 {
        let k = self.inv_patch_wavelength;
        let n = open_simplex_2_3d(
            self.patch_seed,
            [p.x * k; LANES],
            [p.y * k; LANES],
            [p.z * k; LANES],
        );
        (PATCH_GAIN * f64::from(n[0])).clamp(-1.0, 1.0)
    }

    /// [`HeightNoise::detail`] at `LANES` positions at once.
    #[inline]
    pub(crate) fn detail_lanes(&self, ps: [DVec3; LANES]) -> [f64; LANES] {
        let n = open_simplex_2_3d(
            self.detail_seed,
            ps.map(|p| p.x * self.inv_detail_wavelength),
            ps.map(|p| p.y * self.inv_detail_wavelength),
            ps.map(|p| p.z * self.inv_detail_wavelength),
        );
        n.map(|n| self.detail_amplitude_m * f64::from(n).clamp(-1.0, 1.0))
    }
}

#[cfg(test)]
mod tests {
    use fastnoise_lite::{FastNoiseLite, FractalType, NoiseType};
    use glam::DVec3;
    use vx_core::PlanetParams;

    use super::*;
    use crate::seed::splitmix64;

    fn single_noise(noise_type: NoiseType, seed: i32) -> FastNoiseLite {
        let mut noise = FastNoiseLite::with_seed(seed);
        noise.set_noise_type(Some(noise_type));
        noise.set_frequency(Some(1.0));
        noise.set_fractal_type(Some(FractalType::None));
        noise
    }

    /// Largest change of the noise between points on the plane `y = z` (two equal components,
    /// as on six cube edges) and points 1e-9 off it.
    fn tie_plane_jump(noise_type: NoiseType) -> f32 {
        let noise = single_noise(noise_type, 1234);
        let mut worst = 0.0f32;
        for k in 0..100_000 {
            let t = f64::from(k) * 0.00731;
            let p = DVec3::new(t * 0.37 + 0.1, t, t);
            let a = noise.get_noise_3d(p.x, p.y, p.z);
            let b = noise.get_noise_3d(p.x, p.y + 1e-9, p.z - 1e-9);
            worst = worst.max((a - b).abs());
        }
        worst
    }

    #[test]
    fn noise_kernels_are_continuous_where_offsets_tie() {
        let fast = tie_plane_jump(NoiseType::OpenSimplex2);
        let smooth = tie_plane_jump(NoiseType::OpenSimplex2S);
        println!("tie plane jump: OpenSimplex2 {fast:e}, OpenSimplex2S {smooth:e}");
        assert!(
            fast > 1e-3,
            "the fast kernel's jump is the reason for OpenSimplex2S: {fast}"
        );
        assert!(smooth < 1e-5, "{smooth}");
    }

    /// The detail noise through the vendored lanes equals fastnoise-lite's OpenSimplex2 bit for
    /// bit at positions of the default planet.
    #[test]
    fn detail_matches_the_crate() {
        let params = PlanetParams::default();
        let noise = HeightNoise::new(1, &params.terrain, params.radius_m());
        let kernel = single_noise(NoiseType::OpenSimplex2, noise.detail_seed);
        for k in 0..100_000u64 {
            let a = splitmix64(k);
            let b = splitmix64(a);
            let c = splitmix64(b);
            let unit = |h: u64| (h >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
            let p = DVec3::new(unit(a), unit(b), unit(c)) * params.radius_m();
            let n = kernel.get_noise_3d(
                p.x * noise.inv_detail_wavelength,
                p.y * noise.inv_detail_wavelength,
                p.z * noise.inv_detail_wavelength,
            );
            let expected = noise.detail_amplitude_m * f64::from(n).clamp(-1.0, 1.0);
            assert_eq!(noise.detail(p).to_bits(), expected.to_bits(), "{p}");
        }
    }

    /// The height through the vendored lanes equals the octave sum through fastnoise-lite's own
    /// OpenSimplex2S, bit for bit, at the design defaults and at both ends of the octave range.
    #[test]
    fn height_matches_the_crate_octave_sum() {
        for (seed, octaves) in [
            (1u64, PlanetParams::default().terrain.octaves),
            (99, *TerrainParams::OCTAVES_RANGE.end()),
            (7, *TerrainParams::OCTAVES_RANGE.start()),
        ] {
            let mut params = PlanetParams::default();
            params.terrain.octaves = octaves;
            let noise = HeightNoise::new(seed, &params.terrain, params.radius_m());
            let kernels: Vec<FastNoiseLite> = noise
                .octaves
                .iter()
                .map(|o| single_noise(NoiseType::OpenSimplex2S, o.seed))
                .collect();
            for k in 0..20_000u64 {
                let a = splitmix64(k ^ (seed << 32));
                let b = splitmix64(a);
                let c = splitmix64(b);
                let unit = |h: u64| (h >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
                let dir = DVec3::new(unit(a), unit(b), unit(c)).normalize();
                for count in [noise.octave_count(), 1, noise.octave_count() / 2] {
                    let mut sum = 0.0;
                    for (o, kernel) in noise.octaves[..count].iter().zip(&kernels) {
                        let n =
                            kernel.get_noise_3d(dir.x * o.scale, dir.y * o.scale, dir.z * o.scale);
                        sum += o.amplitude * f64::from(n);
                    }
                    let n = sum * noise.inv_amplitude_sum;
                    let shaped = (1.0 - HILL_SHARPNESS) * n + HILL_SHARPNESS * n * n.abs();
                    let expected =
                        noise.base_height_m + noise.amplitude_m * shaped.clamp(-1.0, 1.0);
                    assert_eq!(
                        noise.height(dir, count).to_bits(),
                        expected.to_bits(),
                        "seed {seed}, {count} octaves, {dir}"
                    );
                }
            }
        }
    }
}
