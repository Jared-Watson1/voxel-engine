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

use crate::seed::{STREAM_DETAIL, STREAM_HEIGHT, STREAM_PATCH, STREAM_WARP, derive_seed};
use crate::simplex::{LANES, open_simplex_2_3d, open_simplex_2s_3d, open_simplex_2s_3d_grad};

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

/// Gain of the ridged multifractal's weight chain (Musgrave): the weight of octave `k + 1` is
/// `clamp(RIDGE_GAIN * r_k * w_k, 0, 1)`. Twice the amplitude gain's inverse keeps `a_k * G^k`
/// constant, which the slope bound relies on.
pub(crate) const RIDGE_GAIN: f64 = 2.0;

/// Benches of the terrace transform: the unit range of the smooth shape is cut into this many
/// steps. Six steps of the 500 m default relief are about 170 m benches, tall enough to read as
/// strata on a mesa from the ground and few enough that a plateau shows two or three of them.
pub(crate) const TERRACE_STEPS: f64 = 6.0;

/// Share of a step the riser takes (a smoothstep), the rest is flat bench. A quarter step riser
/// put the merged level gap at the defaults over the two voxel slab skip (2.05 voxels at level 6
/// beside a river) and drew the benches as sharp contour rings; half a step halves the terrace
/// slope bound and softens the risers.
pub(crate) const TERRACE_RISER: f64 = 0.5;

/// Largest slope of the smooth shape `(1 - w) n + w n |n|` with respect to the octave sum `n`.
pub(crate) const SMOOTH_SLOPE: f64 = 1.0 + HILL_SHARPNESS;

/// Largest slope of the terrace transform with respect to the octave sum `n`: the riser is a
/// smoothstep over `TERRACE_RISER` of a step that rises one step, so its output slope against the
/// smooth shape is `1.5 / TERRACE_RISER` (3 at the half step riser), times the smooth shape's
/// own slope.
pub(crate) const TERRACE_SLOPE: f64 = SMOOTH_SLOPE * 1.5 / TERRACE_RISER;

/// Largest slope of the ridged transform (`2 s - 1`) with respect to the octave sum `n`, in the
/// same unit as [`SMOOTH_SLOPE`]: moving octave `j`'s noise by `d` moves the output by at most
/// `RIDGE_SLOPE * a_j / sum(a) * d`. With `r = (1 - |n|)^2`, `|r'| = 2 sqrt(r)`. The direct term
/// `a_j w_j r_j'` is at most `2 sqrt(r_j)`. The coupling through the weight chain moves
/// `w_{j+1}` by `G r_j' w_j` and each later weight by a factor `G r_i`, and since `G` times the
/// amplitude gain is 1, octave `k > j` adds at most `2 sqrt(r_j) w_j prod_{i=j+1..k} r_i` provided
/// no weight on the way has clamped at 1, which needs `G^(k-j) r_j prod < 1`, so a small
/// `sqrt(r_j) = s` allows about `2 log2(1 / s)` later octaves. Maximising
/// `2 s (1 + K)` with `s = 2^(-K/2)` over the octave count `K` gives 3 (at `K = 2`); doubled by
/// `2 s - 1`, the slope is 6. `slopes_stay_under_the_bounds` searches for a counterexample.
pub(crate) const RIDGE_SLOPE: f64 = 6.0;

/// Largest change of the ridged transform per unit of an octave's share of the amplitude sum
/// when the octave is dropped: the octave's term is `a_k w_k r_k` with `w_k r_k <= 1`, doubled by
/// `2 s - 1`.
pub(crate) const RIDGE_DROPPED_SLOPE: f64 = 2.0;

/// Bound on the warp's stretch of the sampling direction per unit of noise coordinate: the offset
/// is one OpenSimplex2S value (gradient magnitude under 5.2, measured by
/// `warp_gradient_stays_under_the_bound`) along a unit tangent, so the Jacobian norm is under
/// 5.2 plus a term of order `warp_m / radius_m`. The warp moves the sampling direction of octave
/// `k` by `warp_m / radius_m` times the noise, whose gradient in direction units is the noise
/// coordinate scale (`radius_m / wavelength_m`) times this.
pub(crate) const NOISE_GRADIENT: f64 = 6.0;

/// Axis of the warp's shear, a unit vector (0.267261, 0.534522, 0.801784) off the cube's axes
/// and edges so the places where the warp vanishes (the axis' two ends) lie inside cube faces.
const WARP_AXIS: DVec3 = DVec3::new(
    0.267_261_241_912_424_4,
    0.534_522_483_824_848_8,
    0.801_783_725_737_273_2,
);

/// Most octaves [`TerrainParams::OCTAVES_RANGE`] allows.
const MAX_OCTAVES: usize = 12;

/// Most shape octaves that steer the erosion filter (D54): each costs the gradient kernel's
/// extra (about 115 ns per lane group, 2.2 times the value kernel).
pub(crate) const MAX_GUIDE_OCTAVES: usize = 3;

/// Half width, in octave noise units, of the smoothed sign that differentiates the ridged
/// transform's `|n|` for the filter's steering: the steering stays continuous across a ridged
/// crest instead of flipping there (D54).
const RIDGE_CREST_WIDTH: f64 = 0.1;

/// The erosion filter's steering inputs from the shape noise's first octaves (D54), per lane.
/// Both read only those octaves, so a level that keeps them sees the same values.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ShapeGuide {
    /// Gradient of the shaped value (-1 to 1 units) with respect to the unit direction: the
    /// shapes of D48 differentiated over the guide octaves with the blend and the ridged weight
    /// chain held, `|n|` through a smoothed sign; the warp's own stretch is left out.
    pub(crate) gradient: [DVec3; LANES],
    /// The shaped value of the guide octaves alone (normalised by their amplitude sum), -1 to 1:
    /// high on the coarse noise's hills and ridges, low in its hollows.
    pub(crate) coarse: [f64; LANES],
}

/// `sign(n)` smoothed over [`RIDGE_CREST_WIDTH`] (a cubic through 0 with zero slope at the ends).
#[inline(always)]
fn smooth_sign(n: f64) -> f64 {
    let u = (n / RIDGE_CREST_WIDTH).clamp(-1.0, 1.0);
    u * (1.5 - 0.5 * u * u)
}

/// Blend of the three shapes of one node (D48): `smooth + ridge + terrace` is 1, each within 0 to 1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ShapeWeights {
    pub(crate) smooth: f64,
    pub(crate) ridge: f64,
    pub(crate) terrace: f64,
}

impl ShapeWeights {
    /// The smooth hill shaped fractal alone (the M1 to M4 shape).
    pub(crate) const SMOOTH: Self = Self {
        smooth: 1.0,
        ridge: 0.0,
        terrace: 0.0,
    };

    /// Weights from the ridged and terraced shares; the smooth share is the rest. The shares
    /// must be within 0 to 1 and sum to at most 1.
    #[inline(always)]
    pub(crate) fn new(ridge: f64, terrace: f64) -> Self {
        debug_assert!(
            (0.0..=1.0).contains(&ridge)
                && (0.0..=1.0).contains(&terrace)
                && ridge + terrace <= 1.0 + 1e-12,
            "shape weights {ridge} {terrace}"
        );
        Self {
            smooth: (1.0 - ridge - terrace).max(0.0),
            ridge,
            terrace,
        }
    }
}

/// The smooth hill shaped fractal of the octave sum `n` (as M1), within -1 to 1 for `|n| <= 1`.
#[inline(always)]
pub(crate) fn smooth_shape(n: f64) -> f64 {
    ((1.0 - HILL_SHARPNESS) * n + HILL_SHARPNESS * n * n.abs()).clamp(-1.0, 1.0)
}

/// The terraced version of a smooth shape value `v` in -1 to 1: the unit range is cut into
/// [`TERRACE_STEPS`] benches joined by smoothstep risers, continuous and monotonic, within -1 to 1.
#[inline(always)]
pub(crate) fn terrace_shape(v: f64) -> f64 {
    let x = (v.clamp(-1.0, 1.0) + 1.0) * 0.5 * TERRACE_STEPS;
    let step = x.floor();
    let t = ((x - step - (1.0 - TERRACE_RISER)) / TERRACE_RISER).clamp(0.0, 1.0);
    let riser = t * t * (3.0 - 2.0 * t);
    ((step + riser) * (2.0 / TERRACE_STEPS) - 1.0).clamp(-1.0, 1.0)
}

/// The ridged multifractal of per octave noise values `n` with amplitudes `amplitudes`, normalised
/// by `inv_amplitude_sum` (the sum over all octaves, so dropped octaves just vanish), within
/// -1 to 1 (Musgrave: ridges where a noise crosses zero, valleys smooth because the weight of
/// each octave follows the previous octave's ridge height).
#[inline(always)]
pub(crate) fn ridged_shape(
    values: impl Iterator<Item = (f64, f64)>,
    inv_amplitude_sum: f64,
) -> f64 {
    let mut weight = 1.0f64;
    let mut sum = 0.0;
    for (amplitude, n) in values {
        let q = 1.0 - n.abs().min(1.0);
        let r = q * q;
        sum += amplitude * weight * r;
        weight = (r * weight * RIDGE_GAIN).clamp(0.0, 1.0);
    }
    (2.0 * sum * inv_amplitude_sum - 1.0).clamp(-1.0, 1.0)
}

pub(crate) struct HeightNoise {
    octaves: Vec<Octave>,
    inv_amplitude_sum: f64,
    ridge_share: f64,
    terrace_share: f64,
    warp_seed: i32,
    /// `warp_m / radius_m`: the direction offset per unit of warp noise; 0 turns the warp off.
    warp_fraction: f64,
    warp_m: f64,
    wavelength_m: f64,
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
            ridge_share: terrain.ridge_share,
            terrace_share: terrain.terrace_share,
            warp_seed: derive_seed(seed, STREAM_WARP),
            warp_fraction: terrain.warp_m / radius_m,
            warp_m: terrain.warp_m,
            wavelength_m: terrain.wavelength_m,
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

    /// Largest slope of the shaped value with respect to one octave's noise (in units of the
    /// octave's share of the amplitude sum), over every blend the atlas can select (D48): the
    /// weights are convex with `ridge <= ridge_share`, `terrace <= terrace_share` and
    /// `ridge + terrace <= max(ridge_share, terrace_share)` (the weight formulas of `atlas_base`),
    /// so the bound fills the steepest transform first. `ridge_slope` is the ridged transform's
    /// slope for the case asked.
    fn blend_slope(&self, ridge_slope: f64) -> f64 {
        let cap = self.ridge_share.max(self.terrace_share);
        let (first, second) = if TERRACE_SLOPE >= ridge_slope {
            (
                (self.terrace_share, TERRACE_SLOPE),
                (self.ridge_share, ridge_slope),
            )
        } else {
            (
                (self.ridge_share, ridge_slope),
                (self.terrace_share, TERRACE_SLOPE),
            )
        };
        let a = first.0.min(cap);
        let b = second.0.min(cap - a);
        a * first.1 + b * second.1 + (1.0 - a - b) * SMOOTH_SLOPE
    }

    /// Height in metres an octave of wavelength under `spacing_m` times `samples_per_wavelength`
    /// can move, weighted by `weight(wavelength / spacing)`: the octave's share of the normalised
    /// sum times the amplitude and the largest slope of the shaping, of two kinds. An octave
    /// under two spacings long (the coarse level drops it) changes the height by what the octave
    /// contributes: for the ridged shape `2 a_k w_k r_k / sum(a)`, at most [`RIDGE_DROPPED_SLOPE`]
    /// times its share, whatever the weight chain does; the warp does not matter either. A kept
    /// octave matters through the interpolation error of its sampled shape, which scales with the
    /// full slopes ([`RIDGE_SLOPE`], and for octaves after the first the warp's stretch of
    /// `1 + warp_m / wavelength_m * NOISE_GRADIENT`).
    pub(crate) fn weighted_octave_height_m(
        &self,
        spacing_m: f64,
        weight: impl Fn(f64) -> f64,
    ) -> f64 {
        let dropped = self.blend_slope(RIDGE_DROPPED_SLOPE);
        let kept = self.blend_slope(RIDGE_SLOPE);
        let stretch = 1.0 + self.warp_m / self.wavelength_m * NOISE_GRADIENT;
        let share: f64 = self
            .octaves
            .iter()
            .enumerate()
            .map(|(k, o)| {
                let nodes_per_wavelength = o.wavelength_m / spacing_m;
                let slope = if nodes_per_wavelength < 2.0 {
                    dropped
                } else if k == 0 {
                    kept
                } else {
                    kept * stretch
                };
                o.amplitude * weight(nodes_per_wavelength) * slope
            })
            .sum();
        share * self.inv_amplitude_sum * self.amplitude_m
    }

    /// Height above the mean radius along the unit direction `dir`, from the first `octaves`
    /// octaves, shaped by the blend `weights`. Always within `base_height_m +- amplitude_m`. The
    /// same bits as the lane of [`HeightNoise::height_lanes`] holding `dir`.
    #[cfg(test)]
    pub(crate) fn height(&self, dir: DVec3, octaves: usize, weights: ShapeWeights) -> f64 {
        self.height_lanes([dir; LANES], octaves, [weights; LANES])[0]
    }

    /// The domain warp: `dir` rotated about the fixed axis [`WARP_AXIS`] by `warp_m / radius_m`
    /// times one OpenSimplex2S evaluation at the first octave's scale (a shear along the axis'
    /// circles of latitude, zero where `dir` lies on the axis), renormalised. One kernel call per
    /// lane group: three components measured 824 to 1104 ns per lane group of 8 octaves (+34 %),
    /// one component 916 ns (+11 %) (`lane_group_timing`).
    #[inline]
    fn warp(&self, dirs: [DVec3; LANES], scale: f64) -> [DVec3; LANES] {
        let n = open_simplex_2s_3d(
            self.warp_seed,
            dirs.map(|d| d.x * scale),
            dirs.map(|d| d.y * scale),
            dirs.map(|d| d.z * scale),
        );
        std::array::from_fn(|l| {
            (dirs[l] + self.warp_fraction * f64::from(n[l]) * WARP_AXIS.cross(dirs[l])).normalize()
        })
    }

    /// [`HeightNoise::height`] at `LANES` unit directions at once: the per lane arithmetic is
    /// the same, in the same order, so the result of a lane does not depend on the others. Octave
    /// 0 reads `dirs`, later octaves the warped directions when `warp_m > 0`. Each lane's value
    /// is `smooth * S + ridge * R + terrace * T` of its weights (a zero weight skips the shape,
    /// which adds exactly 0), clamped to -1 to 1.
    #[inline]
    pub(crate) fn height_lanes(
        &self,
        dirs: [DVec3; LANES],
        octaves: usize,
        weights: [ShapeWeights; LANES],
    ) -> [f64; LANES] {
        let octaves = octaves.min(self.octaves.len());
        let warped = if self.warp_fraction > 0.0 && octaves > 1 {
            Some(self.warp(dirs, self.octaves[0].scale))
        } else {
            None
        };
        let mut sum = [0.0f64; LANES];
        let mut values = [[0.0f64; LANES]; MAX_OCTAVES];
        for (k, o) in self.octaves[..octaves].iter().enumerate() {
            let ds = match (&warped, k) {
                (Some(w), 1..) => w,
                _ => &dirs,
            };
            let n = open_simplex_2s_3d(
                o.seed,
                ds.map(|d| d.x * o.scale),
                ds.map(|d| d.y * o.scale),
                ds.map(|d| d.z * o.scale),
            );
            for l in 0..LANES {
                let n = f64::from(n[l]);
                values[k][l] = n;
                sum[l] += o.amplitude * n;
            }
        }
        self.shape_lanes(&sum, &values, octaves, &weights)
    }

    /// The shaped heights from the octave sums and values (the tail of
    /// [`HeightNoise::height_lanes`], shared with [`HeightNoise::height_and_guide_lanes`] so both
    /// give the same bits).
    #[inline(always)]
    fn shape_lanes(
        &self,
        sum: &[f64; LANES],
        values: &[[f64; LANES]; MAX_OCTAVES],
        octaves: usize,
        weights: &[ShapeWeights; LANES],
    ) -> [f64; LANES] {
        std::array::from_fn(|l| {
            let w = weights[l];
            let smooth = smooth_shape(sum[l] * self.inv_amplitude_sum);
            let mut shaped = w.smooth * smooth;
            if w.ridge > 0.0 {
                let ridged = ridged_shape(
                    self.octaves[..octaves]
                        .iter()
                        .zip(values)
                        .map(|(o, v)| (o.amplitude, v[l])),
                    self.inv_amplitude_sum,
                );
                shaped += w.ridge * ridged;
            }
            if w.terrace > 0.0 {
                shaped += w.terrace * terrace_shape(smooth);
            }
            self.base_height_m + self.amplitude_m * shaped.clamp(-1.0, 1.0)
        })
    }

    /// [`HeightNoise::height_lanes`] with the erosion filter's steering (D54): the first `guide`
    /// octaves (at most [`MAX_GUIDE_OCTAVES`] and `octaves`) go through the gradient kernel,
    /// whose value is bit identical to the value kernel's, so the heights equal
    /// `height_lanes` bit for bit.
    #[inline]
    pub(crate) fn height_and_guide_lanes(
        &self,
        dirs: [DVec3; LANES],
        octaves: usize,
        weights: [ShapeWeights; LANES],
        guide: usize,
    ) -> ([f64; LANES], ShapeGuide) {
        let octaves = octaves.min(self.octaves.len());
        let guide = guide.min(octaves).min(MAX_GUIDE_OCTAVES);
        let warped = if self.warp_fraction > 0.0 && octaves > 1 {
            Some(self.warp(dirs, self.octaves[0].scale))
        } else {
            None
        };
        let mut sum = [0.0f64; LANES];
        let mut values = [[0.0f64; LANES]; MAX_OCTAVES];
        let mut gradients = [[DVec3::ZERO; LANES]; MAX_GUIDE_OCTAVES];
        for (k, o) in self.octaves[..octaves].iter().enumerate() {
            let ds = match (&warped, k) {
                (Some(w), 1..) => w,
                _ => &dirs,
            };
            let xs = ds.map(|d| d.x * o.scale);
            let ys = ds.map(|d| d.y * o.scale);
            let zs = ds.map(|d| d.z * o.scale);
            let n = if k < guide {
                let (n, g) = open_simplex_2s_3d_grad(o.seed, xs, ys, zs);
                for (l, out) in gradients[k].iter_mut().enumerate() {
                    *out = DVec3::new(f64::from(g[0][l]), f64::from(g[1][l]), f64::from(g[2][l]))
                        * o.scale;
                }
                n
            } else {
                open_simplex_2s_3d(o.seed, xs, ys, zs)
            };
            for l in 0..LANES {
                let n = f64::from(n[l]);
                values[k][l] = n;
                sum[l] += o.amplitude * n;
            }
        }
        let heights = self.shape_lanes(&sum, &values, octaves, &weights);
        let mut out = ShapeGuide {
            gradient: [DVec3::ZERO; LANES],
            coarse: [0.0; LANES],
        };
        if guide == 0 {
            return (heights, out);
        }
        let inv = self.inv_amplitude_sum;
        for l in 0..LANES {
            let (mut part, mut part_a, mut d_part) = (0.0f64, 0.0f64, DVec3::ZERO);
            let (mut weight, mut ridged, mut d_ridged) = (1.0f64, 0.0f64, DVec3::ZERO);
            for (k, o) in self.octaves[..guide].iter().enumerate() {
                let (n, dn) = (values[k][l], gradients[k][l]);
                part += o.amplitude * n;
                part_a += o.amplitude;
                d_part += o.amplitude * dn;
                let q = 1.0 - n.abs().min(1.0);
                let r = q * q;
                ridged += o.amplitude * weight * r;
                d_ridged += (o.amplitude * weight * -2.0 * q * smooth_sign(n)) * dn;
                weight = (r * weight * RIDGE_GAIN).clamp(0.0, 1.0);
            }
            let w = weights[l];
            let flat = w.smooth + w.terrace;
            let x = part * inv;
            let smooth_slope = (1.0 - HILL_SHARPNESS) + 2.0 * HILL_SHARPNESS * x.abs();
            out.gradient[l] =
                (flat * smooth_slope * inv) * d_part + (w.ridge * 2.0 * inv) * d_ridged;
            out.coarse[l] = (flat * smooth_shape(part / part_a)
                + w.ridge * (2.0 * ridged / part_a - 1.0))
                .clamp(-1.0, 1.0);
        }
        (heights, out)
    }

    /// Amplitude of the shape noise at roughness share 1 (`relief_noise_m`).
    pub(crate) fn amplitude_m(&self) -> f64 {
        self.amplitude_m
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

    /// The surface patch noise at `LANES` body fixed positions (metres) in one kernel call, each
    /// within `+-1` (D49, D58): the fast OpenSimplex2 kernel at the position over the patch
    /// wavelength with its own seed, times [`PATCH_GAIN`] and clamped. Each lane is a pure
    /// function of its position, so the ground cover can spend the lanes on octaves and a warp.
    #[inline]
    pub(crate) fn patch_lanes(&self, ps: [DVec3; LANES]) -> [f64; LANES] {
        let k = self.inv_patch_wavelength;
        let n = open_simplex_2_3d(
            self.patch_seed,
            ps.map(|p| p.x * k),
            ps.map(|p| p.y * k),
            ps.map(|p| p.z * k),
        );
        n.map(|v| (PATCH_GAIN * f64::from(v)).clamp(-1.0, 1.0))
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
            params.terrain.warp_m = 0.0;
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
                        noise.height(dir, count, ShapeWeights::SMOOTH).to_bits(),
                        expected.to_bits(),
                        "seed {seed}, {count} octaves, {dir}"
                    );
                }
            }
        }
    }

    fn amplitudes() -> Vec<f64> {
        std::iter::successors(Some(1.0), |a| Some(a * GAIN))
            .take(8)
            .collect()
    }

    fn random_dir(k: u64) -> DVec3 {
        let a = splitmix64(k);
        let b = splitmix64(a);
        let c = splitmix64(b);
        let unit = |h: u64| (h >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
        DVec3::new(unit(a), unit(b), unit(c)).normalize()
    }

    const PURE: [ShapeWeights; 4] = [
        ShapeWeights::SMOOTH,
        ShapeWeights {
            smooth: 0.0,
            ridge: 1.0,
            terrace: 0.0,
        },
        ShapeWeights {
            smooth: 0.0,
            ridge: 0.0,
            terrace: 1.0,
        },
        ShapeWeights {
            smooth: 0.3,
            ridge: 0.2,
            terrace: 0.5,
        },
    ];

    /// Every shape stays within -1 to 1 before the amplitude, at the defaults and at both ends of
    /// `ridge_share`, `terrace_share` and `warp_m`, through the sampled noise and through
    /// arbitrary octave values.
    #[test]
    fn every_shape_stays_within_the_unit_range() {
        let defaults = PlanetParams::default();
        let mut cases = vec![defaults.terrain];
        for (r, t, w) in [
            (0.0, 0.0, 0.0),
            (1.0, 1.0, *TerrainParams::WARP_RANGE_M.end()),
        ] {
            let mut terrain = defaults.terrain;
            (terrain.ridge_share, terrain.terrace_share, terrain.warp_m) = (r, t, w);
            cases.push(terrain);
        }
        let mut terrain = defaults.terrain;
        terrain.warp_m = 300.0;
        cases.push(terrain);
        for terrain in &cases {
            let noise = HeightNoise::new(5, terrain, defaults.radius_m());
            let bound = terrain.relief_noise_m;
            for w in PURE {
                for k in 0..25_000u64 {
                    let dirs: [DVec3; LANES] =
                        std::array::from_fn(|l| random_dir(4 * k + l as u64));
                    let octaves = 1 + (k % 8) as usize;
                    for h in noise.height_lanes(dirs, octaves, [w; LANES]) {
                        assert!(h.abs() <= bound, "{h} against {bound}");
                    }
                }
            }
        }
        for k in 0..100_000u64 {
            let n: Vec<f64> = (0..8)
                .map(|i| (splitmix64(k * 8 + i) >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0)
                .collect();
            let amplitudes = amplitudes();
            let sum: f64 = amplitudes.iter().sum();
            let ridged = ridged_shape(amplitudes.iter().copied().zip(n.iter().copied()), 1.0 / sum);
            let smooth =
                smooth_shape(n.iter().zip(&amplitudes).map(|(n, a)| n * a).sum::<f64>() / sum);
            let terraced = terrace_shape(smooth);
            for v in [ridged, smooth, terraced] {
                assert!((-1.0..=1.0).contains(&v), "{v}");
            }
        }
    }

    #[test]
    fn terrace_is_monotonic_continuous_and_stepped() {
        let mut last = -1.0;
        let mut flat = 0;
        let steps = 200_000;
        for k in 0..=steps {
            let v = -1.0 + 2.0 * f64::from(k) / f64::from(steps);
            let t = terrace_shape(v);
            assert!(t >= last - 1e-12, "{v}");
            assert!(t - last < 4.0 * TERRACE_SLOPE / SMOOTH_SLOPE * 2.0 / f64::from(steps));
            if (t - last).abs() < 1e-12 {
                flat += 1;
            }
            last = t;
        }
        // The benches cover the range the risers leave (`1 - TERRACE_RISER`), less the
        // sampling of the riser ends.
        assert!(
            f64::from(flat) > f64::from(steps) * (1.0 - TERRACE_RISER) * 0.95,
            "benches cover their share of the range: {flat} of {steps}"
        );
        assert!(
            (terrace_shape(-1.0) + 1.0).abs() < 1e-12 && (terrace_shape(1.0) - 1.0).abs() < 1e-12
        );
    }

    /// No octave moves the ridged or terraced output faster than the slope constants say.
    #[test]
    fn slopes_stay_under_the_bounds() {
        let amplitudes = amplitudes();
        let sum: f64 = amplitudes.iter().sum();
        let inv = 1.0 / sum;
        let d = 1e-7;
        let mut worst_ridge = 0.0f64;
        let mut worst_terrace = 0.0f64;
        for k in 0..400_000u64 {
            let mut n: Vec<f64> = (0..8)
                .map(|i| (splitmix64(k * 8 + i) >> 11) as f64 / (1u64 << 53) as f64 * 1.8 - 0.9)
                .collect();
            // Bias half of the samples towards creases, where the square's slope vanishes and
            // the weight chain is most sensitive.
            if k % 2 == 0 {
                let j = (k as usize / 2) % 8;
                n[j] = n[j].signum() * (1.0 - 0.02 * (splitmix64(k) % 100) as f64 / 100.0);
            }
            let j = (splitmix64(k ^ 77) % 8) as usize;
            let base = ridged_shape(amplitudes.iter().copied().zip(n.iter().copied()), inv);
            let mut m = n.clone();
            m[j] += d;
            let moved = ridged_shape(amplitudes.iter().copied().zip(m.iter().copied()), inv);
            worst_ridge = worst_ridge.max((moved - base).abs() / (d * amplitudes[j] * inv));

            let v =
                (n.iter().zip(&amplitudes).map(|(n, a)| n * a).sum::<f64>() * inv).clamp(-1.0, 1.0);
            let mut vm = n.clone();
            vm[j] += d;
            let vm = vm.iter().zip(&amplitudes).map(|(n, a)| n * a).sum::<f64>() * inv;
            let t0 = terrace_shape(smooth_shape(v));
            let t1 = terrace_shape(smooth_shape(vm.clamp(-1.0, 1.0)));
            worst_terrace = worst_terrace.max((t1 - t0).abs() / (d * amplitudes[j] * inv));
        }
        println!(
            "worst ridge slope {worst_ridge:.3} of {RIDGE_SLOPE}, terrace {worst_terrace:.3} of {TERRACE_SLOPE}"
        );
        assert!(worst_ridge <= RIDGE_SLOPE, "{worst_ridge}");
        assert!(worst_terrace <= TERRACE_SLOPE, "{worst_terrace}");
    }

    #[test]
    fn warp_gradient_stays_under_the_bound() {
        let kernel = |x: f64, y: f64, z: f64| {
            f64::from(open_simplex_2s_3d(3, [x; LANES], [y; LANES], [z; LANES])[0])
        };
        let d = 2e-3;
        let mut worst = 0.0f64;
        for k in 0..200_000u64 {
            let p = random_dir(k) * 40.0;
            let n0 = kernel(p.x, p.y, p.z);
            let g = DVec3::new(
                kernel(p.x + d, p.y, p.z) - n0,
                kernel(p.x, p.y + d, p.z) - n0,
                kernel(p.x, p.y, p.z + d) - n0,
            ) / d;
            worst = worst.max(g.length());
        }
        println!("largest OpenSimplex2S gradient {worst:.3}");
        assert!(worst <= NOISE_GRADIENT, "{worst}");
    }

    /// The warp leaves octave 0 alone, bends the later ones and is off (no kernel call) at 0.
    #[test]
    fn warp_moves_later_octaves_only() {
        let params = PlanetParams::default();
        let mut warped = params.terrain;
        warped.warp_m = 300.0;
        let mut flat = params.terrain;
        flat.warp_m = 0.0;
        let plain = HeightNoise::new(1, &flat, params.radius_m());
        let bent = HeightNoise::new(1, &warped, params.radius_m());
        let mut differ = 0;
        for k in 0..2_000u64 {
            let dir = random_dir(k);
            let w = ShapeWeights::new(0.3, 0.2);
            assert_eq!(
                plain.height(dir, 1, w).to_bits(),
                bent.height(dir, 1, w).to_bits()
            );
            differ += usize::from(plain.height(dir, 8, w) != bent.height(dir, 8, w));
            let lanes = [
                dir,
                random_dir(k + 9),
                random_dir(k + 19),
                random_dir(k + 29),
            ];
            let all = bent.height_lanes(lanes, 8, [w; LANES]);
            for l in 0..LANES {
                assert_eq!(all[l].to_bits(), bent.height(lanes[l], 8, w).to_bits());
            }
        }
        assert!(differ > 1_900);
    }

    /// Cost of one lane group of the node function by shape and warp (the minimum over repeats,
    /// robust to a loaded machine): `cargo test -p vx_worldgen --release -- --ignored --nocapture
    /// lane_group_timing`.
    #[test]
    #[ignore = "timing"]
    fn lane_group_timing() {
        let params = PlanetParams::default();
        let dirs: Vec<[DVec3; LANES]> = (0..2_000u64)
            .map(|k| std::array::from_fn(|l| random_dir(4 * k + l as u64)))
            .collect();
        for warp_m in [0.0, 300.0] {
            let mut terrain = params.terrain;
            terrain.warp_m = warp_m;
            let noise = HeightNoise::new(1, &terrain, params.radius_m());
            for (name, w) in [
                ("smooth", ShapeWeights::SMOOTH),
                ("ridged", PURE[1]),
                ("terraced", PURE[2]),
                ("mixed", PURE[3]),
            ] {
                let mut best = f64::MAX;
                let mut sink = 0.0;
                for _ in 0..300 {
                    let t0 = std::time::Instant::now();
                    for d in &dirs {
                        sink += noise.height_lanes(*d, 8, [w; LANES])[0];
                    }
                    best = best.min(t0.elapsed().as_secs_f64() / dirs.len() as f64);
                }
                println!(
                    "warp {warp_m} m {name}: {:.0} ns per lane group of 8 octaves ({sink:.0})",
                    best * 1e9
                );
            }
        }
    }
}
