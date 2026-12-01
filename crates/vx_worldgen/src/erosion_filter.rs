//! The stateless erosion filter of D54: slope following gullies and spurs under the atlas cell,
//! written from the prose description in Rune Skovbo Johansen, "Fast and Gorgeous Erosion
//! Filter" (2026, <https://blog.runevision.com/2026/03/fast-and-gorgeous-erosion-filter.html>,
//! read 2026-11-13). No code of the published shader (MPL-2.0) or of any port was read or copied
//! (the licence rule of D54); the formulation below is this crate's own.
//!
//! Per octave `k` (wavelength `l_k = l_0 / 2^k`, depth `A_k = A s 2^-k`, `s` the atlas roughness
//! share of the shape noise) the node direction is placed in a 3D lattice of cells one
//! wavelength wide in body axes (no cube face coordinates, so no seam at a face edge). Each of
//! the 8 lattice points around the node holds a pivot jittered by up to a cell and contributes
//! a stripe wave whose phase is the distance from its pivot across the downhill direction, in
//! wavelengths: `x_p = (q - pivot_p) . a`, `a` the unit tangent across the steering gradient
//! `G_k`. The pair `(c(x_p), s(x_p))`, a triangle cosine and sine (D13: piecewise linear with
//! `|c| + |s| = 1`, never `cos`; normalised it is the cosine and sine of a phase angle with a
//! continuous rate), is blended with the smoothstep trilinear weights of the lattice point, a
//! partition of unity, into a phasor `(C, S)` of length `L`. Stripes of
//! neighbouring pivots merge where their phases agree and fork where they cancel, which is what
//! reads as branching drainage. The phasor is normalised as `g(L) (C, S) / L` with the ease out
//! `g(L) = 1 - (1 - min(2 L, 1))^2`, so the gullies keep their depth between pivots and vanish
//! smoothly where the stripes cancel. With `c = g C / L` (smooth, also through a fork, where
//! it is about `4 C`), the gully side (`c < 0`) is narrowed by the cubic `c + a c^2 (1 + c)`
//! (`a` = [`SHARPEN_GAIN`] times `erosion_sharpness`): the same depth and the same slope at
//! `c = 0`, a bottom `1 + a` times as curved, flanks nearer the spur height; spurs keep the
//! rounded cosine. The result is the wave `w_k` in -1 (gully bottom) to 1 (spur crest).
//!
//! Every factor is C1 in the position (squared arguments in the masks, cubic saturations and
//! clamps), so the node grids of neighbouring levels see no kink and the level gap needs no
//! kink term. What remains is the gradient kernel's own seams (the analytic gradient of D29's
//! OpenSimplex2S jumps slightly where its lattice point choice changes, which includes six cube
//! edges): the steering turns by about 1e-4 radians there, a step of millimetres at the
//! default depth.
//!
//! The octaves chain through a fade target `t_k` and a mask `m_k`:
//!
//! - `v_k = t_k + m_k (w_k - t_k)`: the octave's place, -1 in a gully or on a valley floor, 1 on
//!   a spur or a crest; `t_{k+1} = v_k`.
//! - the offset `E = sum_k A_k m_k (w_k - t_k)`: where the mask is 0 (flat ground, valley
//!   floors, the crests and creases of the coarser octaves) the octave adds nothing, so the
//!   filter never moves flat ground. Near a crest (`t = 1`) the spur tops stay at the base and
//!   the gullies cut below it; near a floor (`t = -1`) the gully bottoms run out at the base
//!   and the spurs stand above it. Both keep the profiles monotone along the slope while the
//!   depth stays under half the hillslope's relief, and floors and crests stay clean.
//! - `m_{k+1} = m_k ease(min(1, (2 s_k)^2))` with `s_k` the octave's normalised sine: finer
//!   gullies grow on the side walls of coarser ones, not along their crests or bottoms.
//! - `G_{k+1} = G_k + c(W) a` with the wall slope `W = -A_k m_k (2 pi / l_k) sat(2 s_k)` (the
//!   gradient of `A_k m_k w_k`, with the cubic saturation `sat`) capped smoothly at half the
//!   steering slope, `c(W) = W / (1 + |W| / (|G_k| / 2))` ([`SIDE_MAX`]): finer gullies run down
//!   the side walls of coarser ones towards their bottoms, turned at most 27 degrees, which
//!   keeps the stripe distortion of a turning steering small. The post's sign of the sine is a
//!   step, so a steep saturation replaces it. Because each addition is across the previous
//!   steering direction, `|G_k| >= |G_0|`.
//!
//! Inputs from the sampler: `G_0` (the atlas downhill vector, the atlas flow direction times the
//! atlas slope, negated, plus the gradient of the shape noise's coarse octaves from the
//! analytic gradient kernels), `t_0` (from the coarse shape noise value weighted by the noise's
//! share of the steering slope, the atlas drainage area for divides and channels, and -1 on
//! valley floors by the atlas HAND) and `m_0` (a smoothstep of `|G_0| / erosion_slope` from
//! [`MASK_START`] to 1, times the floor fade; C1, and 0 around the zeros of `G_0`). Every input
//! is the same at every level,
//! octave `k` reads only octaves below it, so a level that drops fine octaves leaves the coarse
//! ones bit identical (the level gap rests on this). The ridge value is `E / A + t_0` times the
//! roughness share: with the octave depths halving, `E + A t_0` telescopes to `sum_k c_k v_k`
//! with positive `c_k` summing to `A` (`A_k / 2`, the last octave `A_k`), so it is the depth
//! weighted mean of the octaves' places, in -1 to 1: positive on spurs and crests, negative in
//! gullies and on valley floors, the fade target where the mask is 0.
//!
//! Bounds: `|w| <= 1` and `|t| <= 1`, and with `A_k` non increasing `E` telescopes to within
//! `2 A_0` (`|sum A_k (v_k - v_{k-1})| <= 2 A_0`); dropping octaves from `m` on moves `E` by at
//! most `2 A_m`.

use glam::DVec3;
use vx_core::TerrainParams;

use crate::seed::{STREAM_EROSION, derive_seed64, splitmix64};
use crate::simplex::LANES;

/// Amplitude ratio of neighbouring octaves; the wavelength halves, so every octave's gullies
/// are equally steep (as the shape fractal's octaves).
pub(crate) const FILTER_GAIN: f64 = 0.5;

/// Most octaves [`TerrainParams::EROSION_OCTAVES_RANGE`] allows.
pub(crate) const MAX_FILTER_OCTAVES: usize = 8;

/// Jitter of a pivot inside its cell, as a share of the cell: the full cell, so the stripes of
/// neighbouring pivots have independent phases.
const JITTER: f32 = 1.0;

/// The blended phasor reaches full strength from this inverse length: 2 keeps the gullies at
/// full depth wherever the stripes of the pivots around a node half agree.
const PHASOR_GAIN: f32 = 2.0;

/// Finer octaves reach their full mask where the coarser octave's sine exceeds this inverse.
const MASK_GAIN: f32 = 2.0;

/// Saturation of the coarser octave's side wall slope steering the finer octave: the side walls
/// steer at full strength over most of their width, so finer gullies run straight down them.
const STRAIGHTEN: f32 = 2.0;

/// Most a side wall turns the finer octave's steering, as a share of the steering slope (the
/// turn stays under `atan(0.5)`, 27 degrees). Each pivot's stripes are measured with the
/// steering at the node, so a steering that swings across a coarser gully compresses the finer
/// stripes by about `1 + 1.5 l w` (`w` the turn per metre); the full wall slope, as steep as
/// the base, swung it 45 degrees and compressed them about threefold into metre wide notches.
const SIDE_MAX: f32 = 0.5;

/// The gully narrowing `a` at sharpness 1: the cubic `c + a c^2 (1 + c)` stays monotone on
/// -1 to 0 for `a < 3`.
pub(crate) const SHARPEN_GAIN: f64 = 2.5;

/// Share of `erosion_slope` under which the slope mask is exactly 0: gentler ground grows no
/// gullies, and a lane group of plains skips the octaves.
const MASK_START: f64 = 0.2;

/// Weight of the coarse shape noise value in the fade target: noise hills lean towards crests.
const TARGET_NOISE: f64 = 1.0;
/// Weight of the atlas drainage term in the fade target: `1 - 2 chi`, `chi` 0 on a divide (a
/// vertex draining only its own cell) and 1 ten cells downstream.
const TARGET_DRAINAGE: f64 = 0.5;
/// Decades of drainage area over which `chi` rises from 0 to 1.
const DRAINAGE_SPAN_DECADES: f64 = 1.0;

/// The constants of one octave.
#[derive(Debug, Clone, Copy)]
struct FilterOctave {
    seed: u32,
    /// Cells per unit of direction: the radius over the octave's wavelength.
    scale: f64,
    wavelength_m: f64,
    /// `FILTER_GAIN^k`.
    share: f64,
    /// `2 pi / wavelength`: the side wall slope per metre of depth.
    slope_per_m: f32,
}

/// The atlas and steering values one node's mask and fade target come from
/// ([`ErosionFilter::fade`]).
#[derive(Debug, Clone, Copy)]
pub(crate) struct FadeInputs {
    /// Height above the nearest drainage, metres.
    pub(crate) hand_m: f64,
    /// log10 of the drainage area in square metres.
    pub(crate) log_area: f64,
    /// The coarse shape noise value, -1 to 1.
    pub(crate) noise: f64,
    /// Length of the shape noise's part of the steering gradient.
    pub(crate) noise_slope: f64,
    /// Length of the atlas's part (flow times slope).
    pub(crate) atlas_slope: f64,
    /// Length of the steering gradient `G_0` on the tangent plane.
    pub(crate) uphill: f64,
}

/// One lane group's inputs (one entry per lane).
#[derive(Debug, Clone, Copy)]
pub(crate) struct FilterInput {
    /// Unit directions of the nodes.
    pub(crate) dirs: [DVec3; LANES],
    /// Uphill gradient `G_0` of the steering surface in metres per metre, tangent, by axis.
    pub(crate) uphill: [[f32; LANES]; 3],
    /// `A s`: the depth scale of the coarsest octave at the node in metres.
    pub(crate) amplitude_m: [f32; LANES],
    /// Fade target `t_0`, -1 to 1.
    pub(crate) target: [f32; LANES],
    /// Mask `m_0`, 0 to 1.
    pub(crate) mask: [f32; LANES],
}

/// One lane group's results.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FilterOutput {
    /// The offset `E` added to the node height, metres.
    pub(crate) offset_m: [f64; LANES],
    /// `E / A + t_0` in -1 to 1 (the ridge value before the roughness share): the depth
    /// weighted mean of the octaves' places, the fade target where the lane has no depth.
    pub(crate) place: [f32; LANES],
}

/// The erosion filter's parameters, seeds and octaves (D54).
#[derive(Debug, Clone)]
pub(crate) struct ErosionFilter {
    octaves: Vec<FilterOctave>,
    amplitude_m: f64,
    /// The gully narrowing `a`.
    sharpen: f32,
    inv_slope_full: f64,
    inv_floor_hand_m: f64,
    /// `log10` of the mean atlas cell area in square metres: the drainage area of a divide.
    log_divide: f64,
}

/// `log10(x)` for `x > 0` from the exponent bits and an atanh series of the mantissa (D13: the
/// crate never calls the platform's logarithm); within 1e-12 of the true value.
pub(crate) fn log10_series(x: f64) -> f64 {
    debug_assert!(x > 0.0 && x.is_finite());
    let bits = x.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mantissa = f64::from_bits((bits & ((1u64 << 52) - 1)) | (1023u64 << 52));
    // ln(m) = 2 atanh(z) with z = (m - 1) / (m + 1) <= 1/3 for m in 1 to 2.
    let z = (mantissa - 1.0) / (mantissa + 1.0);
    let z2 = z * z;
    let mut term = z;
    let mut sum = 0.0;
    for k in 0..16 {
        sum += term / f64::from(2 * k + 1);
        term *= z2;
    }
    const LN_2: f64 = std::f64::consts::LN_2;
    const LOG10_E: f64 = std::f64::consts::LOG10_E;
    (2.0 * sum + exponent as f64 * LN_2) * LOG10_E
}

/// Cubic smoothstep on 0 to 1.
#[inline(always)]
fn smoothstep(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// `1 - (1 - t)^2` on 0 to 1: rises steeply from 0 and meets 1 with zero slope.
#[inline(always)]
fn ease_out(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * (2.0 - t)
}

/// `x (3 - x^2) / 2` on -1 to 1, `sign(x)` beyond: a saturation with a continuous slope.
#[inline(always)]
fn saturate(x: f32) -> f32 {
    let x = x.clamp(-1.0, 1.0);
    x * (1.5 - 0.5 * x * x)
}

/// `x - 4 x^3 / 27` on -1.5 to 1.5, `sign(x)` beyond: a clamp to -1 to 1 with a continuous
/// slope, the identity's slope at 0.
#[inline(always)]
fn soft_clamp(x: f64) -> f64 {
    let x = x.clamp(-1.5, 1.5);
    x - x * x * x * (4.0 / 27.0)
}

/// The triangle cosine and sine of period 1 at `x`: `c` falls linearly from 1 at whole `x` to -1
/// at half, `s` is `c` a quarter period later, so `|c| + |s| = 1`. Normalised to unit length the
/// pair is `(cos, sin)` of an angle that grows monotonically by a full turn per period with a
/// continuous rate, exact at the eighths (D13: no `cos` or `sin`).
#[inline(always)]
fn triangle_pair(x: f32) -> (f32, f32) {
    let u = x - x.floor();
    let c = 2.0 * (2.0 * u - 1.0).abs() - 1.0;
    let s = 1.0 - c.abs();
    (c, if u < 0.5 { s } else { -s })
}

/// Pivot of the lattice point `cell + (ox, oy, oz)` relative to `cell`, in cells: the point
/// jittered by up to [`JITTER`] of a cell along each axis from its hash.
#[inline(always)]
fn pivot(seed: u32, cell: [i32; 3], (ox, oy, oz): (usize, usize, usize)) -> [f32; 3] {
    let h = hash3(
        seed,
        cell[0].wrapping_add(ox as i32),
        cell[1].wrapping_add(oy as i32),
        cell[2].wrapping_add(oz as i32),
    );
    const UNIT: f32 = 1.0 / 1023.0;
    [
        ox as f32 + ((h & 1023) as f32 * UNIT - 0.5) * JITTER,
        oy as f32 + (((h >> 10) & 1023) as f32 * UNIT - 0.5) * JITTER,
        oz as f32 + (((h >> 20) & 1023) as f32 * UNIT - 0.5) * JITTER,
    ]
}

/// Integer hash of a lattice point (wrapping arithmetic only, D5).
#[inline(always)]
fn hash3(seed: u32, x: i32, y: i32, z: i32) -> u32 {
    let mut h = seed
        ^ (x as u32).wrapping_mul(0x9e37_79b1)
        ^ (y as u32).wrapping_mul(0x85eb_ca77)
        ^ (z as u32).wrapping_mul(0xc2b2_ae3d);
    h = (h ^ (h >> 16)).wrapping_mul(0x7feb_352d);
    h = (h ^ (h >> 15)).wrapping_mul(0x846c_a68b);
    h ^ (h >> 16)
}

impl ErosionFilter {
    /// The filter of `terrain` on a planet of `radius_m` whose atlas has `atlas_cells` cells per
    /// face edge.
    pub(crate) fn new(seed: u64, terrain: &TerrainParams, radius_m: f64, atlas_cells: u32) -> Self {
        let count = if terrain.erosion_amplitude_m > 0.0 {
            (terrain.erosion_octaves as usize).min(MAX_FILTER_OCTAVES)
        } else {
            0
        };
        let base = derive_seed64(seed, STREAM_EROSION);
        let octaves = (0..count)
            .map(|k| {
                let wavelength_m = terrain.erosion_wavelength_m / f64::from(1u32 << k);
                FilterOctave {
                    seed: splitmix64(base ^ k as u64) as u32,
                    scale: radius_m / wavelength_m,
                    wavelength_m,
                    share: (0..k).fold(1.0, |a, _| a * FILTER_GAIN),
                    slope_per_m: (std::f64::consts::TAU / wavelength_m) as f32,
                }
            })
            .collect();
        let cell_m = std::f64::consts::FRAC_PI_2 * radius_m / f64::from(atlas_cells.max(1));
        Self {
            octaves,
            amplitude_m: terrain.erosion_amplitude_m,
            sharpen: (SHARPEN_GAIN * terrain.erosion_sharpness) as f32,
            inv_slope_full: 1.0 / terrain.erosion_slope,
            inv_floor_hand_m: 1.0 / terrain.erosion_floor_hand_m,
            log_divide: log10_series(cell_m * cell_m),
        }
    }

    /// True when the filter changes any node (a positive amplitude and at least one octave).
    pub(crate) fn is_active(&self) -> bool {
        !self.octaves.is_empty()
    }

    pub(crate) fn octave_count(&self) -> usize {
        self.octaves.len()
    }

    /// Wavelength of the coarsest octave in metres.
    pub(crate) fn wavelength_m(&self) -> f64 {
        self.octaves.first().map_or(0.0, |o| o.wavelength_m)
    }

    /// Octaves whose wavelength is at least `min_wavelength_m` (a prefix).
    pub(crate) fn octaves_at_least(&self, min_wavelength_m: f64) -> usize {
        self.octaves
            .iter()
            .take_while(|o| o.wavelength_m >= min_wavelength_m)
            .count()
    }

    /// Most the filter moves a node at roughness share 1: `2 A_0` (the telescoped bound).
    pub(crate) fn reach_m(&self) -> f64 {
        if self.is_active() {
            2.0 * self.amplitude_m
        } else {
            0.0
        }
    }

    /// `A`, the coarsest octave's depth scale at roughness share 1.
    pub(crate) fn amplitude_m(&self) -> f64 {
        if self.is_active() {
            self.amplitude_m
        } else {
            0.0
        }
    }

    /// Estimate in metres of how far the filter at a level of node spacing `spacing_m` keeping
    /// `kept` octaves can differ from a finer level keeping all it can: the octaves the level
    /// drops by `2 A_m` (`m` the first dropped, the telescoped bound), each kept octave by the
    /// interpolation error of its wave, `weight(wavelength / spacing)` (the noise's weights, an
    /// error share of a sinusoid's amplitude) times its depth and the narrowing's `1 + a` (the
    /// gully bottom is that much more curved than the cosine's). The filter is C1, so no kink
    /// term. An engineering estimate like the noise's: the forks steepen the wave locally (up to
    /// four times at a fork point), measured against it in
    /// `bounds_and_level_gap_hold_with_the_filter_at_the_range_ends`.
    pub(crate) fn gap_m(&self, spacing_m: f64, kept: usize, weight: impl Fn(f64) -> f64) -> f64 {
        if !self.is_active() {
            return 0.0;
        }
        let dropped = self
            .octaves
            .get(kept)
            .map_or(0.0, |o| 2.0 * self.amplitude_m * o.share);
        let curvature = 1.0 + f64::from(self.sharpen);
        let kept: f64 = self.octaves[..kept.min(self.octaves.len())]
            .iter()
            .map(|o| self.amplitude_m * o.share * curvature * weight(o.wavelength_m / spacing_m))
            .sum();
        dropped + kept
    }

    /// Mask `m_0` and fade target `t_0` of a node from the atlas HAND (metres), the log10
    /// drainage area, the coarse shape noise value (-1 to 1), the lengths of the noise's and the
    /// atlas's parts of the steering gradient and of the gradient `|G_0|` itself: the mask rises
    /// from [`MASK_START`] of `erosion_slope` to all of it and fades out on valley floors (HAND under
    /// `erosion_floor_hand_m`, a smoothstep); the target is -1 on floors and otherwise the noise
    /// value, weighted by the noise's share of the two slopes (its hills are the crests where it
    /// shapes the slope), plus a drainage term (crest at a divide, valley towards a channel),
    /// clamped.
    pub(crate) fn fade(&self, hydro: FadeInputs) -> (f32, f32) {
        let floor = smoothstep(hydro.hand_m * self.inv_floor_hand_m);
        let relative = hydro.uphill * self.inv_slope_full;
        let slope = smoothstep((relative - MASK_START) / (1.0 - MASK_START)) as f32;
        let chi = smoothstep((hydro.log_area - self.log_divide) / DRAINAGE_SPAN_DECADES);
        let (n2, a2) = (
            hydro.noise_slope * hydro.noise_slope,
            hydro.atlas_slope * hydro.atlas_slope,
        );
        let noise_share = if n2 + a2 > 0.0 { n2 / (n2 + a2) } else { 0.0 };
        let crest = soft_clamp(
            TARGET_NOISE * noise_share * hydro.noise + TARGET_DRAINAGE * (1.0 - 2.0 * chi),
        );
        (slope * floor as f32, (crest * floor - (1.0 - floor)) as f32)
    }

    /// The filter of the first `octaves` octaves at one lane group. Lanes are independent: a
    /// lane's result does not depend on the others.
    #[inline]
    pub(crate) fn apply(&self, input: &FilterInput, octaves: usize) -> FilterOutput {
        let mut uphill = input.uphill;
        let mut mask = input.mask;
        let mut target = input.target;
        let mut offset = [0.0f32; LANES];
        let dirs: [[f32; LANES]; 3] = [
            input.dirs.map(|d| d.x as f32),
            input.dirs.map(|d| d.y as f32),
            input.dirs.map(|d| d.z as f32),
        ];
        let sharpen = self.sharpen;
        for o in &self.octaves[..octaves.min(self.octaves.len())] {
            if mask.iter().all(|&m| m <= 0.0) {
                break;
            }
            // The unit tangent across the steering gradient: up x G, normalised; its length is
            // the steering slope.
            let mut across = [[0.0f32; LANES]; 3];
            let mut steer = [0.0f32; LANES];
            for l in 0..LANES {
                let (ux, uy, uz) = (dirs[0][l], dirs[1][l], dirs[2][l]);
                let (gx, gy, gz) = (uphill[0][l], uphill[1][l], uphill[2][l]);
                let cx = uy * gz - uz * gy;
                let cy = uz * gx - ux * gz;
                let cz = ux * gy - uy * gx;
                let len_sq = cx * cx + cy * cy + cz * cz;
                steer[l] = len_sq.sqrt();
                let inv = if len_sq > 1e-24 { 1.0 / steer[l] } else { 0.0 };
                across[0][l] = cx * inv;
                across[1][l] = cy * inv;
                across[2][l] = cz * inv;
            }
            // The node's lattice cell and its place in it.
            let mut cell = [[0i32; LANES]; 3];
            let mut frac = [[0.0f32; LANES]; 3];
            let mut smooth = [[0.0f32; LANES]; 3];
            for axis in 0..3 {
                for l in 0..LANES {
                    let d = input.dirs[l];
                    let q = [d.x, d.y, d.z][axis] * o.scale;
                    let floor = q.floor();
                    cell[axis][l] = floor as i32;
                    let f = (q - floor) as f32;
                    frac[axis][l] = f;
                    smooth[axis][l] = f * f * (3.0 - 2.0 * f);
                }
            }
            // The node's own phase `frac . a`; each pivot's offset `(o + j) . a` is subtracted.
            let phase: [f32; LANES] = std::array::from_fn(|l| {
                frac[0][l] * across[0][l] + frac[1][l] * across[1][l] + frac[2][l] * across[2][l]
            });
            // At the coarse octaves the lanes (neighbouring nodes) share their cell: the pivots
            // are hashed once.
            let shared = (0..3).all(|axis| cell[axis].iter().all(|&v| v == cell[axis][0]));
            let mut c = [0.0f32; LANES];
            let mut s = [0.0f32; LANES];
            for corner in 0..8usize {
                let (ox, oy, oz) = (corner & 1, (corner >> 1) & 1, corner >> 2);
                let pick = |axis: usize, high: usize| -> [f32; LANES] {
                    if high == 1 {
                        smooth[axis]
                    } else {
                        smooth[axis].map(|v| 1.0 - v)
                    }
                };
                let (wx, wy, wz) = (pick(0, ox), pick(1, oy), pick(2, oz));
                let projection: [f32; LANES] = if shared {
                    let p = pivot(o.seed, [cell[0][0], cell[1][0], cell[2][0]], (ox, oy, oz));
                    std::array::from_fn(|l| {
                        p[0] * across[0][l] + p[1] * across[1][l] + p[2] * across[2][l]
                    })
                } else {
                    std::array::from_fn(|l| {
                        let p = pivot(o.seed, [cell[0][l], cell[1][l], cell[2][l]], (ox, oy, oz));
                        p[0] * across[0][l] + p[1] * across[1][l] + p[2] * across[2][l]
                    })
                };
                let x: [f32; LANES] = std::array::from_fn(|l| phase[l] - projection[l]);
                let w: [f32; LANES] = std::array::from_fn(|l| wx[l] * wy[l] * wz[l]);
                for l in 0..LANES {
                    let (tc, ts) = triangle_pair(x[l]);
                    c[l] += w[l] * tc;
                    s[l] += w[l] * ts;
                }
            }
            for l in 0..LANES {
                let len = (c[l] * c[l] + s[l] * s[l]).sqrt();
                let g = ease_out(PHASOR_GAIN * len);
                let unit = if len > 1e-12 { 1.0 / len } else { 0.0 };
                let (uc, us) = (c[l] * unit, s[l] * unit);
                let cn = g * uc;
                let sn = g * us;
                let w = if cn < 0.0 {
                    cn + sharpen * cn * cn * (1.0 + cn)
                } else {
                    cn
                };
                let depth = input.amplitude_m[l] * o.share as f32;
                let m = mask[l];
                let t = target[l];
                offset[l] += depth * m * (w - t);
                target[l] = t + m * (w - t);
                // The wall's slope, saturated smoothly at SIDE_MAX of the steering's slope.
                let wall = -depth * m * o.slope_per_m * saturate(STRAIGHTEN * sn);
                let cap = SIDE_MAX * steer[l];
                let side = if cap > 0.0 {
                    wall / (1.0 + wall.abs() / cap)
                } else {
                    0.0
                };
                for axis in 0..3 {
                    uphill[axis][l] += side * across[axis][l];
                }
                let reach = MASK_GAIN * sn;
                mask[l] = m * ease_out(reach * reach);
            }
        }
        FilterOutput {
            offset_m: offset.map(f64::from),
            place: std::array::from_fn(|l| {
                let a = input.amplitude_m[l];
                if a > 0.0 {
                    (offset[l] / a + input.target[l]).clamp(-1.0, 1.0)
                } else {
                    input.target[l]
                }
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use vx_core::PlanetParams;

    use super::*;
    use crate::height::{HeightNoise, ShapeWeights};
    use crate::seed::splitmix64;

    fn random_dir(k: u64) -> DVec3 {
        let a = splitmix64(k);
        let b = splitmix64(a);
        let c = splitmix64(b);
        let unit = |h: u64| (h >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
        DVec3::new(unit(a), unit(b), unit(c)).normalize()
    }

    /// A lane group with every lane fully masked on a 0.4 slope of a 60 m depth scale.
    fn full_input(dirs: [DVec3; LANES]) -> FilterInput {
        let mut uphill = [[0.0f32; LANES]; 3];
        for (l, d) in dirs.iter().enumerate() {
            let g = (DVec3::Y - *d * d.y).normalize_or_zero() * 0.4;
            uphill[0][l] = g.x as f32;
            uphill[1][l] = g.y as f32;
            uphill[2][l] = g.z as f32;
        }
        FilterInput {
            dirs,
            uphill,
            amplitude_m: [60.0; LANES],
            target: [0.0; LANES],
            mask: [1.0; LANES],
        }
    }

    /// Cost of one lane group of the filter by octave count, and of the shape noise with and
    /// without the steering gradient (the minimum over repeats, robust to a loaded machine):
    /// `cargo test -p vx_worldgen --release -- --ignored --nocapture filter_lane_group_timing`.
    #[test]
    #[ignore = "timing"]
    fn filter_lane_group_timing() {
        let params = PlanetParams::default();
        let filter = ErosionFilter::new(1, &params.terrain, params.radius_m(), 512);
        let noise = HeightNoise::new(1, &params.terrain, params.radius_m());
        // A tile row: four neighbouring nodes at the level's node spacing.
        let row = |k: u64, spacing_m: f64| -> [DVec3; LANES] {
            let d = random_dir(k);
            let east = DVec3::Y.cross(d).normalize();
            std::array::from_fn(|l| {
                (d + east * (spacing_m * l as f64 / params.radius_m())).normalize()
            })
        };
        let spacing_m = std::env::var("VX_SPACING_M")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.08);
        println!("lanes {spacing_m} m apart");
        let groups: Vec<[DVec3; LANES]> = (0..2_000u64).map(|k| row(k, spacing_m)).collect();
        let best = |f: &mut dyn FnMut(&[DVec3; LANES]) -> f64| {
            let mut best = f64::MAX;
            let mut sink = 0.0;
            for _ in 0..200 {
                let t0 = std::time::Instant::now();
                for d in &groups {
                    sink += f(d);
                }
                best = best.min(t0.elapsed().as_secs_f64() / groups.len() as f64);
            }
            (best * 1e9, sink)
        };
        for octaves in 1..=filter.octave_count() {
            let inputs: Vec<FilterInput> = groups.iter().map(|d| full_input(*d)).collect();
            let mut i = 0;
            let (ns, sink) = best(&mut |_| {
                i = (i + 1) % inputs.len();
                filter.apply(&inputs[i], octaves).offset_m[0]
            });
            println!("filter, {octaves} octaves: {ns:.0} ns per lane group ({sink:.0})");
        }
        let w = [ShapeWeights::new(0.3, 0.0); LANES];
        let (plain, _) = best(&mut |d| noise.height_lanes(*d, 8, w)[0]);
        for guide in 1..=3 {
            let (guided, _) = best(&mut |d| noise.height_and_guide_lanes(*d, 8, w, guide).0[0]);
            println!(
                "shape noise 8 octaves: {plain:.0} ns, with {guide} guide octaves {guided:.0} ns per lane group"
            );
        }
    }

    /// A lane group with random steering, depths, targets and masks around random directions.
    fn random_input(k: u64) -> FilterInput {
        let unit = |h: u64| (h >> 40) as f32 / (1u64 << 24) as f32;
        let dirs: [DVec3; LANES] = std::array::from_fn(|l| random_dir(k * 8 + l as u64));
        let mut input = full_input(dirs);
        for l in 0..LANES {
            let h = splitmix64(k * 31 + l as u64);
            let scale = 2.0 * unit(h);
            for axis in 0..3 {
                input.uphill[axis][l] *= scale;
            }
            input.amplitude_m[l] = 200.0 * unit(splitmix64(h));
            input.target[l] = 2.0 * unit(splitmix64(h ^ 1)) - 1.0;
            input.mask[l] = unit(splitmix64(h ^ 2));
        }
        input
    }

    fn filter(sharpness: f64, octaves: u32) -> ErosionFilter {
        let mut params = PlanetParams::default();
        params.terrain.erosion_sharpness = sharpness;
        params.terrain.erosion_octaves = octaves;
        ErosionFilter::new(1, &params.terrain, params.radius_m(), 512)
    }

    /// `|E| <= 2 A` whatever the inputs (the telescoped bound), dropping the octaves from `m` on
    /// moves `E` by at most `2 A_m`, the place stays in -1 to 1, and a lane's result does not
    /// depend on the other lanes.
    #[test]
    fn the_offset_stays_in_the_telescoped_bounds() {
        for sharpness in [0.0, 0.5, 1.0] {
            let f = filter(sharpness, 8);
            for k in 0..20_000u64 {
                let input = random_input(k);
                let all = f.apply(&input, 8);
                for l in 0..LANES {
                    let a = f64::from(input.amplitude_m[l]);
                    assert!(all.offset_m[l].abs() <= 2.0 * a * (1.0 + 1e-5) + 1e-4);
                    assert!((-1.0..=1.0).contains(&all.place[l]));
                }
                for m in 1..8 {
                    let fewer = f.apply(&input, m);
                    for l in 0..LANES {
                        let a_m = f64::from(input.amplitude_m[l]) * f.octaves[m].share;
                        let d = (all.offset_m[l] - fewer.offset_m[l]).abs();
                        assert!(
                            d <= 2.0 * a_m * (1.0 + 1e-5) + 1e-4,
                            "{m}: {d} against {a_m}"
                        );
                    }
                }
                let lane = k as usize % LANES;
                let alone = FilterInput {
                    dirs: [input.dirs[lane]; LANES],
                    uphill: input.uphill.map(|axis| [axis[lane]; LANES]),
                    amplitude_m: [input.amplitude_m[lane]; LANES],
                    target: [input.target[lane]; LANES],
                    mask: [input.mask[lane]; LANES],
                };
                let single = f.apply(&alone, 8);
                assert_eq!(single.offset_m[0].to_bits(), all.offset_m[lane].to_bits());
                assert_eq!(single.place[0].to_bits(), all.place[lane].to_bits());
            }
        }
    }

    /// On a synthetic cone (steering straight up the cone, full mask, a fade target that varies
    /// around it within -0.3 to 0.3) the gullies run down its flanks: along contours around the
    /// apex the offset rises and falls, the ridge value (the place) is positive at the
    /// pronounced maxima of the shaped profile (spurs) and negative at its minima (gullies), and
    /// it correlates with the offset.
    #[test]
    fn the_ridge_value_is_positive_on_spurs_and_negative_in_gullies_on_a_cone() {
        let f = filter(0.5, 4);
        let radius_m = PlanetParams::default().radius_m();
        let apex = DVec3::new(0.3, 0.8, 0.52).normalize();
        let (east, north) = {
            let e = DVec3::Y.cross(apex).normalize();
            (e, apex.cross(e))
        };
        let (mut spurs, mut gullies, mut wrong) = (0, 0, 0);
        let (mut sum_e, mut sum_p, mut sum_ee, mut sum_pp, mut sum_ep, mut n) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for ring_m in [2_000.0, 3_500.0, 5_000.0] {
            let count = 4096;
            // A square contour around the apex (four straight sides, no trigonometry, D13).
            let at = |k: usize| {
                let t = k as f64 / count as f64 * 4.0;
                let (q, r) = (t.floor() as i32, t - t.floor());
                let (x, y) = match q {
                    0 => (1.0, 2.0 * r - 1.0),
                    1 => (1.0 - 2.0 * r, 1.0),
                    2 => (-1.0, 1.0 - 2.0 * r),
                    _ => (2.0 * r - 1.0, -1.0),
                };
                (apex + (east * x + north * y) * (ring_m / radius_m)).normalize()
            };
            let mut values = Vec::with_capacity(count);
            for k in 0..count {
                let dir = at(k);
                let up_cone = (apex - dir * dir.dot(apex)).normalize() * 0.6;
                let target = 0.6 * (k as f32 / count as f32 - 0.5);
                let input = FilterInput {
                    dirs: [dir; LANES],
                    uphill: [
                        [up_cone.x as f32; LANES],
                        [up_cone.y as f32; LANES],
                        [up_cone.z as f32; LANES],
                    ],
                    amplitude_m: [60.0; LANES],
                    target: [target; LANES],
                    mask: [1.0; LANES],
                };
                let out = f.apply(&input, 4);
                // The profile shaped around the fade target: `E + A t`.
                let shaped = out.offset_m[0] + 60.0 * f64::from(target);
                values.push((out.offset_m[0], f64::from(out.place[0]), shaped));
            }
            for k in 0..count {
                let (e, p, shaped) = values[k];
                let before = values[(k + count - 1) % count].2;
                let after = values[(k + 1) % count].2;
                if shaped > before && shaped > after && shaped > 18.0 {
                    spurs += 1;
                    wrong += usize::from(p <= 0.0);
                } else if shaped < before && shaped < after && shaped < -18.0 {
                    gullies += 1;
                    wrong += usize::from(p >= 0.0);
                }
                sum_e += e;
                sum_p += p;
                sum_ee += e * e;
                sum_pp += p * p;
                sum_ep += e * p;
                n += 1.0;
            }
        }
        let cov = sum_ep / n - sum_e / n * sum_p / n;
        let var_e = sum_ee / n - (sum_e / n) * (sum_e / n);
        let var_p = sum_pp / n - (sum_p / n) * (sum_p / n);
        let correlation = cov / (var_e * var_p).sqrt();
        println!(
            "cone contours: {spurs} spurs, {gullies} gullies, {wrong} with the wrong sign, correlation {correlation:.3}"
        );
        assert!(spurs > 20 && gullies > 20, "{spurs} {gullies}");
        assert!(wrong * 20 <= spurs + gullies, "{wrong}");
        assert!(correlation > 0.7, "{correlation}");
    }

    /// Against exact decades, `log10(2)` and `log10(3)` to 17 digits (no platform logarithm in
    /// the crate, D13).
    #[test]
    fn the_log_series_matches_the_true_logarithm() {
        for (x, exact) in [
            (1e-3, -3.0),
            (1.0, 0.0),
            (1e30, 30.0),
            (2.0, std::f64::consts::LOG10_2),
            (3.0, 0.477_121_254_719_662_4),
            (0.5, -std::f64::consts::LOG10_2),
            (3e6, 6.477_121_254_719_662),
        ] {
            assert!((log10_series(x) - exact).abs() < 1e-12, "{x}");
        }
    }

    /// The triangle pair normalised is a continuous unit phasor whose angle grows a quarter turn
    /// per quarter period, exactly at the eighths (the cosines written out).
    #[test]
    fn the_triangle_pair_turns_like_a_phasor() {
        let unit = |x: f32| {
            let (c, s) = triangle_pair(x);
            let len = (c * c + s * s).sqrt();
            assert!((std::f32::consts::FRAC_1_SQRT_2 - 1e-6..=1.0 + 1e-6).contains(&len));
            (c / len, s / len)
        };
        let mut last = unit(-2.0);
        for k in -20_000..20_000 {
            let x = k as f32 * 1e-4;
            let v = unit(x);
            assert!(
                (v.0 - last.0).abs() < 1e-3 && (v.1 - last.1).abs() < 1e-3,
                "{x}"
            );
            last = v;
        }
        let h = std::f32::consts::FRAC_1_SQRT_2;
        for (eighth, cosine, sine) in [
            (0, 1.0, 0.0),
            (1, h, h),
            (2, 0.0, 1.0),
            (3, -h, h),
            (4, -1.0, 0.0),
            (5, -h, -h),
            (6, 0.0, -1.0),
            (7, h, -h),
        ] {
            let (c, s) = unit(eighth as f32 / 8.0 + 3.0);
            assert!(
                (c - cosine).abs() < 1e-5 && (s - sine).abs() < 1e-5,
                "{eighth}"
            );
        }
    }
}
