//! OpenSimplex2S 3D (the smooth variant, D27) evaluated four points at a time, bit identical to
//! fastnoise-lite (D13).
//!
//! Vendored from fastnoise-lite 1.1.1 (<https://github.com/Auburn/FastNoiseLite>), Copyright (c)
//! 2023 Jordan Peck and contributors, MIT: `single_open_simplex_2s_3d`, `grad_coord_3d`,
//! `fast_floor`, the default 3D rotation of `transform_noise_coordinate_3d` and `GRADIENTS_3D`.
//! Every lane performs the crate's operations in the crate's order (f64 rotation and floor, f32
//! falloffs, gradients and sum), so a lane equals `FastNoiseLite::get_noise_3d` with frequency 1,
//! fractal type `None` and noise type `OpenSimplex2S` bit for bit
//! (`lanes_match_fastnoise_lite_bit_for_bit`). Two things differ from the crate: the branches on
//! the falloff signs are selects, so every contribution is evaluated and the inactive ones add
//! `0.0` (which leaves the sum unchanged except the sign of an exact zero, absorbed by the octave
//! sum in `height`, which starts at `+0.0`), and the four lanes are plain arrays that the compiler
//! turns into 128 bit vector operations. On random points the four lanes cost about half of four
//! crate calls (measured 143 against 300 ns per seven octave node on an M1).

/// Points evaluated per call: the f32 width of a 128 bit vector register.
pub(crate) const LANES: usize = 4;

const PRIME_X: i32 = 501125321;
const PRIME_Y: i32 = 1136930381;
const PRIME_Z: i32 = 1720413743;
const PRIME_X_2: i32 = PRIME_X.wrapping_mul(2);
const PRIME_Y_2: i32 = PRIME_Y.wrapping_mul(2);
const PRIME_Z_2: i32 = PRIME_Z.wrapping_mul(2);
const HASH_MULTIPLIER: i32 = 0x27d4eb2d;
const SECOND_LATTICE_SEED_OFFSET: i32 = 1293373;
/// The crate's literal, kept verbatim; it rounds to the same f32 as in the crate.
#[allow(clippy::excessive_precision)]
const NORMALISATION: f32 = 9.046026385208288;

#[rustfmt::skip]
const GRADIENTS_3D: [f32; 256] = [
    0., 1., 1., 0.,  0.,-1., 1., 0.,  0., 1.,-1., 0.,  0.,-1.,-1., 0.,
    1., 0., 1., 0., -1., 0., 1., 0.,  1., 0.,-1., 0., -1., 0.,-1., 0.,
    1., 1., 0., 0., -1., 1., 0., 0.,  1.,-1., 0., 0., -1.,-1., 0., 0.,
    0., 1., 1., 0.,  0.,-1., 1., 0.,  0., 1.,-1., 0.,  0.,-1.,-1., 0.,
    1., 0., 1., 0., -1., 0., 1., 0.,  1., 0.,-1., 0., -1., 0.,-1., 0.,
    1., 1., 0., 0., -1., 1., 0., 0.,  1.,-1., 0., 0., -1.,-1., 0., 0.,
    0., 1., 1., 0.,  0.,-1., 1., 0.,  0., 1.,-1., 0.,  0.,-1.,-1., 0.,
    1., 0., 1., 0., -1., 0., 1., 0.,  1., 0.,-1., 0., -1., 0.,-1., 0.,
    1., 1., 0., 0., -1., 1., 0., 0.,  1.,-1., 0., 0., -1.,-1., 0., 0.,
    0., 1., 1., 0.,  0.,-1., 1., 0.,  0., 1.,-1., 0.,  0.,-1.,-1., 0.,
    1., 0., 1., 0., -1., 0., 1., 0.,  1., 0.,-1., 0., -1., 0.,-1., 0.,
    1., 1., 0., 0., -1., 1., 0., 0.,  1.,-1., 0., 0., -1.,-1., 0., 0.,
    0., 1., 1., 0.,  0.,-1., 1., 0.,  0., 1.,-1., 0.,  0.,-1.,-1., 0.,
    1., 0., 1., 0., -1., 0., 1., 0.,  1., 0.,-1., 0., -1., 0.,-1., 0.,
    1., 1., 0., 0., -1., 1., 0., 0.,  1.,-1., 0., 0., -1.,-1., 0., 0.,
    1., 1., 0., 0.,  0.,-1., 1., 0., -1., 1., 0., 0.,  0.,-1.,-1., 0.,
];

type F = [f32; LANES];
type I = [i32; LANES];
type M = [bool; LANES];

#[inline(always)]
fn fast_floor(f: f64) -> i32 {
    if f >= 0. { f as i32 } else { f as i32 - 1 }
}

#[inline(always)]
fn add_masked(v: &I, mask: &I, prime: i32) -> I {
    std::array::from_fn(|l| v[l].wrapping_add(mask[l] & prime))
}

#[inline(always)]
fn add(v: &I, prime: i32) -> I {
    std::array::from_fn(|l| v[l].wrapping_add(prime))
}

#[inline(always)]
fn not(m: &I) -> I {
    std::array::from_fn(|l| !m[l])
}

#[inline(always)]
fn sub(a: &F, b: &F) -> F {
    std::array::from_fn(|l| a[l] - b[l])
}

#[inline(always)]
fn plus(a: &F, b: &F) -> F {
    std::array::from_fn(|l| a[l] + b[l])
}

#[inline(always)]
fn plus3(a: &F, b: &F, c: &F) -> F {
    std::array::from_fn(|l| a[l] + b[l] + c[l])
}

#[inline(always)]
fn positive(a: &F) -> M {
    std::array::from_fn(|l| a[l] > 0.)
}

#[inline(always)]
fn both(a: &M, b: &M) -> M {
    std::array::from_fn(|l| a[l] && b[l])
}

#[inline(always)]
fn neither(a: &M) -> M {
    std::array::from_fn(|l| !a[l])
}

/// `value += a^4 (g . d)` on the lanes where `mask` holds and `a > 0`; the other lanes add `0.0`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn contribute(value: &mut F, mask: M, a: F, seed: i32, xp: I, yp: I, zp: I, xd: F, yd: F, zd: F) {
    for l in 0..LANES {
        let hash = (seed ^ xp[l] ^ yp[l] ^ zp[l]).wrapping_mul(HASH_MULTIPLIER);
        let hash = hash ^ (hash >> 15);
        let hash = (hash & (63 << 2)) as usize;
        let g = xd[l] * GRADIENTS_3D[hash]
            + yd[l] * GRADIENTS_3D[hash | 1]
            + zd[l] * GRADIENTS_3D[hash | 2];
        let term = (a[l] * a[l]) * (a[l] * a[l]) * g;
        value[l] += if mask[l] && a[l] > 0. { term } else { 0.0 };
    }
}

/// OpenSimplex2S 3D at four points for `seed`, in -1 to 1 per lane, as fastnoise-lite's
/// `get_noise_3d` (frequency 1, no fractal) computes it.
#[inline]
pub(crate) fn open_simplex_2s_3d(
    seed: i32,
    xs: [f64; LANES],
    ys: [f64; LANES],
    zs: [f64; LANES],
) -> F {
    let seed2 = seed + SECOND_LATTICE_SEED_OFFSET;
    let mut i = [0i32; LANES];
    let mut j = [0i32; LANES];
    let mut k = [0i32; LANES];
    let mut xi = [0f32; LANES];
    let mut yi = [0f32; LANES];
    let mut zi = [0f32; LANES];
    for l in 0..LANES {
        // The crate's default 3D rotation (not a skew), applied in f64 before the lattice floor.
        let r = (xs[l] + ys[l] + zs[l]) * (2. / 3.);
        let x = r - xs[l];
        let y = r - ys[l];
        let z = r - zs[l];
        let fi = fast_floor(x);
        let fj = fast_floor(y);
        let fk = fast_floor(z);
        xi[l] = (x - f64::from(fi)) as f32;
        yi[l] = (y - f64::from(fj)) as f32;
        zi[l] = (z - f64::from(fk)) as f32;
        i[l] = fi.wrapping_mul(PRIME_X);
        j[l] = fj.wrapping_mul(PRIME_Y);
        k[l] = fk.wrapping_mul(PRIME_Z);
    }
    let mut xm = [0i32; LANES];
    let mut ym = [0i32; LANES];
    let mut zm = [0i32; LANES];
    let mut x0 = [0f32; LANES];
    let mut y0 = [0f32; LANES];
    let mut z0 = [0f32; LANES];
    let mut x1 = [0f32; LANES];
    let mut y1 = [0f32; LANES];
    let mut z1 = [0f32; LANES];
    let mut a0 = [0f32; LANES];
    let mut a1 = [0f32; LANES];
    for l in 0..LANES {
        xm[l] = (-0.5 - xi[l]) as i32;
        ym[l] = (-0.5 - yi[l]) as i32;
        zm[l] = (-0.5 - zi[l]) as i32;
        x0[l] = xi[l] + xm[l] as f32;
        y0[l] = yi[l] + ym[l] as f32;
        z0[l] = zi[l] + zm[l] as f32;
        a0[l] = 0.75 - x0[l] * x0[l] - y0[l] * y0[l] - z0[l] * z0[l];
        x1[l] = xi[l] - 0.5;
        y1[l] = yi[l] - 0.5;
        z1[l] = zi[l] - 0.5;
        a1[l] = 0.75 - x1[l] * x1[l] - y1[l] * y1[l] - z1[l] * z1[l];
    }

    // The two nearest lattice points of the two grids always contribute.
    let ix = add_masked(&i, &xm, PRIME_X);
    let jy = add_masked(&j, &ym, PRIME_Y);
    let kz = add_masked(&k, &zm, PRIME_Z);
    let mut value = [0f32; LANES];
    for l in 0..LANES {
        let hash = (seed ^ ix[l] ^ jy[l] ^ kz[l]).wrapping_mul(HASH_MULTIPLIER);
        let hash = hash ^ (hash >> 15);
        let hash = (hash & (63 << 2)) as usize;
        let g = x0[l] * GRADIENTS_3D[hash]
            + y0[l] * GRADIENTS_3D[hash | 1]
            + z0[l] * GRADIENTS_3D[hash | 2];
        value[l] = (a0[l] * a0[l]) * (a0[l] * a0[l]) * g;
    }
    let i1 = add(&i, PRIME_X);
    let j1 = add(&j, PRIME_Y);
    let k1 = add(&k, PRIME_Z);
    for l in 0..LANES {
        let hash = (seed2 ^ i1[l] ^ j1[l] ^ k1[l]).wrapping_mul(HASH_MULTIPLIER);
        let hash = hash ^ (hash >> 15);
        let hash = (hash & (63 << 2)) as usize;
        let g = x1[l] * GRADIENTS_3D[hash]
            + y1[l] * GRADIENTS_3D[hash | 1]
            + z1[l] * GRADIENTS_3D[hash | 2];
        value[l] += (a1[l] * a1[l]) * (a1[l] * a1[l]) * g;
    }

    let mut xf0 = [0f32; LANES];
    let mut yf0 = [0f32; LANES];
    let mut zf0 = [0f32; LANES];
    let mut xf1 = [0f32; LANES];
    let mut yf1 = [0f32; LANES];
    let mut zf1 = [0f32; LANES];
    let mut xo = [0f32; LANES];
    let mut yo = [0f32; LANES];
    let mut zo = [0f32; LANES];
    for l in 0..LANES {
        xf0[l] = ((xm[l] | 1) << 1) as f32 * x1[l];
        yf0[l] = ((ym[l] | 1) << 1) as f32 * y1[l];
        zf0[l] = ((zm[l] | 1) << 1) as f32 * z1[l];
        xf1[l] = (-2 - (xm[l] << 2)) as f32 * x1[l] - 1.;
        yf1[l] = (-2 - (ym[l] << 2)) as f32 * y1[l] - 1.;
        zf1[l] = (-2 - (zm[l] << 2)) as f32 * z1[l] - 1.;
        xo[l] = (xm[l] | 1) as f32;
        yo[l] = (ym[l] | 1) as f32;
        zo[l] = (zm[l] | 1) as f32;
    }
    let x0o = sub(&x0, &xo);
    let y0o = sub(&y0, &yo);
    let z0o = sub(&z0, &zo);
    let x1o = plus(&xo, &x1);
    let y1o = plus(&yo, &y1);
    let z1o = plus(&zo, &z1);
    let ixn = add_masked(&i, &not(&xm), PRIME_X);
    let jyn = add_masked(&j, &not(&ym), PRIME_Y);
    let kzn = add_masked(&k, &not(&zm), PRIME_Z);
    let ix2 = add_masked(&i, &xm, PRIME_X_2);
    let jy2 = add_masked(&j, &ym, PRIME_Y_2);
    let kz2 = add_masked(&k, &zm, PRIME_Z_2);

    // The crate's branch tree in its order: each `else` arm becomes the negated mask.
    let a2 = plus(&xf0, &a0);
    let m2 = positive(&a2);
    let not2 = neither(&m2);
    let a3 = plus3(&yf0, &zf0, &a0);
    let a4 = plus(&xf1, &a1);
    contribute(&mut value, m2, a2, seed, ixn, jy, kz, x0o, y0, z0);
    contribute(&mut value, not2, a3, seed, ix, jyn, kzn, x0, y0o, z0o);
    contribute(&mut value, not2, a4, seed2, ix2, j1, k1, x1o, y1, z1);
    let skip5 = both(&not2, &positive(&a4));

    let a6 = plus(&yf0, &a0);
    let m6 = positive(&a6);
    let not6 = neither(&m6);
    let a7 = plus3(&xf0, &zf0, &a0);
    let a8 = plus(&yf1, &a1);
    contribute(&mut value, m6, a6, seed, ix, jyn, kz, x0, y0o, z0);
    contribute(&mut value, not6, a7, seed, ixn, jy, kzn, x0o, y0, z0o);
    contribute(&mut value, not6, a8, seed2, i1, jy2, k1, x1, y1o, z1);
    let skip9 = both(&not6, &positive(&a8));

    let aa = plus(&zf0, &a0);
    let ma = positive(&aa);
    let nota = neither(&ma);
    let ab = plus3(&xf0, &yf0, &a0);
    let ac = plus(&zf1, &a1);
    contribute(&mut value, ma, aa, seed, ix, jy, kzn, x0, y0, z0o);
    contribute(&mut value, nota, ab, seed, ixn, jyn, kz, x0o, y0o, z0);
    contribute(&mut value, nota, ac, seed2, i1, j1, kz2, x1, y1, z1o);
    let skipd = both(&nota, &positive(&ac));

    let a5 = plus3(&yf1, &zf1, &a1);
    contribute(
        &mut value,
        neither(&skip5),
        a5,
        seed2,
        i1,
        jy2,
        kz2,
        x1,
        y1o,
        z1o,
    );
    let a9 = plus3(&xf1, &zf1, &a1);
    contribute(
        &mut value,
        neither(&skip9),
        a9,
        seed2,
        ix2,
        j1,
        kz2,
        x1o,
        y1,
        z1o,
    );
    let ad = plus3(&xf1, &yf1, &a1);
    contribute(
        &mut value,
        neither(&skipd),
        ad,
        seed2,
        ix2,
        jy2,
        k1,
        x1o,
        y1o,
        z1,
    );

    std::array::from_fn(|l| value[l] * NORMALISATION)
}

#[cfg(test)]
mod tests {
    use fastnoise_lite::{FastNoiseLite, FractalType, NoiseType};

    use super::*;
    use crate::seed::splitmix64;

    fn crate_kernel(seed: i32) -> FastNoiseLite {
        let mut noise = FastNoiseLite::with_seed(seed);
        noise.set_noise_type(Some(NoiseType::OpenSimplex2S));
        noise.set_frequency(Some(1.0));
        noise.set_fractal_type(Some(FractalType::None));
        noise
    }

    /// A uniform value in `-extent` to `extent` from a hash.
    fn coordinate(hash: u64, extent: f64) -> f64 {
        ((hash >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) * extent
    }

    #[test]
    fn lanes_match_fastnoise_lite_bit_for_bit() {
        let mut checked = 0u64;
        let mut zero_sign_differences = 0u64;
        // Extents from a face sized lattice cell to the finest octave of a 600 km planet.
        for (case, extent) in [(0u64, 2.0), (1, 50.0), (2, 1.0e4), (3, 1.0e7)] {
            for seed in [0i32, 1, 7_777_777, (1 << 30) - 1 + 11] {
                let kernel = crate_kernel(seed);
                for group in 0..50_000u64 {
                    let base = splitmix64(group ^ (case << 40) ^ (seed as u64) << 44);
                    let xs: [f64; LANES] =
                        std::array::from_fn(|l| coordinate(splitmix64(base + l as u64), extent));
                    let ys: [f64; LANES] = std::array::from_fn(|l| {
                        coordinate(splitmix64(base + 10 + l as u64), extent)
                    });
                    let zs: [f64; LANES] = std::array::from_fn(|l| {
                        coordinate(splitmix64(base + 20 + l as u64), extent)
                    });
                    let lanes = open_simplex_2s_3d(seed, xs, ys, zs);
                    for l in 0..LANES {
                        let reference = kernel.get_noise_3d(xs[l], ys[l], zs[l]);
                        if reference.to_bits() != lanes[l].to_bits() {
                            assert!(
                                reference == 0.0 && lanes[l] == 0.0,
                                "seed {seed} at ({}, {}, {}): crate {reference:e}, lanes {:e}",
                                xs[l],
                                ys[l],
                                zs[l],
                                lanes[l]
                            );
                            zero_sign_differences += 1;
                        }
                        checked += 1;
                    }
                }
            }
        }
        println!(
            "{checked} points bit identical ({zero_sign_differences} differ in the sign of zero)"
        );
        assert!(checked >= 3_000_000);
    }

    #[test]
    fn lanes_are_independent() {
        let seed = 1234;
        let xs = [0.1, 7.3, -2.2, 100.5];
        let ys = [0.7, -1.1, 3.9, -40.25];
        let zs = [2.5, 0.0, -9.75, 12.125];
        let together = open_simplex_2s_3d(seed, xs, ys, zs);
        for l in 0..LANES {
            let alone = open_simplex_2s_3d(seed, [xs[l]; LANES], [ys[l]; LANES], [zs[l]; LANES]);
            assert_eq!(alone, [together[l]; LANES]);
        }
    }
}
