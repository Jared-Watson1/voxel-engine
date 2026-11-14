//! OpenSimplex2 3D, the smooth variant for the height octaves (D27) and the fast variant for the
//! detail noise, evaluated four points at a time, bit identical to fastnoise-lite (D13).
//!
//! Vendored from fastnoise-lite 1.1.1 (<https://github.com/Auburn/FastNoiseLite>), Copyright (c)
//! 2023 Jordan Peck and contributors, MIT: `single_open_simplex_2s_3d`, `single_open_simplex_2`,
//! `grad_coord_3d`, `fast_floor`, `fast_round`, the default 3D rotation of
//! `transform_noise_coordinate_3d` and `GRADIENTS_3D`. Every lane performs the crate's operations
//! in the crate's order (f64 rotation and lattice rounding, f32 falloffs, gradients and sum), so a
//! lane equals `FastNoiseLite::get_noise_3d` with frequency 1 and fractal type `None` bit for bit
//! (`lanes_match_fastnoise_lite_bit_for_bit`). Two things differ from the crate: the branches on
//! the falloff signs and on the nearest axis are selects, so every contribution is evaluated and
//! the inactive ones add `0.0` (which leaves the sum unchanged except the sign of an exact zero,
//! absorbed by the octave sum in `height`, which starts at `+0.0`, and by the detail's `base + d`
//! whose `base` is never `-0.0`), and the four lanes are plain arrays that the compiler turns into
//! 128 bit vector operations. On random points the four lanes cost about half of four crate calls
//! (measured 143 against 300 ns per seven octave node on an M1).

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
/// The crate's literals, kept verbatim; each rounds to the same f32 as in the crate.
#[allow(clippy::excessive_precision)]
const NORMALISATION: f32 = 9.046026385208288;
#[allow(clippy::excessive_precision)]
const FAST_NORMALISATION: f32 = 32.69428253173828125;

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
fn fast_round(f: f64) -> i32 {
    if f >= 0. {
        (f + 0.5) as i32
    } else {
        (f - 0.5) as i32
    }
}

/// The crate's default 3D rotation (not a skew), applied in f64 before the lattice rounding.
#[inline(always)]
fn rotate(x: f64, y: f64, z: f64) -> (f64, f64, f64) {
    let r = (x + y + z) * (2. / 3.);
    (r - x, r - y, r - z)
}

/// Gradient dot product of lattice point `(xp, yp, zp)` (primed coordinates) for `seed`.
#[inline(always)]
fn grad(seed: i32, xp: i32, yp: i32, zp: i32, xd: f32, yd: f32, zd: f32) -> f32 {
    let hash = (seed ^ xp ^ yp ^ zp).wrapping_mul(HASH_MULTIPLIER);
    let hash = hash ^ (hash >> 15);
    let hash = (hash & (63 << 2)) as usize;
    xd * GRADIENTS_3D[hash] + yd * GRADIENTS_3D[hash | 1] + zd * GRADIENTS_3D[hash | 2]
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
        let g = grad(seed, xp[l], yp[l], zp[l], xd[l], yd[l], zd[l]);
        let term = (a[l] * a[l]) * (a[l] * a[l]) * g;
        value[l] += if mask[l] && a[l] > 0. { term } else { 0.0 };
    }
}

/// OpenSimplex2 3D (the fast variant) at four points for `seed`, in -1 to 1 per lane, as
/// fastnoise-lite's `get_noise_3d` (frequency 1, no fractal) computes it: two passes over two
/// offset rotated cube grids, each adding the nearest lattice point and the neighbour along the
/// largest offset axis. The crate picks that axis with `if` chains; here the three candidates are
/// masked by mutually exclusive selections.
#[inline]
pub(crate) fn open_simplex_2_3d(
    seed: i32,
    xs: [f64; LANES],
    ys: [f64; LANES],
    zs: [f64; LANES],
) -> F {
    let mut i = [0i32; LANES];
    let mut j = [0i32; LANES];
    let mut k = [0i32; LANES];
    let mut x0 = [0f32; LANES];
    let mut y0 = [0f32; LANES];
    let mut z0 = [0f32; LANES];
    let mut xs_sign = [0i32; LANES];
    let mut ys_sign = [0i32; LANES];
    let mut zs_sign = [0i32; LANES];
    let mut ax0 = [0f32; LANES];
    let mut ay0 = [0f32; LANES];
    let mut az0 = [0f32; LANES];
    let mut a = [0f32; LANES];
    for l in 0..LANES {
        let (x, y, z) = rotate(xs[l], ys[l], zs[l]);
        let ri = fast_round(x);
        let rj = fast_round(y);
        let rk = fast_round(z);
        x0[l] = (x - f64::from(ri)) as f32;
        y0[l] = (y - f64::from(rj)) as f32;
        z0[l] = (z - f64::from(rk)) as f32;
        xs_sign[l] = (-1. - x0[l]) as i32 | 1;
        ys_sign[l] = (-1. - y0[l]) as i32 | 1;
        zs_sign[l] = (-1. - z0[l]) as i32 | 1;
        ax0[l] = xs_sign[l] as f32 * -x0[l];
        ay0[l] = ys_sign[l] as f32 * -y0[l];
        az0[l] = zs_sign[l] as f32 * -z0[l];
        i[l] = ri.wrapping_mul(PRIME_X);
        j[l] = rj.wrapping_mul(PRIME_Y);
        k[l] = rk.wrapping_mul(PRIME_Z);
        a[l] = (0.6 - x0[l] * x0[l]) - (y0[l] * y0[l] + z0[l] * z0[l]);
    }
    let mut value = [0f32; LANES];
    let mut pass_seed = seed;
    for pass in 0..2 {
        for l in 0..LANES {
            let term = (a[l] * a[l])
                * (a[l] * a[l])
                * grad(pass_seed, i[l], j[l], k[l], x0[l], y0[l], z0[l]);
            value[l] += if a[l] > 0. { term } else { 0.0 };
        }
        for l in 0..LANES {
            let along_x = ax0[l] >= ay0[l] && ax0[l] >= az0[l];
            let along_y = !along_x && ay0[l] > ax0[l] && ay0[l] >= az0[l];
            let along_z = !along_x && !along_y;
            let bx = a[l] + ax0[l] + ax0[l];
            let by = a[l] + ay0[l] + ay0[l];
            let bz = a[l] + az0[l] + az0[l];
            let (bx1, by1, bz1) = (bx - 1., by - 1., bz - 1.);
            let gx = grad(
                pass_seed,
                i[l].wrapping_sub(xs_sign[l].wrapping_mul(PRIME_X)),
                j[l],
                k[l],
                x0[l] + xs_sign[l] as f32,
                y0[l],
                z0[l],
            );
            let gy = grad(
                pass_seed,
                i[l],
                j[l].wrapping_sub(ys_sign[l].wrapping_mul(PRIME_Y)),
                k[l],
                x0[l],
                y0[l] + ys_sign[l] as f32,
                z0[l],
            );
            let gz = grad(
                pass_seed,
                i[l],
                j[l],
                k[l].wrapping_sub(zs_sign[l].wrapping_mul(PRIME_Z)),
                x0[l],
                y0[l],
                z0[l] + zs_sign[l] as f32,
            );
            value[l] += if along_x && bx > 1. {
                (bx1 * bx1) * (bx1 * bx1) * gx
            } else {
                0.0
            };
            value[l] += if along_y && by > 1. {
                (by1 * by1) * (by1 * by1) * gy
            } else {
                0.0
            };
            value[l] += if along_z && bz > 1. {
                (bz1 * bz1) * (bz1 * bz1) * gz
            } else {
                0.0
            };
        }
        if pass == 1 {
            break;
        }
        for l in 0..LANES {
            ax0[l] = 0.5 - ax0[l];
            ay0[l] = 0.5 - ay0[l];
            az0[l] = 0.5 - az0[l];
            x0[l] = xs_sign[l] as f32 * ax0[l];
            y0[l] = ys_sign[l] as f32 * ay0[l];
            z0[l] = zs_sign[l] as f32 * az0[l];
            a[l] = a[l] + (0.75 - ax0[l]) - (ay0[l] + az0[l]);
            i[l] = i[l].wrapping_add((xs_sign[l] >> 1) & PRIME_X);
            j[l] = j[l].wrapping_add((ys_sign[l] >> 1) & PRIME_Y);
            k[l] = k[l].wrapping_add((zs_sign[l] >> 1) & PRIME_Z);
            xs_sign[l] = -xs_sign[l];
            ys_sign[l] = -ys_sign[l];
            zs_sign[l] = -zs_sign[l];
        }
        pass_seed = !pass_seed;
    }
    std::array::from_fn(|l| value[l] * FAST_NORMALISATION)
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
        let (x, y, z) = rotate(xs[l], ys[l], zs[l]);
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
        let g = grad(seed, ix[l], jy[l], kz[l], x0[l], y0[l], z0[l]);
        value[l] = (a0[l] * a0[l]) * (a0[l] * a0[l]) * g;
    }
    let i1 = add(&i, PRIME_X);
    let j1 = add(&j, PRIME_Y);
    let k1 = add(&k, PRIME_Z);
    for l in 0..LANES {
        let g = grad(seed2, i1[l], j1[l], k1[l], x1[l], y1[l], z1[l]);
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

/// Value and gradient sums for four lanes, in the rotated lattice coordinates of the kernels.
/// `grad[c][l]` is the derivative along rotated axis `c`.
#[allow(dead_code)] // consumed by the erosion filter of D54
struct Accum {
    value: F,
    grad: [F; 3],
}

#[allow(dead_code)]
impl Accum {
    fn new() -> Self {
        Accum {
            value: [0.0; LANES],
            grad: [[0.0; LANES]; 3],
        }
    }

    /// Adds `a^4 (g . d)` and its gradient `a^4 g - 8 a^3 (g . d) d` for the lattice point at
    /// offset `d` with falloff `a = r2 - |d|^2`, on lane `l` when `active` holds and nothing
    /// otherwise. `first` replaces the lane's value instead of adding, as the value kernel's first
    /// contribution does (the two differ only in the sign of an exact zero).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        l: usize,
        active: bool,
        first: bool,
        a: f32,
        seed: i32,
        xp: i32,
        yp: i32,
        zp: i32,
        d: [f32; 3],
    ) {
        let g = grad(seed, xp, yp, zp, d[0], d[1], d[2]);
        let a2 = a * a;
        let a4 = a2 * a2;
        let term = a4 * g;
        if first {
            self.value[l] = term;
        } else {
            self.value[l] += if active { term } else { 0.0 };
        }
        let hash = (seed ^ xp ^ yp ^ zp).wrapping_mul(HASH_MULTIPLIER);
        let hash = hash ^ (hash >> 15);
        let hash = (hash & (63 << 2)) as usize;
        let gv = [
            GRADIENTS_3D[hash],
            GRADIENTS_3D[hash | 1],
            GRADIENTS_3D[hash | 2],
        ];
        let k = 8.0 * (a2 * a) * g;
        for c in 0..3 {
            let step = a4 * gv[c] - k * d[c];
            self.grad[c][l] += if active { step } else { 0.0 };
        }
    }

    /// Scales by `norm` and maps the gradient from the rotated lattice axes back to the caller's
    /// axes: the transpose of `rotate`, `(2/3) (g0 + g1 + g2) - g_c`.
    fn finish(self, norm: f32) -> (F, [F; 3]) {
        let value = std::array::from_fn(|l| self.value[l] * norm);
        let mut out = [[0.0; LANES]; 3];
        for l in 0..LANES {
            let g = [
                self.grad[0][l] * norm,
                self.grad[1][l] * norm,
                self.grad[2][l] * norm,
            ];
            let s = (g[0] + g[1] + g[2]) * (2. / 3.);
            for (out_axis, g_axis) in out.iter_mut().zip(g) {
                out_axis[l] = s - g_axis;
            }
        }
        (value, out)
    }
}

/// `open_simplex_2_3d` with the analytic gradient with respect to the input coordinates, per lane
/// `(value, [d/dx, d/dy, d/dz])`. The value is bit identical to the value kernel (test
/// `gradient_kernels_return_the_value_kernels_bits`). Frequency is the caller's: for noise of
/// `p * f` the gradient with respect to `p` is `f` times this gradient (D54, D29).
#[inline]
#[allow(dead_code)] // consumed by the erosion filter of D54
pub(crate) fn open_simplex_2_3d_grad(
    seed: i32,
    xs: [f64; LANES],
    ys: [f64; LANES],
    zs: [f64; LANES],
) -> (F, [F; 3]) {
    let mut acc = Accum::new();
    for l in 0..LANES {
        let (x, y, z) = rotate(xs[l], ys[l], zs[l]);
        let ri = fast_round(x);
        let rj = fast_round(y);
        let rk = fast_round(z);
        let mut x0 = (x - f64::from(ri)) as f32;
        let mut y0 = (y - f64::from(rj)) as f32;
        let mut z0 = (z - f64::from(rk)) as f32;
        let mut xs_sign = (-1. - x0) as i32 | 1;
        let mut ys_sign = (-1. - y0) as i32 | 1;
        let mut zs_sign = (-1. - z0) as i32 | 1;
        let mut ax0 = xs_sign as f32 * -x0;
        let mut ay0 = ys_sign as f32 * -y0;
        let mut az0 = zs_sign as f32 * -z0;
        let mut i = ri.wrapping_mul(PRIME_X);
        let mut j = rj.wrapping_mul(PRIME_Y);
        let mut k = rk.wrapping_mul(PRIME_Z);
        let mut a = (0.6 - x0 * x0) - (y0 * y0 + z0 * z0);
        let mut pass_seed = seed;
        for pass in 0..2 {
            acc.add(l, a > 0., false, a, pass_seed, i, j, k, [x0, y0, z0]);
            let along_x = ax0 >= ay0 && ax0 >= az0;
            let along_y = !along_x && ay0 > ax0 && ay0 >= az0;
            let along_z = !along_x && !along_y;
            let bx = a + ax0 + ax0;
            let by = a + ay0 + ay0;
            let bz = a + az0 + az0;
            let (bx1, by1, bz1) = (bx - 1., by - 1., bz - 1.);
            acc.add(
                l,
                along_x && bx > 1.,
                false,
                bx1,
                pass_seed,
                i.wrapping_sub(xs_sign.wrapping_mul(PRIME_X)),
                j,
                k,
                [x0 + xs_sign as f32, y0, z0],
            );
            acc.add(
                l,
                along_y && by > 1.,
                false,
                by1,
                pass_seed,
                i,
                j.wrapping_sub(ys_sign.wrapping_mul(PRIME_Y)),
                k,
                [x0, y0 + ys_sign as f32, z0],
            );
            acc.add(
                l,
                along_z && bz > 1.,
                false,
                bz1,
                pass_seed,
                i,
                j,
                k.wrapping_sub(zs_sign.wrapping_mul(PRIME_Z)),
                [x0, y0, z0 + zs_sign as f32],
            );
            if pass == 1 {
                break;
            }
            ax0 = 0.5 - ax0;
            ay0 = 0.5 - ay0;
            az0 = 0.5 - az0;
            x0 = xs_sign as f32 * ax0;
            y0 = ys_sign as f32 * ay0;
            z0 = zs_sign as f32 * az0;
            a = a + (0.75 - ax0) - (ay0 + az0);
            i = i.wrapping_add((xs_sign >> 1) & PRIME_X);
            j = j.wrapping_add((ys_sign >> 1) & PRIME_Y);
            k = k.wrapping_add((zs_sign >> 1) & PRIME_Z);
            xs_sign = -xs_sign;
            ys_sign = -ys_sign;
            zs_sign = -zs_sign;
            pass_seed = !pass_seed;
        }
    }
    acc.finish(FAST_NORMALISATION)
}

/// `open_simplex_2s_3d` with the analytic gradient with respect to the input coordinates, per lane
/// `(value, [d/dx, d/dy, d/dz])`. The value is bit identical to the value kernel. Frequency is the
/// caller's, as for `open_simplex_2_3d_grad`.
#[inline]
#[allow(dead_code)] // consumed by the erosion filter of D54
pub(crate) fn open_simplex_2s_3d_grad(
    seed: i32,
    xs: [f64; LANES],
    ys: [f64; LANES],
    zs: [f64; LANES],
) -> (F, [F; 3]) {
    let seed2 = seed + SECOND_LATTICE_SEED_OFFSET;
    let mut acc = Accum::new();
    for l in 0..LANES {
        let (x, y, z) = rotate(xs[l], ys[l], zs[l]);
        let fi = fast_floor(x);
        let fj = fast_floor(y);
        let fk = fast_floor(z);
        let xi = (x - f64::from(fi)) as f32;
        let yi = (y - f64::from(fj)) as f32;
        let zi = (z - f64::from(fk)) as f32;
        let i = fi.wrapping_mul(PRIME_X);
        let j = fj.wrapping_mul(PRIME_Y);
        let k = fk.wrapping_mul(PRIME_Z);
        let xm = (-0.5 - xi) as i32;
        let ym = (-0.5 - yi) as i32;
        let zm = (-0.5 - zi) as i32;
        let x0 = xi + xm as f32;
        let y0 = yi + ym as f32;
        let z0 = zi + zm as f32;
        let a0 = 0.75 - x0 * x0 - y0 * y0 - z0 * z0;
        let x1 = xi - 0.5;
        let y1 = yi - 0.5;
        let z1 = zi - 0.5;
        let a1 = 0.75 - x1 * x1 - y1 * y1 - z1 * z1;

        let ix = i.wrapping_add(xm & PRIME_X);
        let jy = j.wrapping_add(ym & PRIME_Y);
        let kz = k.wrapping_add(zm & PRIME_Z);
        acc.add(l, true, true, a0, seed, ix, jy, kz, [x0, y0, z0]);
        let i1 = i.wrapping_add(PRIME_X);
        let j1 = j.wrapping_add(PRIME_Y);
        let k1 = k.wrapping_add(PRIME_Z);
        acc.add(l, true, false, a1, seed2, i1, j1, k1, [x1, y1, z1]);

        let xf0 = ((xm | 1) << 1) as f32 * x1;
        let yf0 = ((ym | 1) << 1) as f32 * y1;
        let zf0 = ((zm | 1) << 1) as f32 * z1;
        let xf1 = (-2 - (xm << 2)) as f32 * x1 - 1.;
        let yf1 = (-2 - (ym << 2)) as f32 * y1 - 1.;
        let zf1 = (-2 - (zm << 2)) as f32 * z1 - 1.;
        let xo = (xm | 1) as f32;
        let yo = (ym | 1) as f32;
        let zo = (zm | 1) as f32;
        let x0o = x0 - xo;
        let y0o = y0 - yo;
        let z0o = z0 - zo;
        let x1o = xo + x1;
        let y1o = yo + y1;
        let z1o = zo + z1;
        let ixn = i.wrapping_add(!xm & PRIME_X);
        let jyn = j.wrapping_add(!ym & PRIME_Y);
        let kzn = k.wrapping_add(!zm & PRIME_Z);
        let ix2 = i.wrapping_add(xm & PRIME_X_2);
        let jy2 = j.wrapping_add(ym & PRIME_Y_2);
        let kz2 = k.wrapping_add(zm & PRIME_Z_2);

        let a2 = xf0 + a0;
        let m2 = a2 > 0.;
        let a3 = yf0 + zf0 + a0;
        let a4 = xf1 + a1;
        acc.add(
            l,
            m2 && a2 > 0.,
            false,
            a2,
            seed,
            ixn,
            jy,
            kz,
            [x0o, y0, z0],
        );
        acc.add(
            l,
            !m2 && a3 > 0.,
            false,
            a3,
            seed,
            ix,
            jyn,
            kzn,
            [x0, y0o, z0o],
        );
        acc.add(
            l,
            !m2 && a4 > 0.,
            false,
            a4,
            seed2,
            ix2,
            j1,
            k1,
            [x1o, y1, z1],
        );
        let skip5 = !m2 && a4 > 0.;

        let a6 = yf0 + a0;
        let m6 = a6 > 0.;
        let a7 = xf0 + zf0 + a0;
        let a8 = yf1 + a1;
        acc.add(
            l,
            m6 && a6 > 0.,
            false,
            a6,
            seed,
            ix,
            jyn,
            kz,
            [x0, y0o, z0],
        );
        acc.add(
            l,
            !m6 && a7 > 0.,
            false,
            a7,
            seed,
            ixn,
            jy,
            kzn,
            [x0o, y0, z0o],
        );
        acc.add(
            l,
            !m6 && a8 > 0.,
            false,
            a8,
            seed2,
            i1,
            jy2,
            k1,
            [x1, y1o, z1],
        );
        let skip9 = !m6 && a8 > 0.;

        let aa = zf0 + a0;
        let ma = aa > 0.;
        let ab = xf0 + yf0 + a0;
        let ac = zf1 + a1;
        acc.add(
            l,
            ma && aa > 0.,
            false,
            aa,
            seed,
            ix,
            jy,
            kzn,
            [x0, y0, z0o],
        );
        acc.add(
            l,
            !ma && ab > 0.,
            false,
            ab,
            seed,
            ixn,
            jyn,
            kz,
            [x0o, y0o, z0],
        );
        acc.add(
            l,
            !ma && ac > 0.,
            false,
            ac,
            seed2,
            i1,
            j1,
            kz2,
            [x1, y1, z1o],
        );
        let skipd = !ma && ac > 0.;

        let a5 = yf1 + zf1 + a1;
        acc.add(
            l,
            !skip5 && a5 > 0.,
            false,
            a5,
            seed2,
            i1,
            jy2,
            kz2,
            [x1, y1o, z1o],
        );
        let a9 = xf1 + zf1 + a1;
        acc.add(
            l,
            !skip9 && a9 > 0.,
            false,
            a9,
            seed2,
            ix2,
            j1,
            kz2,
            [x1o, y1, z1o],
        );
        let ad = xf1 + yf1 + a1;
        acc.add(
            l,
            !skipd && ad > 0.,
            false,
            ad,
            seed2,
            ix2,
            jy2,
            k1,
            [x1o, y1o, z1],
        );
    }
    acc.finish(NORMALISATION)
}

#[cfg(test)]
mod tests {
    use fastnoise_lite::{FastNoiseLite, FractalType, NoiseType};

    use super::*;
    use crate::seed::splitmix64;

    fn crate_kernel(noise_type: NoiseType, seed: i32) -> FastNoiseLite {
        let mut noise = FastNoiseLite::with_seed(seed);
        noise.set_noise_type(Some(noise_type));
        noise.set_frequency(Some(1.0));
        noise.set_fractal_type(Some(FractalType::None));
        noise
    }

    /// A uniform value in `-extent` to `extent` from a hash.
    fn coordinate(hash: u64, extent: f64) -> f64 {
        ((hash >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) * extent
    }

    type Lanes = fn(i32, [f64; LANES], [f64; LANES], [f64; LANES]) -> [f32; LANES];

    fn check_against_the_crate(noise_type: NoiseType, lanes: Lanes) {
        let mut checked = 0u64;
        let mut zero_sign_differences = 0u64;
        // Extents from a face sized lattice cell to the finest octave of a 600 km planet.
        for (case, extent) in [(0u64, 2.0), (1, 50.0), (2, 1.0e4), (3, 1.0e7)] {
            for seed in [0i32, 1, 7_777_777, (1 << 30) - 1 + 11] {
                let kernel = crate_kernel(noise_type, seed);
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
                    let values = lanes(seed, xs, ys, zs);
                    for l in 0..LANES {
                        let reference = kernel.get_noise_3d(xs[l], ys[l], zs[l]);
                        if reference.to_bits() != values[l].to_bits() {
                            assert!(
                                reference == 0.0 && values[l] == 0.0,
                                "{noise_type:?} seed {seed} at ({}, {}, {}): crate {reference:e}, lanes {:e}",
                                xs[l],
                                ys[l],
                                zs[l],
                                values[l]
                            );
                            zero_sign_differences += 1;
                        }
                        checked += 1;
                    }
                }
            }
        }
        println!(
            "{noise_type:?}: {checked} points bit identical ({zero_sign_differences} differ in the sign of zero)"
        );
        assert!(checked >= 3_000_000);
    }

    #[test]
    fn lanes_match_fastnoise_lite_bit_for_bit() {
        check_against_the_crate(NoiseType::OpenSimplex2S, open_simplex_2s_3d);
        check_against_the_crate(NoiseType::OpenSimplex2, open_simplex_2_3d);
    }

    #[test]
    fn lanes_are_independent() {
        let seed = 1234;
        let xs = [0.1, 7.3, -2.2, 100.5];
        let ys = [0.7, -1.1, 3.9, -40.25];
        let zs = [2.5, 0.0, -9.75, 12.125];
        for lanes in [open_simplex_2s_3d as Lanes, open_simplex_2_3d as Lanes] {
            let together = lanes(seed, xs, ys, zs);
            for l in 0..LANES {
                let alone = lanes(seed, [xs[l]; LANES], [ys[l]; LANES], [zs[l]; LANES]);
                assert_eq!(alone, [together[l]; LANES]);
            }
        }
    }

    type GradLanes = fn(i32, [f64; LANES], [f64; LANES], [f64; LANES]) -> (F, [F; 3]);

    const KERNEL_PAIRS: [(&str, Lanes, GradLanes); 2] = [
        ("2S", open_simplex_2s_3d, open_simplex_2s_3d_grad),
        ("2", open_simplex_2_3d, open_simplex_2_3d_grad),
    ];

    type Points = ([f64; LANES], [f64; LANES], [f64; LANES]);

    fn random_group(seed: i32, group: u64, extent: f64) -> Points {
        let base = splitmix64(group ^ (seed as u64) << 40);
        (
            std::array::from_fn(|l| coordinate(splitmix64(base + l as u64), extent)),
            std::array::from_fn(|l| coordinate(splitmix64(base + 10 + l as u64), extent)),
            std::array::from_fn(|l| coordinate(splitmix64(base + 20 + l as u64), extent)),
        )
    }

    const SEEDS: [i32; 5] = [i32::MIN, -1, 0, 1, (1 << 30) - 1 + 11];

    #[test]
    fn gradient_kernels_return_the_value_kernels_bits() {
        for (name, value, with_grad) in KERNEL_PAIRS {
            for seed in SEEDS {
                for (case, extent) in [2.0, 50.0, 1.0e4, 1.0e7].into_iter().enumerate() {
                    for group in 0..20_000u64 {
                        let (xs, ys, zs) =
                            random_group(seed, group + ((case as u64) << 32), extent);
                        let expected = value(seed, xs, ys, zs);
                        let (got, _) = with_grad(seed, xs, ys, zs);
                        for l in 0..LANES {
                            assert_eq!(
                                expected[l].to_bits(),
                                got[l].to_bits(),
                                "{name} seed {seed} lane {l}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Agreement counts of the analytic gradient with finite differences of the value kernel.
    #[derive(Default)]
    struct Agreement {
        checked: u64,
        central: u64,
        one_sided: u64,
        unmatched: u64,
        worst_central: f64,
    }

    impl Agreement {
        fn report(&self, label: &str) {
            println!(
                "{label}: {} derivatives, {} central, {} one sided only, {} unmatched, worst central error {:e}",
                self.checked, self.central, self.one_sided, self.unmatched, self.worst_central
            );
        }
    }

    /// Central differences of the value kernel with a step of 1e-3. The value is f32 (error about
    /// 1e-7 relative, so about 5e-5 in the quotient) and the third derivative of the kernel stays
    /// below about 300, so the truncation error `h^2 f_xxx / 6` is under 5e-5 as well; the
    /// tolerance is 2e-3 absolute plus 1e-3 relative. The kernels (the crate's included) have
    /// seams where the derivative jumps slightly, where a stencil that straddles a seam
    /// disagrees; there the gradient must match a forward or a backward difference with a step
    /// of 2e-4 (noise about 5e-4, truncation `h f_xx / 2` under 5e-3 with `f_xx` below about 50;
    /// tolerance 1e-2 plus 1e-2 relative), which sees one side of the seam. Every derivative must
    /// pass one of the three when `strict`; the kernel is also discontinuous in value where the
    /// neighbour axis of the fast variant ties, so the lattice boundary test only counts
    /// the derivatives that match none of the three.
    fn check_gradient(
        value: Lanes,
        with_grad: GradLanes,
        seed: i32,
        (xs, ys, zs): Points,
        strict: bool,
        tally: &mut Agreement,
    ) {
        let (_, g) = with_grad(seed, xs, ys, zs);
        let at = |axis: usize, offset: f64| {
            let mut p = [xs, ys, zs];
            for v in &mut p[axis] {
                *v += offset;
            }
            value(seed, p[0], p[1], p[2])
        };
        let centre = value(seed, xs, ys, zs);
        for (axis, g_axis) in g.iter().enumerate() {
            let (plus, minus) = (at(axis, 1.0e-3), at(axis, -1.0e-3));
            let (fwd, bwd) = (at(axis, 2.0e-4), at(axis, -2.0e-4));
            for l in 0..LANES {
                let analytic = f64::from(g_axis[l]);
                let numeric = (f64::from(plus[l]) - f64::from(minus[l])) / 2.0e-3;
                let forward = (f64::from(fwd[l]) - f64::from(centre[l])) / 2.0e-4;
                let backward = (f64::from(centre[l]) - f64::from(bwd[l])) / 2.0e-4;
                let central_ok = (numeric - analytic).abs() <= 2.0e-3 + 1.0e-3 * analytic.abs();
                let one_sided_ok = [forward, backward]
                    .iter()
                    .any(|d| (d - analytic).abs() <= 1.0e-2 + 1.0e-2 * analytic.abs());
                assert!(
                    !strict || central_ok || one_sided_ok,
                    "axis {axis} lane {l} seed {seed}: analytic {analytic}, central {numeric}, forward {forward}, backward {backward}"
                );
                tally.checked += 1;
                if !central_ok && !one_sided_ok {
                    tally.unmatched += 1;
                } else if central_ok {
                    tally.central += 1;
                    tally.worst_central = tally.worst_central.max((numeric - analytic).abs());
                } else {
                    tally.one_sided += 1;
                }
            }
        }
    }

    #[test]
    fn gradients_match_central_differences() {
        for (name, value, with_grad) in KERNEL_PAIRS {
            let mut tally = Agreement::default();
            for seed in SEEDS {
                for (case, extent) in [3.0, 50.0, 1.0e4].into_iter().enumerate() {
                    for group in 0..4_000u64 {
                        let points = random_group(seed, group + ((case as u64) << 32), extent);
                        check_gradient(value, with_grad, seed, points, true, &mut tally);
                    }
                }
            }
            tally.report(&format!("{name} random points"));
            assert!(tally.central * 100 >= tally.checked * 99);
        }
    }

    #[test]
    fn gradients_match_near_lattice_boundaries() {
        // Rotated coordinates snapped to within 1e-2 of an integer or half integer plane, then
        // rotated back (the rotation is its own inverse).
        for (name, value, with_grad) in KERNEL_PAIRS {
            let mut tally = Agreement::default();
            for seed in SEEDS {
                for group in 0..4_000u64 {
                    let (mut xs, mut ys, mut zs) = random_group(seed, group, 6.0);
                    for l in 0..LANES {
                        let (x, y, z) = rotate(xs[l], ys[l], zs[l]);
                        let snap = |v: f64, k: u64| {
                            let nudge =
                                coordinate(splitmix64(group * 7 + k + l as u64 * 3), 1.0e-2);
                            (v * 2.0).round() / 2.0 + nudge
                        };
                        let (px, py, pz) = rotate(snap(x, 1), snap(y, 2), snap(z, 3));
                        xs[l] = px;
                        ys[l] = py;
                        zs[l] = pz;
                    }
                    check_gradient(value, with_grad, seed, (xs, ys, zs), false, &mut tally);
                }
            }
            tally.report(&format!("{name} near lattice boundaries"));
            assert!(tally.unmatched * 100 <= tally.checked * 2);
        }
    }

    #[test]
    fn gradient_kernels_are_deterministic_across_calls_and_threads() {
        for (_, _, with_grad) in KERNEL_PAIRS {
            let (xs, ys, zs) = random_group(3, 11, 500.0);
            let bits = move || -> Vec<u32> {
                let (v, g) = with_grad(3, xs, ys, zs);
                v.iter()
                    .chain(g.iter().flatten())
                    .map(|x| x.to_bits())
                    .collect()
            };
            let reference = bits();
            let handles: Vec<_> = (0..4)
                .map(|_| std::thread::spawn(move || (0..1000).map(|_| bits()).collect::<Vec<_>>()))
                .collect();
            for handle in handles {
                for run in handle.join().expect("thread") {
                    assert_eq!(run, reference);
                }
            }
        }
    }

    /// Timing of the value and gradient kernels over a fixed point set:
    /// `cargo test --release -p vx_worldgen kernel_timing -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn kernel_timing() {
        let groups: Vec<_> = (0..4096u64).map(|g| random_group(1, g, 5.0e3)).collect();
        for (name, value, with_grad) in KERNEL_PAIRS {
            for run in 0..5 {
                let rounds = 200;
                let calls = (rounds * groups.len()) as f64;
                let mut sink = 0.0f32;
                let t = std::time::Instant::now();
                for _ in 0..rounds {
                    for (xs, ys, zs) in &groups {
                        sink += value(1, *xs, *ys, *zs)[0];
                    }
                }
                let value_ns = t.elapsed().as_nanos() as f64 / calls;
                let t = std::time::Instant::now();
                for _ in 0..rounds {
                    for (xs, ys, zs) in &groups {
                        let (v, g) = with_grad(1, *xs, *ys, *zs);
                        sink += v[0] + g[0][0];
                    }
                }
                let grad_ns = t.elapsed().as_nanos() as f64 / calls;
                println!(
                    "{name} run {run}: value {value_ns:.1} ns, gradient {grad_ns:.1} ns per four lane call ({sink})"
                );
            }
        }
    }
}
