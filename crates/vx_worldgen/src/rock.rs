//! The rock column the terrain pass colours rock, red rock and scree with (M4.8, amending D34 and
//! D49): `rock_tint(dir, depth_below_surface_m)` in `assets/shaders/terrain.wgsl`, mirrored here
//! by [`RockColumn::tint`].
//!
//! The function is the seam of the geology layer (D67, phase 1 of M4.8): its body is a stub of
//! 3 to 6 seeded bands per planet repeating with depth below a datum, gently folded along one
//! seeded axis, so cliffs and steep slopes show banded rock. Phase 1 replaces the body with the
//! province's rock column looked up by direction and the depth below the original surface; the
//! signature and every caller stay. In the stub the datum is the planet's mean radius, so the
//! depth is minus the height above it and the bands are flat lying strata.
//!
//! The palette is a pure function of the seed (D5) and only colours pixels: no voxel, mesh or
//! river checksum depends on it.

use glam::DVec3;

use crate::seed::{STREAM_ROCK, derive_seed64, splitmix64};

/// Most bands a column holds (the size of the shader's array).
pub const MAX_ROCK_BANDS: usize = 6;
/// Fewest bands a column holds.
const MIN_ROCK_BANDS: usize = 3;
/// Band thickness range, metres: a few metres of shale to a massive sandstone, drawn with the
/// square of a uniform value so thin beds outnumber thick ones. Tuning without a measured source.
const THICKNESS_RANGE_M: (f64, f64) = (2.0, 36.0);
/// Fold amplitude and wavelength ranges, metres: strata rise and fall by up to tens of metres
/// over a few kilometres, so a long cliff does not read as a ruled line.
const WARP_RANGE_M: (f64, f64) = (6.0, 24.0);
const WARP_WAVELENGTH_RANGE_M: (f64, f64) = (1500.0, 4000.0);
/// Half width of the soft edge between two bands, metres.
const EDGE_M: f64 = 0.6;
/// Brightness jitter of a band around its family's colour, as a share of the linear albedo.
const BRIGHTNESS_JITTER: f64 = 0.15;
/// Rock families as linear albedo (D63: natural colours), from sRGB: pale grey limestone
/// (168 162 150), mid grey (134 128 120), dark shale (94 89 84), buff sandstone (182 160 124), tan
/// (160 128 94), rust red sandstone (150 100 72), brown mudstone (124 104 88), green grey
/// (118 120 106), cream (196 184 158), mauve brown (138 112 98). Tuning against the art
/// direction's references without a measured source.
const FAMILIES: [[f64; 3]; 10] = [
    [0.3916, 0.3613, 0.3050],
    [0.2384, 0.2159, 0.1878],
    [0.1119, 0.0999, 0.0887],
    [0.4678, 0.3515, 0.2016],
    [0.3515, 0.2159, 0.1119],
    [0.3050, 0.1274, 0.0648],
    [0.2016, 0.1384, 0.0976],
    [0.1812, 0.1878, 0.1441],
    [0.5520, 0.4793, 0.3419],
    [0.2542, 0.1620, 0.1221],
];
/// Families a planet draws its bands from.
const PLANET_FAMILIES: usize = 4;

/// One band of the column.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RockBand {
    /// Thickness, metres.
    pub thickness_m: f64,
    /// Linear albedo.
    pub colour: [f32; 3],
}

/// A planet's rock column stub: bands from the datum down, repeating, folded along one axis.
#[derive(Debug, Clone, PartialEq)]
pub struct RockColumn {
    /// 3 to [`MAX_ROCK_BANDS`] bands, the first below the datum.
    pub bands: Vec<RockBand>,
    /// Radius of the datum the depth is measured from, metres (the mean radius in the stub).
    pub datum_radius_m: f64,
    /// Fold amplitude, metres.
    pub warp_m: f64,
    /// Fold wavelength along `warp_axis`, metres.
    pub warp_wavelength_m: f64,
    /// Unit axis of the fold in the body fixed frame.
    pub warp_axis: DVec3,
    /// Half width of the soft edge between bands, metres.
    pub edge_m: f64,
}

impl RockColumn {
    /// The column of the planet of `seed` with mean radius `radius_m`.
    pub fn for_planet(seed: u64, radius_m: f64) -> Self {
        let mut h = derive_seed64(seed, STREAM_ROCK);
        let mut next = || {
            h = splitmix64(h);
            (h >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
        };
        // A planet's families: a seeded pick of four distinct ones.
        let mut families: Vec<usize> = (0..FAMILIES.len()).collect();
        for i in 0..PLANET_FAMILIES {
            let j =
                i + ((next() * (FAMILIES.len() - i) as f64) as usize).min(FAMILIES.len() - i - 1);
            families.swap(i, j);
        }
        families.truncate(PLANET_FAMILIES);
        let count = MIN_ROCK_BANDS
            + ((next() * (MAX_ROCK_BANDS - MIN_ROCK_BANDS + 1) as f64) as usize)
                .min(MAX_ROCK_BANDS - MIN_ROCK_BANDS);
        let mut bands: Vec<RockBand> = Vec::with_capacity(count);
        let mut last = usize::MAX;
        for _ in 0..count {
            // Neighbouring bands differ in family, so every band edge shows.
            let mut f = families[((next() * PLANET_FAMILIES as f64) as usize).min(3)];
            if f == last {
                f = families[(families.iter().position(|&x| x == f).unwrap_or(0) + 1) % 4];
            }
            last = f;
            let brightness = 1.0 + BRIGHTNESS_JITTER * (2.0 * next() - 1.0);
            let u = next();
            let thickness =
                THICKNESS_RANGE_M.0 + (THICKNESS_RANGE_M.1 - THICKNESS_RANGE_M.0) * u * u;
            bands.push(RockBand {
                thickness_m: thickness,
                colour: FAMILIES[f].map(|c| (c * brightness).min(1.0) as f32),
            });
        }
        // The cycle wraps from the last band to the first: keep them apart too.
        if count > 1 && bands[count - 1].colour == bands[0].colour {
            bands[count - 1].colour = bands[count - 1].colour.map(|c| c * 0.8);
        }
        let axis = DVec3::new(2.0 * next() - 1.0, 2.0 * next() - 1.0, 2.0 * next() - 1.0);
        Self {
            bands,
            datum_radius_m: radius_m,
            warp_m: WARP_RANGE_M.0 + (WARP_RANGE_M.1 - WARP_RANGE_M.0) * next(),
            warp_wavelength_m: WARP_WAVELENGTH_RANGE_M.0
                + (WARP_WAVELENGTH_RANGE_M.1 - WARP_WAVELENGTH_RANGE_M.0) * next(),
            warp_axis: axis.normalize_or(DVec3::Y),
            edge_m: EDGE_M,
        }
    }

    /// The depth over which the bands repeat, metres.
    pub fn cycle_m(&self) -> f64 {
        self.bands.iter().map(|b| b.thickness_m).sum()
    }

    /// The linear rock colour at unit body fixed direction `dir` and `depth_below_surface_m`
    /// below the datum: the band holding the folded depth, blended with its neighbour over the
    /// soft edge. The f64 mirror of `rock_tint` in `terrain.wgsl` (which runs in f32).
    pub fn tint(&self, dir: DVec3, depth_below_surface_m: f64) -> [f32; 3] {
        let n = self.bands.len();
        if n == 0 {
            return [0.0; 3];
        }
        let cycle = self.cycle_m();
        let u = dir.dot(self.warp_axis) * self.datum_radius_m / self.warp_wavelength_m;
        let tri = ((u - u.floor()) * 2.0 - 1.0).abs();
        let fold = tri * tri * (3.0 - 2.0 * tri) * 2.0 - 1.0;
        let d = depth_below_surface_m + self.warp_m * fold;
        let x = d - (d / cycle).floor() * cycle;
        let mut top = 0.0;
        let mut k = n - 1;
        for (i, b) in self.bands.iter().enumerate() {
            if x < top + b.thickness_m {
                k = i;
                break;
            }
            top += b.thickness_m;
        }
        let bottom = top + self.bands[k].thickness_m;
        let previous = self.bands[(k + n - 1) % n].colour;
        let following = self.bands[(k + 1) % n].colour;
        let own = self.bands[k].colour;
        let into = smoothstep(-self.edge_m, self.edge_m, x - top);
        let out = smoothstep(-self.edge_m, self.edge_m, x - bottom);
        std::array::from_fn(|c| {
            let v = previous[c] + (own[c] - previous[c]) * into as f32;
            v + (following[c] - v) * out as f32
        })
    }
}

fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn columns_are_seeded_and_in_range() {
        let a = RockColumn::for_planet(1, 600_000.0);
        assert_eq!(a, RockColumn::for_planet(1, 600_000.0));
        let mut differ = 0;
        for seed in 0..64u64 {
            let c = RockColumn::for_planet(seed, 600_000.0);
            assert!((MIN_ROCK_BANDS..=MAX_ROCK_BANDS).contains(&c.bands.len()));
            for (i, b) in c.bands.iter().enumerate() {
                assert!((THICKNESS_RANGE_M.0..=THICKNESS_RANGE_M.1).contains(&b.thickness_m));
                assert!(b.colour.iter().all(|&v| (0.0..=1.0).contains(&v)));
                assert_ne!(b.colour, c.bands[(i + 1) % c.bands.len()].colour, "{seed}");
            }
            assert!((c.warp_axis.length() - 1.0).abs() < 1e-12);
            differ += usize::from(c.bands != a.bands);
        }
        assert!(differ > 60, "{differ}");
    }

    /// The tint repeats with the cycle, is continuous in the depth (no step over a centimetre
    /// larger than the soft edge allows) and shows every band of the column.
    #[test]
    fn the_tint_is_banded_continuous_and_periodic() {
        let c = RockColumn::for_planet(7, 600_000.0);
        let dir = DVec3::new(0.3, 0.8, -0.2).normalize();
        let cycle = c.cycle_m();
        let mut worst = 0.0f32;
        let mut last = c.tint(dir, -50.0);
        let mut seen = vec![false; c.bands.len()];
        for k in 1..=40_000 {
            let d = -50.0 + 0.01 * f64::from(k);
            let t = c.tint(dir, d);
            for (i, b) in c.bands.iter().enumerate() {
                seen[i] |= (0..3).all(|j| (t[j] - b.colour[j]).abs() < 1e-6);
            }
            worst = worst.max((0..3).map(|i| (t[i] - last[i]).abs()).fold(0.0, f32::max));
            last = t;
            let again = c.tint(dir, d + cycle);
            assert!((0..3).all(|i| (again[i] - t[i]).abs() < 1e-4), "{d}");
        }
        assert!(worst < 0.03, "largest step over 1 cm {worst}");
        assert!(seen.iter().all(|&s| s), "{seen:?}");
    }

    /// The fold moves the bands along the surface: the colour at a fixed depth changes over a
    /// few kilometres.
    #[test]
    fn the_fold_moves_the_bands_along_the_surface() {
        let c = RockColumn::for_planet(3, 600_000.0);
        let up = DVec3::Y;
        let east = DVec3::X;
        let at = |m: f64| (up * c.datum_radius_m + east * m).normalize();
        let base = c.tint(at(0.0), 10.0);
        let shifted: Vec<[f32; 3]> = (0..100)
            .map(|k| c.tint(at(100.0 * f64::from(k)), 10.0))
            .collect();
        assert!(shifted.iter().any(|t| *t != base));
    }
}
