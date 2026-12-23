//! Dense voxel models (D63): palette indices on a box, a seeded value noise for their shapes and
//! the 2x downsampling that makes each coarser level of detail.

use glam::DVec3;

use crate::seed::splitmix64;

/// A model's voxels: a palette index per cell (0 is empty), x fastest, then z, then y.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VoxelGrid {
    /// Cells along x, y and z.
    pub(crate) dims: [usize; 3],
    /// Cell index of the model's base centre corner: cell `origin` starts at the base centre.
    pub(crate) origin: [usize; 3],
    pub(crate) cells: Vec<u8>,
}

impl VoxelGrid {
    pub(crate) fn new(dims: [usize; 3], origin: [usize; 3]) -> Self {
        Self {
            dims,
            origin,
            cells: vec![0; dims[0] * dims[1] * dims[2]],
        }
    }

    #[inline]
    fn index(&self, x: usize, y: usize, z: usize) -> usize {
        (y * self.dims[2] + z) * self.dims[0] + x
    }

    /// The cell at `(x, y, z)`, 0 outside the box.
    #[inline]
    pub(crate) fn get(&self, x: i64, y: i64, z: i64) -> u8 {
        if x < 0 || y < 0 || z < 0 {
            return 0;
        }
        let (x, y, z) = (x as usize, y as usize, z as usize);
        if x >= self.dims[0] || y >= self.dims[1] || z >= self.dims[2] {
            return 0;
        }
        self.cells[self.index(x, y, z)]
    }

    #[inline]
    pub(crate) fn set(&mut self, x: usize, y: usize, z: usize, value: u8) {
        let i = self.index(x, y, z);
        self.cells[i] = value;
    }

    /// Solid cells.
    #[cfg(test)]
    pub(crate) fn solid(&self) -> usize {
        self.cells.iter().filter(|&&c| c != 0).count()
    }

    /// Fills every cell from `f` of the cell centre relative to the base centre in metres, for
    /// cells of `voxel_m`.
    pub(crate) fn fill(&mut self, voxel_m: f64, mut f: impl FnMut(DVec3) -> u8) {
        let [nx, ny, nz] = self.dims;
        let o = self.origin;
        for y in 0..ny {
            for z in 0..nz {
                for x in 0..nx {
                    let centre = DVec3::new(
                        (x as f64 - o[0] as f64 + 0.5) * voxel_m,
                        (y as f64 - o[1] as f64 + 0.5) * voxel_m,
                        (z as f64 - o[2] as f64 + 0.5) * voxel_m,
                    );
                    let value = f(centre);
                    if value != 0 {
                        self.set(x, y, z, value);
                    }
                }
            }
        }
    }

    /// The grid at twice the cell size: a coarse cell is solid when at least `keep` of its
    /// eight fine cells are, or when at least two are of a palette entry `structural` lists
    /// (trunks and stems, which would otherwise vanish at coarse levels). A cell solid by `keep`
    /// takes the most common entry of the larger group, structural or not (so a crown with a
    /// trunk or branches through it keeps its foliage colour at coarse levels, D71); a cell
    /// solid by its structure alone takes the most common structural entry; ties go to the lower
    /// index. `origin` must be even.
    pub(crate) fn downsample(&self, keep: usize, structural: &[u8]) -> VoxelGrid {
        debug_assert!(self.origin.iter().all(|o| o % 2 == 0));
        let dims = self.dims.map(|d| d.div_ceil(2));
        let mut out = VoxelGrid::new(dims, self.origin.map(|o| o / 2));
        for y in 0..dims[1] {
            for z in 0..dims[2] {
                for x in 0..dims[0] {
                    let mut counts = [0u8; 256];
                    let mut solid = 0;
                    let mut structure = 0;
                    for k in 0..8 {
                        let c = self.get(
                            (2 * x + (k & 1)) as i64,
                            (2 * y + ((k >> 1) & 1)) as i64,
                            (2 * z + (k >> 2)) as i64,
                        );
                        if c != 0 {
                            counts[usize::from(c)] += 1;
                            solid += 1;
                            if structural.contains(&c) {
                                structure += 1;
                            }
                        }
                    }
                    let value = if solid >= keep {
                        let trunk = structure * 2 > solid;
                        best(&counts, |c| structural.contains(&c) == trunk)
                    } else if structure >= 2 {
                        best(&counts, |c| structural.contains(&c))
                    } else {
                        0
                    };
                    if value != 0 {
                        out.set(x, y, z, value);
                    }
                }
            }
        }
        out
    }
}

/// The palette entry with the largest count among those `allow` accepts, the lower on ties.
fn best(counts: &[u8; 256], allow: impl Fn(u8) -> bool) -> u8 {
    let mut value = 0u8;
    let mut most = 0u8;
    for (c, &n) in counts.iter().enumerate().skip(1) {
        if n > most && allow(c as u8) {
            most = n;
            value = c as u8;
        }
    }
    value
}

/// A uniform value in 0 to 1 from a hash.
#[inline]
pub(crate) fn unit(h: u64) -> f64 {
    (h >> 11) as f64 / (1u64 << 53) as f64
}

/// The `k`th uniform value in 0 to 1 of the stream `h`.
#[inline]
pub(crate) fn nth(h: u64, k: u64) -> f64 {
    unit(splitmix64(h ^ k.wrapping_mul(0xD6E8_FEB8_6659_FD93)))
}

#[inline]
fn lattice(seed: u64, x: i64, y: i64, z: i64) -> f64 {
    let h = splitmix64(
        seed ^ (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ (z as u64).wrapping_mul(0x1656_67B1_9E37_79F9),
    );
    unit(h) * 2.0 - 1.0
}

/// Smooth value noise in -1 to 1 at `p` in lattice cells: integer hashes and a smoothstep blend,
/// so the models are the same on every machine (D5).
pub(crate) fn value_noise(seed: u64, p: DVec3) -> f64 {
    let b = p.floor();
    let f = p - b;
    let u = f * f * (DVec3::splat(3.0) - 2.0 * f);
    let (x, y, z) = (b.x as i64, b.y as i64, b.z as i64);
    let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let c = |dx: i64, dy: i64, dz: i64| lattice(seed, x + dx, y + dy, z + dz);
    let x00 = lerp(c(0, 0, 0), c(1, 0, 0), u.x);
    let x10 = lerp(c(0, 1, 0), c(1, 1, 0), u.x);
    let x01 = lerp(c(0, 0, 1), c(1, 0, 1), u.x);
    let x11 = lerp(c(0, 1, 1), c(1, 1, 1), u.x);
    lerp(lerp(x00, x10, u.y), lerp(x01, x11, u.y), u.z)
}

/// Two octaves of [`value_noise`] at `p` metres with a `wavelength_m` first octave, in -1 to 1.
pub(crate) fn fbm2(seed: u64, p: DVec3, wavelength_m: f64) -> f64 {
    let a = value_noise(seed, p / wavelength_m);
    let b = value_noise(
        seed ^ 0x5bd1_e995,
        p * (2.0 / wavelength_m) + DVec3::splat(17.3),
    );
    (a * 2.0 + b) / 3.0
}

#[inline]
pub(crate) fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downsampling_keeps_structure_and_majority() {
        let mut g = VoxelGrid::new([4, 4, 4], [2, 0, 2]);
        // A one cell trunk column of entry 1 and a block of entry 3 with one cell of entry 2.
        for y in 0..4 {
            g.set(0, y, 0, 1);
        }
        for (x, y, z) in [(2, 0, 2), (3, 0, 2), (2, 1, 2), (3, 1, 3)] {
            g.set(x, y, z, 3);
        }
        g.set(2, 0, 3, 2);
        let d = g.downsample(3, &[1]);
        assert_eq!(d.dims, [2, 2, 2]);
        assert_eq!(d.origin, [1, 0, 1]);
        assert_eq!(d.get(0, 0, 0), 1, "a thin trunk survives");
        assert_eq!(d.get(0, 1, 0), 1);
        assert_eq!(d.get(1, 0, 1), 3, "the majority entry wins");
        assert_eq!(d.solid(), 3);
        // Foliage of two shades around two trunk cells: the foliage outnumbers the trunk, so the
        // coarse cell keeps a foliage shade though the trunk is the most common single entry.
        let mut c = VoxelGrid::new([2, 2, 2], [0, 0, 0]);
        for (k, (x, y, z)) in [
            (0, 0, 0),
            (0, 1, 0),
            (1, 0, 0),
            (1, 1, 0),
            (0, 0, 1),
            (1, 0, 1),
        ]
        .into_iter()
        .enumerate()
        {
            c.set(x, y, z, [1, 1, 2, 2, 3, 4][k]);
        }
        assert_eq!(c.downsample(3, &[1]).get(0, 0, 0), 2);
    }

    #[test]
    fn value_noise_is_bounded_and_continuous() {
        let mut last = value_noise(9, DVec3::new(0.0, 0.3, 0.7));
        for i in 1..2000 {
            let p = DVec3::new(i as f64 * 0.01, 0.3, 0.7);
            let v = value_noise(9, p);
            assert!((-1.0..=1.0).contains(&v));
            assert!((v - last).abs() < 0.05, "a step at {p}");
            last = v;
        }
        assert_ne!(
            value_noise(9, DVec3::splat(0.5)),
            value_noise(10, DVec3::splat(0.5))
        );
    }
}
