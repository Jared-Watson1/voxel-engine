//! Face grids with ghost rings, their interpolation, the elevation mips and the surface range
//! pyramid (D31, D32). Owned by M3 workstream A2 after the interface commit.

use crate::cubemap::CubeFace;

use super::{grid_u, locate, node_direction};

/// Six face grids of one scalar channel: `cells + 1` nodes per edge plus a ghost ring on each
/// side, so indices run from -1 to `cells + 1`.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceGrids {
    pub(crate) cells: u32,
    pub(crate) data: Vec<f32>,
}

impl FaceGrids {
    pub(crate) fn new(cells: u32, fill: f32) -> Self {
        let stride = (cells + 3) as usize;
        Self {
            cells,
            data: vec![fill; 6 * stride * stride],
        }
    }

    #[inline(always)]
    pub(crate) fn stride(&self) -> usize {
        (self.cells + 3) as usize
    }

    /// Index of node `(i, j)` of `face`, `i` and `j` in `-1..=cells + 1`.
    #[inline(always)]
    pub(crate) fn index(&self, face: CubeFace, i: i32, j: i32) -> usize {
        let s = self.stride();
        debug_assert!(
            i >= -1 && j >= -1 && i <= self.cells as i32 + 1 && j <= self.cells as i32 + 1
        );
        usize::from(face) * s * s + (j + 1) as usize * s + (i + 1) as usize
    }

    #[inline(always)]
    pub(crate) fn get(&self, face: CubeFace, i: i32, j: i32) -> f32 {
        self.data[self.index(face, i, j)]
    }

    #[inline(always)]
    pub(crate) fn set(&mut self, face: CubeFace, i: i32, j: i32, v: f32) {
        let k = self.index(face, i, j);
        self.data[k] = v;
    }

    /// The nearest node (clamped into the face) to gnomonic `(x, y)`.
    #[inline]
    pub(crate) fn nearest_node(&self, x: f64, y: f64) -> (i32, i32) {
        let n = self.cells as i32;
        let i = (grid_u(x, self.cells).round() as i32).clamp(0, n);
        let j = (grid_u(y, self.cells).round() as i32).clamp(0, n);
        (i, j)
    }

    pub(crate) fn nearest(&self, face: CubeFace, x: f64, y: f64) -> f32 {
        let (i, j) = self.nearest_node(x, y);
        self.get(face, i, j)
    }

    /// The Catmull-Rom stencil of cell `(i, j)` (nodes `i - 1` to `i + 2`, `j - 1` to `j + 2`),
    /// `i` and `j` clamped into `0..cells`.
    pub(crate) fn stencil(&self, face: CubeFace, i: i32, j: i32) -> [f32; 16] {
        let n = self.cells as i32;
        let i = i.clamp(0, n - 1);
        let j = j.clamp(0, n - 1);
        let mut out = [0.0f32; 16];
        for jj in 0..4 {
            let row = self.index(face, i - 1, j - 1 + jj as i32);
            out[jj * 4..jj * 4 + 4].copy_from_slice(&self.data[row..row + 4]);
        }
        out
    }

    /// Catmull-Rom interpolant at gnomonic `(x, y)` on `face`.
    pub(crate) fn interpolate(&self, face: CubeFace, x: f64, y: f64) -> f64 {
        let n = self.cells as i32;
        let u = grid_u(x, self.cells);
        let v = grid_u(y, self.cells);
        let i = (u.floor() as i32).clamp(0, n - 1);
        let j = (v.floor() as i32).clamp(0, n - 1);
        let s = (u - f64::from(i)).clamp(0.0, 1.0);
        let t = (v - f64::from(j)).clamp(0.0, 1.0);
        let nodes = self.stencil(face, i, j);
        let ws = catmull_rom(s);
        let wt = catmull_rom(t);
        let mut h = 0.0;
        for jj in 0..4 {
            let r = &nodes[jj * 4..jj * 4 + 4];
            let row = ws[0] * f64::from(r[0])
                + ws[1] * f64::from(r[1])
                + ws[2] * f64::from(r[2])
                + ws[3] * f64::from(r[3]);
            h += wt[jj] * row;
        }
        h
    }

    /// Fills the ghost ring of every face with the neighbouring face's interpolant at the ghost
    /// direction (the interior must be complete first).
    pub(crate) fn fill_ghosts(&mut self) {
        let n = self.cells as i32;
        let mut writes: Vec<(CubeFace, i32, i32, f32)> = Vec::new();
        for face in 0..6u8 {
            let ring = (-1..=n + 1).flat_map(move |i| [(i, -1), (i, n + 1), (-1, i), (n + 1, i)]);
            for (i, j) in ring {
                let d = node_direction(face, n, i, j);
                let (f, x, y) = locate(d);
                let v = if f == face {
                    // A corner ghost can project back onto its own face; take the clamped node.
                    let (ci, cj) = self.nearest_node(x, y);
                    self.get(face, ci, cj)
                } else {
                    self.interpolate_interior(f, x, y) as f32
                };
                writes.push((face, i, j, v));
            }
        }
        for (face, i, j, v) in writes {
            self.set(face, i, j, v);
        }
    }

    /// Catmull-Rom from interior nodes only (ghosts clamped to the edge), used while the ghosts
    /// are being built.
    fn interpolate_interior(&self, face: CubeFace, x: f64, y: f64) -> f64 {
        let n = self.cells as i32;
        let u = grid_u(x, self.cells);
        let v = grid_u(y, self.cells);
        let i = (u.floor() as i32).clamp(0, n - 1);
        let j = (v.floor() as i32).clamp(0, n - 1);
        let s = (u - f64::from(i)).clamp(0.0, 1.0);
        let t = (v - f64::from(j)).clamp(0.0, 1.0);
        let ws = catmull_rom(s);
        let wt = catmull_rom(t);
        let mut h = 0.0;
        for (jj, wj) in wt.iter().enumerate() {
            let nj = (j - 1 + jj as i32).clamp(0, n);
            let mut row = 0.0;
            for (ii, wi) in ws.iter().enumerate() {
                let ni = (i - 1 + ii as i32).clamp(0, n);
                row += wi * f64::from(self.get(face, ni, nj));
            }
            h += wj * row;
        }
        h
    }

    /// The next mip: half the cells, each node the box filter of the 3 x 3 (edges 2 x 3, corners
    /// 2 x 2) nodes around its position on the finer grid, ghosts refilled.
    pub(crate) fn half(&self) -> FaceGrids {
        let n = self.cells as i32;
        let m = (n / 2).max(1);
        let mut out = FaceGrids::new(m as u32, 0.0);
        for face in 0..6u8 {
            for j in 0..=m {
                for i in 0..=m {
                    let (ci, cj) = (2 * i, 2 * j);
                    let mut sum = 0.0f64;
                    let mut count = 0.0;
                    for dj in -1..=1 {
                        for di in -1..=1 {
                            let (ii, jj) = (ci + di, cj + dj);
                            if ii < 0 || jj < 0 || ii > n || jj > n {
                                continue;
                            }
                            sum += f64::from(self.get(face, ii, jj));
                            count += 1.0;
                        }
                    }
                    out.set(face, i, j, (sum / count) as f32);
                }
            }
        }
        out.fill_ghosts();
        out
    }

    /// Nodes without the ghost ring, six faces of `(cells + 1)^2`, face major.
    pub(crate) fn interior(&self) -> Vec<f32> {
        let n = self.cells as i32;
        let mut out = Vec::with_capacity(6 * ((n + 1) * (n + 1)) as usize);
        for face in 0..6u8 {
            for j in 0..=n {
                for i in 0..=n {
                    out.push(self.get(face, i, j));
                }
            }
        }
        out
    }
}

#[inline(always)]
fn catmull_rom(t: f64) -> [f64; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        0.5 * (-t3 + 2.0 * t2 - t),
        0.5 * (3.0 * t3 - 5.0 * t2 + 2.0),
        0.5 * (-3.0 * t3 + 4.0 * t2 + t),
        0.5 * (t3 - t2),
    ]
}

/// A Catmull-Rom patch exceeds the range of its 16 nodes by at most this fraction of the range
/// (the planet sampler documents the derivation).
pub(crate) const CATMULL_ROM_OVERSHOOT: f32 = 9.0 / 32.0;

/// Per cell lowest and highest surface, level 0 at the atlas cells, halving to one cell per face.
#[derive(Debug, Clone, PartialEq)]
pub struct BoundsPyramid {
    pub(crate) levels: Vec<BoundsLevel>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BoundsLevel {
    pub(crate) cells: u32,
    pub(crate) lo: Vec<f32>,
    pub(crate) hi: Vec<f32>,
}

impl BoundsLevel {
    #[inline(always)]
    fn index(&self, face: CubeFace, i: i32, j: i32) -> usize {
        let n = self.cells as usize;
        let i = (i.max(0) as usize).min(n - 1);
        let j = (j.max(0) as usize).min(n - 1);
        usize::from(face) * n * n + j * n + i
    }
}

impl BoundsPyramid {
    /// Level 0 from per cell `low` and `high` surface reach around the elevation nodes of each
    /// cell's 4 x 4 stencil (the interpolant stays within the stencil's range widened by the
    /// overshoot), then the max and min over 2 x 2 blocks down to one cell per face.
    pub(crate) fn build(
        elevation: &FaceGrids,
        low_reach: &FaceGrids,
        high_reach: &FaceGrids,
    ) -> Self {
        let n = elevation.cells as i32;
        let mut lo = Vec::with_capacity(6 * (n * n) as usize);
        let mut hi = Vec::with_capacity(6 * (n * n) as usize);
        for face in 0..6u8 {
            for j in 0..n {
                for i in 0..n {
                    let nodes = elevation.stencil(face, i, j);
                    let lows = low_reach.stencil(face, i, j);
                    let highs = high_reach.stencil(face, i, j);
                    let mut e_lo = f32::MAX;
                    let mut e_hi = f32::MIN;
                    let mut reach_lo = 0.0f32;
                    let mut reach_hi = 0.0f32;
                    for k in 0..16 {
                        e_lo = e_lo.min(nodes[k]);
                        e_hi = e_hi.max(nodes[k]);
                        reach_lo = reach_lo.max(lows[k]);
                        reach_hi = reach_hi.max(highs[k]);
                    }
                    let overshoot = CATMULL_ROM_OVERSHOOT * (e_hi - e_lo);
                    lo.push(e_lo - overshoot - reach_lo);
                    hi.push(e_hi + overshoot + reach_hi);
                }
            }
        }
        let mut levels = vec![BoundsLevel {
            cells: n as u32,
            lo,
            hi,
        }];
        while levels.last().is_some_and(|l| l.cells > 1) {
            let prev = levels.last().unwrap();
            let m = prev.cells.div_ceil(2);
            let mut lo = Vec::with_capacity(6 * (m * m) as usize);
            let mut hi = Vec::with_capacity(6 * (m * m) as usize);
            for face in 0..6u8 {
                for j in 0..m as i32 {
                    for i in 0..m as i32 {
                        let mut l = f32::MAX;
                        let mut h = f32::MIN;
                        for dj in 0..2 {
                            for di in 0..2 {
                                let (ci, cj) = (2 * i + di, 2 * j + dj);
                                if ci >= prev.cells as i32 || cj >= prev.cells as i32 {
                                    continue;
                                }
                                let k = prev.index(face, ci, cj);
                                l = l.min(prev.lo[k]);
                                h = h.max(prev.hi[k]);
                            }
                        }
                        lo.push(l);
                        hi.push(h);
                    }
                }
            }
            levels.push(BoundsLevel { cells: m, lo, hi });
        }
        Self { levels }
    }

    pub(crate) fn cell(&self, face: CubeFace, mip: u8, i: i32, j: i32) -> (f32, f32) {
        let level = &self.levels[usize::from(mip).min(self.levels.len() - 1)];
        let k = level.index(face, i, j);
        (level.lo[k], level.hi[k])
    }

    /// Bounds over an inclusive range of level 0 cells, through the pyramid level whose cells
    /// cover the range with at most 4 x 4 lookups.
    pub(crate) fn over(
        &self,
        face: CubeFace,
        i_lo: i32,
        i_hi: i32,
        j_lo: i32,
        j_hi: i32,
    ) -> (f32, f32) {
        let n = self.levels[0].cells as i32;
        let i_lo = i_lo.clamp(0, n - 1);
        let j_lo = j_lo.clamp(0, n - 1);
        let i_hi = i_hi.clamp(i_lo, n - 1);
        let j_hi = j_hi.clamp(j_lo, n - 1);
        let span = (i_hi - i_lo).max(j_hi - j_lo) + 1;
        let mut mip = 0usize;
        let mut shift = 0;
        while span >> shift > 3 && mip + 1 < self.levels.len() {
            mip += 1;
            shift += 1;
        }
        let level = &self.levels[mip];
        let mut lo = f32::MAX;
        let mut hi = f32::MIN;
        for j in (j_lo >> shift)..=(j_hi >> shift) {
            for i in (i_lo >> shift)..=(i_hi >> shift) {
                let k = level.index(face, i, j);
                lo = lo.min(level.lo[k]);
                hi = hi.max(level.hi[k]);
            }
        }
        (lo, hi)
    }

    pub(crate) fn global(&self) -> (f32, f32) {
        let top = self
            .levels
            .last()
            .expect("a pyramid has at least one level");
        let lo = top.lo.iter().copied().fold(f32::MAX, f32::min);
        let hi = top.hi.iter().copied().fold(f32::MIN, f32::max);
        (lo, hi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ghosts_match_the_neighbouring_face_for_a_smooth_field() {
        // A field that is a smooth function of the direction interpolates across faces to within
        // the Catmull-Rom error.
        let n = 32;
        let mut g = FaceGrids::new(n, 0.0);
        let f = |d: glam::DVec3| (d.x * 2.0 + d.y * d.z + 0.5 * d.z * d.z) as f32;
        for face in 0..6u8 {
            for j in 0..=n as i32 {
                for i in 0..=n as i32 {
                    g.set(face, i, j, f(node_direction(face, n as i32, i, j)));
                }
            }
        }
        g.fill_ghosts();
        for face in 0..6u8 {
            for i in -1..=n as i32 + 1 {
                for (gi, gj) in [(i, -1), (i, n as i32 + 1), (-1, i), (n as i32 + 1, i)] {
                    let d = node_direction(face, n as i32, gi, gj);
                    let got = g.get(face, gi, gj);
                    assert!(
                        (got - f(d)).abs() < 2e-3,
                        "face {face} ghost ({gi}, {gj}): {got} vs {}",
                        f(d)
                    );
                }
            }
        }
        let half = g.half();
        assert_eq!(half.cells, 16);
        assert_eq!(g.interior().len(), 6 * 33 * 33);
    }

    #[test]
    fn bounds_contain_every_interpolated_value() {
        let n = 16;
        let mut g = FaceGrids::new(n, 0.0);
        for face in 0..6u8 {
            for j in -1..=n as i32 + 1 {
                for i in -1..=n as i32 + 1 {
                    let h = crate::seed::splitmix64(
                        (face as u64) << 40 | ((i + 2) as u64) << 20 | (j + 2) as u64,
                    );
                    g.set(face, i, j, (h & 0xffff) as f32 / 65535.0 * 1000.0 - 500.0);
                }
            }
        }
        let zero = FaceGrids::new(n, 0.0);
        let pyramid = BoundsPyramid::build(&g, &zero, &zero);
        assert_eq!(pyramid.levels.len(), 5);
        for face in 0..6u8 {
            for k in 0..500 {
                let x = (k as f64 / 500.0) * 2.0 - 1.0;
                let y = ((k * 7 % 500) as f64 / 500.0) * 2.0 - 1.0;
                let v = g.interpolate(face, x, y) as f32;
                let i = (grid_u(x, n).floor() as i32).clamp(0, n as i32 - 1);
                let j = (grid_u(y, n).floor() as i32).clamp(0, n as i32 - 1);
                let (lo, hi) = pyramid.cell(face, 0, i, j);
                assert!(lo <= v && v <= hi, "{v} outside {lo}..{hi}");
                let (lo2, hi2) = pyramid.over(face, i - 3, i + 3, j - 3, j + 3);
                assert!(lo2 <= lo && hi2 >= hi);
            }
        }
        let (glo, ghi) = pyramid.global();
        assert!(glo < -400.0 && ghi > 400.0);
    }
}
