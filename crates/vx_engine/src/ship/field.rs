//! The collision field of a ship: signed distances to the hull and its solid parts on the hull's
//! lattice (D86). Doors, ramps and moving pieces are not in it; they are boxes of their own. Nor
//! is a shell: its lattice would be far too large, and nobody walks there.

use glam::DVec3;

use super::build::{Cells, FILLED, fillings, in_blocks};
use super::model::ShipModel;

/// Empty space around everything solid, so that a walker beside the ship meets true distances.
const BORDER_M: f64 = 1.5;

/// Signed distance to a ship at rest, in ship space.
#[derive(Debug, Clone, PartialEq)]
pub struct HullField {
    cells: Cells,
    /// At the cells' centres, negative inside.
    distance_m: Vec<f32>,
    /// 0 outside and in the hull, else 1 plus the room's index.
    room: Vec<u8>,
}

impl HullField {
    /// Empty cells on every side. The outermost samples sit half a cell within the lattice.
    pub(super) fn border_cells(voxel_m: f64) -> f64 {
        (BORDER_M / voxel_m + 0.5).ceil()
    }

    pub(crate) fn new(model: &ShipModel, threads: usize) -> Self {
        profiling::scope!("ship field");
        let border = Self::border_cells(model.hull.voxel_m) as usize;
        let cells = Cells::around(model, border, |p| p.solid);
        let (solid, room) = Self::occupancy(model, &cells);
        let outside = squares_to(&cells, &solid, threads);
        let empty: Vec<bool> = solid.iter().map(|s| !s).collect();
        let inside = squares_to(&cells, &empty, threads);
        let half_cell = 0.5 * cells.voxel_m;
        let distance_m = outside
            .iter()
            .zip(&inside)
            .map(|(&o, &i)| ((f64::from(o).sqrt() - f64::from(i).sqrt()) * half_cell) as f32)
            .collect();
        Self {
            cells,
            distance_m,
            room,
        }
    }

    fn occupancy(model: &ShipModel, cells: &Cells) -> (Vec<bool>, Vec<u8>) {
        let mut solid = vec![false; cells.len()];
        let mut room = vec![0; cells.len()];
        for (h, c) in cells.hull_cells(&model.hull.grid) {
            solid[c] = model.hull.grid.cells[h] != 0;
            room[c] = if solid[c] { 0 } else { model.hull.room[h] };
        }
        for part in model.parts.iter().filter(|p| p.solid) {
            fillings(model, part, cells, |c, f| solid[c] |= f.any > FILLED);
        }
        (solid, room)
    }

    /// Signed distance from `p` to the nearest solid cell, negative inside: the exact distances
    /// at the cells' centres, blended between them. Away from the ship, past the lattice, a lower
    /// bound of the distance, to within the few millimetres the blend itself may be off.
    pub fn distance_m(&self, p: DVec3) -> f64 {
        let last = DVec3::from_array(self.cells.size.map(|s| (s - 1) as f64));
        let g = self.cells.local(p) - 0.5;
        let q = g.clamp(DVec3::ZERO, last);
        let blend = self.blend(q);
        if q == g {
            return blend;
        }
        // Everything solid lies in the convex box that `q` is the nearest point of, so the way
        // to `q` and the way on from there meet at a right angle or wider.
        let past = (g - q).length() * self.cells.voxel_m;
        past.hypot(blend)
    }

    /// Trilinear blend at `g`, in cells from the first centre.
    fn blend(&self, g: DVec3) -> f64 {
        let low = [0, 1, 2].map(|k| (g[k] as usize).min(self.cells.size[k] - 2));
        let f = g - DVec3::from_array(low.map(|c| c as f64));
        let [sx, sy, sz] = self.cells.strides();
        let first = self.cells.index(low);
        let at = |i: usize| f64::from(self.distance_m[i]);
        let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
        let row = |i: usize| lerp(at(i), at(i + sx), f.x);
        let slab = |i: usize| lerp(row(i), row(i + sy), f.y);
        lerp(slab(first), slab(first + sz), f.z)
    }

    /// Index of the room `p` is in, `None` outside and in the hull.
    pub fn room_at(&self, p: DVec3) -> Option<u8> {
        let g = self.cells.local(p).floor();
        let size = DVec3::from_array(self.cells.size.map(|s| s as f64));
        if !(g.cmpge(DVec3::ZERO).all() && g.cmplt(size).all()) {
            return None;
        }
        let c = g.to_array().map(|c| c as usize);
        self.room[self.cells.index(c)].checked_sub(1)
    }
}

/// No target in reach; far above any square, far below an overflow of the sums.
const NONE: u32 = 1 << 30;

/// The square of twice the gap, in cells, between a centre and the cube `k` cells along an axis.
fn gap(k: usize) -> u32 {
    let g = (2 * k as u32).saturating_sub(1);
    g * g
}

/// For each cell the square of twice the distance in cells from its centre to the cube of the
/// nearest target. The gaps along the axes add up as squares, so three passes find the exact
/// minimum (Felzenszwalb and Huttenlocher 2012, with a gap in place of the parabola). Whole
/// numbers throughout.
fn squares_to(cells: &Cells, target: &[bool], threads: usize) -> Vec<u32> {
    let [nx, ny, nz] = cells.size;
    let mut along_x = vec![NONE; target.len()];
    in_blocks(&mut along_x, nx * 64, threads, |first, block| {
        for (row, out) in block.chunks_mut(nx).enumerate() {
            let from = first + row * nx;
            let hits = &target[from..from + nx];
            let mut last = None;
            for x in 0..nx {
                last = if hits[x] { Some(x) } else { last };
                out[x] = last.map_or(NONE, |l| gap(x - l));
            }
            last = None;
            for x in (0..nx).rev() {
                last = if hits[x] { Some(x) } else { last };
                out[x] = out[x].min(last.map_or(NONE, |l| gap(l - x)));
            }
        }
    });
    let along_y = pass(&along_x, nx, nx, ny, |row| row % ny, threads);
    pass(&along_y, nx, nx * ny, nz, |row| row / ny, threads)
}

/// The least of the value plus the gap over the lines of `count` cells that are `stride` apart,
/// worked on a row of `nx` cells at a time; `place` is a row's position on its line.
fn pass(
    values: &[u32],
    nx: usize,
    stride: usize,
    count: usize,
    place: impl Fn(usize) -> usize + Sync,
    threads: usize,
) -> Vec<u32> {
    let mut least = values.to_vec();
    in_blocks(&mut least, nx * 32, threads, |first, block| {
        for (r, out) in block.chunks_mut(nx).enumerate() {
            let start = first + r * nx;
            let at = place(start / nx);
            let mut worst = out.iter().copied().max().unwrap_or(0);
            for k in 1..count {
                let gap = gap(k);
                if gap >= worst || (k > at && at + k >= count) {
                    break;
                }
                let mut lower = |row: &[u32]| {
                    for (o, v) in out.iter_mut().zip(row) {
                        *o = (*o).min(v.wrapping_add(gap));
                    }
                };
                if k <= at {
                    lower(&values[start - k * stride..][..nx]);
                }
                if at + k < count {
                    lower(&values[start + k * stride..][..nx]);
                }
                worst = out.iter().copied().max().unwrap_or(0);
            }
        }
    });
    least
}

#[cfg(test)]
mod tests;
