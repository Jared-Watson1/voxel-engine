//! The cells of the hull that a door closes, and whose they are.

use glam::DVec3;

use super::model::{Door, PartGrid};

/// The cells of a doorway belong to the room behind it but for the outermost layer, which belongs
/// to what lies before it (see [`Hull::room`]).
pub(super) fn split(grid: &PartGrid, room: &mut [u8], door: &Door, at_m: DVec3, voxel_m: f64) {
    let way = DoorCells::new(grid, door, at_m, voxel_m);
    let (inner, outer) = (way.beyond(grid, room, false), way.beyond(grid, room, true));
    let Some(inner) = inner.or(outer) else { return };
    let outer = outer.unwrap_or(0);
    let last = way.layers() - 1;
    for (layer, i) in way.cells(grid) {
        if grid.cells[i] == 0 {
            room[i] = if layer == last && last > 0 {
                outer
            } else {
                inner
            };
        }
    }
}

/// The cells of the hull in a doorway, by layers along the way out.
pub(super) struct DoorCells {
    low: [i64; 3],
    /// Past the last.
    high: [i64; 3],
    axis: usize,
    ahead: bool,
}

impl DoorCells {
    pub fn new(grid: &PartGrid, door: &Door, at_m: DVec3, voxel_m: f64) -> Self {
        let low = (door.way.centre_m - door.way.half_m - at_m) / voxel_m;
        let high = (door.way.centre_m + door.way.half_m - at_m) / voxel_m;
        let axis = door.out.abs().max_position();
        let size = grid.size.to_array();
        let span = |k: usize| {
            // The cells whose centres it holds, and at least one.
            let from = (low[k] - 0.5 - 1e-6).ceil() as i64;
            let to = (high[k] - 0.5 + 1e-6).floor() as i64;
            let from = from.clamp(0, i64::from(size[k]) - 1);
            (from, (to + 1).clamp(from + 1, i64::from(size[k])))
        };
        let spans = [span(0), span(1), span(2)];
        Self {
            low: spans.map(|s| s.0),
            high: spans.map(|s| s.1),
            axis,
            ahead: door.out[axis] > 0.0,
        }
    }

    pub fn layers(&self) -> i64 {
        self.high[self.axis] - self.low[self.axis]
    }

    /// Layer, counted from the inside, and index of each cell.
    pub fn cells<'a>(&'a self, grid: &PartGrid) -> impl Iterator<Item = (i64, usize)> + 'a {
        let [w, h, _] = grid.size.to_array().map(i64::from);
        let (low, high) = (self.low, self.high);
        (low[2]..high[2])
            .flat_map(move |z| {
                (low[1]..high[1]).flat_map(move |y| (low[0]..high[0]).map(move |x| [x, y, z]))
            })
            .map(move |c| {
                let k = self.axis;
                let layer = if self.ahead {
                    c[k] - low[k]
                } else {
                    high[k] - 1 - c[k]
                };
                (layer, (c[0] + w * (c[1] + h * c[2])) as usize)
            })
    }

    /// The most common room of the empty cells just past one end of the doorway, coded as in the
    /// hull; `None` if there is only hull.
    pub fn beyond(&self, grid: &PartGrid, room: &[u8], outwards: bool) -> Option<u8> {
        let k = self.axis;
        let at = if outwards == self.ahead {
            self.high[k]
        } else {
            self.low[k] - 1
        };
        if at < 0 || at >= i64::from(grid.size[k]) {
            return Some(0);
        }
        let mut layer = Self {
            low: self.low,
            high: self.high,
            ..*self
        };
        (layer.low[k], layer.high[k]) = (at, at + 1);
        let empty = layer.cells(grid).filter(|&(_, i)| grid.cells[i] == 0);
        most(empty.map(|(_, i)| room[i]))
    }
}

/// The value that comes most often, the lowest of equals.
pub(super) fn most(values: impl Iterator<Item = u8>) -> Option<u8> {
    let mut count = [0u32; 256];
    values.for_each(|v| count[v as usize] += 1);
    let best = (0..256).rev().max_by_key(|&v| count[v])?;
    (count[best] > 0).then_some(best as u8)
}
