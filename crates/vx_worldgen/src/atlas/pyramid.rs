//! Face grids with ghost rings, their interpolation, the identity of the shared edge nodes, the
//! elevation mips, the per cell river lists and the surface range pyramid (D31, D32). Owned by M3
//! workstream A2 after the interface commit.

use std::f64::consts::FRAC_PI_2;

use glam::DVec3;

use crate::cubemap::{
    CubeFace, SPACING_MAX_OVER_MEAN, gnomonic_from_grid, gnomonic_on, node_direction_from,
};

use super::{River, RiverSegment, grid_u, locate, node_direction};

/// Six face grids of one scalar channel: `cells + 1` nodes per edge plus a ghost ring on each
/// side, so indices run from -1 to `cells + 1`.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceGrids {
    pub(crate) cells: u32,
    pub(crate) data: Vec<f32>,
}

/// The Catmull-Rom cell and the weights of one gnomonic position, shared by every channel of a
/// grid size.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CellWeights {
    i: i32,
    j: i32,
    s: [f64; 4],
    t: [f64; 4],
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
        nearest_node_of(self.cells, x, y)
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

    /// The cell and weights of gnomonic `(x, y)` on a grid of `cells` cells.
    #[inline]
    pub(crate) fn weights(cells: u32, x: f64, y: f64) -> CellWeights {
        let n = cells as i32;
        let u = grid_u(x, cells);
        let v = grid_u(y, cells);
        let i = (u.floor() as i32).clamp(0, n - 1);
        let j = (v.floor() as i32).clamp(0, n - 1);
        let s = (u - f64::from(i)).clamp(0.0, 1.0);
        let t = (v - f64::from(j)).clamp(0.0, 1.0);
        CellWeights {
            i,
            j,
            s: catmull_rom(s),
            t: catmull_rom(t),
        }
    }

    /// The interpolant for weights from [`FaceGrids::weights`] of the same grid size.
    #[inline]
    pub(crate) fn apply(&self, face: CubeFace, w: &CellWeights) -> f64 {
        let nodes = self.stencil(face, w.i, w.j);
        let mut h = 0.0;
        for jj in 0..4 {
            let r = &nodes[jj * 4..jj * 4 + 4];
            let row = w.s[0] * f64::from(r[0])
                + w.s[1] * f64::from(r[1])
                + w.s[2] * f64::from(r[2])
                + w.s[3] * f64::from(r[3]);
            h += w.t[jj] * row;
        }
        h
    }

    /// Catmull-Rom interpolant at gnomonic `(x, y)` on `face`.
    pub(crate) fn interpolate(&self, face: CubeFace, x: f64, y: f64) -> f64 {
        self.apply(face, &Self::weights(self.cells, x, y))
    }

    /// Fills the ghost ring of every face with the neighbouring face's interpolant at the ghost
    /// direction (the interior must be complete first).
    pub(crate) fn fill_ghosts(&mut self) {
        let n = self.cells as i32;
        let mut writes: Vec<(CubeFace, i32, i32, f32)> = Vec::new();
        for face in 0..6u8 {
            for (i, j) in ghost_ring(n) {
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
        let w = Self::weights(self.cells, x, y);
        let mut h = 0.0;
        for (jj, wj) in w.t.iter().enumerate() {
            let nj = (w.j - 1 + jj as i32).clamp(0, n);
            let mut row = 0.0;
            for (ii, wi) in w.s.iter().enumerate() {
                let ni = (w.i - 1 + ii as i32).clamp(0, n);
                row += wi * f64::from(self.get(face, ni, nj));
            }
            h += wj * row;
        }
        h
    }

    /// The next mip: half the cells, each node the box filter of the 3 x 3 (edges 2 x 3, corners
    /// 2 x 2) nodes around its position on the finer grid, the copies of every shared cube edge
    /// node set to their mean (each face filters alone, so the copies differ and the surface would
    /// step along the cube edges, rule 6), ghosts refilled.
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
        NodeIdentity::new(m as u32).sync_mean(&mut out.data);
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

/// The nearest node (clamped into the face) to gnomonic `(x, y)` on a grid of `cells` cells.
#[inline]
pub(crate) fn nearest_node_of(cells: u32, x: f64, y: f64) -> (i32, i32) {
    let n = cells as i32;
    let i = (grid_u(x, cells).round() as i32).clamp(0, n);
    let j = (grid_u(y, cells).round() as i32).clamp(0, n);
    (i, j)
}

/// The ghost positions of one face, corners included.
fn ghost_ring(n: i32) -> impl Iterator<Item = (i32, i32)> {
    (-1..=n + 1).flat_map(move |i| [(i, -1), (i, n + 1), (-1, i), (n + 1, i)])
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

/// Fills the ghost ring of a face major channel in the layout of [`FaceGrids`] (`cells` cells)
/// with the nearest interior node of the neighbouring face, for channels that are never
/// interpolated (biome ids, water levels).
pub(crate) fn fill_ghosts_nearest<T: Copy>(data: &mut [T], cells: u32) {
    let n = cells as i32;
    let stride = (cells + 3) as usize;
    let at = |face: CubeFace, i: i32, j: i32| {
        usize::from(face) * stride * stride + (j + 1) as usize * stride + (i + 1) as usize
    };
    debug_assert_eq!(data.len(), 6 * stride * stride);
    let mut writes: Vec<(usize, usize)> = Vec::new();
    for face in 0..6u8 {
        for (i, j) in ghost_ring(n) {
            let (f, x, y) = locate(node_direction(face, n, i, j));
            let (ci, cj) = nearest_node_of(cells, x, y);
            writes.push((at(face, i, j), at(f, ci, cj)));
        }
    }
    for (dst, src) in writes {
        data[dst] = data[src];
    }
}

/// Identity of the nodes of a face grid: a node on a cube edge or corner exists once per face
/// that shares it, and this gives every such group one vertex number, so that per vertex stages
/// (climate, flood fills) treat the sphere as `6 cells^2 + 2` unique points and values stay equal
/// across faces. An interior slot is `face (cells + 1)^2 + j (cells + 1) + i`.
#[derive(Debug, Clone)]
pub(crate) struct NodeIdentity {
    cells: u32,
    /// Vertex of every interior slot.
    pub(crate) vertex: Vec<u32>,
    /// The lowest interior slot of every vertex.
    pub(crate) rep: Vec<u32>,
    /// `(vertex, slot)` of the other slots of edge and corner vertices, sorted.
    extra: Vec<(u32, u32)>,
}

impl NodeIdentity {
    pub(crate) fn new(cells: u32) -> Self {
        let n = cells as i32;
        let side = (n + 1) as usize;
        let total = 6 * side * side;
        let mut vertex = vec![u32::MAX; total];
        let mut rep: Vec<u32> = Vec::with_capacity(6 * (cells as usize).pow(2) + 2);
        let mut extra = Vec::new();
        for face in 0..6u8 {
            for j in 0..=n {
                for i in 0..=n {
                    let s = slot_of(cells, face, i, j);
                    if vertex[s] != u32::MAX {
                        continue;
                    }
                    let id = rep.len() as u32;
                    rep.push(s as u32);
                    vertex[s] = id;
                    if i != 0 && i != n && j != 0 && j != n {
                        continue;
                    }
                    let d = node_direction(face, n, i, j);
                    for other in face + 1..6 {
                        let Some((x, y)) = gnomonic_on(other, d) else {
                            continue;
                        };
                        if x.abs() > 1.0 + 1e-9 || y.abs() > 1.0 + 1e-9 {
                            continue;
                        }
                        let (ni, nj) = nearest_node_of(cells, x, y);
                        if (node_direction(other, n, ni, nj) - d).length_squared() > 1e-18 {
                            continue;
                        }
                        let s2 = slot_of(cells, other, ni, nj);
                        if vertex[s2] == u32::MAX {
                            vertex[s2] = id;
                            extra.push((id, s2 as u32));
                        }
                    }
                }
            }
        }
        Self {
            cells,
            vertex,
            rep,
            extra,
        }
    }

    pub(crate) fn vertex_count(&self) -> usize {
        self.rep.len()
    }

    #[inline(always)]
    pub(crate) fn slot(&self, face: CubeFace, i: i32, j: i32) -> usize {
        slot_of(self.cells, face, i, j)
    }

    /// Face, `i` and `j` of an interior slot.
    #[inline(always)]
    pub(crate) fn decode(&self, slot: usize) -> (CubeFace, i32, i32) {
        let side = self.cells as usize + 1;
        let face = slot / (side * side);
        let rem = slot - face * side * side;
        (face as u8, (rem % side) as i32, (rem / side) as i32)
    }

    /// Index into a face major channel (the layout of [`FaceGrids`]) of an interior slot.
    #[inline(always)]
    pub(crate) fn data_index(&self, slot: usize) -> usize {
        let side = self.cells as usize + 1;
        let stride = side + 2;
        let face = slot / (side * side);
        let rem = slot - face * side * side;
        face * stride * stride + (rem / side + 1) * stride + (rem % side + 1)
    }

    /// The slots of `vertex` other than its representative (empty off the cube edges).
    pub(crate) fn extra_slots(&self, vertex: u32) -> &[(u32, u32)] {
        let lo = self.extra.partition_point(|&(v, _)| v < vertex);
        let hi = lo + self.extra[lo..].partition_point(|&(v, _)| v <= vertex);
        &self.extra[lo..hi]
    }

    /// Whether an interior slot lies on a cube edge (it may then have other slots).
    #[inline(always)]
    pub(crate) fn on_edge(&self, slot: usize) -> bool {
        let (_, i, j) = self.decode(slot);
        let n = self.cells as i32;
        i == 0 || j == 0 || i == n || j == n
    }

    /// Copies the representative's value over the other slots of every shared node, in a channel
    /// in the layout of [`FaceGrids`].
    pub(crate) fn sync<T: Copy>(&self, data: &mut [T]) {
        for &(v, s) in &self.extra {
            let from = self.data_index(self.rep[v as usize] as usize);
            data[self.data_index(s as usize)] = data[from];
        }
    }

    /// Sets every slot of every shared node to the mean of the node's copies, in a channel in the
    /// layout of [`FaceGrids`]; the sum runs in slot order, so the result is deterministic.
    pub(crate) fn sync_mean(&self, data: &mut [f32]) {
        for group in self.extra.chunk_by(|a, b| a.0 == b.0) {
            let rep = self.data_index(self.rep[group[0].0 as usize] as usize);
            let mut sum = f64::from(data[rep]);
            for &(_, s) in group {
                sum += f64::from(data[self.data_index(s as usize)]);
            }
            let mean = (sum / (group.len() + 1) as f64) as f32;
            data[rep] = mean;
            for &(_, s) in group {
                data[self.data_index(s as usize)] = mean;
            }
        }
    }
}

#[inline(always)]
fn slot_of(cells: u32, face: CubeFace, i: i32, j: i32) -> usize {
    let side = cells as usize + 1;
    usize::from(face) * side * side + j as usize * side + i as usize
}

/// The segments whose valley reaches each cell, as CSR lists, and the deepest channel near each
/// cell.
#[derive(Debug, Clone)]
pub(crate) struct RiverCells {
    /// `6 cells^2 + 1` offsets, or empty without segments.
    pub(crate) offsets: Vec<u32>,
    pub(crate) segments: Vec<RiverSegment>,
    /// Per cell, the deepest channel of any listed segment (0 without one).
    pub(crate) depth_m: Vec<f32>,
    /// Per cell, the lowest channel floor (river level less depth) of any listed segment
    /// (`f32::MAX` without one).
    pub(crate) floor_m: Vec<f32>,
}

/// Cell centre to cell corner distance over the largest node spacing, with margin for sheared
/// cells near the cube corners.
const CELL_REACH_OVER_SPACING: f64 = 0.9;

/// Lists, for every cell of the grid, the river segments whose valley reaches it: a segment is
/// near a cell when the distance from the cell centre to the segment is under half the valley
/// width (`valley_width_factor` times the wider end) plus the cell's reach. Segments are visited
/// in river and point order, so each list is in segment order. The distance is the chord, which
/// is never longer than the arc, so the lists are a superset of the great circle test.
pub(crate) fn river_cells(
    rivers: &[River],
    valley_width_factor: f64,
    radius_m: f64,
    cells: u32,
) -> RiverCells {
    let n = cells as i32;
    let cell_count = 6 * (cells as usize) * (cells as usize);
    let segment_count: usize = rivers
        .iter()
        .map(|r| r.points.len().saturating_sub(1))
        .sum();
    if segment_count == 0 {
        return RiverCells {
            offsets: Vec::new(),
            segments: Vec::new(),
            depth_m: vec![0.0; cell_count],
            floor_m: vec![f32::MAX; cell_count],
        };
    }
    let mean_spacing_m = FRAC_PI_2 * radius_m / f64::from(cells);
    let reach_m = CELL_REACH_OVER_SPACING * SPACING_MAX_OVER_MEAN * mean_spacing_m;
    let spacing_chord = mean_spacing_m / radius_m;
    let centre_g = |i: i32| gnomonic_from_grid(f64::from(2 * i + 1 - n) / f64::from(n));
    let cell_of = |face: CubeFace, x: f64, y: f64| -> (CubeFace, i32, i32) {
        let u = grid_u(x, cells);
        let v = grid_u(y, cells);
        (
            face,
            (u.floor() as i32).clamp(0, n - 1),
            (v.floor() as i32).clamp(0, n - 1),
        )
    };
    // The real cell next to `(i, j)` of `face`, across a cube edge when out of range.
    let resolve = |face: CubeFace, i: i32, j: i32| -> (CubeFace, i32, i32) {
        if (0..n).contains(&i) && (0..n).contains(&j) {
            return (face, i, j);
        }
        let d = node_direction_from(face, centre_g(i), centre_g(j));
        let (f, x, y) = locate(d);
        cell_of(f, x, y)
    };

    let mut stamp = vec![0u32; cell_count];
    let mut depth_m = vec![0.0f32; cell_count];
    let mut floor_m = vec![f32::MAX; cell_count];
    let mut listed: Vec<RiverSegment> = Vec::with_capacity(segment_count);
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    let mut queue: Vec<(CubeFace, i32, i32)> = Vec::new();
    let mut stamp_id = 0u32;
    for (ri, river) in rivers.iter().enumerate() {
        for from in 0..river.points.len().saturating_sub(1) {
            let (pa, pb) = (&river.points[from], &river.points[from + 1]);
            stamp_id += 1;
            let global = listed.len() as u32;
            listed.push(RiverSegment {
                river: ri as u32,
                from: from as u32,
            });
            let valley_half_m = 0.5 * valley_width_factor * f64::from(pa.width_m.max(pb.width_m));
            let near = (valley_half_m + reach_m) / radius_m;
            let expand = near + SPACING_MAX_OVER_MEAN * spacing_chord;
            let seg = Segment::new(pa.dir, pb.dir);
            let depth = pa.depth_m.max(pb.depth_m);
            let floor = (pa.level_m - pa.depth_m).min(pb.level_m - pb.depth_m);

            queue.clear();
            let pieces = (seg.length / (0.5 * spacing_chord)).ceil().max(1.0) as usize;
            for k in 0..=pieces {
                let (f, x, y) = locate(seg.point(k as f64 / pieces as f64));
                let (f, i, j) = cell_of(f, x, y);
                let c = slot_cell(cells, f, i, j);
                if stamp[c] != stamp_id {
                    stamp[c] = stamp_id;
                    queue.push((f, i, j));
                }
            }
            let mut head = 0;
            while head < queue.len() {
                let (f, i, j) = queue[head];
                head += 1;
                let c = node_direction_from(f, centre_g(i), centre_g(j));
                let distance = seg.chord_distance(c);
                if distance <= near {
                    let cell = slot_cell(cells, f, i, j);
                    pairs.push((cell as u32, global));
                    depth_m[cell] = depth_m[cell].max(depth);
                    floor_m[cell] = floor_m[cell].min(floor);
                }
                if distance > expand {
                    continue;
                }
                for dj in -1..=1 {
                    for di in -1..=1 {
                        if di == 0 && dj == 0 {
                            continue;
                        }
                        let (nf, ni, nj) = resolve(f, i + di, j + dj);
                        let nc = slot_cell(cells, nf, ni, nj);
                        if stamp[nc] != stamp_id {
                            stamp[nc] = stamp_id;
                            queue.push((nf, ni, nj));
                        }
                    }
                }
            }
        }
    }

    // Stable counting sort by cell keeps each list in segment order.
    let mut offsets = vec![0u32; cell_count + 1];
    for &(cell, _) in &pairs {
        offsets[cell as usize + 1] += 1;
    }
    for c in 0..cell_count {
        offsets[c + 1] += offsets[c];
    }
    let mut cursor: Vec<u32> = offsets[..cell_count].to_vec();
    let mut segments = vec![RiverSegment { river: 0, from: 0 }; pairs.len()];
    for &(cell, global) in &pairs {
        let at = &mut cursor[cell as usize];
        segments[*at as usize] = listed[global as usize];
        *at += 1;
    }
    RiverCells {
        offsets,
        segments,
        depth_m,
        floor_m,
    }
}

#[inline(always)]
fn slot_cell(cells: u32, face: CubeFace, i: i32, j: i32) -> usize {
    let n = cells as usize;
    (usize::from(face) * n + j as usize) * n + i as usize
}

/// A great circle arc between two unit directions.
struct Segment {
    a: DVec3,
    b: DVec3,
    normal: Option<DVec3>,
    length: f64,
}

impl Segment {
    fn new(a: DVec3, b: DVec3) -> Self {
        let cross = a.cross(b);
        let l2 = cross.length_squared();
        Self {
            a,
            b,
            normal: (l2 > 1e-24).then(|| cross / l2.sqrt()),
            length: (b - a).length(),
        }
    }

    /// The point a fraction `t` along the chord, on the sphere.
    fn point(&self, t: f64) -> DVec3 {
        (self.a + (self.b - self.a) * t).normalize_or(self.a)
    }

    /// Chord distance from the unit direction `c` to the arc.
    fn chord_distance(&self, c: DVec3) -> f64 {
        let ends = (c - self.a).length().min((c - self.b).length());
        let Some(n) = self.normal else {
            return ends;
        };
        let q = c - n * c.dot(n);
        let ql = q.length();
        if ql < 1e-12 {
            return ends;
        }
        let p = q / ql;
        if self.a.cross(p).dot(n) >= 0.0 && p.cross(self.b).dot(n) >= 0.0 {
            (c - p).length()
        } else {
            ends
        }
    }
}

/// A Catmull-Rom patch exceeds the range of its 16 nodes by at most this fraction of the range
/// (the planet sampler documents the derivation).
pub(crate) const CATMULL_ROM_OVERSHOOT: f32 = 9.0 / 32.0;

/// Per cell lowest and highest surface, level 0 at the atlas cells, halving to one cell per face.
///
/// A cell's range covers the surface that the sampler builds inside it from the level 0 nodes
/// (the Catmull-Rom interpolant of the 4 x 4 stencil, the river carve of the segments listed for
/// the cell and the shape noise at the cell's roughness). The coarser elevation mips average
/// nodes up to `2^(mip + 1) - 1` cells beyond the cell, so a caller that bounds a mip surface
/// pads its cell range by that margin.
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
    /// Level 0 from the elevation nodes of each cell's 4 x 4 stencil (the interpolant stays
    /// within the stencil's range widened by the overshoot), less the channel of the deepest
    /// river listed for the cell (`carve_depth_m` below the interpolant, or down to
    /// `carve_floor_m`, whichever is lower), widened by the noise reach of the stencil on both
    /// sides; then the max and min over 2 x 2 blocks down to one cell per face. The carve slices
    /// hold one value per cell and may be empty. `landmark_m`, when given, holds per node the
    /// most the landmarks lower (first grid) and raise (second) the ground there: the low bound
    /// drops and the high bound rises by the largest of each over the stencil (D68).
    pub(crate) fn build(
        elevation: &FaceGrids,
        noise_reach_m: &FaceGrids,
        carve_depth_m: &[f32],
        carve_floor_m: &[f32],
        landmark_m: Option<(&FaceGrids, &FaceGrids)>,
    ) -> Self {
        let n = elevation.cells as i32;
        let mut lo = Vec::with_capacity(6 * (n * n) as usize);
        let mut hi = Vec::with_capacity(6 * (n * n) as usize);
        let mut cell = 0usize;
        for face in 0..6u8 {
            for j in 0..n {
                for i in 0..n {
                    let nodes = elevation.stencil(face, i, j);
                    let reaches = noise_reach_m.stencil(face, i, j);
                    let (mut e_lo, mut e_hi) = (f32::MAX, f32::MIN);
                    let (mut r_lo, mut r_hi) = (f32::MAX, f32::MIN);
                    for k in 0..16 {
                        e_lo = e_lo.min(nodes[k]);
                        e_hi = e_hi.max(nodes[k]);
                        r_lo = r_lo.min(reaches[k]);
                        r_hi = r_hi.max(reaches[k]);
                    }
                    let overshoot = CATMULL_ROM_OVERSHOOT * (e_hi - e_lo);
                    let reach = r_hi + CATMULL_ROM_OVERSHOOT * (r_hi - r_lo);
                    let mut low = e_lo - overshoot;
                    if let (Some(&depth), Some(&floor)) =
                        (carve_depth_m.get(cell), carve_floor_m.get(cell))
                    {
                        low = (low - depth).min(floor);
                    }
                    let (mut down, mut up) = (0.0f32, 0.0f32);
                    if let Some((d, u)) = landmark_m {
                        down = d.stencil(face, i, j).iter().copied().fold(0.0, f32::max);
                        up = u.stencil(face, i, j).iter().copied().fold(0.0, f32::max);
                    }
                    lo.push(low - reach - down);
                    hi.push(e_hi + overshoot + reach + up);
                    cell += 1;
                }
            }
        }
        let mut levels = vec![BoundsLevel {
            cells: n as u32,
            lo,
            hi,
        }];
        while let Some(prev) = levels.last().filter(|l| l.cells > 1) {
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
    use super::super::RiverPoint;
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
    fn ghosts_equal_the_neighbouring_faces_interpolant_at_the_ghost_direction() {
        // The ghost value is the neighbouring face's Catmull-Rom interpolant from its interior
        // nodes. Evaluating the public interpolant on a copy whose own ghost ring repeats the
        // edge nodes (the clamp that building the ghosts applies) must agree to rounding.
        let n = 24u32;
        let mut g = FaceGrids::new(n, 0.0);
        for face in 0..6u8 {
            for j in 0..=n as i32 {
                for i in 0..=n as i32 {
                    let h = crate::seed::splitmix64(
                        (face as u64) << 40 | ((i + 2) as u64) << 20 | (j + 2) as u64,
                    );
                    g.set(face, i, j, (h & 0xffff) as f32 / 65535.0 * 100.0);
                }
            }
        }
        let mut clamped = g.clone();
        let m = n as i32;
        for face in 0..6u8 {
            for k in -1..=m + 1 {
                let c = k.clamp(0, m);
                clamped.set(face, k, -1, g.get(face, c, 0));
                clamped.set(face, k, m + 1, g.get(face, c, m));
                clamped.set(face, -1, k, g.get(face, 0, c));
                clamped.set(face, m + 1, k, g.get(face, m, c));
            }
        }
        g.fill_ghosts();
        let mut checked = 0;
        for face in 0..6u8 {
            for (gi, gj) in ghost_ring(m) {
                let d = node_direction(face, m, gi, gj);
                let (other, x, y) = locate(d);
                if other == face {
                    continue;
                }
                let want = clamped.interpolate(other, x, y);
                let got = f64::from(g.get(face, gi, gj));
                assert!(
                    (got - want).abs() < 1e-5,
                    "face {face} ghost ({gi}, {gj}): {got} vs {want}"
                );
                // The ghost holds the f32 rounding of that interpolant exactly.
                assert_eq!(g.get(face, gi, gj), want as f32);
                checked += 1;
            }
        }
        assert!(checked > 6 * 4 * m as usize / 2, "{checked}");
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
        let pyramid = BoundsPyramid::build(&g, &zero, &[], &[], None);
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

    #[test]
    fn interpolation_through_shared_weights_matches_the_direct_form() {
        let n = 16;
        let mut g = FaceGrids::new(n, 0.0);
        for (k, v) in g.data.iter_mut().enumerate() {
            *v = (crate::seed::splitmix64(k as u64) & 0xffff) as f32 / 100.0;
        }
        for face in 0..6u8 {
            for k in 0..50 {
                let x = (k as f64 / 50.0) * 1.9 - 0.95;
                let y = ((k * 13 % 50) as f64 / 50.0) * 1.9 - 0.95;
                let w = FaceGrids::weights(n, x, y);
                assert_eq!(g.apply(face, &w), g.interpolate(face, x, y));
            }
        }
    }

    #[test]
    fn identity_has_one_vertex_per_sphere_point_and_equal_edge_values() {
        for n in [4u32, 8, 33] {
            let id = NodeIdentity::new(n);
            let nn = n as usize;
            assert_eq!(id.vertex_count(), 6 * nn * nn + 2);
            assert!(id.vertex.iter().all(|&v| (v as usize) < id.vertex_count()));
            let mut seen = vec![0u32; id.vertex_count()];
            for &v in &id.vertex {
                seen[v as usize] += 1;
            }
            // Interior nodes once, edge nodes twice, the eight corners three times.
            assert_eq!(seen.iter().filter(|&&c| c == 3).count(), 8);
            assert_eq!(seen.iter().filter(|&&c| c == 2).count(), 12 * (nn - 1));
            assert!(seen.iter().all(|&c| (1..=3).contains(&c)));
            for v in 0..id.vertex_count() as u32 {
                let rep = id.rep[v as usize] as usize;
                let (face, i, j) = id.decode(rep);
                let d = node_direction(face, n as i32, i, j);
                for &(_, s) in id.extra_slots(v) {
                    let (f2, i2, j2) = id.decode(s as usize);
                    assert!((node_direction(f2, n as i32, i2, j2) - d).length() < 1e-9);
                    assert_eq!(id.vertex[s as usize], v);
                }
            }
            let mut g = FaceGrids::new(n, 0.0);
            for (k, v) in g.data.iter_mut().enumerate() {
                *v = k as f32;
            }
            id.sync(&mut g.data);
            for slot in 0..id.vertex.len() {
                let rep = id.rep[id.vertex[slot] as usize] as usize;
                assert_eq!(g.data[id.data_index(slot)], g.data[id.data_index(rep)]);
            }
        }
    }

    #[test]
    fn every_elevation_mip_agrees_on_the_shared_edge_nodes() {
        let n = 32u32;
        let mut g = FaceGrids::new(n, 0.0);
        // A field that differs per face, so a per face box filter would split the copies.
        for (k, v) in g.data.iter_mut().enumerate() {
            *v = (k % 97) as f32 * 10.0;
        }
        NodeIdentity::new(n).sync(&mut g.data);
        let mut mip = g;
        while mip.cells >= 4 {
            mip = mip.half();
            let id = NodeIdentity::new(mip.cells);
            for slot in 0..id.vertex.len() {
                let rep = id.rep[id.vertex[slot] as usize] as usize;
                assert_eq!(
                    mip.data[id.data_index(slot)],
                    mip.data[id.data_index(rep)],
                    "mip of {} cells, slot {slot}",
                    mip.cells
                );
            }
        }
    }

    #[test]
    fn nearest_ghost_fill_copies_a_neighbouring_interior_node() {
        let n = 8u32;
        let stride = (n + 3) as usize;
        let mut data: Vec<u32> = vec![u32::MAX; 6 * stride * stride];
        let mut next = 0;
        for face in 0..6usize {
            for j in 1..=n as usize + 1 {
                for i in 1..=n as usize + 1 {
                    data[face * stride * stride + j * stride + i] = next;
                    next += 1;
                }
            }
        }
        fill_ghosts_nearest(&mut data, n);
        assert!(data.iter().all(|&v| v < next));
    }

    fn straight_river(points: usize, step: f64, width_m: f32, depth_m: f32) -> River {
        River {
            points: (0..points)
                .map(|k| RiverPoint {
                    dir: DVec3::new(1.0, 0.0, -(k as f64) * step).normalize(),
                    level_m: 100.0 - k as f32,
                    discharge_m3_s: 0.0,
                    width_m,
                    depth_m,
                })
                .collect(),
        }
    }

    #[test]
    fn river_lists_hold_the_cells_a_valley_reaches_and_nothing_far_away() {
        let n = 64u32;
        let radius_m = 600_000.0;
        let factor = 8.0;
        let river = straight_river(6, 0.01, 2_000.0, 20.0);
        let cells = river_cells(std::slice::from_ref(&river), factor, radius_m, n);
        assert_eq!(cells.offsets.len(), 6 * (n as usize).pow(2) + 1);
        let segments: Vec<Segment> = river
            .points
            .windows(2)
            .map(|w| Segment::new(w[0].dir, w[1].dir))
            .collect();
        let centre_g = |i: i32| gnomonic_from_grid(f64::from(2 * i + 1 - n as i32) / f64::from(n));
        let mut listed_cells = 0;
        for face in 0..6u8 {
            for j in 0..n as i32 {
                for i in 0..n as i32 {
                    let c = node_direction_from(face, centre_g(i), centre_g(j));
                    let cell = slot_cell(n, face, i, j);
                    let list = &cells.segments
                        [cells.offsets[cell] as usize..cells.offsets[cell + 1] as usize];
                    for (k, seg) in segments.iter().enumerate() {
                        let d_m = seg.chord_distance(c) * radius_m;
                        let listed = list.iter().any(|s| s.from == k as u32);
                        if d_m < 0.5 * factor * 2_000.0 {
                            assert!(listed, "cell {face}/{i}/{j} within the valley is unlisted");
                        }
                        if d_m > 0.5 * factor * 2_000.0 + 2.5 * 22_000.0 {
                            assert!(!listed, "cell {face}/{i}/{j} far away is listed");
                        }
                    }
                    if !list.is_empty() {
                        listed_cells += 1;
                        assert_eq!(cells.depth_m[cell], 20.0);
                        assert!(cells.floor_m[cell] <= 100.0 - 20.0);
                        assert!(list.windows(2).all(|w| w[0].from < w[1].from));
                    } else {
                        assert_eq!(cells.depth_m[cell], 0.0);
                    }
                }
            }
        }
        assert!(listed_cells >= 6, "{listed_cells}");
        assert_eq!(cells.segments.len(), cells.offsets[6 * 64 * 64] as usize);
    }
}
