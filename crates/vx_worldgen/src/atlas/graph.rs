//! The sphere graph of the atlas grid (D31): the `6 (N + 1)^2` face nodes deduplicated along the
//! twelve cube edges and eight corners into `6 N^2 + 2` unique vertices in flat arrays, with up to
//! eight neighbours each (face neighbours first, then diagonals, each group in increasing vertex
//! order), the distance to each neighbour and the area each vertex stands for. Also the scoped
//! thread helpers and the graph searches the pipeline stages share.

use glam::DVec3;

use crate::cubemap::{gnomonic_from_grid, node_direction_from};
use crate::seed::{derive_seed64, splitmix64};

use super::{FaceGrids, grid_u, locate, node_direction};

/// Most neighbours a vertex has: the eight of a face node; edge vertices have eight too, corner
/// vertices six (three face neighbours and three diagonals).
pub(crate) const MAX_NEIGHBOURS: usize = 8;

/// Marks an empty neighbour slot or a missing vertex.
pub(crate) const NONE: u32 = u32::MAX;

const STREAM_GRAPH_JITTER: u64 = 0x46;
/// Largest offset of a vertex's jittered position, in mean cells.
const JITTER: f64 = 0.25;
/// Shortest edge length in mean cells (the jitter can bring two corner vertices close).
const MIN_EDGE: f64 = 0.25;

pub(crate) struct SphereGraph {
    /// Cells per face edge.
    pub(crate) cells: u32,
    pub(crate) radius_m: f64,
    /// Unit direction per vertex.
    pub(crate) dirs: Vec<DVec3>,
    /// Vertex of each face node, `6 (cells + 1)^2` entries, face major, row major.
    pub(crate) face_vertex: Vec<u32>,
    /// `MAX_NEIGHBOURS` slots per vertex, the first `neighbour_count` used.
    pub(crate) neighbours: Vec<u32>,
    pub(crate) neighbour_count: Vec<u8>,
    /// How many of the used slots are face neighbours (the rest are diagonals).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) face_neighbour_count: Vec<u8>,
    /// Distance to each neighbour in metres: the chord between the jittered positions (within
    /// 1e-5 of the arc at 64 cells), symmetric.
    pub(crate) distance_m: Vec<f32>,
    /// Surface area per vertex; the areas sum to the sphere's.
    pub(crate) area_m2: Vec<f64>,
    /// Mean distance between face neighbours, the quarter great circle over the cells.
    pub(crate) spacing_m: f64,
}

impl SphereGraph {
    pub(crate) fn new(cells: u32, radius_m: f64, seed: u64, threads: usize) -> Self {
        let n = cells as i32;
        let side = (n + 1) as usize;
        let per_face = side * side;
        let node =
            |f: u8, i: i32, j: i32| usize::from(f) * per_face + j as usize * side + i as usize;

        // Owner of every face node: the face and node that `locate` assigns its direction to. Ties
        // between faces are exact on shared edges (the two equal components of the direction come
        // from the same factor), so both copies of an edge node name the same owner.
        let owner_of = |f: u8, i: i32, j: i32| -> usize {
            if i > 0 && j > 0 && i < n && j < n {
                return node(f, i, j);
            }
            let (of, x, y) = locate(node_direction(f, n, i, j));
            let oi = (grid_u(x, cells).round() as i32).clamp(0, n);
            let oj = (grid_u(y, cells).round() as i32).clamp(0, n);
            node(of, oi, oj)
        };
        let mut owner = vec![0usize; 6 * per_face];
        for f in 0..6u8 {
            for j in 0..=n {
                for i in 0..=n {
                    owner[node(f, i, j)] = owner_of(f, i, j);
                }
            }
        }
        let mut face_vertex = vec![NONE; 6 * per_face];
        let mut owned_nodes: Vec<usize> = Vec::with_capacity(6 * (cells as usize).pow(2) + 2);
        for (k, &o) in owner.iter().enumerate() {
            if o == k {
                face_vertex[k] = owned_nodes.len() as u32;
                owned_nodes.push(k);
            }
        }
        for k in 0..face_vertex.len() {
            if face_vertex[k] == NONE {
                face_vertex[k] = face_vertex[owner[k]];
                debug_assert_ne!(face_vertex[k], NONE, "an owner owns itself");
            }
        }
        let count = owned_nodes.len();
        let unpack = |k: usize| -> (u8, i32, i32) {
            let f = (k / per_face) as u8;
            let r = k % per_face;
            (f, (r % side) as i32, (r / side) as i32)
        };

        let mut dirs = vec![DVec3::ZERO; count];
        par_chunks(threads, &mut dirs, 1, |start, out| {
            for (o, d) in out.iter_mut().enumerate() {
                let (f, i, j) = unpack(owned_nodes[start + o]);
                *d = node_direction(f, n, i, j);
            }
        });

        // Neighbours: the union over a vertex's face copies of their in-face neighbours (ghosts
        // never enter). Interior vertices have one copy; edge and corner copies are gathered first.
        let mut edge_copies: Vec<(u32, usize)> = Vec::new();
        for f in 0..6u8 {
            for j in 0..=n {
                for i in 0..=n {
                    if i == 0 || j == 0 || i == n || j == n {
                        let k = node(f, i, j);
                        edge_copies.push((face_vertex[k], k));
                    }
                }
            }
        }
        edge_copies.sort_unstable();
        let mut copy_start = vec![NONE; count];
        let mut copy_len = vec![0u8; count];
        for (c, &(v, _)) in edge_copies.iter().enumerate() {
            let v = v as usize;
            if copy_start[v] == NONE {
                copy_start[v] = c as u32;
            }
            copy_len[v] += 1;
        }

        let mut neighbours = vec![NONE; count * MAX_NEIGHBOURS];
        let mut neighbour_count = vec![0u8; count];
        let mut face_neighbour_count = vec![0u8; count];
        const FACE_OFFSETS: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
        const DIAGONAL_OFFSETS: [(i32, i32); 4] = [(-1, -1), (1, -1), (-1, 1), (1, 1)];
        {
            let mut counts: Vec<(u8, u8)> = vec![(0, 0); count];
            par_chunks_with(
                threads,
                &mut neighbours,
                &mut counts,
                MAX_NEIGHBOURS,
                |first, out, out_counts| {
                    let mut face: Vec<u32> = Vec::with_capacity(12);
                    let mut diag: Vec<u32> = Vec::with_capacity(12);
                    for (o, slots) in out.chunks_mut(MAX_NEIGHBOURS).enumerate() {
                        let v = first + o;
                        face.clear();
                        diag.clear();
                        let copies: &[(u32, usize)] = if copy_start[v] == NONE {
                            &[]
                        } else {
                            let s = copy_start[v] as usize;
                            &edge_copies[s..s + usize::from(copy_len[v])]
                        };
                        let own = [(v as u32, owned_nodes[v])];
                        let copies = if copies.is_empty() { &own[..] } else { copies };
                        for &(_, k) in copies {
                            let (f, i, j) = unpack(k);
                            for (offsets, list) in
                                [(&FACE_OFFSETS, &mut face), (&DIAGONAL_OFFSETS, &mut diag)]
                            {
                                for &(di, dj) in offsets {
                                    let (a, b) = (i + di, j + dj);
                                    if a >= 0 && b >= 0 && a <= n && b <= n {
                                        list.push(face_vertex[node(f, a, b)]);
                                    }
                                }
                            }
                        }
                        face.sort_unstable();
                        face.dedup();
                        diag.sort_unstable();
                        diag.dedup();
                        diag.retain(|u| face.binary_search(u).is_err());
                        let total = face.len() + diag.len();
                        assert!(total <= MAX_NEIGHBOURS, "vertex {v} has {total} neighbours");
                        for (slot, &u) in slots.iter_mut().zip(face.iter().chain(diag.iter())) {
                            *slot = u;
                        }
                        out_counts[o] = (total as u8, face.len() as u8);
                    }
                },
            );
            for (v, (t, fc)) in counts.into_iter().enumerate() {
                neighbour_count[v] = t;
                face_neighbour_count[v] = fc;
            }
        }

        // Edge lengths between seeded jittered positions: the values stay on the grid nodes, but
        // the slopes the flow routing compares vary per edge as on the irregular point sets of
        // Cordonnier et al. 2016, so channels on planar slopes wander and converge instead of
        // running in parallel grid lines (the single flow direction artefact of a regular grid).
        let jitter_key = derive_seed64(seed, STREAM_GRAPH_JITTER);
        let step = JITTER * std::f64::consts::FRAC_PI_2 / f64::from(cells);
        let mut jittered = vec![DVec3::ZERO; count];
        par_chunks(threads, &mut jittered, 1, |start, out| {
            for (o, p) in out.iter_mut().enumerate() {
                let v = start + o;
                let d = dirs[v];
                let h = splitmix64(jitter_key ^ v as u64);
                let unit = |bits: u64| (bits & 0x1f_ffff) as f64 / 0x1f_ffff as f64 * 2.0 - 1.0;
                let r = DVec3::new(unit(h), unit(h >> 21), unit(h >> 42));
                *p = (d + (r - d * d.dot(r)) * step).normalize();
            }
        });
        let shortest =
            (MIN_EDGE * std::f64::consts::FRAC_PI_2 * radius_m / f64::from(cells)) as f32;
        let mut distance_m = vec![0.0f32; count * MAX_NEIGHBOURS];
        par_chunks(threads, &mut distance_m, MAX_NEIGHBOURS, |start, out| {
            for (o, slots) in out.chunks_mut(MAX_NEIGHBOURS).enumerate() {
                let v = start / MAX_NEIGHBOURS + o;
                for (s, slot) in slots.iter_mut().enumerate() {
                    let u = neighbours[v * MAX_NEIGHBOURS + s];
                    if u != NONE {
                        let chord = (jittered[u as usize] - jittered[v]).length() * radius_m;
                        *slot = (chord as f32).max(shortest);
                    }
                }
            }
        });
        drop(jittered);

        // Areas: each face node stands for the quad between the midpoints to its neighbours,
        // clipped to the face, as two flat triangles (relative error under (cell / radius)^2);
        // the copies of an edge vertex add up and the total is normalised to the sphere.
        let half = |k: i32| -> f64 { (f64::from(2 * k - 1 - n) / f64::from(n)).clamp(-1.0, 1.0) };
        let mut node_area = vec![0.0f64; 6 * per_face];
        par_chunks(threads, &mut node_area, side, |start, out| {
            for (o, a) in out.iter_mut().enumerate() {
                let (f, i, j) = unpack(start + o);
                let (u0, u1) = (gnomonic_from_grid(half(i)), gnomonic_from_grid(half(i + 1)));
                let (v0, v1) = (gnomonic_from_grid(half(j)), gnomonic_from_grid(half(j + 1)));
                let p00 = node_direction_from(f, u0, v0);
                let p10 = node_direction_from(f, u1, v0);
                let p11 = node_direction_from(f, u1, v1);
                let p01 = node_direction_from(f, u0, v1);
                *a = 0.5
                    * ((p10 - p00).cross(p11 - p00).length()
                        + (p11 - p00).cross(p01 - p00).length());
            }
        });
        let mut area_m2 = vec![0.0f64; count];
        for (k, a) in node_area.iter().enumerate() {
            area_m2[face_vertex[k] as usize] += a;
        }
        let total: f64 = area_m2.iter().sum();
        let scale = 4.0 * std::f64::consts::PI * radius_m * radius_m / total;
        for a in &mut area_m2 {
            *a *= scale;
        }

        SphereGraph {
            cells,
            radius_m,
            dirs,
            face_vertex,
            neighbours,
            neighbour_count,
            face_neighbour_count,
            distance_m,
            area_m2,
            spacing_m: std::f64::consts::FRAC_PI_2 * radius_m / f64::from(cells),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.dirs.len()
    }

    /// The used neighbour slots of `v` and their distances.
    #[inline(always)]
    pub(crate) fn neighbours_of(&self, v: usize) -> (&[u32], &[f32]) {
        let k = usize::from(self.neighbour_count[v]);
        let s = v * MAX_NEIGHBOURS;
        (&self.neighbours[s..s + k], &self.distance_m[s..s + k])
    }

    /// Writes per vertex values into the interior nodes of a face grid; the ghost rings are left
    /// at `fill` for `finish` to build.
    pub(crate) fn to_face_grids(&self, values: &[f32], fill: f32, threads: usize) -> FaceGrids {
        let mut grids = FaceGrids::new(self.cells, fill);
        let n = self.cells as i32;
        let side = (n + 1) as usize;
        let stride = grids.stride();
        let face_len = stride * stride;
        par_chunks(threads.min(6), &mut grids.data, face_len, |start, out| {
            for (fo, face_data) in out.chunks_mut(face_len).enumerate() {
                let f = start / face_len + fo;
                for j in 0..=n as usize {
                    for i in 0..=n as usize {
                        let v = self.face_vertex[f * side * side + j * side + i];
                        face_data[(j + 1) * stride + i + 1] = values[v as usize];
                    }
                }
            }
        });
        grids
    }

    /// One value per vertex from the interior nodes of a face grid (the inverse of
    /// [`SphereGraph::to_face_grids`]); the nodes a vertex shares hold equal values.
    pub(crate) fn from_face_grids(&self, grids: &FaceGrids) -> Vec<f32> {
        let n = self.cells as usize;
        let side = n + 1;
        let stride = grids.stride();
        let mut out = vec![0.0f32; self.len()];
        for f in 0..6usize {
            for j in 0..side {
                for i in 0..side {
                    let v = self.face_vertex[f * side * side + j * side + i];
                    out[v as usize] = grids.data[f * stride * stride + (j + 1) * stride + i + 1];
                }
            }
        }
        out
    }

    /// The vertex nearest to node `(i, j)` of `face`, for any node index including ghosts.
    #[cfg(test)]
    pub(crate) fn vertex_near_node(&self, face: u8, i: i32, j: i32) -> u32 {
        let n = self.cells as i32;
        if i >= 0 && j >= 0 && i <= n && j <= n {
            return self.face_vertex[self.node_index(face, i, j)];
        }
        self.vertex_near(node_direction(face, n, i, j))
    }

    /// The vertex nearest to direction `dir` (any nonzero length).
    pub(crate) fn vertex_near(&self, dir: DVec3) -> u32 {
        let n = self.cells as i32;
        let (f, x, y) = locate(dir);
        let a = (grid_u(x, self.cells).round() as i32).clamp(0, n);
        let b = (grid_u(y, self.cells).round() as i32).clamp(0, n);
        self.face_vertex[self.node_index(f, a, b)]
    }

    #[inline(always)]
    fn node_index(&self, face: u8, i: i32, j: i32) -> usize {
        let side = self.cells as usize + 1;
        usize::from(face) * side * side + j as usize * side + i as usize
    }

    /// Jacobi smoothing of a per vertex field over the neighbours, `passes` times, each pass
    /// moving a vertex `weight` of the way to its neighbours' mean. Only vertices where `mask`
    /// holds change, and only masked neighbours contribute.
    pub(crate) fn smooth(
        &self,
        values: &mut Vec<f64>,
        passes: u32,
        weight: f64,
        mask: Option<&[bool]>,
        threads: usize,
    ) {
        let mut next = vec![0.0f64; values.len()];
        for _ in 0..passes {
            let current: &[f64] = values;
            par_chunks(threads, &mut next, 1, |start, out| {
                for (o, slot) in out.iter_mut().enumerate() {
                    let v = start + o;
                    let here = current[v];
                    if mask.is_some_and(|m| !m[v]) {
                        *slot = here;
                        continue;
                    }
                    let (nbrs, _) = self.neighbours_of(v);
                    let mut sum = 0.0;
                    let mut count = 0.0;
                    for &u in nbrs {
                        if mask.is_none_or(|m| m[u as usize]) {
                            sum += current[u as usize];
                            count += 1.0;
                        }
                    }
                    *slot = if count > 0.0 {
                        here + weight * (sum / count - here)
                    } else {
                        here
                    };
                }
            });
            std::mem::swap(values, &mut next);
        }
    }
}

/// A key whose unsigned order is the numeric order of `x` (for any finite or infinite `x`), so
/// the radix heap orders floats by their bits.
#[inline(always)]
pub(crate) fn order_key(x: f64) -> u64 {
    let b = x.to_bits();
    if b >> 63 == 1 { !b } else { b | (1 << 63) }
}

/// A monotone priority queue of (key, vertex) for searches whose pushed keys are never below the
/// last popped key (Dijkstra, the priority flood): the radix heap of Ahuja, Mehlhorn, Orlin and
/// Tarjan 1990 over 64 bit keys, with buckets by the highest bit in which a key differs from the
/// last popped one. Equal keys pop in a fixed order given the same operations, so searches built
/// on it are deterministic.
pub(crate) struct RadixHeap {
    last: u64,
    len: usize,
    buckets: [Vec<(u64, u32)>; 65],
}

impl Default for RadixHeap {
    fn default() -> Self {
        Self {
            last: 0,
            len: 0,
            buckets: std::array::from_fn(|_| Vec::new()),
        }
    }
}

impl RadixHeap {
    #[inline(always)]
    fn bucket(last: u64, key: u64) -> usize {
        (64 - (key ^ last).leading_zeros()) as usize
    }

    #[inline]
    pub(crate) fn push(&mut self, key: u64, v: u32) {
        debug_assert!(
            key >= self.last,
            "a radix heap key below the last popped key"
        );
        self.buckets[Self::bucket(self.last, key)].push((key, v));
        self.len += 1;
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(crate) fn pop(&mut self) -> Option<(u64, u32)> {
        if self.len == 0 {
            return None;
        }
        if self.buckets[0].is_empty() {
            let i = (1..65)
                .find(|&i| !self.buckets[i].is_empty())
                .expect("a non empty heap has a non empty bucket");
            let mut items = std::mem::take(&mut self.buckets[i]);
            self.last = items.iter().map(|e| e.0).min().unwrap_or(self.last);
            for &e in &items {
                self.buckets[Self::bucket(self.last, e.0)].push(e);
            }
            items.clear();
            self.buckets[i] = items;
        }
        self.len -= 1;
        self.buckets[0].pop()
    }
}

/// Distances from a set of source vertices along the graph (multi source Dijkstra), not beyond `max_m`, crossing only edges `passable(from, to)` allows. Returns
/// the distance (infinite where unreached) and the nearest source per vertex (`NONE` unreached).
pub(crate) fn distances_from(
    graph: &SphereGraph,
    sources: &[u32],
    max_m: f64,
    passable: impl Fn(usize, usize) -> bool,
) -> (Vec<f64>, Vec<u32>) {
    let count = graph.len();
    let mut dist = vec![f64::INFINITY; count];
    let mut nearest = vec![NONE; count];
    let mut heap = RadixHeap::default();
    for &s in sources {
        dist[s as usize] = 0.0;
        nearest[s as usize] = s;
        heap.push(order_key(0.0), s);
    }
    while let Some((key, v)) = heap.pop() {
        let v = v as usize;
        if key != order_key(dist[v]) {
            continue;
        }
        let d = dist[v];
        let (nbrs, lens) = graph.neighbours_of(v);
        for (&u, &len) in nbrs.iter().zip(lens) {
            let u = u as usize;
            let nd = d + f64::from(len);
            if nd < dist[u] && nd <= max_m && passable(v, u) {
                dist[u] = nd;
                nearest[u] = nearest[v];
                heap.push(order_key(nd), u as u32);
            }
        }
    }
    (dist, nearest)
}

/// Runs `f(start, chunk)` over contiguous chunks of `out` on up to `threads` scoped threads, each
/// chunk starting at a multiple of `align`. Every element must be a function of its index alone,
/// so the result does not depend on `threads` (rule 2).
pub(crate) fn par_chunks<T: Send>(
    threads: usize,
    out: &mut [T],
    align: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    let len = out.len();
    let align = align.max(1);
    let threads = threads.max(1).min(len.div_ceil(align).max(1));
    if threads == 1 || len < 2048 {
        f(0, out);
        return;
    }
    let per = len.div_ceil(threads).div_ceil(align) * align;
    let f = &f;
    std::thread::scope(|scope| {
        let mut rest = out;
        let mut start = 0;
        while !rest.is_empty() {
            let take = per.min(rest.len());
            let (head, tail) = rest.split_at_mut(take);
            let s = start;
            scope.spawn(move || f(s, head));
            rest = tail;
            start += take;
        }
    });
}

/// [`par_chunks`] over two outputs at once: `wide` has `ratio` elements per element of `narrow`,
/// and `f(first, wide_chunk, narrow_chunk)` gets matching chunks starting at element `first` of
/// `narrow`.
pub(crate) fn par_chunks_with<A: Send, B: Send>(
    threads: usize,
    wide: &mut [A],
    narrow: &mut [B],
    ratio: usize,
    f: impl Fn(usize, &mut [A], &mut [B]) + Sync,
) {
    let len = narrow.len();
    debug_assert_eq!(wide.len(), len * ratio);
    let threads = threads.max(1).min(len.max(1));
    if threads == 1 || len < 2048 {
        f(0, wide, narrow);
        return;
    }
    let per = len.div_ceil(threads);
    let f = &f;
    std::thread::scope(|scope| {
        let mut rest_w = wide;
        let mut rest_n = narrow;
        let mut start = 0;
        while !rest_n.is_empty() {
            let take = per.min(rest_n.len());
            let (hn, tn) = rest_n.split_at_mut(take);
            let (hw, tw) = rest_w.split_at_mut(take * ratio);
            let s = start;
            scope.spawn(move || f(s, hw, hn));
            rest_n = tn;
            rest_w = tw;
            start += take;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn face_grids_round_trip_per_vertex_values() {
        let g = SphereGraph::new(16, 1.0e5, 3, 2);
        let values: Vec<f32> = (0..g.len()).map(|v| (v as f32).sqrt() + 0.5).collect();
        let grids = g.to_face_grids(&values, -1.0, 2);
        assert_eq!(g.from_face_grids(&grids), values);
    }

    #[test]
    fn graph_has_the_unique_vertices_and_symmetric_neighbours() {
        for (cells, threads) in [(16u32, 1usize), (64, 3)] {
            let radius_m = 600_000.0;
            let g = SphereGraph::new(cells, radius_m, 1, threads);
            let n = cells as usize;
            assert_eq!(g.len(), 6 * n * n + 2, "{cells} cells");
            let mut corners = 0;
            for v in 0..g.len() {
                let (nbrs, lens) = g.neighbours_of(v);
                let count = nbrs.len();
                assert!(count == 8 || count == 6, "vertex {v}: {count} neighbours");
                if count == 6 {
                    corners += 1;
                    assert_eq!(g.face_neighbour_count[v], 3, "corner {v}");
                } else {
                    assert_eq!(g.face_neighbour_count[v], 4, "vertex {v}");
                }
                for (&u, &len) in nbrs.iter().zip(lens) {
                    assert_ne!(u as usize, v);
                    let (back, back_lens) = g.neighbours_of(u as usize);
                    let at = back.iter().position(|&w| w as usize == v);
                    assert!(at.is_some(), "{v} -> {u} is not symmetric");
                    assert_eq!(back_lens[at.unwrap()], len);
                    assert!(f64::from(len) < 2.5 * g.spacing_m && len > 0.0);
                }
            }
            assert_eq!(corners, 8);
            let sphere = 4.0 * std::f64::consts::PI * radius_m * radius_m;
            let total: f64 = g.area_m2.iter().sum();
            assert!((total - sphere).abs() < 1e-6 * sphere);
            let mean = sphere / g.len() as f64;
            for &a in &g.area_m2 {
                assert!(a > 0.3 * mean && a < 2.0 * mean, "{a} vs mean {mean}");
            }
            // Every face node maps to the vertex at its direction.
            for f in 0..6u8 {
                for (i, j) in [(0, 0), (cells as i32, 3), (5, cells as i32), (7, 9)] {
                    let v = g.vertex_near_node(f, i, j) as usize;
                    let d = node_direction(f, cells as i32, i, j);
                    assert!((g.dirs[v] - d).length() < 1e-12);
                }
            }
        }
    }
}
