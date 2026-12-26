//! Scene builder and mesh analysis for the crater rim tests: a field per level, an edit log
//! replayed on every chunk and slab the way `vx_engine::scene::world` does, and a triangle soup
//! of the drawn meshes checked against the exact continuous field.

use std::collections::{BTreeMap, HashMap};

use glam::DVec3;
use vx_core::WorldConfig;
use vx_core::mesh::secondary_position_voxels;
use vx_voxel::{
    Brush, BrushOp, BrushShape, Chunk, ChunkKey, Face, Material, PackedMesh, SampleBlock,
    mesh_chunk_lod, transition_slab,
};

/// Signed distance in metres (negative inside) and the solid's material at a position, for one
/// level.
pub type Field<'a> = dyn Fn(u8, DVec3) -> (f64, Material) + 'a;

pub struct Scene<'a> {
    pub base_m: f64,
    pub field: &'a Field<'a>,
    pub brushes: Vec<Brush>,
}

pub struct Meshed {
    pub key: ChunkKey,
    pub mask: u8,
    pub mesh: PackedMesh,
}

impl Scene<'_> {
    pub fn config(&self) -> WorldConfig {
        WorldConfig {
            voxel_size_m: self.base_m,
            ..WorldConfig::default()
        }
    }

    /// The keys of `level` whose stored block any brush can change, sorted.
    pub fn affected(&self, level: u8) -> Vec<ChunkKey> {
        let config = self.config();
        let mut keys: Vec<ChunkKey> = self
            .brushes
            .iter()
            .flat_map(|b| b.affected_chunks_at(&config, level))
            .collect();
        keys.sort();
        keys.dedup();
        keys
    }

    /// A chunk filled from the field with the whole edit log replayed on it.
    pub fn chunk(&self, key: ChunkKey) -> Chunk {
        let mut chunk = Chunk::new(key, self.base_m);
        chunk.fill_from_with_material(|p| (self.field)(key.level, p));
        for brush in &self.brushes {
            brush.apply(&mut chunk);
        }
        chunk
    }

    pub fn slabs(&self, key: ChunkKey) -> [Option<SampleBlock>; 6] {
        Face::ALL.map(|face| {
            transition_slab(key, face, self.base_m).map(|mut slab| {
                slab.fill_from_with_material(|p| (self.field)(key.level - 1, p));
                for brush in &self.brushes {
                    brush.apply_block(&mut slab);
                }
                slab
            })
        })
    }

    pub fn meshed(&self, key: ChunkKey, mask: u8) -> Meshed {
        let mesh = mesh_chunk_lod(&self.chunk(key), &self.slabs(key));
        Meshed { key, mask, mesh }
    }

    /// The exact continuous field at level 0: the field with every brush applied in order and no
    /// quantisation or clamp.
    pub fn distance_m(&self, p: DVec3) -> f64 {
        let mut d = (self.field)(0, p).0;
        for brush in &self.brushes {
            let s = brush.signed_distance_m(p);
            d = match brush.op {
                BrushOp::Dig => d.max(-s),
                BrushOp::Place(_) => d.min(s),
            };
        }
        d
    }

    /// First point along the ray where the exact field turns negative.
    pub fn raycast(&self, origin: DVec3, direction: DVec3, max_m: f64) -> Option<DVec3> {
        let at = |t: f64| self.distance_m(origin + direction * t);
        let mut t = 0.0;
        let mut d = at(0.0);
        while t < max_m {
            let next = t + (0.5 * d).max(0.5 * self.base_m);
            if at(next) < 0.0 {
                let (mut lo, mut hi) = (t, next);
                for _ in 0..30 {
                    let mid = 0.5 * (lo + hi);
                    if at(mid) < 0.0 {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                return Some(origin + direction * hi);
            }
            t = next;
            d = at(t);
        }
        None
    }

    /// The scripted edit test of `vx_engine::harness::scripted` (`--edit-test`): `events` brushes
    /// along a view ray, each three digs centred on the hit followed by a rock pile pulled back
    /// half a radius and shifted two radii to the right.
    pub fn script_edits(
        &mut self,
        camera: DVec3,
        view: DVec3,
        up: DVec3,
        radius_m: f64,
        events: usize,
    ) {
        let right = view.cross(up).normalize();
        for event in 1..=events {
            let (op, side) = if event % 4 == 0 {
                (BrushOp::Place(Material::ROCK), 2.0)
            } else {
                (BrushOp::Dig, 0.0)
            };
            let Some(hit) = self.raycast(camera, view, 256.0) else {
                return;
            };
            let centre = match op {
                BrushOp::Dig => hit,
                BrushOp::Place(_) => hit - view * (0.5 * radius_m),
            } + right * (side * radius_m);
            self.brushes.push(Brush {
                shape: BrushShape::Sphere {
                    centre: vx_core::WorldPos::body_fixed(centre),
                    radius_m,
                },
                op,
            });
        }
    }

    /// True when the exact solid containing the inside grid point nearest `centre` reaches the
    /// edge of a box of half extent `half_m`, which means it is part of the bulk and not a closed
    /// pocket. Flood fill on a grid of `step_m`.
    pub fn solid_reaches_box_edge(&self, centre: DVec3, half_m: f64, step_m: f64) -> bool {
        let n = (half_m / step_m).round() as i32;
        let side = (2 * n + 1) as usize;
        let origin = centre - DVec3::splat(f64::from(n) * step_m);
        let index = |x: i32, y: i32, z: i32| (x as usize * side + y as usize) * side + z as usize;
        let mut inside = vec![false; side * side * side];
        for x in 0..=2 * n {
            for y in 0..=2 * n {
                for z in 0..=2 * n {
                    let p = origin + DVec3::new(f64::from(x), f64::from(y), f64::from(z)) * step_m;
                    inside[index(x, y, z)] = self.distance_m(p) < 0.0;
                }
            }
        }
        let seed = (0..=n).find_map(|r| {
            let range = (n - r)..=(n + r);
            range.clone().find_map(|x| {
                range.clone().find_map(|y| {
                    range
                        .clone()
                        .find_map(|z| inside[index(x, y, z)].then_some((x, y, z)))
                })
            })
        });
        let Some(seed) = seed else {
            return false;
        };
        let mut seen = vec![false; inside.len()];
        seen[index(seed.0, seed.1, seed.2)] = true;
        let mut stack = vec![seed];
        while let Some((x, y, z)) = stack.pop() {
            if [x, y, z].iter().any(|&c| c == 0 || c == 2 * n) {
                return true;
            }
            for (dx, dy, dz) in [
                (1, 0, 0),
                (-1, 0, 0),
                (0, 1, 0),
                (0, -1, 0),
                (0, 0, 1),
                (0, 0, -1),
            ] {
                let next = (x + dx, y + dy, z + dz);
                let i = index(next.0, next.1, next.2);
                if inside[i] && !seen[i] {
                    seen[i] = true;
                    stack.push(next);
                }
            }
        }
        false
    }
}

/// Vertices merged by bit equal position, with the drawn triangles of every mesh.
pub struct Soup {
    pub positions: Vec<DVec3>,
    pub triangles: Vec<[usize; 3]>,
    boxes: Vec<(DVec3, DVec3)>,
    eps: f64,
}

fn bits(p: DVec3) -> [u64; 3] {
    p.to_array().map(f64::to_bits)
}

impl Soup {
    pub fn new(chunks: &[Meshed], base_m: f64) -> Self {
        let mut ids: HashMap<[u64; 3], usize> = HashMap::new();
        let mut soup = Self {
            positions: Vec::new(),
            triangles: Vec::new(),
            boxes: chunks.iter().map(|c| c.key.bounds_m(base_m)).collect(),
            eps: 1.0e-6 * base_m,
        };
        for c in chunks {
            let voxel_size_m = c.key.voxel_size_m(base_m);
            let origin = (c.key.as_ivec3() * 32).as_dvec3();
            let map: Vec<usize> = c
                .mesh
                .vertices
                .iter()
                .map(|v| {
                    let a = v.unpack();
                    let local =
                        secondary_position_voxels(a.position_voxels, a.normal, v.flags(), c.mask);
                    let p = (origin + local.as_dvec3()) * voxel_size_m;
                    *ids.entry(bits(p)).or_insert_with(|| {
                        soup.positions.push(p);
                        soup.positions.len() - 1
                    })
                })
                .collect();
            let mut ranges = vec![c.mesh.regular_indices()];
            for face in Face::ALL {
                if c.mask & face.bit() != 0 {
                    ranges.push(c.mesh.transition_indices(face));
                }
            }
            for range in ranges {
                for t in range.chunks_exact(3) {
                    soup.triangles.push([
                        map[t[0] as usize],
                        map[t[1] as usize],
                        map[t[2] as usize],
                    ]);
                }
            }
        }
        soup
    }

    fn covered(&self, p: DVec3) -> bool {
        self.boxes
            .iter()
            .any(|(lo, hi)| p.cmpge(*lo).all() && p.cmple(*hi).all())
    }

    /// True when `p` lies on the outer boundary of the region the chunks cover, where the surface
    /// is legitimately cut.
    fn on_boundary(&self, p: DVec3) -> bool {
        let mut inside = 0;
        for corner in 0..8 {
            let s = DVec3::new(
                if corner & 1 == 0 { -self.eps } else { self.eps },
                if corner & 2 == 0 { -self.eps } else { self.eps },
                if corner & 4 == 0 { -self.eps } else { self.eps },
            );
            inside += usize::from(self.covered(p + s));
        }
        inside > 0 && inside < 8
    }

    fn area(&self, t: [usize; 3]) -> f64 {
        let [a, b, c] = t.map(|i| self.positions[i]);
        0.5 * (b - a).cross(c - a).length()
    }

    fn normal(&self, t: [usize; 3]) -> DVec3 {
        let [a, b, c] = t.map(|i| self.positions[i]);
        (b - a).cross(c - a).normalize_or_zero()
    }
}

/// A connected component of the drawn surface that does not touch the region boundary.
#[derive(Debug)]
pub struct Island {
    pub triangles: usize,
    pub centre: DVec3,
}

#[derive(Debug, Default)]
pub struct Report {
    pub triangles: usize,
    /// Edges without their reverse that are not on the region boundary (cracks).
    pub unmatched_edges: usize,
    /// Edges used by more than two triangles.
    pub non_manifold_edges: usize,
    pub degenerate_triangles: usize,
    pub islands: Vec<Island>,
    /// Largest angle in degrees between the normals of two triangles sharing an edge; 180 is a
    /// fold.
    pub max_dihedral_deg: f64,
    /// Largest |exact distance| in voxels over the vertices, and over triangle centroids and edge
    /// midpoints.
    pub max_vertex_error_voxels: f64,
    pub max_interior_error_voxels: f64,
}

fn find(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

pub fn analyse(soup: &Soup, scene: &Scene) -> Report {
    let base_m = scene.base_m;
    let mut report = Report {
        triangles: soup.triangles.len(),
        ..Report::default()
    };
    let mut edges: BTreeMap<(usize, usize), (i32, Vec<usize>)> = BTreeMap::new();
    let mut parent: Vec<usize> = (0..soup.positions.len()).collect();
    for (index, &t) in soup.triangles.iter().enumerate() {
        if soup.area(t) < 1.0e-9 * base_m * base_m {
            report.degenerate_triangles += 1;
            continue;
        }
        for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let (key, sign) = if u < v { ((u, v), 1) } else { ((v, u), -1) };
            let entry = edges.entry(key).or_default();
            entry.0 += sign;
            entry.1.push(index);
            let (ru, rv) = (find(&mut parent, u), find(&mut parent, v));
            parent[ru] = rv;
        }
    }
    for (&(a, b), (balance, users)) in &edges {
        let (pa, pb) = (soup.positions[a], soup.positions[b]);
        let boundary =
            soup.on_boundary(pa) && soup.on_boundary(pb) && soup.on_boundary((pa + pb) * 0.5);
        report.unmatched_edges += usize::from(*balance != 0 && !boundary);
        report.non_manifold_edges += usize::from(users.len() > 2);
        if let [first, second] = users[..] {
            let (n0, n1) = (
                soup.normal(soup.triangles[first]),
                soup.normal(soup.triangles[second]),
            );
            let angle = n0.dot(n1).clamp(-1.0, 1.0).acos().to_degrees();
            report.max_dihedral_deg = report.max_dihedral_deg.max(angle);
        }
    }

    let mut components: BTreeMap<usize, (usize, DVec3, bool)> = BTreeMap::new();
    for &t in &soup.triangles {
        let entry = components
            .entry(find(&mut parent, t[0]))
            .or_insert((0, DVec3::ZERO, false));
        entry.0 += 1;
        entry.1 += t.iter().map(|&i| soup.positions[i]).sum::<DVec3>() / 3.0;
        entry.2 |= t.iter().any(|&i| soup.on_boundary(soup.positions[i]));
    }
    report.islands = components
        .into_values()
        .filter(|c| !c.2)
        .map(|(triangles, sum, _)| Island {
            triangles,
            centre: sum / triangles as f64,
        })
        .collect();

    for &p in &soup.positions {
        report.max_vertex_error_voxels = report
            .max_vertex_error_voxels
            .max(scene.distance_m(p).abs() / base_m);
    }
    for &t in &soup.triangles {
        let [a, b, c] = t.map(|i| soup.positions[i]);
        for p in [
            (a + b + c) / 3.0,
            (a + b) / 2.0,
            (b + c) / 2.0,
            (c + a) / 2.0,
        ] {
            report.max_interior_error_voxels = report
                .max_interior_error_voxels
                .max(scene.distance_m(p).abs() / base_m);
        }
    }
    report
}

/// The six face neighbours' children that touch `key`'s face `face`: the finer chunks a coarse
/// chunk's transition cells on that face meet.
pub fn fine_across(key: ChunkKey, face: Face) -> Vec<ChunkKey> {
    let neighbour = key.neighbour(face);
    let axis = face.axis();
    let base = neighbour.as_ivec3()[axis] * 2;
    let wanted = if face.is_high() { base } else { base + 1 };
    neighbour
        .children()
        .expect("a coarse chunk has children")
        .into_iter()
        .filter(|k| k.as_ivec3()[axis] == wanted)
        .collect()
}
