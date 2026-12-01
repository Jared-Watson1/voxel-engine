//! Greedy meshing of a voxel model (D63): the visible faces of each slice merged into the
//! largest rectangles of one palette entry, so a model's per voxel look (the hash shading of the
//! vegetation shader) costs no extra faces.

use vx_core::ModelVertex;
use vx_core::flora::{MODEL_ORIGIN_XZ, MODEL_ORIGIN_Y};

use super::grid::VoxelGrid;

/// One palette entry: the sRGB colour and the material class bits of `vx_core::flora`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Paint {
    pub(crate) rgb: [u8; 3],
    pub(crate) class: u8,
}

/// The faces of one level of detail.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelMesh {
    /// Corners in model voxels of the full detail level, four per face.
    pub vertices: Vec<ModelVertex>,
    /// Two counter clockwise triangles per face, mesh local.
    pub indices: Vec<u32>,
}

impl ModelMesh {
    /// Triangles in the mesh.
    pub fn triangles(&self) -> usize {
        self.indices.len() / 3
    }
}

/// Meshes `grid`, whose cells are `scale` full detail voxels on a side, with `palette` (index 0
/// unused). Vertex positions are in full detail voxels with the base centre at
/// (`MODEL_ORIGIN_XZ`, `MODEL_ORIGIN_Y`, `MODEL_ORIGIN_XZ`).
pub(crate) fn mesh(grid: &VoxelGrid, scale: u32, palette: &[Paint]) -> ModelMesh {
    let mut out = ModelMesh::default();
    let dims = grid.dims.map(|d| d as i64);
    let origin = [
        grid.origin[0] as i64 * i64::from(scale),
        grid.origin[1] as i64 * i64::from(scale),
        grid.origin[2] as i64 * i64::from(scale),
    ];
    let base = [
        i64::from(MODEL_ORIGIN_XZ),
        i64::from(MODEL_ORIGIN_Y),
        i64::from(MODEL_ORIGIN_XZ),
    ];
    let mut mask: Vec<u8> = Vec::new();
    for axis in 0..3usize {
        let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
        let (nb, nc) = (dims[b] as usize, dims[c] as usize);
        mask.resize(nb * nc, 0);
        for positive in [true, false] {
            let face = (2 * axis + usize::from(!positive)) as u8;
            let step = if positive { 1 } else { -1 };
            for t in 0..dims[axis] {
                let mut any = false;
                for vc in 0..nc {
                    for vb in 0..nb {
                        let mut p = [0i64; 3];
                        p[axis] = t;
                        p[b] = vb as i64;
                        p[c] = vc as i64;
                        let cell = grid.get(p[0], p[1], p[2]);
                        let mut q = p;
                        q[axis] += step;
                        let visible = cell != 0 && grid.get(q[0], q[1], q[2]) == 0;
                        mask[vc * nb + vb] = if visible { cell } else { 0 };
                        any |= visible;
                    }
                }
                if !any {
                    continue;
                }
                let plane = if positive { t + 1 } else { t };
                for vc in 0..nc {
                    let mut vb = 0;
                    while vb < nb {
                        let value = mask[vc * nb + vb];
                        if value == 0 {
                            vb += 1;
                            continue;
                        }
                        let mut w = 1;
                        while vb + w < nb && mask[vc * nb + vb + w] == value {
                            w += 1;
                        }
                        let mut h = 1;
                        'grow: while vc + h < nc {
                            for k in 0..w {
                                if mask[(vc + h) * nb + vb + k] != value {
                                    break 'grow;
                                }
                            }
                            h += 1;
                        }
                        for row in 0..h {
                            for k in 0..w {
                                mask[(vc + row) * nb + vb + k] = 0;
                            }
                        }
                        let paint = palette[usize::from(value)];
                        let corner = |db: usize, dc: usize| {
                            let mut g = [0i64; 3];
                            g[axis] = plane;
                            g[b] = (vb + db) as i64;
                            g[c] = (vc + dc) as i64;
                            let m: [u32; 3] = std::array::from_fn(|i| {
                                (g[i] * i64::from(scale) - origin[i] + base[i]).max(0) as u32
                            });
                            ModelVertex::new(m, face, paint.rgb, paint.class)
                        };
                        let quad = if positive {
                            [corner(0, 0), corner(w, 0), corner(w, h), corner(0, h)]
                        } else {
                            [corner(0, 0), corner(0, h), corner(w, h), corner(w, 0)]
                        };
                        let first = out.vertices.len() as u32;
                        out.vertices.extend_from_slice(&quad);
                        out.indices.extend_from_slice(&[
                            first,
                            first + 1,
                            first + 2,
                            first,
                            first + 2,
                            first + 3,
                        ]);
                        vb += w;
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn paints() -> Vec<Paint> {
        vec![
            Paint {
                rgb: [0; 3],
                class: 0,
            },
            Paint {
                rgb: [10, 20, 30],
                class: 1,
            },
            Paint {
                rgb: [200, 100, 50],
                class: 2,
            },
        ]
    }

    #[test]
    fn a_box_of_one_entry_is_six_faces() {
        let mut g = VoxelGrid::new([3, 2, 4], [0, 0, 0]);
        for y in 0..2 {
            for z in 0..4 {
                for x in 0..3 {
                    g.set(x, y, z, 1);
                }
            }
        }
        let m = mesh(&g, 1, &paints());
        assert_eq!(m.vertices.len(), 24);
        assert_eq!(m.triangles(), 12);
    }

    #[test]
    fn faces_point_outwards_and_wind_counter_clockwise() {
        let mut g = VoxelGrid::new([1, 1, 1], [0, 0, 0]);
        g.set(0, 0, 0, 2);
        let m = mesh(&g, 2, &paints());
        assert_eq!(m.triangles(), 12);
        for tri in m.indices.chunks(3) {
            let p = |i: u32| {
                let q = m.vertices[i as usize].position();
                glam::DVec3::new(f64::from(q[0]), f64::from(q[1]), f64::from(q[2]))
            };
            let n = (p(tri[1]) - p(tri[0])).cross(p(tri[2]) - p(tri[0]));
            let face = m.vertices[tri[0] as usize].face();
            let mut expected = glam::DVec3::ZERO;
            expected[usize::from(face / 2)] = if face.is_multiple_of(2) { 1.0 } else { -1.0 };
            assert!(n.normalize().dot(expected) > 0.99, "face {face} winds {n}");
        }
        // The cube spans two full detail voxels from the base centre.
        let xs: Vec<u32> = m.vertices.iter().map(|v| v.position()[0]).collect();
        assert_eq!(xs.iter().min(), Some(&MODEL_ORIGIN_XZ));
        assert_eq!(xs.iter().max(), Some(&(MODEL_ORIGIN_XZ + 2)));
    }

    #[test]
    fn different_entries_do_not_merge() {
        let mut g = VoxelGrid::new([2, 1, 1], [0, 0, 0]);
        g.set(0, 0, 0, 1);
        g.set(1, 0, 0, 2);
        let m = mesh(&g, 1, &paints());
        // Each cube shows five faces; the shared one is hidden.
        assert_eq!(m.triangles(), 20);
    }
}
