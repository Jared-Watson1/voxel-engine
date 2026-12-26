//! The scripted crater of `cargo run -p vx_game -- --edit-test --pitch -35` (the M2 rim artifact:
//! jagged steps and one floating dark quad at the rim of a deep crater), reproduced headless on an
//! analytic tilted ground. The tests measure where the rim artifact comes from (D2, D16, D22, D26):
//! the brushes are exact and the mesh stays within half a voxel of the exact field, so the steps
//! are the marching cubes resolution at a hard crease and the floating quad is a sheet thinner
//! than a voxel that the grid aliases into one isolated sample.

mod harness;

use glam::{DVec3, IVec3};
use harness::*;
use vx_core::{CHUNK_SIZE, WorldConfig};
use vx_voxel::{Brush, BrushOp, BrushShape, Chunk, ChunkKey, Face, Material, transition_slab};

/// The default brush radius in voxels at the default voxel size (`BRUSH_RADIUS_VOXELS`).
const RADIUS_M: f64 = 3.0;
const CAMERA_ALTITUDE_M: f64 = 8.0;
const PITCH_DEG: f64 = -35.0;
/// Level offset of the ground in metres per level, so coarse and fine surfaces disagree slightly
/// as the per level height grids of D21 do and the bridges of D26 have work to do.
const LEVEL_OFFSET_M: f64 = 0.12;
const SATURATED: u8 = i8::MAX as u8;

/// A tilted rolling ground built like the planet sampler's field: the height above a reference
/// plane scaled by the slope factor, with materials layered by depth (grass to 1.5 m, soil to
/// 4 m, rock below). The plane sits 10 km from the origin at a tilt against the voxel axes.
struct Ground {
    origin: DVec3,
    up: DVec3,
    east: DVec3,
    north: DVec3,
}

impl Ground {
    fn new() -> Self {
        let up = DVec3::new(0.28, 0.90, 0.33).normalize();
        let east = up.cross(DVec3::X).normalize();
        let north = east.cross(up);
        Self {
            origin: up * 10_000.0 + DVec3::new(0.37, 0.61, 0.29),
            up,
            east,
            north,
        }
    }

    /// Height of the ground above the reference plane and its slope factor at plane coordinates.
    fn height(x: f64, z: f64) -> (f64, f64) {
        let h = 0.18 * x
            + 2.2 * (x / 17.0 + 0.7).sin()
            + 1.4 * (z / 11.0 + 2.0).sin() * (x / 23.0).cos();
        let hx = 0.18 + 2.2 / 17.0 * (x / 17.0 + 0.7).cos()
            - 1.4 / 23.0 * (z / 11.0 + 2.0).sin() * (x / 23.0).sin();
        let hz = 1.4 / 11.0 * (z / 11.0 + 2.0).cos() * (x / 23.0).cos();
        (h, 1.0 / (1.0 + hx * hx + hz * hz).sqrt())
    }

    fn field(&self, level: u8, p: DVec3) -> (f64, Material) {
        let rel = p - self.origin;
        let (h, slope_factor) = Self::height(rel.dot(self.east), rel.dot(self.north));
        let d = (rel.dot(self.up) - h - LEVEL_OFFSET_M * f64::from(level)) * slope_factor;
        let material = match -d {
            depth if depth < 1.5 => Material::GRASS,
            depth if depth < 4.0 => Material::SOIL,
            _ => Material::ROCK,
        };
        (d, material)
    }

    /// The scripted edits for a camera hovering above plane coordinates `(x, z)` and looking
    /// `azimuth_deg` around the up axis, 35 degrees down.
    fn scene<'a>(
        &self,
        field: &'a Field<'a>,
        base_m: f64,
        (x, z): (f64, f64),
        azimuth_deg: f64,
        events: usize,
    ) -> Scene<'a> {
        let mut scene = Scene {
            base_m,
            field,
            brushes: Vec::new(),
        };
        let ground = self.origin + self.east * x + self.north * z + self.up * Self::height(x, z).0;
        let (azimuth, pitch) = (azimuth_deg.to_radians(), PITCH_DEG.to_radians());
        let heading = self.east * azimuth.cos() + self.north * azimuth.sin();
        let view = (heading * pitch.cos() + self.up * pitch.sin()).normalize();
        scene.script_edits(
            ground + self.up * CAMERA_ALTITUDE_M,
            view,
            self.up,
            RADIUS_M,
            events,
        );
        scene
    }
}

fn meshed_region(scene: &Scene) -> Vec<Meshed> {
    scene
        .affected(0)
        .into_iter()
        .map(|key| scene.meshed(key, 0))
        .collect()
}

/// A placement whose crater leaves one floating quad (found by `sweep`).
const ISLAND_PLACEMENT: ((f64, f64), f64) = ((0.0, 10.0), 60.0);

#[test]
fn the_brush_path_equals_direct_evaluation_of_the_composite_field() {
    // The hypothesis that the clamped band corrupts a deep dig wall. Clamping and rounding are
    // monotone, so they commute with the max and min of the brushes: replaying the brushes on
    // stored samples gives exactly the quantised exact composite field.
    let ground = Ground::new();
    let field = |level, p| ground.field(level, p);
    let scene = ground.scene(&field, 1.0, ISLAND_PLACEMENT.0, ISLAND_PLACEMENT.1, 12);
    assert_eq!(scene.brushes.len(), 12);
    let mut saturated = 0;
    for key in scene.affected(0) {
        let edited = scene.chunk(key);
        let mut direct = Chunk::new(key, 1.0);
        direct.fill_from_with_material(|p| (scene.distance_m(p), Material::ROCK));
        for (a, b) in edited.samples().iter().zip(direct.samples()) {
            assert_eq!(a.distance, b.distance, "{key:?}");
            saturated += usize::from(a.distance.unsigned_abs() == SATURATED);
        }
    }
    assert!(saturated > 10_000, "only {saturated} saturated samples");
}

#[test]
fn no_surface_cell_reads_a_saturated_sample() {
    // A field that is 1-Lipschitz never puts a sample at the clamp within two voxels of a sign
    // change, so interpolation and the central difference gradients never see the clamp.
    let ground = Ground::new();
    let field = |level, p| ground.field(level, p);
    let scene = ground.scene(&field, 1.0, ISLAND_PLACEMENT.0, ISLAND_PLACEMENT.1, 12);
    let mut crossing_cells = 0;
    for key in scene.affected(0) {
        let chunk = scene.chunk(key);
        let n = CHUNK_SIZE as isize;
        for z in -1..=n {
            for y in -1..=n {
                for x in -1..=n {
                    let corners: Vec<_> = (0..8)
                        .map(|c| chunk.get(x + (c & 1), y + ((c >> 1) & 1), z + (c >> 2)))
                        .collect();
                    if corners.iter().any(|v| v.is_inside())
                        && corners.iter().any(|v| !v.is_inside())
                    {
                        crossing_cells += 1;
                        assert!(
                            corners
                                .iter()
                                .all(|v| v.distance.unsigned_abs() < SATURATED - 8),
                            "cell {x},{y},{z} of {key:?} reads a sample near the clamp"
                        );
                    }
                }
            }
        }
    }
    assert!(crossing_cells > 1000);
}

#[test]
fn the_edited_rim_is_closed_manifold_and_within_a_voxel_of_the_exact_field() {
    let ground = Ground::new();
    let field = |level, p| ground.field(level, p);
    let scene = ground.scene(&field, 1.0, ISLAND_PLACEMENT.0, ISLAND_PLACEMENT.1, 12);
    let soup = Soup::new(&meshed_region(&scene), 1.0);
    let report = analyse(&soup, &scene);
    assert!(report.triangles > 5_000, "{report:?}");
    assert_eq!(report.unmatched_edges, 0, "{report:?}");
    assert_eq!(report.non_manifold_edges, 0, "{report:?}");
    assert_eq!(report.degenerate_triangles, 0, "{report:?}");
    assert!(report.max_dihedral_deg < 150.0, "a fold: {report:?}");
    // The marching cubes error at a hard crease: the vertices sit on the surface to a fraction of
    // a voxel and the triangles cut the crease by up to about half a voxel, which at a 1 m voxel
    // and a camera 5 m from the rim spans tens of pixels, the size of the steps in the screenshot.
    assert!(report.max_vertex_error_voxels < 0.5, "{report:?}");
    assert!(report.max_interior_error_voxels < 0.75, "{report:?}");
    println!(
        "rim: {} triangles, vertices within {:.3} voxels, triangle interiors within {:.3}, widest dihedral {:.0} degrees",
        report.triangles,
        report.max_vertex_error_voxels,
        report.max_interior_error_voxels,
        report.max_dihedral_deg
    );
}

#[test]
fn every_edited_level_one_face_meets_its_fine_neighbours_without_a_crack() {
    // Hypothesis (b): a coarse parent whose samples disagree with the fine chunks after an edit at
    // both levels. Every face of every level 1 chunk the edits reach, with the four level 0
    // chunks across it.
    let ground = Ground::new();
    let field = |level, p| ground.field(level, p);
    let scene = ground.scene(&field, 1.0, ISLAND_PLACEMENT.0, ISLAND_PLACEMENT.1, 12);
    let mut faces = 0;
    for key in scene.affected(1) {
        for face in Face::ALL {
            let mut chunks = vec![scene.meshed(key, face.bit())];
            chunks.extend(
                fine_across(key, face)
                    .into_iter()
                    .map(|k| scene.meshed(k, 0)),
            );
            let soup = Soup::new(&chunks, 1.0);
            let report = analyse(&soup, &scene);
            // Bridge cells are zero thickness back to back sheets (D26), so folds and collapsed
            // triangles are legitimate on a transition face; cracks are not.
            assert_eq!(report.unmatched_edges, 0, "{key:?} {face:?}: {report:?}");
            assert_eq!(report.non_manifold_edges, 0, "{key:?} {face:?}: {report:?}");
            faces += 1;
        }
    }
    assert!(faces >= 24, "{faces} faces");
}

#[test]
fn the_floating_quad_is_a_sub_voxel_sheet_the_grid_aliased() {
    let ground = Ground::new();
    let field = |level, p| ground.field(level, p);
    let scene = ground.scene(&field, 1.0, ISLAND_PLACEMENT.0, ISLAND_PLACEMENT.1, 12);
    let report = analyse(&Soup::new(&meshed_region(&scene), 1.0), &scene);
    assert!(
        !report.islands.is_empty(),
        "the placement no longer reproduces the island"
    );
    for island in &report.islands {
        assert!(island.triangles <= 16, "{island:?}");
        assert!(scene.distance_m(island.centre).abs() < 0.25, "{island:?}");
        // The exact solid around the island is part of the bulk, so the island is a sample of a
        // sheet thinner than the grid and no debris.
        assert!(
            scene.solid_reaches_box_edge(island.centre, 4.0, 0.125),
            "{island:?}"
        );
    }

    // At a quarter of the voxel size the same edits leave no island near the same place.
    let fine = ground.scene(&field, 0.25, ISLAND_PLACEMENT.0, ISLAND_PLACEMENT.1, 12);
    let centre = report.islands[0].centre;
    let near: Vec<ChunkKey> = fine
        .affected(0)
        .into_iter()
        .filter(|key| {
            let (lo, hi) = key.bounds_m(0.25);
            lo.cmple(centre + DVec3::splat(5.0)).all() && hi.cmpge(centre - DVec3::splat(5.0)).all()
        })
        .collect();
    let chunks: Vec<_> = near.iter().map(|&k| fine.meshed(k, 0)).collect();
    let fine_report = analyse(&Soup::new(&chunks, 0.25), &fine);
    assert!(fine_report.islands.is_empty(), "{:?}", fine_report.islands);
}

/// Inclusive box of fine samples in `transition_slab(key, face)`, without allocating the slab.
fn slab_box(key: ChunkKey, face: Face) -> (IVec3, IVec3) {
    let fine = 2 * CHUNK_SIZE as i32;
    let mut min = key.as_ivec3() * fine - IVec3::ONE;
    let mut max = key.as_ivec3() * fine + IVec3::splat(fine + 1);
    let axis = face.axis();
    let plane = key.as_ivec3()[axis] * fine + if face.is_high() { fine } else { 0 };
    min[axis] = plane - 1;
    max[axis] = plane + 1;
    (min, max)
}

#[test]
fn the_dirty_set_covers_every_mesh_that_reads_an_edited_sample() {
    // Hypothesis (c) as far as it can be tested here: a coarse chunk's mesh reads its own block
    // and the six slabs of the next finer level, so every key a brush reaches by either route
    // must be in the set `vx_engine::scene::edits::EditLog::push` regenerates: the keys at each
    // level the brush reaches, their parents and the parents' face neighbours.
    let config = WorldConfig::default();
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    for key in [
        ChunkKey::at_level(3, -2, 5, 7),
        ChunkKey::at_level(1, 0, 0, 0),
    ] {
        for face in Face::ALL {
            let slab = transition_slab(key, face, 1.0).unwrap();
            assert_eq!((slab.min(), slab.max()), slab_box(key, face));
        }
    }
    for trial in 0..100 {
        let centre = DVec3::new(next(), next(), next()) * 600.0 - DVec3::splat(300.0);
        let radius_m = 1.0 + next() * 15.0;
        let brush = Brush {
            shape: BrushShape::Sphere {
                centre: vx_core::WorldPos::body_fixed(centre),
                radius_m,
            },
            op: BrushOp::Dig,
        };
        let mut regenerated = Vec::new();
        for level in 0..8u8 {
            for key in brush.affected_chunks_at(&config, level) {
                regenerated.push(key);
                regenerated.push(key.parent());
                regenerated.extend(Face::ALL.map(|face| key.parent().neighbour(face)));
            }
        }
        for level in 1..8u8 {
            let fine_spacing = WorldConfig {
                voxel_size_m: config.level_voxel_size_m(level - 1),
                ..config
            };
            let (lo, hi) = brush.sample_bounds(&fine_spacing);
            let coarse = WorldConfig {
                voxel_size_m: config.level_voxel_size_m(level),
                ..config
            };
            let (clo, chi) = brush.sample_bounds(&coarse);
            let reach = ChunkKey::chunks_intersecting_samples_at(level, clo, chi);
            // Every coarse key whose slab box intersects the padded bounds at the fine level.
            let around =
                ChunkKey::containing_at(vx_core::WorldPos::body_fixed(centre), level, &config);
            for dz in -3..=3 {
                for dy in -3..=3 {
                    for dx in -3..=3 {
                        let key = around.offset(dx, dy, dz);
                        let reads = Face::ALL.iter().any(|&face| {
                            let (min, max) = slab_box(key, face);
                            min.cmple(hi).all() && max.cmpge(lo).all()
                        }) || reach.contains(&key);
                        if reads {
                            assert!(
                                regenerated.contains(&key),
                                "trial {trial}: {key:?} reads an edited sample but is not regenerated (brush {centre} r {radius_m})"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Placements across the ground, azimuths and edit counts: every scene stays closed, manifold and
/// within the error bounds, and a share of them leaves a floating quad. Slow in a debug build.
#[test]
#[ignore = "sweep, run with --release --ignored --nocapture"]
fn sweep() {
    let ground = Ground::new();
    let field = |level, p| ground.field(level, p);
    let (mut scenes, mut with_islands) = (0, 0);
    let mut worst = (0.0f64, 0.0f64);
    for x in [-40.0, 0.0, 35.0] {
        for z in [-30.0, 10.0] {
            for azimuth in [0.0, 60.0, 120.0, 180.0, 240.0, 300.0] {
                for events in [3, 8, 12] {
                    let scene = ground.scene(&field, 1.0, (x, z), azimuth, events);
                    if scene.brushes.len() < events {
                        continue;
                    }
                    let report = analyse(&Soup::new(&meshed_region(&scene), 1.0), &scene);
                    assert_eq!(report.unmatched_edges + report.non_manifold_edges, 0);
                    assert_eq!(report.degenerate_triangles, 0);
                    scenes += 1;
                    with_islands += usize::from(!report.islands.is_empty());
                    if !report.islands.is_empty() {
                        println!(
                            "island at ({x}, {z}) azimuth {azimuth} events {events}: {:?}",
                            report.islands
                        );
                    }
                    worst = (
                        worst.0.max(report.max_vertex_error_voxels),
                        worst.1.max(report.max_interior_error_voxels),
                    );
                }
            }
        }
    }
    println!(
        "{scenes} scenes, {with_islands} with a floating quad, worst vertex {:.3} interior {:.3} voxels",
        worst.0, worst.1
    );
}
