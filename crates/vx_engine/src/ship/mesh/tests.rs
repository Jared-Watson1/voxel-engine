use std::collections::HashMap;

use glam::UVec3;

use super::*;
use crate::ship::build::build;
use crate::ship::testship::{filled, solid, test_ship};

/// A grid, a voxel in it and the direction one of its faces looks in.
type VoxelFace = (usize, [i32; 3], usize);

/// The faces to be seen on a grid, voxel by voxel.
fn exposed(index: usize, grid: &PartGrid) -> Vec<VoxelFace> {
    let size = grid.size.as_ivec3();
    let at = |c: [i32; 3]| {
        let inside = (0..3).all(|k| c[k] >= 0 && c[k] < size[k]);
        if inside {
            grid.cells[(c[0] + size.x * (c[1] + size.y * c[2])) as usize]
        } else {
            0
        }
    };
    let glass = |c: u8| matches!(grid.paints[c as usize - 1].kind, PaintKind::Glass { .. });
    let mut out = Vec::new();
    for z in 0..size.z {
        for y in 0..size.y {
            for x in 0..size.x {
                for (f, d) in FACES.iter().enumerate() {
                    let (own, next) = (at([x, y, z]), at([x + d[0], y + d[1], z + d[2]]));
                    if own != 0 && (next == 0 || (glass(next) && !glass(own))) {
                        out.push((index, [x, y, z], f));
                    }
                }
            }
        }
    }
    out
}

fn grids(model: &ShipModel) -> Vec<(&PartGrid, DVec3, f64)> {
    let hull = &model.hull;
    std::iter::once((&hull.grid, hull.at_m, hull.voxel_m))
        .chain(model.parts.iter().map(|p| (&p.grid, p.at_m, p.voxel_m)))
        .collect()
}

/// The grid that a range was made from; the test ship has no two at the same corner.
fn grid_of(model: &ShipModel, range: &ShipRange) -> usize {
    grids(model)
        .iter()
        .position(|(_, at, v)| {
            at.as_vec3().to_array() == range.grid_corner_m && *v as f32 == range.voxel_m
        })
        .unwrap()
}

/// Range and corners of every merged face that is not a screen.
fn faces(mesh: &ShipMesh) -> Vec<(&ShipRange, [ShipVertex; 4])> {
    let mut out = Vec::new();
    for range in &mesh.ranges {
        let first = range.first_index as usize;
        let indices = &mesh.indices[first..first + range.index_count as usize];
        for quad in indices.chunks(6) {
            let base = *quad.iter().min().unwrap() as usize;
            let corners = [0, 1, 2, 3].map(|i| mesh.vertices[base + i]);
            if corners[0].kind != FaceKind::Screen as u8 {
                out.push((range, corners));
            }
        }
    }
    out
}

#[test]
fn the_merged_faces_cover_every_exposed_voxel_face_once() {
    let model = test_ship();
    let mesh = build(&model, 2).unwrap().mesh;
    let grids = grids(&model);
    let mut covered: HashMap<VoxelFace, u32> = HashMap::new();
    let mut area = HashMap::new();
    for (range, corners) in faces(&mesh) {
        let index = grid_of(&model, range);
        let (_, at_m, voxel_m) = grids[index];
        let cells = corners.map(|v| {
            let c = (Vec3::from_array(v.position_m).as_dvec3() - at_m) / voxel_m;
            assert!((c - c.round()).abs().max_element() < 1e-3);
            c.round().as_ivec3().to_array()
        });
        let face = corners[0].face as usize;
        let (d, u, w) = axes(face as u8);
        let low = [0, 1, 2].map(|k| cells.iter().map(|c| c[k]).min().unwrap());
        let high = [0, 1, 2].map(|k| cells.iter().map(|c| c[k]).max().unwrap());
        assert_eq!(low[d], high[d]);
        *area.entry((index, face)).or_insert(0) += (high[u] - low[u]) * (high[w] - low[w]);
        for b in low[w]..high[w] {
            for a in low[u]..high[u] {
                let mut voxel = low;
                (voxel[u], voxel[w]) = (a, b);
                voxel[d] -= i32::from(face.is_multiple_of(2));
                *covered.entry((index, voxel, face)).or_insert(0) += 1;
            }
        }
    }
    let mut count = 0;
    let mut area_to_see = HashMap::new();
    for (index, (grid, _, _)) in grids.iter().enumerate() {
        for face in exposed(index, grid) {
            assert_eq!(covered.get(&face), Some(&1), "{face:?}");
            *area_to_see.entry((index, face.2)).or_insert(0) += 1;
            count += 1;
        }
    }
    assert_eq!(covered.len(), count, "faces that nothing shows");
    assert_eq!(area, area_to_see);
    assert!(mesh.vertices.len() < count, "merged");
}

#[test]
fn every_face_has_the_paint_and_the_room_it_shows() {
    let model = test_ship();
    let mesh = build(&model, 1).unwrap().mesh;
    let hull = &model.hull;
    let size = hull.grid.size.as_dvec3();
    let mut rooms = [0; 3];
    for (range, corners) in faces(&mesh) {
        let inside = range.room.is_some();
        assert_eq!(corners[0].flags == FLAG_INSIDE, inside);
        let glass = corners[0].kind == FaceKind::Glass as u8;
        assert_eq!(glass, range.glass);
        if grid_of(&model, range) != 0 {
            continue;
        }
        let middle = corners
            .iter()
            .map(|v| Vec3::from_array(v.position_m).as_dvec3() / 4.0)
            .sum::<DVec3>();
        let out = DVec3::from_array(FACES[corners[0].face as usize].map(f64::from));
        // A point that is in a voxel for faces of odd and of even length.
        let cell = |p: DVec3| {
            let c = ((p - hull.at_m) / hull.voxel_m + 0.01).floor();
            let there = c.cmpge(DVec3::ZERO).all() && c.cmplt(size).all();
            there.then_some((c.x + size.x * (c.y + size.y * c.z)) as usize)
        };
        let front = cell(middle + out * 0.06);
        let room = front.map_or(0, |i| hull.room[i]);
        assert_eq!(range.room, room.checked_sub(1), "{middle}");
        rooms[room as usize] += 1;
        let behind = cell(middle - out * 0.06).unwrap();
        let paint = match (hull.inside[behind], room) {
            (0, _) | (_, 0) => hull.grid.cells[behind],
            (inside, _) => inside,
        };
        assert_eq!(corners[0].rgb, hull.grid.paints[paint as usize - 1].rgb);
    }
    assert!(rooms.iter().all(|&n| n > 5), "{rooms:?}");
}

#[test]
fn triangles_wind_counter_clockwise_seen_from_outside() {
    let mesh = build(&test_ship(), 1).unwrap().mesh;
    let mut screens = 0;
    for triangle in mesh.indices.chunks(3) {
        let v = [0, 1, 2].map(|i| mesh.vertices[triangle[i] as usize]);
        let p = v.map(|v| Vec3::from_array(v.position_m));
        let normal = (p[1] - p[0]).cross(p[2] - p[0]).normalize();
        let out = Vec3::from_array(FACES[v[0].face as usize].map(|c| c as f32));
        assert!(normal.dot(out) > 0.99, "{p:?}");
        screens += usize::from(v[0].kind == FaceKind::Screen as u8);
    }
    assert_eq!(screens, 2);
}

#[test]
fn a_screen_shows_its_part_of_the_picture_upright() {
    let mesh = build(&test_ship(), 1).unwrap().mesh;
    let screen: Vec<_> = mesh
        .vertices
        .iter()
        .filter(|v| v.kind == FaceKind::Screen as u8)
        .collect();
    assert_eq!(screen.len(), 4);
    for v in screen {
        let right = v.position_m[0] > 0.0;
        let up = v.position_m[1] > 1.25;
        let expected = [if right { 32768 } else { 0 }, if up { 0 } else { 65535 }];
        assert_eq!(v.light_uv, expected);
        // It faces the seat.
        assert_eq!(v.face, 4);
    }
}

#[test]
fn no_two_faces_share_a_texel_and_none_reads_past_its_own() {
    let mesh = build(&test_ship(), 1).unwrap().mesh;
    let (width, height) = mesh.light.size;
    let mut taken = vec![false; (width * height) as usize];
    for (_, corners) in faces(&mesh) {
        let uv = corners.map(|v| v.light_uv.map(|t| f32::from(t) / 32.0));
        let side = |k: usize| {
            let of = uv.map(|t| t[k]);
            let low = of.iter().copied().fold(f32::INFINITY, f32::min);
            let high = of.iter().copied().fold(0.0, f32::max);
            // The four texels of a bilinear read reach half a texel to each side.
            (low - 0.5, high + 0.5)
        };
        let ((x0, x1), (y0, y1)) = (side(0), side(1));
        for v in [x0, x1, y0, y1] {
            assert_eq!(v.fract(), 0.0);
        }
        assert!(x1 as u32 <= width && y1 as u32 <= height);
        for y in y0 as u32..y1 as u32 {
            for x in x0 as u32..x1 as u32 {
                let i = (x + width * y) as usize;
                assert!(!taken[i], "texel {x}, {y}");
                taken[i] = true;
            }
        }
    }
}

#[test]
fn a_texel_covers_no_more_than_a_hull_voxel() {
    let faces = Faces::new(&test_ship()).unwrap();
    for quad in &faces.quads {
        let voxel_m = if quad.grid == 0 { 0.125 } else { 1.0 / 32.0 };
        for k in 0..2 {
            let side_m = f64::from(quad.cells[k]) * voxel_m;
            let texels = f64::from(quad.texels[k]);
            assert!(quad.texels[k] >= 1);
            assert!(side_m / (texels - 1.0).max(1.0) <= 0.125 + 1e-9);
            assert!(texels <= side_m / 0.125 + 2.0, "no more than needed");
        }
    }
}

#[test]
fn more_faces_than_the_light_map_holds_are_an_error() {
    let mut model = test_ship();
    // Single voxels with gaps between: six faces each.
    let sponge = filled(UVec3::splat(160), vec![solid([200; 3])], |c| {
        u8::from(c.x % 2 + c.y % 2 + c.z % 2 == 0)
    });
    model.parts[0].grid = sponge;
    let error = Faces::new(&model).unwrap_err();
    // 80^3 voxels with six faces of one texel each are 3,072,000 texels, 1500 rows of 2048; the
    // hull and the seat take some more.
    let ShipError::LightMapFull { width, height } = error else {
        panic!("{error}");
    };
    assert_eq!(width, 2048);
    assert!((1500..1600).contains(&height), "{height}");
}

#[test]
fn ranges_cover_the_indices_with_the_solid_ones_first() {
    let model = test_ship();
    let mesh = build(&model, 1).unwrap().mesh;
    let mut next = 0;
    for range in &mesh.ranges {
        assert_eq!(range.first_index, next);
        next += range.index_count;
    }
    assert_eq!(next as usize, mesh.indices.len());
    assert!(mesh.ranges.is_sorted_by_key(|r| r.glass));
    assert_eq!(mesh.pieces, 3);
    // Hull: outside, front, back, and the glass from outside and from the front room.
    // Then four parts and the screen.
    assert_eq!(mesh.ranges.len(), 3 + 2 + 4 + 1);
}

#[test]
fn the_sphere_holds_the_ship_with_its_ramp_anywhere() {
    let model = test_ship();
    let mesh = build(&model, 1).unwrap().mesh;
    let centre = Vec3::from_array(mesh.centre_m);
    let hinge = model.doors[0].ramp.unwrap().top_m.as_vec3();
    for range in &mesh.ranges {
        let first = range.first_index as usize;
        for &i in &mesh.indices[first..first + range.index_count as usize] {
            let p = Vec3::from_array(mesh.vertices[i as usize].position_m);
            assert!(p.distance(centre) <= mesh.radius_m);
            if range.piece == 2 {
                for step in -32..32 {
                    let turn = glam::Quat::from_rotation_z(step as f32 * 0.1);
                    let turned = hinge + turn * (p - hinge);
                    assert!(turned.distance(centre) <= mesh.radius_m);
                }
            }
        }
    }
    assert!(mesh.radius_m < 8.0, "{}", mesh.radius_m);
}
