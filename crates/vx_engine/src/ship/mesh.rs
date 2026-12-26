//! The faces of a ship: exposed voxel faces of one paint and one room merged into rectangles,
//! each with a rectangle of its own on the light map (D83, D84).

use glam::{DVec3, Vec3};
use vx_core::ship_mesh::{
    FLAG_INSIDE, FaceKind, LIGHT_UV_PER_TEXEL, MAX_LIGHT_MAP, STRENGTH_ONE, ShipLightMap, ShipMesh,
    ShipRange, ShipVertex,
};

use super::build::ShipError;
use super::model::{Hull, Motion, Paint, PaintKind, PartGrid, Screen, ShipModel};

/// Outward steps of the faces +X, -X, +Y, -Y, +Z, -Z.
pub(crate) const FACES: [[i32; 3]; 6] = [
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
];

/// The axis a face looks along and the two it lies in, right handed in this order.
pub(crate) fn axes(face: u8) -> (usize, usize, usize) {
    let d = face as usize / 2;
    (d, (d + 1) % 3, (d + 2) % 3)
}

/// The face that looks most along `way`.
pub(crate) fn nearest_face(way: DVec3) -> u8 {
    let along = |f: u8| way.dot(DVec3::from_array(FACES[usize::from(f)].map(f64::from)));
    let best = (0..6).max_by(|&a, &b| along(a).total_cmp(&along(b)));
    best.unwrap_or(0)
}

/// Whether a face looks along its axis, not against it.
pub(crate) fn looks_ahead(face: u8) -> bool {
    face.is_multiple_of(2)
}

/// A merged face.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Quad {
    /// 0 the hull, else 1 plus the index of the part.
    pub grid: u32,
    /// 0 outside, else 1 plus the index of the room.
    pub room: u8,
    pub paint: Paint,
    /// Index into [`FACES`].
    pub face: u8,
    /// The voxel at its low corner, in its grid.
    pub low: [u32; 3],
    /// Voxels along the second and the third of its [`axes`].
    pub cells: [u32; 2],
    /// Its rectangle on the light map. The outer texels' centres lie on the face's edges, so a
    /// face owns half a texel around it and a bilinear read never leaves the rectangle. A side
    /// shorter than a texel has one, in its middle.
    pub texels: [u32; 2],
    pub at: [u32; 2],
}

impl Quad {
    fn is_glass(&self) -> bool {
        matches!(self.paint.kind, PaintKind::Glass { .. })
    }
}

/// All faces of a ship, in the order of its ranges, placed on the light map.
#[derive(Debug, Clone)]
pub(crate) struct Faces {
    pub quads: Vec<Quad>,
    pub light_map: (u32, u32),
}

/// Paint and room of a hull voxel's face towards the hull cell `front`, `None` if that one hides
/// it. Both are coded as in [`Hull`].
pub(crate) fn hull_face(hull: &Hull, voxel: usize, front: Option<usize>) -> Option<(u8, u8)> {
    let own = hull.grid.cells[voxel];
    if !shows(&hull.grid, own, front.map_or(0, |f| hull.grid.cells[f])) {
        return None;
    }
    let room = front.map_or(0, |f| hull.room[f]);
    let inside = hull.inside[voxel];
    let paint = if room != 0 && inside != 0 {
        inside
    } else {
        own
    };
    Some((paint, room))
}

/// Whether a voxel shows its face towards its neighbour: next to nothing, or next to glass that
/// it is not made of itself.
fn shows(grid: &PartGrid, own: u8, neighbour: u8) -> bool {
    own != 0 && (neighbour == 0 || (is_glass(grid, neighbour) && !is_glass(grid, own)))
}

pub(crate) fn is_glass(grid: &PartGrid, cell: u8) -> bool {
    cell != 0 && matches!(grid.paints[cell as usize - 1].kind, PaintKind::Glass { .. })
}

impl Faces {
    pub fn new(model: &ShipModel) -> Result<Self, ShipError> {
        profiling::scope!("ship mesh");
        let mut quads = Self::merged(model);
        let light_map = pack(&mut quads)?;
        Ok(Self { quads, light_map })
    }

    /// The faces, not yet placed on the light map.
    pub fn merged(model: &ShipModel) -> Vec<Quad> {
        let mut quads = Vec::new();
        let hull = &model.hull;
        let texels = |cells: [u32; 2]| cells.map(|c| c + 1);
        merge(
            0,
            &hull.grid,
            |voxel, front| hull_face(hull, voxel, front),
            texels,
            &mut quads,
        );
        for (i, part) in model.parts.iter().enumerate() {
            let room = part.room.map_or(0, |r| r + 1);
            let cells = &part.grid.cells;
            let texels_per_voxel = part.voxel_m / hull.voxel_m;
            let along = |c: u32| {
                if part.shell {
                    // Lit as the hull is, on its own lattice.
                    c + 1
                } else {
                    texels_along(f64::from(c) * texels_per_voxel)
                }
            };
            merge(
                i as u32 + 1,
                &part.grid,
                |voxel, front| {
                    shows(&part.grid, cells[voxel], front.map_or(0, |f| cells[f]))
                        .then_some((cells[voxel], room))
                },
                |cells| cells.map(along),
                &mut quads,
            );
        }
        // Solid ranges first; one range per grid, room and glass.
        quads.sort_by_key(|q| (q.is_glass(), q.grid, q.room));
        quads
    }

    pub fn into_mesh(self, model: &ShipModel, light: ShipLightMap) -> ShipMesh {
        let mut mesh = ShipMesh {
            vertices: Vec::with_capacity(self.quads.len() * 4),
            indices: Vec::with_capacity(self.quads.len() * 6),
            ranges: Vec::new(),
            light,
            pieces: model.pieces.len() as u16,
            centre_m: [0.0; 3],
            radius_m: 0.0,
        };
        let glass_from = self.quads.partition_point(|q| !q.is_glass());
        let (solid, glass) = self.quads.split_at(glass_from);
        push_quads(&mut mesh, model, solid);
        push_screens(&mut mesh, model);
        push_quads(&mut mesh, model, glass);
        (mesh.centre_m, mesh.radius_m) = sphere(&mesh, model);
        mesh
    }
}

/// Texels along a side of `length` texels: one at each end and at most a texel between them.
fn texels_along(length: f64) -> u32 {
    let slack = 1e-6;
    if length < 1.0 - slack {
        1
    } else {
        (length - slack).ceil() as u32 + 1
    }
}

/// Greedy merging: per direction and layer, rectangles of equal paint and room, first as long and
/// then as wide as they go.
fn merge(
    grid_index: u32,
    grid: &PartGrid,
    face_of: impl Fn(usize, Option<usize>) -> Option<(u8, u8)>,
    texels: impl Fn([u32; 2]) -> [u32; 2],
    out: &mut Vec<Quad>,
) {
    let size = grid.size.to_array().map(|s| s as usize);
    let stride = [1, size[0], size[0] * size[1]];
    let mut layer: Vec<Option<(u8, u8)>> = Vec::new();
    for face in 0..6u8 {
        let (d, u, w) = axes(face);
        let ahead = looks_ahead(face);
        for s in 0..size[d] {
            let front = if ahead { s + 1 < size[d] } else { s > 0 };
            layer.clear();
            for b in 0..size[w] {
                for a in 0..size[u] {
                    let voxel = s * stride[d] + a * stride[u] + b * stride[w];
                    let front = front.then(|| {
                        if ahead {
                            voxel + stride[d]
                        } else {
                            voxel - stride[d]
                        }
                    });
                    layer.push(face_of(voxel, front));
                }
            }
            for b in 0..size[w] {
                let mut a = 0;
                while a < size[u] {
                    let start = b * size[u] + a;
                    let Some((paint, room)) = layer[start] else {
                        a += 1;
                        continue;
                    };
                    let same = |f: &Option<(u8, u8)>| *f == Some((paint, room));
                    let long = layer[start..start + size[u] - a]
                        .iter()
                        .take_while(|f| same(f))
                        .count();
                    let row = |r: usize| start + r * size[u]..start + r * size[u] + long;
                    let wide = 1
                        + (1..size[w] - b)
                            .take_while(|&r| layer[row(r)].iter().all(same))
                            .count();
                    for r in 0..wide {
                        layer[row(r)].fill(None);
                    }
                    let mut low = [0; 3];
                    (low[d], low[u], low[w]) = (s as u32, a as u32, b as u32);
                    let cells = [long as u32, wide as u32];
                    out.push(Quad {
                        grid: grid_index,
                        room,
                        paint: grid.paints[paint as usize - 1],
                        face,
                        low,
                        cells,
                        texels: texels(cells),
                        at: [0; 2],
                    });
                    a += long;
                }
            }
        }
    }
}

/// Places the rectangles on shelves, the highest first, and returns the size of the map.
fn pack(quads: &mut [Quad]) -> Result<(u32, u32), ShipError> {
    let texels: u64 = quads
        .iter()
        .map(|q| u64::from(q.texels[0]) * u64::from(q.texels[1]))
        .sum();
    let widest = quads.iter().map(|q| q.texels[0]).max().unwrap_or(1);
    if widest > MAX_LIGHT_MAP.0 {
        return Err(ShipError::LightMapFull {
            width: widest,
            height: quads.iter().map(|q| q.texels[1]).max().unwrap_or(1),
        });
    }
    let mut order: Vec<usize> = (0..quads.len()).collect();
    order.sort_by_key(|&i| {
        let [w, h] = quads[i].texels;
        (std::cmp::Reverse((h, w)), i)
    });
    // About square, twice as wide each time it comes out too high.
    let mut width = ((texels as f64).sqrt().ceil() as u32)
        .max(widest)
        .next_power_of_two()
        .min(MAX_LIGHT_MAP.0);
    loop {
        let (mut x, mut y, mut shelf) = (0, 0, 0);
        for &i in &order {
            let [w, h] = quads[i].texels;
            if x + w > width {
                (x, y, shelf) = (0, y + shelf, 0);
            }
            quads[i].at = [x, y];
            x += w;
            shelf = shelf.max(h);
        }
        let height = (y + shelf).max(1);
        if height <= MAX_LIGHT_MAP.1 {
            return Ok((width, height));
        }
        if width == MAX_LIGHT_MAP.0 {
            return Err(ShipError::LightMapFull { width, height });
        }
        width *= 2;
    }
}

fn push_quads(mesh: &mut ShipMesh, model: &ShipModel, quads: &[Quad]) {
    for group in quads.chunk_by(|a, b| (a.grid, a.room) == (b.grid, b.room)) {
        let first = group[0];
        let (corner_m, voxel_m, piece) = match first.grid.checked_sub(1) {
            None => (model.hull.at_m, model.hull.voxel_m, 0),
            Some(p) => {
                let part = &model.parts[p as usize];
                (part.at_m, part.voxel_m, part.piece)
            }
        };
        let first_index = mesh.indices.len() as u32;
        for quad in group {
            push_quad(mesh, quad, corner_m, voxel_m);
        }
        mesh.ranges.push(ShipRange {
            piece,
            room: first.room.checked_sub(1),
            glass: first.is_glass(),
            grid_corner_m: corner_m.as_vec3().to_array(),
            voxel_m: voxel_m as f32,
            first_index,
            index_count: mesh.indices.len() as u32 - first_index,
        });
    }
}

fn push_quad(mesh: &mut ShipMesh, quad: &Quad, corner_m: DVec3, voxel_m: f64) {
    let (d, u, w) = axes(quad.face);
    let ahead = looks_ahead(quad.face);
    let byte = |v: f32| (v * 255.0).round().clamp(0.0, 255.0) as u8;
    let glow = |v: f32| (v * f32::from(STRENGTH_ONE)).round().clamp(0.0, 255.0) as u8;
    let (kind, roughness, strength) = match quad.paint.kind {
        PaintKind::Solid { roughness } => (FaceKind::Solid, byte(roughness), 0),
        PaintKind::Glass { opacity } => (FaceKind::Glass, 0, byte(opacity)),
        PaintKind::Glow { strength } => (FaceKind::Glow, 255, glow(strength)),
        PaintKind::Lamp { strength } => (FaceKind::Lamp, 255, glow(strength)),
    };
    let corners = [[0, 0], [1, 0], [1, 1], [0, 1]].map(|[a, b]: [u32; 2]| {
        let mut cell = quad.low;
        cell[d] += u32::from(ahead);
        cell[u] += a * quad.cells[0];
        cell[w] += b * quad.cells[1];
        let light_uv = [0, 1].map(|k| {
            let texel = quad.at[k] as f32 + 0.5 + [a, b][k] as f32 * (quad.texels[k] - 1) as f32;
            (texel * f32::from(LIGHT_UV_PER_TEXEL)) as u16
        });
        ShipVertex {
            position_m: (corner_m + DVec3::from_array(cell.map(f64::from)) * voxel_m)
                .as_vec3()
                .to_array(),
            rgb: quad.paint.rgb,
            face: quad.face,
            kind: kind as u8,
            roughness,
            strength,
            flags: if quad.room != 0 { FLAG_INSIDE } else { 0 },
            light_uv,
        }
    });
    push_corners(mesh, corners, ahead);
}

/// Two triangles, counter clockwise seen from outside when `forward` corners run that way.
fn push_corners(mesh: &mut ShipMesh, corners: [ShipVertex; 4], forward: bool) {
    let base = mesh.vertices.len() as u32;
    mesh.vertices.extend(corners);
    let order = if forward {
        [0, 1, 2, 0, 2, 3]
    } else {
        [0, 2, 1, 0, 3, 2]
    };
    mesh.indices.extend(order.map(|i| base + i));
}

/// The instrument screens (D90), one range per room and piece.
fn push_screens(mesh: &mut ShipMesh, model: &ShipModel) {
    let mut screens: Vec<&Screen> = model.screens.iter().collect();
    screens.sort_by_key(|s| (s.room, s.piece));
    for group in screens.chunk_by(|a, b| (a.room, a.piece) == (b.room, b.piece)) {
        let first_index = mesh.indices.len() as u32;
        let rest = model.pieces[usize::from(group[0].piece)].rest;
        for screen in group {
            let corners_m = screen.corners_m.map(|c| rest.point_back(c));
            let [low_left, low_right, _, up_left] = corners_m;
            let face = nearest_face((low_right - low_left).cross(up_left - low_left));
            let [left, top, right, bottom] = screen
                .uv
                .map(|v| (v * 65535.0).round().clamp(0.0, 65535.0) as u16);
            let uv = [[left, bottom], [right, bottom], [right, top], [left, top]];
            let corners = [0, 1, 2, 3].map(|i| ShipVertex {
                position_m: corners_m[i].as_vec3().to_array(),
                rgb: [255; 3],
                face,
                kind: FaceKind::Screen as u8,
                roughness: 255,
                strength: STRENGTH_ONE,
                flags: FLAG_INSIDE,
                light_uv: uv[i],
            });
            push_corners(mesh, corners, true);
        }
        mesh.ranges.push(ShipRange {
            piece: group[0].piece,
            room: Some(group[0].room),
            glass: false,
            grid_corner_m: model.hull.at_m.as_vec3().to_array(),
            voxel_m: model.hull.voxel_m as f32,
            first_index,
            index_count: mesh.indices.len() as u32 - first_index,
        });
    }
}

/// A sphere around the ship with every piece anywhere on its way.
fn sphere(mesh: &ShipMesh, model: &ShipModel) -> ([f32; 3], f32) {
    let mut points: Vec<Vec<Vec3>> = vec![Vec::new(); model.pieces.len()];
    for range in &mesh.ranges {
        let span = range.first_index as usize..(range.first_index + range.index_count) as usize;
        points[range.piece as usize].extend(
            mesh.indices[span]
                .iter()
                .map(|&i| Vec3::from_array(mesh.vertices[i as usize].position_m)),
        );
    }
    let mut balls: Vec<(DVec3, f64)> = Vec::new();
    for (piece, points) in points.iter().enumerate().filter(|(_, p)| !p.is_empty()) {
        if piece == 0 {
            continue;
        }
        let (min, max) = bounds(points);
        let mut centre = (min + max).as_dvec3() * 0.5;
        let mut radius = farthest(points, centre);
        // The point halfway along a motion, and how far its ends are from there.
        for &(_, motion) in &model.pieces[piece].motions {
            match motion {
                Motion::Slide { by_m } => {
                    centre += by_m * 0.5;
                    radius += by_m.length() * 0.5;
                }
                Motion::Turn {
                    pivot_m,
                    axis,
                    from_rad,
                    to_rad,
                } => {
                    let axis = axis.normalize_or_zero();
                    let arm = centre - pivot_m;
                    let round = arm - axis * arm.dot(axis);
                    let half = 0.5 * (to_rad - from_rad).abs();
                    radius += 2.0 * round.length() * (0.5 * half.min(std::f64::consts::PI)).sin();
                    let middle = 0.5 * (from_rad + to_rad);
                    centre = pivot_m
                        + arm
                        + (middle.cos() - 1.0) * round
                        + middle.sin() * axis.cross(arm);
                }
                Motion::Show { .. } => {}
            }
        }
        centre = model.pieces[piece].rest.point_out(centre);
        // The engine turns a ramp about its sill until it meets the ground.
        for ramp in model.doors.iter().filter_map(|d| d.ramp) {
            if ramp.piece as usize == piece {
                radius += (centre - ramp.top_m).length();
                centre = ramp.top_m;
            }
        }
        balls.push((centre, radius));
    }
    let fixed = &points[0];
    let (mut min, mut max) = bounds(fixed);
    for (c, r) in &balls {
        min = min.min((*c - *r).as_vec3());
        max = max.max((*c + *r).as_vec3());
    }
    if min.x > max.x {
        return ([0.0; 3], 0.0);
    }
    let centre = (min + max) * 0.5;
    let around = centre.as_dvec3();
    let radius = balls
        .iter()
        .map(|(c, r)| c.distance(around) + r)
        .fold(farthest(fixed, around), f64::max);
    // Rounding to f32 must not leave a corner outside.
    (centre.to_array(), (radius * (1.0 + 1e-6)) as f32)
}

fn bounds(points: &[Vec3]) -> (Vec3, Vec3) {
    points
        .iter()
        .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(min, max), p| {
            (min.min(*p), max.max(*p))
        })
}

fn farthest(points: &[Vec3], from: DVec3) -> f64 {
    points
        .iter()
        .map(|p| p.as_dvec3().distance(from))
        .fold(0.0, f64::max)
}

#[cfg(test)]
mod tests;
