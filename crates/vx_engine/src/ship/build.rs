//! From a [`ShipModel`] to what is drawn and walked on: the mesh with its baked light and the
//! collision field (D83, D84, D86). One job builds a ship; the work inside it is split over
//! scoped threads, because a job that waited for other jobs would never end with one worker.

use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};

use glam::DVec3;
use vx_core::ship_mesh::{MAX_LIGHT_MAP, ShipMesh};

use super::field::HullField;
use super::model::{PaintKind, Part, PartGrid, Rest, ShipModel};
use super::{light, mesh};

/// A ship ready to draw and to walk in.
#[derive(Debug, Clone, PartialEq)]
pub struct BuiltShip {
    pub mesh: ShipMesh,
    pub field: HullField,
}

/// Why a model cannot be built.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ShipError {
    /// The model contradicts itself: the part, or the list, and what is wrong with it.
    #[error("ship model, {place}: {problem}")]
    Model {
        place: String,
        problem: &'static str,
    },
    /// The faces need more than [`MAX_LIGHT_MAP`]: the size they would take.
    #[error(
        "the ship's faces need a light map of {width} x {height} texels, more than {} x {}",
        MAX_LIGHT_MAP.0,
        MAX_LIGHT_MAP.1
    )]
    LightMapFull { width: u32, height: u32 },
    /// A file of an asset cannot be used: which, and the line or the name that is wrong.
    #[error("{path}: {problem}")]
    File { path: String, problem: String },
}

/// Meshes, lights and collides a ship on at most `threads` threads, the calling one included.
/// Takes seconds: for a job, never for the main thread (D9). The result does not depend on
/// `threads`.
pub fn build(model: &ShipModel, threads: usize) -> Result<BuiltShip, ShipError> {
    profiling::scope!("ship build");
    check(model)?;
    let faces = mesh::Faces::new(model)?;
    let light = light::bake(model, &faces, threads);
    Ok(BuiltShip {
        mesh: faces.into_mesh(model, light),
        field: HullField::new(model, threads),
    })
}

/// Rooms a `ShipDraw` has bits for.
const MAX_ROOMS: usize = 64;
/// Cells of the lattice around hull and parts, or of a shell's, 32 times those of the hauler.
const MAX_CELLS: f64 = 64e6;

fn check(model: &ShipModel) -> Result<(), ShipError> {
    let fail = |place: &str, problem| {
        Err(ShipError::Model {
            place: place.to_owned(),
            problem,
        })
    };
    let grid = |place: &str, grid: &PartGrid, voxel_m: f64, at_m: DVec3| {
        let cells = grid.size.as_u64vec3().element_product();
        if cells == 0 || cells != grid.cells.len() as u64 {
            return fail(place, "the number of cells does not match the size");
        }
        if grid.cells.iter().any(|&c| c as usize > grid.paints.len()) {
            return fail(place, "a cell names a paint that is not there");
        }
        if !(voxel_m > 0.0 && voxel_m.is_finite() && at_m.is_finite()) {
            return fail(place, "the voxel size or the place is not a usable number");
        }
        Ok(())
    };
    let hull = &model.hull;
    grid("hull", &hull.grid, hull.voxel_m, hull.at_m)?;
    if hull.room.len() != hull.grid.cells.len() || hull.inside.len() != hull.grid.cells.len() {
        return fail("hull", "rooms or inside paints do not match the size");
    }
    if hull
        .inside
        .iter()
        .any(|&c| c as usize > hull.grid.paints.len())
    {
        return fail("hull", "an inside paint is not there");
    }
    if model.rooms.len() > MAX_ROOMS {
        return fail("rooms", "more than 64");
    }
    if hull.room.iter().any(|&r| r as usize > model.rooms.len()) {
        return fail("hull", "a cell names a room that is not there");
    }
    if model.pieces.is_empty() || model.pieces.len() > u16::MAX as usize {
        return fail("pieces", "piece 0, the ship itself, is needed");
    }
    for piece in &model.pieces {
        let rest = &piece.rest;
        if !(rest.turn.is_normalized() && rest.shift_m.is_finite()) {
            return fail(&piece.name, "its turn or shift is not a usable number");
        }
    }
    for part in &model.parts {
        grid(&part.name, &part.grid, part.voxel_m, part.at_m)?;
        if part.piece as usize >= model.pieces.len() {
            return fail(&part.name, "its piece is not there");
        }
        if part.shell {
            if part.solid || part.piece != 0 || part.room.is_some() {
                return fail(
                    &part.name,
                    "it is the ship's shell, so it can neither be solid, move nor stand in a room",
                );
            }
            let cells = (part.grid.size.as_dvec3() + 2.0).element_product();
            if cells > MAX_CELLS {
                return fail(&part.name, "the shell has too many cells");
            }
        }
        if part.solid && !model.stands_still(part.piece) {
            return fail(
                &part.name,
                "it moves, so it cannot be solid: give its piece `blocks`",
            );
        }
        if part.room.is_some_and(|r| r as usize >= model.rooms.len()) {
            return fail(&part.name, "its room is not there");
        }
    }
    for door in &model.doors {
        if door
            .ramp
            .is_some_and(|r| r.piece as usize >= model.pieces.len())
        {
            return fail(&door.name, "the piece of its ramp is not there");
        }
    }
    if model
        .screens
        .iter()
        .any(|s| s.room as usize >= model.rooms.len())
    {
        return fail("screens", "a room is not there");
    }
    let stands = |piece: u16| usize::from(piece) < model.pieces.len() && model.stands_still(piece);
    if !model.screens.iter().all(|s| stands(s.piece)) {
        return fail("screens", "a piece is not there, or it moves");
    }
    let extent = Cells::span(model, |_| true);
    let border = 2.0 * HullField::border_cells(hull.voxel_m);
    let cells = ((extent.1 - extent.0) / hull.voxel_m).ceil() + border;
    if cells.element_product() > MAX_CELLS {
        return fail("parts", "one lies too far from the hull");
    }
    Ok(())
}

/// Runs `work` on consecutive blocks of `out` on up to `threads` threads, with the index of the
/// block's first element. Each element is written by one call that depends on its index alone, so
/// the result is the same for every number of threads.
pub(crate) fn in_blocks<T: Send>(
    out: &mut [T],
    block: usize,
    threads: usize,
    work: impl Fn(usize, &mut [T]) + Sync,
) {
    let blocks = out.len().div_ceil(block);
    let queue = Mutex::new(out.chunks_mut(block).enumerate());
    let run = || {
        loop {
            let next = queue.lock().unwrap_or_else(PoisonError::into_inner).next();
            let Some((i, slice)) = next else { return };
            work(i * block, slice);
        }
    };
    std::thread::scope(|scope| {
        for _ in 1..threads.min(blocks) {
            scope.spawn(run);
        }
        run();
    });
}

/// A lattice that continues the hull's over the parts, with empty cells around.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Cells {
    pub size: [usize; 3],
    /// Corner of cell (0, 0, 0) in ship space.
    pub at_m: DVec3,
    pub voxel_m: f64,
    /// Where the hull's cell (0, 0, 0) lies.
    hull_at: [usize; 3],
}

impl Cells {
    /// The box around the hull and the parts that pass `with`. A shell has a lattice of its own.
    fn span(model: &ShipModel, with: impl Fn(&Part) -> bool) -> (DVec3, DVec3) {
        let hull = &model.hull;
        let end = hull.at_m + hull.grid.size.as_dvec3() * hull.voxel_m;
        let mut span = (hull.at_m, end);
        for p in model.parts.iter().filter(|p| !p.shell && with(p)) {
            let (low, high) = model.span_of(p);
            span = (span.0.min(low), span.1.max(high));
        }
        span
    }

    /// Holds the hull and the parts that pass `with`, and `border` cells more on every side.
    pub fn around(model: &ShipModel, border: usize, with: impl Fn(&Part) -> bool) -> Self {
        let hull = &model.hull;
        let (min, max) = Self::span(model, with);
        // A part that ends on a cell's face does not reach the next cell.
        let slack = 1e-6;
        let below = ((hull.at_m - min) / hull.voxel_m - slack)
            .ceil()
            .max(DVec3::ZERO);
        let above = ((max - hull.at_m) / hull.voxel_m - slack).ceil();
        let hull_at = below.to_array().map(|b| b as usize + border);
        let above = above.to_array().map(|a| a as usize + border);
        Self {
            size: [0, 1, 2].map(|k| hull_at[k] + above[k]),
            at_m: hull.at_m - DVec3::from_array(hull_at.map(|c| c as f64)) * hull.voxel_m,
            voxel_m: hull.voxel_m,
            hull_at,
        }
    }

    pub fn len(&self) -> usize {
        self.size.iter().product()
    }

    pub fn index(&self, c: [usize; 3]) -> usize {
        c[0] + self.size[0] * (c[1] + self.size[1] * c[2])
    }

    /// Steps of [`Self::index`] along the three axes.
    pub fn strides(&self) -> [usize; 3] {
        [1, self.size[0], self.size[0] * self.size[1]]
    }

    /// The index of the hull's cell `c`.
    pub fn of_hull(&self, c: [usize; 3]) -> usize {
        self.index([0, 1, 2].map(|k| c[k] + self.hull_at[k]))
    }

    /// `p` in cells from the lattice's corner.
    pub fn local(&self, p: DVec3) -> DVec3 {
        (p - self.at_m) / self.voxel_m
    }

    /// Every cell of the hull: its index in the hull's grid and here.
    pub fn hull_cells<'a>(&'a self, hull: &PartGrid) -> impl Iterator<Item = (usize, usize)> + 'a {
        let [w, h, d] = hull.size.to_array().map(|s| s as usize);
        (0..w * h * d).map(move |i| (i, self.of_hull([i % w, i / w % h, i / (w * h)])))
    }
}

/// What a part puts into one cell of the lattice, as shares of the cell's volume.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Filling {
    /// By anything, glass included: what stops the walker.
    pub any: f32,
    /// By what stops light.
    pub opaque: f32,
    /// Linear colour times share of what stops light.
    pub colour: glam::Vec3,
    /// By glows and lamps.
    pub glowing: f32,
    /// Free surface of the glowing voxels by direction, in faces of the cell.
    pub glow_faces: [f32; 6],
    /// Linear colour times strength times share of its glows, and of its lamps.
    pub glow: glam::Vec3,
    pub lamp: glam::Vec3,
}

impl Filling {
    /// Two parts in one cell.
    pub fn add(&mut self, other: &Self) {
        self.any += other.any;
        self.opaque += other.opaque;
        self.colour += other.colour;
        self.glowing += other.glowing;
        for (own, more) in self.glow_faces.iter_mut().zip(other.glow_faces) {
            *own += more;
        }
        self.glow += other.glow;
        self.lamp += other.lamp;
    }

    /// Share of the cell's face that its glowing voxels cover, seen from their broadest side.
    pub fn glow_cover(&self) -> f32 {
        self.glow_faces.iter().copied().fold(0.0, f32::max).min(1.0)
    }
}

/// Share of a cell above which a solid part counts as filling it.
pub(crate) const FILLED: f32 = 0.18;
/// How much of its colour a glowing voxel gives back of the light that falls on it.
const GLOW_ALBEDO: f32 = 0.3;

/// The cells a part reaches along one axis.
struct Reach {
    low: usize,
    count: usize,
    /// For each voxel the cells it lies in, counted from `low`, and the lengths in them.
    overlaps: Vec<Vec<(usize, f32)>>,
}

/// Calls `each` with the index and the filling of every cell of `cells` that a part of `model`
/// reaches.
pub(crate) fn fillings(
    model: &ShipModel,
    part: &Part,
    cells: &Cells,
    mut each: impl FnMut(usize, &Filling),
) {
    let rest = model.rest_of(part);
    if rest.is_turned() {
        for (cell, filling) in turned_fillings(part, rest, cells) {
            each(cell, &filling);
        }
        return;
    }
    let start = cells.local(part.at_m);
    let edge = part.voxel_m / cells.voxel_m;
    let size = part.grid.size.to_array().map(|s| s as usize);
    let axes: [Reach; 3] = [0, 1, 2].map(|k| {
        let low = start[k].floor().max(0.0) as usize;
        let mut count = 1;
        let overlaps = (0..size[k])
            .map(|i| {
                let from = start[k] + i as f64 * edge;
                let to = from + edge;
                (from.floor() as usize..=to.floor() as usize)
                    .filter_map(|c| {
                        let length = to.min(c as f64 + 1.0) - from.max(c as f64);
                        (length > 1e-6 && c < cells.size[k]).then(|| {
                            count = count.max(c - low + 1);
                            (c - low, length as f32)
                        })
                    })
                    .collect()
            })
            .collect();
        Reach {
            low,
            count,
            overlaps,
        }
    });
    let paints = paint_fillings(part);
    let [nx, ny, nz] = [0, 1, 2].map(|k| axes[k].count);
    let mut sums = vec![Filling::default(); nx * ny * nz];
    for (i, &paint) in part.grid.cells.iter().enumerate() {
        if paint == 0 {
            continue;
        }
        let f = &paints[paint as usize - 1];
        let bare = bare_faces(part, &paints, i);
        for &(z, lz) in &axes[2].overlaps[i / (size[0] * size[1])] {
            for &(y, ly) in &axes[1].overlaps[i / size[0] % size[1]] {
                for &(x, lx) in &axes[0].overlaps[i % size[0]] {
                    let share = lx * ly * lz;
                    let s = &mut sums[x + nx * (y + ny * z)];
                    s.any += share * f.any;
                    s.opaque += share * f.opaque;
                    s.glowing += share * f.glowing;
                    s.colour += share * f.colour;
                    s.glow += share * f.glow;
                    s.lamp += share * f.lamp;
                    for (face, area) in s.glow_faces.iter_mut().enumerate() {
                        if bare[face] {
                            // The part of the voxel in this cell holds that part of its face.
                            *area += share / edge as f32;
                        }
                    }
                }
            }
        }
    }
    for (i, sum) in sums.iter().enumerate().filter(|(_, s)| s.any > 0.0) {
        let c = [i % nx, i / nx % ny, i / (nx * ny)];
        each(cells.index([0, 1, 2].map(|k| axes[k].low + c[k])), sum);
    }
}

/// What a full cell of each paint holds.
fn paint_fillings(part: &Part) -> Vec<Filling> {
    let paints = part.grid.paints.iter();
    paints
        .map(|paint| {
            let colour = linear(paint.rgb);
            let mut f = Filling {
                any: 1.0,
                opaque: 1.0,
                ..Filling::default()
            };
            match paint.kind {
                PaintKind::Solid { .. } => f.colour = colour,
                PaintKind::Glass { .. } => f.opaque = 0.0,
                PaintKind::Glow { strength } => {
                    f.colour = glam::Vec3::splat(GLOW_ALBEDO);
                    f.glowing = 1.0;
                    f.glow = colour * strength;
                }
                PaintKind::Lamp { strength } => {
                    f.colour = glam::Vec3::splat(GLOW_ALBEDO);
                    f.glowing = 1.0;
                    f.lamp = colour * strength;
                }
            }
            f
        })
        .collect()
}

/// The faces of a glowing voxel that are free or behind glass.
fn bare_faces(part: &Part, paints: &[Filling], voxel: usize) -> [bool; 6] {
    let cells = &part.grid.cells;
    if paints[cells[voxel] as usize - 1].glowing == 0.0 {
        return [false; 6];
    }
    let size = part.grid.size.to_array().map(|s| s as usize);
    let strides = [1, size[0], size[0] * size[1]];
    std::array::from_fn(|face| {
        let k = face / 2;
        let at = voxel / strides[k] % size[k];
        let next = if face.is_multiple_of(2) {
            (at + 1 < size[k]).then(|| voxel + strides[k])
        } else {
            (at > 0).then(|| voxel - strides[k])
        };
        let next = next.map_or(0, |n| cells[n]);
        next == 0 || paints[next as usize - 1].opaque == 0.0
    })
}

/// Points along the edge of a voxel as large as a cell at which a turned part is looked up.
const TURNED_POINTS: f64 = 4.0;

/// The fillings of a part that does not lie along the axes, from points spread in its voxels.
fn turned_fillings(part: &Part, rest: Rest, cells: &Cells) -> BTreeMap<usize, Filling> {
    let paints = paint_fillings(part);
    let edge = part.voxel_m / cells.voxel_m;
    let points = (edge * TURNED_POINTS).ceil().max(1.0) as usize;
    let share = (edge / points as f64).powi(3) as f32;
    // The face of a cell that each of the part's faces looks along most.
    let faces =
        mesh::FACES.map(|f| mesh::nearest_face(rest.turn * DVec3::from_array(f.map(f64::from))));
    let [w, h] = [part.grid.size.x as usize, part.grid.size.y as usize];
    let mut sums = BTreeMap::<usize, Filling>::new();
    for (i, &paint) in part.grid.cells.iter().enumerate().filter(|(_, c)| **c != 0) {
        let f = &paints[paint as usize - 1];
        let mut one = Filling {
            any: share * f.any,
            opaque: share * f.opaque,
            colour: share * f.colour,
            glowing: share * f.glowing,
            glow: share * f.glow,
            lamp: share * f.lamp,
            ..Filling::default()
        };
        for (face, _) in bare_faces(part, &paints, i)
            .iter()
            .enumerate()
            .filter(|b| *b.1)
        {
            one.glow_faces[usize::from(faces[face])] += share / edge as f32;
        }
        let voxel = [i % w, i / w % h, i / (w * h)];
        for n in 0..points.pow(3) {
            let point = [n % points, n / points % points, n / (points * points)];
            let at = [0, 1, 2].map(|k| voxel[k] as f64 + (point[k] as f64 + 0.5) / points as f64);
            let p = rest.point_out(part.at_m + DVec3::from_array(at) * part.voxel_m);
            let c = cells.local(p).floor().to_array();
            if (0..3).all(|k| c[k] >= 0.0 && c[k] < cells.size[k] as f64) {
                let cell = cells.index(c.map(|c| c as usize));
                sums.entry(cell).or_default().add(&one);
            }
        }
    }
    sums
}

/// Linear colour of an sRGB one.
pub(crate) fn linear(rgb: [u8; 3]) -> glam::Vec3 {
    glam::Vec3::from_array(rgb.map(|code| {
        let c = f32::from(code) / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    }))
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::ship::testship::{big_ship, test_ship};

    #[test]
    fn a_ship_is_the_same_whatever_the_number_of_threads() {
        let model = test_ship();
        let one = build(&model, 1).unwrap();
        assert!(one == build(&model, 5).unwrap());
        assert!(one == build(&model, 0).unwrap());
    }

    #[test]
    fn a_model_that_contradicts_itself_is_an_error() {
        let spoiled: [fn(&mut ShipModel); 10] = [
            |m| m.hull.grid.cells.truncate(7),
            |m| m.hull.room.truncate(7),
            |m| m.hull.inside[0] = 200,
            |m| m.hull.room[0] = 3,
            |m| m.parts[0].grid.cells[0] = 9,
            |m| m.parts[0].piece = 3,
            |m| m.parts[2].solid = true,
            |m| m.parts[1].room = Some(2),
            |m| m.parts[1].at_m.x = 1e7,
            |m| m.screens[0].room = 2,
        ];
        for (i, spoil) in spoiled.iter().enumerate() {
            let mut model = test_ship();
            spoil(&mut model);
            let error = build(&model, 1).map(|_| ()).unwrap_err();
            assert!(matches!(error, ShipError::Model { .. }), "{i}: {error}");
        }
    }

    #[test]
    fn a_part_fills_the_cells_it_reaches_by_volume() {
        // Half a cell to the side: each voxel of the end layers splits over two cells.
        let mut model = test_ship();
        model.parts.truncate(1);
        let part = &mut model.parts[0];
        part.grid = crate::ship::testship::filled(
            glam::UVec3::new(4, 4, 4),
            vec![crate::ship::testship::solid([255; 3])],
            |_| 1,
        );
        part.at_m += DVec3::new(0.0625, 0.0, 0.015_625);
        let cells = Cells::around(&model, 1, |_| true);
        let mut shares = Vec::new();
        fillings(&model, &model.parts[0], &cells, |_, f| {
            assert!((f.colour - f.opaque).abs().max_element() < 1e-6);
            shares.push(f.any);
        });
        shares.sort_by(f32::total_cmp);
        let expected = [0.0625, 0.0625, 0.4375, 0.4375];
        assert_eq!(shares.len(), 4);
        for (s, e) in shares.iter().zip(expected) {
            assert!((s - e).abs() < 1e-5, "{shares:?}");
        }
    }

    /// The table of the test ship, on a piece that leans it.
    fn leaning() -> ShipModel {
        let mut model = test_ship();
        let turn = glam::DQuat::from_rotation_y(0.4) * glam::DQuat::from_rotation_x(-0.6);
        let middle = DVec3::new(0.0, 1.2, 1.9);
        let part = &mut model.parts[0];
        let own = part.at_m + part.grid.size.as_dvec3() * part.voxel_m * 0.5;
        part.piece = model.pieces.len() as u16;
        model.pieces.push(crate::ship::model::Piece {
            name: "table".into(),
            rest: Rest {
                turn,
                shift_m: middle - turn * own,
            },
            ..Default::default()
        });
        model
    }

    #[test]
    fn a_turned_part_fills_as_much_and_stops_the_walker_where_it_lies() {
        let model = leaning();
        let cells = Cells::around(&model, 1, |_| true);
        let sum = |model: &ShipModel| {
            let mut sum = 0.0;
            fillings(model, &model.parts[0], &cells, |_, f| sum += f.any);
            sum
        };
        let (upright, turned) = (sum(&test_ship()), sum(&model));
        assert!(
            (turned / upright - 1.0).abs() < 1e-3,
            "{turned} of {upright}"
        );

        let field = HullField::new(&model, 2);
        // The middle of its plate, before and after the turn.
        let part = &model.parts[0];
        let plate = part.at_m + DVec3::new(16.0, 23.5, 12.0) * part.voxel_m;
        let lies = model.pieces[3].rest.point_out(plate);
        assert!(field.distance_m(lies) < 0.05, "{}", field.distance_m(lies));
        assert!(
            field.distance_m(plate) > 0.05,
            "{}",
            field.distance_m(plate)
        );
    }

    #[test]
    fn a_turned_part_is_lit_without_its_own_shadow() {
        let model = leaning();
        let faces = mesh::Faces::new(&model).unwrap();
        let light = light::bake(&model, &faces, 4);
        // The top of the plate leans back under the lamp: no texel in its middle is dark.
        let top = faces.quads.iter().find(|q| q.grid == 1 && q.face == 2);
        let top = top.unwrap();
        let mean = |word: u32| (word & 511) * (1 << (word >> 27));
        let at = |a: u32, b: u32| {
            mean(light.lamps[((top.at[1] + b) * light.size.0 + top.at[0] + a) as usize])
        };
        let all: Vec<u32> = (1..top.texels[1] - 1)
            .flat_map(|b| (1..top.texels[0] - 1).map(move |a| (a, b)))
            .map(|(a, b)| at(a, b))
            .collect();
        let (low, high) = (all.iter().min().unwrap(), all.iter().max().unwrap());
        assert!(low * 2 > *high, "from {low} to {high}");
    }

    /// The test ship under a roof of 40 m in voxels of half a metre.
    fn under_a_shell() -> ShipModel {
        let mut model = test_ship();
        let paints = vec![crate::ship::testship::solid([200; 3])];
        let grid = crate::ship::testship::filled(glam::UVec3::new(80, 4, 80), paints, |_| 1);
        model.parts.push(Part {
            name: "outside".into(),
            grid,
            voxel_m: 0.5,
            at_m: DVec3::new(-20.0, 10.0, -20.0),
            piece: 0,
            room: None,
            solid: false,
            shell: true,
        });
        model
    }

    #[test]
    fn a_shell_changes_neither_the_field_nor_the_light_of_the_ship() {
        let (plain, model) = (test_ship(), under_a_shell());
        let of = |m: &ShipModel| {
            let cells = Cells::around(m, 1, |_| true);
            (cells.at_m, cells.size)
        };
        assert_eq!(of(&plain), of(&model));
        // The light at the texels of the ship's own faces, by where they are.
        let lit = |m: &ShipModel| {
            let faces = mesh::Faces::new(m).unwrap();
            let light = light::bake(m, &faces, 2);
            let own = plain.parts.len() as u32;
            let mut texels = Vec::new();
            for q in &faces.quads {
                for t in 0..q.texels[0] * q.texels[1] {
                    let (a, b) = (t % q.texels[0], t / q.texels[0]);
                    let i = ((q.at[1] + b) * light.size.0 + q.at[0] + a) as usize;
                    texels.push((
                        (q.grid, q.face, q.low, q.cells, t),
                        (light.lamps[i], light.low[i], light.openness[i]),
                    ));
                }
            }
            texels.sort_unstable();
            let (ship, shell): (Vec<_>, Vec<_>) =
                texels.into_iter().partition(|((grid, ..), _)| *grid <= own);
            (ship, shell)
        };
        let ((bare, none), (ship, shell)) = (lit(&plain), lit(&model));
        assert!(none.is_empty() && bare == ship);
        // Six faces with a texel at every corner of a voxel, open to the sky and without lamps.
        assert_eq!(shell.len(), 2 * 81 * 81 + 4 * 81 * 5);
        for (place, (lamps, _, open)) in shell {
            assert!(lamps == 0 && open > 200, "{place:?}: {lamps} {open}");
        }
    }

    #[test]
    fn a_shell_in_a_room_or_on_a_piece_is_an_error() {
        let wrong: [fn(&mut Part); 3] = [|p| p.solid = true, |p| p.piece = 1, |p| p.room = Some(0)];
        for change in wrong {
            let mut model = under_a_shell();
            change(model.parts.last_mut().unwrap());
            let error = build(&model, 1).err().unwrap().to_string();
            assert!(error.contains("shell"), "{error}");
        }
    }

    /// `tools/dev cargo test --profile fast --workspace big_ship -- --ignored --nocapture`
    #[test]
    #[ignore = "a timing, on a quiet machine"]
    fn times_of_a_big_ship() {
        let model = big_ship();
        check(&model).unwrap();
        for threads in [1, 4] {
            let start = Instant::now();
            let mut last = start;
            let mut lap = |what: &str| {
                println!(
                    "{threads} threads, {what}: {:.0} ms",
                    last.elapsed().as_secs_f64() * 1e3
                );
                last = Instant::now();
            };
            let faces = mesh::Faces::new(&model).unwrap();
            lap("faces");
            let quads = faces.quads.len();
            let light = light::bake(&model, &faces, threads);
            lap("light");
            let mesh = faces.into_mesh(&model, light);
            lap("mesh");
            HullField::new(&model, threads);
            lap("field");
            println!(
                "{threads} threads, all: {:.0} ms; {quads} faces, light map {:?}, {:.1} MB",
                start.elapsed().as_secs_f64() * 1e3,
                mesh.light.size,
                mesh.bytes() as f64 / 1e6,
            );
        }
    }
}
