//! The ship as its lamps see it: what a ray meets on the hull's lattice, the hull's voxel faces
//! and the lamps themselves.

use std::f32::consts::TAU;

use glam::Vec3;

use super::super::build::{Cells, FILLED, Filling, fillings, linear};
use super::super::mesh::{FACES, axes, hull_face, is_glass, looks_ahead};
use super::super::model::{Lamp, Paint, PaintKind, ShipModel};

/// Directions followed from a face, spread by the cosine of their angle to it.
pub(super) const RAYS: usize = 32;

/// Radiosity of a glowing face over its colour times its strength.
const GLOW_LIGHT: f32 = 0.6;
/// A lamp gives nothing beyond this many times its reach.
const LAMP_END: f32 = 3.2;
/// Cells before a lamp where its shadow ray ends, so that its own housing does not shade it.
const LAMP_GAP: f32 = 1.2;
/// What a ray meets in a cell.
const FREE: u8 = 0;
pub(super) const HULL: u8 = 1;
/// Blocks a ray that has been outside such cells before, so that light leaves a part's own.
const PART: u8 = 2;
/// A shut door, likewise.
const DOOR: u8 = 3;
/// A glow too small to block a ray, which takes its light along and goes on.
const GLINT: u8 = 4;

/// A solid part's share in what a ray meets, or a door's.
#[derive(Debug, Clone, Copy)]
pub(super) struct Stuff {
    pub(super) colour: Vec3,
    glow: Vec3,
    lamp: Vec3,
    /// Share of the cell's face that glows.
    cover: f32,
}

const DOOR_STUFF: Stuff = Stuff {
    colour: Vec3::splat(0.4),
    glow: Vec3::ZERO,
    lamp: Vec3::ZERO,
    cover: 0.0,
};

/// A voxel face of the hull.
#[derive(Debug, Clone, Copy)]
pub(super) struct HullFace {
    pub(super) cell: u32,
    pub(super) face: u8,
    pub(super) colour: Vec3,
    /// Radiosity of its own with the lamps on and with them off.
    pub(super) glow: [Vec3; 2],
}

/// The ship as light sees it.
pub(super) struct Scene {
    pub(super) cells: Cells,
    pub(super) kind: Vec<u8>,
    /// Coded as in the hull.
    pub(super) room: Vec<u8>,
    /// Index into `stuff` of the cells of kind [`PART`] and [`GLINT`].
    stuff_of: Vec<u32>,
    stuff: Vec<Stuff>,
    pub(super) faces: Vec<HullFace>,
    /// Per cell the index of its first face, and a bit for each direction it has one in.
    first_face: Vec<u32>,
    face_bits: Vec<u8>,
    /// Lamps by set, `at_m` and `reach_m` in cells: lamps on, lamps off.
    lamps: [Vec<Spot>; 2],
    directions: [Vec3; RAYS],
}

#[derive(Debug, Clone, Copy)]
struct Spot {
    at: Vec3,
    colour: Vec3,
    reach: f32,
}

/// End of a ray, packed: nothing, darkness, a part, or a face of the hull.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Hit(u32);

impl Hit {
    pub(super) const SKY: Self = Self(u32::MAX);
    pub(super) const DARK: Self = Self(u32::MAX - 1);
    const STUFF: u32 = 1 << 31;

    /// Index of the hull's face that was met.
    pub(super) fn face(self) -> Option<usize> {
        (self.0 & Self::STUFF == 0).then_some(self.0 as usize)
    }
}

/// What a ray meets: its end and the first small glow on its way, 0 or 1 plus an index into the
/// scene's stuff.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Sight {
    pub(super) hit: Hit,
    glint: u32,
}

impl Sight {
    pub(super) const DARK: Self = Self {
        hit: Hit::DARK,
        glint: 0,
    };
}

/// Radiosity a paint gives off with the lamps on and with them off.
fn own_light(paint: &Paint) -> [Vec3; 2] {
    let light = |strength: f32| linear(paint.rgb) * strength * GLOW_LIGHT;
    match paint.kind {
        PaintKind::Solid { .. } | PaintKind::Glass { .. } => [Vec3::ZERO; 2],
        PaintKind::Glow { strength } => [light(strength); 2],
        PaintKind::Lamp { strength } => [light(strength), Vec3::ZERO],
    }
}

impl Scene {
    pub(super) fn new(model: &ShipModel) -> Self {
        let hull = &model.hull;
        // A cell all round, so that every face has one before it.
        let cells = Cells::around(model, 1, |_| true);
        let mut kind = vec![FREE; cells.len()];
        let mut room = vec![0; cells.len()];
        for (h, c) in cells.hull_cells(&hull.grid) {
            let cell = hull.grid.cells[h];
            if cell != 0 && !is_glass(&hull.grid, cell) {
                kind[c] = HULL;
            }
            room[c] = hull.room[h];
        }
        let mut stuff_of = vec![0; cells.len()];
        // The parts in each cell together, in the order in which cells are first met.
        let mut filled: Vec<(usize, Filling)> = Vec::new();
        for part in model.parts.iter().filter(|p| p.solid) {
            fillings(model, part, &cells, |c, f| {
                if kind[c] == HULL || f.opaque == 0.0 {
                    return;
                }
                if stuff_of[c] == 0 {
                    filled.push((c, Filling::default()));
                    stuff_of[c] = filled.len() as u32;
                }
                filled[stuff_of[c] as usize - 1].1.add(f);
            });
        }
        let mut stuff = Vec::with_capacity(filled.len());
        for (i, (c, f)) in filled.iter().enumerate() {
            stuff_of[*c] = i as u32;
            kind[*c] = match () {
                () if f.opaque > FILLED => PART,
                () if f.glowing > 0.0 => GLINT,
                () => FREE,
            };
            let cover = f.glow_cover();
            let light = cover / f.glowing.max(1e-6) * GLOW_LIGHT;
            stuff.push(Stuff {
                colour: f.colour / f.opaque,
                glow: f.glow * light,
                lamp: f.lamp * light,
                cover,
            });
        }
        for door in &model.doors {
            // The cells whose centres the doorway holds, at least one along each axis.
            let low = cells.local(door.way.centre_m - door.way.half_m);
            let high = cells.local(door.way.centre_m + door.way.half_m);
            let span = [0, 1, 2].map(|k| {
                let from = (low[k] - 0.5).ceil();
                let to = (high[k] - 0.5).floor();
                let middle = (0.5 * (low[k] + high[k])).floor();
                let (from, to) = if to < from {
                    (middle, middle)
                } else {
                    (from, to)
                };
                from.max(0.0) as usize..((to + 1.0).max(0.0) as usize).min(cells.size[k])
            });
            for z in span[2].clone() {
                for y in span[1].clone() {
                    for x in span[0].clone() {
                        let c = cells.index([x, y, z]);
                        if kind[c] != HULL {
                            kind[c] = DOOR;
                        }
                    }
                }
            }
        }
        let mut scene = Self {
            first_face: vec![0; cells.len()],
            face_bits: vec![0; cells.len()],
            cells,
            kind,
            room,
            stuff_of,
            stuff,
            faces: Vec::new(),
            lamps: [&model.lamps, &model.low_lamps].map(|_| Vec::new()),
            directions: directions(),
        };
        scene.lamps = [&model.lamps, &model.low_lamps].map(|l| scene.spots(l));
        scene.find_faces(model);
        scene
    }

    fn spots(&self, lamps: &[Lamp]) -> Vec<Spot> {
        let spot = |l: &Lamp| Spot {
            at: self.cells.local(l.at_m).as_vec3(),
            colour: Vec3::from_array(l.colour) * l.strength,
            reach: (f64::from(l.reach_m) / self.cells.voxel_m) as f32,
        };
        lamps.iter().map(spot).collect()
    }

    fn find_faces(&mut self, model: &ShipModel) {
        let hull = &model.hull;
        let size = hull.grid.size.to_array().map(|s| s as i32);
        for (h, c) in self.cells.hull_cells(&hull.grid) {
            if hull.grid.cells[h] == 0 {
                continue;
            }
            self.first_face[c] = self.faces.len() as u32;
            let at = [
                h as i32 % size[0],
                h as i32 / size[0] % size[1],
                h as i32 / (size[0] * size[1]),
            ];
            for face in 0..6u8 {
                let f = [0, 1, 2].map(|k| at[k] + FACES[face as usize][k]);
                let in_hull = (0..3).all(|k| (0..size[k]).contains(&f[k]));
                let front = in_hull.then(|| (f[0] + size[0] * (f[1] + size[1] * f[2])) as usize);
                let Some((paint, _)) = hull_face(hull, h, front) else {
                    continue;
                };
                let paint = &hull.grid.paints[paint as usize - 1];
                self.face_bits[c] |= 1 << face;
                self.faces.push(HullFace {
                    cell: c as u32,
                    face,
                    colour: linear(paint.rgb),
                    glow: own_light(paint),
                });
            }
        }
    }

    fn face_at(&self, cell: usize, face: u8) -> Option<usize> {
        let bits = self.face_bits[cell];
        (bits >> face & 1 == 1).then(|| {
            self.first_face[cell] as usize + (bits & ((1 << face) - 1)).count_ones() as usize
        })
    }

    pub(super) fn step(&self, cell: usize, axis: usize, by: i32) -> usize {
        cell.wrapping_add_signed(by as isize * self.cells.strides()[axis] as isize)
    }

    /// The cell a face looks into.
    pub(super) fn front(&self, cell: usize, face: u8) -> usize {
        self.step(
            cell,
            face as usize / 2,
            if looks_ahead(face) { 1 } else { -1 },
        )
    }

    pub(super) fn cell_of(&self, p: Vec3) -> usize {
        let [x, y, z] = [0, 1, 2].map(|k| (p[k].max(0.0) as usize).min(self.cells.size[k] - 1));
        self.cells.index([x, y, z])
    }

    /// The face in the same plane `steps` further along the second and third axis, if light runs
    /// on to there: not round a corner of the hull, and not past a shut door.
    pub(super) fn beside(&self, cell: usize, face: u8, steps: [i32; 2]) -> Option<usize> {
        let (_, u, w) = axes(face);
        let there = self.step(self.step(cell, u, steps[0]), w, steps[1]);
        let found = self.face_at(there, face)?;
        let (from, to) = (self.front(cell, face), self.front(there, face));
        let (a, b) = (self.room[from], self.room[to]);
        let shut = self.kind[from] == DOOR || self.kind[to] == DOOR;
        if a != b && (a == 0 || b == 0 || shut) {
            return None;
        }
        let round_a_corner = steps[0] != 0
            && steps[1] != 0
            && self.kind[self.step(from, u, steps[0])] == HULL
            && self.kind[self.step(from, w, steps[1])] == HULL;
        (!round_a_corner).then_some(found)
    }

    /// Follows a ray from `p` along `d`, both in cells, for `length` times `d`. A ray that starts
    /// in a doorway belongs to `room`, coded as in the hull, and does not come out on the other
    /// side.
    pub(super) fn trace(&self, p: Vec3, d: Vec3, length: f32, room: Option<u8>) -> Sight {
        let mut glint = 0;
        let hit = self.follow(p, d, length, room, &mut glint);
        Sight { hit, glint }
    }

    fn follow(&self, p: Vec3, d: Vec3, length: f32, room: Option<u8>, glint: &mut u32) -> Hit {
        let mut at = [0, 1, 2].map(|k| p[k].floor() as i32);
        let size = self.cells.size.map(|s| s as i32);
        if (0..3).any(|k| at[k] < 0 || at[k] >= size[k]) {
            return Hit::SKY;
        }
        let strides = self.cells.strides();
        let mut cell = self.cells.index(at.map(|c| c as usize));
        let step = [0, 1, 2].map(|k| if d[k] > 0.0 { 1 } else { -1 });
        let per_cell = [0, 1, 2].map(|k| {
            if d[k].abs() < 1e-9 {
                f32::INFINITY
            } else {
                (1.0 / d[k]).abs()
            }
        });
        let mut next = [0, 1, 2].map(|k| {
            if per_cell[k].is_infinite() {
                return f32::INFINITY;
            }
            let into = p[k] - at[k] as f32;
            (if d[k] > 0.0 { 1.0 - into } else { into }) * per_cell[k]
        });
        let start = self.kind[cell];
        if start == HULL {
            return Hit::DARK;
        }
        let mut left = start != PART && start != DOOR;
        loop {
            let k = if next[0] < next[1] && next[0] < next[2] {
                0
            } else if next[1] < next[2] {
                1
            } else {
                2
            };
            if next[k] > length {
                return Hit::SKY;
            }
            next[k] += per_cell[k];
            at[k] += step[k];
            if at[k] < 0 || at[k] >= size[k] {
                return Hit::SKY;
            }
            cell = cell.wrapping_add_signed(step[k] as isize * strides[k] as isize);
            let kind = self.kind[cell];
            if kind == HULL {
                // Entered through the face that looks back along the ray.
                let face = 2 * k as u8 + u8::from(step[k] > 0);
                return self
                    .face_at(cell, face)
                    .map_or(Hit::DARK, |f| Hit(f as u32));
            }
            if !left && start == DOOR && room.is_some_and(|r| r != self.room[cell]) {
                return Hit(Hit::STUFF);
            }
            if !left && kind == start {
                continue;
            }
            left = true;
            match kind {
                PART => return Hit(Hit::STUFF | (self.stuff_of[cell] + 1)),
                DOOR => return Hit(Hit::STUFF),
                GLINT if *glint == 0 => *glint = self.stuff_of[cell] + 1,
                _ => {}
            }
        }
    }

    /// What stands at a hit that is neither sky nor hull; 0 is a door.
    pub(super) fn stuff(&self, hit: Hit) -> Option<&Stuff> {
        if hit == Hit::SKY || hit == Hit::DARK || hit.face().is_some() {
            return None;
        }
        Some(match (hit.0 & !Hit::STUFF).checked_sub(1) {
            None => &DOOR_STUFF,
            Some(i) => &self.stuff[i as usize],
        })
    }

    /// Light of the small glow a ray passed, and the share of the view that it leaves.
    pub(super) fn glint(&self, sight: &Sight, set: usize) -> (Vec3, f32) {
        match sight.glint.checked_sub(1) {
            None => (Vec3::ZERO, 1.0),
            Some(i) => {
                let stuff = &self.stuff[i as usize];
                (stuff.own(set), 1.0 - stuff.cover)
            }
        }
    }

    /// Light straight from the lamps of a set on a face at `p`.
    pub(super) fn direct(&self, p: Vec3, normal: Vec3, set: usize, room: Option<u8>) -> Vec3 {
        let mut light = Vec3::ZERO;
        for lamp in &self.lamps[set] {
            let to = lamp.at - p;
            let r = to.length();
            let cosine = normal.dot(to) / r;
            // Also false for the NaN of a lamp in the very spot.
            if !(r < lamp.reach * LAMP_END && cosine > 0.0) {
                continue;
            }
            if self.trace(p, to / r, r - LAMP_GAP, room).hit != Hit::SKY {
                continue;
            }
            let falloff = (1.0 - r / (lamp.reach * LAMP_END)) / (1.0 + (r / lamp.reach).powi(2));
            light += lamp.colour * cosine * falloff;
        }
        light
    }

    /// The fixed directions about a face, turned by a hash of the place and by `turn`, 1 for all
    /// the way round. Texels of one cell share
    /// the turn, so that the noise does not differ between small faces side by side.
    pub(super) fn rays(&self, cell: usize, face: u8, turn: f32) -> impl Iterator<Item = Vec3> + '_ {
        let (d, u, w) = axes(face);
        let (sin, cos) = ((hash(cell as u32 * 6 + u32::from(face)) + turn) * TAU).sin_cos();
        let out = if looks_ahead(face) { 1.0 } else { -1.0 };
        self.directions.iter().map(move |s| {
            let mut ray = Vec3::ZERO;
            ray[u] = s.x * cos - s.y * sin;
            ray[w] = s.x * sin + s.y * cos;
            ray[d] = s.z * out;
            ray
        })
    }
}

impl Stuff {
    pub(super) fn own(&self, set: usize) -> Vec3 {
        if set == 0 {
            self.glow + self.lamp
        } else {
            self.glow
        }
    }
}

pub(super) fn normal_of(face: u8) -> Vec3 {
    Vec3::from_array(FACES[face as usize].map(|c| c as f32))
}

/// Directions about +Z whose density follows the cosine: equal steps of the squared sine, turned
/// by the golden angle.
fn directions() -> [Vec3; RAYS] {
    std::array::from_fn(|i| {
        let u = (i as f32 + 0.5) / RAYS as f32;
        let (sin, cos) = (i as f32 * 2.399_963).sin_cos();
        Vec3::new(u.sqrt() * cos, u.sqrt() * sin, (1.0 - u).sqrt())
    })
}

/// 0 to 1 from a number, evenly spread.
fn hash(n: u32) -> f32 {
    let mut h = n.wrapping_mul(0x9e37_79b1);
    h = (h ^ (h >> 15)).wrapping_mul(0x85eb_ca77);
    h = (h ^ (h >> 13)).wrapping_mul(0xc2b2_ae3d);
    (h ^ (h >> 16)) as f32 / u32::MAX as f32
}
