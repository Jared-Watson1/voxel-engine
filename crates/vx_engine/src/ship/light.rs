//! The light baked into a ship (D77, D84): lamps with three bounces and the openness to the sky,
//! a port of `solve` in the ship mockups' `kit.js`.
//!
//! The light is solved on the hull's voxel faces and on the texels of the parts. A texel of the
//! hull lies on a corner of voxel faces and takes the mean of those around it, so the light runs
//! on over the edges of merged faces. What glows on the hull is looked at itself, see [`glow`]; the
//! rays gather what is lit. A shell is lit the same way, as a hull of its own that
//! neither gives light to the ship's nor takes any from it.

use std::collections::{BTreeMap, HashMap};

use glam::{DVec3, Vec3};
use vx_core::ship_mesh::{ShipLightMap, rgb9e5};

use super::build::in_blocks;
use super::mesh::{FACES, Faces, Quad, axes, is_glass, looks_ahead};
use super::model::{Hull, PaintKind, Part, ShipModel};
use glow::Glows;
use scene::{HULL, Hit, HullFace, RAYS, Scene, Sight, normal_of};

mod glow;
mod scene;

const BOUNCES: usize = 3;
/// Times the rays are turned about a part's face to look for the sky.
const SKY_TURNS: usize = 8;
/// Distance of a sample from its face, in cells.
const LIFT: f32 = 0.05;
/// The same for a face that does not lie along the axes: clear of the steps in which the lattice
/// holds its own part.
const TURNED_LIFT: f32 = 1.0;
/// Share of the light on a face that what blocks its view gets too: the parts have no light of
/// their own in the solve.
const NEAR_BOUNCED: f32 = 0.7;
const NEAR_DIRECT: f32 = 0.12;
/// How far the corners darken the lamps' direct light; all other light they darken fully.
const DIRECT_IN_CORNERS: f32 = 0.35;

/// Light on a face before the corners darken it; two sets, lamps on and off.
#[derive(Debug, Clone, Copy, Default)]
struct Lit {
    direct: [Vec3; 2],
    bounced: [Vec3; 2],
    open: f32,
}

impl Lit {
    fn mean(of: impl Iterator<Item = Self>) -> Self {
        let mut sum = Self::default();
        let mut count = 0.0;
        for lit in of {
            for s in 0..2 {
                sum.direct[s] += lit.direct[s];
                sum.bounced[s] += lit.bounced[s];
            }
            sum.open += lit.open;
            count += 1.0;
        }
        Self {
            direct: sum.direct.map(|v| v / count),
            bounced: sum.bounced.map(|v| v / count),
            open: sum.open / count,
        }
    }

    /// What the light map holds of it at a point whose corners leave `share` of the light.
    fn texel(&self, share: f32) -> Texel {
        let light = |s: usize| {
            let direct = 1.0 + (share - 1.0) * DIRECT_IN_CORNERS;
            rgb9e5((self.direct[s] * direct + self.bounced[s] * share).to_array())
        };
        Texel {
            lamps: light(0),
            low: light(1),
            openness: (self.open * share * 255.0).round() as u8,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct Texel {
    lamps: u32,
    low: u32,
    openness: u8,
}

pub(crate) fn bake(model: &ShipModel, faces: &Faces, threads: usize) -> ShipLightMap {
    profiling::scope!("ship light");
    let scene = Scene::new(model);
    let hull = HullLight::solve(&scene, threads);
    let shells: BTreeMap<u32, (Scene, HullLight)> = (1..)
        .zip(&model.parts)
        .filter(|(_, part)| part.shell)
        .map(|(grid, part)| {
            let scene = Scene::new(&as_hull(part));
            let light = HullLight::solve(&scene, threads);
            (grid, (scene, light))
        })
        .collect();
    let is_part = |quad: &Quad| quad.grid != 0 && !shells.contains_key(&quad.grid);

    // The texels of all faces in one row, each with the face it belongs to.
    let mut first_texel = Vec::with_capacity(faces.quads.len());
    let mut owner: Vec<u32> = Vec::new();
    for (q, quad) in faces.quads.iter().enumerate() {
        first_texel.push(owner.len());
        owner.resize(
            owner.len() + (quad.texels[0] * quad.texels[1]) as usize,
            q as u32,
        );
    }
    let place = |i: usize| {
        let q = owner[i] as usize;
        let quad = &faces.quads[q];
        let k = (i - first_texel[q]) as u32;
        (quad, [k % quad.texels[0], k / quad.texels[0]])
    };
    let mut on_parts = vec![(Lit::default(), 0); owner.len()];
    in_blocks(&mut on_parts, 256, threads, |first, block| {
        for (k, lit) in block.iter_mut().enumerate() {
            let (quad, texel) = place(first + k);
            if is_part(quad) {
                *lit = part_light(model, &scene, &hull, quad, texel);
            }
        }
    });
    let on_faces = on_parts.iter().enumerate().map(|(i, &(lit, cell))| {
        let (quad, _) = place(i);
        (quad, cell, lit.open)
    });
    let is_turned = |quad: &Quad| {
        let part = &model.parts[quad.grid as usize - 1];
        model.rest_of(part).is_turned()
    };
    let openness = PartOpenness::new(on_faces.filter(|(quad, ..)| is_part(quad)));
    let mut texels = vec![Texel::default(); owner.len()];
    in_blocks(&mut texels, 1024, threads, |first, block| {
        for (k, out) in block.iter_mut().enumerate() {
            let i = first + k;
            let (quad, texel) = place(i);
            *out = if quad.grid == 0 {
                scene.hull_texel(&hull.lit, quad, texel)
            } else if let Some((scene, shell)) = shells.get(&quad.grid) {
                scene.hull_texel(&shell.lit, quad, texel)
            } else {
                let start = first_texel[owner[i] as usize];
                let mut near = smooth_on_quad(&on_parts[start..], quad, texel);
                near.open = openness.around(&scene, quad, on_parts[i].1, is_turned(quad));
                near.texel(part_corner(model, quad, texel))
            };
        }
    });

    let (width, height) = faces.light_map;
    let count = (width * height) as usize;
    let mut map = ShipLightMap {
        size: faces.light_map,
        lamps: vec![0; count],
        low: vec![0; count],
        openness: vec![0; count],
    };
    for (i, texel) in texels.iter().enumerate() {
        let (quad, [a, b]) = place(i);
        let at = ((quad.at[1] + b) * width + quad.at[0] + a) as usize;
        map.lamps[at] = texel.lamps;
        map.low[at] = texel.low;
        map.openness[at] = texel.openness;
    }
    map
}

/// A shell as a ship without rooms, parts and lamps.
fn as_hull(part: &Part) -> ShipModel {
    ShipModel {
        hull: Hull {
            grid: part.grid.clone(),
            voxel_m: part.voxel_m,
            at_m: part.at_m,
            room: vec![0; part.grid.cells.len()],
            inside: vec![0; part.grid.cells.len()],
        },
        ..ShipModel::default()
    }
}

impl Scene {
    /// The light at a texel of a hull face: the mean over the voxel faces that meet there.
    fn hull_texel(&self, lit: &[Lit], quad: &Quad, texel: [u32; 2]) -> Texel {
        let (_, u, w) = axes(quad.face);
        let mut voxel = quad.low;
        // The voxel of the quad next to the corner, and the way over the corner.
        let mut over = [0; 2];
        for (k, axis) in [u, w].into_iter().enumerate() {
            let own = texel[k].min(quad.cells[k] - 1);
            voxel[axis] += own;
            over[k] = if own == texel[k] { -1 } else { 1 };
        }
        let cell = self.cells.of_hull(voxel.map(|c| c as usize));
        let around = [[0, 0], [over[0], 0], [0, over[1]], over];
        let light = Lit::mean(
            around
                .iter()
                .filter_map(|&s| self.beside(cell, quad.face, s))
                .map(|f| lit[f]),
        );
        if matches!(quad.paint.kind, PaintKind::Glass { .. }) {
            return light.texel(1.0);
        }
        let front = self.front(cell, quad.face);
        let solid = |s: [i32; 2]| self.kind[self.step(self.step(front, u, s[0]), w, s[1])] == HULL;
        light.texel(corner_share(
            solid([over[0], 0]),
            solid([0, over[1]]),
            solid(over),
        ))
    }
}

/// Share of the light that a corner leaves, by what stands on its two sides and across.
fn corner_share(side: bool, other_side: bool, across: bool) -> f32 {
    if side && other_side {
        return 0.58;
    }
    match u8::from(side) + u8::from(other_side) + u8::from(across) {
        0 => 1.0,
        1 => 0.84,
        _ => 0.7,
    }
}

/// The light on the hull's faces.
struct HullLight {
    lit: Vec<Lit>,
    /// What each face gives back, for the parts to gather.
    radiosity: [Vec<Vec3>; 2],
}

impl HullLight {
    fn solve(scene: &Scene, threads: usize) -> Self {
        let faces = &scene.faces;
        let sample = |i: usize| {
            let HullFace { cell, face, .. } = faces[i];
            let normal = normal_of(face);
            let size = scene.cells.size;
            let c = cell as usize;
            let centre = Vec3::new(
                (c % size[0]) as f32,
                (c / size[0] % size[1]) as f32,
                (c / (size[0] * size[1])) as f32,
            ) + 0.5;
            let front = scene.front(c, face);
            (centre + normal * (0.5 + LIFT), normal, front)
        };
        let mut hits = vec![Sight::DARK; faces.len() * RAYS];
        in_blocks(&mut hits, 256 * RAYS, threads, |first, block| {
            for (k, hits) in block.chunks_mut(RAYS).enumerate() {
                let i = first / RAYS + k;
                let (p, _, front) = sample(i);
                let room = Some(scene.room[front]);
                for (hit, ray) in hits.iter_mut().zip(scene.rays(front, faces[i].face, 0.0)) {
                    *hit = scene.trace(p, ray, f32::INFINITY, room);
                }
            }
        });

        // Rays spread over the whole view find a small light far off or miss it, and one that finds
        // it brings much: patches as wide as the smoothing. What glows is looked at itself.
        let glows = Glows::new((0..faces.len()).filter_map(|i| {
            let (at, normal, _) = sample(i);
            (faces[i].glow != [Vec3::ZERO; 2]).then_some((at, faces[i].face, normal, faces[i].glow))
        }));
        let mut from_glows = vec![[Vec3::ZERO; 2]; faces.len()];
        in_blocks(&mut from_glows, 64, threads, |first, block| {
            for (k, light) in block.iter_mut().enumerate() {
                let (p, normal, front) = sample(first + k);
                let room = Some(scene.room[front]);
                *light = glows.light(p, normal, |to| {
                    scene.trace(p, to, 1.0, room).hit == Hit::SKY
                });
            }
        });

        // Which faces of the plane each face is smoothed with, itself included.
        let smooth = |values: &[Vec3], i: usize| {
            let HullFace { cell, face, .. } = faces[i];
            let near = NEIGHBOURS
                .iter()
                .filter_map(|&s| scene.beside(cell as usize, face, s));
            let (sum, count) = near.fold((Vec3::ZERO, 0.0), |(s, n), f| (s + values[f], n + 1.0));
            sum / count
        };
        let each = |work: &(dyn Fn(usize) -> Vec3 + Sync)| {
            let mut out = vec![Vec3::ZERO; faces.len()];
            in_blocks(&mut out, 1024, threads, |first, block| {
                for (k, out) in block.iter_mut().enumerate() {
                    *out = work(first + k);
                }
            });
            out
        };
        let mut lit = vec![Lit::default(); faces.len()];
        let radiosity = [0, 1].map(|set| {
            let direct = each(&|i| {
                let (p, normal, front) = sample(i);
                scene.direct(p, normal, set, Some(scene.room[front]))
            });
            let given = |bounced: &[Vec3]| {
                each(&|i| {
                    let glow = faces[i].glow[set];
                    if glow == Vec3::ZERO {
                        faces[i].colour * (direct[i] + bounced[i])
                    } else {
                        glow
                    }
                })
            };
            let mut bounced = vec![Vec3::ZERO; faces.len()];
            for _ in 0..BOUNCES {
                let given = given(&bounced);
                let gathered = each(&|i| {
                    let near = bounced[i] * NEAR_BOUNCED + direct[i] * NEAR_DIRECT;
                    let mut sum = Vec3::ZERO;
                    for sight in &hits[i * RAYS..][..RAYS] {
                        let (glint, rest) = scene.glint(sight, set);
                        sum += glint;
                        if let Some(stuff) = scene.stuff(sight.hit) {
                            sum += (stuff.colour * near + stuff.own(set)) * rest;
                        } else if let Some(face) = sight.hit.face()
                            && faces[face].glow[set] == Vec3::ZERO
                        {
                            sum += given[face] * rest;
                        }
                    }
                    sum / RAYS as f32 + from_glows[i][set]
                });
                bounced = each(&|i| smooth(&gathered, i));
            }
            for (i, lit) in lit.iter_mut().enumerate() {
                lit.direct[set] = direct[i];
                lit.bounced[set] = bounced[i];
            }
            given(&bounced)
        });
        let open = each(&|i| {
            let sky = hits[i * RAYS..][..RAYS]
                .iter()
                .filter(|s| s.hit == Hit::SKY)
                .count();
            Vec3::splat(sky as f32 / RAYS as f32)
        });
        let open = each(&|i| smooth(&open, i));
        for (lit, open) in lit.iter_mut().zip(open) {
            lit.open = open.x;
        }
        Self { lit, radiosity }
    }
}

const NEIGHBOURS: [[i32; 2]; 9] = [
    [-1, -1],
    [0, -1],
    [1, -1],
    [-1, 0],
    [0, 0],
    [1, 0],
    [-1, 1],
    [0, 1],
    [1, 1],
];

/// The light at a texel of a part's face, gathered from the solved hull, and the cell before it.
fn part_light(
    model: &ShipModel,
    scene: &Scene,
    hull: &HullLight,
    quad: &Quad,
    texel: [u32; 2],
) -> (Lit, usize) {
    let part = &model.parts[quad.grid as usize - 1];
    let (d, u, w) = axes(quad.face);
    let mut at = DVec3::from_array(quad.low.map(f64::from));
    at[d] += f64::from(u8::from(looks_ahead(quad.face)));
    for (k, axis) in [u, w].into_iter().enumerate() {
        let side = f64::from(quad.cells[k]);
        // The samples at the ends stand a little in, clear of what the face ends at.
        let inset = (0.25 * model.hull.voxel_m / part.voxel_m).min(0.5 * side);
        let share = if quad.texels[k] == 1 {
            0.5
        } else {
            f64::from(texel[k]) / f64::from(quad.texels[k] - 1)
        };
        at[axis] += (share * side).clamp(inset, side - inset);
    }
    let rest = model.rest_of(part);
    let surface = rest.point_out(part.at_m + at * part.voxel_m);
    let surface = scene.cells.local(surface).as_vec3();
    let turn = rest.turn.as_quat();
    let normal = turn * normal_of(quad.face);
    let lift = if rest.is_turned() { TURNED_LIFT } else { LIFT };
    let mut p = surface + normal * lift;
    if scene.kind[scene.cell_of(p)] == HULL {
        // A face just under the skin of a hull that the lattice makes too thick.
        p = surface + normal * (0.5 + lift);
    }
    let mut lit = Lit {
        direct: [0, 1].map(|set| scene.direct(p, normal, set, None)),
        ..Lit::default()
    };
    let (mut sum, mut near, mut open) = ([Vec3::ZERO; 2], Vec3::ZERO, 0.0);
    for ray in scene.rays(scene.cell_of(p), quad.face, 0.0) {
        let sight = scene.trace(p, turn * ray, f32::INFINITY, None);
        let mut rest = 1.0;
        for (set, sum) in sum.iter_mut().enumerate() {
            let glint;
            (glint, rest) = scene.glint(&sight, set);
            *sum += glint;
        }
        if let Some(stuff) = scene.stuff(sight.hit) {
            near += stuff.colour * rest;
            for (set, sum) in sum.iter_mut().enumerate() {
                *sum += stuff.own(set) * rest;
            }
        } else if sight.hit == Hit::SKY {
            open += 1.0;
        } else if let Some(face) = sight.hit.face() {
            for (sum, given) in sum.iter_mut().zip(&hull.radiosity) {
                *sum += given[face] * rest;
            }
        }
    }
    let share = 1.0 / RAYS as f32;
    let near = near * share;
    // The light that parts nearby pass on depends on the light here, which is solved for.
    lit.bounced = [0, 1].map(|set| {
        (sum[set] * share + near * lit.direct[set] * NEAR_DIRECT) / (1.0 - near * NEAR_BOUNCED)
    });
    // A window far off in the hull is a small share of the view: more rays, for the sky alone.
    for step in 1..SKY_TURNS {
        let way_round = step as f32 / SKY_TURNS as f32;
        for ray in scene.rays(scene.cell_of(p), quad.face, way_round) {
            let sight = scene.trace(p, turn * ray, f32::INFINITY, None);
            open += f32::from(u8::from(sight.hit == Hit::SKY));
        }
    }
    lit.open = open * share / SKY_TURNS as f32;
    (lit, scene.cell_of(p))
}

/// The openness of the parts' faces by the hull's cells. Few rays find a small window, so it is
/// averaged over the cells around as on the hull, past the faces' edges: a part in many colours
/// has many small faces.
struct PartOpenness(HashMap<(u32, u8, u32, usize), (f32, f32)>);

impl PartOpenness {
    /// From the texels, each with its face and the cell before it.
    fn new<'a>(texels: impl Iterator<Item = (&'a Quad, usize, f32)>) -> Self {
        let mut cells = HashMap::new();
        for (quad, cell, open) in texels {
            let (sum, count) = cells.entry(Self::key(quad, cell)).or_insert((0.0, 0.0));
            *sum += open;
            *count += 1.0;
        }
        Self(cells)
    }

    /// Part, side and plane of a face, and the cell.
    fn key(quad: &Quad, cell: usize) -> (u32, u8, u32, usize) {
        let (d, ..) = axes(quad.face);
        (quad.grid, quad.face, quad.low[d], cell)
    }

    /// A turned face runs through layers of cells, so those before and behind count too.
    fn around(&self, scene: &Scene, quad: &Quad, cell: usize, is_turned: bool) -> f32 {
        let (d, u, w) = axes(quad.face);
        let layers = if is_turned { -1..=1 } else { 0..=0 };
        let steps = layers.flat_map(|l| NEIGHBOURS.iter().map(move |s| (l, s)));
        let near = steps.filter_map(|(l, s)| {
            let there = scene.step(scene.step(cell, u, s[0]), w, s[1]);
            let there = scene.step(there, d, l);
            // A part may stand in a wall, with the open on its other side.
            let light_runs_on = scene.room.get(there) == Some(&scene.room[cell]);
            let (sum, count) = self
                .0
                .get(&Self::key(quad, there))
                .filter(|_| light_runs_on)?;
            Some(sum / count)
        });
        let (sum, count) = near.fold((0.0, 0.0), |(s, n), open| (s + open, n + 1.0));
        sum / count
    }
}

/// The bounced light at a texel, averaged with its neighbours on the face
/// `lit` starts with.
fn smooth_on_quad(lit: &[(Lit, usize)], quad: &Quad, texel: [u32; 2]) -> Lit {
    let [w, h] = quad.texels;
    let near = NEIGHBOURS.iter().filter_map(|s| {
        let a = texel[0].checked_add_signed(s[0]).filter(|&a| a < w)?;
        let b = texel[1].checked_add_signed(s[1]).filter(|&b| b < h)?;
        Some(lit[(a + b * w) as usize].0)
    });
    Lit {
        direct: lit[(texel[0] + texel[1] * w) as usize].0.direct,
        ..Lit::mean(near)
    }
}

/// Share of the light that the part's own corners leave at a texel.
fn part_corner(model: &ShipModel, quad: &Quad, texel: [u32; 2]) -> f32 {
    if matches!(quad.paint.kind, PaintKind::Glass { .. }) {
        return 1.0;
    }
    let grid = &model.parts[quad.grid as usize - 1].grid;
    let (d, u, w) = axes(quad.face);
    let size = grid.size.as_ivec3().to_array();
    let mut front = quad.low.map(|c| c as i32);
    front[d] += FACES[quad.face as usize][d];
    let solid = |a: i32, b: i32| {
        let mut c = front;
        c[u] += a;
        c[w] += b;
        (0..3).all(|k| (0..size[k]).contains(&c[k])) && {
            let cell = grid.cells[(c[0] + size[0] * (c[1] + size[1] * c[2])) as usize];
            cell != 0 && !is_glass(grid, cell)
        }
    };
    // Along each side the voxel at the texel and the step over the face's edge, if it is on one;
    // a side with one texel stands for both its edges.
    let ends = [0, 1].map(|k| {
        let (cells, texels) = (quad.cells[k] as i32, quad.texels[k]);
        let (low, high) = ((0, -1), (cells - 1, 1));
        if texels == 1 {
            [low, high]
        } else if texel[k] == 0 {
            [low; 2]
        } else if texel[k] == texels - 1 {
            [high; 2]
        } else {
            let share = f64::from(texel[k]) / f64::from(texels - 1);
            [((share * f64::from(cells)) as i32, 0); 2]
        }
    });
    let mut sum = 0.0;
    for (a, over_a) in ends[0] {
        for (b, over_b) in ends[1] {
            sum += corner_share(
                solid(a + over_a, b),
                solid(a, b + over_b),
                solid(a + over_a, b + over_b),
            );
        }
    }
    sum / 4.0
}

#[cfg(test)]
mod tests;
