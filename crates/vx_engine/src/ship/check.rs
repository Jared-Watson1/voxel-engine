//! What an asset costs and what looks wrong in it, for the people who draw and describe it (D83).
//! `vx_tools model` prints it.

use std::collections::BTreeMap;
use std::time::Instant;

use glam::DVec3;

use super::build::{Cells, FILLED, ShipError, build, fillings};
use super::doorway::DoorCells;
use super::mesh::Faces;
use super::model::ShipModel;

/// Merged faces of a whole ship over which the check warns.
pub const MAX_FACES: usize = 30_000;
/// Merged faces a single part should stay under.
pub const PART_FACES: usize = 1_000;
/// Share of a part's voxels in the hull's from which it counts as standing in a wall. Pipes and
/// panels are let in a little.
const IN_WALL: f64 = 0.1;
/// Openings told one by one.
const TOLD: usize = 4;
/// Cells between openings that are told as one.
const ONE_PLACE: f64 = 12.0;

/// Faces of the hull or of a part.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cost {
    pub name: String,
    pub faces: usize,
    pub texels: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// What it takes up, hull and parts.
    pub size_m: DVec3,
    /// The dearest first.
    pub costs: Vec<Cost>,
    /// Of the light map; `None` if the asset does not fit in it.
    pub light_map: Option<(u32, u32)>,
    /// On the GPU.
    pub bytes: usize,
    pub build_s: f64,
    /// Each says what to do.
    pub warnings: Vec<String>,
}

impl Report {
    pub fn faces(&self) -> usize {
        self.costs.iter().map(|c| c.faces).sum()
    }

    pub fn texels(&self) -> usize {
        self.costs.iter().map(|c| c.texels).sum()
    }
}

/// Builds `model` on `threads` threads and looks it over. An error is a model that contradicts
/// itself; an asset too big for the light map gets a warning.
pub fn inspect(model: &ShipModel, threads: usize) -> Result<Report, ShipError> {
    let start = Instant::now();
    let built = match build(model, threads) {
        Ok(built) => Some(built),
        Err(ShipError::LightMapFull { .. }) => None,
        Err(e) => return Err(e),
    };
    let build_s = start.elapsed().as_secs_f64();
    let names = std::iter::once("hull").chain(model.parts.iter().map(|p| p.name.as_str()));
    let mut costs: Vec<Cost> = names
        .map(|name| Cost {
            name: name.into(),
            faces: 0,
            texels: 0,
        })
        .collect();
    for quad in Faces::merged(model) {
        let cost = &mut costs[quad.grid as usize];
        cost.faces += 1;
        cost.texels += (quad.texels[0] * quad.texels[1]) as usize;
    }
    costs.sort_by(|a, b| b.faces.cmp(&a.faces).then_with(|| a.name.cmp(&b.name)));
    let around = Cells::around(model, 0, |_| true);
    let mut low = around.at_m;
    let mut high = low + DVec3::from_array(around.size.map(|s| s as f64)) * around.voxel_m;
    for shell in model.parts.iter().filter(|p| p.shell) {
        let span = model.span_of(shell);
        (low, high) = (low.min(span.0), high.max(span.1));
    }
    let mut report = Report {
        size_m: high - low,
        costs,
        light_map: built.as_ref().map(|b| b.mesh.light.size),
        bytes: built.as_ref().map_or(0, |b| b.mesh.bytes()),
        build_s,
        warnings: Vec::new(),
    };
    report.warnings = warnings(model, &report);
    Ok(report)
}

fn warnings(model: &ShipModel, report: &Report) -> Vec<String> {
    let mut out = Vec::new();
    let dearest = |by: &dyn Fn(&Cost) -> usize| {
        let mut costs: Vec<&Cost> = report.costs.iter().collect();
        costs.sort_by_key(|c| std::cmp::Reverse(by(c)));
        let names: Vec<_> = costs
            .iter()
            .take(3)
            .map(|c| format!("{} ({})", c.name, by(c)))
            .collect();
        names.join(", ")
    };
    let faces = report.faces();
    if faces > MAX_FACES {
        out.push(format!(
            "{faces} faces, more than {MAX_FACES}. Speckle and fine round shapes make them: draw \
             larger areas in one colour (\"calm\" in recipe.json joins close ones), and round \
             things in larger voxels. Dearest: {}",
            dearest(&|c| c.faces)
        ));
    }
    if report.light_map.is_none() {
        out.push(format!(
            "the light map is full with {} texels, so the engine cannot show this. Fewer and \
             larger faces need fewer texels; the most are in {}",
            report.texels(),
            dearest(&|c| c.texels)
        ));
    }
    openings(model, &mut out);
    doorways(model, &mut out);
    in_walls(model, &mut out);
    if !model.rooms.is_empty() && model.lamps.is_empty() {
        out.push(
            "there are rooms and no lamp, so it is dark inside: add some to \"lamps\" in the \
             drawing"
                .into(),
        );
    }
    out
}

/// A place as the drawing counts it: hull voxels from the origin.
fn vox(model: &ShipModel, p: DVec3) -> String {
    let v = p / model.hull.voxel_m;
    format!("({:.0}, {:.0}, {:.0})", v.x, v.y, v.z)
}

/// Rooms that lie open to the outside, by a flood of the empty cells from outside. What fills a
/// cell closes it, and so does a door.
fn openings(model: &ShipModel, out: &mut Vec<String>) {
    let hull = &model.hull;
    let cells = Cells::around(model, 1, |_| false);
    let mut closed = vec![false; cells.len()];
    let mut room = vec![0; cells.len()];
    for (h, c) in cells.hull_cells(&hull.grid) {
        closed[c] = hull.grid.cells[h] != 0;
        room[c] = hull.room[h];
    }
    // Only what lies within the hull's own lattice can close it.
    let (low, high) = (
        cells.at_m,
        cells.at_m + DVec3::from_array(cells.size.map(|s| s as f64)) * cells.voxel_m,
    );
    for part in &model.parts {
        let span = model.span_of(part);
        if span.0.cmpge(low).all() && span.1.cmple(high).all() {
            fillings(model, part, &cells, |c, f| closed[c] |= f.any > FILLED);
        }
    }
    let in_hull: BTreeMap<usize, usize> = if model.doors.is_empty() {
        BTreeMap::new()
    } else {
        cells.hull_cells(&hull.grid).collect()
    };
    for door in &model.doors {
        for (_, h) in DoorCells::new(&hull.grid, door, hull.at_m, hull.voxel_m).cells(&hull.grid) {
            closed[in_hull[&h]] = true;
        }
    }

    let size = cells.size;
    let at = |c: usize| [c % size[0], c / size[0] % size[1], c / (size[0] * size[1])];
    let near = |c: usize| {
        let (p, strides) = (at(c), cells.strides());
        (0..3).flat_map(move |k| {
            let below = (p[k] > 0).then(|| c - strides[k]);
            let above = (p[k] + 1 < size[k]).then(|| c + strides[k]);
            below.into_iter().chain(above)
        })
    };
    // The first cell is of the empty border, so it is outside.
    let mut outside = vec![false; cells.len()];
    outside[0] = true;
    let mut queue = vec![0];
    let mut mouths = vec![false; cells.len()];
    while let Some(c) = queue.pop() {
        for n in near(c).filter(|&n| !closed[n]) {
            if room[n] != 0 {
                mouths[n] = true;
            } else if !outside[n] {
                outside[n] = true;
                queue.push(n);
            }
        }
    }
    // Mouths that touch are one opening.
    let mut found: Vec<(usize, DVec3, u8)> = Vec::new();
    for start in 0..cells.len() {
        if !mouths[start] {
            continue;
        }
        mouths[start] = false;
        let (mut queue, mut count, mut sum) = (vec![start], 0, DVec3::ZERO);
        while let Some(c) = queue.pop() {
            count += 1;
            sum += DVec3::from_array(at(c).map(|v| v as f64)) + 0.5;
            for n in near(c) {
                if std::mem::take(&mut mouths[n]) {
                    queue.push(n);
                }
            }
        }
        let middle = cells.at_m + sum / f64::from(count) * cells.voxel_m;
        // Slits round one part are one thing to look at.
        let near = found.iter_mut().find(|(_, other, r)| {
            *r == room[start] && other.distance(middle) < ONE_PLACE * cells.voxel_m
        });
        match near {
            Some(other) => other.0 += count as usize,
            None => found.push((count as usize, middle, room[start])),
        }
    }
    found.sort_by_key(|f| std::cmp::Reverse(f.0));
    for (count, middle, room) in found.iter().take(TOLD) {
        let name = model
            .rooms
            .get(*room as usize - 1)
            .map_or("", |r| r.name.as_str());
        out.push(format!(
            "the room \"{name}\" is open to the outside around {} in the drawing's voxels, {count} \
             cell(s): close the hull there, or name the doorway under \"doors\" in sheet.ron",
            vox(model, *middle),
        ));
    }
    if found.len() > TOLD {
        out.push(format!("and {} smaller openings", found.len() - TOLD));
    }
}

/// Doorways that do not lead from one side to another, or that something fills.
fn doorways(model: &ShipModel, out: &mut Vec<String>) {
    let hull = &model.hull;
    let grid = &hull.grid;
    for door in &model.doors {
        let name = &door.name;
        let way = DoorCells::new(grid, door, hull.at_m, hull.voxel_m);
        let (mut filled, mut rooms) = (0, Vec::new());
        for (_, i) in way.cells(grid) {
            if grid.cells[i] != 0 {
                filled += 1;
            } else if !rooms.contains(&hull.room[i]) {
                rooms.push(hull.room[i]);
            }
        }
        if filled > 0 {
            out.push(format!(
                "the doorway \"{name}\" has {filled} cells of hull in it, which stay when it \
                 opens: move \"way\" in sheet.ron, or take the leaf out with \"take\" in \
                 recipe.json"
            ));
        }
        let ends = [false, true].map(|out| way.beyond(grid, &hull.room, out));
        if ends[0] == ends[1] || ends.contains(&None) {
            out.push(format!(
                "the doorway \"{name}\" does not lead from a room to another or to the outside: \
                 \"way\" in sheet.ron has to fill the hole in the wall from side to side, and \
                 \"out\" to point through it"
            ));
        } else if rooms.len() == 1 {
            let side = if rooms[0] == 0 { "outside" } else { "inside" };
            out.push(format!(
                "the doorway \"{name}\" lies wholly {side}, so one side of the shut door gets the \
                 wrong light: make \"way\" in sheet.ron two cells deep or more"
            ));
        }
    }
}

fn in_walls(model: &ShipModel, out: &mut Vec<String>) {
    let hull = &model.hull;
    let size = hull.grid.size.as_ivec3();
    // Things on the outside and things that move sit in their mounts on purpose.
    for part in model
        .parts
        .iter()
        .filter(|p| p.room.is_some() && model.stands_still(p.piece))
    {
        let (mut all, mut within) = (0u32, 0u32);
        let of = part.grid.size;
        for (i, _) in part.grid.cells.iter().enumerate().filter(|(_, c)| **c != 0) {
            let i = i as u32;
            let voxel = glam::UVec3::new(i % of.x, i / of.x % of.y, i / (of.x * of.y));
            let p = part.at_m + (voxel.as_dvec3() + 0.5) * part.voxel_m;
            let p = model.rest_of(part).point_out(p);
            let c = ((p - hull.at_m) / hull.voxel_m).floor().as_ivec3();
            all += 1;
            if c.cmpge(glam::IVec3::ZERO).all() && c.cmplt(size).all() {
                let h = c.x + size.x * (c.y + size.y * c.z);
                within += u32::from(hull.grid.cells[h as usize] != 0);
            }
        }
        let share = f64::from(within) / f64::from(all.max(1));
        if share > IN_WALL {
            let (low, high) = model.span_of(part);
            out.push(format!(
                "{:.0} % of the part \"{}\" is inside a wall, around {} in the drawing's voxels: \
                 move it out",
                share * 100.0,
                part.name,
                vox(model, 0.5 * (low + high)),
            ));
        }
    }
}

#[cfg(test)]
mod tests;
