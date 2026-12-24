//! The water balance of the lakes (D56) on the priority flood's basins: every closed basin holds
//! the lake whose surface evaporates what its catchment gathers.
//!
//! The priority flood fills every depression to its spill point, which is right only where it
//! rains enough. A lake of surface `A` in a catchment `C` keeps `A` where `r P (C - A) + P A = E
//! A`: the runoff of the land (a share `r` of the rain, the rest evaporates on it) and the rain
//! on the lake against the evaporation of the open water, after the balance of Barnes, Callaghan
//! and Wickert 2021 ("Computing water flow through complex landscapes, part 3: Fill-Spill-Merge",
//! Earth Surface Dynamics 9, <https://esurf.copernicus.org/articles/9/105/2021/>). A wet basin
//! fills, spills and passes the rest on. A dry one holds a smaller terminal lake without an
//! outlet, or, under a small share of its full surface, a salt flat.
//!
//! The lakes are solved from the sources down: the network's stack visited backwards reaches a
//! lake after everything that drains into it, and what a lake does not pass on is missing
//! downstream. Inside a lake the solve follows Fill-Spill-Merge on the tree of its sub basins
//! ([`Basins`]): each pit fills from the water that runs into it, an overflowing one spills over
//! its saddle into its sibling, and two that overflow into each other merge. So a dry flood basin
//! breaks up into the pools of its pits. The area against height curve is the basin's own, the
//! areas of its vertices in the order of their height; a basin of few vertices, which the atlas
//! does not resolve, counts as a paraboloid bowl (area in proportion to depth).
//!
//! Flows are in the units of the discharge channel, the whole rain on the catchment (D51), so a
//! lake loses `(E - (1 - r) P) / r` metres a year: nothing where open water evaporates as much as
//! the land around it.
//!
//! Evaporation from open water rises with the temperature, roughly 0.3 m a year near freezing to
//! 2 m and more in hot deserts (general hydrology, Penman type estimates; not checked online).

use std::collections::VecDeque;

use glam::DVec3;
use vx_core::PlanetParams;

use super::drainage::{LAKE_MIN_DEPTH_M, LAKE_MIN_VERTICES, Surface};
use super::erosion::assemble;
use super::graph::{NONE, RadixHeap, SphereGraph, order_key};
use super::hydrology::SECONDS_PER_YEAR;
use super::plates::fbm4;
use crate::hydro::LakeType;
use crate::landmark::{Landmark, LandmarkKind, glacial, volcano};
use crate::simplex::LANES;

/// Open water evaporation in metres a year: `a + b T`, clamped.
const EVAPORATION_M: (f64, f64) = (0.3, 0.05);
const EVAPORATION_RANGE_M: (f64, f64) = (0.15, 2.5);
/// Seepage through the fractured rim and the ash of a crater or caldera, metres a year over the
/// lake's surface. Crater Lake in Oregon, without an outlet, loses 1.27 m a year this way against
/// 0.76 m of evaporation (Redmond 1990, "Evaporation and the hydrologic budget of Crater Lake,
/// Oregon", <https://link.springer.com/chapter/10.1007/978-1-4020-5824-0_3>), so it stands well
/// below its rim; a river through the basin outweighs it.
const SEEPAGE_M: f64 = 1.2;
/// Share of a footprint within which a lake's lowest vertex makes it a landmark lake.
const FOOTPRINT_SHARE: f64 = 0.8;
/// Least depth of the terminal lake of an unresolved basin over its lowest vertex, metres.
const MIN_DEPTH_M: f64 = 2.0;
/// Fewest vertices of a lake whose own area against height curve is used.
const RESOLVED_VERTICES: usize = 8;

/// Heights this close belong to one level floor, metres.
const LEVEL_FLOOR_M: f64 = 0.5;
/// The outline of a salt flat on a level floor: periods of the noise over the floor's half width,
/// its share of the distance from the centre and its seed (the place makes each floor differ).
const LOBES: f64 = 2.5;
const LOBE_SHARE: f64 = 0.8;
const LOBE_SEED: i32 = 0x5A17;

/// Annual mean temperature today up to which a valley held a glacier at the last glacial maximum:
/// the middle of the range of the glacial landmarks' termini.
const GLACIATED_C: f64 =
    glacial::LGM_COOLING_C + 0.5 * (glacial::TERMINUS_C.0 + glacial::TERMINUS_C.1);
/// Mean height of the ground one vertex from the shore above a lake between valley walls, metres.
/// At 512 cells it is 9 m for half the cold lakes of the default planet and over 30 m for one in
/// thirty (scoured lowland); on the light, old preset it is 36 m for half and 110 m for a tenth.
const WALLS_M: f64 = 40.0;
/// A finger lake covers at most this share of the square of its length (a rectangle of 1 to 3),
/// on at least this many vertices.
const FINGER_SHARE: f64 = 0.33;
const FINGER_VERTICES: usize = 4;
/// Most vertices of a tarn: about 15 km^2 at the default spacing.
const TARN_VERTICES: usize = 4;

/// What the balance knows of one lake, by lake id.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Lake {
    /// Water level, or the surface of a playa, metres above the sea level.
    pub(crate) level_m: f64,
    /// Surface of the water, or of the salt flat, in square metres.
    pub(crate) area_m2: f64,
    /// The type: by the balance while it runs ([`LakeType::FloodBasin`] for a lake that spills,
    /// [`LakeType::Terminal`] or [`LakeType::Playa`]), then by the setting.
    pub(crate) kind: LakeType,
    /// Metres a year the basin's floor swallows over the lake's surface.
    pub(crate) seepage_m: f64,
    /// Whether the lake is frozen over (D62), by its mean temperature.
    pub(crate) frozen: bool,
}

/// The climate the balance reads, per vertex, and the planet's parameters.
pub(crate) struct Climate<'a> {
    pub(crate) precipitation_m: &'a [f32],
    pub(crate) temperature_c: &'a [f32],
    pub(crate) params: &'a PlanetParams,
}

impl Climate<'_> {
    /// Net loss of vertex `v` under a lake in cubic metres a second, in the units of the
    /// discharge channel; negative where the lake loses less than the land would.
    pub(crate) fn loss_m3_s(&self, graph: &SphereGraph, v: usize, seepage_m: f64) -> f64 {
        let a = &self.params.atlas;
        let evaporation = a.lake_evaporation
            * (EVAPORATION_M.0 + EVAPORATION_M.1 * f64::from(self.temperature_c[v]))
                .clamp(EVAPORATION_RANGE_M.0, EVAPORATION_RANGE_M.1);
        let share = a.lake_runoff_share;
        let rain = f64::from(self.precipitation_m[v]);
        (evaporation + seepage_m - (1.0 - share) * rain) / share * graph.area_m2[v]
            / SECONDS_PER_YEAR
    }
}

/// One sub basin of a lake: a pit, or two basins that merge at their saddle.
#[derive(Debug, Default)]
struct Basin {
    /// Vertices added to the basin itself, by height then index; an inner basin's children hold
    /// the rest.
    own: Vec<u32>,
    children: Option<(usize, usize)>,
    parent: Option<usize>,
    /// Height of the lowest vertex.
    floor_m: f64,
    /// Height of the saddle to the sibling, the lake's spill level for the root.
    spill_m: f64,
    vertices: usize,
    /// The pit of the sibling that takes this basin's overflow.
    into: usize,
    /// Water running into the basin from its own ground and from outside it.
    inflow: f64,
    /// Area and loss of the full basin.
    area_m2: f64,
    loss: f64,
    /// Both children overflow: one lake over the saddle.
    merged: bool,
    /// Overflow of a full basin, 0 while it is not full.
    excess: f64,
    /// Overflow already passed to the sibling.
    sent: f64,
    /// Level and area of the lake of a basin that is not full.
    level_m: f64,
    lake_area_m2: f64,
}

/// The sub basins of one lake, children before parents; the last is the lake itself.
struct Basins<'a> {
    graph: &'a SphereGraph,
    h: &'a [f64],
    loss: &'a dyn Fn(usize) -> f64,
    nodes: Vec<Basin>,
}

/// The pit an absorbed pit's water ends in.
fn resolve(alias: &[usize], mut leaf: usize) -> usize {
    while alias[leaf] != leaf {
        leaf = alias[leaf];
    }
    leaf
}

impl<'a> Basins<'a> {
    /// The tree of the lake `members` (sorted by height, then index) that spills at `spill_m`,
    /// with the water `inflow[v]` arriving at each. `place` is a scratch array over the graph's
    /// vertices, [`NONE`] everywhere, and is left so.
    fn new(
        graph: &'a SphereGraph,
        h: &'a [f64],
        loss: &'a dyn Fn(usize) -> f64,
        members: &[u32],
        spill_m: f64,
        inflow: &[f64],
        place: &mut [u32],
    ) -> Self {
        let mut nodes: Vec<Basin> = Vec::new();
        // Per member the pit its water runs to, per basin the basin it is part of by now and,
        // for a pit absorbed by its neighbour, the pit its water goes on to.
        let mut leaf_of: Vec<usize> = Vec::with_capacity(members.len());
        let mut top: Vec<usize> = Vec::new();
        let mut alias: Vec<usize> = Vec::new();
        for (m, &v) in members.iter().enumerate() {
            // The basins the vertex touches, each with its lowest neighbour's member index.
            let mut touched: Vec<(usize, u32)> = Vec::new();
            let mut lowest = NONE;
            for &u in graph.neighbours_of(v as usize).0 {
                let k = place[u as usize];
                if k == NONE {
                    continue;
                }
                lowest = lowest.min(k);
                let mut t = leaf_of[k as usize];
                while top[t] != t {
                    t = top[t];
                }
                match touched.iter_mut().find(|(b, _)| *b == t) {
                    Some((_, best)) => *best = (*best).min(k),
                    None => touched.push((t, k)),
                }
            }
            place[v as usize] = m as u32;
            let hv = h[v as usize];
            if touched.is_empty() {
                let id = nodes.len();
                nodes.push(Basin {
                    own: vec![v],
                    floor_m: hv,
                    vertices: 1,
                    ..Basin::default()
                });
                top.push(id);
                alias.push(id);
                leaf_of.push(id);
                continue;
            }
            leaf_of.push(resolve(&alias, leaf_of[lowest as usize]));
            touched.sort_unstable();
            // The deepest basin takes in the shallow and the single vertex ones.
            let main = (0..touched.len())
                .min_by(|&a, &b| {
                    let f = |i: usize| nodes[touched[i].0].floor_m;
                    f(a).total_cmp(&f(b)).then(a.cmp(&b))
                })
                .expect("at least one basin");
            touched.swap(0, main);
            touched[1..].sort_unstable();
            let (mut here, mut here_low) = touched[0];
            for &(b, b_low) in &touched[1..] {
                let lasting = |n: &Basin| {
                    n.vertices >= LAKE_MIN_VERTICES && hv - n.floor_m >= LAKE_MIN_DEPTH_M
                };
                if lasting(&nodes[b]) && lasting(&nodes[here]) {
                    let id = nodes.len();
                    let into = |low: u32| resolve(&alias, leaf_of[low as usize]);
                    let (into_b, into_here) = (into(b_low), into(here_low));
                    nodes[here].into = into_b;
                    nodes[b].into = into_here;
                    for k in [here, b] {
                        nodes[k].spill_m = hv;
                        nodes[k].parent = Some(id);
                        top[k] = id;
                    }
                    nodes.push(Basin {
                        children: Some((here, b)),
                        floor_m: nodes[here].floor_m.min(nodes[b].floor_m),
                        vertices: nodes[here].vertices + nodes[b].vertices,
                        ..Basin::default()
                    });
                    top.push(id);
                    alias.push(id);
                    here = id;
                    here_low = here_low.min(b_low);
                } else if nodes[b].children.is_none() {
                    // A pit too small to hold a lake of its own.
                    let taken = std::mem::take(&mut nodes[b].own);
                    alias[b] = resolve(&alias, leaf_of[here_low as usize]);
                    top[b] = here;
                    nodes[here].vertices += taken.len();
                    nodes[here].own.extend(taken);
                } else {
                    // The deeper basin is the small one: it joins the other instead.
                    debug_assert!(nodes[here].children.is_none());
                    let taken = std::mem::take(&mut nodes[here].own);
                    alias[here] = resolve(&alias, leaf_of[b_low as usize]);
                    top[here] = b;
                    let floor = nodes[here].floor_m;
                    nodes[b].vertices += taken.len();
                    nodes[b].own.extend(taken);
                    nodes[b].floor_m = nodes[b].floor_m.min(floor);
                    (here, here_low) = (b, b_low);
                }
            }
            nodes[here].own.push(v);
            nodes[here].vertices += 1;
        }
        for (m, &v) in members.iter().enumerate() {
            nodes[resolve(&alias, leaf_of[m])].inflow += inflow[v as usize];
            place[v as usize] = NONE;
        }
        // Absorbed pits leave an empty node behind, with no parent and no water.
        for k in 0..nodes.len() {
            nodes[k].into = resolve(&alias, nodes[k].into);
            nodes[k]
                .own
                .sort_unstable_by(|&a, &b| h[a as usize].total_cmp(&h[b as usize]).then(a.cmp(&b)));
            let (mut area, mut lost) = (0.0, 0.0);
            for &v in &nodes[k].own {
                area += graph.area_m2[v as usize];
                lost += loss(v as usize);
            }
            if let Some((a, b)) = nodes[k].children {
                area += nodes[a].area_m2 + nodes[b].area_m2;
                lost += nodes[a].loss + nodes[b].loss;
                nodes[k].inflow = nodes[a].inflow + nodes[b].inflow;
            }
            nodes[k].area_m2 = area;
            nodes[k].loss = lost;
            if nodes[k].parent.is_none() {
                nodes[k].spill_m = spill_m;
            }
        }
        let mut basins = Self {
            graph,
            h,
            loss,
            nodes,
        };
        let root = basins.root();
        basins.solve(root);
        basins
    }

    /// The lake itself: every basin that lasts has it as its last ancestor.
    fn root(&self) -> usize {
        (0..self.nodes.len())
            .rev()
            .find(|&k| {
                self.nodes[k].parent.is_none()
                    && self.nodes[k].vertices > 0
                    && (!self.nodes[k].own.is_empty() || self.nodes[k].children.is_some())
            })
            .expect("a lake has a vertex")
    }

    /// Fills the basin `n` from its own water: its children first.
    fn solve(&mut self, n: usize) {
        match self.nodes[n].children {
            None => self.fill(n),
            Some((a, b)) => {
                self.solve(a);
                self.solve(b);
                self.exchange(n);
            }
        }
    }

    /// The level at which a basin's one lake loses its inflow, or its overflow when full.
    fn fill(&mut self, n: usize) {
        let node = &self.nodes[n];
        let (mut left, mut area, mut level) = (node.inflow, 0.0, node.floor_m);
        if let Some((a, b)) = node.children {
            left -= self.nodes[a].loss + self.nodes[b].loss;
            area = self.nodes[a].area_m2 + self.nodes[b].area_m2;
            level = self.nodes[a].spill_m;
        }
        let mut excess = 0.0;
        let mut full = true;
        for (k, &v) in node.own.iter().enumerate() {
            let lost = (self.loss)(v as usize);
            let here = self.h[v as usize].max(level);
            if lost > 0.0 && left <= lost {
                let share = (left / lost).clamp(0.0, 1.0);
                let next = node
                    .own
                    .get(k + 1)
                    .map_or(node.spill_m, |&u| self.h[u as usize]);
                level = here + (next.max(here) - here) * share;
                area += self.graph.area_m2[v as usize] * share;
                full = false;
                break;
            }
            left -= lost;
            area += self.graph.area_m2[v as usize];
            level = here;
        }
        if full {
            level = node.spill_m;
            excess = left.max(0.0);
        }
        let node = &mut self.nodes[n];
        node.excess = excess;
        node.level_m = level;
        node.lake_area_m2 = area;
    }

    /// Passes the overflow of one child of `n` to the other until both are at rest or both
    /// overflow and merge.
    fn exchange(&mut self, n: usize) {
        let (a, b) = self.nodes[n].children.expect("an inner basin");
        loop {
            let (ea, eb) = (self.nodes[a].excess, self.nodes[b].excess);
            if ea > 0.0 && eb > 0.0 {
                self.nodes[n].merged = true;
                self.fill(n);
                return;
            }
            let (from, to) = if ea > self.nodes[a].sent {
                (a, b)
            } else if eb > self.nodes[b].sent {
                (b, a)
            } else {
                return;
            };
            let more = self.nodes[from].excess - self.nodes[from].sent;
            self.nodes[from].sent = self.nodes[from].excess;
            let pit = self.nodes[from].into;
            self.add(to, pit, more);
        }
    }

    /// Adds water that reaches the basin `n` from outside it at its pit `pit`.
    fn add(&mut self, n: usize, pit: usize, more: f64) {
        self.nodes[n].inflow += more;
        if self.nodes[n].merged || self.nodes[n].children.is_none() {
            self.fill(n);
            return;
        }
        let mut child = pit;
        while let Some(p) = self.nodes[child].parent {
            if p == n {
                break;
            }
            child = p;
        }
        self.add(child, pit, more);
        self.exchange(n);
    }

    /// The basins that hold one lake each, in tree order.
    fn pools(&self) -> Vec<usize> {
        let mut out = Vec::new();
        let mut work = vec![self.root()];
        while let Some(n) = work.pop() {
            match self.nodes[n].children {
                Some((a, b)) if !self.nodes[n].merged => work.extend([b, a]),
                _ => out.push(n),
            }
        }
        out
    }

    /// Every vertex of the basin `n`, by height then index.
    fn vertices_of(&self, n: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.nodes[n].vertices);
        let mut work = vec![n];
        while let Some(k) = work.pop() {
            out.extend_from_slice(&self.nodes[k].own);
            if let Some((a, b)) = self.nodes[k].children {
                work.extend([a, b]);
            }
        }
        out.sort_unstable_by(|&a, &b| {
            self.h[a as usize]
                .total_cmp(&self.h[b as usize])
                .then(a.cmp(&b))
        });
        out
    }
}

/// A pool the balance left in a lake that no longer spills.
struct Pool {
    lake: Lake,
    /// Its vertices, the lowest first.
    vertices: Vec<u32>,
    /// Whether its water stays (a lake without an outlet or a playa) or spills into a neighbour.
    closed: bool,
}

/// Balances every lake of `surface` in place: the lake ids, levels and records, the elevation of
/// the dried ground (small pits filled, a playa's floor levelled), and the filled surface and the
/// network, in which a closed lake is an outlet.
pub(crate) fn balance(
    graph: &SphereGraph,
    surface: &mut Surface,
    climate: &Climate<'_>,
    landmarks: &[Landmark],
) {
    profiling::scope!("atlas lake balance");
    let count = graph.len();
    let lake_count = surface.lakes.len();
    if lake_count == 0 {
        return;
    }
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); lake_count];
    for (v, &l) in surface.lake.iter().enumerate() {
        if l != NONE {
            members[l as usize].push(v as u32);
        }
    }
    for m in &mut members {
        let h = &surface.elevation;
        m.sort_unstable_by(|&a, &b| h[a as usize].total_cmp(&h[b as usize]).then(a.cmp(&b)));
    }
    let basins: Vec<&Landmark> = landmarks
        .iter()
        .filter(|l| matches!(l.kind, LandmarkKind::Crater | LandmarkKind::Volcano))
        .collect();

    // From the sources down: the water that reaches each vertex, held at a lake's vertices until
    // the last of them, whose receiver lies outside the lake.
    let mut water: Vec<f64> = (0..count)
        .map(|v| {
            if surface.sea[v] {
                0.0
            } else {
                f64::from(climate.precipitation_m[v]) * graph.area_m2[v] / SECONDS_PER_YEAR
            }
        })
        .collect();
    let mut waiting: Vec<usize> = members.iter().map(Vec::len).collect();
    let mut place = vec![NONE; count];
    let mut closed: Vec<Option<Vec<Pool>>> = (0..lake_count).map(|_| None).collect();
    for &v in surface.network.stack.iter().rev() {
        let v = v as usize;
        let r = surface.network.receiver[v];
        let l = surface.lake[v];
        let passed = if l == NONE {
            water[v]
        } else {
            let l = l as usize;
            waiting[l] -= 1;
            if waiting[l] > 0 {
                continue;
            }
            // On fresh, permeable lava a basin holds no lake at all.
            let bottom = graph.dirs[members[l][0] as usize];
            let mut seepage_m = 0.0;
            let mut drained = false;
            for b in &basins {
                let near = bottom.dot(b.dir) > 0.0
                    && (bottom - b.dir).length() * graph.radius_m
                        <= FOOTPRINT_SHARE * b.footprint_m;
                if near {
                    seepage_m = SEEPAGE_M;
                    drained |= volcano::sheds_no_streams(b, bottom, graph.radius_m);
                }
            }
            surface.lakes[l].seepage_m = seepage_m;
            let (excess, pools) = solve(
                graph,
                &surface.elevation,
                climate,
                &members[l],
                &surface.lakes[l],
                drained,
                &water,
                &mut place,
            );
            closed[l] = pools;
            excess
        };
        if r != NONE {
            water[r as usize] += passed;
        }
    }
    drop(water);
    rebuild(graph, surface, &members, closed);
    settle_types(graph, surface, climate);
}

/// The types that follow from a lake's setting (D56) over those of the balance: a playa stays
/// one, then a lake in a crater or caldera, then, where glaciers reached and walls stand around
/// the shore, a long narrow lake (finger) or a small one (tarn).
fn settle_types(graph: &SphereGraph, surface: &mut Surface, climate: &Climate<'_>) {
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); surface.lakes.len()];
    for (v, &l) in surface.lake.iter().enumerate() {
        if l != NONE {
            members[l as usize].push(v as u32);
        }
    }
    for (l, m) in members.iter().enumerate() {
        let lake = &mut surface.lakes[l];
        if lake.kind == LakeType::Playa {
            continue;
        }
        let warmth: f64 = m
            .iter()
            .map(|&v| f64::from(climate.temperature_c[v as usize]))
            .sum();
        lake.frozen = warmth < climate.params.atlas.lake_ice_temperature_c * m.len() as f64;
        if lake.seepage_m > 0.0 {
            lake.kind = LakeType::Crater;
            continue;
        }
        if warmth > GLACIATED_C * m.len() as f64 {
            continue;
        }
        let (mut rise, mut shore) = (0.0, 0u32);
        for &v in m {
            for &u in graph.neighbours_of(v as usize).0 {
                if surface.lake[u as usize] != l as u32 {
                    rise += surface.elevation[u as usize] - lake.level_m;
                    shore += 1;
                }
            }
        }
        if rise < WALLS_M * f64::from(shore) {
            continue;
        }
        // The length: from the vertex farthest from the first one to the farthest from that.
        let farthest = |from: u32| {
            let d = graph.dirs[from as usize];
            m.iter()
                .map(|&v| ((graph.dirs[v as usize] - d).length(), v))
                .fold((0.0, from), |a, b| if b.0 > a.0 { b } else { a })
        };
        let area: f64 = m.iter().map(|&v| graph.area_m2[v as usize]).sum();
        let spacing_m = (area / m.len() as f64).sqrt();
        let length_m = farthest(farthest(m[0]).1).0 * graph.radius_m + spacing_m;
        if m.len() >= FINGER_VERTICES && area <= FINGER_SHARE * length_m * length_m {
            lake.kind = LakeType::Finger;
        } else if m.len() <= TARN_VERTICES {
            lake.kind = LakeType::Tarn;
        }
    }
}

/// The balance of one lake: what it passes on and, when it does not spill, the pools it leaves.
#[allow(clippy::too_many_arguments)]
fn solve(
    graph: &SphereGraph,
    h: &[f64],
    climate: &Climate<'_>,
    members: &[u32],
    lake: &Lake,
    drained: bool,
    water: &[f64],
    place: &mut [u32],
) -> (f64, Option<Vec<Pool>>) {
    let loss = |v: usize| climate.loss_m3_s(graph, v, lake.seepage_m);
    let playa_share = climate.params.atlas.playa_share;
    let inflow: f64 = members.iter().map(|&v| water[v as usize]).sum();
    let full_loss: f64 = members.iter().map(|&v| loss(v as usize)).sum();
    let floor = h[members[0] as usize];
    if drained {
        return (
            0.0,
            Some(vec![playa(graph, h, members, lake.seepage_m, 0.0)]),
        );
    }
    if members.len() < RESOLVED_VERTICES {
        if inflow > full_loss {
            return (inflow - full_loss, None);
        }
        let share = (inflow / full_loss).clamp(0.0, 1.0);
        if share < playa_share {
            return (
                0.0,
                Some(vec![playa(graph, h, members, lake.seepage_m, playa_share)]),
            );
        }
        let level = floor + (lake.level_m - floor) * share;
        let pool = Pool {
            lake: Lake {
                level_m: level.max(floor + MIN_DEPTH_M).min(lake.level_m),
                area_m2: lake.area_m2 * share,
                kind: LakeType::Terminal,
                ..*lake
            },
            vertices: members.to_vec(),
            closed: true,
        };
        return (0.0, Some(vec![pool]));
    }
    let basins = Basins::new(graph, h, &loss, members, lake.level_m, water, place);
    let root = basins.root();
    let whole = basins.nodes[root].merged || basins.nodes[root].children.is_none();
    if whole && basins.nodes[root].excess > 0.0 {
        return (basins.nodes[root].excess, None);
    }
    let pools = basins
        .pools()
        .into_iter()
        .map(|n| {
            let node = &basins.nodes[n];
            let vertices = basins.vertices_of(n);
            if node.excess > 0.0 {
                return Pool {
                    lake: Lake {
                        level_m: node.spill_m,
                        area_m2: node.area_m2,
                        kind: LakeType::FloodBasin,
                        ..*lake
                    },
                    vertices,
                    closed: false,
                };
            }
            let wet = vertices
                .iter()
                .take_while(|&&v| h[v as usize] < node.level_m)
                .count();
            if wet < LAKE_MIN_VERTICES || node.lake_area_m2 < playa_share * node.area_m2 {
                // On a level floor the water spreads into a film that dries out every year: the
                // flat reaches as far as it does.
                let spread = (node.lake_area_m2 / node.area_m2).max(playa_share);
                return playa(graph, h, &vertices, lake.seepage_m, spread);
            }
            Pool {
                lake: Lake {
                    level_m: node.level_m,
                    area_m2: node.lake_area_m2,
                    kind: LakeType::Terminal,
                    ..*lake
                },
                vertices: vertices[..wet].to_vec(),
                closed: true,
            }
        })
        .collect();
    (0.0, Some(pools))
}

/// The salt flat on the lowest `share` of a dry basin's `vertices` (sorted by height), at least
/// as many as a lake has, level with the highest of them: what the last lake left behind. Where
/// the flat ends on a level floor, a crater's, the heights do not say which part of it: the flat
/// is then a lobed patch around the floor's centre ([`floor_order`]).
fn playa(graph: &SphereGraph, h: &[f64], vertices: &[u32], seepage_m: f64, share: f64) -> Pool {
    let total: f64 = vertices.iter().map(|&v| graph.area_m2[v as usize]).sum();
    let take = |vertices: &[u32]| {
        let mut area = 0.0;
        let mut n = 0;
        while n < vertices.len() && (n < LAKE_MIN_VERTICES || area < share * total) {
            area += graph.area_m2[vertices[n] as usize];
            n += 1;
        }
        (n, area)
    };
    let (n, _) = take(vertices);
    let level_m = h[vertices[n - 1] as usize];
    let from = vertices.partition_point(|&v| h[v as usize] < level_m - LEVEL_FLOOR_M);
    let to = vertices.partition_point(|&v| h[v as usize] <= level_m + LEVEL_FLOOR_M);
    let mut vertices = vertices.to_vec();
    if to > n {
        floor_order(graph, &mut vertices[from..to]);
    }
    let (n, area) = take(&vertices);
    vertices.truncate(n);
    let level_m = vertices
        .iter()
        .map(|&v| h[v as usize])
        .fold(f64::MIN, f64::max);
    // The rest of the solve takes the first vertex for the bottom.
    vertices.sort_unstable_by(|&a, &b| h[a as usize].total_cmp(&h[b as usize]).then(a.cmp(&b)));
    Pool {
        lake: Lake {
            level_m,
            area_m2: area,
            kind: LakeType::Playa,
            seepage_m,
            frozen: false,
        },
        vertices,
        closed: true,
    }
}

/// Sorts the vertices of a level floor by their distance from its centre, the distance stretched
/// by a smooth noise a few times around the floor, so what is cut off it has a lobed outline.
fn floor_order(graph: &SphereGraph, floor: &mut [u32]) {
    let sum: DVec3 = floor.iter().map(|&v| graph.dirs[v as usize]).sum();
    let centre = sum.normalize_or(DVec3::Y);
    let extent = floor
        .iter()
        .map(|&v| (graph.dirs[v as usize] - centre).length())
        .fold(1.0e-9, f64::max);
    let mut keyed: Vec<(f64, u32)> = Vec::with_capacity(floor.len());
    for group in floor.chunks(LANES) {
        let dirs = std::array::from_fn(|l| graph.dirs[group[l.min(group.len() - 1)] as usize]);
        let noise = fbm4(LOBE_SEED, &dirs, LOBES / extent, 3);
        for (l, &v) in group.iter().enumerate() {
            keyed.push((
                (dirs[l] - centre).length() * (1.0 + LOBE_SHARE * noise[l]),
                v,
            ));
        }
    }
    keyed.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    for (slot, (_, v)) in floor.iter_mut().zip(keyed) {
        *slot = v;
    }
}

/// Writes the pools of the lakes that no longer spill (`closed`, by old lake id): new lake ids in
/// the order of the old ones, the dried ground, and its drainage towards the pools.
fn rebuild(
    graph: &SphereGraph,
    surface: &mut Surface,
    members: &[Vec<u32>],
    closed: Vec<Option<Vec<Pool>>>,
) {
    let mut lakes: Vec<Lake> = Vec::with_capacity(surface.lakes.len());
    let mut receiver = std::mem::take(&mut surface.network.receiver);
    let mut distance_m = std::mem::take(&mut surface.network.receiver_distance_m);
    let mut inside = vec![false; graph.len()];
    for (l, pools) in closed.into_iter().enumerate() {
        let Some(pools) = pools else {
            for &v in &members[l] {
                surface.lake[v as usize] = lakes.len() as u32;
            }
            lakes.push(surface.lakes[l]);
            continue;
        };
        for &v in &members[l] {
            surface.lake[v as usize] = NONE;
            inside[v as usize] = true;
        }
        let mut heap = RadixHeap::default();
        let mut pit: VecDeque<u32> = VecDeque::new();
        // The sinks in the order of their level, the queue's keys never falling.
        let mut sinks: Vec<(f64, u32)> = Vec::new();
        for pool in pools {
            let id = lakes.len() as u32;
            for &v in &pool.vertices {
                surface.lake[v as usize] = id;
                if pool.lake.kind == LakeType::Playa {
                    surface.elevation[v as usize] = pool.lake.level_m;
                }
            }
            if pool.closed {
                sinks.push((pool.lake.level_m, pool.vertices[0]));
            }
            lakes.push(pool.lake);
        }
        for &(level, v) in &sinks {
            let v = v as usize;
            surface.fill[v] = level;
            receiver[v] = NONE;
            distance_m[v] = 0.0;
            inside[v] = false;
            heap.push(order_key(level), v as u32);
        }
        // The priority flood of the ground inside the old shore, from the closed pools.
        let mut order: Vec<u32> = Vec::with_capacity(members[l].len());
        loop {
            let c = if let Some(c) = pit.pop_front() {
                c as usize
            } else if let Some((_, c)) = heap.pop() {
                c as usize
            } else {
                break;
            };
            order.push(c as u32);
            let above = surface.fill[c].next_up();
            for &u in graph.neighbours_of(c).0 {
                let u = u as usize;
                if !inside[u] {
                    continue;
                }
                inside[u] = false;
                let hu = surface.elevation[u];
                if hu <= above {
                    surface.fill[u] = above;
                    pit.push_back(u as u32);
                } else {
                    surface.fill[u] = hu;
                    heap.push(order_key(hu), u as u32);
                }
            }
        }
        debug_assert_eq!(order.len(), members[l].len(), "the old lake is connected");
        for &v in &members[l] {
            inside[v as usize] = true;
        }
        for &(_, v) in &sinks {
            inside[v as usize] = false;
        }
        for &v in &order {
            let v = v as usize;
            if !inside[v] {
                continue;
            }
            // Steepest descent on the new filled surface, which is lowest at the sinks.
            let (nbrs, lens) = graph.neighbours_of(v);
            let mut best = 0.0;
            for (&u, &len) in nbrs.iter().zip(lens) {
                let member = inside[u as usize] || sinks.iter().any(|s| s.1 == u);
                let slope = (surface.fill[v] - surface.fill[u as usize]) / f64::from(len);
                if member && slope > best {
                    best = slope;
                    receiver[v] = u;
                    distance_m[v] = f64::from(len);
                }
            }
            debug_assert!(best > 0.0);
            // Pits too small for a lake are dry land, as in `drainage::lakes`.
            if surface.lake[v] == NONE && surface.fill[v] > surface.elevation[v] {
                surface.elevation[v] = surface.fill[v];
            }
        }
        for &v in &members[l] {
            inside[v as usize] = false;
        }
    }
    surface.lakes = lakes;
    surface.network = assemble(graph, receiver, distance_m, &surface.sea);
}

#[cfg(test)]
mod tests {
    use super::super::drainage::drain;
    use super::super::hydrology;
    use super::super::rivers;
    use super::*;

    fn planet(edit: impl Fn(&mut vx_core::AtlasParams)) -> PlanetParams {
        let mut p = PlanetParams::default();
        p.atlas.cells_per_face = 64;
        edit(&mut p.atlas);
        p
    }

    /// An island with a basin of two pits, the second `saddle_m` under its own rim: heights by
    /// the angle from the centres.
    fn two_pits(graph: &SphereGraph) -> Vec<f64> {
        let at = |x: f64, z: f64| glam::DVec3::new(x, 1.0, z).normalize();
        let pits = [(at(-0.16, 0.0), 0.0), (at(0.16, 0.0), 40.0)];
        graph
            .dirs
            .iter()
            .map(|&d| {
                let island = 900.0 - 1400.0 * (d - glam::DVec3::Y).length();
                let bowl = |(c, floor): (glam::DVec3, f64)| {
                    let r = (d - c).length() / 0.2;
                    if r < 1.0 {
                        100.0 + floor + 400.0 * r * r
                    } else {
                        f64::MAX
                    }
                };
                island
                    .max(-500.0)
                    .min(bowl(pits[0]).min(bowl(pits[1])).max(island - 1e9))
            })
            .collect()
    }

    /// The balanced island under `rain_m` a year at 25 degrees.
    fn island(rain_m: f32) -> (SphereGraph, Surface, PlanetParams, Vec<f32>, Vec<f32>) {
        let p = planet(|_| ());
        let graph = SphereGraph::new(64, p.radius_m(), 3, 3);
        let mut s = drain(&graph, two_pits(&graph), 3);
        assert_eq!(s.lakes.len(), 1, "one basin up to the spill");
        let rain = vec![rain_m; graph.len()];
        let warmth = vec![25.0; graph.len()];
        let climate = Climate {
            precipitation_m: &rain,
            temperature_c: &warmth,
            params: &p,
        };
        balance(&graph, &mut s, &climate, &[]);
        (graph, s, p, rain, warmth)
    }

    /// Fill, spill and merge: a wet basin of two pits is one lake with an outlet, a drier one two
    /// lakes or one without, a desert leaves salt flats; the water's area grows with the rain and
    /// the lakes' losses are what reaches them.
    #[test]
    fn a_basin_of_two_pits_fills_spills_and_merges() {
        let mut last_area = 0.0;
        let mut seen = Vec::new();
        for rain_m in [0.02, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.2, 1.6, 3.0] {
            let (graph, s, p, rain, warmth) = island(rain_m);
            let water: f64 = s
                .lakes
                .iter()
                .filter(|l| l.kind != LakeType::Playa)
                .map(|l| l.area_m2)
                .sum();
            assert!(water >= last_area * 0.999, "{rain_m}: {water} {last_area}");
            last_area = water;
            seen.push((s.lakes.len(), s.lakes[0].kind));
            for (v, &l) in s.lake.iter().enumerate() {
                if s.sea[v] {
                    continue;
                }
                let mut x = v;
                while s.network.receiver[x] != NONE {
                    let r = s.network.receiver[x] as usize;
                    assert!(s.fill[r] < s.fill[x] || s.sea[r]);
                    x = r;
                }
                // Dry land ends in the sea or in a lake that holds its water.
                assert!(s.sea[x] || s.lakes[s.lake[x] as usize].kind != LakeType::FloodBasin);
                if l != NONE && s.lakes[l as usize].kind != LakeType::Playa {
                    assert!(s.elevation[v] <= s.lakes[l as usize].level_m);
                }
            }
            let h = hydrology::compute(&hydrology::Inputs {
                graph: &graph,
                surface: &s,
                precipitation_m: &rain,
                temperature_c: &warmth,
                threshold_m2: rivers::threshold_m2(&graph, &p),
                params: &p,
            });
            let climate = Climate {
                precipitation_m: &rain,
                temperature_c: &warmth,
                params: &p,
            };
            let loss_per_m2 = climate.loss_m3_s(&graph, 0, 0.0) / graph.area_m2[0];
            for (lake, record) in s.lakes.iter().zip(&h.lakes) {
                assert_eq!(
                    record.outlet_vertex == NONE,
                    lake.kind != LakeType::FloodBasin
                );
                if lake.kind == LakeType::Terminal {
                    let lost = lake.area_m2 * loss_per_m2;
                    let inflow = f64::from(record.inflow_m3_s);
                    assert!(
                        (inflow / lost - 1.0).abs() < 0.05,
                        "{rain_m}: {inflow} {lost}"
                    );
                }
            }
        }
        println!("{seen:?}");
        assert_eq!(seen[0], (2, LakeType::Playa));
        assert_eq!(*seen.last().unwrap(), (1, LakeType::FloodBasin));
        assert!(seen.contains(&(2, LakeType::Terminal)));
        assert!(seen.contains(&(1, LakeType::Terminal)));
    }

    /// On a crater's level floor the heights do not order the vertices: a dry floor's salt flat is
    /// one patch around the centre, not a slice cut by the vertex index, and no water level ends
    /// inside the level part.
    #[test]
    fn a_level_floor_is_not_cut_by_the_vertex_index() {
        let p = planet(|a| a.cells_per_face = 128);
        let graph = SphereGraph::new(128, p.radius_m(), 3, 3);
        let centre = DVec3::new(0.3, 1.0, 0.2).normalize();
        let floor_m = 100.0;
        let mut kinds = Vec::new();
        for rain_m in [0.005, 0.05, 0.2, 0.5, 0.7, 0.9, 1.1, 1.3] {
            let h: Vec<f64> = graph
                .dirs
                .iter()
                .map(|&d| {
                    let r = (d - centre).length() / 0.15;
                    if r < 1.0 {
                        floor_m
                    } else if r < 1.4 {
                        floor_m + 2000.0 * (r - 1.0)
                    } else {
                        (900.0 - 1400.0 * (d - centre).length()).max(-500.0)
                    }
                })
                .collect();
            let mut s = drain(&graph, h, 3);
            let rain = vec![rain_m; graph.len()];
            let warmth = vec![25.0; graph.len()];
            let climate = Climate {
                precipitation_m: &rain,
                temperature_c: &warmth,
                params: &p,
            };
            balance(&graph, &mut s, &climate, &[]);
            assert_eq!(s.lakes.len(), 1, "{rain_m}");
            kinds.push(s.lakes[0].kind);
            let on: Vec<DVec3> = (0..graph.len())
                .filter(|&v| s.lake[v] == 0)
                .map(|v| graph.dirs[v])
                .collect();
            let whole = (0..graph.len())
                .filter(|&v| (graph.dirs[v] - centre).length() < 0.15)
                .count();
            if s.lakes[0].kind == LakeType::Playa {
                assert!(on.len() <= whole + 1);
                let mean: DVec3 = on.iter().sum::<DVec3>() / on.len() as f64;
                let off = (mean.normalize() - centre).length() / 0.15;
                assert!(off < 0.2, "{rain_m}: the flat lies {off} off the centre");
            } else {
                assert!(on.len() >= whole, "{rain_m}: {} of {whole}", on.len());
            }
        }
        assert_eq!(kinds[0], LakeType::Playa);
        assert!(kinds.contains(&LakeType::Terminal), "{kinds:?}");
    }

    /// The same small basin between walls: a tarn in the cold, a flood basin in the warmth or
    /// between low banks, a finger lake when it is long.
    #[test]
    fn the_setting_names_the_lake() {
        let p = planet(|_| ());
        let graph = SphereGraph::new(64, p.radius_m(), 3, 3);
        let kind = |length: f64, walls_m: f64, warmth_c: f32| {
            let h: Vec<f64> = graph
                .dirs
                .iter()
                .map(|&d| {
                    let island = 900.0 - 1400.0 * (d - glam::DVec3::Y).length();
                    let (x, z) = (d.x / length, d.z / 0.03);
                    let r = (x * x + z * z).sqrt();
                    let rise = if r < 1.0 {
                        0.0
                    } else if d.x > 0.0 && d.z.abs() < 0.02 {
                        // The way out.
                        40.0
                    } else {
                        walls_m * (r - 1.0).min(1.0)
                    };
                    if d.y > 0.0 && r < 3.0 {
                        250.0 + rise
                    } else {
                        island.clamp(-500.0, 200.0)
                    }
                })
                .collect();
            let mut s = drain(&graph, h, 3);
            assert_eq!(s.lakes.len(), 1);
            let rain = vec![3.0; graph.len()];
            let warmth = vec![warmth_c; graph.len()];
            let climate = Climate {
                precipitation_m: &rain,
                temperature_c: &warmth,
                params: &p,
            };
            balance(&graph, &mut s, &climate, &[]);
            s.lakes[0].kind
        };
        assert_eq!(kind(0.2, 1500.0, 0.0), LakeType::Finger);
        assert_eq!(kind(0.02, 1500.0, 0.0), LakeType::Tarn);
        assert_eq!(kind(0.2, 1500.0, 15.0), LakeType::FloodBasin);
        assert_eq!(kind(0.2, 50.0, 0.0), LakeType::FloodBasin);
    }

    /// The parameters at both ends of their ranges: no evaporation fills every basin, much of it
    /// and little runoff leave less water, and the salt flats follow their share.
    #[test]
    fn the_parameters_hold_at_both_ends() {
        let area = |edit: &dyn Fn(&mut vx_core::AtlasParams)| {
            let p = planet(edit);
            let graph = SphereGraph::new(64, p.radius_m(), 3, 3);
            let mut s = drain(&graph, two_pits(&graph), 3);
            let full = s.lakes[0].area_m2;
            let rain = vec![0.5; graph.len()];
            let warmth = vec![25.0; graph.len()];
            let climate = Climate {
                precipitation_m: &rain,
                temperature_c: &warmth,
                params: &p,
            };
            balance(&graph, &mut s, &climate, &[]);
            let of = |playa: bool| -> f64 {
                s.lakes
                    .iter()
                    .filter(|l| (l.kind == LakeType::Playa) == playa)
                    .map(|l| l.area_m2)
                    .sum()
            };
            (of(false) / full, of(true) / full)
        };
        use vx_core::AtlasParams as A;
        let default = area(&|_| ());
        assert!((0.05..1.0).contains(&default.0), "{default:?}");
        let e = A::LAKE_EVAPORATION_RANGE;
        assert!(area(&|a| a.lake_evaporation = *e.start()).0 > 0.999);
        assert!(area(&|a| a.lake_evaporation = *e.end()).0 < default.0);
        let r = A::LAKE_RUNOFF_SHARE_RANGE;
        let least = area(&|a| a.lake_runoff_share = *r.start());
        let most = area(&|a| a.lake_runoff_share = *r.end());
        assert!(
            least.0 < default.0 && default.0 < most.0,
            "{least:?} {most:?}"
        );
        let s = A::PLAYA_SHARE_RANGE;
        assert_eq!(area(&|a| a.playa_share = *s.start()).1, 0.0);
        let wide = area(&|a| {
            a.playa_share = *s.end();
            a.lake_evaporation = 5.0;
        });
        assert!(wide.1 > 0.4, "{wide:?}");
    }
}
