//! Stream power erosion with tectonic uplift (D31): the implicit scheme of Braun and Willett 2013
//! ("A very efficient O(n), implicit and parallel method to solve the stream power equation
//! governing fluvial incision and landscape evolution", Geomorphology 180) with the uplift
//! coupling of Cordonnier, Braun, Cani, Benes, Galin, Peytavie and Guerin 2016 ("Large scale
//! terrain generation from tectonic uplift and fluvial erosion", Computer Graphics Forum 35),
//! `n = 1`, `m = 0.5`, plus a small explicit hillslope diffusion.
//!
//! Vertices at or under the sea level are the base level (an outlet at 0 that neither erodes nor
//! diffuses, though the uplift still raises it, so arcs and hotspots grow islands). Every few steps
//! the land is filled with the Priority-Flood+epsilon of Barnes, Lehman and Mulla 2014
//! ("Priority-Flood: an optimal depression filling and watershed labeling algorithm for digital
//! elevation models", Computers and Geosciences 62), the receivers are the steepest descent on the
//! filled surface (so a depression drains over its spill point and every land vertex reaches the
//! sea), the stack is built from the outlets in increasing index order and the drainage areas are
//! accumulated along it. A vertex whose receiver stands above it (in a depression, or after the
//! network has aged between fills) moves towards it by the same implicit formula, which is
//! deposition: depressions fill with sediment over the erosion time as in Cordonnier et al., so
//! the lakes of the final surface are the recent ones (rifts, glacial scour; see `drainage`).
//! All loops run in vertex or stack order; the receivers, the sea uplift and the diffusion are
//! parallel over fixed index ranges (rule 2).

use std::collections::VecDeque;

use super::graph::{NONE, RadixHeap, SphereGraph, order_key, par_chunks};
use super::plates::CrustFields;
use super::{AtlasProgress, AtlasStage};

/// The erosion time in time units: the reference uplift rate raises `relief_m` over it.
const EROSION_TIME: f64 = 1.0;
/// Erodibility at `erosion_strength` 0.5 and hardness 0.5: hillslopes (where the square root of the
/// drainage area over the receiver distance is about 1) respond in a twentieth of the erosion time,
/// so the default step count reaches equilibrium.
const ERODIBILITY: f64 = 20.0;
/// Steps between fills and network updates.
pub(crate) const FILL_EVERY: u32 = 4;
/// Hillslope diffusion over the whole erosion time, in relaxations towards the neighbour mean; the
/// per step share is capped for stability.
const DIFFUSION_TOTAL: f64 = 3.0;
const DIFFUSION_STEP_MAX: f64 = 0.5;

/// The drainage network of a surface.
pub(crate) struct Network {
    /// Receiver per vertex (`NONE` on the sea and at the bottom of a lake without an outlet).
    pub(crate) receiver: Vec<u32>,
    pub(crate) receiver_distance_m: Vec<f64>,
    /// Land vertices, every receiver before its donors, basins in increasing outlet order.
    pub(crate) stack: Vec<u32>,
    /// Drainage area per vertex in square metres; a sea vertex holds its own area plus the area
    /// of the land draining into it.
    pub(crate) area_m2: Vec<f64>,
    /// Donor lists (CSR by receiver, donors in increasing index order).
    pub(crate) donor_offsets: Vec<u32>,
    pub(crate) donors: Vec<u32>,
}

impl Network {
    pub(crate) fn donors_of(&self, v: usize) -> &[u32] {
        &self.donors[self.donor_offsets[v] as usize..self.donor_offsets[v + 1] as usize]
    }
}

/// Priority-Flood+epsilon from the sea: the filled surface, at least the elevation, with every
/// land vertex strictly above the neighbour it was reached from, the sea at 0.
pub(crate) fn priority_flood(graph: &SphereGraph, h: &[f64], sea: &[bool]) -> Vec<f64> {
    let count = graph.len();
    let mut fill = vec![0.0f64; count];
    let mut closed = sea.to_vec();
    let mut heap = RadixHeap::default();
    let mut pit: VecDeque<u32> = VecDeque::new();
    for v in 0..count {
        if sea[v] {
            let (nbrs, _) = graph.neighbours_of(v);
            if nbrs.iter().any(|&u| !sea[u as usize]) {
                heap.push(order_key(0.0), v as u32);
            }
        }
    }
    if heap.is_empty() {
        // No sea (or no land): the lowest vertex is the outlet.
        let lowest = (0..count)
            .min_by(|&a, &b| h[a].total_cmp(&h[b]).then(a.cmp(&b)))
            .unwrap_or(0);
        if !closed[lowest] {
            closed[lowest] = true;
            fill[lowest] = h[lowest];
            heap.push(order_key(h[lowest]), lowest as u32);
        }
    }
    loop {
        let c = if let Some(c) = pit.pop_front() {
            c as usize
        } else if let Some((_, c)) = heap.pop() {
            c as usize
        } else {
            break;
        };
        let above = fill[c].next_up();
        let (nbrs, _) = graph.neighbours_of(c);
        for &u in nbrs {
            let u = u as usize;
            if closed[u] {
                continue;
            }
            closed[u] = true;
            if h[u] <= above {
                fill[u] = above;
                pit.push_back(u as u32);
            } else {
                fill[u] = h[u];
                heap.push(order_key(h[u]), u as u32);
            }
        }
    }
    fill
}

/// Receivers by steepest descent on the filled surface (the sea counts as 0) and the stack, areas
/// and donor lists of the network.
pub(crate) fn network(graph: &SphereGraph, fill: &[f64], sea: &[bool], threads: usize) -> Network {
    let count = graph.len();
    let mut routes = vec![(NONE, 0.0f64); count];
    par_chunks(threads, &mut routes, 1, |start, out| {
        for (o, slot) in out.iter_mut().enumerate() {
            let v = start + o;
            if sea[v] {
                continue;
            }
            let hv = fill[v];
            let (nbrs, lens) = graph.neighbours_of(v);
            let mut best = NONE;
            let mut best_slope = 0.0;
            let mut best_len = 0.0;
            let mut lowest = NONE;
            let mut lowest_h = f64::INFINITY;
            let mut lowest_len = 0.0;
            for (&u, &len) in nbrs.iter().zip(lens) {
                let hu = if sea[u as usize] {
                    0.0
                } else {
                    fill[u as usize]
                };
                let len = f64::from(len);
                if hu < hv {
                    let slope = (hv - hu) / len;
                    if slope > best_slope {
                        best_slope = slope;
                        best = u;
                        best_len = len;
                    }
                }
                if hu < lowest_h {
                    lowest_h = hu;
                    lowest = u;
                    lowest_len = len;
                }
            }
            *slot = if best != NONE {
                (best, best_len)
            } else {
                // Only an outlet of a sea free planet has no lower neighbour; it drains nowhere.
                debug_assert!(lowest != NONE);
                (NONE, lowest_len)
            };
        }
    });
    let receiver: Vec<u32> = routes.iter().map(|r| r.0).collect();
    let receiver_distance_m: Vec<f64> = routes.iter().map(|r| r.1).collect();
    assemble(graph, receiver, receiver_distance_m, sea)
}

/// The stack, areas and donor lists of a receiver graph without cycles. A land vertex without a
/// receiver (the bottom of a lake without an outlet, D56) is an outlet like the sea.
pub(crate) fn assemble(
    graph: &SphereGraph,
    receiver: Vec<u32>,
    receiver_distance_m: Vec<f64>,
    sea: &[bool],
) -> Network {
    let count = graph.len();
    let mut donor_offsets = vec![0u32; count + 1];
    for v in 0..count {
        if receiver[v] != NONE {
            donor_offsets[receiver[v] as usize + 1] += 1;
        }
    }
    for v in 0..count {
        donor_offsets[v + 1] += donor_offsets[v];
    }
    let mut cursor = donor_offsets.clone();
    let mut donors = vec![0u32; donor_offsets[count] as usize];
    for (v, &r) in receiver.iter().enumerate() {
        if r != NONE {
            donors[cursor[r as usize] as usize] = v as u32;
            cursor[r as usize] += 1;
        }
    }

    let mut stack: Vec<u32> = Vec::with_capacity(donors.len());
    let mut work: Vec<u32> = Vec::new();
    for o in 0..count {
        // Outlets: the sea, or a land vertex with nowhere to drain (a planet without sea, the
        // bottom of a closed lake).
        if receiver[o] != NONE {
            continue;
        }
        if !sea[o] {
            stack.push(o as u32);
        }
        let ds = &donors[donor_offsets[o] as usize..donor_offsets[o + 1] as usize];
        work.extend(ds.iter().rev());
        while let Some(x) = work.pop() {
            stack.push(x);
            let x = x as usize;
            let ds = &donors[donor_offsets[x] as usize..donor_offsets[x + 1] as usize];
            work.extend(ds.iter().rev());
        }
    }

    let mut area_m2 = graph.area_m2.clone();
    for &v in stack.iter().rev() {
        let r = receiver[v as usize];
        if r != NONE {
            area_m2[r as usize] += area_m2[v as usize];
        }
    }
    Network {
        receiver,
        receiver_distance_m,
        stack,
        area_m2,
        donor_offsets,
        donors,
    }
}

/// Drainage area weighted by `w` per vertex: the area of each land vertex times its weight,
/// accumulated down the receivers.
fn accumulate_areas(net: &Network, graph: &SphereGraph, w: &[f64], sea: &[bool]) -> Vec<f64> {
    let mut area: Vec<f64> = (0..graph.len())
        .map(|v| {
            if sea[v] {
                graph.area_m2[v]
            } else {
                graph.area_m2[v] * w[v]
            }
        })
        .collect();
    for &v in net.stack.iter().rev() {
        let r = net.receiver[v as usize];
        if r != NONE {
            area[r as usize] += area[v as usize];
        }
    }
    area
}

/// Parameters of one solve.
pub(crate) struct ErosionSettings {
    pub(crate) steps: u32,
    pub(crate) strength: f64,
    /// Metres the reference uplift rate raises over the erosion time.
    pub(crate) relief_m: f64,
    /// Factor on every uplift rate, the planet's `tectonic_activity` (D69); 1 leaves the solve
    /// unchanged bit for bit.
    pub(crate) uplift_scale: f64,
    /// Share of the erodibility that follows the precipitation (`precipitation_erosion`).
    pub(crate) precipitation_share: f64,
}

/// Rain per vertex (any positive unit) from the current elevation, asked for at fixed points of
/// the solve once the relief has formed.
pub(crate) type RainFn<'a> = &'a mut dyn FnMut(&[f64]) -> Vec<f64>;

/// Runs the solve on `h` (metres, the sea at or under 0) with the uplift rates (land and sea, in
/// shares of the reference rate) and the hardness of `fields`.
pub(crate) fn erode(
    graph: &SphereGraph,
    h: &mut [f64],
    fields: &CrustFields,
    settings: &ErosionSettings,
    threads: usize,
    progress: &AtlasProgress,
    mut rain: Option<RainFn<'_>>,
) {
    let count = graph.len();
    let per_time = |u: &[f64]| -> Vec<f64> {
        u.iter()
            .map(|u| u.max(0.0) * settings.relief_m * settings.uplift_scale / EROSION_TIME)
            .collect()
    };
    let rate = per_time(&fields.uplift);
    let sea_rate = per_time(&fields.sea_uplift);
    if settings.steps == 0 {
        for (v, hv) in h.iter_mut().enumerate() {
            *hv += if *hv <= 0.0 { sea_rate[v] } else { rate[v] } * EROSION_TIME;
        }
        return;
    }
    let dt = EROSION_TIME / f64::from(settings.steps);
    let erodibility: Vec<f64> = fields
        .hardness
        .iter()
        .map(|&hd| ERODIBILITY * 2.0 * settings.strength * (1.5 - hd.clamp(0.0, 1.0)))
        .collect();
    let diffusion = (DIFFUSION_TOTAL / f64::from(settings.steps)).min(DIFFUSION_STEP_MAX);
    let spacing2 = graph.spacing_m * graph.spacing_m;

    let mut sea = vec![false; count];
    let mut factor = vec![0.0f64; count];
    let mut net: Option<Network> = None;
    // The stream power runs on the precipitation weighted drainage area `sum w A` with
    // `w = (1 - s) + s P / mean P` (Braun and Willett 2013, `K P^m A^m` with `m = 0.5`), so a
    // big river leaving a wet range keeps incising in a desert. The rain is refreshed at a
    // quarter, a half and three quarters of the solve, when the ranges that shape it exist; before
    // the first refresh and at `s = 0` every weight is exactly 1 and the solve is the uniform rain
    // one bit for bit.
    let share = settings.precipitation_share.clamp(0.0, 1.0);
    let refresh_at: Vec<u32> = [1, 2, 3]
        .map(|q| settings.steps * q / 4 / FILL_EVERY * FILL_EVERY)
        .to_vec();
    let mut weight: Option<Vec<f64>> = None;
    let mut next = vec![0.0f64; count];
    for step in 0..settings.steps {
        if step % FILL_EVERY == 0 {
            for (s, &hv) in sea.iter_mut().zip(h.iter()) {
                *s = hv <= 0.0;
            }
            let fill = priority_flood(graph, h, &sea);
            let n = network(graph, &fill, &sea, threads);
            if let (true, Some(rain)) = (
                share > 0.0 && step > 0 && refresh_at.contains(&step),
                rain.as_mut(),
            ) {
                {
                    let p = rain(h);
                    let (mut sum, mut land) = (0.0f64, 0usize);
                    for (v, &x) in p.iter().enumerate() {
                        if !sea[v] {
                            sum += x;
                            land += 1;
                        }
                    }
                    let mean = sum / land.max(1) as f64;
                    weight = (mean > 0.0).then(|| {
                        p.iter()
                            .map(|&x| (1.0 - share) + share * x / mean)
                            .collect()
                    });
                }
            }
            let weighted = weight
                .as_ref()
                .map(|w| accumulate_areas(&n, graph, w, &sea));
            let area = weighted.as_deref().unwrap_or(&n.area_m2);
            par_chunks(threads, &mut factor, 1, |start, out| {
                for (o, f) in out.iter_mut().enumerate() {
                    let v = start + o;
                    *f = if n.receiver[v] == NONE || sea[v] {
                        0.0
                    } else {
                        erodibility[v] * dt * area[v].sqrt() / n.receiver_distance_m[v]
                    };
                }
            });
            net = Some(n);
        }
        let n = net
            .as_ref()
            .expect("the network is built on the first step");

        // Implicit update, receivers first (Braun and Willett 2013, equation 18 with n = 1).
        for &v in &n.stack {
            let v = v as usize;
            let raised = h[v] + rate[v] * dt;
            let r = n.receiver[v];
            if r == NONE {
                h[v] = raised;
                continue;
            }
            let r = r as usize;
            let hr = if sea[r] { 0.0 } else { h[r] };
            h[v] = (raised + factor[v] * hr) / (1.0 + factor[v]);
        }

        // The sea rises with its uplift; the land relaxes towards its neighbours (the sea counts
        // as the base level 0).
        let current: &[f64] = h;
        par_chunks(threads, &mut next, 1, |start, out| {
            for (o, slot) in out.iter_mut().enumerate() {
                let v = start + o;
                if sea[v] {
                    *slot = current[v] + sea_rate[v] * dt;
                    continue;
                }
                let (nbrs, lens) = graph.neighbours_of(v);
                let mut sum = 0.0;
                let mut weights = 0.0;
                for (&u, &len) in nbrs.iter().zip(lens) {
                    let len = f64::from(len);
                    let w = spacing2 / (len * len);
                    sum += w * current[u as usize].max(0.0);
                    weights += w;
                }
                *slot = current[v] + diffusion * (sum / weights - current[v]);
            }
        });
        h.copy_from_slice(&next);
        progress.set(
            AtlasStage::Erosion,
            ((u64::from(step + 1) * 100) / u64::from(settings.steps)) as u8,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;

    /// A cone around one pole with a sea around it: every land vertex drains to the sea and the
    /// areas add up.
    #[test]
    fn flood_routes_every_land_vertex_to_the_sea_and_areas_add_up() {
        let g = SphereGraph::new(32, 100_000.0, 1, 2);
        let pole = DVec3::Y;
        // A bumpy dome with pits from a hash, so the fill has depressions to route.
        let h: Vec<f64> = (0..g.len())
            .map(|v| {
                let up = g.dirs[v].dot(pole);
                let noise = (crate::seed::splitmix64(v as u64) & 0xff) as f64;
                1000.0 * (up - 0.3) + noise
            })
            .collect();
        let sea: Vec<bool> = h.iter().map(|&x| x <= 0.0).collect();
        let fill = priority_flood(&g, &h, &sea);
        let land = sea.iter().filter(|s| !**s).count();
        assert!(land > 100);
        for v in 0..g.len() {
            if !sea[v] {
                assert!(fill[v] >= h[v]);
            }
        }
        let n = network(&g, &fill, &sea, 3);
        assert_eq!(n.stack.len(), land, "every land vertex is on the stack");
        for &v in &n.stack {
            let mut x = v as usize;
            let mut steps = 0;
            while !sea[x] {
                x = n.receiver[x] as usize;
                steps += 1;
                assert!(steps <= land, "a receiver cycle");
            }
        }
        let land_area: f64 = (0..g.len())
            .filter(|&v| !sea[v])
            .map(|v| g.area_m2[v])
            .sum();
        let drained: f64 = (0..g.len())
            .filter(|&v| sea[v])
            .map(|v| n.area_m2[v] - g.area_m2[v])
            .sum();
        assert!(
            (drained - land_area).abs() < 1e-6 * land_area,
            "{drained} vs {land_area}"
        );
    }
}
