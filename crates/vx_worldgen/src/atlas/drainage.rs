//! The final surface (D31): the sea level at the `ocean_fraction` quantile, the land scaled to
//! `relief_m` and the sea floor to a mean depth of `ocean_depth_m`, lakes from the fill level, the
//! drainage network on the filled surface and the roughness channel.

use vx_core::PlanetParams;

use super::erosion::{Network, network, priority_flood};
use super::graph::{NONE, SphereGraph, par_chunks};
use super::lakes::Lake;
use super::plates::{fbm4, for_lanes};
use crate::hydro::LakeType;
use crate::seed::derive_seed;
use crate::simplex::LANES;

/// A depression is a lake where its fill level stands at least this far over the floor.
pub(crate) const LAKE_MIN_DEPTH_M: f64 = 1.0;
/// Lakes of fewer vertices are filled in (single cell pits are artefacts of the grid).
pub(crate) const LAKE_MIN_VERTICES: usize = 2;
const STREAM_SCOUR: u64 = 0x47;
/// Depth of the glacial scour pits as a share of `relief_m`, the band of land elevations they
/// cut into (a share of `relief_m`) and their base frequency per cell of the face edge.
const SCOUR_RELIEF: f64 = 0.012;
const SCOUR_BAND: f64 = 0.4;
const SCOUR_FREQUENCY_PER_CELL: f64 = 0.12;

pub(crate) struct Surface {
    /// Metres relative to the sea level; the sea at or under 0.
    pub(crate) elevation: Vec<f64>,
    pub(crate) sea: Vec<bool>,
    /// The filled surface: at least the elevation, every land vertex above its receiver.
    pub(crate) fill: Vec<f64>,
    /// Lake id per vertex, `NONE` off lakes.
    pub(crate) lake: Vec<u32>,
    /// The lakes by id: full to the spill until the water balance (`lakes::balance`, D56).
    pub(crate) lakes: Vec<Lake>,
    pub(crate) network: Network,
}

/// The value at or under which `round(fraction * len)` (at least one) of `values` lie.
pub(crate) fn quantile_level(values: &[f64], fraction: f64) -> f64 {
    let n = values.len();
    let count = ((fraction * n as f64).round() as usize).clamp(1, n);
    let mut sorted = values.to_vec();
    let (_, nth, _) = sorted.select_nth_unstable_by(count - 1, f64::total_cmp);
    *nth
}

#[cfg(test)]
pub(crate) fn finalise(
    graph: &SphereGraph,
    h: Vec<f64>,
    params: &PlanetParams,
    seed: u64,
    threads: usize,
) -> Surface {
    let h = shape(graph, h, params, seed, threads);
    drain(graph, h, threads)
}

/// The first half of [`finalise`]: the sea level, the land scaled to `relief_m`, the scour pits
/// and the sea floor depth, in final metres. The pre hydrology landmarks (D68) are written
/// between the two halves.
pub(crate) fn shape(
    graph: &SphereGraph,
    mut h: Vec<f64>,
    params: &PlanetParams,
    seed: u64,
    threads: usize,
) -> Vec<f64> {
    let atlas = &params.atlas;

    let sea_level = quantile_level(&h, atlas.ocean_fraction);
    for x in &mut h {
        *x -= sea_level;
    }
    let max_land = h.iter().copied().fold(0.0f64, f64::max);
    if max_land > 0.0 {
        let s = atlas.relief_m / max_land;
        for x in h.iter_mut().filter(|x| **x > 0.0) {
            *x *= s;
        }
    }
    scour(graph, &mut h, params, seed, threads);
    let sea: Vec<bool> = h.iter().map(|&x| x <= 0.0).collect();
    let (depth_sum, sea_count) = h
        .iter()
        .zip(&sea)
        .filter(|(_, s)| **s)
        .fold((0.0f64, 0usize), |(d, c), (x, _)| (d - x, c + 1));
    if sea_count > 0 && depth_sum > 0.0 {
        let s = (atlas.ocean_depth_m * sea_count as f64 / depth_sum).clamp(0.25, 4.0);
        for x in h.iter_mut().filter(|x| **x <= 0.0) {
            *x *= s;
        }
    }
    h
}

/// The second half of [`finalise`]: the filled surface, the lakes at their spill and the drainage
/// network.
pub(crate) fn drain(graph: &SphereGraph, mut h: Vec<f64>, threads: usize) -> Surface {
    let sea: Vec<bool> = h.iter().map(|&x| x <= 0.0).collect();
    let fill = priority_flood(graph, &h, &sea);
    let (lake, lakes) = lakes(graph, &mut h, &fill, &sea);
    let network = network(graph, &fill, &sea, threads);
    Surface {
        elevation: h,
        sea,
        fill,
        lake,
        lakes,
        network,
    }
}

/// Glacial scour: shallow pits in cold lowland (by latitude, poleward of about 50 degrees), so
/// the high latitudes hold lake districts. Land stays above the sea level, so the land fraction
/// is unchanged.
fn scour(graph: &SphereGraph, h: &mut [f64], params: &PlanetParams, seed: u64, threads: usize) {
    let relief = params.atlas.relief_m;
    let depth = SCOUR_RELIEF * relief;
    let noise_seed = derive_seed(seed, STREAM_SCOUR);
    let frequency = SCOUR_FREQUENCY_PER_CELL * f64::from(graph.cells);
    let mut cut = vec![0.0f64; h.len()];
    par_chunks(threads, &mut cut, LANES, |start, out| {
        for_lanes(&graph.dirs, start, out.len(), |k, lanes| {
            let n = fbm4(noise_seed, lanes, frequency, 2);
            for l in 0..LANES {
                if k + l >= out.len() {
                    break;
                }
                let lat = smoothstep(0.75, 0.9, lanes[l].y.abs());
                out[k + l] = depth * lat * n[l].max(0.0);
            }
        });
    });
    for (x, c) in h.iter_mut().zip(cut) {
        if *x > 0.0 && *x < SCOUR_BAND * relief {
            *x = (*x - c).max(0.5 * *x);
        }
    }
}

/// Labels the lakes (connected vertices whose fill stands `LAKE_MIN_DEPTH_M` over the floor, at
/// least `LAKE_MIN_VERTICES` of them) in increasing index order and fills every other depression
/// to its fill level, so it is dry land.
fn lakes(graph: &SphereGraph, h: &mut [f64], fill: &[f64], sea: &[bool]) -> (Vec<u32>, Vec<Lake>) {
    let count = graph.len();
    let wet: Vec<bool> = (0..count)
        .map(|v| !sea[v] && fill[v] - h[v] >= LAKE_MIN_DEPTH_M)
        .collect();
    let mut lake = vec![NONE; count];
    let mut lakes: Vec<Lake> = Vec::new();
    let mut members: Vec<u32> = Vec::new();
    let mut work: Vec<u32> = Vec::new();
    let mut seen = vec![false; count];
    for v in 0..count {
        if !wet[v] || seen[v] {
            continue;
        }
        members.clear();
        seen[v] = true;
        work.push(v as u32);
        while let Some(x) = work.pop() {
            members.push(x);
            for &u in graph.neighbours_of(x as usize).0 {
                if wet[u as usize] && !seen[u as usize] {
                    seen[u as usize] = true;
                    work.push(u);
                }
            }
        }
        if members.len() >= LAKE_MIN_VERTICES {
            let id = lakes.len() as u32;
            let mut level = f64::MIN;
            let mut area = 0.0;
            for &m in &members {
                lake[m as usize] = id;
                level = level.max(fill[m as usize]);
                area += graph.area_m2[m as usize];
            }
            lakes.push(Lake {
                level_m: level,
                area_m2: area,
                kind: LakeType::FloodBasin,
                seepage_m: 0.0,
                frozen: false,
            });
        }
    }
    for v in 0..count {
        if !sea[v] && lake[v] == NONE && fill[v] > h[v] {
            h[v] = fill[v];
        }
    }
    (lake, lakes)
}

#[inline(always)]
fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Roughness from 0 (plains) to 1 (mountains): the local slope against the 95th percentile of the
/// land slopes, the elevation band and the hardness, smoothed (D32 scales the shape noise by it).
pub(crate) fn roughness(
    graph: &SphereGraph,
    surface: &Surface,
    hardness: &[f64],
    params: &PlanetParams,
    threads: usize,
) -> Vec<f64> {
    let count = graph.len();
    let h = &surface.elevation;
    let mut slope = vec![0.0f64; count];
    par_chunks(threads, &mut slope, 1, |start, out| {
        for (o, s) in out.iter_mut().enumerate() {
            let v = start + o;
            let land = !surface.sea[v];
            let (nbrs, lens) = graph.neighbours_of(v);
            let mut best = 0.0f64;
            for (&u, &len) in nbrs.iter().zip(lens) {
                let hu = if land {
                    h[u as usize].max(0.0)
                } else {
                    h[u as usize].min(0.0)
                };
                best = best.max((h[v] - hu).abs() / f64::from(len));
            }
            *s = best;
        }
    });
    let land_slopes: Vec<f64> = (0..count)
        .filter(|&v| !surface.sea[v])
        .map(|v| slope[v])
        .collect();
    let sea_slopes: Vec<f64> = (0..count)
        .filter(|&v| surface.sea[v])
        .map(|v| slope[v])
        .collect();
    let reference = |s: &[f64]| {
        if s.is_empty() {
            1.0
        } else {
            quantile_level(s, 0.95).max(1e-9)
        }
    };
    let (land_ref, sea_ref) = (reference(&land_slopes), reference(&sea_slopes));
    let relief = params.atlas.relief_m;
    let mut r = vec![0.0f64; count];
    par_chunks(threads, &mut r, 1, |start, out| {
        for (o, x) in out.iter_mut().enumerate() {
            let v = start + o;
            *x = if surface.sea[v] {
                0.1 + 0.3 * (slope[v] / sea_ref).min(1.0)
            } else if surface.lake[v] != NONE {
                0.05
            } else {
                let band = smoothstep(0.02, 0.6, h[v] / relief);
                ((0.55 * (slope[v] / land_ref).min(1.0) + 0.45 * band) * (0.7 + 0.3 * hardness[v]))
                    .clamp(0.0, 1.0)
            };
        }
    });
    graph.smooth(&mut r, 2, 0.5, None, threads);
    r
}
