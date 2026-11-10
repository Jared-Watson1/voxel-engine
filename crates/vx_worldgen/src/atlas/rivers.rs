//! Rivers on the final filled surface (D31): a land vertex off the lakes is a river vertex where
//! its drainage area reaches the threshold; each river vertex continues the river of its largest
//! river donor (the main stem, ties to the lowest index), so the river vertices split into chains.
//! A river starts at a source (a river vertex without river donors, which includes the first
//! vertex below a lake's outlet) and runs downstream until it reaches the sea, a lake or a vertex
//! that continues another river (a confluence); that last vertex is its final point. Levels are
//! the filled elevation, non increasing downstream; widths grow with the square root of the area.

use vx_core::PlanetParams;

use super::drainage::Surface;
use super::graph::{NONE, SphereGraph};
use super::{River, RiverPoint};

/// A river needs the drainage of at least this many mean vertex areas, so on a coarse grid (where
/// one vertex already exceeds `river_area_km2`) a single hilltop vertex is not a river.
const MIN_RIVER_VERTICES: f64 = 2.5;
/// The channel depth grows like the width up to this multiple of `river_depth_m` (the square root
/// of the largest basins would give channels of hundreds of metres).
const DEPTH_GROWTH_MAX: f64 = 8.0;

/// Drainage area in square metres at which a vertex becomes a river.
pub(crate) fn threshold_m2(graph: &SphereGraph, params: &PlanetParams) -> f64 {
    let mean = graph.area_m2.iter().sum::<f64>() / graph.len() as f64;
    (params.atlas.river_area_km2 * 1.0e6).max(MIN_RIVER_VERTICES * mean)
}

/// The rivers of the final surface and, per river point, the graph vertex it stands for (a
/// last point that continues past the river repeats the vertex before it), so the hydrology can
/// fill in what depends on the discharge.
pub(crate) fn trace(
    graph: &SphereGraph,
    surface: &Surface,
    params: &PlanetParams,
) -> (Vec<River>, Vec<Vec<u32>>) {
    let count = graph.len();
    let net = &surface.network;
    let threshold = threshold_m2(graph, params);
    let reference_m2 = params.atlas.river_area_km2 * 1.0e6;
    let terrain = &params.terrain;
    let is_river: Vec<bool> = (0..count)
        .map(|v| !surface.sea[v] && surface.lake[v] == NONE && net.area_m2[v] >= threshold)
        .collect();
    let mut main_donor = vec![NONE; count];
    for v in 0..count {
        if !is_river[v] {
            continue;
        }
        let mut best = NONE;
        let mut best_area = f64::MIN;
        for &d in net.donors_of(v) {
            if is_river[d as usize] && net.area_m2[d as usize] > best_area {
                best_area = net.area_m2[d as usize];
                best = d;
            }
        }
        main_donor[v] = best;
    }
    let size = |area: f64| -> (f32, f32) {
        // Width and depth stop growing together once the width reaches its cap, so a capped
        // reach keeps the aspect ratio of the largest uncapped one instead of becoming a trench.
        let growth = (area / reference_m2)
            .max(0.0)
            .sqrt()
            .min((terrain.river_width_cap_m / terrain.river_width_m).max(0.0));
        (
            (terrain.river_width_m * growth) as f32,
            (terrain.river_depth_m * growth.min(DEPTH_GROWTH_MAX)) as f32,
        )
    };

    let mut rivers = Vec::new();
    let mut vertices: Vec<Vec<u32>> = Vec::new();
    for source in 0..count {
        if !is_river[source] || main_donor[source] != NONE {
            continue;
        }
        let mut points: Vec<RiverPoint> = Vec::new();
        let mut ids: Vec<u32> = Vec::new();
        let mut v = source;
        let mut level = f32::MAX;
        loop {
            let (width_m, depth_m) = size(net.area_m2[v]);
            level = level.min(surface.fill[v] as f32);
            points.push(RiverPoint {
                dir: graph.dirs[v],
                level_m: level,
                discharge_m3_s: 0.0,
                width_m,
                depth_m,
            });
            ids.push(v as u32);
            let r = net.receiver[v];
            if r == NONE {
                break;
            }
            let r = r as usize;
            let last = *points.last().expect("a point was just pushed");
            let end_level = if surface.sea[r] {
                Some(0.0)
            } else if surface.lake[r] != NONE {
                Some(surface.lake_level_m[surface.lake[r] as usize] as f32)
            } else if main_donor[r] != v as u32 {
                Some(surface.fill[r] as f32)
            } else {
                None
            };
            if let Some(end) = end_level {
                points.push(RiverPoint {
                    dir: graph.dirs[r],
                    level_m: end.min(last.level_m),
                    ..last
                });
                ids.push(v as u32);
                break;
            }
            v = r;
        }
        if points.len() >= 2 {
            rivers.push(River { points });
            vertices.push(ids);
        }
    }
    (rivers, vertices)
}
