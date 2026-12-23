//! The water balance of lakes in landmark basins (D56, D68): crater and caldera lakes stand at
//! the level where the inflow their catchment gathers equals what their surface evaporates.
//!
//! The priority flood fills every closed depression to its spill point; a crater or caldera on
//! a dry world would then hold a brim full lake. After the climate, each lake whose lowest
//! vertex lies inside a volcano or crater footprint compares its yearly inflow (a share of the
//! rain on its catchment, the rest lost to the land's own evaporation) with the evaporation of
//! its full surface and the seepage through its shattered walls. Where the inflow wins the lake stays full and spills over the rim (a flood
//! basin); where it falls short the lake drops to a terminal level, its area taken as
//! proportional to its depth above the floor (a paraboloid bowl); below a small share it dries
//! to a playa with no standing water; on fresh, permeable lava it holds none at all. Other lakes
//! keep the flood fill.
//!
//! Evaporation from open water rises with the temperature, roughly 0.3 m a year near freezing to
//! 2 m and more in hot deserts (general hydrology, Penman type estimates; not checked online).

use crate::atlas::SphereGraph;
use crate::atlas::graph::NONE;
use crate::atlas::hydrology::SECONDS_PER_YEAR;
use crate::hydro::{LakeRecord, LakeType};

use super::{Landmark, LandmarkKind};

/// Share of the rain on a catchment that reaches the lake (the rest evaporates on land).
const RUNOFF_SHARE: f64 = 0.5;
/// Open water evaporation in metres a year: `a + b T`, clamped.
const EVAPORATION_M: (f64, f64) = (0.3, 0.05);
const EVAPORATION_RANGE_M: (f64, f64) = (0.15, 2.5);
/// Seepage through the fractured rim and the ash of a crater or caldera, metres a year over the
/// lake's surface. Crater Lake in Oregon, without an outlet, loses 1.27 m a year this way against
/// 0.76 m of evaporation (Redmond 1990, "Evaporation and the hydrologic budget of Crater Lake,
/// Oregon", <https://link.springer.com/chapter/10.1007/978-1-4020-5824-0_3>), so it stands well
/// below its rim; a river through the basin outweighs it.
const SEEPAGE_M: f64 = 1.2;
/// Area share under which a terminal lake dries to a playa.
const PLAYA_SHARE: f64 = 0.12;
/// Share of a footprint within which a lake's lowest vertex makes it a landmark lake.
const FOOTPRINT_SHARE: f64 = 0.8;
/// Least depth of a terminal lake over its lowest vertex, metres.
const MIN_DEPTH_M: f64 = 2.0;

/// The share of its full surface a lake can keep: the yearly inflow over what the full surface
/// evaporates at `temperature_c` and seeps away. 1 and more stays full.
fn filled_share(inflow_m3_s: f64, area_m2: f64, temperature_c: f64) -> f64 {
    let evaporation = (EVAPORATION_M.0 + EVAPORATION_M.1 * temperature_c)
        .clamp(EVAPORATION_RANGE_M.0, EVAPORATION_RANGE_M.1);
    let inflow = inflow_m3_s * SECONDS_PER_YEAR * RUNOFF_SHARE;
    inflow / ((evaporation + SEEPAGE_M) * area_m2.max(1.0))
}

/// Balances the lakes of landmark basins in place (level and type of `lakes`); returns, per
/// lake, whether it dried to a playa (no standing water).
pub(crate) fn balance(
    graph: &SphereGraph,
    lake_of_vertex: &[u32],
    elevation_m: &[f64],
    temperature_c: &[f32],
    lakes: &mut [LakeRecord],
    landmarks: &[Landmark],
) -> Vec<bool> {
    let count = lakes.len();
    let mut dry = vec![false; count];
    let basins: Vec<&Landmark> = landmarks
        .iter()
        .filter(|l| matches!(l.kind, LandmarkKind::Crater | LandmarkKind::Volcano))
        .collect();
    if basins.is_empty() || count == 0 {
        return dry;
    }
    let mut lowest = vec![(NONE, f64::MAX); count];
    let mut temp_sum = vec![0.0f64; count];
    let mut members = vec![0u32; count];
    for (v, &l) in lake_of_vertex.iter().enumerate() {
        if l == NONE {
            continue;
        }
        let l = l as usize;
        if elevation_m[v] < lowest[l].1 {
            lowest[l] = (v as u32, elevation_m[v]);
        }
        temp_sum[l] += f64::from(temperature_c[v]);
        members[l] += 1;
    }
    for l in 0..count {
        let (v, floor) = lowest[l];
        if v == NONE {
            continue;
        }
        let dir = graph.dirs[v as usize];
        let inside = basins.iter().any(|b| {
            dir.dot(b.dir) > 0.0
                && (dir - b.dir).length() * graph.radius_m <= FOOTPRINT_SHARE * b.footprint_m
        });
        if !inside {
            continue;
        }
        let lake = &mut lakes[l];
        // Fresh lava drains through its joints: a young caldera holds no lake.
        if basins
            .iter()
            .any(|b| super::volcano::sheds_no_streams(b, dir, graph.radius_m))
        {
            lake.kind = LakeType::Playa;
            lake.level_m = floor as f32;
            dry[l] = true;
            continue;
        }
        let share = filled_share(
            f64::from(lake.inflow_m3_s),
            f64::from(lake.area_m2),
            temp_sum[l] / f64::from(members[l].max(1)),
        );
        if share >= 1.0 {
            continue;
        }
        let spill = f64::from(lake.level_m);
        if share < PLAYA_SHARE {
            lake.kind = LakeType::Playa;
            lake.level_m = floor as f32;
            dry[l] = true;
        } else {
            lake.kind = LakeType::Terminal;
            let level = floor + (spill - floor) * share;
            lake.level_m = level.max(floor + MIN_DEPTH_M).min(spill) as f32;
            lake.area_m2 *= share as f32;
        }
    }
    dry
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A crater whose catchment is little more than its lake stands below its rim in a wet
    /// climate, dries out in a desert, and is full with a river through it.
    #[test]
    fn a_closed_crater_lake_follows_the_climate() {
        let area = 40.0e6;
        // Metres of rain on 1.3 lake areas as cubic metres a second.
        let rain = |m: f64| m * 1.3 * area / SECONDS_PER_YEAR;
        let wet = filled_share(rain(3.0), area, 15.0);
        assert!((0.5..1.0).contains(&wet), "{wet}");
        let desert = filled_share(rain(0.2), area, 25.0);
        assert!(desert < PLAYA_SHARE, "{desert}");
        let river = filled_share(rain(3.0) + 50.0, area, 15.0);
        assert!(river > 1.0, "{river}");
    }
}
