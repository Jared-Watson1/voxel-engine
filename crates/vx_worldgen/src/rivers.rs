//! River surface strips from the atlas rivers (D33): flat quads along each river's spline at the
//! river level, grouped into tiles the game culls and the renderer draws into the water depth
//! target. Owned by M3 workstream B after the interface commit (a stub here).

use glam::DVec3;
use vx_core::PlanetParams;

use crate::atlas::PlanetAtlas;

/// A vertex of a river strip: position relative to the tile origin in body fixed axes, and the
/// unit downstream direction in the tile's tangent plane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RiverVertex {
    pub position_m: [f32; 3],
    pub flow: [f32; 2],
}

/// The strips of one region of the planet, with every vertex within `radius_m` of `origin_m`.
#[derive(Debug, Clone, PartialEq)]
pub struct RiverTile {
    pub origin_m: DVec3,
    pub radius_m: f64,
    pub vertices: Vec<RiverVertex>,
    pub indices: Vec<u32>,
}

/// Builds the strips of every river, grouped into tiles of `cells_per_tile` atlas cells per face
/// edge. Interface stub: no tiles until workstream B lands.
pub fn river_tiles(
    atlas: &PlanetAtlas,
    params: &PlanetParams,
    cells_per_tile: u32,
) -> Vec<RiverTile> {
    let _ = (atlas, params, cells_per_tile);
    Vec::new()
}
