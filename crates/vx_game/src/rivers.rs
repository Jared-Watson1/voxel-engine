//! River surface strips in the game (D33): the tiles built from the atlas on the startup thread
//! are uploaded once, placed relative to the render origin like chunks (D23), and culled on the
//! CPU by distance each frame; the renderer draws the visible ones into the river depth target.

use glam::DVec3;
use vx_render::{PoolError, Renderer, RiverMeshHandle, RiverPlacement, RiverVertex};
use vx_worldgen::RiverTile;

/// Atlas cells per river tile edge: about 15 km at the defaults, 9,600 tiles of up to a 14 km
/// radius over the planet (measured by workstream B), so the distance cull draws only the strips
/// near the camera and the per frame test stays under a tenth of a millisecond.
pub const RIVER_TILE_CELLS: u32 = 8;

/// River strips draw within this distance of the camera; farther out the carved valleys and the
/// biome tint show the river systems (a 60 m river is under a pixel beyond about 60 km).
pub const RIVER_DRAW_DISTANCE_M: f64 = 60_000.0;

struct Placed {
    origin_m: DVec3,
    radius_m: f64,
    handle: RiverMeshHandle,
    visible: bool,
}

/// The planet's river tiles on the GPU.
#[derive(Default)]
pub struct RiverSet {
    tiles: Vec<Placed>,
    upload_failures: usize,
    vertices: usize,
}

impl RiverSet {
    /// Uploads every tile (static meshes, once per planet) with placements relative to `origin`.
    /// A tile the pools cannot hold is counted, not fatal.
    pub fn upload(tiles: &[RiverTile], origin: DVec3, renderer: &mut Renderer) -> Self {
        let mut set = Self::default();
        for tile in tiles {
            if tile.vertices.is_empty() || tile.indices.is_empty() {
                continue;
            }
            let vertices: Vec<RiverVertex> = tile
                .vertices
                .iter()
                .map(|v| RiverVertex {
                    position_m: v.position_m,
                    flow: v.flow,
                    pad: [0.0; 3],
                })
                .collect();
            let placement = RiverPlacement {
                offset_m: (tile.origin_m - origin).as_vec3(),
                radius_m: tile.radius_m as f32,
                visible: false,
            };
            match renderer.upload_river_mesh(&vertices, &tile.indices, placement) {
                Ok(handle) => {
                    set.vertices += vertices.len();
                    set.tiles.push(Placed {
                        origin_m: tile.origin_m,
                        radius_m: tile.radius_m,
                        handle,
                        visible: false,
                    });
                }
                Err(e @ (PoolError::VertexPoolFull { .. } | PoolError::IndexPoolFull { .. })) => {
                    set.upload_failures += 1;
                    if set.upload_failures == 1 {
                        tracing::error!("river tile upload failed: {e}");
                    }
                }
                Err(e) => {
                    set.upload_failures += 1;
                    tracing::error!("river tile upload failed: {e}");
                }
            }
        }
        if set.upload_failures > 0 {
            tracing::error!(
                "{} of {} river tiles did not fit the river pools",
                set.upload_failures,
                tiles.len()
            );
        }
        set
    }

    /// Culls by distance and rewrites the placements that changed; `rebased` rewrites every
    /// offset against the new render origin.
    pub fn update(
        &mut self,
        camera_m: DVec3,
        origin: DVec3,
        rebased: bool,
        renderer: &mut Renderer,
    ) {
        for tile in &mut self.tiles {
            let visible =
                (camera_m - tile.origin_m).length() < tile.radius_m + RIVER_DRAW_DISTANCE_M;
            if visible != tile.visible || rebased {
                tile.visible = visible;
                renderer.set_river_placement(
                    tile.handle,
                    RiverPlacement {
                        offset_m: (tile.origin_m - origin).as_vec3(),
                        radius_m: tile.radius_m as f32,
                        visible,
                    },
                );
            }
        }
    }

    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    pub fn visible_count(&self) -> usize {
        self.tiles.iter().filter(|t| t.visible).count()
    }

    pub fn vertex_count(&self) -> usize {
        self.vertices
    }

    pub fn upload_failures(&self) -> usize {
        self.upload_failures
    }

    pub fn release(&mut self, renderer: &mut Renderer) {
        for tile in self.tiles.drain(..) {
            renderer.free_river_mesh(tile.handle);
        }
    }
}
