//! River surface strips in the game (D33): the tiles built from the atlas on the startup thread
//! stream to the GPU nearest first within a share of the frame's upload budget, are placed
//! relative to the render origin like chunks (D23), and culled on the CPU by distance each frame;
//! the renderer draws the visible ones into the river depth target.

use glam::DVec3;
use vx_core::Budgets;
use vx_render::{PoolError, Renderer, RiverMeshHandle, RiverPlacement, RiverVertex};
use vx_worldgen::RiverTile;

/// Atlas cells per river tile edge: about 15 km at the defaults, 9,600 tiles of up to a 14 km
/// radius over the planet (measured by workstream B), so the distance cull draws only the strips
/// near the camera and the per frame test stays under a tenth of a millisecond.
pub const RIVER_TILE_CELLS: u32 = 8;

/// River strips draw within this distance of the camera; farther out the carved valleys and the
/// biome tint show the river systems. The terrain carves a 60 m river (a 480 m valley) only at
/// levels whose node spacing resolves the valley, up to level 7, drawn to about 33 km at the
/// defaults; beyond, a strip would lie under the uncarved ground (M3 review).
pub const RIVER_DRAW_DISTANCE_M: f64 = 32_000.0;

/// River strip bytes uploaded per frame while the set streams in: a quarter of the frame's upload
/// budget, so chunk uploads keep the rest (rule 4). About 20 MB of strips at the defaults arrive
/// in a third of a second.
pub const RIVER_UPLOAD_BYTES_PER_FRAME: usize = Budgets::UPLOAD_BYTES_PER_FRAME / 4;

/// Orders `tiles` for [`RiverSet::new`]: farthest from `point_m` first, so the set streams the
/// nearest first. Run on the startup thread with the spawn point.
pub fn order_for_streaming(tiles: &mut [RiverTile], point_m: DVec3) {
    tiles.sort_by(|a, b| {
        let da = (a.origin_m - point_m).length() - a.radius_m;
        let db = (b.origin_m - point_m).length() - b.radius_m;
        db.total_cmp(&da)
    });
}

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
    /// Tiles still to upload, the next one last.
    pending: Vec<RiverTile>,
    upload_failures: usize,
    vertices: usize,
}

impl RiverSet {
    /// A set that streams `tiles` (static meshes, once per planet) to the GPU from the next
    /// [`RiverSet::update`] on, the last tile first: order them with [`order_for_streaming`].
    pub fn new(tiles: Vec<RiverTile>) -> Self {
        Self {
            pending: tiles,
            ..Self::default()
        }
    }

    /// Uploads pending tiles within [`RIVER_UPLOAD_BYTES_PER_FRAME`] (at least one per frame) with
    /// placements relative to `origin`. A tile the pools cannot hold is counted, not fatal.
    fn stream(&mut self, origin: DVec3, renderer: &mut Renderer) {
        let mut bytes = 0;
        while let Some(tile) = self.pending.last() {
            let size = tile.vertices.len() * size_of::<RiverVertex>() + tile.indices.len() * 4;
            if bytes > 0 && bytes + size > RIVER_UPLOAD_BYTES_PER_FRAME {
                break;
            }
            bytes += size;
            let Some(tile) = self.pending.pop() else {
                break;
            };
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
                    self.vertices += vertices.len();
                    self.tiles.push(Placed {
                        origin_m: tile.origin_m,
                        radius_m: tile.radius_m,
                        handle,
                        visible: false,
                    });
                }
                Err(e @ (PoolError::VertexPoolFull { .. } | PoolError::IndexPoolFull { .. })) => {
                    self.upload_failures += 1;
                    if self.upload_failures == 1 {
                        tracing::error!("river tile upload failed: {e}");
                    }
                }
                Err(e) => {
                    self.upload_failures += 1;
                    tracing::error!("river tile upload failed: {e}");
                }
            }
        }
        if bytes > 0 && self.pending.is_empty() {
            tracing::info!(
                "{} river tiles with {} vertices uploaded",
                self.tiles.len(),
                self.vertices
            );
            if self.upload_failures > 0 {
                tracing::error!(
                    "{} river tiles did not fit the river pools",
                    self.upload_failures
                );
            }
        }
    }

    /// True once every tile is uploaded (or failed).
    pub fn is_complete(&self) -> bool {
        self.pending.is_empty()
    }

    /// Streams pending tiles, culls by distance and rewrites the placements that changed;
    /// `rebased` rewrites every offset against the new render origin.
    pub fn update(
        &mut self,
        camera_m: DVec3,
        origin: DVec3,
        rebased: bool,
        renderer: &mut Renderer,
    ) {
        self.stream(origin, renderer);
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
        self.pending.clear();
        for tile in self.tiles.drain(..) {
            renderer.free_river_mesh(tile.handle);
        }
    }
}
