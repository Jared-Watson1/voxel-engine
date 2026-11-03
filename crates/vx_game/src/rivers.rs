//! River surface strips in the game (D33): the tiles built from the atlas on the startup thread
//! stream to the GPU nearest first within a share of the frame's upload budget, are placed
//! relative to the render origin like chunks (D23), and culled on the CPU each frame by distance,
//! against the planet's horizon and against the view frustum ([`RiverCull`]); the renderer draws
//! the visible ones into the river depth target.

use glam::{DVec3, Mat4};
use vx_core::Budgets;
use vx_render::{
    PoolError, Renderer, RiverMeshHandle, RiverPlacement, RiverVertex, frustum_planes,
};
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

/// The camera side of the per frame tile selection: distance, horizon and frustum tests on a
/// tile's bounding sphere, all in f64 body fixed metres. Pure, so a frame's selection depends on
/// the camera alone and costs a fixed few dozen flops per tile.
#[derive(Debug, Clone, Copy)]
pub struct RiverCull {
    camera_m: DVec3,
    occluder_radius_m: f64,
    planes: [[f64; 4]; 6],
}

impl RiverCull {
    /// A selection for a camera at `camera_m` with the frame's `view_proj` (the matrix handed to
    /// the renderer) and the occluder sphere of the terrain cull: a sphere about the planet
    /// centre that the terrain never dips below (`PlanetView::occluder_radius_m`). An occluder
    /// radius of zero turns the horizon test off.
    pub fn new(camera_m: DVec3, view_proj: Mat4, occluder_radius_m: f64) -> Self {
        Self {
            camera_m,
            occluder_radius_m,
            planes: frustum_planes(view_proj).map(|p| p.map(f64::from)),
        }
    }

    /// Whether a tile with the bounding sphere (`origin_m`, `radius_m`) is drawn: within
    /// [`RIVER_DRAW_DISTANCE_M`] of the camera, not wholly behind the planet and not wholly
    /// outside a frustum plane.
    pub fn keeps(&self, origin_m: DVec3, radius_m: f64) -> bool {
        let to_tile = origin_m - self.camera_m;
        to_tile.length() < radius_m + RIVER_DRAW_DISTANCE_M
            && !beyond_horizon(self.camera_m, self.occluder_radius_m, origin_m, radius_m)
            && self.planes.iter().all(|plane| {
                DVec3::new(plane[0], plane[1], plane[2]).dot(to_tile) + plane[3] >= -radius_m
            })
    }
}

/// Whether the whole sphere (`origin_m`, `radius_m`) is hidden from the camera by the occluder
/// sphere of `occluder_radius_m` about the origin. Mirrors `horizon_hidden` in
/// `terrain_cull.wgsl` (Cozzi, "Horizon culling", 2013) for a sphere instead of a box: the hidden
/// region is the half space past the plane of the tangent circle intersected with the tangent
/// cone, so the sphere is hidden when it lies inside both. With the camera at distance `d` from
/// the centre, tangent length `h = sqrt(d^2 - r^2)`, and the sphere's centre at `along` the axis
/// to the planet centre and `lateral` off it, the plane lies at `h^2 / d` and the centre is at
/// `(along * r - lateral * h) / d` from the cone surface. A plane test alone would cull a strip
/// on a mountain that stands past the plane but outside the cone, which is visible.
fn beyond_horizon(camera_m: DVec3, occluder_radius_m: f64, origin_m: DVec3, radius_m: f64) -> bool {
    let to_centre = -camera_m;
    let d = to_centre.length();
    if occluder_radius_m <= 0.0 || d <= occluder_radius_m {
        return false;
    }
    let axis = to_centre / d;
    let to_tile = origin_m - camera_m;
    let along = to_tile.dot(axis);
    let h_squared = (d - occluder_radius_m) * (d + occluder_radius_m);
    if along - radius_m <= h_squared / d {
        return false;
    }
    let lateral = (to_tile - axis * along).length();
    (along * occluder_radius_m - lateral * h_squared.sqrt()) / d > radius_m
}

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

    /// Streams pending tiles, selects the visible ones with `cull` and rewrites the placements
    /// that changed; `rebased` rewrites every offset against the new render origin.
    pub fn update(
        &mut self,
        cull: &RiverCull,
        origin: DVec3,
        rebased: bool,
        renderer: &mut Renderer,
    ) {
        self.stream(origin, renderer);
        for tile in &mut self.tiles {
            let visible = cull.keeps(tile.origin_m, tile.radius_m);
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

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Mat3, Vec3};
    use vx_core::Projection;

    /// A small planet (10 km occluder) with the camera 500 m above it on +Z: the tangent length
    /// is sqrt(10,500^2 - 10,000^2) = 3,201.6 m and the tangent plane lies 976.2 m below the
    /// camera.
    const OCCLUDER_M: f64 = 10_000.0;
    const TILE_RADIUS_M: f64 = 500.0;

    fn camera() -> DVec3 {
        DVec3::new(0.0, 0.0, OCCLUDER_M + 500.0)
    }

    fn hidden(origin_m: DVec3, radius_m: f64) -> bool {
        beyond_horizon(camera(), OCCLUDER_M, origin_m, radius_m)
    }

    #[test]
    fn a_tile_on_the_far_side_of_the_planet_is_rejected() {
        assert!(hidden(DVec3::new(0.0, 0.0, -OCCLUDER_M), TILE_RADIUS_M));
        assert!(hidden(DVec3::new(0.0, 6_000.0, -8_000.0), TILE_RADIUS_M));
        assert!(hidden(DVec3::new(OCCLUDER_M, 0.0, 0.0), TILE_RADIUS_M));
    }

    #[test]
    fn a_tile_under_the_camera_is_kept() {
        assert!(!hidden(DVec3::new(0.0, 0.0, OCCLUDER_M), TILE_RADIUS_M));
        assert!(!hidden(DVec3::new(1_000.0, 0.0, 9_950.0), TILE_RADIUS_M));
    }

    #[test]
    fn a_tile_just_over_the_horizon_is_kept() {
        let d = camera().length();
        let tangent_m = (d * d - OCCLUDER_M * OCCLUDER_M).sqrt();
        // The tangent point of the horizon circle: the tile centre on the plane, half of it
        // visible.
        let on_horizon = DVec3::new(OCCLUDER_M * tangent_m / d, 0.0, OCCLUDER_M * OCCLUDER_M / d);
        assert!(!hidden(on_horizon, TILE_RADIUS_M));

        // The centre a little past the plane: the near edge of the sphere still shows.
        let past = on_horizon + DVec3::new(0.5 * TILE_RADIUS_M, 0.0, -0.5 * TILE_RADIUS_M);
        assert!(!hidden(past, TILE_RADIUS_M));
        assert!(hidden(past, 0.0), "a point there is hidden by the cone");
    }

    #[test]
    fn a_tile_past_the_tangent_plane_but_outside_the_cone_is_kept() {
        // On the occluder surface, 2 radii of the tile past the plane: a plane only test would
        // reject it, but the sphere pokes out of the tangent cone (a mountain on the limb).
        let d = camera().length();
        let h_squared = d * d - OCCLUDER_M * OCCLUDER_M;
        let z = d - h_squared / d - 2.0 * TILE_RADIUS_M;
        let origin = DVec3::new((OCCLUDER_M * OCCLUDER_M - z * z).sqrt(), 0.0, z);
        let along = d - origin.z;
        assert!(along - TILE_RADIUS_M > h_squared / d, "beyond the plane");
        assert!(!hidden(origin, TILE_RADIUS_M));
    }

    #[test]
    fn no_occluder_or_a_camera_inside_it_never_culls() {
        let far_side = DVec3::new(0.0, 0.0, -OCCLUDER_M);
        assert!(!beyond_horizon(camera(), 0.0, far_side, TILE_RADIUS_M));
        assert!(!beyond_horizon(camera(), -1.0, far_side, TILE_RADIUS_M));
        let inside = DVec3::new(0.0, 0.0, OCCLUDER_M - 1.0);
        assert!(!beyond_horizon(inside, OCCLUDER_M, far_side, TILE_RADIUS_M));
    }

    /// Every sampled point of a hidden sphere has a sight line that crosses the occluder, over
    /// cameras from the ground to orbit and spheres from the surface to a mountain top.
    #[test]
    fn rejected_spheres_are_hidden_along_every_sampled_sight_line() {
        let crosses = |camera: DVec3, point: DVec3| {
            let ray = point - camera;
            let t = (-camera.dot(ray) / ray.length_squared()).clamp(0.0, 1.0);
            (camera + ray * t).length() <= OCCLUDER_M * (1.0 + 1e-9)
        };
        let samples: Vec<DVec3> = (0..64)
            .map(|i| {
                let z = 1.0 - 2.0 * (f64::from(i) + 0.5) / 64.0;
                let ring = (1.0 - z * z).sqrt();
                let angle = f64::from(i) * 2.399_963_229_728_653;
                DVec3::new(ring * angle.cos(), ring * angle.sin(), z)
            })
            .collect();
        let (mut hidden_count, mut kept_count) = (0, 0);
        for altitude_m in [2.0, 100.0, 500.0, 3_000.0, 30_000.0] {
            let camera = DVec3::new(0.0, 0.0, OCCLUDER_M + altitude_m);
            for polar in 0..48 {
                let polar_rad = f64::from(polar) * std::f64::consts::PI / 47.0;
                for azimuth in 0..2 {
                    let azimuth_rad = f64::from(azimuth) * std::f64::consts::FRAC_PI_2;
                    for height_m in [0.0, 600.0, 2_500.0] {
                        let up = DVec3::new(
                            polar_rad.sin() * azimuth_rad.cos(),
                            polar_rad.sin() * azimuth_rad.sin(),
                            polar_rad.cos(),
                        );
                        let origin = up * (OCCLUDER_M + height_m);
                        for radius_m in [50.0, 500.0, 2_000.0] {
                            if !beyond_horizon(camera, OCCLUDER_M, origin, radius_m) {
                                kept_count += 1;
                                continue;
                            }
                            hidden_count += 1;
                            for s in &samples {
                                let point = origin + *s * radius_m;
                                assert!(
                                    crosses(camera, point),
                                    "visible point {point:?} of a rejected sphere at {origin:?} \
                                     radius {radius_m} from altitude {altitude_m}"
                                );
                            }
                        }
                    }
                }
            }
        }
        assert!(
            hidden_count > 200 && kept_count > 200,
            "{hidden_count} hidden and {kept_count} kept"
        );
    }

    /// Projection times the rotation only view matrix for a camera looking along `forward`.
    fn view_proj(forward: Vec3, up: Vec3) -> Mat4 {
        let right = forward.cross(up).normalize();
        let up = right.cross(forward);
        let orientation = Mat3::from_cols(right, up, -forward);
        Projection::reverse_z_infinite(std::f32::consts::FRAC_PI_3, 16.0 / 9.0, 0.05)
            * Mat4::from_mat3(orientation.transpose())
    }

    #[test]
    fn keeps_combines_distance_horizon_and_frustum() {
        // A planet of 600 km with the camera 5 km above it on +Z, looking along +X: the tangent
        // plane lies 10 km below the camera, so no tile in range is behind the horizon.
        let radius_m = 600_000.0;
        let camera = DVec3::new(0.0, 0.0, radius_m + 5_000.0);
        let cull = RiverCull::new(camera, view_proj(Vec3::X, Vec3::Z), radius_m);
        let on_surface = |east_m: f64, north_m: f64| {
            let (angle_x, angle_y) = (east_m / radius_m, north_m / radius_m);
            DVec3::new(
                radius_m * angle_x.sin(),
                radius_m * angle_y.sin(),
                radius_m * angle_x.cos() * angle_y.cos(),
            )
        };
        assert!(cull.keeps(on_surface(20_000.0, 0.0), 1_000.0), "ahead");
        assert!(
            !cull.keeps(on_surface(-20_000.0, 0.0), 1_000.0),
            "behind the camera, in range and over the horizon, so the frustum rejects it"
        );
        assert!(
            cull.keeps(on_surface(-10_000.0, 0.0), 20_000.0),
            "a big tile behind the camera whose sphere reaches into the view"
        );
        assert!(
            !cull.keeps(on_surface(0.0, 25_000.0), 1_000.0),
            "beside the camera, outside a side plane"
        );
        assert!(
            !cull.keeps(on_surface(40_000.0, 0.0), 1_000.0),
            "ahead but beyond the draw distance"
        );
        assert!(
            cull.keeps(on_surface(33_000.0, 0.0), 2_000.0),
            "the draw distance counts from the edge of the bounding sphere"
        );

        // A 10 km planet seen from above: the far side is in range and in the frustum, so only
        // the horizon rejects it.
        let small = DVec3::new(0.0, 0.0, 13_000.0);
        let near = DVec3::new(0.0, 0.0, 10_000.0);
        let far = DVec3::new(0.0, 0.0, -10_000.0);
        assert!((small - far).length() < RIVER_DRAW_DISTANCE_M);
        let looking_down = view_proj(-Vec3::Z, Vec3::X);
        let cull = RiverCull::new(small, looking_down, 10_000.0);
        assert!(cull.keeps(near, 500.0));
        assert!(!cull.keeps(far, 500.0));
        let no_horizon = RiverCull::new(small, looking_down, 0.0);
        assert!(no_horizon.keeps(far, 500.0));
    }
}
