//! Headless scenes for the cascades (D37): a synthetic terrain of heightfield chunks in octree
//! like rings around the camera, the real frame (`FramePasses`) or the cascade passes alone, and
//! a compute pass that evaluates `cascade_sun_visibility` at fixed world points (a synthetic G-buffer),
//! so the shadow factor can be compared between frames without the camera's own parallax.

use std::collections::HashMap;

use glam::{DVec3, Mat3, Mat4, Vec3};
use vx_core::shadow::{CascadeInputs, CascadeState, MAX_CASCADES, fit_cascades};
use vx_core::{LightingParams, PackedVertex, Projection, VertexAttributes};

use crate::atmosphere::tests::headless_device;
use crate::shadow::{SHADOW_SAMPLE_WGSL, ShadowLight, ShadowMaps, ShadowPass, ShadowView};
use crate::{
    ChunkPlacement, ExposureControl, FrameInput, FramePasses, MeshUpload, NightView, PlanetView,
    SunLight, TerrainPoolConfig, WaterView,
};

/// The 600 km planet's radius; the scene's render origin sits on it above the centre.
pub(crate) const RADIUS_M: f64 = 600_000.0;
/// Eye height of a walker.
pub(crate) const EYE_M: f64 = 1.7;
/// Cells per chunk edge, `CHUNK_SIZE`.
const CELLS: usize = 32;
/// Chunks closer than this many of their own size split, as the octree's
/// `WorldConfig::lod_radius_chunks`.
const LOD_RADIUS_CHUNKS: f64 = 4.0;
/// Coarsest level, chunks of 4 km; the roots tile a 16 km square.
const TOP_LEVEL: u32 = 7;

/// Knolls of the scene: centre x and z, height and squared width in metres, scattered within
/// 220 m of the origin by a small linear congruential generator.
fn knolls() -> &'static [[f64; 4]] {
    static KNOLLS: std::sync::OnceLock<Vec<[f64; 4]>> = std::sync::OnceLock::new();
    KNOLLS.get_or_init(|| {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        (0..160)
            .map(|_| {
                let r = 220.0 * next().sqrt();
                let a = std::f64::consts::TAU * next();
                [
                    r * a.cos(),
                    r * a.sin(),
                    3.0 + 7.0 * next(),
                    8.0 + 32.0 * next(),
                ]
            })
            .collect()
    })
}

/// Ground height of the scene at `(x, z)` metres from the render origin, +Y up: broad swells,
/// rolling hills, a ripple and steep knolls, so shadows have long smooth edges and fine detail.
pub(crate) fn height(x: f64, z: f64) -> f64 {
    let swell = 60.0 * (x / 900.0).sin() * (z / 700.0).cos();
    let hills = 7.0 * (x / 13.0).sin() * (z / 17.0).cos();
    let ripple = 1.5 * (x / 5.0 + z / 7.0).sin();
    let knolls = knolls()
        .iter()
        .map(|&[cx, cz, h, w2]| {
            let d2 = (x - cx).powi(2) + (z - cz).powi(2);
            if d2 > 16.0 * w2 {
                0.0
            } else {
                h * (-d2 / w2).exp()
            }
        })
        .sum::<f64>();
    swell + hills + ripple + knolls
}

fn normal_at(x: f64, z: f64) -> DVec3 {
    let e = 0.05;
    let dx = (height(x + e, z) - height(x - e, z)) / (2.0 * e);
    let dz = (height(x, z + e) - height(x, z - e)) / (2.0 * e);
    DVec3::new(-dx, 1.0, -dz).normalize()
}

/// One chunk of the scene: a square of `CELLS` cells of `2^level` metres.
#[derive(Debug, Clone)]
pub(crate) struct Leaf {
    level: u32,
    x0: f64,
    z0: f64,
    /// Chunk origin height, one voxel under the lowest vertex.
    y0: f64,
    /// Vertex heights, row major in z, `CELLS + 1` per row, clamped into the chunk.
    heights: Vec<f64>,
}

impl Leaf {
    fn new(level: u32, x0: f64, z0: f64) -> Self {
        let v = voxel(level);
        let n = CELLS + 1;
        let raw: Vec<f64> = (0..n * n)
            .map(|k| height(x0 + (k % n) as f64 * v, z0 + (k / n) as f64 * v))
            .collect();
        let low = raw.iter().copied().fold(f64::INFINITY, f64::min);
        let y0 = (low / v).floor() * v - v;
        let top = y0 + CELLS as f64 * v;
        let heights = raw.iter().map(|&h| h.min(top)).collect();
        Self {
            level,
            x0,
            z0,
            y0,
            heights,
        }
    }

    fn size(&self) -> f64 {
        CELLS as f64 * voxel(self.level)
    }

    /// The surface height and smooth normal at `(x, z)` inside the leaf, on its triangles.
    fn surface(&self, x: f64, z: f64) -> (f64, DVec3) {
        let v = voxel(self.level);
        let fx = ((x - self.x0) / v).clamp(0.0, CELLS as f64 - 1.0e-9);
        let fz = ((z - self.z0) / v).clamp(0.0, CELLS as f64 - 1.0e-9);
        let (i, j) = (fx.floor() as usize, fz.floor() as usize);
        let (sx, sz) = (fx - i as f64, fz - j as f64);
        let n = CELLS + 1;
        let vertex = |di: usize, dj: usize| {
            let (vi, vj) = (i + di, j + dj);
            let h = self.heights[vj * n + vi];
            let normal = normal_at(self.x0 + vi as f64 * v, self.z0 + vj as f64 * v);
            (h, normal)
        };
        let (h00, n00) = vertex(0, 0);
        let (h10, n10) = vertex(1, 0);
        let (h01, n01) = vertex(0, 1);
        let (h11, n11) = vertex(1, 1);
        // Triangles (00, 01, 10) and (10, 01, 11), split along the 01 to 10 diagonal.
        if sx + sz <= 1.0 {
            let (w00, w10, w01) = (1.0 - sx - sz, sx, sz);
            (
                w00 * h00 + w10 * h10 + w01 * h01,
                (n00 * w00 + n10 * w10 + n01 * w01).normalize(),
            )
        } else {
            let (w11, w01, w10) = (sx + sz - 1.0, 1.0 - sx, 1.0 - sz);
            (
                w11 * h11 + w01 * h01 + w10 * h10,
                (n11 * w11 + n01 * w01 + n10 * w10).normalize(),
            )
        }
    }

    /// The surface height at `(x, z)` inside the leaf, on its triangles.
    fn height_at(&self, x: f64, z: f64) -> f64 {
        let v = voxel(self.level);
        let fx = ((x - self.x0) / v).clamp(0.0, CELLS as f64 - 1.0e-9);
        let fz = ((z - self.z0) / v).clamp(0.0, CELLS as f64 - 1.0e-9);
        let (i, j) = (fx.floor() as usize, fz.floor() as usize);
        let (sx, sz) = (fx - i as f64, fz - j as f64);
        let n = CELLS + 1;
        let h = |di: usize, dj: usize| self.heights[(j + dj) * n + i + di];
        if sx + sz <= 1.0 {
            (1.0 - sx - sz) * h(0, 0) + sx * h(1, 0) + sz * h(0, 1)
        } else {
            (sx + sz - 1.0) * h(1, 1) + (1.0 - sx) * h(0, 1) + (1.0 - sz) * h(1, 0)
        }
    }

    fn mesh(&self) -> (Vec<PackedVertex>, Vec<u32>) {
        let v = voxel(self.level);
        let n = CELLS + 1;
        let vertices = (0..n * n)
            .map(|k| {
                let (i, j) = (k % n, k / n);
                PackedVertex::pack(&VertexAttributes {
                    position_voxels: Vec3::new(
                        i as f32,
                        ((self.heights[k] - self.y0) / v) as f32,
                        j as f32,
                    ),
                    normal: normal_at(self.x0 + i as f64 * v, self.z0 + j as f64 * v).as_vec3(),
                    materials: [(3, 15), (0, 0), (0, 0), (0, 0)],
                })
            })
            .collect();
        let mut indices = Vec::with_capacity(CELLS * CELLS * 6);
        for j in 0..CELLS {
            for i in 0..CELLS {
                let v00 = (j * n + i) as u32;
                let (v10, v01, v11) = (v00 + 1, v00 + n as u32, v00 + n as u32 + 1);
                indices.extend_from_slice(&[v00, v01, v10, v10, v01, v11]);
            }
        }
        (vertices, indices)
    }

    /// Camera relative bounds, for counting what a cascade's planes keep.
    fn bounds(&self, camera: DVec3) -> (Vec3, Vec3) {
        let top = self
            .heights
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let min = DVec3::new(self.x0, self.y0, self.z0) - camera;
        let max = DVec3::new(self.x0 + self.size(), top, self.z0 + self.size()) - camera;
        (min.as_vec3(), max.as_vec3())
    }
}

fn voxel(level: u32) -> f64 {
    f64::from(1u32 << level)
}

/// The leaves of a quadtree over the ground around `camera_xz`, split while a node is closer
/// than [`LOD_RADIUS_CHUNKS`] of its size, keyed by level and grid cell for lookups.
pub(crate) struct Terrain {
    pub leaves: Vec<Leaf>,
    index: HashMap<(u32, i64, i64), usize>,
}

impl Terrain {
    pub(crate) fn around(camera: DVec3) -> Self {
        let mut leaves = Vec::new();
        let root = CELLS as f64 * voxel(TOP_LEVEL);
        let mut stack: Vec<(u32, f64, f64)> = Vec::new();
        // Roots on their own grid, so every leaf lies on the grid of its level and the lookup
        // by grid cell finds it.
        for i in -2..2 {
            for j in -2..2 {
                stack.push((TOP_LEVEL, f64::from(i) * root, f64::from(j) * root));
            }
        }
        while let Some((level, x0, z0)) = stack.pop() {
            let size = CELLS as f64 * voxel(level);
            let centre = DVec3::new(x0 + 0.5 * size, height(x0, z0), z0 + 0.5 * size);
            let d = (centre - camera).length() - 0.71 * size;
            if level > 0 && d < LOD_RADIUS_CHUNKS * size {
                let half = 0.5 * size;
                for (dx, dz) in [(0.0, 0.0), (half, 0.0), (0.0, half), (half, half)] {
                    stack.push((level - 1, x0 + dx, z0 + dz));
                }
            } else {
                leaves.push(Leaf::new(level, x0, z0));
            }
        }
        let index = leaves
            .iter()
            .enumerate()
            .map(|(k, l)| {
                let s = l.size();
                (
                    (
                        l.level,
                        (l.x0 / s).floor() as i64,
                        (l.z0 / s).floor() as i64,
                    ),
                    k,
                )
            })
            .collect();
        Self { leaves, index }
    }

    pub(crate) fn triangles(&self) -> usize {
        self.leaves.len() * CELLS * CELLS * 2
    }

    /// The drawn surface at `(x, z)`: height and smooth normal.
    pub(crate) fn surface(&self, x: f64, z: f64) -> Option<(f64, DVec3)> {
        self.leaf_at(x, z).map(|leaf| leaf.surface(x, z))
    }

    fn leaf_at(&self, x: f64, z: f64) -> Option<&Leaf> {
        (0..=TOP_LEVEL).find_map(|level| {
            let s = CELLS as f64 * voxel(level);
            let key = (level, (x / s).floor() as i64, (z / s).floor() as i64);
            self.index.get(&key).map(|&k| &self.leaves[k])
        })
    }

    /// The drawn surface's height at `(x, z)`.
    pub(crate) fn height_at(&self, x: f64, z: f64) -> Option<f64> {
        self.leaf_at(x, z).map(|leaf| leaf.height_at(x, z))
    }

    /// Triangles of the leaves whose camera relative boxes pass `planes`.
    pub(crate) fn triangles_inside(&self, planes: &[[f32; 4]; 6], camera: DVec3) -> usize {
        self.leaves
            .iter()
            .filter(|l| {
                let (min, max) = l.bounds(camera);
                crate::cull::aabb_visible(planes, min, max)
            })
            .count()
            * CELLS
            * CELLS
            * 2
    }

    pub(crate) fn upload(&self, passes: &mut FramePasses, queue: &wgpu::Queue) {
        for leaf in &self.leaves {
            let (vertices, indices) = leaf.mesh();
            passes
                .terrain
                .upload_mesh(
                    queue,
                    &MeshUpload {
                        vertices: &vertices,
                        indices: &indices,
                        regular_index_count: indices.len() as u32,
                        transition_index_counts: [0; 6],
                    },
                    ChunkPlacement {
                        offset_m: DVec3::new(leaf.x0, leaf.y0, leaf.z0).as_vec3(),
                        texture_phase_m: Vec3::ZERO,
                        variation_phase_m: Vec3::ZERO,
                        voxel_size_m: voxel(leaf.level) as f32,
                        transition_mask: 0,
                        visible: true,
                    },
                )
                .expect("the synthetic terrain fits the pools");
        }
    }
}

/// Pools for the synthetic scenes: about 700 chunks of 1,089 vertices and 6,144 indices.
pub(crate) const POOLS: TerrainPoolConfig = TerrainPoolConfig {
    vertex_bytes: 64 << 20,
    index_bytes: 64 << 20,
};

/// The sun at `elevation_deg` above the horizon and `azimuth_deg` from +X towards +Z.
pub(crate) fn sun(elevation_deg: f64, azimuth_deg: f64) -> DVec3 {
    let (e, a) = (elevation_deg.to_radians(), azimuth_deg.to_radians());
    DVec3::new(e.cos() * a.cos(), e.sin(), e.cos() * a.sin())
}

/// One camera pose of a scene: position relative to the render origin (on the planet's
/// surface above its centre, +Y up) and view direction.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Pose {
    pub camera: DVec3,
    pub forward: DVec3,
}

impl Pose {
    pub(crate) fn standing(x: f64, z: f64, forward: DVec3) -> Self {
        Self::above(x, z, EYE_M, forward)
    }

    /// The camera `eye_m` above the ground at `(x, z)`.
    pub(crate) fn above(x: f64, z: f64, eye_m: f64, forward: DVec3) -> Self {
        Self {
            camera: DVec3::new(x, height(x, z) + eye_m, z),
            forward: forward.normalize(),
        }
    }

    /// Height above the ground beneath the camera.
    pub(crate) fn height_above_ground_m(&self) -> f64 {
        self.camera.y - height(self.camera.x, self.camera.z)
    }

    /// Body fixed position relative to the planet centre.
    pub(crate) fn camera_m(&self) -> DVec3 {
        self.camera + DVec3::new(0.0, RADIUS_M, 0.0)
    }
}

pub(crate) const PROJECTION: Projection = Projection {
    fov_y_rad: std::f32::consts::FRAC_PI_3,
    aspect: 16.0 / 9.0,
    near_m: 0.1,
};

/// The fit and the frame for `pose` under a light towards `light`.
pub(crate) struct Fit {
    pub states: [CascadeState; MAX_CASCADES],
    pub frame: u64,
    pub params: LightingParams,
}

impl Fit {
    pub(crate) fn new(params: LightingParams) -> Self {
        Self {
            states: [CascadeState::default(); MAX_CASCADES],
            frame: 0,
            params,
        }
    }

    pub(crate) fn maps(&self) -> ShadowMaps {
        ShadowMaps {
            size: self.params.shadow_map_size,
            cascades: self.params.shadow_cascades,
            caster_reach_m: self.params.shadow_caster_reach_m as f32,
        }
    }

    /// Fits the cascades of the next frame and returns the view, as `vx_engine::scene::shadows`
    /// does.
    pub(crate) fn next(&mut self, pose: &Pose, light: DVec3) -> Option<ShadowView> {
        let inputs = CascadeInputs {
            camera_m: pose.camera_m(),
            forward: pose.forward,
            tan_half_fov_y: f64::from(PROJECTION.fov_y_rad * 0.5).tan(),
            aspect: f64::from(PROJECTION.aspect),
            light_direction: light,
            height_above_ground_m: pose.height_above_ground_m(),
            frame: self.frame,
        };
        let plan = fit_cascades(&inputs, &self.params, &mut self.states);
        self.frame += 1;
        ShadowView::from_fit(
            ShadowLight {
                direction: light.as_vec3(),
                illuminance: Vec3::ONE,
            },
            &plan,
            &self.states,
            pose.camera_m(),
        )
    }
}

/// The frame input of `pose` with `shadow`.
pub(crate) fn frame_input(
    pose: &Pose,
    light: DVec3,
    shadow: Option<ShadowView>,
) -> FrameInput<'static> {
    let f = pose.forward.as_vec3();
    let right = f.cross(Vec3::Y).normalize();
    let view = Mat4::from_mat3(Mat3::from_cols(right, right.cross(f), -f).transpose());
    FrameInput {
        view_proj: PROJECTION.matrix() * view,
        camera_offset_m: pose.camera.as_vec3(),
        planet: PlanetView {
            centre_m: (-pose.camera_m()).as_vec3(),
            radius_m: RADIUS_M as f32,
            occluder_radius_m: 0.0,
        },
        sun: SunLight {
            direction: light.as_vec3(),
            ..SunLight::default()
        },
        moon: None,
        water: WaterView::default(),
        shadow,
        night: NightView::default(),
        exposure: ExposureControl::Fixed { ev: 0.0 },
        ships: &[],
        ship_light: None,
        panel: None,
        egui: None,
        hologram: None,
    }
}

/// A device with timestamps and unclipped depth where the adapter has them.
pub(crate) fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    headless_device(wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::DEPTH_CLIP_CONTROL)
}

/// A world point and its smooth normal, where the lookup is evaluated every frame.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Receiver {
    pub point: DVec3,
    pub normal: DVec3,
}

/// The surface seen through each pixel of a `width` by `height` view from `pose`, by a march
/// over the drawn triangles: the synthetic G-buffer. Pixels on the sky are left out.
pub(crate) fn receivers(terrain: &Terrain, pose: &Pose, width: u32, height: u32) -> Vec<Receiver> {
    pixels(terrain, pose, width, height)
        .into_iter()
        .flatten()
        .collect()
}

/// Per pixel in row order, whether it shows the terrain (and so has a receiver).
pub(crate) fn receiver_pixels(
    terrain: &Terrain,
    pose: &Pose,
    width: u32,
    height: u32,
) -> Vec<bool> {
    pixels(terrain, pose, width, height)
        .iter()
        .map(Option::is_some)
        .collect()
}

fn pixels(terrain: &Terrain, pose: &Pose, width: u32, height: u32) -> Vec<Option<Receiver>> {
    let f = pose.forward;
    let right = f.cross(DVec3::Y).normalize();
    let up = right.cross(f);
    let ty = f64::from(PROJECTION.fov_y_rad * 0.5).tan();
    let tx = ty * f64::from(PROJECTION.aspect);
    let mut out = Vec::new();
    for py in 0..height {
        for px in 0..width {
            let sx = (2.0 * (f64::from(px) + 0.5) / f64::from(width) - 1.0) * tx;
            let sy = (1.0 - 2.0 * (f64::from(py) + 0.5) / f64::from(height)) * ty;
            let ray = (f + right * sx + up * sy).normalize();
            let below = |t: f64| {
                let p = pose.camera + ray * t;
                terrain.height_at(p.x, p.z).is_some_and(|h| p.y <= h)
            };
            let mut t = 0.0;
            let mut hit = None;
            // Above the highest ground (the swell, the hills, the ripple and a knoll) a rising
            // ray has left the scene.
            while t < 1_500.0 && !(ray.y > 0.0 && pose.camera.y + ray.y * t > 82.0) {
                let step = (t * 0.006).max(0.03);
                if below(t + step) {
                    let (mut lo, mut hi) = (t, t + step);
                    for _ in 0..30 {
                        let mid = 0.5 * (lo + hi);
                        if below(mid) { hi = mid } else { lo = mid }
                    }
                    hit = Some(hi);
                    break;
                }
                t += step;
            }
            out.push(hit.and_then(|t| {
                let p = pose.camera + ray * t;
                terrain.surface(p.x, p.z).map(|(h, normal)| Receiver {
                    point: DVec3::new(p.x, h, p.z),
                    normal,
                })
            }));
        }
    }
    out
}

/// Matches `Receiver` in the visibility kernel.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuReceiver {
    /// xyz: camera relative position. w: distance from the camera.
    p: [f32; 4],
    /// xyz: unit normal. w: 0.
    n: [f32; 4],
}

const KERNEL: &str = "
struct Receiver { p: vec4<f32>, n: vec4<f32> };
@group(0) @binding(0) var<storage, read> receivers: array<Receiver>;
@group(0) @binding(1) var<storage, read_write> visibility: array<f32>;
@compute @workgroup_size(64)
fn evaluate(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&receivers) {
        return;
    }
    let r = receivers[id.x];
    visibility[id.x] = cascade_sun_visibility(r.p.xyz, r.n.xyz, r.p.w);
}
";

/// `cascade_sun_visibility` of `shadow_sample.wgsl` over a buffer of receivers, with the shadow pass's
/// bindings at group 3 as the lighting has them.
pub(crate) struct VisibilityKernel {
    pipeline: wgpu::ComputePipeline,
    inputs_layout: wgpu::BindGroupLayout,
    shadow_layout: wgpu::BindGroupLayout,
}

impl VisibilityKernel {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let inputs_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("visibility inputs"),
            entries: &[storage(0, true), storage(1, false)],
        });
        let shadow_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("visibility shadow"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 11,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("visibility"),
            bind_group_layouts: &[Some(&inputs_layout), None, None, Some(&shadow_layout)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("visibility kernel"),
            source: wgpu::ShaderSource::Wgsl(format!("{SHADOW_SAMPLE_WGSL}\n{KERNEL}").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("visibility"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("evaluate"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            pipeline,
            inputs_layout,
            shadow_layout,
        }
    }

    /// Encodes the evaluation of `receivers` seen from `camera` (relative to the render
    /// origin) against the maps of `shadow`, and returns the buffer the results land in.
    pub(crate) fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        shadow: &ShadowPass,
        receivers: &[Receiver],
        camera: DVec3,
    ) -> wgpu::Buffer {
        use wgpu::util::DeviceExt;
        let gpu: Vec<GpuReceiver> = receivers
            .iter()
            .map(|r| {
                let p = r.point - camera;
                GpuReceiver {
                    p: p.as_vec3().extend(p.length() as f32).to_array(),
                    n: r.normal.as_vec3().extend(0.0).to_array(),
                }
            })
            .collect();
        let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("receivers"),
            contents: bytemuck::cast_slice(&gpu),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let size = (receivers.len().max(1) * 4) as u64;
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("visibility"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("visibility readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let inputs = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("visibility inputs"),
            layout: &self.inputs_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        let maps = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("visibility shadow"),
            layout: &self.shadow_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(shadow.maps()),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(shadow.sampler()),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: shadow.uniform().as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &inputs, &[]);
            pass.set_bind_group(3, &maps, &[]);
            pass.dispatch_workgroups((receivers.len() as u32).div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
        readback
    }
}

/// Maps a buffer written by a submitted encoder and returns its f32 values.
pub(crate) fn read_f32(device: &wgpu::Device, buffer: &wgpu::Buffer, count: usize) -> Vec<f32> {
    buffer.map_async(wgpu::MapMode::Read, .., |r| r.expect("map"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    let data = buffer.get_mapped_range(..).expect("mapped");
    bytemuck::cast_slice::<u8, f32>(&data)[..count].to_vec()
}

/// The terrain and cascade passes of one frame without the rest of the frame: the frame's
/// uniforms, the cascades, then the receivers' visibility.
pub(crate) fn shadow_frame(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    passes: &mut FramePasses,
    kernel: &VisibilityKernel,
    frame: &FrameInput,
    receivers: &[Receiver],
    camera: DVec3,
) -> Vec<f32> {
    passes.terrain.prepare_frame(device, queue, frame);
    passes
        .shadow
        .prepare_frame(device, queue, frame, &passes.terrain);
    let mut encoder = device.create_command_encoder(&Default::default());
    passes.timer.begin_frame(device);
    passes.shadow.encode_cascades(
        device,
        &mut encoder,
        &passes.terrain,
        &passes.vegetation,
        &mut passes.timer,
    );
    let readback = kernel.encode(device, &mut encoder, &passes.shadow, receivers, camera);
    passes.timer.end_frame(&mut encoder);
    queue.submit([encoder.finish()]);
    passes.terrain.after_submit();
    passes.timer.after_submit();
    read_f32(device, &readback, receivers.len())
}

/// A scene's passes over `terrain` at `size`, with the shadow array sized for `fit`.
pub(crate) fn passes(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    terrain: &Terrain,
    size: (u32, u32),
    maps: ShadowMaps,
) -> FramePasses {
    let mut passes = FramePasses::new(
        device,
        queue,
        size,
        POOLS,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    );
    terrain.upload(&mut passes, queue);
    passes.shadow.configure(device, maps);
    passes
}
