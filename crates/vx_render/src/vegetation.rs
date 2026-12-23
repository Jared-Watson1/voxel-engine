//! The vegetation pass (D59, D63): procedural fine voxel models drawn instanced into the
//! G-buffer after the terrain and depth only into the near shadow cascades (D37).
//!
//! The models live in one static pool of [`ModelVertex`] and indices, every level of every model
//! a draw of its own ([`PreparedVegetationModels`], built off the main thread). Instances arrive
//! per chunk as batches ([`crate::Renderer::upload_instances`]): one range of the instance pool
//! and an entry of the batch table with the chunk's offset from the render origin (D23), its
//! visibility and a bounding sphere, written when they change; the chunk lifecycle uploads and
//! frees a batch with the chunk's mesh, so streaming, rebasing and the octree's visibility need
//! nothing more. A batch keeps its own placement rather than a terrain chunk slot, because a
//! chunk whose box holds plants can mesh to nothing.
//!
//! Every frame one compute pass (`vegetation_cull.wgsl`, timed as `"vegetation cull"`) tests each
//! instance of each visible batch against each view (the main view and the shadow cascade renders
//! the vegetation casts into), picks its level of detail by its distance from the camera (the
//! same in every view, so coarse casters never shadow fine receivers), thins the far trees, and
//! appends it to the view's list of its draw; the indirect arguments are written on the GPU. The
//! draws then run inside the terrain's G-buffer pass and inside the cascade passes, so the
//! vegetation's share of those passes has no timestamp of its own (Apple GPUs time pass
//! boundaries only; a pass of its own would reload and store the G-buffer) and is measured by
//! the `--no-vegetation` A/B, as the water's share of the lighting pass is (D42).

use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use vx_core::{ModelVertex, PackedInstance};

use crate::cull::{VIEW_PLANES, ViewPlanes, frustum_planes, view_planes};
use crate::pool::RangeAllocator;
use crate::{
    DEPTH_COMPARE, DEPTH_FORMAT, FrameInput, GBUFFER_ALBEDO_FORMAT, GBUFFER_NORMAL_FORMAT,
    PoolError, SHADOW_FORMAT,
};

/// Built in copy of `assets/shaders/vegetation.wgsl`; the game replaces it on hot reload.
pub(crate) const VEGETATION_WGSL: &str = include_str!("../../../assets/shaders/vegetation.wgsl");
/// Built in copy of `assets/shaders/vegetation_cull.wgsl`.
pub(crate) const VEGETATION_CULL_WGSL: &str =
    include_str!("../../../assets/shaders/vegetation_cull.wgsl");

/// Views the cull serves: the main view and one per shadow cascade render.
const MAX_VIEWS: usize = 1 + vx_core::shadow::MAX_CASCADES;
/// Batch slots addressable by the 16 bits in a packed instance, one below the u16 range (the
/// cull dispatches one workgroup per slot and `max_compute_workgroups_per_dimension` is 65535).
const MAX_BATCHES: usize = (1 << 16) - 1;
/// Batch table entries at creation; the table doubles when the slot count passes it.
const INITIAL_BATCHES: usize = 1024;
/// Instances the pool holds: 12.6 MB. The design default world keeps about half a million
/// resident (the drawn leaves and their hidden parents within the layers' levels).
pub const INSTANCE_POOL_INSTANCES: usize = 1 << 20;
/// Visible instances the main view's list holds, and each shadow view's.
const MAIN_REGION: u32 = 256 * 1024;
const SHADOW_REGION: u32 = 64 * 1024;
/// Byte distance between two draws' entries in the per draw uniform buffer: the largest
/// `min_uniform_buffer_offset_alignment` a device may require.
const DRAW_STRIDE: u64 = 256;
/// Most models and draws (model levels) the tables hold.
const MAX_MODELS: usize = 256;
const MAX_DRAWS: usize = 1024;
/// The ground plant layer, which the shadow views leave out.
const GROUND_LAYER: u8 = 3;
/// Frames between readbacks of the main view's draw arguments.
const READBACK_EVERY: u64 = 8;
const WORKGROUP: u32 = 64;

/// One level of detail of a model: corners and counter clockwise triangles, mesh local.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VegetationLod {
    /// Corners in model voxels of the full detail level (`vx_core::flora`).
    pub vertices: Vec<ModelVertex>,
    /// Indices into `vertices`.
    pub indices: Vec<u32>,
}

/// A model as the renderer draws it (built by `vx_worldgen::flora` and converted by the game).
#[derive(Debug, Clone, PartialEq)]
pub struct VegetationModel {
    /// Full detail first, each next at twice the voxel; at least one.
    pub lods: Vec<VegetationLod>,
    /// Edge of one full detail voxel in metres.
    pub voxel_m: f32,
    /// Height of the highest face above the base at scale 1, metres.
    pub height_m: f32,
    /// Largest horizontal distance of a face from the base centre at scale 1, metres.
    pub radius_m: f32,
    /// Scatter layer: 0 trees, 1 boulders, 2 shrubs, 3 ground plants.
    pub layer: u8,
    /// Factor of the level of detail distances: 1 for models of `FloraParams::voxel_m`, 0.5 for
    /// the half voxel ground plants, so a voxel spans the same pixels when a level switches.
    pub lod_scale: f32,
}

/// Matches `struct Model` in both vegetation shaders.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct ModelEntry {
    radius_m: f32,
    height_m: f32,
    lod_scale: f32,
    layer: u32,
    first_draw: u32,
    lods: u32,
    voxel_bits: u32,
    pad: u32,
}

/// Matches `struct Draw` in `vegetation_cull.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
struct DrawEntry {
    first_index: u32,
    index_count: u32,
    base_vertex: i32,
    model: u32,
}

/// Every model packed into one vertex and one index pool with its tables, built off the main
/// thread so the upload only copies.
#[derive(Debug, Clone, Default)]
pub struct PreparedVegetationModels {
    vertices: Vec<ModelVertex>,
    indices: Vec<u32>,
    models: Vec<ModelEntry>,
    draws: Vec<DrawEntry>,
    /// Per model: the largest of its height and radius, metres at scale 1, for batch bounds.
    extents: Vec<f32>,
    /// Per draw: the model's layer.
    draw_layers: Vec<u8>,
}

impl PreparedVegetationModels {
    /// Packs `models` (at most 256, with at most 1024 levels over all). Fails on a model
    /// without levels or more models or levels than the tables hold.
    pub fn new(models: &[VegetationModel]) -> Result<Self, String> {
        if models.len() > MAX_MODELS {
            return Err(format!(
                "{} vegetation models, at most {MAX_MODELS}",
                models.len()
            ));
        }
        let mut out = Self::default();
        for (i, m) in models.iter().enumerate() {
            if m.lods.is_empty() {
                return Err(format!("vegetation model {i} has no level of detail"));
            }
            // The bounding sphere about the point half way up holds every face.
            let radius = (m.radius_m * m.radius_m + 0.25 * m.height_m * m.height_m).sqrt();
            out.models.push(ModelEntry {
                radius_m: radius,
                height_m: m.height_m,
                lod_scale: m.lod_scale,
                layer: u32::from(m.layer.min(3)),
                first_draw: out.draws.len() as u32,
                lods: m.lods.len() as u32,
                voxel_bits: m.voxel_m.to_bits(),
                pad: 0,
            });
            out.extents.push(m.height_m.max(m.radius_m));
            for lod in &m.lods {
                out.draws.push(DrawEntry {
                    first_index: out.indices.len() as u32,
                    index_count: lod.indices.len() as u32,
                    base_vertex: out.vertices.len() as i32,
                    model: i as u32,
                });
                out.draw_layers.push(m.layer.min(3));
                out.vertices.extend_from_slice(&lod.vertices);
                out.indices.extend_from_slice(&lod.indices);
            }
        }
        if out.draws.len() > MAX_DRAWS {
            return Err(format!(
                "{} vegetation model levels, at most {MAX_DRAWS}",
                out.draws.len()
            ));
        }
        Ok(out)
    }

    /// Bytes of the model pools and tables on the GPU.
    pub fn bytes(&self) -> usize {
        self.vertices.len() * size_of::<ModelVertex>()
            + self.indices.len() * 4
            + self.models.len() * size_of::<ModelEntry>()
            + self.draws.len() * size_of::<DrawEntry>()
    }

    /// Bytes of the models once uploaded: the pools and tables and each view's per draw
    /// uniform entries.
    fn uploaded_bytes(&self) -> usize {
        self.bytes() + MAX_VIEWS * self.draws.len() * DRAW_STRIDE as usize
    }
}

/// GPU bytes of the vegetation's pools, tables and lists without the models, with a batch
/// table of `table_capacity` entries.
fn fixed_bytes(table_capacity: usize) -> usize {
    let views_total = MAX_VIEWS * MAX_DRAWS;
    let visible_total = MAIN_REGION as usize + (MAX_VIEWS - 1) * SHADOW_REGION as usize;
    INSTANCE_POOL_INSTANCES * size_of::<PackedInstance>()
        + table_capacity * size_of::<BatchEntry>()
        + MAX_VIEWS * size_of::<ViewEntry>()
        + 3 * views_total * 4
        + views_total * ARGS_BYTES as usize
        + visible_total * 16
        + MAX_DRAWS * ARGS_BYTES as usize
}

/// The most GPU bytes the vegetation holds with `models`: the instance pool, the batch table
/// grown to every addressable batch, the views' lists and arguments and the uploaded models.
/// Checked against `Budgets::GPU_VEGETATION_BYTES` for the largest model set.
pub fn vegetation_bytes_at_most(models: &PreparedVegetationModels) -> usize {
    fixed_bytes(MAX_BATCHES) + models.uploaded_bytes()
}

/// How far and how finely the vegetation draws (D59), from `LightingParams` and the octree's
/// coverage of each layer's levels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VegetationParams {
    /// Draw distance of each layer (trees, boulders, shrubs, ground plants), metres.
    pub range_m: [f32; 4],
    /// Distance of the first coarser level of a model of voxel share 1; each next level doubles
    /// it.
    pub lod_m: f32,
    /// Shadow cascades, nearest first, the vegetation casts into.
    pub shadow_cascades: u32,
    /// Sway at the top of a plant as a share of its height; 0 holds the plants still.
    pub sway: f32,
    /// Share of the tree range from which far trees thin out.
    pub thin_from: f32,
    /// Share of the trees kept at the end of the range (the kept ones grow to keep the cover).
    pub thin_keep: f32,
    /// Share of each layer's range over which its instances shrink away at the end.
    pub fade: f32,
}

impl Default for VegetationParams {
    fn default() -> Self {
        Self {
            range_m: [1000.0, 500.0, 150.0, 40.0],
            lod_m: 30.0,
            shadow_cascades: 2,
            sway: 0.01,
            thin_from: 0.45,
            thin_keep: 0.4,
            fade: 0.08,
        }
    }
}

/// Where a batch draws (D23): written at upload and again when it changes (a rebase of the
/// render origin, a visibility change of the owning chunk).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InstancePlacement {
    /// Origin of the owning chunk relative to the render origin in metres, computed in f64.
    pub offset_m: Vec3,
    /// Metres per unit of the instances' chunk local positions (the chunk's voxel over
    /// `vx_core::flora::INSTANCE_UNITS_PER_VOXEL`).
    pub unit_m: f32,
    /// Hidden batches stay resident and are skipped by the cull.
    pub visible: bool,
}

/// A resident batch of instances: its slot in the batch table, which the instances carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InstanceHandle(pub u16);

/// Counters of the vegetation for the overlay and the BENCH line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VegetationStats {
    /// Resident batches.
    pub batches: usize,
    /// Resident instances and the pool's capacity.
    pub instances: usize,
    /// Instances the pool holds.
    pub instance_capacity: usize,
    /// Instances and triangles the main view drew, read back a few frames late.
    pub drawn_instances: u32,
    /// Triangles of the drawn instances.
    pub drawn_triangles: u64,
    /// Frames since the readback, `u32::MAX` before the first.
    pub frames_old: u32,
    /// Draws (model levels) per view.
    pub draws: usize,
}

/// Matches `struct Params` in `vegetation_cull.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct CullParams {
    range_m: [f32; 4],
    lod: [f32; 4],
    view_count: u32,
    draw_count: u32,
    batch_count: u32,
    counter_stride: u32,
}

/// Matches `struct View` in `vegetation_cull.wgsl`; the views are a uniform array of
/// [`MAX_VIEWS`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct ViewEntry {
    planes: ViewPlanes,
    region: [u32; 4],
}

const _: () = assert!(size_of::<ViewEntry>() == 208);

/// Matches `struct Batch` in `vegetation_cull.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default, Pod, Zeroable)]
struct BatchEntry {
    offset_m: [f32; 3],
    unit_m: f32,
    centre_m: [f32; 3],
    radius_m: f32,
    first: u32,
    count: u32,
    flags: u32,
    pad: u32,
}

const _: () = assert!(size_of::<BatchEntry>() == 48);

/// Matches `struct Vegetation` in `vegetation.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct DrawUniform {
    time_s: f32,
    sway: f32,
    pad: [f32; 2],
}

/// Matches `struct DrawView` in `vegetation.wgsl`, one per view and draw at `DRAW_STRIDE`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
struct DrawViewEntry {
    slot: u32,
    model: u32,
    lod: u32,
    pad: u32,
}

/// `wgpu::util::DrawIndexedIndirectArgs`, as the cull writes it.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
struct Args {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
}

const ARGS_BYTES: u64 = size_of::<Args>() as u64;

/// `BatchEntry::flags` bits 4 to 7: the layers that grow or shrink with the batch's crossfade
/// (M4.8 S). Bit 0 is the visibility, the crossfade bits are `ChunkFade::flags`.
const FADE_LAYERS_SHIFT: u32 = 4;

struct Batch {
    range: crate::pool::Range,
    entry: BatchEntry,
}

/// A shadow cascade render this frame the vegetation casts into: its pass index in the shadow
/// pass's plan and its caster planes (the terrain's, D37).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ShadowDraw {
    pub(crate) pass: usize,
    pub(crate) planes: ViewPlanes,
}

const MAP_IDLE: u8 = 0;
const MAP_PENDING: u8 = 1;
const MAP_OK: u8 = 2;
const MAP_FAILED: u8 = 3;

/// The model pools, their tables and the bind groups that read them, once models are set.
struct Models {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    models: wgpu::Buffer,
    draws: wgpu::Buffer,
    draw_view_group: wgpu::BindGroup,
    prepared: PreparedVegetationModels,
    bytes: usize,
}

pub(crate) struct VegetationPass {
    params: VegetationParams,
    enabled: bool,
    instances: wgpu::Buffer,
    instance_alloc: RangeAllocator,
    batches: Vec<Option<Batch>>,
    free_batches: BinaryHeap<Reverse<u16>>,
    batch_table: wgpu::Buffer,
    table_capacity: usize,
    dirty: Vec<u16>,
    is_dirty: Vec<bool>,
    rewrite_table: bool,
    instance_count: usize,
    staging: Vec<PackedInstance>,
    cull_params: wgpu::Buffer,
    views: wgpu::Buffer,
    draw_uniform: wgpu::Buffer,
    /// Per view and draw the instance counts, then the write cursors.
    counters: wgpu::Buffer,
    bases: wgpu::Buffer,
    args: wgpu::Buffer,
    visible: wgpu::Buffer,
    readback: wgpu::Buffer,
    readback_state: Arc<AtomicU8>,
    readback_frame: u64,
    copied: bool,
    stats_drawn: (u32, u64),
    stats_frame: Option<u64>,
    cull_layout: wgpu::BindGroupLayout,
    draw_layout: wgpu::BindGroupLayout,
    draw_view_layout: wgpu::BindGroupLayout,
    cull_pipelines: Option<CullPipelines>,
    gbuffer: Option<wgpu::RenderPipeline>,
    shadow: Option<wgpu::RenderPipeline>,
    cull_group: Option<wgpu::BindGroup>,
    draw_group: Option<wgpu::BindGroup>,
    models: Option<Models>,
    /// This frame's views after the main one, in cull view order.
    shadow_draws: Vec<ShadowDraw>,
    view_count: u32,
    frame: u64,
    unclipped: bool,
    source: String,
    cull_source: String,
}

struct CullPipelines {
    reset: wgpu::ComputePipeline,
    count: wgpu::ComputePipeline,
    prefix: wgpu::ComputePipeline,
    write: wgpu::ComputePipeline,
}

fn buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage,
        mapped_at_creation: false,
    })
}

fn storage_entry(
    binding: u32,
    read_only: bool,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    dynamic: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: None,
        },
        count: None,
    }
}

impl VegetationPass {
    /// `unclipped` follows the shadow pass (unclipped depth or pancaking, D37).
    pub(crate) fn new(device: &wgpu::Device, unclipped: bool) -> Self {
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let views_total = MAX_VIEWS * MAX_DRAWS;
        let visible_total =
            u64::from(MAIN_REGION) + (MAX_VIEWS as u64 - 1) * u64::from(SHADOW_REGION);
        let compute = wgpu::ShaderStages::COMPUTE;
        let cull_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vegetation cull"),
            entries: &[
                uniform_entry(0, compute, false),
                uniform_entry(1, compute, false),
                uniform_entry(2, compute, false),
                storage_entry(3, true, compute),
                storage_entry(4, true, compute),
                storage_entry(5, true, compute),
                storage_entry(6, true, compute),
                storage_entry(7, false, compute),
                storage_entry(8, false, compute),
                storage_entry(9, false, compute),
                storage_entry(10, false, compute),
            ],
        });
        let vertex = wgpu::ShaderStages::VERTEX;
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vegetation draw"),
            entries: &[
                uniform_entry(0, vertex, false),
                uniform_entry(1, vertex, false),
                storage_entry(2, true, vertex),
                storage_entry(3, true, vertex),
                storage_entry(4, true, vertex),
                storage_entry(5, true, vertex),
            ],
        });
        let draw_view_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vegetation draw view"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: vertex,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(size_of::<DrawViewEntry>() as u64),
                },
                count: None,
            }],
        });
        Self {
            params: VegetationParams::default(),
            enabled: true,
            instances: buffer(
                device,
                "vegetation instances",
                (INSTANCE_POOL_INSTANCES * size_of::<PackedInstance>()) as u64,
                storage,
            ),
            instance_alloc: RangeAllocator::new(INSTANCE_POOL_INSTANCES, 1),
            batches: Vec::new(),
            free_batches: BinaryHeap::new(),
            batch_table: buffer(
                device,
                "vegetation batches",
                (INITIAL_BATCHES * size_of::<BatchEntry>()) as u64,
                storage,
            ),
            table_capacity: INITIAL_BATCHES,
            dirty: Vec::new(),
            is_dirty: Vec::new(),
            rewrite_table: false,
            instance_count: 0,
            staging: Vec::new(),
            cull_params: buffer(
                device,
                "vegetation cull params",
                size_of::<CullParams>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            views: buffer(
                device,
                "vegetation views",
                (MAX_VIEWS * size_of::<ViewEntry>()) as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            draw_uniform: buffer(
                device,
                "vegetation draw uniform",
                size_of::<DrawUniform>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            counters: buffer(
                device,
                "vegetation counters",
                (2 * views_total * 4) as u64,
                storage,
            ),
            bases: buffer(
                device,
                "vegetation bases",
                (views_total * 4) as u64,
                storage,
            ),
            args: buffer(
                device,
                "vegetation draw args",
                views_total as u64 * ARGS_BYTES,
                storage | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_SRC,
            ),
            visible: buffer(device, "vegetation visible", visible_total * 16, storage),
            readback: buffer(
                device,
                "vegetation args readback",
                MAX_DRAWS as u64 * ARGS_BYTES,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            ),
            readback_state: Arc::new(AtomicU8::new(MAP_IDLE)),
            readback_frame: 0,
            copied: false,
            stats_drawn: (0, 0),
            stats_frame: None,
            cull_layout,
            draw_layout,
            draw_view_layout,
            cull_pipelines: None,
            gbuffer: None,
            shadow: None,
            cull_group: None,
            draw_group: None,
            models: None,
            shadow_draws: Vec::new(),
            view_count: 0,
            frame: 0,
            unclipped,
            source: VEGETATION_WGSL.to_string(),
            cull_source: VEGETATION_CULL_WGSL.to_string(),
        }
    }

    pub(crate) fn set_params(&mut self, params: &VegetationParams) {
        self.params = *params;
    }

    pub(crate) fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Shadow cascades the vegetation casts into.
    pub(crate) fn shadow_cascades(&self) -> u32 {
        self.params.shadow_cascades
    }

    /// True when there is anything to cull and draw this frame.
    fn active(&self) -> bool {
        self.enabled
            && self.models.is_some()
            && self.cull_group.is_some()
            && self.draw_group.is_some()
            && self.gbuffer.is_some()
            && !self.batches.is_empty()
            && self.params.range_m.iter().any(|&r| r > 0.0)
    }

    pub(crate) fn set_models(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        prepared: &PreparedVegetationModels,
    ) {
        if prepared.draws.is_empty() {
            self.models = None;
            return;
        }
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let upload = |label: &str, bytes: &[u8], usage: wgpu::BufferUsages| {
            let b = buffer(device, label, bytes.len() as u64, usage);
            queue.write_buffer(&b, 0, bytes);
            b
        };
        let vertices = upload(
            "vegetation model vertices",
            bytemuck::cast_slice(&prepared.vertices),
            storage,
        );
        let indices = upload(
            "vegetation model indices",
            bytemuck::cast_slice(&prepared.indices),
            wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
        );
        let models = upload(
            "vegetation models",
            bytemuck::cast_slice(&prepared.models),
            storage,
        );
        let draws = upload(
            "vegetation draws",
            bytemuck::cast_slice(&prepared.draws),
            storage,
        );
        let d = prepared.draws.len();
        let mut entries = vec![0u8; MAX_VIEWS * d * DRAW_STRIDE as usize];
        for view in 0..MAX_VIEWS {
            for (k, draw) in prepared.draws.iter().enumerate() {
                let model = &prepared.models[draw.model as usize];
                let entry = DrawViewEntry {
                    slot: (view * d + k) as u32,
                    model: draw.model,
                    lod: k as u32 - model.first_draw,
                    pad: 0,
                };
                let at = (view * d + k) * DRAW_STRIDE as usize;
                entries[at..at + size_of::<DrawViewEntry>()]
                    .copy_from_slice(bytemuck::bytes_of(&entry));
            }
        }
        let draw_views = upload(
            "vegetation draw views",
            &entries,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let draw_view_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vegetation draw view"),
            layout: &self.draw_view_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &draw_views,
                    offset: 0,
                    size: wgpu::BufferSize::new(size_of::<DrawViewEntry>() as u64),
                }),
            }],
        });
        let bytes = prepared.uploaded_bytes();
        debug_assert_eq!(bytes, prepared.bytes() + entries.len());
        self.models = Some(Models {
            vertices,
            indices,
            models,
            draws,
            draw_view_group,
            prepared: prepared.clone(),
            bytes,
        });
        self.cull_group = None;
        self.draw_group = None;
    }

    /// Copies a batch into the pool with its placement; the batch slot is written into every
    /// instance before the copy. Fails without side effects when the pool or the table is full.
    pub(crate) fn upload(
        &mut self,
        queue: &wgpu::Queue,
        instances: &[PackedInstance],
        placement: InstancePlacement,
    ) -> Result<InstanceHandle, PoolError> {
        profiling::scope!("vegetation upload");
        if instances.is_empty() {
            return Err(PoolError::EmptyMesh);
        }
        let slot = match self.free_batches.pop() {
            Some(Reverse(slot)) => slot,
            None => {
                if self.batches.len() >= MAX_BATCHES {
                    return Err(PoolError::NoFreeSlot);
                }
                self.batches.push(None);
                self.is_dirty.push(false);
                (self.batches.len() - 1) as u16
            }
        };
        let range = match self.instance_alloc.allocate(instances.len()) {
            Ok(range) => range,
            Err(e) => {
                self.free_batches.push(Reverse(slot));
                return Err(PoolError::InstancePoolFull {
                    needed: e.needed,
                    largest_free: e.largest_free,
                });
            }
        };
        self.staging.clear();
        self.staging
            .extend(instances.iter().map(|i| i.with_batch(slot)));
        queue.write_buffer(
            &self.instances,
            (range.offset * size_of::<PackedInstance>()) as u64,
            bytemuck::cast_slice(&self.staging),
        );
        let (centre, radius) = self.bounds(instances, placement.unit_m);
        let entry = BatchEntry {
            offset_m: placement.offset_m.to_array(),
            unit_m: placement.unit_m,
            centre_m: centre.to_array(),
            radius_m: radius,
            first: range.offset as u32,
            count: instances.len() as u32,
            flags: u32::from(placement.visible),
            pad: 0,
        };
        self.batches[usize::from(slot)] = Some(Batch { range, entry });
        self.instance_count += instances.len();
        self.mark(slot);
        Ok(InstanceHandle(slot))
    }

    /// Bounding sphere of a batch's instances with the models they place, chunk local metres.
    fn bounds(&self, instances: &[PackedInstance], unit_m: f32) -> (Vec3, f32) {
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        let mut extent = 0.0f32;
        let extents = self.models.as_ref().map(|m| &m.prepared.extents);
        for i in instances {
            let p = Vec3::from_array(i.position_voxels().map(|v| v as f32))
                * (unit_m * vx_core::flora::INSTANCE_UNITS_PER_VOXEL as f32);
            lo = lo.min(p);
            hi = hi.max(p);
            let model_extent = extents
                .and_then(|e| e.get(usize::from(i.model())).copied())
                .unwrap_or(30.0);
            extent = extent.max(model_extent * i.scale() as f32);
        }
        // The far trees grow by up to the inverse square root of the kept share.
        let growth = 1.0 / self.params.thin_keep.clamp(0.1, 1.0).sqrt();
        ((lo + hi) * 0.5, (hi - lo).length() * 0.5 + extent * growth)
    }

    pub(crate) fn set_placement(&mut self, handle: InstanceHandle, placement: InstancePlacement) {
        let slot = handle.0;
        let Some(Some(batch)) = self.batches.get_mut(usize::from(slot)) else {
            tracing::warn!("set_instance_placement: batch {slot} holds nothing");
            return;
        };
        let e = &mut batch.entry;
        // The crossfade bits stay (M4.8 S, `set_fade`).
        let flags = (e.flags & !1) | u32::from(placement.visible);
        if e.offset_m == placement.offset_m.to_array()
            && e.unit_m == placement.unit_m
            && e.flags == flags
        {
            return;
        }
        e.offset_m = placement.offset_m.to_array();
        e.unit_m = placement.unit_m;
        e.flags = flags;
        self.mark(slot);
    }

    /// See [`crate::Renderer::set_instance_fade`] (M4.8 S).
    pub(crate) fn set_fade(&mut self, handle: InstanceHandle, fade: crate::ChunkFade, layers: u8) {
        let slot = handle.0;
        let Some(Some(batch)) = self.batches.get_mut(usize::from(slot)) else {
            tracing::warn!("set_instance_fade: batch {slot} holds nothing");
            return;
        };
        let layers = u32::from(layers & 0xf) << FADE_LAYERS_SHIFT;
        let flags = (batch.entry.flags & 1) | fade.flags() | layers;
        if batch.entry.flags != flags {
            batch.entry.flags = flags;
            self.mark(slot);
        }
    }

    pub(crate) fn free(&mut self, handle: InstanceHandle) {
        let slot = handle.0;
        match self
            .batches
            .get_mut(usize::from(slot))
            .and_then(Option::take)
        {
            Some(batch) => {
                self.instance_count -= batch.entry.count as usize;
                self.instance_alloc.free(batch.range);
                self.free_batches.push(Reverse(slot));
                self.mark(slot);
            }
            None => tracing::warn!("free_instances: batch {slot} holds nothing"),
        }
    }

    fn mark(&mut self, slot: u16) {
        let i = usize::from(slot);
        if !self.is_dirty[i] {
            self.is_dirty[i] = true;
            self.dirty.push(slot);
        }
    }

    pub(crate) fn stats(&self) -> VegetationStats {
        VegetationStats {
            batches: self.batches.iter().filter(|b| b.is_some()).count(),
            instances: self.instance_count,
            instance_capacity: INSTANCE_POOL_INSTANCES,
            drawn_instances: self.stats_drawn.0,
            drawn_triangles: self.stats_drawn.1,
            frames_old: self.stats_frame.map_or(u32::MAX, |f| {
                self.frame.saturating_sub(f).min(u64::from(u32::MAX)) as u32
            }),
            draws: self.models.as_ref().map_or(0, |m| m.prepared.draws.len()),
        }
    }

    /// GPU bytes of the vegetation, against `Budgets::GPU_VEGETATION_BYTES`.
    pub(crate) fn bytes(&self) -> usize {
        let views_total = (MAX_VIEWS * MAX_DRAWS) as u64;
        let fixed = self.instances.size()
            + self.batch_table.size()
            + self.views.size()
            + 3 * views_total * 4
            + views_total * ARGS_BYTES
            + self.visible.size()
            + self.readback.size();
        fixed as usize + self.models.as_ref().map_or(0, |m| m.bytes)
    }

    fn build_pipelines(&mut self, device: &wgpu::Device, shadow_layout: &wgpu::BindGroupLayout) {
        if self.cull_pipelines.is_none() {
            match build_cull(device, &self.cull_layout, &self.cull_source) {
                Ok(p) => self.cull_pipelines = Some(p),
                Err(e) => tracing::error!("vegetation cull pipelines: {e}"),
            }
        }
        if self.gbuffer.is_none() || self.shadow.is_none() {
            match build_draw(
                device,
                &self.draw_layout,
                &self.draw_view_layout,
                shadow_layout,
                &self.source,
                self.unclipped,
            ) {
                Ok((g, s)) => {
                    self.gbuffer = Some(g);
                    self.shadow = Some(s);
                }
                Err(e) => tracing::error!("vegetation draw pipelines: {e}"),
            }
        }
    }

    /// Writes the frame's tables, views and uniforms; `shadow_draws` are the cascade renders the
    /// vegetation casts into this frame. `frame_uniform` is the terrain's (D23), shared.
    pub(crate) fn prepare_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &FrameInput,
        frame_uniform: &wgpu::Buffer,
        shadow_layout: &wgpu::BindGroupLayout,
        shadow_draws: &[ShadowDraw],
    ) {
        profiling::scope!("vegetation prepare");
        self.frame += 1;
        self.poll_readback(device);
        self.build_pipelines(device, shadow_layout);
        // The batch table grows by doubling and is rewritten whole.
        if self.batches.len() > self.table_capacity {
            let mut capacity = self.table_capacity.max(1);
            while capacity < self.batches.len() {
                capacity *= 2;
            }
            self.table_capacity = capacity.min(MAX_BATCHES);
            self.batch_table = buffer(
                device,
                "vegetation batches",
                (self.table_capacity * size_of::<BatchEntry>()) as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            self.rewrite_table = true;
            self.cull_group = None;
        }
        self.write_table(queue);
        let Some(models) = &self.models else {
            return;
        };
        if self.cull_group.is_none() {
            self.cull_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("vegetation cull"),
                layout: &self.cull_layout,
                entries: &[
                    entry(0, frame_uniform),
                    entry(1, &self.cull_params),
                    entry(2, &self.views),
                    entry(3, &self.batch_table),
                    entry(4, &self.instances),
                    entry(5, &models.models),
                    entry(6, &models.draws),
                    entry(7, &self.counters),
                    entry(8, &self.bases),
                    entry(9, &self.args),
                    entry(10, &self.visible),
                ],
            }));
        }
        if self.draw_group.is_none() {
            self.draw_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("vegetation draw"),
                layout: &self.draw_layout,
                entries: &[
                    entry(0, frame_uniform),
                    entry(1, &self.draw_uniform),
                    entry(2, &self.visible),
                    entry(3, &self.bases),
                    entry(4, &models.vertices),
                    entry(5, &models.models),
                ],
            }));
        }
        let draw_count = models.prepared.draws.len() as u32;
        let p = &self.params;
        let range = p.range_m.map(|r| r.max(0.0));
        let mut views = vec![ViewEntry {
            planes: view_planes(&frustum_planes(frame.view_proj)),
            region: [0, MAIN_REGION, 0, 0],
        }];
        self.shadow_draws.clear();
        for draw in shadow_draws.iter().take(MAX_VIEWS - 1) {
            let start = MAIN_REGION + views.len() as u32 * SHADOW_REGION - SHADOW_REGION;
            views.push(ViewEntry {
                planes: draw.planes,
                region: [start, SHADOW_REGION, 1, 0],
            });
            self.shadow_draws.push(*draw);
        }
        self.view_count = views.len() as u32;
        views.resize(
            MAX_VIEWS,
            ViewEntry {
                planes: [[0.0; 4]; VIEW_PLANES],
                region: [0; 4],
            },
        );
        queue.write_buffer(&self.views, 0, bytemuck::cast_slice(&views));
        let params = CullParams {
            range_m: range,
            lod: [
                p.lod_m.max(1.0),
                p.thin_from,
                p.thin_keep.clamp(0.05, 1.0),
                p.fade.clamp(0.0, 1.0),
            ],
            view_count: self.view_count,
            draw_count,
            batch_count: self.batches.len() as u32,
            counter_stride: (MAX_VIEWS * MAX_DRAWS) as u32,
        };
        queue.write_buffer(&self.cull_params, 0, bytemuck::bytes_of(&params));
        let uniform = DrawUniform {
            time_s: frame.water.time_s,
            sway: p.sway,
            pad: [0.0; 2],
        };
        queue.write_buffer(&self.draw_uniform, 0, bytemuck::bytes_of(&uniform));
    }

    fn write_table(&mut self, queue: &wgpu::Queue) {
        let entry_of = |b: &Option<Batch>| b.as_ref().map_or(BatchEntry::default(), |b| b.entry);
        if std::mem::take(&mut self.rewrite_table) {
            self.dirty.clear();
            let all: Vec<BatchEntry> = self.batches.iter().map(entry_of).collect();
            if !all.is_empty() {
                queue.write_buffer(&self.batch_table, 0, bytemuck::cast_slice(&all));
            }
            self.is_dirty.fill(false);
            return;
        }
        self.dirty.sort_unstable();
        let mut run: Vec<BatchEntry> = Vec::new();
        let mut start = 0usize;
        let dirty = std::mem::take(&mut self.dirty);
        for (n, &slot) in dirty.iter().enumerate() {
            let i = usize::from(slot);
            self.is_dirty[i] = false;
            if run.is_empty() {
                start = i;
            }
            run.push(entry_of(&self.batches[i]));
            let next = dirty.get(n + 1).map(|&s| usize::from(s));
            if next != Some(i + 1) {
                queue.write_buffer(
                    &self.batch_table,
                    (start * size_of::<BatchEntry>()) as u64,
                    bytemuck::cast_slice(&run),
                );
                run.clear();
            }
        }
    }

    /// The cull pass, before the shadow cascades and the G-buffer that draw its lists.
    pub(crate) fn encode_cull(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        timer: &mut crate::timing::GpuTimer,
    ) {
        if !self.active() {
            return;
        }
        let (Some(pipelines), Some(group), Some(models)) =
            (&self.cull_pipelines, &self.cull_group, &self.models)
        else {
            return;
        };
        profiling::scope!("vegetation cull");
        let draws = models.prepared.draws.len() as u32;
        let batches = self.batches.len() as u32;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("vegetation cull"),
            timestamp_writes: timer.compute_writes("vegetation cull"),
        });
        pass.set_bind_group(0, group, &[]);
        pass.set_pipeline(&pipelines.reset);
        pass.dispatch_workgroups((self.view_count * draws).div_ceil(WORKGROUP), 1, 1);
        pass.set_pipeline(&pipelines.count);
        pass.dispatch_workgroups(batches, self.view_count, 1);
        pass.set_pipeline(&pipelines.prefix);
        pass.dispatch_workgroups(self.view_count, 1, 1);
        pass.set_pipeline(&pipelines.write);
        pass.dispatch_workgroups(batches, self.view_count, 1);
    }

    /// The main view's draws, inside the terrain's G-buffer pass after the terrain.
    pub(crate) fn draw_main(&self, pass: &mut wgpu::RenderPass) {
        if !self.active() {
            return;
        }
        let (Some(pipeline), Some(group), Some(models)) =
            (&self.gbuffer, &self.draw_group, &self.models)
        else {
            return;
        };
        profiling::scope!("vegetation draw");
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.set_index_buffer(models.indices.slice(..), wgpu::IndexFormat::Uint32);
        let d = models.prepared.draws.len();
        for k in 0..d {
            pass.set_bind_group(
                1,
                &models.draw_view_group,
                &[(k as u64 * DRAW_STRIDE) as u32],
            );
            pass.draw_indexed_indirect(&self.args, k as u64 * ARGS_BYTES);
        }
    }

    /// The draws of shadow pass `pass_index` of this frame's plan, if the vegetation casts into
    /// it, inside its depth pass after the terrain; `shadow_group` at `shadow_offset` is that
    /// pass's light view.
    pub(crate) fn draw_shadow(
        &self,
        pass: &mut wgpu::RenderPass,
        pass_index: usize,
        shadow_group: &wgpu::BindGroup,
        shadow_offset: u32,
    ) {
        if !self.active() {
            return;
        }
        let Some(view) = self.shadow_draws.iter().position(|d| d.pass == pass_index) else {
            return;
        };
        let view = view + 1;
        let (Some(pipeline), Some(group), Some(models)) =
            (&self.shadow, &self.draw_group, &self.models)
        else {
            return;
        };
        profiling::scope!("vegetation shadow draw");
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.set_bind_group(2, shadow_group, &[shadow_offset]);
        pass.set_index_buffer(models.indices.slice(..), wgpu::IndexFormat::Uint32);
        let d = models.prepared.draws.len();
        for k in 0..d {
            if models.prepared.draw_layers[k] == GROUND_LAYER {
                continue;
            }
            let slot = view * d + k;
            pass.set_bind_group(
                1,
                &models.draw_view_group,
                &[(slot as u64 * DRAW_STRIDE) as u32],
            );
            pass.draw_indexed_indirect(&self.args, slot as u64 * ARGS_BYTES);
        }
    }

    /// Copies the main view's draw arguments for the stats every few frames.
    pub(crate) fn encode_readback(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if !self.active() || !self.frame.is_multiple_of(READBACK_EVERY) {
            return;
        }
        if self.readback_state.load(Ordering::Acquire) != MAP_IDLE || self.copied {
            return;
        }
        let Some(models) = &self.models else {
            return;
        };
        let bytes = models.prepared.draws.len() as u64 * ARGS_BYTES;
        encoder.copy_buffer_to_buffer(&self.args, 0, &self.readback, 0, bytes);
        self.copied = true;
        self.readback_frame = self.frame;
    }

    pub(crate) fn after_submit(&mut self) {
        if !std::mem::take(&mut self.copied) {
            return;
        }
        self.readback_state.store(MAP_PENDING, Ordering::Release);
        let flag = self.readback_state.clone();
        self.readback
            .map_async(wgpu::MapMode::Read, .., move |result| {
                flag.store(
                    if result.is_ok() { MAP_OK } else { MAP_FAILED },
                    Ordering::Release,
                );
            });
    }

    fn poll_readback(&mut self, device: &wgpu::Device) {
        match self.readback_state.load(Ordering::Acquire) {
            MAP_PENDING => {
                let _ = device.poll(wgpu::PollType::Poll);
            }
            MAP_OK => {
                let d = self.models.as_ref().map_or(0, |m| m.prepared.draws.len());
                if let Ok(view) = self.readback.get_mapped_range(..) {
                    let args: &[Args] = bytemuck::cast_slice(&view[..d * ARGS_BYTES as usize]);
                    let instances = args.iter().map(|a| a.instance_count).sum();
                    let triangles = args
                        .iter()
                        .map(|a| u64::from(a.instance_count) * u64::from(a.index_count / 3))
                        .sum();
                    self.stats_drawn = (instances, triangles);
                    self.stats_frame = Some(self.readback_frame);
                }
                self.readback.unmap();
                self.readback_state.store(MAP_IDLE, Ordering::Release);
            }
            MAP_FAILED => {
                tracing::warn!("vegetation args readback failed to map");
                self.readback_state.store(MAP_IDLE, Ordering::Release);
            }
            _ => {}
        }
    }

    /// Rebuilds the draw pipelines from new `vegetation.wgsl` source; on any error the previous
    /// pipelines stay (engineering rule 9).
    pub(crate) fn reload(
        &mut self,
        device: &wgpu::Device,
        source: &str,
        shadow_layout: &wgpu::BindGroupLayout,
    ) -> Result<(), String> {
        let (g, s) = build_draw(
            device,
            &self.draw_layout,
            &self.draw_view_layout,
            shadow_layout,
            source,
            self.unclipped,
        )?;
        self.gbuffer = Some(g);
        self.shadow = Some(s);
        self.source = source.to_string();
        Ok(())
    }

    /// Rebuilds the cull pipelines from new `vegetation_cull.wgsl` source.
    pub(crate) fn reload_cull(
        &mut self,
        device: &wgpu::Device,
        source: &str,
    ) -> Result<(), String> {
        self.cull_pipelines = Some(build_cull(device, &self.cull_layout, source)?);
        self.cull_source = source.to_string();
        Ok(())
    }
}

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn build_cull(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    source: &str,
) -> Result<CullPipelines, String> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vegetation_cull.wgsl"),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("vegetation cull"),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    let make = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let pipelines = CullPipelines {
        reset: make("reset"),
        count: make("count"),
        prefix: make("prefix"),
        write: make("write"),
    };
    match pollster::block_on(scope.pop()) {
        None => Ok(pipelines),
        Some(error) => Err(error.to_string()),
    }
}

/// The G-buffer pipeline (the terrain's targets and depth test, back faces culled) and the
/// shadow pipeline (the cascade layers' format, front faces culled so the maps store back faces
/// as the terrain's do, unclipped depth or pancaking, D37), in one validation scope.
fn build_draw(
    device: &wgpu::Device,
    draw_layout: &wgpu::BindGroupLayout,
    draw_view_layout: &wgpu::BindGroupLayout,
    shadow_layout: &wgpu::BindGroupLayout,
    source: &str,
    unclipped: bool,
) -> Result<(wgpu::RenderPipeline, wgpu::RenderPipeline), String> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vegetation.wgsl"),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
    });
    let gbuffer_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("vegetation gbuffer"),
        bind_group_layouts: &[Some(draw_layout), Some(draw_view_layout)],
        immediate_size: 0,
    });
    let gbuffer = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("vegetation gbuffer"),
        layout: Some(&gbuffer_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(DEPTH_COMPARE),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[
                Some(wgpu::ColorTargetState {
                    format: GBUFFER_ALBEDO_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: GBUFFER_NORMAL_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ],
        }),
        multiview_mask: None,
        cache: None,
    });
    let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("vegetation shadow"),
        bind_group_layouts: &[
            Some(draw_layout),
            Some(draw_view_layout),
            Some(shadow_layout),
        ],
        immediate_size: 0,
    });
    let constants = [("PANCAKE", if unclipped { 0.0 } else { 1.0 })];
    let shadow = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("vegetation shadow"),
        layout: Some(&shadow_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_shadow"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &constants,
                ..Default::default()
            },
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Front),
            unclipped_depth: unclipped,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: SHADOW_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: None,
        multiview_mask: None,
        cache: None,
    });
    match pollster::block_on(scope.pop()) {
        None => Ok((gbuffer, shadow)),
        Some(error) => Err(error.to_string()),
    }
}

#[cfg(test)]
mod tests;
