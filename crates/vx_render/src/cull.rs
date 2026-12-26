//! GPU frustum and horizon culling and index compaction (D10, D19, D22, D23) and the non blocking
//! readback of the culling counters. Two compute entry points in `assets/shaders/terrain_cull.wgsl`:
//! `cull` runs one thread per chunk slot, tests the chunk's own box (32 of its voxels on a side)
//! against the frustum and the planet's occluder sphere, and appends visible chunks to a list
//! while reserving their regular range plus the transition ranges of their masked faces with one
//! atomic add; `compact` runs one workgroup per visible chunk and copies those ranges, rebased by
//! the chunk's vertex base, into the compacted index buffer.
//!
//! Several views cull in one compute pass (D37: the main view, or the shadow cascades of a
//! frame): each view has its own counters, visible list and region of the compacted buffer, so
//! the cascades' culls and compactions run back to back and their depth passes follow, one pass
//! boundary for all of them. The main view's region is the whole buffer; the cascades' regions
//! split it into equal parts and are drawn before the main view culls over them.

use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use bytemuck::{Pod, Zeroable};
#[cfg(test)]
use glam::Vec3;
use glam::{Mat4, Vec4};

use crate::CullStats;

/// Built in copy of `assets/shaders/terrain_cull.wgsl`; the engine replaces it on hot reload.
pub(crate) const CULL_WGSL: &str = include_str!("../../../assets/shaders/terrain_cull.wgsl");

/// Threads per workgroup of the `cull` entry point; matches `CULL_WORKGROUP_SIZE` in the shader.
pub(crate) const CULL_WORKGROUP_SIZE: u32 = 64;
/// Chunk slots addressable by the 16 bits in a packed vertex (D14).
/// One below the u16 range: the compaction pass dispatches one workgroup per visible chunk and
/// `max_compute_workgroups_per_dimension` is 65535.
pub(crate) const MAX_SLOTS: usize = (1 << 16) - 1;
/// `ChunkEntry::flags` bit 0: the slot holds a mesh whose placement is visible.
pub(crate) const FLAG_VISIBLE: u32 = 1;
/// `ChunkEntry::flags` bits 8 to 13 hold the transition mask, bit `8 + face`.
pub(crate) const CHUNK_MASK_SHIFT: u32 = 8;
/// Relative slack of the horizon test; matches `HORIZON_MARGIN` in the shader.
#[cfg(test)]
pub(crate) const HORIZON_MARGIN: f32 = 1.0e-4;

/// Matches `struct Counters` in `terrain_cull.wgsl`: indexed indirect draw arguments
/// (`wgpu::util::DrawIndexedIndirectArgs` layout) followed by the indirect dispatch arguments of
/// the compact pass (`wgpu::util::DispatchIndirectArgs` layout).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub(crate) struct Counters {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub base_vertex: i32,
    pub first_instance: u32,
    pub group_count_x: u32,
    pub group_count_y: u32,
    pub group_count_z: u32,
}

const _: () = assert!(size_of::<Counters>() == 32);
const _: () = assert!(size_of::<Counters>().is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT as usize));

/// Byte offset of the dispatch arguments inside [`Counters`].
pub(crate) const DISPATCH_ARGS_OFFSET: u64 = std::mem::offset_of!(Counters, group_count_x) as u64;
const _: () = assert!(DISPATCH_ARGS_OFFSET == 20);
const _: () = assert!(DISPATCH_ARGS_OFFSET.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT));

impl Counters {
    /// State at the start of a frame: nothing visible, one instance, one workgroup row.
    pub(crate) const RESET: Self = Self {
        index_count: 0,
        instance_count: 1,
        first_index: 0,
        base_vertex: 0,
        first_instance: 0,
        group_count_x: 0,
        group_count_y: 1,
        group_count_z: 1,
    };
}

/// Matches `struct Visible` in `terrain_cull.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub(crate) struct VisibleEntry {
    pub slot: u32,
    pub dst: u32,
}

const _: () = assert!(size_of::<VisibleEntry>() == 8);

/// Matches `struct CullView` in `terrain_cull.wgsl`: one view the cull pass tests the chunks
/// against, bound at a dynamic offset so the one pipeline serves the main view (slot 0) and each
/// shadow cascade (D37).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct CullView {
    /// Planes as (normal, distance), inside positive ([`frustum_planes`], [`light_planes`] and
    /// a cascade's receiver planes); unused ones are [`PASS_PLANE`].
    pub planes: ViewPlanes,
    /// x: 1 when the horizon test applies (the main view), 0 for a shadow cascade. y and z: only
    /// the slots `s` with `s % y == z` are culled when y is above 1, a part of the far
    /// cascade's back layer (D37); every slot with y 0 or 1. w: for the main view
    /// [`FADE_VIEW`], the slot of its crossfade list (M4.8 S), else 0.
    pub flags: [u32; 4],
    /// x: the view's slot, which picks its counters and visible list. y: first index of its
    /// region of the compacted buffer. z: indices the region holds. w: for the main view the
    /// length of the crossfade list after its region, else 0. Written by
    /// [`CullPass::write_view`].
    pub region: [u32; 4],
}

const _: () = assert!(size_of::<CullView>() == 224);

/// Planes a cull view holds: the six of a frustum or light box and up to six more that bound a
/// shadow cascade's casters to the receivers it serves (M4.7). Matches `VIEW_PLANES` in
/// `terrain_cull.wgsl` and `vegetation_cull.wgsl`.
pub(crate) const VIEW_PLANES: usize = 12;
/// A cull view's planes.
pub(crate) type ViewPlanes = [[f32; 4]; VIEW_PLANES];
/// A plane every point passes, filling the unused entries of [`ViewPlanes`].
pub(crate) const PASS_PLANE: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

/// `planes` followed by [`PASS_PLANE`]s; planes past [`VIEW_PLANES`] are dropped, which only
/// keeps more of the view.
pub(crate) fn view_planes(planes: &[[f32; 4]]) -> ViewPlanes {
    let mut out = [PASS_PLANE; VIEW_PLANES];
    for (o, p) in out.iter_mut().zip(planes) {
        *o = *p;
    }
    out
}

impl CullView {
    /// The view of `planes` over every slot, with the horizon test when `horizon` is set.
    pub(crate) fn new(planes: &[[f32; 4]], horizon: bool) -> Self {
        Self {
            planes: view_planes(planes),
            flags: [u32::from(horizon), 0, 0, 0],
            region: [0; 4],
        }
    }

    /// The same view over the slots `s` with `s % of == index` only.
    pub(crate) fn with_slots(mut self, of: u32, index: u32) -> Self {
        self.flags[1] = of;
        self.flags[2] = index;
        self
    }
}

/// Byte distance between two views in the view buffer: the largest
/// `min_uniform_buffer_offset_alignment` a device may require (the WebGPU default).
pub(crate) const CULL_VIEW_STRIDE: u64 = 256;
const _: () = assert!(CULL_VIEW_STRIDE >= size_of::<CullView>() as u64);
/// Views the buffer holds: the main view and one per shadow cascade.
pub(crate) const CULL_VIEWS: u64 = 1 + vx_core::shadow::MAX_CASCADES as u64;
/// Slot of the main view.
pub(crate) const MAIN_VIEW: u32 = 0;
/// The view slot of the main view's chunks in a level change crossfade (M4.8 S): culled with the
/// main view into their own list at the end of its region, drawn with the discarding pipeline.
pub(crate) const FADE_VIEW: u32 = CULL_VIEWS as u32;
/// View slots: the cull views and the crossfade's list.
const CULL_SLOTS: u64 = CULL_VIEWS + 1;
/// Share of the main view's region kept for the crossfade's list; a chunk that does not fit
/// draws in the main list without its dither.
const FADE_REGION_DIVISOR: u32 = 8;

/// Frustum planes as (normal, distance) with the inside positive, extracted from the clip matrix
/// (Gribb and Hartmann 2001, "Fast Extraction of Viewing Frustum Planes from the World-View-
/// Projection Matrix"). With reverse-Z and an infinite far plane (D4) the clip condition
/// `0 <= z` always holds, so the near plane is `z <= w` and the sixth plane always passes.
/// The planes apply to camera relative positions in the axes of the rotation only view matrix
/// that `view_proj` ends in, as the cull pass uses them.
pub fn frustum_planes(view_proj: Mat4) -> [[f32; 4]; 6] {
    let r0 = view_proj.row(0);
    let r1 = view_proj.row(1);
    let r2 = view_proj.row(2);
    let r3 = view_proj.row(3);
    let normalize = |p: Vec4| {
        let length = p.truncate().length();
        if length > 0.0 { p / length } else { p }
    };
    [
        normalize(r3 + r0).to_array(),
        normalize(r3 - r0).to_array(),
        normalize(r3 + r1).to_array(),
        normalize(r3 - r1).to_array(),
        normalize(r3 - r2).to_array(),
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// Culling planes of a shadow cascade (D37) from its camera relative light view projection
/// (orthographic, depth 0 on the light's side to 1 far, `w` of 1): the four sides and the far
/// plane of the light's box, and the near plane moved `reach_depth` depth units further towards
/// the light so casters between the light and the box are kept. Inside positive, as
/// [`frustum_planes`]; the planes apply to the camera relative chunk boxes of the cull pass.
pub(crate) fn light_planes(view_proj: Mat4, reach_depth: f32) -> [[f32; 4]; 6] {
    let r0 = view_proj.row(0);
    let r1 = view_proj.row(1);
    let r2 = view_proj.row(2);
    let r3 = view_proj.row(3);
    let normalize = |p: Vec4| {
        let length = p.truncate().length();
        if length > 0.0 { p / length } else { p }
    };
    [
        normalize(r3 + r0).to_array(),
        normalize(r3 - r0).to_array(),
        normalize(r3 + r1).to_array(),
        normalize(r3 - r1).to_array(),
        normalize(r3 - r2).to_array(),
        normalize(r2 + r3 * reach_depth.max(0.0)).to_array(),
    ]
}

/// CPU mirror of `aabb_inside` in `terrain_cull.wgsl` (positive vertex test), for tests.
#[cfg(test)]
pub(crate) fn aabb_visible(planes: &[[f32; 4]; 6], min_m: Vec3, max_m: Vec3) -> bool {
    planes.iter().all(|plane| {
        let n = Vec3::new(plane[0], plane[1], plane[2]);
        let corner = Vec3::select(n.cmpgt(Vec3::ZERO), max_m, min_m);
        n.dot(corner) + plane[3] >= 0.0
    })
}

/// CPU mirror of `horizon_hidden` in `terrain_cull.wgsl`, for tests: whether the camera relative
/// box lies entirely behind the occluder sphere at `centre_m` (camera relative) of `radius_m`.
#[cfg(test)]
pub(crate) fn horizon_hidden(centre_m: Vec3, radius_m: f32, min_m: Vec3, max_m: Vec3) -> bool {
    let d = centre_m.length();
    if radius_m <= 0.0 || d <= radius_m {
        return false;
    }
    let inv_d = 1.0 / d;
    let c = centre_m * inv_d;
    let rs = radius_m * inv_d;
    let h2 = (1.0 - rs) * (1.0 + rs);
    let plane = h2 * (1.0 + HORIZON_MARGIN);
    (0..8).all(|i| {
        let pick = glam::BVec3::new(i & 1 != 0, i & 2 != 0, i & 4 != 0);
        let p = Vec3::select(pick, max_m, min_m) * inv_d;
        let pc = p.dot(c);
        pc > plane && pc * pc > plane * p.dot(p)
    })
}

const MAP_PENDING: u8 = 0;
const MAP_OK: u8 = 1;
const MAP_FAILED: u8 = 2;

#[derive(Clone, Copy, PartialEq, Eq)]
enum SlotState {
    Free,
    Copied,
    Mapping,
}

struct ReadbackSlot {
    buffer: wgpu::Buffer,
    mapped: Arc<AtomicU8>,
    frame: u64,
    state: SlotState,
}

/// Three readback buffers so a frame's copy never waits for an earlier map to finish; a frame
/// with no free buffer skips its readback and the statistics simply age.
struct ReadbackRing {
    slots: Vec<ReadbackSlot>,
    /// The main view's counters and its crossfade list's (M4.8 S), and the frame they are of.
    latest: Option<([Counters; 2], u64)>,
}

const READBACK_RING: usize = 3;

impl ReadbackRing {
    fn new(device: &wgpu::Device) -> Self {
        let slots = (0..READBACK_RING)
            .map(|i| ReadbackSlot {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("terrain counters readback {i}")),
                    size: size_of::<[Counters; 2]>() as u64,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                mapped: Arc::new(AtomicU8::new(MAP_PENDING)),
                frame: 0,
                state: SlotState::Free,
            })
            .collect();
        Self {
            slots,
            latest: None,
        }
    }

    fn encode_copy(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        counters: &wgpu::Buffer,
        frame: u64,
    ) {
        let Some(slot) = self.slots.iter_mut().find(|s| s.state == SlotState::Free) else {
            return;
        };
        let size = size_of::<Counters>() as u64;
        for (k, view) in [MAIN_VIEW, FADE_VIEW].into_iter().enumerate() {
            let offset = CullPass::draw_args_offset(view);
            encoder.copy_buffer_to_buffer(counters, offset, &slot.buffer, k as u64 * size, size);
        }
        slot.frame = frame;
        slot.state = SlotState::Copied;
    }

    fn after_submit(&mut self) {
        for slot in self
            .slots
            .iter_mut()
            .filter(|s| s.state == SlotState::Copied)
        {
            slot.mapped.store(MAP_PENDING, Ordering::Release);
            let flag = slot.mapped.clone();
            slot.buffer
                .map_async(wgpu::MapMode::Read, .., move |result| {
                    flag.store(
                        if result.is_ok() { MAP_OK } else { MAP_FAILED },
                        Ordering::Release,
                    );
                });
            slot.state = SlotState::Mapping;
        }
    }

    /// Collects finished maps. Never waits: `PollType::Poll` only fires callbacks of completed
    /// submissions.
    fn poll(&mut self, device: &wgpu::Device) {
        if !self.slots.iter().any(|s| s.state == SlotState::Mapping) {
            return;
        }
        let _ = device.poll(wgpu::PollType::Poll);
        for slot in self
            .slots
            .iter_mut()
            .filter(|s| s.state == SlotState::Mapping)
        {
            match slot.mapped.load(Ordering::Acquire) {
                MAP_PENDING => {}
                MAP_OK => {
                    let counters = {
                        match slot.buffer.get_mapped_range(..) {
                            Ok(view) => Some(*bytemuck::from_bytes::<[Counters; 2]>(&view)),
                            Err(_) => None,
                        }
                    };
                    slot.buffer.unmap();
                    slot.state = SlotState::Free;
                    if let Some(counters) = counters
                        && self.latest.is_none_or(|(_, frame)| frame < slot.frame)
                    {
                        self.latest = Some((counters, slot.frame));
                    }
                }
                _ => {
                    tracing::warn!("terrain counters readback failed to map");
                    // A failed map leaves the buffer unmapped, so no unmap here.
                    slot.state = SlotState::Free;
                }
            }
        }
    }
}

/// Owns the culling pipelines, their buffers and bind groups. The chunk table and frame uniform
/// belong to the terrain pass and are rebound here when the table buffer grows.
pub(crate) struct CullPass {
    shared_layout: wgpu::BindGroupLayout,
    cull_pipeline_layout: wgpu::PipelineLayout,
    compact_pipeline_layout: wgpu::PipelineLayout,
    /// Writes [`Counters::RESET`] (with the view's region as the first index) at the start of a
    /// view's cull: several views cull in one encoder (D37), and queue writes all land before
    /// it.
    reset_pipeline: wgpu::ComputePipeline,
    cull_pipeline: wgpu::ComputePipeline,
    compact_pipeline: wgpu::ComputePipeline,
    /// [`CULL_VIEWS`] counters, the main view's first.
    counters: wgpu::Buffer,
    /// [`CULL_VIEWS`] visible lists of [`MAX_SLOTS`] entries, the main view's first.
    visible: wgpu::Buffer,
    compacted: wgpu::Buffer,
    /// Indices of the compacted buffer, the main view's region.
    compacted_indices: u32,
    /// [`CULL_VIEWS`] views at [`CULL_VIEW_STRIDE`], bound at group 1 binding 1 with a dynamic
    /// offset.
    views: wgpu::Buffer,
    shared_bind_group: wgpu::BindGroup,
    counters_bind_group: wgpu::BindGroup,
    /// The view buffer alone, the compaction's group 1: the compaction dispatches indirectly
    /// from the counters, which its usage scope cannot also hold as storage.
    view_bind_group: wgpu::BindGroup,
    compact_bind_group: wgpu::BindGroup,
    readback: ReadbackRing,
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl CullPass {
    pub(crate) fn new(
        device: &wgpu::Device,
        uniform: &wgpu::Buffer,
        uniform_size: u64,
        chunk_table: &wgpu::Buffer,
        index_pool: &wgpu::Buffer,
        index_bytes: usize,
    ) -> Self {
        let shared_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain cull shared"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(uniform_size),
                    },
                    count: None,
                },
                storage_entry(1, true),
                storage_entry(2, false),
            ],
        });
        let counters_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain cull counters"),
            entries: &[
                storage_entry(0, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(size_of::<CullView>() as u64),
                    },
                    count: None,
                },
            ],
        });
        let view_entry = wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: wgpu::BufferSize::new(size_of::<CullView>() as u64),
            },
            count: None,
        };
        let view_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain compact view"),
            entries: &[view_entry],
        });
        let compact_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain compact"),
            entries: &[storage_entry(0, true), storage_entry(1, false)],
        });
        let cull_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("terrain cull"),
            bind_group_layouts: &[Some(&shared_layout), Some(&counters_layout)],
            immediate_size: 0,
        });
        // The compaction dispatches indirectly from the counters buffer, which its usage scope
        // cannot also bind as storage, so its group 1 holds the view alone.
        let compact_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("terrain compact"),
                bind_group_layouts: &[
                    Some(&shared_layout),
                    Some(&view_layout),
                    Some(&compact_layout),
                ],
                immediate_size: 0,
            });
        let (reset_pipeline, cull_pipeline, compact_pipeline) = build_pipelines(
            device,
            &cull_pipeline_layout,
            &compact_pipeline_layout,
            CULL_WGSL,
        )
        .expect("the built in terrain cull shader must compile");

        let counters = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain counters"),
            size: CULL_SLOTS * size_of::<Counters>() as u64,
            usage: wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let visible = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain visible lists"),
            size: CULL_SLOTS * (MAX_SLOTS * size_of::<VisibleEntry>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        // The sum of visible index counts never exceeds the index pool, so the compacted copy is
        // the pool's size. COPY_SRC lets tests and tools read it back.
        let compacted = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain compacted indices"),
            size: index_bytes as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDEX
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let views = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain cull views"),
            size: CULL_SLOTS * CULL_VIEW_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shared_bind_group =
            shared_bind_group(device, &shared_layout, uniform, chunk_table, &visible);
        let counters_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("terrain cull counters"),
            layout: &counters_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: counters.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &views,
                        offset: 0,
                        size: wgpu::BufferSize::new(size_of::<CullView>() as u64),
                    }),
                },
            ],
        });
        let view_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("terrain compact view"),
            layout: &view_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &views,
                    offset: 0,
                    size: wgpu::BufferSize::new(size_of::<CullView>() as u64),
                }),
            }],
        });
        let compact_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("terrain compact"),
            layout: &compact_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: index_pool.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: compacted.as_entire_binding(),
                },
            ],
        });
        Self {
            shared_layout,
            cull_pipeline_layout,
            compact_pipeline_layout,
            reset_pipeline,
            cull_pipeline,
            compact_pipeline,
            counters,
            visible,
            compacted,
            compacted_indices: u32::try_from(index_bytes / size_of::<u32>()).unwrap_or(u32::MAX),
            views,
            shared_bind_group,
            counters_bind_group,
            view_bind_group,
            compact_bind_group,
            readback: ReadbackRing::new(device),
        }
    }

    /// Queues `view` into slot `index` of the view buffer ([`MAIN_VIEW`] for the camera, one per
    /// shadow cascade after it) with the slot's region of the compacted buffer; lands before the
    /// frame's commands.
    pub(crate) fn write_view(&self, queue: &wgpu::Queue, index: u32, view: &CullView) {
        debug_assert!(u64::from(index) < CULL_SLOTS);
        let mut view = CullView {
            region: self.region(index),
            ..*view
        };
        if index == MAIN_VIEW {
            view.flags[3] = FADE_VIEW;
        }
        queue.write_buffer(
            &self.views,
            u64::from(index) * CULL_VIEW_STRIDE,
            bytemuck::bytes_of(&view),
        );
    }

    /// The region of the compacted buffer of view slot `index`, in whole triangles: for the
    /// main view the whole buffer less the crossfade's list at its end (`w` that list's length),
    /// one of `CULL_VIEWS - 1` equal parts for a cascade.
    pub(crate) fn region(&self, index: u32) -> [u32; 4] {
        let fade = self.compacted_indices / FADE_REGION_DIVISOR / 3 * 3;
        let main = (self.compacted_indices - fade) / 3 * 3;
        if index == MAIN_VIEW {
            return [index, 0, main, fade];
        }
        if index == FADE_VIEW {
            return [index, main, fade, 0];
        }
        let part = self.compacted_indices / (CULL_VIEWS as u32 - 1) / 3 * 3;
        [index, (index - 1) * part, part, 0]
    }

    /// Byte offset of view slot `index`'s indexed indirect draw arguments in
    /// [`CullPass::counters`].
    pub(crate) fn draw_args_offset(index: u32) -> u64 {
        u64::from(index) * size_of::<Counters>() as u64
    }

    /// Rebuilds the bind group that references the chunk table after the table buffer grew.
    pub(crate) fn rebind_chunk_table(
        &mut self,
        device: &wgpu::Device,
        uniform: &wgpu::Buffer,
        chunk_table: &wgpu::Buffer,
    ) {
        self.shared_bind_group = shared_bind_group(
            device,
            &self.shared_layout,
            uniform,
            chunk_table,
            &self.visible,
        );
    }

    pub(crate) fn reload(&mut self, device: &wgpu::Device, source: &str) -> Result<(), String> {
        let (reset, cull, compact) = build_pipelines(
            device,
            &self.cull_pipeline_layout,
            &self.compact_pipeline_layout,
            source,
        )?;
        self.reset_pipeline = reset;
        self.cull_pipeline = cull;
        self.compact_pipeline = compact;
        Ok(())
    }

    pub(crate) fn counters(&self) -> &wgpu::Buffer {
        &self.counters
    }

    pub(crate) fn compacted(&self) -> &wgpu::Buffer {
        &self.compacted
    }

    #[cfg(test)]
    pub(crate) fn visible(&self) -> &wgpu::Buffer {
        &self.visible
    }

    /// Queued before the frame's commands, so the GPU sees zeroed counters when `cull` runs.
    pub(crate) fn reset_counters(&self, queue: &wgpu::Queue) {
        queue.write_buffer(&self.counters, 0, bytemuck::bytes_of(&Counters::RESET));
    }

    /// Culls the chunk table against view slot `view` (written by [`CullPass::write_view`]) and
    /// compacts the visible indices.
    pub(crate) fn encode(&self, encoder: &mut wgpu::CommandEncoder, slot_count: u32, view: u32) {
        self.encode_views(encoder, slot_count, &[view]);
    }

    /// Culls the chunk table against each of the view slots `views` and compacts each view's
    /// indices into its region, all in one compute pass: per view a reset and a cull dispatch,
    /// then per view a compaction, each dispatch its own usage scope. On the M1 a boundary
    /// between dependent passes costs about a quarter of a millisecond (measured with the
    /// shadow cascades, D37), so the cascades of a frame share one.
    pub(crate) fn encode_views(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        slot_count: u32,
        views: &[u32],
    ) {
        profiling::scope!("terrain cull");
        if views.is_empty() {
            return;
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("terrain cull"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &self.shared_bind_group, &[]);
        // The main view's cull also fills the crossfade's list, which starts empty with it.
        let mut compacts = views.to_vec();
        if views.contains(&MAIN_VIEW) {
            compacts.push(FADE_VIEW);
            let offset = (u64::from(FADE_VIEW) * CULL_VIEW_STRIDE) as u32;
            pass.set_bind_group(1, &self.counters_bind_group, &[offset]);
            pass.set_pipeline(&self.reset_pipeline);
            pass.dispatch_workgroups(1, 1, 1);
        }
        for &view in views {
            debug_assert!(u64::from(view) < CULL_VIEWS);
            let offset = (u64::from(view) * CULL_VIEW_STRIDE) as u32;
            pass.set_bind_group(1, &self.counters_bind_group, &[offset]);
            pass.set_pipeline(&self.reset_pipeline);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(&self.cull_pipeline);
            pass.dispatch_workgroups(slot_count.div_ceil(CULL_WORKGROUP_SIZE), 1, 1);
        }
        pass.set_pipeline(&self.compact_pipeline);
        pass.set_bind_group(2, &self.compact_bind_group, &[]);
        for &view in &compacts {
            let offset = (u64::from(view) * CULL_VIEW_STRIDE) as u32;
            pass.set_bind_group(1, &self.view_bind_group, &[offset]);
            pass.dispatch_workgroups_indirect(
                &self.counters,
                Self::draw_args_offset(view) + DISPATCH_ARGS_OFFSET,
            );
        }
    }

    /// Encoded after the draw so the copy sees the frame's final counters.
    pub(crate) fn encode_readback(&mut self, encoder: &mut wgpu::CommandEncoder, frame: u64) {
        profiling::scope!("terrain cull readback");
        self.readback.encode_copy(encoder, &self.counters, frame);
    }

    pub(crate) fn after_submit(&mut self) {
        self.readback.after_submit();
    }

    pub(crate) fn poll_readback(&mut self, device: &wgpu::Device) {
        profiling::scope!("terrain cull readback");
        self.readback.poll(device);
    }

    /// GPU bytes of the cull's own buffers, fixed at creation: the per view counters, visible
    /// lists and cull views, and the counter readbacks (D46). The compacted indices count with
    /// the terrain pools.
    pub(crate) fn bytes() -> usize {
        let per_view = size_of::<Counters>()
            + MAX_SLOTS * size_of::<VisibleEntry>()
            + CULL_VIEW_STRIDE as usize;
        CULL_SLOTS as usize * per_view + READBACK_RING * size_of::<[Counters; 2]>()
    }

    pub(crate) fn cull_stats(&self, frame_now: u64) -> Option<CullStats> {
        self.readback.latest.map(|([main, fade], frame)| CullStats {
            visible_chunks: main.group_count_x + fade.group_count_x,
            triangles: (main.index_count + fade.index_count) / 3,
            fading_triangles: fade.index_count / 3,
            frames_old: frame_now.saturating_sub(frame).min(u64::from(u32::MAX)) as u32,
        })
    }
}

fn shared_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform: &wgpu::Buffer,
    chunk_table: &wgpu::Buffer,
    visible: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("terrain cull shared"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: chunk_table.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: visible.as_entire_binding(),
            },
        ],
    })
}

/// Builds the three compute pipelines inside one validation error scope so a bad edit to any
/// entry point keeps every previous pipeline (engineering rule 9).
fn build_pipelines(
    device: &wgpu::Device,
    cull_layout: &wgpu::PipelineLayout,
    compact_layout: &wgpu::PipelineLayout,
    source: &str,
) -> Result<
    (
        wgpu::ComputePipeline,
        wgpu::ComputePipeline,
        wgpu::ComputePipeline,
    ),
    String,
> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("terrain_cull.wgsl"),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
    });
    let reset = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("terrain counters reset"),
        layout: Some(cull_layout),
        module: &module,
        entry_point: Some("reset"),
        compilation_options: Default::default(),
        cache: None,
    });
    let cull = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("terrain cull"),
        layout: Some(cull_layout),
        module: &module,
        entry_point: Some("cull"),
        compilation_options: Default::default(),
        cache: None,
    });
    let compact = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("terrain compact"),
        layout: Some(compact_layout),
        module: &module,
        entry_point: Some("compact"),
        compilation_options: Default::default(),
        cache: None,
    });
    // wgpu-core resolves error scopes synchronously on native, so this returns immediately.
    match pollster::block_on(scope.pop()) {
        None => Ok((reset, cull, compact)),
        Some(error) => Err(error.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vx_core::Projection;

    const FOV: f32 = std::f32::consts::FRAC_PI_3;
    const NEAR: f32 = 0.05;

    fn planes() -> [[f32; 4]; 6] {
        frustum_planes(Projection::reverse_z_infinite(FOV, 16.0 / 9.0, NEAR))
    }

    fn point_passes(planes: &[[f32; 4]; 6], p: Vec3) -> [bool; 6] {
        std::array::from_fn(|i| {
            let plane = planes[i];
            Vec3::new(plane[0], plane[1], plane[2]).dot(p) + plane[3] >= 0.0
        })
    }

    #[test]
    fn a_point_ahead_passes_every_plane() {
        assert_eq!(
            point_passes(&planes(), Vec3::new(0.0, 0.0, -10.0)),
            [true; 6]
        );
    }

    #[test]
    fn a_point_behind_the_camera_fails_the_near_plane() {
        let result = point_passes(&planes(), Vec3::new(0.0, 0.0, 5.0));
        assert!(!result[4], "near plane must reject {result:?}");
        assert!(result[5], "the far plane always passes");
        let just_inside = point_passes(&planes(), Vec3::new(0.0, 0.0, -2.0 * NEAR));
        assert!(just_inside[4]);
        let just_outside = point_passes(&planes(), Vec3::new(0.0, 0.0, -0.5 * NEAR));
        assert!(!just_outside[4]);
    }

    #[test]
    fn a_point_far_to_the_side_fails_a_side_plane() {
        let planes = planes();
        let right = point_passes(&planes, Vec3::new(1000.0, 0.0, -10.0));
        assert!(right[0] && !right[1], "{right:?}");
        let left = point_passes(&planes, Vec3::new(-1000.0, 0.0, -10.0));
        assert!(!left[0] && left[1], "{left:?}");
        let above = point_passes(&planes, Vec3::new(0.0, 1000.0, -10.0));
        assert!(above[2] && !above[3], "{above:?}");
        let below = point_passes(&planes, Vec3::new(0.0, -1000.0, -10.0));
        assert!(!below[2] && below[3], "{below:?}");
    }

    #[test]
    fn a_box_straddling_a_plane_is_visible() {
        let planes = planes();
        assert!(aabb_visible(
            &planes,
            Vec3::new(-5.0, -5.0, -20.0),
            Vec3::new(5.0, 5.0, 10.0)
        ));
        assert!(aabb_visible(
            &planes,
            Vec3::new(5.0, -5.0, -20.0),
            Vec3::new(2000.0, 5.0, -10.0)
        ));
        assert!(!aabb_visible(
            &planes,
            Vec3::new(-5.0, -5.0, 1.0),
            Vec3::new(5.0, 5.0, 10.0)
        ));
        assert!(!aabb_visible(
            &planes,
            Vec3::new(1000.0, -5.0, -20.0),
            Vec3::new(2000.0, 5.0, -10.0)
        ));
    }

    #[test]
    fn planes_are_unit_length_except_the_far_plane() {
        for (i, plane) in planes().iter().enumerate().take(5) {
            let n = Vec3::new(plane[0], plane[1], plane[2]).length();
            assert!((n - 1.0).abs() < 1.0e-5, "plane {i} has length {n}");
        }
        assert_eq!(planes()[5], [0.0, 0.0, 0.0, 1.0]);
    }

    /// Whether the segment from the camera (origin) to `p` passes through the ball, in f64.
    fn segment_hits_ball(p: glam::DVec3, centre: glam::DVec3, radius: f64) -> bool {
        let t = (p.dot(centre) / p.length_squared()).clamp(0.0, 1.0);
        (p * t - centre).length() < radius
    }

    #[test]
    fn horizon_test_is_conservative() {
        // A small linear congruential generator keeps the test deterministic without a dependency.
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut hidden = 0;
        for case in 0..20_000 {
            let radius = 1_000.0 + next() * 50_000.0;
            let altitude = radius * (0.0001 + next() * if case % 2 == 0 { 0.1 } else { 20.0 });
            let centre = glam::DVec3::new(0.0, -(radius + altitude), 0.0);
            let extent = 32.0 * 2f64.powi((next() * 8.0) as i32);
            let reach = 3.0 * (radius + altitude);
            let min = glam::DVec3::new(
                (next() - 0.5) * reach,
                (next() - 0.9) * reach,
                (next() - 0.5) * reach,
            );
            let max = min + extent;
            if !horizon_hidden(
                centre.as_vec3(),
                radius as f32,
                min.as_vec3(),
                max.as_vec3(),
            ) {
                continue;
            }
            hidden += 1;
            for i in 0..8 {
                let pick = glam::BVec3::new(i & 1 != 0, i & 2 != 0, i & 4 != 0);
                let corner = glam::DVec3::select(pick, max, min);
                assert!(
                    segment_hits_ball(corner, centre, radius),
                    "case {case}: corner {corner} of a culled box is visible past a ball of \
                     radius {radius} at {centre}"
                );
            }
        }
        assert!(hidden > 1_000, "only {hidden} boxes were hidden");
    }

    #[test]
    fn horizon_test_is_off_without_an_occluder_or_inside_it() {
        let behind = (
            Vec3::new(-1.0, -30_000.0, -1.0),
            Vec3::new(1.0, -29_000.0, 1.0),
        );
        let centre = Vec3::new(0.0, -20_000.0, 0.0);
        assert!(horizon_hidden(centre, 10_000.0, behind.0, behind.1));
        assert!(!horizon_hidden(centre, 0.0, behind.0, behind.1));
        assert!(!horizon_hidden(centre, -5.0, behind.0, behind.1));
        assert!(!horizon_hidden(centre, 25_000.0, behind.0, behind.1));
        let at_camera = (Vec3::splat(-1.0), Vec3::splat(1.0));
        assert!(!horizon_hidden(centre, 10_000.0, at_camera.0, at_camera.1));
    }

    #[test]
    fn cull_view_layout_matches_the_wgsl() {
        let (size, offsets) = crate::atmosphere::tests::wgsl_struct_layout(CULL_WGSL, "CullView");
        assert_eq!(size as usize, size_of::<CullView>());
        assert_eq!(
            offsets,
            [
                std::mem::offset_of!(CullView, planes),
                std::mem::offset_of!(CullView, flags),
                std::mem::offset_of!(CullView, region),
            ]
            .map(|o| o as u32)
        );
        let main = CullView::new(&planes(), true);
        assert_eq!(main.flags, [1, 0, 0, 0]);
        assert_eq!(main.region, [0; 4], "written by CullPass::write_view");
        assert_eq!(CullView::new(&planes(), false).flags[0], 0);
        assert_eq!(
            CullView::new(&planes(), false).with_slots(8, 3).flags,
            [0, 8, 3, 0]
        );
        assert_eq!(main.planes[6..], [PASS_PLANE; VIEW_PLANES - 6]);
    }

    #[test]
    fn counters_reset_matches_the_indirect_argument_layouts() {
        let draw: wgpu::util::DrawIndexedIndirectArgs = wgpu::util::DrawIndexedIndirectArgs {
            index_count: 0,
            instance_count: 1,
            first_index: 0,
            base_vertex: 0,
            first_instance: 0,
        };
        let dispatch = wgpu::util::DispatchIndirectArgs { x: 0, y: 1, z: 1 };
        let bytes = bytemuck::bytes_of(&Counters::RESET);
        assert_eq!(&bytes[..20], draw.as_bytes());
        assert_eq!(&bytes[20..], dispatch.as_bytes());
    }

    /// How an overflowing range gives its reservation up in the model of
    /// [`a_region_overflow_leaves_no_unwritten_index_in_any_order`].
    #[derive(Clone, Copy, PartialEq)]
    enum Overflow {
        /// `terrain_cull.wgsl`: the range crossing the end clamps the count to its start.
        ClampAtTheCrossing,
        /// Before the review fix: every overflowing range subtracts its count again.
        Subtract,
    }

    /// The final count and the written ranges of one schedule of `counts` reserving a region of
    /// `capacity` indices: each thread's add, then its finish (a write when its range fits, else
    /// `overflow`), interleaved in the order a seeded generator picks.
    fn reserve(
        counts: &[u32],
        capacity: u32,
        overflow: Overflow,
        seed: u64,
    ) -> (u32, Vec<(u32, u32)>) {
        let mut state = seed | 1;
        let mut next = move |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n as u64) as usize
        };
        let mut counter = 0u32;
        let mut reserved: Vec<Option<u32>> = vec![None; counts.len()];
        let mut pending: Vec<usize> = (0..counts.len()).collect();
        let mut written = Vec::new();
        while !pending.is_empty() {
            let k = next(pending.len());
            let t = pending[k];
            match reserved[t] {
                None => {
                    reserved[t] = Some(counter);
                    counter += counts[t];
                }
                Some(dst) => {
                    pending.swap_remove(k);
                    if dst + counts[t] <= capacity {
                        written.push((dst, dst + counts[t]));
                    } else {
                        match overflow {
                            Overflow::ClampAtTheCrossing if dst <= capacity => {
                                counter = counter.min(dst);
                            }
                            Overflow::ClampAtTheCrossing => {}
                            Overflow::Subtract => counter -= counts[t],
                        }
                    }
                }
            }
        }
        (counter, written)
    }

    /// Whether `[0, count)` is covered by `written` with no index written twice.
    fn tiled(count: u32, written: &[(u32, u32)]) -> bool {
        let mut hits =
            vec![0u8; written.iter().map(|w| w.1).max().unwrap_or(0).max(count) as usize];
        for &(a, b) in written {
            for i in a..b {
                hits[i as usize] += 1;
            }
        }
        hits.iter().all(|&h| h <= 1) && hits[..count as usize].iter().all(|&h| h == 1)
    }

    /// The cull's reservation of a cascade's region of the compacted buffer (D19, D37), modelled
    /// on the CPU over 20,000 random orders of its atomics: with the clamp at the crossing range
    /// the drawn count never passes the region and every index under it is written exactly once;
    /// the subtraction it replaced leaves an unwritten index under the count in some order (the
    /// GPU test `an_overflowing_cascade_draws_no_unwritten_index` checks the shader itself).
    #[test]
    fn a_region_overflow_leaves_no_unwritten_index_in_any_order() {
        let counts = [6, 12, 3, 3, 9, 6, 3, 12];
        let capacity = 15;
        let mut gaps = 0;
        for seed in 0..20_000u64 {
            let (count, written) = reserve(&counts, capacity, Overflow::ClampAtTheCrossing, seed);
            assert!(count <= capacity, "seed {seed}: {count}");
            assert!(tiled(count, &written), "seed {seed}: {count} {written:?}");
            let (count, written) = reserve(&counts, capacity, Overflow::Subtract, seed);
            gaps += usize::from(!tiled(count.min(capacity), &written));
        }
        assert!(gaps > 0, "the subtraction left a gap in no order");
        eprintln!("the subtraction left an unwritten index in {gaps} of 20000 orders");
    }
}
