//! The river depth pass (D33): flat river strips in pooled buffers with CPU culled placements,
//! drawn depth only into the river depth target the water pass reads.
//!
//! Strips live in a vertex pool and an index pool with a first fit allocator each
//! ([`crate::pool`]), created on the first upload with [`RIVER_VERTEX_POOL_BYTES`] and
//! [`RIVER_INDEX_POOL_BYTES`]. Every mesh owns a slot in a placement storage buffer holding its
//! offset from the render origin (D23); the caller culls on the CPU and sets
//! [`RiverPlacement::visible`]. The pass issues one `draw_indexed` per visible mesh with the slot
//! as its first instance, which the vertex shader reads through `@builtin(instance_index)`, and
//! forms `(local + offset) - camera_offset` in f32 as the terrain shader does (D4). Faces are not
//! culled: a strip is flat and its winding is the river builder's; the water pass ignores strips
//! seen from below their own level.

use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use vx_core::Budgets;

use crate::pool::{Range, RangeAllocator};
use crate::post::uniform_entry;
use crate::timing::GpuTimer;
use crate::{DEPTH_CLEAR, DEPTH_COMPARE, DEPTH_FORMAT, FrameInput, FrameTargets, PoolError};

pub(crate) const RIVER_WGSL: &str = include_str!("../../../assets/shaders/river.wgsl");

/// Bytes of the river vertex pool: 1 M strip vertices.
pub(crate) const RIVER_VERTEX_POOL_BYTES: usize = 32 << 20;
/// Bytes of the river index pool: 4 M indices.
pub(crate) const RIVER_INDEX_POOL_BYTES: usize = 16 << 20;

const _: () = assert!(
    RIVER_VERTEX_POOL_BYTES + RIVER_INDEX_POOL_BYTES < Budgets::GPU_WATER_BYTES,
    "the river pools exceed the GPU water budget"
);

/// A river strip vertex: position relative to the mesh's placement offset in metres (body fixed
/// axes), the unit downstream direction in the local tangent plane. 32 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct RiverVertex {
    /// Metres from the placement offset, body fixed axes.
    pub position_m: [f32; 3],
    /// Unit downstream direction along the tile's two tangent axes.
    pub flow: [f32; 2],
    /// Zero; keeps the vertex at 32 bytes.
    pub pad: [f32; 3],
}

const _: () = assert!(size_of::<RiverVertex>() == 32);

/// Where a river mesh draws (D23 style): its origin relative to the render origin, its bounding
/// radius for the caller's culling, and whether it is drawn this frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RiverPlacement {
    /// The mesh origin minus the render origin, metres.
    pub offset_m: Vec3,
    /// Bounding radius of the mesh around its origin, metres.
    pub radius_m: f32,
    /// Drawn by the next frame's river depth pass.
    pub visible: bool,
}

/// A river mesh resident in the river pools, from [`crate::Renderer::upload_river_mesh`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RiverMeshHandle(pub u32);

/// River pool occupancy: resident meshes, bytes in use in the vertex and index pools, and the
/// meshes drawn by the last frame's river depth pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RiverStats {
    /// Resident river meshes.
    pub meshes: usize,
    /// Bytes of the river vertex pool in use.
    pub vertex_bytes: usize,
    /// Bytes of the river index pool in use.
    pub index_bytes: usize,
    /// Meshes drawn by the last river depth pass.
    pub drawn_last_frame: usize,
}

/// Matches `struct RiverFrame` in `assets/shaders/river.wgsl` (engineering rule 9).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct RiverFrameUniform {
    /// Projection times the rotation only view matrix.
    pub view_proj: [[f32; 4]; 4],
    /// xyz: camera position relative to the render origin. w: unused.
    pub camera_offset_m: [f32; 4],
}

const _: () = assert!(size_of::<RiverFrameUniform>() == 80);
const _: () = assert!(std::mem::offset_of!(RiverFrameUniform, camera_offset_m) == 64);

/// One placement slot, matching `struct Placement` in `assets/shaders/river.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default, Pod, Zeroable)]
pub(crate) struct PlacementEntry {
    pub offset_m: [f32; 3],
    pub radius_m: f32,
}

const _: () = assert!(size_of::<PlacementEntry>() == 16);

const VERTEX_BYTES: usize = size_of::<RiverVertex>();
const INDEX_BYTES: usize = size_of::<u32>();
const PLACEMENT_BYTES: usize = size_of::<PlacementEntry>();
/// Placement slots in the buffer at creation; it doubles when the slot count passes it.
const INITIAL_PLACEMENTS: usize = 256;

struct RiverMesh {
    vertex_range: Range,
    index_range: Range,
    index_count: u32,
    placement: RiverPlacement,
}

struct Pools {
    vertex: wgpu::Buffer,
    index: wgpu::Buffer,
    vertex_alloc: RangeAllocator,
    index_alloc: RangeAllocator,
}

impl Pools {
    fn new(device: &wgpu::Device, (vertex_bytes, index_bytes): (usize, usize)) -> Self {
        let buffer = |label, size: usize, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            vertex: buffer(
                "river vertex pool",
                vertex_bytes,
                wgpu::BufferUsages::VERTEX,
            ),
            index: buffer("river index pool", index_bytes, wgpu::BufferUsages::INDEX),
            vertex_alloc: RangeAllocator::new(vertex_bytes, VERTEX_BYTES),
            index_alloc: RangeAllocator::new(index_bytes, INDEX_BYTES),
        }
    }
}

pub(crate) struct RiverPass {
    pool_bytes: (usize, usize),
    /// Created on the first upload, so a planet without rivers costs no pool memory.
    pools: Option<Pools>,
    /// Indexed by placement slot; `None` is a free slot.
    meshes: Vec<Option<RiverMesh>>,
    /// Lowest freed slot first, so the placement table stays short after churn.
    free_slots: BinaryHeap<Reverse<u32>>,
    mesh_count: usize,
    visible_count: usize,
    /// CPU mirror of the placement buffer, one entry per slot.
    placements: Vec<PlacementEntry>,
    /// Slots `start..end` whose entries changed since the last write.
    dirty: Option<std::ops::Range<usize>>,
    placement_buffer: wgpu::Buffer,
    uniform: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    pipeline_layout: wgpu::PipelineLayout,
    pipeline: wgpu::RenderPipeline,
    drawn_last_frame: usize,
}

impl RiverPass {
    pub(crate) fn new(device: &wgpu::Device, _queue: &wgpu::Queue) -> Self {
        Self::with_pool_bytes(device, RIVER_VERTEX_POOL_BYTES, RIVER_INDEX_POOL_BYTES)
    }

    pub(crate) fn with_pool_bytes(
        device: &wgpu::Device,
        vertex_bytes: usize,
        index_bytes: usize,
    ) -> Self {
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("river frame uniform"),
            size: size_of::<RiverFrameUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let placement_buffer = create_placement_buffer(device, INITIAL_PLACEMENTS);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("river frame"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    visibility: wgpu::ShaderStages::VERTEX,
                    ..uniform_entry(0)
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let bind_group = create_bind_group(device, &layout, &uniform, &placement_buffer);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("river depth"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = build_pipeline(device, &pipeline_layout, RIVER_WGSL)
            .expect("the built in river shader must compile");
        Self {
            pool_bytes: (vertex_bytes, index_bytes),
            pools: None,
            meshes: Vec::new(),
            free_slots: BinaryHeap::new(),
            mesh_count: 0,
            visible_count: 0,
            placements: Vec::new(),
            dirty: None,
            placement_buffer,
            uniform,
            layout,
            bind_group,
            pipeline_layout,
            pipeline,
            drawn_last_frame: 0,
        }
    }

    /// Copies a strip mesh into the pools and gives it a placement slot. Fails without side
    /// effects when a pool is full, and rejects a mesh whose indices are not whole triangles of
    /// its own vertices (reported as [`PoolError::EmptyMesh`], logged).
    pub(crate) fn upload_mesh(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        vertices: &[RiverVertex],
        indices: &[u32],
        placement: RiverPlacement,
    ) -> Result<RiverMeshHandle, PoolError> {
        profiling::scope!("river upload");
        if vertices.is_empty() || indices.is_empty() {
            return Err(PoolError::EmptyMesh);
        }
        if !indices.len().is_multiple_of(3) || indices.iter().any(|&i| i as usize >= vertices.len())
        {
            tracing::error!(
                "upload_river_mesh: {} indices are not whole triangles of the {} vertices; mesh \
                 rejected",
                indices.len(),
                vertices.len()
            );
            return Err(PoolError::EmptyMesh);
        }
        let pool_bytes = self.pool_bytes;
        let pools = self
            .pools
            .get_or_insert_with(|| Pools::new(device, pool_bytes));
        let vertex_range = pools
            .vertex_alloc
            .allocate(vertices.len() * VERTEX_BYTES)
            .map_err(|e| PoolError::VertexPoolFull {
                needed: e.needed,
                largest_free: e.largest_free,
            })?;
        let index_range = match pools.index_alloc.allocate(indices.len() * INDEX_BYTES) {
            Ok(range) => range,
            Err(e) => {
                pools.vertex_alloc.free(vertex_range);
                return Err(PoolError::IndexPoolFull {
                    needed: e.needed,
                    largest_free: e.largest_free,
                });
            }
        };
        queue.write_buffer(
            &pools.vertex,
            vertex_range.offset as u64,
            bytemuck::cast_slice(vertices),
        );
        queue.write_buffer(
            &pools.index,
            index_range.offset as u64,
            bytemuck::cast_slice(indices),
        );
        let slot = self.take_slot();
        self.meshes[slot] = Some(RiverMesh {
            vertex_range,
            index_range,
            index_count: indices.len() as u32,
            placement,
        });
        self.mesh_count += 1;
        self.visible_count += usize::from(placement.visible);
        self.write_placement(slot, &placement);
        Ok(RiverMeshHandle(slot as u32))
    }

    pub(crate) fn set_placement(&mut self, handle: RiverMeshHandle, placement: RiverPlacement) {
        let slot = handle.0 as usize;
        let Some(Some(mesh)) = self.meshes.get_mut(slot) else {
            tracing::warn!("set_river_placement: slot {slot} holds no mesh");
            return;
        };
        if mesh.placement == placement {
            return;
        }
        self.visible_count = self.visible_count + usize::from(placement.visible)
            - usize::from(mesh.placement.visible);
        let moved = mesh.placement.offset_m != placement.offset_m
            || mesh.placement.radius_m != placement.radius_m;
        mesh.placement = placement;
        if moved {
            self.write_placement(slot, &placement);
        }
    }

    pub(crate) fn free_mesh(&mut self, handle: RiverMeshHandle) {
        let slot = handle.0 as usize;
        let Some(mesh) = self.meshes.get_mut(slot).and_then(Option::take) else {
            tracing::warn!("free_river_mesh: slot {slot} holds no mesh");
            return;
        };
        if let Some(pools) = &mut self.pools {
            pools.vertex_alloc.free(mesh.vertex_range);
            pools.index_alloc.free(mesh.index_range);
        }
        self.mesh_count -= 1;
        self.visible_count -= usize::from(mesh.placement.visible);
        self.free_slots.push(Reverse(handle.0));
    }

    pub(crate) fn stats(&self) -> RiverStats {
        let (vertex_bytes, index_bytes) = self
            .pools
            .as_ref()
            .map_or((0, 0), |p| (p.vertex_alloc.used(), p.index_alloc.used()));
        RiverStats {
            meshes: self.mesh_count,
            vertex_bytes,
            index_bytes,
            drawn_last_frame: self.drawn_last_frame,
        }
    }

    /// Allocated bytes of the vertex and index pools (0 before the first upload creates them)
    /// and of the placement storage buffer.
    pub(crate) fn memory_bytes(&self) -> (usize, usize) {
        let pools = self
            .pools
            .as_ref()
            .map_or(0, |p| p.vertex_alloc.capacity() + p.index_alloc.capacity());
        (pools, self.placement_buffer.size() as usize)
    }

    /// Whether any resident mesh is marked visible.
    pub(crate) fn has_visible(&self) -> bool {
        self.visible_count > 0
    }

    fn take_slot(&mut self) -> usize {
        if let Some(Reverse(slot)) = self.free_slots.pop() {
            return slot as usize;
        }
        self.meshes.push(None);
        self.placements.push(PlacementEntry::zeroed());
        self.meshes.len() - 1
    }

    fn write_placement(&mut self, slot: usize, placement: &RiverPlacement) {
        self.placements[slot] = PlacementEntry {
            offset_m: placement.offset_m.to_array(),
            radius_m: placement.radius_m,
        };
        self.dirty = Some(match self.dirty.take() {
            Some(r) => r.start.min(slot)..r.end.max(slot + 1),
            None => slot..slot + 1,
        });
    }

    /// Writes the changed placements (growing the buffer when the slots outgrow it) and the
    /// frame uniform. Queue writes land before the frame's submission.
    pub(crate) fn prepare_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &FrameInput,
    ) {
        let capacity = self.placement_buffer.size() as usize / PLACEMENT_BYTES;
        if self.placements.len() > capacity {
            let mut entries = capacity.max(1);
            while entries < self.placements.len() {
                entries *= 2;
            }
            self.placement_buffer = create_placement_buffer(device, entries);
            self.bind_group =
                create_bind_group(device, &self.layout, &self.uniform, &self.placement_buffer);
            self.dirty = Some(0..self.placements.len());
        }
        if let Some(run) = self.dirty.take() {
            queue.write_buffer(
                &self.placement_buffer,
                (run.start * PLACEMENT_BYTES) as u64,
                bytemuck::cast_slice(&self.placements[run]),
            );
        }
        let uniform = RiverFrameUniform {
            view_proj: frame.view_proj.to_cols_array_2d(),
            camera_offset_m: frame.camera_offset_m.extend(0.0).to_array(),
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
    }

    /// Clears the river depth target and draws every visible mesh into it; with `draw` false
    /// (no water pass this frame) nothing is encoded. Returns whether the target was written.
    pub(crate) fn encode_depth(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        targets: &FrameTargets,
        timer: &mut GpuTimer,
        draw: bool,
    ) -> bool {
        self.drawn_last_frame = 0;
        let Some(pools) = self
            .pools
            .as_ref()
            .filter(|_| draw && self.visible_count > 0)
        else {
            return false;
        };
        profiling::scope!("river depth pass");
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("river depth"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &targets.river_depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(DEPTH_CLEAR),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: timer.render_writes("river depth"),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_vertex_buffer(0, pools.vertex.slice(..));
        pass.set_index_buffer(pools.index.slice(..), wgpu::IndexFormat::Uint32);
        let mut drawn = 0;
        for (slot, mesh) in self.meshes.iter().enumerate() {
            let Some(mesh) = mesh.as_ref().filter(|m| m.placement.visible) else {
                continue;
            };
            let first_index = (mesh.index_range.offset / INDEX_BYTES) as u32;
            let base_vertex = (mesh.vertex_range.offset / VERTEX_BYTES) as i32;
            let slot = slot as u32;
            pass.draw_indexed(
                first_index..first_index + mesh.index_count,
                base_vertex,
                slot..slot + 1,
            );
            drawn += 1;
        }
        self.drawn_last_frame = drawn;
        true
    }

    /// All or nothing: a source that fails to compile or link keeps the previous pipeline.
    pub(crate) fn reload(&mut self, device: &wgpu::Device, source: &str) -> Result<(), String> {
        self.pipeline = build_pipeline(device, &self.pipeline_layout, source)?;
        Ok(())
    }
}

fn create_placement_buffer(device: &wgpu::Device, entries: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("river placements"),
        size: (entries * PLACEMENT_BYTES) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform: &wgpu::Buffer,
    placements: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("river frame"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: placements.as_entire_binding(),
            },
        ],
    })
}

/// Depth only, inside a validation error scope so a bad hot reload returns an error.
fn build_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    source: &str,
) -> Result<wgpu::RenderPipeline, String> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("river.wgsl"),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("river depth"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: VERTEX_BYTES as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0,
                }],
            })],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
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
        fragment: None,
        multiview_mask: None,
        cache: None,
    });
    match pollster::block_on(scope.pop()) {
        None => Ok(pipeline),
        Some(error) => Err(error.to_string()),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use glam::Vec3;

    use super::*;
    use crate::atmosphere::tests::{frame_input, headless_device, wgsl_struct_layout};

    #[test]
    fn uniform_layouts_match_the_wgsl() {
        let (size, offsets) = wgsl_struct_layout(RIVER_WGSL, "RiverFrame");
        assert_eq!(size as usize, size_of::<RiverFrameUniform>());
        assert_eq!(
            offsets,
            [
                std::mem::offset_of!(RiverFrameUniform, view_proj),
                std::mem::offset_of!(RiverFrameUniform, camera_offset_m),
            ]
            .map(|o| o as u32)
        );
        let (size, offsets) = wgsl_struct_layout(RIVER_WGSL, "Placement");
        assert_eq!(size as usize, size_of::<PlacementEntry>());
        assert_eq!(
            offsets,
            [
                std::mem::offset_of!(PlacementEntry, offset_m),
                std::mem::offset_of!(PlacementEntry, radius_m),
            ]
            .map(|o| o as u32)
        );
    }

    /// A flat strip `length_m` long and `width_m` wide in the plane `y = 0` of its placement,
    /// along -z from the origin, as two triangles per piece.
    pub(crate) fn strip(width_m: f32, length_m: f32, pieces: u32) -> (Vec<RiverVertex>, Vec<u32>) {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for k in 0..=pieces {
            let z = -length_m * k as f32 / pieces as f32;
            for x in [-0.5 * width_m, 0.5 * width_m] {
                vertices.push(RiverVertex {
                    position_m: [x, 0.0, z],
                    flow: [0.0, -1.0],
                    pad: [0.0; 3],
                });
            }
        }
        for k in 0..pieces {
            let a = 2 * k;
            indices.extend_from_slice(&[a, a + 1, a + 3, a, a + 3, a + 2]);
        }
        (vertices, indices)
    }

    #[test]
    fn pools_allocate_reuse_slots_and_reject_bad_meshes() {
        let Some((device, queue)) = headless_device(wgpu::Features::empty()) else {
            eprintln!("no GPU adapter available, skipping pools_allocate_reuse_slots");
            return;
        };
        let (vertices, indices) = strip(4.0, 10.0, 2);
        let vertex_bytes = vertices.len() * VERTEX_BYTES;
        let mut pass = RiverPass::with_pool_bytes(&device, 2 * vertex_bytes, 1 << 12);
        assert_eq!(pass.stats(), RiverStats::default());
        let placement = RiverPlacement {
            offset_m: Vec3::ZERO,
            radius_m: 10.0,
            visible: true,
        };
        let a = pass
            .upload_mesh(&device, &queue, &vertices, &indices, placement)
            .expect("first");
        let b = pass
            .upload_mesh(&device, &queue, &vertices, &indices, placement)
            .expect("second");
        assert_eq!((a.0, b.0), (0, 1));
        let full = pass.upload_mesh(&device, &queue, &vertices, &indices, placement);
        assert!(
            matches!(full, Err(PoolError::VertexPoolFull { .. })),
            "{full:?}"
        );
        assert_eq!(pass.stats().meshes, 2, "a failed upload leaves no trace");
        assert_eq!(pass.stats().vertex_bytes, 2 * vertex_bytes);
        assert_eq!(pass.stats().index_bytes, 2 * indices.len() * INDEX_BYTES);

        pass.free_mesh(a);
        assert!(pass.has_visible());
        pass.set_placement(
            b,
            RiverPlacement {
                visible: false,
                ..placement
            },
        );
        assert!(!pass.has_visible());
        let c = pass
            .upload_mesh(&device, &queue, &vertices, &indices, placement)
            .expect("reuse");
        assert_eq!(c.0, 0, "the freed slot is handed out again");
        assert_eq!(pass.stats().meshes, 2);

        let bad = pass.upload_mesh(&device, &queue, &vertices, &[0, 1, 99], placement);
        assert!(matches!(bad, Err(PoolError::EmptyMesh)));
        let ragged = pass.upload_mesh(&device, &queue, &vertices, &[0, 1], placement);
        assert!(matches!(ragged, Err(PoolError::EmptyMesh)));
        assert!(matches!(
            pass.upload_mesh(&device, &queue, &[], &[], placement),
            Err(PoolError::EmptyMesh)
        ));
    }

    /// Reads a Depth32Float texture back as f32 values, row major.
    pub(crate) fn read_depth(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        view: &wgpu::TextureView,
    ) -> Vec<f32> {
        let texture = view.texture();
        let (w, h) = (texture.width(), texture.height());
        let bytes_per_row = (w * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("depth readback"),
            size: u64::from(bytes_per_row * h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::DepthOnly,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(h),
                },
            },
            texture.size(),
        );
        queue.submit([encoder.finish()]);
        buffer.map_async(wgpu::MapMode::Read, .., |r| r.expect("map"));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let data = buffer.get_mapped_range(..).expect("mapped");
        data.chunks_exact(bytes_per_row as usize)
            .flat_map(|row| bytemuck::cast_slice::<u8, f32>(&row[..(w * 4) as usize]).to_vec())
            .collect()
    }

    /// The strip under test sits in slot 1 behind a hidden mesh in slot 0 placed behind the
    /// camera, so a backend whose instance index ignored the first instance would draw it from
    /// the wrong placement and leave the target empty. The camera is away from the render origin
    /// so the offset arithmetic is exercised; the depth written matches the projection of the
    /// strip's centre.
    #[test]
    fn a_placed_strip_writes_the_river_depth_target() {
        let Some((device, queue)) = headless_device(wgpu::Features::empty()) else {
            eprintln!("no GPU adapter available, skipping a_placed_strip_writes_the_river_depth");
            return;
        };
        let (w, h) = (64, 64);
        let targets = FrameTargets::new(&device, w, h);
        let mut pass = RiverPass::new(&device, &queue);
        let mut timer = GpuTimer::new(&device, &queue);
        let mut frame = frame_input(10_000.0, 10.0, Vec3::Y, Vec3::new(0.0, -0.5, -1.0), w, h);
        let camera_offset = Vec3::new(1_200.0, -40.0, 700.0);
        frame.camera_offset_m = camera_offset;
        let (vertices, indices) = strip(6.0, 30.0, 6);
        let hidden = RiverPlacement {
            offset_m: camera_offset + Vec3::new(0.0, -5.0, 200.0),
            radius_m: 30.0,
            visible: false,
        };
        pass.upload_mesh(&device, &queue, &vertices, &indices, hidden)
            .expect("hidden");
        let strip_start = Vec3::new(0.0, -5.0, -5.0);
        let handle = pass
            .upload_mesh(
                &device,
                &queue,
                &vertices,
                &indices,
                RiverPlacement {
                    offset_m: camera_offset + strip_start,
                    radius_m: 30.0,
                    visible: true,
                },
            )
            .expect("strip");
        assert_eq!(handle.0, 1);
        pass.prepare_frame(&device, &queue, &frame);
        let mut encoder = device.create_command_encoder(&Default::default());
        assert!(pass.encode_depth(&mut encoder, &targets, &mut timer, true));
        queue.submit([encoder.finish()]);
        assert_eq!(pass.stats().drawn_last_frame, 1);

        let depth = read_depth(&device, &queue, &targets.river_depth);
        let at = |x: u32, y: u32| depth[(y * w + x) as usize];
        assert_eq!(at(1, 1), DEPTH_CLEAR, "sky above the strip stays cleared");
        // The view ray through the centre meets the plane y = -5 at 5 / sin(26.6 deg) metres.
        let forward = Vec3::new(0.0, -0.5, -1.0).normalize();
        let hit = forward * (5.0 / -forward.y);
        let clip = frame.view_proj * hit.extend(1.0);
        let expected = clip.z / clip.w;
        let centre = 0.25 * (at(31, 31) + at(32, 31) + at(31, 32) + at(32, 32));
        assert!(
            (centre - expected).abs() < 0.02 * expected,
            "centre depth {centre} vs {expected}"
        );
        assert!(hit.z < strip_start.z && hit.z > strip_start.z - 30.0);
    }
}
