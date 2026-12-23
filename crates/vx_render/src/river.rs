//! The river pass (D33, D52, D57): the water corridors of the rivers in pooled buffers with CPU
//! culled placements, drawn into the river depth target and the river attribute target the water
//! in the lighting pass reads.
//!
//! Corridors live in a vertex pool and an index pool with a first fit allocator each
//! ([`crate::pool`]), created on the first upload with [`RIVER_VERTEX_POOL_BYTES`] and
//! [`RIVER_INDEX_POOL_BYTES`]. Every mesh owns a slot in a placement storage buffer holding its
//! offset from the render origin (D23) and the tangent axes its vertex velocities refer to; the
//! caller culls on the CPU and sets [`RiverPlacement::visible`]. The pass issues one
//! `draw_indexed` per visible mesh with the slot as its first instance, which the vertex shader
//! reads through `@builtin(instance_index)`, and forms `(local + offset) - camera_offset` in f32
//! as the terrain shader does (D4). Back faces are culled: the river builder winds corridors
//! counter clockwise seen from above, so a corridor seen from beneath (the eye under its surface)
//! draws nothing and leaves the pixel to a corridor behind it, while a reach above the eye seen
//! from above (upstream of a walker) is drawn (M4.8 W).
//!
//! The fragment stage writes [`RIVER_ATTRIBUTE_FORMAT`] per pixel: the velocity along the
//! camera's tangent axes, the look palette index, the white water weight of the reach class and
//! the far fade. The far fade removes the water where the terrain octree may draw the
//! ground coarser than the voxel that still carves the reach ([`CarveFade`]); a fully faded
//! fragment is discarded, so the water finds no river there.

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

/// Bytes of the river vertex pool: 1 M corridor vertices of 16 bytes. The resident set of the
/// seed 1 planet peaks at 5.8 MB of vertices (59 tiles, 363 K vertices, M4.6 W), so the pool
/// keeps a margin of almost three.
pub const RIVER_VERTEX_POOL_BYTES: usize = 16 << 20;
/// Bytes of the river index pool: 4 M indices; the same peak uses 5.8 MB.
pub const RIVER_INDEX_POOL_BYTES: usize = 16 << 20;

/// Format of the river attribute target, one word per pixel: bits 0 to 15 the velocity along the
/// camera's east and north as two snorm8 companded as in [`RiverVertex`], bits 16 to 23 the
/// palette index, 24 to 27 the white water weight and 28 to 31 the fade, the far fade times the
/// fade towards the corridor's outer edge (unorm4 each, dithered per pixel so a gradient shows no
/// bands). A fully faded fragment writes nothing.
pub const RIVER_ATTRIBUTE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;

/// Speed range of the packed vertex velocity and of the attribute target, metres per second
/// (the river builder caps speeds at 8 m/s).
pub const RIVER_SPEED_RANGE_M_S: f32 = 8.0;

const _: () = assert!(
    RIVER_VERTEX_POOL_BYTES + RIVER_INDEX_POOL_BYTES < Budgets::GPU_WATER_BYTES,
    "the river pools exceed the GPU water budget"
);

/// A water corridor vertex (D52): position relative to the mesh's placement offset in metres
/// (body fixed axes) and one packed word, 16 bytes. The word holds, from bit 0: the surface
/// velocity along the placement's east and north axes as two snorm8 (companded: the vector
/// stored is `v / |v| * sqrt(|v| / RIVER_SPEED_RANGE_M_S)`, so a slow river keeps its direction),
/// the reach class (3 bits, `vx_worldgen::ReachClass`), the carve level (4 bits, the coarsest
/// octree level of a 1 m base voxel that still carves the reach; the river width cap keeps it
/// under 10), whether the vertex lies on the corridor's outer edge (1 bit; the water fades out
/// towards that edge, so a floodplain hollow that runs past the corridor shows no straight cut)
/// and the look palette index (8 bits, [`crate::Renderer::set_water_palette`]).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct RiverVertex {
    /// Metres from the placement offset, body fixed axes.
    pub position_m: [f32; 3],
    /// Velocity, class, carve level and palette index; see [`RiverVertex::new`].
    pub packed: u32,
}

const _: () = assert!(size_of::<RiverVertex>() == 16);

impl RiverVertex {
    /// Packs a vertex: `velocity_m_s` along the placement's east and north axes (clamped to
    /// [`RIVER_SPEED_RANGE_M_S`]), the reach class (0 to 7), the carve level (saturated at 15),
    /// whether it is an outer edge vertex of the corridor, and the palette index.
    pub fn new(
        position_m: [f32; 3],
        velocity_m_s: [f32; 2],
        class: u8,
        carve_level: u8,
        edge: bool,
        palette: u8,
    ) -> Self {
        let [x, y] = velocity_m_s.map(|v| if v.is_finite() { v } else { 0.0 });
        let share = (x.hypot(y) / RIVER_SPEED_RANGE_M_S).min(1.0);
        let scale = if share > 0.0 {
            share.sqrt() / (share * RIVER_SPEED_RANGE_M_S)
        } else {
            0.0
        };
        let snorm = |v: f32| ((v * scale).clamp(-1.0, 1.0) * 127.0).round() as i8 as u8;
        let packed = u32::from(snorm(x))
            | u32::from(snorm(y)) << 8
            | u32::from(class & 7) << 16
            | u32::from(carve_level.min(15)) << 19
            | u32::from(edge) << 23
            | u32::from(palette) << 24;
        Self { position_m, packed }
    }

    /// The velocity along the placement's east and north axes, metres per second, as the vertex
    /// shader decodes it.
    pub fn velocity_m_s(&self) -> [f32; 2] {
        let s = [self.packed as u8, (self.packed >> 8) as u8]
            .map(|b| (f32::from(b as i8) / 127.0).max(-1.0));
        let length = s[0].hypot(s[1]);
        s.map(|c| c * length * RIVER_SPEED_RANGE_M_S)
    }

    /// The reach class.
    pub fn class(&self) -> u8 {
        ((self.packed >> 16) & 7) as u8
    }

    /// The carve level.
    pub fn carve_level(&self) -> u8 {
        ((self.packed >> 19) & 15) as u8
    }

    /// Whether the vertex lies on the corridor's outer edge.
    pub fn edge(&self) -> bool {
        (self.packed >> 23) & 1 == 1
    }

    /// The look palette index.
    pub fn palette(&self) -> u8 {
        (self.packed >> 24) as u8
    }
}

/// Where a river mesh draws (D23 style): its origin relative to the render origin, its bounding
/// radius for the caller's culling, whether it is drawn this frame, and the tangent axes its
/// vertex velocities refer to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RiverPlacement {
    /// The mesh origin minus the render origin, metres.
    pub offset_m: Vec3,
    /// Bounding radius of the mesh around its origin, metres.
    pub radius_m: f32,
    /// Drawn by the next frame's river pass.
    pub visible: bool,
    /// Unit body fixed axis of the first velocity component (the tile's east).
    pub east: Vec3,
    /// Unit body fixed axis of the second velocity component (the tile's north).
    pub north: Vec3,
}

/// What the far fade of the river water needs from the terrain octree (D20, D52): a leaf of
/// level `L` (voxel `v 2^L`) is drawn only where the camera is at least `lod_radius_chunks`
/// extents of 32 voxels from its box, so at a distance `d` the ground is never coarser than the
/// voxel `d / (32 lod_radius_chunks)`. A reach whose valley is carved down to the voxel
/// `2^carve_level` metres ([`RiverVertex::carve_level`]) keeps its water to
/// `32 lod_radius_chunks 2^carve_level` metres and loses it by twice that, the first distance at
/// which a voxel of `2^(carve_level + 1)` metres can be drawn. Independent of the base voxel
/// size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarveFade {
    /// `WorldConfig::lod_radius_chunks`.
    pub lod_radius_chunks: f32,
    /// The voxel of the octree's top level in metres (`voxel_size_m * 2^(lod_levels - 1)`): a
    /// reach whose carve survives every drawn voxel never fades.
    pub coarsest_voxel_m: f32,
    /// How many levels a river's valley outlasts its channel in the carve
    /// (`vx_worldgen::valley_levels_over_channel`): ground of the voxel
    /// `2^(carve_level - valley_levels_over_channel)` metres or coarser does not carve the channel
    /// in full, and the river pass draws the water over it ([`GROUND_LEVEL_BIAS`], M4.8 W).
    pub valley_levels_over_channel: u8,
}

/// The terrain's level code in the G-buffer normal (M4.8 W, D52): the terrain pass writes the
/// unit normal times `1 + code`, `code` = `round(log2(voxel_size_m)) + GROUND_LEVEL_BIAS` of the
/// chunk the pixel lies on (1 to 31), and the vegetation writes unit normals (code 0, no ground
/// level). Every reader of the normal normalises it; the river pass decodes the ground voxel at a
/// pixel as `2^(round(|n| - 1) - GROUND_LEVEL_BIAS)` metres, and draws a corridor over ground
/// too coarse to carve its channel (the bed would lie at the water line) or still coarse while
/// the octree refines (the valley not carved at all), within a tolerance of a share of that
/// voxel.
pub const GROUND_LEVEL_BIAS: f32 = 8.0;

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
    /// xyz: unit east of the camera's tangent frame ([`camera_tangent_axes`]). w: unused.
    pub camera_east: [f32; 4],
    /// xyz: unit north of the camera's tangent frame. w: unused.
    pub camera_north: [f32; 4],
    /// x: distance in metres per metre of carve voxel where the fade starts
    /// (`32 lod_radius_chunks`). y: where it ends (twice x). z: the coarsest voxel the octree
    /// draws, metres. w: 1 when the fade is on ([`CarveFade`] given).
    pub fade: [f32; 4],
    /// x: levels the valley outlasts the channel ([`CarveFade::valley_levels_over_channel`], 0
    /// without a fade). y: [`GROUND_LEVEL_BIAS`]. z, w: unused.
    pub ground: [f32; 4],
}

const _: () = assert!(size_of::<RiverFrameUniform>() == 144);
const _: () = assert!(std::mem::offset_of!(RiverFrameUniform, camera_offset_m) == 64);
const _: () = assert!(std::mem::offset_of!(RiverFrameUniform, fade) == 112);
const _: () = assert!(std::mem::offset_of!(RiverFrameUniform, ground) == 128);

/// One placement slot, matching `struct Placement` in `assets/shaders/river.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default, Pod, Zeroable)]
pub(crate) struct PlacementEntry {
    pub offset_m: [f32; 3],
    pub radius_m: f32,
    /// xyz: the east axis of the vertex velocities. w: unused.
    pub east: [f32; 4],
    /// xyz: the north axis. w: unused.
    pub north: [f32; 4],
}

const _: () = assert!(size_of::<PlacementEntry>() == 48);

/// The tangent frame of the camera's position relative to the planet centre, as the river pass
/// writes velocities and the water reads them back: up from the centre, east `normalize(+Y x up)`
/// (-Z at the poles), north `up x east`. Computed in f64 from the frame's planet centre.
pub(crate) fn camera_tangent_axes(frame: &FrameInput) -> (Vec3, Vec3) {
    let up = (-frame.planet.centre_m.as_dvec3()).normalize_or(glam::DVec3::Y);
    let east = glam::DVec3::Y.cross(up);
    let east = if east.length_squared() > 1.0e-18 {
        east.normalize()
    } else {
        glam::DVec3::NEG_Z
    };
    (east.as_vec3(), up.cross(east).as_vec3())
}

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
    /// The terrain depth and G-buffer normal (group 1).
    ground_layout: wgpu::BindGroupLayout,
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
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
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
        let texture = |binding, sample_type| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let ground_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("river ground"),
            entries: &[
                texture(0, wgpu::TextureSampleType::Depth),
                texture(1, wgpu::TextureSampleType::Float { filterable: false }),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("river depth"),
            bind_group_layouts: &[Some(&layout), Some(&ground_layout)],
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
            ground_layout,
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
            || mesh.placement.radius_m != placement.radius_m
            || mesh.placement.east != placement.east
            || mesh.placement.north != placement.north;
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
            east: placement.east.extend(0.0).to_array(),
            north: placement.north.extend(0.0).to_array(),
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
        let (east, north) = camera_tangent_axes(frame);
        let fade = frame.water.carve_fade.map_or([0.0; 4], |f| {
            let start = 32.0 * f.lod_radius_chunks;
            [start, 2.0 * start, f.coarsest_voxel_m, 1.0]
        });
        let over = frame
            .water
            .carve_fade
            .map_or(0.0, |f| f32::from(f.valley_levels_over_channel));
        let uniform = RiverFrameUniform {
            view_proj: frame.view_proj.to_cols_array_2d(),
            camera_offset_m: frame.camera_offset_m.extend(0.0).to_array(),
            camera_east: east.extend(0.0).to_array(),
            camera_north: north.extend(0.0).to_array(),
            fade,
            ground: [over, GROUND_LEVEL_BIAS, 0.0, 0.0],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
    }

    /// Clears the river depth and attribute targets and draws every visible mesh into them; with
    /// `draw` false (no water this frame) nothing is encoded. Returns whether the targets were
    /// written.
    pub(crate) fn encode_depth(
        &mut self,
        device: &wgpu::Device,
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
        // The terrain's depth and G-buffer normal, which the corridors are tested against
        // (M4.8 W); the targets change with the surface size, so the group is made per frame.
        let ground = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("river ground"),
            layout: &self.ground_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&targets.depth),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&targets.normal),
                },
            ],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("river depth"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &targets.river_attributes,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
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
        pass.set_bind_group(1, &ground, &[]);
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

/// Depth and the attribute target, inside a validation error scope so a bad hot reload returns an
/// error.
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
                attributes: &[
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x3,
                        offset: 0,
                        shader_location: 0,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Uint32,
                        offset: 12,
                        shader_location: 1,
                    },
                ],
            })],
        },
        // The river builder winds every corridor counter clockwise seen from above
        // (`vx_worldgen::RiverTile::indices`), so a back face is a surface seen from beneath:
        // culled, it neither draws nor takes the pixel from a corridor behind it (M4.8 W, D52).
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
            targets: &[Some(wgpu::ColorTargetState {
                format: RIVER_ATTRIBUTE_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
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
                std::mem::offset_of!(RiverFrameUniform, camera_east),
                std::mem::offset_of!(RiverFrameUniform, camera_north),
                std::mem::offset_of!(RiverFrameUniform, fade),
                std::mem::offset_of!(RiverFrameUniform, ground),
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
                std::mem::offset_of!(PlacementEntry, east),
                std::mem::offset_of!(PlacementEntry, north),
            ]
            .map(|o| o as u32)
        );
    }

    /// The packed word keeps the class, the carve level (saturated) and the palette index
    /// exactly, and the velocity to a few percent of its speed and a few degrees of its
    /// direction from the slowest river (5 cm/s) to the range; out of range speeds clamp.
    #[test]
    fn the_packed_vertex_round_trips() {
        for class in 0..5u8 {
            for (carve_level, kept) in [(0u8, 0u8), (7, 7), (15, 15), (40, 15)] {
                for (edge, palette) in [(false, 0u8), (true, 1), (false, 128), (true, 255)] {
                    let v = RiverVertex::new(
                        [1.0, -2.0, 3.5],
                        [0.3, -0.2],
                        class,
                        carve_level,
                        edge,
                        palette,
                    );
                    assert_eq!(v.position_m, [1.0, -2.0, 3.5]);
                    assert_eq!(
                        (v.class(), v.carve_level(), v.edge(), v.palette()),
                        (class, kept, edge, palette)
                    );
                }
            }
        }
        for speed in [0.05f32, 0.2, 1.0, 3.0, 7.9] {
            for k in 0..16 {
                let angle = k as f32 * std::f32::consts::TAU / 16.0 + 0.1;
                let v = [speed * angle.cos(), speed * angle.sin()];
                let got = RiverVertex::new([0.0; 3], v, 2, 0, false, 0).velocity_m_s();
                let got_speed = got[0].hypot(got[1]);
                assert!(
                    (got_speed - speed).abs() <= 0.05 * speed + 0.005,
                    "{speed} m/s read back as {got_speed}"
                );
                let cos = (got[0] * v[0] + got[1] * v[1]) / (got_speed * speed);
                assert!(
                    cos > 5f32.to_radians().cos(),
                    "{speed} m/s at {angle}: {got:?}"
                );
            }
        }
        assert_eq!(
            RiverVertex::new([0.0; 3], [0.0, 0.0], 0, 0, false, 0).velocity_m_s(),
            [0.0, 0.0]
        );
        let fast = RiverVertex::new([0.0; 3], [30.0, 0.0], 0, 0, false, 0).velocity_m_s();
        assert!((fast[0] - RIVER_SPEED_RANGE_M_S).abs() < 1e-3 && fast[1] == 0.0);
        let bad = RiverVertex::new([0.0; 3], [f32::NAN, 1.0], 0, 0, false, 0).velocity_m_s();
        assert!(bad.iter().all(|c| c.is_finite()));
    }

    /// What every vertex of a test corridor carries: the speed downstream (along -z, the
    /// placement's north), the reach class, the carve level and the palette entry.
    #[derive(Debug, Clone, Copy)]
    pub(crate) struct StripWater {
        pub speed_m_s: f32,
        pub class: u8,
        pub carve_level: u8,
        pub palette: u8,
    }

    /// Still meandering water that never fades, palette entry 0.
    pub(crate) const STILL: StripWater = StripWater {
        speed_m_s: 0.0,
        class: 2,
        carve_level: 15,
        palette: 0,
    };

    /// A flat strip `length_m` long and `width_m` wide in the plane `y = 0` of its placement,
    /// along -z from the origin, as two triangles per piece, of still water.
    pub(crate) fn strip(width_m: f32, length_m: f32, pieces: u32) -> (Vec<RiverVertex>, Vec<u32>) {
        strip_of(width_m, length_m, pieces, STILL)
    }

    /// [`strip`] carrying `water`; no vertex is a corridor edge, so the strip does not fade
    /// towards its sides.
    pub(crate) fn strip_of(
        width_m: f32,
        length_m: f32,
        pieces: u32,
        water: StripWater,
    ) -> (Vec<RiverVertex>, Vec<u32>) {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for k in 0..=pieces {
            let z = -length_m * k as f32 / pieces as f32;
            for x in [-0.5 * width_m, 0.5 * width_m] {
                vertices.push(RiverVertex::new(
                    [x, 0.0, z],
                    [0.0, water.speed_m_s],
                    water.class,
                    water.carve_level,
                    false,
                    water.palette,
                ));
            }
        }
        for k in 0..pieces {
            let a = 2 * k;
            indices.extend_from_slice(&[a, a + 1, a + 3, a, a + 3, a + 2]);
        }
        (vertices, indices)
    }

    /// A placement of a test corridor in a frame whose up is +Y: east +X, north -Z.
    pub(crate) fn placed(offset_m: Vec3, radius_m: f32, visible: bool) -> RiverPlacement {
        RiverPlacement {
            offset_m,
            radius_m,
            visible,
            east: Vec3::X,
            north: Vec3::NEG_Z,
        }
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
        let placement = placed(Vec3::ZERO, 10.0, true);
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
        let hidden = placed(camera_offset + Vec3::new(0.0, -5.0, 200.0), 30.0, false);
        pass.upload_mesh(&device, &queue, &vertices, &indices, hidden)
            .expect("hidden");
        let strip_start = Vec3::new(0.0, -5.0, -5.0);
        let handle = pass
            .upload_mesh(
                &device,
                &queue,
                &vertices,
                &indices,
                placed(camera_offset + strip_start, 30.0, true),
            )
            .expect("strip");
        assert_eq!(handle.0, 1);
        pass.prepare_frame(&device, &queue, &frame);
        let mut encoder = device.create_command_encoder(&Default::default());
        assert!(pass.encode_depth(&device, &mut encoder, &targets, &mut timer, true));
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
