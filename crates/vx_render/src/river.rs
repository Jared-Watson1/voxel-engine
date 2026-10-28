//! The river depth pass (D33): flat river strips in pooled buffers with CPU culled placements,
//! drawn depth only into the river depth target the water pass reads. Owned by M3 workstream C
//! after the interface commit; the pass is a stub here (meshes are counted, nothing is drawn).

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use crate::PoolError;
use crate::timing::GpuTimer;
use crate::{FrameInput, FrameTargets};

#[allow(dead_code)]
pub(crate) const RIVER_WGSL: &str = include_str!("../../../assets/shaders/river.wgsl");

/// A river strip vertex: position relative to the mesh's placement offset in metres (body fixed
/// axes), the unit downstream direction in the local tangent plane. 32 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct RiverVertex {
    pub position_m: [f32; 3],
    pub flow: [f32; 2],
    pub pad: [f32; 3],
}

const _: () = assert!(size_of::<RiverVertex>() == 32);

/// Where a river mesh draws (D23 style): its origin relative to the render origin, its bounding
/// radius for the caller's culling, and whether it is drawn this frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RiverPlacement {
    pub offset_m: Vec3,
    pub radius_m: f32,
    pub visible: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RiverMeshHandle(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RiverStats {
    pub meshes: usize,
    pub vertex_bytes: usize,
    pub index_bytes: usize,
    pub drawn_last_frame: usize,
}

pub(crate) struct RiverPass {
    meshes: Vec<Option<(RiverPlacement, usize, usize)>>,
}

impl RiverPass {
    pub(crate) fn new(_device: &wgpu::Device, _queue: &wgpu::Queue) -> Self {
        Self { meshes: Vec::new() }
    }

    pub(crate) fn upload_mesh(
        &mut self,
        _queue: &wgpu::Queue,
        vertices: &[RiverVertex],
        indices: &[u32],
        placement: RiverPlacement,
    ) -> Result<RiverMeshHandle, PoolError> {
        if vertices.is_empty() || indices.is_empty() {
            return Err(PoolError::EmptyMesh);
        }
        let entry = Some((placement, vertices.len() * 32, indices.len() * 4));
        if let Some(slot) = self.meshes.iter().position(Option::is_none) {
            self.meshes[slot] = entry;
            return Ok(RiverMeshHandle(slot as u32));
        }
        self.meshes.push(entry);
        Ok(RiverMeshHandle(self.meshes.len() as u32 - 1))
    }

    pub(crate) fn set_placement(&mut self, handle: RiverMeshHandle, placement: RiverPlacement) {
        if let Some(Some(entry)) = self.meshes.get_mut(handle.0 as usize) {
            entry.0 = placement;
        }
    }

    pub(crate) fn free_mesh(&mut self, handle: RiverMeshHandle) {
        if let Some(entry) = self.meshes.get_mut(handle.0 as usize) {
            *entry = None;
        }
    }

    pub(crate) fn stats(&self) -> RiverStats {
        let mut s = RiverStats::default();
        for (placement, vb, ib) in self.meshes.iter().flatten() {
            s.meshes += 1;
            s.vertex_bytes += vb;
            s.index_bytes += ib;
            if placement.visible {
                s.drawn_last_frame += 1;
            }
        }
        s
    }

    pub(crate) fn prepare_frame(&mut self, _queue: &wgpu::Queue, _frame: &FrameInput) {}

    pub(crate) fn encode_depth(
        &mut self,
        _device: &wgpu::Device,
        _encoder: &mut wgpu::CommandEncoder,
        _targets: &FrameTargets,
        _timer: &mut GpuTimer,
    ) {
        // Stub: nothing is drawn until workstream C lands.
    }

    pub(crate) fn reload(&mut self, _device: &wgpu::Device, _source: &str) -> Result<(), String> {
        Ok(())
    }
}
