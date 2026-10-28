//! The water pass (D33): the ocean and lakes as an analytic surface per pixel from the planet's
//! water level map, shaded over the lit frame, and the underwater fog. Owned by M3 workstream C
//! after the interface commit; the pass is a stub here (no draw, the uniform and the level map
//! kept).

use vx_core::Budgets;

use crate::timing::GpuTimer;
use crate::{FrameInput, FrameTargets};

#[allow(dead_code)]
pub(crate) const WATER_WGSL: &str = include_str!("../../../assets/shaders/water.wgsl");

/// The planet's water levels for the GPU: six faces of `(cells_per_face + 1)^2` nodes, face
/// major, row major, metres relative to the mean radius; a value under -1e30 means no water
/// (`PlanetAtlas::NO_WATER` in `vx_worldgen`). Sampled through the cube sphere mapping of D21.
#[derive(Debug, Clone, Copy)]
pub struct WaterLevelMap<'a> {
    pub cells_per_face: u32,
    pub layers: &'a [f32],
}

/// Per frame water inputs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaterView {
    /// Draw water at all (false before the atlas is ready and in tests without water).
    pub enabled: bool,
    /// Simulation time for the wave pattern, seconds (wrapped by the caller to keep f32 exact).
    pub time_s: f32,
}

impl Default for WaterView {
    fn default() -> Self {
        Self {
            enabled: false,
            time_s: 0.0,
        }
    }
}

const _: () = assert!(Budgets::WATER_MS > 0.0);

pub(crate) struct WaterPass {
    level_map: Option<(u32, usize)>,
    view: WaterView,
}

impl WaterPass {
    pub(crate) fn new(_device: &wgpu::Device, _queue: &wgpu::Queue) -> Self {
        Self {
            level_map: None,
            view: WaterView::default(),
        }
    }

    pub(crate) fn set_level_map(
        &mut self,
        _device: &wgpu::Device,
        _queue: &wgpu::Queue,
        map: &WaterLevelMap,
    ) {
        let nodes = (map.cells_per_face as usize + 1).pow(2) * 6;
        if map.layers.len() != nodes {
            tracing::error!(
                "water level map has {} values, expected {nodes} for {} cells per face",
                map.layers.len(),
                map.cells_per_face
            );
            return;
        }
        self.level_map = Some((map.cells_per_face, map.layers.len()));
    }

    pub(crate) fn prepare_frame(
        &mut self,
        _queue: &wgpu::Queue,
        frame: &FrameInput,
        _width: u32,
        _height: u32,
    ) {
        self.view = frame.water;
    }

    pub(crate) fn encode(
        &mut self,
        _device: &wgpu::Device,
        _encoder: &mut wgpu::CommandEncoder,
        _targets: &FrameTargets,
        _timer: &mut GpuTimer,
    ) {
        // Stub: the water pass draws nothing until workstream C lands; the tonemap reads `hdr`.
        let _ = (&self.level_map, &self.view);
    }

    pub(crate) fn reload(&mut self, _device: &wgpu::Device, _source: &str) -> Result<(), String> {
        Ok(())
    }
}
