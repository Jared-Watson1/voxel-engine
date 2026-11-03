//! Screen space ambient occlusion (D40): half resolution GTAO after Jimenez et al. 2016, ported
//! from XeGTAO (MIT) in `assets/shaders/ao.wgsl`, into the AO target the lighting pass reads at
//! group 3 binding 3 through `ao_sample.wgsl` with a bilateral upsample. Applied to the sky
//! ambient, the bounce and the specular ambient, never to the sun; timed as `"ao"` against
//! `Budgets::AO_MS`.
//!
//! Interface commit: the pass is encoded as a no-op and the lighting binds a 1 x 1 target of 1
//! (unoccluded) (todo, workstream A); `ao.wgsl` is compiled at startup and on hot reload but used
//! by no pipeline yet.

use crate::timing::GpuTimer;
use crate::{FrameTargets, check_shader};

/// Built in copy of `assets/shaders/ao.wgsl`, the AO pass.
pub(crate) const AO_WGSL: &str = include_str!("../../../assets/shaders/ao.wgsl");
/// Built in copy of `assets/shaders/ao_sample.wgsl`, part of the lighting module.
pub(crate) const AO_SAMPLE_WGSL: &str = include_str!("../../../assets/shaders/ao_sample.wgsl");

/// Format of the AO target: occlusion from 0 (occluded) to 1, filterable.
pub(crate) const AO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

/// The AO target and the pass that fills it.
pub(crate) struct AoPass {
    view: wgpu::TextureView,
    /// Changes whenever the target is replaced (a resize), so the lighting rebuilds its bind
    /// group.
    generation: u64,
}

impl AoPass {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        check_shader(device, "ao.wgsl", AO_WGSL).expect("the built in AO shader must compile");
        let size = wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ao (stub)"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: AO_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            texture.as_image_copy(),
            &[u8::MAX],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(1),
                rows_per_image: Some(1),
            },
            size,
        );
        Self {
            view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
            generation: 0,
        }
    }

    /// Recreates the half resolution targets for a new surface size. Interface commit: the 1 x 1
    /// stub stays (todo, workstream A).
    pub(crate) fn resize(&mut self, _device: &wgpu::Device, _width: u32, _height: u32) {}

    /// The AO pass after the G-buffer and before the lighting. Interface commit: a no-op slot
    /// (todo, workstream A).
    pub(crate) fn encode(
        &mut self,
        _device: &wgpu::Device,
        _encoder: &mut wgpu::CommandEncoder,
        _targets: &FrameTargets,
        _timer: &mut GpuTimer,
    ) {
    }

    /// Compiles new `ao.wgsl` source; nothing is replaced while no pipeline uses it.
    pub(crate) fn reload(&mut self, device: &wgpu::Device, source: &str) -> Result<(), String> {
        check_shader(device, "ao.wgsl", source)
    }

    pub(crate) fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }
}
