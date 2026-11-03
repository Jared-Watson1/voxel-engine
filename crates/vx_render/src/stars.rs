//! The night sky's inputs (D43): the star catalogue as the renderer receives it, bucketed on six
//! 32 x 32 face grids of the celestial (system) axes into the storage buffer the lighting pass
//! reads at group 3 binding 10 through `night.wgsl`, and the rotation that turns the stars with
//! the planet ([`NightView`]).
//!
//! Interface commit: [`StarBuffer::set_catalogue`] stores nothing and the lighting binds a
//! 16 byte buffer of zeros (todo, workstream N).

use glam::Mat3;

/// Built in copy of `assets/shaders/night.wgsl`, part of the lighting module.
pub(crate) const NIGHT_WGSL: &str = include_str!("../../../assets/shaders/night.wgsl");

/// One star for [`crate::Renderer::set_star_catalogue`], from `vx_universe::starfield`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StarRecord {
    /// Unit direction towards the star in celestial (system) axes.
    pub direction: [f32; 3],
    /// Illuminance above the atmosphere in the renderer's units (1 is the Sun at 1 AU).
    pub illuminance: f32,
    /// Linear colour with unit luminance (`vx_universe::photometry::star_rgb`).
    pub rgb: [f32; 3],
}

/// The sky's orientation for one frame (D43).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NightView {
    /// Rotation from celestial (system) axes to the planet's body fixed axes, the inverse of
    /// `SystemSnapshot::planet_rotation`, computed in f64 by the caller.
    pub celestial_to_body: Mat3,
}

impl Default for NightView {
    fn default() -> Self {
        Self {
            celestial_to_body: Mat3::IDENTITY,
        }
    }
}

/// The star buckets on the GPU.
pub(crate) struct StarBuffer {
    buffer: wgpu::Buffer,
    /// Changes whenever the buffer is replaced, so the lighting rebuilds its bind group.
    generation: u64,
}

impl StarBuffer {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        Self {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("star buckets (stub)"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            generation: 0,
        }
    }

    /// Buckets and uploads the catalogue. Interface commit: a stub that stores nothing (todo,
    /// workstream N).
    pub(crate) fn set_catalogue(
        &mut self,
        _device: &wgpu::Device,
        _queue: &wgpu::Queue,
        _stars: &[StarRecord],
    ) {
    }

    pub(crate) fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }
}
