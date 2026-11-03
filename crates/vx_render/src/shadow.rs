//! The sun's shadow maps (D37) and the mountain shadows beyond them (D38, stretch): the frame's
//! shadow inputs ([`ShadowView`]), the uniform the lighting reads them through
//! ([`ShadowUniform`], group 3 binding 11 of the lighting pass), the shadow array with its
//! comparison sampler (bindings 0 and 1), the far shadow map (binding 2) and the passes that
//! fill them.
//!
//! Every matrix arrives camera relative (D4): `vx_core::shadow` fits the cascades in f64 and
//! the game passes [`ShadowCascade::lookup_view_proj`], the matrix the cascade's front layer was
//! rendered with, so a layer filling over two frames never changes what the lighting reads.
//! Light space: right handed, `w` towards the light, depth 0 on the light's side to 1 far in
//! [`SHADOW_FORMAT`] compared with `LessEqual` (not reverse-Z).
//!
//! Interface commit: the cascade and far shadow passes are encoded as no-ops and the lighting
//! binds a 1 x 1 shadow array and far shadow map (todo, workstream S); `shadow.wgsl` is compiled
//! at startup and on hot reload but used by no pipeline yet.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

use crate::terrain::TerrainPass;
use crate::timing::GpuTimer;
use crate::{FrameInput, check_shader};

/// Built in copy of `assets/shaders/shadow.wgsl`, the cascade depth pass.
pub(crate) const SHADOW_WGSL: &str = include_str!("../../../assets/shaders/shadow.wgsl");
/// Built in copy of `assets/shaders/shadow_sample.wgsl`, part of the lighting module.
pub(crate) const SHADOW_SAMPLE_WGSL: &str =
    include_str!("../../../assets/shaders/shadow_sample.wgsl");

/// Format of the shadow array (D37): 16 bit depth, 0.7 mm per step over cascade 0's sphere.
pub const SHADOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth16Unorm;
/// Format of the far shadow map (D38): the height above which the light is visible per node.
pub(crate) const FAR_SHADOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;
/// Depth bias of every cascade in depth steps, a starting value (todo, tuned by workstream S).
const DEPTH_BIAS_STEPS: f32 = 2.0;
/// Normal offset in texels, scaled by `1 - n.l` in the lookup (Holbert 2011), a starting value
/// (todo, tuned by workstream S).
const NORMAL_OFFSET_TEXELS: f32 = 1.5;

/// Which chunk slots a cascade pass draws (D37).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderPart {
    /// Every visible caster.
    All,
    /// The casters in even chunk slots, the first half of the far cascade's back layer.
    EvenSlots,
    /// The casters in odd chunk slots, the second half.
    OddSlots,
}

/// The layer of a cascade a pass renders into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadowLayer {
    /// The layer the lighting reads.
    Front,
    /// The far cascade's back layer, swapped with the front when both halves are in.
    Back,
}

/// A cascade render in this frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CascadeRender {
    /// Camera relative metres to the layer's light clip space.
    pub view_proj: Mat4,
    /// The chunk slots drawn.
    pub part: RenderPart,
    /// The layer written.
    pub layer: ShadowLayer,
}

/// One cascade as the lighting reads it, and its render this frame if any.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowCascade {
    /// The matrix the front layer was rendered with: camera relative metres to its light clip
    /// space.
    pub lookup_view_proj: Mat4,
    /// Width of one texel in metres.
    pub texel_m: f32,
    /// Far end of the cascade's split, metres from the camera.
    pub split_far_m: f32,
    /// The render this frame, `None` when the cascade keeps its maps.
    pub render: Option<CascadeRender>,
}

impl Default for ShadowCascade {
    fn default() -> Self {
        Self {
            lookup_view_proj: Mat4::IDENTITY,
            texel_m: 0.0,
            split_far_m: 0.0,
            render: None,
        }
    }
}

/// The light the cascades follow: the sun, or the moon at night (D43).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowLight {
    /// Unit direction towards the light in body fixed axes.
    pub direction: Vec3,
    /// Illuminance of the light above the atmosphere in the renderer's units, per channel.
    pub illuminance: Vec3,
}

/// The shadows of one frame (D37).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowView {
    /// The light the cascades were fitted to.
    pub light: ShadowLight,
    /// Per cascade; the entries from `count` on are unused.
    pub cascades: [ShadowCascade; 4],
    /// Cascades in use, 0 to 4.
    pub count: u32,
    /// Shadow strength from 1 near the ground to 0 above `LightingParams::shadow_fade_m`.
    pub fade: f32,
}

/// The planet's elevation for the far shadow pass (D38): six faces of `(cells_per_face + 1)^2`
/// nodes, face major, row major, in metres relative to the mean radius, sampled through the cube
/// sphere mapping of D21 like the [`crate::WaterLevelMap`], so the renderer never depends on the
/// generator. Shared, not copied, by the renderer.
#[derive(Debug, Clone)]
pub struct ElevationMap {
    /// Cells per face edge; every face holds `cells_per_face + 1` nodes per edge.
    pub cells_per_face: u32,
    /// Elevation per node.
    pub heights_m: Arc<[f32]>,
}

impl ElevationMap {
    /// The map of `heights_m`, laid out as `PlanetAtlas::elevation_layers` in `vx_worldgen`.
    pub fn new(cells_per_face: u32, heights_m: &[f32]) -> Self {
        Self {
            cells_per_face,
            heights_m: Arc::from(heights_m),
        }
    }
}

/// Matches `struct Shadow` in `assets/shaders/shadow_sample.wgsl` (engineering rule 9).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct ShadowUniform {
    /// Per cascade: camera relative metres to the cascade's light clip space.
    pub view_proj: [[[f32; 4]; 4]; 4],
    /// Per cascade, x: texel size in metres. y: far end of the split. z: depth bias. w: normal
    /// offset in texels.
    pub cascades: [[f32; 4]; 4],
    /// xyz: unit direction towards the shadow light. w: 0.
    pub light_direction: [f32; 4],
    /// rgb: illuminance of the shadow light. w: 0.
    pub light_illuminance: [f32; 4],
    /// Cascades in use, 0 without shadows.
    pub count: u32,
    /// Shadow strength from 1 to 0.
    pub fade: f32,
    /// Pads the struct to 368 bytes. Always 0.
    pub padding: [u32; 2],
}

const _: () = assert!(size_of::<ShadowUniform>() == 368);
const _: () = assert!(std::mem::offset_of!(ShadowUniform, cascades) == 256);
const _: () = assert!(std::mem::offset_of!(ShadowUniform, light_direction) == 320);
const _: () = assert!(std::mem::offset_of!(ShadowUniform, count) == 352);

impl ShadowUniform {
    /// The uniform of `view`; no cascades without one.
    pub(crate) fn new(view: Option<&ShadowView>) -> Self {
        let bias = DEPTH_BIAS_STEPS / f32::from(u16::MAX);
        match view {
            Some(v) => Self {
                view_proj: v.cascades.map(|c| c.lookup_view_proj.to_cols_array_2d()),
                cascades: v
                    .cascades
                    .map(|c| [c.texel_m, c.split_far_m, bias, NORMAL_OFFSET_TEXELS]),
                light_direction: v.light.direction.extend(0.0).to_array(),
                light_illuminance: v.light.illuminance.extend(0.0).to_array(),
                count: v.count.min(4),
                fade: v.fade,
                padding: [0; 2],
            },
            None => Self {
                view_proj: [Mat4::IDENTITY.to_cols_array_2d(); 4],
                cascades: [[0.0, 0.0, bias, NORMAL_OFFSET_TEXELS]; 4],
                light_direction: [0.0, 1.0, 0.0, 0.0],
                light_illuminance: [0.0; 4],
                count: 0,
                fade: 0.0,
                padding: [0; 2],
            },
        }
    }
}

/// The shadow array, the far shadow map and the uniform the lighting binds, and the cascade and
/// far shadow passes.
pub(crate) struct ShadowPass {
    uniform: wgpu::Buffer,
    maps: wgpu::TextureView,
    sampler: wgpu::Sampler,
    far: wgpu::TextureView,
    /// Changes whenever a view above is replaced, so the lighting rebuilds its bind group.
    generation: u64,
}

impl ShadowPass {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        check_shader(device, "shadow.wgsl", SHADOW_WGSL)
            .expect("the built in shadow shader must compile");
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow uniform"),
            size: size_of::<ShadowUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stub = |label, format, layers, usage: wgpu::TextureUsages| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: layers,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | usage,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2Array),
                    ..Default::default()
                })
        };
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow comparison"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        Self {
            uniform,
            maps: stub(
                "shadow array (stub)",
                SHADOW_FORMAT,
                1,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            ),
            sampler,
            far: stub(
                "far shadow map (stub)",
                FAR_SHADOW_FORMAT,
                6,
                wgpu::TextureUsages::COPY_DST,
            ),
            generation: 0,
        }
    }

    /// Writes the frame's [`ShadowUniform`].
    pub(crate) fn prepare_frame(&self, queue: &wgpu::Queue, frame: &FrameInput) {
        let uniform = ShadowUniform::new(frame.shadow.as_ref());
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
    }

    /// The cascade passes, serially before the main view's cull (D37): per rendered layer a cull
    /// of the terrain into the compacted buffer through its own `CullView` and a depth only draw
    /// timed as `"shadow 0"` to `"shadow 3"`. Interface commit: a no-op slot (todo, workstream
    /// S).
    pub(crate) fn encode_cascades(
        &mut self,
        _device: &wgpu::Device,
        _encoder: &mut wgpu::CommandEncoder,
        _terrain: &TerrainPass,
        _timer: &mut GpuTimer,
    ) {
    }

    /// The far shadow pass over the elevation map, timed as `"far shadow"` (D38, stretch).
    /// Interface commit: a no-op slot (todo, workstream S).
    pub(crate) fn encode_far(
        &mut self,
        _device: &wgpu::Device,
        _encoder: &mut wgpu::CommandEncoder,
        _timer: &mut GpuTimer,
    ) {
    }

    /// Uploads the planet's elevation for the far shadow pass. Interface commit: a stub that
    /// stores nothing (todo, workstream S).
    pub(crate) fn set_elevation_map(
        &mut self,
        _device: &wgpu::Device,
        _queue: &wgpu::Queue,
        _map: &ElevationMap,
    ) {
    }

    /// Compiles new `shadow.wgsl` source; nothing is replaced while no pipeline uses it.
    pub(crate) fn reload(&mut self, device: &wgpu::Device, source: &str) -> Result<(), String> {
        check_shader(device, "shadow.wgsl", source)
    }

    pub(crate) fn uniform(&self) -> &wgpu::Buffer {
        &self.uniform
    }

    pub(crate) fn maps(&self) -> &wgpu::TextureView {
        &self.maps
    }

    pub(crate) fn sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }

    pub(crate) fn far(&self) -> &wgpu::TextureView {
        &self.far
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atmosphere::tests::wgsl_struct_layout;
    use crate::lighting::lighting_source;

    #[test]
    fn shadow_uniform_layout_matches_the_wgsl() {
        let (size, offsets) = wgsl_struct_layout(&lighting_source(), "Shadow");
        assert_eq!(size as usize, size_of::<ShadowUniform>());
        assert_eq!(
            offsets,
            [
                std::mem::offset_of!(ShadowUniform, view_proj),
                std::mem::offset_of!(ShadowUniform, cascades),
                std::mem::offset_of!(ShadowUniform, light_direction),
                std::mem::offset_of!(ShadowUniform, light_illuminance),
                std::mem::offset_of!(ShadowUniform, count),
                std::mem::offset_of!(ShadowUniform, fade),
                std::mem::offset_of!(ShadowUniform, padding),
                std::mem::offset_of!(ShadowUniform, padding) + 4,
            ]
            .map(|o| o as u32)
        );
    }

    #[test]
    fn no_shadow_view_means_no_cascades() {
        assert_eq!(ShadowUniform::new(None).count, 0);
        let view = ShadowView {
            light: ShadowLight {
                direction: Vec3::Y,
                illuminance: Vec3::ONE,
            },
            cascades: [ShadowCascade {
                texel_m: 0.02,
                split_far_m: 20.0,
                ..ShadowCascade::default()
            }; 4],
            count: 7,
            fade: 1.0,
        };
        let u = ShadowUniform::new(Some(&view));
        assert_eq!(u.count, 4, "clamped to the array");
        assert_eq!(u.cascades[0][..2], [0.02, 20.0]);
    }
}
