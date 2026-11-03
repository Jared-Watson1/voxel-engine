//! Tonemapping from the HDR target into the swapchain (D25), and the fullscreen pipeline helper
//! the lighting pass shares.
//!
//! The curve is Khronos PBR Neutral (Khronos 3D Commerce, 2024,
//! <https://github.com/KhronosGroup/ToneMapping>): an identity with a small toe below the shoulder,
//! so a lit albedo reaches the screen with its authored hue and saturation, and a hue preserving
//! shoulder that desaturates only highlights towards white. On colours sampled from the
//! reference images (Lay of the Land), at their own brightness and twice it, PBR Neutral keeps at
//! least 0.97 of the saturation with at most 3.1 degrees of hue shift; the Narkowicz ACES fit
//! desaturates the sky and haze (down to 0.32 of the saturation) and shifts the sky's hue by up to
//! 8.6 degrees; AgX keeps hue but not saturation (down to 0.43).
//! `tests::pbr_neutral_keeps_reference_colours` records the comparison.
//!
//! M4 (D41) adds, in this order after the lighting: bloom (`bloom.wgsl`), the histogram auto
//! exposure (`exposure.wgsl`) writing the [`Exposure`] buffers every HDR pass reads its
//! pre-exposure from (group 0 binding 5 of the atmosphere's shared group, by frame parity), then
//! the tonemap. Interface commit: the bloom and exposure passes are encoded as no-ops, both
//! shaders are compiled at startup and on hot reload but used by no pipeline yet, both buffers
//! hold a pre-exposure of 1, and [`ExposureControl::Auto`] behaves as a fixed exposure at its
//! bias (todo, workstream P).

use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::timing::GpuTimer;
use crate::{FrameInput, FrameTargets, check_shader};

/// Scale from HDR radiance (in units of the sun's illuminance, see lighting.wgsl) to the tonemap
/// input at an exposure of 0 EV: pi, so a white Lambert surface facing a sun of illuminance 1
/// above the atmosphere maps to 1.0, the white of the curve, and a sunlit albedo reads close to
/// its authored value after the atmosphere's transmittance.
pub(crate) const EXPOSURE_CALIBRATION: f32 = std::f32::consts::PI;

pub(crate) const TONEMAP_WGSL: &str = include_str!("../../../assets/shaders/tonemap.wgsl");
/// Built in copy of `assets/shaders/bloom.wgsl`.
pub(crate) const BLOOM_WGSL: &str = include_str!("../../../assets/shaders/bloom.wgsl");
/// Built in copy of `assets/shaders/exposure.wgsl`.
pub(crate) const EXPOSURE_WGSL: &str = include_str!("../../../assets/shaders/exposure.wgsl");

/// How the frame's exposure is chosen (D41).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ExposureControl {
    /// The histogram auto exposure, offset by `bias_ev` stops (the `-` and `=` keys).
    Auto {
        /// Stops added to the metered exposure.
        bias_ev: f32,
    },
    /// A fixed exposure of `ev` stops, for screenshots, tests and `--exposure`.
    Fixed {
        /// Exposure in stops applied before the tonemap curve.
        ev: f32,
    },
}

impl ExposureControl {
    /// The stops the tonemap applies. Interface commit: the auto exposure is not metered yet, so
    /// `Auto` applies its bias as a fixed exposure (todo, workstream P).
    pub fn ev(self) -> f32 {
        match self {
            Self::Auto { bias_ev } => bias_ev,
            Self::Fixed { ev } => ev,
        }
    }
}

/// Matches `struct Exposure` in `assets/shaders/atmosphere.wgsl` and `exposure.wgsl`
/// (engineering rule 9): the exposure buffer at group 0 binding 5 (D41).
///
/// Frame parity (D41): the post pass owns two buffers of this layout
/// ([`PostPass::exposure_buffers`]), and the renderer counts frames. On a frame of parity `N`
/// the exposure pass writes buffer `N`, and the lighting (and the water pass until it folds
/// into the lighting) reads `pre` from buffer `N - 1` (that is `1 - N`) through the group 0
/// variant [`crate::atmosphere::AtmospherePass::shared_full`] selects; the tonemap scales by the
/// ratio of the two. Both variants are built once, so no bind group is created per frame. This
/// struct's layout and the lighting's read of `exposure.pre` never change. Until workstream P
/// writes them, both buffers hold [`Exposure::INITIAL`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct Exposure {
    /// Scale the lighting multiplies its radiance by: the exposure of the frame before.
    pub pre: f32,
    /// Adapted exposure in stops.
    pub ev: f32,
    /// Metered exposure in stops the adaptation moves towards.
    pub target_ev: f32,
    /// Bins of log luminance.
    pub histogram: [u32; 256],
}

const _: () = assert!(size_of::<Exposure>() == 1036);

impl Exposure {
    /// A pre-exposure of 1 at 0 EV with an empty histogram: the frame of an unexposed HDR target.
    pub(crate) const INITIAL: Self = Self {
        pre: 1.0,
        ev: 0.0,
        target_ev: 0.0,
        histogram: [0; 256],
    };
}

/// Matches `struct Tonemap` in `assets/shaders/tonemap.wgsl` (engineering rule 9).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct TonemapUniform {
    /// x: exposure scale `EXPOSURE_CALIBRATION * 2^ev`. yzw: reserved.
    pub params: [f32; 4],
}

const _: () = assert!(size_of::<TonemapUniform>() == 16);

pub(crate) struct PostPass {
    uniform: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    pipeline: wgpu::RenderPipeline,
    target_format: wgpu::TextureFormat,
    /// Bind group per [`HdrSource`], rebuilt when the targets are recreated.
    bind_groups: [Option<(u64, wgpu::BindGroup)>; 2],
    /// The two [`Exposure`] buffers by frame parity, bound by the atmosphere's shared group 0 at
    /// binding 5.
    exposure: [wgpu::Buffer; 2],
}

/// The HDR target the tonemap reads: the lighting pass's, or on frames where the water pass ran
/// its copy with the water drawn (D33).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HdrSource {
    Lit,
    Water,
}

impl PostPass {
    pub(crate) fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tonemap uniform"),
            size: size_of::<TonemapUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tonemap"),
            entries: &[uniform_entry(0), texture_entry(1, false)],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tonemap"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = fullscreen_pipeline(
            device,
            &pipeline_layout,
            "tonemap.wgsl",
            TONEMAP_WGSL,
            target_format,
        )
        .expect("the built in tonemap shader must compile");
        check_shader(device, "bloom.wgsl", BLOOM_WGSL)
            .expect("the built in bloom shader must compile");
        check_shader(device, "exposure.wgsl", EXPOSURE_WGSL)
            .expect("the built in exposure shader must compile");
        let exposure = ["exposure (even frames)", "exposure (odd frames)"].map(|label| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::bytes_of(&Exposure::INITIAL),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            })
        });
        Self {
            uniform,
            layout,
            pipeline_layout,
            pipeline,
            target_format,
            bind_groups: [None, None],
            exposure,
        }
    }

    /// The [`Exposure`] buffers, index `i` written on frames of parity `i`, for the atmosphere's
    /// shared group 0 ([`crate::atmosphere::AtmospherePass::set_exposure_buffers`]).
    pub(crate) fn exposure_buffers(&self) -> [&wgpu::Buffer; 2] {
        [&self.exposure[0], &self.exposure[1]]
    }

    pub(crate) fn reload(&mut self, device: &wgpu::Device, source: &str) -> Result<(), String> {
        self.pipeline = fullscreen_pipeline(
            device,
            &self.pipeline_layout,
            "tonemap.wgsl",
            source,
            self.target_format,
        )?;
        Ok(())
    }

    /// Compiles new `bloom.wgsl` source; nothing is replaced while no pipeline uses it.
    pub(crate) fn reload_bloom(
        &mut self,
        device: &wgpu::Device,
        source: &str,
    ) -> Result<(), String> {
        check_shader(device, "bloom.wgsl", source)
    }

    /// Compiles new `exposure.wgsl` source; nothing is replaced while no pipeline uses it.
    pub(crate) fn reload_exposure(
        &mut self,
        device: &wgpu::Device,
        source: &str,
    ) -> Result<(), String> {
        check_shader(device, "exposure.wgsl", source)
    }

    pub(crate) fn prepare_frame(&self, queue: &wgpu::Queue, frame: &FrameInput) {
        let uniform = TonemapUniform {
            params: [
                EXPOSURE_CALIBRATION * frame.exposure.ev().exp2(),
                0.0,
                0.0,
                0.0,
            ],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
    }

    /// The bloom pyramid over the lit frame, timed as `"bloom"` (D41). Interface commit: a no-op
    /// slot (todo, workstream P).
    pub(crate) fn encode_bloom(
        &mut self,
        _device: &wgpu::Device,
        _encoder: &mut wgpu::CommandEncoder,
        _targets: &FrameTargets,
        _timer: &mut GpuTimer,
    ) {
    }

    /// The histogram and the adaptation into exposure buffer `parity` (the frame's parity), timed
    /// as `"exposure"` (D41). Interface commit: a no-op slot (todo, workstream P).
    pub(crate) fn encode_exposure(
        &mut self,
        _device: &wgpu::Device,
        _encoder: &mut wgpu::CommandEncoder,
        _targets: &FrameTargets,
        _parity: usize,
        _timer: &mut GpuTimer,
    ) {
    }

    /// Tonemaps the lighting pass's HDR target into `target` (the atmosphere tests' harness).
    #[cfg(test)]
    pub(crate) fn encode_tonemap(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        targets: &FrameTargets,
        target: &wgpu::TextureView,
        timer: &mut GpuTimer,
    ) {
        self.encode_tonemap_from(device, encoder, targets, HdrSource::Lit, target, 0, timer);
    }

    /// Tonemaps the HDR target `source` names into `target`. `parity` is the frame's parity, so
    /// the tonemap can find this frame's exposure buffer and the previous frame's (unused at the
    /// interface commit, workstream P).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_tonemap_from(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        targets: &FrameTargets,
        source: HdrSource,
        target: &wgpu::TextureView,
        _parity: usize,
        timer: &mut GpuTimer,
    ) {
        profiling::scope!("tonemap pass");
        let (slot, hdr) = match source {
            HdrSource::Lit => (0, &targets.hdr),
            HdrSource::Water => (1, &targets.hdr_water),
        };
        if self.bind_groups[slot]
            .as_ref()
            .is_none_or(|(generation, _)| *generation != targets.generation)
        {
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tonemap"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(hdr),
                    },
                ],
            });
            self.bind_groups[slot] = Some((targets.generation, group));
        }
        let Some((_, bind_group)) = &self.bind_groups[slot] else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("tonemap"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timer.render_writes("tonemap"),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

pub(crate) fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// A texture read with `textureLoad` (no sampler), float or depth.
pub(crate) fn texture_entry(binding: u32, depth: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: if depth {
                wgpu::TextureSampleType::Depth
            } else {
                wgpu::TextureSampleType::Float { filterable: false }
            },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

/// A fullscreen triangle pipeline (`vs_main` and `fs_main`, no vertex buffers, no depth) built
/// inside a validation error scope so a bad hot reload returns an error instead of aborting.
pub(crate) fn fullscreen_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    label: &str,
    source: &str,
    format: wgpu::TextureFormat,
) -> Result<wgpu::RenderPipeline, String> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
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
mod tests {
    use super::*;

    #[test]
    fn tonemap_uniform_matches_the_wgsl() {
        let (size, offsets) = crate::atmosphere::tests::wgsl_struct_layout(TONEMAP_WGSL, "Tonemap");
        assert_eq!(size as usize, size_of::<TonemapUniform>());
        assert_eq!(offsets, [0]);
    }

    #[test]
    fn exposure_buffer_matches_both_wgsl_declarations() {
        for source in [crate::atmosphere::ATMOSPHERE_WGSL, EXPOSURE_WGSL] {
            let (size, offsets) = crate::atmosphere::tests::wgsl_struct_layout(source, "Exposure");
            assert_eq!(size as usize, size_of::<Exposure>());
            assert_eq!(
                offsets,
                [
                    std::mem::offset_of!(Exposure, pre),
                    std::mem::offset_of!(Exposure, ev),
                    std::mem::offset_of!(Exposure, target_ev),
                    std::mem::offset_of!(Exposure, histogram),
                ]
                .map(|o| o as u32)
            );
        }
    }

    #[test]
    fn the_exposure_control_gives_the_tonemap_its_stops() {
        assert_eq!(ExposureControl::Fixed { ev: 0.5 }.ev(), 0.5);
        assert_eq!(ExposureControl::Auto { bias_ev: -1.0 }.ev(), -1.0);
    }

    /// Mirror of `pbr_neutral` in tonemap.wgsl.
    fn pbr_neutral(c: [f64; 3]) -> [f64; 3] {
        const START: f64 = 0.76;
        const DESATURATION: f64 = 0.15;
        let x = c[0].min(c[1]).min(c[2]);
        let offset = if x < 0.08 { x - 6.25 * x * x } else { 0.04 };
        let mut c = c.map(|v| v - offset);
        let peak = c[0].max(c[1]).max(c[2]);
        if peak < START {
            return c;
        }
        let d = 1.0 - START;
        let new_peak = 1.0 - d * d / (peak + d - START);
        c = c.map(|v| v * new_peak / peak);
        let g = 1.0 - 1.0 / (DESATURATION * (peak - new_peak) + 1.0);
        c.map(|v| v + (new_peak - v) * g)
    }

    /// The placeholder curve: Narkowicz 2016's fit of the ACES reference rendering transform.
    fn aces_fit(c: [f64; 3]) -> [f64; 3] {
        c.map(|x| ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0))
    }

    /// AgX with the base look (Troy Sobotka; the minimal fit by bwrensch), returning linear sRGB.
    fn agx(c: [f64; 3]) -> [f64; 3] {
        const INSET: [[f64; 3]; 3] = [
            [
                0.842_479_062_253_094,
                0.078_433_599_999_999_2,
                0.079_223_745_147_764_3,
            ],
            [
                0.042_328_242_261_012_3,
                0.878_468_636_469_772,
                0.079_166_127_460_543_4,
            ],
            [0.042_375_654_905_705_1, 0.078_433_6, 0.879_142_973_793_104],
        ];
        const OUTSET: [[f64; 3]; 3] = [
            [
                1.196_879_005_120_17,
                -0.098_020_881_140_136_8,
                -0.099_029_744_079_720_5,
            ],
            [
                -0.052_896_851_757_456_2,
                1.151_903_129_904_17,
                -0.098_961_176_844_843_3,
            ],
            [
                -0.052_971_635_514_443_8,
                -0.098_043_450_117_124_1,
                1.151_073_672_641_16,
            ],
        ];
        let mul = |m: [[f64; 3]; 3], v: [f64; 3]| {
            std::array::from_fn::<f64, 3, _>(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2])
        };
        let (min_ev, max_ev) = (-12.473_931_188, 4.026_068_812);
        let v = mul(INSET, c).map(|x| {
            let x = (x.max(1.0e-10).log2().clamp(min_ev, max_ev) - min_ev) / (max_ev - min_ev);
            let x2 = x * x;
            let x4 = x2 * x2;
            15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x
                - 0.00232
        });
        mul(OUTSET, v).map(|x| x.clamp(0.0, 1.0).powf(2.2))
    }

    fn srgb_encode(x: f64) -> f64 {
        let x = x.clamp(0.0, 1.0);
        if x <= 0.003_130_8 {
            12.92 * x
        } else {
            1.055 * x.powf(1.0 / 2.4) - 0.055
        }
    }

    fn srgb_decode(x: f64) -> f64 {
        if x <= 0.040_45 {
            x / 12.92
        } else {
            ((x + 0.055) / 1.055).powf(2.4)
        }
    }

    /// Hue in degrees and HSV saturation of a display (sRGB encoded) colour.
    fn hue_saturation(c: [f64; 3]) -> (f64, f64) {
        let max = c[0].max(c[1]).max(c[2]);
        let min = c[0].min(c[1]).min(c[2]);
        let chroma = max - min;
        let hue = if chroma <= 0.0 {
            0.0
        } else if max == c[0] {
            60.0 * ((c[1] - c[2]) / chroma).rem_euclid(6.0)
        } else if max == c[1] {
            60.0 * ((c[2] - c[0]) / chroma + 2.0)
        } else {
            60.0 * ((c[0] - c[1]) / chroma + 4.0)
        };
        (hue, if max > 0.0 { chroma / max } else { 0.0 })
    }

    /// Colours sampled from the Lay of the Land references (sRGB, 8 bit): canopy and grass from
    /// the vista and the ground capture, the zenith and the mid sky, the haze on the far ridge.
    const REFERENCE: [(&str, [u8; 3]); 5] = [
        ("canopy", [82, 102, 27]),
        ("grass", [96, 119, 41]),
        ("zenith sky", [124, 159, 192]),
        ("mid sky", [156, 188, 210]),
        ("ridge haze", [171, 164, 143]),
    ];

    /// Treats each reference colour as the scene value the curve should reproduce (its linear
    /// value at exposure 1, then twice as bright for a sunlit highlight) and measures the hue
    /// shift and the saturation kept on the display.
    #[test]
    fn pbr_neutral_keeps_reference_colours() {
        type Curve = fn([f64; 3]) -> [f64; 3];
        let curves: [(&str, Curve); 3] = [
            ("PBR Neutral", pbr_neutral),
            ("ACES fit", aces_fit),
            ("AgX", agx),
        ];
        let mut worst = Vec::new();
        for (curve_name, curve) in curves {
            let mut worst_hue: f64 = 0.0;
            let mut worst_saturation: f64 = f64::MAX;
            for (name, rgb) in REFERENCE {
                let display = rgb.map(|v| f64::from(v) / 255.0);
                let linear = display.map(srgb_decode);
                let (hue, saturation) = hue_saturation(display);
                for scale in [1.0, 2.0] {
                    let out = curve(linear.map(|v| v * scale)).map(srgb_encode);
                    let (h, s) = hue_saturation(out);
                    let shift = (h - hue).abs().min(360.0 - (h - hue).abs());
                    let kept = s / saturation;
                    eprintln!(
                        "{curve_name:12} {name:11} x{scale}: display {:?} hue shift {shift:5.1} deg, saturation kept {kept:4.2}",
                        out.map(|v| (v * 255.0).round() as u8)
                    );
                    worst_hue = worst_hue.max(shift);
                    worst_saturation = worst_saturation.min(kept);
                }
            }
            worst.push((curve_name, worst_hue, worst_saturation));
        }
        eprintln!("worst hue shift and saturation kept: {worst:?}");
        let (_, neutral_hue, neutral_saturation) = worst[0];
        // PBR Neutral keeps every reference colour within a few degrees of hue and keeps most
        // of its saturation, also at twice the brightness; it does better on both than the
        // others.
        assert!(neutral_hue < 4.0, "{worst:?}");
        assert!(neutral_saturation > 0.85, "{worst:?}");
        for (name, hue, saturation) in &worst[1..] {
            assert!(
                *hue > neutral_hue || *saturation < neutral_saturation,
                "{name} does not lose to PBR Neutral: {worst:?}"
            );
        }
    }
}
