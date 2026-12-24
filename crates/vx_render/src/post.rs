//! The post chain after the lighting (D25, D41): bloom, the histogram auto exposure and the
//! tonemap from the HDR target into the swapchain, and the fullscreen pipeline helper the
//! lighting pass shares. Frame order: lighting, bloom, exposure, tonemap.
//!
//! Pre-exposure (D41): the lighting (and every pass writing the HDR target) multiplies its
//! radiance by `pre` from the [`Exposure`] buffer the previous frame wrote, so a moonlit frame at
//! +14 EV stores about 3e-2 rather than f16 subnormals. The two buffers alternate by frame parity:
//! the exposure pass of a frame of parity `N` meters the frame, adapts from buffer `N - 1` and
//! writes buffer `N`; the tonemap applies `pi * pre(N) / pre(N - 1)`, so a changing exposure is
//! applied exactly once.
//!
//! Bloom (`bloom.wgsl`): the pyramid of Jimenez, "Next Generation Post Processing in Call of
//! Duty: Advanced Warfare" (SIGGRAPH 2014,
//! <https://www.iryoku.com/next-generation-post-processing-in-call-of-duty-advanced-warfare/>),
//! six `Rgba16Float` levels from half resolution, a 13 tap downsample with a Karis average on the
//! first level, a 3 x 3 tent upsample keeping a running mean, mixed into the frame at
//! `LightingParams::bloom_intensity` with no threshold. `Rg11b10Ufloat` would halve the chain but
//! is renderable only with an optional feature.
//!
//! Auto exposure (`exposure.wgsl`): a 256 bin histogram of log luminance over the half resolution
//! bloom level, binned by the first downsample as it stores the level (M4.7: a separate pass read
//! the level back for 0.07 to 0.2 ms at 1080p), and the mean of its 50 to 95 % window, after Opsenica, "Automatic Exposure Using a
//! Luminance Histogram" (2019, <https://bruop.github.io/exposure/>); below the mesopic threshold
//! the target follows only `night_adaptation` of the drop; clamped to `exposure_range_ev`;
//! adapting with the time constants of `adaptation_s` over the wall clock time between frames.
//! [`ExposureControl::Fixed`] runs the same passes but applies its own EV, so a fixed frame is
//! identical from frame to frame and its pass times are those of the automatic one.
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

use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use vx_core::LightingParams;
use wgpu::util::DeviceExt;

use crate::timing::GpuTimer;
use crate::{FrameInput, FrameTargets};

/// Scale from HDR radiance (in units of the sun's illuminance, see lighting.wgsl) to the tonemap
/// input at an exposure of 0 EV, `PI` in `tonemap.wgsl` and the metering's key in
/// `exposure.wgsl`: a white Lambert surface facing a sun of illuminance 1 above the atmosphere
/// maps to 1.0, the white of the curve, and a sunlit albedo reads close to its authored value
/// after the atmosphere's transmittance.
#[cfg(test)]
pub(crate) const EXPOSURE_CALIBRATION: f32 = std::f32::consts::PI;

pub(crate) const TONEMAP_WGSL: &str = include_str!("../../../assets/shaders/tonemap.wgsl");
/// Built in copy of `assets/shaders/bloom.wgsl`.
pub(crate) const BLOOM_WGSL: &str = include_str!("../../../assets/shaders/bloom.wgsl");
/// Built in copy of `assets/shaders/exposure.wgsl`.
pub(crate) const EXPOSURE_WGSL: &str = include_str!("../../../assets/shaders/exposure.wgsl");

/// Levels of the bloom chain, from half resolution down to 1/64 (D41). Fewer on a target too
/// small for six halvings.
pub(crate) const BLOOM_LEVELS: u32 = 6;
/// Format of the bloom chain: storage writable and filterable without optional features.
pub(crate) const BLOOM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Longest wall clock step the adaptation takes in one frame, so a stall (a hidden window, a
/// debugger) does not count as seconds of adaptation; above the frame time of a debug build.
const MAX_ADAPTATION_STEP_S: f32 = 1.0;
/// Bounds of a requested exposure or bias in stops, the widest the configuration allows
/// (`LightingParams::EXPOSURE_RANGE_EV`), so `2^ev` stays far inside f32.
const EV_LIMIT: f32 = 24.0;
/// Byte offset of `Exposure::histogram`, cleared before each frame's histogram.
const HISTOGRAM_OFFSET: u64 = std::mem::offset_of!(Exposure, histogram) as u64;
/// Texels of a row each histogram invocation bins, `RUN` in `exposure.wgsl`.
const HISTOGRAM_RUN: u32 = 8;
/// Stride of the per level bloom uniforms in their buffer, the default uniform offset alignment.
const LEVEL_UNIFORM_STRIDE: u64 = 256;
/// Bytes of the exposure readback: `pre`, `ev` and `target_ev`.
const READBACK_BYTES: u64 = 12;
const READBACK_SLOTS: usize = 3;
const MAP_PENDING: u8 = 0;
const MAP_OK: u8 = 1;
const MAP_FAILED: u8 = 2;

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

/// The exposure the GPU chose, read back a few frames late ([`crate::Renderer::exposure_readout`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExposureReadout {
    /// Stops applied to the frame: the adapted exposure plus the bias, or the fixed exposure.
    pub applied_ev: f32,
    /// Adapted exposure in stops before the bias; the fixed exposure in fixed mode.
    pub adapted_ev: f32,
    /// Metered exposure in stops the adaptation moves towards, within `exposure_range_ev`;
    /// metered in fixed mode too.
    pub target_ev: f32,
    /// Frames since the frame the values were written in.
    pub frames_old: u32,
}

/// Matches `struct Exposure` in `assets/shaders/atmosphere.wgsl`, `exposure.wgsl` and
/// `tonemap.wgsl` (engineering rule 9): the exposure buffer at group 0 binding 5 (D41).
///
/// Frame parity (D41): the post pass owns two buffers of this layout
/// ([`PostPass::exposure_buffers`]), and the renderer counts frames. On a frame of parity `N`
/// the exposure pass writes buffer `N`, and the lighting (and the water pass until it folds
/// into the lighting) reads `pre` from buffer `N - 1` (that is `1 - N`) through the group 0
/// variant [`crate::atmosphere::AtmospherePass::shared_full`] selects; the tonemap scales by the
/// ratio of the two. Both variants are built once, so no bind group is created per frame. This
/// struct's layout and the lighting's read of `exposure.pre` never change.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct Exposure {
    /// Scale the next frame's lighting multiplies its radiance by: `2^(ev + bias)` in the
    /// automatic mode, `2^ev` in the fixed one. The tonemap's calibration of pi is not in it.
    pub pre: f32,
    /// Adapted exposure in stops before the bias (the fixed exposure in fixed mode).
    pub ev: f32,
    /// Metered exposure in stops the adaptation moves towards, clamped to the range.
    pub target_ev: f32,
    /// Bins of log luminance, from `LOG2_MIN` to `LOG2_MAX` of `exposure.wgsl`; bin 0 holds
    /// everything darker and is not metered.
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

/// Matches `struct ExposureParams` in `assets/shaders/exposure.wgsl` (engineering rule 9).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct ExposureParamsUniform {
    /// Seconds since the previous frame.
    pub dt_s: f32,
    /// 1 for [`ExposureControl::Auto`], 0 for [`ExposureControl::Fixed`].
    pub auto_mode: f32,
    /// The bias in the automatic mode, the exposure in the fixed one, in stops.
    pub ev: f32,
    /// `LightingParams::night_adaptation`.
    pub night_adaptation: f32,
    /// `LightingParams::exposure_range_ev`.
    pub range_ev: [f32; 2],
    /// `LightingParams::adaptation_s`: the scene brightening, then darkening.
    pub adaptation_s: [f32; 2],
}

const _: () = assert!(size_of::<ExposureParamsUniform>() == 32);

/// Matches `struct BloomLevel` in `assets/shaders/bloom.wgsl` (engineering rule 9).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct BloomLevelUniform {
    /// Upsample: weight of the coarser level in the running mean.
    pub coarse_weight: f32,
    /// Downsample: 1 for the Karis average, 0 for the plain one.
    pub karis: f32,
    /// Pads the struct to 16 bytes. Always 0.
    pub pad: [f32; 2],
}

const _: () = assert!(size_of::<BloomLevelUniform>() == 16);

/// Matches `struct Tonemap` in `assets/shaders/tonemap.wgsl` (engineering rule 9).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct TonemapUniform {
    /// x: share of the bloom in the frame. yzw: gains of the white balance (D60).
    pub params: [f32; 4],
}

const _: () = assert!(size_of::<TonemapUniform>() == 16);

/// The fields of [`LightingParams`] the post chain reads, in shader precision.
#[derive(Debug, Clone, Copy, PartialEq)]
struct PostParams {
    bloom_intensity: f32,
    exposure_range_ev: [f32; 2],
    night_adaptation: f32,
    adaptation_s: [f32; 2],
}

impl From<&LightingParams> for PostParams {
    fn from(p: &LightingParams) -> Self {
        Self {
            bloom_intensity: p.bloom_intensity as f32,
            exposure_range_ev: p.exposure_range_ev.map(|ev| ev as f32),
            night_adaptation: p.night_adaptation as f32,
            adaptation_s: p.adaptation_s.map(|s| s as f32),
        }
    }
}

/// Sizes of the bloom levels for an HDR target of `size`: half resolution, then halving as mips
/// do, as many as fit up to [`BLOOM_LEVELS`].
pub(crate) fn bloom_level_sizes((width, height): (u32, u32)) -> Vec<(u32, u32)> {
    let base = ((width / 2).max(1), (height / 2).max(1));
    let mips = 32 - base.0.max(base.1).leading_zeros();
    (0..BLOOM_LEVELS.min(mips))
        .map(|i| ((base.0 >> i).max(1), (base.1 >> i).max(1)))
        .collect()
}

/// Nominal bytes of the post chain for an HDR target of `size`, counted in
/// `Budgets::GPU_FRAME_RESOURCES_BYTES`: the downsample chain, the upsample chain (levels 1 to
/// the last but one) and the two exposure buffers.
pub(crate) fn post_bytes(size: (u32, u32)) -> usize {
    let levels = bloom_level_sizes(size);
    let texel = crate::texel_bytes(BLOOM_FORMAT);
    let level_bytes = |&(w, h): &(u32, u32)| w as usize * h as usize * texel;
    let down: usize = levels.iter().map(level_bytes).sum();
    let up: usize = levels
        .iter()
        .skip(1)
        .take(levels.len().saturating_sub(2))
        .map(level_bytes)
        .sum();
    down + up + 2 * size_of::<Exposure>()
}

/// The bloom levels for one HDR size, with the bind groups that read and write them. The first
/// downsample and the tonemap read the HDR target too, so their groups live in [`HdrGroups`].
struct BloomChain {
    generation: u64,
    size: (u32, u32),
    levels: usize,
    /// One view per mip of the downsample texture.
    down: Vec<wgpu::TextureView>,
    /// `up[j]` is upsample level `j + 1`, a mip of the upsample texture; the tonemap does level
    /// 0's upsample.
    up: Vec<wgpu::TextureView>,
    /// Per level [`BloomLevelUniform`]s: downsample `i` at entry `i`, upsample `i` at
    /// `levels + i`.
    level_uniforms: wgpu::Buffer,
    /// `down_groups[i]` writes level `i` from level `i - 1`; index 0 is in [`HdrGroups`].
    down_groups: Vec<Option<wgpu::BindGroup>>,
    /// `up_groups[j]` writes upsample level `j + 1` from the level below.
    up_groups: Vec<wgpu::BindGroup>,
    /// The exposure pass's group per frame parity.
    exposure_groups: [wgpu::BindGroup; 2],
}

impl BloomChain {
    /// The coarser input of level 0's upsample, which the tonemap mixes with `down[0]`:
    /// upsample level 1, or the smallest level of a chain too short to have one.
    fn coarse(&self) -> &wgpu::TextureView {
        self.up
            .first()
            .or(self.down.get(1))
            .unwrap_or(&self.down[0])
    }

    fn uniform_binding(&self, index: usize) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.level_uniforms,
            offset: index as u64 * LEVEL_UNIFORM_STRIDE,
            size: wgpu::BufferSize::new(size_of::<BloomLevelUniform>() as u64),
        })
    }
}

/// The groups that bind an HDR target: the first downsample and the tonemap's group 0.
struct HdrGroups {
    generation: u64,
    first_down: wgpu::BindGroup,
    tonemap: wgpu::BindGroup,
}

struct Layouts {
    tonemap: wgpu::BindGroupLayout,
    exposure_pair: wgpu::BindGroupLayout,
    tonemap_pipeline: wgpu::PipelineLayout,
    down: wgpu::BindGroupLayout,
    up: wgpu::BindGroupLayout,
    down_pipeline: wgpu::PipelineLayout,
    /// The first downsample's: the downsample's group and [`Layouts::meter`].
    first_down_pipeline: wgpu::PipelineLayout,
    /// The frame's exposure buffer and the previous frame's, which the first downsample bins the
    /// histogram with.
    meter: wgpu::BindGroupLayout,
    up_pipeline: wgpu::PipelineLayout,
    exposure: wgpu::BindGroupLayout,
    exposure_pipeline: wgpu::PipelineLayout,
}

struct BloomPipelines {
    /// The first level's downsample, which also bins the exposure histogram.
    first: wgpu::ComputePipeline,
    down: wgpu::ComputePipeline,
    up: wgpu::ComputePipeline,
}

struct ExposurePipelines {
    histogram: wgpu::ComputePipeline,
    adapt: wgpu::ComputePipeline,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotState {
    Free,
    Copied,
    Mapping,
}

struct ReadbackSlot {
    buffer: wgpu::Buffer,
    state: SlotState,
    mapped: Arc<AtomicU8>,
    frame: u64,
}

/// Copies of the exposure state mapped without blocking, as [`GpuTimer`] reads its queries: a
/// copy encoded in one frame is mapped when the next frame is encoded (after its submission) and
/// collected when the map completes.
struct ExposureReadback {
    slots: Vec<ReadbackSlot>,
    frame: u64,
    latest: Option<([f32; 3], u64)>,
}

impl ExposureReadback {
    fn new(device: &wgpu::Device) -> Self {
        let slots = (0..READBACK_SLOTS)
            .map(|_| ReadbackSlot {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("exposure readback"),
                    size: READBACK_BYTES,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                state: SlotState::Free,
                mapped: Arc::new(AtomicU8::new(MAP_PENDING)),
                frame: 0,
            })
            .collect();
        Self {
            slots,
            frame: 0,
            latest: None,
        }
    }

    /// Maps the copies of earlier frames and collects finished maps; call before encoding a copy.
    fn poll(&mut self, device: &wgpu::Device) {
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
        let _ = device.poll(wgpu::PollType::Poll);
        for slot in self
            .slots
            .iter_mut()
            .filter(|s| s.state == SlotState::Mapping)
        {
            match slot.mapped.load(Ordering::Acquire) {
                MAP_PENDING => {}
                MAP_OK => {
                    let values = slot.buffer.get_mapped_range(..).ok().map(|v| {
                        let floats: &[f32] = bytemuck::cast_slice(&v[..READBACK_BYTES as usize]);
                        [floats[0], floats[1], floats[2]]
                    });
                    slot.buffer.unmap();
                    slot.state = SlotState::Free;
                    if let Some(values) = values
                        && self.latest.is_none_or(|(_, f)| f < slot.frame)
                    {
                        self.latest = Some((values, slot.frame));
                    }
                }
                _ => {
                    tracing::warn!("exposure readback failed to map");
                    slot.state = SlotState::Free;
                }
            }
        }
    }

    /// Copies the exposure state of `buffer` this frame when a slot is free.
    fn copy(&mut self, encoder: &mut wgpu::CommandEncoder, buffer: &wgpu::Buffer) {
        self.frame += 1;
        if let Some(slot) = self.slots.iter_mut().find(|s| s.state == SlotState::Free) {
            encoder.copy_buffer_to_buffer(buffer, 0, &slot.buffer, 0, READBACK_BYTES);
            slot.state = SlotState::Copied;
            slot.frame = self.frame;
        }
    }

    fn readout(&self) -> Option<ExposureReadout> {
        let ([pre, ev, target_ev], frame) = self.latest?;
        Some(ExposureReadout {
            applied_ev: pre.log2(),
            adapted_ev: ev,
            target_ev,
            frames_old: (self.frame - frame) as u32,
        })
    }
}

pub(crate) struct PostPass {
    tonemap_uniform: wgpu::Buffer,
    exposure_params: wgpu::Buffer,
    layouts: Layouts,
    tonemap: wgpu::RenderPipeline,
    bloom: BloomPipelines,
    metering: ExposurePipelines,
    target_format: wgpu::TextureFormat,
    sampler: wgpu::Sampler,
    /// The two [`Exposure`] buffers by frame parity, bound by the atmosphere's shared group 0 at
    /// binding 5.
    exposure: [wgpu::Buffer; 2],
    /// The tonemap's group 1 per frame parity: this frame's buffer, then the previous frame's.
    exposure_pairs: [wgpu::BindGroup; 2],
    /// The first downsample's group 1 per frame parity, the same pair with the first writable.
    meter_groups: [wgpu::BindGroup; 2],
    /// The parity whose exposure buffer the frame's first downsample binned the histogram into;
    /// without it the exposure pass bins the stored level itself.
    binned: Option<usize>,
    /// Whether the first downsample bins the histogram; off only in the timing test's A/B of
    /// the separate histogram pass.
    bin_in_bloom: bool,
    /// The local air's gains and stops (D60).
    white_balance: [f32; 3],
    air_bias_ev: f32,
    /// Rebuilt when the HDR target's generation changes (a resize).
    chain: Option<BloomChain>,
    /// Per [`HdrSource`], rebuilt with the chain or a new HDR target.
    hdr_groups: [Option<HdrGroups>; 2],
    params: PostParams,
    /// The Karis average on the first level; off only in the energy test.
    karis: bool,
    last_prepare: Option<Instant>,
    /// A fixed frame time for the adaptation tests, instead of the wall clock.
    dt_override: Option<f32>,
    readback: ExposureReadback,
}

/// The HDR target the tonemap reads: the lighting pass's, which holds the water since the fold
/// (D42).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HdrSource {
    Lit,
}

impl HdrSource {
    fn slot(self) -> usize {
        match self {
            Self::Lit => 0,
        }
    }

    fn view(self, targets: &FrameTargets) -> &wgpu::TextureView {
        match self {
            Self::Lit => &targets.hdr,
        }
    }
}

fn storage_buffer_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(size_of::<Exposure>() as u64),
        },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn layouts(device: &wgpu::Device) -> Layouts {
    use wgpu::TextureViewDimension::D2;
    let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries,
        })
    };
    let pipeline = |label, groups: &[&wgpu::BindGroupLayout]| {
        let groups: Vec<Option<&wgpu::BindGroupLayout>> =
            groups.iter().copied().map(Some).collect();
        device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &groups,
            immediate_size: 0,
        })
    };
    let storage_out = wgpu::BindGroupLayoutEntry {
        binding: 3,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: BLOOM_FORMAT,
            view_dimension: D2,
        },
        count: None,
    };
    let tonemap = layout(
        "tonemap",
        &[
            uniform_entry(0),
            texture_entry(1, false),
            crate::atmosphere::sampled_entry(2, D2),
            sampler_entry(3),
            crate::atmosphere::sampled_entry(4, D2),
            uniform_entry(5),
        ],
    );
    let exposure_pair = layout(
        "tonemap exposure",
        &[storage_buffer_entry(0, true), storage_buffer_entry(1, true)],
    );
    let down = layout(
        "bloom downsample",
        &[
            uniform_entry(0),
            crate::atmosphere::sampled_entry(1, D2),
            sampler_entry(2),
            storage_out,
        ],
    );
    let up = layout(
        "bloom upsample",
        &[
            uniform_entry(0),
            crate::atmosphere::sampled_entry(1, D2),
            sampler_entry(2),
            storage_out,
            texture_entry(4, false),
        ],
    );
    let meter = layout(
        "bloom exposure histogram",
        &[
            storage_buffer_entry(0, false),
            storage_buffer_entry(1, true),
        ],
    );
    let exposure = layout(
        "exposure",
        &[
            storage_buffer_entry(0, false),
            storage_buffer_entry(1, true),
            uniform_entry(2),
            texture_entry(3, false),
        ],
    );
    Layouts {
        tonemap_pipeline: pipeline("tonemap", &[&tonemap, &exposure_pair]),
        down_pipeline: pipeline("bloom downsample", &[&down]),
        first_down_pipeline: pipeline("bloom first downsample", &[&down, &meter]),
        up_pipeline: pipeline("bloom upsample", &[&up]),
        exposure_pipeline: pipeline("exposure", &[&exposure]),
        tonemap,
        exposure_pair,
        down,
        meter,
        up,
        exposure,
    }
}

/// Compute pipelines for `entries` (label, layout, entry point) of one module, built inside a
/// validation error scope so a bad hot reload returns an error instead of aborting.
fn compute_pipelines<const N: usize>(
    device: &wgpu::Device,
    file: &str,
    source: &str,
    entries: [(&str, &wgpu::PipelineLayout, &str); N],
) -> Result<[wgpu::ComputePipeline; N], String> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(file),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
    });
    let pipelines = entries.map(|(label, layout, entry)| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    });
    match pollster::block_on(scope.pop()) {
        None => Ok(pipelines),
        Some(error) => Err(error.to_string()),
    }
}

fn bloom_pipelines(
    device: &wgpu::Device,
    layouts: &Layouts,
    source: &str,
) -> Result<BloomPipelines, String> {
    let [first, down, up] = compute_pipelines(
        device,
        "bloom.wgsl",
        source,
        [
            (
                "bloom first downsample",
                &layouts.first_down_pipeline,
                "downsample_first",
            ),
            ("bloom downsample", &layouts.down_pipeline, "downsample"),
            ("bloom upsample", &layouts.up_pipeline, "upsample"),
        ],
    )?;
    Ok(BloomPipelines { first, down, up })
}

fn exposure_pipelines(
    device: &wgpu::Device,
    layouts: &Layouts,
    source: &str,
) -> Result<ExposurePipelines, String> {
    let [histogram, adapt] = compute_pipelines(
        device,
        "exposure.wgsl",
        source,
        [
            (
                "exposure histogram",
                &layouts.exposure_pipeline,
                "histogram",
            ),
            ("exposure adaptation", &layouts.exposure_pipeline, "adapt"),
        ],
    )?;
    Ok(ExposurePipelines { histogram, adapt })
}

impl PostPass {
    pub(crate) fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let uniform = |label, size: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let tonemap_uniform = uniform("tonemap uniform", size_of::<TonemapUniform>());
        let exposure_params = uniform("exposure params", size_of::<ExposureParamsUniform>());
        let layouts = layouts(device);
        let tonemap = fullscreen_pipeline(
            device,
            &layouts.tonemap_pipeline,
            "tonemap.wgsl",
            TONEMAP_WGSL,
            target_format,
        )
        .expect("the built in tonemap shader must compile");
        let bloom = bloom_pipelines(device, &layouts, BLOOM_WGSL)
            .expect("the built in bloom shader must compile");
        let metering = exposure_pipelines(device, &layouts, EXPOSURE_WGSL)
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
        let exposure_pairs = [0, 1].map(|parity| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tonemap exposure"),
                layout: &layouts.exposure_pair,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: exposure[parity].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: exposure[1 - parity].as_entire_binding(),
                    },
                ],
            })
        });
        let meter_groups = [0, 1].map(|parity| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bloom exposure histogram"),
                layout: &layouts.meter,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: exposure[parity].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: exposure[1 - parity].as_entire_binding(),
                    },
                ],
            })
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("bloom sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            tonemap_uniform,
            exposure_params,
            layouts,
            tonemap,
            bloom,
            metering,
            target_format,
            sampler,
            exposure,
            exposure_pairs,
            meter_groups,
            binned: None,
            bin_in_bloom: true,
            chain: None,
            hdr_groups: [None, None],
            params: PostParams::from(&LightingParams::default()),
            white_balance: [1.0; 3],
            air_bias_ev: 0.0,
            karis: true,
            last_prepare: None,
            dt_override: None,
            readback: ExposureReadback::new(device),
        }
    }

    /// The [`Exposure`] buffers, index `i` written on frames of parity `i`, for the atmosphere's
    /// shared group 0 ([`crate::atmosphere::AtmospherePass::set_exposure_buffers`]).
    pub(crate) fn exposure_buffers(&self) -> [&wgpu::Buffer; 2] {
        [&self.exposure[0], &self.exposure[1]]
    }

    /// Takes the bloom intensity and the exposure fields of `params`, validated by
    /// [`LightingParams::validate`]; [`LightingParams::default`] until called.
    pub(crate) fn set_params(&mut self, params: &LightingParams) {
        self.params = PostParams::from(params);
    }

    /// The latest exposure read back from the GPU, `None` until the first map completes.
    pub(crate) fn readout(&self) -> Option<ExposureReadout> {
        self.readback.readout()
    }

    /// Adapts by `dt_s` seconds per frame instead of the wall clock (tests), or by the wall
    /// clock again with `None`.
    #[cfg(test)]
    pub(crate) fn set_adaptation_step(&mut self, dt_s: Option<f32>) {
        self.dt_override = dt_s;
    }

    /// Compiles new `tonemap.wgsl` source and replaces the pipeline when it builds.
    pub(crate) fn reload(&mut self, device: &wgpu::Device, source: &str) -> Result<(), String> {
        self.tonemap = fullscreen_pipeline(
            device,
            &self.layouts.tonemap_pipeline,
            "tonemap.wgsl",
            source,
            self.target_format,
        )?;
        Ok(())
    }

    /// Compiles new `bloom.wgsl` source and replaces both bloom pipelines when both build.
    pub(crate) fn reload_bloom(
        &mut self,
        device: &wgpu::Device,
        source: &str,
    ) -> Result<(), String> {
        self.bloom = bloom_pipelines(device, &self.layouts, source)?;
        Ok(())
    }

    /// Compiles new `exposure.wgsl` source and replaces both exposure pipelines when both build.
    pub(crate) fn reload_exposure(
        &mut self,
        device: &wgpu::Device,
        source: &str,
    ) -> Result<(), String> {
        self.metering = exposure_pipelines(device, &self.layouts, source)?;
        Ok(())
    }

    /// Takes the grading of the local air (D60).
    pub(crate) fn set_air(&mut self, air: &crate::AirView) {
        self.white_balance = air.white_balance.map(|g| g as f32);
        self.air_bias_ev = air.exposure_bias_ev as f32;
    }

    /// Writes the frame's tonemap and exposure uniforms. The adaptation steps by the wall clock
    /// time since the previous call (eye adaptation follows real time, not the simulation clock),
    /// at most [`MAX_ADAPTATION_STEP_S`].
    pub(crate) fn prepare_frame(&mut self, queue: &wgpu::Queue, frame: &FrameInput) {
        let now = Instant::now();
        let elapsed = self
            .last_prepare
            .map_or(0.0, |t| now.duration_since(t).as_secs_f32());
        self.last_prepare = Some(now);
        let dt_s = self
            .dt_override
            .unwrap_or(elapsed)
            .clamp(0.0, MAX_ADAPTATION_STEP_S);
        let [r, g, b] = self.white_balance;
        let tonemap = TonemapUniform {
            params: [self.params.bloom_intensity, r, g, b],
        };
        queue.write_buffer(&self.tonemap_uniform, 0, bytemuck::bytes_of(&tonemap));
        let params = self.exposure_uniform(frame.exposure, dt_s);
        queue.write_buffer(&self.exposure_params, 0, bytemuck::bytes_of(&params));
    }

    fn exposure_uniform(&self, control: ExposureControl, dt_s: f32) -> ExposureParamsUniform {
        let (auto_mode, ev) = match control {
            ExposureControl::Auto { bias_ev } => (1.0, bias_ev),
            ExposureControl::Fixed { ev } => (0.0, ev),
        };
        let ev = ev + self.air_bias_ev;
        let p = &self.params;
        ExposureParamsUniform {
            dt_s,
            auto_mode,
            ev: if ev.is_finite() {
                ev.clamp(-EV_LIMIT, EV_LIMIT)
            } else {
                0.0
            },
            night_adaptation: p.night_adaptation,
            range_ev: p.exposure_range_ev,
            adaptation_s: p.adaptation_s.map(|s| s.max(1.0e-3)),
        }
    }

    /// Builds the bloom chain and the exposure pass's groups for an HDR target of `size` and
    /// `generation` unless they exist.
    fn ensure_chain(&mut self, device: &wgpu::Device, generation: u64, size: (u32, u32)) {
        if self
            .chain
            .as_ref()
            .is_some_and(|c| c.generation == generation && c.size == size)
        {
            return;
        }
        let sizes = bloom_level_sizes(size);
        let levels = sizes.len();
        let texture = |label, (width, height): (u32, u32), mips: usize| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: mips as u32,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: BLOOM_FORMAT,
                // Copyable for the tests' synthetic levels and readbacks.
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let mip_views = |texture: &wgpu::Texture, count: usize| -> Vec<wgpu::TextureView> {
            (0..count as u32)
                .map(|mip| {
                    texture.create_view(&wgpu::TextureViewDescriptor {
                        base_mip_level: mip,
                        mip_level_count: Some(1),
                        ..Default::default()
                    })
                })
                .collect()
        };
        let down_texture = texture("bloom downsample", sizes[0], levels);
        let up_texture = (levels > 2).then(|| texture("bloom upsample", sizes[1], levels - 2));
        let down = mip_views(&down_texture, levels);
        let up = up_texture
            .as_ref()
            .map_or_else(Vec::new, |t| mip_views(t, levels - 2));
        // Entries 0 to levels - 1 for the downsamples, then one per upsample level.
        let mut uniforms = vec![0u8; (2 * levels) * LEVEL_UNIFORM_STRIDE as usize];
        for i in 0..levels {
            let down_level = BloomLevelUniform {
                coarse_weight: 0.0,
                karis: if i == 0 && self.karis { 1.0 } else { 0.0 },
                pad: [0.0; 2],
            };
            let at = i * LEVEL_UNIFORM_STRIDE as usize;
            uniforms[at..at + 16].copy_from_slice(bytemuck::bytes_of(&down_level));
            // The running mean of the levels from `i` down: those below `i` over all of them.
            let below = (levels - 1 - i) as f32;
            let up_level = BloomLevelUniform {
                coarse_weight: below / (below + 1.0),
                karis: 0.0,
                pad: [0.0; 2],
            };
            let at = (levels + i) * LEVEL_UNIFORM_STRIDE as usize;
            uniforms[at..at + 16].copy_from_slice(bytemuck::bytes_of(&up_level));
        }
        let level_uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bloom levels"),
            contents: &uniforms,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let exposure_groups = [0, 1].map(|parity| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("exposure"),
                layout: &self.layouts.exposure,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.exposure[parity].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.exposure[1 - parity].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.exposure_params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&down[0]),
                    },
                ],
            })
        });
        let mut chain = BloomChain {
            generation,
            size,
            levels,
            down,
            up,
            level_uniforms,
            down_groups: Vec::new(),
            up_groups: Vec::new(),
            exposure_groups,
        };
        let group = |label, layout, entries: &[wgpu::BindGroupEntry]| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries,
            })
        };
        chain.down_groups = (0..levels)
            .map(|i| {
                (i > 0).then(|| {
                    group(
                        "bloom downsample",
                        &self.layouts.down,
                        &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: chain.uniform_binding(i),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(&chain.down[i - 1]),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Sampler(&self.sampler),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(&chain.down[i]),
                            },
                        ],
                    )
                })
            })
            .collect();
        chain.up_groups = (1..levels.saturating_sub(1))
            .map(|i| {
                let coarser = if i + 2 == levels {
                    &chain.down[i + 1]
                } else {
                    &chain.up[i]
                };
                group(
                    "bloom upsample",
                    &self.layouts.up,
                    &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: chain.uniform_binding(levels + i),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(coarser),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&chain.up[i - 1]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(&chain.down[i]),
                        },
                    ],
                )
            })
            .collect();
        self.chain = Some(chain);
        self.hdr_groups = [None, None];
    }

    /// The chain and the groups binding `hdr` for `slot`, built when missing or stale.
    fn ensure_hdr_groups(
        &mut self,
        device: &wgpu::Device,
        hdr: &wgpu::TextureView,
        generation: u64,
        slot: usize,
    ) {
        let size = hdr.texture().size();
        self.ensure_chain(device, generation, (size.width, size.height));
        if self.hdr_groups[slot]
            .as_ref()
            .is_some_and(|g| g.generation == generation)
        {
            return;
        }
        let Some(chain) = &self.chain else {
            return;
        };
        let first_down = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bloom first downsample"),
            layout: &self.layouts.down,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: chain.uniform_binding(0),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(hdr),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&chain.down[0]),
                },
            ],
        });
        let tonemap = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tonemap"),
            layout: &self.layouts.tonemap,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.tonemap_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(hdr),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&chain.down[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(chain.coarse()),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: chain.uniform_binding(chain.levels),
                },
            ],
        });
        self.hdr_groups[slot] = Some(HdrGroups {
            generation,
            first_down,
            tonemap,
        });
    }

    /// The bloom pyramid over the HDR target `source` names, timed as `"bloom"` (D41). Its
    /// first level bins the exposure histogram into the buffer of the frame's `parity`.
    pub(crate) fn encode_bloom(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        targets: &FrameTargets,
        source: HdrSource,
        parity: usize,
        timer: &mut GpuTimer,
    ) {
        self.encode_bloom_from(
            device,
            encoder,
            source.view(targets),
            targets.generation,
            source.slot(),
            parity,
            timer,
        );
    }

    /// [`PostPass::encode_bloom`] over any HDR view; `generation` changes whenever the view does.
    #[allow(clippy::too_many_arguments)]
    fn encode_bloom_from(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        hdr: &wgpu::TextureView,
        generation: u64,
        slot: usize,
        parity: usize,
        timer: &mut GpuTimer,
    ) {
        profiling::scope!("bloom pass");
        let parity = parity & 1;
        self.ensure_hdr_groups(device, hdr, generation, slot);
        let (Some(chain), Some(groups)) = (&self.chain, &self.hdr_groups[slot]) else {
            return;
        };
        if self.bin_in_bloom {
            encoder.clear_buffer(
                &self.exposure[parity],
                HISTOGRAM_OFFSET,
                Some(size_of::<[u32; 256]>() as u64),
            );
            self.binned = Some(parity);
        }
        let sizes = bloom_level_sizes(chain.size);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("bloom"),
            timestamp_writes: timer.compute_writes("bloom"),
        });
        let dispatch = |pass: &mut wgpu::ComputePass, (w, h): (u32, u32)| {
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        };
        // Without bloom (`--no-bloom`) only the first level runs, for the exposure histogram.
        let levels = if self.params.bloom_intensity > 0.0 {
            chain.levels
        } else {
            1
        };
        if self.bin_in_bloom {
            pass.set_pipeline(&self.bloom.first);
            pass.set_bind_group(1, &self.meter_groups[parity], &[]);
        } else {
            pass.set_pipeline(&self.bloom.down);
        }
        pass.set_bind_group(0, &groups.first_down, &[]);
        dispatch(&mut pass, sizes[0]);
        pass.set_pipeline(&self.bloom.down);
        for (i, size) in sizes.iter().enumerate().take(levels).skip(1) {
            let group = chain.down_groups[i].as_ref().unwrap_or(&groups.first_down);
            pass.set_bind_group(0, group, &[]);
            dispatch(&mut pass, *size);
        }
        // Level 0's upsample is the tonemap's: it would write and read back 4 MB at 1080p.
        pass.set_pipeline(&self.bloom.up);
        for i in (1..levels - 1).rev() {
            pass.set_bind_group(0, &chain.up_groups[i - 1], &[]);
            dispatch(&mut pass, sizes[i]);
        }
    }

    /// The adaptation into exposure buffer `parity` (the frame's parity) from the histogram of
    /// the half resolution bloom level, timed as `"exposure"` (D41). Runs after
    /// [`PostPass::encode_bloom`] in the same frame, whose first downsample binned the histogram;
    /// without it (the metering tests) this pass bins the stored level first.
    pub(crate) fn encode_exposure(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        targets: &FrameTargets,
        parity: usize,
        timer: &mut GpuTimer,
    ) {
        self.encode_exposure_for(
            device,
            encoder,
            targets.generation,
            targets.size,
            parity,
            timer,
        );
    }

    fn encode_exposure_for(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        generation: u64,
        size: (u32, u32),
        parity: usize,
        timer: &mut GpuTimer,
    ) {
        profiling::scope!("exposure pass");
        let parity = parity & 1;
        self.ensure_chain(device, generation, size);
        let Some(chain) = &self.chain else {
            return;
        };
        self.readback.poll(device);
        // The first downsample binned this frame's histogram; without it the stored level is.
        let binned = self.binned.take() == Some(parity);
        if !binned {
            encoder.clear_buffer(
                &self.exposure[parity],
                HISTOGRAM_OFFSET,
                Some(size_of::<[u32; 256]>() as u64),
            );
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("exposure"),
                timestamp_writes: timer.compute_writes("exposure"),
            });
            let (w, h) = bloom_level_sizes(chain.size)[0];
            pass.set_bind_group(0, &chain.exposure_groups[parity], &[]);
            if !binned {
                pass.set_pipeline(&self.metering.histogram);
                pass.dispatch_workgroups(w.div_ceil(16 * HISTOGRAM_RUN), h.div_ceil(16), 1);
            }
            pass.set_pipeline(&self.metering.adapt);
            pass.dispatch_workgroups(1, 1, 1);
        }
        self.readback.copy(encoder, &self.exposure[parity]);
    }

    /// The whole post chain over the lighting pass's HDR target into `target` at parity 0 (the
    /// atmosphere tests' harness, which times every pass).
    #[cfg(test)]
    pub(crate) fn encode_tonemap(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        targets: &FrameTargets,
        target: &wgpu::TextureView,
        timer: &mut GpuTimer,
    ) {
        self.encode_bloom(device, encoder, targets, HdrSource::Lit, 0, timer);
        self.encode_exposure(device, encoder, targets, 0, timer);
        self.encode_tonemap_from(device, encoder, targets, HdrSource::Lit, target, 0, timer);
    }

    /// Tonemaps the HDR target `source` names with the bloom into `target`. `parity` is the
    /// frame's parity: the tonemap applies the exposure buffer `parity` over the previous one,
    /// which the frame was lit with.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_tonemap_from(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        targets: &FrameTargets,
        source: HdrSource,
        target: &wgpu::TextureView,
        parity: usize,
        timer: &mut GpuTimer,
    ) {
        self.encode_tonemap_view(
            device,
            encoder,
            source.view(targets),
            targets.generation,
            source.slot(),
            target,
            parity,
            timer,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_tonemap_view(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        hdr: &wgpu::TextureView,
        generation: u64,
        slot: usize,
        target: &wgpu::TextureView,
        parity: usize,
        timer: &mut GpuTimer,
    ) {
        profiling::scope!("tonemap pass");
        self.ensure_hdr_groups(device, hdr, generation, slot);
        let Some(groups) = &self.hdr_groups[slot] else {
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
        pass.set_pipeline(&self.tonemap);
        pass.set_bind_group(0, &groups.tonemap, &[]);
        pass.set_bind_group(1, &self.exposure_pairs[parity & 1], &[]);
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
    use crate::atmosphere::tests::{frame_input, headless_device, wgsl_struct_layout};
    use glam::Vec3;

    #[test]
    fn tonemap_uniform_matches_the_wgsl() {
        let (size, offsets) = wgsl_struct_layout(TONEMAP_WGSL, "Tonemap");
        assert_eq!(size as usize, size_of::<TonemapUniform>());
        assert_eq!(offsets, [0]);
    }

    /// The local air grades both exposure modes and the tonemap, and clear air is the identity.
    #[test]
    fn the_air_adds_its_grading() {
        let Some((device, _)) = headless_device(wgpu::Features::empty()) else {
            eprintln!("no GPU adapter available, skipping the grading");
            return;
        };
        let mut post = PostPass::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
        let modes = [
            ExposureControl::Auto { bias_ev: 0.5 },
            ExposureControl::Fixed { ev: 0.5 },
        ];
        for (bias, want) in [(0.0, 0.5), (-0.3, 0.2)] {
            post.set_air(&crate::AirView {
                exposure_bias_ev: bias,
                ..Default::default()
            });
            assert_eq!(post.white_balance, [1.0; 3]);
            for mode in modes {
                let ev = post.exposure_uniform(mode, 0.0).ev;
                assert!((ev - want).abs() < 1.0e-6, "{ev}");
            }
        }
    }

    #[test]
    fn exposure_buffer_matches_every_wgsl_declaration() {
        for (source, name) in [
            (crate::atmosphere::ATMOSPHERE_WGSL, "Exposure"),
            (EXPOSURE_WGSL, "Exposure"),
            (EXPOSURE_WGSL, "PreviousExposure"),
            (TONEMAP_WGSL, "Exposure"),
        ] {
            let (size, offsets) = wgsl_struct_layout(source, name);
            assert_eq!(size as usize, size_of::<Exposure>(), "{name}");
            assert_eq!(
                offsets,
                [
                    std::mem::offset_of!(Exposure, pre),
                    std::mem::offset_of!(Exposure, ev),
                    std::mem::offset_of!(Exposure, target_ev),
                    std::mem::offset_of!(Exposure, histogram),
                ]
                .map(|o| o as u32),
                "{name}"
            );
        }
    }

    #[test]
    fn exposure_params_and_bloom_levels_match_the_wgsl() {
        assert_eq!(
            wgsl_struct_layout(TONEMAP_WGSL, "BloomLevel"),
            wgsl_struct_layout(BLOOM_WGSL, "BloomLevel")
        );
        let (size, offsets) = wgsl_struct_layout(EXPOSURE_WGSL, "ExposureParams");
        assert_eq!(size as usize, size_of::<ExposureParamsUniform>());
        assert_eq!(
            offsets,
            [
                std::mem::offset_of!(ExposureParamsUniform, dt_s),
                std::mem::offset_of!(ExposureParamsUniform, auto_mode),
                std::mem::offset_of!(ExposureParamsUniform, ev),
                std::mem::offset_of!(ExposureParamsUniform, night_adaptation),
                std::mem::offset_of!(ExposureParamsUniform, range_ev),
                std::mem::offset_of!(ExposureParamsUniform, adaptation_s),
            ]
            .map(|o| o as u32)
        );
        let (size, offsets) = wgsl_struct_layout(BLOOM_WGSL, "BloomLevel");
        assert_eq!(size as usize, size_of::<BloomLevelUniform>());
        assert_eq!(offsets, [0, 4, 8, 12]);
    }

    #[test]
    fn bloom_levels_and_bytes_at_1080p() {
        let sizes = bloom_level_sizes((1920, 1080));
        assert_eq!(
            sizes,
            [
                (960, 540),
                (480, 270),
                (240, 135),
                (120, 67),
                (60, 33),
                (30, 16)
            ]
        );
        assert_eq!(bloom_level_sizes((2, 2)), [(1, 1)]);
        assert_eq!(bloom_level_sizes((64, 48)).len(), 6);
        // 5.53 MB of downsamples, 1.38 MB of upsamples, two exposure buffers: 6.9 MB of the 11.0
        // MB D46 set aside for the bloom chains.
        assert_eq!(post_bytes((1920, 1080)), 5_527_200 + 1_376_160 + 2 * 1036);
    }

    /// A module scope constant of a WGSL source, so the reference below cannot drift from it.
    fn wgsl_constant(source: &str, name: &str) -> f64 {
        use wgpu::naga::{Expression, Literal};
        let module = wgpu::naga::front::wgsl::parse_str(source).expect("WGSL parses");
        let (_, constant) = module
            .constants
            .iter()
            .find(|(_, c)| c.name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("constant {name} not found"));
        match module.global_expressions[constant.init] {
            Expression::Literal(Literal::F32(v)) => f64::from(v),
            Expression::Literal(Literal::U32(v)) => f64::from(v),
            ref other => panic!("{name} is not a literal: {other:?}"),
        }
    }

    /// The CPU reference of `exposure.wgsl`, in f64.
    struct Metering {
        log2_min: f64,
        log2_max: f64,
        window: [f64; 2],
        min_share: f64,
        key: f64,
        log2_mesopic: f64,
    }

    impl Metering {
        fn from_wgsl() -> Self {
            let c = |name| wgsl_constant(EXPOSURE_WGSL, name);
            assert_eq!(c("BINS"), 256.0);
            assert_eq!(c("RUN"), f64::from(HISTOGRAM_RUN));
            // The first downsample bins with the same mapping (`bloom.wgsl`).
            for name in ["BINS", "LOG2_MIN", "LOG2_MAX"] {
                assert_eq!(wgsl_constant(BLOOM_WGSL, name), c(name), "{name}");
            }
            Self {
                log2_min: c("LOG2_MIN"),
                log2_max: c("LOG2_MAX"),
                window: [c("WINDOW_LOW"), c("WINDOW_HIGH")],
                min_share: c("MIN_COUNTED_SHARE"),
                key: c("KEY"),
                log2_mesopic: c("LOG2_MESOPIC"),
            }
        }

        fn bin_width(&self) -> f64 {
            (self.log2_max - self.log2_min) / 255.0
        }

        fn bin_of(&self, luminance: f64) -> usize {
            if !(luminance.is_finite() && luminance >= self.log2_min.exp2()) {
                return 0;
            }
            let t = (luminance.log2() - self.log2_min) / (self.log2_max - self.log2_min);
            1 + (t * 255.0).clamp(0.0, 254.0) as usize
        }

        fn bin_log2(&self, bin: usize) -> f64 {
            self.log2_min + (bin as f64 - 0.5) * self.bin_width()
        }

        /// Mean log2 luminance of the window, `None` when too few pixels are counted.
        fn window_mean(&self, counts: &[u32; 256]) -> Option<f64> {
            let counted: f64 = counts[1..].iter().map(|&n| f64::from(n)).sum();
            let pixels = counted + f64::from(counts[0]);
            if counted == 0.0 || counted < self.min_share * pixels {
                return None;
            }
            let (low, high) = (self.window[0] * counted, self.window[1] * counted);
            let (mut below, mut weight, mut sum) = (0.0, 0.0, 0.0);
            for (bin, &n) in counts.iter().enumerate().skip(1) {
                let n = f64::from(n);
                let w = ((below + n).min(high) - below.max(low)).max(0.0);
                sum += w * self.bin_log2(bin);
                weight += w;
                below += n;
            }
            Some(sum / weight)
        }

        fn metered_ev(&self, mean_log2: f64, night_adaptation: f64) -> f64 {
            let full = (self.key / std::f64::consts::PI).log2() - mean_log2;
            let threshold = (self.key / std::f64::consts::PI).log2() - self.log2_mesopic;
            if mean_log2 < self.log2_mesopic {
                threshold + night_adaptation * (full - threshold)
            } else {
                full
            }
        }

        fn target_ev(&self, counts: &[u32; 256], params: &LightingParams, previous: f64) -> f64 {
            self.window_mean(counts).map_or(previous, |mean| {
                self.metered_ev(mean, params.night_adaptation)
                    .clamp(params.exposure_range_ev[0], params.exposure_range_ev[1])
            })
        }

        fn histogram(&self, luminances: impl IntoIterator<Item = (f64, u32)>) -> [u32; 256] {
            let mut counts = [0; 256];
            for (l, n) in luminances {
                counts[self.bin_of(l)] += n;
            }
            counts
        }
    }

    /// One adaptation step of `exposure.wgsl`: brightening (the exposure falling) with the first
    /// time constant, darkening with the second.
    fn adapt(last: f64, target: f64, dt_s: f64, adaptation_s: [f64; 2]) -> f64 {
        let tau = if target < last {
            adaptation_s[0]
        } else {
            adaptation_s[1]
        };
        last + (target - last) * (1.0 - (-dt_s / tau).exp())
    }

    #[test]
    fn a_uniform_grey_meters_its_own_log_luminance() {
        let m = Metering::from_wgsl();
        for l in [3.0e-7, 2.0e-6, 1.0e-3, 0.05, 0.3, 1.7e4] {
            let mean = m.window_mean(&m.histogram([(l, 1000)])).expect("counted");
            assert!(
                (mean - l.log2()).abs() <= 0.5 * m.bin_width() + 1.0e-12,
                "{l}: {mean} against {}",
                l.log2()
            );
        }
        // Black space alone is not metered, and a sliver of planet under the share is not either.
        assert_eq!(m.window_mean(&m.histogram([(0.0, 1000)])), None);
        assert_eq!(
            m.window_mean(&m.histogram([(0.0, 100_000), (0.05, 99)])),
            None
        );
        assert!(
            m.window_mean(&m.histogram([(0.0, 100_000), (0.05, 101)]))
                .is_some()
        );
    }

    #[test]
    fn a_two_level_image_meters_the_window_mean() {
        let m = Metering::from_wgsl();
        // 70 % dark and 30 % bright: the window from 50 to 95 % holds 20 % of the dark level and
        // 25 % of the bright one.
        let (dark, bright) = (m.bin_log2(100).exp2(), m.bin_log2(180).exp2());
        let mean = m
            .window_mean(&m.histogram([(dark, 7000), (bright, 3000)]))
            .expect("counted");
        let expected = (20.0 * dark.log2() + 25.0 * bright.log2()) / 45.0;
        // The window's ends are f32 in the shader.
        assert!((mean - expected).abs() < 1.0e-6, "{mean} {expected}");
        // The brightest 5 % (the sun's disc) and the darkest half (shadows) do not move it.
        let with_sun = m
            .window_mean(&m.histogram([(dark, 7000), (bright, 2600), (1.8e4, 400)]))
            .expect("counted");
        let expected = (20.0 * dark.log2() + 25.0 * bright.log2()) / 45.0;
        assert!(
            (with_sun - expected).abs() < 1.0e-6,
            "{with_sun} {expected}"
        );
    }

    #[test]
    fn noon_and_a_moonless_night_fall_inside_the_clamp() {
        let m = Metering::from_wgsl();
        let p = LightingParams::default();
        let target = |l: f64| m.target_ev(&m.histogram([(l, 1000)]), &p, 0.0);
        // Above the mesopic threshold the key maps the mean to the tonemap's key exactly.
        let noon = target(0.05);
        assert!((-3.0..3.0).contains(&noon), "noon {noon}");
        let full_moon = target(2.0e-6);
        assert!(
            full_moon > 10.0 && full_moon < 14.0,
            "full moon {full_moon}"
        );
        // A moonless night under the night radiance of T (about 3e-6 of sky, 3e-7 of terrain)
        // reaches the top of the range.
        assert_eq!(target(3.0e-7), p.exposure_range_ev[1]);
        // Sunlit snow (albedo 0.9 under a unit sun) stays above the bottom.
        assert!(target(0.9 / std::f64::consts::PI) > p.exposure_range_ev[0]);
        eprintln!("metered: noon {noon:.2} EV, full moon {full_moon:.2} EV");
    }

    #[test]
    fn below_the_mesopic_threshold_the_night_follows_part_of_the_drop() {
        let m = Metering::from_wgsl();
        let at = m.metered_ev(m.log2_mesopic, 0.75);
        assert!((m.metered_ev(m.log2_mesopic + 1.0e-9, 0.75) - at).abs() < 1.0e-6);
        assert!((m.metered_ev(m.log2_mesopic - 4.0, 0.75) - (at + 3.0)).abs() < 1.0e-9);
        assert!((m.metered_ev(m.log2_mesopic - 4.0, 1.0) - (at + 4.0)).abs() < 1.0e-9);
        assert!((m.metered_ev(m.log2_mesopic + 2.0, 0.75) - (at - 2.0)).abs() < 1.0e-9);
        assert!((m.metered_ev(m.log2_mesopic - 4.0, 0.0) - at).abs() < 1.0e-9);
    }

    #[test]
    fn adaptation_reaches_95_percent_after_three_time_constants() {
        let tau = [1.0, 3.0];
        for (from, to, tau_s) in [(0.0, 10.0, tau[1]), (10.0, 0.0, tau[0])] {
            // Uneven frames: the step composes exactly over any frame times.
            let dts = [1.0 / 60.0, 1.0 / 30.0, 1.0 / 144.0, 0.2];
            let (mut ev, mut t, mut i) = (from, 0.0, 0);
            while t + dts[i % dts.len()] <= 3.0 * tau_s + 1.0e-9 {
                ev = adapt(ev, to, dts[i % dts.len()], tau);
                t += dts[i % dts.len()];
                i += 1;
            }
            let reached = (ev - from) / (to - from);
            let expected = 1.0 - (-t / tau_s).exp();
            assert!((reached - expected).abs() < 1.0e-9, "{reached} {expected}");
            ev = adapt(ev, to, 3.0 * tau_s - t, tau);
            let reached = (ev - from) / (to - from);
            assert!(
                (0.95..0.951).contains(&reached),
                "{from} to {to}: {reached} after 3 tau"
            );
            // Before one time constant less than two thirds of the way.
            let early = adapt(from, to, 0.9 * tau_s, tau);
            assert!((early - from) / (to - from) < 0.6322);
        }
        // Brightening is the faster: the same step goes further down than up.
        assert!(10.0 - adapt(10.0, 0.0, 0.5, tau) > adapt(0.0, 10.0, 0.5, tau));
    }

    fn f16_to_f32(bits: u16) -> f32 {
        let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exponent = i32::from((bits >> 10) & 0x1f);
        let mantissa = f32::from(bits & 0x3ff);
        sign * match exponent {
            0 => mantissa / 1024.0 * 2.0_f32.powi(-14),
            31 if mantissa == 0.0 => f32::INFINITY,
            31 => f32::NAN,
            e => (1.0 + mantissa / 1024.0) * 2.0_f32.powi(e - 15),
        }
    }

    /// Nearest f16 (subnormals included, as the HDR target stores a night lit at a low
    /// pre-exposure), infinity above the range, NaN kept, zero below half the smallest subnormal.
    fn f32_to_f16(x: f32) -> u16 {
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        if x.is_nan() {
            return 0x7e00;
        }
        let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        if exponent >= 31 {
            return sign | 0x7c00;
        }
        if exponent <= 0 {
            if exponent < -10 {
                return sign;
            }
            // The mantissa with its implicit bit, in units of the smallest subnormal (2^-24); a
            // carry into bit 10 is the smallest normal, encoded by the same bits.
            let mantissa = (bits & 0x7f_ffff) | 0x80_0000;
            let shift = (14 - exponent) as u32;
            let rounded = (mantissa >> shift) + ((mantissa >> (shift - 1)) & 1);
            return sign | rounded as u16;
        }
        let mantissa = bits & 0x7f_ffff;
        let rounded = (((exponent as u32) << 10) | (mantissa >> 13)) + ((mantissa >> 12) & 1);
        sign | rounded.min(0x7c00) as u16
    }

    /// The f16 a value is stored as.
    fn stored(x: f32) -> f32 {
        f16_to_f32(f32_to_f16(x))
    }

    fn write_rgba16(
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        (w, h): (u32, u32),
        texels: &[[f32; 4]],
    ) {
        let bytes: Vec<u8> = texels
            .iter()
            .flat_map(|t| t.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()))
            .collect();
        queue.write_texture(
            texture.as_image_copy(),
            &bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 8),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Texels of mip `mip` of an `Rgba16Float` texture, row major.
    fn read_rgba16(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        mip: u32,
    ) -> Vec<[f32; 4]> {
        let size = texture.size().mip_level_size(mip, texture.dimension());
        let (w, h) = (size.width, size.height);
        let bytes_per_row = (w * 8).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rgba16 readback"),
            size: u64::from(bytes_per_row * h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: mip,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(h),
                },
            },
            size,
        );
        queue.submit([encoder.finish()]);
        buffer.map_async(wgpu::MapMode::Read, .., |r| r.expect("map"));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let data = buffer.get_mapped_range(..).expect("mapped").to_vec();
        data.chunks_exact(bytes_per_row as usize)
            .flat_map(|row| {
                row[..(w * 8) as usize]
                    .chunks_exact(8)
                    .map(|px| {
                        std::array::from_fn(|c| {
                            f16_to_f32(u16::from_le_bytes([px[2 * c], px[2 * c + 1]]))
                        })
                    })
                    .collect::<Vec<[f32; 4]>>()
            })
            .collect()
    }

    fn read_exposure(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        buffer: &wgpu::Buffer,
    ) -> Exposure {
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("exposure test readback"),
            size: size_of::<Exposure>() as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, size_of::<Exposure>() as u64);
        queue.submit([encoder.finish()]);
        staging.map_async(wgpu::MapMode::Read, .., |r| r.expect("map"));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let data = staging.get_mapped_range(..).expect("mapped");
        *bytemuck::from_bytes(&data[..])
    }

    /// The post pass over a synthetic HDR target (radiance times the previous `pre`, as the
    /// lighting writes it after D41) into a display target.
    struct Rig {
        device: wgpu::Device,
        queue: wgpu::Queue,
        post: PostPass,
        timer: GpuTimer,
        hdr: wgpu::Texture,
        hdr_view: wgpu::TextureView,
        generation: u64,
        display: wgpu::Texture,
        display_view: wgpu::TextureView,
        size: (u32, u32),
    }

    impl Rig {
        fn new(size: (u32, u32), display_format: wgpu::TextureFormat) -> Option<Self> {
            let (device, queue) = headless_device(wgpu::Features::TIMESTAMP_QUERY)?;
            let texture = |label, format, usage| {
                device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: size.0,
                        height: size.1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
            };
            let hdr = texture(
                "test hdr",
                crate::HDR_FORMAT,
                wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC,
            );
            let display = texture(
                "test display",
                display_format,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            );
            Some(Self {
                post: PostPass::new(&device, display_format),
                timer: GpuTimer::new(&device, &queue),
                hdr_view: hdr.create_view(&Default::default()),
                display_view: display.create_view(&Default::default()),
                generation: crate::atmosphere::next_targets_generation(),
                hdr,
                display,
                size,
                device,
                queue,
            })
        }

        fn fill(&self, texels: &[[f32; 4]]) {
            write_rgba16(&self.queue, &self.hdr, self.size, texels);
        }

        fn fill_uniform(&self, rgb: [f32; 3]) {
            let n = (self.size.0 * self.size.1) as usize;
            self.fill(&vec![[rgb[0], rgb[1], rgb[2], 1.0]; n]);
        }

        fn set_previous(&self, parity: usize, state: Exposure) {
            self.queue.write_buffer(
                &self.post.exposure[1 - (parity & 1)],
                0,
                bytemuck::bytes_of(&state),
            );
        }

        fn exposure(&self, index: usize) -> Exposure {
            read_exposure(&self.device, &self.queue, &self.post.exposure[index])
        }

        fn chain(&self) -> &BloomChain {
            self.post.chain.as_ref().expect("chain built")
        }

        /// Runs the frame's post passes, submits and waits. `meter_only` skips the bloom and the
        /// tonemap, so a synthetic first bloom level is metered as written.
        fn run(
            &mut self,
            control: ExposureControl,
            parity: usize,
            dt_s: f32,
            meter_only: bool,
        ) -> Option<crate::GpuTimings> {
            let mut frame = frame_input(10_000.0, 30.0, Vec3::Y, Vec3::X, self.size.0, self.size.1);
            frame.exposure = control;
            self.post.dt_override = Some(dt_s);
            self.timer.begin_frame(&self.device);
            self.post.prepare_frame(&self.queue, &frame);
            let mut encoder = self.device.create_command_encoder(&Default::default());
            if !meter_only {
                self.post.encode_bloom_from(
                    &self.device,
                    &mut encoder,
                    &self.hdr_view,
                    self.generation,
                    0,
                    parity,
                    &mut self.timer,
                );
            }
            self.post.encode_exposure_for(
                &self.device,
                &mut encoder,
                self.generation,
                self.size,
                parity,
                &mut self.timer,
            );
            if !meter_only {
                self.post.encode_tonemap_view(
                    &self.device,
                    &mut encoder,
                    &self.hdr_view,
                    self.generation,
                    0,
                    &self.display_view,
                    parity,
                    &mut self.timer,
                );
            }
            self.timer.end_frame(&mut encoder);
            self.queue.submit([encoder.finish()]);
            self.timer.after_submit();
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");
            self.timer.poll(&self.device);
            self.timer.timings().filter(|t| t.frames_old == 0)
        }

        /// Writes `texels` into the first bloom level, as the bloom of a frame would.
        fn fill_first_level(&mut self, texels: &[[f32; 4]]) {
            self.post
                .ensure_chain(&self.device, self.generation, self.size);
            let size = self.chain().size;
            let level = bloom_level_sizes(size)[0];
            write_rgba16(&self.queue, self.chain().down[0].texture(), level, texels);
        }

        fn display_rgba16(&self) -> Vec<[f32; 4]> {
            read_rgba16(&self.device, &self.queue, &self.display, 0)
        }

        /// The first level and upsample level 1, the two inputs of the tonemap's bloom.
        fn bloom_inputs(&self) -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
            let chain = self.chain();
            (
                read_rgba16(&self.device, &self.queue, chain.down[0].texture(), 0),
                read_rgba16(&self.device, &self.queue, chain.up[0].texture(), 0),
            )
        }

        /// The energy of the bloom the tonemap mixes in, `(1 - w) fine + w coarse` with
        /// `w = 5 / 6`: a half resolution texel covers four pixels, a quarter resolution one 16
        /// (the bilinear magnification keeps sums).
        fn bloom_energy(&self) -> f32 {
            let (fine, coarse) = self.bloom_inputs();
            let w = 5.0 / 6.0;
            let sum = |level: &[[f32; 4]]| level.iter().map(|t| t[1]).sum::<f32>();
            (1.0 - w) * 4.0 * sum(&fine) + w * 16.0 * sum(&coarse)
        }
    }

    fn rig(size: (u32, u32), format: wgpu::TextureFormat, test: &str) -> Option<Rig> {
        let rig = Rig::new(size, format);
        if rig.is_none() {
            eprintln!("no GPU adapter available, skipping {test}");
        }
        rig
    }

    const FIXED: ExposureControl = ExposureControl::Fixed { ev: 0.0 };

    #[test]
    fn the_gpu_histogram_and_target_match_the_reference() {
        let Some(mut rig) = rig(
            (400, 200),
            wgpu::TextureFormat::Rgba16Float,
            "the_gpu_histogram_and_target_match_the_reference",
        ) else {
            return;
        };
        let m = Metering::from_wgsl();
        let p = LightingParams::default();
        let (w, h) = bloom_level_sizes(rig.size)[0];
        // Bin centres, stored exactly enough in f16 at a previous pre-exposure of 4.
        let pre = 4.0_f32;
        let grey = stored(m.bin_log2(170).exp2() as f32 * pre);
        let (dark, bright) = (
            stored(m.bin_log2(110).exp2() as f32 * pre),
            stored(m.bin_log2(190).exp2() as f32 * pre),
        );
        let uniform: Vec<[f32; 4]> = vec![[grey, grey, grey, 1.0]; (w * h) as usize];
        let rows_dark = h * 7 / 10;
        let two_level: Vec<[f32; 4]> = (0..h)
            .flat_map(|y| {
                let v = if y < rows_dark { dark } else { bright };
                std::iter::repeat_n([v, v, v, 1.0], w as usize)
            })
            .collect();
        for (name, image, luminances) in [
            ("uniform", uniform, vec![(f64::from(grey / pre), w * h)]),
            (
                "two level",
                two_level,
                vec![
                    (f64::from(dark / pre), w * rows_dark),
                    (f64::from(bright / pre), w * (h - rows_dark)),
                ],
            ),
        ] {
            for parity in [0, 1] {
                rig.fill_first_level(&image);
                rig.set_previous(
                    parity,
                    Exposure {
                        pre,
                        ..Exposure::INITIAL
                    },
                );
                rig.run(FIXED, parity, 0.0, true);
                let written = rig.exposure(parity);
                let expected = m.histogram(luminances.iter().copied());
                assert_eq!(written.histogram, expected, "{name} at parity {parity}");
                let target = m.target_ev(&expected, &p, 0.0);
                assert!(
                    (f64::from(written.target_ev) - target).abs() < 1.0e-3,
                    "{name}: GPU {} against {target}",
                    written.target_ev
                );
                assert_eq!(written.ev, 0.0, "fixed mode keeps its own exposure");
                assert_eq!(written.pre, 1.0);
            }
        }
    }

    /// The histogram the first downsample bins (the frame's path) is the one the exposure pass
    /// bins from the level it stored, bin for bit, at both parities, over a frame of many
    /// luminances with a sun disc, sky and terrain, and a size whose level has partial
    /// workgroups.
    #[test]
    fn the_first_downsample_bins_the_histogram_of_the_stored_level() {
        let Some(mut rig) = rig(
            (618, 346),
            wgpu::TextureFormat::Rgba16Float,
            "the_first_downsample_bins_the_histogram_of_the_stored_level",
        ) else {
            return;
        };
        let (w, h) = rig.size;
        let texels: Vec<[f32; 4]> = (0..h)
            .flat_map(|y| {
                (0..w).map(move |x| {
                    let ramp = (-16.0 + 14.0 * ((x * 7 + y * 13) % 97) as f32 / 96.0).exp2();
                    let v = if (x as i32 - 400).pow(2) + (y as i32 - 80).pow(2) < 60 {
                        [1.8e4; 3]
                    } else if y < h / 2 {
                        [0.05, 0.08, 0.15 + ramp]
                    } else {
                        [ramp, 2.0 * ramp, 0.5 * ramp]
                    };
                    [v[0], v[1], v[2], 1.0]
                })
            })
            .collect();
        rig.fill(&texels);
        for (parity, pre) in [(0, 4.0_f32), (1, 0.03)] {
            rig.set_previous(
                parity,
                Exposure {
                    pre,
                    ..Exposure::INITIAL
                },
            );
            rig.run(FIXED, parity, 0.0, false);
            let fused = rig.exposure(parity).histogram;
            // The level as stored, binned again by the exposure pass alone.
            rig.run(FIXED, parity, 0.0, true);
            let alone = rig.exposure(parity).histogram;
            let counted: u32 = fused.iter().sum();
            // A software driver may round a stored half float the other way, which moves a texel
            // on a bin's edge to the bin beside it.
            let software = rig.device.adapter_info().device_type == wgpu::DeviceType::Cpu;
            let movable = if software { counted / 100 } else { 0 };
            let (mut fused_sum, mut alone_sum) = (0_u32, 0_u32);
            for (bin, (f, a)) in fused.iter().zip(&alone).enumerate() {
                fused_sum += f;
                alone_sum += a;
                assert!(
                    fused_sum.abs_diff(alone_sum) <= movable,
                    "parity {parity}, up to bin {bin}: {fused_sum} against {alone_sum}"
                );
            }
            assert_eq!(fused_sum, alone_sum, "parity {parity}");
            let level = bloom_level_sizes(rig.size)[0];
            assert_eq!(counted, level.0 * level.1);
            assert!(fused[1..].iter().filter(|&&n| n > 0).count() > 20);
        }
    }

    #[test]
    fn one_gpu_adaptation_step_matches_the_reference() {
        let Some(mut rig) = rig(
            (128, 64),
            wgpu::TextureFormat::Rgba16Float,
            "one_gpu_adaptation_step_matches_the_reference",
        ) else {
            return;
        };
        let m = Metering::from_wgsl();
        let p = LightingParams::default();
        let (w, h) = bloom_level_sizes(rig.size)[0];
        let grey = stored(m.bin_log2(120).exp2() as f32);
        let target = m.target_ev(&m.histogram([(f64::from(grey), w * h)]), &p, 0.0);
        assert!(target > p.exposure_range_ev[0] && target < p.exposure_range_ev[1]);
        let bias = 0.5;
        // The last step is a stall, which counts as the longest step only.
        for (last, dt) in [
            (target - 4.0, 0.5),
            (target + 4.0, 0.5),
            (target + 3.0, 30.0),
        ] {
            rig.fill_first_level(&vec![[grey, grey, grey, 1.0]; (w * h) as usize]);
            rig.set_previous(
                0,
                Exposure {
                    ev: last as f32,
                    ..Exposure::INITIAL
                },
            );
            rig.run(ExposureControl::Auto { bias_ev: bias }, 0, dt, true);
            let written = rig.exposure(0);
            let step = f64::from(dt.min(MAX_ADAPTATION_STEP_S));
            let expected = adapt(last, target, step, p.adaptation_s);
            assert!(
                (f64::from(written.ev) - expected).abs() < 1.0e-3,
                "from {last}: GPU {} against {expected}",
                written.ev
            );
            let pre = (expected + f64::from(bias)).exp2();
            assert!((f64::from(written.pre) / pre - 1.0).abs() < 1.0e-3);
        }
    }

    #[test]
    fn bloom_keeps_the_energy_of_a_spot_and_a_flat_field_flat() {
        let Some(mut rig) = rig(
            (1024, 1024),
            wgpu::TextureFormat::Rgba16Float,
            "bloom_keeps_the_energy_of_a_spot_and_a_flat_field_flat",
        ) else {
            return;
        };
        let (w, h) = rig.size;
        rig.post.karis = false;
        let spot = 100.0;
        let mut texels = vec![[0.0, 0.0, 0.0, 1.0]; (w * h) as usize];
        texels[(512 * w + 512) as usize] = [spot, spot, spot, 1.0];
        rig.fill(&texels);
        rig.run(FIXED, 0, 0.0, false);
        let total = rig.bloom_energy();
        assert!(
            (total / spot - 1.0).abs() < 0.02,
            "energy ratio {}",
            total / spot
        );
        // The coarse levels carry five sixths of it, no quarter resolution texel much of that.
        let (_, coarse) = rig.bloom_inputs();
        let brightest = coarse.iter().map(|t| t[1]).fold(0.0, f32::max);
        assert!(
            16.0 * brightest / total < 0.1,
            "the spot spreads: {brightest}"
        );

        rig.fill_uniform([0.7, 0.7, 0.7]);
        rig.run(FIXED, 0, 0.0, false);
        let (fine, coarse) = rig.bloom_inputs();
        for t in fine.iter().chain(&coarse) {
            assert!((t[1] / 0.7 - 1.0).abs() < 0.01, "flat field {}", t[1]);
        }
    }

    /// The share of the energy of a square of `side` pixels at `value` the bloom chain keeps;
    /// a single pixel at (256, 256) sits under the one tap every box shares, the worst case.
    fn bloom_energy_ratio(rig: &mut Rig, side: u32, value: f32) -> f32 {
        let (w, h) = rig.size;
        let mut texels = vec![[0.0, 0.0, 0.0, 1.0]; (w * h) as usize];
        for y in 256..256 + side {
            for x in 256..256 + side {
                texels[(y * w + x) as usize] = [value, value, value, 1.0];
            }
        }
        rig.fill(&texels);
        rig.run(FIXED, 0, 0.0, false);
        rig.bloom_energy() / (value * (side * side) as f32)
    }

    /// Jimenez's partial Karis average weighs each box of four taps by `1 / (1 + luma)`: a lone
    /// glint brighter than its neighbourhood loses most of its bloom, a bright area (the sun's
    /// disc) keeps most of it.
    #[test]
    fn the_karis_average_damps_a_firefly_more_than_a_bright_area() {
        let Some(mut rig) = rig(
            (512, 512),
            wgpu::TextureFormat::Rgba16Float,
            "the_karis_average_damps_a_firefly_more_than_a_bright_area",
        ) else {
            return;
        };
        let firefly = bloom_energy_ratio(&mut rig, 1, 6.0e4);
        let area = bloom_energy_ratio(&mut rig, 24, 6.0e4);
        rig.post.karis = false;
        rig.post.chain = None;
        let plain = bloom_energy_ratio(&mut rig, 1, 6.0e4);
        eprintln!(
            "bloom energy kept: firefly {firefly:.3}, 24 px area {area:.3}, plain {plain:.3}"
        );
        assert!((plain - 1.0).abs() < 0.02, "{plain}");
        assert!(firefly < 0.3, "{firefly}");
        assert!(area > 0.75, "{area}");
    }

    fn all_finite(texels: &[[f32; 4]]) -> bool {
        texels.iter().all(|t| t.iter().all(|v| v.is_finite()))
    }

    #[test]
    fn a_saturated_frame_stays_finite() {
        let Some(mut rig) = rig(
            (256, 128),
            wgpu::TextureFormat::Rgba16Float,
            "a_saturated_frame_stays_finite",
        ) else {
            return;
        };
        let (w, h) = rig.size;
        // The lighting's clamp (D41) everywhere, with the f16 maximum and faults sprinkled in.
        let texels: Vec<[f32; 4]> = (0..w * h)
            .map(|i| match i % 97 {
                0 => [f32::INFINITY; 4],
                1 => [f32::NAN, 1.0, 1.0, 1.0],
                2 => [65504.0; 4],
                _ => [6.0e4, 6.0e4, 6.0e4, 1.0],
            })
            .collect();
        rig.fill(&texels);
        let poisoned = Exposure {
            pre: f32::NAN,
            ev: f32::NAN,
            target_ev: f32::INFINITY,
            histogram: [0; 256],
        };
        for (frame, control) in [
            ExposureControl::Auto { bias_ev: 0.0 },
            ExposureControl::Auto { bias_ev: 0.0 },
            ExposureControl::Fixed { ev: 14.0 },
        ]
        .into_iter()
        .enumerate()
        {
            if frame == 0 {
                rig.set_previous(0, poisoned);
            }
            rig.run(control, frame % 2, 1.0 / 60.0, false);
            let chain = rig.chain();
            for mip in 0..chain.levels as u32 {
                let level = read_rgba16(&rig.device, &rig.queue, chain.down[0].texture(), mip);
                assert!(all_finite(&level), "downsample level {mip}");
            }
            let up = chain.up[0].texture();
            for mip in 0..chain.levels as u32 - 2 {
                let level = read_rgba16(&rig.device, &rig.queue, up, mip);
                assert!(all_finite(&level), "upsample level {mip}");
            }
            let state = rig.exposure(frame % 2);
            assert!(
                [state.pre, state.ev, state.target_ev]
                    .iter()
                    .all(|v| v.is_finite()),
                "{state:?}"
            );
            assert!(all_finite(&rig.display_rgba16()), "the tonemapped frame");
        }
    }

    /// The top of `bloom_intensity` (rule 11, D41): at 1 the frame the tonemap sees is all
    /// bloom. A spot keeps its energy through the chain, a flat field displays as without bloom
    /// (the energy ratio 1 everywhere), and a saturated frame with faults sprinkled in stays
    /// finite.
    #[test]
    fn full_bloom_keeps_the_energy_and_stays_finite() {
        let Some(mut rig) = rig(
            (512, 512),
            wgpu::TextureFormat::Rgba16Float,
            "full_bloom_keeps_the_energy_and_stays_finite",
        ) else {
            return;
        };
        let full = LightingParams {
            bloom_intensity: *LightingParams::UNIT_RANGE.end(),
            ..LightingParams::default()
        };
        rig.post.set_params(&full);
        rig.post.karis = false;
        let ratio = bloom_energy_ratio(&mut rig, 1, 100.0);
        assert!((ratio - 1.0).abs() < 0.02, "energy ratio {ratio}");
        rig.post.karis = true;

        rig.fill_uniform([0.05, 0.08, 0.03]);
        rig.run(FIXED, 0, 0.0, false);
        let bloomed = rig.display_rgba16();
        rig.post.set_params(&LightingParams {
            bloom_intensity: 0.0,
            ..LightingParams::default()
        });
        rig.run(FIXED, 0, 0.0, false);
        let plain = rig.display_rgba16();
        for (b, p) in bloomed.iter().zip(&plain) {
            for c in 0..3 {
                assert!(
                    (b[c] - p[c]).abs() <= 0.015 * p[c] + 1.0e-4,
                    "flat field: {b:?} against {p:?}"
                );
            }
        }

        rig.post.set_params(&full);
        let (w, h) = rig.size;
        let texels: Vec<[f32; 4]> = (0..w * h)
            .map(|i| match i % 97 {
                0 => [f32::INFINITY; 4],
                1 => [f32::NAN, 1.0, 1.0, 1.0],
                2 => [65504.0; 4],
                _ => [6.0e4, 6.0e4, 6.0e4, 1.0],
            })
            .collect();
        rig.fill(&texels);
        for (frame, control) in [
            ExposureControl::Auto { bias_ev: 0.0 },
            ExposureControl::Fixed { ev: 14.0 },
        ]
        .into_iter()
        .enumerate()
        {
            rig.run(control, frame % 2, 1.0 / 60.0, false);
            assert!(all_finite(&rig.display_rgba16()), "the tonemapped frame");
            let state = rig.exposure(frame % 2);
            assert!(
                [state.pre, state.ev, state.target_ev]
                    .iter()
                    .all(|v| v.is_finite()),
                "{state:?}"
            );
        }
    }

    /// The ends of `adaptation_s` on the GPU (rule 11, D41): with time constants of 0.01 s and
    /// 60 s, brightening and darkening, the exposure reaches 95 % of a four stop step after three
    /// time constants, fed frames lit at its own pre-exposure.
    #[test]
    fn both_ends_of_the_adaptation_range_reach_95_percent_after_three_time_constants() {
        let Some(mut rig) = rig(
            (64, 32),
            wgpu::TextureFormat::Rgba16Float,
            "both_ends_of_the_adaptation_range_reach_95_percent_after_three_time_constants",
        ) else {
            return;
        };
        let (fast, slow) = (
            *LightingParams::ADAPTATION_RANGE_S.start(),
            *LightingParams::ADAPTATION_RANGE_S.end(),
        );
        let grey = 0.05_f32;
        let radiance = vec![[grey, grey, grey, 1.0]; (rig.size.0 * rig.size.1) as usize];
        let m = Metering::from_wgsl();
        let target = m.target_ev(
            &m.histogram([(f64::from(stored(grey)), 1)]),
            &LightingParams::default(),
            0.0,
        ) as f32;
        let mut parity = 0;
        for adaptation_s in [[fast, slow], [slow, fast]] {
            rig.post.set_params(&LightingParams {
                adaptation_s,
                ..LightingParams::default()
            });
            // From four stops above the target the exposure falls (the scene brightening, the
            // first constant); from four below it rises (darkening, the second).
            for (from, tau) in [
                (target + 4.0, adaptation_s[0]),
                (target - 4.0, adaptation_s[1]),
            ] {
                rig.set_previous(
                    parity,
                    Exposure {
                        pre: from.exp2(),
                        ev: from,
                        target_ev: from,
                        ..Exposure::INITIAL
                    },
                );
                // Steps no longer than the adaptation's longest, 30 per three constants at most.
                let dt = (3.0 * tau as f32 / 30.0).min(MAX_ADAPTATION_STEP_S);
                let state = adapt_over(&mut rig, &radiance, 3.0 * tau as f32, dt, &mut parity);
                let reached = (state.ev - from) / (state.target_ev - from);
                eprintln!(
                    "tau {tau} s from {from:+.2} EV: {:+.3} EV towards {:+.3}, {reached:.4} of the step",
                    state.ev, state.target_ev
                );
                assert!((state.target_ev - target).abs() < 0.1, "{state:?}");
                assert!((0.94..0.96).contains(&reached), "tau {tau}: {reached}");
            }
        }
    }

    #[test]
    fn the_exposure_applies_once_whatever_the_pre_exposure() {
        let Some(mut rig) = rig(
            (64, 32),
            wgpu::TextureFormat::Rgba16Float,
            "the_exposure_applies_once_whatever_the_pre_exposure",
        ) else {
            return;
        };
        // A sunlit grass albedo: radiance albedo / pi under a unit sun.
        let radiance = [
            0.12 / std::f32::consts::PI,
            0.2 / std::f32::consts::PI,
            0.05,
        ];
        let ev = 1.5;
        let expected = {
            let s = f64::from(EXPOSURE_CALIBRATION) * f64::from(ev).exp2();
            pbr_neutral(radiance.map(|r| f64::from(r) * s))
        };
        for (pre, parity) in [(1.0, 0), (32.0, 1), (1.0 / 8.0, 0), (2.0_f32.powi(14), 1)] {
            rig.fill_uniform(radiance.map(|r| r * pre));
            rig.set_previous(
                parity,
                Exposure {
                    pre,
                    ..Exposure::INITIAL
                },
            );
            rig.run(ExposureControl::Fixed { ev }, parity, 0.0, false);
            let out = rig.display_rgba16()[0];
            for c in 0..3 {
                assert!(
                    (f64::from(out[c]) - expected[c]).abs() < 4.0e-3,
                    "lit at pre {pre}: {out:?} against {expected:?}"
                );
            }
            let next = rig.exposure(parity).pre;
            assert!(
                (next / ev.exp2() - 1.0).abs() < 1.0e-5,
                "next frame's pre {next}"
            );
        }
    }

    #[test]
    fn the_readback_reports_the_gpu_exposure() {
        let Some(mut rig) = rig(
            (64, 32),
            wgpu::TextureFormat::Rgba16Float,
            "the_readback_reports_the_gpu_exposure",
        ) else {
            return;
        };
        rig.fill_uniform([0.01; 3]);
        assert_eq!(rig.post.readout(), None);
        for frame in 0..6 {
            rig.run(ExposureControl::Fixed { ev: 2.5 }, frame % 2, 0.0, false);
        }
        let readout = rig.post.readout().expect("a readback completed");
        // The GPU's exp2 and log2 are not exact on every driver.
        assert!((readout.applied_ev - 2.5).abs() < 1.0e-5, "{readout:?}");
        assert!((readout.adapted_ev - 2.5).abs() < 1.0e-5, "{readout:?}");
        assert!(readout.frames_old <= 3, "{readout:?}");
        // From the second frame on every frame meters the same (the synthetic frame is not
        // scaled by the pre-exposure, so the first differs).
        assert_eq!(readout.target_ev, rig.exposure(1).target_ev);
    }

    /// The renderer's own frame, sky and sun only, with every pass of the frame.
    fn frame_passes(
        size: (u32, u32),
        test: &str,
    ) -> Option<(wgpu::Device, wgpu::Queue, crate::FramePasses)> {
        let Some((device, queue)) = headless_device(wgpu::Features::empty()) else {
            eprintln!("no GPU adapter available, skipping {test}");
            return None;
        };
        let pools = crate::TerrainPoolConfig {
            vertex_bytes: 1 << 16,
            index_bytes: 1 << 16,
        };
        let passes = crate::FramePasses::new(
            &device,
            &queue,
            size,
            pools,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );
        Some((device, queue, passes))
    }

    fn display_target(device: &wgpu::Device, (w, h): (u32, u32)) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("display"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    fn read_rgba8(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture) -> Vec<u8> {
        let (w, h) = (texture.width(), texture.height());
        let bytes_per_row = (w * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("display readback"),
            size: u64::from(bytes_per_row * h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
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
            .flat_map(|row| row[..(w * 4) as usize].to_vec())
            .collect()
    }

    fn encode_frame(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        passes: &mut crate::FramePasses,
        frame: &FrameInput,
        view: &wgpu::TextureView,
    ) {
        passes.timer.begin_frame(device);
        let mut encoder = device.create_command_encoder(&Default::default());
        passes.encode(device, queue, &mut encoder, frame, view);
        passes.timer.end_frame(&mut encoder);
        queue.submit([encoder.finish()]);
        passes.terrain.after_submit();
        passes.timer.after_submit();
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
    }

    #[test]
    fn a_fixed_exposure_is_identical_across_frames_and_parities() {
        let size = (160, 90);
        let Some((device, queue, mut passes)) = frame_passes(
            size,
            "a_fixed_exposure_is_identical_across_frames_and_parities",
        ) else {
            return;
        };
        let display = display_target(&device, size);
        let view = display.create_view(&Default::default());
        let sun = Vec3::new(1.0, 0.25, 0.1);
        let mut frame = frame_input(
            10_000.0,
            30.0,
            sun,
            Vec3::new(1.0, 0.15, 0.0),
            size.0,
            size.1,
        );
        frame.exposure = ExposureControl::Fixed { ev: 0.5 };
        let mut images = Vec::new();
        for _ in 0..6 {
            encode_frame(&device, &queue, &mut passes, &frame, &view);
            images.push(read_rgba8(&device, &queue, &display));
        }
        // The first frame is lit with the initial pre-exposure of 1; every later one with 2^0.5.
        for (i, image) in images.iter().enumerate().skip(2) {
            assert!(image == &images[1], "frame {i} differs from frame 1");
        }
        assert!(
            images[1].chunks_exact(4).any(|p| p[2] > 40),
            "the sky is drawn"
        );
        assert_eq!(
            passes.gpu_memory().post_bytes,
            post_bytes(size),
            "the frame counts the post chain"
        );
    }

    #[test]
    fn the_lit_frame_stays_finite_at_the_highest_pre_exposure() {
        let size = (160, 90);
        let Some((device, queue, mut passes)) = frame_passes(
            size,
            "the_lit_frame_stays_finite_at_the_highest_pre_exposure",
        ) else {
            return;
        };
        let display = display_target(&device, size);
        let view = display.create_view(&Default::default());
        // The sun's disc in view at dusk under the pre-exposure of the top of the widest range.
        let sun = Vec3::new(1.0, 0.02, 0.0);
        let mut frame = frame_input(
            10_000.0,
            30.0,
            sun,
            Vec3::new(1.0, 0.0, 0.0),
            size.0,
            size.1,
        );
        frame.exposure = ExposureControl::Fixed { ev: EV_LIMIT };
        // Frame 0 has parity 0, so its lighting reads buffer 1.
        queue.write_buffer(
            &passes.post.exposure[1],
            0,
            bytemuck::bytes_of(&Exposure {
                pre: EV_LIMIT.exp2(),
                ev: EV_LIMIT,
                ..Exposure::INITIAL
            }),
        );
        for _ in 0..2 {
            encode_frame(&device, &queue, &mut passes, &frame, &view);
            let hdr = read_rgba16(&device, &queue, passes.targets.hdr.texture(), 0);
            assert!(all_finite(&hdr), "the HDR target");
        }
    }

    /// The renderer's passes over a grass plane 2 km across, 30 m below the camera of
    /// [`plane_frame`].
    fn plane_passes(
        size: (u32, u32),
        test: &str,
    ) -> Option<(wgpu::Device, wgpu::Queue, crate::FramePasses)> {
        use vx_core::{PackedVertex, VertexAttributes};
        let (device, queue, mut passes) = frame_passes(size, test)?;
        let vertex = |x: f32, z: f32| {
            PackedVertex::pack(&VertexAttributes {
                position_voxels: Vec3::new(x, 0.0, z),
                normal: Vec3::Y,
                materials: [(3, 15), (0, 0), (0, 0), (0, 0)],
            })
        };
        let vertices = [
            vertex(0.0, 0.0),
            vertex(32.0, 0.0),
            vertex(32.0, 32.0),
            vertex(0.0, 32.0),
        ];
        // Both windings: the back faces are culled.
        let indices = [0, 1, 2, 0, 2, 3, 0, 2, 1, 0, 3, 2];
        passes
            .terrain
            .upload_mesh(
                &queue,
                &crate::MeshUpload {
                    vertices: &vertices,
                    indices: &indices,
                    regular_index_count: indices.len() as u32,
                    transition_index_counts: [0; 6],
                },
                crate::ChunkPlacement {
                    offset_m: Vec3::new(-1024.0, -30.0, -2048.0),
                    texture_phase_m: Vec3::ZERO,
                    variation_phase_m: Vec3::ZERO,
                    voxel_size_m: 64.0,
                    transition_mask: 0,
                    visible: true,
                },
            )
            .expect("upload");
        Some((device, queue, passes))
    }

    /// The camera over the plane of [`plane_passes`] on the 600 km planet, looking along it, with
    /// the sun `sun_elevation_deg` up.
    fn plane_frame(size: (u32, u32), sun_elevation_deg: f32) -> FrameInput<'static> {
        let e = sun_elevation_deg.to_radians();
        let sun = Vec3::new(0.5 * e.cos(), e.sin(), 0.85 * e.cos());
        let forward = Vec3::new(0.0, -0.12, -1.0);
        frame_input(600_000.0, 30.0, sun, forward, size.0, size.1)
    }

    /// The renderer's own frame of a sunlit plane under the sky, 2 km across and 30 m below a
    /// camera looking along it, as radiance: lit at a fixed `ev` (the pre-exposure that keeps a
    /// night out of the f16 subnormals, D41) and divided by it, with the exposure pass's metered
    /// target.
    fn lit_radiance(
        size: (u32, u32),
        sun_elevation_deg: f32,
        ev: f32,
        test: &str,
    ) -> Option<(Vec<[f32; 4]>, f32)> {
        let (device, queue, mut passes) = plane_passes(size, test)?;
        let display = display_target(&device, size);
        let view = display.create_view(&Default::default());
        let mut frame = plane_frame(size, sun_elevation_deg);
        frame.exposure = ExposureControl::Fixed { ev };
        // The static LUTs settle over the first two frames, the second and later frames are lit
        // at `2^ev`, and the fourth has parity 1.
        for _ in 0..4 {
            encode_frame(&device, &queue, &mut passes, &frame, &view);
        }
        let unscale = (-ev).exp2();
        let hdr = read_rgba16(&device, &queue, passes.targets.hdr.texture(), 0)
            .into_iter()
            .map(|t| [t[0] * unscale, t[1] * unscale, t[2] * unscale, t[3]])
            .collect();
        let target = read_exposure(&device, &queue, &passes.post.exposure[1]).target_ev;
        Some((hdr, target))
    }

    /// Runs the automatic exposure for `seconds` at `dt_s` over `radiance`, written as the
    /// lighting writes it (times the previous frame's `pre`); returns the last state.
    fn adapt_over(
        rig: &mut Rig,
        radiance: &[[f32; 4]],
        seconds: f32,
        dt_s: f32,
        parity: &mut usize,
    ) -> Exposure {
        let mut state = rig.exposure(1 - *parity);
        for _ in 0..(seconds / dt_s).round() as usize {
            let pre = rig.exposure(1 - *parity).pre;
            let lit: Vec<[f32; 4]> = radiance
                .iter()
                .map(|t| [t[0] * pre, t[1] * pre, t[2] * pre, 1.0])
                .collect();
            rig.fill(&lit);
            rig.run(ExposureControl::Auto { bias_ev: 0.0 }, *parity, dt_s, false);
            state = rig.exposure(*parity);
            *parity ^= 1;
        }
        state
    }

    fn mean_display(rig: &Rig) -> f32 {
        let display = rig.display_rgba16();
        display.iter().map(|t| t[1]).sum::<f32>() / display.len() as f32
    }

    /// The range check of D41 headless: the renderer's noon and night frames meter inside the
    /// clamp, and the automatic exposure, fed frames lit at its own pre-exposure, walks from one
    /// to the other at its time constants (95 % after three).
    #[test]
    fn the_exposure_adapts_between_noon_and_night_inside_the_clamp() {
        let size = (320, 180);
        let test = "the_exposure_adapts_between_noon_and_night_inside_the_clamp";
        let Some((noon, noon_ev)) = lit_radiance(size, 60.0, 0.0, test) else {
            return;
        };
        let (night, night_ev) = lit_radiance(size, -30.0, 14.0, test).expect("the same adapter");
        let p = LightingParams::default();
        let range = p.exposure_range_ev[0] as f32..=p.exposure_range_ev[1] as f32;
        eprintln!("metered: noon {noon_ev:+.2} EV, night {night_ev:+.2} EV");
        assert!(range.contains(&noon_ev) && range.contains(&night_ev));
        // The noon stand meters near the art directed fixed exposure of 0.5 EV.
        assert!((noon_ev - 0.5).abs() < 1.0, "noon {noon_ev}");
        assert!(night_ev > noon_ev + 3.0, "night {night_ev}");

        let Some(mut rig) = rig(size, wgpu::TextureFormat::Rgba16Float, test) else {
            return;
        };
        let mut parity = 0;
        rig.set_previous(
            parity,
            Exposure {
                pre: noon_ev.exp2(),
                ev: noon_ev,
                target_ev: noon_ev,
                ..Exposure::INITIAL
            },
        );
        let dt_s = 0.1;
        let lit_noon = adapt_over(&mut rig, &noon, 1.0, dt_s, &mut parity);
        assert!((lit_noon.ev - noon_ev).abs() < 0.05, "{lit_noon:?}");
        let noon_display = mean_display(&rig);

        let darkening = 3.0 * p.adaptation_s[1] as f32;
        let dark = adapt_over(&mut rig, &night, darkening, dt_s, &mut parity);
        let reached = (dark.ev - lit_noon.ev) / (dark.target_ev - lit_noon.ev);
        assert!(
            (0.94..0.96).contains(&reached),
            "darkening reached {reached}"
        );
        let night_display = mean_display(&rig);

        let brightening = 3.0 * p.adaptation_s[0] as f32;
        let bright = adapt_over(&mut rig, &noon, brightening, dt_s, &mut parity);
        let reached = (dark.ev - bright.ev) / (dark.ev - bright.target_ev);
        assert!(
            (0.94..0.96).contains(&reached),
            "brightening reached {reached}"
        );
        eprintln!(
            "adapted: noon {:+.2} EV (display mean {noon_display:.3}), after {darkening} s of \
             night {:+.2} EV towards {:+.2} (display mean {night_display:.3}), after \
             {brightening} s of noon {:+.2} EV",
            lit_noon.ev, dark.ev, dark.target_ev, bright.ev
        );
        // Adapted, the night reads darker than the noon but not black.
        assert!(night_display < noon_display && night_display > 0.01);
    }

    /// A moonlit night at the real scale through the whole frame (D41, D43): the plane of
    /// [`plane_passes`] under a full moon 40 degrees up with the sun 30 degrees down, the moon
    /// the dominant light, the night floor at `AtmosphereParams::night_radiance`, the automatic
    /// exposure adapted over 40 frames of one second. The metered exposure stays inside the
    /// range, and the moonlit plane reads on the display, brighter than the sky's floor alone.
    #[test]
    fn a_moonlit_night_meters_inside_the_range_and_reads() {
        let size = (320, 180);
        let test = "a_moonlit_night_meters_inside_the_range_and_reads";
        let display_of = |moon: Option<crate::MoonLight>| {
            let (device, queue, mut passes) = plane_passes(size, test)?;
            let display = display_target(&device, size);
            let view = display.create_view(&Default::default());
            let mut frame = plane_frame(size, -30.0);
            frame.moon = moon;
            frame.exposure = ExposureControl::Auto { bias_ev: 0.0 };
            passes.post.set_adaptation_step(Some(1.0));
            // An even count: the last frame has parity 1 and writes buffer 1.
            for _ in 0..40 {
                encode_frame(&device, &queue, &mut passes, &frame, &view);
            }
            let state = read_exposure(&device, &queue, &passes.post.exposure[1]);
            let rgba = read_rgba8(&device, &queue, &display);
            // The plane fills the lower half of the view.
            let lower = &rgba[rgba.len() / 2..];
            let green = lower.chunks_exact(4).map(|p| f32::from(p[1])).sum::<f32>()
                / (lower.len() / 4) as f32;
            Some((state, green))
        };
        let moon_direction = Vec3::new(-0.3, 0.643, -0.7).normalize();
        let full_moon = crate::MoonLight {
            centre_m: moon_direction * 3.8e8,
            radius_m: 1.7e6,
            albedo: 0.12,
            illuminance: Vec3::splat(2.2e-5),
            phase_angle_rad: 0.0,
            light_blend: 1.0,
        };
        let Some((moonlit, moonlit_green)) = display_of(Some(full_moon)) else {
            return;
        };
        let (moonless, moonless_green) = display_of(None).expect("the same adapter");
        let p = LightingParams::default();
        let range = p.exposure_range_ev[0] as f32..=p.exposure_range_ev[1] as f32;
        eprintln!(
            "moonlit night: metered {:+.2} EV, adapted {:+.2} EV, plane green {moonlit_green:.1}; \
             moonless: metered {:+.2} EV, plane green {moonless_green:.1}",
            moonlit.target_ev, moonlit.ev, moonless.target_ev
        );
        assert!(range.contains(&moonlit.target_ev) && range.contains(&moonless.target_ev));
        assert!((moonlit.ev - moonlit.target_ev).abs() < 0.05, "{moonlit:?}");
        assert!(
            moonlit.target_ev < moonless.target_ev,
            "the moon lowers the exposure"
        );
        // sRGB levels of 255: the moonlit grass reads, and above the moonless floor.
        assert!(moonlit_green > 20.0, "moonlit plane {moonlit_green}");
        assert!(
            moonlit_green > moonless_green,
            "{moonlit_green} {moonless_green}"
        );
    }

    #[test]
    fn post_pass_times_at_1080p() {
        let Some(mut rig) = rig(
            (1920, 1080),
            wgpu::TextureFormat::Rgba8UnormSrgb,
            "post_pass_times_at_1080p",
        ) else {
            return;
        };
        if !rig.timer.supported() {
            eprintln!("no timestamp queries on this adapter, skipping post_pass_times_at_1080p");
            return;
        }
        let (w, h) = rig.size;
        // A sky over terrain with a sun disc, at the radiances of a noon frame.
        let texels: Vec<[f32; 4]> = (0..h)
            .flat_map(|y| {
                (0..w).map(move |x| {
                    let sky = y < h / 2;
                    let base = if sky {
                        [0.05, 0.08, 0.15]
                    } else {
                        [0.02, 0.04, 0.01]
                    };
                    let disc = (x as i32 - 1400).pow(2) + (y as i32 - 300).pow(2) < 100;
                    let v = if disc { [1.8e4; 3] } else { base };
                    [v[0], v[1], v[2], 1.0]
                })
            })
            .collect();
        rig.fill(&texels);
        // The frame's path (the histogram binned by the first downsample) on even frames, the
        // separate histogram pass on odd ones, interleaved so both see the same clocks.
        let mut samples: Vec<(&'static str, Vec<f64>)> = Vec::new();
        let mut separate: Vec<f64> = Vec::new();
        for frame in 0..80 {
            let control = ExposureControl::Auto { bias_ev: 0.0 };
            rig.post.bin_in_bloom = frame % 4 < 2;
            let Some(timings) = rig.run(control, frame % 2, 1.0 / 60.0, false) else {
                continue;
            };
            if frame < 8 {
                continue;
            }
            if !rig.post.bin_in_bloom {
                separate.push(timings.post_ms());
                continue;
            }
            for (name, ms) in timings.passes {
                match samples.iter_mut().find(|(n, _)| *n == name) {
                    Some((_, v)) => v.push(ms),
                    None => samples.push((name, vec![ms])),
                }
            }
        }
        rig.post.bin_in_bloom = true;
        separate.sort_by(f64::total_cmp);
        let mut total = 0.0;
        let mut report = Vec::new();
        let timed: Vec<&str> = samples.iter().map(|(n, _)| *n).collect();
        for name in crate::GpuTimings::POST_PASSES {
            let (_, v) = samples
                .iter_mut()
                .find(|(n, _)| *n == name)
                .unwrap_or_else(|| panic!("{name} timed: {timed:?}"));
            v.sort_by(f64::total_cmp);
            let median = v[v.len() / 2];
            total += median;
            report.push(format!("{name} {median:.3} (max {:.3})", v[v.len() - 1]));
        }
        eprintln!(
            "post pass medians at {w}x{h}: {}; sum {total:.3} ms (with the separate histogram \
             pass {:.3}) against the {} ms budget{}",
            report.join(", "),
            separate
                .get(separate.len() / 2)
                .copied()
                .unwrap_or(f64::NAN),
            vx_core::Budgets::POST_MS,
            if total > vx_core::Budgets::POST_MS {
                " (OVER)"
            } else {
                ""
            }
        );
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
