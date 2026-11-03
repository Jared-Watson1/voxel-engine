//! The lighting pass (D25, D39, D42): one fullscreen pass that lights the G-buffer, draws the
//! sky and writes the HDR target, moved out of `atmosphere.rs` at the M4 interface commit.
//!
//! The shader is one module assembled from six files in [`LIGHTING_MODULES`] order: the
//! atmosphere (structs, group 0, LUT functions), the shadow lookup (D37), the AO lookup (D40),
//! the night sky (D43), the water (D33, D42) and the lighting itself, which calls the hooks the
//! others own. Each workstream edits its own file; the separate water pass compiles the same
//! module with its own entry points until the water folds into this pass. A hot reload of any of
//! the six rebuilds both pipelines ([`crate::FramePasses`]).
//!
//! Bind groups: 0 is the atmosphere's shared group (uniforms, LUT sampler, transmittance and
//! multiple scattering LUTs, the exposure buffer); 2 the lighting inputs (irradiance, sky view
//! and aerial perspective LUTs, the G-buffer, depth, the sky SH buffer); 3 the lights in the
//! order frozen at the interface commit: 0 shadow array, 1 its comparison sampler, 2 far shadow
//! map, 3 AO, 4 water uniform, 5 river depth, 6 water level map, 7 its sampler, 8 wave pattern,
//! 9 its sampler, 10 star buckets, 11 shadow uniform. Fourteen sampled textures reach the
//! fragment stage, under the default limit of 16.

use crate::ao::{AO_SAMPLE_WGSL, AoPass};
use crate::atmosphere::{ATMOSPHERE_WGSL, AtmospherePass, sampled_entry};
use crate::post::fullscreen_pipeline;
use crate::shadow::{SHADOW_SAMPLE_WGSL, ShadowPass, ShadowUniform};
use crate::stars::{NIGHT_WGSL, StarBuffer};
use crate::timing::GpuTimer;
use crate::water::{WATER_WGSL, WaterPass, WaterUniform};
use crate::{FrameTargets, HDR_FORMAT};

/// Built in copy of `assets/shaders/lighting.wgsl`.
pub(crate) const LIGHTING_WGSL: &str = include_str!("../../../assets/shaders/lighting.wgsl");

/// The files of the lighting module, in the order they are concatenated.
pub(crate) const LIGHTING_MODULES: [&str; 6] = [
    "atmosphere.wgsl",
    "shadow_sample.wgsl",
    "ao_sample.wgsl",
    "night.wgsl",
    "water.wgsl",
    "lighting.wgsl",
];

/// The sources of the six files of [`LIGHTING_MODULES`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LightingSources([String; 6]);

impl LightingSources {
    /// The built in copies.
    pub(crate) fn builtin() -> Self {
        Self(
            [
                ATMOSPHERE_WGSL,
                SHADOW_SAMPLE_WGSL,
                AO_SAMPLE_WGSL,
                NIGHT_WGSL,
                WATER_WGSL,
                LIGHTING_WGSL,
            ]
            .map(str::to_owned),
        )
    }

    /// These sources with `file` replaced by `source`, `None` when `file` is not part of the
    /// module.
    pub(crate) fn with(&self, file: &str, source: &str) -> Option<Self> {
        let index = LIGHTING_MODULES.iter().position(|&f| f == file)?;
        let mut out = self.clone();
        out.0[index] = source.to_owned();
        Some(out)
    }

    /// The module source: the six files joined in order.
    pub(crate) fn assembled(&self) -> String {
        self.0.join("\n")
    }
}

/// The built in lighting module source, for layout tests and pipelines that include it.
#[cfg(test)]
pub(crate) fn lighting_source() -> String {
    LightingSources::builtin().assembled()
}

/// The passes whose resources the lighting reads in group 3.
pub(crate) struct LightResources<'a> {
    pub shadow: &'a ShadowPass,
    pub ao: &'a AoPass,
    pub water: &'a WaterPass,
    pub stars: &'a StarBuffer,
}

impl LightResources<'_> {
    /// Changes whenever a resource of group 3 is replaced.
    fn key(&self, targets: &FrameTargets) -> [u64; 5] {
        [
            targets.generation,
            self.shadow.generation(),
            self.ao.generation(),
            self.water.level_generation(),
            self.stars.generation(),
        ]
    }
}

fn entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty,
        count: None,
    }
}

fn texture(
    sample_type: wgpu::TextureSampleType,
    view_dimension: wgpu::TextureViewDimension,
) -> wgpu::BindingType {
    wgpu::BindingType::Texture {
        sample_type,
        view_dimension,
        multisampled: false,
    }
}

fn uniform(size: usize) -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Uniform,
        has_dynamic_offset: false,
        min_binding_size: wgpu::BufferSize::new(size as u64),
    }
}

/// A read only storage buffer.
pub(crate) fn read_only_storage() -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only: true },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

/// A G-buffer or depth target read with `textureLoad`.
pub(crate) fn gbuffer_entry(binding: u32, depth: bool) -> wgpu::BindGroupLayoutEntry {
    entry(
        binding,
        wgpu::ShaderStages::FRAGMENT,
        texture(
            if depth {
                wgpu::TextureSampleType::Depth
            } else {
                wgpu::TextureSampleType::Float { filterable: false }
            },
            wgpu::TextureViewDimension::D2,
        ),
    )
}

/// The water's entries of the lighting's group 3 (bindings 4 to 9), which the separate water
/// pass binds at the same numbers.
pub(crate) fn water_entries() -> [wgpu::BindGroupLayoutEntry; 6] {
    use wgpu::ShaderStages as S;
    use wgpu::TextureViewDimension as D;
    let unfilterable = wgpu::TextureSampleType::Float { filterable: false };
    let filterable = wgpu::TextureSampleType::Float { filterable: true };
    // The vertex stage of the water pass looks up the camera's own water level once.
    [
        entry(4, S::VERTEX_FRAGMENT, uniform(size_of::<WaterUniform>())),
        entry(
            5,
            S::FRAGMENT,
            texture(wgpu::TextureSampleType::Depth, D::D2),
        ),
        entry(6, S::VERTEX_FRAGMENT, texture(unfilterable, D::D2Array)),
        entry(
            7,
            S::VERTEX_FRAGMENT,
            wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
        ),
        entry(8, S::FRAGMENT, texture(filterable, D::D3)),
        entry(
            9,
            S::FRAGMENT,
            wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        ),
    ]
}

pub(crate) struct LightingPass {
    inputs_layout: wgpu::BindGroupLayout,
    lights_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    pipeline: wgpu::RenderPipeline,
    sources: LightingSources,
    /// Group 2, with the targets generation it was built for.
    inputs: Option<(u64, wgpu::BindGroup)>,
    /// Group 3, with the key of [`LightResources`] it was built for.
    lights: Option<([u64; 5], wgpu::BindGroup)>,
}

impl LightingPass {
    pub(crate) fn new(device: &wgpu::Device, atmosphere: &AtmospherePass) -> Self {
        use wgpu::ShaderStages as S;
        use wgpu::TextureViewDimension as D;
        let inputs_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lighting inputs"),
            entries: &[
                sampled_entry(0, D::D2),
                sampled_entry(1, D::D2),
                sampled_entry(2, D::D3),
                gbuffer_entry(3, false),
                gbuffer_entry(4, false),
                gbuffer_entry(5, true),
                entry(6, S::FRAGMENT, read_only_storage()),
            ],
        });
        let filterable = wgpu::TextureSampleType::Float { filterable: true };
        let [w4, w5, w6, w7, w8, w9] = water_entries();
        let lights_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lighting lights"),
            entries: &[
                entry(
                    0,
                    S::FRAGMENT,
                    texture(wgpu::TextureSampleType::Depth, D::D2Array),
                ),
                entry(
                    1,
                    S::FRAGMENT,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                ),
                entry(2, S::FRAGMENT, texture(filterable, D::D2Array)),
                entry(3, S::FRAGMENT, texture(filterable, D::D2)),
                w4,
                w5,
                w6,
                w7,
                w8,
                w9,
                entry(10, S::FRAGMENT, read_only_storage()),
                entry(11, S::FRAGMENT, uniform(size_of::<ShadowUniform>())),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lighting"),
            bind_group_layouts: &[
                Some(&atmosphere.layouts.shared),
                None,
                Some(&inputs_layout),
                Some(&lights_layout),
            ],
            immediate_size: 0,
        });
        let sources = LightingSources::builtin();
        let pipeline = build(device, &pipeline_layout, &sources)
            .expect("the built in lighting shader must compile");
        Self {
            inputs_layout,
            lights_layout,
            pipeline_layout,
            pipeline,
            sources,
            inputs: None,
            lights: None,
        }
    }

    /// Group 2's layout, which the water pass shares.
    pub(crate) fn inputs_layout(&self) -> &wgpu::BindGroupLayout {
        &self.inputs_layout
    }

    /// Group 2 of the last encoded frame, `None` before the first.
    pub(crate) fn inputs(&self) -> Option<&wgpu::BindGroup> {
        self.inputs.as_ref().map(|(_, group)| group)
    }

    /// The module sources the pipeline was built from.
    pub(crate) fn sources(&self) -> &LightingSources {
        &self.sources
    }

    /// Builds the pipeline from `sources` without replacing anything.
    pub(crate) fn build(
        &self,
        device: &wgpu::Device,
        sources: &LightingSources,
    ) -> Result<wgpu::RenderPipeline, String> {
        build(device, &self.pipeline_layout, sources)
    }

    /// Replaces the pipeline with one [`LightingPass::build`] made from `sources`.
    pub(crate) fn commit(&mut self, sources: LightingSources, pipeline: wgpu::RenderPipeline) {
        self.sources = sources;
        self.pipeline = pipeline;
    }

    /// Replaces one file of the module; on any error the previous pipeline stays.
    #[cfg(test)]
    pub(crate) fn reload(
        &mut self,
        device: &wgpu::Device,
        file: &str,
        source: &str,
    ) -> Result<(), String> {
        let sources = self
            .sources
            .with(file, source)
            .ok_or_else(|| format!("{file} is not part of the lighting module"))?;
        let pipeline = self.build(device, &sources)?;
        self.commit(sources, pipeline);
        Ok(())
    }

    /// Lights the G-buffer into `targets.hdr`, building groups 2 and 3 when their resources
    /// changed. `parity` is the frame's parity; group 0 then carries the exposure buffer the
    /// previous frame wrote ([`AtmospherePass::shared_full`], D41).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        targets: &FrameTargets,
        atmosphere: &AtmospherePass,
        resources: &LightResources,
        parity: usize,
        timer: &mut GpuTimer,
    ) {
        profiling::scope!("lighting pass");
        let view = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        let sampler = |binding, sampler| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::Sampler(sampler),
        };
        let buffer = buffer_entry;
        if self
            .inputs
            .as_ref()
            .is_none_or(|(generation, _)| *generation != targets.generation)
        {
            let (irradiance, sky_view, aerial) = atmosphere.lut_views();
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("lighting inputs"),
                layout: &self.inputs_layout,
                entries: &[
                    view(0, irradiance),
                    view(1, sky_view),
                    view(2, aerial),
                    view(3, &targets.albedo),
                    view(4, &targets.normal),
                    view(5, &targets.depth),
                    buffer(6, atmosphere.sky_sh_buffer()),
                ],
            });
            self.inputs = Some((targets.generation, group));
        }
        let key = resources.key(targets);
        if self.lights.as_ref().is_none_or(|(k, _)| *k != key) {
            let water = resources.water.bindings();
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("lighting lights"),
                layout: &self.lights_layout,
                entries: &[
                    view(0, resources.shadow.maps()),
                    sampler(1, resources.shadow.sampler()),
                    view(2, resources.shadow.far()),
                    view(3, resources.ao.view()),
                    buffer(4, water.uniform),
                    view(5, &targets.river_depth),
                    view(6, water.level_map),
                    sampler(7, water.level_sampler),
                    view(8, water.wave_pattern),
                    sampler(9, water.wave_sampler),
                    buffer(10, resources.stars.buffer()),
                    buffer(11, resources.shadow.uniform()),
                ],
            });
            self.lights = Some((key, group));
        }
        let (Some((_, inputs)), Some((_, lights))) = (&self.inputs, &self.lights) else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("lighting"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &targets.hdr,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timer.render_writes("lighting"),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, atmosphere.shared_full(parity), &[]);
        pass.set_bind_group(2, inputs, &[]);
        pass.set_bind_group(3, lights, &[]);
        pass.draw(0..3, 0..1);
    }
}

fn buffer_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn build(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    sources: &LightingSources,
) -> Result<wgpu::RenderPipeline, String> {
    fullscreen_pipeline(
        device,
        layout,
        "lighting.wgsl",
        &sources.assembled(),
        HDR_FORMAT,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_module_is_the_six_files_in_order() {
        let sources = LightingSources::builtin();
        let module = sources.assembled();
        let starts: Vec<usize> = [
            ATMOSPHERE_WGSL,
            SHADOW_SAMPLE_WGSL,
            AO_SAMPLE_WGSL,
            NIGHT_WGSL,
            WATER_WGSL,
            LIGHTING_WGSL,
        ]
        .iter()
        .map(|s| module.find(s).expect("every file is in the module"))
        .collect();
        assert!(starts.windows(2).all(|w| w[0] < w[1]), "{starts:?}");
        let changed = sources
            .with("night.wgsl", "// night")
            .expect("a module file");
        assert!(changed.assembled().contains("// night"));
        assert!(!changed.assembled().contains(NIGHT_WGSL));
        assert!(sources.with("tonemap.wgsl", "").is_none());
    }

    #[test]
    fn the_module_validates_under_naga() {
        let module = wgpu::naga::front::wgsl::parse_str(&lighting_source()).expect("parses");
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validates");
        for entry in [
            "vs_main",
            "fs_main",
            "water_vs",
            "water_fs",
            "wave_pattern_main",
        ] {
            assert!(
                module.entry_points.iter().any(|e| e.name == entry),
                "{entry}"
            );
        }
    }
}
