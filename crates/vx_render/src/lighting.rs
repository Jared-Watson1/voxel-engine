//! The lighting pass (D25, D39, D42): one fullscreen pass that lights the G-buffer, shades the
//! water over it, draws the sky and writes the HDR target once, pre-exposed (D41).
//!
//! The shader is one module assembled from six files in [`LIGHTING_MODULES`] order: the
//! atmosphere (structs, group 0, LUT functions), the shadow lookup (D37), the AO lookup (D40),
//! the night sky (D43), the water (D33, D42) and the lighting itself, which calls the hooks the
//! others own. Each workstream edits its own file; the water's wave pattern pipeline compiles the
//! same module. A hot reload of any of the six rebuilds both pipelines ([`crate::FramePasses`]).
//!
//! Bind groups: 0 is the atmosphere's shared group (uniforms, LUT sampler, transmittance and
//! multiple scattering LUTs, the exposure buffer); 2 the lighting inputs (irradiance, sky view
//! and aerial perspective LUTs, the G-buffer, depth, the sky SH buffer); 3 the lights in the
//! order frozen at the interface commit: 0 shadow array, 1 its comparison sampler, 2 far shadow
//! map, 3 AO, 4 water uniform, 5 river depth, 6 water level map, 7 its sampler, 8 wave pattern,
//! 9 its sampler, 10 star buckets, 11 shadow uniform. Fourteen sampled textures reach the
//! fragment stage, under the default limit of 16.
//!
//! The G-buffer carries the material model of D39: albedo rgb with the GGX roughness in alpha,
//! the unit normal with the cavity (the share of the ambient light the surface's small scale
//! hollows block) in w.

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

/// The water's entries of the lighting's group 3 (bindings 4 to 9, D42).
fn water_entries() -> [wgpu::BindGroupLayoutEntry; 6] {
    use wgpu::ShaderStages as S;
    use wgpu::TextureViewDimension as D;
    let unfilterable = wgpu::TextureSampleType::Float { filterable: false };
    let filterable = wgpu::TextureSampleType::Float { filterable: true };
    [
        entry(4, S::FRAGMENT, uniform(size_of::<WaterUniform>())),
        entry(
            5,
            S::FRAGMENT,
            texture(wgpu::TextureSampleType::Depth, D::D2),
        ),
        entry(6, S::FRAGMENT, texture(unfilterable, D::D2Array)),
        entry(
            7,
            S::FRAGMENT,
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

    /// Lights the G-buffer and shades the water over it into `targets.hdr`, building groups 2
    /// and 3 when their resources changed. `parity` is the frame's parity; group 0 then carries the exposure buffer the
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
        for entry in ["vs_main", "fs_main", "wave_pattern_main"] {
            assert!(
                module.entry_points.iter().any(|e| e.name == entry),
                "{entry}"
            );
        }
    }

    /// The BRDF cases the probe integrates: GGX roughness and the cosine of the view angle.
    const LOBE_CASES: [(f32, f32); 8] = [
        (1.0, 1.0),
        (1.0, 0.5),
        (0.5, 1.0),
        (0.5, 0.5),
        (0.25, 1.0),
        (0.25, 0.5),
        (0.15, 1.0),
        (0.15, 0.5),
    ];

    /// The material model of D39 evaluated on the GPU by the lighting module's own functions,
    /// appended to it as a compute entry point: a white Lambert surface lit at normal incidence
    /// by an illuminance of 1 reflects 1 / pi, and the GGX lobe with its Fresnel factor at 1
    /// reflects under all of the light it receives (its directional albedo, integrated over the
    /// hemisphere), close to all of it when smooth and about half at roughness 1, where Smith's
    /// single scattering loses the most.
    #[test]
    fn the_brdf_conserves_energy() {
        let Some((device, queue)) =
            crate::atmosphere::tests::headless_device(wgpu::Features::empty())
        else {
            eprintln!("no GPU adapter available, skipping the_brdf_conserves_energy");
            return;
        };
        const THREADS: usize = 64;
        let cases: Vec<String> = LOBE_CASES
            .iter()
            .map(|(r, c)| format!("vec2<f32>({r:?}, {c:?})"))
            .collect();
        let probe = format!(
            r"
const PROBE_CASES = array<vec2<f32>, 8>({cases});
const PROBE_THREADS: u32 = {THREADS}u;
const PROBE_ROWS: u32 = 1024u;
const PROBE_COLUMNS: u32 = 1024u;
@group(1) @binding(7) var<storage, read_write> probe_out: array<vec4<f32>>;

@compute @workgroup_size({THREADS})
fn brdf_probe(@builtin(local_invocation_index) thread: u32) {{
    let n = vec3<f32>(0.0, 0.0, 1.0);
    if thread == 0u {{
        var white: SurfaceMaterial;
        white.albedo = vec3<f32>(1.0);
        white.roughness = 1.0;
        white.cavity = 0.0;
        white.glossy = true;
        let brdf = surface_brdf(n, n, n, white);
        probe_out[0] = vec4<f32>(brdf.diffuse, brdf.specular);
        probe_out[1] = vec4<f32>(reflect_light(n, n, n, white, vec3<f32>(1.0)), 0.0);
    }}
    // Midpoint rule over the hemisphere of light directions in (theta, phi); each thread takes
    // every PROBE_THREADS-th row of theta.
    let d_theta = 0.5 * PI / f32(PROBE_ROWS);
    let d_phi = 2.0 * PI / f32(PROBE_COLUMNS);
    var cases = PROBE_CASES;
    for (var k = 0u; k < 8u; k++) {{
        let case_k = cases[k];
        let v = vec3<f32>(sqrt(1.0 - case_k.y * case_k.y), 0.0, case_k.y);
        var sum = 0.0;
        for (var row = thread; row < PROBE_ROWS; row += PROBE_THREADS) {{
            let theta = (f32(row) + 0.5) * d_theta;
            let weight = cos(theta) * sin(theta) * d_theta * d_phi;
            for (var column = 0u; column < PROBE_COLUMNS; column++) {{
                let phi = (f32(column) + 0.5) * d_phi;
                let l = vec3<f32>(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta));
                sum += ggx_lobe(n, v, l, case_k.x) * weight;
            }}
        }}
        probe_out[2u + k * PROBE_THREADS + thread] = vec4<f32>(sum, 0.0, 0.0, 0.0);
    }}
}}
",
            cases = cases.join(", ")
        );
        let values = run_probe(
            &device,
            &queue,
            &probe,
            "brdf_probe",
            None,
            2 + LOBE_CASES.len() * THREADS,
        );
        let v = values.as_slice();

        let inv_pi = std::f32::consts::FRAC_1_PI;
        for c in 0..3 {
            assert!(
                (v[0][c] - inv_pi).abs() < 1.0e-6,
                "a white Lambert surface at E = 1 gives 1 / pi: {:?}",
                v[0]
            );
        }
        // At roughness 1 facing the light: D = 1 / pi, V = 1 / 4, F = 0.04.
        assert!(
            (v[0][3] - 0.04 * 0.25 * inv_pi).abs() < 1.0e-6,
            "specular {}",
            v[0][3]
        );
        assert!((v[1][0] - (inv_pi + v[0][3])).abs() < 1.0e-6, "{:?}", v[1]);
        for (k, (roughness, cos_view)) in LOBE_CASES.iter().enumerate() {
            let albedo: f32 = (0..THREADS).map(|t| v[2 + k * THREADS + t][0]).sum();
            eprintln!(
                "GGX directional albedo at roughness {roughness}, view cosine {cos_view}: {albedo:.4}"
            );
            assert!(albedo < 1.0 + 2.0e-3, "under 1: {albedo}");
            let floor = match *roughness {
                r if r >= 1.0 => 0.25,
                r if r >= 0.5 => 0.8,
                _ => 0.9,
            };
            assert!(
                albedo > floor,
                "roughness {roughness}: {albedo} over {floor}"
            );
        }
        // At alpha 1 D is 1 / pi and V is 1 / (2 (n.v + n.l)), so facing the view the integral
        // is that of mu / (1 + mu) over 0 to 1, 1 - ln 2.
        let facing: f32 = (0..THREADS).map(|t| v[2 + t][0]).sum();
        assert!(
            (facing - (1.0 - std::f32::consts::LN_2)).abs() < 2.0e-3,
            "roughness 1 facing the view: {facing}"
        );
    }

    /// Runs `entry` of the lighting module with `probe` appended, one workgroup, and returns the
    /// `values` vec4s it writes to `probe_out` at group 1 binding 7. `sky_sh` binds those
    /// coefficients at the sky SH's group 2 binding 6.
    fn run_probe(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        probe: &str,
        entry: &str,
        sky_sh: Option<&[[f32; 4]; 9]>,
        values: usize,
    ) -> Vec<[f32; 4]> {
        use wgpu::util::DeviceExt;
        let source = format!("{}\n{probe}", lighting_source());
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lighting probe"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("lighting probe"),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(error) = pollster::block_on(scope.pop()) {
            panic!("the probe compiles: {error}");
        }
        let size = (values * 16) as u64;
        let out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lighting probe out"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lighting probe readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lighting probe"),
            layout: &pipeline.get_bind_group_layout(1),
            entries: &[wgpu::BindGroupEntry {
                binding: 7,
                resource: out.as_entire_binding(),
            }],
        });
        let sh_group = sky_sh.map(|coefficients| {
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lighting probe sky sh"),
                contents: bytemuck::cast_slice(coefficients),
                usage: wgpu::BufferUsages::STORAGE,
            });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("lighting probe sky sh"),
                layout: &pipeline.get_bind_group_layout(2),
                entries: &[wgpu::BindGroupEntry {
                    binding: 6,
                    resource: buffer.as_entire_binding(),
                }],
            })
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(1, &group, &[]);
            if let Some(sh_group) = &sh_group {
                pass.set_bind_group(2, sh_group, &[]);
            }
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out, 0, &readback, 0, size);
        queue.submit([encoder.finish()]);
        readback.map_async(wgpu::MapMode::Read, .., |r| r.expect("map"));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let data = readback.get_mapped_range(..).expect("mapped");
        bytemuck::cast_slice(&data).to_vec()
    }

    /// The sky SH shape against the convention `lighting.wgsl` documents (cosine convolved
    /// coefficients, the real basis with Y(1, 0) along z), evaluated by the module's own
    /// `sky_shapes`: a sky radiance uniform over the upper hemisphere about z, whose irradiance
    /// is pi (1 + n.z) / 2, gives the M3 hemisphere weighting 0.5 + 0.5 n.up for a pixel under
    /// the camera, and for a pixel a quarter of the way round the planet (its up along x) the
    /// rotation onto the camera's frame gives the same shape about its own up.
    #[test]
    fn the_sky_sh_shape_follows_the_convention() {
        let Some((device, queue)) =
            crate::atmosphere::tests::headless_device(wgpu::Features::empty())
        else {
            eprintln!("no GPU adapter available, skipping the_sky_sh_shape_follows_the_convention");
            return;
        };
        let pi = std::f32::consts::PI;
        let mut coefficients = [[0.0f32; 4]; 9];
        coefficients[0] = [0.5 * pi / 0.282_095; 4];
        coefficients[2] = [0.5 * pi / 0.488_603; 4];
        coefficients[0][3] = 0.0;
        coefficients[2][3] = 0.0;
        let probe = r"
@group(1) @binding(7) var<storage, read_write> probe_out: array<vec4<f32>>;

@compute @workgroup_size(1)
fn sh_probe() {
    var sky: SkyFrame;
    sky.up = vec3<f32>(0.0, 0.0, 1.0);
    sky.lut_camera = vec3<f32>(0.0, 0.0, 1.0);
    sky.sh = true;
    sky.directional = 1.0;
    sky.sharp = 0.0;
    let ups = array<vec3<f32>, 2>(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0));
    let ns = array<vec3<f32>, 4>(
        vec3<f32>(0.0, 0.0, 1.0),
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(0.0, 0.6, 0.8),
        vec3<f32>(0.0, -0.8, -0.6),
    );
    for (var u = 0u; u < 2u; u++) {
        for (var i = 0u; i < 4u; i++) {
            let up = ups[u];
            // The test normals are given about z; for the second pixel they are turned with it.
            var n = ns[i];
            if u == 1u {
                n = vec3<f32>(ns[i].z, ns[i].y, -ns[i].x);
            }
            let shapes = sky_shapes(n, n, up, sky);
            probe_out[u * 4u + i] = vec4<f32>(shapes.n, 0.5 + 0.5 * dot(n, up));
        }
    }
}
";
        let v = run_probe(&device, &queue, probe, "sh_probe", Some(&coefficients), 8);
        for (i, value) in v.iter().enumerate() {
            for c in 0..3 {
                assert!(
                    (value[c] - value[3]).abs() < 1.0e-4,
                    "case {i}: shape {value:?} against the hemisphere weighting {}",
                    value[3]
                );
            }
        }
    }

    /// The sky ambient's shape from the real sky SH at every camera height (D39): the camera's
    /// sky stands for the sky over the terrain only near the ground, and higher up its L2 fit
    /// reads several times the horizontal irradiance on a sideways normal (3 times at 6 km over
    /// the 600 km planet) and a negative one on an upward normal (20 to 32 km), which lit the
    /// terrain under a 28 km camera at over 1e10 times its radiance. With the fade of
    /// `sky_frame` (its constants, the formula restated here) no normal reads more than 2.5
    /// times the horizontal, at the 600 km design default and the 10 km planet, under a high
    /// and a low sun; with the shape forced fully directional the guard still bounds it.
    #[test]
    fn the_sky_shape_stays_bounded_at_every_altitude() {
        let Some((device, queue)) =
            crate::atmosphere::tests::headless_device(wgpu::Features::empty())
        else {
            eprintln!(
                "no GPU adapter available, skipping the_sky_shape_stays_bounded_at_every_altitude"
            );
            return;
        };
        use crate::atmosphere::tests::{frame_input, run_luts};
        use glam::Vec3;
        let mut normals = Vec::new();
        for x in -1..=1 {
            for y in -1..=1 {
                for z in -1..=1 {
                    if (x, y, z) != (0, 0, 0) {
                        normals.push(Vec3::new(x as f32, y as f32, z as f32).normalize());
                    }
                }
            }
        }
        let list = normals
            .iter()
            .map(|n| format!("vec3<f32>({:?}, {:?}, {:?})", n.x, n.y, n.z))
            .collect::<Vec<_>>()
            .join(", ");
        for radius_m in [600_000.0_f32, 10_000.0] {
            let mut pass = crate::atmosphere::AtmospherePass::new(&device, &queue);
            let params = vx_core::AtmosphereParams::default();
            pass.set_params(&params, f64::from(radius_m));
            let height_m = radius_m * params.height_fraction as f32;
            for sun in [Vec3::Y, Vec3::new(0.95, 0.31, 0.0)] {
                for fraction in [
                    0.0005_f32, 0.02, 0.04, 0.06, 0.1, 0.33, 0.47, 0.53, 1.0, 2.0,
                ] {
                    let altitude_m = fraction * height_m;
                    let frame = frame_input(radius_m, altitude_m, sun, Vec3::X, 64, 64);
                    run_luts(&device, &queue, &mut pass, &frame);
                    let coefficients = read_sky_sh(&device, &queue, pass.sky_sh_buffer());
                    for forced in [false, true] {
                        let directional = if forced {
                            "1.0".to_string()
                        } else {
                            format!(
                                "1.0 - smoothstep(DIRECTIONAL_SKY_BELOW * {height_m:?}, \
                                 HEMISPHERE_SKY_ABOVE * {height_m:?}, {altitude_m:?})"
                            )
                        };
                        let probe = format!(
                            r"
@group(1) @binding(7) var<storage, read_write> probe_out: array<vec4<f32>>;

@compute @workgroup_size(1)
fn shape_probe() {{
    var sky: SkyFrame;
    sky.up = vec3<f32>(0.0, 1.0, 0.0);
    sky.lut_camera = sky.up;
    sky.sh = true;
    sky.directional = {directional};
    sky.sharp = 0.0;
    let ns = array<vec3<f32>, {count}>({list});
    for (var i = 0u; i < {count}u; i++) {{
        let shapes = sky_shapes(ns[i], ns[i], sky.up, sky);
        probe_out[i] = vec4<f32>(shapes.n, sky.directional);
    }}
}}
",
                            count = normals.len()
                        );
                        let v = run_probe(
                            &device,
                            &queue,
                            &probe,
                            "shape_probe",
                            Some(&coefficients),
                            normals.len(),
                        );
                        let limit = if forced { 4.0 } else { 2.5 };
                        for (n, value) in normals.iter().zip(&v) {
                            for c in 0..3 {
                                assert!(
                                    value[c].is_finite() && (0.0..=limit).contains(&value[c]),
                                    "radius {radius_m} m, sun {sun}, altitude {altitude_m} m, \
                                     directional {}: shape {value:?} on the normal {n}",
                                    value[3]
                                );
                            }
                        }
                        if !forced && fraction >= 0.06 {
                            let up = v[normals.iter().position(|n| *n == Vec3::Y).unwrap()];
                            assert!(
                                value_is(up, 1.0),
                                "the hemisphere weighting up high: {up:?}"
                            );
                        }
                    }
                }
            }
        }

        fn value_is(v: [f32; 4], x: f32) -> bool {
            (0..3).all(|c| (v[c] - x).abs() < 1.0e-6)
        }

        fn read_sky_sh(
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            source: &wgpu::Buffer,
        ) -> [[f32; 4]; 9] {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sky sh readback"),
                size: source.size(),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(source, 0, &buffer, 0, source.size());
            queue.submit([encoder.finish()]);
            buffer.map_async(wgpu::MapMode::Read, .., |r| r.expect("map"));
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");
            let data = buffer.get_mapped_range(..).expect("mapped");
            bytemuck::pod_read_unaligned(&data[..144])
        }
    }
}
