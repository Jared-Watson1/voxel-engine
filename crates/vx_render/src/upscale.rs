//! The render scale's upscale (M4.7): below a render scale of 1 the scene passes render at the
//! scene size and the tonemap writes an sRGB target of that size, which this pass samples
//! bilinearly, with an optional contrast adaptive sharpen, into the window's view. At a scale of
//! 1 the tonemap writes the window directly and this pass holds no target. egui draws after it
//! at the window's size, and the capture copies the window, so a screenshot is what the player
//! sees.

use bytemuck::{Pod, Zeroable};

use crate::post::{fullscreen_pipeline, uniform_entry};
use crate::timing::GpuTimer;

/// Built in copy of `assets/shaders/upscale.wgsl`.
pub(crate) const UPSCALE_WGSL: &str = include_str!("../../../assets/shaders/upscale.wgsl");

/// Matches `Upscale` in `upscale.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct UpscaleUniform {
    /// xy: one source texel in uv. z: sharpness. w: reserved.
    params: [f32; 4],
    /// xy: the target size in pixels. zw: reserved.
    output: [f32; 4],
}

struct SceneTarget {
    #[cfg_attr(not(test), allow(dead_code))]
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    group: wgpu::BindGroup,
    size: (u32, u32),
}

/// The scene sized sRGB target the tonemap writes below a render scale of 1, and the pass that
/// upscales it into the window.
pub(crate) struct UpscalePass {
    layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    uniform: wgpu::Buffer,
    format: wgpu::TextureFormat,
    target: Option<SceneTarget>,
}

impl UpscalePass {
    /// `format` is the sRGB view format of the window, which the tonemap and this pass write.
    ///
    /// # Panics
    ///
    /// Only if the built in [`UPSCALE_WGSL`] fails to compile, which is an invariant of the
    /// build: the source is embedded with `include_str!`, `the_shader_validates_under_naga`
    /// validates it and `a_half_scale_scene_fills_the_window` builds the pipeline on a device. Like the
    /// other passes' built in shaders, a hot reload that fails keeps the previous pipeline
    /// instead ([`UpscalePass::reload`]).
    pub(crate) fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("upscale"),
            entries: &[
                uniform_entry(0),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("upscale"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = fullscreen_pipeline(
            device,
            &pipeline_layout,
            "upscale.wgsl",
            UPSCALE_WGSL,
            format,
        )
        .expect("the built in upscale.wgsl compiles");
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("upscale"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("upscale"),
            size: std::mem::size_of::<UpscaleUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            layout,
            pipeline_layout,
            pipeline,
            sampler,
            uniform,
            format,
            target: None,
        }
    }

    /// Compiles new `upscale.wgsl` source and replaces the pipeline when it builds.
    pub(crate) fn reload(&mut self, device: &wgpu::Device, source: &str) -> Result<(), String> {
        self.pipeline = fullscreen_pipeline(
            device,
            &self.pipeline_layout,
            "upscale.wgsl",
            source,
            self.format,
        )?;
        Ok(())
    }

    /// The target the tonemap writes for a scene of `size`, created on first use and when the
    /// size changes.
    pub(crate) fn scene_view(
        &mut self,
        device: &wgpu::Device,
        size: (u32, u32),
    ) -> &wgpu::TextureView {
        self.target.take_if(|t| t.size != size);
        let target = self.target.get_or_insert_with(|| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("scaled scene"),
                size: wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("upscale"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            SceneTarget {
                texture,
                view,
                group,
                size,
            }
        });
        &target.view
    }

    /// Drops the scene target (a render scale of 1 needs none).
    pub(crate) fn release(&mut self) {
        self.target = None;
    }

    /// Nominal bytes of the scene target, 0 without one.
    pub(crate) fn bytes(&self) -> usize {
        self.target
            .as_ref()
            .map_or(0, |t| crate::target_bytes(t.size, self.format))
    }

    /// Upscales the scene target into `output` of `output_size` pixels. Encodes nothing without
    /// a scene target.
    pub(crate) fn encode(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        output: &wgpu::TextureView,
        output_size: (u32, u32),
        sharpness: f32,
        timer: &mut GpuTimer,
    ) {
        profiling::scope!("upscale pass");
        let Some(target) = &self.target else {
            return;
        };
        let uniform = UpscaleUniform {
            params: [
                1.0 / target.size.0 as f32,
                1.0 / target.size.1 as f32,
                sharpness.clamp(0.0, 1.0),
                0.0,
            ],
            output: [output_size.0 as f32, output_size.1 as f32, 0.0, 0.0],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("upscale"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: output,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timer.render_writes("upscale"),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &target.group, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atmosphere::tests::{headless_device, wgsl_struct_layout};

    #[test]
    fn upscale_uniform_matches_the_wgsl() {
        let (size, offsets) = wgsl_struct_layout(UPSCALE_WGSL, "Upscale");
        assert_eq!(size as usize, std::mem::size_of::<UpscaleUniform>());
        assert_eq!(offsets, vec![0, 16]);
    }

    fn rgba8(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture) -> Vec<u8> {
        let (w, h) = (texture.width(), texture.height());
        let bytes_per_row = (w * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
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
                    rows_per_image: None,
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

    /// A half sized scene of a left dark and a right bright half upscales into a window whose
    /// halves keep their values away from the edge, with the edge in between, for plain
    /// bilinear and for the strongest sharpening.
    #[test]
    fn a_half_scale_scene_fills_the_window() {
        let Some((device, queue)) = headless_device(wgpu::Features::TIMESTAMP_QUERY) else {
            eprintln!("no GPU adapter available, skipping a_half_scale_scene_fills_the_window");
            return;
        };
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let (sw, sh) = (32u32, 16u32);
        let (ww, wh) = (64u32, 32u32);
        for sharpness in [0.0, 1.0] {
            let mut pass = UpscalePass::new(&device, format);
            let mut timer = GpuTimer::new(&device, &queue);
            pass.scene_view(&device, (sw, sh));
            let texture = &pass.target.as_ref().expect("target").texture;
            // Left half black, right half white.
            let texels: Vec<u8> = (0..sh)
                .flat_map(|_| (0..sw).flat_map(|x| [if x < sw / 2 { 0u8 } else { 255 }; 4]))
                .collect();
            queue.write_texture(
                texture.as_image_copy(),
                &texels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(sw * 4),
                    rows_per_image: None,
                },
                texture.size(),
            );
            let window = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("window"),
                size: wgpu::Extent3d {
                    width: ww,
                    height: wh,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = window.create_view(&Default::default());
            let mut encoder = device.create_command_encoder(&Default::default());
            timer.begin_frame(&device);
            pass.encode(&queue, &mut encoder, &view, (ww, wh), sharpness, &mut timer);
            timer.end_frame(&mut encoder);
            queue.submit([encoder.finish()]);
            timer.after_submit();
            let rgba = rgba8(&device, &queue, &window);
            let px = |x: u32, y: u32| rgba[((y * ww + x) * 4) as usize];
            assert_eq!(px(2, wh / 2), 0, "dark half at sharpness {sharpness}");
            assert_eq!(
                px(ww - 3, wh / 2),
                255,
                "bright half at sharpness {sharpness}"
            );
            let edge = px(ww / 2, wh / 2);
            assert!(edge > 0 && edge < 255, "the edge blends: {edge}");
            assert_eq!(pass.bytes(), (sw * sh * 4) as usize);
            pass.release();
            assert_eq!(pass.bytes(), 0);
        }
    }

    #[test]
    fn the_shader_validates_under_naga() {
        let module = wgpu::naga::front::wgsl::parse_str(UPSCALE_WGSL).expect("parses");
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validates");
    }
}
