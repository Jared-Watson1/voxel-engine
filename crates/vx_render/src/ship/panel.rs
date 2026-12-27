//! The instrument texture (D90): egui's output drawn into a texture with mips that the screens of
//! the ships show.

use crate::EguiFrame;
use crate::timing::GpuTimer;

use super::pipelines::texture_entry;

/// Size of the instrument texture in texels.
pub const PANEL_SIZE: (u32, u32) = (2048, 1024);
/// Mips of it, down to one texel.
const PANEL_LEVELS: u32 = PANEL_SIZE.0.ilog2() + 1;
/// egui blends in sRGB space, so it draws through a view that leaves its colours as they are;
/// everything else reads them through [`PANEL_VIEW_FORMAT`].
const PANEL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
pub(super) const PANEL_VIEW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// What the first ship or the first instruments make.
struct Drawn {
    egui: egui_wgpu::Renderer,
    target: wgpu::TextureView,
    /// Every level on its own, through the sRGB view.
    levels: Vec<wgpu::TextureView>,
}

pub(super) struct Panel {
    /// The whole texture, a black texel until there are instruments.
    view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    drawn: Option<Drawn>,
}

fn texture(device: &wgpu::Device, (width, height): (u32, u32), levels: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ship panel"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: PANEL_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[PANEL_VIEW_FORMAT],
    })
}

fn srgb_view(texture: &wgpu::Texture, level: Option<u32>) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        format: Some(PANEL_VIEW_FORMAT),
        base_mip_level: level.unwrap_or(0),
        mip_level_count: level.map(|_| 1),
        ..Default::default()
    })
}

fn mips_bytes(size: (u32, u32), levels: u32) -> usize {
    let level = |l: u32| ((size.0 >> l).max(1), (size.1 >> l).max(1));
    (0..levels)
        .map(|l| crate::target_bytes(level(l), PANEL_FORMAT))
        .sum()
}

/// Of the texture once there are instruments to draw.
pub(super) fn most_bytes() -> usize {
    mips_bytes(PANEL_SIZE, PANEL_LEVELS)
}

impl Panel {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        Self {
            view: srgb_view(&texture(device, (1, 1), 1), None),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("ship panel"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            }),
            drawn: None,
        }
    }

    pub(super) fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    pub(super) fn sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }

    /// Changes when the view is replaced: once, by [`Panel::prepare`].
    pub(super) fn generation(&self) -> u64 {
        u64::from(self.drawn.is_some())
    }

    pub(super) fn bytes(&self) -> usize {
        let t = self.view.texture();
        mips_bytes((t.width(), t.height()), t.mip_level_count())
    }

    /// Makes the texture and its renderer, which the first instruments would otherwise wait for.
    pub(super) fn prepare(&mut self, device: &wgpu::Device) {
        self.drawn(device);
    }

    fn drawn(&mut self, device: &wgpu::Device) -> &mut Drawn {
        self.drawn.get_or_insert_with(|| {
            let texture = texture(device, PANEL_SIZE, PANEL_LEVELS);
            self.view = srgb_view(&texture, None);
            Drawn {
                egui: egui_wgpu::Renderer::new(
                    device,
                    PANEL_FORMAT,
                    egui_wgpu::RendererOptions::default(),
                ),
                target: texture.create_view(&wgpu::TextureViewDescriptor {
                    mip_level_count: Some(1),
                    ..Default::default()
                }),
                levels: (0..PANEL_LEVELS)
                    .map(|l| srgb_view(&texture, Some(l)))
                    .collect(),
            }
        })
    }

    pub(super) fn update_textures(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ui: &mut EguiFrame,
    ) {
        let drawn = self.drawn(device);
        for (id, deltas) in ui.textures_delta.set.drain() {
            for delta in &deltas {
                drawn.egui.update_texture(device, queue, id, delta);
            }
        }
    }

    pub(super) fn free_textures(&mut self, ui: &mut EguiFrame) {
        if let Some(drawn) = &mut self.drawn {
            for id in ui.textures_delta.free.drain() {
                drawn.egui.free_texture(&id);
            }
        }
    }

    /// Draws `ui` and the mips with the pipeline and layout `halve`.
    pub(super) fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ui: &EguiFrame,
        halve: (&wgpu::RenderPipeline, &wgpu::BindGroupLayout),
        timer: &mut GpuTimer,
    ) -> Vec<wgpu::CommandBuffer> {
        profiling::scope!("ship panel");
        let sampler = self.sampler.clone();
        let drawn = self.drawn(device);
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [PANEL_SIZE.0, PANEL_SIZE.1],
            pixels_per_point: ui.pixels_per_point,
        };
        let commands = drawn
            .egui
            .update_buffers(device, queue, encoder, ui.primitives, &screen);
        {
            let mut pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("ship panel"),
                    color_attachments: &[into_view(&drawn.target)],
                    timestamp_writes: timer.render_writes("ship panel"),
                    ..Default::default()
                })
                .forget_lifetime();
            drawn.egui.render(&mut pass, ui.primitives, &screen);
        }
        for pair in drawn.levels.windows(2) {
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ship panel mip"),
                layout: halve.1,
                entries: &[
                    texture_entry(2, &pair[0]),
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                ],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ship panel mip"),
                color_attachments: &[into_view(&pair[1])],
                ..Default::default()
            });
            pass.set_pipeline(halve.0);
            pass.set_bind_group(2, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        commands
    }
}

/// All of `view`, black at first.
fn into_view(view: &wgpu::TextureView) -> Option<wgpu::RenderPassColorAttachment<'_>> {
    Some(wgpu::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: wgpu::Operations {
            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
            store: wgpu::StoreOp::Store,
        },
    })
}
