//! A small hologram of a planet over the finished picture (D104): a globe with marks and lines,
//! drawn with its own brightness whatever the exposure is. It comes in as pixels, points and
//! colours, those of marks and lines too as they show, in sRGB.
//!
//! [`HologramPass`] draws it in one pass at the window's size, after the upscale and before egui:
//! the globe with what is behind it, then the lines, then the marks. It owns the map's texture and
//! one buffer with the points and marks of the frame.

use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};
use glam::{Quat, Vec3};

use crate::timing::GpuTimer;

#[cfg(test)]
mod tests;

/// Built in copy of `assets/shaders/hologram.wgsl`.
pub(crate) const HOLOGRAM_WGSL: &str = include_str!("../../../assets/shaders/hologram.wgsl");

/// The most bytes a map may take on the GPU, beside the buffer as it is at first.
const MAP_MOST_BYTES: usize =
    vx_core::Budgets::GPU_HOLOGRAM_BYTES - FIRST_ENTRIES * size_of::<Entry>();
/// Points and marks the buffer holds at first; it doubles when a frame has more.
const FIRST_ENTRIES: usize = 256;

const LINE_FIRST: u32 = 1;
const LINE_LAST: u32 = 2;
const LINE_DASHED: u32 = 4;

/// The planet's picture: six cube faces of `size` by `size` texels, faces and axes as in the
/// surface map. Colours as they show, in sRGB; the last channel is 255 on land and 0 on water.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HologramMap {
    pub size: u32,
    pub texels: Vec<[u8; 4]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkShape {
    Dot,
    Ring,
    Diamond,
    Square,
}

/// A mark, turned to the eye.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HologramMark {
    /// In radii of the planet from its middle, the planet's axes.
    pub at: Vec3,
    pub color: [f32; 3],
    /// Half its width as a share of the globe's radius.
    pub size: f32,
    pub shape: MarkShape,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HologramLine<'a> {
    /// As [`HologramMark::at`].
    pub points: &'a [Vec3],
    pub color: [f32; 3],
    pub dashed: bool,
}

/// The hologram in a frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HologramView<'a> {
    /// Of the globe, in shares of the picture from its upper left corner.
    pub centre: [f32; 2],
    /// Of the globe, as a share of the picture's height.
    pub radius: f32,
    /// From the planet's axes to x right, y up and z to the eye.
    pub rotation: Quat,
    /// 0 to 1 while it opens and closes.
    pub opacity: f32,
    pub marks: &'a [HologramMark],
    pub lines: &'a [HologramLine<'a>],
}

impl HologramView<'_> {
    /// Where a point shows, in shares of a picture `aspect` times as wide as high, and whether the
    /// globe hides it. The hologram has no perspective.
    pub fn project(&self, at: Vec3, aspect: f32) -> ([f32; 2], bool) {
        let p = self.rotation * at;
        let hidden = p.z < 0.0 && p.truncate().length_squared() < 1.0;
        let shown = [
            self.centre[0] + p.x * self.radius / aspect,
            self.centre[1] - p.y * self.radius,
        ];
        (shown, hidden)
    }
}

/// Matches `Hologram` in `hologram.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct HologramUniform {
    rotation: [f32; 4],
    /// The globe's middle and radius in pixels, and the opacity.
    place: [f32; 4],
    /// The picture's size, a line's width and the distance of the scan lines, in pixels.
    picture: [f32; 4],
}

impl HologramUniform {
    fn new(view: &HologramView, (width, height): (u32, u32)) -> Self {
        let (w, h) = (width as f32, height as f32);
        Self {
            rotation: view.rotation.normalize().to_array(),
            place: [
                view.centre[0] * w,
                view.centre[1] * h,
                view.radius * h,
                view.opacity.clamp(0.0, 1.0),
            ],
            // Whole pixels between the scan lines, or they beat against the picture's rows.
            picture: [w, h, (h / 540.0).max(1.2), (h / 270.0).round().max(3.0)],
        }
    }
}

/// A mark or a point of a line. Matches `Entry` in `hologram.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct Entry {
    at: [f32; 3],
    /// Half the width of a mark; the way along the line up to a point.
    extent: f32,
    color: [f32; 3],
    kind: u32,
}

fn linear(color: [f32; 3]) -> [f32; 3] {
    color.map(|c| {
        let c = c.clamp(0.0, 1.0);
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    })
}

/// Writes the points of the lines and then the marks into `entries`; returns how many points.
fn write_entries(view: &HologramView, entries: &mut Vec<Entry>) -> u32 {
    entries.clear();
    for line in view.lines.iter().filter(|l| l.points.len() > 1) {
        let color = linear(line.color);
        let dashed = if line.dashed { LINE_DASHED } else { 0 };
        let last = line.points.len() - 1;
        let mut along = 0.0;
        for (i, at) in line.points.iter().enumerate() {
            if i > 0 {
                along += at.distance(line.points[i - 1]);
            }
            let first = if i == 0 { LINE_FIRST } else { 0 };
            let end = if i == last { LINE_LAST } else { 0 };
            entries.push(Entry {
                at: at.to_array(),
                extent: along,
                color,
                kind: dashed | first | end,
            });
        }
    }
    let points = entries.len() as u32;
    entries.extend(view.marks.iter().map(|mark| Entry {
        at: mark.at.to_array(),
        extent: mark.size,
        color: linear(mark.color),
        kind: match mark.shape {
            MarkShape::Dot => 0,
            MarkShape::Ring => 1,
            MarkShape::Diamond => 2,
            MarkShape::Square => 3,
        },
    }));
    points
}

struct Pipelines {
    globe: wgpu::RenderPipeline,
    line: wgpu::RenderPipeline,
    mark: wgpu::RenderPipeline,
}

impl Pipelines {
    /// Builds the three inside one validation scope.
    fn new(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        source: &str,
        format: wgpu::TextureFormat,
    ) -> Result<Self, String> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hologram.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
        });
        let build = |label, vertex, fragment| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(vertex),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fragment),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let pipelines = Self {
            globe: build("hologram globe", "vs_globe", "fs_globe"),
            line: build("hologram lines", "vs_line", "fs_line"),
            mark: build("hologram marks", "vs_mark", "fs_mark"),
        };
        match pollster::block_on(scope.pop()) {
            None => Ok(pipelines),
            Some(error) => Err(error.to_string()),
        }
    }
}

pub(crate) struct HologramPass {
    format: wgpu::TextureFormat,
    layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    pipelines: Pipelines,
    sampler: wgpu::Sampler,
    uniform: wgpu::Buffer,
    map: wgpu::Texture,
    entries: wgpu::Buffer,
    group: wgpu::BindGroup,
    /// Kept for its allocation.
    scratch: Vec<Entry>,
}

impl HologramPass {
    /// `format` is the sRGB view format of the window.
    ///
    /// # Panics
    ///
    /// Only if the built in [`HOLOGRAM_WGSL`] fails to compile, which the tests rule out.
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
    ) -> Self {
        use wgpu::ShaderStages as S;
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty,
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hologram"),
            entries: &[
                entry(
                    0,
                    S::VERTEX_FRAGMENT,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(1, S::VERTEX, crate::lighting::read_only_storage()),
                entry(
                    2,
                    S::FRAGMENT,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                ),
                entry(
                    3,
                    S::FRAGMENT,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hologram"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipelines = Pipelines::new(device, &pipeline_layout, HOLOGRAM_WGSL, format)
            .expect("the built in hologram.wgsl compiles");
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("hologram map"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hologram"),
            size: size_of::<HologramUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Until a map comes the globe is all water.
        let water = HologramMap {
            size: 1,
            texels: vec![[24, 60, 92, 0]; 6],
        };
        let map = upload_map(device, queue, &water);
        let entries = entry_buffer(device, FIRST_ENTRIES);
        let group = bind(device, &layout, &uniform, &entries, &map, &sampler);
        Self {
            format,
            layout,
            pipeline_layout,
            pipelines,
            sampler,
            uniform,
            map,
            entries,
            group,
            scratch: Vec::new(),
        }
    }

    /// Compiles new `hologram.wgsl` source and replaces the pipelines when all of them build.
    pub(crate) fn reload(&mut self, device: &wgpu::Device, source: &str) -> Result<(), String> {
        self.pipelines = Pipelines::new(device, &self.pipeline_layout, source, self.format)?;
        Ok(())
    }

    /// Takes the planet's picture. One that is not six square faces, or over
    /// [`MAP_MOST_BYTES`], is refused and logged.
    pub(crate) fn set_map(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        map: &HologramMap,
    ) {
        let texels = 6 * map.size as usize * map.size as usize;
        if texels == 0 || map.texels.len() != texels || texels * 4 > MAP_MOST_BYTES {
            tracing::error!(
                "a hologram map of {} texels a side with {} texels is refused",
                map.size,
                map.texels.len()
            );
            return;
        }
        self.map = upload_map(device, queue, map);
        self.rebind(device);
    }

    /// The map and the buffer of points and marks.
    pub(crate) fn bytes(&self) -> usize {
        let side = self.map.width() as usize;
        6 * 4 * side * side + self.entries.size() as usize
    }

    fn rebind(&mut self, device: &wgpu::Device) {
        self.group = bind(
            device,
            &self.layout,
            &self.uniform,
            &self.entries,
            &self.map,
            &self.sampler,
        );
    }

    /// Draws `view` over `output` of `size` pixels. Nothing is encoded without one, or while it
    /// cannot be seen.
    pub(crate) fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        (output, size): (&wgpu::TextureView, (u32, u32)),
        view: Option<&HologramView>,
        timer: &mut GpuTimer,
    ) {
        let Some(view) = view.filter(|v| v.opacity > 0.0 && v.radius > 0.0) else {
            return;
        };
        profiling::scope!("hologram pass");
        let points = write_entries(view, &mut self.scratch);
        let all = self.scratch.len() as u32;
        let capacity = self.entries.size() as usize / size_of::<Entry>();
        if self.scratch.len() > capacity {
            self.entries = entry_buffer(device, self.scratch.len().next_power_of_two());
            self.rebind(device);
        }
        let uniform = HologramUniform::new(view, size);
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
        if all > 0 {
            queue.write_buffer(&self.entries, 0, bytemuck::cast_slice(&self.scratch));
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("hologram"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: output,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timer.render_writes("hologram"),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(0, &self.group, &[]);
        pass.set_pipeline(&self.pipelines.globe);
        pass.draw(0..6, 0..1);
        if points > 0 {
            pass.set_pipeline(&self.pipelines.line);
            // The last point begins no ribbon.
            pass.draw(0..6, 0..points - 1);
        }
        if all > points {
            pass.set_pipeline(&self.pipelines.mark);
            pass.draw(0..6, points..all);
        }
    }
}

fn entry_buffer(device: &wgpu::Device, entries: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hologram points and marks"),
        size: (entries * size_of::<Entry>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn upload_map(device: &wgpu::Device, queue: &wgpu::Queue, map: &HologramMap) -> wgpu::Texture {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("hologram map"),
        size: wgpu::Extent3d {
            width: map.size,
            height: map.size,
            depth_or_array_layers: 6,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        texture.as_image_copy(),
        bytemuck::cast_slice(&map.texels),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(map.size * 4),
            rows_per_image: Some(map.size),
        },
        texture.size(),
    );
    texture
}

fn bind(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform: &wgpu::Buffer,
    entries: &wgpu::Buffer,
    map: &wgpu::Texture,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    let map = map.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("hologram"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: entries.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&map),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}
