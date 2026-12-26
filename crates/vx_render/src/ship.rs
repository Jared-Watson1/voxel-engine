//! Ships (D76, D77): their meshes in the G-buffer, the lamps, glass and screens after the
//! lighting, and the shadow map fitted to each. Everything comes in as meshes and parameters.
//!
//! [`ShipPass`] owns the uploaded meshes ([`ShipGpu`]) and, per frame, one [`PartEntry`] per range
//! of a visible piece; a draw names its entry by the instance index. In the frame's order:
//! [`ShipPass::encode_shadows`] before the main cull, [`ShipPass::draw_gbuffer`] inside the
//! terrain's pass, [`ShipPass::encode_light`] between the lighting and the bloom. A frame without
//! ships encodes nothing here and runs the lighting pipelines without `SHIPS`.
//!
//! The shadow maps (D85) hold the faces turned to the light, not the back faces the cascades hold:
//! a hull wall is thicker than the lookup's offset, so no sun leaks in along the foot of a wall.

mod panel;
mod pipelines;
#[cfg(test)]
mod tests;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3, Vec4};
use vx_core::ship_mesh::MAX_LIGHT_MAP;
use vx_core::{ShipMesh, ShipVertex};

use crate::timing::GpuTimer;
use crate::{AirView, EguiFrame, FrameInput, FrameTargets, RenderError, SHADOW_FORMAT, ShadowLight};
pub use panel::PANEL_SIZE;
use panel::Panel;
use pipelines::{Layouts, Pipelines, buffer_entry, texture_entry};

/// Built in copy of `assets/shaders/ship.wgsl`.
pub(crate) const SHIP_WGSL: &str = include_str!("../../../assets/shaders/ship.wgsl");

/// Handle of an uploaded ship mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShipHandle(pub u32);

/// Ships drawn in one frame at most; the nearest [`MAX_SHIP_SHADOWS`] cast a shadow.
pub const MAX_SHIPS: usize = 8;
pub const MAX_SHIP_SHADOWS: usize = 2;

/// A ship in a frame.
#[derive(Debug, Clone)]
pub struct ShipDraw {
    pub mesh: ShipHandle,
    /// The ship's origin relative to the camera, metres.
    pub offset_m: Vec3,
    /// Ship axes to body fixed axes.
    pub rotation: Quat,
    /// One per piece of the mesh.
    pub pieces: Vec<PieceDraw>,
    /// Bit per room; the outside is always drawn.
    pub rooms: u64,
    /// 1 lamps on, 0 only the low lights.
    pub lamps: f32,
    /// Illuminance that a light map value of 1 stands for, in the units of `SunLight`, whose 1.0
    /// is the sun above the air, about 128,000 lux. So 300 lux, a lit living room, is 0.0023: a
    /// white wall at a light map value of 1 then has the radiance `0.0023 / pi`. The exposure
    /// treats it like any other light, so by day a lit room is dim beside the sunlit ground.
    pub lamp_scale: f32,
    /// Plants whose foot stands in one of these boxes are not drawn (D91): centre and half size
    /// in ship space.
    pub clear_of_plants: [(Vec3, Vec3); 2],
}

/// A piece's movement from rest in ship space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PieceDraw {
    pub rotation: Quat,
    pub offset_m: Vec3,
    pub visible: bool,
    /// Factor on what its faces glow with, 1 as modelled.
    pub glow: f32,
}

impl Default for PieceDraw {
    fn default() -> Self {
        Self {
            rotation: Quat::IDENTITY,
            offset_m: Vec3::ZERO,
            visible: true,
            glow: 1.0,
        }
    }
}

/// Edge of a ship's shadow map in texels (D85).
const SHADOW_MAP_SIZE: u32 = 2048;
/// Byte distance between two [`ShadowViewEntry`]s, the largest alignment a device may require.
const SHADOW_VIEW_STRIDE: u64 = 256;
/// Timer names of the shadow passes, nearest ship first.
const SHADOW_PASS_NAMES: [&str; MAX_SHIP_SHADOWS] = ["ship shadow 0", "ship shadow 1"];
/// Entries the part buffer holds at first; it doubles.
const INITIAL_PARTS: usize = 256;

/// Matches `struct Part` in `ship.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct PartEntry {
    rows: [[f32; 4]; 3],
    grid: [f32; 4],
    light: [f32; 4],
}

/// Matches `struct ShadowView` in `ship.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct ShadowViewEntry {
    view_proj: [[f32; 4]; 4],
}

/// Matches `struct ShipShadow` in `shadow_sample.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct ShipShadowUniform {
    /// Per map: camera relative metres to its light clip space.
    pub view_proj: [[[f32; 4]; 4]; MAX_SHIP_SHADOWS],
    /// xyz: unit direction towards the light. w: maps in use.
    pub light: [f32; 4],
    /// Width of a texel per map in metres; the rest is 0.
    pub texel_m: [f32; 4],
}

/// Ships of the last frame, counted on the CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ShipStats {
    /// Meshes uploaded.
    pub meshes: u32,
    /// Ships that met the view.
    pub drawn: u32,
    /// Ships that did not.
    pub culled: u32,
    /// Ranges drawn, glass included.
    pub ranges: u32,
}

/// An uploaded [`ShipMesh`].
struct ShipGpu {
    id: u32,
    indices: wgpu::Buffer,
    group: wgpu::BindGroup,
    ranges: Vec<vx_core::ShipRange>,
    /// Middle of each range's box at rest, by which glass sorts.
    middles: Vec<Vec3>,
    centre_m: Vec3,
    radius_m: f32,
    bytes: usize,
}

/// A range to draw: the mesh in [`ShipPass::meshes`], its entry and its indices.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Draw {
    mesh: usize,
    part: u32,
    first: u32,
    count: u32,
}

/// The shadow maps, a 1 x 1 stub until the first ship is uploaded.
struct ShadowMaps {
    array: wgpu::TextureView,
    layers: Vec<wgpu::TextureView>,
}

impl ShadowMaps {
    fn new(device: &wgpu::Device, size: u32) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ship shadow maps"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: MAX_SHIP_SHADOWS as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SHADOW_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        Self {
            array: texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            }),
            layers: (0..MAX_SHIP_SHADOWS as u32)
                .map(|layer| {
                    texture.create_view(&wgpu::TextureViewDescriptor {
                        dimension: Some(wgpu::TextureViewDimension::D2),
                        base_array_layer: layer,
                        array_layer_count: Some(1),
                        ..Default::default()
                    })
                })
                .collect(),
        }
    }

    fn bytes(&self) -> usize {
        let size = self.array.texture().size();
        (size.width * size.height * size.depth_or_array_layers) as usize
            * crate::texel_bytes(SHADOW_FORMAT)
    }
}

/// The meshes, the frame's draws and the passes of the ships.
pub(crate) struct ShipPass {
    layouts: Layouts,
    pipelines: Pipelines,
    light_sampler: wgpu::Sampler,
    meshes: Vec<ShipGpu>,
    next_id: u32,
    parts: wgpu::Buffer,
    /// Group 0; made on the first frame with ships and when the part buffer grows.
    frame_group: Option<wgpu::BindGroup>,
    shadow_uniform: wgpu::Buffer,
    shadow_views: wgpu::Buffer,
    shadow_group: wgpu::BindGroup,
    maps: ShadowMaps,
    /// Changes when the maps are replaced, so the lighting rebuilds its bind group.
    generation: u64,
    panel: Panel,
    /// Group 2 of the light pass per frame parity, with the panel generation it was built for.
    light_groups: Option<(u64, [wgpu::BindGroup; 2])>,
    solid: Vec<Draw>,
    glass: Vec<Draw>,
    casters: Vec<Vec<Draw>>,
    /// Whether the frame draws or shadows any ship.
    active: bool,
    stats: ShipStats,
}

impl ShipPass {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let layouts = Layouts::new(device);
        let pipelines = Pipelines::new(device, &layouts, SHIP_WGSL)
            .expect("the built in ship shader must compile");
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let shadow_views = buffer(
            "ship shadow views",
            MAX_SHIP_SHADOWS as u64 * SHADOW_VIEW_STRIDE,
            wgpu::BufferUsages::UNIFORM,
        );
        let shadow_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ship shadow view"),
            layout: &layouts.shadow_view,
            entries: &[wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &shadow_views,
                    offset: 0,
                    size: wgpu::BufferSize::new(size_of::<ShadowViewEntry>() as u64),
                }),
            }],
        });
        Self {
            light_sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("ship light map"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            meshes: Vec::new(),
            next_id: 0,
            parts: part_buffer(device, INITIAL_PARTS),
            frame_group: None,
            shadow_uniform: buffer(
                "ship shadow uniform",
                size_of::<ShipShadowUniform>() as u64,
                wgpu::BufferUsages::UNIFORM,
            ),
            shadow_views,
            shadow_group,
            maps: ShadowMaps::new(device, 1),
            generation: 0,
            panel: Panel::new(device),
            light_groups: None,
            solid: Vec::new(),
            glass: Vec::new(),
            casters: Vec::new(),
            active: false,
            stats: ShipStats::default(),
            layouts,
            pipelines,
        }
    }

    /// Copies `mesh` to the GPU; the first one also makes the shadow maps.
    pub(crate) fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh: &ShipMesh,
    ) -> Result<ShipHandle, RenderError> {
        profiling::scope!("ship upload");
        check(mesh).map_err(RenderError::ShipMesh)?;
        let filled = |label, contents: &[u8], usage| {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: contents.len() as u64,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&buffer, 0, contents);
            buffer
        };
        let vertices = filled(
            "ship vertices",
            bytemuck::cast_slice(&mesh.vertices),
            wgpu::BufferUsages::STORAGE,
        );
        let indices = filled(
            "ship indices",
            bytemuck::cast_slice(&mesh.indices),
            wgpu::BufferUsages::INDEX,
        );
        let light = &mesh.light;
        let map = |label, format, texels: &[u8]| {
            let size = wgpu::Extent3d {
                width: light.size.0,
                height: light.size.1,
                depth_or_array_layers: 1,
            };
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            queue.write_texture(
                texture.as_image_copy(),
                texels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(light.size.0 * crate::texel_bytes(format) as u32),
                    rows_per_image: None,
                },
                size,
            );
            texture.create_view(&Default::default())
        };
        let rgb = wgpu::TextureFormat::Rgb9e5Ufloat;
        let lamps = map("ship lamp light", rgb, bytemuck::cast_slice(&light.lamps));
        let low = map("ship low light", rgb, bytemuck::cast_slice(&light.low));
        let openness = map(
            "ship openness",
            wgpu::TextureFormat::R8Unorm,
            &light.openness,
        );
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ship mesh"),
            layout: &self.layouts.mesh,
            entries: &[
                buffer_entry(0, &vertices),
                texture_entry(1, &lamps),
                texture_entry(2, &low),
                texture_entry(3, &openness),
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.light_sampler),
                },
            ],
        });
        if self.maps.layers[0].texture().width() < SHADOW_MAP_SIZE {
            self.maps = ShadowMaps::new(device, SHADOW_MAP_SIZE);
            self.generation += 1;
        }
        let id = self.next_id;
        self.next_id += 1;
        self.meshes.push(ShipGpu {
            id,
            indices,
            group,
            ranges: mesh.ranges.clone(),
            middles: mesh.ranges.iter().map(|r| middle(mesh, r)).collect(),
            centre_m: Vec3::from(mesh.centre_m),
            radius_m: mesh.radius_m,
            bytes: mesh.bytes(),
        });
        Ok(ShipHandle(id))
    }

    /// Releases a mesh; its handle is never given out again, so a late draw of it shows nothing.
    pub(crate) fn free(&mut self, handle: ShipHandle) {
        self.meshes.retain(|m| m.id != handle.0);
        // The draws name meshes by place.
        self.clear_draws();
    }

    fn clear_draws(&mut self) {
        self.solid.clear();
        self.glass.clear();
        self.casters.clear();
        self.active = false;
        self.stats = ShipStats {
            meshes: self.meshes.len() as u32,
            ..Default::default()
        };
    }

    pub(crate) fn stats(&self) -> ShipStats {
        self.stats
    }

    /// Whether this frame has ships, so the lighting must run with `SHIPS`.
    pub(crate) fn active(&self) -> bool {
        self.active
    }

    /// Bytes of the meshes, the shadow maps, the instrument texture and the part buffer, against
    /// `Budgets::GPU_SHIP_BYTES`.
    pub(crate) fn bytes(&self) -> usize {
        self.meshes.iter().map(|m| m.bytes).sum::<usize>()
            + self.maps.bytes()
            + self.panel.bytes()
            + self.parts.size() as usize
    }

    pub(crate) fn maps(&self) -> &wgpu::TextureView {
        &self.maps.array
    }

    pub(crate) fn shadow_uniform(&self) -> &wgpu::Buffer {
        &self.shadow_uniform
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    /// Rebuilds the pipelines from new `ship.wgsl` source; on any error the previous ones stay
    /// (engineering rule 9).
    pub(crate) fn reload(&mut self, device: &wgpu::Device, source: &str) -> Result<(), String> {
        self.pipelines = Pipelines::new(device, &self.layouts, source)?;
        Ok(())
    }

    /// Writes the frame's entries and shadow views and lists its draws. `frame_uniform` is the
    /// terrain's, shared.
    pub(crate) fn prepare_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &FrameInput,
        air: &AirView,
        frame_uniform: &wgpu::Buffer,
    ) {
        self.clear_draws();
        if frame.ships.is_empty() || self.meshes.is_empty() {
            return;
        }
        profiling::scope!("ship prepare");
        // Nearest first: the order of the shadow maps, and the front hides what lies behind.
        let mut ships: Vec<(&ShipDraw, usize, Vec3, f32)> = frame
            .ships
            .iter()
            .filter_map(|ship| {
                let mesh = self.meshes.iter().position(|m| m.id == ship.mesh.0)?;
                let centre = ship.offset_m + ship.rotation * self.meshes[mesh].centre_m;
                let distance = (centre.length() - self.meshes[mesh].radius_m).max(0.0);
                Some((ship, mesh, centre, distance))
            })
            .collect();
        ships.sort_by(|a, b| a.3.total_cmp(&b.3));
        ships.truncate(MAX_SHIPS);

        let planes = crate::frustum_planes(frame.view_proj);
        let mut parts: Vec<PartEntry> = Vec::new();
        let mut glass: Vec<(f32, Draw)> = Vec::new();
        let mut shadows = Vec::new();
        for (ship, mesh_index, centre, distance) in ships {
            let mesh = &self.meshes[mesh_index];
            let seen = planes
                .iter()
                .all(|&p| Vec4::from(p).dot(centre.extend(1.0)) >= -mesh.radius_m);
            if seen {
                self.stats.drawn += 1;
            } else {
                self.stats.culled += 1;
            }
            let light = frame
                .ship_light
                .filter(|_| self.casters.len() < MAX_SHIP_SHADOWS);
            if !seen && light.is_none() {
                continue;
            }
            let to_camera =
                Mat4::from_rotation_translation(ship.rotation, ship.offset_m);
            let through_air = through_air(air, frame.planet.centre_m, centre, distance);
            let mut casters = Vec::new();
            for (range, &middle) in mesh.ranges.iter().zip(&mesh.middles) {
                let piece = ship
                    .pieces
                    .get(usize::from(range.piece))
                    .copied()
                    .unwrap_or_default();
                if !piece.visible {
                    continue;
                }
                let in_view = seen
                    && range
                        .room
                        .is_none_or(|r| ship.rooms.checked_shr(r.into()).unwrap_or(0) & 1 == 1);
                let casts = light.is_some() && !range.glass;
                if !in_view && !casts {
                    continue;
                }
                let place =
                    to_camera * Mat4::from_rotation_translation(piece.rotation, piece.offset_m);
                let draw = Draw {
                    mesh: mesh_index,
                    part: parts.len() as u32,
                    first: range.first_index,
                    count: range.index_count,
                };
                let [x, y, z] = range.grid_corner_m;
                parts.push(PartEntry {
                    rows: [0, 1, 2].map(|i| place.row(i).to_array()),
                    grid: [x, y, z, range.voxel_m],
                    light: [piece.glow, ship.lamps, ship.lamp_scale, through_air],
                });
                if casts {
                    casters.push(draw);
                }
                if in_view && range.glass {
                    glass.push((place.transform_point3(middle).length_squared(), draw));
                } else if in_view {
                    self.solid.push(draw);
                }
            }
            if let Some(light) = light {
                shadows.push(ship_shadow(&light, ship.rotation, centre, mesh.radius_m));
                self.casters.push(casters);
            }
        }
        glass.sort_by(|a, b| b.0.total_cmp(&a.0));
        self.glass.extend(glass.into_iter().map(|(_, draw)| draw));
        self.stats.ranges = (self.solid.len() + self.glass.len()) as u32;
        self.active = self.stats.drawn > 0 || !shadows.is_empty();
        if !self.active {
            return;
        }

        let capacity = self.parts.size() as usize / size_of::<PartEntry>();
        if parts.len() > capacity {
            self.parts = part_buffer(device, parts.len().next_power_of_two());
            self.frame_group = None;
        }
        if self.frame_group.is_none() {
            self.frame_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ship frame"),
                layout: &self.layouts.frame,
                entries: &[buffer_entry(0, frame_uniform), buffer_entry(1, &self.parts)],
            }));
        }
        queue.write_buffer(&self.parts, 0, bytemuck::cast_slice(&parts));

        let mut uniform = ShipShadowUniform::zeroed();
        for (i, (view_proj, texel_m)) in shadows.iter().enumerate() {
            uniform.view_proj[i] = view_proj.to_cols_array_2d();
            uniform.texel_m[i] = *texel_m;
            queue.write_buffer(
                &self.shadow_views,
                i as u64 * SHADOW_VIEW_STRIDE,
                bytemuck::bytes_of(&ShadowViewEntry {
                    view_proj: uniform.view_proj[i],
                }),
            );
        }
        let direction = frame.ship_light.map_or(Vec3::Y, |l| l.direction);
        uniform.light = direction.extend(shadows.len() as f32).to_array();
        queue.write_buffer(&self.shadow_uniform, 0, bytemuck::bytes_of(&uniform));
    }

    /// The shadow maps of the nearest ships (D85), timed as `"ship shadow 0"` and `1`.
    pub(crate) fn encode_shadows(&self, encoder: &mut wgpu::CommandEncoder, timer: &mut GpuTimer) {
        for (i, casters) in self.casters.iter().enumerate() {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ship shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.maps.layers[i],
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: timer.render_writes(SHADOW_PASS_NAMES[i]),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(
                2,
                &self.shadow_group,
                &[(i as u64 * SHADOW_VIEW_STRIDE) as u32],
            );
            self.draw(&mut pass, &self.pipelines.shadow, casters);
        }
    }

    /// The solid faces, inside the terrain's G-buffer pass.
    pub(crate) fn draw_gbuffer(&self, pass: &mut wgpu::RenderPass) {
        self.draw(pass, &self.pipelines.gbuffer, &self.solid);
    }

    fn draw(&self, pass: &mut wgpu::RenderPass, pipeline: &wgpu::RenderPipeline, draws: &[Draw]) {
        let (Some(group), false) = (&self.frame_group, draws.is_empty()) else {
            return;
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        let mut bound = None;
        for draw in draws {
            if bound != Some(draw.mesh) {
                let mesh = &self.meshes[draw.mesh];
                pass.set_bind_group(1, &mesh.group, &[]);
                pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
                bound = Some(draw.mesh);
            }
            pass.draw_indexed(
                draw.first..draw.first + draw.count,
                0,
                draw.part..draw.part + 1,
            );
        }
    }

    /// Adds the ships' own light to the lit image, then blends their glass over it, timed as
    /// `"ship light"`. `exposure` is the buffer this frame's lighting read (D41).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_light(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        targets: &FrameTargets,
        exposure: [&wgpu::Buffer; 2],
        sky_sh: &wgpu::Buffer,
        parity: usize,
        timer: &mut GpuTimer,
    ) {
        if self.solid.is_empty() && self.glass.is_empty() {
            return;
        }
        profiling::scope!("ship light");
        let generation = self.panel.generation();
        if self.light_groups.as_ref().is_none_or(|g| g.0 != generation) {
            // On a frame of parity N the lighting reads the exposure frame N - 1 wrote.
            let groups = [1, 0].map(|written| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ship light"),
                    layout: &self.layouts.light,
                    entries: &[
                        buffer_entry(0, exposure[written]),
                        buffer_entry(1, sky_sh),
                        texture_entry(2, self.panel.view()),
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::Sampler(self.panel.sampler()),
                        },
                    ],
                })
            });
            self.light_groups = Some((generation, groups));
        }
        let Some((_, groups)) = &self.light_groups else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ship light"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &targets.hdr,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &targets.depth,
                depth_ops: None,
                stencil_ops: None,
            }),
            timestamp_writes: timer.render_writes("ship light"),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(2, &groups[parity], &[]);
        self.draw(&mut pass, &self.pipelines.light, &self.solid);
        self.draw(&mut pass, &self.pipelines.glass, &self.glass);
    }

    /// Applies the texture changes of the instruments, which arrive once: also on a frame the
    /// surface skips.
    pub(crate) fn update_panel_textures(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ui: &mut EguiFrame,
    ) {
        self.panel.update_textures(device, queue, ui);
    }

    /// Frees what the instruments no longer use, after the frame that drew them last.
    pub(crate) fn free_panel_textures(&mut self, ui: &mut EguiFrame) {
        self.panel.free_textures(ui);
    }

    /// Draws the instruments into their texture (D90), timed as `"ship panel"`. Returns the
    /// command buffers of egui's callbacks, to submit before the frame's.
    pub(crate) fn encode_panel(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ui: &EguiFrame,
        timer: &mut GpuTimer,
    ) -> Vec<wgpu::CommandBuffer> {
        self.panel.encode(
            device,
            queue,
            encoder,
            ui,
            (&self.pipelines.halve, &self.layouts.halve),
            timer,
        )
    }
}

fn part_buffer(device: &wgpu::Device, entries: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ship parts"),
        size: (entries * size_of::<PartEntry>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// What the GPU could not draw in `mesh`.
fn check(mesh: &ShipMesh) -> Result<(), String> {
    let (w, h) = mesh.light.size;
    if w == 0 || h == 0 || w > MAX_LIGHT_MAP.0 || h > MAX_LIGHT_MAP.1 {
        return Err(format!("a light map of {w} x {h} texels"));
    }
    let texels = w as usize * h as usize;
    let light = &mesh.light;
    if [light.lamps.len(), light.low.len(), light.openness.len()] != [texels; 3] {
        return Err(format!("light map layers that are not {texels} texels each"));
    }
    if mesh.indices.is_empty() || mesh.ranges.is_empty() {
        return Err("no faces".into());
    }
    if mesh
        .indices
        .iter()
        .any(|&i| i as usize >= mesh.vertices.len())
    {
        return Err("an index past the vertices".into());
    }
    for (n, r) in mesh.ranges.iter().enumerate() {
        let end = r.first_index as usize + r.index_count as usize;
        if end > mesh.indices.len() || !r.index_count.is_multiple_of(3) {
            return Err(format!("range {n} is not whole triangles of the indices"));
        }
        if r.piece >= mesh.pieces || r.voxel_m <= 0.0 {
            return Err(format!("range {n} names piece {} of {}", r.piece, mesh.pieces));
        }
    }
    Ok(())
}

/// Middle of the box about a range's vertices.
fn middle(mesh: &ShipMesh, range: &vx_core::ShipRange) -> Vec3 {
    let first = range.first_index as usize;
    let (mut min, mut max) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    for &i in &mesh.indices[first..first + range.index_count as usize] {
        let ShipVertex { position_m, .. } = mesh.vertices[i as usize];
        min = min.min(position_m.into());
        max = max.max(position_m.into());
    }
    0.5 * (min + max)
}

/// The light clip space of a ship's shadow map and its texel's width: orthographic about the
/// sphere, depth 0 on the light's side to 1 far. The map is laid out along the ship's own axes, so
/// the edges of a shadow stand still while the camera moves.
fn ship_shadow(light: &ShadowLight, rotation: Quat, centre: Vec3, radius_m: f32) -> (Mat4, f32) {
    let texels = SHADOW_MAP_SIZE as f32;
    // Two texels of border for the filter.
    let radius = radius_m.max(0.1) * texels / (texels - 4.0);
    let w = light.direction.normalize();
    let ahead = rotation * Vec3::Z;
    let along = if ahead.dot(w).abs() < 0.9 {
        ahead
    } else {
        rotation * Vec3::X
    };
    let u = along.cross(w).normalize();
    let v = w.cross(u);
    let row = |axis: Vec3, scale: f32, middle: f32| {
        (axis * scale).extend(middle - scale * axis.dot(centre))
    };
    let rows = Mat4::from_cols(
        row(u, 1.0 / radius, 0.0),
        row(v, 1.0 / radius, 0.0),
        row(w, -0.5 / radius, 0.5),
        Vec4::W,
    );
    (rows.transpose(), 2.0 * radius / texels)
}

/// Share of a ship's own light that comes through the haze and the valley fog (D60) over
/// `distance` metres towards `centre`: `fog_depth` of `air.wgsl` for a straight ray.
fn through_air(air: &AirView, planet: Vec3, centre: Vec3, distance: f32) -> f32 {
    let up = -planet.normalize_or_zero();
    let inv_height = 1.0 / air.fog_height_m;
    let a = air.camera_above_fog_m.max(0.0) * inv_height;
    let b = (air.camera_above_fog_m + f64::from(centre.dot(up))).max(0.0) * inv_height;
    let mean = if (b - a).abs() < 1.0e-3 {
        (-a).exp()
    } else {
        ((-a).exp() - (-b).exp()) / (b - a)
    };
    (-f64::from(distance) * (air.fog_per_m * mean + air.haze_per_m)).exp() as f32
}
