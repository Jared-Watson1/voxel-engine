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

mod mesh;
mod panel;
mod pipelines;
mod reach;
mod shadow;
#[cfg(test)]
mod tests;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3, Vec4};

use crate::timing::GpuTimer;
use crate::{AirView, EguiFrame, FrameInput, FrameTargets};
pub use mesh::CheckedShip;
use mesh::ShipGpu;
pub(crate) use mesh::box_rows;
pub use panel::PANEL_SIZE;
use panel::Panel;
use pipelines::{Layouts, Pipelines, buffer_entry, texture_entry};
use reach::Sight;
pub(crate) use shadow::ShipShadowUniform;
use shadow::{Cast, SHADOW_MAP_SIZE, ShadowMaps};

/// Built in copy of `assets/shaders/ship.wgsl`.
pub(crate) const SHIP_WGSL: &str = include_str!("../../../assets/shaders/ship.wgsl");

/// Handle of an uploaded ship mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShipHandle(pub u32);

/// Ships whose rooms keep the water and the air out in one frame, the nearest: the inside of any
/// further one is lit as its outside is. Every ship draws. Plants likewise stand clear of the
/// nearest two boxes for each of these; those in a further ship show until it comes nearer.
pub const MAX_SHIPS: usize = 8;
/// Ships that cast a shadow in one frame, the nearest whose shadow can show.
pub const MAX_SHIP_SHADOWS: usize = 2;

/// What the ships take on the GPU with meshes of `mesh_bytes` and `ranges` ranges in all of them:
/// with the shadow maps, the instrument texture and the part buffer, as [`Budgets::GPU_SHIP_BYTES`]
/// counts them.
///
/// [`Budgets::GPU_SHIP_BYTES`]: vx_core::Budgets::GPU_SHIP_BYTES
pub fn ship_gpu_bytes(mesh_bytes: usize, ranges: usize) -> usize {
    let side = (SHADOW_MAP_SIZE, SHADOW_MAP_SIZE);
    let entries = ranges.next_power_of_two().max(INITIAL_PARTS);
    mesh_bytes
        + MAX_SHIP_SHADOWS * crate::target_bytes(side, crate::SHADOW_FORMAT)
        + panel::most_bytes()
        + entries * size_of::<PartEntry>()
}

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
    /// The water about the ship, see [`WaterOver`].
    level: [f32; 4],
    absorption: [f32; 4],
}

/// The level of the sea or the lake about a ship.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct WaterOver {
    /// Height of a camera relative `p` over the level: `plane.xyz . p + plane.w`.
    pub plane: Vec4,
    /// Absorption per metre and channel.
    pub absorption_per_m: Vec3,
}

impl WaterOver {
    /// No water: everything lies far over it.
    const NONE: Self = Self {
        plane: Vec4::new(0.0, 0.0, 0.0, 1.0e9),
        absorption_per_m: Vec3::ZERO,
    };
}

/// Matches `struct ShadowView` in `ship.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct ShadowViewEntry {
    view_proj: [[f32; 4]; 4],
}

/// Ships of the last frame, counted on the CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ShipStats {
    /// Meshes uploaded.
    pub meshes: u32,
    /// Ships that met the view.
    pub drawn: u32,
    /// Of those the ones too small for more than their solid outside.
    pub plain: u32,
    /// Ships that did not.
    pub culled: u32,
    /// Ranges drawn, glass included.
    pub ranges: u32,
    /// Shadow maps in use.
    pub shadows: u32,
    /// Of those the ones drawn anew.
    pub shadows_drawn: u32,
}

/// A range to draw: the mesh in [`ShipPass::meshes`], its entry and its indices.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Draw {
    mesh: usize,
    part: u32,
    first: u32,
    count: u32,
}

/// What a ship throws a shadow with.
struct Casters {
    draws: Vec<Draw>,
    /// The map holds something else so far.
    is_new: bool,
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
    /// Those of `solid` that get the ships' own light: all but the ones of plain ships.
    lit: Vec<Draw>,
    /// Those of `solid` that hold a screen.
    screens: Vec<Draw>,
    /// The panes, the farthest first, each with whether it is the side towards a room.
    glass: Vec<(bool, Draw)>,
    casters: Vec<Casters>,
    /// What each shadow map holds.
    cast: [Option<Cast>; MAX_SHIP_SHADOWS],
    /// Whether the frame draws any ship that is not plain, or shadows one.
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
            lit: Vec::new(),
            screens: Vec::new(),
            glass: Vec::new(),
            casters: Vec::new(),
            cast: [None, None],
            active: false,
            stats: ShipStats::default(),
            layouts,
            pipelines,
        }
    }

    /// Makes room for a mesh on the GPU; [`ShipPass::fill`] copies it. The first one also makes the
    /// shadow maps and the instrument texture, so that no frame has to.
    pub(crate) fn begin_upload(&mut self, device: &wgpu::Device, ship: &CheckedShip) -> ShipHandle {
        profiling::scope!("ship upload begin");
        let id = self.next_id;
        let uploaded = ShipGpu::new(device, ship, id, (&self.layouts, &self.light_sampler));
        self.next_id += 1;
        self.meshes.push(uploaded);
        if self.maps.layers[0].texture().width() < SHADOW_MAP_SIZE {
            self.maps = ShadowMaps::new(device, SHADOW_MAP_SIZE);
            self.cast = [None, None];
            self.generation += 1;
        }
        self.panel.prepare(device);
        ShipHandle(id)
    }

    /// Copies up to `most_bytes` more of the mesh that `handle` was begun with. True once it is
    /// whole; until then it is not drawn.
    pub(crate) fn fill(
        &mut self,
        queue: &wgpu::Queue,
        handle: ShipHandle,
        ship: &CheckedShip,
        most_bytes: usize,
    ) -> bool {
        profiling::scope!("ship upload");
        let gpu = self.meshes.iter_mut().find(|m| m.id == handle.0);
        gpu.is_none_or(|gpu| gpu.fill(queue, ship.mesh(), most_bytes))
    }

    /// Releases a mesh; its handle is never given out again, so a late draw of it shows nothing.
    pub(crate) fn free(&mut self, handle: ShipHandle) {
        self.meshes.retain(|m| m.id != handle.0);
        // The draws name meshes by place.
        self.clear_draws();
    }

    fn clear_draws(&mut self) {
        self.solid.clear();
        self.lit.clear();
        self.screens.clear();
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

    /// Whether this frame has ships with rooms or shadows, so the lighting must run with `SHIPS`.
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
        self.cast = [None, None];
        Ok(())
    }

    /// Writes the frame's entries and shadow views and lists its draws. `frame_uniform` is the
    /// terrain's, shared; `water_over` gives the water at a camera relative position.
    pub(crate) fn prepare_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &FrameInput,
        air: &AirView,
        frame_uniform: &wgpu::Buffer,
        water_over: impl Fn(Vec3) -> Option<WaterOver>,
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
                let is_it = |m: &ShipGpu| m.id == ship.mesh.0 && m.is_whole();
                let mesh = self.meshes.iter().position(is_it)?;
                let centre = ship.offset_m + ship.rotation * self.meshes[mesh].centre_m;
                let distance = (centre.length() - self.meshes[mesh].radius_m).max(0.0);
                Some((ship, mesh, centre, distance))
            })
            .collect();
        ships.sort_by(|a, b| a.3.total_cmp(&b.3));

        let sight = Sight {
            planes: crate::frustum_planes(frame.view_proj),
            planet: frame.planet,
        };
        let mut uniform = ShipShadowUniform::zeroed();
        let mut parts: Vec<PartEntry> = Vec::new();
        let mut glass: Vec<(f32, bool, Draw)> = Vec::new();
        let mut shadows = Vec::new();
        let mut with_rooms = 0;
        for (ship, mesh_index, centre, distance) in ships {
            let mesh = &self.meshes[mesh_index];
            let seen = sight.sees(centre, mesh.radius_m);
            let aboard = mesh.aboard(ship.rotation.inverse() * -ship.offset_m);
            let plain = Sight::is_plain(distance, mesh.radius_m);
            let detail = Sight::detail(distance, mesh.radius_m);
            // The lighting looks at the rooms of each at every pixel.
            if !plain && with_rooms < MAX_SHIPS {
                uniform.set_rooms(with_rooms, mesh.rooms_view(ship), aboard);
                with_rooms += 1;
            }
            if seen {
                self.stats.drawn += 1;
                self.stats.plain += u32::from(plain);
            } else {
                self.stats.culled += 1;
            }
            let light = frame
                .ship_light
                .filter(|_| self.casters.len() < MAX_SHIP_SHADOWS);
            let light = light
                .map(|light| (light, sight.shadow(centre, mesh.radius_m, light.direction)))
                .filter(|(_, strength)| *strength > 0.0);
            if !seen && light.is_none() {
                continue;
            }
            let to_camera = Mat4::from_rotation_translation(ship.rotation, ship.offset_m);
            // Nothing of the air and the water about the ship is between its rooms and their panes.
            let outside = through_air(air, frame.planet.centre_m, centre, distance);
            let through_air = outside + (1.0 - outside) * aboard;
            let mut water = water_over(centre).unwrap_or(WaterOver::NONE);
            water.absorption_per_m *= 1.0 - aboard;
            let mut draws = Vec::new();
            for (i, (range, &middle)) in mesh.ranges.iter().zip(&mesh.middles).enumerate() {
                let piece = ship
                    .pieces
                    .get(usize::from(range.piece))
                    .copied()
                    .unwrap_or_default();
                if !piece.visible {
                    continue;
                }
                let in_view = seen
                    && !(plain && (range.glass || range.room.is_some()))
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
                // From a room its own panes are in front of everything, so their outsides, the
                // ends of the steps of a slanted window, would only shade the view a second time.
                let shows = if range.glass && range.room.is_none() {
                    outside * (1.0 - aboard)
                } else {
                    through_air
                };
                parts.push(PartEntry {
                    rows: [0, 1, 2].map(|i| place.row(i).to_array()),
                    grid: [x, y, z, range.voxel_m],
                    light: [
                        piece.glow,
                        ship.lamps,
                        ship.lamp_scale * detail,
                        shows * detail,
                    ],
                    level: water.plane.to_array(),
                    absorption: water.absorption_per_m.extend(0.0).to_array(),
                });
                if casts {
                    draws.push(draw);
                }
                if in_view && range.glass {
                    let distance = place.transform_point3(middle).length_squared();
                    glass.push((distance, range.room.is_some(), draw));
                } else if in_view {
                    self.solid.push(draw);
                    if !plain {
                        self.lit.push(draw);
                    }
                    if mesh.screens[i] && !plain {
                        self.screens.push(draw);
                    }
                }
            }
            if let Some((light, strength)) = light {
                let held = &mut self.cast[self.casters.len()];
                let now = Cast::new(mesh.id, ship, light.direction);
                let is_new = !held
                    .as_ref()
                    .is_some_and(|held| held.serves(&now, mesh.radius_m));
                if is_new {
                    *held = Some(now);
                }
                // The map is read with the light it was drawn with.
                let towards = held
                    .as_ref()
                    .map_or(light.direction, |held| held.light(ship));
                let (view_proj, texel_m) =
                    shadow::ship_shadow(towards, ship.rotation, centre, mesh.radius_m);
                shadows.push((view_proj, texel_m, strength));
                self.casters.push(Casters { draws, is_new });
            }
        }
        glass.sort_by(|a, b| b.0.total_cmp(&a.0));
        self.glass
            .extend(glass.into_iter().map(|(_, inside, draw)| (inside, draw)));
        self.stats.ranges = (self.solid.len() + self.glass.len()) as u32;
        self.stats.shadows = shadows.len() as u32;
        self.stats.shadows_drawn = self.casters.iter().filter(|c| c.is_new).count() as u32;
        self.active = self.stats.drawn > self.stats.plain || !shadows.is_empty();
        if parts.is_empty() {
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

        for (i, (view_proj, texel_m, strength)) in shadows.iter().enumerate() {
            uniform.view_proj[i] = view_proj.to_cols_array_2d();
            uniform.texel_m[i] = *texel_m;
            uniform.strength[i] = *strength;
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

    /// The shadow maps of the nearest ships (D85), timed as `"ship shadow 0"` and `1`. A map whose
    /// ship lies in the light as it did, with every piece in its place, stays as it is.
    pub(crate) fn encode_shadows(&self, encoder: &mut wgpu::CommandEncoder, timer: &mut GpuTimer) {
        for (i, casters) in self.casters.iter().enumerate().filter(|(_, c)| c.is_new) {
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
            self.draw(&mut pass, &self.pipelines.shadow, &casters.draws);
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
        if self.lit.is_empty() && self.glass.is_empty() {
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
        self.draw(&mut pass, &self.pipelines.light, &self.lit);
        for &(inside, draw) in &self.glass {
            if inside {
                for pipeline in &self.pipelines.pane {
                    self.draw(&mut pass, pipeline, &[draw]);
                }
            } else {
                self.draw(&mut pass, &self.pipelines.glass, &[draw]);
            }
        }
        self.draw(&mut pass, &self.pipelines.mark, &self.screens);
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
