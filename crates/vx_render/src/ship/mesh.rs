//! A ship's mesh on the GPU and what makes one unfit for it.

use glam::Vec3;
use vx_core::ship_mesh::MAX_LIGHT_MAP;
use vx_core::{FaceKind, ShipMesh};

use super::ShipDraw;
use super::pipelines::{Layouts, buffer_entry, texture_entry};

/// An uploaded [`ShipMesh`].
pub(super) struct ShipGpu {
    pub id: u32,
    pub indices: wgpu::Buffer,
    pub group: wgpu::BindGroup,
    pub ranges: Vec<vx_core::ShipRange>,
    /// Middle of each range's box at rest, by which glass sorts.
    pub middles: Vec<Vec3>,
    /// The box about each room at rest.
    pub rooms: Vec<(Vec3, Vec3)>,
    /// Whether each range holds a screen.
    pub screens: Vec<bool>,
    pub centre_m: Vec3,
    pub radius_m: f32,
    pub bytes: usize,
}

impl ShipGpu {
    /// Copies `mesh` to the GPU as mesh `id`, or says what is wrong with it.
    pub(super) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh: &ShipMesh,
        id: u32,
        (layouts, sampler): (&Layouts, &wgpu::Sampler),
    ) -> Result<Self, String> {
        let (boxes, screens) = check(mesh)?;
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
            layout: &layouts.mesh,
            entries: &[
                buffer_entry(0, &vertices),
                texture_entry(1, &lamps),
                texture_entry(2, &low),
                texture_entry(3, &openness),
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });
        Ok(Self {
            id,
            indices,
            group,
            ranges: mesh.ranges.clone(),
            middles: boxes.iter().map(|(min, max)| 0.5 * (min + max)).collect(),
            rooms: rooms(mesh, &boxes),
            screens,
            centre_m: Vec3::from(mesh.centre_m),
            radius_m: mesh.radius_m,
            bytes: mesh.bytes(),
        })
    }
}

/// Way out of a room, within its wall, over which the camera counts as leaving it.
const WAY_OUT_M: f32 = 0.25;

impl ShipGpu {
    /// Share of the camera, at `eye` in ship space, that is in a room: 1 in one, 0 outside.
    pub(super) fn aboard(&self, eye: Vec3) -> f32 {
        let out = |&(min, max): &(Vec3, Vec3)| (min - eye).max(eye - max).max_element();
        let nearest = self.rooms.iter().map(out).fold(f32::INFINITY, f32::min);
        (1.0 - nearest / WAY_OUT_M).clamp(0.0, 1.0)
    }

    /// Rows that take a camera relative position into the box about all rooms of the ship placed
    /// by `draw`, -1 to 1 along each of its axes; without rooms everything is outside.
    pub(super) fn rooms_view(&self, draw: &ShipDraw) -> [[f32; 4]; 3] {
        let mut boxes = self.rooms.iter().copied();
        let Some(first) = boxes.next() else {
            return [[0.0, 0.0, 0.0, 1.0e9]; 3];
        };
        let (min, max) = boxes.fold(first, |a, b| (a.0.min(b.0), a.1.max(b.1)));
        box_rows(draw, 0.5 * (min + max), 0.5 * (max - min))
    }
}

/// Rows that take a camera relative position into the box of `centre` and half size `half` in the
/// space of the ship placed by `draw`, -1 to 1 along each of its axes.
pub(crate) fn box_rows(draw: &ShipDraw, centre: Vec3, half: Vec3) -> [[f32; 4]; 3] {
    let middle = draw.offset_m + draw.rotation * centre;
    [(Vec3::X, half.x), (Vec3::Y, half.y), (Vec3::Z, half.z)].map(|(axis, half)| {
        let axis = draw.rotation * axis / half.max(1.0e-3);
        axis.extend(-axis.dot(middle)).to_array()
    })
}

/// The box about each room of `mesh`, from the `boxes` of its ranges.
fn rooms(mesh: &ShipMesh, boxes: &[(Vec3, Vec3)]) -> Vec<(Vec3, Vec3)> {
    let mut rooms = std::collections::BTreeMap::<u8, (Vec3, Vec3)>::new();
    for (range, &(min, max)) in mesh.ranges.iter().zip(boxes) {
        // A moving piece may rest far out of its room.
        if let (Some(room), 0, true) = (range.room, range.piece, range.index_count > 0) {
            let of = rooms.entry(room).or_insert((min, max));
            *of = (of.0.min(min), of.1.max(max));
        }
    }
    rooms.into_values().collect()
}

/// Per range the box about it at rest, and whether it holds a screen.
pub(super) type RangeFacts = (Vec<(Vec3, Vec3)>, Vec<bool>);

/// What the pass must know of the ranges, or what the GPU could not draw in `mesh`. The one walk
/// over the indices.
pub(super) fn check(mesh: &ShipMesh) -> Result<RangeFacts, String> {
    let (w, h) = mesh.light.size;
    if w == 0 || h == 0 || w > MAX_LIGHT_MAP.0 || h > MAX_LIGHT_MAP.1 {
        return Err(format!("a light map of {w} x {h} texels"));
    }
    let texels = w as usize * h as usize;
    let light = &mesh.light;
    if [light.lamps.len(), light.low.len(), light.openness.len()] != [texels; 3] {
        return Err(format!(
            "light map layers that are not {texels} texels each"
        ));
    }
    if mesh.indices.is_empty() || mesh.ranges.is_empty() {
        return Err("no faces".into());
    }
    let mut boxes = Vec::with_capacity(mesh.ranges.len());
    let mut screens = Vec::with_capacity(mesh.ranges.len());
    for (n, r) in mesh.ranges.iter().enumerate() {
        let end = r.first_index as usize + r.index_count as usize;
        if end > mesh.indices.len() || !r.index_count.is_multiple_of(3) {
            return Err(format!("range {n} is not whole triangles of the indices"));
        }
        if r.piece >= mesh.pieces || r.voxel_m <= 0.0 {
            return Err(format!(
                "range {n} names piece {} of {}",
                r.piece, mesh.pieces
            ));
        }
        let (mut min, mut max) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        let mut screen = false;
        for &i in &mesh.indices[r.first_index as usize..end] {
            let Some(vertex) = mesh.vertices.get(i as usize) else {
                return Err(format!("range {n} has an index past the vertices"));
            };
            min = min.min(vertex.position_m.into());
            max = max.max(vertex.position_m.into());
            screen |= vertex.kind == FaceKind::Screen as u8;
        }
        boxes.push((min, max));
        screens.push(screen);
    }
    Ok((boxes, screens))
}
