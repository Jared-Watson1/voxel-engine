//! A ship's mesh on the GPU and what makes one unfit for it.

use glam::Vec3;
use vx_core::ship_mesh::MAX_LIGHT_MAP;
use vx_core::{ShipMesh, ShipVertex};

use super::pipelines::{Layouts, buffer_entry, texture_entry};

/// An uploaded [`ShipMesh`].
pub(super) struct ShipGpu {
    pub id: u32,
    pub indices: wgpu::Buffer,
    pub group: wgpu::BindGroup,
    pub ranges: Vec<vx_core::ShipRange>,
    /// Middle of each range's box at rest, by which glass sorts.
    pub middles: Vec<Vec3>,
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
        check(mesh)?;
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
            middles: mesh.ranges.iter().map(|r| middle(mesh, r)).collect(),
            centre_m: Vec3::from(mesh.centre_m),
            radius_m: mesh.radius_m,
            bytes: mesh.bytes(),
        })
    }
}

/// What the GPU could not draw in `mesh`.
pub(super) fn check(mesh: &ShipMesh) -> Result<(), String> {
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
            return Err(format!(
                "range {n} names piece {} of {}",
                r.piece, mesh.pieces
            ));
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
