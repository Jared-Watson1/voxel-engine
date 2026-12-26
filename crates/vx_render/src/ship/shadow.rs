//! The shadow maps of the ships (D85) and the light's view of a ship.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3, Vec4};

use super::MAX_SHIP_SHADOWS;
use crate::{SHADOW_FORMAT, ShadowLight};

/// Edge of a ship's shadow map in texels (D85).
pub(super) const SHADOW_MAP_SIZE: u32 = 2048;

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

/// The shadow maps, a 1 x 1 stub until the first ship is uploaded.
pub(super) struct ShadowMaps {
    pub array: wgpu::TextureView,
    pub layers: Vec<wgpu::TextureView>,
}

impl ShadowMaps {
    pub(super) fn new(device: &wgpu::Device, size: u32) -> Self {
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

    pub(super) fn bytes(&self) -> usize {
        let size = self.array.texture().size();
        (size.width * size.height * size.depth_or_array_layers) as usize
            * crate::texel_bytes(SHADOW_FORMAT)
    }
}

/// The light clip space of a ship's shadow map and its texel's width: orthographic about the
/// sphere, depth 0 on the light's side to 1 far. The map is laid out along the ship's own axes, so
/// the edges of a shadow stand still while the camera moves.
pub(super) fn ship_shadow(
    light: &ShadowLight,
    rotation: Quat,
    centre: Vec3,
    radius_m: f32,
) -> (Mat4, f32) {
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
