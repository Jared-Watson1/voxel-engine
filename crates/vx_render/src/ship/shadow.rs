//! The shadow maps of the ships (D85), the light's view of a ship, and the uniform through which
//! the lighting knows both the maps and the rooms.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3, Vec4};

use super::{MAX_SHIP_SHADOWS, MAX_SHIPS, ShipDraw};
use crate::SHADOW_FORMAT;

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
    /// Width of a texel per map in metres.
    pub texel_m: [f32; MAX_SHIP_SHADOWS],
    /// Per map, see [`Sight::shadow`](super::reach::Sight::shadow).
    pub strength: [f32; MAX_SHIP_SHADOWS],
    /// Per ship, nearest first: camera relative metres into the box about its rooms, -1 to 1.
    pub rooms: [[[f32; 4]; 3]; MAX_SHIPS],
    /// x: ships in `rooms`. y: the one the camera is in. z: share of the camera that is. w: 0.
    pub aboard: [f32; 4],
}

impl ShipShadowUniform {
    /// Sets the rooms of ship `i`, in order, and the share of the camera that is `aboard` it.
    pub(super) fn set_rooms(&mut self, i: usize, rows: [[f32; 4]; 3], aboard: f32) {
        self.rooms[i] = rows;
        self.aboard[0] = (i + 1) as f32;
        if aboard > self.aboard[2] {
            self.aboard[1] = i as f32;
            self.aboard[2] = aboard;
        }
    }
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

/// Turn of the light about a ship, or of a piece, under which its map stays: it moves the shadow of
/// one end of the ship on the other by a quarter of a texel.
const LEAST_TURN_RAD: f32 = 0.25 / SHADOW_MAP_SIZE as f32;

/// What a shadow map was drawn from. Where the ship is does not matter to it.
pub(super) struct Cast {
    mesh: u32,
    /// Unit direction towards the light in ship space.
    light: Vec3,
    /// Of each piece: turn, shift and whether it shows.
    pieces: Vec<(Quat, Vec3, bool)>,
}

impl Cast {
    /// Of a ship with mesh `mesh` under a light from the unit direction `towards`.
    pub(super) fn new(mesh: u32, ship: &ShipDraw, towards: Vec3) -> Self {
        let pieces = ship.pieces.iter();
        Self {
            mesh,
            light: ship.rotation.inverse() * towards,
            pieces: pieces
                .map(|p| (p.rotation, p.offset_m, p.visible))
                .collect(),
        }
    }

    /// Whether the map drawn from this shows what one drawn from `now` would, for a ship of
    /// `radius_m`.
    pub(super) fn serves(&self, now: &Self, radius_m: f32) -> bool {
        let least_m = 2.0 * radius_m * LEAST_TURN_RAD;
        let is_same = |a: &(Quat, Vec3, bool), b: &(Quat, Vec3, bool)| {
            let turn_rad = 2.0 * Vec4::from(a.0).distance(Vec4::from(b.0));
            a.2 == b.2 && turn_rad < LEAST_TURN_RAD && a.1.distance(b.1) < least_m
        };
        self.mesh == now.mesh
            && self.light.distance(now.light) < LEAST_TURN_RAD
            && self.pieces.len() == now.pieces.len()
            && self
                .pieces
                .iter()
                .zip(&now.pieces)
                .all(|(a, b)| is_same(a, b))
    }

    /// The direction towards the light it was drawn with, about the ship as it lies now.
    pub(super) fn light(&self, ship: &ShipDraw) -> Vec3 {
        ship.rotation * self.light
    }
}

/// The light clip space of a ship's shadow map and its texel's width: orthographic about the
/// sphere, depth 0 on the light's side to 1 far. The map is laid out along the ship's own axes, so
/// the edges of a shadow stand still while the camera moves.
pub(super) fn ship_shadow(
    towards_light: Vec3,
    rotation: Quat,
    centre: Vec3,
    radius_m: f32,
) -> (Mat4, f32) {
    let texels = SHADOW_MAP_SIZE as f32;
    // Two texels of border for the filter.
    let radius = radius_m.max(0.1) * texels / (texels - 4.0);
    let w = towards_light.normalize();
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
