//! What the engine hands the renderer for a ship (D76, D77): one mesh in ship space, cut into
//! ranges that move and hide on their own, and the light baked for it.

use bytemuck::{Pod, Zeroable};

/// How a face is drawn, [`ShipVertex::kind`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaceKind {
    /// Lit by the sun, the sky and the baked lamps.
    Solid = 0,
    /// Gives light of its own: colour times `strength`, at every time.
    Glow = 1,
    /// A lamp or its panel: as `Glow` with the lamps on, dark with them off.
    Lamp = 2,
    /// See through; drawn after the lighting in a range with `glass` set.
    Glass = 3,
    /// A part of the instrument texture: `light_uv` is the position on it.
    Screen = 4,
}

/// Fixed point steps of [`ShipVertex::light_uv`] per texel of the light map.
pub const LIGHT_UV_PER_TEXEL: u16 = 32;
/// [`ShipVertex::strength`] of a glow or a lamp whose radiance equals its colour.
pub const STRENGTH_ONE: u8 = 64;
/// [`ShipVertex::flags`]: the face borders a room, so no water and no night floor reaches it.
pub const FLAG_INSIDE: u8 = 1;

/// A corner of a merged face, 24 bytes, pulled by the vertex shader (rule 9).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct ShipVertex {
    /// Ship space, metres, with every piece at rest.
    pub position_m: [f32; 3],
    /// sRGB colour.
    pub rgb: [u8; 3],
    /// 0 to 5: +X, -X, +Y, -Y, +Z, -Z.
    pub face: u8,
    /// [`FaceKind`].
    pub kind: u8,
    /// GGX roughness, 255 for 1.
    pub roughness: u8,
    /// Glow and lamps: radiance over colour, see [`STRENGTH_ONE`]. Glass: opacity, 255 for 1.
    pub strength: u8,
    /// [`FLAG_INSIDE`].
    pub flags: u8,
    /// Position on the light map in texels times [`LIGHT_UV_PER_TEXEL`]; for a screen the
    /// position on the instrument texture, 65535 for 1.
    pub light_uv: [u16; 2],
}

/// Triangles that share a piece, a room and a voxel grid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShipRange {
    /// Index into the placements of a draw.
    pub piece: u16,
    /// Room the range is seen in, `None` for the outside of the hull and what is on it.
    pub room: Option<u8>,
    /// Panes only. With a room they are the sides towards it, and the range darkens a pixel once,
    /// so all of its panes have one opacity.
    pub glass: bool,
    /// Corner of the grid's first cell at rest and the edge of a cell: what the shade per voxel is
    /// hashed from.
    pub grid_corner_m: [f32; 3],
    pub voxel_m: f32,
    pub first_index: u32,
    pub index_count: u32,
}

/// Greatest light map, 18.9 MB of the 64 MB of `Budgets::GPU_SHIP_BYTES`.
pub const MAX_LIGHT_MAP: (u32, u32) = (2048, 1024);

/// Light baked per texel of the merged faces (D77). A texel covers up to one hull voxel, and
/// every face owns its texels, so light never bleeds round a corner or through a wall.
#[derive(Debug, Clone, PartialEq)]
pub struct ShipLightMap {
    /// Texels, at most [`MAX_LIGHT_MAP`].
    pub size: (u32, u32),
    /// Irradiance of the lamps with their bounces as `Rgb9e5Ufloat`, 1.0 being the irradiance a
    /// draw scales with `ShipDraw::lamp_scale`.
    pub lamps: Vec<u32>,
    /// The same with the lamps off: the emergency lights and what glows.
    pub low: Vec<u32>,
    /// Share of the hemisphere over the texel that sees the sky or the ground outside, 255 for
    /// 1. Glass lets it through; corners darken it.
    pub openness: Vec<u8>,
}

/// A ship's mesh, built off the main thread (D9).
#[derive(Debug, Clone, PartialEq)]
pub struct ShipMesh {
    pub vertices: Vec<ShipVertex>,
    pub indices: Vec<u32>,
    /// Solid ranges first.
    pub ranges: Vec<ShipRange>,
    pub light: ShipLightMap,
    /// Number of pieces the ranges name.
    pub pieces: u16,
    /// Sphere in ship space that holds the ship with every piece in any position.
    pub centre_m: [f32; 3],
    pub radius_m: f32,
}

impl ShipMesh {
    pub fn bytes(&self) -> usize {
        self.vertices.len() * size_of::<ShipVertex>()
            + self.indices.len() * size_of::<u32>()
            + self.light.lamps.len() * 9
    }
}

const _: () = assert!(size_of::<ShipVertex>() == 24);

/// The word of an `Rgb9e5Ufloat` texel: 9 bits per colour, red lowest, and a shared exponent.
/// NaN is dark.
pub fn rgb9e5(light: [f32; 3]) -> u32 {
    let light = light.map(|v| v.clamp(0.0, 65408.0));
    let max = light.iter().copied().fold(0.0, f32::max);
    if light.iter().any(|v| v.is_nan()) || max < 2f32.powi(-25) {
        return 0;
    }
    // The biased exponent of f32 is floor(log2) + 127; the texel's has a bias of 15.
    let mut exponent = ((max.to_bits() >> 23) as i32 - 127 + 16).max(0);
    if (max / 2f32.powi(exponent - 24)).round() > 511.0 {
        exponent += 1;
    }
    let [r, g, b] = light.map(|v| (v / 2f32.powi(exponent - 24)).round() as u32);
    r | g << 9 | b << 18 | (exponent as u32) << 27
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_light_word_has_the_format_of_the_graphics_apis() {
        // 1.0 is a mantissa of 256 with an exponent of 16.
        assert_eq!(rgb9e5([1.0, 0.0, 0.0]), 256 | 16 << 27);
        assert_eq!(rgb9e5([0.0, 0.5, 1.0]), 128 << 9 | 256 << 18 | 16 << 27);
        assert_eq!(rgb9e5([0.0; 3]), 0);
        assert_eq!(rgb9e5([f32::NAN; 3]), 0);
        assert_eq!(rgb9e5([0.999_99, 0.0, 0.0]), 256 | 16 << 27);
    }
}
