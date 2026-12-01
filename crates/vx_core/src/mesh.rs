//! Packed terrain vertex (D14) shared by the mesher (`vx_voxel`) and the renderer (`vx_render`).
//!
//! Sixteen bytes in four u32 words, matching `struct PackedVertex` in
//! `assets/shaders/terrain.wgsl` (engineering rule 9):
//!
//! - word 0: position x in bits 0 to 15, position y in bits 16 to 31, both u16 in units of
//!   1/[`POSITION_UNITS_PER_VOXEL`] voxel, chunk local (0 at the chunk origin, 32768 at the far face).
//! - word 1: position z in bits 0 to 15, octahedral normal x as snorm8 in bits 16 to 23 and y in
//!   bits 24 to 31.
//! - word 2: four material slots. Slot `i` has its material id in bits `4i` to `4i + 3` and its
//!   weight in bits `16 + 4i` to `16 + 4i + 3`. Ids are 0 to 15, weights 0 to 15; the shader
//!   normalises the weights. Slot 0 is the dominant material.
//! - word 3: chunk slot (index into the GPU chunk table, patched by the renderer at upload) in bits
//!   0 to 15; flags in bits 16 to 19 ([`FLAG_TRANSITION_FULL_RES`] in bit 16, the rest zero); the
//!   far canopy cover in bits 20 to 23 (0 to [`MAX_CANOPY`], D59, set by the vegetation's pass
//!   over a finished mesh in `vx_worldgen::flora`); the ground tint in bits 24 to 31: the ground
//!   moisture in bits 24 to 29 (0 to 63, D58) and the warmth class in bits 30 and 31 (0 cold to
//!   3 hot). The tint is set at mesh time by the biome blend in
//!   `vx_worldgen` from the vertex's world position, so a vertex shared by two chunks carries the
//!   same bits; 0 on a vertex the blend has not seen.
//!
//! Positions are quantised in voxel units so the layout is independent of the voxel size; the
//! vertex shader multiplies by the chunk's own voxel size from the chunk table (D23).
//!
//! Transition faces (D22): a chunk's regular cells are meshed unshrunk, and the transition cells
//! of each face are separate index ranges. The vertex shader moves vertices to Lengyel's
//! secondary position for the faces in the chunk's transition mask; [`secondary_position_voxels`]
//! is the reference the WGSL mirrors operation for operation.

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};

/// Position quantisation: 1024 units per voxel, so a 32 voxel chunk spans 0 to 32768 of the
/// u16 range and the resolution is just under 1 mm at the 1 m design default.
pub const POSITION_UNITS_PER_VOXEL: f32 = 1024.0;
/// Largest material id the vertex can carry (4 bits).
pub const MAX_MATERIAL_ID: u8 = 15;
/// Largest material weight the vertex can carry (4 bits).
pub const MAX_MATERIAL_WEIGHT: u8 = 15;
/// Material slots per vertex.
pub const MATERIAL_SLOTS: usize = 4;
/// Word 3 flag: a transition cell vertex on the full resolution face, which never moves (D22).
pub const FLAG_TRANSITION_FULL_RES: u16 = 1;
/// Mask of the flag bits in the high half of word 3 (bits 16 to 19).
pub const FLAGS_MASK: u32 = 0xF;
/// First bit of the far canopy cover in word 3 (D59), above the flags.
pub const CANOPY_SHIFT: u32 = 20;
/// Largest canopy cover the vertex can carry (4 bits).
pub const MAX_CANOPY: u8 = 15;
/// First bit of the ground tint in word 3 (D58).
pub const GROUND_TINT_SHIFT: u32 = 24;
/// Largest ground moisture the vertex can carry (6 bits).
pub const MAX_GROUND_MOISTURE: u8 = 63;
/// Largest warmth class the vertex can carry (2 bits).
pub const MAX_GROUND_WARMTH: u8 = 3;
/// Width of a transition cell as a fraction of the coarse cell (Lengyel's `w`, D22).
pub const TRANSITION_WIDTH_CELLS: f32 = 0.5;
/// Chunk extent in voxels as the float the displacement compares against.
const CHUNK_VOXELS: f32 = crate::config::CHUNK_SIZE as f32;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
/// A 16 byte vertex (D14): 16 bit fixed point chunk local position, an octahedral normal,
/// four material slots with weights, and the chunk slot and flags in the last word.
pub struct PackedVertex {
    /// Position x and y, then position z with the normal, then the materials, then the chunk slot
    /// (low 16 bits) and the flags (high 16 bits).
    pub words: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<PackedVertex>() == 16);
const _: () = assert!(std::mem::align_of::<PackedVertex>() == 4);

/// Unpacked form of a vertex, used by the mesher to build one and by tests to read one back.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VertexAttributes {
    /// Chunk local position in voxels, 0.0 to 32.0 along each axis.
    pub position_voxels: Vec3,
    /// Unit normal pointing out of the solid.
    pub normal: Vec3,
    /// `(material id, weight)` per slot; slot 0 is dominant. Unused slots are `(0, 0)`.
    pub materials: [(u8, u8); MATERIAL_SLOTS],
}

impl PackedVertex {
    /// Quantises the attributes. Positions outside 0 to 63.99 voxels and ids or weights above 15
    /// saturate; the mesher never produces them.
    pub fn pack(attributes: &VertexAttributes) -> Self {
        let q = |v: f32| (v * POSITION_UNITS_PER_VOXEL).round().clamp(0.0, 65535.0) as u32;
        let p = attributes.position_voxels;
        let [nx, ny] = encode_octahedral(attributes.normal);
        let mut materials = 0u32;
        for (i, &(id, weight)) in attributes.materials.iter().enumerate() {
            let id = u32::from(id.min(MAX_MATERIAL_ID));
            let weight = u32::from(weight.min(MAX_MATERIAL_WEIGHT));
            materials |= id << (4 * i);
            materials |= weight << (16 + 4 * i);
        }
        Self {
            words: [
                q(p.x) | (q(p.y) << 16),
                q(p.z) | ((nx as u8 as u32) << 16) | ((ny as u8 as u32) << 24),
                materials,
                0,
            ],
        }
    }

    /// The attributes this vertex encodes, with the quantisation error of the packing.
    pub fn unpack(self) -> VertexAttributes {
        let [w0, w1, w2, _] = self.words;
        let d = |u: u32| (u & 0xFFFF) as f32 / POSITION_UNITS_PER_VOXEL;
        let nx = ((w1 >> 16) & 0xFF) as u8 as i8;
        let ny = ((w1 >> 24) & 0xFF) as u8 as i8;
        let mut materials = [(0u8, 0u8); MATERIAL_SLOTS];
        for (i, slot) in materials.iter_mut().enumerate() {
            *slot = (
                ((w2 >> (4 * i)) & 0xF) as u8,
                ((w2 >> (16 + 4 * i)) & 0xF) as u8,
            );
        }
        VertexAttributes {
            position_voxels: Vec3::new(d(w0), d(w0 >> 16), d(w1)),
            normal: decode_octahedral([nx, ny]),
            materials,
        }
    }

    /// Slot of the vertex's chunk in the GPU chunk table (D14).
    pub fn chunk_slot(self) -> u16 {
        (self.words[3] & 0xFFFF) as u16
    }

    /// Returns the vertex with its chunk slot set and the flags untouched.
    pub fn with_chunk_slot(mut self, slot: u16) -> Self {
        self.words[3] = (self.words[3] & 0xFFFF_0000) | u32::from(slot);
        self
    }

    /// Flag bits, such as [`FLAG_TRANSITION_FULL_RES`] (4 bits).
    pub fn flags(self) -> u16 {
        ((self.words[3] >> 16) & FLAGS_MASK) as u16
    }

    /// Returns the vertex with its flags set (the low 4 bits of `flags`) and the chunk slot, the
    /// canopy cover and the ground tint untouched.
    pub fn with_flags(mut self, flags: u16) -> Self {
        self.words[3] =
            (self.words[3] & !(FLAGS_MASK << 16)) | ((u32::from(flags) & FLAGS_MASK) << 16);
        self
    }

    /// Far canopy cover, 0 to [`MAX_CANOPY`] (D59).
    pub fn canopy(self) -> u8 {
        ((self.words[3] >> CANOPY_SHIFT) & 0xF) as u8
    }

    /// Returns the vertex with its canopy cover set (saturating) and the rest untouched.
    pub fn with_canopy(mut self, canopy: u8) -> Self {
        self.words[3] = (self.words[3] & !(0xF << CANOPY_SHIFT))
            | (u32::from(canopy.min(MAX_CANOPY)) << CANOPY_SHIFT);
        self
    }

    /// Ground moisture of the tint, 0 to [`MAX_GROUND_MOISTURE`] (D58).
    pub fn ground_moisture(self) -> u8 {
        ((self.words[3] >> GROUND_TINT_SHIFT) & 0x3F) as u8
    }

    /// Warmth class of the tint, 0 to [`MAX_GROUND_WARMTH`] (D58).
    pub fn ground_warmth(self) -> u8 {
        (self.words[3] >> (GROUND_TINT_SHIFT + 6)) as u8
    }

    /// Returns the vertex with its ground tint set (inputs saturate) and the rest untouched.
    pub fn with_ground_tint(mut self, moisture: u8, warmth: u8) -> Self {
        let tint = u32::from(moisture.min(MAX_GROUND_MOISTURE))
            | (u32::from(warmth.min(MAX_GROUND_WARMTH)) << 6);
        self.words[3] = (self.words[3] & 0x00FF_FFFF) | (tint << GROUND_TINT_SHIFT);
        self
    }
}

/// Lengyel's secondary vertex position (dissertation section 4.3) for a chunk whose transition
/// `mask` has bit `2 * axis` set when the neighbour across the low face of `axis` is drawn one level
/// finer and bit `2 * axis + 1` for the high face (D22). `position_voxels` is chunk local (0 to 32)
/// and `normal` the unit vertex normal.
///
/// Within one cell of a masked face the vertex moves inward by `(1 - d) * w` cells, `d` its
/// distance from that face in cells, and the move is projected onto the tangent plane of the
/// normal. A vertex lying exactly on a face whose bit is clear stays put (godot_voxel's rule, so a
/// same level neighbour keeps a bit identical shared face), and so does a vertex flagged
/// [`FLAG_TRANSITION_FULL_RES`]. Positions compare exactly against 0 and 32, which the packed
/// format represents exactly.
///
/// The WGSL in `assets/shaders/terrain.wgsl` must perform the same operations in the same order
/// so the coarse chunk's half resolution face and its transition cells coincide bit for bit.
pub fn secondary_position_voxels(
    position_voxels: Vec3,
    normal: Vec3,
    flags: u16,
    mask: u8,
) -> Vec3 {
    if mask == 0 || flags & FLAG_TRANSITION_FULL_RES != 0 {
        return position_voxels;
    }
    let p = position_voxels.to_array();
    let mut delta = [0.0f32; 3];
    for axis in 0..3 {
        let low = mask & (1 << (2 * axis)) != 0;
        let high = mask & (1 << (2 * axis + 1)) != 0;
        if (p[axis] == 0.0 && !low) || (p[axis] == CHUNK_VOXELS && !high) {
            return position_voxels;
        }
        if low && p[axis] < 1.0 {
            delta[axis] = (1.0 - p[axis]) * TRANSITION_WIDTH_CELLS;
        } else if high && p[axis] > CHUNK_VOXELS - 1.0 {
            delta[axis] = (CHUNK_VOXELS - 1.0 - p[axis]) * TRANSITION_WIDTH_CELLS;
        }
    }
    let delta = Vec3::from_array(delta);
    if delta == Vec3::ZERO {
        return position_voxels;
    }
    position_voxels + (delta - normal * normal.dot(delta))
}

/// Octahedral normal encoding (Cigolle et al. 2014, "A Survey of Efficient Representations for
/// Independent Unit Vectors"): project onto the octahedron, fold the lower hemisphere outward,
/// quantise each coordinate to snorm8. The decoder in the shader must use the same formulas.
pub fn encode_octahedral(n: Vec3) -> [i8; 2] {
    let n = n.normalize_or(Vec3::Y);
    let l1 = n.x.abs() + n.y.abs() + n.z.abs();
    let mut p = Vec2::new(n.x, n.y) / l1;
    if n.z < 0.0 {
        p = octahedral_wrap(p);
    }
    let q = |v: f32| (v.clamp(-1.0, 1.0) * 127.0).round() as i8;
    [q(p.x), q(p.y)]
}

/// Decodes a unit normal from the two signed bytes of the octahedral encoding. The inverse
/// of the packing up to the quantisation.
pub fn decode_octahedral(e: [i8; 2]) -> Vec3 {
    let p = Vec2::new(f32::from(e[0]), f32::from(e[1])) / 127.0;
    let z = 1.0 - p.x.abs() - p.y.abs();
    let mut xy = p;
    if z < 0.0 {
        xy = octahedral_wrap(p);
    }
    Vec3::new(xy.x, xy.y, z).normalize_or(Vec3::Y)
}

fn octahedral_wrap(v: Vec2) -> Vec2 {
    let sign = |x: f32| if x >= 0.0 { 1.0 } else { -1.0 };
    Vec2::new((1.0 - v.y.abs()) * sign(v.x), (1.0 - v.x.abs()) * sign(v.y))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_round_trips_within_half_a_unit() {
        for p in [
            Vec3::ZERO,
            Vec3::splat(32.0),
            Vec3::new(0.001, 15.4999, 31.9999),
            Vec3::new(12.3456, 0.5, 20.0),
        ] {
            let v = PackedVertex::pack(&VertexAttributes {
                position_voxels: p,
                normal: Vec3::Y,
                materials: [(0, 0); 4],
            });
            let back = v.unpack().position_voxels;
            assert!(
                (back - p).abs().max_element() <= 0.5 / POSITION_UNITS_PER_VOXEL + 1.0e-6,
                "{p} became {back}"
            );
        }
    }

    #[test]
    fn normal_round_trips_within_two_degrees() {
        let mut worst = 0.0f32;
        for i in 0..200 {
            for j in 0..100 {
                let theta = i as f32 / 200.0 * std::f32::consts::TAU;
                let phi = (j as f32 / 100.0 - 0.5) * std::f32::consts::PI;
                let n = Vec3::new(phi.cos() * theta.cos(), phi.sin(), phi.cos() * theta.sin());
                let back = decode_octahedral(encode_octahedral(n));
                worst = worst.max(n.dot(back).clamp(-1.0, 1.0).acos().to_degrees());
            }
        }
        assert!(worst < 2.0, "worst normal error {worst} degrees");
    }

    #[test]
    fn materials_and_slot_are_exact() {
        let attributes = VertexAttributes {
            position_voxels: Vec3::splat(1.0),
            normal: Vec3::X,
            materials: [(1, 15), (4, 7), (15, 1), (3, 0)],
        };
        let v = PackedVertex::pack(&attributes).with_chunk_slot(0xBEEF);
        assert_eq!(v.unpack().materials, attributes.materials);
        assert_eq!(v.chunk_slot(), 0xBEEF);
        assert_eq!(v.flags(), 0, "flags start zero");
        assert_eq!(v.with_chunk_slot(7).chunk_slot(), 7);
        let flagged = v.with_flags(FLAG_TRANSITION_FULL_RES);
        assert_eq!(flagged.flags(), FLAG_TRANSITION_FULL_RES);
        assert_eq!(flagged.chunk_slot(), 0xBEEF);
        assert_eq!(flagged.with_chunk_slot(3).flags(), FLAG_TRANSITION_FULL_RES);
        let saturated = PackedVertex::pack(&VertexAttributes {
            materials: [(200, 200); 4],
            ..attributes
        });
        assert_eq!(saturated.unpack().materials, [(15, 15); 4]);
    }

    #[test]
    fn secondary_position_moves_only_near_masked_faces() {
        let up = Vec3::Y;
        let low_x = 1u8;
        // Not near any masked face, or no mask: unchanged.
        let p = Vec3::new(5.0, 7.0, 9.0);
        assert_eq!(secondary_position_voxels(p, up, 0, low_x), p);
        assert_eq!(
            secondary_position_voxels(Vec3::new(0.25, 7.0, 9.0), up, 0, 0),
            Vec3::new(0.25, 7.0, 9.0)
        );
        // On the masked face with a normal in the tangent plane: moves the full width inward.
        let moved = secondary_position_voxels(Vec3::new(0.0, 7.0, 9.0), up, 0, low_x);
        assert_eq!(moved, Vec3::new(TRANSITION_WIDTH_CELLS, 7.0, 9.0));
        // Half a cell in: half the width.
        let moved = secondary_position_voxels(Vec3::new(0.5, 7.0, 9.0), up, 0, low_x);
        assert_eq!(moved.x, 0.5 + 0.5 * TRANSITION_WIDTH_CELLS);
        // A normal along the axis projects the move away entirely.
        let moved = secondary_position_voxels(Vec3::new(0.0, 7.0, 9.0), Vec3::X, 0, low_x);
        assert_eq!(moved, Vec3::new(0.0, 7.0, 9.0));
        // The full resolution flag pins the vertex.
        let pinned = secondary_position_voxels(
            Vec3::new(0.0, 7.0, 9.0),
            up,
            FLAG_TRANSITION_FULL_RES,
            low_x,
        );
        assert_eq!(pinned, Vec3::new(0.0, 7.0, 9.0));
        // A vertex on a face without a transition stays put even near a masked face.
        let corner = Vec3::new(0.25, 0.0, 9.0);
        assert_eq!(secondary_position_voxels(corner, Vec3::Z, 0, low_x), corner);
        // High face moves inward (negative).
        let high_x = 2u8;
        let moved = secondary_position_voxels(Vec3::new(32.0, 7.0, 9.0), up, 0, high_x);
        assert_eq!(moved.x, 32.0 - TRANSITION_WIDTH_CELLS);
    }

    #[test]
    fn is_sixteen_bytes_of_plain_data() {
        let v = PackedVertex {
            words: [1, 2, 3, 4],
        };
        let bytes: &[u8] = bytemuck::bytes_of(&v);
        assert_eq!(bytes.len(), 16);
        assert_eq!(bytes[0..4], 1u32.to_ne_bytes());
    }

    #[test]
    fn the_canopy_round_trips_beside_the_slot_the_flags_and_the_tint() {
        let base = PackedVertex::default()
            .with_chunk_slot(0xBEEF)
            .with_flags(FLAG_TRANSITION_FULL_RES)
            .with_ground_tint(41, 2);
        for canopy in 0..=MAX_CANOPY {
            let v = base.with_canopy(canopy);
            assert_eq!(v.canopy(), canopy);
            assert_eq!(v.chunk_slot(), 0xBEEF);
            assert_eq!(v.flags(), FLAG_TRANSITION_FULL_RES);
            assert_eq!(v.with_flags(0).canopy(), canopy);
            assert_eq!(v.with_flags(0xFFFF).canopy(), canopy);
            assert_eq!((v.ground_moisture(), v.ground_warmth()), (41, 2));
            assert_eq!(v.with_canopy(0), base);
        }
        assert_eq!(base.with_canopy(99).canopy(), MAX_CANOPY);
    }

    #[test]
    fn the_ground_tint_round_trips_beside_the_slot_and_the_flags() {
        let base = PackedVertex::default()
            .with_chunk_slot(0xBEEF)
            .with_flags(FLAG_TRANSITION_FULL_RES);
        for moisture in [0, 1, 31, 62, MAX_GROUND_MOISTURE] {
            for warmth in 0..=MAX_GROUND_WARMTH {
                let v = base.with_ground_tint(moisture, warmth);
                assert_eq!(v.ground_moisture(), moisture);
                assert_eq!(v.ground_warmth(), warmth);
                assert_eq!(v.chunk_slot(), 0xBEEF);
                assert_eq!(v.flags(), FLAG_TRANSITION_FULL_RES);
                assert_eq!(v.with_chunk_slot(7).ground_moisture(), moisture);
                assert_eq!(v.with_flags(0).ground_warmth(), warmth);
                assert_eq!(v.words[..3], base.words[..3]);
            }
        }
        let v = base.with_ground_tint(200, 9);
        assert_eq!(
            (v.ground_moisture(), v.ground_warmth()),
            (MAX_GROUND_MOISTURE, MAX_GROUND_WARMTH)
        );
        // The WGSL decode constants of assets/shaders/terrain.wgsl.
        let wgsl = include_str!("../../../assets/shaders/terrain.wgsl");
        assert!(wgsl.contains(&format!(
            "const GROUND_MOISTURE_SHIFT: u32 = {GROUND_TINT_SHIFT}u;"
        )));
        assert!(wgsl.contains(&format!(
            "const GROUND_WARMTH_SHIFT: u32 = {}u;",
            GROUND_TINT_SHIFT + 6
        )));
        assert!(wgsl.contains("& 0x3fu) / 63.0"));
    }
}
