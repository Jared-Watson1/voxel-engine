//! Packed vegetation formats (D59, D63) shared by the models and the scatter (`vx_worldgen`) and
//! the instanced pass (`vx_render`), matching `struct Instance` and `struct ModelVertex` in
//! `assets/shaders/vegetation.wgsl` and `vegetation_cull.wgsl` (engineering rule 9).
//!
//! [`PackedInstance`], 12 bytes in three u32 words:
//!
//! - word 0: position x in bits 0 to 15, position y in bits 16 to 31, u16 in units of
//!   1/[`INSTANCE_UNITS_PER_VOXEL`] voxel of the owning chunk's level, chunk local (the chunk's
//!   32 voxels span 0 to 65535).
//! - word 1: position z in bits 0 to 15; the batch slot in bits 16 to 31, patched by the
//!   renderer at upload like the chunk slot of [`crate::PackedVertex`].
//! - word 2: the model in bits 0 to 7, the yaw in bits 8 to 15 (256 steps of a turn about the
//!   radial up), the scale in bits 16 to 23 (in 1/[`INSTANCE_SCALE_UNITS`]) and the tint in
//!   bits 24 to 31: the ground moisture in bits 24 to 27 (0 to 15), the warmth class in bits
//!   28 and 29 and a colour jitter in bits 30 and 31.
//!
//! [`ModelVertex`], 8 bytes in two u32 words:
//!
//! - word 0: the corner position in model voxels, x in bits 0 to 9, y in bits 10 to 21, z in
//!   bits 22 to 31, offset so the model's base centre (where it meets the ground) is at
//!   ([`MODEL_ORIGIN_XZ`], [`MODEL_ORIGIN_Y`], [`MODEL_ORIGIN_XZ`]).
//! - word 1: the sRGB colour in bits 0 to 23 (red low), the face in bits 24 to 26 (0 +x, 1 -x,
//!   2 +y, 3 -y, 4 +z, 5 -z) and the material class in bits 27 to 31 ([`CLASS_ROUGHNESS_MASK`],
//!   [`CLASS_FOLIAGE`], [`CLASS_GROUND_TINT`]).
//!
//! The model's up is the radial up at the instance and its yaw turns it about that axis, so the
//! renderer needs no world position: the instance's chunk local position plus the batch's offset
//! from the render origin, minus the camera's (D4, D23).

use bytemuck::{Pod, Zeroable};

/// Instance position quantisation: 2048 units per voxel of the owning chunk's level, so the 32
/// voxels of a chunk span the u16 range (4 mm at level 3 and the 1 m design voxel).
pub const INSTANCE_UNITS_PER_VOXEL: f64 = 2048.0;
/// Scale quantisation: the stored byte over this is the scale, so 64 is 1 and 255 is 3.98.
pub const INSTANCE_SCALE_UNITS: f64 = 64.0;
/// Largest ground moisture an instance tint carries (4 bits).
pub const MAX_INSTANCE_MOISTURE: u8 = 15;
/// Model voxel coordinate of the base centre on the x and z axes.
pub const MODEL_ORIGIN_XZ: u32 = 512;
/// Model voxel coordinate of the ground: voxels below it are the part of a trunk or a boulder
/// that sinks into the ground.
pub const MODEL_ORIGIN_Y: u32 = 64;
/// Largest x or z corner coordinate of a model (10 bits).
pub const MODEL_MAX_XZ: u32 = 1023;
/// Largest y corner coordinate of a model (12 bits).
pub const MODEL_MAX_Y: u32 = 4095;
/// Bits 0 and 1 of the class: the roughness class (0 bark, 1 leaf, 2 rock, 3 petal).
pub const CLASS_ROUGHNESS_MASK: u8 = 0b11;
/// Class bit: foliage, which sways gently with the height above the ground.
pub const CLASS_FOLIAGE: u8 = 1 << 2;
/// Class bit: the colour follows the ground moisture and warmth of the instance tint, as the
/// grass under it does (D58).
pub const CLASS_GROUND_TINT: u8 = 1 << 3;

/// One placed plant or boulder (D59).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct PackedInstance {
    /// See the module documentation.
    pub words: [u32; 3],
}

/// The fields of a [`PackedInstance`] before packing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct InstanceFields {
    /// Chunk local position in units of 1/[`INSTANCE_UNITS_PER_VOXEL`] voxel.
    pub position: [u16; 3],
    /// Index into the model table.
    pub model: u8,
    /// Turn about the radial up in 1/256 of a turn.
    pub yaw: u8,
    /// Scale in 1/[`INSTANCE_SCALE_UNITS`].
    pub scale: u8,
    /// Ground moisture 0 to [`MAX_INSTANCE_MOISTURE`].
    pub moisture: u8,
    /// Warmth class 0 to 3 (D58).
    pub warmth: u8,
    /// Colour jitter 0 to 3.
    pub jitter: u8,
}

impl PackedInstance {
    /// Packs `f`; the tint fields saturate.
    pub fn new(f: InstanceFields) -> Self {
        let tint = u32::from(f.moisture.min(MAX_INSTANCE_MOISTURE))
            | (u32::from(f.warmth.min(3)) << 4)
            | (u32::from(f.jitter.min(3)) << 6);
        Self {
            words: [
                u32::from(f.position[0]) | (u32::from(f.position[1]) << 16),
                u32::from(f.position[2]),
                u32::from(f.model)
                    | (u32::from(f.yaw) << 8)
                    | (u32::from(f.scale) << 16)
                    | (tint << 24),
            ],
        }
    }

    /// The fields this instance packs.
    pub fn fields(self) -> InstanceFields {
        let [w0, w1, w2] = self.words;
        let tint = (w2 >> 24) as u8;
        InstanceFields {
            position: [
                (w0 & 0xFFFF) as u16,
                (w0 >> 16) as u16,
                (w1 & 0xFFFF) as u16,
            ],
            model: (w2 & 0xFF) as u8,
            yaw: ((w2 >> 8) & 0xFF) as u8,
            scale: ((w2 >> 16) & 0xFF) as u8,
            moisture: tint & 0xF,
            warmth: (tint >> 4) & 0x3,
            jitter: tint >> 6,
        }
    }

    /// Slot of the instance's batch in the renderer's batch table.
    pub fn batch(self) -> u16 {
        (self.words[1] >> 16) as u16
    }

    /// Returns the instance with its batch slot set and everything else untouched.
    pub fn with_batch(mut self, batch: u16) -> Self {
        self.words[1] = (self.words[1] & 0xFFFF) | (u32::from(batch) << 16);
        self
    }

    /// The model index.
    pub fn model(self) -> u8 {
        (self.words[2] & 0xFF) as u8
    }

    /// The scale as a factor.
    pub fn scale(self) -> f64 {
        f64::from((self.words[2] >> 16) & 0xFF) / INSTANCE_SCALE_UNITS
    }

    /// Chunk local position in voxels of the owning chunk's level.
    pub fn position_voxels(self) -> [f64; 3] {
        let p = self.fields().position;
        p.map(|u| f64::from(u) / INSTANCE_UNITS_PER_VOXEL)
    }
}

/// One corner of a model's face (D63).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct ModelVertex {
    /// See the module documentation.
    pub words: [u32; 2],
}

impl ModelVertex {
    /// A corner at model voxel coordinates `position` (each within its axis' bits) on face
    /// `face` (0 to 5) with the sRGB colour `rgb` and the material class `class`. Coordinates
    /// beyond their bits are clamped.
    pub fn new(position: [u32; 3], face: u8, rgb: [u8; 3], class: u8) -> Self {
        let x = position[0].min(MODEL_MAX_XZ);
        let y = position[1].min(MODEL_MAX_Y);
        let z = position[2].min(MODEL_MAX_XZ);
        Self {
            words: [
                x | (y << 10) | (z << 22),
                u32::from(rgb[0])
                    | (u32::from(rgb[1]) << 8)
                    | (u32::from(rgb[2]) << 16)
                    | (u32::from(face.min(5)) << 24)
                    | (u32::from(class & 0x1F) << 27),
            ],
        }
    }

    /// Model voxel coordinates of the corner.
    pub fn position(self) -> [u32; 3] {
        let w = self.words[0];
        [w & 0x3FF, (w >> 10) & 0xFFF, w >> 22]
    }

    /// The face, 0 to 5.
    pub fn face(self) -> u8 {
        ((self.words[1] >> 24) & 0x7) as u8
    }

    /// The sRGB colour.
    pub fn rgb(self) -> [u8; 3] {
        let w = self.words[1];
        [
            (w & 0xFF) as u8,
            ((w >> 8) & 0xFF) as u8,
            ((w >> 16) & 0xFF) as u8,
        ]
    }

    /// The material class.
    pub fn class(self) -> u8 {
        (self.words[1] >> 27) as u8
    }
}

/// Largest octree level a scatter keep table covers ([`level_keep`]).
pub const MAX_SCATTER_LEVEL: usize = 5;

/// The thinning roll of a tree, 0 to 1, from its yaw (M4.8 V): the yaw's bits reversed, so the
/// trees kept at any share are spread evenly over the turns and every representation (model,
/// impostor, any chunk level) reads the same roll from the same tree. Mirrored by `thin_roll` in
/// `vegetation_cull.wgsl` and `impostor.wgsl`.
pub fn thin_roll(yaw: u8) -> f64 {
    (f64::from(yaw.reverse_bits()) + 0.5) / 256.0
}

/// Share of the trees kept at `distance_m` from the camera (M4.8 V): 1 up to `from_m`, then
/// `from_m` over the distance down to `keep_min`. A tree is kept while its [`thin_roll`] is
/// below the share. Mirrored by `tree_keep` in `vegetation_cull.wgsl` and `impostor.wgsl`.
pub fn far_tree_keep(distance_m: f64, from_m: f64, keep_min: f64) -> f64 {
    if distance_m <= from_m {
        1.0
    } else {
        (from_m / distance_m).max(keep_min)
    }
}

/// Share of a ground plant's or shrub's draw distance from which the thinning also falls to zero,
/// so the last plants go one by one (D74, [`ground_keep`]).
pub const GROUND_KEEP_END: f64 = 0.55;
/// Largest growth of a thinned ground plant or shrub (D74): beyond it the terrain pass draws the
/// cover the drawn plants lack ([`ground_cover_drawn`]).
pub const GROUND_GROWTH_MAX: f64 = 1.5;

/// Share of the ground plants or shrubs kept at `distance_m` from the camera (D74): 1 up to
/// `full_m`, then `full_m` over the distance, falling to 0 at `range_m`. Mirrored by
/// `ground_keep` in `vegetation_cull.wgsl` and `terrain.wgsl`.
pub fn ground_keep(distance_m: f64, full_m: f64, range_m: f64) -> f64 {
    if distance_m >= range_m {
        return 0.0;
    }
    let from = GROUND_KEEP_END * range_m;
    let t = ((distance_m - from) / (range_m - from)).clamp(0.0, 1.0);
    (full_m / distance_m.max(full_m)) * (1.0 - t * t * (3.0 - 2.0 * t))
}

/// Share of the kept share over which a thinned ground plant or shrub shrinks away before it goes.
pub const GROUND_SHRINK: f64 = 0.3;

/// Scale factor of a ground plant or shrub with the thinning roll `roll` at a kept share of `keep`
/// (D74): the kept ones grow to hold the cover, and each shrinks to nothing before its share is
/// reached. The band of the shrinking opens from nothing at a share of 1, where every plant stands
/// at its full size, so none changes in a step. Mirrored by `ground_scale` in
/// `vegetation_cull.wgsl`.
pub fn ground_scale(roll: f64, keep: f64) -> f64 {
    if roll >= keep {
        return 0.0;
    }
    if keep >= 1.0 {
        return 1.0;
    }
    let band = GROUND_SHRINK.min((1.0 - keep) / keep);
    let t = ((keep - roll) / keep / band).clamp(0.0, 1.0);
    keep.sqrt().recip().min(GROUND_GROWTH_MAX) * t * t * (3.0 - 2.0 * t)
}

/// Share of the plants' cover the kept ones still draw at a kept share of `keep`, grown by up to
/// [`GROUND_GROWTH_MAX`]; the terrain pass draws the rest.
pub fn ground_cover_drawn(keep: f64) -> f64 {
    (keep * GROUND_GROWTH_MAX * GROUND_GROWTH_MAX).min(1.0)
}

/// Mean number of ground plants or shrubs drawn within `range_m` all around the camera on level
/// ground with `per_m2` of them on each square metre, for the bound of the visible list (D74).
pub fn ground_drawn_at_most(per_m2: f64, full_m: f64, range_m: f64) -> f64 {
    const STEPS: u32 = 256;
    let step = range_m / f64::from(STEPS);
    (0..STEPS)
        .map(|i| {
            let d = (f64::from(i) + 0.5) * step;
            std::f64::consts::TAU * d * step * per_m2 * ground_keep(d, full_m, range_m)
        })
        .sum()
}

/// Period in metres of the flower drifts' noise on every axis: the terrain pass knows a pixel's
/// place modulo this (`vx_render::VARIATION_PERIOD_M`), so scatter and shader see the same drifts.
pub const DRIFT_PERIOD_M: f64 = 30_000.0;
/// Cell of the noise that places the flower drifts (D74).
pub const DRIFT_CELL_M: f64 = 12.0;
/// Cell of the noise that picks a drift's colour.
pub const DRIFT_COLOUR_CELL_M: f64 = 40.0;
/// Values of the colour noise between the four petal colours, about a quarter of the ground each.
pub const DRIFT_COLOUR_STEPS: [f64; 3] = [-0.22, 0.0, 0.22];

/// Smooth value noise in -1 to 1 at body fixed `p` metres with lattice cells of `cell_m` (a whole
/// number per [`DRIFT_PERIOD_M`]), in the 32 bit hash of `terrain.wgsl`, which mirrors it as
/// `drift_noise`.
pub fn drift_noise(seed: u32, p: [f64; 3], cell_m: f64) -> f64 {
    let cells = (DRIFT_PERIOD_M / cell_m).round() as i64;
    let at = p.map(|v| v.rem_euclid(DRIFT_PERIOD_M) / cell_m);
    let base = at.map(f64::floor);
    let u: [f64; 3] = std::array::from_fn(|a| {
        let f = at[a] - base[a];
        f * f * (3.0 - 2.0 * f)
    });
    let corner = |dx: i64, dy: i64, dz: i64| {
        let c = [dx, dy, dz];
        let i: [u32; 3] = std::array::from_fn(|a| (base[a] as i64 + c[a]).rem_euclid(cells) as u32);
        let mut h = i[0].wrapping_mul(0x8da6_b343)
            ^ i[1].wrapping_mul(0xd816_3841)
            ^ i[2].wrapping_mul(0xcb1a_b31f)
            ^ seed;
        h = (h ^ (h >> 16)).wrapping_mul(0x7feb_352d);
        h = (h ^ (h >> 15)).wrapping_mul(0x846c_a68b);
        h ^= h >> 16;
        f64::from(h >> 8) / 8_388_608.0 - 1.0
    };
    let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let plane = |dz: i64| {
        lerp(
            lerp(corner(0, 0, dz), corner(1, 0, dz), u[0]),
            lerp(corner(0, 1, dz), corner(1, 1, dz), u[0]),
            u[1],
        )
    };
    lerp(plane(0), plane(1), u[2])
}

/// Distance from the camera within which every point lies in a drawn chunk of `level` or finer:
/// a node of the next level splits within `lod_radius_chunks` of its own extent (D20).
pub fn level_coverage_m(lod_radius_chunks: f64, voxel_m: f64, level: u32) -> f64 {
    lod_radius_chunks * crate::CHUNK_SIZE as f64 * voxel_m * f64::from(1u32 << (level + 1).min(30))
}

/// Share of the trees each octree level's chunks scatter (M4.8 V): every tree up to
/// `FloraParams::max_levels[0]`, then up to `FloraParams::far_tree_level` the trees kept at the
/// nearest distance from the camera a drawn chunk of the level can have (the coverage of the
/// level below), so the cull's thinning by distance never asks for a tree its chunk lacks;
/// none above. The far subset depends on the octree's radius, a choice of how the world is
/// drawn, not on what grows (D5).
pub fn level_keep(
    params: &crate::FloraParams,
    lod_radius_chunks: f64,
    voxel_m: f64,
) -> [f64; MAX_SCATTER_LEVEL + 1] {
    std::array::from_fn(|level| {
        let level = level as u32;
        if level <= params.max_levels[0] {
            1.0
        } else if level <= params.far_tree_level {
            far_tree_keep(
                level_coverage_m(lod_radius_chunks, voxel_m, level - 1),
                params.far_thin_from_m,
                params.far_tree_keep_min,
            )
        } else {
            0.0
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_thinning_spreads_the_kept_trees_over_the_turns_and_keeps_its_levels_consistent() {
        // Any share keeps about that share of the 256 yaws, spread over every quarter turn.
        for keep in [0.1, 0.25, 0.3, 0.5, 0.9] {
            let kept: Vec<u8> = (0..=255u8).filter(|&y| thin_roll(y) < keep).collect();
            assert!((kept.len() as f64 - 256.0 * keep).abs() <= 1.0, "{keep}");
            for quarter in 0..4u8 {
                assert!(kept.iter().any(|y| y / 64 == quarter), "{keep} {quarter}");
            }
        }
        assert_eq!(far_tree_keep(10.0, 300.0, 0.3), 1.0);
        assert_eq!(far_tree_keep(600.0, 300.0, 0.3), 0.5);
        assert_eq!(far_tree_keep(5000.0, 300.0, 0.3), 0.3);
        let params = crate::FloraParams::default();
        let keep = level_keep(&params, 4.0, 1.0);
        assert_eq!(keep[..3], [1.0, 1.0, 1.0]);
        assert_eq!(level_coverage_m(4.0, 1.0, 2), 1024.0);
        // A chunk of level 3 is drawn no nearer than 1,024 m, where the cull keeps 300 / 1,024.
        assert!((keep[3] - 300.0 / 1024.0).abs() < 1e-12);
        assert_eq!(keep[4], 0.25);
        assert_eq!(keep[5], 0.0);
        // The cull never wants more at a drawn chunk's distance than the chunk scattered.
        for level in 3..=4u32 {
            let near = level_coverage_m(4.0, 1.0, level - 1);
            for d in [near, near * 1.5, near * 4.0] {
                assert!(far_tree_keep(d, 300.0, 0.25) <= keep[level as usize] + 1e-12);
            }
        }
    }

    #[test]
    fn ground_plants_thin_to_nothing_without_a_step() {
        for (full, range) in [(5.0, 100.0), (45.0, 250.0), (90.0, 250.0), (500.0, 120.0)] {
            assert_eq!(ground_keep(0.0, full, range), 1.0);
            assert_eq!(ground_keep(range, full, range), 0.0);
            assert_eq!(ground_keep(range * 2.0, full, range), 0.0);
            let mut last = 1.0;
            for i in 1..=1000 {
                let k = ground_keep(range * f64::from(i) / 1000.0, full, range);
                assert!(k <= last + 1e-12 && last - k < 0.02, "{full} {range} {i}");
                last = k;
            }
        }
        assert_eq!(ground_keep(10.0, 40.0, 0.0), 0.0);
        assert_eq!(ground_cover_drawn(1.0), 1.0);
        assert_eq!(ground_cover_drawn(0.0), 0.0);
        // Everything within the full distance: the disc's area.
        let all = ground_drawn_at_most(1.0, 500.0, 100.0);
        assert!(all < std::f64::consts::PI * 1.0e4 && all > 0.4 * std::f64::consts::PI * 1.0e4);
        assert!(ground_drawn_at_most(1.0, 20.0, 100.0) < all);
    }

    #[test]
    fn no_ground_plant_changes_size_in_a_step() {
        for yaw in 0..=255u8 {
            let roll = thin_roll(yaw);
            assert_eq!(ground_scale(roll, 1.0), 1.0);
            // Next to the full distance every plant is still whole, the last to go included.
            assert!(
                (ground_scale(roll, 1.0 - 1e-6) - 1.0).abs() < 1e-3,
                "{roll}"
            );
            assert!(ground_scale(roll, roll + 1e-6) < 1e-3, "{roll}");
            assert_eq!(ground_scale(roll, roll), 0.0);
            // Steps small against the way from 1 to the roll and against the shrinking's band.
            let (mut keep, mut last) = (1.0, 1.0);
            while keep > roll {
                keep -= ((1.0 - roll) / 400.0).min(keep * GROUND_SHRINK / 100.0);
                let scale = ground_scale(roll, keep);
                assert!(
                    (scale - last).abs() < 0.05,
                    "{roll} {keep}: {last} to {scale}"
                );
                last = scale;
            }
        }
    }

    #[test]
    fn the_drift_noise_repeats_over_its_period_and_splits_the_colours_evenly() {
        let mut bands = [0u32; 4];
        for i in 0..20_000 {
            let p = [f64::from(i) * 17.3, f64::from(i) * 5.1 - 9000.0, 333.0];
            let v = drift_noise(7, p, DRIFT_COLOUR_CELL_M);
            assert!((-1.0..=1.0).contains(&v));
            let q = [p[0] + DRIFT_PERIOD_M, p[1] - DRIFT_PERIOD_M, p[2]];
            assert!((v - drift_noise(7, q, DRIFT_COLOUR_CELL_M)).abs() < 1e-6);
            bands[DRIFT_COLOUR_STEPS.iter().filter(|&&s| v > s).count()] += 1;
        }
        for b in bands {
            assert!((3_000..7_500).contains(&b), "{bands:?}");
        }
        assert_ne!(
            drift_noise(7, [5.0; 3], DRIFT_CELL_M),
            drift_noise(8, [5.0; 3], DRIFT_CELL_M)
        );
    }

    #[test]
    fn instance_fields_round_trip() {
        let f = InstanceFields {
            position: [0, 65535, 31_000],
            model: 200,
            yaw: 255,
            scale: 64,
            moisture: 15,
            warmth: 3,
            jitter: 2,
        };
        let p = PackedInstance::new(f);
        assert_eq!(p.fields(), f);
        let b = p.with_batch(4321);
        assert_eq!(b.batch(), 4321);
        assert_eq!(b.fields(), f);
        assert_eq!(b.model(), 200);
        assert_eq!(b.scale(), 1.0);
        assert_eq!(size_of::<PackedInstance>(), 12);
    }

    #[test]
    fn tint_saturates() {
        let p = PackedInstance::new(InstanceFields {
            moisture: 99,
            warmth: 9,
            jitter: 9,
            ..Default::default()
        });
        let f = p.fields();
        assert_eq!((f.moisture, f.warmth, f.jitter), (15, 3, 3));
    }

    #[test]
    fn model_vertex_round_trips_and_clamps() {
        let v = ModelVertex::new([1023, 4095, 0], 5, [10, 200, 30], 0b1_0101);
        assert_eq!(v.position(), [1023, 4095, 0]);
        assert_eq!(v.face(), 5);
        assert_eq!(v.rgb(), [10, 200, 30]);
        assert_eq!(v.class(), 0b1_0101);
        let c = ModelVertex::new([5000, 9000, 2000], 9, [0; 3], 0xFF);
        assert_eq!(c.position(), [1023, 4095, 1023]);
        assert_eq!(c.face(), 5);
        assert_eq!(c.class(), 0x1F);
        assert_eq!(size_of::<ModelVertex>(), 8);
    }
}
