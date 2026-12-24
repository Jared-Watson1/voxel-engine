//! The ground of lakes and salt flats at the near levels (D56, D62). The atlas carries a lake as
//! a handful of vertices under one level, about a kilometre apart; the node function here calms
//! the shape noise on the bed, gives the shore a shelf and a drop, raises the bed of a frozen
//! lake to its level (walkable ice, so every level, the far map and the vegetation read the same
//! ground) and lays a salt flat level. Everything is a continuous function of the atlas place
//! and the node's height.

use glam::DVec3;
use vx_voxel::Material;

use super::{Climate, PlanetSampler, StencilMemo, atlas_cell, smoothstep};
use crate::atlas::{LakeCode, LakeGround, PlanetAtlas};
use crate::cubemap::CubeFace;

/// Snow on the salt flat's layer: the terrain pass tints snow in the warm to salt, since no
/// snow lies there, which spares a material id and its interpolant in the pass (D34).
const SALT: Material = Material::SNOW;

/// Share of the height over the level that a salt flat keeps in its middle.
const SALT_RELIEF: f64 = 0.03;
/// Height over the ice level up to which the ground of a frozen lake is ice, and under it, where
/// the rise of the bed fades at the edge, metres. The detail noise lies within both.
const ICE_BAND_M: f64 = 0.35;
/// Height of the ground over the level at the border of the cells of a lake, metres.
const BANK_M: f64 = 1.0;
/// Share of a lake cell's corners off the lake from which the ground rises to the bank.
const SHORE_FROM: f64 = 0.6;
/// Wavelength of the noise that lays snow on the ice and frays the edge of the salt, metres.
const PATCH_WAVELENGTH_M: f64 = 90.0;
/// The noise value above which snow covers the ice at the snow temperature, its fall for each
/// degree colder, and its limits.
const SNOW_PATCH_FROM: f64 = 0.3;
const SNOW_PATCH_PER_C: f64 = 0.08;
const SNOW_PATCH_RANGE: (f64, f64) = (-0.25, 0.55);
/// Bilinear share of a playa's corners at its edge, and how far the noise moves it.
const SALT_EDGE: f64 = 0.5;
const SALT_FRAY: f64 = 0.4;
/// Share of the fraying from the broad noise, and its wavelength over the patches'.
const SALT_BROAD: f64 = 0.8;
const SALT_BROAD_SCALE: f64 = 9.0;
/// Moves the noise off the zeros of its lattice.
const NOISE_OFFSET_M: f64 = 7_919.0;

/// The lake corners of one mip 0 atlas cell, in the order `(i, j), (i + 1, j), (i, j + 1),
/// (i + 1, j + 1)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct LakeCell {
    corners: [Option<(LakeGround, f32)>; 4],
    any: bool,
}

impl LakeCell {
    pub(super) const NONE: Self = Self {
        corners: [None; 4],
        any: false,
    };

    /// The corners of cell `(i, j)` of `face`; `codes` is `PlanetAtlas::lake_nodes`.
    #[inline(always)]
    pub(super) fn read(
        atlas: &PlanetAtlas,
        codes: &[LakeCode],
        face: CubeFace,
        i: i32,
        j: i32,
    ) -> Self {
        if codes.is_empty() {
            return Self::NONE;
        }
        let first = atlas.elevation.index(face, i, j);
        let next = atlas.elevation.index(face, i, j + 1);
        let corners = [first, first + 1, next, next + 1].map(|k| {
            let (ground, lake) = codes[k].lake()?;
            Some((ground, atlas.hydro.lakes[lake].level_m))
        });
        Self {
            corners,
            any: corners.iter().any(Option::is_some),
        }
    }

    /// Whether corner `k` lies on ice or salt, which carry no detail noise.
    pub(super) fn is_level(&self, k: usize) -> bool {
        matches!(
            self.corners[k],
            Some((LakeGround::Ice | LakeGround::Salt, _))
        )
    }

    /// The level of the ice of the cell, `f64::MIN` without any.
    pub(super) fn ice_m(&self) -> f64 {
        self.corners
            .iter()
            .flatten()
            .filter(|c| c.0 == LakeGround::Ice)
            .fold(f64::MIN, |a, c| a.max(f64::from(c.1)))
    }

    /// 1 at the corners on a salt flat, 0 elsewhere.
    pub(super) fn salt(&self) -> [f64; 4] {
        self.corners
            .map(|c| f64::from(u8::from(c.is_some_and(|c| c.0 == LakeGround::Salt))))
    }
}

/// The lakes around one node: the bilinear share of the corners on water, ice, salt and the
/// shore of water or ice, and the mean level of each.
#[derive(Debug, Clone, Copy)]
pub(super) struct LakeNode {
    share: [f64; 4],
    level_m: [f64; 4],
}

impl LakeNode {
    pub(super) const NONE: Self = Self {
        share: [0.0; 4],
        level_m: [0.0; 4],
    };

    fn is_none(&self) -> bool {
        self.share == [0.0; 4]
    }
}

impl PlanetSampler {
    /// The lakes around the node at grid place `(gx, gy)` of `face`.
    #[inline(always)]
    pub(super) fn lake_node(
        &self,
        face: CubeFace,
        gx: f64,
        gy: f64,
        memo: &mut StencilMemo,
    ) -> LakeNode {
        let n0 = f64::from(self.atlas.cells_per_face());
        let (i, s) = atlas_cell(gx, n0);
        let (j, t) = atlas_cell(gy, n0);
        let cell = memo.lake(&self.atlas, &self.lake_nodes, face, i, j);
        if !cell.any {
            return LakeNode::NONE;
        }
        let weights = [(1.0 - s) * (1.0 - t), s * (1.0 - t), (1.0 - s) * t, s * t];
        let mut node = LakeNode::NONE;
        for (corner, w) in cell.corners.iter().zip(weights) {
            if let Some((ground, level)) = corner {
                let k = *ground as usize;
                node.share[k] += w;
                node.level_m[k] += w * f64::from(*level);
            }
        }
        for k in 0..4 {
            if node.share[k] > 0.0 {
                node.level_m[k] /= node.share[k];
            }
        }
        node
    }

    /// Factor on the shape noise and the erosion filter at a node: 1 off lakes, falling to
    /// `lake_bed_noise` on their beds, so the shore keeps its bays and the bed is calm.
    #[inline(always)]
    pub(super) fn lake_noise_share(&self, node: &LakeNode) -> f64 {
        let share = (node.share[0] + node.share[1] + node.share[2]).min(1.0);
        1.0 - (1.0 - self.params.terrain.lake_bed_noise) * smoothstep(share)
    }

    /// The node's elevation and noise after the lakes shaped the ground they add up to.
    #[inline(always)]
    pub(super) fn lake_bed(&self, node: &LakeNode, elevation: f64, noise: f64) -> (f64, f64) {
        if node.is_none() {
            return (elevation, noise);
        }
        let t = &self.params.terrain;
        let [water, ice, salt, shore] = node.share;
        let (mut elevation, mut noise) = (elevation, noise);
        let depth = node.level_m[LakeGround::Water as usize] - (elevation + noise);
        if water > 0.0 && depth > t.lake_shelf_m && t.lake_drop_m > 0.0 {
            elevation -= t.lake_drop_m
                * smoothstep((depth - t.lake_shelf_m) / t.lake_drop_m)
                * smoothstep(2.0 * water);
        }
        // Moves the ground towards a level by `share`, elevation and noise alike, so the river
        // carve, which fades the noise, finds the same ground.
        let mut level_to = |level: f64, share: f64| {
            elevation += (level - elevation) * share;
            noise *= 1.0 - share;
        };
        if salt > 0.0 {
            level_to(
                node.level_m[LakeGround::Salt as usize],
                (1.0 - SALT_RELIEF) * smoothstep(1.3 * salt),
            );
        }
        if ice > 0.0 {
            let level = node.level_m[LakeGround::Ice as usize];
            let depth = level - (elevation + noise);
            if depth > 0.0 {
                // The bed rises to the level exactly; the noise leaves with it over the first
                // metre of depth, where the two sum to the level either way.
                let rise = smoothstep(3.0 * ice);
                let ground = elevation + noise + depth * rise;
                noise *= 1.0 - rise * depth.min(1.0);
                elevation = ground - noise;
            }
        }
        // Standing water ends at the border of the cells with a lake corner, so the noise may not
        // take the ground under the level there: a bank as high as the lake and a little more,
        // in a dry cell falling off with its distance from the lake's.
        if shore > SHORE_FROM || (shore > 0.0 && water + ice == 0.0) {
            let bank = node.level_m[LakeGround::Shore as usize] + BANK_M - (elevation + noise);
            let share = if water + ice > 0.0 {
                (shore - SHORE_FROM) / (1.0 - SHORE_FROM)
            } else {
                shore
            };
            elevation += bank.max(0.0) * smoothstep(share);
        }
        (elevation, noise)
    }

    /// The surface material of a frozen lake or a salt flat at body fixed `p`, `h_m` above the
    /// mean radius, `None` off them: ice with patches of snow, more of it in the cold, and salt
    /// with a frayed edge. `slack_m` is how far `h_m` may lie from the ground itself.
    pub(crate) fn lake_floor_material(
        &self,
        climate: &Climate,
        p: DVec3,
        h_m: f64,
        slack_m: f64,
    ) -> Option<Material> {
        if let Some(ice) = climate.ice_m()
            && (h_m - ice).abs() < ICE_BAND_M + slack_m
        {
            let over_c = climate.sea_level_c()
                - self.lapse_c_per_m * h_m.max(0.0)
                - self.params.atlas.snow_temperature_c;
            let from = (SNOW_PATCH_FROM + SNOW_PATCH_PER_C * over_c)
                .clamp(SNOW_PATCH_RANGE.0, SNOW_PATCH_RANGE.1);
            return Some(if self.lake_noise(p) > from {
                Material::SNOW
            } else {
                Material::ICE
            });
        }
        let salt = climate.salt();
        if salt <= SALT_EDGE - SALT_FRAY {
            return None;
        }
        let noise = SALT_BROAD * self.lake_noise(p * (1.0 / SALT_BROAD_SCALE))
            + (1.0 - SALT_BROAD) * self.lake_noise(p);
        let edge = SALT_EDGE + SALT_FRAY * noise;
        (salt > edge).then_some(SALT)
    }

    fn lake_noise(&self, p: DVec3) -> f64 {
        let scale = self.params.terrain.patch_wavelength_m / PATCH_WAVELENGTH_M;
        self.patch_noise_lanes([p * scale + NOISE_OFFSET_M; 4])[0].clamp(-1.0, 1.0)
    }

    /// Height over standing water at `level_m` up to which gentle ground is a beach: the sea's,
    /// at level 0, or a lake's.
    #[inline(always)]
    pub(crate) fn beach_height_m(&self, level_m: f64) -> f64 {
        let t = &self.params.terrain;
        if level_m == 0.0 {
            t.beach_height_m
        } else {
            t.lake_beach_height_m
        }
    }
}
