//! The landmark hooks of the planet sampler (D68): the height term joined to the node function,
//! the bounded signed distance term joined to the field, and the material term. Every hook is
//! a pure function of the landmark and the position, so chunks, transition slabs and
//! [`PlanetSampler::sample`] agree bit for bit.
//!
//! The hooks run at the levels whose node function reads the mip 0 atlas (`Level::mip == 0`):
//! coarser levels read the box filtered mips, which hold the landmarks' atlas blur.

use glam::DVec3;
use vx_voxel::Material;

use super::{
    AtlasPoint, Evaluated, Level, PlanetSampler, atlas_cell, catmull_rom_weights,
    interpolate_stencil,
};
use crate::cubemap::CubeFace;
use crate::landmark::{MaterialQuery, SdfTerm};

impl PlanetSampler {
    /// The node's atlas elevation with the landmarks' own height terms in place of the
    /// interpolant of what they wrote into the atlas (D68): `elevation - written + sum of
    /// height_term(ground = elevation - written + noise)`. `elevation` is the level's atlas
    /// interpolant at grid place `(gx, gy)` of `face`, `noise` the node's shape noise and erosion
    /// filter; the carve runs after, so rivers cut through the form. Unchanged off the
    /// footprints and at levels that read a coarse mip.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn landmark_elevation(
        &self,
        lv: &Level,
        face: CubeFace,
        gx: f64,
        gy: f64,
        dir: DVec3,
        elevation: f64,
        noise: f64,
    ) -> f64 {
        if lv.mip != 0 {
            return elevation;
        }
        let table = self.atlas.landmarks();
        let n0 = f64::from(self.atlas.cells_per_face());
        let (i, s) = atlas_cell(gx, n0);
        let (j, t) = atlas_cell(gy, n0);
        let ids = table.near_cell(face, i, j);
        if ids.is_empty() {
            return elevation;
        }
        let stencil = self.atlas.geology.landmark_m.stencil(face, i, j);
        let written = interpolate_stencil(
            &stencil,
            &catmull_rom_weights(s).0,
            &catmull_rom_weights(t).0,
        );
        let ground = elevation - written;
        let unit = dir.normalize();
        let mut add = 0.0;
        for &id in ids {
            let lm = &table.landmarks[id as usize];
            let Some(recipe) = lm.kind.recipe() else {
                continue;
            };
            let at = lm.term_point(unit, self.radius_m, ground + noise);
            if at.distance_m < lm.footprint_m && unit.dot(lm.dir) > 0.0 {
                add += recipe.height_term(lm, &at);
            }
        }
        ground + add
    }

    /// The distance after the landmarks' signed distance terms at body fixed `p` and whether a
    /// union term decided it (the sample is rock of the landmark's own).
    #[inline]
    pub(super) fn landmark_sdf(
        &self,
        lv: &Level,
        point: &AtlasPoint,
        p: DVec3,
        distance_m: f64,
    ) -> (f64, bool) {
        if lv.mip != 0 || self.sdf_landmarks.is_empty() {
            return (distance_m, false);
        }
        let table = self.atlas.landmarks();
        let mut d = distance_m;
        let mut ours = false;
        for &id in table.near_cell(point.face, point.i, point.j) {
            let lm = &table.landmarks[id as usize];
            let Some(recipe) = lm.kind.recipe() else {
                continue;
            };
            let Some(b) = recipe.sdf_bounds(lm) else {
                continue;
            };
            let local = lm.to_local(p, self.radius_m);
            if (local - b.centre).length_squared() > b.radius_m * b.radius_m {
                continue;
            }
            match recipe.sdf_term(lm, local) {
                Some(SdfTerm::Union(t)) if t < d => {
                    d = t;
                    ours = t < 0.0;
                }
                Some(SdfTerm::Subtract(t)) if -t > d => {
                    d = -t;
                    ours = false;
                }
                _ => {}
            }
        }
        (d, ours)
    }

    /// Whether the box `lo` to `hi` (body fixed metres) meets the signed distance bounds of a
    /// landmark: such a box takes the exact per sample path of the fill (no early outs).
    pub(super) fn box_meets_landmark_sdf(&self, lv: &Level, lo: DVec3, hi: DVec3) -> bool {
        if lv.mip != 0 || self.sdf_landmarks.is_empty() {
            return false;
        }
        let table = self.atlas.landmarks();
        self.sdf_landmarks.iter().any(|&id| {
            let lm = &table.landmarks[id as usize];
            let Some(b) = lm.kind.recipe().and_then(|r| r.sdf_bounds(lm)) else {
                return false;
            };
            let c = lm.to_body(b.centre, self.radius_m);
            let nearest = c.clamp(lo, hi);
            (nearest - c).length_squared() <= b.radius_m * b.radius_m
        })
    }

    /// The material a landmark gives a solid sample, `None` to keep the terrain's.
    #[inline]
    pub(super) fn landmark_material(
        &self,
        lv: &Level,
        e: &Evaluated,
        p: DVec3,
        depth_m: f64,
        in_sdf: bool,
    ) -> Option<Material> {
        if lv.mip != 0 {
            return None;
        }
        let table = self.atlas.landmarks();
        let ids = table.near_cell(e.point.face, e.point.i, e.point.j);
        if ids.is_empty() {
            return None;
        }
        let unit = p.normalize();
        for &id in ids {
            let lm = &table.landmarks[id as usize];
            let Some(recipe) = lm.kind.recipe() else {
                continue;
            };
            let at = lm.term_point(unit, self.radius_m, e.h_m);
            if at.distance_m >= lm.footprint_m || unit.dot(lm.dir) <= 0.0 {
                continue;
            }
            let q = MaterialQuery {
                at,
                depth_m,
                slope: e.slope_sq.sqrt(),
                in_sdf,
            };
            if let Some(m) = recipe.material_term(lm, &q) {
                return Some(m);
            }
        }
        None
    }

    /// The material of a solid sample: a landmark's where one gives it, except where the
    /// terrain's own rule lays snow or ice (a recipe's rock and ash take the climate's snow
    /// cap), else the terrain's.
    #[inline]
    pub(super) fn landmark_or_terrain_material(
        &self,
        lv: &Level,
        e: &Evaluated,
        p: DVec3,
        depth_m: f64,
        in_sdf: bool,
        memo: &mut super::ClimateMemo,
    ) -> Material {
        match self.landmark_material(lv, e, p, depth_m, in_sdf) {
            Some(m) => match self.material(lv, e, p, depth_m, memo) {
                cold @ (Material::SNOW | Material::ICE) => cold,
                _ => m,
            },
            None => self.material(lv, e, p, depth_m, memo),
        }
    }

    /// Whether a landmark makes the surface at body fixed `p` bare rock or scree (its material
    /// term at the surface): the vegetation's scatter and far canopy skip such ground (D59).
    pub(crate) fn landmark_bare_at(&self, p: DVec3) -> bool {
        matches!(
            self.landmark_surface_material(p, 0.0),
            Some(Material::ROCK | Material::GRAVEL | Material::RED_ROCK | Material::BASALT)
        )
    }

    /// The material a landmark gives the surface at body fixed `p` with slope `slope` (rise over
    /// run), `None` for the terrain's own: what [`Self::landmark_material`] answers at depth
    /// zero, for the callers without a level (the vegetation and the planet surface map).
    pub(crate) fn landmark_surface_material(&self, p: DVec3, slope: f64) -> Option<Material> {
        let table = self.atlas.landmarks();
        if table.is_empty() {
            return None;
        }
        let point = self.atlas_point_at(p);
        let ids = table.near_cell(point.face, point.i, point.j);
        if ids.is_empty() {
            return None;
        }
        let unit = p.normalize();
        let ground_m = p.length() - self.radius_m;
        ids.iter().find_map(|&id| {
            let lm = &table.landmarks[id as usize];
            let recipe = lm.kind.recipe()?;
            let at = lm.term_point(unit, self.radius_m, ground_m);
            if at.distance_m >= lm.footprint_m || unit.dot(lm.dir) <= 0.0 {
                return None;
            }
            let q = MaterialQuery {
                at,
                depth_m: 0.0,
                slope,
                in_sdf: false,
            };
            recipe.material_term(lm, &q)
        })
    }

    /// Ids of the landmarks with a signed distance term, in id order.
    pub(super) fn sdf_landmark_ids(atlas: &crate::PlanetAtlas) -> Vec<u32> {
        atlas
            .landmarks()
            .landmarks()
            .iter()
            .filter(|lm| lm.kind.recipe().and_then(|r| r.sdf_bounds(lm)).is_some())
            .map(|lm| lm.id)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use glam::{DVec3, IVec3};
    use vx_core::{AtlasParams, PlanetParams, WorldConfig, WorldPos};
    use vx_voxel::{Chunk, ChunkKey, Material};

    use crate::PlanetAtlas;
    use crate::landmark::{LandmarkKind, LandmarkParams, atlas_with_landmarks};
    use crate::rock::RockFamily;
    use crate::seed::splitmix64;

    use super::super::PlanetSampler;

    const SEED: u64 = 1;
    const HEIGHT_M: f64 = 800.0;
    const RADIUS_M: f64 = 6_000.0;

    fn params() -> PlanetParams {
        PlanetParams {
            atlas: AtlasParams {
                cells_per_face: 256,
                ..AtlasParams::default()
            },
            ..PlanetParams::default()
        }
    }

    /// A direction on low, flat placeholder land.
    fn plain(atlas: &PlanetAtlas) -> DVec3 {
        (0..20_000u64)
            .map(|k| {
                let a = splitmix64(k);
                let b = splitmix64(a);
                let c = splitmix64(b);
                let u = |x: u64| (x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
                DVec3::new(u(a), u(b), u(c)).normalize_or(DVec3::Y)
            })
            .find(|&d| {
                let e = atlas.elevation_m(d);
                let (east, north) = (d.cross(DVec3::Y).normalize(), DVec3::Y);
                let ring = [east, -east, north, -north]
                    .map(|t| atlas.elevation_m((d + t * (4.0 * RADIUS_M / 600_000.0)).normalize()));
                (150.0..700.0).contains(&e) && ring.iter().all(|r| (r - e).abs() < 150.0)
            })
            .expect("a plain on the placeholder")
    }

    fn values(tor: f32, count: f32) -> LandmarkParams {
        let mut v = [0.0f32; 16];
        v[0] = HEIGHT_M as f32;
        v[1] = RADIUS_M as f32;
        v[2] = 1.2;
        v[3] = 0.6;
        v[4] = 0.8;
        v[5] = 4.0;
        v[6] = count;
        v[7] = 12.0;
        v[8] = tor;
        v[9] = f32::from(RockFamily::Granite as u8);
        v[11] = 1000.0;
        LandmarkParams {
            seed: 77,
            values: v,
        }
    }

    fn samplers(tor: f32) -> (PlanetSampler, PlanetSampler, DVec3) {
        let p = params();
        let base = Arc::new(PlanetAtlas::placeholder(SEED, &p));
        let dir = plain(&base);
        let with = atlas_with_landmarks(
            SEED,
            &p,
            &[(
                LandmarkKind::Monolith,
                dir,
                RADIUS_M * 1.9,
                values(tor, 1.0),
            )],
        );
        (
            PlanetSampler::new(SEED, &p, 1.0, Arc::new(with)),
            PlanetSampler::new(SEED, &p, 1.0, base),
            dir,
        )
    }

    /// The dome rises to its height in the full detail height, in the node grids of levels 0
    /// and 6 within 2 % of it, in the atlas elevation the far levels read and at level 12; off
    /// the footprint nothing changes, bit for bit.
    #[test]
    fn a_monolith_appears_in_the_sampler_and_the_far_levels() {
        let (s, plain_s, dir) = samplers(0.0);
        let lm = s.atlas.landmarks().landmarks()[0];
        let top = s.height_m(dir);
        assert!(
            top >= f64::from(lm.base_m) + 0.95 * HEIGHT_M,
            "top {top}, base {}",
            lm.base_m
        );
        for level in [0u8, 6] {
            let g = s.grid_height_m(level, dir);
            assert!(
                (g - top).abs() < 0.02 * HEIGHT_M,
                "level {level}: {g} against {top}"
            );
        }
        let raised = s.atlas.elevation_m(dir) - plain_s.atlas.elevation_m(dir);
        assert!(raised > 0.5 * HEIGHT_M, "atlas raised by {raised}");
        let far = s.grid_height_m(12, dir) - plain_s.grid_height_m(12, dir);
        assert!(far > 0.25 * HEIGHT_M, "level 12 raised by {far}");
        let (east, _) = lm.frame();
        for k in [3.0, 5.0] {
            let away = (dir * 600_000.0 + east * (k * lm.footprint_m)).normalize();
            assert_eq!(s.height_m(away).to_bits(), plain_s.height_m(away).to_bits());
            assert_eq!(
                s.grid_height_m(0, away).to_bits(),
                plain_s.grid_height_m(0, away).to_bits()
            );
        }
        // Bare rock on the dome (or the climate's snow over it, which takes the recipe's rock).
        let p = dir * (600_000.0 + top - 0.5);
        let m = s.sample(p, 0).1;
        assert!(matches!(m, Material::ROCK | Material::SNOW), "{m:?}");
    }

    /// The surface pyramid widens inside the footprint and nowhere else.
    #[test]
    fn bounds_widen_only_inside_footprints() {
        let (s, plain_s, dir) = samplers(0.0);
        let lm = s.atlas.landmarks().landmarks()[0];
        let n = s.atlas.cells_per_face() as i32;
        let cell_m = std::f64::consts::FRAC_PI_2 * 600_000.0 / f64::from(n);
        let mut inside = 0;
        for face in 0..6u8 {
            for j in 0..n {
                for i in 0..n {
                    let a = s.atlas.bounds_m(face, 0, i, j);
                    let b = plain_s.atlas.bounds_m(face, 0, i, j);
                    let d = crate::atlas::node_direction(face, n, i, j);
                    let gap = (d - lm.dir).length() * 600_000.0;
                    if gap > lm.footprint_m + 8.0 * cell_m {
                        assert_eq!(a, b, "cell {face} {i} {j} at {gap:.0} m");
                    } else if gap < 0.5 * cell_m + RADIUS_M * 0.3 {
                        inside += 1;
                        assert!(f64::from(a.1) >= f64::from(b.1) + HEIGHT_M, "{a:?} {b:?}");
                    }
                }
            }
        }
        assert!(inside > 0);
        let _ = dir;
    }

    /// With a tor on the summit, a chunk filled through the fast path equals the per sample
    /// field bit for bit, and the tor is rock above the dome.
    #[test]
    fn the_tor_is_bit_identical_in_chunks_and_samples() {
        let (s, _, _) = samplers(1.0);
        let lm = s.atlas.landmarks().landmarks()[0];
        assert!(!s.sdf_landmarks.is_empty());
        let summit = lm.to_body(DVec3::new(0.0, 0.0, HEIGHT_M + 1.0), 600_000.0);
        let (d, m) = s.sample(summit, 0);
        assert!(d < 0.0, "{d}");
        assert_eq!(m, Material::ROCK);
        let config = WorldConfig {
            voxel_size_m: 1.0,
            ..WorldConfig::default()
        };
        for level in [0u8, 1, 2] {
            let key = ChunkKey::containing_at(WorldPos::body_fixed(summit), level, &config);
            let mut fast = Chunk::new(key, 1.0);
            s.fill_chunk(&mut fast);
            let mut slow = Chunk::new(key, 1.0);
            slow.fill_from_with_material(|p| s.sample(p, key.level));
            assert!(
                fast.samples() == slow.samples(),
                "level {level}: the fast fill differs"
            );
            let _ = IVec3::ZERO;
        }
    }
}
