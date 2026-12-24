//! The surface the vegetation stands on (D59): a child module of `planet` so it can reuse the
//! node function, the carve and the detail term without widening their visibility.
//!
//! A plant's place must not depend on the level of the chunk that scatters it, or trees would
//! jump at every level switch (rule 6). [`PlanetSampler::flora_surface_lanes`] therefore
//! evaluates the level 0 surface directly, as [`PlanetSampler::height_m`] does (the node function
//! at the direction with every octave and the carve, no grid), and moves the point onto the zero
//! set of the level 0 signed distance with two fixed point steps of the detail term, so the
//! result is the same whichever chunk asks. [`PlanetSampler::flora_level_radius_m`] reads a
//! level's node grid through the shared tile cache, a cheap estimate for candidates beyond a
//! chunk's samples.

use glam::DVec3;

use super::{
    CarveMemo, CarveSegment, ClimateMemo, Evaluated, NodeHydro, PlanetSampler, RiverCode,
    SLOPE_FACTOR_MIN, StencilMemo, atlas_cell, grid_from_gnomonic, locate, map_inv_denominator,
};
use crate::simplex::LANES;

/// The level 0 surface along one direction.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FloraSurface {
    /// The point on the surface, body fixed metres.
    pub(crate) p: DVec3,
    /// Rise over run of the node function.
    pub(crate) slope: f64,
    /// Unit surface normal of the node function where the gradient is known, else the radial up.
    pub(crate) normal: DVec3,
    /// The erosion filter's ridge value at the direction (D54): -1 in gullies to 1 on spurs.
    pub(crate) ridge: f64,
}

/// Memos of one scatter: exact copies of atlas stencils, river segments and climate cells, so
/// results never depend on them.
pub(crate) struct FloraSurfaceMemo {
    stencil: StencilMemo,
    carve: CarveMemo,
    segments: Vec<CarveSegment>,
    pub(crate) climate: ClimateMemo,
}

impl FloraSurfaceMemo {
    pub(crate) fn new() -> Self {
        Self {
            stencil: StencilMemo::new(),
            carve: CarveMemo::default(),
            segments: Vec::new(),
            climate: ClimateMemo::new(super::FILL_CLIMATE_SIDE),
        }
    }
}

/// Two unit tangents of the unit direction `d`, a pure function of `d`.
#[inline]
pub(crate) fn tangents(d: DVec3) -> (DVec3, DVec3) {
    let axis = if d.y.abs() < 0.9 { DVec3::Y } else { DVec3::X };
    let e1 = axis.cross(d).normalize();
    (e1, d.cross(e1))
}

impl PlanetSampler {
    /// Level 0 node heights (every octave of the shape noise and the erosion filter, the carve,
    /// no grid) at four unit directions, as [`PlanetSampler::height_m`] evaluates them.
    fn node_heights_lanes(
        &self,
        dirs: &[DVec3; LANES],
        memo: &mut FloraSurfaceMemo,
    ) -> ([f64; LANES], [f32; LANES]) {
        let lv = self.level(0);
        let mut elevation = [0.0; LANES];
        let mut scale = [0.0; LANES];
        let mut lakes = [None; LANES];
        let mut weights = [crate::height::ShapeWeights::SMOOTH; LANES];
        let mut cells = [(0u8, 0i32, 0i32); LANES];
        let mut places = [(0u8, 0.0f64, 0.0f64); LANES];
        let mut hydro = [NodeHydro::NONE; LANES];
        let n0 = f64::from(self.atlas.cells_per_face());
        for (l, d) in dirs.iter().enumerate() {
            let (face, x, y) = locate(*d);
            let gx = grid_from_gnomonic(x, map_inv_denominator(x));
            let gy = grid_from_gnomonic(y, map_inv_denominator(y));
            let (e, s, w) = self.atlas_base(&lv, face, gx, gy, &mut memo.stencil);
            elevation[l] = e;
            lakes[l] = self.lake_node(face, gx, gy, &mut memo.stencil);
            scale[l] = s * lakes[l].as_ref().map_or(1.0, |n| self.lake_noise_share(n));
            weights[l] = w;
            if self.filter.is_active() {
                hydro[l] = self.atlas_hydro(face, gx, gy, &mut memo.stencil);
            }
            cells[l] = (face, atlas_cell(gx, n0).0, atlas_cell(gy, n0).0);
            places[l] = (face, gx, gy);
        }
        // The octaves level 0 keeps (all of them at the defaults; at the ends of the wavelength
        // and octave ranges level 0 drops the ones under two node spacings).
        let (mut noise, ridge) =
            self.shaped_lanes(*dirs, lv.octaves, lv.filter_octaves, scale, weights, &hydro);
        let mut out = [0.0; LANES];
        for l in 0..LANES {
            let (face, gx, gy) = places[l];
            elevation[l] =
                self.landmark_elevation(&lv, face, gx, gy, dirs[l], elevation[l], noise[l]);
            if let Some(lake) = &lakes[l] {
                (elevation[l], noise[l]) = self.lake_bed(lake, elevation[l], noise[l]);
            }
            out[l] = elevation[l] + noise[l];
        }
        if !lv.rivers.carves {
            return (out, ridge);
        }
        for l in 0..LANES {
            let (face, i, j) = cells[l];
            let FloraSurfaceMemo {
                carve, segments, ..
            } = memo;
            segments.clear();
            self.gather_segments(
                &lv,
                &[(face, i, i, j, j)],
                dirs[l],
                dirs[l],
                segments,
                carve,
            );
            out[l] = self
                .carve_node(&lv, segments, dirs[l], elevation[l], noise[l])
                .0;
        }
        (out, ridge)
    }

    /// The level 0 surface along four unit directions, evaluated directly (see the module
    /// documentation): the node heights at the directions and one metre to each side give the
    /// slope and the normal, then two fixed point steps of the detail term over the slope factor
    /// move the point onto the zero set of the level 0 signed distance.
    pub(crate) fn flora_surface_lanes(
        &self,
        dirs: &[DVec3; LANES],
        memo: &mut FloraSurfaceMemo,
    ) -> [FloraSurface; LANES] {
        let radius = self.radius_m;
        let step = 1.0 / radius;
        let tangent: [(DVec3, DVec3); LANES] = std::array::from_fn(|l| tangents(dirs[l]));
        let along = |k: usize| -> [DVec3; LANES] {
            std::array::from_fn(|l| {
                let t = if k == 0 { tangent[l].0 } else { tangent[l].1 };
                (dirs[l] + t * step).normalize()
            })
        };
        let (h0, ridge) = self.node_heights_lanes(dirs, memo);
        let (h1, _) = self.node_heights_lanes(&along(0), memo);
        let (h2, _) = self.node_heights_lanes(&along(1), memo);
        let mut out = [FloraSurface {
            p: DVec3::ZERO,
            slope: 0.0,
            normal: DVec3::Y,
            ridge: 0.0,
        }; LANES];
        let mut r = [0.0; LANES];
        let mut evaluated: [Option<Evaluated>; LANES] = [None; LANES];
        for l in 0..LANES {
            let d = dirs[l];
            let (gx, gy) = (h1[l] - h0[l], h2[l] - h0[l]);
            let slope_sq = gx * gx + gy * gy;
            let normal = (d - tangent[l].0 * gx - tangent[l].1 * gy).normalize();
            r[l] = radius + h0[l];
            let point = self.atlas_point_at(d);
            out[l] = FloraSurface {
                p: d * r[l],
                slope: slope_sq.sqrt(),
                normal,
                ridge: f64::from(ridge[l]),
            };
            let mut e = Evaluated {
                h_m: h0[l],
                slope_sq,
                base_m: 0.0,
                point,
                detail_scale: 1.0,
                river: RiverCode::NONE,
            };
            e.detail_scale = self.detail_scale(&e, &mut memo.climate);
            evaluated[l] = Some(e);
        }
        if self.level(0).detail {
            for _ in 0..2 {
                let ps: [DVec3; LANES] = std::array::from_fn(|l| dirs[l] * r[l]);
                let detail = self.noise.detail_lanes(ps);
                for l in 0..LANES {
                    let Some(e) = &evaluated[l] else { continue };
                    let factor = (1.0 / (1.0 + e.slope_sq).sqrt()).max(SLOPE_FACTOR_MIN);
                    let term = self.detail_term(e, ps[l], detail[l]);
                    r[l] = radius + h0[l] - term / factor;
                }
            }
            for l in 0..LANES {
                out[l].p = dirs[l] * r[l];
            }
        }
        out
    }

    /// Distance from the centre of level `level`'s node grid surface along the unit direction
    /// `dir`, through the shared tile cache and without the detail term: where the chunks of
    /// that level draw the surface, within the level gaps of level 0's.
    pub(crate) fn flora_level_radius_m(
        &self,
        level: u8,
        dir: DVec3,
        memo: &mut FloraSurfaceMemo,
    ) -> f64 {
        let lv = self.level(level);
        let carve = &mut memo.carve;
        let e = self.evaluate(&lv, dir * self.radius_m, &mut |face, i, j| {
            self.stencil_from_cache(&lv, face, i, j, carve)
        });
        self.radius_m + e.h_m
    }

    /// Whether a river's valley may reach the box `lo` to `hi`: a segment is listed in an atlas
    /// cell around the cells of its corners' directions (one cell either way, as the carve's
    /// gather does). Where none is, [`PlanetSampler::river_at`] is `None` all over the box.
    pub(crate) fn flora_rivers_near(&self, lo: DVec3, hi: DVec3) -> bool {
        let n = self.atlas.cells_per_face();
        let last = n as i32 - 1;
        let index = |g: f64| (crate::atlas::grid_u(g, n).floor() as i32).clamp(0, last);
        let mut ranges: Vec<(u8, i32, i32, i32, i32)> = Vec::new();
        for k in 0..8 {
            let c = DVec3::new(
                if k & 1 == 0 { lo.x } else { hi.x },
                if k & 2 == 0 { lo.y } else { hi.y },
                if k & 4 == 0 { lo.z } else { hi.z },
            );
            let (face, x, y) = locate(c);
            let (i, j) = (index(x), index(y));
            match ranges.iter_mut().find(|r| r.0 == face) {
                Some(r) => *r = (face, r.1.min(i), r.2.max(i), r.3.min(j), r.4.max(j)),
                None => ranges.push((face, i, i, j, j)),
            }
        }
        ranges.iter().any(|&(face, i_lo, i_hi, j_lo, j_hi)| {
            (j_lo - 1..=j_hi + 1)
                .any(|j| (i_lo - 1..=i_hi + 1).any(|i| !self.rivers_near(face, i, j).is_empty()))
        })
    }
}
