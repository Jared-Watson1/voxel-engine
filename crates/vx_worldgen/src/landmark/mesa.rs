//! The mesa recipe (D68, R1): a tableland under a hard caprock breaking by scarp retreat into
//! mesas, buttes and spires, or on wet ground with close joints into a forest of stone pillars.
//!
//! Process: where a hard bed caps soft ones, streams cut the cap into blocks along their
//! valleys and joints; the soft beds under the cap's edge weather and slump, the cap breaks off
//! in slabs and its cliff retreats, so each block shrinks from its edges while it keeps its
//! height ("the hard top layers of buttes, called caprock, resist weathering and erosion; as a
//! result, the formations stay about the same height as the original plateau or mesa",
//! <https://www.universetoday.com/73855/what-is-a-butte/>). A block wider than it is tall is a
//! mesa, one taller than it is wide a butte, and the last slender remnant a pinnacle ("a slender
//! isolated column of rock, often the erosional remnant of a butte", NPS Canyonlands glossary,
//! <https://home.nps.gov/cany/learn/nature/glossary.htm>). The retreat each block has suffered
//! is the stage: it grows with the province's age, with wetness and with closer joints, and
//! shrinks with a thicker caprock (more debris to remove per metre of retreat), and it grows
//! across the field from the side the scarp faces, so one field shows the whole sequence from a
//! dissected plateau through mesas and buttes to spires. On wet ground in a massive, closely
//! jointed sandstone the blocks are a joint spacing apart and the remnants are a forest of
//! pillars: Wulingyuan holds over 3,000 sandstone pillars up to about 350 m tall, at about 37.5
//! peaks per square kilometre (a mean spacing of about 160 m), with more peaks where its joint
//! sets cross (<https://en.wikipedia.org/wiki/Wulingyuan>; Guinness World Records, "Largest
//! concentration of sandstone pillars"; Yang et al. 2012, Environmental Earth Sciences).
//!
//! Calibration: the buttes of Monument Valley stand about 300 m over their plain (cliffs of the
//! De Chelly Sandstone over slopes of the Organ Rock Shale), mesas of the Colorado Plateau 100
//! to 600 m; `AtlasParams::mesa_height_m` (350) is the tallest at the reference gravity, scaled
//! by `1 / g` like the relief (D69) and capped at twice the configured height. The block size
//! (four to eight heights for mesas) and the stage factors are tuning, not a measured law.
//!
//! Stage: post hydrology (the dissection follows a drained land surface; sites avoid rivers).
//!
//! # Values
//!
//! [`LandmarkParams::values`]: 0 the caprock top plane at the centre (metres above the sea
//! level), 1 the height over the plain, 2 the block size (metres), 3 the retreat at the centre
//! (metres), 4 its gradient across the field (metres per metre), 5 the direction of that
//! gradient (0 to 4 around the diamond from east through north), 6 the warp of the blocks (share of the block size), 7 and 8 the
//! top plane's east and north gradients, 9 the crenulation of the cliffs (metres), 10 its
//! wavelength (metres, from the joint spacing), 11 to 15 a bit stream
//! ([`super::profile::BitWriter`]): the pillar flag, the block resistance jitter, the wall
//! style (soft slope, cliff slope, cliff limit, mean slope, dryness) and the bands.
//! [`LandmarkParams::seed`] seeds the blocks and the noise.

use std::cell::RefCell;
use std::rc::Rc;

use glam::{DVec2, DVec3};
use vx_core::PlanetParams;
use vx_voxel::Material;

use crate::geology::ProvinceKind;
use crate::rock::RockFamily;
use crate::seed::splitmix64;
use crate::simplex::open_simplex_2s_3d;

use super::profile::{
    Band, BitReader, BitWriter, WallProfile, WallStyle, dequantise, hash_unit, layered_column,
    quantise, read_bands, smooth01, stained, wall_material, write_bands, write_box_filtered,
};
use super::{
    AtlasView, ElevationGrid, Landmark, LandmarkKind, LandmarkParams, LandmarkSite, MaterialQuery,
    Recipe, RecipeStage, TermPoint,
};

/// The mesa recipe.
pub struct Mesa;

/// Radius at which counts and spacings hold.
const REFERENCE_RADIUS_M: f64 = 600_000.0;
/// Most mesa fields on a 600 km planet at density 1.
const MAX_COUNT: f64 = 6.0;
/// Least spacing of two fields at 600 km, metres.
const MIN_SPACING_M: f64 = 80_000.0;
/// Share of the vertices considered (a seeded thinning).
const CANDIDATE_SHARE: f64 = 0.05;
/// Steepest atlas slope of a site.
const SITE_SLOPE: f64 = 0.05;
/// Driest moisture a pillar forest grows in, wettest a mesa field keeps its bare walls in.
const PILLAR_MOISTURE: f64 = 0.55;
const MESA_MOISTURE: f64 = 0.5;
/// Warmest annual mean temperature (Celsius) under which pillars do not form (frost wedging
/// breaks thin pillars faster than they are cut).
const PILLAR_TEMPERATURE_C: f64 = 8.0;
/// Factor on the configured height that gravity may reach (D69).
const GRAVITY_CAP: f64 = 2.0;
/// Cliff height at the reference gravity, metres (see [`super::profile`]).
const CLIFF_LIMIT_M: f64 = 250.0;
/// Block size over height of a mesa field, and the range of the block size, metres.
const BLOCK_OVER_HEIGHT: (f64, f64) = (4.0, 8.0);
const BLOCK_RANGE_M: (f64, f64) = (500.0, 4000.0);
/// Pillar spacing range, metres (Wulingyuan's mean is about 160 m).
const PILLAR_SPACING_M: (f64, f64) = (110.0, 240.0);
/// Field radius in blocks and its range, metres.
const FIELD_BLOCKS: f64 = 4.5;
const FIELD_RANGE_M: (f64, f64) = (2500.0, 12_000.0);
/// Elongation of mesa blocks along the joints, and the joints' angle to the retreat direction.
const BLOCK_STRETCH: f64 = 1.4;
const JOINT_COS: f64 = 0.825_335_614_909_678_3;
const JOINT_SIN: f64 = 0.564_642_473_395_035_4;
/// Range of the stage over a mesa field: the share of a block's half width lost to retreat
/// rises by this much from the field's centre to its edge along the retreat direction.
const STAGE_SPREAD: f64 = 0.6;

#[derive(Debug, Clone)]
struct Form {
    top0: f64,
    height: f64,
    block: f64,
    retreat0: f64,
    retreat_gradient: f64,
    axis: DVec2,
    warp: f64,
    ge: f64,
    gn: f64,
    crenulation: f64,
    crenulation_m: f64,
    pillars: bool,
    jitter: f64,
    dryness: f64,
    bands: Vec<Band>,
    profile: WallProfile,
    run_total: f64,
    footprint: f64,
    seed: u64,
}

/// What a site stores besides the plain values.
#[derive(Debug, Clone, PartialEq)]
struct Bits {
    pillars: bool,
    jitter: f64,
    soft_slope: f64,
    cliff_slope: f64,
    cliff_limit: f64,
    mean_slope: f64,
    dryness: f64,
    bands: Vec<Band>,
}

impl Bits {
    fn write(&self, values: &mut [f32; 16]) -> Bits {
        let mut w = BitWriter::new(5);
        let mut out = self.clone();
        w.push(u64::from(self.pillars), 1);
        let mut q = |x: f64, lo: f64, hi: f64, bits: usize, slot: &mut f64| {
            let v = quantise(x, lo, hi, bits);
            w.push(v, bits);
            *slot = dequantise(v, lo, hi, bits);
        };
        q(self.jitter, 0.0, 0.6, 5, &mut out.jitter);
        q(self.soft_slope, 0.2, 2.5, 6, &mut out.soft_slope);
        q(self.cliff_slope, 1.5, 14.0, 6, &mut out.cliff_slope);
        q(self.cliff_limit, 40.0, 1100.0, 6, &mut out.cliff_limit);
        q(self.mean_slope, 0.05, 12.0, 7, &mut out.mean_slope);
        q(self.dryness, 0.0, 1.0, 4, &mut out.dryness);
        write_bands(&mut w, &self.bands);
        values[11..16].copy_from_slice(&w.into_values());
        out
    }

    fn read(values: &[f32; 16]) -> Bits {
        let mut r = BitReader::new(&values[11..16]);
        let pillars = r.pull(1) == 1;
        let mut q = |lo: f64, hi: f64, bits: usize| dequantise(r.pull(bits), lo, hi, bits);
        let jitter = q(0.0, 0.6, 5);
        let soft_slope = q(0.2, 2.5, 6);
        let cliff_slope = q(1.5, 14.0, 6);
        let cliff_limit = q(40.0, 1100.0, 6);
        let mean_slope = q(0.05, 12.0, 7);
        let dryness = q(0.0, 1.0, 4);
        let bands = read_bands(&mut r);
        Bits {
            pillars,
            jitter,
            soft_slope,
            cliff_slope,
            cliff_limit,
            mean_slope,
            dryness,
            bands,
        }
    }
}

fn build_form(lm: &Landmark) -> Form {
    let v = &lm.params.values;
    let b = Bits::read(v);
    let height = f64::from(v[1]).max(1.0);
    let style = WallStyle {
        cliff_slope: b.cliff_slope,
        soft_slope: b.soft_slope,
        cliff_limit_m: b.cliff_limit,
        mean_slope: b.mean_slope,
        span_m: height,
        span_from_m: -height,
    };
    // Heights in the profile count from the caprock's top (the column's datum), downwards
    // negative; the bench share is solved from the plain up, so the table starts there.
    let profile = WallProfile::new(&b.bands, &style, -height - 400.0, 50.0);
    let run_total = profile.run_at(0.0) - profile.run_at(-height);
    // The direction on the diamond |x| + |y| = 1, normalised (no trigonometry, D13).
    let turn = f64::from(v[5]);
    let (x, y) = if turn < 2.0 {
        (1.0 - turn, 1.0 - (turn - 1.0).abs())
    } else {
        (turn - 3.0, (turn - 3.0).abs() - 1.0)
    };
    Form {
        top0: f64::from(v[0]),
        height,
        block: f64::from(v[2]).max(10.0),
        retreat0: f64::from(v[3]),
        retreat_gradient: f64::from(v[4]),
        axis: DVec2::new(x, y).normalize_or(DVec2::X),
        warp: f64::from(v[6]),
        ge: f64::from(v[7]),
        gn: f64::from(v[8]),
        crenulation: f64::from(v[9]),
        crenulation_m: f64::from(v[10]).max(1.0),
        pillars: b.pillars,
        jitter: b.jitter,
        dryness: b.dryness,
        bands: b.bands,
        profile,
        run_total,
        footprint: lm.footprint_m,
        seed: lm.params.seed,
    }
}

/// A decoded form by its seed key and value bits.
type CachedForm = (u64, [u32; 16], Rc<Form>);

thread_local! {
    static FORMS: RefCell<Vec<CachedForm>> = const { RefCell::new(Vec::new()) };
}

impl Mesa {
    fn form(&self, lm: &Landmark) -> Rc<Form> {
        let bits = lm.params.values.map(f32::to_bits);
        let key = lm.params.seed ^ lm.footprint_m.to_bits();
        FORMS.with(|cell| {
            if let Some((_, _, f)) = cell
                .borrow()
                .iter()
                .find(|(k, b, _)| *k == key && *b == bits)
            {
                return Rc::clone(f);
            }
            let f = Rc::new(build_form(lm));
            let mut list = cell.borrow_mut();
            if list.len() >= 8 {
                list.remove(0);
            }
            list.push((key, bits, Rc::clone(&f)));
            f
        })
    }

    /// The signed distance (metres) from the caprock's edge at local `p`, positive on the cap,
    /// and the top plane there.
    fn edge(&self, f: &Form, p: DVec2) -> (f64, f64) {
        let top = f.top0 + f.ge * p.x + f.gn * p.y;
        let lw = f.block * 0.9;
        let lc = f.crenulation_m;
        let s32 = (f.seed & 0x7FFF_FFFF) as i32;
        let n = open_simplex_2s_3d(
            s32,
            [p.x / lw, p.x / lw + 41.3, p.x / lc, p.x / (0.25 * lw)],
            [p.y / lw, p.y / lw - 17.9, p.y / lc, p.y / (0.25 * lw)],
            [0.0, 0.0, 0.5, 1.0],
        );
        let warped = p + DVec2::new(f64::from(n[0]), f64::from(n[1])) * (f.warp * f.block);
        // Blocks: a jittered grid of sites, the distance to the nearest site's cell boundary.
        // Mesa blocks are long along the main joint set (the buttes of Monument Valley stretch
        // along their joints), at a fixed angle to the retreat; the frame is a rotation, so the
        // distances stay in metres.
        let joint = DVec2::new(
            f.axis.x * JOINT_COS - f.axis.y * JOINT_SIN,
            f.axis.x * JOINT_SIN + f.axis.y * JOINT_COS,
        );
        let q = DVec2::new(warped.dot(joint), warped.perp_dot(joint));
        let stretch = if f.pillars { 1.0 } else { BLOCK_STRETCH };
        let cell = DVec2::new(f.block * stretch, f.block / stretch);
        let g = q / cell;
        let (ci, cj) = (g.x.floor() as i64, g.y.floor() as i64);
        let mut sites = [(DVec2::ZERO, 0u64); 25];
        let mut k = 0;
        for dj in -2..=2 {
            for di in -2..=2 {
                let (i, j) = (ci + di, cj + dj);
                let h = splitmix64(
                    f.seed
                        ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        ^ (j as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F),
                );
                let u = hash_unit(h);
                let w = hash_unit(h ^ 0x51);
                let site = DVec2::new(i as f64 + 0.15 + 0.7 * u, j as f64 + 0.15 + 0.7 * w);
                sites[k] = (site * cell, h);
                k += 1;
            }
        }
        let (mut best, mut best_d) = (0, f64::MAX);
        for (k, (s, _)) in sites.iter().enumerate() {
            let d = (*s - q).length_squared();
            if d < best_d {
                best_d = d;
                best = k;
            }
        }
        let (s1, h1) = sites[best];
        let mut boundary = f64::MAX;
        for (k, (s, _)) in sites.iter().enumerate() {
            if k == best {
                continue;
            }
            let ab = *s - s1;
            let len = ab.length();
            if len > 0.0 {
                boundary = boundary.min(((s1 + *s) * 0.5 - q).dot(ab) / len);
            }
        }
        let resistance = 1.0 + f.jitter * (2.0 * hash_unit(h1 ^ 0x77) - 1.0);
        let along = p.dot(f.axis);
        let mut retreat = (f.retreat0 + f.retreat_gradient * along).max(0.0);
        // Streams follow the low ground of the field and clear whole groups of blocks along
        // their valleys; the field's own edge is ragged on the scale of its radius.
        let lv = 6.0 * f.block;
        let lr = 0.3 * f.footprint;
        let m = open_simplex_2s_3d(
            s32 ^ 0x2C1,
            [p.x / lv, p.x / lr, 0.0, 0.0],
            [p.y / lv, p.y / lr, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
        );
        let valley = f64::from(m[0]);
        retreat += if f.pillars {
            0.9 * f.block * smooth01((valley - 0.05) / 0.35)
        } else {
            0.35 * f.block * smooth01((valley - 0.2) / 0.4)
        };
        // Everything is gone at the field's edge: the retreat grows over its outer quarter.
        let reach = f.footprint - f.run_total - f.block * 0.2;
        let rim = smooth01((p.length() / reach - 0.72 + 0.12 * f64::from(m[1])) / 0.22);
        retreat += rim * f.block;
        // Pillars standing apart lose their tops at their own pace (a top only weathers down
        // once the pillar is free on every side, so the surface stays continuous: where the
        // factor is above 0 the cell's boundary lies below the plain).
        let free = smooth01((retreat - f.run_total - 5.0) / 25.0);
        let top = if f.pillars {
            top - free * 0.4 * f.height * hash_unit(h1 ^ 0x99)
        } else {
            top
        };
        // The resistance scales the distance to the boundary, not the retreat, so the edge stays
        // continuous where two blocks meet.
        let edge = boundary * resistance - retreat
            + f.crenulation * f64::from(n[2])
            + 0.06 * f.block * f64::from(n[3]);
        (edge, top)
    }

    /// The surface at `at` (metres above the sea level) and the height below the top plane.
    fn evaluate(&self, f: &Form, at: &TermPoint) -> (f64, f64) {
        let p = DVec2::new(at.east_m, at.north_m);
        let (edge, top) = self.edge(f, p);
        let z = if edge >= 0.0 {
            0.0
        } else {
            f.profile.z_at_run(f.profile.run_at(0.0) + edge)
        };
        let wall = top + z;
        (at.ground_m.max(wall), z)
    }
}

impl Recipe for Mesa {
    fn kind(&self) -> LandmarkKind {
        LandmarkKind::Mesa
    }

    fn stage(&self) -> RecipeStage {
        RecipeStage::PostHydrology
    }

    fn max_count(&self, params: &PlanetParams) -> usize {
        let s = params.radius_m() / REFERENCE_RADIUS_M;
        ((MAX_COUNT * s * s).round() as usize).max(1)
    }

    fn min_spacing_m(&self, params: &PlanetParams) -> f64 {
        MIN_SPACING_M * params.radius_m() / REFERENCE_RADIUS_M
    }

    fn candidates(
        &self,
        view: &AtlasView<'_>,
        params: &PlanetParams,
        seed: u64,
    ) -> Vec<LandmarkSite> {
        let radius = view.radius_m();
        let gravity_ratio = PlanetParams::REFERENCE_GRAVITY_M_S2 / params.surface_gravity_m_s2;
        let top_height = params.atlas.mesa_height_m * gravity_ratio.min(GRAVITY_CAP);
        let relief = params.effective_relief_m();
        let stable = params.max_stable_slope();
        let planet_age = (params.age_gyr / PlanetParams::REFERENCE_AGE_GYR)
            .sqrt()
            .sqrt();
        let mut out = Vec::new();
        for v in 0..view.vertex_count() {
            let h = splitmix64(seed ^ (v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            if hash_unit(h) >= CANDIDATE_SHARE {
                continue;
            }
            let e = view.elevation_m(v);
            if !view.continental(v) || e < 20.0 || view.is_river(v) || view.slope(v) > SITE_SLOPE {
                continue;
            }
            if view.drainage(v).is_some_and(|d| d.lake) {
                continue;
            }
            let province = view.province(v);
            let kind_weight = match province.kind {
                ProvinceKind::Platform => 1.0,
                ProvinceKind::Basin => 0.7,
                ProvinceKind::VolcanicPlateau => 0.6,
                ProvinceKind::Rift => 0.3,
                _ => continue,
            };
            let col = &province.rock_column;
            if col.dip > 0.03 || col.bands.len() < 2 {
                continue;
            }
            let Some((temperature, moisture)) = view.climate(v) else {
                continue;
            };
            let hardest = col
                .bands
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.hardness.total_cmp(&b.1.hardness).then(b.0.cmp(&a.0)))
                .map(|(k, _)| k)
                .unwrap_or(0);
            let cap = col.bands[hardest];
            let softest = col
                .bands
                .iter()
                .map(|b| f64::from(b.hardness))
                .fold(1.0, f64::min);
            let contrast = f64::from(cap.hardness) - softest;
            let quartz = matches!(
                cap.family,
                RockFamily::Sandstone | RockFamily::Quartzite | RockFamily::Conglomerate
            );
            let pillars = moisture > PILLAR_MOISTURE
                && temperature > PILLAR_TEMPERATURE_C
                && quartz
                && f64::from(cap.joint_spacing_m) < 14.0;
            if !pillars && (moisture > MESA_MOISTURE || contrast < 0.2) {
                continue;
            }
            let mut draw = crate::rock::Draw(h ^ 0xD7A3_9C51);
            let height = (top_height * draw.range(0.45, 1.0))
                .min(0.92 * relief - e)
                .max(0.0);
            if height < 40.0 {
                continue;
            }
            let joint = f64::from(cap.joint_spacing_m).max(0.5);
            let dryness = (1.0 - moisture).clamp(0.0, 1.0);
            // The column: the cap over the soft beds of the province, thick enough that the
            // plain lies in the soft beds.
            let (bands, cap_m) = if pillars {
                let cap_m = (height * draw.range(0.55, 0.85)).min(256.0);
                let soft_k = (0..col.bands.len())
                    .min_by(|&a, &b| col.bands[a].hardness.total_cmp(&col.bands[b].hardness))
                    .unwrap_or(0);
                let mut bands = vec![Band::quantised(cap_m, f64::from(cap.hardness).max(0.75))];
                let mut rest = height * 1.2 - cap_m;
                while rest > 0.0 && bands.len() < 6 {
                    bands.push(Band::quantised(
                        draw.range(3.0, 9.0),
                        f64::from(col.bands[soft_k].hardness),
                    ));
                    let t = (rest + 10.0).min(draw.range(40.0, 120.0)).min(256.0);
                    bands.push(Band::quantised(t, f64::from(cap.hardness).max(0.7)));
                    rest -= t + 6.0;
                }
                (bands, cap_m)
            } else {
                let cap_share = (cap.thickness_m / col.cycle_m().max(1.0)).clamp(0.12, 0.6)
                    * draw.range(0.7, 1.3);
                let cap_m = (height * cap_share.clamp(0.1, 0.65)).min(256.0);
                let mut bands = vec![Band::quantised(cap_m, f64::from(cap.hardness))];
                let softs: Vec<usize> = (0..col.bands.len())
                    .filter(|&k| {
                        k != hardest
                            && f64::from(col.bands[k].hardness) < f64::from(cap.hardness) - 0.1
                    })
                    .collect();
                let softs = if softs.is_empty() {
                    vec![(hardest + 1) % col.bands.len()]
                } else {
                    softs
                };
                let soft_total: f64 = softs.iter().map(|&k| col.bands[k].thickness_m).sum();
                let need = (height - cap_m) * 1.25;
                let scale = need / soft_total.max(1.0);
                for &k in softs.iter().take(5) {
                    bands.push(Band::quantised(
                        col.bands[k].thickness_m * scale,
                        f64::from(col.bands[k].hardness).min(f64::from(cap.hardness) - 0.15),
                    ));
                }
                (bands, cap_m)
            };
            // The stage: retreat over half a block at the centre for a share of one.
            let age = (f64::from(province.age_myr) / 300.0)
                .clamp(0.16, 4.0)
                .sqrt()
                * planet_age;
            let joints = (10.0 / joint).sqrt().clamp(0.5, 2.0);
            let thickness = (0.3 * height / cap_m.max(1.0)).sqrt().clamp(0.5, 2.0);
            let wet = 0.6 + 0.8 * moisture;
            let stage =
                (0.5 * age * joints * thickness * wet * draw.range(0.8, 1.25)).clamp(0.25, 0.85);
            let block = if pillars {
                draw.range(PILLAR_SPACING_M.0, PILLAR_SPACING_M.1)
            } else {
                (height * draw.range(BLOCK_OVER_HEIGHT.0, BLOCK_OVER_HEIGHT.1))
                    .clamp(BLOCK_RANGE_M.0, BLOCK_RANGE_M.1)
            };
            let retreat0 = if pillars {
                // Pillars 5 to 20 % of the spacing in radius (Wulingyuan: pillars tens of metres
                // across at a mean spacing of about 160 m).
                (0.5 - draw.range(0.08, 0.2)) * block
            } else {
                stage * 0.5 * block
            };
            let cliff_slope = if pillars {
                12.0
            } else {
                ((3.5 + 5.0 * dryness) * gravity_ratio.sqrt()).clamp(2.0, 14.0)
            };
            let soft_slope =
                (stable * if pillars { 1.4 } else { 0.75 + 0.3 * dryness }).clamp(0.2, 2.5);
            let style_bits = Bits {
                pillars,
                jitter: if pillars {
                    0.35
                } else {
                    0.2 + 0.25 * hash_unit(h ^ 3)
                },
                soft_slope,
                cliff_slope,
                cliff_limit: (CLIFF_LIMIT_M * gravity_ratio * if pillars { 2.0 } else { 1.0 })
                    .clamp(40.0, 1100.0),
                mean_slope: if pillars { 10.0 } else { 3.0 },
                dryness,
                bands,
            };
            let style = WallStyle {
                cliff_slope: style_bits.cliff_slope,
                soft_slope: style_bits.soft_slope,
                cliff_limit_m: style_bits.cliff_limit,
                mean_slope: style_bits.mean_slope,
                span_m: height,
                span_from_m: -height,
            };
            let profile = WallProfile::new(&style_bits.bands, &style, -height - 50.0, 1.0);
            let run_total = profile.run_at(0.0) - profile.run_at(-height);
            let field = (block * FIELD_BLOCKS * if pillars { 4.0 } else { 1.0 })
                .clamp(FIELD_RANGE_M.0, FIELD_RANGE_M.1);
            let footprint = field + run_total + 0.3 * block;
            // The plain's regional slope from the neighbours, so the caps follow the dip of the
            // land the field sits on.
            let dir = view.dir(v);
            let (east, north) = frame_at(dir);
            let (mut sx, mut sy, mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for &u in view.neighbours(v) {
                let d = view.dir(u as usize);
                let (x, y) = (radius * d.dot(east), radius * d.dot(north));
                let dz = view.elevation_m(u as usize) - e;
                sx += x * dz;
                sy += y * dz;
                sxx += x * x;
                syy += y * y;
                sxy += x * y;
            }
            let det = sxx * syy - sxy * sxy;
            let (ge, gn) = if det.abs() > 1.0 {
                ((sx * syy - sy * sxy) / det, (sy * sxx - sx * sxy) / det)
            } else {
                (0.0, 0.0)
            };
            let (ge, gn) = (ge.clamp(-0.02, 0.02), gn.clamp(-0.02, 0.02));
            let turn = draw.range(0.0, 4.0);
            let mut values = [0.0f32; 16];
            values[0] = (e + height) as f32;
            values[1] = height as f32;
            values[2] = block as f32;
            values[3] = retreat0 as f32;
            // From the centre to the edge along the axis the stage rises by STAGE_SPREAD: an intact
            // tableland behind, mesas, buttes and spires ahead.
            values[4] = (if pillars {
                0.25 * retreat0 / field
            } else {
                STAGE_SPREAD * 0.5 * block / field
            }) as f32;
            values[5] = turn as f32;
            values[6] = if pillars { 0.25 } else { 0.18 } as f32;
            values[7] = ge as f32;
            values[8] = gn as f32;
            values[9] = (joint * if pillars { 0.8 } else { 1.5 }).min(0.05 * block) as f32;
            values[10] = (joint * 4.0).max(6.0) as f32;
            style_bits.write(&mut values);
            let score = kind_weight
                * (height / top_height).min(1.0)
                * if pillars { 1.1 } else { 0.5 + 0.5 * dryness }
                * (0.7 + 0.3 * hash_unit(h ^ 0x3E5A));
            out.push(LandmarkSite {
                dir,
                footprint_m: footprint,
                score: score as f32,
                params: LandmarkParams {
                    seed: splitmix64(h ^ 0x4D45_5341),
                    values,
                },
            });
        }
        out
    }

    fn write_elevation(&self, grid: &mut ElevationGrid<'_>, lm: &Landmark) {
        write_box_filtered(grid, lm, |at| self.height_term(lm, at));
        let form = self.form(lm);
        let like = grid.vertex_near(lm.dir);
        let host = grid.province_of(like).clone();
        // Host band of each stored band: the nearest in hardness (the cap is the hardest).
        let index: Vec<usize> = form
            .bands
            .iter()
            .map(|b| {
                (0..host.rock_column.bands.len())
                    .min_by(|&x, &y| {
                        let dx = (f64::from(host.rock_column.bands[x].hardness) - b.hardness).abs();
                        let dy = (f64::from(host.rock_column.bands[y].hardness) - b.hardness).abs();
                        dx.total_cmp(&dy)
                    })
                    .unwrap_or(0)
            })
            .collect();
        let (east, north) = lm.frame();
        let column = layered_column(
            &form.bands,
            &host.rock_column,
            &index,
            grid.radius_m(),
            form.top0,
            (form.ge, form.gn),
            (east, north),
        );
        let column = stained(column, form.dryness, lm.params.seed);
        if let Some(id) = grid.add_province(host.kind, column, lm.dir, form.top0, like) {
            for v in grid.nodes_within(lm.dir, lm.footprint_m) {
                grid.set_province(v, id);
            }
        }
    }

    fn height_term(&self, lm: &Landmark, at: &TermPoint) -> f64 {
        if at.distance_m >= lm.footprint_m {
            return 0.0;
        }
        let form = self.form(lm);
        let (h, _) = self.evaluate(&form, at);
        let fade = 1.0 - smooth01((at.distance_m / lm.footprint_m - 0.92) / 0.08);
        ((h - at.ground_m) * fade).clamp(0.0, form.height * 1.5)
    }

    fn height_bounds_m(&self, lm: &Landmark) -> (f64, f64) {
        (0.0, f64::from(lm.params.values[1]) * 1.5)
    }

    fn material_term(&self, lm: &Landmark, q: &MaterialQuery) -> Option<Material> {
        let form = self.form(lm);
        let p = DVec2::new(q.at.east_m, q.at.north_m);
        let (edge, top) = self.edge(&form, p);
        let z = q.at.ground_m - top;
        if q.depth_m > 6.0 || edge > -1.0 || edge < -form.run_total - 50.0 || z > 1.0 {
            return None;
        }
        wall_material(&form.profile, z, q.slope, form.dryness)
    }
}

/// The east and north unit vectors at `dir` (as [`Landmark::frame`]).
fn frame_at(dir: DVec3) -> (DVec3, DVec3) {
    Landmark {
        id: 0,
        kind: LandmarkKind::Mesa,
        dir,
        footprint_m: 0.0,
        base_m: 0.0,
        score: 0.0,
        params: LandmarkParams::default(),
    }
    .frame()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn landmark(pillars: bool, retreat_share: f64) -> Landmark {
        let height = if pillars { 250.0 } else { 300.0 };
        let block = if pillars { 160.0 } else { 1800.0 };
        let bands = if pillars {
            vec![
                Band::quantised(180.0, 0.85),
                Band::quantised(5.0, 0.25),
                Band::quantised(100.0, 0.8),
            ]
        } else {
            vec![
                Band::quantised(90.0, 0.7),
                Band::quantised(150.0, 0.25),
                Band::quantised(120.0, 0.3),
            ]
        };
        let bits = Bits {
            pillars,
            jitter: 0.25,
            soft_slope: 0.7,
            cliff_slope: if pillars { 12.0 } else { 6.0 },
            cliff_limit: 300.0,
            mean_slope: 3.0,
            dryness: 0.8,
            bands,
        };
        let mut values = [0.0f32; 16];
        values[0] = 600.0;
        values[1] = height as f32;
        values[2] = block as f32;
        values[3] = (retreat_share * 0.45 * block) as f32;
        values[4] = 0.0;
        values[5] = 0.3;
        values[6] = 0.18;
        values[9] = 4.0;
        values[10] = 30.0;
        bits.write(&mut values);
        Landmark {
            id: 0,
            kind: LandmarkKind::Mesa,
            dir: DVec3::new(-0.3, 0.6, 0.7).normalize(),
            footprint_m: if pillars { 4000.0 } else { 9000.0 },
            base_m: 300.0,
            score: 1.0,
            params: LandmarkParams { seed: 99, values },
        }
    }

    fn at(lm: &Landmark, east: f64, north: f64, ground: f64) -> TermPoint {
        let r = 600_000.0;
        let (e, n) = lm.frame();
        lm.term_point((lm.dir * r + e * east + n * north).normalize(), r, ground)
    }

    /// Share of a grid over the inner half of the field standing at the cap's height.
    fn survey(lm: &Landmark) -> f64 {
        let m = Mesa;
        let step = if lm.params.values[2] < 500.0 {
            20.0
        } else {
            100.0
        };
        let r = 0.5 * lm.footprint_m;
        let n = (2.0 * r / step) as i32;
        let (mut cap, mut total) = (0, 0);
        for j in 0..n {
            for i in 0..n {
                let (x, y) = (-r + f64::from(i) * step, -r + f64::from(j) * step);
                let h = m.height_term(lm, &at(lm, x, y, 300.0));
                total += 1;
                if h > 0.97 * f64::from(lm.params.values[1]) {
                    cap += 1;
                }
            }
        }
        f64::from(cap) / f64::from(total)
    }

    #[test]
    fn the_bits_survive_storage() {
        let lm = landmark(false, 0.5);
        let b = Bits::read(&lm.params.values);
        assert_eq!(b.bands.len(), 3);
        assert!(!b.pillars);
        assert!((b.cliff_slope - 6.0).abs() < 0.2);
    }

    /// More retreat leaves less caprock: a young field is mostly table, an old one buttes.
    #[test]
    fn retreat_turns_a_tableland_into_buttes() {
        let young = survey(&landmark(false, 0.2));
        let old = survey(&landmark(false, 0.9));
        assert!(young > 0.25, "{young}");
        assert!(old < 0.5 * young, "{young} {old}");
    }

    /// The term is continuous, bounded and zero at the footprint.
    #[test]
    fn the_field_is_continuous_and_bounded() {
        for pillars in [false, true] {
            let lm = landmark(pillars, 0.5);
            let m = Mesa;
            let (lo, hi) = m.height_bounds_m(&lm);
            let mut last = m.height_term(&lm, &at(&lm, -lm.footprint_m, 10.0, 300.0));
            let step = 0.25;
            let n = (2.0 * lm.footprint_m / step) as i32;
            let cliff = if pillars { 12.0 } else { 6.0 };
            for k in 0..n {
                let x = -lm.footprint_m + f64::from(k) * step;
                let h = m.height_term(&lm, &at(&lm, x, 10.0, 300.0));
                assert!(h >= lo && h <= hi);
                assert!(
                    (h - last).abs() <= cliff * step * 4.0 + 1.0,
                    "{pillars} at {x}: {last} to {h}"
                );
                last = h;
            }
            assert_eq!(
                m.height_term(&lm, &at(&lm, lm.footprint_m + 1.0, 0.0, 300.0)),
                0.0
            );
        }
    }

    /// A pillar forest has many narrow, tall remnants: at least 15 per square kilometre.
    #[test]
    fn a_pillar_forest_is_dense() {
        let lm = landmark(true, 0.5);
        let m = Mesa;
        let step = 5.0;
        let size = 1000.0;
        let n = (size / step) as usize;
        let mut tall = vec![false; n * n];
        for j in 0..n {
            for i in 0..n {
                let (x, y) = (-500.0 + i as f64 * step, -500.0 + j as f64 * step);
                tall[j * n + i] = m.height_term(&lm, &at(&lm, x, y, 300.0)) > 150.0;
            }
        }
        // Count connected tall regions.
        let mut seen = vec![false; n * n];
        let mut count = 0;
        for s in 0..n * n {
            if !tall[s] || seen[s] {
                continue;
            }
            count += 1;
            let mut stack = vec![s];
            seen[s] = true;
            while let Some(c) = stack.pop() {
                let (i, j) = (c % n, c / n);
                for (di, dj) in [(-1i64, 0i64), (1, 0), (0, -1), (0, 1)] {
                    let (a, b) = (i as i64 + di, j as i64 + dj);
                    if a < 0 || b < 0 || a >= n as i64 || b >= n as i64 {
                        continue;
                    }
                    let t = b as usize * n + a as usize;
                    if tall[t] && !seen[t] {
                        seen[t] = true;
                        stack.push(t);
                    }
                }
            }
        }
        assert!(count >= 15, "{count} pillars per km^2");
    }
}
