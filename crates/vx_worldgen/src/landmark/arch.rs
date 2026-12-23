//! The arch recipe (D68, phase 2 workstream R5): a field of sandstone fins with a natural arch
//! through one of them.
//!
//! Process: a sandstone body cut by a set of parallel joints (over a salt anticline, along a
//! monocline) weathers along the joints in a dry climate; the joints widen into slots and leave
//! the rock between them standing as narrow walls, the fins. Where a fin is undercut along a
//! bedding plane or a soft band, the loose grains fall away until the remaining rock carries its
//! own weight in compression: the opening grows towards a stable arch shape and stops where the
//! stress in the lintel locks the grains (stress controlled erosion, Bruthans et al. 2014).
//! Rock weak in tension cannot hold a long flat lintel, so the span the rock can carry is
//! limited by its strength and by gravity.
//!
//! Calibration (cited, checked 2026-12-23):
//! - Fins of Entrada Sandstone are slabs between nearly parallel joints, mostly 10 to 20 ft
//!   (3 to 6 m) thick near Salt Valley (USGS Bulletin 1393, Lohman, "The Geologic Story of
//!   Arches National Park", <https://www.nps.gov/parkhistory/online_books/geology/publications/bul/1393/sec8.htm>);
//!   arches form most often where closely spaced parallel fractures cross the sandstone
//!   (Utah Geological Survey, "Why are there so many natural arches in Utah?",
//!   <https://geology.utah.gov/map-pub/survey-notes/glad-you-asked/glad-you-asked-why-natural-arches-in-utah/>).
//! - Landscape Arch spans about 88 m (290 to 306 ft, the longest in the park) with a thinnest
//!   section of about 3.4 m (11 ft) after rockfalls (Penn State GEOSC 10, "Arches National
//!   Park", <https://courses.ems.psu.edu/geosc10/node/1829>); Kolob Arch in Zion is of the same
//!   span. The tallest span here at the reference gravity is therefore about 90 m
//!   (`AtlasParams::arch_span_m`).
//! - Rock's tensile strength is a tenth to a hundredth of its compressive strength, and natural
//!   arches sit between a flat beam (tension in the lintel) and an inverted catenary (pure
//!   compression); long flat arches carry the highest stresses (Moore, Geimer, Finnegan and
//!   Bodtker 2020, "Between a beam and catenary", Geomorphology 364, 107244,
//!   <https://par.nsf.gov/biblio/10167163-between-beam-catenary-influence-geometry-gravitational-stresses-stability-natural-rock-arches>).
//! - The stress field, not the erosion rate, controls the shape: loaded rock erodes less, so
//!   arches, alcoves and pillars form along bedding planes and fractures (Bruthans et al. 2014,
//!   "Sandstone landforms shaped by negative feedback between stress and erosion", Nature
//!   Geoscience 7, 597 to 601, <https://www.nature.com/articles/nature.2014.15590>).
//!
//! Scaling with gravity (D69): the bending stress of a lintel of span `S` and thickness `T`
//! under its own weight is about `rho g S^2 / (2 T)`; with the lintel's thickness a fixed share
//! of the span (geometric similarity) the largest span a rock of tensile strength `sigma`
//! holds grows as `sigma / (rho g)`, so the span limit scales with `g_ref / g`, capped at twice
//! the configured span like the monolith's height. Strength enters as the band's hardness over
//! the sandstone family's (0.6); rock under [`MIN_HARDNESS`] holds no arch.
//!
//! Deviations for the voxel scale: real fins are 3 to 15 m thick; here they are at least
//! [`MIN_FIN_M`] (twice the joint spacing, at most [`MAX_FIN_M`]) so the 8 m level, which shows
//! the field from 1 to 2 km at the defaults, still holds the fins and the open arch, and the
//! lintel is at least as thick as its fin, so every level that resolves the fin resolves the
//! lintel with it. Arch counts per planet are tuning (only spans of tens of metres are
//! landmarks here, so a few per planet).
//!
//! Form: one to five parallel fins along the joint direction on a floor levelled to the
//! site's base, the main fin at the field's open edge and the others to either side of the view
//! through its arch. A heightfield cannot hold a vertical
//! wall (its grid rings into crumbs along a steep crest), so the fins are built in two ways and
//! a level shows exactly one of them:
//! - on levels whose voxels give the fin and the lintel [`VOXELS_ACROSS_FIN`] voxels
//!   ([`Recipe::sdf_max_voxel_m`]), the fins are signed distance walls
//!   ([`SdfTerm::Union`]: boxes with a flared foot rounded over the crest and the ends, rooted
//!   below the floor), with the arch as a window cut through the main fin (straight legs, a half
//!   ellipse over them); the height term holds only the floor and a talus apron kept under the
//!   window's sill;
//! - on coarser levels the height term holds each fin as a smooth ridge, widened to at least
//!   [`FIN_SPACINGS`] node spacings and to a slope of at most [`MAX_RIDGE_SLOPE`], lowered to
//!   keep about the fin's cross section, with no window.
//!
//! The arch therefore disappears whole at the first level too coarse for it, never as islands
//! or holes, and the field still reads as a set of ridges from a few kilometres. The level
//! change inside the footprint is larger than the level gap estimate, so chunks there build
//! every transition slab ([`crate::PlanetSampler::chunk_gap_m`]).
//!
//! Stage: post hydrology (fins are made by weathering and wash; a site reads the climate and
//! stays off the stream network).
//!
//! [`LandmarkParams::values`] layout: 0 fin height (m), 1 fin length (m), 2 fin thickness (m),
//! 3 and 4 the fin axis as a unit vector in the east and north frame, 5 the span (m), 6 the
//! opening height (m), 7 the opening's floor above the base (m), 8 the opening's centre along
//! the main fin (m), 9 the rock family (`RockFamily as u8`), 10 the joint spacing (m), 11 the
//! hardness, 12 the fin count (1 to 5), 13 the fin spacing (m), 14 the lintel thickness (m),
//! 15 the province age (Myr).

use glam::{DVec2, DVec3};
use vx_core::PlanetParams;
use vx_voxel::Material;

use crate::cubemap::SPACING_MAX_OVER_MEAN;
use crate::geology::ProvinceKind;
use crate::rock::{Draw, RockFamily};
use crate::seed::splitmix64;
use crate::simplex::open_simplex_2s_3d;

use super::{
    AtlasView, ElevationGrid, Landmark, LandmarkKind, LandmarkParams, LandmarkSite, MaterialQuery,
    Recipe, RecipeStage, SdfBounds, SdfTerm, TermPoint, write_height_terms,
};

/// The arch recipe.
pub struct Arch;

/// Radius at which the counts and spacings hold; counts scale with the area.
const REFERENCE_RADIUS_M: f64 = 600_000.0;
/// Most arch fields on a 600 km planet at density 1: rare.
const MAX_COUNT: f64 = 4.0;
/// Least spacing between two arch fields at 600 km, metres.
const MIN_SPACING_M: f64 = 60_000.0;
/// Share of the vertices considered as candidates (a seeded thinning, so candidates spread).
const CANDIDATE_SHARE: f64 = 0.08;
/// Dry climate: the most moisture (0 to 1) and the least annual mean temperature (Celsius, no
/// frost shattered ground).
const DRY_MOISTURE: f64 = 0.3;
const MIN_TEMPERATURE_C: f64 = 0.0;
/// Steepest atlas slope to a neighbour of a site, and the least elevation above the sea.
const SITE_SLOPE: f64 = 0.06;
const MIN_ELEVATION_M: f64 = 30.0;
/// Most `log10` of the drainage area at a site (off the larger streams), square metres.
const MAX_LOG10_AREA_M2: f64 = 9.0;
/// The weakest band (hardness 0 to 1) that holds an arch; the sandstone family's hardness is
/// the reference strength.
const MIN_HARDNESS: f64 = 0.35;
const REFERENCE_HARDNESS: f64 = 0.6;
/// Fin thickness limits, metres (see the module documentation).
const MIN_FIN_M: f64 = 18.0;
const MAX_FIN_M: f64 = 32.0;
/// Least span worth a landmark, metres.
const MIN_SPAN_M: f64 = 15.0;
/// Lintel thickness over the span (a flat arch thinner, a rounded one thicker), never under the
/// fin's thickness.
const LINTEL_OVER_SPAN: (f64, f64) = (0.18, 0.3);
/// Opening height over the span.
const OPENING_OVER_SPAN: (f64, f64) = (0.45, 0.85);
/// Factor on the configured span that gravity may reach (D69).
const GRAVITY_CAP: f64 = 2.0;
/// Fin length over height range, and the fin spacing over the thickness range.
const LENGTH_OVER_HEIGHT: (f64, f64) = (3.0, 7.0);
const SPACING_OVER_FIN: (f64, f64) = (2.2, 3.2);
/// Height of the talus apron as a share of the fin height and its reach in fin half widths.
const APRON_SHARE: f64 = 0.08;
const APRON_REACH: f64 = 2.2;
/// Footprint over the field's half extent; the levelled ground fades between the core and the
/// footprint.
const FOOTPRINT_OVER_EXTENT: f64 = 1.6;
const LEVEL_CORE: f64 = 0.75;
/// The most the levelling moves the ground, metres.
const LEVEL_LIMIT_M: f64 = 80.0;
/// Width of the smooth maximum between a fin and the ground, as a share of the fin height.
const BLEND_SHARE: f64 = 0.04;
/// Most share of a fin's height its crest loses to fallen joint blocks, the wavelength of that
/// variation in fin heights, and the share it loses towards its ends.
const CREST_VARIATION: f64 = 0.25;
const CREST_WAVELENGTH_OVER_HEIGHT: f64 = 0.9;
const CREST_END_DROP: f64 = 0.22;
/// Share of the height the main fin's top falls from over the window's crown to over its legs
/// (the lintel is itself an arch), and the length in fin heights over which the crest's
/// variation returns beyond them.
const LINTEL_CAMBER: f64 = 0.1;
const CREST_HOLD_OVER_HEIGHT: f64 = 0.8;
/// The fins' thickness at the foot over that at the crest, minus 1 (a buttressed foot).
const FOOT_FLARE: f64 = 0.35;
/// Height of the window's springing over its opening: straight legs below, a half ellipse above.
const SPRING_SHARE: f64 = 0.35;
/// The window's sill above the base, metres, plus a share of the opening (rubble under the arch).
const SILL_M: (f64, f64) = (1.0, 2.0);
const SILL_OVER_OPENING: f64 = 0.03;
/// The fins behind the main one stop this many spans (plus half a fin) from the window's
/// centre, so the sky shows through the arch, and are at least this many fins long.
const CLEAR_SPANS: f64 = 0.7;
const MIN_LENGTH_FINS: f64 = 4.0;
/// Bare slickrock around the fins: its reach range in fin thicknesses beyond the walls, and the
/// wavelength of the noise that varies it, metres.
const SLICKROCK_FINS: (f64, f64) = (0.8, 3.0);
const SLICKROCK_WAVELENGTH_M: f64 = 60.0;
/// Least node spacings across a fin on a level's grid (see `Field::shape`).
const FIN_SPACINGS: f64 = 4.0;
/// The ridge of a coarse level keeps about the fin's cross section: the bump `(1 - q^2)^2`
/// holds 8/15 of its bounding rectangle, so its height over the widening is raised by about
/// the inverse.
const RIDGE_SECTION: f64 = 1.8;
/// Steepest slope of a coarse level's ridge (a heightfield cannot hold a wall: a steeper ridge
/// rings between the grid's nodes into crumbs along its crest), and the steepest slope of the
/// bump `(1 - q^2)^2` over a unit half width (`8 / (3 sqrt 3)`).
const MAX_RIDGE_SLOPE: f64 = 1.0;
const RIDGE_SLOPE_PEAK: f64 = 1.5396;
/// Depth below the base the fin walls are rooted at, metres.
const FIN_ROOT_M: f64 = 12.0;
/// Factor on the fin box distance for the crest's slope along the fin (under about 0.8 with the
/// crest constants).
const FIN_LIPSCHITZ: f64 = 0.77;
/// Relief of the weathered faces: ledges along the bedding (long along the wall, short in
/// height) and rounded blocks, as amplitudes and wavelengths in metres.
const LEDGE_M: f64 = 0.9;
const LEDGE_WAVELENGTH_M: (f64, f64) = (32.0, 5.5);
const BLOCK_M: f64 = 0.6;
const BLOCK_WAVELENGTH_M: f64 = 9.0;
/// The apron stays under this share of the window's floor, so the window opens to the sky
/// above the talus.
const APRON_UNDER_FLOOR: f64 = 0.5;
/// Least voxels across the fin and the lintel at a level that draws the walls and the window: a
/// slab of `sqrt(3)` voxels is connected on the grid at any orientation, the rest is for the
/// relief. With [`MIN_FIN_M`] the arch stands to the 8 m level, about 2 km at the defaults.
const VOXELS_ACROSS_FIN: f64 = 2.2;
/// The window cuts across this many fin thicknesses.
const CUT_ACROSS_FINS: f64 = 1.2;

/// The field's geometry, decoded from the landmark's values.
#[derive(Debug, Clone, Copy)]
struct Field {
    height: f64,
    length: f64,
    thickness: f64,
    axis: DVec2,
    span: f64,
    opening: f64,
    floor: f64,
    centre: f64,
    count: usize,
    spacing: f64,
    lintel: f64,
}

impl Field {
    fn of(lm: &Landmark) -> Self {
        let v = &lm.params.values;
        let mut axis = DVec2::new(f64::from(v[3]), f64::from(v[4]));
        if axis.length_squared() < 1.0e-6 {
            axis = DVec2::X;
        }
        Self {
            height: f64::from(v[0]).max(1.0),
            length: f64::from(v[1]).max(1.0),
            thickness: f64::from(v[2]).max(1.0),
            axis: axis.normalize(),
            span: f64::from(v[5]),
            opening: f64::from(v[6]),
            floor: f64::from(v[7]),
            centre: f64::from(v[8]),
            count: (v[12] as usize).clamp(1, 5),
            spacing: f64::from(v[13]).max(1.0),
            lintel: f64::from(v[14]).max(1.0),
        }
    }

    /// The coarsest voxel size at which the fins are signed distance walls with the window
    /// (see [`Recipe::sdf_max_voxel_m`]); coarser levels show the band limited ridge.
    fn max_voxel_m(&self) -> f64 {
        self.thickness.min(self.lintel) / VOXELS_ACROSS_FIN
    }

    /// Whether a grid of node spacing `spacing_m` belongs to a level that draws the fins as
    /// signed distance walls (the same test as the sampler's `voxel <= sdf_max_voxel_m`, the
    /// node spacing being `SPACING_MAX_OVER_MEAN` voxels).
    fn walls_at(&self, spacing_m: f64) -> bool {
        spacing_m <= SPACING_MAX_OVER_MEAN * self.max_voxel_m()
    }

    /// Along and across coordinates of a local point relative to fin `k`: 0 is the main fin at
    /// the field's edge through the centre, the others stand behind it at growing positive
    /// across coordinates (`p.perp_dot(axis)`), so the window opens to the open side.
    fn fin_coords(&self, p: DVec2, k: usize) -> (f64, f64) {
        let offset = k as f64 * self.spacing;
        let along = p.dot(self.axis);
        let across = p.perp_dot(self.axis) - offset;
        (along, across)
    }

    /// Centre along the axis and half length of fin `k`. The main fin is centred at the full
    /// length; the others stand alternately to either side of the window, clear of the view
    /// through it, and end near the main fin's ends (seeded).
    fn fin_extent(&self, lm: &Landmark, k: usize) -> (f64, f64) {
        if k == 0 {
            return (0.0, 0.5 * self.length);
        }
        let mut draw = Draw(splitmix64(lm.params.seed ^ (0xF1A5 + k as u64)));
        let side = if (k as u64 + lm.params.seed).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        let start = side * self.centre + self.clear_m();
        let end = (0.5 * self.length * draw.range(0.75, 1.1))
            .max(start + MIN_LENGTH_FINS * self.thickness);
        (side * 0.5 * (start + end), 0.5 * (end - start))
    }

    /// Distance along the axis from the window's centre the fins behind the main one keep.
    fn clear_m(&self) -> f64 {
        CLEAR_SPANS * self.span + 0.5 * self.thickness
    }

    /// The farthest a fin reaches along the axis from the centre, metres.
    fn half_along(&self) -> f64 {
        let others = self.centre.abs() + self.clear_m() + MIN_LENGTH_FINS * self.thickness;
        (0.55 * self.length).max(others) + self.thickness
    }

    /// Height share of fin `k` (the main fin 1).
    fn fin_height(&self, lm: &Landmark, k: usize) -> f64 {
        if k == 0 {
            return 1.0;
        }
        let mut draw = Draw(splitmix64(lm.params.seed ^ (0x7A11 + k as u64)));
        draw.range(0.6, 0.95)
    }

    /// Half extent of the field on the tangent plane, metres.
    fn half_extent(&self) -> f64 {
        let across = (self.count as f64 - 1.0) * self.spacing + self.thickness;
        self.half_along().max(across)
    }

    /// The footprint: the half extent with room for the levelling to fade, and never inside the
    /// signed distance bounds (the sampler finds a landmark by its footprint).
    fn footprint_m(&self) -> f64 {
        let b = self.bounds();
        (self.half_extent() * FOOTPRINT_OVER_EXTENT)
            .max(1.02 * (b.centre.truncate().length() + b.radius_m))
    }

    /// 0 over the window and its legs, 1 beyond [`CREST_HOLD_OVER_HEIGHT`] heights from them.
    fn clear_of_window(&self, u: f64) -> f64 {
        let near = 0.5 * self.span + 0.5 * self.thickness;
        let t = (((u - self.centre).abs() - near) / (CREST_HOLD_OVER_HEIGHT * self.height))
            .clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    /// The height term's form at local `p` on a grid of node spacing `spacing_m` (0 for the
    /// full detail form) as a share of `height`, and the smallest normalised distance to a fin's
    /// wall in metres (0 inside a fin). On levels that draw the walls ([`Field::walls_at`]) the
    /// height term holds only the talus apron at the fins' feet; on coarser ones it holds each
    /// fin as a ridge `(1 - q^2)^2` (no slope at its foot, so the grid's interpolant has no
    /// ringing) at least [`FIN_SPACINGS`] spacings wide and lowered to keep about the fin's
    /// cross section, so a coarse level shows a low broad wall rather than a sliver.
    fn shape(&self, lm: &Landmark, p: DVec2, spacing_m: f64) -> (f64, f64) {
        let walls = self.walls_at(spacing_m);
        let half_fin = 0.5 * self.thickness;
        // The ridge's half width keeps its steepest slope, `1.54 h / half_w` with `h` the
        // lowered height `RIDGE_SECTION half_fin height / half_w`, under [`MAX_RIDGE_SLOPE`].
        let half_w = if walls {
            half_fin
        } else {
            let section = RIDGE_SECTION * half_fin * self.height;
            half_fin
                .max(0.5 * FIN_SPACINGS * spacing_m)
                .max((RIDGE_SLOPE_PEAK * section / MAX_RIDGE_SLOPE).sqrt())
        };
        let lowered = (RIDGE_SECTION * half_fin / half_w).min(1.0);
        // The talus is low before the window (under its sill) and full elsewhere.
        let low = APRON_SHARE.min(APRON_UNDER_FLOOR * self.floor / self.height);
        let p8 = |t: f64| {
            let t2 = t * t;
            let t4 = t2 * t2;
            t4 * t4
        };
        let mut best_h = 0.0f64;
        let mut best_r = f64::MAX;
        for k in 0..self.count {
            let (u, a) = self.fin_coords(p, k);
            let (mid, half_l) = self.fin_extent(lm, k);
            let from_mid = (u - mid).abs();
            let tu = (from_mid / half_l.max(1.0)).min(4.0);
            let ta = (a.abs() / half_w).min(8.0);
            let share = self.fin_height(lm, k);
            // The ridge's plan is a superellipse of exponent 8 (without powf, D13).
            let r8 = p8(ta) + p8(tu);
            let ridge = if !walls && r8 < 1.0 {
                let q2 = r8.sqrt().sqrt();
                (1.0 - q2) * (1.0 - q2) * lowered * self.crest(lm, k, u)
            } else {
                0.0
            };
            // Distance from the fin in half widths, beyond its sides or its ends.
            let reach = ta.max(1.0 + (tu - 1.0).max(0.0) * half_l / half_w);
            let t = ((reach - 1.0) / (APRON_REACH - 1.0)).clamp(0.0, 1.0);
            let apron_share = if k == 0 {
                low + (APRON_SHARE - low) * self.clear_of_window(u)
            } else {
                APRON_SHARE
            };
            let apron = apron_share * (1.0 - t * t * (3.0 - 2.0 * t));
            best_h = best_h.max(share * ridge.max(apron));
            let outside = DVec2::new(from_mid - half_l, a.abs() - half_fin);
            best_r = best_r.min(outside.max(DVec2::ZERO).length());
        }
        (best_h, best_r)
    }

    /// The crest of fin `k` at `u` metres along the axis, a share of its height: falling by
    /// [`CREST_END_DROP`] to its ends and by up to [`CREST_VARIATION`] with a seeded noise of
    /// wavelength [`CREST_WAVELENGTH_OVER_HEIGHT`] heights (joint blocks fallen from the crest).
    /// Over the main fin's window it is a low arch ([`LINTEL_CAMBER`]) instead.
    fn crest(&self, lm: &Landmark, k: usize, u: f64) -> f64 {
        let x = u / (CREST_WAVELENGTH_OVER_HEIGHT * self.height);
        let seed = (splitmix64(lm.params.seed ^ k as u64) & 0x7fff_ffff) as i32;
        let n = f64::from(open_simplex_2s_3d(seed, [x; 4], [0.37 * k as f64; 4], [0.0; 4])[0]);
        let (mid, half_l) = self.fin_extent(lm, k);
        let e = ((u - mid).abs() / half_l.max(1.0)).min(1.0);
        let drop = CREST_END_DROP * e * e + CREST_VARIATION * (0.5 + 0.5 * n);
        if k > 0 {
            return 1.0 - drop;
        }
        let c = ((u - self.centre).abs() / (0.5 * self.span + self.thickness)).min(1.0);
        let camber = LINTEL_CAMBER * c * c;
        1.0 - camber - drop * self.clear_of_window(u)
    }

    /// Signed distance (metres) to fin `k` at `local`: a box with walls flaring by
    /// [`FOOT_FLARE`] to the foot, rounded over the crest and the ends, rooted [`FIN_ROOT_M`] below the base, its top following the
    /// crest; scaled by [`FIN_LIPSCHITZ`] for the crest's slope along the fin.
    fn fin(&self, lm: &Landmark, k: usize, local: DVec3) -> f64 {
        let (u, a) = self.fin_coords(DVec2::new(local.x, local.y), k);
        let (mid, half_l) = self.fin_extent(lm, k);
        let down = 1.0 - (local.z / self.height).clamp(0.0, 1.0);
        let half_w = 0.5 * self.thickness * (1.0 + FOOT_FLARE * down * down);
        let top = self.height * self.fin_height(lm, k) * self.crest(lm, k, u);
        let half_z = 0.5 * (top + FIN_ROOT_M);
        let mid_z = 0.5 * (top - FIN_ROOT_M);
        let round = (0.9 * half_w).min(half_z);
        let q = DVec3::new(
            (u - mid).abs() - half_l + round,
            a.abs() - half_w + round,
            (local.z - mid_z).abs() - half_z + round,
        );
        (q.max(DVec3::ZERO).length() + q.max_element().min(0.0) - round) * FIN_LIPSCHITZ
    }

    /// The window's signed distance (metres, negative inside the removed rock) at `local`.
    fn window(&self, local: DVec3) -> f64 {
        let p = DVec2::new(local.x, local.y);
        let (u, a) = self.fin_coords(p, 0);
        let half_s = 0.5 * self.span;
        let spring = self.floor + SPRING_SHARE * self.opening;
        let rise = (1.0 - SPRING_SHARE) * self.opening;
        // Straight legs to the springing, a half ellipse over it, with gradient at most 1: the
        // normalised radius minus one, times the smaller semi axis.
        let q = DVec2::new(u - self.centre, (local.z - spring).max(0.0));
        let e = DVec2::new(q.x / half_s, q.y / rise).length() - 1.0;
        let arch = e * half_s.min(rise);
        let across = a.abs() - CUT_ACROSS_FINS * self.thickness;
        arch.max(self.floor - local.z).max(across)
    }

    /// The fins with the window cut through the main one: signed distance at `local`.
    fn walls(&self, lm: &Landmark, local: DVec3) -> f64 {
        let fins = (0..self.count)
            .map(|k| self.fin(lm, k, local))
            .fold(f64::MAX, f64::min);
        let cut = if self.span > 0.0 && self.opening > 0.0 {
            fins.max(-self.window(local))
        } else {
            fins
        };
        // Weathered faces: ledges and blocks over the walls and the window's rim, the distance
        // scaled so its gradient stays under 1 (a noise's own gradient is about
        // 2.5 amplitude / wavelength).
        let seed = (lm.params.seed & 0x7fff_ffff) as i32;
        let noise = |seed: i32, x: DVec3| {
            f64::from(open_simplex_2s_3d(seed, [x.x; 4], [x.y; 4], [x.z; 4])[0])
        };
        let (long, tall) = LEDGE_WAVELENGTH_M;
        let ledges = noise(seed, local / DVec3::new(long, long, tall));
        let blocks = noise(seed ^ 0x51AB, local / BLOCK_WAVELENGTH_M);
        let gradient = 1.0 + 2.5 * (LEDGE_M / tall + BLOCK_M / BLOCK_WAVELENGTH_M);
        (cut + LEDGE_M * ledges + BLOCK_M * blocks) / gradient
    }

    /// Whether the ground `outside_m` metres from the nearest wall is bare slickrock: within a
    /// reach varied by a noise, so the outcrop has an irregular edge.
    fn slickrock(&self, lm: &Landmark, p: DVec2, outside_m: f64) -> bool {
        let x = p / SLICKROCK_WAVELENGTH_M;
        let seed = (splitmix64(lm.params.seed ^ 0x511C) & 0x7fff_ffff) as i32;
        let n = f64::from(open_simplex_2s_3d(seed, [x.x; 4], [x.y; 4], [0.0; 4])[0]);
        let (lo, hi) = SLICKROCK_FINS;
        outside_m < self.thickness * (lo + (hi - lo) * (0.5 + 0.5 * n))
    }

    /// The bounding sphere of the walls in the local frame, two of the finest wall level's
    /// voxels and 8 m beyond them.
    fn bounds(&self) -> SdfBounds {
        let n = DVec2::new(self.axis.y, -self.axis.x);
        let across = 0.5 * (self.count as f64 - 1.0) * self.spacing;
        let c = n * across;
        let half = DVec3::new(
            self.half_along(),
            across + CUT_ACROSS_FINS * self.thickness,
            0.5 * (self.height + FIN_ROOT_M),
        );
        SdfBounds {
            centre: DVec3::new(c.x, c.y, 0.5 * (self.height - FIN_ROOT_M)),
            radius_m: half.length() + 2.0 * self.max_voxel_m() + 8.0,
        }
    }
}

/// Polynomial smooth maximum of `a` and `b` with width `k`.
fn smooth_max(a: f64, b: f64, k: f64) -> f64 {
    if k <= 0.0 {
        return a.max(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.max(b) + h * h * k * 0.25
}

/// Whether a family is sandstone (the rock fins and arches form in).
fn is_sandstone(family: RockFamily) -> bool {
    matches!(family, RockFamily::Sandstone | RockFamily::RedSandstone)
}

impl Recipe for Arch {
    fn kind(&self) -> LandmarkKind {
        LandmarkKind::Arch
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
        let gravity =
            (PlanetParams::REFERENCE_GRAVITY_M_S2 / params.surface_gravity_m_s2).min(GRAVITY_CAP);
        let span_top = params.atlas.arch_span_m * gravity;
        let mut out = Vec::new();
        for v in 0..view.vertex_count() {
            let h = splitmix64(seed ^ (v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            if (h >> 11) as f64 * (1.0 / (1u64 << 53) as f64) >= CANDIDATE_SHARE {
                continue;
            }
            let e = view.elevation_m(v);
            if !view.continental(v) || e < MIN_ELEVATION_M || view.slope(v) > SITE_SLOPE {
                continue;
            }
            let (Some((temperature, moisture)), Some(drain)) = (view.climate(v), view.drainage(v))
            else {
                continue;
            };
            if moisture > DRY_MOISTURE
                || temperature < MIN_TEMPERATURE_C
                || drain.lake
                || drain.log10_area_m2 > MAX_LOG10_AREA_M2
            {
                continue;
            }
            let province = view.province(v);
            let kind_weight = match province.kind {
                ProvinceKind::Platform | ProvinceKind::Basin => 1.0,
                ProvinceKind::Rift | ProvinceKind::Orogen | ProvinceKind::VolcanicPlateau => 0.5,
                _ => continue,
            };
            // The band the fins stand in: the one at the surface, else the column's first
            // sandstone band at a lower score (an outcrop of it nearby).
            let column = &province.rock_column;
            let depth = (f64::from(province.datum_m) - e).max(0.0);
            let (band, outcrop) = match column.stratum_at(view.dir(v), depth) {
                Some(b) if is_sandstone(b.family) => (*b, 1.0),
                _ => match column.bands.iter().find(|b| is_sandstone(b.family)) {
                    Some(b) => (*b, 0.35),
                    None => continue,
                },
            };
            let hardness = f64::from(band.hardness);
            if hardness < MIN_HARDNESS {
                continue;
            }
            let mut draw = Draw(h);
            let dryness = 1.0 - moisture / DRY_MOISTURE;
            let flatness = 1.0 - view.slope(v) / SITE_SLOPE;
            let strength = (hardness / REFERENCE_HARDNESS).clamp(0.5, 1.3);
            let joint = f64::from(band.joint_spacing_m);
            let thickness = (2.0 * joint).clamp(MIN_FIN_M, MAX_FIN_M);
            let span_max = span_top * strength.min(1.0);
            let span = (span_max * draw.range(0.35, 1.0)).max(MIN_SPAN_M);
            if span_max < MIN_SPAN_M {
                continue;
            }
            let opening = span * draw.range(OPENING_OVER_SPAN.0, OPENING_OVER_SPAN.1);
            let lintel = (span * draw.range(LINTEL_OVER_SPAN.0, LINTEL_OVER_SPAN.1) / strength)
                .max(thickness);
            let floor = draw.range(SILL_M.0, SILL_M.1) + SILL_OVER_OPENING * opening;
            let height = floor + opening + lintel;
            let length = (height * draw.range(LENGTH_OVER_HEIGHT.0, LENGTH_OVER_HEIGHT.1))
                .max(span + 4.0 * thickness);
            // The opening sits clear of the fin's rounded ends.
            let slack = (0.5 * length - 0.5 * span - 2.0 * thickness).max(0.0);
            let centre = draw.range(-slack, slack) * 0.6;
            let count = 1.0 + (draw.unit() * 5.0).floor().min(4.0);
            let spacing = thickness * draw.range(SPACING_OVER_FIN.0, SPACING_OVER_FIN.1);
            let mut axis = DVec2::new(draw.range(-1.0, 1.0), draw.range(-1.0, 1.0));
            if axis.length_squared() < 1.0e-6 {
                axis = DVec2::X;
            }
            let axis = axis.normalize();
            let mut values = [0.0f32; 16];
            values[0] = height as f32;
            values[1] = length as f32;
            values[2] = thickness as f32;
            values[3] = axis.x as f32;
            values[4] = axis.y as f32;
            values[5] = span as f32;
            values[6] = opening as f32;
            values[7] = floor as f32;
            values[8] = centre as f32;
            values[9] = f32::from(band.family as u8);
            values[10] = joint as f32;
            values[11] = hardness as f32;
            values[12] = count as f32;
            values[13] = spacing as f32;
            values[14] = lintel as f32;
            values[15] = province.age_myr;
            let field = Field::of(&Landmark {
                id: 0,
                kind: LandmarkKind::Arch,
                dir: view.dir(v),
                footprint_m: 1.0,
                base_m: e as f32,
                score: 0.0,
                params: LandmarkParams { seed: h, values },
            });
            let score = kind_weight
                * outcrop
                * (0.3 + 0.7 * dryness)
                * (0.5 + 0.5 * flatness)
                * (0.4 + 0.6 * span / span_top.max(1.0))
                * (0.5 + 0.5 * draw.unit());
            out.push(LandmarkSite {
                dir: view.dir(v),
                footprint_m: field.footprint_m(),
                score: score as f32,
                params: LandmarkParams {
                    seed: splitmix64(h ^ 0x4152_4348),
                    values,
                },
            });
        }
        out
    }

    fn write_elevation(&self, grid: &mut ElevationGrid<'_>, lm: &Landmark) {
        write_height_terms(self, grid, lm);
        // The fins are the province's sandstone band alone, so the terrain pass colours them by
        // its family.
        let family =
            RockFamily::from_u8(lm.params.values[9] as u8).unwrap_or(RockFamily::Sandstone);
        let datum = f64::from(lm.base_m) + f64::from(lm.params.values[0]);
        if let Some(id) = grid.add_intrusion(family, lm.dir, datum, lm.params.values[15]) {
            for v in grid.nodes_within(lm.dir, lm.footprint_m) {
                grid.set_province(v, id);
            }
        }
    }

    fn height_term(&self, lm: &Landmark, at: &TermPoint) -> f64 {
        if at.distance_m >= lm.footprint_m {
            return 0.0;
        }
        let f = Field::of(lm);
        let base = f64::from(lm.base_m);
        let (rel, _) = f.shape(lm, DVec2::new(at.east_m, at.north_m), at.spacing_m);
        // The ground levelled to the base over the core, so every fin and its window stand on
        // the same floor; the levelling fades out before the footprint.
        let core = LEVEL_CORE * lm.footprint_m;
        let t = ((at.distance_m - core) / (0.97 * lm.footprint_m - core)).clamp(0.0, 1.0);
        let fade = 1.0 - t * t * (3.0 - 2.0 * t);
        let level = (base - at.ground_m).clamp(-LEVEL_LIMIT_M, LEVEL_LIMIT_M) * fade;
        let ground = at.ground_m + level;
        let target = base + f.height * rel;
        let raised = smooth_max(ground, target, BLEND_SHARE * f.height) - ground;
        let (lo, hi) = self.height_bounds_m(lm);
        (level + raised * fade).clamp(lo, hi)
    }

    fn height_bounds_m(&self, lm: &Landmark) -> (f64, f64) {
        (
            -LEVEL_LIMIT_M,
            LEVEL_LIMIT_M + f64::from(lm.params.values[0]) * 1.05,
        )
    }

    fn sdf_bounds(&self, lm: &Landmark) -> Option<SdfBounds> {
        Some(Field::of(lm).bounds())
    }

    /// The fins as vertical walls with the window through the main one, joined as a union
    /// (the window never cuts the ground: its floor stands above the talus).
    fn sdf_term(&self, lm: &Landmark, local: DVec3) -> Option<SdfTerm> {
        Some(SdfTerm::Union(Field::of(lm).walls(lm, local)))
    }

    /// The window opens only at levels whose voxels resolve the fin and the lintel with
    /// [`VOXELS_ACROSS_FIN`] voxels: a coarser level smears the fin lower and wider, and a window
    /// cut through it would leave a lintel thinner than a voxel, which breaks into floating
    /// fragments. Coarser levels show the fin whole.
    fn sdf_max_voxel_m(&self, lm: &Landmark) -> f64 {
        Field::of(lm).max_voxel_m()
    }

    fn material_term(&self, lm: &Landmark, q: &MaterialQuery) -> Option<Material> {
        let f = Field::of(lm);
        let p = DVec2::new(q.at.east_m, q.at.north_m);
        let (rel, outside_m) = f.shape(lm, p, 0.0);
        if q.in_sdf || outside_m <= 0.0 {
            Some(Material::ROCK)
        } else if rel > 0.01 && q.depth_m < 1.5 {
            Some(Material::GRAVEL)
        } else if f.slickrock(lm, p, outside_m) {
            // Bare rock of the same sandstone around the fins, so nothing grows in the slots
            // and the field reads as one outcrop.
            Some(Material::ROCK)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn landmark(seed: u64, count: f32, span: f32) -> Landmark {
        let thickness = 18.0f32;
        let opening = 0.6 * span;
        let lintel = (0.25 * span).max(thickness);
        let floor = 2.0f32;
        let height = floor + opening + lintel;
        let mut values = [0.0f32; 16];
        values[0] = height;
        values[1] = (5.0 * height).max(span + 4.0 * thickness);
        values[2] = thickness;
        values[3] = 0.8;
        values[4] = 0.6;
        values[5] = span;
        values[6] = opening;
        values[7] = floor;
        values[8] = 0.0;
        values[9] = f32::from(RockFamily::RedSandstone as u8);
        values[10] = 7.0;
        values[11] = 0.55;
        values[12] = count;
        values[13] = 2.4 * thickness;
        values[14] = lintel;
        let mut lm = Landmark {
            id: 0,
            kind: LandmarkKind::Arch,
            dir: DVec3::new(0.3, 0.4, 0.866).normalize(),
            footprint_m: 1.0,
            base_m: 300.0,
            score: 1.0,
            params: LandmarkParams { seed, values },
        };
        lm.footprint_m = Field::of(&lm).footprint_m();
        lm
    }

    fn at(lm: &Landmark, east_m: f64, north_m: f64, ground_m: f64) -> TermPoint {
        let r = 600_000.0;
        let (e, n) = lm.frame();
        let p = lm.dir * r + e * east_m + n * north_m;
        lm.term_point(p.normalize(), r, ground_m)
    }

    /// On a coarse level's grid the main fin is a ridge rising to most of its height; on the
    /// levels that draw walls the height term holds only the levelled floor and the apron (the
    /// walls are the signed distance term); between the fins the floor stays at the base; the
    /// term is zero at the footprint and within its bounds everywhere.
    #[test]
    fn the_fins_rise_from_a_levelled_floor_and_fade_inside_the_footprint() {
        let m = Arch;
        let lm = landmark(5, 3.0, 50.0);
        let f = Field::of(&lm);
        let base = f64::from(lm.base_m);
        let coarse = |east: f64, north: f64, ground: f64, spacing: f64| {
            let mut p = at(&lm, east, north, ground);
            p.spacing_m = spacing;
            m.height_term(&lm, &p) + ground
        };
        // The finest grid that draws the ridge instead of the walls.
        let first = 1.01 * SPACING_MAX_OVER_MEAN * f.max_voxel_m();
        let ridge = coarse(0.0, 0.0, 320.0, first);
        assert!(
            ridge - base > 0.15 * f.height && ridge - base < 1.06 * f.height,
            "ridge {ridge}"
        );
        // Wider grids widen and lower it.
        assert!(coarse(0.0, 0.0, 320.0, 30.0) < ridge);
        let fine = coarse(0.0, 0.0, 320.0, 1.0825);
        assert!(fine - base < 0.1 * f.height + 1.0, "fine {fine}");
        // Halfway between the main fin and the next: the levelled floor.
        let gap = DVec2::new(f.axis.y, -f.axis.x) * (0.5 * f.spacing);
        let floor = coarse(gap.x, gap.y, 330.0, 0.0);
        assert!(floor - base < 0.05 * f.height + 1.0, "floor {floor}");
        let (lo, hi) = m.height_bounds_m(&lm);
        for spacing in [0.0, 4.0, 30.0] {
            for k in 0..2000 {
                let x = f64::from(k) * lm.footprint_m / 1000.0;
                for g in [200.0, 300.0, 420.0] {
                    let h = coarse(x * 0.6, x * 0.8, g, spacing) - g;
                    assert!(h >= lo && h <= hi, "{x}: {h}");
                    if x >= lm.footprint_m {
                        assert_eq!(h, 0.0);
                    }
                }
            }
        }
    }

    /// The walls stand to the fin's height, the window is open through the main fin under a
    /// solid lintel with rock beside it, the term is positive beyond two voxels inside its
    /// bounds, and the bounds lie inside the footprint.
    #[test]
    fn the_window_opens_under_a_lintel_inside_its_bounds() {
        let m = Arch;
        for (count, span) in [(1.0f32, 20.0f32), (3.0, 50.0), (5.0, 120.0)] {
            let lm = landmark(11, count, span);
            let f = Field::of(&lm);
            let b = m.sdf_bounds(&lm).expect("an arch has bounds");
            let term = |p: DVec3| match m.sdf_term(&lm, p) {
                Some(SdfTerm::Union(d)) => d,
                other => panic!("a union, got {other:?}"),
            };
            let along = DVec3::new(f.axis.x, f.axis.y, 0.0);
            let mid = along * f.centre + DVec3::Z * (f.floor + 0.5 * f.opening);
            let d = term(mid);
            assert!(
                d > 0.3 * f.opening.min(f.span).min(f.thickness),
                "{span}: {d}"
            );
            let lintel = along * f.centre + DVec3::Z * (f.floor + f.opening + 0.5 * f.lintel);
            assert!(term(lintel) < -1.0, "{span}: lintel {}", term(lintel));
            let beside = along * (f.centre + 0.5 * f.span + 0.5 * f.thickness)
                + DVec3::Z * (f.floor + 0.5 * f.opening);
            assert!(term(beside) < -1.0, "{span}: beside {}", term(beside));
            assert!(term(DVec3::Z * (f.height - 1.5)) < 0.0, "{span}: crest");
            assert!(term(DVec3::Z * (f.height + 2.0)) > 0.0, "{span}: above");
            for k in 0..400u64 {
                let mut draw = Draw(splitmix64(k));
                let dir = draw.direction();
                let p = b.centre + dir * (b.radius_m - 2.0 * m.sdf_max_voxel_m(&lm));
                assert!(
                    term(p) > 2.0 * m.sdf_max_voxel_m(&lm),
                    "{span}: {dir} {}",
                    term(p)
                );
            }
            assert!(b.centre.truncate().length() + b.radius_m < lm.footprint_m);
        }
    }

    /// The arches of seed 1 on a 128 cell atlas at gravity `g` and `arch_span_m` `span`.
    fn built(g: f64, span: f64) -> Vec<Landmark> {
        let params = PlanetParams {
            surface_gravity_m_s2: g,
            atlas: vx_core::AtlasParams {
                cells_per_face: 128,
                arch_span_m: span,
                ..vx_core::AtlasParams::default()
            },
            ..PlanetParams::default()
        };
        let atlas = crate::PlanetAtlas::build(1, &params, 4, &crate::AtlasProgress::default());
        atlas
            .landmarks()
            .landmarks()
            .iter()
            .filter(|l| l.kind == LandmarkKind::Arch)
            .copied()
            .collect()
    }

    /// Arches are rare (at most the planet count), sit in sandstone, keep their span within the
    /// strength and gravity limit (`arch_span_m` times `min(g_ref / g, 2)`), and a light world
    /// carries longer spans than the reference one; both ends of the `arch_span_m` range build.
    #[test]
    fn arches_are_rare_and_spans_follow_strength_and_gravity() {
        let mut widest = Vec::new();
        for (g, span) in [
            (9.81, 90.0),
            (3.7, 90.0),
            (9.81, *vx_core::AtlasParams::ARCH_SPAN_RANGE_M.start()),
            (9.81, *vx_core::AtlasParams::ARCH_SPAN_RANGE_M.end()),
        ] {
            let arches = built(g, span);
            let params = PlanetParams::default();
            assert!(arches.len() <= Arch.max_count(&params), "{g} {span}");
            let limit = span * (9.81 / g).min(GRAVITY_CAP) * 1.0001;
            for a in &arches {
                let f = Field::of(a);
                let family = RockFamily::from_u8(a.params.values[9] as u8).expect("a family");
                assert!(is_sandstone(family), "{family:?}");
                assert!(
                    f.span >= MIN_SPAN_M - 1e-3 && f.span <= limit,
                    "{g}: {}",
                    f.span
                );
                assert!(f.height >= f.floor + f.opening + f.thickness - 1e-3);
                assert!(f64::from(a.params.values[11]) >= MIN_HARDNESS);
            }
            println!(
                "g {g} arch_span_m {span}: {} arches, spans {:?}",
                arches.len(),
                arches
                    .iter()
                    .map(|a| a.params.values[5].round())
                    .collect::<Vec<_>>()
            );
            widest.push(
                arches
                    .iter()
                    .map(|a| f64::from(a.params.values[5]))
                    .fold(0.0, f64::max),
            );
        }
        assert!(widest[0] > 0.0, "no arch at seed 1");
        assert!(
            widest[1] > widest[0],
            "light {} reference {}",
            widest[1],
            widest[0]
        );
    }

    /// A sampler on the placeholder with an arch field of `count` fins and `span` placed on a
    /// low plain.
    fn sampler(count: f32, span: f32) -> (crate::PlanetSampler, Landmark) {
        use std::sync::Arc;
        let p = PlanetParams {
            atlas: vx_core::AtlasParams {
                cells_per_face: 256,
                ..vx_core::AtlasParams::default()
            },
            ..PlanetParams::default()
        };
        let base = crate::PlanetAtlas::placeholder(1, &p);
        let dir = (0..20_000u64)
            .map(|k| {
                let mut draw = Draw(splitmix64(k ^ 0xA2C4));
                draw.direction()
            })
            .find(|&d| (150.0..700.0).contains(&base.elevation_m(d)))
            .expect("land on the placeholder");
        let lm = landmark(21, count, span);
        let atlas = super::super::atlas_with_landmarks(
            1,
            &p,
            &[(LandmarkKind::Arch, dir, lm.footprint_m, lm.params)],
        );
        let s = crate::PlanetSampler::new(1, &p, 1.0, Arc::new(atlas));
        let placed = s.atlas().landmarks().landmarks()[0];
        (s, placed)
    }

    /// Solid samples of `level` (chunk fills, as the game samples them) over the world aligned
    /// box holding the local box `lo` to `hi`, x fastest: the grid's size and its samples.
    fn solid_grid(
        s: &crate::PlanetSampler,
        lm: &Landmark,
        level: u8,
        lo: DVec3,
        hi: DVec3,
    ) -> (glam::IVec3, glam::IVec3, Vec<bool>) {
        use glam::IVec3;
        use vx_core::{CHUNK_SIZE, WorldConfig, WorldPos};
        use vx_voxel::{Chunk, ChunkKey};
        let config = WorldConfig {
            voxel_size_m: 1.0,
            ..WorldConfig::default()
        };
        let mut wmin = DVec3::splat(f64::MAX);
        let mut wmax = DVec3::splat(f64::MIN);
        for k in 0..8 {
            let c = DVec3::new(
                if k & 1 == 0 { lo.x } else { hi.x },
                if k & 2 == 0 { lo.y } else { hi.y },
                if k & 4 == 0 { lo.z } else { hi.z },
            );
            let w = lm.to_body(c, s.radius_m());
            wmin = wmin.min(w);
            wmax = wmax.max(w);
        }
        let kmin = ChunkKey::containing_at(WorldPos::body_fixed(wmin), level, &config);
        let kmax = ChunkKey::containing_at(WorldPos::body_fixed(wmax), level, &config);
        let n = CHUNK_SIZE as i32;
        let origin = kmin.as_ivec3() * n;
        let size = (kmax.as_ivec3() - kmin.as_ivec3() + IVec3::ONE) * n;
        let mut solid = vec![false; (size.x * size.y * size.z) as usize];
        for kz in kmin.z..=kmax.z {
            for ky in kmin.y..=kmax.y {
                for kx in kmin.x..=kmax.x {
                    let key = ChunkKey::at_level(level, kx, ky, kz);
                    let mut chunk = Chunk::new(key, 1.0);
                    s.fill_chunk(&mut chunk);
                    for z in 0..n {
                        for y in 0..n {
                            for x in 0..n {
                                let g = key.as_ivec3() * n + IVec3::new(x, y, z) - origin;
                                let i = (g.x + size.x * (g.y + size.y * g.z)) as usize;
                                solid[i] =
                                    chunk.get(x as isize, y as isize, z as isize).is_inside();
                            }
                        }
                    }
                }
            }
        }
        (origin, size, solid)
    }

    /// Solid components (six connected) touching no side of the grid: rock floating in the air.
    fn islands(size: glam::IVec3, solid: &[bool]) -> Vec<(usize, usize)> {
        let mut seen = vec![false; solid.len()];
        let mut out = Vec::new();
        let at = |x: i32, y: i32, z: i32| (x + size.x * (y + size.y * z)) as usize;
        for start in 0..solid.len() {
            if !solid[start] || seen[start] {
                continue;
            }
            seen[start] = true;
            let mut work = vec![start];
            let mut count = 0usize;
            let mut touches = false;
            while let Some(i) = work.pop() {
                count += 1;
                let i = i as i32;
                let (x, y, z) = (i % size.x, (i / size.x) % size.y, i / (size.x * size.y));
                if x == 0
                    || y == 0
                    || z == 0
                    || x == size.x - 1
                    || y == size.y - 1
                    || z == size.z - 1
                {
                    touches = true;
                }
                for (dx, dy, dz) in [
                    (1, 0, 0),
                    (-1, 0, 0),
                    (0, 1, 0),
                    (0, -1, 0),
                    (0, 0, 1),
                    (0, 0, -1),
                ] {
                    let (a, b, c) = (x + dx, y + dy, z + dz);
                    if a < 0 || b < 0 || c < 0 || a >= size.x || b >= size.y || c >= size.z {
                        continue;
                    }
                    let j = at(a, b, c);
                    if solid[j] && !seen[j] {
                        seen[j] = true;
                        work.push(j);
                    }
                }
            }
            if !touches {
                out.push((count, start));
            }
        }
        out
    }

    /// At level 0 the window is open through the main fin under a solid lintel; at every level
    /// to 6 the field leaves no rock floating in the air (the arch may vanish at coarse levels,
    /// but never as islands), for a short and a long span.
    #[test]
    fn the_arch_stands_at_level_0_and_leaves_no_islands_at_any_level() {
        for (count, span) in [(1.0f32, 30.0f32), (3.0, 70.0), (5.0, 110.0)] {
            let (s, lm) = sampler(count, span);
            let f = Field::of(&lm);
            let along = DVec3::new(f.axis.x, f.axis.y, 0.0);
            let across = DVec3::new(-f.axis.y, f.axis.x, 0.0);
            let mid = along * f.centre + DVec3::Z * (f.floor + 0.5 * f.opening);
            for k in -4..=4 {
                let p = mid + across * (f64::from(k) * 0.25 * f.thickness);
                let (d, _) = s.sample(lm.to_body(p, s.radius_m()), 0);
                assert!(d > 0.0, "span {span}: rock in the window at {k}: {d}");
            }
            let lintel = along * f.centre + DVec3::Z * (f.floor + f.opening + 0.5 * f.thickness);
            let (d, m) = s.sample(lm.to_body(lintel, s.radius_m()), 0);
            assert!(d < 0.0, "span {span}: no lintel: {d}");
            assert_eq!(m, Material::ROCK);
            let half = 0.5 * f.span + 3.0 * f.thickness;
            // Level 0 of the widest field costs most of the test; levels 1 to 6 hold its forms.
            let first = u8::from(count > 3.0);
            for level in first..=6u8 {
                let v = f64::from(1u32 << level);
                let lo = along * (f.centre - half) - across * (3.0 * f.thickness)
                    + DVec3::Z * (-4.0 * v - 20.0);
                let hi = along * (f.centre + half)
                    + across * (3.0 * f.thickness)
                    + DVec3::Z * (f.height + 4.0 * v);
                let (lo, hi) = (lo.min(hi), lo.max(hi));
                let (origin, size, solid) = solid_grid(&s, &lm, level, lo, hi);
                let found: Vec<(usize, DVec3)> = islands(size, &solid)
                    .into_iter()
                    .map(|(count, i)| {
                        let i = i as i32;
                        let g = glam::IVec3::new(
                            i % size.x,
                            (i / size.x) % size.y,
                            i / (size.x * size.y),
                        ) + origin;
                        let local = lm.to_local(g.as_dvec3() * v, s.radius_m());
                        let local = DVec3::new(
                            local.x * f.axis.x + local.y * f.axis.y,
                            -local.x * f.axis.y + local.y * f.axis.x,
                            local.z,
                        );
                        (count, local)
                    })
                    .collect();
                assert!(
                    found.is_empty(),
                    "span {span} level {level}: islands (samples, along across up) {found:?}, \
                     fin {f:?}"
                );
            }
        }
    }
}
