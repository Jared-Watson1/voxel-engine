//! The escarpment falls recipe (D68, D53): a river dropping over a hard lip into a plunge pool
//! at the head of the gorge its own retreat has cut.
//!
//! Process: where a river crosses from hard rock onto softer rock below it (the edge of a
//! plateau or table mountain, a fault or rift wall, the lip of a hanging valley), the soft rock
//! under the lip is scoured and undercut by the plunging water until the caprock above breaks
//! off, so the step stays sharp and walks upstream, leaving a narrow gorge below it with the
//! escarpment the falls started from at its mouth (Niagara: a 30 m dolostone caprock over
//! shale, about 11 km of gorge since the ice left, retreat over 1 m a year before the flow was
//! diverted, now under 0.3 m). Hard rock with several hard beds over soft ones breaks into a
//! staircase of tiers; one thick caprock keeps a single drop. The drop takes the fall of the
//! river's own profile where it steepens (a knickpoint) at a hardness contrast, so its height
//! follows the relief, and the water leaves the brink at the critical velocity of the overfall
//! `(g q)^(1/3)` (q the discharge per metre of width) and falls on a ballistic arc
//! `z = g x^2 / (2 v^2)`, so a large river throws its curtain farther from the wall than a
//! stream and a light world throws it farther still; the plunge pool lies where the arc lands.
//!
//! Calibration (cited from the sources checked in M4.8, 2026-12-23):
//! - Heights: Angel Falls 979 m in all, its longest single drop about 807 m, off Auyan tepui;
//!   Kaieteur 226 m, the largest single drop; Victoria 108 m over a lip of about 1,700 m in
//!   basalt; Niagara's Horseshoe about 52 m and 790 m across (Wikipedia, "Angel Falls",
//!   "Kaieteur Falls"; Guinness World Records, "Highest waterfall"; SERC Carleton, "Niagara
//!   Falls"). The drop is capped at [`DROP_CAP_M`] and a single tier at [`TIER_CAP_M`] at
//!   Earth's gravity, both scaled by `g_ref / g` as relief is (D69).
//! - Retreat and caprock: New York State Museum, "Niagara Falls geology" (one foot a year now,
//!   three to five before); SERC, "Niagara Falls" (Lockport dolomite over Rochester shale,
//!   gorge of over 11 km). The gorge here is 15 to 70 % of the reach below the lip, longer in
//!   softer rock and for a larger river.
//! - Form: Scheingross and Lamb 2021 and Lamb and Dietrich 2009 (plunge pool depth comparable
//!   to its radius, undercutting below tall falls); Baynes et al. 2018, Scientific Reports
//!   ("tall waterfalls form large plunge pools, short ones a series of small steps", the
//!   threshold of a knickpoint over five flow depths for an undercutting pool). Pools here are
//!   as deep as a fraction of the drop, at most their radius.
//! - The overfall: the brink velocity of a free overfall is the critical velocity
//!   `sqrt(g y_c)` with `y_c = (q^2 / g)^(1/3)` (open channel hydraulics, Chow 1959).
//!
//! The landmark sits on one river segment (from point `k` to `k + 1` of a river); its centre is
//! the lip, on the river's spline, and its frame's flow axis is the spline's tangent there. The
//! form is a function of the along axis coordinate `a` (0 at the lip, `-U` at point `k`, `D` at
//! point `k + 1`) and the across coordinate `c`:
//! - the river level `R(a)`: the segment's upstream level on a gentle reach to the lip, then
//!   per tier a ballistic drop and a plunge pool, ledges between, and a gentle reach to the
//!   downstream level, so it equals the atlas levels at both points;
//! - the plateau: the ground plus `T(a) - Lpw(a)` (the lip's reach level against the atlas
//!   level along the segment) upstream of the escarpment at `a = G(c)`, the ground plus
//!   `R(a) - Lpw(a)` below it, faded across the scarp's half length;
//! - the gorge: a stadium from the lip to the reach's end whose floor follows the river level
//!   with vertical steps at the tier lips and the plunge pools, joined to the plateau by walls
//!   as steep as the rock holds.
//!
//! The river function ([`crate::rivers`]) reads the same `R(a)` for the segment, so the water
//! follows the drop exactly, as a near vertical sheet of white water; the carve keeps its valley
//! sides off the gorge walls (`confinement`).
//!
//! Stage: post hydrology (the form is made by the river).
//!
//! [`LandmarkParams::values`] layout: 0 and 1 the flow axis (east, north), 2 `U` and 3 `D`
//! (metres), 4 to 8 the atlas river level at five even steps of `a` from `-U` to `D`, 9 the tier
//! count, 10 `k = g / (2 v^2)` (1 / m), 11 the brink velocity `v` (m/s), 12 the gorge length `G`
//! to the escarpment (m), 13 the gorge half width (m), 14 the channel width at the lip (m), 15
//! the wall slope (rise over run). [`LandmarkParams::seed`]: the river index in bits 32 to 63,
//! the first segment's first point in bits 8 to 31, the segment count in bits 4 to 7, the
//! [`Setting`] in bits 0 to 3.

use std::collections::BTreeMap;

use glam::{DVec2, DVec3};
use vx_core::PlanetParams;
use vx_voxel::Material;

use crate::atlas::hydrology::log10_det;
use crate::atlas::{PlanetAtlas, RiverPoint};
use crate::geology::{BoundaryClass, ProvinceKind};
use crate::river_curve::smoothstep;
use crate::rivers::{RiverShape, controls, level_curve, spline};
use crate::seed::splitmix64;

use super::{
    AtlasView, Landmark, LandmarkKind, LandmarkParams, LandmarkSite, MaterialQuery, Recipe,
    RecipeStage, TermPoint,
};

/// The falls recipe.
pub struct Falls;

/// Radius at which the counts and spacings hold; counts scale with the area.
const REFERENCE_RADIUS_M: f64 = 600_000.0;
/// Most falls on a 600 km planet at density 1.
const MAX_COUNT: f64 = 10.0;
/// Least spacing between two falls at 600 km, metres.
const MIN_SPACING_M: f64 = 30_000.0;
/// Least drop of a remarkable fall, metres.
const MIN_DROP_M: f64 = 35.0;
/// Highest total drop and highest single tier at Earth's gravity (Angel Falls in all and its
/// longest drop, rounded), metres; scaled by `g_ref / g`.
const DROP_CAP_M: f64 = 1_000.0;
const TIER_CAP_M: f64 = 800.0;
/// Least discharge, m^3/s: a trickle makes no fall worth the name.
const MIN_DISCHARGE_M3_S: f64 = 1.5;
/// Gradient of the river on the caprock above the lip and on the ledges and the reach below.
const S_UP: f64 = 0.004;
const S_DOWN: f64 = 0.003;
/// Least ratio of the segment's slope to the steeper of its neighbours': the profile must
/// steepen here (a knickpoint).
const KNICK_CONTRAST: f64 = 1.15;
/// Largest turn between the chords meeting at either end of the segment (cosine).
const STRAIGHT_COS: f64 = 0.75;
/// Hardness drop downwards that makes a tier's lip (a hard bed over a soft one).
const LIP_CONTRAST: f32 = 0.15;
/// Most tiers.
const MAX_TIERS: usize = 4;
/// Widest half length of the scarp the lip lies in, metres (it bounds the footprint).
const SCARP_HALF_MAX_M: f64 = 3_000.0;
/// Longest reach upstream or downstream of the lip at 600 km, metres (three segments of the
/// default 512 cell atlas are about 6 km).
const MAX_REACH_M: f64 = 8_000.0;
/// Most river segments one fall takes the drop of.
const MAX_SPAN: usize = 3;
/// Share of the segment at each end over which the river's level returns to the atlas curve.
const END_FADE: f64 = 0.12;
/// The escarpment's half length across the flow as a share of the segment, per setting.
const SCARP_SHARE: [f64; 4] = [0.5, 0.6, 0.9, 0.35];
/// Lateral fade of the escarpment beyond its half length, as a share of it.
const SCARP_FADE: f64 = 0.35;
/// Amplitude of the escarpment's lobes as a share of the room around it, per setting (a fault
/// is straight, a retreating scarp lobed).
const SCARP_LOBES: [f64; 4] = [0.45, 0.3, 0.1, 0.25];
/// Most the term lowers the ground beyond the drop (the ground's own noise), metres.
const GROUND_ALLOWANCE_M: f64 = 300.0;
/// Narrowest and widest gorge walls (the horizontal run from the floor to the rim), metres.
const WALL_MIN_M: f64 = 6.0;
const WALL_MAX_M: f64 = 80.0;
/// Benches in a gorge wall and how sharp they are (0 none, 1 level treads).
const WALL_BENCHES: f64 = 4.0;
const BENCH_SHARE: f64 = 0.9;
/// Farthest a gorge wall's alcoves stand back, as a share of the gorge's half width.
const ALCOVE_SHARE: f64 = 0.8;
/// Side slope of the old valley above the gorge, and how far its foot is rounded, metres.
const VALLEY_SIDE_SLOPE: f64 = 0.35;
const SHELF_ROUND_M: f64 = 12.0;
/// Deepest plunge pool, metres.
const POOL_DEPTH_MAX_M: f64 = 40.0;

/// The geological setting of a fall (stored in the seed's low byte; names for the tools).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Setting {
    /// A retreating escarpment of layered rock.
    Scarp = 0,
    /// The edge of a table mountain of hard sandstone or quartzite.
    Tepui = 1,
    /// A rift or fault wall.
    RiftWall = 2,
    /// The lip of a hanging valley over a deeper glacial trough.
    HangingValley = 3,
}

impl Setting {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Tepui,
            2 => Self::RiftWall,
            3 => Self::HangingValley,
            _ => Self::Scarp,
        }
    }

    /// Lower case name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Scarp => "escarpment",
            Self::Tepui => "table mountain",
            Self::RiftWall => "rift wall",
            Self::HangingValley => "hanging valley",
        }
    }
}

/// The river segment (river index, first point) a falls landmark sits on.
pub fn segment_of(lm: &Landmark) -> (u32, u32) {
    (
        (lm.params.seed >> 32) as u32,
        ((lm.params.seed >> 8) & 0xff_ffff) as u32,
    )
}

/// The setting of a falls landmark.
pub fn setting_of(lm: &Landmark) -> Setting {
    Setting::from_u8((lm.params.seed & 0xf) as u8)
}

/// The number of river segments a falls landmark spans (1 to `MAX_SPAN`).
pub fn span_of(lm: &Landmark) -> u32 {
    (((lm.params.seed >> 4) & 0xf) as u32).clamp(1, MAX_SPAN as u32)
}

/// The total drop of a falls landmark (lip to the last pool's surface), metres, and its tier
/// count.
pub fn drop_of(lm: &Landmark) -> (f64, usize) {
    let s = Shape::of(lm);
    (s.tl - s.tiers[s.n - 1].bot, s.n)
}

/// A line for the tools: setting, drop, tiers, brink speed, arc, gorge and river.
pub fn describe(lm: &Landmark) -> String {
    let s = Shape::of(lm);
    let (river, from) = segment_of(lm);
    let t = s.tiers[0];
    format!(
        "{} falls over {} segment(s): drop {:.0} m in {} tier(s), lip at {:.0} m, width {:.0} m, brink {:.1} m/s, first arc {:.0} m out, pool {:.0} m deep, gorge {:.0} m long and {:.0} m wide, river {river} segment {from}",
        setting_of(lm).name(),
        span_of(lm),
        s.tl - s.tiers[s.n - 1].bot,
        s.n,
        s.tl,
        lm.params.values[14],
        lm.params.values[11],
        t.x,
        t.pool_d,
        s.gorge,
        2.0 * s.half_width,
    )
}

/// The lowest water level a falls landmark gives its river (the last tier's pool surface, or the
/// downstream end), metres.
pub(crate) fn lowest_level_m(lm: &Landmark) -> f64 {
    let s = Shape::of(lm);
    s.tiers[s.n - 1].bot.min(s.knots[4])
}

/// Where to stand for a view of the fall (in the gorge below the last pool, on the river) and
/// the lip to look at.
pub fn viewpoint(lm: &Landmark, radius_m: f64) -> (DVec3, DVec3) {
    let s = Shape::of(lm);
    let last = s.tiers[s.n - 1];
    let a = (last.a + last.x + 3.0 * last.pool_r + 60.0).min(0.5 * (s.gorge + s.d));
    let (east, north) = lm.frame();
    let p = s.axis * a;
    let stand = (lm.dir * radius_m + east * p.x + north * p.y).normalize();
    (stand, lm.dir)
}

/// The falls landmarks of an atlas by the river segment they sit on.
#[derive(Debug, Clone, Default)]
pub(crate) struct FallsIndex {
    by_segment: BTreeMap<(u32, u32), Landmark>,
}

impl FallsIndex {
    pub(crate) fn of(atlas: &PlanetAtlas) -> Self {
        let by_segment = atlas
            .landmarks()
            .landmarks()
            .iter()
            .filter(|l| l.kind == LandmarkKind::Falls)
            .flat_map(|l| {
                let (river, from) = segment_of(l);
                (0..span_of(l)).map(move |i| ((river, from + i), *l))
            })
            .collect();
        Self { by_segment }
    }

    /// The fall on segment `from` of river `river`, if any.
    #[inline]
    pub(crate) fn get(&self, river: u32, from: u32) -> Option<Landmark> {
        if self.by_segment.is_empty() {
            return None;
        }
        self.by_segment.get(&(river, from)).copied()
    }
}

/// One tier: lip at `a`, its pool's surface `bot` under the lip level `top`, the arc landing
/// `x` metres beyond the lip, the pool's radius and depth.
#[derive(Debug, Clone, Copy, Default)]
struct Tier {
    a: f64,
    top: f64,
    bot: f64,
    x: f64,
    wall: f64,
    pool_r: f64,
    pool_d: f64,
}

/// Everything the terms read, decoded from the landmark's values.
#[derive(Debug, Clone, Copy)]
struct Shape {
    axis: DVec2,
    u: f64,
    d: f64,
    knots: [f64; 5],
    n: usize,
    k: f64,
    tl: f64,
    tiers: [Tier; MAX_TIERS],
    /// End of the last tier's arc and the slope of the reach from there to the segment's end.
    tail_a: f64,
    tail_slope: f64,
    gorge: f64,
    half_width: f64,
    /// Width of the channel at the lip.
    width: f64,
    /// Width of the gorge walls beyond the floor, from the drop and the rock's slope.
    wall_width: f64,
    scarp_half: f64,
    lobes: f64,
    wall_slope: f64,
    seed: u64,
}

/// Cube root by Newton steps (no `cbrt`, D13): exact to rounding for the positive inputs used.
fn cube_root(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut r = if x > 1.0 { x / 3.0 } else { 1.0 };
    for _ in 0..60 {
        let next = (2.0 * r + x / (r * r)) / 3.0;
        if (next - r).abs() <= 1e-12 * r {
            return next;
        }
        r = next;
    }
    r
}

/// A smooth value noise of one coordinate in -1 to 1, period free (hashed lattice, smoothstep).
fn noise1(seed: u64, x: f64) -> f64 {
    let i = x.floor();
    let f = x - i;
    let h = |k: f64| {
        let v = splitmix64(seed ^ (k as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        (v >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    let w = smoothstep(f);
    h(i) * (1.0 - w) + h(i + 1.0) * w
}

/// A wall's profile from 0 at `x = 0` to 1 at `x = 1` in `benches` steps: steep faces with
/// narrow benches between them, as beds of uneven strength weather.
pub(crate) fn benched(x: f64, benches: f64) -> f64 {
    let t = smoothstep(x) * benches;
    let i = t.floor();
    let f = t - i;
    (i + f + BENCH_SHARE * (smoothstep(f) - f)) / benches
}

impl Shape {
    fn of(lm: &Landmark) -> Self {
        let v = &lm.params.values;
        let f = |i: usize| f64::from(v[i]);
        let axis = DVec2::new(f(0), f(1)).normalize_or(DVec2::X);
        let (u, d) = (f(2).max(1.0), f(3).max(1.0));
        let knots = [f(4), f(5), f(6), f(7), f(8)];
        let n = (v[9] as usize).clamp(1, MAX_TIERS);
        let k = f(10).max(1e-6);
        let width = f(14).max(1.0);
        let half_width = f(13).max(width);
        let wall_slope = f(15).max(0.5);
        let setting = Setting::from_u8((lm.params.seed & 0xf) as u8) as usize;
        let tl = knots[0] - S_UP * u;
        // The drop the ledges leave, split into the tiers by seeded shares.
        let ledge_m = d * S_DOWN;
        let drop = (tl - knots[4] - ledge_m).max(1.0);
        let mut shares = [0.0f64; MAX_TIERS];
        let mut sum = 0.0;
        for (t, s) in shares.iter_mut().enumerate().take(n) {
            let h = splitmix64(lm.params.seed ^ 0x7153 ^ (t as u64) << 40);
            *s = 0.6 + 0.8 * (h >> 11) as f64 / (1u64 << 53) as f64;
            sum += *s;
        }
        let x_max = (drop / k).sqrt();
        let spacing = 2.5 * width + 1.2 * x_max / (n as f64).sqrt() + 20.0;
        let mut tiers = [Tier::default(); MAX_TIERS];
        let mut a = 0.0;
        let mut top = tl;
        for t in 0..n {
            let h = drop * shares[t] / sum;
            let x = (h / k).sqrt();
            let wall = (1.5 * h / wall_slope).min(0.4 * x).max(0.5);
            let pool_r = (0.65 * width).clamp(4.0, 0.8 * half_width);
            let pool_d = (0.15 * h + 2.0).min(pool_r).min(POOL_DEPTH_MAX_M);
            tiers[t] = Tier {
                a,
                top,
                bot: top - h,
                x,
                wall,
                pool_r,
                pool_d,
            };
            if t + 1 < n {
                // The ledge to the next lip.
                let next = a + x + spacing;
                top = top - h - S_DOWN * spacing;
                a = next;
            }
        }
        let last = tiers[n - 1];
        let tail_a = last.a + last.x;
        let tail_slope = ((last.bot - knots[4]) / (d - tail_a).max(1.0)).max(0.0);
        let len = u + d;
        Shape {
            axis,
            u,
            d,
            knots,
            n,
            k,
            tl,
            tiers,
            tail_a,
            tail_slope,
            gorge: f(12),
            half_width,
            width,
            wall_width: (1.5 * drop / wall_slope).clamp(WALL_MIN_M, WALL_MAX_M),
            scarp_half: (SCARP_SHARE[setting] * len).min(SCARP_HALF_MAX_M),
            lobes: SCARP_LOBES[setting],
            wall_slope,
            seed: lm.params.seed,
        }
    }

    /// Along and across coordinates of a term point.
    #[inline]
    fn coords(&self, at: &TermPoint) -> (f64, f64) {
        let p = DVec2::new(at.east_m, at.north_m);
        (p.dot(self.axis), self.axis.perp_dot(p))
    }

    /// The atlas river level along the segment, piecewise linear through the knots.
    fn atlas_level(&self, a: f64) -> f64 {
        let len = self.u + self.d;
        let x = ((a + self.u) / len * 4.0).clamp(0.0, 4.0);
        let i = (x as usize).min(3);
        let t = x - i as f64;
        self.knots[i] + (self.knots[i + 1] - self.knots[i]) * t
    }

    /// The lip's reach level extended along the axis.
    fn caprock_level(&self, a: f64) -> f64 {
        self.tl - S_UP * a
    }

    /// The river level `R(a)`, its share in 0 to 1 of falling free (on an arc) and its share of
    /// churning in a plunge pool.
    fn river(&self, a: f64) -> (f64, f64, f64) {
        if a <= 0.0 {
            return (self.caprock_level(a), 0.0, 0.0);
        }
        let mut churn = 0.0f64;
        let mut level = None;
        for (t, tier) in self.tiers.iter().take(self.n).enumerate() {
            let land = tier.a + tier.x;
            // Churn below every landing, decaying over a few pool radii.
            if a >= land {
                let s = (a - land) / (4.0 * tier.pool_r + 10.0);
                if s < 1.0 {
                    churn = churn.max((1.0 - s) * (1.0 - s));
                }
            }
            if level.is_some() {
                continue;
            }
            if a < tier.a {
                // On the ledge before this tier.
                let prev = self.tiers[t - 1];
                level = Some((prev.bot - S_DOWN * (a - prev.a - prev.x), 0.0));
            } else if a <= land {
                let x = a - tier.a;
                level = Some((tier.top - self.k * x * x, 1.0));
            }
        }
        let (z, free) = level.unwrap_or_else(|| {
            let last = self.tiers[self.n - 1];
            (last.bot - self.tail_slope * (a - self.tail_a), 0.0)
        });
        (z, free, if free > 0.0 { 1.0 } else { churn })
    }

    /// The gorge floor: the river level with vertical steps at the lips instead of the arcs,
    /// less the plunge pools (whose bowls are centred on the axis).
    fn floor(&self, a: f64, c: f64) -> f64 {
        let mut z = self.river(a).0;
        // The water falls clear of its wall in a niche; beside it the wall stands out as far as
        // the rock's slope asks.
        let beside = smoothstep((c.abs() - 0.8 * self.width) / self.width);
        for tier in self.tiers.iter().take(self.n) {
            let land = tier.a + tier.x;
            let h = tier.top - tier.bot;
            let apron = (1.5 * h / self.wall_slope).clamp(tier.wall, tier.x + self.width);
            let wall = tier.wall + beside * (apron - tier.wall);
            if a >= tier.a && a <= tier.a + wall.max(tier.x) {
                let foot = if a <= land { tier.bot } else { z };
                z = tier.top - (tier.top - foot) * smoothstep((a - tier.a) / wall);
            }
            let r2 = ((a - land) * (a - land) + c * c) / (tier.pool_r * tier.pool_r);
            if r2 < 1.0 {
                z -= tier.pool_d * (1.0 - r2) * (1.0 - r2);
            }
        }
        z
    }

    /// Share in 0 to 1 by which the river level gives way to `R(a)`: 1 inside the segment,
    /// falling to 0 at both of its atlas points.
    fn end_weight(&self, a: f64) -> f64 {
        let fade = END_FADE * (self.u + self.d);
        smoothstep((a + self.u) / fade) * smoothstep((self.d - a) / fade)
    }

    /// Share in 0 to 1 of the escarpment across the flow.
    fn lateral_weight(&self, c: f64) -> f64 {
        let s = self.scarp_half;
        1.0 - smoothstep((c.abs() - s) / (SCARP_FADE * s))
    }

    /// Where the escarpment stands along the axis at `c`: the gorge's mouth plus seeded lobes.
    fn scarp_at(&self, c: f64) -> f64 {
        let room = (self.gorge - self.tail_a).min(self.d - self.gorge).max(0.0);
        let wavelength = (0.4 * self.scarp_half).max(50.0);
        let lobe = noise1(self.seed ^ 0x5CA9, c / wavelength)
            + 0.5 * noise1(self.seed ^ 0x5CAA, 2.7 * c / wavelength);
        // The lobes vanish over the gorge, so its mouth stays where the recipe put it.
        let open = smoothstep((c.abs() - self.half_width) / self.half_width.max(1.0));
        self.gorge + self.lobes * room * lobe / 1.5 * open
    }

    /// How far the gorge's side at `(a, c)` stands back beyond its half width: alcoves and
    /// buttresses along each wall, none at the head (which stays round) nor over the floor.
    fn alcove_m(&self, a: f64, c: f64) -> f64 {
        let r = self.half_width;
        let open = smoothstep((a - r) / r);
        if open <= 0.0 {
            return 0.0;
        }
        let side = self.seed ^ if c < 0.0 { 0xA1C0 } else { 0xA1C1 };
        let n = 0.65 * noise1(side, a / (1.8 * r)) + 0.35 * noise1(side ^ 0x10, a / (0.55 * r));
        open * ALCOVE_SHARE * r * (0.5 + 0.5 * n)
    }

    /// Weight in 0 to 1 of the gorge floor against the plateau: 1 inside the stadium from the
    /// lip downstream (a semicircular head of the gorge's half width, its apex on the lip), 0
    /// beyond its walls, which rise outside the stadium in benches, and faded towards the
    /// segment's downstream end.
    fn gorge_weight(&self, a: f64, c: f64) -> f64 {
        let r = self.half_width;
        let along = a.clamp(r, self.d.max(r));
        let dist = DVec2::new(a - along, c).length() - r - self.alcove_m(a, c);
        let w = 1.0 - benched(dist / self.wall_width, WALL_BENCHES);
        let fade = END_FADE * (self.u + self.d);
        w * smoothstep((self.d - a) / fade)
    }

    /// Share in 0 to 1 of the ground beyond the escarpment (its foot) at `(a, c)`.
    fn below_scarp(&self, a: f64, c: f64) -> f64 {
        let cliff_m = (self.caprock_level(a) - self.river(a).0).max(1.0);
        smoothstep((a - self.scarp_at(c)) / (1.5 * cliff_m / self.wall_slope))
    }

    /// Share in 0 to 1 of the ground downstream of the gorge's head wall.
    fn head_weight(&self, a: f64) -> f64 {
        smoothstep((a + self.wall_width) / self.wall_width)
    }

    /// Share in 0 to 1 of the old valley's shelf, which starts well upstream of the head wall,
    /// so the carve's own valley hands over to it without a step.
    fn shelf_weight(&self, a: f64) -> f64 {
        smoothstep((a + 8.0 * self.wall_width) / (4.0 * self.wall_width))
    }

    /// The ground with the form, given the ground without it.
    fn height(&self, a: f64, c: f64, ground: f64) -> f64 {
        if a <= -self.u || a >= self.d {
            return ground;
        }
        let lateral = self.lateral_weight(c);
        let atlas = self.atlas_level(a);
        let (river, _, _) = self.river(a);
        let cap = self.caprock_level(a);
        let below = self.below_scarp(a, c);
        let plateau = ground + lateral * ((1.0 - below) * (cap - atlas) + below * (river - atlas));
        // The valley the river held before the lip walked upstream stays as a shelf on both sides
        // of the gorge, so the valley above the lip runs on over it to the escarpment.
        let shelf = cap + VALLEY_SIDE_SLOPE * (c.abs() - self.half_width).max(0.0);
        let over = (plateau - shelf).max(0.0);
        let head = self.shelf_weight(a);
        let cut = over * over / (over + SHELF_ROUND_M);
        let plateau = plateau - lateral * head * (1.0 - below) * cut;
        let floor = self.floor(a, c);
        plateau - self.gorge_weight(a, c) * (plateau - floor).max(0.0)
    }

    /// Bounds of the term.
    fn bounds(&self) -> (f64, f64) {
        let span = (self.knots[0] - self.knots[4]).abs();
        (
            -(span + POOL_DEPTH_MAX_M + GROUND_ALLOWANCE_M),
            span + S_UP * self.d + 1.0,
        )
    }
}

/// The river level of the segment a fall sits on at the point `dir` of its curve, with `level`
/// the river function's own level there: the level given way to the fall's `R(a)` inside the
/// segment, the share of the water falling free or churning (for the carve's fill, the class and
/// the surface), and the slope of `R` per metre.
pub(crate) fn river_level(lm: &Landmark, dir: DVec3, radius_m: f64, level: f64) -> FallsReach {
    let s = Shape::of(lm);
    let (a, _) = s.coords(&lm.term_point(dir, radius_m, 0.0));
    let w = s.end_weight(a);
    let (r, free, churn) = s.river(a);
    let (r1, _, _) = s.river(a + 0.5);
    FallsReach {
        level_m: level + w * (r - level),
        free_fall: w * free,
        churn: w * churn,
        slope: ((r - r1) / 0.5).max(0.0) * w,
        weight: w,
    }
}

/// Share in 0 to 1 by which the river's meander gives way at the spline point `dir` of a fall's
/// segment: the end weight, 0 at both atlas points, so the curve stays continuous across them.
pub(crate) fn straightening(lm: &Landmark, dir: DVec3, radius_m: f64) -> f64 {
    let s = Shape::of(lm);
    let (a, _) = s.coords(&lm.term_point(dir, radius_m, 0.0));
    s.end_weight(a)
}

/// The smooth level along the chord beyond a fall's floodplain (the carve's valley sides): the
/// chord level given way to the gorge floor (without the pools) where the end weight holds.
pub(crate) fn chord_level(lm: &Landmark, dir: DVec3, radius_m: f64, level: f64) -> f64 {
    let s = Shape::of(lm);
    let (a, _) = s.coords(&lm.term_point(dir, radius_m, 0.0));
    let w = s.end_weight(a);
    let mut z = s.river(a).0;
    for tier in s.tiers.iter().take(s.n) {
        if a >= tier.a && a <= tier.a + tier.x {
            z = tier.top - (tier.top - tier.bot) * smoothstep((a - tier.a) / tier.wall);
        }
    }
    level + w * (z - level)
}

/// How a fall confines the carve of its river at `dir`, both in 0 to 1. The first: the share by
/// which the valley band beyond the floodplain gives way to the gorge walls and the plateau
/// (rock, not a soft valley side), 0 upstream of the gorge's head, where the river keeps its own
/// valley. The second: the weight of the gorge floor and of the shelf above it, where the height
/// term already took the noise out of the ground, so the carve must not take it out again.
pub(crate) fn confinement(lm: &Landmark, dir: DVec3, radius_m: f64) -> (f64, f64) {
    let s = Shape::of(lm);
    let (a, c) = s.coords(&lm.term_point(dir, radius_m, 0.0));
    if a <= -s.u || a >= s.d {
        return (0.0, 0.0);
    }
    let head = s.head_weight(a);
    (
        s.end_weight(a) * s.lateral_weight(c) * head,
        s.gorge_weight(a, c)
            .max(s.lateral_weight(c) * s.shelf_weight(a) * (1.0 - s.below_scarp(a, c))),
    )
}

/// Spacing in metres of the corridor's sections where the segment's piece from `dir0` to `dir1`
/// crosses a fall's arcs or pools, `None` elsewhere.
pub(crate) fn section_spacing_m(
    lm: &Landmark,
    dir0: DVec3,
    dir1: DVec3,
    radius_m: f64,
) -> Option<f64> {
    let s = Shape::of(lm);
    let (a0, _) = s.coords(&lm.term_point(dir0, radius_m, 0.0));
    let (a1, _) = s.coords(&lm.term_point(dir1, radius_m, 0.0));
    let (lo, hi) = (a0.min(a1), a0.max(a1));
    let mut spacing: Option<f64> = None;
    for tier in s.tiers.iter().take(s.n) {
        let (from, to) = (tier.a - 4.0, tier.a + tier.x + 2.0 * tier.pool_r);
        if hi >= from && lo <= to {
            let fine = (tier.x / 24.0).clamp(0.5, 4.0);
            spacing = Some(spacing.map_or(fine, |x: f64| x.min(fine)));
        }
    }
    spacing
}

/// What [`river_level`] returns.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FallsReach {
    pub(crate) level_m: f64,
    pub(crate) free_fall: f64,
    pub(crate) churn: f64,
    pub(crate) slope: f64,
    pub(crate) weight: f64,
}

impl Recipe for Falls {
    fn kind(&self) -> LandmarkKind {
        LandmarkKind::Falls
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
        let g = params.surface_gravity_m_s2;
        let gravity = PlanetParams::REFERENCE_GRAVITY_M_S2 / g;
        let drop_cap = DROP_CAP_M * gravity;
        let tier_cap = TIER_CAP_M * gravity;
        let relief = params.effective_relief_m();
        let shape = RiverShape::new(0, params);
        let mut out = Vec::new();
        for (ri, river) in view.rivers().iter().enumerate() {
            let pts = &river.points;
            if pts.len() < 4 {
                continue;
            }
            // Neither the source segment nor the one into the sea, a lake or a confluence; a
            // fall takes the drop of one to `MAX_SPAN` segments, the best scoring span kept.
            for k in 1..pts.len() - 2 {
                let best = (1..=MAX_SPAN)
                    .filter(|span| k + span + 1 < pts.len())
                    .filter_map(|span| {
                        self.site(
                            view,
                            params,
                            pts,
                            ri,
                            k,
                            span,
                            &shape,
                            g,
                            (drop_cap, tier_cap),
                            relief,
                            seed,
                        )
                    })
                    .fold(None, |best: Option<LandmarkSite>, s| {
                        if best.is_none_or(|b| s.score > b.score) {
                            Some(s)
                        } else {
                            best
                        }
                    });
                out.extend(best);
            }
        }
        out
    }

    fn height_term(&self, lm: &Landmark, at: &TermPoint) -> f64 {
        if at.distance_m >= lm.footprint_m {
            return 0.0;
        }
        let s = Shape::of(lm);
        let (a, c) = s.coords(at);
        let (lo, hi) = s.bounds();
        (s.height(a, c, at.ground_m) - at.ground_m).clamp(lo, hi)
    }

    fn height_bounds_m(&self, lm: &Landmark) -> (f64, f64) {
        Shape::of(lm).bounds()
    }

    fn material_term(&self, lm: &Landmark, q: &MaterialQuery) -> Option<Material> {
        let s = Shape::of(lm);
        let (a, c) = s.coords(&q.at);
        if a <= -s.u || a >= s.d || s.lateral_weight(c) <= 0.0 {
            return None;
        }
        let gorge = s.gorge_weight(a, c);
        let scarp = s.scarp_at(c);
        let cliff_m = (s.caprock_level(a) - s.river(a).0).max(1.0);
        let below = smoothstep((a - scarp) / (1.5 * cliff_m / s.wall_slope));
        let on_wall = (gorge > 0.02 && gorge < 0.98) || (below > 0.02 && below < 0.98);
        if on_wall || q.slope > 1.2 {
            return Some(Material::ROCK);
        }
        // The caprock at the lip and the rubble on the gorge floor and round the pools.
        if a > -3.0 * s.tiers[0].pool_r && a < 0.0 && c.abs() < s.half_width && q.depth_m < 2.0 {
            return Some(Material::ROCK);
        }
        if gorge >= 0.98 && q.depth_m < 1.5 {
            return Some(Material::GRAVEL);
        }
        None
    }
}

/// The river's course over the segments a fall may span: points of the segments' splines with
/// the arc length from the first and the atlas level curve there.
struct Course {
    dirs: Vec<DVec3>,
    arc_m: Vec<f64>,
    level_m: Vec<f64>,
}

/// Spline samples per segment of a [`Course`].
const COURSE_SAMPLES: usize = 48;

impl Course {
    fn new(pts: &[RiverPoint], k: usize, span: usize, radius_m: f64) -> Self {
        let mut c = Course {
            dirs: Vec::new(),
            arc_m: Vec::new(),
            level_m: Vec::new(),
        };
        for seg in k..k + span {
            let ctl = controls(pts, seg);
            let level = level_curve(pts, seg, radius_m);
            let first = if seg == k { 0 } else { 1 };
            for j in first..=COURSE_SAMPLES {
                let u = j as f64 / COURSE_SAMPLES as f64;
                let d = match j {
                    0 => ctl[1],
                    COURSE_SAMPLES => ctl[2],
                    _ => spline(&ctl, u),
                };
                let arc = match (c.dirs.last(), c.arc_m.last()) {
                    (Some(&p), Some(&s)) => s + (d - p).length() * radius_m,
                    _ => 0.0,
                };
                c.dirs.push(d);
                c.arc_m.push(arc);
                c.level_m.push(level.at(u).0);
            }
        }
        c
    }

    fn length_m(&self) -> f64 {
        self.arc_m[self.arc_m.len() - 1]
    }

    /// The sample index at arc length `s` (the last sample not beyond it).
    fn index_at(&self, s: f64) -> usize {
        match self.arc_m.binary_search_by(|x| x.total_cmp(&s)) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        }
        .min(self.dirs.len() - 2)
    }
}

impl Falls {
    /// The site of a fall over `span` segments from segment `k` of river `ri`, if they hold one.
    #[allow(clippy::too_many_arguments)]
    fn site(
        &self,
        view: &AtlasView<'_>,
        params: &PlanetParams,
        pts: &[RiverPoint],
        ri: usize,
        k: usize,
        span: usize,
        shape: &RiverShape,
        g: f64,
        caps: (f64, f64),
        relief: f64,
        seed: u64,
    ) -> Option<LandmarkSite> {
        let radius_m = view.radius_m();
        let (drop_cap, tier_cap) = caps;
        let (a, b) = (&pts[k], &pts[k + span]);
        let chord = |i: usize| (pts[i + 1].dir - pts[i].dir).length() * radius_m;
        let len: f64 = (k..k + span).map(chord).sum();
        let drop = f64::from(a.level_m) - f64::from(b.level_m);
        let q = f64::from(a.discharge_m3_s.min(b.discharge_m3_s));
        if drop < MIN_DROP_M || q < MIN_DISCHARGE_M3_S || len < 200.0 || b.level_m <= 1.0 {
            return None;
        }
        let slope = drop / len;
        let before = (f64::from(pts[k - 1].level_m) - f64::from(a.level_m)) / chord(k - 1);
        let after = (f64::from(b.level_m) - f64::from(pts[k + span + 1].level_m)) / chord(k + span);
        let contrast = slope / before.max(after).max(1e-4);
        if contrast < KNICK_CONTRAST {
            return None;
        }
        // Straight: the chords from the one before to the one after turn little at each point.
        let t = |i: usize| (pts[i + 1].dir - pts[i].dir).normalize_or(DVec3::ZERO);
        if (k - 1..k + span).any(|i| t(i).dot(t(i + 1)) < STRAIGHT_COS) {
            return None;
        }
        let mut draw = crate::rock::Draw(splitmix64(
            seed ^ (ri as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (k as u64) << 40
                ^ (span as u64) << 56,
        ));
        let course = Course::new(pts, k, span, radius_m);
        // The lip a third to a half of the way down: the knickpoint has walked upstream from the
        // foot of the steep reach.
        let s_lip = draw.range(0.3, 0.5) * course.length_m();
        let i = course.index_at(s_lip);
        let f = ((s_lip - course.arc_m[i]) / (course.arc_m[i + 1] - course.arc_m[i]).max(1e-9))
            .clamp(0.0, 1.0);
        let lip = (course.dirs[i] * (1.0 - f) + course.dirs[i + 1] * f).normalize();
        let forward = course.dirs[i + 1] - course.dirs[i];
        let tangent = (forward - lip * forward.dot(lip)).normalize_or(DVec3::ZERO);
        let probe = Landmark {
            id: 0,
            kind: LandmarkKind::Falls,
            dir: lip,
            footprint_m: 0.0,
            base_m: 0.0,
            score: 0.0,
            params: LandmarkParams::default(),
        };
        let (east, north) = probe.frame();
        let axis = DVec2::new(tangent.dot(east), tangent.dot(north)).normalize_or(DVec2::X);
        let local = |d: DVec3| {
            let p = probe.term_point(d, radius_m, 0.0);
            let p = DVec2::new(p.east_m, p.north_m);
            (p.dot(axis), axis.perp_dot(p))
        };
        let alongs: Vec<f64> = course.dirs.iter().map(|&d| local(d).0).collect();
        // The projection must grow along the course (straight enough to be a function of the
        // along coordinate).
        if alongs.windows(2).any(|w| w[1] <= w[0]) {
            return None;
        }
        let u_m = -alongs[0];
        let d_m = alongs[alongs.len() - 1];
        // The reach on each side is bounded so a footprint on a coarse atlas does not widen the
        // surface bounds over whole ranges.
        let reach_cap = MAX_REACH_M * radius_m / REFERENCE_RADIUS_M;
        if u_m < 100.0 || d_m < 300.0 || u_m > reach_cap || d_m > reach_cap {
            return None;
        }
        let mut knots = [0.0f64; 5];
        for (n, kn) in knots.iter_mut().enumerate() {
            let target = -u_m + (u_m + d_m) * n as f64 / 4.0;
            let j = match alongs.binary_search_by(|x| x.total_cmp(&target)) {
                Ok(j) => j,
                Err(j) => j.saturating_sub(1),
            }
            .min(alongs.len() - 2);
            let w = ((target - alongs[j]) / (alongs[j + 1] - alongs[j])).clamp(0.0, 1.0);
            *kn = course.level_m[j] + (course.level_m[j + 1] - course.level_m[j]) * w;
        }
        knots[0] = f64::from(a.level_m);
        knots[4] = f64::from(b.level_m);
        let tl = knots[0] - S_UP * u_m;
        let total = tl - knots[4] - S_DOWN * d_m;
        if total < MIN_DROP_M {
            return None;
        }
        // The rock the drop cuts: hard beds over soft ones below the lip make the tiers.
        let v = view.vertex_near(lip);
        let province = view.province(v);
        let column = &province.rock_column;
        let lip_depth = f64::from(province.datum_m) - tl;
        let hardness_at = |d: f64| column.stratum_at(lip, d).map_or(0.5, |s| s.hardness);
        let lip_hardness = f64::from(hardness_at(lip_depth + 2.0));
        let mut lips = 0usize;
        let mut best_contrast = 0.0f32;
        let step = 2.0;
        let mut d = lip_depth;
        let mut above = hardness_at(d);
        while d < lip_depth + total.min(drop_cap) {
            d += step;
            let here = hardness_at(d);
            let fall = above - here;
            if fall >= LIP_CONTRAST {
                lips += 1;
            }
            if d < lip_depth + 40.0 {
                best_contrast = best_contrast.max(fall);
            }
            above = here;
        }
        // A fall needs a hard lip: hard rock, or a hard bed over a soft one.
        if lip_hardness < 0.45 && best_contrast < LIP_CONTRAST {
            return None;
        }
        let total = total.min(drop_cap);
        let mut tiers = lips.clamp(1, MAX_TIERS);
        while tiers < MAX_TIERS && total / tiers as f64 > tier_cap {
            tiers += 1;
        }
        let climate = view.climate(v);
        let setting = match province.kind {
            ProvinceKind::Rift => Setting::RiftWall,
            _ if view.boundary_class(v) == BoundaryClass::Divergent
                && view.boundary_distance_m(v) < 0.3 * view.boundary_reach_m() =>
            {
                Setting::RiftWall
            }
            ProvinceKind::Platform | ProvinceKind::VolcanicPlateau | ProvinceKind::Shield
                if tl > 0.25 * relief && lip_hardness > 0.55 =>
            {
                Setting::Tepui
            }
            ProvinceKind::Orogen | ProvinceKind::Arc if climate.is_some_and(|(t, _)| t < 4.0) => {
                Setting::HangingValley
            }
            _ => Setting::Scarp,
        };
        // The brink: critical flow over the free overfall.
        let width = f64::from(a.width_m + b.width_m) * 0.5;
        let q_unit = q / width.max(1.0);
        let v0 = cube_root(g * q_unit).max(0.5);
        let kk = g / (2.0 * v0 * v0);
        let soft = 1.0 - f64::from(hardness_at(lip_depth + 0.5 * total));
        let wall_slope = (params.max_stable_slope() * (2.0 + 6.0 * lip_hardness)).clamp(1.0, 12.0);
        let (flat, band0) = shape.band_start_m(width);
        let gorge_share = (0.2 + 0.4 * soft.clamp(0.0, 1.0) + 0.1 * (log10_det(q.max(1.0)) / 3.0))
            .clamp(0.15, 0.7);
        let gorge = gorge_share * d_m;
        // The river's departure from the axis over the gorge.
        let deviation = course
            .dirs
            .iter()
            .zip(&alongs)
            .filter(|(_, x)| **x >= 0.0 && **x <= gorge)
            .map(|(d, _)| local(*d).1.abs())
            .fold(0.0f64, f64::max);
        let half_width = flat + 0.25 * band0 + deviation + 10.0;
        let mut values = [0.0f32; 16];
        values[0] = axis.x as f32;
        values[1] = axis.y as f32;
        values[2] = u_m as f32;
        values[3] = d_m as f32;
        for (n, kn) in knots.iter().enumerate() {
            values[4 + n] = *kn as f32;
        }
        values[9] = tiers as f32;
        values[10] = kk as f32;
        values[11] = v0 as f32;
        values[12] = gorge as f32;
        values[13] = half_width as f32;
        values[14] = width as f32;
        values[15] = wall_slope as f32;
        let params_out = LandmarkParams {
            seed: (ri as u64) << 32 | (k as u64) << 8 | (span as u64) << 4 | setting as u64,
            values,
        };
        let lm = Landmark {
            id: 0,
            kind: LandmarkKind::Falls,
            dir: lip,
            footprint_m: 1.0,
            base_m: 0.0,
            score: 0.0,
            params: params_out,
        };
        let s = Shape::of(&lm);
        let last = s.tiers[s.n - 1];
        if last.a + last.x + 2.0 * last.pool_r + 20.0 > gorge || gorge > d_m - 120.0 {
            return None;
        }
        let reach = u_m.max(d_m);
        let lateral = s.scarp_half * (1.0 + SCARP_FADE);
        let footprint = (reach * reach + lateral * lateral).sqrt() + 60.0;
        let height = s.tl - last.bot;
        let setting_bonus = match setting {
            Setting::Tepui => 1.3,
            Setting::RiftWall => 1.1,
            Setting::HangingValley => 1.15,
            Setting::Scarp => 1.0,
        };
        let score = (height / 100.0).min(6.0)
            * (0.4 + 0.3 * log10_det(q.max(1.0)).clamp(0.0, 4.0))
            * (0.6 + f64::from(best_contrast).min(1.0))
            * setting_bonus
            * (0.8 + 0.4 * draw.unit());
        Some(LandmarkSite {
            dir: lip,
            footprint_m: footprint,
            score: score as f32,
            params: params_out,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn landmark(tiers: f32, width: f32, g: f64, seed: u64) -> Landmark {
        let q = 200.0;
        let v0 = cube_root(g * q / f64::from(width));
        let mut values = [0.0f32; 16];
        values[0] = 1.0;
        values[1] = 0.0;
        values[2] = 700.0;
        values[3] = 1100.0;
        let knots = [800.0, 760.0, 700.0, 640.0, 600.0];
        for (i, k) in knots.iter().enumerate() {
            values[4 + i] = *k;
        }
        values[9] = tiers;
        values[10] = (g / (2.0 * v0 * v0)) as f32;
        values[11] = v0 as f32;
        values[12] = 600.0;
        values[13] = 120.0;
        values[14] = width;
        values[15] = 6.0;
        Landmark {
            id: 0,
            kind: LandmarkKind::Falls,
            dir: DVec3::new(0.3, 0.4, 0.866).normalize(),
            footprint_m: 2_000.0,
            base_m: 700.0,
            score: 1.0,
            params: LandmarkParams { seed, values },
        }
    }

    fn at(lm: &Landmark, a: f64, c: f64, ground_m: f64) -> TermPoint {
        let r = 600_000.0;
        let (e, n) = lm.frame();
        let p = lm.dir * r + e * a + n * c;
        lm.term_point(p.normalize(), r, ground_m)
    }

    /// The river level equals the atlas level at both points, never rises downstream, and drops
    /// on ballistic arcs whose landing follows gravity.
    #[test]
    fn the_river_falls_on_ballistic_arcs_between_the_atlas_levels() {
        for (tiers, g) in [(1.0, 9.81), (3.0, 9.81), (1.0, 3.7)] {
            let lm = landmark(tiers, 30.0, g, 5);
            let s = Shape::of(&lm);
            assert!((s.river(-s.u).0 - s.knots[0]).abs() < 1e-6);
            assert!((s.river(s.d).0 - s.knots[4]).abs() < 1e-6);
            let mut last = f64::MAX;
            let mut a = -s.u;
            while a <= s.d {
                let z = s.river(a).0;
                assert!(z <= last + 1e-9, "rises at {a}");
                last = z;
                a += 0.25;
            }
            let t = s.tiers[0];
            let h = t.top - t.bot;
            let v0 = f64::from(lm.params.values[11]);
            let expected = v0 * (2.0 * h / g).sqrt();
            assert!(
                (t.x - expected).abs() < 1e-3 * expected.max(1.0),
                "{} {expected}",
                t.x
            );
        }
        // A light world throws the same river farther.
        let earth = Shape::of(&landmark(1.0, 30.0, 9.81, 5)).tiers[0].x;
        let light = Shape::of(&landmark(1.0, 30.0, 3.7, 5)).tiers[0].x;
        assert!(light > earth, "{light} {earth}");
    }

    /// The height term is continuous along the axis away from the walls, zero at both points,
    /// and the gorge floor at the river level below the lip.
    #[test]
    fn the_form_is_zero_at_the_segment_ends_and_cuts_a_gorge() {
        let f = Falls;
        let lm = landmark(1.0, 30.0, 9.81, 9);
        let s = Shape::of(&lm);
        let (lo, hi) = f.height_bounds_m(&lm);
        // Ground on the atlas ramp.
        for c in [0.0, 400.0, -900.0] {
            for a in [-s.u + 0.01, s.d - 0.01] {
                let h = f.height_term(&lm, &at(&lm, a, c, s.atlas_level(a)));
                assert!(h.abs() < 2.0, "{a} {c}: {h}");
            }
        }
        for k in 0..400 {
            let a = -s.u + (s.u + s.d) * f64::from(k) / 400.0;
            let h = f.height_term(&lm, &at(&lm, a, 0.0, s.atlas_level(a)));
            assert!(h >= lo && h <= hi);
        }
        // Upstream of the lip the plateau stands at the caprock level; below it the gorge floor
        // at the river.
        let up = at(&lm, -50.0, 0.0, s.atlas_level(-50.0));
        let z = up.ground_m + f.height_term(&lm, &up);
        assert!((z - s.caprock_level(-50.0)).abs() < 1.0, "{z}");
        let a = s.tiers[0].x + 3.0 * s.tiers[0].pool_r;
        let down = at(&lm, a, 0.0, s.atlas_level(a));
        let z = down.ground_m + f.height_term(&lm, &down);
        assert!((z - s.river(a).0).abs() < 1.0, "{z} {}", s.river(a).0);
        assert!(s.caprock_level(a) - z > 50.0);
    }

    /// The ground the sampler makes agrees with the water at every fall of an atlas: the gorge
    /// floor lies at the river's level (neither the noise nor the carve moves it off), and the
    /// wall stands clear behind the falling sheet, so the water never lies inside the rock.
    #[test]
    fn the_sampled_gorge_holds_the_river_and_the_sheet_falls_clear() {
        let params = PlanetParams {
            atlas: vx_core::AtlasParams {
                cells_per_face: 256,
                ..vx_core::AtlasParams::default()
            },
            ..PlanetParams::default()
        };
        let atlas = std::sync::Arc::new(PlanetAtlas::build(
            1,
            &params,
            4,
            &crate::AtlasProgress::default(),
        ));
        let falls: Vec<Landmark> = atlas
            .landmarks()
            .landmarks()
            .iter()
            .filter(|l| l.kind == LandmarkKind::Falls)
            .copied()
            .collect();
        assert!(!falls.is_empty(), "no falls at seed 1");
        let sampler = crate::PlanetSampler::new(1, &params, 1.0, atlas);
        for lm in &falls {
            let s = Shape::of(lm);
            let (e, n) = lm.frame();
            let dir = |a: f64, c: f64| {
                let p = s.axis * a + s.axis.perp() * c;
                (lm.dir * sampler.radius_m() + e * p.x + n * p.y).normalize()
            };
            let what = describe(lm);
            let last = s.tiers[s.n - 1];
            let start = last.a + last.x + 2.0 * last.pool_r + 2.0 * s.wall_width;
            for k in 0..8 {
                let a = start + (s.gorge - start).max(0.0) * f64::from(k) / 8.0;
                // The head of the gorge is a semicircle, so near the lip of a wide gorge the
                // floor is narrower than the half width.
                let back = (s.half_width - a).max(0.0);
                let floor_half = (s.half_width * s.half_width - back * back).max(0.0).sqrt();
                for c in [-0.7, 0.7] {
                    let ground = sampler.height_m(dir(a, c * floor_half));
                    let level = s.river(a).0;
                    assert!(
                        (ground - level).abs() < 4.0,
                        "{what}: ground {ground} at level {level}, {a} m below the lip"
                    );
                }
            }
            for tier in s.tiers.iter().take(s.n) {
                // Two thirds of the way out the water has fallen 4 / 9 of the drop.
                let a = tier.a + tier.x * 2.0 / 3.0;
                let ground = sampler.height_m(dir(a, 0.0));
                let level = s.river(a).0;
                assert!(
                    ground < level - 0.3 * (tier.top - tier.bot),
                    "{what}: ground {ground} under the sheet at {level}"
                );
            }
        }
    }

    /// Two seeds give different tier shares, and the setting and segment round trip.
    #[test]
    fn instances_differ_and_the_segment_round_trips() {
        let a = Shape::of(&landmark(3.0, 30.0, 9.81, 1 << 32 | 7 << 8 | 2));
        let b = Shape::of(&landmark(3.0, 30.0, 9.81, 2 << 32 | 7 << 8 | 2));
        assert!((a.tiers[0].top - a.tiers[0].bot - (b.tiers[0].top - b.tiers[0].bot)).abs() > 0.5);
        let lm = landmark(1.0, 30.0, 9.81, 42 << 32 | 1234 << 8 | 1);
        assert_eq!(segment_of(&lm), (42, 1234));
        assert_eq!(setting_of(&lm), Setting::Tepui);
        assert!((cube_root(27.0) - 3.0).abs() < 1e-12);
    }
}
