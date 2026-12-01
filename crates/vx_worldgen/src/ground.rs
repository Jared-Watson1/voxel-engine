//! Ground moisture and the ground cover rules built on it (D58, amending D34, D45 and D49).
//!
//! One continuous value per surface point, 0 (parched) to 1 (saturated):
//!
//! ```text
//! climate = 0.6 moisture + 0.4 min(precipitation / 1.2 m, 1)          (atlas, bilinear)
//! riparian = 1 / (1 + (hand / riparian_height_m)^2)                    (atlas HAND, bilinear)
//! ground = climate + (1 - climate) riparian_gain max(riparian, river)  (river: the hook below)
//! ground -= ASPECT_DRYNESS facing (1 - riparian)                       (sun facing slopes)
//! ground = max(ground, bank)                                           (river banks)
//! ```
//!
//! `facing` is the horizontal part of the surface normal along the direction towards the
//! equator (the mean direction of the sun), scaled to 0 at the equator and positive on slopes
//! that face the sun; it needs the normal, so the accessor takes it as an option. `river` and
//! `bank` come from the river function (D52) where a river's valley holds the point: `river`
//! falls with the height above the water like the HAND term at half its height scale, `bank`
//! saturates the ground within `wet_bank_height_m` of the water; both fade out towards the valley
//! edge and reach 0 at a fixed height above the water, so neither steps where the river function
//! stops answering. Every term is continuous in the position: the bilinear atlas values are
//! continuous across cell borders, and no standing water level enters, because the cell wide
//! water level channel steps between cells (HAND is 0 on the sea, lakes and rivers and covers the
//! shore).
//!
//! The exposure of soil, rock and gravel (D49 amended by D58 and D63) follows the land, not a
//! noise: a potential from the slope (none under `exposure_slope_from`, growing towards
//! `rock_slope`), the convexity of the ground (crests and spurs exposed from moderate slopes on,
//! hollows covered) and the dryness (`PlanetSampler::exposure_potential`), both
//! slope and convexity read from a height grid of about `exposure_crest_m` spacing so the detail
//! noise's bumps do not count. A noise only breaks the edges: streaks along the fall line plus a
//! warped fractal, at a quarter of the potential's range. The ridge and crease value of the
//! erosion filter (D54) is meant to join the convexity in [`ExposureInput`].
//!
//! The vertex carries the moisture quantised to six bits with a two bit warmth class (word 3 of
//! [`vx_core::PackedVertex`]); [`PlanetSampler::blend_surface_materials`] sets both, and the soil,
//! rock, gravel and mud shares of the vertex slots, from the same function (the module `blend`).

use glam::DVec3;

use crate::PlanetSampler;
use crate::atlas::AtlasChannel;
use crate::hydro::RiverSample;
use crate::planet::{AtlasPoint, ClimateMemo};
use crate::seed::splitmix64;

/// Annual precipitation at which the precipitation term of the climate wetness saturates, metres
/// (the land mean at seed 1 is 0.68 m, the wettest cells 2.18 m).
const PRECIPITATION_REF_M: f64 = 1.2;
/// Share of the climate wetness taken from the atlas moisture; the rest from the precipitation.
const MOISTURE_SHARE: f64 = 0.6;
/// Moisture lost on the steepest sun facing slopes at the latitude of full effect.
const ASPECT_DRYNESS: f64 = 0.18;
/// Latitude (sine) at which the aspect effect is full; it fades to 0 at the equator, where the
/// sun is overhead and the mean direction is undefined.
const ASPECT_FULL_SIN_LATITUDE: f64 = 0.4;
/// Facing (horizontal normal component along the sun) at which the aspect effect saturates.
const ASPECT_FACING_FULL: f64 = 0.5;

/// Amplitude of the edge noise in units of the exposure potential (0 to 1): the noise moves an
/// edge, it cannot expose ground whose potential lies a quarter below the threshold.
const EXPOSURE_NOISE: f64 = 0.25;
/// Soft half width of the exposure thresholds in potential units: with the noise's gradient
/// near 0.25 per 7 m stripe, about 2 m to either side of an edge.
const EXPOSURE_EDGE: f64 = 0.06;
/// Potential above the soil threshold at which rock replaces the soil (outcrops on the steepest
/// crests, scars of soil around them).
const EXPOSURE_ROCK_STEP: f64 = 0.3;
/// Potential a full crest adds on moderate slopes, where the slope alone exposes little.
const CREST_BOOST: f64 = 0.45;
/// Scree: gravel on slopes from `GRAVEL_SLOPE_FROM` to `GRAVEL_SLOPE_FULL` of `rock_slope`,
/// more in hollows (where it collects under the rock), above the potential `GRAVEL_THRESHOLD`.
const GRAVEL_SLOPE_FROM: f64 = 0.75;
const GRAVEL_SLOPE_FULL: f64 = 0.95;
const GRAVEL_THRESHOLD: f64 = 0.6;
/// Streaks of the edge noise: stripe waves across the fall line, `STREAK_ELONGATION` per patch
/// wavelength, from the corners of a lattice of the patch wavelength, so a streak runs about a
/// wavelength down the slope and is a quarter of it across.
const STREAK_ELONGATION: f64 = 4.0;
/// Shift of the stripes by the warp lane, in stripe periods.
const STREAK_WARP: f64 = 0.75;
/// Horizontal share of the normal (the sine of the slope angle) over which the edge noise turns
/// from the round fractal to the streaks: the fall line is undefined on flat ground.
const STREAK_FROM: f64 = 0.05;
const STREAK_FULL: f64 = 0.25;
/// Offsets in metres that decorrelate the lanes of the edge noise (one kernel call).
const LANE_OFFSETS_M: [DVec3; 4] = [
    DVec3::new(91_331.0, -17_713.0, 53_089.0),
    DVec3::ZERO,
    DVec3::new(-44_021.0, 70_517.0, -9_257.0),
    DVec3::new(15_683.0, 33_301.0, -81_119.0),
];
/// Frequency of each lane over the patch wavelength: the warp at half of it, the fractal's three
/// octaves.
const LANE_FREQUENCIES: [f64; 4] = [0.5, 1.0, 2.13, 4.37];
/// Salt of the streak phases, mixed with the world seed.
const STREAK_SALT: u64 = 0x5354_5245_414B_5331;
/// River wetness falls to 0 at this many `0.5 riparian_height_m` above the water (`river_wetness`
/// is about 1/65 there), so a vertex this high above every listed river needs no river sample.
const RIVER_WET_REACH: f64 = 8.0;
/// Valley share (`RiverSample::valley_share`) from which the river's bank effects fade out, to 0
/// at the valley edge.
const VALLEY_FADE_FROM: f64 = 0.6;
/// Half widths of the river from the channel's centre at which the saturated bank ends.
const BANK_REACH_WIDTHS: f64 = 2.5;

/// Slope (rise over run) of flat ground for marsh: full marsh at `MARSH_COS_FULL`, none at
/// `MARSH_COS_NONE`, in the cosine between the normal and the radial up.
const MARSH_COS_FULL: f64 = 0.98;
const MARSH_COS_NONE: f64 = 0.94;
/// Climate wetness at which marsh starts and is full.
const MARSH_WET_FROM: f64 = 0.5;
const MARSH_WET_FULL: f64 = 0.7;
/// Share of the grass weight that turns to mud at full marsh.
const MARSH_MUD_SHARE: f64 = 0.6;
/// Ground moisture a full marsh is raised to.
const MARSH_MOISTURE: f64 = 0.95;

/// Atlas cells, 2 by 2 corners, of the hydrology channels the ground moisture reads.
#[derive(Debug, Clone, Copy)]
struct HydroCell {
    face: u8,
    i: i32,
    j: i32,
    hand_m: [f64; 4],
    precipitation_m: [f64; 4],
}

/// Recently read atlas cells of the ground moisture and of the climate, for repeated queries in
/// one neighbourhood (a mesh, a scatter). A cache of exact copies: results do not depend on it.
pub struct GroundMemo {
    pub(crate) climate: ClimateMemo,
    mask: i32,
    shift: u32,
    slots: Vec<HydroCell>,
}

/// Cells per axis of the hydrology memo.
const HYDRO_SIDE: u32 = 8;

impl GroundMemo {
    /// An empty memo.
    pub fn new() -> Self {
        let empty = HydroCell {
            face: u8::MAX,
            i: 0,
            j: 0,
            hand_m: [0.0; 4],
            precipitation_m: [0.0; 4],
        };
        Self {
            climate: ClimateMemo::new(crate::planet::FILL_CLIMATE_SIDE),
            mask: HYDRO_SIDE as i32 - 1,
            shift: HYDRO_SIDE.trailing_zeros(),
            slots: vec![empty; (HYDRO_SIDE * HYDRO_SIDE) as usize],
        }
    }

    fn hydro(&mut self, sampler: &PlanetSampler, p: &AtlasPoint) -> &HydroCell {
        let k = ((p.i & self.mask) | ((p.j & self.mask) << self.shift)) as usize;
        let slot = &mut self.slots[k];
        if slot.face != p.face || slot.i != p.i || slot.j != p.j {
            const CORNERS: [usize; 4] = [5, 6, 9, 10];
            let atlas = sampler.atlas();
            let hand = atlas.stencil(AtlasChannel::Hand, 0, p.face, p.i, p.j);
            let precipitation = atlas.stencil(AtlasChannel::Precipitation, 0, p.face, p.i, p.j);
            *slot = HydroCell {
                face: p.face,
                i: p.i,
                j: p.j,
                hand_m: std::array::from_fn(|k| f64::from(hand[CORNERS[k]]).max(0.0)),
                precipitation_m: std::array::from_fn(|k| {
                    f64::from(precipitation[CORNERS[k]]).max(0.0)
                }),
            };
        }
        slot
    }
}

impl Default for GroundMemo {
    fn default() -> Self {
        Self::new()
    }
}

#[inline(always)]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The inputs of the ground moisture at a point, read once and shared by the moisture, the
/// patches and the marsh.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GroundSite {
    /// Wetness of the climate, 0 to 1.
    pub(crate) climate: f64,
    /// Height above the nearest drainage, metres.
    pub(crate) hand_m: f64,
    /// The ground moisture, 0 to 1.
    pub(crate) moisture: f64,
}

/// Shares of the surface layer that turn to other materials at a vertex, each 0 to 1 and summing
/// to at most 1.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct CoverShares {
    pub(crate) rock: f64,
    pub(crate) soil: f64,
    pub(crate) gravel: f64,
    pub(crate) mud: f64,
}

impl CoverShares {
    pub(crate) fn total(&self) -> f64 {
        self.rock + self.soil + self.gravel + self.mud
    }
}

impl PlanetSampler {
    /// The ground moisture at body fixed position `p` (metres from the planet centre, on or near
    /// the surface): 0 (parched) to 1 (saturated), continuous in `p` (D58). `normal` is the unit
    /// surface normal where the caller knows it (the sun facing slopes are drier), `None` for
    /// level ground. `river` is the river sample at `p` where a river function applies (its water
    /// and banks are wet); `None` where there is none. Phase 3's vegetation scatter reads this
    /// function, so it needs no mesh. Allocates a memo; use [`PlanetSampler::ground_moisture_with`]
    /// for many queries.
    pub fn ground_moisture(
        &self,
        p: DVec3,
        normal: Option<DVec3>,
        river: Option<&RiverSample>,
    ) -> f64 {
        self.ground_moisture_with(p, normal, river, &mut GroundMemo::new())
    }

    /// [`PlanetSampler::ground_moisture`] with a memo of the atlas cells it reads.
    pub fn ground_moisture_with(
        &self,
        p: DVec3,
        normal: Option<DVec3>,
        river: Option<&RiverSample>,
        memo: &mut GroundMemo,
    ) -> f64 {
        let r = p.length();
        if r <= 0.0 {
            return 0.0;
        }
        let point = self.atlas_point_at(p);
        let climate = self.climate_of(&point, &mut memo.climate).moisture();
        self.ground_site(&point, climate, p, r, normal, river, memo)
            .moisture
    }

    /// The ground moisture of a point whose atlas cell and climate moisture the caller has.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(crate) fn ground_site(
        &self,
        point: &AtlasPoint,
        climate_moisture: f64,
        p: DVec3,
        r: f64,
        normal: Option<DVec3>,
        river: Option<&RiverSample>,
        memo: &mut GroundMemo,
    ) -> GroundSite {
        let t = &self.params().terrain;
        let w = point.weights();
        let cell = memo.hydro(self, point);
        let hand_m = w[0] * cell.hand_m[0]
            + w[1] * cell.hand_m[1]
            + w[2] * cell.hand_m[2]
            + w[3] * cell.hand_m[3];
        let precipitation_m = w[0] * cell.precipitation_m[0]
            + w[1] * cell.precipitation_m[1]
            + w[2] * cell.precipitation_m[2]
            + w[3] * cell.precipitation_m[3];
        let climate = (MOISTURE_SHARE * climate_moisture
            + (1.0 - MOISTURE_SHARE) * (precipitation_m / PRECIPITATION_REF_M).min(1.0))
        .clamp(0.0, 1.0);
        let riparian = self.riparian_wetness(hand_m);
        // The hook of the river function: a river sample at the point wets the bank in height
        // above its surface, whatever the coarse HAND says.
        let (river_wet, bank) = river.map_or((0.0, 0.0), |s| {
            river_wetness(
                s,
                r - self.radius_m(),
                t.riparian_height_m,
                t.wet_bank_height_m,
                1.0 / t.valley_width_factor,
            )
        });
        let wet = riparian.max(river_wet);
        let mut moisture = self.wetted(climate, wet);
        if let Some(n) = normal {
            moisture -= ASPECT_DRYNESS * aspect_facing(p, r, n) * (1.0 - wet);
        }
        GroundSite {
            climate,
            hand_m,
            moisture: moisture.max(bank).clamp(0.0, 1.0),
        }
    }

    /// Height above the sea level under which a point may take wetness from a river at water
    /// level `surface_m` (D58): above it `river_wetness` gives 0.
    #[cfg(test)]
    pub(crate) fn river_wet_ceiling_m(&self, surface_m: f64) -> f64 {
        let t = &self.params().terrain;
        surface_m + (RIVER_WET_REACH * 0.5 * t.riparian_height_m).max(t.wet_bank_height_m)
    }

    /// Riparian wetness at `hand_m` above the nearest drainage: 1 at the water, a half at
    /// `riparian_height_m`, falling to 0 on spurs.
    pub(crate) fn riparian_wetness(&self, hand_m: f64) -> f64 {
        let scale = hand_m / self.params().terrain.riparian_height_m;
        1.0 / (1.0 + scale * scale)
    }

    /// The climate wetness raised towards 1 by the riparian wetness `wet` (0 to 1).
    pub(crate) fn wetted(&self, climate: f64, wet: f64) -> f64 {
        climate + (1.0 - climate) * self.params().terrain.riparian_gain * wet
    }

    /// The soil, rock, gravel and mud shares of a ground vertex (D49 amended by D58 and D63, see
    /// the module documentation): blended weights with soft edges, saturating towards the rock
    /// slope (where the voxels turn to rock, so a grass vertex there meets it without a step),
    /// absent where the caller does not ask (water, beaches, snow). `normal_up` is the cosine
    /// between the vertex normal and the radial up, `presence` the share of the exposure kept at
    /// the vertex's level (`1 - patch_lift`: none over the coarse levels, where a streak would
    /// alias). `relief` gives the smoothed slope and the convexity and `noise` the edge noise in
    /// -1 to 1; each is called only where it can change a share, which changes no result because
    /// every threshold is a smoothstep that saturates.
    pub(crate) fn cover_shares(
        &self,
        site: &GroundSite,
        normal_up: f64,
        presence: f64,
        relief: impl FnOnce() -> ExposureInput,
        noise: impl FnOnce() -> f64,
    ) -> CoverShares {
        let t = &self.params().terrain;
        let mut shares = CoverShares::default();
        let slope = if normal_up > 0.0 {
            (1.0 - normal_up * normal_up).max(0.0).sqrt() / normal_up
        } else {
            f64::MAX
        };
        let dry = (1.0 - site.moisture / t.patch_moisture_close).clamp(0.0, 1.0);
        if t.patch_share > 0.0 && presence > 0.0 && dry > 0.0 {
            let wither = dry.sqrt();
            // The most a full crest (or a full hollow, for scree) and the noise at its extreme can
            // give on the vertex's slope, which bounds the smoothed one: below both thresholds
            // nothing shows, so the relief is not read.
            let reach = self.exposure_potential(
                wither,
                presence,
                slope,
                &ExposureInput {
                    slope,
                    convexity: t.exposure_convexity_full,
                    ridge: 0.0,
                },
            );
            let scree_reach = self.exposure_potential(
                wither,
                presence,
                slope,
                &ExposureInput {
                    slope,
                    convexity: -t.exposure_convexity_full,
                    ridge: 0.0,
                },
            );
            if reach.0 + reach.2 > self.soil_threshold() - EXPOSURE_EDGE
                || scree_reach.1 + scree_reach.2 > GRAVEL_THRESHOLD - EXPOSURE_EDGE
            {
                let potential = self.exposure_potential(wither, presence, slope, &relief());
                let n = if self.noise_moves(potential) {
                    noise()
                } else {
                    0.0
                };
                (shares.rock, shares.soil, shares.gravel) = self.exposure_shares(potential, n);
            }
        }
        if t.marsh_hand_m > 0.0 {
            let flat = smoothstep(MARSH_COS_NONE, MARSH_COS_FULL, normal_up);
            let low = 1.0 - smoothstep(0.5 * t.marsh_hand_m, 1.5 * t.marsh_hand_m, site.hand_m);
            let wet = smoothstep(MARSH_WET_FROM, MARSH_WET_FULL, site.climate);
            let marsh = flat * low * wet;
            shares.mud = MARSH_MUD_SHARE * marsh * (1.0 - shares.total()).max(0.0);
        }
        shares
    }

    /// The potential of soil and rock, the potential of scree (each 0 to 1, already scaled by
    /// `presence`) and the noise's amplitude in the same units, at a vertex of slope `slope`,
    /// `wither` the root of the dryness, over `relief` (the smoothed slope bounds the slope):
    ///
    /// ```text
    /// shape = clamp(convexity / exposure_convexity_full, -1, 1)
    /// steep = smoothstep(from, from + 3/4 (rock_slope - from), slope)
    /// crest = CREST_BOOST max(shape, 0) smoothstep(from, from + 1/4 (rock_slope - from), slope)
    /// soil and rock = wither min(steep + crest, 1) (1 - max(-shape, 0))
    /// scree = wither smoothstep(0.75 rock_slope, 0.95 rock_slope, slope) (1 - shape) / 2
    /// ```
    ///
    /// with `from` the `exposure_slope_from`: nothing under it, planar slopes bare towards the
    /// rock slope, crests and spurs bare from moderate slopes on, hollows covered (or scree).
    /// Each potential grows with the slope and with the convexity (the scree with its opposite).
    pub(crate) fn exposure_potential(
        &self,
        wither: f64,
        presence: f64,
        slope: f64,
        relief: &ExposureInput,
    ) -> (f64, f64, f64) {
        let t = &self.params().terrain;
        let rock_slope = self.rock_slope();
        let from = t.exposure_slope_from;
        let span = (rock_slope - from).max(0.0);
        let slope = slope.min(relief.slope);
        let shape = (relief.convexity / t.exposure_convexity_full + RIDGE_SHAPE * relief.ridge)
            .clamp(-1.0, 1.0);
        let steep = ramp(from, from + 0.75 * span, slope);
        let crest = CREST_BOOST * shape.max(0.0) * ramp(from, from + 0.25 * span, slope);
        let scree = ramp(
            GRAVEL_SLOPE_FROM * rock_slope,
            GRAVEL_SLOPE_FULL * rock_slope,
            slope,
        );
        (
            presence * wither * (steep + crest).min(1.0) * (1.0 + shape.min(0.0)),
            presence * wither * scree * (0.5 - 0.5 * shape),
            presence * EXPOSURE_NOISE,
        )
    }

    /// Potential at which soil shows (the edge's middle): `1 - patch_share`.
    fn soil_threshold(&self) -> f64 {
        1.0 - self.params().terrain.patch_share
    }

    /// Whether the noise can move any share at `potential` (from
    /// [`PlanetSampler::exposure_potential`]): false when every threshold lies beyond the noise's
    /// reach, where each share is 0 or 1 whatever the noise.
    pub(crate) fn noise_moves(&self, potential: (f64, f64, f64)) -> bool {
        let (exposure, scree, a) = potential;
        let soil_at = self.soil_threshold();
        let moves = |v: f64, at: f64| v + a > at - EXPOSURE_EDGE && v - a < at + EXPOSURE_EDGE;
        moves(exposure, soil_at)
            || moves(exposure, soil_at + EXPOSURE_ROCK_STEP)
            || moves(scree, GRAVEL_THRESHOLD)
    }

    /// The rock, soil and gravel shares at `potential` with the edge noise `n` (-1 to 1).
    pub(crate) fn exposure_shares(&self, potential: (f64, f64, f64), n: f64) -> (f64, f64, f64) {
        let (exposure, scree, a) = potential;
        let soil_at = self.soil_threshold();
        let exposed = edge(soil_at, exposure + a * n);
        let rock = edge(soil_at + EXPOSURE_ROCK_STEP, exposure + a * n);
        let gravel = edge(GRAVEL_THRESHOLD, scree + a * n) * (1.0 - exposed);
        (rock, (exposed - rock).max(0.0), gravel)
    }

    /// Ground moisture raised to the marsh level by the marsh share of a vertex's mud.
    pub(crate) fn marsh_moisture(moisture: f64, mud_share: f64) -> f64 {
        let marsh = (mud_share / MARSH_MUD_SHARE).clamp(0.0, 1.0);
        moisture.max(MARSH_MOISTURE * marsh)
    }

    /// The edge noise of the exposure at body fixed `p` (nonzero) on a surface of unit `normal`,
    /// in -1 to 1 (D58, D63). One kernel call gives a warp lane and three octaves of the patch
    /// noise (60, 28 and 14 m at the default wavelength), the round fractal. On slopes it turns
    /// into streaks along the fall line: from the eight corners of the patch wavelength lattice
    /// cell holding `p`, stripe waves across the fall line with a hashed phase each, shifted by
    /// the warp, blended with smooth trilinear weights and normalised by the root of the sum of
    /// the squared weights so the blend keeps its contrast; a streak runs about a wavelength down
    /// the slope and is an eighth of it wide. Arithmetic, `floor` and `sqrt` only (D5).
    pub(crate) fn edge_noise(&self, p: DVec3, normal: DVec3) -> f64 {
        let lanes = self.patch_noise_lanes(std::array::from_fn(|k| {
            p * LANE_FREQUENCIES[k] + LANE_OFFSETS_M[k]
        }));
        let fractal = (lanes[1] + 0.5 * lanes[2] + 0.25 * lanes[3]) / 1.75;
        let across = normal.cross(p.normalize());
        let sine = across.length();
        let streakiness = ramp(STREAK_FROM, STREAK_FULL, sine);
        if streakiness <= 0.0 {
            return fractal;
        }
        let across = across / sine;
        let cell = p / self.params().terrain.patch_wavelength_m;
        let base = cell.floor();
        let f = cell - base;
        let w = f.map(|x| x * x * (3.0 - 2.0 * x));
        let seed = splitmix64(self.seed() ^ STREAK_SALT);
        let corner_axis = |b: f64, d: u64| (b as i64 as u64).wrapping_add(d);
        let (mut sum, mut norm) = (0.0, 0.0);
        for corner in 0..8u64 {
            let d = [corner & 1, (corner >> 1) & 1, (corner >> 2) & 1];
            let side = |axis: usize| {
                if d[axis] == 1 { w[axis] } else { 1.0 - w[axis] }
            };
            let weight = side(0) * side(1) * side(2);
            let h = splitmix64(
                seed ^ splitmix64(
                    corner_axis(base.x, d[0])
                        ^ splitmix64(
                            corner_axis(base.y, d[1]) ^ splitmix64(corner_axis(base.z, d[2])),
                        ),
                ),
            );
            let phase = (h >> 11) as f64 * (1.0 / (1u64 << 53) as f64);
            let local = f - DVec3::new(d[0] as f64, d[1] as f64, d[2] as f64);
            let x = STREAK_ELONGATION * local.dot(across) + phase + STREAK_WARP * lanes[0];
            sum += weight * stripe(x);
            norm += weight * weight;
        }
        // The weights sum to 1, so the sum of their squares is at least an eighth.
        let streaks = (sum / norm.sqrt()).clamp(-1.0, 1.0);
        let along = 0.8 * streaks + 0.2 * lanes[3];
        (fractal + streakiness * (along - fractal)).clamp(-1.0, 1.0)
    }
}

/// Share of the erosion filter's ridge value (D54) the exposure adds to the convexity's shape:
/// the filter's spurs (200 m to 1.6 km apart) bare from moderate slopes like crests, its gullies
/// covered like hollows, below the scale the crest grid sees. Tuning without a source.
const RIDGE_SHAPE: f64 = 0.5;

/// What the exposure reads of the shape of the ground at a vertex (D58, D63), from the height
/// grid of `exposure_crest_m` (`PlanetSampler::crest_at`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ExposureInput {
    /// Slope of the smoothed ground (rise over run); the exposure reads the smaller of this and
    /// the vertex normal's slope.
    pub(crate) slope: f64,
    /// Convexity in slope units: positive on crests and spurs, negative in hollows and gullies.
    pub(crate) convexity: f64,
    /// The erosion filter's ridge value (D54): -1 in its gullies to 1 on its spurs.
    pub(crate) ridge: f64,
}

/// A smoothstep that tolerates `edge1 <= edge0` (a step at `edge1`), for thresholds taken from
/// two parameters.
#[inline(always)]
fn ramp(edge0: f64, edge1: f64, x: f64) -> f64 {
    if edge1 > edge0 {
        smoothstep(edge0, edge1, x)
    } else if x >= edge1 {
        1.0
    } else {
        0.0
    }
}

/// The soft threshold of the exposure at `at`.
#[inline(always)]
fn edge(at: f64, value: f64) -> f64 {
    smoothstep(at - EXPOSURE_EDGE, at + EXPOSURE_EDGE, value)
}

/// A periodic wave in -1 to 1 with period 1, C1 everywhere: `2 (16 u^2 (1 - u)^2) - 1` of the
/// fractional part, a polynomial in place of a cosine (D5).
#[inline(always)]
fn stripe(x: f64) -> f64 {
    let u = x - x.floor();
    let v = u * (1.0 - u);
    32.0 * v * v - 1.0
}

/// The wetness a river sample gives the ground at `altitude_m` above the sea level and the
/// saturation of its bank, each 0 to 1. The wetness is 1 under the water surface and falls with
/// the height above the water surface like the HAND term at half its height scale (a bank is
/// green within a few metres of the surface), shifted and rescaled so it reaches 0 at
/// `RIVER_WET_REACH` of that scale; the bank saturation falls from 1 at the water to 0 at
/// `wet_bank_height_m` and away from the channel. Both fade out over the outer part of the
/// valley, so they are 0 where the river function stops answering.
fn river_wetness(
    sample: &RiverSample,
    altitude_m: f64,
    riparian_height_m: f64,
    wet_bank_height_m: f64,
    channel_share: f64,
) -> (f64, f64) {
    let fade = 1.0 - smoothstep(VALLEY_FADE_FROM, 1.0, sample.valley_share);
    // The saturated bank hugs the channel: it ends `BANK_REACH_WIDTHS` half widths from the
    // channel's centre (`channel_share` is the waterline's valley share at the valley width
    // factor), so a floodplain at the water's height stays a meadow rather than one wet stain.
    let near = 1.0
        - smoothstep(
            channel_share,
            BANK_REACH_WIDTHS * channel_share,
            sample.valley_share,
        );
    // The height above the water alone decides, in the channel too: where a channel's ground
    // stands above the water (a carve the level's noise left high), it continues the bank.
    let above = altitude_m - sample.surface_m;
    if above <= 0.0 {
        return (fade, fade * near);
    }
    let scale = above / (0.5 * riparian_height_m);
    let floor = 1.0 / (1.0 + RIVER_WET_REACH * RIVER_WET_REACH);
    let wet = ((1.0 / (1.0 + scale * scale) - floor) / (1.0 - floor)).max(0.0);
    let bank = if wet_bank_height_m > 0.0 {
        1.0 - smoothstep(0.0, wet_bank_height_m, above)
    } else {
        0.0
    };
    (fade * wet, fade * near * bank)
}

/// Sun facing of a surface at body fixed `p`, `r` from the centre with unit `normal`: the
/// horizontal part of the normal along the direction to the equator, from -1 (away from the
/// sun) to 1, scaled to 0 at the equator. The north pole is +Y of the body fixed frame.
fn aspect_facing(p: DVec3, r: f64, normal: DVec3) -> f64 {
    let up = p / r;
    let sin_latitude = up.y;
    let fade = (sin_latitude.abs() / ASPECT_FULL_SIN_LATITUDE).min(1.0);
    if fade <= 0.0 {
        return 0.0;
    }
    let north = DVec3::Y - up * up.y;
    let len = north.length();
    if len <= 1.0e-9 {
        return 0.0;
    }
    let toward_equator = north * (-sin_latitude.signum() / len);
    let horizontal = normal - up * normal.dot(up);
    (horizontal.dot(toward_equator) / ASPECT_FACING_FULL).clamp(-1.0, 1.0) * fade
}

/// Warmth class of the tint (0 cold to 3 hot) from the temperature at the vertex in degrees
/// Celsius: boreal and tundra ground, temperate, warm and tropical.
pub(crate) fn warmth_class(temperature_c: f64) -> u8 {
    if temperature_c < 4.0 {
        0
    } else if temperature_c < 14.0 {
        1
    } else if temperature_c < 23.0 {
        2
    } else {
        3
    }
}

/// Quantises a ground moisture to the vertex's six bits.
pub(crate) fn quantise_moisture(moisture: f64) -> u8 {
    (moisture.clamp(0.0, 1.0) * f64::from(vx_core::mesh::MAX_GROUND_MOISTURE)).round() as u8
}
