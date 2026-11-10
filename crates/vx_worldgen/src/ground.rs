//! Ground moisture and the ground cover rules built on it (D58, amending D34, D45 and D49).
//!
//! One continuous value per surface point, 0 (parched) to 1 (saturated):
//!
//! ```text
//! climate = 0.6 moisture + 0.4 min(precipitation / 1.2 m, 1)          (atlas, bilinear)
//! riparian = 1 / (1 + (hand / riparian_height_m)^2)                    (atlas HAND, bilinear)
//! ground = climate + (1 - climate) riparian_gain max(riparian, river)  (river: the hook below)
//! ground -= ASPECT_DRYNESS facing (1 - riparian)                       (sun facing slopes)
//! ```
//!
//! `facing` is the horizontal part of the surface normal along the direction towards the
//! equator (the mean direction of the sun), scaled to 0 at the equator and positive on slopes
//! that face the sun; it needs the normal, so the accessor takes it as an option. Every term is
//! continuous in the position: the bilinear atlas values are continuous across cell borders, and
//! no standing water level enters, because the cell wide water level channel steps between
//! cells (HAND is 0 on the sea, lakes and rivers and covers the shore).
//!
//! The vertex carries the value quantised to six bits with a two bit warmth class (word 3 of
//! [`vx_core::PackedVertex`]); [`PlanetSampler::blend_surface_materials`] sets both, and the soil,
//! rock, gravel and mud shares of the vertex slots, from the same function (the module `blend`).

use glam::DVec3;

use crate::PlanetSampler;
use crate::atlas::AtlasChannel;
use crate::hydro::RiverSample;
use crate::planet::{AtlasPoint, ClimateMemo};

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

/// Soft edge of the patch thresholds in patch noise units: at the 60 m wavelength and the noise
/// gradient near 0.06 per metre, about 4 m to either side of an edge.
pub(crate) const PATCH_EDGE: f64 = 0.12;
/// Patch value above which a moderate slope shows soil; rock lies this much higher (D49).
const PATCH_ROCK_STEP: f64 = 0.25;
/// Slopes from this share of `rock_slope` up show gravel where the patch value exceeds
/// `GRAVEL_PATCH_ABOVE` (D49).
const GRAVEL_SLOPE_SHARE: f64 = 0.85;
const GRAVEL_PATCH_ABOVE: f64 = 0.3;
/// Effective patch share at which the patches are fully present; below it they fade in, so the
/// patches vanish continuously as the slope or the dryness falls.
const PATCH_PRESENCE_FULL: f64 = 0.05;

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
        let wet = river.map_or(riparian, |s| {
            riparian.max(river_wetness(s, r - self.radius_m(), t.riparian_height_m))
        });
        let mut moisture = self.wetted(climate, wet);
        if let Some(n) = normal {
            moisture -= ASPECT_DRYNESS * aspect_facing(p, r, n) * (1.0 - wet);
        }
        GroundSite {
            climate,
            hand_m,
            moisture: moisture.clamp(0.0, 1.0),
        }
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

    /// The soil, rock, gravel and mud shares of a ground vertex (D49 amended by D58): blended
    /// weights in place of the hard patch thresholds, with soft edges, fading out over coarse
    /// levels (`patch_lift`, M4.5), closing under grass as the moisture rises, never on steep
    /// ground (already rock) and absent where the caller does not ask (water, beaches, snow).
    /// `patch` is the patch noise at the vertex, `normal_up` the cosine between the normal and
    /// the radial up, `dominant_is_moderate` whether the dominant material already says the
    /// slope is moderate (gravel, red rock).
    pub(crate) fn cover_shares(
        &self,
        site: &GroundSite,
        patch: f64,
        patch_lift: f64,
        normal_up: f64,
    ) -> CoverShares {
        let t = &self.params().terrain;
        let mut shares = CoverShares::default();
        let (moderate, rock_slope) = (self.moderate_slope(), self.rock_slope());
        let slope = if normal_up > 0.0 {
            (1.0 - normal_up * normal_up).max(0.0).sqrt() / normal_up
        } else {
            f64::MAX
        };
        if t.patch_share > 0.0 && patch_lift < 1.0 && slope < rock_slope {
            let span = rock_slope - moderate;
            let slope_share = if span > 0.0 {
                ((slope - moderate) / span).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let dry = (1.0 - site.moisture / t.patch_moisture_close).clamp(0.0, 1.0);
            let gate = smoothstep(0.75 * moderate, 1.25 * moderate, slope);
            let effective = t.patch_share * dry * gate;
            let presence = (effective / PATCH_PRESENCE_FULL).min(1.0);
            let threshold = 1.0 - (1.0 - patch_lift) * effective * (0.5 + 0.5 * slope_share);
            let rock_at = threshold + PATCH_ROCK_STEP;
            let rock = smoothstep(rock_at - PATCH_EDGE, rock_at + PATCH_EDGE, patch) * presence;
            let soil =
                smoothstep(threshold - PATCH_EDGE, threshold + PATCH_EDGE, patch) * presence - rock;
            shares.rock = rock;
            shares.soil = soil.max(0.0);
            let gravel_above = GRAVEL_PATCH_ABOVE + patch_lift * (1.0 - GRAVEL_PATCH_ABOVE);
            let gravel_slope = smoothstep(
                (GRAVEL_SLOPE_SHARE - 0.05) * rock_slope,
                (GRAVEL_SLOPE_SHARE + 0.05) * rock_slope,
                slope,
            );
            let gravel = gravel_slope
                * smoothstep(gravel_above - PATCH_EDGE, gravel_above + PATCH_EDGE, patch);
            shares.gravel = gravel * (1.0 - shares.rock - shares.soil).max(0.0);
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

    /// Ground moisture raised to the marsh level by the marsh share of a vertex's mud.
    pub(crate) fn marsh_moisture(moisture: f64, mud_share: f64) -> f64 {
        let marsh = (mud_share / MARSH_MUD_SHARE).clamp(0.0, 1.0);
        moisture.max(MARSH_MOISTURE * marsh)
    }

    /// Patch noise value at body fixed `p` (D49).
    pub(crate) fn patch_at(&self, p: DVec3) -> f64 {
        self.patch_noise(p)
    }
}

/// The wetness a river sample gives the ground at `altitude_m` above the sea level: 1 in and
/// under the water, falling with the height above the water surface like the HAND term at half
/// its height scale (a bank is wet within a few metres of the surface).
fn river_wetness(sample: &RiverSample, altitude_m: f64, riparian_height_m: f64) -> f64 {
    let above = altitude_m - sample.surface_m;
    if sample.depth_m > 0.0 || above <= 0.0 {
        return 1.0;
    }
    let scale = above / (0.5 * riparian_height_m);
    1.0 / (1.0 + scale * scale)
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
