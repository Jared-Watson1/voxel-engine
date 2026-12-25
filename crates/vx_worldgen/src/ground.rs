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
//! The exposure of soil, rock and gravel (D49 amended by D58, D63 and M4.8) follows the land,
//! not a threshold noise: wide blends of the slope and the shape (convexity plus the erosion
//! filter's ridge value, D54) of a height grid of about `exposure_crest_m` spacing, the dryness and
//! a broad noise of about a kilometre (`PlanetSampler::exposure_shares`). Rock bares steep and
//! convex ground in every climate, bare earth dry slopes and worn crests, scree gathers in the
//! hollows of steep ground, grass keeps gentle and moist ground. The grid's level is the same for
//! every vertex level up to it, and nothing else reads the level, so the cover at a point does not
//! change when its chunk changes level (rule 6).
//!
//! The vertex carries the moisture quantised to six bits with a two bit warmth class (word 3 of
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

/// Amplitude of the broad noise in units of the exposure potential: it moves the cover a little
/// between slopes of the same shape, it cannot bare a gentle meadow.
const EXPOSURE_NOISE: f64 = 0.12;
/// Wavelength of the broad noise, metres: longer than a hillside, so a uniform slope changes its
/// cover at most a few times in 2 km (900 m gave 6 crossings of 0.5, 2,500 m gives 4).
const EXPOSURE_NOISE_WAVELENGTH_M: f64 = 2500.0;
/// Rock potential of a planar slope at the rock slope and of a full crest on it: planar slopes
/// stay mostly covered (a hillside of rock reads as a quarry), crests and spurs bare first.
const ROCK_PLANAR: f64 = 0.55;
const ROCK_CREST: f64 = 0.6;
/// Rock potential from which rock shows (full at 1).
const ROCK_FROM: f64 = 0.3;
/// Share of the rock that stays on fully moist ground: cliffs and crests are rock in any
/// climate, the dry ones barer.
const ROCK_WET_SHARE: f64 = 0.55;
/// Soil potential from which bare earth shows, the potential at which it is full, and its
/// largest share (grass keeps a little on any slope it can hold).
const SOIL_FROM: f64 = 0.15;
const SOIL_FULL: f64 = 0.9;
const SOIL_MOST: f64 = 0.6;
/// Scree: gravel from this share of the way from the start slope to the rock slope, in the
/// hollows of steep ground, full at this hollow shape.
const GRAVEL_STEEP_FROM: f64 = 0.45;
const GRAVEL_HOLLOW_FULL: f64 = 0.7;
/// Offset in metres that decorrelates the broad noise from the other uses of the patch kernel.
const NOISE_OFFSET_M: DVec3 = DVec3::new(91_331.0, -17_713.0, 53_089.0);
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
/// Wavelength of the noise that opens the mud of a marsh in patches, metres, and its values where
/// mud starts and is full: up to a quarter of a marsh shows mud, the rest is wet grass. Without it the
/// mud filled whole atlas cells along a river, whose height over the drainage is 0 at every
/// corner, with the cells' straight edges.
const MARSH_POOL_WAVELENGTH_M: f64 = 60.0;
const MARSH_POOL_FROM: f64 = 0.2;
const MARSH_POOL_FULL: f64 = 1.0;
/// Wavelength in metres and size in atlas cells of the displacement of the marsh's edge.
const MARSH_WARP_WAVELENGTH_M: f64 = 420.0;
const MARSH_WARP_CELLS: f64 = 0.5;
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

    /// The soil, rock, gravel and mud shares of a ground vertex (D49 amended by D58, D63 and
    /// M4.8, see the module documentation): wide blends of the smoothed slope and shape of the
    /// ground, the dryness and a broad noise, absent where the caller does not ask (water,
    /// beaches, snow). `normal_up` is the cosine between the vertex normal and the radial up (the
    /// marsh reads it); `relief` gives the smoothed slope, the convexity and the ridge value of
    /// the height grid the vertex reads and `noise` the broad noise in -1 to 1
    /// ([`PlanetSampler::exposure_noise`]); `pools` how open the mud of a marsh is
    /// ([`PlanetSampler::marsh_open`]). Nothing here depends on the vertex's level, so the
    /// shares at a point agree across the levels that read the same height grid.
    pub(crate) fn cover_shares(
        &self,
        site: &GroundSite,
        normal_up: f64,
        relief: impl FnOnce() -> ExposureInput,
        noise: impl FnOnce() -> f64,
        pools: impl FnOnce() -> f64,
    ) -> CoverShares {
        let t = &self.params().terrain;
        let mut shares = CoverShares::default();
        if t.patch_share > 0.0 {
            let relief = relief();
            // Rock and soil never fall as the noise rises and gravel does not read it, so where
            // the noise at its top (1) bares neither rock nor soil, the shares at any noise are
            // those: the noise is evaluated only on ground steep enough to bare (M4.8 perf, the
            // shares unchanged).
            let upper = self.exposure_shares(site.moisture, &relief, 1.0);
            (shares.rock, shares.soil, shares.gravel) = if upper.0 == 0.0 && upper.1 == 0.0 {
                upper
            } else {
                self.exposure_shares(site.moisture, &relief, noise())
            };
        }
        if t.marsh_hand_m > 0.0 {
            let marsh = self.marsh_share(site, normal_up);
            if marsh > 0.0 {
                let open = pools();
                shares.mud = MARSH_MUD_SHARE * marsh * open * (1.0 - shares.total()).max(0.0);
            }
        }
        shares
    }

    /// How far the ground at `site` is a marsh, 0 to 1: flat, low over the drainage and in a wet
    /// climate.
    fn marsh_share(&self, site: &GroundSite, normal_up: f64) -> f64 {
        let t = &self.params().terrain;
        let flat = smoothstep(MARSH_COS_NONE, MARSH_COS_FULL, normal_up);
        let low = 1.0 - smoothstep(4.0 * t.marsh_hand_m, 8.0 * t.marsh_hand_m, site.hand_m);
        let wet = smoothstep(MARSH_WET_FROM, MARSH_WET_FULL, site.climate);
        flat * low * wet
    }

    /// Whether the ground at body fixed `p` is a marsh's open mud, where no small plant stands
    /// (D74): the mud the cover gives gentle ground, half of its largest share or more.
    pub(crate) fn open_mud_at(&self, site: &GroundSite, normal_up: f64, p: DVec3) -> bool {
        if self.params().terrain.marsh_hand_m <= 0.0 {
            return false;
        }
        let marsh = self.marsh_share(site, normal_up);
        marsh >= 0.5 && marsh * self.marsh_open(p) >= 0.5
    }

    /// The rock, soil and gravel shares at ground moisture `moisture` over `relief` with the
    /// broad noise `n` (-1 to 1):
    ///
    /// ```text
    /// steep  = smoothstep(from, rock_slope, slope)                (0 to 1)
    /// crest  = max(shape, 0), hollow = max(-shape, 0)              (shape from convexity and ridge)
    /// dry    = clamp(1 - moisture / patch_moisture_close, 0, 1)
    /// gain   = 0.65 + patch_share                                  (1 at the default)
    /// rock   = smoothstep(0.3, 1.0, gain (0.55 steep^2 + 0.6 steep crest - 0.5 hollow) + a n) (0.55 + 0.45 dry)
    /// soil   = 0.6 dry smoothstep(0.15, 0.9, gain (0.8 steep + 0.35 crest steep^0.5 + 0.3 hollow steep) + a n)
    /// gravel = smoothstep(0.45, 1.0, steep) smoothstep(0.0, 0.7, hollow) (0.5 + 0.5 dry)
    /// ```
    ///
    /// then gravel within what rock leaves and soil within what both leave: rock on steep ground
    /// and crests in every climate (less where wet), bare earth on dry slopes and worn crests,
    /// scree gathered in the hollows of steep ground, grass on gentle and moist ground. Every
    /// edge spans a large part of its input's range, so the ground changes over hundreds of
    /// metres, not in blotches (`a` is [`EXPOSURE_NOISE`]).
    pub(crate) fn exposure_shares(
        &self,
        moisture: f64,
        relief: &ExposureInput,
        n: f64,
    ) -> (f64, f64, f64) {
        let t = &self.params().terrain;
        let steep = ramp(t.exposure_slope_from, self.rock_slope(), relief.slope);
        let shape = (relief.convexity / t.exposure_convexity_full + RIDGE_SHAPE * relief.ridge)
            .clamp(-1.0, 1.0);
        let (crest, hollow) = (shape.max(0.0), (-shape).max(0.0));
        let dry = (1.0 - moisture / t.patch_moisture_close).clamp(0.0, 1.0);
        let gain = 0.65 + t.patch_share;
        let noise = EXPOSURE_NOISE * n;
        let rock = smoothstep(
            ROCK_FROM,
            1.0,
            gain * (ROCK_PLANAR * steep * steep + ROCK_CREST * steep * crest - 0.5 * hollow)
                + noise,
        ) * (ROCK_WET_SHARE + (1.0 - ROCK_WET_SHARE) * dry);
        let soil = SOIL_MOST
            * dry
            * smoothstep(
                SOIL_FROM,
                SOIL_FULL,
                gain * (0.8 * steep + 0.35 * crest * steep.sqrt() + 0.3 * hollow * steep) + noise,
            );
        let gravel = smoothstep(GRAVEL_STEEP_FROM, 1.0, steep)
            * smoothstep(0.0, GRAVEL_HOLLOW_FULL, hollow)
            * (0.5 + 0.5 * dry);
        let gravel = gravel.min(1.0 - rock);
        let soil = soil.min(1.0 - rock - gravel).max(0.0);
        (rock, soil, gravel)
    }

    /// Ground moisture raised to the marsh level by the marsh share of a vertex's mud.
    pub(crate) fn marsh_moisture(moisture: f64, mud_share: f64) -> f64 {
        let marsh = (mud_share / MARSH_MUD_SHARE).clamp(0.0, 1.0);
        moisture.max(MARSH_MOISTURE * marsh)
    }

    /// The broad noise of the exposure at body fixed `p`, in -1 to 1 (M4.8, amending D58): one
    /// octave of the patch noise at [`EXPOSURE_NOISE_WAVELENGTH_M`], so the cover differs
    /// between hillsides of the same shape without breaking into blotches (a uniform slope
    /// crosses a share of 0.5 at most four times in 2 km, the test `no_blotches`); a function of
    /// the position alone, so every level reads the same value.
    pub(crate) fn exposure_noise(&self, p: DVec3) -> f64 {
        let scale = self.params().terrain.patch_wavelength_m / EXPOSURE_NOISE_WAVELENGTH_M;
        self.patch_noise_lanes([p * scale + NOISE_OFFSET_M; 4])[0]
    }

    /// How open the mud of a marsh lies at body fixed `p`, 0 (wet grass) to 1: patches of a noise,
    /// where the height over the drainage is low at a point the same noise displaces by a part of
    /// an atlas cell. The displacement bends the borders of the cells, along which the height
    /// jumps from 0 beside a river to tens of metres.
    pub(crate) fn marsh_open(&self, p: DVec3) -> f64 {
        let t = &self.params().terrain;
        let pool = p * (t.patch_wavelength_m / MARSH_POOL_WAVELENGTH_M) - NOISE_OFFSET_M;
        let warp = p * (t.patch_wavelength_m / MARSH_WARP_WAVELENGTH_M);
        let [pool, x, y, z] = self.patch_noise_lanes([
            pool,
            warp + NOISE_OFFSET_M,
            warp - 2.0 * NOISE_OFFSET_M,
            warp + 3.0 * NOISE_OFFSET_M,
        ]);
        let open = smoothstep(MARSH_POOL_FROM, MARSH_POOL_FULL, pool);
        if open == 0.0 {
            return 0.0;
        }
        let cell_m = self.radius_m() * std::f64::consts::FRAC_PI_2
            / f64::from(self.atlas().cells_per_face());
        let q = p + DVec3::new(x, y, z) * (MARSH_WARP_CELLS * cell_m);
        let hand_m = self.atlas().hydro_sample(q).hand_m;
        open * (1.0 - smoothstep(0.5 * t.marsh_hand_m, 1.5 * t.marsh_hand_m, hand_m))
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
