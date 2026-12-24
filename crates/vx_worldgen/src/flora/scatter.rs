//! The scatter per chunk (D59): a hashed jittered grid per layer on the cube sphere, one
//! candidate per cell from `hash(cell, seed, layer)`, accepted against a density from the
//! climate, the ground moisture (D58), the slope, the altitude and a tree line, never where the
//! ground is water, beach sand, snow, ice or rock, nor in a river channel or inside an edit; the
//! larger layers first, so trees claim space before boulders, shrubs and ground plants. After
//! Hammes 2001 and Guerrilla's GPU placement in Horizon Zero Dawn (GDC 2017), on the CPU.
//!
//! The trees follow the stand field (D71, `stand.rs`): its density decides where forests,
//! groves, clearings and lone trees stand, its age the model variant and the scale (with a few
//! large individuals in old stands), its species selector the species, so neighbouring trees
//! share theirs. Shrubs crowd a forest's mantle and the disturbance patches; ground plants thin
//! under its canopy.
//!
//! Every accepted candidate's place is the level 0 surface along its direction, evaluated
//! directly (`planet::flora_surface`), so a plant is the same whichever chunk and level scatter
//! it; a chunk emits the candidates whose place lies in its box, so the chunks of one level
//! share them out exactly and the drawn leaves of the octree, which tile space, draw each plant
//! once. Only layers that level 0 chunks alone scatter read the level 0 node grid instead, whose
//! tiles the chunk's own fill has cached.

use glam::DVec3;
use vx_core::flora::{
    DRIFT_CELL_M, DRIFT_COLOUR_CELL_M, DRIFT_COLOUR_STEPS, INSTANCE_SCALE_UNITS,
    INSTANCE_UNITS_PER_VOXEL, MAX_INSTANCE_MOISTURE, drift_noise, thin_roll,
};
use vx_core::{FloraParams, InstanceFields, PackedInstance};
use vx_voxel::{Brush, Chunk, ChunkKey, SAMPLES_PER_AXIS, Voxel};

use super::Flora;
use super::grid::{nth, smoothstep};
use super::species::{Layer, Species};
use super::stand::{CLOSED, StandSeeds, cover_at, density_at, species_of, stand_at};
use crate::PlanetSampler;
use crate::atlas::Biome;
use crate::cubemap::{
    gnomonic_from_grid, gnomonic_on, grid_from_gnomonic, map_inv_denominator, node_direction_from,
};
use crate::ground::{GroundMemo, warmth_class};
use crate::hydro::RiverSample;
use crate::planet::flora_surface::{FloraSurface, FloraSurfaceMemo};
use crate::planet::land_biome;
use crate::seed::{STREAM_SCATTER, derive_seed64, splitmix64};
use crate::simplex::LANES;

/// Share of a cell its candidate may move from the cell centre on each axis: the grid's
/// regularity breaks up while two candidates stay at least a tenth of a cell apart.
const JITTER: f64 = 0.9;
/// Largest radius in metres within which an accepted plant or rock keeps the smaller layers
/// away.
const MAX_EXCLUSION_M: f64 = 3.0;
/// Exclusion radius of a tree per unit of its scale, metres.
const TREE_EXCLUSION_PER_SCALE: f64 = 0.6;
/// Largest scale of a tree: a large individual of an old stand at the end of the range of
/// `FloraParams::max_age_scale` (see [`tree_size`]).
const MAX_TREE_SCALE: f64 = 1.12 * 2.5;
/// Added to each layer's margin against rounding in the distances.
const MARGIN_SLACK_M: f64 = 0.05;
/// Height in metres above a river's water below which nothing grows in its channel or on the
/// lowest bank.
const RIVER_CLEARANCE_M: f64 = 0.6;
/// Cell of the noise the grass clumps follow (D74); a whole number of them fills the noise's period.
const CLUMP_CELL_M: f64 = 5.0;

/// A placed plant or rock before packing: its place on the level 0 surface and its look.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Placed {
    pub(crate) p: DVec3,
    pub(crate) layer: Layer,
    pub(crate) model: u8,
    pub(crate) yaw: u8,
    pub(crate) scale: u8,
    pub(crate) moisture: u8,
    pub(crate) warmth: u8,
    pub(crate) jitter: u8,
    /// Radius within which the smaller layers do not grow, metres.
    pub(crate) exclusion_m: f64,
}

/// What the ground is at a site, after the sampler's surface rules (D34) at level 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Ground {
    Water,
    Rock,
    Snow,
    Beach,
    Sand,
    Gravel,
    /// Grass, dry grass or tundra (the grass tuft kinds 0, 1 and 2).
    Grass(u8),
}

/// The inputs of the densities at one place.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Site {
    pub(crate) p: DVec3,
    pub(crate) slope: f64,
    pub(crate) altitude_m: f64,
    pub(crate) temperature_c: f64,
    /// The growing season mean estimated from the annual mean and the latitude.
    pub(crate) growing_c: f64,
    /// The ground moisture (D58).
    pub(crate) moisture: f64,
    pub(crate) ground: Ground,
    /// The erosion filter's ridge value (D54), -1 in gullies to 1 on spurs; 0 where unknown.
    pub(crate) ridge: f64,
    /// The open mud of a marsh (D58, D74), known only at a site of [`Rules::site`].
    pub(crate) mud: bool,
}

/// What [`Rules::site_from`] needs: the surface point (body fixed metres) and its slope (rise
/// over run), the height above the sea level, the temperature there and the lapse cooling in it,
/// the climate moisture and the ground moisture (D58), the standing water's level if any.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SiteInputs {
    pub(crate) p: DVec3,
    pub(crate) slope: f64,
    pub(crate) altitude_m: f64,
    pub(crate) temperature_c: f64,
    pub(crate) lift_c: f64,
    pub(crate) climate_moisture: f64,
    pub(crate) moisture: f64,
    pub(crate) water_m: Option<f64>,
    /// The ground is a frozen lake or a salt flat (D56, D62), where nothing grows.
    pub(crate) lake_floor: bool,
}

/// Share by which the erosion filter's spurs thin the forest and its gullies thicken it (D59).
/// Tuning without a source.
const RIDGE_TREES: f64 = 0.35;
/// Factor by which shrubs thicken on a forest's mantle and in a recent disturbance (D71), and
/// the most their density reaches. Tuning without a source.
const SHRUB_EDGE: f64 = 0.7;
const MAX_SHRUB_DENSITY: f64 = 0.6;

/// The constants of the densities.
pub(crate) struct Rules {
    radius_m: f64,
    lapse_c_per_m: f64,
    snow_c: f64,
    beach_m: f64,
    lake_beach_m: f64,
    rock_slope: f64,
    moderate_slope: f64,
    plant_slope: f64,
    params: FloraParams,
    stand_seeds: StandSeeds,
}

impl Rules {
    pub(crate) fn new(sampler: &PlanetSampler, params: &FloraParams) -> Self {
        let planet = sampler.params();
        Self {
            radius_m: sampler.radius_m(),
            lapse_c_per_m: planet.atlas.lapse_rate_c_per_km * 1.0e-3,
            snow_c: planet.atlas.snow_temperature_c,
            beach_m: planet.terrain.beach_height_m,
            lake_beach_m: planet.terrain.lake_beach_height_m,
            rock_slope: planet.terrain.rock_slope,
            moderate_slope: sampler.moderate_slope(),
            plant_slope: params.slope_share * planet.terrain.rock_slope,
            params: *params,
            stand_seeds: StandSeeds::new(sampler.seed()),
        }
    }

    pub(crate) fn params(&self) -> &FloraParams {
        &self.params
    }

    pub(crate) fn stand_seeds(&self) -> &StandSeeds {
        &self.stand_seeds
    }

    pub(crate) fn radius_m(&self) -> f64 {
        self.radius_m
    }

    /// The slope (rise over run) at which plants stop growing.
    pub(crate) fn plant_slope(&self) -> f64 {
        self.plant_slope
    }

    /// The site at surface point `p` with slope `slope` and unit normal `normal`.
    pub(crate) fn site(
        &self,
        sampler: &PlanetSampler,
        p: DVec3,
        slope: f64,
        normal: Option<DVec3>,
        memo: &mut GroundMemo,
    ) -> Site {
        let r = p.length();
        let altitude_m = r - self.radius_m;
        let point = sampler.atlas_point_at(p);
        let climate = sampler.climate_of(&point, &mut memo.climate);
        let lift = self.lapse_c_per_m * altitude_m.max(0.0);
        let temperature_c = climate.sea_level_c() - lift;
        let climate_moisture = climate.moisture();
        let wet = sampler.ground_site(&point, climate_moisture, p, r, normal, None, memo);
        let moisture = wet.moisture;
        let mud = sampler.open_mud_at(&wet, 1.0 / (1.0 + slope * slope).sqrt(), p);
        let site = self.site_from(SiteInputs {
            p,
            slope,
            altitude_m,
            temperature_c,
            lift_c: lift,
            climate_moisture,
            moisture,
            water_m: climate.water_m(),
            lake_floor: sampler
                .lake_floor_material(&climate, p, altitude_m, 0.0)
                .is_some(),
        });
        Site { mud, ..site }
    }

    /// The site from the values a caller already holds (the blend of the terrain mesh, D59's far
    /// canopy): what [`Rules::site`] computes from the atlas and the climate.
    pub(crate) fn site_from(&self, inputs: SiteInputs) -> Site {
        let SiteInputs {
            p,
            slope,
            altitude_m,
            temperature_c,
            lift_c: lift,
            climate_moisture,
            moisture,
            water_m,
            lake_floor,
        } = inputs;
        let up = p / p.length();
        let ground = if let Some(level) = water_m
            && altitude_m < level
        {
            Ground::Water
        } else if slope > self.rock_slope {
            Ground::Rock
        } else if lake_floor || temperature_c < self.snow_c {
            Ground::Snow
        } else if water_m.is_some_and(|level| {
            altitude_m
                < level
                    + if level == 0.0 {
                        self.beach_m
                    } else {
                        self.lake_beach_m
                    }
        }) {
            Ground::Beach
        } else {
            // The sampler's surface layer (D34): alpine ground is gravel on moderate slopes and
            // rock on gentler ones; desert is red rock on moderate slopes, sand below.
            let moderate = slope > self.moderate_slope;
            match land_biome(temperature_c, lift, climate_moisture, self.snow_c) {
                Biome::Ice => Ground::Snow,
                Biome::Tundra => Ground::Grass(2),
                Biome::Alpine if moderate => Ground::Gravel,
                Biome::Alpine => Ground::Rock,
                Biome::Desert if moderate => Ground::Gravel,
                Biome::Desert => Ground::Sand,
                Biome::Savanna | Biome::Grassland => Ground::Grass(1),
                _ => Ground::Grass(0),
            }
        };
        Site {
            p,
            slope,
            altitude_m,
            temperature_c,
            growing_c: temperature_c + self.params.season_amplitude_c * up.y.abs(),
            moisture,
            ground,
            ridge: 0.0,
            mud: false,
        }
    }

    /// Share of the slope limit of plants left at `slope`: 1 on gentle ground, 0 at the limit.
    pub(crate) fn slope_factor(&self, slope: f64) -> f64 {
        1.0 - smoothstep(0.55 * self.plant_slope, self.plant_slope, slope)
    }

    /// The ground moisture at `site` with the river hook of `river` (D58), as the blend gives the
    /// ground beside a river.
    pub(crate) fn river_moisture(
        &self,
        sampler: &PlanetSampler,
        site: &Site,
        normal: Option<DVec3>,
        river: &RiverSample,
        memo: &mut GroundMemo,
    ) -> f64 {
        let point = sampler.atlas_point_at(site.p);
        let climate = sampler.climate_of(&point, &mut memo.climate);
        let r = site.p.length();
        sampler
            .ground_site(
                &point,
                climate.moisture(),
                site.p,
                r,
                normal,
                Some(river),
                memo,
            )
            .moisture
    }

    /// The conifer share of the trees at a site, and the acacia share of the rest: conifers in
    /// the cold and towards the tree line, acacias in the hot and dry.
    pub(crate) fn tree_shares(&self, site: &Site) -> (f64, f64) {
        let near_line = 1.0 - smoothstep(0.0, 4.0, site.growing_c - self.params.tree_line_c);
        let conifer = (1.0 - smoothstep(7.0, 15.0, site.temperature_c)).max(near_line);
        let acacia = smoothstep(18.0, 24.0, site.temperature_c)
            * (1.0 - smoothstep(0.45, 0.65, site.moisture));
        (conifer, acacia)
    }

    /// 0 above the tree line, 1 a degree below it, from the growing season mean.
    pub(crate) fn tree_line(&self, site: &Site) -> f64 {
        smoothstep(
            self.params.tree_line_c - 1.5,
            self.params.tree_line_c + 1.0,
            site.growing_c,
        )
    }

    /// Closed forest from the ground moisture against a threshold that rises with the warmth,
    /// as the biome table's forest splits do (boreal 0.3, temperate 0.45, tropical 0.6), but
    /// continuous, so forest edges follow the climate without steps.
    fn forest(site: &Site) -> f64 {
        let t = site.temperature_c;
        let threshold = 0.3 + 0.15 * smoothstep(7.0, 13.0, t) + 0.15 * smoothstep(17.0, 23.0, t);
        smoothstep(threshold - 0.1, threshold + 0.1, site.moisture)
    }

    /// How fully the climate supports a closed forest on grass ground, 0 to 1, before the
    /// slope: the share of the land the stand field makes forest (D71).
    pub(crate) fn forest_support(&self, site: &Site) -> f64 {
        // Gullies hold water and shelter, spurs dry out in the wind (D59, D54).
        let shelter = 1.0 - RIDGE_TREES * site.ridge.clamp(-1.0, 1.0);
        (Self::forest(site) * shelter).min(1.0) * self.tree_line(site)
    }

    /// Density of the scattered savanna trees where the climate is warm and too dry for a
    /// forest of the given support.
    pub(crate) fn savanna(&self, site: &Site, support: f64) -> f64 {
        let warm = smoothstep(17.0, 22.0, site.temperature_c);
        0.12 * warm * smoothstep(0.12, 0.3, site.moisture) * (1.0 - support)
    }

    /// The tree density the climate alone would give if the forest spread evenly (D59 before
    /// the stand field): the mean of the stand field's density over a large area, about.
    #[cfg(test)]
    pub(crate) fn tree_potential(&self, site: &Site) -> f64 {
        match site.ground {
            Ground::Grass(_) => {
                let forest = self.forest_support(site);
                self.params.cover
                    * (CLOSED * forest + self.savanna(site, forest))
                    * self.slope_factor(site.slope)
            }
            _ => self.tree_density(site),
        }
    }

    /// Acceptance probability of a tree, and of a cactus where the ground is desert sand: the
    /// stand field's density (D71).
    #[cfg(test)]
    pub(crate) fn tree_density(&self, site: &Site) -> f64 {
        density_at(site.p.normalize_or(DVec3::Y), site, self, 0.0)
    }

    fn boulder_density(&self, site: &Site) -> f64 {
        let grounds = matches!(
            site.ground,
            Ground::Grass(_) | Ground::Gravel | Ground::Sand
        );
        if !grounds {
            return 0.0;
        }
        let rocky = smoothstep(0.25 * self.rock_slope, 0.85 * self.rock_slope, site.slope);
        let cold = 1.0 - smoothstep(self.snow_c + 2.0, self.snow_c + 10.0, site.temperature_c);
        let barren = match site.ground {
            Ground::Gravel | Ground::Grass(2) => 0.3 * cold + 0.15,
            Ground::Sand => 0.1,
            _ => 0.0,
        };
        self.params.cover * (0.03 + 0.4 * rocky + barren)
    }

    /// Shrubs crowd a forest's mantle and a recent disturbance (`edge`, D71).
    fn shrub_density(&self, site: &Site, edge: f64) -> f64 {
        let base = match site.ground {
            Ground::Grass(_) => 1.0,
            Ground::Sand => 0.3,
            Ground::Gravel => 0.4,
            _ => return 0.0,
        };
        let line = smoothstep(
            self.params.tree_line_c - 4.5,
            self.params.tree_line_c - 1.5,
            site.growing_c,
        );
        let edge = 1.0 + SHRUB_EDGE * edge.clamp(0.0, 1.0);
        self.params.cover
            * base
            * line
            * ((0.1 + 0.32 * smoothstep(0.2, 0.65, site.moisture)) * edge).min(MAX_SHRUB_DENSITY)
            * self.slope_factor(site.slope)
    }

    /// Ground plants thin under a closed canopy (`canopy`, D71).
    fn ground_density(&self, site: &Site, canopy: f64) -> f64 {
        let Ground::Grass(kind) = site.ground else {
            return 0.0;
        };
        let base = [0.85, 0.7, 0.45][usize::from(kind)];
        let shade = 1.0 - 0.45 * canopy.clamp(0.0, 1.0);
        self.params.cover * base * shade * self.slope_factor(site.slope)
    }

    /// The far canopy cover at a site (D59): the tree density over its largest value, so a
    /// closed forest is 1, for the terrain pass beyond the trees' draw distance. `spacing_m` is
    /// the distance between the mesh vertices the value is drawn from: the stand field's detail
    /// finer than the vertices can carry fades to its mean (rule 6).
    pub(crate) fn canopy(&self, site: &Site, spacing_m: f64) -> f64 {
        if !matches!(site.ground, Ground::Grass(_)) {
            return 0.0;
        }
        let cover = self.params.cover.max(1e-9);
        let density = density_at(site.p.normalize_or(DVec3::Y), site, self, spacing_m);
        (density / (CLOSED * cover)).clamp(0.0, 1.0)
    }
}

/// Share of the ground plants kept at `place`: grass grows in clumps a few metres across with
/// thinner sward between them (D74). The mean, 0.8, is the terrain pass's `CLUMP_MEAN`.
fn clump(drift_seed: u32, place: [f64; 3]) -> f64 {
    let noise = drift_noise(drift_seed.rotate_left(16), place, CLUMP_CELL_M);
    0.35 + 0.65 * smoothstep(-0.4, 0.1, noise)
}

/// Cells per face edge of a layer's grid.
pub(crate) fn cells(radius_m: f64, spacing_m: f64) -> i64 {
    ((std::f64::consts::FRAC_PI_2 * radius_m / spacing_m).ceil() as i64).max(2)
}

/// Inclusive cell index ranges of every face the box `lo` to `hi` projects onto, with `n` cells
/// per face edge.
pub(crate) fn cell_ranges(lo: DVec3, hi: DVec3, n: i64) -> Vec<(u8, i64, i64, i64, i64)> {
    let corners: [DVec3; 8] = std::array::from_fn(|k| {
        DVec3::new(
            if k & 1 == 0 { lo.x } else { hi.x },
            if k & 2 == 0 { lo.y } else { hi.y },
            if k & 4 == 0 { lo.z } else { hi.z },
        )
    });
    let mut out = Vec::new();
    'faces: for face in 0..6u8 {
        let (mut x_lo, mut x_hi, mut y_lo, mut y_hi) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for c in &corners {
            let Some((x, y)) = gnomonic_on(face, *c) else {
                continue 'faces;
            };
            x_lo = x_lo.min(x);
            x_hi = x_hi.max(x);
            y_lo = y_lo.min(y);
            y_hi = y_hi.max(y);
        }
        if x_hi < -1.0 || x_lo > 1.0 || y_hi < -1.0 || y_lo > 1.0 {
            continue;
        }
        let index = |g: f64| {
            let g = g.clamp(-1.0, 1.0);
            let a = grid_from_gnomonic(g, map_inv_denominator(g));
            (((a + 1.0) * 0.5 * n as f64).floor() as i64).clamp(0, n - 1)
        };
        out.push((face, index(x_lo), index(x_hi), index(y_lo), index(y_hi)));
    }
    out
}

/// The candidate of cell `(i, j)` of `face`: its unit direction and its hash stream.
pub(crate) fn candidate(layer_seed: u64, n: i64, face: u8, i: i64, j: i64) -> (DVec3, u64) {
    let h = splitmix64(layer_seed ^ ((face as u64) << 58) ^ ((i as u64) << 29) ^ j as u64);
    let u = 0.5 + JITTER * (nth(h, 0) - 0.5);
    let v = 0.5 + JITTER * (nth(h, 1) - 0.5);
    let gx = -1.0 + 2.0 * (i as f64 + u) / n as f64;
    let gy = -1.0 + 2.0 * (j as f64 + v) / n as f64;
    (
        node_direction_from(face, gnomonic_from_grid(gx), gnomonic_from_grid(gy)),
        h,
    )
}

/// The chunk's own samples as a field along radial rays: the cheap prefilter of every candidate
/// and the place of the layers that level 0 chunks alone scatter.
struct Field<'a> {
    samples: &'a [Voxel],
    origin: DVec3,
    voxel_m: f64,
}

impl Field<'_> {
    /// Signed distance in metres at chunk local voxel coordinates `q`, trilinear between the
    /// stored samples (local -1 to 33), clamped to the block, with its gradient in the cell.
    fn sample(&self, q: DVec3) -> (f64, DVec3) {
        let last = (SAMPLES_PER_AXIS - 1) as f64;
        let s = (q + DVec3::ONE).clamp(DVec3::ZERO, DVec3::splat(last - 1.0e-9));
        let b = s.floor();
        let f = s - b;
        let (x, y, z) = (b.x as usize, b.y as usize, b.z as usize);
        let v = |dx: usize, dy: usize, dz: usize| {
            f64::from(self.samples[Chunk::linear(x + dx, y + dy, z + dz)].distance_voxels())
        };
        let c = [
            v(0, 0, 0),
            v(1, 0, 0),
            v(0, 1, 0),
            v(1, 1, 0),
            v(0, 0, 1),
            v(1, 0, 1),
            v(0, 1, 1),
            v(1, 1, 1),
        ];
        let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
        let x00 = lerp(c[0], c[1], f.x);
        let x10 = lerp(c[2], c[3], f.x);
        let x01 = lerp(c[4], c[5], f.x);
        let x11 = lerp(c[6], c[7], f.x);
        let value = lerp(lerp(x00, x10, f.y), lerp(x01, x11, f.y), f.z);
        let gx = lerp(
            lerp(c[1] - c[0], c[3] - c[2], f.y),
            lerp(c[5] - c[4], c[7] - c[6], f.y),
            f.z,
        );
        let gy = lerp(x10 - x00, x11 - x01, f.z);
        let gz = lerp(x01, x11, f.y) - lerp(x00, x10, f.y);
        (value * self.voxel_m, DVec3::new(gx, gy, gz))
    }

    fn at(&self, q: DVec3) -> f64 {
        self.sample(q).0
    }

    /// The distance at `t` metres from the planet centre along the unit ray `d`.
    fn along(&self, d: DVec3, t: f64) -> f64 {
        self.at((d * t - self.origin) / self.voxel_m)
    }

    /// The range of `t` over which the ray `t d` lies in the stored block, if it meets it.
    fn ray(&self, d: DVec3) -> Option<(f64, f64)> {
        let lo = self.origin - DVec3::splat(self.voxel_m);
        let hi = self.origin + DVec3::splat(33.0 * self.voxel_m);
        let (mut t0, mut t1) = (0.0f64, f64::MAX);
        for a in 0..3 {
            if d[a].abs() < 1.0e-12 {
                if lo[a] > 0.0 || hi[a] < 0.0 {
                    return None;
                }
                continue;
            }
            let (u, v) = (lo[a] / d[a], hi[a] / d[a]);
            t0 = t0.max(u.min(v));
            t1 = t1.min(u.max(v));
        }
        (t0 < t1).then_some((t0, t1))
    }

    /// A zero of the field along the ray within `t0` to `t1` (the one there is on ground
    /// without overhangs), searched from `guess` (the previous candidate's, a metre away on
    /// smooth ground) and bracketed on a global grid of steps, so the result does not depend on
    /// the guess and two chunks whose blocks share the crossing find the same step; refined
    /// linearly within the step, with the field's gradient as the unit normal.
    fn crossing(
        &self,
        d: DVec3,
        (t0, t1): (f64, f64),
        (f0, f1): (f64, f64),
        guess: Option<f64>,
    ) -> Option<(DVec3, DVec3)> {
        if f0 > 0.0 || f1 < 0.0 {
            return None;
        }
        let step = 0.5 * self.voxel_m;
        let guess = guess
            .filter(|g| (t0..t1).contains(g))
            .unwrap_or(if f1 - f0 > 1.0e-9 {
                t0 + (t1 - t0) * (-f0 / (f1 - f0))
            } else {
                0.5 * (t0 + t1)
            });
        let (k_lo, k_hi) = ((t0 / step).ceil() as i64, (t1 / step).floor() as i64 - 1);
        if k_lo > k_hi {
            return None;
        }
        let mut k = ((guess / step).floor() as i64).clamp(k_lo, k_hi);
        let mut bracket = None;
        let mut fa = self.along(d, k as f64 * step);
        for _ in 0..64 {
            let fb = self.along(d, (k + 1) as f64 * step);
            if fa <= 0.0 && fb > 0.0 {
                bracket = Some((k as f64 * step, (k + 1) as f64 * step));
                break;
            }
            // The field never exceeds the distance to the surface, so a jump by its value in
            // whole steps never passes the crossing.
            let next = if fb <= 0.0 {
                k + 1 + (-fb / step).floor().max(0.0) as i64
            } else {
                k - 1 - ((fa.max(0.0) / step).floor() as i64 - 1).max(0)
            };
            if next < k_lo || next > k_hi {
                break;
            }
            k = next;
            fa = self.along(d, k as f64 * step);
        }
        let (a, b) = bracket?;
        // Linear between the bracket's ends: a pure function of the global step and the samples.
        let (fa, fb) = (self.along(d, a), self.along(d, b));
        let t = a + (b - a) * (-fa / (fb - fa));
        let g = self.sample((d * t - self.origin) / self.voxel_m).1;
        Some((d * t, g.normalize_or(d)))
    }
}

/// A candidate waiting for its surface.
#[derive(Clone, Copy)]
struct Pending {
    dir: DVec3,
    hash: u64,
}

/// The memos of one scatter.
struct Memos {
    ground: GroundMemo,
    surface: FloraSurfaceMemo,
}

/// Radius in metres a candidate of `layer` keeps clear of an accepted plant's exclusion.
pub(crate) fn own_m(layer: Layer) -> f64 {
    match layer {
        Layer::Tree => 0.4,
        Layer::Boulder => 0.8,
        Layer::Shrub => 0.4,
        Layer::Ground => 0.12,
    }
}

/// Largest exclusion radius in metres of an accepted plant of `layer`, its scale rounded up.
pub(crate) fn max_exclusion_m(layer: Layer) -> f64 {
    match layer {
        Layer::Tree => TREE_EXCLUSION_PER_SCALE * (MAX_TREE_SCALE + 0.5 / INSTANCE_SCALE_UNITS),
        Layer::Boulder | Layer::Shrub => MAX_EXCLUSION_M,
        Layer::Ground => 0.0,
    }
}

/// The margin of each active layer's pass around a chunk, metres: a candidate of a later layer
/// anywhere in that layer's widened box is tested against every plant of an earlier layer that
/// could exclude it, and each of those was itself tested against all of its own, so a margin
/// candidate is accepted exactly as the chunk holding it accepts it. Each margin is the largest
/// over the later active layers of their margin plus their reach to this layer's plants; the
/// last active layer needs none.
pub(crate) fn layer_margins_m(active: [bool; 4]) -> [f64; 4] {
    let mut out = [0.0; 4];
    for k in (0..Layer::ALL.len()).rev() {
        if !active[k] {
            continue;
        }
        let excluder = Layer::ALL[k];
        out[k] = Layer::ALL[k + 1..]
            .iter()
            .filter(|l| active[**l as usize])
            .map(|&l| out[l as usize] + max_exclusion_m(excluder) + own_m(l) + MARGIN_SLACK_M)
            .fold(0.0, f64::max);
    }
    out
}

/// One layer's pass over a chunk.
struct LayerPass {
    layer: Layer,
    /// A river's valley may reach the chunk, so candidates ask the river function.
    rivers: bool,
    /// The chunk's box widened by the exclusion margin when a smaller layer follows.
    wide: (DVec3, DVec3),
}

/// Inputs of one chunk's scatter.
pub(crate) struct Scatter<'a> {
    pub(crate) sampler: &'a PlanetSampler,
    pub(crate) flora: &'a Flora,
    /// The chunk with its samples at its level, edits applied.
    pub(crate) chunk: &'a Chunk,
    pub(crate) base_voxel_m: f64,
    pub(crate) edits: &'a [Brush],
    /// Added to every layer's margin: zero in the game; tests widen it to check that the chunk's
    /// instances do not depend on how far around it the scatter looks.
    pub(crate) extra_margin_m: f64,
}

/// Counters of one scatter, for the benchmark.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ScatterStats {
    /// Cells visited over every layer.
    pub candidates: usize,
    /// Candidates whose surface was evaluated.
    pub evaluated: usize,
    /// Instances emitted.
    pub placed: usize,
}

impl Scatter<'_> {
    /// Every instance whose place lies in the chunk's box, by layer, then face and cell order.
    pub(crate) fn run(&self, stats: &mut ScatterStats) -> Vec<Placed> {
        let key = self.chunk.key();
        let params = self.flora.params();
        let level = u32::from(key.level);
        // The far trees (M4.8 V): above the trees' own levels, a level's chunks scatter only the
        // trees the cull keeps at that level's distance.
        let far_keep = self.flora.level_keep(level);
        let active: [bool; 4] = std::array::from_fn(|l| {
            level <= params.max_levels[l] || (l == Layer::Tree as usize && far_keep > 0.0)
        });
        let mut out = Vec::new();
        if !active.iter().any(|&a| a) || params.cover <= 0.0 {
            return out;
        }
        let sampler = self.sampler;
        let rules = Rules::new(sampler, params);
        let lo = key.origin_m(self.base_voxel_m);
        let hi = lo + DVec3::splat(key.extent_m(self.base_voxel_m));
        let (r_lo, r_hi) = radial_range(lo, hi);
        // Below standing water everywhere, or colder than snow everywhere: nothing grows.
        if let Some(level_m) = sampler.water_level_m((lo + hi) * 0.5)
            && r_hi < rules.radius_m + level_m - 1.0
        {
            return out;
        }
        let mut memos = Memos {
            ground: GroundMemo::new(),
            surface: FloraSurfaceMemo::new(),
        };
        if let Some(bounds) = sampler.climate_bounds(lo, hi, &mut memos.ground.climate) {
            let warmest =
                bounds.sea_level_c.1 - rules.lapse_c_per_m * (r_lo - rules.radius_m).max(0.0);
            if warmest < rules.snow_c {
                return out;
            }
        }
        let field = Field {
            samples: self.chunk.samples(),
            origin: lo,
            voxel_m: key.voxel_size_m(self.base_voxel_m),
        };
        // How far the level 0 surface may lie from the chunk level's surface its samples hold:
        // the summed level gaps (D32's estimate) and the detail steps' residual. A candidate
        // whose surface along its ray stands farther than this outside the block is another
        // chunk's; the samples understate radial distances (the slope factor), so the test
        // never drops one of this chunk's.
        let gap: f64 = (1..=key.level).map(|l| sampler.level_gap_m(l)).sum();
        let reach = 2.0 * gap + 0.5;
        let mut margins = layer_margins_m(active);
        for (m, a) in margins.iter_mut().zip(active) {
            if a && *m > 0.0 {
                *m += self.extra_margin_m;
            }
        }
        let margin_m = margins.iter().copied().fold(0.0, f64::max);
        let rivers =
            sampler.flora_rivers_near(lo - DVec3::splat(margin_m), hi + DVec3::splat(margin_m));
        let mut excluders: Vec<Placed> = Vec::new();
        for layer in Layer::ALL {
            if !active[layer as usize] {
                continue;
            }
            let later = Layer::ALL[layer as usize + 1..]
                .iter()
                .any(|l| active[*l as usize]);
            let margin = margins[layer as usize];
            let pass = LayerPass {
                layer,
                rivers,
                wide: (lo - DVec3::splat(margin), hi + DVec3::splat(margin)),
            };
            // Layers that level 0 chunks alone scatter stand on the samples themselves: the
            // drawn surface with its edits.
            let single = params.max_levels[layer as usize] == 0;
            let n = cells(rules.radius_m, params.spacing_m[layer as usize]);
            let layer_seed = derive_seed64(sampler.seed(), STREAM_SCATTER + layer as u64);
            let near_lo = pass.wide.0 - DVec3::splat(reach);
            let near_hi = pass.wide.1 + DVec3::splat(reach);
            let mut batch: Vec<Pending> = Vec::with_capacity(LANES);
            let mut placed: Vec<Placed> = Vec::new();
            let mut last_radius: Option<f64> = None;
            for (face, i_lo, i_hi, j_lo, j_hi) in cell_ranges(pass.wide.0, pass.wide.1, n) {
                for j in j_lo..=j_hi {
                    for i in i_lo..=i_hi {
                        stats.candidates += 1;
                        let (dir, hash) = candidate(layer_seed, n, face, i, j);
                        if nth(hash, 2) >= params.cover * max_density(layer) {
                            continue;
                        }
                        if layer == Layer::Tree
                            && far_keep < 1.0
                            && thin_roll(yaw_of(hash)) >= far_keep
                        {
                            continue;
                        }
                        match field.ray(dir) {
                            Some((t0, t1)) => {
                                let (f0, f1) = (field.along(dir, t0), field.along(dir, t1));
                                if f0 > reach || f1 < -reach {
                                    continue;
                                }
                                if single {
                                    stats.evaluated += 1;
                                    let Some((p, normal)) =
                                        field.crossing(dir, (t0, t1), (f0, f1), last_radius)
                                    else {
                                        continue;
                                    };
                                    last_radius = Some(p.length());
                                    // The level 0 layers (shrubs, ground plants) read
                                    // no ridge value: only the trees' density does.
                                    let surface = FloraSurface {
                                        p,
                                        slope: slope_of(normal, p),
                                        normal,
                                        ridge: 0.0,
                                    };
                                    let c = Pending { dir, hash };
                                    if let Some(p) = self.accept(
                                        &rules,
                                        &pass,
                                        &c,
                                        &surface,
                                        &excluders,
                                        &mut memos.ground,
                                    ) {
                                        placed.push(p);
                                    }
                                    continue;
                                }
                            }
                            None => {
                                // The ray misses the block: a candidate of the margin, which only
                                // keeps the smaller layers away.
                                if single || margin == 0.0 {
                                    continue;
                                }
                                let near = dir
                                    * sampler.flora_level_radius_m(
                                        key.level,
                                        dir,
                                        &mut memos.surface,
                                    );
                                if !inside(near, near_lo, near_hi) {
                                    continue;
                                }
                            }
                        }
                        batch.push(Pending { dir, hash });
                        if batch.len() == LANES {
                            self.flush(
                                &rules,
                                &pass,
                                &mut batch,
                                &excluders,
                                &mut memos,
                                &mut placed,
                                stats,
                            );
                        }
                    }
                }
            }
            self.flush(
                &rules,
                &pass,
                &mut batch,
                &excluders,
                &mut memos,
                &mut placed,
                stats,
            );
            for p in placed {
                if inside(p.p, lo, hi) {
                    out.push(p);
                }
                if later {
                    excluders.push(p);
                }
            }
            excluders.sort_by(|a, b| a.p.x.total_cmp(&b.p.x));
        }
        stats.placed += out.len();
        out
    }

    /// Evaluates the level 0 surface of a batch of candidates directly and keeps those that
    /// grow.
    #[allow(clippy::too_many_arguments)]
    fn flush(
        &self,
        rules: &Rules,
        pass: &LayerPass,
        batch: &mut Vec<Pending>,
        excluders: &[Placed],
        memos: &mut Memos,
        placed: &mut Vec<Placed>,
        stats: &mut ScatterStats,
    ) {
        if batch.is_empty() {
            return;
        }
        let mut dirs = [batch[0].dir; LANES];
        for (l, c) in batch.iter().enumerate() {
            dirs[l] = c.dir;
        }
        let surfaces = self.sampler.flora_surface_lanes(&dirs, &mut memos.surface);
        stats.evaluated += batch.len();
        for (c, s) in batch.iter().zip(surfaces.iter()) {
            if let Some(p) = self.accept(rules, pass, c, s, excluders, &mut memos.ground) {
                placed.push(p);
            }
        }
        batch.clear();
    }

    /// The candidate `c` with its surface `s` if it grows there: the density, the river, the
    /// edits and the larger layers' exclusion (`excluders` sorted by x), within the pass's
    /// widened box.
    fn accept(
        &self,
        rules: &Rules,
        pass: &LayerPass,
        c: &Pending,
        s: &FloraSurface,
        excluders: &[Placed],
        memo: &mut GroundMemo,
    ) -> Option<Placed> {
        let layer = pass.layer;
        if !inside(s.p, pass.wide.0, pass.wide.1) {
            return None;
        }
        let normal = (layer != Layer::Ground).then_some(s.normal);
        let mut site = rules.site(self.sampler, s.p, s.slope, normal, memo);
        site.ridge = s.ridge;
        let roll = nth(c.hash, 2);
        // The stand field (D71) along the candidate's direction: the trees' density, age and
        // species, the shrubs' mantle and the ground plants' shade.
        let mut stand = None;
        let density = match layer {
            Layer::Tree => {
                let s = stand_at(c.dir, &site, rules);
                stand = Some(s);
                f64::from(s.density)
            }
            Layer::Boulder => rules.boulder_density(&site),
            Layer::Shrub => rules.shrub_density(&site, cover_at(c.dir, &site, rules, 0.0).edge),
            Layer::Ground => rules.ground_density(&site, cover_at(c.dir, &site, rules, 0.0).canopy),
        };
        if roll >= density {
            return None;
        }
        let own_m = own_m(layer);
        let from = excluders.partition_point(|e| e.p.x < s.p.x - MAX_EXCLUSION_M - own_m);
        if excluders[from..]
            .iter()
            .take_while(|e| e.p.x <= s.p.x + MAX_EXCLUSION_M + own_m)
            .any(|e| {
                let reach = e.exclusion_m + own_m;
                (e.p - s.p).length_squared() < reach * reach
            })
        {
            return None;
        }
        if self.edits.iter().any(|b| b.signed_distance_m(s.p) < 1.0) {
            return None;
        }
        // The open mud of a marsh stays bare, as the terrain draws it (D74).
        if matches!(layer, Layer::Shrub | Layer::Ground) && site.mud {
            return None;
        }
        // Bare rock and scree of a landmark stay bare (D68).
        if self.sampler.landmark_bare_at(s.p) {
            return None;
        }
        let clearance = if layer == Layer::Tree {
            2.0 * RIVER_CLEARANCE_M
        } else {
            RIVER_CLEARANCE_M
        };
        if pass.rivers
            && let Some(river) = self.sampler.river_at(c.dir)
        {
            // Behind its banks a valley's floor can lie under the river's level and still be dry
            // land: the grass and flowers there keep clear of the channel alone, as the ground's
            // own cover does, so a flood plain is an open meadow, not a bare lawn (D74).
            let above_m = site.altitude_m - river.surface_m;
            let above_m = if layer == Layer::Ground {
                above_m.max(-river.depth_m)
            } else {
                above_m
            };
            if above_m < clearance {
                return None;
            }
            // Beds and bars in the river's own materials stay bare (D57), and a plant on the bank
            // takes the river hook's moisture as the ground under it does (D58).
            if self.sampler.river_bed_at(0, s.p) {
                return None;
            }
            site.moisture = rules.river_moisture(self.sampler, &site, normal, &river, memo);
        }
        let flora = self.flora;
        let variants = flora.params().variants as usize;
        let mut variant = ((nth(c.hash, 4) * variants as f64) as usize).min(variants - 1);
        let (species, kind, scale) = match layer {
            Layer::Tree => {
                if site.ground == Ground::Sand {
                    (Species::Cactus, 0, 0.8 + 0.4 * nth(c.hash, 5))
                } else {
                    let stand = stand.unwrap_or(super::stand::Stand::BARE);
                    let species = [Species::Conifer, Species::Broadleaf, Species::Acacia]
                        [species_of(&stand, nth(c.hash, 3))];
                    let (scale, v) = tree_size(
                        f64::from(stand.age),
                        species,
                        c.hash,
                        variants,
                        flora.params().max_age_scale,
                    );
                    variant = v;
                    // Trees shrink towards the tree line (krummholz).
                    let line = rules.tree_line(&site);
                    (species, 0, scale * (0.45 + 0.55 * line))
                }
            }
            Layer::Boulder => (Species::Boulder, 0, 0.6 + 0.9 * nth(c.hash, 5)),
            Layer::Shrub => (Species::Shrub, 0, 0.75 + 0.5 * nth(c.hash, 5)),
            Layer::Ground => {
                let kind = match site.ground {
                    Ground::Grass(k) => usize::from(k),
                    _ => 0,
                };
                // Flowers in drifts of one colour with a few between them, in mild meadows, where the terrain pass
                // tints the ground with them beyond the plants (D74).
                let place = site.p.to_array();
                if nth(c.hash, 10) >= clump(flora.drift_seed(), place) {
                    return None;
                }
                let drift = drift_noise(flora.drift_seed(), place, DRIFT_CELL_M);
                let meadow = smoothstep(4.0, 9.0, site.temperature_c)
                    * (1.0 - smoothstep(24.0, 28.0, site.temperature_c))
                    * smoothstep(0.3, 0.45, site.moisture)
                    * (1.0 - smoothstep(0.92, 1.0, site.moisture))
                    * f64::from(u8::from(kind != 2));
                if nth(c.hash, 6) < meadow * (0.05 + 0.55 * smoothstep(0.1, 0.45, drift)) {
                    // A few of the next colour mix in where two drifts meet.
                    let hue = drift_noise(!flora.drift_seed(), place, DRIFT_COLOUR_CELL_M)
                        + 0.12 * (nth(c.hash, 9) - 0.5);
                    (
                        Species::Flower,
                        DRIFT_COLOUR_STEPS.iter().filter(|&&s| hue > s).count(),
                        0.8 + 0.4 * nth(c.hash, 5),
                    )
                } else {
                    (Species::Grass, kind, 0.75 + 0.5 * nth(c.hash, 5))
                }
            }
        };
        let model = flora.model_index(species, kind, variant);
        let scale_q = (scale * INSTANCE_SCALE_UNITS).round().clamp(1.0, 255.0) as u8;
        let radius =
            flora.models()[usize::from(model)].radius_m * f64::from(scale_q) / INSTANCE_SCALE_UNITS;
        let exclusion_m = match layer {
            Layer::Tree => TREE_EXCLUSION_PER_SCALE * f64::from(scale_q) / INSTANCE_SCALE_UNITS,
            Layer::Boulder => (0.7 * radius).min(MAX_EXCLUSION_M),
            Layer::Shrub => (0.5 * radius).min(MAX_EXCLUSION_M),
            Layer::Ground => 0.0,
        };
        Some(Placed {
            p: s.p,
            layer,
            model,
            yaw: yaw_of(c.hash),
            scale: scale_q,
            moisture: (site.moisture * f64::from(MAX_INSTANCE_MOISTURE)).round() as u8,
            warmth: warmth_class(site.temperature_c),
            jitter: (nth(c.hash, 8) * 4.0) as u8,
            exclusion_m,
        })
    }
}

/// The yaw of a candidate from its hash stream, in 1/256 of a turn; also its thinning roll's
/// source (`vx_core::flora::thin_roll`), so the far trees are thinned before their surface is
/// evaluated.
fn yaw_of(hash: u64) -> u8 {
    (nth(hash, 7) * 256.0) as u8
}

/// The largest density of a layer at cover 1, for the early out on the candidate's roll.
fn max_density(layer: Layer) -> f64 {
    match layer {
        Layer::Tree => 1.0,
        Layer::Boulder => 0.9,
        Layer::Shrub => MAX_SHRUB_DENSITY,
        Layer::Ground => 0.85,
    }
}

/// Share of the trees of an old stand that grow to the largest individuals (D71).
const LARGE_SHARE: f64 = 0.12;

/// The scale of a tree of `species` in a stand of `age` (0 to 1) and its model variant: the
/// variants are ordered by size, so older stands take the larger ones and a larger scale; in old
/// stands of conifers and broadleaf trees a share grows to `max_age_scale` (D71).
pub(crate) fn tree_size(
    age: f64,
    species: Species,
    hash: u64,
    variants: usize,
    max_age_scale: f64,
) -> (f64, usize) {
    let size = (0.15 + 0.7 * age + 0.4 * (nth(hash, 4) - 0.5)).clamp(0.0, 0.999);
    let variant = ((size * variants as f64) as usize).min(variants - 1);
    let mut scale = (0.6 + 0.4 * age) * (0.88 + 0.24 * nth(hash, 5));
    let large = matches!(species, Species::Conifer | Species::Broadleaf)
        && nth(hash, 9) < LARGE_SHARE * smoothstep(0.6, 0.9, age);
    if large {
        scale *= max_age_scale * (0.9 + 0.1 * nth(hash, 10));
    }
    (scale, variant)
}

/// True when `p` lies in the half open box `lo` to `hi`.
#[inline]
fn inside(p: DVec3, lo: DVec3, hi: DVec3) -> bool {
    p.x >= lo.x && p.y >= lo.y && p.z >= lo.z && p.x < hi.x && p.y < hi.y && p.z < hi.z
}

/// Rise over run of a surface with unit `normal` at body fixed `p`.
fn slope_of(normal: DVec3, p: DVec3) -> f64 {
    let cos = normal.dot(p.normalize());
    if cos > 1.0e-6 {
        (1.0 - cos * cos).max(0.0).sqrt() / cos
    } else {
        f64::MAX
    }
}

/// Smallest and largest distance from the centre over the box.
fn radial_range(lo: DVec3, hi: DVec3) -> (f64, f64) {
    let near = DVec3::ZERO.clamp(lo, hi).length();
    let far = lo.abs().max(hi.abs()).length();
    (near, far)
}

/// Packs placed instances into the chunk local format of `key`.
pub(crate) fn pack(key: ChunkKey, base_voxel_m: f64, placed: &[Placed]) -> Vec<PackedInstance> {
    let origin = key.origin_m(base_voxel_m);
    let unit = key.voxel_size_m(base_voxel_m) / INSTANCE_UNITS_PER_VOXEL;
    placed
        .iter()
        .map(|p| {
            let local = (p.p - origin) / unit;
            let q = |v: f64| v.floor().clamp(0.0, 65535.0) as u16;
            PackedInstance::new(InstanceFields {
                position: [q(local.x), q(local.y), q(local.z)],
                model: p.model,
                yaw: p.yaw,
                scale: p.scale,
                moisture: p.moisture,
                warmth: p.warmth,
                jitter: p.jitter,
            })
        })
        .collect()
}
