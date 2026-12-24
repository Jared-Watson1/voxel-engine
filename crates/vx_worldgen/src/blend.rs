//! Biome and snow line borders blended at mesh time through the vertex material slots (D45).
//!
//! A voxel holds one material, so a border between two biomes is a hard edge in the samples.
//! [`mesh_surface_chunk`] meshes a chunk and then lets [`PlanetSampler::blend_surface_materials`]
//! rewrite the slots of every vertex whose dominant slot holds a biome surface material or snow.
//! Every mesh path (streaming, edit remeshes, transition rebuilds) goes through
//! [`mesh_surface_chunk`], so a dig beside an unedited neighbour never prints a material seam.
//! The voxel material channel and its checksum do not change.
//!
//! Per vertex, a pure function of the vertex's own words and the atlas:
//!
//! - Position: body fixed f64 from the integer position in 1/1024 of a level 0 voxel (the chunk
//!   origin plus the packed units, scaled by the level), times the level 0 voxel size over 1024.
//!   A vertex shared by two chunks (a face, a cube edge, or a transition face's full resolution
//!   vertex and the finer chunk's face vertex, D22 and D26) has the same integer in both, so the
//!   same bits; the scaling is exact for a power of two voxel size.
//! - Climate: [`PlanetSampler::climate_at`] at that position (the per sample arithmetic), the
//!   temperature at the vertex's radial height through the lapse rate. Nothing depends on the
//!   chunk's level.
//! - Decision: the land rule of the sampler without the slope test (the slots say the surface is
//!   not steep): snow under the snow temperature, sand within `beach_height_m` of standing water,
//!   then the biome table (D31, D34). Moderate slopes (gravel, red rock) follow the dominant slot
//!   where it tells (gravel or red rock: moderate, sand: not), else the packed normal against the
//!   radial up. Vertices under standing water are left alone (the sea floor follows the depth).
//! - Border: of the table's thresholds (the snow temperature, the tundra band, 10 and 20 C, the
//!   alpine lift of 3 C, the five moisture splits) the nearest in band units
//!   (`TerrainParams::biome_band_c` for temperature and lift, `biome_band_moisture` for
//!   moisture) whose far side changes the material, if one is nearer than a band. A band of 0
//!   keeps that axis hard.
//! - Share: the vertex's own material has `0.5 + 0.5 d` at `d` bands from the threshold. Rock,
//!   soil, ice, mud, basalt and beach sand are never rewritten, so where the far side is rock (snow
//!   or tundra over flat alpine ground) or beach sand, the ramp lies on the rewritable side only:
//!   the rewritable material has share `d` there and none beyond the threshold, so no step
//!   remains where the untouched slots begin.
//! - Slots (D14): the weight of the slots holding the pair (at most 15) is split between the two
//!   with a dither hashed from the position's bits (world anchored), slot 0 takes the larger
//!   share; the smaller goes to the pair's other slot, else an empty slot, else replaces the
//!   lightest other biome slot, else the vertex is left as meshed. Every other slot keeps its bits.
//!
//! A chunk whose box keeps the climate (atlas cell corners and the radial range) at least a band
//! from every threshold skips the pass; otherwise its vertices evaluate only the thresholds the
//! box can reach, which finds the same borders.

use glam::DVec3;
use vx_core::CHUNK_SIZE;
use vx_core::mesh::{
    FLAG_TRANSITION_FULL_RES, MAX_CANOPY, MAX_GROUND_MOISTURE, MAX_MATERIAL_WEIGHT,
    POSITION_UNITS_PER_VOXEL, decode_octahedral, encode_octahedral,
};
use vx_voxel::{Chunk, ChunkKey, Material, PackedMesh, SampleBlock, mesh_chunk_lod};

use crate::flora::scatter::{Rules as FloraRules, SiteInputs};
use crate::ground::{
    CoverShares, ExposureInput, GroundMemo, GroundSite, quantise_moisture, warmth_class,
};
use crate::planet::{
    ALPINE_MIN_LIFT_C, BOREAL_ABOVE, COOL_BELOW_C, ClimateMemo, CrestGrid, GRASSLAND_ABOVE,
    RiverGrid, SAVANNA_ABOVE, TEMPERATE_ABOVE, TEMPERATE_BELOW_C, TROPICAL_ABOVE, TUNDRA_BAND_C,
    land_biome, land_surface_material,
};
use crate::seed::splitmix64;
use crate::{Biome, PlanetSampler};

/// Cosine between a normal and the radial up over which the ground counts as level (8 degrees).
const LEVEL_NORMAL_UP: f64 = 0.99;

/// The radial up as the high half of a vertex's word 1.
fn level_normal_bits(up: DVec3) -> u32 {
    let [x, y] = encode_octahedral(up.as_vec3());
    u32::from(x as u8) << 16 | u32::from(y as u8) << 24
}

/// Meshes `chunk` with its transition slabs exactly as [`vx_voxel::mesh_chunk_lod`] does, then
/// blends the biome and snow line borders of its vertices (D45). The one mesh call of every
/// planet mesh path.
pub fn mesh_surface_chunk(
    sampler: &PlanetSampler,
    chunk: &Chunk,
    slabs: &[Option<SampleBlock>; 6],
) -> PackedMesh {
    let mut mesh = mesh_chunk_lod(chunk, slabs);
    let key = mesh.key;
    sampler.blend_surface_materials(key, &mut mesh);
    mesh
}

/// Packed position units per voxel as an integer (D14).
const UNITS_PER_VOXEL: i64 = 1024;
const _: () = assert!(POSITION_UNITS_PER_VOXEL == UNITS_PER_VOXEL as f32);

/// Slack on the early out's climate bounds for the rounding of the bilinear weights and the
/// radial distance: orders of magnitude above that rounding, far below any band worth setting.
const BOUND_SLACK_C: f64 = 1.0e-6;
const BOUND_SLACK_MOISTURE: f64 = 1.0e-9;

/// The climate axes the biome table splits on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Axis {
    /// Temperature at the surface, `t < at` below the threshold.
    Temperature,
    /// Cooling by the height above the sea level, `lift < at` below the threshold.
    Lift,
    /// Moisture, `m <= at` below the threshold.
    Moisture,
}

/// The parameters of the blend, read once per mesh.
#[derive(Debug, Clone, Copy)]
struct Rules {
    radius_m: f64,
    snow_c: f64,
    lapse_c_per_m: f64,
    beach_m: f64,
    lake_beach_m: f64,
    /// Sand closer than the beach height and this above standing water is taken as a beach and
    /// never rewritten: the detail amplitude, by which a vertex's radial height can differ from
    /// the grid surface the samples decided the beach on. The same at every level.
    sand_guard_m: f64,
    moderate_slope_sq: f64,
    band_c: f64,
    band_moisture: f64,
    /// The thresholds in a fixed order, so ties go to the same one on every run; the first
    /// `active` are evaluated.
    thresholds: [Threshold; 10],
    active: usize,
}

/// A threshold of the biome table.
#[derive(Debug, Clone, Copy)]
struct Threshold {
    axis: Axis,
    at: f64,
    /// The temperatures (from, up to but excluding) at which crossing the threshold can change
    /// the biome: the band of the table whose split it is. Elsewhere both sides give the same
    /// biome, so skipping it there changes no result.
    window_c: (f64, f64),
}

impl Rules {
    fn new(sampler: &PlanetSampler) -> Self {
        let params = sampler.params();
        let terrain = &params.terrain;
        let snow_c = params.atlas.snow_temperature_c;
        let tundra_c = snow_c + TUNDRA_BAND_C;
        let threshold = |axis, at, window_c| Threshold { axis, at, window_c };
        let any = (f64::MIN, f64::MAX);
        let cool = (tundra_c, COOL_BELOW_C);
        let temperate = (COOL_BELOW_C, TEMPERATE_BELOW_C);
        let warm = (TEMPERATE_BELOW_C, f64::MAX);
        Self {
            radius_m: sampler.radius_m(),
            snow_c,
            lapse_c_per_m: sampler.lapse_c_per_m(),
            beach_m: terrain.beach_height_m,
            lake_beach_m: terrain.lake_beach_height_m,
            sand_guard_m: terrain.detail_amplitude_m,
            moderate_slope_sq: sampler.moderate_slope_sq(),
            band_c: terrain.biome_band_c,
            band_moisture: terrain.biome_band_moisture,
            thresholds: [
                threshold(Axis::Temperature, snow_c, any),
                threshold(Axis::Temperature, tundra_c, any),
                threshold(Axis::Temperature, COOL_BELOW_C, any),
                threshold(Axis::Temperature, TEMPERATE_BELOW_C, any),
                threshold(Axis::Lift, ALPINE_MIN_LIFT_C, (snow_c, tundra_c)),
                threshold(Axis::Moisture, BOREAL_ABOVE, cool),
                threshold(Axis::Moisture, TEMPERATE_ABOVE, temperate),
                threshold(Axis::Moisture, GRASSLAND_ABOVE, temperate),
                threshold(Axis::Moisture, TROPICAL_ABOVE, warm),
                threshold(Axis::Moisture, SAVANNA_ABOVE, warm),
            ],
            active: 10,
        }
    }

    fn band(&self, axis: Axis) -> f64 {
        match axis {
            Axis::Temperature | Axis::Lift => self.band_c,
            Axis::Moisture => self.band_moisture,
        }
    }

    /// Keeps active, in their order, only the thresholds that a site with its temperature, lift
    /// and moisture in the given ranges can lie less than a band from, at a temperature where the
    /// threshold applies: a site in those ranges finds the same border either way. False when
    /// none is left.
    fn retain_in_band(&mut self, ranges: [(f64, f64); 3]) -> bool {
        let (t_lo, t_hi) = ranges[Axis::Temperature as usize];
        let mut kept = 0;
        for k in 0..self.active {
            let th = self.thresholds[k];
            let band = self.band(th.axis);
            let (lo, hi) = ranges[th.axis as usize];
            if band > 0.0
                && hi > th.at - band
                && lo < th.at + band
                && t_hi >= th.window_c.0
                && t_lo < th.window_c.1
            {
                self.thresholds[kept] = th;
                kept += 1;
            }
        }
        self.active = kept;
        kept > 0
    }

    /// The beach height over standing water at `level_m`, the sea's (level 0) or a lake's.
    #[inline(always)]
    fn beach_m(&self, level_m: f64) -> f64 {
        if level_m == 0.0 {
            self.beach_m
        } else {
            self.lake_beach_m
        }
    }

    /// The surface material the sampler's land rule gives at a site (the slope test aside).
    #[inline(always)]
    fn decide(
        &self,
        t_c: f64,
        lift_c: f64,
        moisture: f64,
        beach: bool,
        moderate: &mut impl FnMut() -> bool,
    ) -> Material {
        if t_c < self.snow_c {
            Material::SNOW
        } else if beach {
            Material::SAND
        } else {
            // Only alpine ground changes with the slope, so only it asks for it.
            let biome = land_biome(t_c, lift_c, moisture, self.snow_c);
            let sloped = biome == Biome::Alpine && moderate();
            land_surface_material(biome, sloped)
        }
    }

    /// Whether the blend may rewrite a slot holding `m` at `site`.
    #[inline(always)]
    fn rewritable(&self, m: Material, site: &Site) -> bool {
        if m == Material::SAND {
            site.sand_free
        } else {
            ALWAYS_REWRITABLE.has(m)
        }
    }

    /// The vertex's material and the nearest border within a band, `None` when no threshold
    /// within a band changes the material. `moderate` says whether the slope is moderate; it is
    /// asked only where alpine ground or a desert takes part.
    fn border(&self, site: &Site, moderate: &mut impl FnMut() -> bool) -> Option<Border> {
        let mut own = None;
        let mut best: Option<Border> = None;
        let t_c = site.temperature_c;
        for &Threshold { axis, at, window_c } in &self.thresholds[..self.active] {
            let band = self.band(axis);
            if band <= 0.0 || t_c < window_c.0 || t_c >= window_c.1 {
                continue;
            }
            let value = match axis {
                Axis::Temperature => site.temperature_c,
                Axis::Lift => site.lift_c,
                Axis::Moisture => site.moisture,
            };
            let distance = (value - at).abs();
            if distance >= band {
                continue;
            }
            let d = distance / band;
            if best.is_some_and(|nearest| d >= nearest.d) {
                continue;
            }
            let own = *own.get_or_insert_with(|| {
                self.decide(
                    site.temperature_c,
                    site.lift_c,
                    site.moisture,
                    site.beach,
                    moderate,
                )
            });
            // The nearest value on the far side under the table's comparisons.
            let across = match axis {
                Axis::Temperature | Axis::Lift if value < at => at,
                Axis::Temperature | Axis::Lift => at.next_down(),
                Axis::Moisture if value > at => at,
                Axis::Moisture => at.next_up(),
            };
            let (mut t, mut lift, mut m) = (site.temperature_c, site.lift_c, site.moisture);
            match axis {
                Axis::Temperature => t = across,
                Axis::Lift => lift = across,
                Axis::Moisture => m = across,
            }
            let partner = self.decide(t, lift, m, site.beach, moderate);
            if partner != own {
                best = Some(Border {
                    own,
                    partner,
                    d,
                    axis,
                });
            }
        }
        best
    }

    /// Word 2 of a vertex (D14) after the blend at `site`, `None` to keep it: the vertex is
    /// outside every band, its dominant slot is not a rewritable member of the border's pair,
    /// both sides are untouchable, or no slot is free for the partner. `normal_moderate` says
    /// whether the vertex normal is a moderate slope; it is called at most once, only when the
    /// dominant slot does not tell and alpine ground or a desert takes part. `dither` gives a
    /// value in 0 to 1, asked only when the weights split.
    fn blend_word(
        &self,
        word: u32,
        site: &Site,
        normal_moderate: impl Fn() -> bool,
        dither: impl FnOnce() -> f64,
    ) -> Option<u32> {
        let mut slots = unpack_slots(word);
        let dominant = Material(slots[0].0);
        if slots[0].1 == 0 || !self.rewritable(dominant, site) {
            return None;
        }
        let mut known = match dominant {
            Material::GRAVEL | Material::RED_ROCK => Some(true),
            Material::SAND => Some(false),
            _ => None,
        };
        let mut moderate = || *known.get_or_insert_with(&normal_moderate);
        let Border {
            own, partner, d, ..
        } = self.border(site, &mut moderate)?;
        let (own_free, partner_free) = (self.rewritable(own, site), self.rewritable(partner, site));
        let own_share = match (own_free, partner_free) {
            (true, true) => 0.5 + 0.5 * d,
            (true, false) => d,
            (false, true) => 1.0,
            (false, false) => return None,
        };
        let pair: [bool; 4] = std::array::from_fn(|i| {
            let (m, weight) = (Material(slots[i].0), slots[i].1);
            weight > 0 && (m == own || m == partner) && self.rewritable(m, site)
        });
        if !pair[0] {
            return None;
        }
        let total: u32 = (0..slots.len())
            .filter(|&i| pair[i])
            .map(|i| u32::from(slots[i].1))
            .sum();
        let total = total.min(u32::from(MAX_MATERIAL_WEIGHT));
        // Stochastic rounding: averaged over neighbouring vertices the weights match the share.
        let own_weight = ((f64::from(total) * own_share + dither()).floor() as u32).min(total);
        let partner_weight = total - own_weight;
        let (large, small) = if own_weight >= partner_weight {
            ((own, own_weight), (partner, partner_weight))
        } else {
            ((partner, partner_weight), (own, own_weight))
        };
        let second = (1..slots.len()).find(|&i| pair[i]);
        for (slot, _) in slots.iter_mut().zip(pair).filter(|(_, in_pair)| *in_pair) {
            *slot = (0, 0);
        }
        slots[0] = (large.0.0, large.1 as u8);
        if small.1 > 0 {
            let target = second
                .or_else(|| (1..slots.len()).find(|&i| slots[i].1 == 0))
                .or_else(|| {
                    // The lightest other rewritable slot, the later one on a tie.
                    (1..slots.len())
                        .filter(|&i| self.rewritable(Material(slots[i].0), site))
                        .min_by_key(|&i| (slots[i].1, usize::MAX - i))
                })?;
            slots[target] = (small.0.0, small.1 as u8);
        }
        Some(pack_slots(&slots))
    }
}

/// The nearest material border of a site.
#[derive(Debug, Clone, Copy)]
struct Border {
    /// The material on the site's side.
    own: Material,
    /// The material across the threshold.
    partner: Material,
    /// Distance from the threshold in bands, 0 to 1.
    d: f64,
    /// The axis of the threshold, read by the ecotone diagnostic.
    #[allow(dead_code)]
    axis: Axis,
}

/// What the decision reads at a vertex.
#[derive(Debug, Clone, Copy)]
struct Site {
    /// Temperature at the vertex's height, degrees Celsius.
    temperature_c: f64,
    /// Cooling by the vertex's height above the sea level, degrees Celsius.
    lift_c: f64,
    moisture: f64,
    /// Within `beach_height_m` above standing water: sand unless snow.
    beach: bool,
    /// No standing water within the sand guard height below the vertex: sand there is desert.
    sand_free: bool,
}

/// A set of material ids as a bit mask.
#[derive(Debug, Clone, Copy)]
struct MaterialSet(u16);

impl MaterialSet {
    const fn of(materials: &[Material]) -> Self {
        let mut bits = 0u16;
        let mut i = 0;
        while i < materials.len() {
            bits |= 1 << materials[i].0;
            i += 1;
        }
        Self(bits)
    }

    #[inline(always)]
    fn has(self, m: Material) -> bool {
        m.0 <= Material::MAX_ID && self.0 & (1 << m.0) != 0
    }
}

/// Biome surface materials and snow (D34), which the blend may always rewrite.
const ALWAYS_REWRITABLE: MaterialSet = MaterialSet::of(&[
    Material::GRASS,
    Material::DRY_GRASS,
    Material::TUNDRA,
    Material::SNOW,
    Material::GRAVEL,
    Material::RED_ROCK,
]);

/// Dominant materials whose weight can turn to soil, rock, gravel or mud (D58): the biome ground,
/// desert sand (M4.8; beach sand is kept by the site's sand guard) and the moderate slope
/// materials.
const COVER_BASE: MaterialSet = MaterialSet::of(&[
    Material::GRASS,
    Material::DRY_GRASS,
    Material::TUNDRA,
    Material::SAND,
    Material::GRAVEL,
    Material::RED_ROCK,
]);

/// Materials a river's bed and bars take (D57); a vertex holding one where its level's river code
/// gives a bed keeps them: no border rewrite, cover or marsh.
const RIVER_BED: MaterialSet = MaterialSet::of(&[
    Material::ROCK,
    Material::GRAVEL,
    Material::SAND,
    Material::MUD,
]);

/// Materials whose presence in any slot keeps the cover off a vertex: snow and ice (the snow line,
/// frozen water); sand does where standing water lies within the sand guard below (beaches).
/// Smallest cover share a vertex takes (three of the fifteen weight units).
const COVER_MIN_SHARE: f64 = 0.2;
/// Most cover materials a vertex takes besides its base.
const COVER_MAX_PARTS: usize = 1;

const COVER_EXCLUDED: MaterialSet = MaterialSet::of(&[Material::SNOW, Material::ICE]);

/// Word 2 after the cover `shares` take their parts of the dominant slot's weight, rounded
/// stochastically with the world anchored `dither` (cumulative, so the parts never exceed the
/// weight), into a slot already holding the material or an empty one; a part with no slot stays
/// with the dominant material. The slots are then ordered by weight, the dominant first.
fn apply_cover(word: u32, shares: &CoverShares, dither: f64) -> u32 {
    let mut slots = unpack_slots(word);
    let base = slots[0].1;
    // Desert rock is the warm red rock (D34); the terrain pass colours both from the planet's
    // rock column (M4.8).
    let rock = if Material(slots[0].0) == Material::SAND {
        Material::RED_ROCK
    } else {
        Material::ROCK
    };
    let mut parts = [
        (rock, shares.rock),
        (Material::SOIL, shares.soil),
        (Material::GRAVEL, shares.gravel),
        (Material::MUD, shares.mud),
    ];
    // The terrain pass samples every material a triangle's vertices carry, so a trace share
    // costs as much as a full one: shares under COVER_MIN_SHARE go back to the base and at most
    // COVER_MAX_PARTS materials are taken (M4.8, the terrain pass budget).
    let mut order = [0usize, 1, 2, 3];
    order.sort_by(|&a, &b| parts[b].1.total_cmp(&parts[a].1));
    for (rank, &i) in order.iter().enumerate() {
        if rank >= COVER_MAX_PARTS || parts[i].1 < COVER_MIN_SHARE {
            parts[i].1 = 0.0;
        }
    }
    let (mut cumulative, mut taken) = (0.0, 0u32);
    for (material, share) in parts {
        cumulative += share;
        let upto = ((f64::from(base) * cumulative + dither).floor() as u32).min(u32::from(base));
        let part = upto - taken;
        if part == 0 {
            continue;
        }
        let target = (1..4)
            .find(|&i| Material(slots[i].0) == material && slots[i].1 > 0)
            .or_else(|| (1..4).find(|&i| slots[i].1 == 0));
        if let Some(i) = target {
            slots[i] = (material.0, (u32::from(slots[i].1) + part).min(15) as u8);
            slots[0].1 -= part as u8;
            taken = upto;
        }
    }
    // Stable, so equal weights keep their order.
    slots.sort_by_key(|s| std::cmp::Reverse(s.1));
    for slot in &mut slots {
        if slot.1 == 0 {
            *slot = (0, 0);
        }
    }
    pack_slots(&slots)
}

/// Dominant materials worth a closer look: the rewritable ones and sand.
const CANDIDATES: MaterialSet = MaterialSet(ALWAYS_REWRITABLE.0 | (1 << Material::SAND.0));

fn unpack_slots(word: u32) -> [(u8, u8); 4] {
    std::array::from_fn(|i| {
        (
            ((word >> (4 * i)) & 0xF) as u8,
            ((word >> (16 + 4 * i)) & 0xF) as u8,
        )
    })
}

fn pack_slots(slots: &[(u8, u8); 4]) -> u32 {
    slots
        .iter()
        .enumerate()
        .fold(0u32, |w, (i, &(id, weight))| {
            w | (u32::from(id & 0xF) << (4 * i)) | (u32::from(weight & 0xF) << (16 + 4 * i))
        })
}

/// A value in 0 to 1 from the bits of a world position (world anchored, D45).
#[inline(always)]
fn dither(p: DVec3) -> f64 {
    let h = splitmix64(p.x.to_bits() ^ splitmix64(p.y.to_bits() ^ splitmix64(p.z.to_bits())));
    (h >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// Counters of one blend pass, for the tests.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct BlendStats {
    /// The chunk's climate bounds kept every vertex out of every band.
    early_out: bool,
    /// Vertices whose dominant slot made them worth evaluating.
    evaluated: usize,
    /// Vertices whose material word changed.
    changed: usize,
    /// Vertices inside a river's valley, which took a river sample (D58).
    river_samples: usize,
    /// Vertices whose cover read the height grid's slope and convexity (D58, D63).
    crest_reads: usize,
}

impl PlanetSampler {
    /// Rewrites the material slots of the vertices of `mesh` (the mesh of `key`) that lie within
    /// a band of a biome or snow line border, as the module documentation describes; vertices
    /// outside every band keep their bits. A pure function of each vertex's words, its position
    /// and the atlas, so the result depends neither on the order nor on the thread.
    pub fn blend_surface_materials(&self, key: ChunkKey, mesh: &mut PackedMesh) {
        profiling::scope!("PlanetSampler::blend_surface_materials");
        self.blend(key, mesh, true);
    }

    fn blend(&self, key: ChunkKey, mesh: &mut PackedMesh, early_out: bool) -> BlendStats {
        debug_assert_eq!(key, mesh.key, "the mesh of another key");
        let mut stats = BlendStats::default();
        if mesh.vertices.is_empty() {
            return stats;
        }
        let mut rules = Rules::new(self);
        let flora = FloraRules::new(self, &self.params().flora);
        let mut memo = GroundMemo::new();
        // The biome borders are skipped for a chunk whose climate keeps every vertex out of every
        // band; the ground tint and cover (D58) still run on every vertex.
        let skip_borders = (rules.band_c <= 0.0 && rules.band_moisture <= 0.0)
            || (early_out && !self.keep_chunk_thresholds(key, &mut rules, &mut memo.climate));
        stats.early_out = skip_borders;
        // A full resolution transition vertex is the face vertex of the finer chunk across that
        // face (D22, D26), so it takes the finer level's exposure and river inputs: both chunks
        // then pack it alike (rule 6). Index 0 is the chunk's own level, 1 the finer one.
        let fine_level = key.level.saturating_sub(1);
        let crest_levels = [key.level, fine_level].map(|l| self.crest_level(l));
        let river_levels = [key.level, fine_level].map(PlanetSampler::river_grid_level);
        let levels = [key.level, fine_level];
        let spacings_m = levels.map(|l| self.base_voxel_size_m() * f64::from(1u32 << l));
        let mut crest_grids: [Option<CrestGrid>; 2] = [None, None];
        let mut river_grids: [Option<RiverGrid>; 2] = [None, None];
        let unit_m = self.base_voxel_size_m() / UNITS_PER_VOXEL as f64;
        let scale = 1i64 << key.level;
        let chunk_units = UNITS_PER_VOXEL * CHUNK_SIZE as i64;
        let origin = [key.x, key.y, key.z].map(|c| i64::from(c) * chunk_units);
        // Only a chunk a river's valley may reach asks for river bed codes.
        let extent_m = (chunk_units * scale) as f64 * unit_m;
        let corner = DVec3::new(f64::from(key.x), f64::from(key.y), f64::from(key.z)) * extent_m;
        let near_rivers = self.flora_rivers_near(corner, corner + DVec3::splat(extent_m));
        for v in &mut mesh.vertices {
            let [w0, w1, w2, _] = v.words;
            let local = [w0 & 0xFFFF, w0 >> 16, w1 & 0xFFFF];
            let coordinate = |a: usize| ((origin[a] + i64::from(local[a])) * scale) as f64 * unit_m;
            let p = DVec3::new(coordinate(0), coordinate(1), coordinate(2));
            let r = (p.x * p.x + p.y * p.y + p.z * p.z).sqrt();
            if r <= 0.0 {
                continue;
            }
            let point = self.atlas_point_at(p);
            let climate = self.climate_of(&point, &mut memo.climate);
            let altitude_m = r - rules.radius_m;
            let water = climate.water_m();
            if water.is_some_and(|level| altitude_m < level) {
                // Under standing water: saturated, so the shore's grass is not dried by the
                // interpolation towards a zero.
                *v = v.with_ground_tint(MAX_GROUND_MOISTURE, 1);
                continue;
            }
            let lift_c = rules.lapse_c_per_m * altitude_m.max(0.0);
            let temperature_c = climate.sea_level_c() - lift_c;
            let site = Site {
                temperature_c,
                lift_c,
                moisture: climate.moisture(),
                beach: water.is_some_and(|level| altitude_m < level + rules.beach_m(level)),
                sand_free: water.is_none_or(|level| {
                    altitude_m >= level + rules.beach_m(level) + rules.sand_guard_m
                }),
            };
            let normal = decode_octahedral([(w1 >> 16) as u8 as i8, (w1 >> 24) as u8 as i8]);
            let normal_up =
                (f64::from(normal.x) * p.x + f64::from(normal.y) * p.y + f64::from(normal.z) * p.z)
                    / r;
            let normal_moderate = || {
                let c_sq = normal_up * normal_up;
                normal_up <= 0.0 || 1.0 - c_sq > rules.moderate_slope_sq * c_sq
            };
            let fine = usize::from(v.flags() & FLAG_TRANSITION_FULL_RES != 0);
            let on_bed = near_rivers
                && unpack_slots(w2)
                    .iter()
                    .any(|&(m, w)| w > 0 && RIVER_BED.has(Material(m)))
                && self.river_bed_at(levels[fine], p);
            // Ice and salt keep their material: no border of the climate runs over them.
            let lake_floor = self
                .lake_floor_material(&climate, p, altitude_m, spacings_m[fine] / 16.0)
                .is_some();
            let mut word = w2;
            if !skip_borders
                && !lake_floor
                && !on_bed
                && CANDIDATES.has(Material((w2 & 0xF) as u8))
                && (w2 >> 16) & 0xF != 0
            {
                stats.evaluated += 1;
                if let Some(blended) = rules.blend_word(w2, &site, normal_moderate, || dither(p))
                    && blended != w2
                {
                    word = blended;
                }
            }
            // The surface of ice and salt is level, but the quantised distances ripple the normals
            // of nearly level ground, which shows on so smooth a surface; an edited one keeps its.
            if lake_floor && normal_up > LEVEL_NORMAL_UP {
                v.words[1] = (w1 & 0xFFFF) | level_normal_bits(p / r);
            }
            // The river function interpolated from a coarser node grid: a few dozen river
            // samples a chunk, most of them skipped by the valley box test, none at the coarse
            // levels.
            let river = river_levels[fine].and_then(|level| {
                self.river_near(
                    river_grids[fine].get_or_insert_with(|| self.river_grid(level)),
                    p,
                )
            });
            stats.river_samples += usize::from(river.is_some());
            let normal = normal.as_dvec3();
            let ground = self.ground_site(
                &point,
                site.moisture,
                p,
                r,
                Some(normal),
                river.as_ref(),
                &mut memo,
            );
            let mut moisture = ground.moisture;
            let dominant = Material((word & 0xF) as u8);
            let frozen_or_sandy = unpack_slots(word).iter().any(|&(m, w)| {
                w > 0
                    && (COVER_EXCLUDED.has(Material(m))
                        || (Material(m) == Material::SAND && !site.sand_free))
            });
            if COVER_BASE.has(dominant)
                && !on_bed
                && !lake_floor
                && (word >> 16) & 0xF != 0
                && !site.beach
                && !frozen_or_sandy
                && temperature_c >= rules.snow_c + rules.band_c
            {
                let grid =
                    crest_grids[fine].get_or_insert_with(|| self.crest_grid(crest_levels[fine]));
                let shares = self.vertex_cover(grid, &ground, normal_up, p, &mut stats.crest_reads);
                if shares.total() > 0.0 {
                    word = apply_cover(word, &shares, dither(p));
                    moisture = Self::marsh_moisture(moisture, shares.mud);
                }
            }
            if word != w2 {
                v.words[2] = word;
                stats.changed += 1;
            }
            // The far canopy (D59): the tree cover the scatter accepts against, for the terrain
            // pass to draw beyond the trees' range, band limited by the vertex spacing of the
            // level the vertex belongs to (a transition vertex the finer one's, rule 6).
            let slope = if normal_up > 1.0e-6 {
                (1.0 - normal_up * normal_up).max(0.0).sqrt() / normal_up
            } else {
                f64::MAX
            };
            // Bare rock of a landmark grows no canopy (D68).
            let canopy = if self.landmark_bare_at(p) {
                0.0
            } else {
                flora.canopy(
                    &flora.site_from(SiteInputs {
                        p,
                        slope,
                        altitude_m,
                        temperature_c,
                        lift_c,
                        climate_moisture: site.moisture,
                        moisture,
                        water_m: water,
                        lake_floor,
                    }),
                    spacings_m[fine],
                )
            };
            *v = v
                .with_ground_tint(quantise_moisture(moisture), warmth_class(temperature_c))
                .with_canopy((canopy * f64::from(MAX_CANOPY)).round() as u8);
        }
        stats
    }

    /// The cover shares of a ground vertex at body fixed `p` reading the height grid `grid`
    /// (D58 amended in M4.8): the vertex's level enters only through the grid, which is the same
    /// for every level up to the crest level, so a point's cover does not change with its
    /// chunk's level there. Counts the grid reads in `reads`.
    pub(crate) fn vertex_cover(
        &self,
        grid: &mut CrestGrid,
        ground: &GroundSite,
        normal_up: f64,
        p: DVec3,
        reads: &mut usize,
    ) -> CoverShares {
        self.cover_shares(
            ground,
            normal_up,
            || {
                *reads += 1;
                let crest = self.crest_at(grid, p);
                ExposureInput {
                    slope: crest.slope,
                    convexity: crest.convexity,
                    ridge: crest.ridge,
                }
            },
            || self.exposure_noise(p),
            || self.marsh_noise(p),
        )
    }

    /// The decision's inputs at body fixed `p`, `r` from the centre: the climate there and the
    /// temperature at that radial height. `None` at the centre and under standing water.
    #[cfg(test)]
    fn site(&self, rules: &Rules, p: DVec3, r: f64, memo: &mut ClimateMemo) -> Option<Site> {
        if r <= 0.0 {
            return None;
        }
        let altitude_m = r - rules.radius_m;
        let climate = self.climate_at(p, memo);
        let water = climate.water_m();
        if water.is_some_and(|level| altitude_m < level) {
            return None;
        }
        let lift_c = rules.lapse_c_per_m * altitude_m.max(0.0);
        Some(Site {
            temperature_c: climate.sea_level_c() - lift_c,
            lift_c,
            moisture: climate.moisture(),
            beach: water.is_some_and(|level| altitude_m < level + rules.beach_m(level)),
            sand_free: water.is_none_or(|level| {
                altitude_m >= level + rules.beach_m(level) + rules.sand_guard_m
            }),
        })
    }

    /// Keeps active only the thresholds some position in the chunk's box can lie within a band
    /// of (the box's climate bounds, the temperature lowered by the lapse rate over the box's
    /// radial range, widened by the slack for rounding); false when none is left and the pass
    /// can be skipped. Without bounds every threshold stays.
    fn keep_chunk_thresholds(
        &self,
        key: ChunkKey,
        rules: &mut Rules,
        memo: &mut ClimateMemo,
    ) -> bool {
        let (lo, hi) = key.bounds_m(self.base_voxel_size_m());
        let Some(b) = self.climate_bounds(lo, hi, memo) else {
            return true;
        };
        let lift = |r: f64| rules.lapse_c_per_m * (r - rules.radius_m).max(0.0);
        let (lift_lo, lift_hi) = (lift(b.radius_m.0), lift(b.radius_m.1));
        let c = BOUND_SLACK_C;
        let m = BOUND_SLACK_MOISTURE;
        rules.retain_in_band([
            (b.sea_level_c.0 - lift_hi - c, b.sea_level_c.1 - lift_lo + c),
            (lift_lo - c, lift_hi + c),
            (b.moisture.0 - m, b.moisture.1 + m),
        ])
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::{Arc, OnceLock};

    use vx_core::{AtlasParams, PackedVertex, PlanetParams, TerrainParams, WorldConfig, WorldPos};
    use vx_voxel::{Brush, BrushOp, BrushShape, Face, mesh_chunk, transition_slab};

    use super::*;
    use crate::atlas::{FaceGrids, River, RiverPoint};
    use crate::planet::FILL_CLIMATE_SIDE;
    use crate::{PlanetAtlas, RiverSample};

    const SEED: u64 = 1;
    const BASE_VOXEL_M: f64 = 1.0;

    /// The design defaults with a 64 cell placeholder atlas (as the sampler tests) and the given
    /// bands.
    /// Parameters with the soil, rock, gravel and mud cover (D58) off, so the D45 tests see the
    /// biome blend alone; [`cover`] has it on.
    fn params(band_c: f64, band_moisture: f64) -> PlanetParams {
        let mut p = cover_params(band_c, band_moisture);
        p.terrain.patch_share = 0.0;
        p.terrain.marsh_hand_m = 0.0;
        p
    }

    fn cover_params(band_c: f64, band_moisture: f64) -> PlanetParams {
        PlanetParams {
            atlas: AtlasParams {
                cells_per_face: 64,
                ..AtlasParams::default()
            },
            terrain: TerrainParams {
                biome_band_c: band_c,
                biome_band_moisture: band_moisture,
                // The 64 cell test atlas has few slopes over the default moderate slope; the
                // exposure's start slope and full convexity keep about their default shares of
                // the rock slope.
                rock_slope: 0.12,
                exposure_slope_from: 0.04,
                exposure_convexity_full: 0.016,
                ..TerrainParams::default()
            },
            ..PlanetParams::default()
        }
    }

    /// HAND of every node of [`dry_atlas`], metres: the riparian wetness there is under 0.003.
    const DRY_HAND_M: f32 = 150.0;

    /// The placeholder atlas with its HAND raised to [`DRY_HAND_M`] everywhere. The placeholder
    /// has no hydrology, so its HAND is 0 and every point would be riparian wet (moisture at
    /// least 0.85, where the cover has closed); here the moisture follows the climate.
    fn dry_atlas(p: &PlanetParams) -> PlanetAtlas {
        let mut atlas = PlanetAtlas::placeholder(SEED, p);
        atlas.hydro.hand = FaceGrids::new(atlas.cells_per_face(), DRY_HAND_M);
        atlas
    }

    fn cover_sampler(p: &PlanetParams) -> PlanetSampler {
        PlanetSampler::new(SEED, p, BASE_VOXEL_M, Arc::new(dry_atlas(p)))
    }

    /// The default cover on slopes that are common on the test planet, over the dry atlas.
    fn cover() -> &'static PlanetSampler {
        static S: OnceLock<PlanetSampler> = OnceLock::new();
        S.get_or_init(|| {
            let t = TerrainParams::default();
            cover_sampler(&cover_params(t.biome_band_c, t.biome_band_moisture))
        })
    }

    fn new_sampler(band_c: f64, band_moisture: f64) -> PlanetSampler {
        let p = params(band_c, band_moisture);
        PlanetSampler::new(
            SEED,
            &p,
            BASE_VOXEL_M,
            Arc::new(PlanetAtlas::placeholder(SEED, &p)),
        )
    }

    /// The default bands.
    fn sampler() -> &'static PlanetSampler {
        static S: OnceLock<PlanetSampler> = OnceLock::new();
        S.get_or_init(|| {
            let t = TerrainParams::default();
            new_sampler(t.biome_band_c, t.biome_band_moisture)
        })
    }

    /// The widest bands of the ranges: nearly every land vertex blends, so the seam tests see
    /// rewritten words everywhere rather than on a rare natural border.
    fn wide() -> &'static PlanetSampler {
        static S: OnceLock<PlanetSampler> = OnceLock::new();
        S.get_or_init(|| {
            new_sampler(
                *TerrainParams::BIOME_BAND_RANGE_C.end(),
                *TerrainParams::BIOME_BAND_MOISTURE_RANGE.end(),
            )
        })
    }

    fn config() -> WorldConfig {
        WorldConfig {
            voxel_size_m: BASE_VOXEL_M,
            ..WorldConfig::default()
        }
    }

    /// A uniformly spread unit direction from a hash.
    fn direction(hash: u64) -> DVec3 {
        let a = splitmix64(hash);
        let b = splitmix64(a);
        let c = splitmix64(b);
        let unit = |h: u64| (h >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
        let v = DVec3::new(unit(a), unit(b), unit(c));
        if v.length_squared() < 1e-6 {
            DVec3::Y
        } else {
            v.normalize()
        }
    }

    /// Directions over land well above the sea, from the hashes `from..`.
    fn land_directions(s: &PlanetSampler, from: u64, count: usize) -> Vec<DVec3> {
        (from..)
            .map(direction)
            .filter(|&d| s.atlas().elevation_m(d) > 150.0)
            .take(count)
            .collect()
    }

    /// A direction on the +X+Y cube edge over land.
    fn cube_edge_land(s: &PlanetSampler) -> DVec3 {
        (0..200)
            .map(|k| DVec3::new(1.0, 1.0, -0.95 + 0.01 * f64::from(k)).normalize())
            .find(|&d| s.atlas().elevation_m(d) > 150.0)
            .expect("land somewhere along the cube edge")
    }

    fn surface_key(s: &PlanetSampler, dir: DVec3, level: u8) -> ChunkKey {
        let p = dir * (s.radius_m() + s.grid_height_m(level, dir));
        ChunkKey::containing_at(WorldPos::body_fixed(p), level, &config())
    }

    /// A chunk meshed as the game meshes it (every slab, the edits applied to the chunk and to
    /// the slabs), with the mesh before the blend and the count of its regular vertices.
    struct Meshed {
        key: ChunkKey,
        mesh: PackedMesh,
        unblended: PackedMesh,
        regular: usize,
    }

    impl Meshed {
        fn new(s: &PlanetSampler, key: ChunkKey, edits: &[Brush]) -> Self {
            let mut chunk = Chunk::new(key, BASE_VOXEL_M);
            s.fill_chunk(&mut chunk);
            for brush in edits {
                brush.apply(&mut chunk);
            }
            let slabs = Face::ALL.map(|face| {
                let mut slab = transition_slab(key, face, BASE_VOXEL_M)?;
                s.fill_block(&mut slab);
                for brush in edits {
                    brush.apply_block(&mut slab);
                }
                Some(slab)
            });
            Self {
                key,
                mesh: mesh_surface_chunk(s, &chunk, &slabs),
                unblended: mesh_chunk_lod(&chunk, &slabs),
                regular: mesh_chunk(&chunk).vertices.len(),
            }
        }

        fn changed(&self) -> usize {
            self.mesh
                .vertices
                .iter()
                .zip(&self.unblended.vertices)
                .filter(|(a, b)| a.words[2] != b.words[2])
                .count()
        }
    }

    /// World position bits of a vertex, computed independently of the blend's integer path: the
    /// chunk origin plus the unpacked position, times the level's voxel size (exact at a power of
    /// two voxel size, as in `vx_voxel`'s seam tests).
    fn world_bits(key: ChunkKey, v: PackedVertex) -> [u64; 3] {
        let local = v.unpack().position_voxels.as_dvec3();
        let origin = (key.as_ivec3() * CHUNK_SIZE as i32).as_dvec3();
        ((origin + local) * key.voxel_size_m(BASE_VOXEL_M))
            .to_array()
            .map(f64::to_bits)
    }

    fn from_bits(bits: &[u64; 3]) -> DVec3 {
        DVec3::from_array(bits.map(f64::from_bits))
    }

    /// The normal bits and material word of the vertices of `m` on the plane of `face`, by world
    /// position bits: the regular vertices, or the flagged full resolution transition vertices.
    fn face_words(m: &Meshed, face: Face, flagged: bool) -> BTreeMap<[u64; 3], (u32, u32)> {
        let axis = face.axis();
        let plane = if face.is_high() {
            CHUNK_SIZE as f32
        } else {
            0.0
        };
        let mut out = BTreeMap::new();
        for (i, v) in m.mesh.vertices.iter().enumerate() {
            let is_flagged = v.flags() & FLAG_TRANSITION_FULL_RES != 0;
            if is_flagged != flagged || (!flagged && i >= m.regular) {
                continue;
            }
            if v.unpack().position_voxels[axis] != plane {
                continue;
            }
            // The normal, then the canopy and the ground tint (word 3 bits 20 to 31).
            let value = ((v.words[1] >> 16) | ((v.words[3] >> 20) << 16), v.words[2]);
            if let Some(old) = out.insert(world_bits(m.key, *v), value) {
                assert_eq!(old, value, "two vertices of {:?} at one position", m.key);
            }
        }
        out
    }

    /// Asserts that `a` and `b`, same level neighbours across `face` of `a`, hold the same
    /// regular vertices on the shared face with the same normal and material words; returns the
    /// shared positions.
    fn assert_same_level_face(a: &Meshed, b: &Meshed, face: Face) -> Vec<DVec3> {
        let wa = face_words(a, face, false);
        let wb = face_words(b, face.opposite(), false);
        assert_eq!(
            wa.keys().collect::<Vec<_>>(),
            wb.keys().collect::<Vec<_>>(),
            "{:?} and {:?} hold different vertices on their face",
            a.key,
            b.key
        );
        for (k, va) in &wa {
            assert_eq!(
                *va,
                wb[k],
                "{:?} {face:?} at {}: words differ from {:?}",
                a.key,
                from_bits(k),
                b.key
            );
        }
        wa.keys().map(from_bits).collect()
    }

    /// Asserts that every full resolution transition vertex of `coarse` on `face` equals the face
    /// vertex of one of `fine` (the finer chunks across that face) at the same position, normal
    /// and material words included; returns the matched positions.
    fn assert_transition_face(coarse: &Meshed, fine: &[Meshed], face: Face) -> Vec<DVec3> {
        let wc = face_words(coarse, face, true);
        let mut wf = BTreeMap::new();
        for f in fine {
            for (k, v) in face_words(f, face.opposite(), false) {
                if let Some(old) = wf.insert(k, v) {
                    assert_eq!(old, v, "two fine chunks disagree at {}", from_bits(&k));
                }
            }
        }
        for (k, vc) in &wc {
            let vf = wf.get(k).unwrap_or_else(|| {
                panic!(
                    "{:?} {face:?}: no fine vertex at {}",
                    coarse.key,
                    from_bits(k)
                )
            });
            assert_eq!(
                vc,
                vf,
                "{:?} {face:?} at {}: transition words differ from the fine face",
                coarse.key,
                from_bits(k)
            );
        }
        wc.keys().map(from_bits).collect()
    }

    /// The level `level - 1` chunks across `face` of `key`.
    fn finer_across(key: ChunkKey, face: Face) -> Vec<ChunkKey> {
        let bit = 1usize << face.axis();
        let want = if face.is_high() { 0 } else { bit };
        key.neighbour(face)
            .children()
            .expect("a level 1 key or above")
            .into_iter()
            .enumerate()
            .filter(|(i, _)| i & bit == want)
            .map(|(_, k)| k)
            .collect()
    }

    /// FNV-1a over every word and index of a mesh.
    fn mesh_checksum(mesh: &PackedMesh) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut eat = |w: u32| {
            for b in w.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        for v in &mesh.vertices {
            v.words.iter().copied().for_each(&mut eat);
        }
        mesh.indices.iter().copied().for_each(&mut eat);
        mesh.transition_index_counts
            .iter()
            .copied()
            .for_each(&mut eat);
        eat(mesh.regular_index_count);
        h
    }

    /// Level 0 surface chunks of the default sampler: the first whose blend changes vertices (a
    /// border chunk) and the first with candidate vertices that keeps them all (a plain chunk),
    /// over a fixed sequence of directions.
    fn border_and_plain_keys() -> (ChunkKey, ChunkKey) {
        static KEYS: OnceLock<(ChunkKey, ChunkKey)> = OnceLock::new();
        *KEYS.get_or_init(|| {
            let s = sampler();
            let rules = Rules::new(s);
            let mut memo = ClimateMemo::new(FILL_CLIMATE_SIDE);
            let mut border = None;
            let mut plain = None;
            for dir in land_directions(s, 40_000, 4000) {
                let p = dir * (s.radius_m() + s.grid_height_m(0, dir));
                let Some(site) = s.site(&rules, p, p.length(), &mut memo) else {
                    continue;
                };
                let near = rules.border(&site, &mut || false).is_some();
                if (near && border.is_some()) || (!near && plain.is_some()) {
                    continue;
                }
                let key = surface_key(s, dir, 0);
                let m = Meshed::new(s, key, &[]);
                if m.changed() > 0 && border.is_none() {
                    border = Some(key);
                } else if m.changed() == 0 && !near && plain.is_none() {
                    let evaluated = m
                        .unblended
                        .vertices
                        .iter()
                        .any(|v| CANDIDATES.has(Material((v.words[2] & 0xF) as u8)));
                    if evaluated {
                        plain = Some(key);
                    }
                }
                if let (Some(b), Some(p)) = (border, plain) {
                    return (b, p);
                }
            }
            panic!("no border and plain chunk found: {border:?} {plain:?}");
        })
    }

    #[test]
    fn shared_words_agree_on_faces_cube_edges_and_transitions() {
        let s = wide();
        let mut dirs: Vec<(&str, DVec3)> = land_directions(s, 11, 2)
            .into_iter()
            .map(|d| ("land", d))
            .collect();
        dirs.push(("cube edge", cube_edge_land(s)));
        let changed = shared_words_agree(s, dirs);
        assert!(changed > 1000, "the blend rewrote only {changed} vertices");
    }

    /// The seams at the narrow end of the temperature band (rule 11): at 0.5 C, around land
    /// within 0.2 C of a temperature threshold, where the narrow band still rewrites vertices,
    /// and around the cube edge.
    #[test]
    fn shared_words_agree_at_a_narrow_temperature_band() {
        let s = new_sampler(0.5, TerrainParams::default().biome_band_moisture);
        let mut dirs: Vec<(&str, DVec3)> = temperature_border_directions(&s, 11, 0.2, 2)
            .into_iter()
            .map(|d| ("temperature border", d))
            .collect();
        dirs.push(("cube edge", cube_edge_land(&s)));
        let changed = shared_words_agree(&s, dirs);
        println!("a 0.5 C band rewrote {changed} vertices");
        assert!(changed > 100, "the blend rewrote only {changed} vertices");
    }

    /// Land directions whose surface temperature lies within `within_c` of a temperature
    /// threshold of the biome table, from the hashes `from..`.
    fn temperature_border_directions(
        s: &PlanetSampler,
        from: u64,
        within_c: f64,
        count: usize,
    ) -> Vec<DVec3> {
        let snow_c = s.params().atlas.snow_temperature_c;
        let thresholds = [
            snow_c,
            snow_c + TUNDRA_BAND_C,
            COOL_BELOW_C,
            TEMPERATE_BELOW_C,
        ];
        (from..)
            .map(direction)
            .filter(|&d| {
                let h = s.atlas().elevation_m(d);
                if h <= 150.0 {
                    return false;
                }
                let climate = s.climate_at(d * (s.radius_m() + h), &mut ClimateMemo::new(2));
                let t = climate.sea_level_c() - s.lapse_c_per_m() * h;
                thresholds.iter().any(|&th| (t - th).abs() < within_c)
            })
            .take(count)
            .collect()
    }

    /// The vertices shared across same level faces, a cube edge and transition faces around each
    /// of `dirs` (a name and a direction) hold identical words in every chunk that holds them;
    /// returns how many vertices the blend rewrote in the chunks checked.
    fn shared_words_agree(s: &PlanetSampler, dirs: Vec<(&str, DVec3)>) -> usize {
        shared_words_agree_at(s, dirs, 1, None)
    }

    /// [`shared_words_agree`] around a chunk of `level` (at least 1); with `against`, the count is
    /// of the vertices whose words differ from `against`'s meshes instead of the unblended ones.
    fn shared_words_agree_at(
        s: &PlanetSampler,
        dirs: Vec<(&str, DVec3)>,
        level: u8,
        against: Option<&PlanetSampler>,
    ) -> usize {
        let mut changed = 0;
        let count = |m: &Meshed| {
            against.map_or_else(
                || m.changed(),
                |other| {
                    let o = Meshed::new(other, m.key, &[]);
                    m.mesh
                        .vertices
                        .iter()
                        .zip(&o.mesh.vertices)
                        .filter(|(a, b)| a.words != b.words)
                        .count()
                },
            )
        };
        for (name, dir) in dirs {
            let key = surface_key(s, dir, level);
            let coarse = Meshed::new(s, key, &[]);
            changed += count(&coarse);
            let (mut same, mut transition) = (Vec::new(), Vec::new());
            for face in Face::ALL {
                let neighbour = Meshed::new(s, key.neighbour(face), &[]);
                changed += count(&neighbour);
                same.extend(assert_same_level_face(&coarse, &neighbour, face));
                let fine: Vec<Meshed> = finer_across(key, face)
                    .into_iter()
                    .map(|k| Meshed::new(s, k, &[]))
                    .collect();
                changed += fine.iter().map(&count).sum::<usize>();
                transition.extend(assert_transition_face(&coarse, &fine, face));
            }
            println!(
                "{name} {key:?}: {} shared same level face vertices, {} transition vertices",
                same.len(),
                transition.len()
            );
            assert!(
                !same.is_empty() && !transition.is_empty(),
                "{name}: nothing shared"
            );
            if name == "cube edge" {
                for (what, shared) in [("same level", &same), ("transition", &transition)] {
                    let x_side = shared.iter().filter(|p| p.x.abs() >= p.y.abs()).count();
                    assert!(
                        x_side > 0 && x_side < shared.len(),
                        "{what}: the shared vertices do not straddle the cube edge"
                    );
                }
            }
        }
        changed
    }

    #[test]
    fn seams_hold_after_an_edit_on_one_side_of_a_face() {
        let s = wide();
        let config = config();
        let dir = land_directions(s, 300, 2)[1];
        let key = surface_key(s, dir, 0);
        let a = Meshed::new(s, key, &[]);
        let (face, b, shared) = Face::ALL
            .into_iter()
            .find_map(|face| {
                let b = Meshed::new(s, key.neighbour(face), &[]);
                let shared = assert_same_level_face(&a, &b, face);
                (shared.len() > 4).then_some((face, b, shared))
            })
            .expect("a face with shared vertices");
        let q = shared[shared.len() / 2];
        let inward = -face.step().as_dvec3();
        let dig = |centre: DVec3| Brush {
            shape: BrushShape::Sphere {
                centre: WorldPos::body_fixed(centre),
                radius_m: 2.5,
            },
            op: BrushOp::Dig,
        };
        // A dig inside the chunk whose samples the neighbour does not hold: only one side remeshes.
        let inside = (4..16)
            .map(|k| dig(q + inward * f64::from(k)))
            .find(|brush| {
                let affected = brush.affected_chunks_at(&config, 0);
                affected.contains(&key) && !affected.contains(&b.key)
            })
            .expect("a dig that leaves the neighbour alone");
        let edited = Meshed::new(s, key, &[inside]);
        assert_ne!(edited.mesh, a.mesh, "the dig changed nothing");
        assert_same_level_face(&edited, &b, face);
        // A dig on the face: both sides remesh with it.
        let across = dig(q);
        let affected = across.affected_chunks_at(&config, 0);
        assert!(affected.contains(&key) && affected.contains(&b.key));
        let edited_a = Meshed::new(s, key, &[across]);
        let edited_b = Meshed::new(s, b.key, &[across]);
        assert_ne!(edited_a.mesh, a.mesh, "the dig changed nothing");
        assert_same_level_face(&edited_a, &edited_b, face);
        assert!(
            edited_a.changed() > 0,
            "no blended vertex in the edited chunk"
        );
    }

    #[test]
    fn the_blend_rewrites_only_free_material_slots() {
        let protected = MaterialSet::of(&[
            Material::AIR,
            Material::ROCK,
            Material::SOIL,
            Material::ICE,
            Material::MUD,
            Material::BASALT,
        ]);
        let s = wide();
        let mut changed = 0;
        for dir in land_directions(s, 500, 4) {
            for level in [0u8, 3] {
                let m = Meshed::new(s, surface_key(s, dir, level), &[]);
                assert_eq!(m.mesh.indices, m.unblended.indices);
                assert_eq!(m.mesh.regular_index_count, m.unblended.regular_index_count);
                assert_eq!(
                    m.mesh.transition_index_counts,
                    m.unblended.transition_index_counts
                );
                for (after, before) in m.mesh.vertices.iter().zip(&m.unblended.vertices) {
                    assert_eq!(after.words[0], before.words[0]);
                    assert_eq!(after.words[1], before.words[1]);
                    // Only the canopy and the ground tint (word 3 bits 20 to 31) are new.
                    assert_eq!(after.words[3] & 0x000F_FFFF, before.words[3]);
                    if after.words[2] == before.words[2] {
                        continue;
                    }
                    changed += 1;
                    let (a, b) = (unpack_slots(after.words[2]), unpack_slots(before.words[2]));
                    assert!(
                        !protected.has(Material(b[0].0)),
                        "dominant {:?} rewritten",
                        b[0]
                    );
                    for i in 0..4 {
                        if protected.has(Material(b[i].0)) && b[i].1 > 0 {
                            assert_eq!(a[i], b[i], "slot {i} of {b:?} became {a:?}");
                        }
                    }
                }
            }
        }
        assert!(changed > 100, "{changed}");
    }

    #[test]
    fn mesh_checksums_are_pinned_for_a_border_and_a_plain_chunk() {
        // Re-pin only with a deliberate change of the blend or of the world: run this test with
        // `--nocapture`, check the printed keys and changed counts, then copy the checksums.
        let s = sampler();
        let (border, plain) = border_and_plain_keys();
        let mut found = Vec::new();
        for (name, key) in [("border", border), ("plain", plain)] {
            let m = Meshed::new(s, key, &[]);
            let h = mesh_checksum(&m.mesh);
            println!(
                "{name} chunk {key:?}: {} vertices, {} blended, mesh checksum {h:#018x}",
                m.mesh.vertices.len(),
                m.changed()
            );
            found.push(h);
        }
        assert!(Meshed::new(s, border, &[]).changed() > 0);
        assert_eq!(Meshed::new(s, plain, &[]).changed(), 0);
        assert_eq!(
            found,
            [BORDER_CHECKSUM, PLAIN_CHECKSUM],
            "the blended meshes changed"
        );
    }

    /// Pinned 2026-11-03 by M4 workstream B (D45) on the 64 cell placeholder of seed 1:
    /// `ChunkKey { level: 0, x: -9852, y: -9490, z: -12854 }` with 2,318 vertices, all blended,
    /// and `ChunkKey { level: 0, x: 5107, y: 7768, z: 16303 }` with 1,990 vertices, none blended.
    ///
    /// Re-pinned 2026-11-09 by M4.5 (D48, D49, D50): the chunks are `ChunkKey { level: 0, x: -9852,
    /// y: -9489, z: -12853 }` (all blended) and `ChunkKey { level: 0, x: 5107, y: 7767, z: 16303 }`
    /// (none blended); the shapes, the slope scaled detail and the river character change both.
    ///
    /// Re-pinned 2026-11-10 by M4.6 workstream M (D58): the vertex carries its ground tint in
    /// word 3 and the voxel patches are gone (soil and rock are vertex weights now, `ground.rs`),
    /// so the checksums move to `0x4118_93fb_62d4_25b1` (was `0x8a5c_55d0_eded_f7b5`, the same
    /// border chunk) and `0xc97f_627c_2515_42c4` (was `0x2255_ef3a_f9f4_604e`; the plain chunk is
    /// now `ChunkKey { level: 0, x: 183, y: 14795, z: -11550 }`). The tests run with the cover off.
    /// Re-pinned 2026-12-01 (D59): the blend writes the far canopy into word 3 bits 20 to 23, so
    /// the border chunk moves to `0x1467_f89c_0dae_9001`; the plain chunk has no trees.
    /// Re-pinned 2026-12-22 by M4.8 workstream F (D71): the far canopy follows the stand field
    /// (forests, clearings, groves and disturbance patches instead of the climate's even
    /// density), so the border chunk moves to `0x907a_0aba_467a_f431`.
    /// Re-pinned 2026-12-23 (M4.8 close): the winds of atlas version 9 move the climate moisture.
    const BORDER_CHECKSUM: u64 = 0x1fe3_61b6_e721_9222;
    const PLAIN_CHECKSUM: u64 = 0xa0c2_c433_4e8d_bd26;

    #[test]
    fn the_early_out_never_skips_a_vertex_the_full_pass_changes() {
        let s = sampler();
        let (border, plain) = border_and_plain_keys();
        let mut keys = vec![border, plain];
        for dir in land_directions(s, 900, 10) {
            for level in [0u8, 3, 6] {
                keys.push(surface_key(s, dir, level));
            }
        }
        let (mut skipped, mut changed) = (0, 0);
        for key in keys {
            let m = Meshed::new(s, key, &[]);
            let (mut fast, mut full) = (m.unblended.clone(), m.unblended.clone());
            let fast_stats = s.blend(key, &mut fast, true);
            let full_stats = s.blend(key, &mut full, false);
            assert_eq!(fast, full, "{key:?}: the early out changed the result");
            assert_eq!(fast, m.mesh, "{key:?}: not the mesh_surface_chunk result");
            skipped += usize::from(fast_stats.early_out);
            changed += full_stats.changed;
            if fast_stats.early_out {
                assert_eq!(full_stats.changed, 0, "{key:?}");
            }
        }
        println!("{skipped} chunks skipped by the early out; {changed} vertices blended");
        assert!(skipped > 0, "the early out never fired");
        assert!(changed > 0, "nothing blended");
    }

    #[test]
    fn climate_bounds_hold_inside_their_box() {
        let s = sampler();
        let mut memo = ClimateMemo::new(FILL_CLIMATE_SIDE);
        let mut checked = 0;
        for (k, dir) in land_directions(s, 1300, 24).into_iter().enumerate() {
            let level = (k % 9) as u8;
            let key = surface_key(s, dir, level);
            let (lo, hi) = key.bounds_m(BASE_VOXEL_M);
            let b = s
                .climate_bounds(lo, hi, &mut memo)
                .expect("bounds over a surface chunk");
            for j in 0..64u64 {
                // The eight corners first, then points spread over the box.
                let f = |salt: u64| {
                    if j < 8 {
                        ((j >> (salt - 1)) & 1) as f64
                    } else {
                        (splitmix64(j * 3 + salt) >> 11) as f64 / (1u64 << 53) as f64
                    }
                };
                let p = lo + (hi - lo) * DVec3::new(f(1), f(2), f(3));
                let c = s.climate_at(p, &mut ClimateMemo::new(2));
                let (t, m) = (c.sea_level_c(), c.moisture());
                assert!(
                    t >= b.sea_level_c.0 - BOUND_SLACK_C && t <= b.sea_level_c.1 + BOUND_SLACK_C,
                    "{key:?}: {t} outside {:?}",
                    b.sea_level_c
                );
                assert!(
                    m >= b.moisture.0 - BOUND_SLACK_MOISTURE
                        && m <= b.moisture.1 + BOUND_SLACK_MOISTURE,
                    "{key:?}: {m} outside {:?}",
                    b.moisture
                );
                let r = p.length();
                assert!(r >= b.radius_m.0 && r <= b.radius_m.1);
                checked += 1;
            }
        }
        assert_eq!(checked, 24 * 64);
    }

    /// A site in the temperate band at moisture `m`, far from water.
    fn temperate(m: f64) -> Site {
        Site {
            temperature_c: 15.0,
            lift_c: 0.5,
            moisture: m,
            beach: false,
            sand_free: true,
        }
    }

    fn word(slots: &[(Material, u8)]) -> u32 {
        let mut out = [(0u8, 0u8); 4];
        for (slot, &(m, w)) in out.iter_mut().zip(slots) {
            *slot = (m.0, w);
        }
        pack_slots(&out)
    }

    /// The weight of each material over the slots of a word.
    fn weights(word: u32) -> BTreeMap<u8, u32> {
        let mut out = BTreeMap::new();
        for (id, w) in unpack_slots(word) {
            if w > 0 {
                *out.entry(id).or_insert(0) += u32::from(w);
            }
        }
        out
    }

    const DITHERS: [f64; 8] = [0.0, 0.1, 0.3, 0.45, 0.55, 0.7, 0.9, 0.999];

    #[test]
    fn a_vertex_at_a_threshold_is_half_and_half() {
        let rules = Rules::new(sampler());
        let grass = word(&[(Material::GRASS, 15)]);
        // Just above the temperate forest split, then just below it, where the voxel (decided a
        // voxel away) still says grass.
        for m in [TEMPERATE_ABOVE + 1e-9, TEMPERATE_ABOVE] {
            let mut sum = 0;
            for dither in DITHERS {
                let out = rules
                    .blend_word(grass, &temperate(m), || false, move || dither)
                    .expect("a border vertex blends");
                let w = weights(out);
                let g = w[&Material::GRASS.0];
                let d = w[&Material::DRY_GRASS.0];
                assert_eq!(g + d, 15, "{w:?}");
                assert!((7..=8).contains(&g), "{w:?}");
                assert!(unpack_slots(out)[0].1 >= unpack_slots(out)[1].1);
                sum += g;
            }
            let mean = f64::from(sum) / DITHERS.len() as f64;
            assert!((mean - 7.5).abs() <= 0.5, "{mean}");
        }
        // Half a band in: three quarters of the own material.
        let out = rules
            .blend_word(grass, &temperate(TEMPERATE_ABOVE + 0.015), || false, || 0.5)
            .expect("inside the band");
        assert_eq!(weights(out)[&Material::GRASS.0], 11);
    }

    /// The own share at the ends of the band ranges (rule 11, D45): with the temperature band at
    /// 10 C (the top of its range) and at 0.5 C, and the moisture band at 0.5 (the top of its
    /// range), a site swept across every threshold of the axis in steps of a 200th of a band
    /// (the temperature sweeps at two moistures and at lifts half a band and more from the alpine
    /// threshold, the moisture sweeps in the cool, temperate and warm windows) keeps the weight
    /// of the material it decided within one step of the next site's: half and half at a
    /// threshold from either side, the whole weight a band away, continuous where the nearest
    /// threshold changes between two rewritable partners.
    ///
    /// Two kinds of step remain, counted and printed, and the test fails on any other: where the
    /// nearest border's partner turns from rewritable to protected (alpine rock) or back, the
    /// share changes formula (`0.5 + 0.5 d` against `d`) at the same distance; and at the edge of
    /// a threshold's temperature window (`Threshold::window_c`, a T junction of the biome table)
    /// a border can vanish while the temperature threshold there leaves the material unchanged,
    /// so nothing holds the share at a half. Both also occur at the default bands, a D45 finding.
    #[test]
    fn the_own_share_at_the_ends_of_the_band_ranges_steps_only_where_the_table_does() {
        let defaults = TerrainParams::default();
        let base = Rules::new(sampler());
        let snow_c = base.snow_c;
        let window_edges = [
            snow_c,
            snow_c + TUNDRA_BAND_C,
            COOL_BELOW_C,
            TEMPERATE_BELOW_C,
        ];
        let cases = [
            (10.0, defaults.biome_band_moisture, Axis::Temperature),
            (0.5, defaults.biome_band_moisture, Axis::Temperature),
            (defaults.biome_band_c, 0.5, Axis::Moisture),
        ];
        for (band_c, band_moisture, axis) in cases {
            let mut rules = base;
            rules.band_c = band_c;
            rules.band_moisture = band_moisture;
            let band = rules.band(axis);
            // (from, to, the other climate value, lift)
            let lines: Vec<(f64, f64, f64, f64)> = match axis {
                Axis::Temperature => [0.2, 0.6]
                    .into_iter()
                    .flat_map(|m| {
                        [0.5, (ALPINE_MIN_LIFT_C - 0.5 * band_c).max(0.0)].map(|lift| {
                            (snow_c - 2.0 * band, TEMPERATE_BELOW_C + 2.0 * band, m, lift)
                        })
                    })
                    .collect(),
                _ => [snow_c + TUNDRA_BAND_C + 1.0, 15.0, 25.0]
                    .map(|t| (0.0, 1.0, t, 0.5))
                    .to_vec(),
            };
            let (mut blended, mut protected_steps, mut window_steps) = (0, 0, 0);
            for (from, to, fixed, lift_c) in lines {
                let steps = ((to - from) / (band / 200.0)).ceil() as usize;
                let mut previous: Option<(f64, Material, u32, Option<bool>)> = None;
                for k in 0..=steps {
                    let x = from + (to - from) * k as f64 / steps as f64;
                    let (temperature_c, moisture) = match axis {
                        Axis::Temperature => (x, fixed),
                        _ => (fixed, x),
                    };
                    let site = Site {
                        temperature_c,
                        lift_c,
                        moisture,
                        beach: false,
                        sand_free: true,
                    };
                    let own = rules.decide(temperature_c, lift_c, moisture, false, &mut || false);
                    let out = rules.blend_word(word(&[(own, 15)]), &site, || false, || 0.5);
                    blended += usize::from(out.is_some());
                    let mix = out.map_or(BTreeMap::from([(own.0, 15)]), weights);
                    let partner_free = rules
                        .border(&site, &mut || false)
                        .map(|b| rules.rewritable(b.partner, &site));
                    // The previous site's material keeps its weight within a step, whether this
                    // site decides the same material or the one across a threshold.
                    if let Some((x0, before, previous_weight, previous_free)) = previous {
                        let now = mix.get(&before.0).copied().unwrap_or(0);
                        if now.abs_diff(previous_weight) > 1 {
                            let at_window_edge = axis == Axis::Temperature
                                && window_edges.iter().any(|&e| x0 < e && e <= x);
                            let partner_kind_changed = matches!(
                                (previous_free, partner_free),
                                (Some(a), Some(b)) if a != b
                            );
                            println!(
                                "band {band} {axis:?} {x0:.4} to {x:.4} ({fixed}, lift {lift_c}): \
                                 {before:?} {previous_weight} then {now} in {mix:?}"
                            );
                            assert!(
                                at_window_edge || partner_kind_changed,
                                "an unexplained step at {x} ({fixed}, lift {lift_c})"
                            );
                            protected_steps += usize::from(partner_kind_changed);
                            window_steps += usize::from(!partner_kind_changed);
                        }
                    }
                    previous = Some((x, own, mix.get(&own.0).copied().unwrap_or(0), partner_free));
                }
            }
            println!(
                "band {band} {axis:?}: {blended} sites blended; steps where the partner turns \
                 protected: {protected_steps}, at a window edge: {window_steps}"
            );
            assert!(
                blended > 100,
                "band {band} {axis:?}: {blended} sites blended"
            );
        }
    }

    #[test]
    fn a_vertex_outside_the_band_is_unchanged() {
        let rules = Rules::new(sampler());
        let grass = word(&[(Material::GRASS, 15), (Material::SOIL, 3)]);
        for m in [TEMPERATE_ABOVE + 0.0301, TEMPERATE_ABOVE + 0.1, 0.9] {
            for dither in DITHERS {
                assert_eq!(
                    rules.blend_word(grass, &temperate(m), || false, move || dither),
                    None
                );
            }
        }
        // Zero bands keep every border hard.
        let mut hard = rules;
        hard.band_c = 0.0;
        hard.band_moisture = 0.0;
        assert_eq!(
            hard.blend_word(grass, &temperate(TEMPERATE_ABOVE), || false, || 0.5),
            None
        );
        assert!(
            hard.border(&temperate(TEMPERATE_ABOVE), &mut || false)
                .is_none(),
            "a border at zero bands"
        );
    }

    #[test]
    fn soil_rock_and_sea_floor_slots_are_untouched() {
        let rules = Rules::new(sampler());
        let site = temperate(TEMPERATE_ABOVE + 1e-6);
        let mixed = word(&[
            (Material::GRASS, 15),
            (Material::SOIL, 8),
            (Material::ROCK, 3),
            (Material::DRY_GRASS, 5),
        ]);
        let out = rules
            .blend_word(mixed, &site, || false, || 0.5)
            .expect("blends");
        let (a, b) = (unpack_slots(out), unpack_slots(mixed));
        assert_eq!((a[1], a[2]), (b[1], b[2]), "{a:?}");
        let w = weights(out);
        assert_eq!(w[&Material::GRASS.0] + w[&Material::DRY_GRASS.0], 15);
        // A full vertex without a free slot for the partner is left as meshed.
        let full = word(&[
            (Material::GRASS, 15),
            (Material::SOIL, 8),
            (Material::ROCK, 3),
            (Material::MUD, 3),
        ]);
        assert_eq!(rules.blend_word(full, &site, || false, || 0.5), None);
        // Dominant soil, rock and sea floor materials are never rewritten.
        for dominant in [
            Material::SOIL,
            Material::ROCK,
            Material::ICE,
            Material::MUD,
            Material::BASALT,
        ] {
            let w = word(&[(dominant, 15), (Material::GRASS, 5)]);
            assert_eq!(rules.blend_word(w, &site, || false, || 0.5), None);
        }
    }

    #[test]
    fn the_snow_line_blends() {
        let rules = Rules::new(sampler());
        let snow_c = rules.snow_c;
        let snow = word(&[(Material::SNOW, 15)]);
        let site = |below_c: f64, lift_c: f64| Site {
            temperature_c: snow_c - below_c,
            lift_c,
            moisture: 0.5,
            beach: false,
            sand_free: true,
        };
        // Low ground: snow to tundra, symmetric about the snow temperature.
        let out = rules
            .blend_word(snow, &site(0.25, 1.0), || false, || 0.5)
            .expect("blends");
        let w = weights(out);
        assert_eq!(w[&Material::SNOW.0], 9, "{w:?}");
        assert_eq!(w[&Material::TUNDRA.0], 6, "{w:?}");
        // Alpine ground on a moderate slope: snow to gravel.
        let out = rules
            .blend_word(snow, &site(0.25, 4.0), || true, || 0.5)
            .expect("blends");
        assert_eq!(weights(out)[&Material::GRAVEL.0], 6);
        // Flat alpine ground is rock, which is never rewritten: the ramp lies on the snow side
        // only, so at the threshold the snow is gone and the rock beyond meets it without a step.
        let out = rules
            .blend_word(snow, &site(0.25, 4.0), || false, || 0.5)
            .expect("blends");
        let w = weights(out);
        assert_eq!(
            (w[&Material::SNOW.0], w[&Material::ROCK.0]),
            (4, 11),
            "{w:?}"
        );
        assert_eq!(unpack_slots(out)[0].0, Material::ROCK.0);
        let at_line = rules
            .blend_word(snow, &site(1e-9, 4.0), || false, || 0.5)
            .expect("blends");
        assert_eq!(weights(at_line).get(&Material::SNOW.0), None);
        // A vertex the voxel left snow but which lies on the rock side keeps no snow.
        let rock_side = rules
            .blend_word(snow, &site(-0.2, 4.0), || false, || 0.5)
            .expect("blends");
        assert_eq!(weights(rock_side), BTreeMap::from([(Material::ROCK.0, 15)]));
        // Beach sand is never rewritten either: snow fades out towards it.
        let beach = Site {
            beach: true,
            sand_free: false,
            ..site(0.5, 0.0)
        };
        let out = rules
            .blend_word(snow, &beach, || false, || 0.5)
            .expect("blends");
        let w = weights(out);
        assert_eq!(
            (w[&Material::SNOW.0], w[&Material::SAND.0]),
            (8, 7),
            "{w:?}"
        );
        let sand = word(&[(Material::SAND, 15)]);
        assert_eq!(rules.blend_word(sand, &beach, || false, || 0.5), None);
    }

    #[test]
    fn desert_sand_blends_but_beach_sand_does_not() {
        let rules = Rules::new(sampler());
        let sand = word(&[(Material::SAND, 15)]);
        let desert = |sand_free: bool| Site {
            sand_free,
            ..temperate(GRASSLAND_ABOVE)
        };
        let out = rules
            .blend_word(
                sand,
                &desert(true),
                || panic!("sand tells the slope"),
                || 0.5,
            )
            .expect("desert sand blends");
        let w = weights(out);
        assert_eq!(
            w[&Material::SAND.0] + w[&Material::DRY_GRASS.0],
            15,
            "{w:?}"
        );
        assert_eq!(
            rules.blend_word(sand, &desert(false), || false, || 0.5),
            None
        );
    }

    #[test]
    fn the_dither_is_world_anchored_and_unbiased() {
        let mut sum = 0.0;
        let n = 4096;
        for k in 0..n {
            let p = DVec3::new(1.0e5 + f64::from(k) / 512.0, -3.0e5, 4.5e5);
            let d = dither(p);
            assert!((0.0..1.0).contains(&d));
            assert_eq!(d, dither(DVec3::new(p.x, p.y, p.z)));
            sum += d;
        }
        let mean = sum / f64::from(n);
        assert!((mean - 0.5).abs() < 0.02, "{mean}");
        assert_ne!(dither(DVec3::ZERO), dither(DVec3::X));
    }

    #[test]
    fn meshes_are_identical_across_runs_threads_and_cache_states() {
        let (border, _) = border_and_plain_keys();
        for (s, key) in [
            (sampler(), border),
            (
                wide(),
                surface_key(wide(), land_directions(wide(), 1700, 1)[0], 2),
            ),
        ] {
            let reference = Meshed::new(s, key, &[]).mesh;
            assert_eq!(Meshed::new(s, key, &[]).mesh, reference);
            let meshes: Vec<PackedMesh> = std::thread::scope(|scope| {
                let workers: Vec<_> = (0..2)
                    .map(|t| {
                        scope.spawn(move || {
                            if t == 0 {
                                s.clear_height_cache();
                            }
                            Meshed::new(s, key, &[]).mesh
                        })
                    })
                    .collect();
                workers
                    .into_iter()
                    .map(|w| w.join().expect("a mesh thread panicked"))
                    .collect()
            });
            for m in meshes {
                assert_eq!(m, reference, "{key:?}");
            }
        }
    }

    /// How wide the ecotones are at the defaults on the 600 km planet, from the climate gradients
    /// along the surface at land points within a band of a border: the full width `2 band /
    /// |gradient|` in kilometres per axis, on plains (slope under 0.05) and on slopes. Ignored: it
    /// loads the default planet's atlas from the cache (built by the game or `vx_tools atlas`;
    /// without it the debug build spends minutes building one). Run with
    /// `cargo test -p vx_worldgen --lib -- --ignored ecotone --nocapture`.
    #[test]
    #[ignore]
    fn ecotone_widths_at_the_defaults() {
        let params = PlanetParams::default();
        let seed = WorldConfig::default().seed;
        let (atlas, report) = PlanetAtlas::load_or_build(
            PlanetAtlas::default_cache_dir().as_deref(),
            seed,
            &params,
            4,
            &crate::AtlasProgress::default(),
        );
        println!("atlas cached {}, {:.0} ms", report.cached, report.total_ms);
        let s = PlanetSampler::new(seed, &params, BASE_VOXEL_M, Arc::new(atlas));
        let rules = Rules::new(&s);
        let mut memo = ClimateMemo::new(FILL_CLIMATE_SIDE);
        let step_m = 100.0;
        let surface = |dir: DVec3| dir * (s.radius_m() + s.height_m(dir));
        let (mut land, mut near) = (0usize, 0usize);
        // Widths in km by (axis, on a slope).
        let mut widths: BTreeMap<(u8, bool), Vec<f64>> = BTreeMap::new();
        for k in 0..20_000u64 {
            let dir = direction(3_000_000 + k);
            let p = surface(dir);
            let Some(site) = s.site(&rules, p, p.length(), &mut memo) else {
                continue;
            };
            if site.beach {
                continue;
            }
            land += 1;
            let Some(border) = rules.border(&site, &mut || false) else {
                continue;
            };
            near += 1;
            let e1 = dir.cross(DVec3::Y).try_normalize().unwrap_or(DVec3::X);
            let e2 = dir.cross(e1);
            let mut slope_sq = 0.0;
            let mut gradient_sq = 0.0;
            for e in [e1, e2] {
                let at = |sign: f64| {
                    let q = surface((dir * s.radius_m() + e * (sign * step_m)).normalize());
                    let site = s.site(&rules, q, q.length(), &mut ClimateMemo::new(2));
                    (q.length(), site)
                };
                let ((r_hi, hi), (r_lo, lo)) = (at(1.0), at(-1.0));
                let (Some(hi), Some(lo)) = (hi, lo) else {
                    continue;
                };
                let value = |site: &Site| match border.axis {
                    Axis::Temperature => site.temperature_c,
                    Axis::Lift => site.lift_c,
                    Axis::Moisture => site.moisture,
                };
                let g = (value(&hi) - value(&lo)) / (2.0 * step_m);
                let rise = (r_hi - r_lo) / (2.0 * step_m);
                gradient_sq += g * g;
                slope_sq += rise * rise;
            }
            if gradient_sq <= 0.0 {
                continue;
            }
            let width_km = 2.0 * rules.band(border.axis) / gradient_sq.sqrt() * 1e-3;
            widths
                .entry((border.axis as u8, slope_sq > 0.05 * 0.05))
                .or_default()
                .push(width_km);
        }
        println!(
            "{land} land points, {near} within a band of a border ({:.1} %)",
            100.0 * near as f64 / land.max(1) as f64
        );
        for ((axis, sloped), v) in &mut widths {
            v.sort_by(f64::total_cmp);
            let q = |f: f64| v[((v.len() - 1) as f64 * f) as usize];
            println!(
                "{} on {}: {} points, ecotone width km: p10 {:.2}, p25 {:.2}, median {:.2}, p75 {:.2}, p90 {:.2}",
                ["temperature", "lift", "moisture"][usize::from(*axis)],
                if *sloped { "slopes" } else { "plains" },
                v.len(),
                q(0.1),
                q(0.25),
                q(0.5),
                q(0.75),
                q(0.9)
            );
        }
    }

    #[test]
    fn zero_bands_leave_the_mesh_as_meshed() {
        let s = new_sampler(0.0, 0.0);
        for dir in land_directions(&s, 2100, 3) {
            let m = Meshed::new(&s, surface_key(&s, dir, 0), &[]);
            let tint_free =
                |v: &PackedVertex| [v.words[0], v.words[1], v.words[2], v.words[3] & 0x000F_FFFF];
            let a: Vec<_> = m.mesh.vertices.iter().map(tint_free).collect();
            let b: Vec<_> = m.unblended.vertices.iter().map(tint_free).collect();
            assert_eq!(a, b);
            assert_eq!(m.mesh.indices, m.unblended.indices);
        }
    }

    fn ground_site(moisture: f64, climate: f64, hand_m: f64) -> GroundSite {
        GroundSite {
            climate,
            hand_m,
            moisture,
        }
    }

    /// Cosine between the normal and the up of a surface with the given slope.
    fn cos_of(slope: f64) -> f64 {
        1.0 / (1.0 + slope * slope).sqrt()
    }

    /// The default terrain (rock slope 0.6, exposure from 0.2) with the cover on, for the rule's
    /// unit tests.
    fn default_cover() -> &'static PlanetSampler {
        static S: OnceLock<PlanetSampler> = OnceLock::new();
        S.get_or_init(|| {
            let mut p = cover_params(1.0, 0.03);
            p.terrain.rock_slope = TerrainParams::default().rock_slope;
            p.terrain.exposure_slope_from = TerrainParams::default().exposure_slope_from;
            cover_sampler(&p)
        })
    }

    /// The cover shares at a dry site on a slope with a given convexity and noise.
    fn shares_at(
        s: &PlanetSampler,
        moisture: f64,
        slope: f64,
        convexity: f64,
        noise: f64,
    ) -> CoverShares {
        s.cover_shares(
            &ground_site(moisture, moisture, 50.0),
            cos_of(slope),
            || ExposureInput {
                slope,
                convexity,
                ridge: 0.0,
            },
            || noise,
            || 1.0,
        )
    }

    /// The cover skips the noise where its top bares nothing (M4.8 perf): the shares are the
    /// exposure's at the actual noise everywhere, and both paths are taken.
    #[test]
    fn skipping_the_noise_leaves_the_cover_unchanged() {
        let s = default_cover();
        let t = &s.params().terrain;
        let (mut skipped, mut read) = (0, 0);
        for m in 0..=10 {
            for k in 0..=40 {
                for c in -4..=4 {
                    for n in -10..=10 {
                        let moisture = f64::from(m) / 10.0;
                        let relief = ExposureInput {
                            slope: 1.5 * t.rock_slope * f64::from(k) / 40.0,
                            convexity: t.exposure_convexity_full * f64::from(c) / 3.0,
                            ridge: f64::from(n) / 10.0,
                        };
                        let noise = f64::from(n) / 10.0;
                        let asked = std::cell::Cell::new(false);
                        let shares = s.cover_shares(
                            &ground_site(moisture, moisture, 50.0),
                            cos_of(relief.slope),
                            || relief,
                            || {
                                asked.set(true);
                                noise
                            },
                            || 1.0,
                        );
                        let direct = s.exposure_shares(moisture, &relief, noise);
                        assert_eq!((shares.rock, shares.soil, shares.gravel), direct);
                        if asked.get() {
                            read += 1;
                        } else {
                            skipped += 1;
                        }
                    }
                }
            }
        }
        assert!(
            skipped > 1000 && read > 1000,
            "{skipped} skipped, {read} read"
        );
    }

    /// The crest grid's kept stencil never answers for another cell (M4.8 perf): a grid asked in
    /// an order that revisits and changes cells reads the same shape as a fresh grid.
    #[test]
    fn the_kept_crest_stencil_answers_only_for_its_cell() {
        let s = default_cover();
        for level in [0u8, 3, 7] {
            let level = s.crest_level(level);
            let mut kept = s.crest_grid(level);
            for k in 0..300u64 {
                let near = direction(k / 6);
                // Runs within a cell, steps to other cells and faces, and back.
                let p = match k % 6 {
                    0 | 1 | 4 => near,
                    2 => (near + DVec3::splat(2.0e-4)).normalize(),
                    3 => -near,
                    _ => (near + DVec3::splat(1.0e-6)).normalize(),
                } * s.radius_m();
                assert_eq!(
                    s.crest_at(&mut kept, p),
                    s.crest_at(&mut s.crest_grid(level), p),
                    "{level} {k}"
                );
            }
        }
    }

    /// The exposure (D58, D63, M4.8): none on gentle slopes whatever the shape and the noise;
    /// more with the slope and on crests than on planar slopes and in hollows; less on moister
    /// ground, with the rock of steep crests kept in every climate; scree in the hollows of steep
    /// ground; continuous in every input.
    #[test]
    fn exposure_follows_slope_and_moisture() {
        let s = default_cover();
        let t = &s.params().terrain;
        let full = t.exposure_convexity_full;
        let total = |m: f64, slope: f64, c: f64, n: f64| shares_at(s, m, slope, c, n).total();
        for slope in [0.0, 0.05, 0.1, t.exposure_slope_from] {
            for n in [-1.0, 0.0, 1.0] {
                for c in [-full, 0.0, full] {
                    assert_eq!(total(0.0, slope, c, n), 0.0, "{slope} {n} {c}");
                }
            }
        }
        // More with the slope and less with the moisture, at every shape and noise.
        for c in [-full, -0.3 * full, 0.0, 0.5 * full, full] {
            for n in [-1.0, 0.0, 1.0] {
                for m in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0] {
                    let mut last = 0.0;
                    for k in 0..=60 {
                        let slope = t.rock_slope * f64::from(k) / 60.0;
                        let v = total(m, slope, c, n);
                        assert!(v >= last - 1e-12, "slope {slope} m {m} c {c} n {n}");
                        last = v;
                    }
                }
                for k in 0..=10 {
                    let slope = t.rock_slope * f64::from(k) / 10.0;
                    let mut last = f64::MAX;
                    for j in 0..=50 {
                        let m = f64::from(j) / 50.0;
                        let v = total(m, slope, c, n);
                        assert!(v <= last + 1e-12, "slope {slope} m {m} c {c} n {n}");
                        last = v;
                    }
                }
            }
        }
        // More rock on crests than on planar slopes, more on planar slopes than in hollows; on
        // dry ground the hollows hold earth or scree instead.
        let at = |m: f64, slope: f64, c: f64| shares_at(s, m, slope, c, 0.0);
        for slope in [0.3, 0.4, 0.5, 0.55] {
            for m in [0.05, 0.4, 0.8] {
                assert!(
                    at(m, slope, full).rock >= at(m, slope, 0.0).rock,
                    "{slope} {m}"
                );
                assert!(
                    at(m, slope, 0.0).rock >= at(m, slope, -full).rock,
                    "{slope} {m}"
                );
            }
            let (hollow, planar) = (at(0.05, slope, -full), at(0.05, slope, 0.0));
            assert!(
                hollow.soil + hollow.gravel >= planar.soil + planar.gravel,
                "{slope}"
            );
        }
        // A steep crest is rock even on moist ground; moist ground shows no bare earth.
        let wet = shares_at(s, 0.95, 0.58, full, 0.0);
        assert!(wet.rock > 0.4 && wet.soil == 0.0, "{wet:?}");
        let dry = shares_at(s, 0.05, 0.58, full, 0.0);
        assert!(dry.rock > wet.rock && dry.rock > 0.8, "{dry:?}");
        // Dry moderate slopes show earth, gentle moist meadows nothing.
        assert!(shares_at(s, 0.05, 0.4, 0.0, 0.0).soil > 0.1);
        assert_eq!(total(0.9, 0.3, 0.0, 0.0), 0.0);
        // Scree in the hollows of steep ground.
        assert!(shares_at(s, 0.05, 0.58, -full, 0.0).gravel > 0.3);
        assert_eq!(shares_at(s, 0.05, 0.58, full, 0.0).gravel, 0.0);
        // Continuous: fine sweeps of the slope, the convexity, the moisture and the noise.
        let mut worst = 0.0f64;
        for k in 0..=4000 {
            let x = f64::from(k) / 4000.0;
            let pairs = [
                (
                    shares_at(s, 0.1, 0.6 * x, 0.5 * full, 0.2),
                    shares_at(s, 0.1, 0.6 * (x + 2.5e-4), 0.5 * full, 0.2),
                ),
                (
                    shares_at(s, 0.1, 0.5, full * (2.0 * x - 1.0), 0.2),
                    shares_at(s, 0.1, 0.5, full * (2.0 * x - 1.0 + 5e-4), 0.2),
                ),
                (
                    shares_at(s, x, 0.5, 0.0, 0.2),
                    shares_at(s, x + 2.5e-4, 0.5, 0.0, 0.2),
                ),
                (
                    shares_at(s, 0.1, 0.5, 0.0, 2.0 * x - 1.0),
                    shares_at(s, 0.1, 0.5, 0.0, 2.0 * x - 1.0 + 5e-4),
                ),
            ];
            for (a, b) in pairs {
                worst = worst
                    .max((a.rock - b.rock).abs())
                    .max((a.soil - b.soil).abs())
                    .max((a.gravel - b.gravel).abs());
            }
        }
        assert!(worst < 0.02, "largest step {worst}");
    }

    /// The erosion filter's ridge value moves the exposure like the convexity (D54, D58): on a
    /// moderate slope without convexity a spur shows more rock than plain ground, a gully less,
    /// and scree gathers in the gully of steep ground.
    #[test]
    fn the_ridge_value_bares_spurs_and_covers_gullies() {
        let s = default_cover();
        let at = |ridge: f64, slope: f64| {
            let relief = ExposureInput {
                slope,
                convexity: 0.0,
                ridge,
            };
            s.exposure_shares(0.1, &relief, 0.0)
        };
        let (gully, plain, spur) = (at(-1.0, 0.5), at(0.0, 0.5), at(1.0, 0.5));
        assert!(
            gully.0 <= plain.0 && plain.0 < spur.0,
            "{gully:?} {plain:?} {spur:?}"
        );
        assert!(at(-1.0, 0.58).2 > at(1.0, 0.58).2);
    }

    #[test]
    fn marsh_needs_low_hand_wet_climate_and_flat_ground() {
        let s = cover();
        let marsh = |hand, climate, slope| {
            s.cover_shares(
                &ground_site(0.9, climate, hand),
                cos_of(slope),
                || ExposureInput {
                    slope: 0.0,
                    convexity: 0.0,
                    ridge: 0.0,
                },
                || 0.0,
                || 1.0,
            )
            .mud
        };
        assert!(marsh(0.5, 0.9, 0.0) > 0.5);
        assert_eq!(marsh(30.0, 0.9, 0.0), 0.0);
        assert_eq!(marsh(0.5, 0.2, 0.0), 0.0);
        assert_eq!(marsh(0.5, 0.9, 0.4), 0.0);
        let off = TerrainParams::default();
        let mut p = params(off.biome_band_c, off.biome_band_moisture);
        p.terrain.marsh_hand_m = 0.0;
        let none = cover_sampler(&p);
        assert_eq!(
            none.cover_shares(
                &ground_site(0.9, 0.9, 0.5),
                1.0,
                || panic!("relief"),
                || panic!("noise"),
                || panic!("pools")
            )
            .mud,
            0.0
        );
    }

    #[test]
    fn apply_cover_conserves_the_weight_and_orders_the_slots() {
        let grass = word(&[(Material::GRASS, 15)]);
        for d in [0.0, 0.3, 0.99] {
            let shares = CoverShares {
                rock: 0.2,
                soil: 0.3,
                gravel: 0.1,
                mud: 0.1,
            };
            let out = apply_cover(grass, &shares, d);
            let slots = unpack_slots(out);
            let total: u32 = slots.iter().map(|s| u32::from(s.1)).sum();
            assert_eq!(total, 15, "{d}: {slots:?}");
            assert!(slots.windows(2).all(|w| w[0].1 >= w[1].1), "{slots:?}");
            assert_eq!(slots[0].0, Material::GRASS.0, "{slots:?}");
        }
        let none = apply_cover(grass, &CoverShares::default(), 0.5);
        assert_eq!(none, grass);
    }

    /// The test planet with the same slopes and dry atlas as [`cover`] and the cover off.
    fn cover_off() -> &'static PlanetSampler {
        static S: OnceLock<PlanetSampler> = OnceLock::new();
        S.get_or_init(|| {
            let t = TerrainParams::default();
            let mut p = cover_params(t.biome_band_c, t.biome_band_moisture);
            p.terrain.patch_share = 0.0;
            p.terrain.marsh_hand_m = 0.0;
            cover_sampler(&p)
        })
    }

    /// Weights of the cover materials (soil, rock, gravel, mud) in a word.
    fn cover_weight(word: u32) -> u32 {
        unpack_slots(word)
            .iter()
            .filter(|&&(m, _)| {
                matches!(
                    Material(m),
                    Material::SOIL
                        | Material::ROCK
                        | Material::RED_ROCK
                        | Material::GRAVEL
                        | Material::MUD
                )
            })
            .map(|&(_, w)| u32::from(w))
            .sum()
    }

    #[test]
    fn vertices_carry_the_tint_and_the_cover_never_forms_under_water_beaches_or_snow() {
        let (s, off) = (cover(), cover_off());
        let rock = s.params().terrain.rock_slope;
        let (mut checked, mut protected, mut tinted, mut covered) = (0, 0, 0, 0);
        let rules = Rules::new(s);
        let mut memo = ClimateMemo::new(FILL_CLIMATE_SIDE);
        // Chunks of the sealed materials on some slope, so the cover also fires beside them.
        for dir in (0..60_000u64).map(|k| direction(90_000 + k)) {
            let (m, _, slope) = s.surface_material_at(0, dir);
            if !matches!(
                m,
                Material::SNOW | Material::SAND | Material::ICE | Material::MUD
            ) || slope < 0.3 * rock
            {
                continue;
            }
            let key = surface_key(s, dir, 0);
            let (with, without) = (Meshed::new(s, key, &[]), Meshed::new(off, key, &[]));
            for ((a, b), raw) in with
                .mesh
                .vertices
                .iter()
                .zip(&without.mesh.vertices)
                .zip(&with.unblended.vertices)
            {
                tinted += usize::from(a.ground_moisture() > 0);
                let dominant = Material(unpack_slots(raw.words[2])[0].0);
                // Sand is sealed where standing water lies within the sand guard (beaches);
                // desert sand takes the cover (M4.8).
                let p = from_bits(&world_bits(key, *a));
                let beach = s
                    .site(&rules, p, p.length(), &mut memo)
                    .is_none_or(|site| !site.sand_free);
                let sealing = |m: Material| {
                    matches!(m, Material::SNOW | Material::ICE) || (m == Material::SAND && beach)
                };
                let sealed = sealing(dominant)
                    || matches!(dominant, Material::MUD | Material::BASALT)
                    || unpack_slots(b.words[2])
                        .iter()
                        .any(|&(m, w)| w > 0 && sealing(Material(m)));
                if sealed {
                    assert_eq!(a.words[2], b.words[2], "{dominant:?} covered");
                    protected += 1;
                } else {
                    covered += usize::from(a.words[2] != b.words[2]);
                }
            }
            checked += 1;
            if (checked >= 12 && covered > 0) || checked >= 80 {
                break;
            }
        }
        println!("{checked} chunks: {protected} protected, {covered} covered, {tinted} tinted");
        assert!(
            checked >= 4 && protected > 100 && tinted > 0 && covered > 0,
            "{checked} {protected} {tinted} {covered}"
        );
    }

    #[test]
    fn ground_moisture_is_in_range_continuous_and_wetter_near_drainage() {
        let s = cover();
        let mut memo = GroundMemo::new();
        let mut worst = 0.0f64;
        for dir in land_directions(s, 7000, 6) {
            let r = s.radius_m() + s.grid_height_m(0, dir);
            let east = dir.cross(DVec3::Y).normalize_or(DVec3::X);
            let mut last: Option<f64> = None;
            for k in 0..3000 {
                let p = (dir * r + east * (10.0 * f64::from(k))).normalize() * r;
                let g = s.ground_moisture_with(p, None, None, &mut memo);
                assert!((0.0..=1.0).contains(&g), "{g}");
                if let Some(l) = last {
                    worst = worst.max((g - l).abs());
                }
                last = Some(g);
            }
        }
        assert!(worst < 0.02, "largest step in moisture over 10 m: {worst}");
        // Wetter near drainage at any climate, and never drier than the climate.
        for climate in [0.0, 0.2, 0.5, 0.8] {
            let mut last = f64::MAX;
            for hand in [0.0, 1.0, 4.0, 8.0, 20.0, 80.0, 400.0] {
                let g = s.wetted(climate, s.riparian_wetness(hand));
                assert!(
                    g <= last + 1e-12 && g >= climate && g <= 1.0,
                    "{climate} {hand} {g}"
                );
                last = g;
            }
            let at_water = s.wetted(climate, s.riparian_wetness(0.0));
            let on_spur = s.wetted(climate, s.riparian_wetness(400.0));
            assert!(at_water > on_spur + 0.5 * (1.0 - climate), "{climate}");
        }
    }

    /// A river sample at `valley_share` with its surface `below_m` under the point `p`.
    fn bank_sample(s: &PlanetSampler, p: DVec3, below_m: f64, valley_share: f64) -> RiverSample {
        RiverSample {
            surface_m: p.length() - s.radius_m() - below_m,
            depth_m: -below_m,
            speed_m_s: 0.0,
            across_m: 3.0,
            class: crate::ReachClass::Meandering,
            valley_share,
        }
    }

    #[test]
    fn ground_moisture_is_the_same_on_every_thread_and_river_samples_wet_the_bank() {
        let s = cover();
        let dirs = land_directions(s, 30_000, 64);
        let run = || -> Vec<u64> {
            let mut memo = GroundMemo::new();
            dirs.iter()
                .map(|&d| {
                    s.ground_moisture_with(d * s.radius_m(), None, None, &mut memo)
                        .to_bits()
                })
                .collect()
        };
        let base = run();
        let threads: Vec<Vec<u64>> = std::thread::scope(|sc| {
            (0..3)
                .map(|_| sc.spawn(run))
                .collect::<Vec<_>>()
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect()
        });
        assert!(threads.iter().all(|t| *t == base));
        let p = dirs[0] * s.radius_m();
        let dry = s.ground_moisture(p, None, None);
        let t = &s.params().terrain;
        // A bank at the water is saturated; the wetness falls with the height, fades over the
        // outer valley and is gone at the reach and at the valley edge.
        assert_eq!(
            s.ground_moisture(p, None, Some(&bank_sample(s, p, 0.0, 0.1))),
            1.0
        );
        assert!(s.ground_moisture(p, None, Some(&bank_sample(s, p, 0.05, 0.1))) > 0.98);
        // Away from the channel the bank is not saturated, only wet.
        let floodplain = s.ground_moisture(p, None, Some(&bank_sample(s, p, 0.05, 0.4)));
        assert!(floodplain < 0.99 && floodplain > dry, "{floodplain}");
        let mut last = 1.0;
        for below in [1.0, 2.0, 4.0, 8.0, 16.0] {
            let g = s.ground_moisture(p, None, Some(&bank_sample(s, p, below, 0.2)));
            assert!(g <= last && g > dry, "{below} m: {g} against {dry}");
            last = g;
        }
        let ceiling = s.river_wet_ceiling_m(0.0);
        let at_reach = bank_sample(s, p, ceiling, 0.2);
        assert_eq!(s.ground_moisture(p, None, Some(&at_reach)), dry);
        let at_edge = bank_sample(s, p, 0.5, 1.0);
        assert_eq!(s.ground_moisture(p, None, Some(&at_edge)), dry);
        let mut last = s.ground_moisture(p, None, Some(&bank_sample(s, p, 2.0, 0.5)));
        for k in 0..=100 {
            let share = 0.5 + 0.5 * f64::from(k) / 100.0;
            let g = s.ground_moisture(p, None, Some(&bank_sample(s, p, 2.0, share)));
            assert!(
                g <= last + 1e-12 && last - g < 0.05,
                "{share}: {g} after {last}"
            );
            last = g;
        }
        assert!(t.wet_bank_height_m > 0.5);
    }

    #[test]
    fn shared_words_agree_with_the_cover_on() {
        let s = cover();
        let mut dirs: Vec<(&str, DVec3)> = land_directions(s, 11, 2)
            .into_iter()
            .map(|d| ("land", d))
            .collect();
        dirs.push(("cube edge", cube_edge_land(s)));
        let covered = shared_words_agree_at(s, dirs, 1, Some(cover_off()));
        println!("the cover changed {covered} vertices");
        assert!(covered > 100, "{covered}");
    }

    /// Land directions of [`cover`] whose level 0 grid slope lies between `lo` and `hi`.
    fn sloped_directions(
        s: &PlanetSampler,
        from: u64,
        lo: f64,
        hi: f64,
        count: usize,
    ) -> Vec<DVec3> {
        (from..)
            .map(direction)
            .filter(|&d| {
                s.atlas().elevation_m(d) > 150.0 && {
                    let (_, _, slope) = s.surface_material_at(0, d);
                    (lo..hi).contains(&slope)
                }
            })
            .take(count)
            .collect()
    }

    /// Land directions of [`cover`] whose level 0 chunk the cover changes.
    fn covered_directions(from: u64, count: usize) -> Vec<DVec3> {
        let (s, off) = (cover(), cover_off());
        let rock = s.params().terrain.rock_slope;
        sloped_directions(s, from, 0.4 * rock, rock, 200)
            .into_iter()
            .filter(|&d| {
                let key = surface_key(s, d, 0);
                Meshed::new(s, key, &[]).mesh != Meshed::new(off, key, &[]).mesh
            })
            .take(count)
            .collect()
    }

    /// The seams of the exposure across level transitions (rule 6): around chunks of levels 4 and
    /// 5, where the level's presence and the height grid the exposure reads differ between the
    /// coarse chunk and the finer one across a transition face, the full resolution transition
    /// vertices pack as the finer chunk's face vertices.
    #[test]
    fn shared_words_agree_with_the_cover_on_at_levels_4_and_5() {
        let s = cover();
        for level in [4u8, 5] {
            let dirs: Vec<(&str, DVec3)> = covered_directions(70_000, 2)
                .into_iter()
                .map(|d| ("covered", d))
                .collect();
            let covered = shared_words_agree_at(s, dirs, level, Some(cover_off()));
            println!("level {level}: the cover changed {covered} vertices");
            assert!(covered > 50, "level {level}: {covered}");
        }
    }

    /// On meshes over the dry test planet: no vertex under the exposure's start slope (by the
    /// smoothed grid's slope) gains soil, rock or gravel, while
    /// moderate and steep vertices do, and more of them on crests than in hollows.
    #[test]
    fn the_cover_exposes_steep_and_convex_ground_only() {
        let (s, off) = (cover(), cover_off());
        let t = &s.params().terrain;
        let mut grid = s.crest_grid(s.crest_level(0));
        let (mut gentle, mut gentle_exposed) = (0usize, 0usize);
        let (mut crest, mut crest_exposed, mut hollow, mut hollow_exposed) = (0, 0, 0, 0);
        for dir in sloped_directions(s, 3000, 0.2 * t.rock_slope, t.rock_slope, 16) {
            let key = surface_key(s, dir, 0);
            let (with, without) = (Meshed::new(s, key, &[]), Meshed::new(off, key, &[]));
            for (a, b) in with.mesh.vertices.iter().zip(&without.mesh.vertices) {
                if !COVER_BASE.has(Material((b.words[2] & 0xF) as u8)) {
                    continue;
                }
                let p = from_bits(&world_bits(key, *a));
                let c = s.crest_at(&mut grid, p);
                let exposed = cover_weight(a.words[2]) > cover_weight(b.words[2]);
                if c.slope < t.exposure_slope_from {
                    gentle += 1;
                    gentle_exposed += usize::from(exposed);
                } else if c.convexity > 0.25 * t.exposure_convexity_full {
                    crest += 1;
                    crest_exposed += usize::from(exposed);
                } else if c.convexity < -0.25 * t.exposure_convexity_full {
                    hollow += 1;
                    hollow_exposed += usize::from(exposed);
                }
            }
        }
        println!(
            "gentle {gentle_exposed} of {gentle}, crests {crest_exposed} of {crest}, hollows {hollow_exposed} of {hollow}"
        );
        assert!(gentle > 1000 && crest > 100 && hollow > 100);
        assert_eq!(gentle_exposed, 0);
        assert!(crest_exposed > 0);
        let share = |e: usize, n: usize| e as f64 / n as f64;
        assert!(share(crest_exposed, crest) > share(hollow_exposed, hollow));
    }

    /// The broad noise is in range and a pure function of the position: the same bits again,
    /// and it changes little over 4 m.
    #[test]
    fn the_exposure_noise_is_broad_and_pure() {
        let s = cover();
        let mut worst = 0.0f64;
        for dir in land_directions(s, 5000, 400) {
            let p = dir * (s.radius_m() + 200.0);
            let n = s.exposure_noise(p);
            assert!((-1.0..=1.0).contains(&n));
            assert_eq!(n.to_bits(), s.exposure_noise(p).to_bits());
            let east = dir.cross(DVec3::Y).normalize_or(DVec3::X);
            worst = worst.max((s.exposure_noise(p + east * 4.0) - n).abs());
        }
        assert!(worst < 0.1, "largest change over 4 m: {worst}");
    }

    /// The cover along 2 km transects on uniform slopes (the relief fixed, only the position
    /// moving) at every slope from the start slope to the rock slope and three moistures: the
    /// rock and the soil shares each cross 0.5 at most 4 times (M4.8; the threshold patches of
    /// D49 and D58 crossed 414 times on the same transects, measured 2026-12-22).
    #[test]
    fn no_blotches() {
        let s = default_cover();
        let t = &s.params().terrain;
        let r = s.radius_m() + 200.0;
        let mut worst = 0usize;
        for dir in land_directions(s, 4000, 6) {
            let east = dir.cross(DVec3::Y).normalize_or(DVec3::X);
            for moisture in [0.05, 0.3, 0.6] {
                for k in 0..12 {
                    let slope = t.exposure_slope_from
                        + (t.rock_slope - t.exposure_slope_from) * f64::from(k) / 11.0;
                    for convexity in [0.0, 0.5 * t.exposure_convexity_full] {
                        let (mut last, mut crossings) = (None::<(bool, bool)>, [0usize; 2]);
                        for step in 0..=2000 {
                            let p = (dir * r + east * f64::from(step)).normalize() * r;
                            let shares = s.cover_shares(
                                &ground_site(moisture, moisture, 50.0),
                                cos_of(slope),
                                || ExposureInput {
                                    slope,
                                    convexity,
                                    ridge: 0.0,
                                },
                                || s.exposure_noise(p),
                                || s.marsh_noise(p),
                            );
                            let now = (shares.rock > 0.5, shares.soil > 0.5);
                            if let Some(l) = last {
                                crossings[0] += usize::from(l.0 != now.0);
                                crossings[1] += usize::from(l.1 != now.1);
                            }
                            last = Some(now);
                        }
                        worst = worst.max(crossings[0]).max(crossings[1]);
                    }
                }
            }
        }
        println!("most crossings of 0.5 on a 2 km transect: {worst}");
        assert!(worst <= 4, "{worst}");
    }

    /// The cover at the same point read as a vertex of each level from 0 to 6 (the levels that
    /// share the default 64 m height grid): every share differs from level 0's by under 0.1
    /// (M4.8; the D58 exposure faded out over levels 3 to 5 and read a finer grid, a difference
    /// of 1.0, measured 2026-12-22). The ground site is the same at every level here; in the
    /// blend the aspect term reads the vertex normal and the river hook stops after level 4,
    /// which move the moisture a little, not the exposure's inputs.
    #[test]
    fn ground_blend_is_continuous_across_levels() {
        let mut p = PlanetParams::default();
        p.atlas.cells_per_face = 64;
        p.terrain.rock_slope = cover_params(1.0, 0.03).terrain.rock_slope;
        p.terrain.exposure_slope_from = cover_params(1.0, 0.03).terrain.exposure_slope_from;
        p.terrain.exposure_convexity_full = cover_params(1.0, 0.03).terrain.exposure_convexity_full;
        let s = cover_sampler(&p);
        assert!((0..=6).all(|l| s.crest_level(l) == s.crest_level(0)));
        let (mut worst, mut exposed) = (0.0f64, 0usize);
        let mut memo = GroundMemo::new();
        for dir in sloped_directions(&s, 9000, 0.3 * p.terrain.rock_slope, 2.0, 300) {
            let p = dir * (s.radius_m() + s.grid_height_m(0, dir));
            let ground = s.ground_site(
                &s.atlas_point_at(p),
                s.climate_at(p, &mut memo.climate).moisture(),
                p,
                p.length(),
                None,
                None,
                &mut memo,
            );
            let mut reads = 0;
            let at = |level: u8, reads: &mut usize| {
                let mut grid = s.crest_grid(s.crest_level(level));
                s.vertex_cover(&mut grid, &ground, 0.9, p, reads)
            };
            let base = at(0, &mut reads);
            exposed += usize::from(base.rock + base.soil + base.gravel > 0.1);
            for level in 1..=6u8 {
                let v = at(level, &mut reads);
                worst = worst
                    .max((v.rock - base.rock).abs())
                    .max((v.soil - base.soil).abs())
                    .max((v.gravel - base.gravel).abs())
                    .max((v.mud - base.mud).abs());
            }
        }
        println!(
            "largest share difference from level 0 over levels 1 to 6: {worst} ({exposed} of 300 exposed)"
        );
        assert!(exposed > 20, "{exposed}");
        assert!(worst < 0.1, "{worst}");
    }

    /// The dry atlas with one hand made river 8 m wide across land: sixteen points 3 km apart
    /// east of a point at 150 to 600 m, the level 2 m under the lowest ground so far.
    fn river_atlas(p: &PlanetParams) -> PlanetAtlas {
        let mut atlas = dry_atlas(p);
        let radius_m = p.radius_m();
        for k in 0u64..1_000_000 {
            let start = direction(600_000 + k);
            if !(150.0..600.0).contains(&atlas.elevation_m(start)) {
                continue;
            }
            let east = DVec3::Y.cross(start).normalize_or(DVec3::X);
            let dirs: Vec<DVec3> = (0..16)
                .map(|i| (start + east * (f64::from(i) * 3000.0 / radius_m)).normalize())
                .collect();
            if !dirs.iter().all(|&d| atlas.elevation_m(d) > 40.0) {
                continue;
            }
            let mut level = f64::MAX;
            let points = dirs
                .iter()
                .map(|&dir| {
                    level = level.min(atlas.elevation_m(dir) - 2.0);
                    RiverPoint {
                        dir,
                        level_m: level as f32,
                        discharge_m3_s: 4.0,
                        width_m: 8.0,
                        depth_m: 0.8,
                    }
                })
                .collect();
            atlas.rivers = vec![River { points }];
            return atlas;
        }
        panic!("no river course on land");
    }

    /// [`cover`] with the river of [`river_atlas`].
    fn river() -> &'static PlanetSampler {
        static S: OnceLock<PlanetSampler> = OnceLock::new();
        S.get_or_init(|| {
            let t = TerrainParams::default();
            let p = cover_params(t.biome_band_c, t.biome_band_moisture);
            PlanetSampler::new(SEED, &p, BASE_VOXEL_M, Arc::new(river_atlas(&p)))
        })
    }

    /// River beds and bars keep their materials (D57): along the test river no vertex whose
    /// level's river code gives a bed, and which holds a bed material, has its material word
    /// changed by the border blend, the cover or the marsh, and no plant stands on a bed (D59).
    #[test]
    fn river_beds_keep_their_materials_and_grow_nothing() {
        let s = river();
        let flora = crate::Flora::new(SEED, &vx_core::FloraParams::default());
        let mut keys: Vec<ChunkKey> = s.atlas().rivers()[0]
            .points
            .iter()
            .map(|p| surface_key(s, p.dir, 0))
            .collect();
        keys.sort_unstable_by_key(|k| (k.x, k.y, k.z));
        keys.dedup();
        let (mut bed, mut plants, mut beside) = (0usize, 0usize, 0usize);
        for &key in &keys {
            let m = Meshed::new(s, key, &[]);
            for (v, u) in m.mesh.vertices.iter().zip(&m.unblended.vertices) {
                let p = from_bits(&world_bits(key, *v));
                let bed_material = unpack_slots(u.words[2])
                    .iter()
                    .any(|&(id, w)| w > 0 && RIVER_BED.has(Material(id)));
                if bed_material && s.river_bed_at(0, p) {
                    bed += 1;
                    assert_eq!(v.words[2], u.words[2], "a bed vertex changed at {p}");
                }
            }
            let mut chunk = Chunk::new(key, BASE_VOXEL_M);
            s.fill_chunk(&mut chunk);
            let mut stats = crate::ScatterStats::default();
            for placed in flora.placed(s, &chunk, BASE_VOXEL_M, &[], &mut stats) {
                plants += 1;
                assert!(
                    !s.river_bed_at(0, placed.p),
                    "a plant on a bed at {}",
                    placed.p
                );
                beside += usize::from(s.river_at(placed.p.normalize()).is_some());
            }
        }
        println!(
            "{} chunks along the river: {bed} bed vertices kept, {plants} plants, {beside} of \
             them in the valley",
            keys.len()
        );
        assert!(bed > 50, "{bed} bed vertices");
    }

    /// Ground points on a line across the river at its eighth point, `step_m` apart from 120 m on
    /// one side to 120 m on the other.
    fn across_the_river(s: &PlanetSampler, step_m: f64) -> Vec<DVec3> {
        let points = &s.atlas().rivers()[0].points;
        let (a, b) = (points[7].dir, points[8].dir);
        let along = (b - a).normalize();
        let centre = (a + b).normalize();
        let side = centre.cross(along).normalize();
        let count = (240.0 / step_m) as i32;
        (0..=count)
            .map(|k| {
                let dir =
                    (centre * s.radius_m() + side * (-120.0 + f64::from(k) * step_m)).normalize();
                dir * (s.radius_m() + s.grid_height_m(0, dir))
            })
            .collect()
    }

    /// The river hook (D58): the ground beside the river is wetter than the climate makes it,
    /// saturated on the bank, while ground the river's valley does not reach keeps the moisture
    /// it had without the hook; the moisture is continuous across the valley edge.
    #[test]
    fn the_river_hook_wets_banks_and_nothing_far_away() {
        let s = river();
        let points = across_the_river(s, 0.25);
        let (mut wetter, mut saturated, mut far, mut worst) = (0, 0, 0, 0.0f64);
        let mut last: Option<(f64, f64)> = None;
        for &p in &points {
            let sample = s.river_at(p);
            let with = s.ground_moisture(p, None, sample.as_ref());
            let without = s.ground_moisture(p, None, None);
            match sample {
                Some(_) => {
                    assert!(with >= without);
                    wetter += usize::from(with > without + 0.05);
                    saturated += usize::from(with == 1.0);
                }
                None => {
                    assert_eq!(with, without);
                    far += 1;
                }
            }
            // The moisture follows the height above the water (at most about 1 per metre, the
            // bank's ramp) and the valley share; past that a step would be a seam in the hook.
            // The carve cuts steep banks, so the ground itself can drop metres within 0.25 m.
            let h = p.length() - s.radius_m();
            if let Some((l, lh)) = last {
                worst = worst.max((with - l).abs() - (h - lh).abs());
            }
            last = Some((with, h));
        }
        println!(
            "{wetter} wetter, {saturated} saturated, {far} outside the valley; largest step past the height's {worst}"
        );
        assert!(
            wetter > 40 && saturated > 4 && far > 100,
            "{wetter} {saturated} {far}"
        );
        assert!(worst < 0.05, "a step of {worst} over 0.25 m");
        // The meshes carry it: bank vertices hold a wetter tint than the hook would leave them.
        let mid = points[points.len() / 2];
        let key = ChunkKey::containing_at(WorldPos::body_fixed(mid), 0, &config());
        let m = Meshed::new(s, key, &[]);
        let mut raised = 0;
        for v in &m.mesh.vertices {
            let p = from_bits(&world_bits(key, *v));
            if s.river_at(p).is_some() && v.ground_moisture() < MAX_GROUND_MOISTURE {
                let n = v.unpack().normal.as_dvec3();
                let without = quantise_moisture(s.ground_moisture(p, Some(n), None));
                raised += usize::from(v.ground_moisture() > without);
            }
        }
        assert!(raised > 20, "{raised}");
    }

    /// The valley box gate never hides a river sample, and the blend's interpolated samples
    /// agree with `river_at` at the grid's nodes and stay between their surfaces elsewhere.
    #[test]
    fn the_river_gate_is_conservative_and_the_grid_follows_the_river() {
        let s = river();
        let points = &s.atlas().rivers()[0].points;
        let (mut answered, mut gated) = (0, 0);
        for k in 0..20_000u64 {
            let i = (k % 15) as usize;
            let t = (splitmix64(k) >> 11) as f64 / (1u64 << 53) as f64;
            let along = points[i].dir.lerp(points[i + 1].dir, t).normalize();
            let side = along.cross(points[i + 1].dir - points[i].dir).normalize();
            let offset = ((splitmix64(k ^ 77) >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 8000.0;
            let dir = (along * s.radius_m() + side * offset).normalize();
            let may = s.river_may_answer(dir);
            if s.river_at(dir).is_some() {
                assert!(may, "the gate hid a sample at {dir}");
                answered += 1;
            } else {
                gated += usize::from(!may);
            }
        }
        println!("{answered} samples, {gated} points gated");
        assert!(answered > 100 && gated > 1000);
        let mut grid =
            s.river_grid(PlanetSampler::river_grid_level(0).expect("level 0 takes river samples"));
        let mut interpolated = 0;
        for p in across_the_river(s, 0.5) {
            let Some(sample) = s.river_near(&mut grid, p) else {
                continue;
            };
            interpolated += 1;
            assert!((0.0..=1.0).contains(&sample.valley_share));
            let exact = s.river_at(p).map_or(f64::MAX, |e| e.surface_m);
            assert!(
                exact == f64::MAX || (sample.surface_m - exact).abs() < 0.5,
                "{} against {exact}",
                sample.surface_m
            );
        }
        assert!(interpolated > 50, "{interpolated}");
    }

    /// Seams and determinism with the river hook: the words shared across the faces of the
    /// river's chunk and across a level transition agree, and the mesh is the same on every
    /// thread.
    #[test]
    fn the_river_hook_keeps_seams_and_determinism() {
        let s = river();
        let points = across_the_river(s, 30.0);
        let mid = points[points.len() / 2].normalize();
        let changed = shared_words_agree(s, vec![("river", mid)]);
        assert!(changed > 0);
        let key = surface_key(s, mid, 0);
        let reference = Meshed::new(s, key, &[]).mesh;
        let meshes: Vec<PackedMesh> = std::thread::scope(|scope| {
            (0..3)
                .map(|t| {
                    scope.spawn(move || {
                        if t == 0 {
                            s.clear_height_cache();
                        }
                        Meshed::new(s, key, &[]).mesh
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|w| w.join().expect("a mesh thread panicked"))
                .collect()
        });
        assert!(meshes.iter().all(|m| *m == reference));
    }

    /// The new exposure and bank parameters at both ends of their ranges (rule 11): the meshes
    /// keep their seams and valid words, a start slope over the rock slope exposes less than the
    /// default (scree remains) and a start slope of 0 more.
    #[test]
    fn exposure_parameters_hold_at_the_ends_of_their_ranges() {
        let t = TerrainParams::default();
        let base = cover_params(t.biome_band_c, t.biome_band_moisture);
        let dirs = covered_directions(3000, 2);
        let exposed = |s: &PlanetSampler| -> u32 {
            dirs.iter()
                .map(|&d| {
                    let m = Meshed::new(s, surface_key(s, d, 0), &[]);
                    m.mesh
                        .vertices
                        .iter()
                        .map(|v| cover_weight(v.words[2]))
                        .sum::<u32>()
                })
                .sum()
        };
        let reference = exposed(cover());
        let none = exposed(cover_off());
        type Setter = fn(&mut TerrainParams, f64);
        let ends: [(&str, Setter, std::ops::RangeInclusive<f64>); 3] = [
            (
                "exposure_slope_from",
                |t, v| t.exposure_slope_from = v,
                TerrainParams::EXPOSURE_SLOPE_RANGE,
            ),
            (
                "exposure_crest_m",
                |t, v| t.exposure_crest_m = v,
                TerrainParams::EXPOSURE_CREST_RANGE_M,
            ),
            (
                "exposure_convexity_full",
                |t, v| t.exposure_convexity_full = v,
                TerrainParams::EXPOSURE_CONVEXITY_RANGE,
            ),
        ];
        for (name, set, range) in ends {
            for v in [*range.start(), *range.end()] {
                let mut p = base;
                set(&mut p.terrain, v);
                p.validate().unwrap_or_else(|e| panic!("{name} {v}: {e}"));
                let s = cover_sampler(&p);
                let changed = shared_words_agree(&s, vec![("slope", dirs[0])]);
                let e = exposed(&s);
                println!(
                    "{name} = {v}: {changed} blended, cover weight {e} (default {reference}, off {none})"
                );
                for d in &dirs {
                    let m = Meshed::new(&s, surface_key(&s, *d, 0), &[]);
                    for v in &m.mesh.vertices {
                        let total: u32 = unpack_slots(v.words[2])
                            .iter()
                            .map(|s| u32::from(s.1))
                            .sum();
                        assert!(total <= 4 * 15 && v.ground_moisture() <= MAX_GROUND_MOISTURE);
                    }
                }
                if name == "exposure_slope_from" {
                    if v >= base.terrain.rock_slope {
                        assert!(e < reference, "{name} {v}: {e} against {reference}");
                    } else {
                        assert!(e > reference, "{name} {v}: {e} against {reference}");
                    }
                }
            }
        }
        // The bank height at both ends, beside the test river: no saturated ground above the
        // water at 0, a saturated bank at 20 m; the seams hold.
        for v in [
            *TerrainParams::WET_BANK_HEIGHT_RANGE_M.start(),
            *TerrainParams::WET_BANK_HEIGHT_RANGE_M.end(),
        ] {
            let mut p = base;
            p.terrain.wet_bank_height_m = v;
            p.validate()
                .unwrap_or_else(|e| panic!("wet_bank_height_m {v}: {e}"));
            let s = PlanetSampler::new(SEED, &p, BASE_VOXEL_M, Arc::new(river_atlas(&p)));
            let points = across_the_river(&s, 0.25);
            // Wetter than the river wetness alone can make the ground: the bank's saturation
            // (over a metre and a half of ground at 20 m).
            let saturated = points
                .iter()
                .filter(|&&q| {
                    let sample = s.river_at(q);
                    let dry = s.ground_moisture(q, None, None);
                    let riparian_most = dry + (1.0 - dry) * p.terrain.riparian_gain + 0.01;
                    sample.is_some_and(|r| q.length() - s.radius_m() > r.surface_m + 0.05)
                        && s.ground_moisture(q, None, sample.as_ref()) > riparian_most
                })
                .count();
            println!("wet_bank_height_m = {v}: {saturated} saturated points above the water");
            if v == 0.0 {
                assert_eq!(saturated, 0);
            } else {
                assert!(saturated > 5, "{saturated}");
            }
            shared_words_agree(&s, vec![("river", points[points.len() / 2].normalize())]);
        }
    }

    #[test]
    fn the_cover_turns_dry_moderate_grass_to_soil_and_rock() {
        let (s, off) = (cover(), cover_off());
        let (mut soil, mut rock, mut vertices) = (0usize, 0usize, 0usize);
        for dir in land_directions(s, 3000, 30) {
            let key = surface_key(s, dir, 0);
            let (with, without) = (Meshed::new(s, key, &[]), Meshed::new(off, key, &[]));
            for (a, b) in with.mesh.vertices.iter().zip(&without.mesh.vertices) {
                vertices += 1;
                let weight = |w: u32, m: Material| -> u32 {
                    unpack_slots(w)
                        .iter()
                        .filter(|s| s.0 == m.0)
                        .map(|s| u32::from(s.1))
                        .sum()
                };
                soil += usize::from(
                    weight(a.words[2], Material::SOIL) > weight(b.words[2], Material::SOIL),
                );
                rock += usize::from(
                    weight(a.words[2], Material::ROCK) > weight(b.words[2], Material::ROCK),
                );
            }
        }
        println!("{vertices} vertices: {soil} gained soil, {rock} gained rock");
        assert!(
            vertices > 10_000 && soil > 0 && rock > 0,
            "{vertices} {soil} {rock}"
        );
    }

    /// The exposure and the river hook on the default 600 km planet: the convexity and slope
    /// distributions of the height grid the exposure reads, the share of land points that show
    /// soil or rock by slope, and the share of land points inside a river valley with the cost of
    /// `river_at` there and elsewhere. Ignored: it loads the default planet's atlas from the
    /// cache (built by the game or `vx_tools atlas`). Run with
    /// `cargo test -p vx_worldgen --release --lib -- --ignored exposure_at_the_defaults --nocapture`.
    #[test]
    #[ignore]
    fn exposure_at_the_defaults() {
        let params = PlanetParams::default();
        let seed = WorldConfig::default().seed;
        let (atlas, report) = PlanetAtlas::load_or_build(
            PlanetAtlas::default_cache_dir().as_deref(),
            seed,
            &params,
            4,
            &crate::AtlasProgress::default(),
        );
        println!("atlas cached {}, {:.0} ms", report.cached, report.total_ms);
        let s = PlanetSampler::new(seed, &params, BASE_VOXEL_M, Arc::new(atlas));
        let t = &s.params().terrain;
        let mut grid = s.crest_grid(s.crest_level(0));
        let mut memo = GroundMemo::new();
        let (mut convexity, mut grid_slope) = (Vec::new(), Vec::new());
        // Points and exposed points by slope bin (0.1 wide up to 0.6).
        let (mut bins, mut exposed) = ([0usize; 7], [0usize; 7]);
        let (mut land, mut in_valley) = (0usize, 0usize);
        let (mut valley_ns, mut plain_ns) = (0.0f64, 0.0f64);
        for k in 0..200_000u64 {
            let dir = direction(9_000_000 + k);
            let h = s.grid_height_m(0, dir);
            if s.water_level_m(dir)
                .is_some_and(|w| h < w + t.beach_height_m)
                || h < 0.0
            {
                continue;
            }
            land += 1;
            let p = dir * (s.radius_m() + h);
            let start = std::time::Instant::now();
            let river = s.river_at(p);
            let ns = start.elapsed().as_nanos() as f64;
            if river.is_some() {
                in_valley += 1;
                valley_ns += ns;
            } else {
                plain_ns += ns;
            }
            let (_, _, slope) = s.surface_material_at(0, dir);
            let c = s.crest_at(&mut grid, p);
            if slope > 0.15 {
                convexity.push(c.convexity);
            }
            grid_slope.push(c.slope);
            let ground = s.ground_site(
                &s.atlas_point_at(p),
                s.climate_at(p, &mut memo.climate).moisture(),
                p,
                p.length(),
                None,
                river.as_ref(),
                &mut memo,
            );
            let shares = s.cover_shares(
                &ground,
                cos_of(slope),
                || ExposureInput {
                    slope: c.slope,
                    convexity: c.convexity,
                    ridge: c.ridge,
                },
                || s.exposure_noise(p),
                || s.marsh_noise(p),
            );
            let bin = ((slope / 0.1) as usize).min(6);
            bins[bin] += 1;
            exposed[bin] += usize::from(shares.rock + shares.soil > 0.5);
        }
        for v in [&mut convexity, &mut grid_slope] {
            v.sort_by(f64::total_cmp);
        }
        let q = |v: &Vec<f64>| {
            [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
                .map(|f| v[((v.len() - 1) as f64 * f) as usize])
        };
        println!("{land} land points");
        println!(
            "convexity quantiles 1 5 25 50 75 95 99 % on slopes over 0.15: {:.4?}",
            q(&convexity)
        );
        println!("grid slope quantiles: {:.3?}", q(&grid_slope));
        for b in 0..7 {
            println!(
                "slope {:.1} to {}: {} points, {:.1} % soil or rock",
                0.1 * b as f64,
                if b == 6 {
                    "up".to_string()
                } else {
                    format!("{:.1}", 0.1 * (b + 1) as f64)
                },
                bins[b],
                100.0 * exposed[b] as f64 / bins[b].max(1) as f64
            );
        }
        println!(
            "river valleys hold {:.2} % of land points; river_at {:.0} ns there, {:.0} ns elsewhere",
            100.0 * in_valley as f64 / land as f64,
            valley_ns / in_valley.max(1) as f64,
            plain_ns / (land - in_valley).max(1) as f64
        );
    }

    /// The blend's cost on level 0 chunks centred on rivers of the default planet, and the share
    /// of their vertices inside a river valley. Ignored like [`exposure_at_the_defaults`].
    #[test]
    #[ignore]
    fn river_hook_cost_at_the_defaults() {
        let params = PlanetParams::default();
        let seed = WorldConfig::default().seed;
        let (atlas, _) = PlanetAtlas::load_or_build(
            PlanetAtlas::default_cache_dir().as_deref(),
            seed,
            &params,
            4,
            &crate::AtlasProgress::default(),
        );
        let s = PlanetSampler::new(seed, &params, BASE_VOXEL_M, Arc::new(atlas));
        let mut times = Vec::new();
        let (mut vertices, mut samples, mut calls_ns) = (0usize, 0usize, 0.0f64);
        for (k, river) in s.atlas().rivers().iter().enumerate().step_by(97).take(40) {
            let point = river.points[river.points.len() / 2];
            let dir = point.dir;
            let p = dir * (s.radius_m() + s.grid_height_m(0, dir));
            let key = ChunkKey::containing_at(WorldPos::body_fixed(p), 0, &config());
            let m = Meshed::new(&s, key, &[]);
            let mut mesh = m.unblended.clone();
            let start = std::time::Instant::now();
            let stats = s.blend(key, &mut mesh, true);
            times.push(start.elapsed().as_secs_f64() * 1e3);
            vertices += mesh.vertices.len();
            samples += stats.river_samples;
            let start = std::time::Instant::now();
            for v in &mesh.vertices {
                let q = from_bits(&world_bits(key, *v));
                std::hint::black_box(s.river_at(q));
            }
            calls_ns += start.elapsed().as_nanos() as f64;
            if k == 0 {
                println!("first chunk {key:?}: {} vertices", mesh.vertices.len());
            }
        }
        times.sort_by(f64::total_cmp);
        println!(
            "{} river chunks: blend median {:.3} ms, p90 {:.3} ms, max {:.3} ms; {samples} of {vertices} vertices in a valley; river_at {:.0} ns per vertex",
            times.len(),
            times[times.len() / 2],
            times[times.len() * 9 / 10],
            times[times.len() - 1],
            calls_ns / vertices as f64
        );
    }
}
