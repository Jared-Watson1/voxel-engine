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
    MAX_GROUND_MOISTURE, MAX_MATERIAL_WEIGHT, POSITION_UNITS_PER_VOXEL, decode_octahedral,
};
use vx_voxel::{Chunk, ChunkKey, Material, PackedMesh, SampleBlock, mesh_chunk_lod};

use crate::ground::{CoverShares, GroundMemo, quantise_moisture, warmth_class};
use crate::planet::{
    ALPINE_MIN_LIFT_C, BOREAL_ABOVE, COOL_BELOW_C, ClimateMemo, GRASSLAND_ABOVE, SAVANNA_ABOVE,
    TEMPERATE_ABOVE, TEMPERATE_BELOW_C, TROPICAL_ABOVE, TUNDRA_BAND_C, land_biome,
    land_surface_material,
};
use crate::seed::splitmix64;
use crate::{Biome, PlanetSampler};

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
    /// Sand closer than this above standing water is taken as a beach and never rewritten: the
    /// beach height plus the detail amplitude, by which a vertex's radial height can differ from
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
            sand_guard_m: terrain.beach_height_m + terrain.detail_amplitude_m,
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
            // Only alpine ground and deserts change with the slope, so only they ask for it.
            let biome = land_biome(t_c, lift_c, moisture, self.snow_c);
            let sloped = matches!(biome, Biome::Alpine | Biome::Desert) && moderate();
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

/// Dominant materials whose weight can turn to soil, rock, gravel or mud (D58): the biome ground
/// and the moderate slope materials.
const COVER_BASE: MaterialSet = MaterialSet::of(&[
    Material::GRASS,
    Material::DRY_GRASS,
    Material::TUNDRA,
    Material::GRAVEL,
    Material::RED_ROCK,
]);

/// Materials whose presence in any slot keeps the cover off a vertex: snow, ice and sand (the
/// snow line, frozen water and beaches).
const COVER_EXCLUDED: MaterialSet =
    MaterialSet::of(&[Material::SNOW, Material::ICE, Material::SAND]);

/// Word 2 after the cover `shares` take their parts of the dominant slot's weight, rounded
/// stochastically with the world anchored `dither` (cumulative, so the parts never exceed the
/// weight), into a slot already holding the material or an empty one; a part with no slot stays
/// with the dominant material. The slots are then ordered by weight, the dominant first.
fn apply_cover(word: u32, shares: &CoverShares, dither: f64) -> u32 {
    let mut slots = unpack_slots(word);
    let base = slots[0].1;
    let parts = [
        (Material::ROCK, shares.rock),
        (Material::SOIL, shares.soil),
        (Material::GRAVEL, shares.gravel),
        (Material::MUD, shares.mud),
    ];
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
        let mut memo = GroundMemo::new();
        // The biome borders are skipped for a chunk whose climate keeps every vertex out of every
        // band; the ground tint and cover (D58) still run on every vertex.
        let skip_borders = (rules.band_c <= 0.0 && rules.band_moisture <= 0.0)
            || (early_out && !self.keep_chunk_thresholds(key, &mut rules, &mut memo.climate));
        stats.early_out = skip_borders;
        let patch_lift = self.patch_lift_at(key.level);
        let unit_m = self.base_voxel_size_m() / UNITS_PER_VOXEL as f64;
        let scale = 1i64 << key.level;
        let chunk_units = UNITS_PER_VOXEL * CHUNK_SIZE as i64;
        let origin = [key.x, key.y, key.z].map(|c| i64::from(c) * chunk_units);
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
                beach: water.is_some_and(|level| altitude_m < level + rules.beach_m),
                sand_free: water.is_none_or(|level| altitude_m >= level + rules.sand_guard_m),
            };
            let normal = decode_octahedral([(w1 >> 16) as u8 as i8, (w1 >> 24) as u8 as i8]);
            let normal_up =
                (f64::from(normal.x) * p.x + f64::from(normal.y) * p.y + f64::from(normal.z) * p.z)
                    / r;
            let normal_moderate = || {
                let c_sq = normal_up * normal_up;
                normal_up <= 0.0 || 1.0 - c_sq > rules.moderate_slope_sq * c_sq
            };
            let mut word = w2;
            if !skip_borders && CANDIDATES.has(Material((w2 & 0xF) as u8)) && (w2 >> 16) & 0xF != 0
            {
                stats.evaluated += 1;
                if let Some(blended) = rules.blend_word(w2, &site, normal_moderate, || dither(p))
                    && blended != w2
                {
                    word = blended;
                }
            }
            let ground = self.ground_site(
                &point,
                site.moisture,
                p,
                r,
                Some(normal.as_dvec3()),
                None,
                &mut memo,
            );
            let mut moisture = ground.moisture;
            let dominant = Material((word & 0xF) as u8);
            let frozen_or_sandy = unpack_slots(word)
                .iter()
                .any(|&(m, w)| w > 0 && COVER_EXCLUDED.has(Material(m)));
            if COVER_BASE.has(dominant)
                && (word >> 16) & 0xF != 0
                && !site.beach
                && !frozen_or_sandy
                && temperature_c >= rules.snow_c + rules.band_c
            {
                let shares = self.cover_shares(&ground, self.patch_at(p), patch_lift, normal_up);
                if shares.total() > 0.0 {
                    word = apply_cover(word, &shares, dither(p));
                    moisture = Self::marsh_moisture(moisture, shares.mud);
                }
            }
            if word != w2 {
                v.words[2] = word;
                stats.changed += 1;
            }
            *v = v.with_ground_tint(quantise_moisture(moisture), warmth_class(temperature_c));
        }
        stats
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
            beach: water.is_some_and(|level| altitude_m < level + rules.beach_m),
            sand_free: water.is_none_or(|level| altitude_m >= level + rules.sand_guard_m),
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

    use vx_core::mesh::FLAG_TRANSITION_FULL_RES;
    use vx_core::{AtlasParams, PackedVertex, PlanetParams, TerrainParams, WorldConfig, WorldPos};
    use vx_voxel::{Brush, BrushOp, BrushShape, Face, mesh_chunk, transition_slab};

    use super::*;
    use crate::PlanetAtlas;
    use crate::ground::GroundSite;
    use crate::planet::FILL_CLIMATE_SIDE;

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
                // The 64 cell test atlas has few slopes over the default moderate slope.
                rock_slope: 0.12,
                ..TerrainParams::default()
            },
            ..PlanetParams::default()
        }
    }

    /// The default cover on slopes that are common on the test planet.
    fn cover() -> &'static PlanetSampler {
        static S: OnceLock<PlanetSampler> = OnceLock::new();
        S.get_or_init(|| {
            let t = TerrainParams::default();
            let p = cover_params(t.biome_band_c, t.biome_band_moisture);
            PlanetSampler::new(
                SEED,
                &p,
                BASE_VOXEL_M,
                Arc::new(PlanetAtlas::placeholder(SEED, &p)),
            )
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
            let value = ((v.words[1] >> 16) | ((v.words[3] >> 24) << 16), v.words[2]);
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
        let mut changed = 0;
        for (name, dir) in dirs {
            let key = surface_key(s, dir, 1);
            let coarse = Meshed::new(s, key, &[]);
            changed += coarse.changed();
            let (mut same, mut transition) = (Vec::new(), Vec::new());
            for face in Face::ALL {
                let neighbour = Meshed::new(s, key.neighbour(face), &[]);
                changed += neighbour.changed();
                same.extend(assert_same_level_face(&coarse, &neighbour, face));
                let fine: Vec<Meshed> = finer_across(key, face)
                    .into_iter()
                    .map(|k| Meshed::new(s, k, &[]))
                    .collect();
                changed += fine.iter().map(Meshed::changed).sum::<usize>();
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
                    assert_eq!(after.words[3] & 0x00FF_FFFF, before.words[3]);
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
    const BORDER_CHECKSUM: u64 = 0x4118_93fb_62d4_25b1;
    const PLAIN_CHECKSUM: u64 = 0xc97f_627c_2515_42c4;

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
                |v: &PackedVertex| [v.words[0], v.words[1], v.words[2], v.words[3] & 0x00FF_FFFF];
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

    #[test]
    fn patches_show_on_dry_moderate_slopes_and_close_over_on_wet_ones() {
        let s = cover();
        let t = &s.params().terrain;
        let slope = 0.75 * t.rock_slope;
        let dry = s.cover_shares(&ground_site(0.05, 0.05, 50.0), 1.0, 0.0, cos_of(slope));
        assert!(dry.rock + dry.soil > 0.9, "{dry:?}");
        let wet = s.cover_shares(
            &ground_site(t.patch_moisture_close, 0.9, 50.0),
            1.0,
            0.0,
            cos_of(slope),
        );
        assert_eq!(wet.rock + wet.soil, 0.0, "{wet:?}");
        let flat = s.cover_shares(&ground_site(0.05, 0.05, 50.0), 1.0, 0.0, cos_of(0.02));
        assert_eq!(flat.rock + flat.soil + flat.gravel, 0.0, "{flat:?}");
        let faded = s.cover_shares(&ground_site(0.05, 0.05, 50.0), 1.0, 1.0, cos_of(slope));
        assert_eq!(faded.rock + faded.soil, 0.0, "{faded:?}");
        let no_noise = s.cover_shares(&ground_site(0.05, 0.05, 50.0), -1.0, 0.0, cos_of(slope));
        assert_eq!(no_noise.rock + no_noise.soil, 0.0, "{no_noise:?}");
        // The shares are continuous in the patch value: no step wider than the edge allows.
        let mut last = s.cover_shares(&ground_site(0.05, 0.05, 50.0), -1.0, 0.0, cos_of(slope));
        for k in 1..=2000 {
            let v = -1.0 + 2.0 * f64::from(k) / 2000.0;
            let now = s.cover_shares(&ground_site(0.05, 0.05, 50.0), v, 0.0, cos_of(slope));
            assert!(
                (now.total() - last.total()).abs() < 0.05,
                "{v}: {last:?} {now:?}"
            );
            last = now;
        }
    }

    #[test]
    fn marsh_needs_low_hand_wet_climate_and_flat_ground() {
        let s = cover();
        let marsh = |hand, climate, slope| {
            s.cover_shares(&ground_site(0.9, climate, hand), -1.0, 0.0, cos_of(slope))
                .mud
        };
        assert!(marsh(0.5, 0.9, 0.0) > 0.5);
        assert_eq!(marsh(30.0, 0.9, 0.0), 0.0);
        assert_eq!(marsh(0.5, 0.2, 0.0), 0.0);
        assert_eq!(marsh(0.5, 0.9, 0.4), 0.0);
        let mut off = TerrainParams::default();
        off.marsh_hand_m = 0.0;
        let p = params(off.biome_band_c, off.biome_band_moisture);
        let mut p = p;
        p.terrain.marsh_hand_m = 0.0;
        let none = PlanetSampler::new(
            SEED,
            &p,
            BASE_VOXEL_M,
            Arc::new(PlanetAtlas::placeholder(SEED, &p)),
        );
        assert_eq!(
            none.cover_shares(&ground_site(0.9, 0.9, 0.5), -1.0, 0.0, 1.0)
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

    /// The test planet with the same slopes as [`cover`] and the cover off.
    fn cover_off() -> &'static PlanetSampler {
        static S: OnceLock<PlanetSampler> = OnceLock::new();
        S.get_or_init(|| {
            let t = TerrainParams::default();
            let mut p = cover_params(t.biome_band_c, t.biome_band_moisture);
            p.terrain.patch_share = 0.0;
            p.terrain.marsh_hand_m = 0.0;
            PlanetSampler::new(
                SEED,
                &p,
                BASE_VOXEL_M,
                Arc::new(PlanetAtlas::placeholder(SEED, &p)),
            )
        })
    }

    #[test]
    fn vertices_carry_the_tint_and_the_cover_never_forms_under_water_beaches_or_snow() {
        let (s, off) = (cover(), cover_off());
        let (mut checked, mut protected, mut tinted, mut covered) = (0, 0, 0, 0);
        for dir in (0..6000u64).map(|k| direction(90_000 + k)) {
            let (m, _, _) = s.surface_material_at(0, dir);
            if !matches!(
                m,
                Material::SNOW | Material::SAND | Material::ICE | Material::MUD
            ) {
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
                let sealed = matches!(
                    dominant,
                    Material::SNOW
                        | Material::SAND
                        | Material::ICE
                        | Material::MUD
                        | Material::BASALT
                );
                if sealed {
                    assert_eq!(a.words[2], b.words[2], "{dominant:?} covered");
                    protected += 1;
                } else {
                    covered += usize::from(a.words[2] != b.words[2]);
                }
            }
            checked += 1;
            if checked >= 12 {
                break;
            }
        }
        assert!(
            checked >= 4 && protected > 100 && tinted > 0,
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
            let mut last = None;
            for k in 0..3000 {
                let p = (dir * r + east * (10.0 * f64::from(k))).normalize() * r;
                let g = s.ground_moisture_with(p, None, None, &mut memo);
                assert!((0.0..=1.0).contains(&g), "{g}");
                if let Some(l) = last {
                    worst = worst.max((g - l as f64).abs());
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
        let bank = crate::RiverSample {
            surface_m: p.length() - s.radius_m() - 0.5,
            depth_m: 0.0,
            speed_m_s: 0.0,
            across_m: 3.0,
            class: crate::ReachClass::Meandering,
        };
        assert!(s.ground_moisture(p, None, Some(&bank)) >= dry);
    }

    #[test]
    fn shared_words_agree_with_the_cover_on() {
        let s = cover();
        let mut dirs: Vec<(&str, DVec3)> = land_directions(s, 11, 2)
            .into_iter()
            .map(|d| ("land", d))
            .collect();
        dirs.push(("cube edge", cube_edge_land(s)));
        shared_words_agree(s, dirs);
    }

    #[test]
    fn the_cover_turns_dry_moderate_grass_to_soil_and_rock() {
        let s = cover();
        let (mut soil, mut rock, mut vertices) = (0usize, 0usize, 0usize);
        for dir in land_directions(s, 3000, 30) {
            let m = Meshed::new(s, surface_key(s, dir, 0), &[]);
            for v in &m.mesh.vertices {
                vertices += 1;
                for (mat, w) in unpack_slots(v.words[2]) {
                    soil += usize::from(Material(mat) == Material::SOIL && w > 0);
                    rock += usize::from(Material(mat) == Material::ROCK && w > 0);
                }
            }
        }
        assert!(
            vertices > 10_000 && soil > 0 && rock > 0,
            "{vertices} {soil} {rock}"
        );
    }
}
