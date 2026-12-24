//! The first vegetation layer (D59, D63): procedural fine voxel models of plants and boulders,
//! meshed once per species, colour kind and seeded variant with coarser levels of detail, and a
//! deterministic scatter per chunk that places them on the level 0 surface.
//!
//! [`Flora::new`] builds every model (a few hundred milliseconds at the defaults; the game runs
//! it on its startup thread). [`Flora::scatter`] runs on a chunk's mesh job (rule 3) and is a
//! pure function of the chunk key, the seed, the atlas, the parameters and the edits that reach
//! the chunk (rule 2): the same instances for any thread count, cache state or visit order.
//! The terrain mesh's biome blend writes the far canopy cover into the vertices from the same
//! tree density the scatter accepts against (the stand field, D71), so forests, clearings and
//! groves keep their outlines beyond the trees' draw distance.

mod grid;
mod mesh;
pub(crate) mod scatter;
mod species;
mod stand;

pub(crate) use stand::far_canopy_mean_at;

use glam::DVec3;
use vx_core::{FloraParams, PackedInstance};
use vx_voxel::{Brush, Chunk};

pub use mesh::ModelMesh;
pub use scatter::ScatterStats;
pub use species::{Layer, Species};

use crate::PlanetSampler;
use crate::ground::GroundMemo;
use crate::seed::{STREAM_FLORA, derive_seed64};
use vx_core::flora::{MAX_SCATTER_LEVEL, MODEL_ORIGIN_XZ, MODEL_ORIGIN_Y, level_keep};

/// One model of a species, colour kind and variant, with its levels of detail.
#[derive(Debug, Clone, PartialEq)]
pub struct FloraModel {
    /// The species.
    pub species: Species,
    /// The colour kind (see [`Species::kinds`]).
    pub kind: u8,
    /// The seeded variant.
    pub variant: u8,
    /// Edge of one full detail voxel in metres.
    pub voxel_m: f64,
    /// Height of the highest face above the base, metres.
    pub height_m: f64,
    /// Largest horizontal distance of a face from the base centre, metres.
    pub radius_m: f64,
    /// Depth of the lowest face below the base (the part sunk into the ground), metres.
    pub sink_m: f64,
    /// Meshes from full detail down, each at twice the voxel of the one before; at least one,
    /// and fewer than [`Species::lods`] where a coarser level would be empty.
    pub lods: Vec<ModelMesh>,
}

/// What grows at one place ([`Flora::describe`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FloraSite {
    /// The tree cover the scatter accepts against, 0 to 1 (1 a closed forest).
    pub tree_cover: f64,
    /// The tree species most of the trees there are (the stand's, D71).
    pub tree: Species,
    /// Age of the stand, 0 for fresh regrowth to 1 for an old forest (D71).
    pub stand_age: f64,
    /// The ground: grass, dry grass, tundra, sand, gravel, rock, snow, beach or water.
    pub ground: &'static str,
    /// Annual mean temperature at the surface, degrees Celsius.
    pub temperature_c: f64,
    /// The growing season mean estimated from it and the latitude.
    pub growing_c: f64,
    /// The ground moisture (D58), 0 to 1.
    pub moisture: f64,
    /// Rise over run of the level 0 surface.
    pub slope: f64,
    /// Height of the surface above the sea level, metres.
    pub altitude_m: f64,
}

/// The vegetation of a world: its parameters and every model.
pub struct Flora {
    params: FloraParams,
    models: Vec<FloraModel>,
    /// Index of the first model of each species.
    first: [u8; Species::COUNT],
    drift_seed: u32,
    /// Share of the trees each level's chunks scatter (`vx_core::flora::level_keep`).
    level_keep: [f64; MAX_SCATTER_LEVEL + 1],
}

impl Flora {
    /// Builds every model for the world seed (`FloraParams::variants` per species and colour
    /// kind, at most 8 species times 4 kinds times 8 variants). Deterministic per seed.
    pub fn new(seed: u64, params: &FloraParams) -> Self {
        let variants = params.variants.clamp(1, 8) as usize;
        let mut models = Vec::new();
        let mut first = [0u8; Species::COUNT];
        for species in Species::ALL {
            first[species as usize] = models.len() as u8;
            let voxel_m = params.voxel_m * species.voxel_share();
            for kind in 0..species.kinds() {
                for variant in 0..variants {
                    let built = species::build(species, kind, variant, variants, seed, voxel_m);
                    let mut lods = Vec::with_capacity(species.lods());
                    let mut grid = built.grid;
                    for level in 0..species.lods() {
                        if level > 0 {
                            grid = grid.downsample(built.keep, &built.structural);
                        }
                        let lod = mesh::mesh(&grid, 1 << level, &built.palette);
                        // A shape thinner than a coarse voxel vanishes; the renderer clamps to
                        // the last level the model has.
                        if lod.indices.is_empty() && level > 0 {
                            break;
                        }
                        lods.push(lod);
                    }
                    models.push(model(species, kind, variant, voxel_m, lods));
                }
            }
        }
        let config = vx_core::WorldConfig::default();
        Self {
            params: *params,
            models,
            first,
            drift_seed: flower_drift_seed(seed),
            level_keep: level_keep(params, config.lod_radius_chunks, config.voxel_size_m),
        }
    }

    /// Sets the octree the far trees are scattered for (M4.8 V): its radius in chunks and its
    /// level 0 voxel, from which each level's share of the trees follows
    /// (`vx_core::flora::level_keep`). [`Flora::new`] assumes the design defaults.
    pub fn with_draw_radius(mut self, lod_radius_chunks: f64, voxel_m: f64) -> Self {
        self.level_keep = level_keep(&self.params, lod_radius_chunks, voxel_m);
        self
    }

    /// Share of the trees the chunks of `level` scatter: 1 up to `FloraParams::max_levels[0]`,
    /// the far trees' share up to `FloraParams::far_tree_level`, 0 above.
    pub fn level_keep(&self, level: u32) -> f64 {
        self.level_keep.get(level as usize).copied().unwrap_or(0.0)
    }

    /// The parameters the models were built with.
    pub fn params(&self) -> &FloraParams {
        &self.params
    }

    /// Every model, in species, kind and variant order.
    pub fn models(&self) -> &[FloraModel] {
        &self.models
    }

    /// Index of the model of `species`, colour `kind` and `variant`.
    pub fn model_index(&self, species: Species, kind: usize, variant: usize) -> u8 {
        let variants = self.params.variants.clamp(1, 8) as usize;
        let kind = kind.min(species.kinds() - 1);
        self.first[species as usize] + (kind * variants + variant.min(variants - 1)) as u8
    }

    pub(crate) fn drift_seed(&self) -> u32 {
        self.drift_seed
    }

    /// The instances of `chunk` (its samples at its level with the edits applied; base voxel
    /// `base_voxel_m`): every one whose place on the level 0 surface lies in the chunk's box,
    /// given the edits that reach the chunk; above `FloraParams::max_levels[0]` only the far
    /// trees ([`Flora::level_keep`]); nothing above every layer's levels.
    pub fn scatter(
        &self,
        sampler: &PlanetSampler,
        chunk: &Chunk,
        base_voxel_m: f64,
        edits: &[Brush],
    ) -> (Vec<PackedInstance>, ScatterStats) {
        let mut stats = ScatterStats::default();
        let placed = self.placed(sampler, chunk, base_voxel_m, edits, &mut stats);
        (scatter::pack(chunk.key(), base_voxel_m, &placed), stats)
    }

    pub(crate) fn placed(
        &self,
        sampler: &PlanetSampler,
        chunk: &Chunk,
        base_voxel_m: f64,
        edits: &[Brush],
        stats: &mut ScatterStats,
    ) -> Vec<scatter::Placed> {
        profiling::scope!("Flora::scatter");
        scatter::Scatter {
            sampler,
            flora: self,
            chunk,
            base_voxel_m,
            edits,
            extra_margin_m: 0.0,
        }
        .run(stats)
    }

    /// What grows along the unit direction `dir` on the level 0 surface (for tools that pick
    /// viewpoints, and for tests): the tree cover the scatter accepts against, the dominant tree
    /// species, the ground and the climate.
    pub fn describe(&self, sampler: &PlanetSampler, dir: DVec3) -> FloraSite {
        let rules = scatter::Rules::new(sampler, &self.params);
        let mut memo = crate::planet::flora_surface::FloraSurfaceMemo::new();
        let surface = sampler.flora_surface_lanes(&[dir; crate::simplex::LANES], &mut memo)[0];
        let site = rules.site(
            sampler,
            surface.p,
            surface.slope,
            Some(surface.normal),
            &mut GroundMemo::new(),
        );
        let stand = stand::stand_at(dir.normalize_or(DVec3::Y), &site, &rules);
        let tree = if site.ground == scatter::Ground::Sand {
            Species::Cactus
        } else {
            [Species::Conifer, Species::Broadleaf, Species::Acacia][stand::species_of(&stand, 0.5)]
        };
        FloraSite {
            tree_cover: rules.canopy(&site, 0.0),
            tree,
            stand_age: f64::from(stand.age),
            ground: match site.ground {
                scatter::Ground::Grass(0) => "grass",
                scatter::Ground::Grass(1) => "dry grass",
                scatter::Ground::Grass(_) => "tundra",
                scatter::Ground::Sand => "sand",
                scatter::Ground::Gravel => "gravel",
                scatter::Ground::Rock => "rock",
                scatter::Ground::Snow => "snow",
                scatter::Ground::Beach => "beach",
                scatter::Ground::Water => "water",
            },
            temperature_c: site.temperature_c,
            growing_c: site.growing_c,
            moisture: site.moisture,
            slope: site.slope,
            altitude_m: site.altitude_m,
        }
    }
}

/// Seed of the flower drifts' noise ([`vx_core::flora::drift_noise`]) in the world of `seed`, for
/// the scatter and the terrain pass (D74).
pub fn flower_drift_seed(seed: u64) -> u32 {
    derive_seed64(seed, STREAM_FLORA ^ 0xC1) as u32
}

fn model(
    species: Species,
    kind: usize,
    variant: usize,
    voxel_m: f64,
    lods: Vec<ModelMesh>,
) -> FloraModel {
    let (mut radius, mut top, mut bottom) = (0.0f64, 0.0f64, 0.0f64);
    for v in &lods[0].vertices {
        let [x, y, z] = v.position();
        let dx = f64::from(x) - f64::from(MODEL_ORIGIN_XZ);
        let dz = f64::from(z) - f64::from(MODEL_ORIGIN_XZ);
        radius = radius.max((dx * dx + dz * dz).sqrt());
        let dy = f64::from(y) - f64::from(MODEL_ORIGIN_Y);
        top = top.max(dy);
        bottom = bottom.min(dy);
    }
    FloraModel {
        species,
        kind: kind as u8,
        variant: variant as u8,
        voxel_m,
        height_m: top * voxel_m,
        radius_m: radius * voxel_m,
        sink_m: -bottom * voxel_m,
        lods,
    }
}

#[cfg(test)]
mod tests;
