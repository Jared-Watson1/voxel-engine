//! The first vegetation layer (D59, D63): procedural fine voxel models of plants and boulders,
//! meshed once per species, colour kind and seeded variant with coarser levels of detail, and a
//! deterministic scatter per chunk that places them on the level 0 surface.
//!
//! [`Flora::new`] builds every model (a few hundred milliseconds at the defaults; the game runs
//! it on its startup thread). [`Flora::scatter`] runs on a chunk's mesh job (rule 3) and is a
//! pure function of the chunk key, the seed, the atlas, the parameters and the edits that reach
//! the chunk (rule 2): the same instances for any thread count, cache state or visit order.
//! [`Flora::apply_canopy`] writes the far canopy cover into a finished mesh's vertices, from the
//! same tree density the scatter accepts against, for the terrain pass beyond the trees' draw
//! distance.

mod grid;
mod mesh;
mod scatter;
mod species;

use vx_core::{FloraParams, PackedInstance, PackedVertex};
use vx_voxel::{Brush, Chunk, ChunkKey};

pub use mesh::ModelMesh;
pub use scatter::ScatterStats;
pub use species::{Layer, Species};

use crate::PlanetSampler;
use crate::ground::GroundMemo;
use crate::seed::{STREAM_FLORA, derive_seed64};
use vx_core::flora::{MODEL_ORIGIN_XZ, MODEL_ORIGIN_Y};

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

/// The vegetation of a world: its parameters and every model.
pub struct Flora {
    params: FloraParams,
    models: Vec<FloraModel>,
    /// Index of the first model of each species.
    first: [u8; Species::COUNT],
    clump_seed: u64,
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
        Self {
            params: *params,
            models,
            first,
            clump_seed: derive_seed64(seed, STREAM_FLORA ^ 0xC1),
        }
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

    pub(crate) fn clump_seed(&self) -> u64 {
        self.clump_seed
    }

    /// The instances of `chunk` (its samples at its level with the edits applied; base voxel
    /// `base_voxel_m`): every one whose place on the level 0 surface lies in the chunk's box,
    /// given the edits that reach the chunk; nothing for levels above every layer's
    /// `FloraParams::max_levels`.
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

    fn placed(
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
        }
        .run(stats)
    }

    /// Writes the far canopy cover (D59, 0 to 15 in word 3 of each vertex) of the mesh of chunk
    /// `key`: the tree density at the vertex's world position over its largest value, with the
    /// slope from the vertex normal. A pure function of the vertex's position and normal, so a
    /// vertex shared by two chunks gets the same bits.
    pub fn apply_canopy(
        &self,
        sampler: &PlanetSampler,
        key: ChunkKey,
        base_voxel_m: f64,
        vertices: &mut [PackedVertex],
    ) {
        profiling::scope!("Flora::apply_canopy");
        let rules = scatter::Rules::new(sampler, &self.params);
        let origin = key.origin_m(base_voxel_m);
        let voxel = key.voxel_size_m(base_voxel_m);
        let mut memo = GroundMemo::new();
        for v in vertices.iter_mut() {
            let a = v.unpack();
            let p = origin + a.position_voxels.as_dvec3() * voxel;
            let r = p.length();
            if r <= 0.0 {
                continue;
            }
            let n = a.normal.as_dvec3();
            let cos = n.dot(p / r);
            let slope = if cos > 1.0e-6 {
                (1.0 - cos * cos).max(0.0).sqrt() / cos
            } else {
                f64::MAX
            };
            let site = rules.site(sampler, p, slope, Some(n), &mut memo);
            let canopy = (rules.canopy(&site) * f64::from(vx_core::mesh::MAX_CANOPY)).round();
            *v = v.with_canopy(canopy as u8);
        }
    }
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
