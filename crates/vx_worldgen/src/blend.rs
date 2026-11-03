//! Biome and snow line borders blended at mesh time through the vertex material slots (D45).
//!
//! A voxel holds one material, so a border between two biomes is a hard edge in the samples.
//! [`mesh_surface_chunk`] meshes a chunk and then lets [`PlanetSampler::blend_surface_materials`]
//! rewrite the slots of every vertex whose slots hold a biome surface material or snow: its body
//! fixed position in f64 (exact, so a vertex on a shared chunk face gives the same bits from
//! both chunks), the climate there with the per sample arithmetic, the nearest threshold of the
//! biome table, a blend fraction over `TerrainParams::biome_band_c` or `biome_band_moisture`,
//! and 4 bit weights rounded with a dither hashed from that position. Every mesh path (streaming,
//! edit remeshes, transition rebuilds) goes through [`mesh_surface_chunk`], so a dig beside an
//! unedited neighbour never prints a material seam. Soil and rock slots are left alone, and the
//! voxel material channel and its checksum do not change.
//!
//! Interface commit: the blend is a stub (todo, workstream B) that leaves the mesh as meshed.

use vx_voxel::{Chunk, ChunkKey, PackedMesh, SampleBlock, mesh_chunk_lod};

use crate::PlanetSampler;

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

impl PlanetSampler {
    /// Rewrites the material slots of the vertices of `mesh` (the mesh of `key`) that lie within
    /// a band of a biome or snow line border, as the module documentation describes; vertices
    /// outside every band keep their bits.
    ///
    /// Interface commit: a stub (todo, workstream B) that changes nothing.
    pub fn blend_surface_materials(&self, key: ChunkKey, mesh: &mut PackedMesh) {
        let _ = (self, key, mesh);
    }
}
