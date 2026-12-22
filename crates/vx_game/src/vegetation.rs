//! The game's side of the vegetation (D59): the flora's models as the renderer draws them, and
//! the draw distances of each layer from the lighting configuration, held within the distance
//! the octree keeps the levels that scatter the layer.

use vx_core::{CHUNK_SIZE, FloraParams, LightingParams, WorldConfig};
use vx_render::{PreparedVegetationModels, VegetationLod, VegetationModel, VegetationParams};
use vx_worldgen::Flora;

/// Each layer's share of `LightingParams::vegetation_range_m`: trees, boulders, shrubs, ground
/// plants (the documented fractions).
const RANGE_SHARES: [f64; 4] = [1.0, 0.5, 0.15, 0.04];

/// The flora's models packed for the renderer, built off the main thread.
pub fn prepare_models(flora: &Flora) -> Result<PreparedVegetationModels, String> {
    let models: Vec<VegetationModel> = flora
        .models()
        .iter()
        .map(|m| VegetationModel {
            lods: m
                .lods
                .iter()
                .map(|l| VegetationLod {
                    vertices: l.vertices.clone(),
                    indices: l.indices.clone(),
                })
                .collect(),
            voxel_m: m.voxel_m as f32,
            height_m: m.height_m as f32,
            radius_m: m.radius_m as f32,
            layer: m.species.layer() as u8,
            lod_scale: m.species.voxel_share() as f32,
        })
        .collect();
    PreparedVegetationModels::new(&models)
}

/// Distance from the camera within which every point lies in a drawn chunk of level `level` or
/// finer: a node of the next level splits within `lod_radius_chunks` of its own extents (D20).
pub fn coverage_m(config: &WorldConfig, level: u32) -> f64 {
    config.lod_radius_chunks
        * CHUNK_SIZE as f64
        * config.voxel_size_m
        * f64::from(1u32 << (level + 1).min(30))
}

/// The renderer's vegetation parameters from the lighting block and the flora's levels.
pub fn params(
    config: &WorldConfig,
    lighting: &LightingParams,
    flora: &FloraParams,
) -> VegetationParams {
    let range_m = std::array::from_fn(|l| {
        let wanted = RANGE_SHARES[l] * lighting.vegetation_range_m;
        wanted.min(coverage_m(config, flora.max_levels[l])) as f32
    });
    VegetationParams {
        range_m,
        lod_m: lighting.vegetation_lod_m as f32,
        shadow_cascades: lighting.vegetation_shadow_cascades,
        ..VegetationParams::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_follow_the_shares_within_the_octree_coverage() {
        let config = WorldConfig::default();
        let lighting = LightingParams::default();
        let flora = FloraParams::default();
        let p = params(&config, &lighting, &flora);
        // At the defaults: trees 1,000 m (level 2 covers 1,024 m), boulders 500 (level 1: 512),
        // shrubs 150 and ground plants 40 (level 0: 256).
        assert_eq!(p.range_m, [1000.0, 500.0, 150.0, 40.0]);
        assert_eq!(coverage_m(&config, 2), 1024.0);
        let far = LightingParams {
            vegetation_range_m: *LightingParams::VEGETATION_RANGE_M.end(),
            ..lighting
        };
        let p = params(&config, &far, &flora);
        assert_eq!(p.range_m[0], 1024.0);
        assert_eq!(p.range_m[3], 200.0);
        let none = LightingParams {
            vegetation_range_m: 0.0,
            ..lighting
        };
        assert!(
            params(&config, &none, &flora)
                .range_m
                .iter()
                .all(|&r| r == 0.0)
        );
        let tight = WorldConfig {
            lod_radius_chunks: *WorldConfig::LOD_RADIUS_RANGE_CHUNKS.start(),
            ..config
        };
        assert!(params(&tight, &lighting, &flora).range_m[0] < 1000.0);
    }

    #[test]
    fn the_vegetation_at_its_most_stays_in_its_budget() {
        // The most variants per species and every addressable batch in the table.
        let flora = FloraParams {
            variants: *FloraParams::VARIANTS_RANGE.end(),
            ..FloraParams::default()
        };
        let mut most = 0;
        for seed in [1, 2, 3, 0xDEAD_BEEF] {
            let prepared = prepare_models(&Flora::new(seed, &flora)).expect("models");
            most = most.max(vx_render::vegetation_bytes_at_most(&prepared));
        }
        eprintln!(
            "vegetation at most {most} bytes of {}",
            vx_core::Budgets::GPU_VEGETATION_BYTES
        );
        assert!(
            most <= vx_core::Budgets::GPU_VEGETATION_BYTES,
            "{most} bytes over the vegetation budget"
        );
    }

    #[test]
    fn the_flora_models_pack_for_the_renderer() {
        let flora = Flora::new(1, &FloraParams::default());
        let prepared = prepare_models(&flora).expect("models");
        assert!(prepared.bytes() > 0);
    }
}
