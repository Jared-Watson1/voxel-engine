//! The game's side of the vegetation (D59): the flora's models as the renderer draws them, and
//! the draw distances of each layer from the lighting configuration, held within the distance
//! the octree keeps the levels that scatter the layer.

use vx_core::{FloraParams, LightingParams, WorldConfig};
use vx_render::{PreparedVegetationModels, VegetationLod, VegetationModel, VegetationParams};
use vx_worldgen::Flora;

/// Each layer's share of `LightingParams::vegetation_range_m`: trees, boulders, shrubs, ground
/// plants (the documented fractions).
const RANGE_SHARES: [f64; 4] = [1.0, 0.5, 0.15, 0.04];
/// The end of a tree's crossfade from its model to its impostor over its start
/// (`LightingParams::impostor_from_m`).
const IMPOSTOR_BAND: f64 = 1.4;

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
    vx_core::flora::level_coverage_m(config.lod_radius_chunks, config.voxel_size_m, level)
}

/// The renderer's vegetation parameters from the lighting block and the flora's levels.
pub fn params(
    config: &WorldConfig,
    lighting: &LightingParams,
    flora: &FloraParams,
) -> VegetationParams {
    let mut range_m: [f32; 4] = std::array::from_fn(|l| {
        let wanted = RANGE_SHARES[l] * lighting.vegetation_range_m;
        wanted.min(coverage_m(config, flora.max_levels[l])) as f32
    });
    // Trees beyond their models are impostors (M4.8 V), to the impostor range within the
    // distance the octree keeps the far trees' levels.
    let far_level = flora.far_tree_level.max(flora.max_levels[0]);
    let impostor_range = lighting.impostor_range_m.min(coverage_m(config, far_level));
    let impostors = lighting.vegetation_range_m > 0.0
        && impostor_range > lighting.impostor_from_m * IMPOSTOR_BAND;
    if impostors {
        range_m[0] = impostor_range as f32;
    }
    VegetationParams {
        range_m,
        lod_m: lighting.vegetation_lod_m as f32,
        shadow_cascades: lighting.vegetation_shadow_cascades,
        thin_from_m: flora.far_thin_from_m as f32,
        keep_min: flora.far_tree_keep_min as f32,
        impostors,
        impostor_from_m: lighting.impostor_from_m as f32,
        impostor_to_m: (lighting.impostor_from_m * IMPOSTOR_BAND) as f32,
        canopy_relief: lighting.canopy_relief as f32,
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
        // At the defaults: trees as impostors to 3,000 m (level 4 covers 4,096 m), boulders 500
        // (level 1: 512), shrubs 150 and ground plants 40 (level 0: 256).
        assert_eq!(p.range_m, [3000.0, 500.0, 150.0, 40.0]);
        assert!(p.impostors);
        assert_eq!((p.impostor_from_m, p.impostor_to_m), (100.0, 140.0));
        assert_eq!(coverage_m(&config, 2), 1024.0);
        // Without impostors the trees are models to the vegetation range, as in M4.6.
        let models_only = LightingParams {
            impostor_range_m: 0.0,
            ..lighting
        };
        let p = params(&config, &models_only, &flora);
        assert!(!p.impostors);
        assert_eq!(p.range_m, [1000.0, 500.0, 150.0, 40.0]);
        let lighting = models_only;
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
