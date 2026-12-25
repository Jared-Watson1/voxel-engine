//! The game's side of the vegetation (D59): the flora's models as the renderer draws them, and
//! the draw distances of each layer from the lighting configuration, held within the distance
//! the octree keeps the levels that scatter the layer.

use vx_core::flora::ground_drawn_at_most;
use vx_core::{LightingParams, PlanetParams, WorldConfig};
use vx_render::{PreparedVegetationModels, VegetationLod, VegetationModel, VegetationParams};
use vx_worldgen::Flora;

/// The boulders' share of `LightingParams::vegetation_range_m`.
const BOULDER_SHARE: f64 = 0.5;
/// Largest share of the main view's list the ground plants and shrubs may take together with the
/// whole circle around the camera in view (D74); the rest stays for the trees and boulders.
const GROUND_LIST_SHARE: f64 = 0.7;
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
    planet: &PlanetParams,
) -> VegetationParams {
    let flora = &planet.flora;
    let on = lighting.vegetation_range_m > 0.0;
    let wanted = [
        lighting.vegetation_range_m,
        BOULDER_SHARE * lighting.vegetation_range_m,
        if on { lighting.shrub_range_m } else { 0.0 },
        if on {
            lighting.ground_plant_range_m
        } else {
            0.0
        },
    ];
    let mut range_m: [f32; 4] =
        std::array::from_fn(|l| wanted[l].min(coverage_m(config, flora.max_levels[l])) as f32);
    let per_m2 =
        |layer: usize| flora.cover.min(1.0) / (flora.spacing_m[layer] * flora.spacing_m[layer]);
    let (shrub_full_m, ground_full_m) = full_distances_m(
        [per_m2(2), per_m2(3)],
        [lighting.shrub_full_m, lighting.ground_plant_full_m],
        [f64::from(range_m[2]), f64::from(range_m[3])],
    );
    // Plants of no range are not wanted at all, so the terrain does not draw them either.
    let shown_per_m2 = |layer: usize| {
        if wanted[layer] > 0.0 {
            per_m2(layer)
        } else {
            0.0
        }
    };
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
        shrub_full_m: shrub_full_m as f32,
        ground_full_m: ground_full_m as f32,
        shrubs_per_m2: shown_per_m2(2) as f32,
        ground_per_m2: shown_per_m2(3) as f32,
        plant_slope: (flora.slope_share * planet.terrain.rock_slope) as f32,
        drift_seed: vx_worldgen::flower_drift_seed(config.seed),
        ..VegetationParams::default()
    }
}

/// The distances within which every shrub and every ground plant is drawn, shortened together
/// until the plants all around the camera fit their share of the visible list: a list that
/// overflowed would drop whole models, a shorter distance only thins sooner (D74).
fn full_distances_m(per_m2: [f64; 2], full_m: [f64; 2], range_m: [f64; 2]) -> (f64, f64) {
    let room = GROUND_LIST_SHARE * f64::from(vx_render::MAIN_REGION);
    let mut scale = 1.0;
    let drawn = |scale: f64| -> f64 {
        (0..2)
            .map(|k| ground_drawn_at_most(per_m2[k], full_m[k] * scale, range_m[k]))
            .sum()
    };
    while drawn(scale) > room {
        scale *= 0.8;
    }
    (full_m[0] * scale, full_m[1] * scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use vx_core::FloraParams;

    #[test]
    fn ranges_follow_the_shares_within_the_octree_coverage() {
        let config = WorldConfig::default();
        let lighting = LightingParams::default();
        let flora = PlanetParams::default();
        let p = params(&config, &lighting, &flora);
        // At the defaults: trees as impostors to 3,000 m (level 4 covers 4,096 m), boulders 500
        // (level 1: 512), shrubs and ground plants 250 (level 0: 256).
        assert_eq!(p.range_m, [3000.0, 500.0, 250.0, 250.0]);
        assert_eq!((p.shrub_full_m, p.ground_full_m), (130.0, 65.0));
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
        assert_eq!(p.range_m, [1000.0, 500.0, 250.0, 250.0]);
        let lighting = models_only;
        let far = LightingParams {
            vegetation_range_m: *LightingParams::VEGETATION_RANGE_M.end(),
            ground_plant_range_m: *LightingParams::GROUND_PLANT_RANGE_M.end(),
            ..lighting
        };
        let p = params(&config, &far, &flora);
        assert_eq!(p.range_m[0], 1024.0);
        assert_eq!(p.range_m[3], 256.0);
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
    fn plants_of_no_range_are_not_drawn_by_the_terrain_either() {
        let per_m2 = |lighting: LightingParams| {
            let p = params(&WorldConfig::default(), &lighting, &PlanetParams::default());
            (p.shrubs_per_m2 > 0.0, p.ground_per_m2 > 0.0)
        };
        let lighting = LightingParams::default;
        assert_eq!(per_m2(lighting()), (true, true));
        assert_eq!(
            per_m2(LightingParams {
                shrub_range_m: 0.0,
                ..lighting()
            }),
            (false, true)
        );
        assert_eq!(
            per_m2(LightingParams {
                ground_plant_range_m: 0.0,
                ..lighting()
            }),
            (true, false)
        );
        assert_eq!(
            per_m2(LightingParams {
                vegetation_range_m: 0.0,
                ..lighting()
            }),
            (false, false)
        );
    }

    /// At both ends of every range the ground plants fit the list the cull writes (D74).
    #[test]
    fn the_ground_plants_never_overflow_the_visible_list() {
        let room = f64::from(vx_render::MAIN_REGION);
        for quality in vx_core::QualityPreset::ALL {
            let s = quality.settings();
            for spacing in [
                FloraParams::SPACING_RANGES_M.map(|r| *r.start()),
                FloraParams::default().spacing_m,
                FloraParams::SPACING_RANGES_M.map(|r| *r.end()),
            ] {
                for full in [
                    *LightingParams::GROUND_PLANT_FULL_RANGE_M.start(),
                    s.ground_plant_full_m,
                    *LightingParams::GROUND_PLANT_FULL_RANGE_M.end(),
                ] {
                    let config = WorldConfig {
                        lod_radius_chunks: *WorldConfig::LOD_RADIUS_RANGE_CHUNKS.end(),
                        ..WorldConfig::default()
                    };
                    let lighting = LightingParams {
                        ground_plant_range_m: *LightingParams::GROUND_PLANT_RANGE_M.end(),
                        ground_plant_full_m: full,
                        shrub_range_m: *LightingParams::GROUND_PLANT_RANGE_M.end(),
                        shrub_full_m: full,
                        ..LightingParams::default()
                    };
                    let mut planet = PlanetParams::default();
                    planet.flora.spacing_m = spacing;
                    planet.flora.cover = *FloraParams::COVER_RANGE.end();
                    let p = params(&config, &lighting, &planet);
                    let drawn: f64 = [
                        (p.shrubs_per_m2, p.shrub_full_m, p.range_m[2]),
                        (p.ground_per_m2, p.ground_full_m, p.range_m[3]),
                    ]
                    .iter()
                    .map(|&(n, f, r)| ground_drawn_at_most(n.into(), f.into(), r.into()))
                    .sum();
                    assert!(
                        drawn <= 0.71 * room,
                        "{quality} {spacing:?} {full}: {drawn}"
                    );
                    assert!(p.ground_full_m > 0.0);
                }
            }
        }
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
