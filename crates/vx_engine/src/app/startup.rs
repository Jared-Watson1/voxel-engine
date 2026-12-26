//! The startup thread: the configs, the material textures, the atlas and everything derived from
//! it, built off the main thread (D9).

use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Instant;

use glam::DVec3;
use vx_core::{PlanetParams, QualityPreset, WorldConfig};
use vx_render::{MaterialTextures, PreparedMaterialTextures, PreparedStarCatalogue};
use vx_universe::{StartPlace, SystemConfig};
use vx_voxel::Material;
use vx_worldgen::{
    AtlasProgress, AtlasReport, AtlasStage, AtlasStats, PlanetAtlas, PlanetSampler, RiverCorridors,
    RockColumn, material_roughness, material_textures,
};

use crate::args::EngineArgs;
use crate::harness::river_walk::RiverWalk;
use crate::scene::RiverWater;
use crate::scene::rivers::RIVER_TILE_CELLS;
use crate::scene::sky::star_records;
use crate::scene::water_looks::WaterLooks;

/// Edge length of the generated material textures in texels.
const MATERIAL_TEXTURE_SIZE: u32 = 512;

// The terrain shader has a weight varying for material ids 0 to 12 only; a new material needs one
// more there first.
const _: () = assert!(Material::COUNT <= vx_render::TERRAIN_MATERIAL_IDS);

/// Start latitude in degrees when neither the command line nor `system.ron` gives a place.
const START_LATITUDE_DEG: f64 = 25.0;

/// Everything loaded off the main thread at startup (D9).
pub(super) struct Startup {
    pub(super) config: WorldConfig,
    pub(super) system: SystemConfig,
    pub(super) textures: PreparedMaterialTextures,
    /// The seeded star catalogue, bucketed here so the main thread only copies it (D43, rule 3).
    pub(super) stars: PreparedStarCatalogue,
    /// The planet atlas, loaded from the cache or built on the startup thread (D31).
    pub(super) atlas: Arc<PlanetAtlas>,
    pub(super) atlas_report: AtlasReport,
    pub(super) atlas_stats: AtlasStats,
    /// The provinces the terrain pass colours rock by (D67).
    pub(super) rock_provinces: vx_render::RockProvinces,
    /// Everything else derived from the atlas is built on the startup thread too, so the world
    /// swap does no heavy work on the main thread (rule 3): the sampler (its constructor walks
    /// every river), the GPU water map, the spawn direction (a ring search when the start is at
    /// sea).
    pub(super) sampler: Arc<PlanetSampler>,
    pub(super) water_map: vx_render::WaterLevelMap,
    pub(super) spawn_dir: DVec3,
    /// The river corridors in the renderer's vertex (D52) with the looks of the water bodies
    /// (D57), built on the startup thread after this result is sent, so the planet appears
    /// without waiting for them (34 s on one thread for the seed 1 planet).
    pub(super) rivers: Receiver<RiverWater>,
    /// The planet surface map (M4.8 A), loaded or baked on the startup thread after the
    /// corridors; nothing arrives with `--no-surface-map`.
    pub(super) surface_map: Receiver<vx_render::SurfaceMap>,
    /// `--river-walk`: the river beside the spawn, whose bank `spawn_dir` stands on.
    pub(super) river_walk: Option<RiverWalk>,
    /// The vegetation's models and scatter rules (D59), and the models packed for the GPU.
    pub(super) flora: Arc<vx_worldgen::Flora>,
    pub(super) vegetation_models: vx_render::PreparedVegetationModels,
    /// The planet's landmarks scored, named and ranked (D70).
    pub(super) discovery: Arc<vx_worldgen::Discovery>,
    pub(super) load_ms: f64,
}

/// The renderer's form of a planet's rock column (M4.8, `rock_tint` in `terrain.wgsl`).
pub(super) fn rock_palette(column: &RockColumn) -> vx_render::RockPalette {
    vx_render::RockPalette {
        bands: column
            .bands
            .iter()
            .map(|b| (b.colour, b.thickness_m as f32))
            .collect(),
        datum_radius_m: column.datum_radius_m as f32,
        warp_m: column.warp_m as f32,
        warp_wavelength_m: column.warp_wavelength_m as f32,
        warp_axis: column.warp_axis.as_vec3().to_array(),
        edge_m: column.edge_m as f32,
        dip: column.dip as f32,
        dip_axis: column.dip_axis.as_vec3().to_array(),
    }
}

/// The renderer's form of the atlas's provinces and their columns (D67): copies of the
/// province grid and the columns, made on the startup thread (rule 3).
fn rock_provinces(atlas: &PlanetAtlas) -> vx_render::RockProvinces {
    vx_render::RockProvinces {
        cells: atlas.cells_per_face(),
        ids: atlas.province_layers(),
        columns: atlas
            .provinces()
            .iter()
            .map(|p| rock_palette(&p.rock_column))
            .collect(),
        radius_m: atlas.radius_m() as f32,
    }
}

/// Wall time of the startup thread's stages, for the log (the startup is the wait before the
/// planet appears).
struct StageTimes {
    last: Instant,
    stages: Vec<(&'static str, f64)>,
}

impl StageTimes {
    fn new() -> Self {
        Self {
            last: Instant::now(),
            stages: Vec::new(),
        }
    }

    fn mark(&mut self, name: &'static str) {
        let now = Instant::now();
        self.stages
            .push((name, (now - self.last).as_secs_f64() * 1.0e3));
        self.last = now;
    }

    fn report(&self) -> String {
        self.stages
            .iter()
            .map(|(name, ms)| format!("{name} {ms:.0} ms"))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// Loads the world and system configs, generates the material textures and the star catalogue
/// and loads or builds the atlas on a thread, so the main thread never reads a file or runs
/// generation (D9).
pub(super) fn spawn_startup(
    args: &EngineArgs,
    automatic_quality: QualityPreset,
    world_path: &std::path::Path,
    system_path: &std::path::Path,
    tx: Sender<Result<Startup, String>>,
    progress: Arc<AtlasProgress>,
    bc: bool,
) {
    let args = args.clone();
    let world_path = world_path.to_path_buf();
    let system_path = system_path.to_path_buf();
    let spawned = std::thread::Builder::new()
        .name("vx-startup".into())
        .spawn(move || {
            let start = Instant::now();
            let mut stages = StageTimes::new();
            let result = (|| {
                let read = |path: &std::path::Path| {
                    std::fs::read_to_string(path)
                        .map_err(|e| format!("reading {}: {e}", path.display()))
                };
                let config = parse_config(&read(&world_path)?, &args, automatic_quality)?;
                let preset = args
                    .planet
                    .as_deref()
                    .map(|name| {
                        PlanetParams::load_preset_from(&args.assets_dir, name)
                            .map_err(|e| format!("planet preset {name}: {e}"))
                    })
                    .transpose()?;
                let system = parse_system(&read(&system_path)?, &args, preset.as_ref())?;
                if let Some(name) = &args.planet {
                    let p = &system.planet.params;
                    tracing::info!(
                        "planet preset {name}: gravity {} m/s^2, relief {:.0} m, age {} Gyr, \
                         activity {}",
                        p.surface_gravity_m_s2,
                        p.effective_relief_m(),
                        p.age_gyr,
                        p.tectonic_activity
                    );
                }
                stages.mark("config");
                let generated = material_textures(config.seed, MATERIAL_TEXTURE_SIZE);
                let layer_means = vx_worldgen::material_layer_means(&generated);
                let textures = MaterialTextures {
                    size: generated.size,
                    layers: generated.layers,
                    roughness: material_roughness().to_vec(),
                }
                .prepare()?;
                stages.mark("textures");
                let stars =
                    PreparedStarCatalogue::new(&star_records(config.seed, &config.lighting));
                stages.mark("stars");
                progress.set(AtlasStage::Plates, 0);
                let cache_dir = if args.no_atlas_cache {
                    None
                } else {
                    args.atlas_dir
                        .clone()
                        .or_else(PlanetAtlas::default_cache_dir)
                };
                let (atlas, atlas_report) = PlanetAtlas::load_or_build(
                    cache_dir.as_deref(),
                    config.seed,
                    &system.planet.params,
                    std::thread::available_parallelism().map_or(1, |n| n.get()),
                    &progress,
                );
                progress.set(AtlasStage::Done, 100);
                stages.mark("atlas");
                let atlas = Arc::new(atlas);
                let params = system.planet.params;
                let atlas_stats = atlas.stats();
                let rock_provinces = rock_provinces(&atlas);
                let sampler = Arc::new(PlanetSampler::new(
                    config.seed,
                    &params,
                    config.voxel_size_m,
                    Arc::clone(&atlas),
                ));
                stages.mark("sampler");
                let water_map = crate::scene::water_looks::water_level_map(&atlas);
                stages.mark("water map");
                let mut spawn_dir = spawn_direction(&args, system.start, &sampler);
                let mut river_walk = None;
                if args.river_walk {
                    match RiverWalk::start(&atlas, spawn_dir, sampler.radius_m()) {
                        Some((walk, bank)) => {
                            tracing::info!(
                                "river walk: start {:.1} km from the requested place",
                                (bank - spawn_dir).length() * sampler.radius_m() / 1000.0
                            );
                            spawn_dir = bank;
                            river_walk = Some(walk);
                        }
                        None => return Err("river walk: no river to walk beside".to_string()),
                    }
                }
                stages.mark("spawn");
                // The far trees each level scatters follow the octree's radius (M4.8 V).
                let flora = Arc::new(
                    vx_worldgen::Flora::new(config.seed, &params.flora)
                        .with_draw_radius(config.lod_radius_chunks, config.voxel_size_m),
                );
                let vegetation_models = crate::scene::vegetation::prepare_models(&flora)?;
                stages.mark("flora");
                let discovery = Arc::new(vx_worldgen::Discovery::new(&atlas, &params, config.seed));
                stages.mark("discovery");
                tracing::info!("startup stages: {}", stages.report());
                let (tiles_tx, tiles_rx) = channel();
                let (map_tx, map_rx) = channel();
                let map_job = (!args.no_surface_map).then_some((layer_means, cache_dir, map_tx));
                let rivers = (Arc::clone(&sampler), tiles_tx, map_job);
                let startup = Startup {
                    config,
                    system,
                    textures,
                    stars,
                    atlas,
                    atlas_report,
                    atlas_stats,
                    rock_provinces,
                    sampler,
                    water_map,
                    spawn_dir,
                    rivers: tiles_rx,
                    surface_map: map_rx,
                    river_walk,
                    flora,
                    vegetation_models,
                    discovery,
                    load_ms: start.elapsed().as_secs_f64() * 1.0e3,
                };
                Ok((startup, rivers))
            })();
            // A closed receiver means the app is shutting down.
            match result {
                Ok((startup, (sampler, tiles_tx, map_job))) => {
                    if tx.send(Ok(startup)).is_err() {
                        return;
                    }
                    let begin = Instant::now();
                    let corridors = RiverCorridors::new(Arc::clone(&sampler), RIVER_TILE_CELLS);
                    let indexed_ms = begin.elapsed().as_secs_f64() * 1.0e3;
                    let looks = WaterLooks::new(sampler.atlas());
                    let (worst, mean) = looks.quantisation_error();
                    let [s, g, t, a] = looks.lake_weights();
                    tracing::info!(
                        "water looks: {} river palette entries, mix error {mean:.1} / 255 mean \
                         and {worst} / 255 at worst; the lakes hold {s:.2} sediment, {g:.2} \
                         glacial, {t:.2} tannin, {a:.2} algae",
                        looks.palette().len()
                    );
                    tracing::info!(
                        "river corridors: {} candidate tiles indexed in {indexed_ms:.0} ms, looks \
                         {:.0} ms more; tiles build near the camera",
                        corridors.tiles().len(),
                        begin.elapsed().as_secs_f64() * 1.0e3 - indexed_ms
                    );
                    let _ = tiles_tx.send((Arc::new(corridors), Arc::new(looks)));
                    if let Some((layer_means, cache_dir, map_tx)) = map_job {
                        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
                        let map = crate::scene::surface_map::load_or_bake(
                            &sampler,
                            layer_means,
                            cache_dir.as_deref(),
                            bc,
                            threads,
                        );
                        let _ = map_tx.send(map);
                    }
                }
                Err(e) => {
                    let _ = tx.send(Err(e));
                }
            }
        });
    if let Err(e) = spawned {
        tracing::error!("could not spawn the startup thread: {e}");
    }
}

/// The direction of a latitude and longitude. Body fixed axes: +Y north, +X the prime meridian,
/// east towards -Z (vx_universe).
pub(super) fn direction_at(latitude_deg: f64, longitude_deg: f64) -> DVec3 {
    let (lat, lon) = (latitude_deg.to_radians(), longitude_deg.to_radians());
    DVec3::new(lat.cos() * lon.cos(), lat.sin(), -lat.cos() * lon.sin()).normalize()
}

/// The direction the game starts over. A requested latitude and longitude moves to the nearest
/// dry atlas land above the beach (D32) when the true ground there is under the sea or a lake.
/// Without a request it is the configured start place, moved to the nearest continent when it is
/// at sea or on an island (D73). The orbit view (`--altitude`) keeps the direction. Runs on the
/// startup thread (the land search can visit every node of a face).
fn spawn_direction(args: &EngineArgs, start: Option<StartPlace>, sampler: &PlanetSampler) -> DVec3 {
    let requested = args.latitude_deg.is_some() || args.longitude_deg.is_some();
    let start = start.filter(|_| !requested);
    let dir = match start {
        Some(s) => direction_at(s.latitude_deg, s.longitude_deg),
        None => direction_at(
            args.latitude_deg.unwrap_or(START_LATITUDE_DEG),
            args.longitude_deg.unwrap_or(0.0),
        ),
    };
    if args.altitude_km.is_some() {
        return dir;
    }
    let above_m = sampler.params().terrain.beach_height_m + 1.0;
    let ground_m = sampler.height_m(dir);
    let flooded = sampler
        .water_level_m(dir)
        .is_some_and(|w| w > ground_m - 1.0);
    let dry = ground_m >= 1.0 && !flooded;
    let atlas = sampler.atlas();
    let mainland = (!requested)
        .then(|| atlas.nearest_mainland(dir, above_m))
        .flatten();
    let land = match mainland {
        Some(land) => land,
        None if dry => return dir,
        None => atlas.nearest_land(dir, above_m),
    };
    // The atlas node under a dry start can be a river or a shore: the start stays where it is
    // when its continent begins within a cell or two.
    let cell = std::f64::consts::FRAC_PI_2 / f64::from(sampler.params().atlas.cells_per_face);
    if dry && (land - dir).length() < 2.0 * cell {
        return dir;
    }
    if (land - dir).length() > 1.0e-9 {
        tracing::info!(
            "start moved to the nearest {}, {:.1} km away",
            if mainland.is_some() {
                "continent"
            } else {
                "land"
            },
            (land - dir).length() * sampler.radius_m() / 1000.0
        );
    }
    land
}

/// Parses the world config text with its quality preset (`--quality`, else the file's, else
/// `automatic`, M4.7) and applies the one run overrides, validating the result.
pub(super) fn parse_config(
    text: &str,
    args: &EngineArgs,
    automatic: QualityPreset,
) -> Result<WorldConfig, String> {
    let mut config = WorldConfig::from_ron_str_with_quality(text, args.quality, automatic)
        .map_err(|e| e.to_string())?;
    if let Some(r) = args.render_scale {
        config.display.render_scale = r;
    }
    if args.dynamic_resolution {
        config.display.dynamic_resolution = true;
    }
    if let Some(t) = args.frame_time_target_ms {
        config.display.frame_time_target_ms = t;
    }
    if let Some(v) = args.voxel_size_m {
        config.voxel_size_m = v;
    }
    if let Some(s) = args.seed {
        config.seed = s;
    }
    if let Some(r) = args.lod_radius_chunks {
        config.lod_radius_chunks = r;
    }
    if let Some(l) = args.lod_levels {
        config.lod_levels = l;
    }
    if let Some(s) = args.lod_lead_s {
        config.lod_lead_s = s;
    }
    if let Some(s) = args.lod_fade_s {
        config.lod_fade_s = s;
    }
    config.validate().map_err(|e| e.to_string())?;
    Ok(config)
}

/// Parses the system config text, puts the planet preset in place of its planet block (D69) and
/// applies the planet radius override, validating the result (the moon's clearance of the
/// preset's atmosphere and its Hill sphere included).
pub(super) fn parse_system(
    text: &str,
    args: &EngineArgs,
    preset: Option<&PlanetParams>,
) -> Result<SystemConfig, String> {
    let mut system = SystemConfig::from_ron_str(text).map_err(|e| e.to_string())?;
    if let Some(preset) = preset {
        system.planet.params = *preset;
    }
    if let Some(r) = args.radius_km {
        system.planet.params = system.planet.params.with_radius_km(r);
    }
    system.validate().map_err(|e| e.to_string())?;
    Ok(system)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::SceneDesc;

    fn args(flags: &str) -> EngineArgs {
        EngineArgs::parse_with(
            flags.split_whitespace().map(String::from),
            "",
            &mut |_, _| Ok(false),
        )
        .expect("known flags")
        .expect("no help flag")
    }

    const WORLD: &str = include_str!("../../../../assets/config/world.ron");
    const SYSTEM: &str = include_str!("../../../../assets/config/system.ron");

    #[test]
    fn a_broken_config_is_an_error_not_a_world() {
        let args = args("");
        assert!(parse_config(WORLD, &args, QualityPreset::High).is_ok());
        assert!(parse_system(SYSTEM, &args, None).is_ok());
        for broken in [
            "(seed: ",
            "(sed: 7)",
            "(seed: \"seven\")",
            "(voxel_size_m: -1.0)",
        ] {
            let parsed = parse_config(broken, &args, QualityPreset::High);
            assert!(parsed.is_err_and(|e| !e.is_empty()), "{broken}");
        }
        assert!(parse_system("(planet: ", &args, None).is_err());
    }

    /// The planet of the game stands between the files and the flags. The parsers run again on
    /// every edit of a file, so a file saved while playing cannot take its place.
    #[test]
    fn the_scene_of_the_game_beats_the_files_and_loses_to_the_flags() {
        let desc = SceneDesc {
            seed: Some(7),
            radius_km: Some(20.0),
            lod_levels: Some(8),
        };
        let resolved = |args: &EngineArgs| {
            let config = parse_config(WORLD, args, QualityPreset::High).expect("a valid world");
            let system = parse_system(SYSTEM, args, None).expect("a valid system");
            (
                config.seed,
                system.planet.params.radius_km,
                config.lod_levels,
            )
        };
        let files = resolved(&args(""));
        assert_ne!(files, (7, 20.0, 8));
        assert_eq!(resolved(&args("").with_scene(SceneDesc::default())), files);
        assert_eq!(resolved(&args("").with_scene(desc)), (7, 20.0, 8));
        let flags = args("--seed 9 --radius-km 50 --lod-levels 10");
        assert_eq!(resolved(&flags.with_scene(desc)), (9, 50.0, 10));
    }
}
