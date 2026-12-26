//! The planet scene: the voxel world with its edits, rivers and vegetation, the sky, the air and
//! the shadows over it, and how it is exposed and resolved.

pub mod edits;
pub mod exposure;
pub mod local_air;
pub mod resolution;
pub mod rivers;
pub mod shadows;
pub mod sky;
pub mod surface_map;
pub mod vegetation;
pub mod water_looks;
pub mod world;

use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError};

use glam::DVec3;
use vx_core::{JobSystem, PlanetParams, Weather, WorldConfig, WorldPos};
use vx_render::{Renderer, SurfaceMap};
use vx_universe::SystemConfig;
use vx_voxel::Brush;
use vx_worldgen::{Discovery, Flora, PlanetSampler, RiverCorridors};

use crate::control::camera::FlyCamera;
use crate::ship::around::Terrain;
use local_air::LocalAir;
use rivers::{RiverCull, RiverSet};
use sky::Sky;
use water_looks::WaterLooks;
use world::{StreamView, World, WorldStats};

/// The planet's river corridors, built a tile at a time near the camera (D52), and the looks of
/// the water bodies (D57), whose palette the corridor vertices index; made on the startup thread.
pub type RiverWater = (Arc<RiverCorridors>, Arc<WaterLooks>);

/// What a [`PlanetScene`] is made from, all of it built off the main thread (D9).
pub struct SceneParts {
    pub config: WorldConfig,
    pub sampler: Arc<PlanetSampler>,
    pub flora: Arc<Flora>,
    pub discovery: Arc<Discovery>,
    /// The sky over the planet; a rebuilt world takes it from the scene it replaces, so the
    /// clock and the warp go on.
    pub sky: Sky,
    pub jobs: JobSystem,
    /// The corridors and the water looks, which follow the world by up to a minute.
    pub rivers: Receiver<RiverWater>,
    /// The surface map (M4.8 A), `None` for a run without one.
    pub surface_map: Option<Receiver<SurfaceMap>>,
    /// The state of the local air to hold whatever the climate (D60).
    pub weather: Option<Weather>,
}

/// A planet and all that belongs to it: the voxel world, the sky, the rivers, the local air and
/// the table of its landmarks. It exists once the startup thread has handed over a world.
pub struct PlanetScene {
    world: World,
    sky: Sky,
    rivers: RiverSet,
    air: LocalAir,
    discovery: Arc<Discovery>,
    jobs: JobSystem,
    /// The river corridors and water looks while the startup thread still builds them.
    pending_rivers: Option<Receiver<RiverWater>>,
    /// The surface map until it arrives from the startup thread (M4.8 A).
    pending_surface_map: Option<Receiver<SurfaceMap>>,
}

impl PlanetScene {
    /// A scene with nothing resident yet, streaming around `camera_m`.
    pub(crate) fn new(parts: SceneParts, camera_m: DVec3) -> Self {
        let mut world = World::new(parts.config, parts.sampler, parts.jobs.clone(), camera_m);
        world.set_flora(parts.flora);
        Self {
            world,
            sky: parts.sky,
            rivers: RiverSet::default(),
            air: LocalAir::new(parts.weather),
            discovery: parts.discovery,
            jobs: parts.jobs,
            pending_rivers: Some(parts.rivers),
            pending_surface_map: parts.surface_map,
        }
    }

    /// Takes the surface map and the river corridors once the startup thread has built them.
    /// True when the corridors arrived in this call.
    pub(crate) fn poll_pending(&mut self, renderer: &mut Renderer) -> bool {
        if let Some(rx) = &self.pending_surface_map {
            match rx.try_recv() {
                Ok(map) => {
                    renderer.set_surface_map(&map);
                    self.pending_surface_map = None;
                }
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => {
                    tracing::error!("the surface map was not built");
                    self.pending_surface_map = None;
                }
            }
        }
        let Some(rx) = &self.pending_rivers else {
            return false;
        };
        match rx.try_recv() {
            Ok((corridors, looks)) => {
                looks.install(renderer);
                self.rivers = RiverSet::from_corridors(corridors, looks, self.jobs.clone());
                self.pending_rivers = None;
                true
            }
            Err(TryRecvError::Empty) => false,
            Err(TryRecvError::Disconnected) => {
                tracing::error!("the river corridors were not indexed");
                self.pending_rivers = None;
                false
            }
        }
    }

    /// Advances the simulation clock by `dt_s` of real time under its warp; a call of its own
    /// because the frame moves the camera between the sky and [`PlanetScene::update`].
    pub(crate) fn advance_sky(&mut self, dt_s: f64) {
        self.sky.advance(dt_s);
    }

    /// Streams the world and the rivers around the camera and follows the local air for `dt_s`
    /// of real time.
    pub(crate) fn update(&mut self, camera: &FlyCamera, dt_s: f64, renderer: &mut Renderer) {
        let rebases_before = self.world.stats().rebases;
        let view = StreamView::new(
            camera.forward(),
            f64::from(camera.projection.fov_y_rad),
            f64::from(camera.projection.aspect),
        );
        self.world.update(camera.position, view, renderer);
        let rebased = self.world.stats().rebases != rebases_before;
        let cull = RiverCull::new(
            camera.position.m,
            camera.view_proj(),
            self.occluder_radius_m(),
        );
        self.rivers
            .update(&cull, self.world.origin(), rebased, renderer);
        let air = self
            .air
            .update(&self.world, &self.sky, camera.position.m, dt_s);
        renderer.set_air(&air);
    }

    /// True once the world has settled, the rivers and the surface map are in and every river
    /// tile in range is resident.
    pub(crate) fn is_settled(&self) -> bool {
        self.world.is_settled()
            && self.pending_rivers.is_none()
            && self.pending_surface_map.is_none()
            && self.rivers.is_complete()
    }

    /// True while the startup thread still builds the river corridors.
    pub(crate) fn rivers_pending(&self) -> bool {
        self.pending_rivers.is_some()
    }

    /// The first solid point from `from` along `dir` within `max_m`.
    pub fn raycast(&self, from: WorldPos, dir: DVec3, max_m: f64) -> Option<DVec3> {
        self.world.raycast(from, dir, max_m)
    }

    /// Applies an edit and returns the number of chunks it changes, see `World::apply_brush`.
    pub fn apply_brush(&mut self, brush: &Brush) -> usize {
        self.world.apply_brush(brush)
    }

    /// Height of `p` above the terrain under it (full detail height, no edits).
    pub fn altitude_m(&self, p: DVec3) -> f64 {
        self.world.altitude_m(p)
    }

    /// The resident signed distance field at `p`, see `World::distance_m_at`.
    pub fn distance_m_at(&self, p: DVec3) -> f64 {
        self.world.distance_m_at(p)
    }

    pub fn planet(&self) -> &PlanetParams {
        self.world.planet()
    }

    pub fn config(&self) -> &WorldConfig {
        self.world.config()
    }

    /// The generated planet; a job that reads it takes a clone.
    pub fn sampler(&self) -> &Arc<PlanetSampler> {
        self.world.sampler()
    }

    /// What the ships' flight reads.
    pub(crate) fn terrain(&self) -> Terrain<'_> {
        Terrain {
            sampler: self.world.sampler(),
            planet: self.world.planet(),
            config: self.world.config(),
            edits: self.world.edits(),
            jobs: &self.jobs,
        }
    }

    /// What grows on it.
    pub fn flora(&self) -> Option<&Arc<Flora>> {
        self.world.flora()
    }

    pub fn sky(&self) -> &Sky {
        &self.sky
    }

    pub fn sky_mut(&mut self) -> &mut Sky {
        &mut self.sky
    }

    /// The planet's landmarks scored, named and ranked (D70).
    pub fn discovery(&self) -> &Arc<Discovery> {
        &self.discovery
    }

    pub(crate) fn rivers(&self) -> &RiverSet {
        &self.rivers
    }

    pub(crate) fn stats(&self) -> &WorldStats {
        self.world.stats()
    }

    /// Starts the peaks of [`PlanetScene::stats`] over, for a measurement.
    pub(crate) fn reset_peaks(&mut self) {
        self.world.reset_peaks();
    }

    /// The local air for the overlay, once it has been sampled.
    pub(crate) fn air_label(&self) -> Option<String> {
        self.air.label(&self.world)
    }

    /// The sphere the terrain never dips below, for the terrain and river horizon tests.
    pub(crate) fn occluder_radius_m(&self) -> f64 {
        self.world.sampler().shell_m().0
    }

    /// The render origin in body fixed metres, see [`World::origin`].
    pub(crate) fn origin(&self) -> DVec3 {
        self.world.origin()
    }

    /// Moves the render origin to a camera placed before any mesh exists, see
    /// [`World::set_origin`].
    pub(crate) fn set_origin(&mut self, origin: DVec3) {
        self.world.set_origin(origin);
    }

    /// True when `config` and `planet` give this same world and differ at most in how it is
    /// drawn, which [`PlanetScene::set_look`] takes.
    pub(crate) fn matches(&self, config: &WorldConfig, planet: &PlanetParams) -> bool {
        self.world.config_matches(config) && self.world.planet_matches(planet)
    }

    /// Takes the lighting, quality and display of `config` and the atmosphere of `planet`.
    pub(crate) fn set_look(&mut self, config: &WorldConfig, planet: &PlanetParams) {
        self.world.set_look(config.lighting, planet.atmosphere);
        self.world.set_display(config.quality, config.display);
    }

    /// Takes a changed star system (an edit of the orbit or the moon). The clock and the warp
    /// go on, so the sun does not jump.
    pub(crate) fn set_system(&mut self, system: SystemConfig) {
        if *self.sky.config() == system {
            return;
        }
        let mut sky = Sky::new(system);
        sky.set_time_s(self.sky.time_s());
        sky.set_warp(self.sky.warp());
        self.sky = sky;
    }

    /// The sky for the scene that replaces this one.
    pub(crate) fn into_sky(self) -> Sky {
        self.sky
    }

    /// Frees every GPU mesh of the world and the rivers; called before the scene is dropped.
    pub(crate) fn release(&mut self, renderer: &mut Renderer) {
        self.world.release(renderer);
        self.rivers.release(renderer);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::mpsc::channel;

    use vx_worldgen::PlanetAtlas;

    use super::*;

    /// A scene of a small placeholder planet with nothing resident.
    pub(crate) fn scene() -> PlanetScene {
        let mut params = PlanetParams {
            radius_km: 10.0,
            ..PlanetParams::default()
        };
        params.atlas.cells_per_face = 64;
        let config = WorldConfig::default();
        let atlas = PlanetAtlas::placeholder(config.seed, &params);
        scene_of(config, params, atlas, 1)
    }

    /// The scene of a planet with nothing resident.
    pub(crate) fn scene_of(
        config: WorldConfig,
        params: PlanetParams,
        atlas: PlanetAtlas,
        workers: usize,
    ) -> PlanetScene {
        let atlas = Arc::new(atlas);
        let discovery = Arc::new(Discovery::new(&atlas, &params, config.seed));
        let sampler = PlanetSampler::new(config.seed, &params, config.voxel_size_m, atlas);
        let parts = SceneParts {
            config,
            sampler: Arc::new(sampler),
            flora: Arc::new(Flora::new(config.seed, &params.flora)),
            discovery,
            sky: Sky::new(SystemConfig::default()),
            jobs: JobSystem::new(workers, &world::STAGE_NAMES),
            rivers: channel().1,
            surface_map: None,
            weather: None,
        };
        PlanetScene::new(parts, DVec3::Y * params.radius_m())
    }

    /// An edit of the star system while playing keeps the hour and the warp, and so does the
    /// sky a rebuilt world takes over.
    #[test]
    fn the_clock_and_the_warp_outlive_a_system_edit_and_the_world() {
        let mut scene = scene();
        scene.sky_mut().set_time_s(12_345.0);
        scene.sky_mut().set_warp(60.0);
        let mut system = *scene.sky().config();
        system.planet.params.surface_gravity_m_s2 += 0.5;
        scene.set_system(system);
        assert!(*scene.sky().config() == system);
        let sky = scene.into_sky();
        assert_eq!((sky.time_s(), sky.warp()), (12_345.0, 60.0));
    }
}
