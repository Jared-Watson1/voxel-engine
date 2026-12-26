//! Ships on their way in: a job reads or makes the model, meshes and lights it, and sends it back
//! (D9).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::time::Instant;

use glam::Vec3;
use vx_core::{CancelToken, FileWatcher, JobSystem, Priority};
use vx_physics::Physics;

use super::aboard::arrange;
use super::asset::load;
use super::build::{BuiltShip, ShipError, build};
use super::door::DoorState;
use super::fleet::{Body, Ship, ShipFacts, ShipMeshes, Ships, stands_only};
use super::model::ShipModel;
use crate::scene::world::STAGE_SHIPS;

/// Threads one build may take from the machine.
const BUILD_THREADS: usize = 4;

/// Quiet after the last change of an asset's files before it is built again: a tool writes several.
const SETTLE_S: f64 = 0.3;

/// A model with everything made from it.
pub(super) struct Ready {
    pub model: ShipModel,
    pub ship: BuiltShip,
    pub build_ms: f64,
}

/// What a build job sends back.
pub(super) struct Delivery {
    pub ready: Result<Box<Ready>, String>,
    /// Watches the files of an asset, from before they were read.
    pub watcher: Option<FileWatcher>,
}

pub(super) fn start_build(
    jobs: &JobSystem,
    asset: Option<PathBuf>,
    model: impl FnOnce() -> Result<ShipModel, ShipError> + Send + 'static,
) -> Receiver<Delivery> {
    let (tx, rx) = channel();
    let threads = jobs.worker_count().min(BUILD_THREADS);
    let job = move |_: &CancelToken| {
        // Watching begins before the reading, so no change falls between the two.
        let watcher = asset.and_then(|dir| watch(&dir));
        let begin = Instant::now();
        let ready = model().and_then(|model| {
            let ship = build(&model, threads)?;
            Ok(Box::new(Ready {
                model,
                ship,
                build_ms: begin.elapsed().as_secs_f64() * 1.0e3,
            }))
        });
        // The ship may be gone by now.
        let _ = tx.send(Delivery {
            ready: ready.map_err(|e| e.to_string()),
            watcher,
        });
    };
    // Behind the edits and the chunks at the player's feet, before the far ones.
    jobs.spawn(STAGE_SHIPS, Priority::streaming(4), CancelToken::new(), job);
    rx
}

pub(super) fn build_asset(jobs: &JobSystem, dir: &Path) -> Receiver<Delivery> {
    let source = dir.to_path_buf();
    start_build(jobs, Some(dir.to_path_buf()), move || load(&source))
}

impl Ships {
    /// Takes in what the build jobs have finished and starts those that changed files ask for.
    /// At most one mesh is uploaded, because one copies up to 20 MB.
    pub(crate) fn poll(&mut self, jobs: &JobSystem, dt_s: f64, meshes: &mut impl ShipMeshes) {
        profiling::scope!("ships poll");
        let begin = Instant::now();
        for handle in self.to_free.drain(..) {
            meshes.free(handle);
        }
        let mut uploaded = false;
        for ship in &mut self.ships {
            if !uploaded {
                uploaded = ship.receive(meshes, &mut self.physics);
            }
            ship.follow_files(jobs, dt_s);
        }
        self.spend(begin);
    }
}

impl Ship {
    /// Takes a finished build; true when it uploaded a mesh.
    fn receive(&mut self, meshes: &mut impl ShipMeshes, physics: &mut Physics) -> bool {
        let Some(building) = &self.building else {
            return false;
        };
        let delivery = match building.try_recv() {
            Ok(delivery) => delivery,
            Err(TryRecvError::Empty) => return false,
            Err(TryRecvError::Disconnected) => Delivery {
                ready: Err("the build ended without a ship".into()),
                watcher: None,
            },
        };
        self.building = None;
        if let (Some(asset), Some(watcher)) = (&mut self.asset, delivery.watcher) {
            asset.watcher = Some(watcher);
        }
        let ready = match delivery.ready {
            Ok(ready) => *ready,
            Err(e) => return self.fail(e),
        };
        profiling::scope!("ship upload");
        let mesh = &ready.ship.mesh;
        let handle = match meshes.upload(mesh) {
            Ok(handle) => handle,
            Err(e) => return self.fail(e),
        };
        self.error = None;
        let facts = ShipFacts {
            faces: mesh.indices.len() / 6,
            texels: mesh.light.lamps.len(),
            bytes: mesh.bytes(),
            build_ms: ready.build_ms,
        };
        tracing::info!(
            "ship {} built in {:.0} ms: {} faces, {:.1} MB",
            ready.model.name,
            facts.build_ms,
            facts.faces,
            facts.bytes as f64 / 1.0e6
        );
        let centre_m = Vec3::from_array(mesh.centre_m).as_dvec3();
        let radius_m = f64::from(mesh.radius_m);
        let model = ready.model;
        let field = Arc::new(ready.ship.field);
        let old = self.body.take();
        if let Some(old) = &old {
            meshes.free(old.mesh);
        }
        // New art leaves the flight alone.
        let stood = old
            .as_ref()
            .is_none_or(|old| stands_only(&old.model.physics));
        if old.is_none_or(|old| old.model.physics != model.physics) {
            self.take_off(&model, stood, physics);
        }
        self.doors.resize(model.doors.len(), DoorState::default());
        let (pieces, deck) = arrange(&model, &field, &self.doors, &self.state, &self.held);
        self.moved = false;
        self.water = None;
        self.body = Some(Body {
            model,
            field,
            mesh: handle,
            centre_m,
            radius_m,
            facts,
            pieces,
            deck,
        });
        true
    }

    /// Gives the physics a ship of this model. One that is built again goes on with its pose, its
    /// velocity, its load and its controls; it stops turning, its legs come out anew and its
    /// engines start over.
    ///
    /// A ship that did not fly before waits until the first step has found its ground.
    fn take_off(&mut self, model: &ShipModel, stood: bool, physics: &mut Physics) {
        let flown = physics.add_ship(model.physics.clone(), self.state.pose);
        if let Some(old) = self.flown.replace(flown) {
            let was = &self.state;
            physics.place(flown, was.pose, was.velocity_m_s);
            physics.load(flown, was.fuel_kg, was.cargo_kg);
            physics.remove_ship(old);
        }
        self.unpark();
        if let Some(trip) = &mut self.trip {
            trip.begin_again();
        }
        let mode = self.state.mode;
        let waits = !stands_only(&model.physics) && (stood || self.state.waits_for_ground);
        physics.hold(flown, waits);
        self.take_state(physics);
        self.state.mode = mode;
    }

    fn fail(&mut self, error: String) -> bool {
        tracing::error!("ship {} was not built: {error}", self.id.0);
        self.error = Some(error);
        false
    }

    /// Builds the asset again once its files have changed and come to rest.
    fn follow_files(&mut self, jobs: &JobSystem, dt_s: f64) {
        let Some(asset) = &mut self.asset else { return };
        if asset.watcher.as_ref().is_some_and(|w| !w.poll().is_empty()) {
            asset.changed_for_s = Some(0.0);
        } else if let Some(s) = &mut asset.changed_for_s {
            *s += dt_s;
        }
        if self.building.is_none() && asset.changed_for_s.is_some_and(|s| s >= SETTLE_S) {
            asset.changed_for_s = None;
            self.building = Some(build_asset(jobs, &asset.dir));
        }
    }
}

fn watch(dir: &Path) -> Option<FileWatcher> {
    let files: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|entry| Some(entry.ok()?.path()).filter(|p| p.is_file()))
        .collect();
    match FileWatcher::new(&files) {
        Ok(watcher) => Some(watcher),
        Err(e) => {
            tracing::warn!("no live reload of {}: {e}", dir.display());
            None
        }
    }
}
