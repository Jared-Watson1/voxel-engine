//! Ships on their way in: a job reads or makes the model, meshes and lights it, and sends it back
//! (D9).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::time::Instant;

use glam::Vec3;
use vx_core::{Budgets, CancelToken, FileWatcher, JobSystem, Priority};
use vx_physics::Physics;
use vx_render::{CheckedShip, ShipHandle};

use super::aboard::arrange;
use super::asset::load;
use super::build::{BuiltShip, ShipError, build};
use super::door::DoorState;
use super::field::HullField;
use super::fleet::{Body, Ship, ShipFacts, ShipMeshes, Ships, ms_since, stands_only};
use super::model::ShipModel;
use crate::scene::world::STAGE_SHIPS;

/// Threads one build may take from the machine.
const BUILD_THREADS: usize = 4;

/// Quiet after the last change of an asset's files before it is built again: a tool writes several.
const SETTLE_S: f64 = 0.3;

/// A model with everything made from it.
pub(super) struct Ready {
    pub model: ShipModel,
    mesh: CheckedShip,
    field: HullField,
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
        let make = || -> Result<Box<Ready>, String> {
            let model = model().map_err(|e| e.to_string())?;
            let BuiltShip { mesh, field } = build(&model, threads).map_err(|e| e.to_string())?;
            Ok(Box::new(Ready {
                model,
                mesh: CheckedShip::new(mesh).map_err(|e| e.to_string())?,
                field,
                build_ms: ms_since(begin),
            }))
        };
        let ready = make();
        // The ship may be gone by now.
        let _ = tx.send(Delivery { ready, watcher });
    };
    // Behind the edits and the chunks at the player's feet, before the far ones.
    jobs.spawn(STAGE_SHIPS, Priority::streaming(4), CancelToken::new(), job);
    rx
}

pub(super) fn build_asset(jobs: &JobSystem, dir: &Path) -> Receiver<Delivery> {
    let source = dir.to_path_buf();
    start_build(jobs, Some(dir.to_path_buf()), move || load(&source))
}

/// Frees what a build made in a job: that much memory takes up to 2.5 ms.
fn give_back(jobs: &JobSystem, made: impl Send + 'static) {
    let job = move |_: &CancelToken| drop(made);
    let last = Priority::streaming(4);
    jobs.spawn(STAGE_SHIPS, last, CancelToken::new(), job);
}

impl Ships {
    /// Takes in what the build jobs have finished and starts those that changed files ask for.
    /// At most one mesh moves on to the GPU, a part of it, because a whole one is up to 20 MB: its
    /// place is made in one frame, it is copied in the next ones, and in the last of them the ship
    /// is there.
    pub(crate) fn poll(&mut self, jobs: &JobSystem, dt_s: f64, meshes: &mut impl ShipMeshes) {
        profiling::scope!("ships poll");
        let span = self.begin_span();
        for handle in self.to_free.drain(..) {
            meshes.free(handle);
        }
        for build in self.to_drop.drain(..) {
            give_back(jobs, build);
        }
        let mut uploads = false;
        for ship in &mut self.ships {
            if !uploads {
                let begin = Instant::now();
                uploads = ship.receive(jobs, meshes, &mut self.physics);
                if uploads {
                    self.spent.upload_ms += ms_since(begin);
                }
            }
            ship.follow_files(jobs, dt_s);
        }
        self.upload_ms_max = self.upload_ms_max.max(self.spent.upload_ms);
        self.spend(span);
    }
}

impl Ship {
    /// Takes a finished build one frame further; true when that worked on a mesh.
    fn receive(
        &mut self,
        jobs: &JobSystem,
        meshes: &mut impl ShipMeshes,
        physics: &mut Physics,
    ) -> bool {
        if let Some((ready, handle)) = self.arriving.take() {
            let most = Budgets::SHIP_UPLOAD_BYTES_PER_FRAME;
            if meshes.fill(handle, &ready.mesh, most) {
                let mesh = self.arrive(*ready, handle, meshes, physics);
                give_back(jobs, mesh);
            } else {
                self.arriving = Some((ready, handle));
            }
            return true;
        }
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
            Ok(ready) => ready,
            Err(e) => return self.fail(e),
        };
        let handle = meshes.begin(&ready.mesh);
        self.arriving = Some((ready, handle));
        true
    }

    /// The mesh is whole: from here on the ship is there, or shows its new art. Returns what is not
    /// needed any more.
    fn arrive(
        &mut self,
        ready: Ready,
        handle: ShipHandle,
        meshes: &mut impl ShipMeshes,
        physics: &mut Physics,
    ) -> CheckedShip {
        self.error = None;
        let mesh = ready.mesh.mesh();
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
        let field = Arc::new(ready.field);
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
        ready.mesh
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
        let is_coming = self.is_coming();
        let Some(asset) = &mut self.asset else { return };
        if asset.watcher.as_ref().is_some_and(|w| !w.poll().is_empty()) {
            asset.changed_for_s = Some(0.0);
        } else if let Some(s) = &mut asset.changed_for_s {
            *s += dt_s;
        }
        if !is_coming && asset.changed_for_s.is_some_and(|s| s >= SETTLE_S) {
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
