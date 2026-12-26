//! Ships on their way in: a job reads or makes the model, meshes and lights it, and sends it back
//! (D9).

use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, channel};
use std::time::Instant;

use vx_core::{CancelToken, FileWatcher, JobSystem, Priority};

use super::build::{BuiltShip, ShipError, build};
use super::model::ShipModel;
use crate::scene::world::STAGE_SHIPS;

/// Threads one build may take from the machine.
const BUILD_THREADS: usize = 4;

/// Reads the folder of an asset; runs in a job.
/// TODO(D83): `super::asset::load(dir)` once m5-assets is merged. Until then every folder holds
/// the test ship.
fn load(_dir: &Path) -> Result<ShipModel, ShipError> {
    Ok(super::testship::test_ship())
}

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
