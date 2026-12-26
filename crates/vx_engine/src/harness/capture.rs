use std::collections::VecDeque;
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::mpsc::Sender;
use std::time::{SystemTime, UNIX_EPOCH};

use vx_render::CapturedImage;

pub type CaptureOutcome = Result<PathBuf, String>;

/// Where F12 screenshots go when no path was given.
pub fn default_path() -> PathBuf {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    PathBuf::from("target/screenshots").join(format!("vx-{secs}.png"))
}

/// Encodes and writes the PNG on its own thread (D9) and reports the outcome on `tx`.
pub fn spawn_write(image: CapturedImage, path: PathBuf, tx: Sender<CaptureOutcome>) {
    let spawned = std::thread::Builder::new()
        .name("vx-capture".into())
        .spawn(move || {
            let outcome = write_png(&image, &path).map(|()| path);
            // A closed receiver means the app is shutting down.
            let _ = tx.send(outcome);
        });
    if let Err(e) = spawned {
        tracing::error!("could not spawn the capture writer: {e}");
    }
}

fn write_png(image: &CapturedImage, path: &Path) -> Result<(), String> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| format!("creating {}: {e}", dir.display()))?;
    }
    let file = File::create(path).map_err(|e| format!("creating {}: {e}", path.display()))?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), image.width, image.height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    writer
        .write_image_data(&image.rgba)
        .map_err(|e| e.to_string())?;
    writer.finish().map_err(|e| e.to_string())
}

/// The screenshots asked for. The renderer takes one at a time, so a second request waits for the
/// first to arrive instead of being lost.
#[derive(Debug, Default)]
pub struct CaptureQueue {
    waiting: VecDeque<PathBuf>,
    in_flight: Option<PathBuf>,
    /// Images whose file the writer thread has not reported yet.
    writing: usize,
}

impl CaptureQueue {
    /// Asks for a screenshot at `path`, or at [`default_path`].
    pub fn push(&mut self, path: Option<PathBuf>) {
        self.waiting.push_back(path.unwrap_or_else(default_path));
    }

    /// Starts the next screenshot when none is in flight. `request` asks the renderer; a request
    /// it refuses is logged and dropped.
    pub fn start_next(&mut self, mut request: impl FnMut() -> Result<(), String>) {
        while self.in_flight.is_none() {
            let Some(path) = self.waiting.pop_front() else {
                return;
            };
            match request() {
                Ok(()) => self.in_flight = Some(path),
                Err(e) => tracing::error!("screenshot unavailable: {e}"),
            }
        }
    }

    /// The image of the screenshot in flight arrived: where it goes.
    pub fn arrived(&mut self) -> PathBuf {
        self.writing += 1;
        self.in_flight.take().unwrap_or_else(default_path)
    }

    /// A writer thread reported, whether the file was written or not.
    pub fn written(&mut self) {
        self.writing = self.writing.saturating_sub(1);
    }

    /// Nothing is waiting, in flight or being written.
    pub fn is_idle(&self) -> bool {
        self.waiting.is_empty() && self.in_flight.is_none() && self.writing == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_requests_in_a_row_both_arrive_in_order() {
        let mut busy = false;
        let mut queue = CaptureQueue::default();
        let mut started = Vec::new();
        let frame = |queue: &mut CaptureQueue, busy: &mut bool, path: Option<&str>| {
            if let Some(p) = path {
                queue.push(Some(PathBuf::from(p)));
            }
            queue.start_next(|| {
                if std::mem::replace(busy, true) {
                    Err("a capture is already in flight".into())
                } else {
                    Ok(())
                }
            });
        };
        // Frame 1 asks for a, frame 2 for b while a is still being read back.
        frame(&mut queue, &mut busy, Some("a.png"));
        frame(&mut queue, &mut busy, Some("b.png"));
        assert!(busy && !queue.is_idle());
        started.push(queue.arrived());
        busy = false;
        frame(&mut queue, &mut busy, None);
        assert!(busy);
        started.push(queue.arrived());
        assert_eq!(started, [PathBuf::from("a.png"), PathBuf::from("b.png")]);
        assert!(!queue.is_idle(), "two files are still being written");
        queue.written();
        queue.written();
        assert!(queue.is_idle());
    }

    #[test]
    fn a_refused_request_is_dropped_and_the_next_one_tried() {
        let mut queue = CaptureQueue::default();
        queue.push(Some("a.png".into()));
        queue.push(Some("b.png".into()));
        let mut calls = 0;
        queue.start_next(|| {
            calls += 1;
            if calls == 1 { Err("no".into()) } else { Ok(()) }
        });
        assert_eq!(queue.arrived(), PathBuf::from("b.png"));
        queue.written();
        assert!(queue.is_idle());
    }
}
