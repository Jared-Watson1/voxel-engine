//! Dynamic resolution (M4.7): moves the render scale within
//! [`DisplayParams::RENDER_SCALE_RANGE`] to hold the measured GPU time per frame under a target.
//!
//! The GPU time is smoothed, and the scale changes at most once per [`SETTLE_FRAMES`] frames (a
//! change recreates the screen sized targets and the timings arrive a few frames late). Over the
//! target the scale drops at once by the square root of the time ratio (GPU time follows the
//! pixel count); it rises one [`STEP`] at a time, and only while the time stays under
//! [`RAISE_BELOW`] of the target, so the scale does not oscillate around the target.

use vx_core::DisplayParams;

/// Scales are multiples of this, so small noise in the timings does not resize the targets.
pub const STEP: f64 = 0.05;
/// Frames between changes, and before the first one.
pub const SETTLE_FRAMES: u32 = 45;
/// The scale rises only while the smoothed GPU time is under this share of the target.
pub const RAISE_BELOW: f64 = 0.8;
/// Weight of a new GPU time in the smoothed one.
const SMOOTHING: f64 = 0.1;

/// The controller's state.
#[derive(Debug, Clone, Copy)]
pub struct DynamicResolution {
    target_ms: f64,
    smoothed_ms: Option<f64>,
    frames: u32,
}

impl DynamicResolution {
    pub fn new(target_ms: f64) -> Self {
        Self {
            target_ms,
            smoothed_ms: None,
            frames: 0,
        }
    }

    pub fn target_ms(&self) -> f64 {
        self.target_ms
    }

    /// The smoothed GPU time the controller acts on.
    pub fn smoothed_ms(&self) -> Option<f64> {
        self.smoothed_ms
    }

    /// Takes one frame's GPU time (`None` when the frame was not timed) at the render scale
    /// `scale` and returns a new scale when it should change.
    pub fn update(&mut self, gpu_ms: Option<f64>, scale: f64) -> Option<f64> {
        if let Some(ms) = gpu_ms.filter(|ms| ms.is_finite() && *ms > 0.0) {
            self.smoothed_ms = Some(match self.smoothed_ms {
                Some(s) => s + (ms - s) * SMOOTHING,
                None => ms,
            });
        }
        self.frames += 1;
        if self.frames < SETTLE_FRAMES {
            return None;
        }
        let smoothed = self.smoothed_ms?;
        let range = DisplayParams::RENDER_SCALE_RANGE;
        let (lo, hi) = (*range.start(), *range.end());
        let next = if smoothed > self.target_ms {
            let wanted = scale * (self.target_ms / smoothed).sqrt();
            ((wanted / STEP).floor() * STEP).min(scale - STEP)
        } else if smoothed < self.target_ms * RAISE_BELOW {
            ((scale / STEP).round() + 1.0) * STEP
        } else {
            return None;
        };
        let next = next.clamp(lo, hi);
        if (next - scale).abs() < 1.0e-9 {
            return None;
        }
        // Timings measured at the old scale no longer apply.
        self.smoothed_ms = None;
        self.frames = 0;
        Some(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A GPU whose frame time follows the pixel count: `full_ms` at a scale of 1.
    fn run(controller: &mut DynamicResolution, full_ms: f64, mut scale: f64, frames: u32) -> f64 {
        for _ in 0..frames {
            let ms = full_ms * scale * scale;
            if let Some(next) = controller.update(Some(ms), scale) {
                scale = next;
            }
        }
        scale
    }

    #[test]
    fn a_slow_gpu_settles_under_the_target_and_stays() {
        let mut c = DynamicResolution::new(16.0);
        // 30 ms at full scale: the target needs a scale of 0.73.
        let scale = run(&mut c, 30.0, 1.0, 2000);
        assert!((0.6..=0.73).contains(&scale), "{scale}");
        let settled = scale;
        assert_eq!(run(&mut c, 30.0, settled, 2000), settled, "no oscillation");
    }

    #[test]
    fn a_fast_gpu_rises_to_full_scale() {
        let mut c = DynamicResolution::new(16.0);
        assert_eq!(run(&mut c, 5.0, 0.5, 5000), 1.0);
    }

    #[test]
    fn the_scale_stays_in_its_range() {
        let mut c = DynamicResolution::new(4.0);
        assert_eq!(run(&mut c, 200.0, 1.0, 5000), 0.5);
        let mut c = DynamicResolution::new(50.0);
        assert_eq!(run(&mut c, 1.0, 1.0, 5000), 1.0);
    }

    #[test]
    fn untimed_frames_change_nothing() {
        let mut c = DynamicResolution::new(16.0);
        for _ in 0..1000 {
            assert_eq!(c.update(None, 0.75), None);
        }
    }

    #[test]
    fn no_change_before_the_timings_settle() {
        let mut c = DynamicResolution::new(16.0);
        for _ in 0..SETTLE_FRAMES - 1 {
            assert_eq!(c.update(Some(40.0), 1.0), None);
        }
        assert!(c.update(Some(40.0), 1.0).is_some());
    }
}
