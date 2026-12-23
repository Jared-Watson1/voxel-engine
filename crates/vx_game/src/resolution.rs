//! Dynamic resolution (M4.7): moves the render scale within
//! [`DisplayParams::RENDER_SCALE_RANGE`] to hold the measured GPU time per frame under a target.
//!
//! Each frame's GPU time splits into the passes whose cost follows the scene's pixel count and
//! the fixed ones (shadows, culls, LUTs, the upscale, egui; `vx_render::GpuTimings::FIXED_PASSES`),
//! both smoothed, and the scale changes at most once per [`SETTLE_FRAMES`] frames (a change
//! recreates the screen sized targets and the timings arrive a few frames late). Over the
//! target the scale drops at once to the one whose scaled time fits the target less the fixed
//! time (the scaled time follows the pixel count, the square of the scale); when the fixed passes
//! alone fill the target no scale helps and the scale holds. It rises one step at a time, and
//! only while the whole time stays under [`RAISE_BELOW`] of the target, so the scale does not
//! oscillate around the target.

use vx_core::DisplayParams;

/// Scale steps per unit: scales are multiples of `1 / STEPS_PER_UNIT` (0.05), so small noise in
/// the timings does not resize the targets. Held as integer steps, since multiples of 0.05 are
/// not exact in binary (`0.7 / 0.05` is 13.999...).
pub const STEPS_PER_UNIT: f64 = 20.0;
/// Frames between changes, and before the first one.
pub const SETTLE_FRAMES: u32 = 45;
/// The scale rises only while the smoothed GPU time is under this share of the target.
pub const RAISE_BELOW: f64 = 0.8;
/// Weight of a new GPU time in the smoothed one.
const SMOOTHING: f64 = 0.1;
/// Tolerance in steps when rounding a scale down to a step, for scales a rounding error under
/// a step boundary.
const STEP_EPSILON: f64 = 1.0e-6;

/// The largest multiple of a step at or under `scale` (within [`STEP_EPSILON`] of a step).
pub fn floor_to_step(scale: f64) -> f64 {
    (scale * STEPS_PER_UNIT + STEP_EPSILON).floor() / STEPS_PER_UNIT
}

/// One frame's GPU time split by how it follows the render scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameGpuTime {
    /// Passes at the scene's resolution.
    pub scaled_ms: f64,
    /// Passes whose cost does not follow the scene's pixel count.
    pub fixed_ms: f64,
}

/// What the controller is doing, for the overlay.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ResolutionState {
    /// The adapter has no timestamp queries: the scale stays where it is.
    NoGpuTimings,
    /// Waiting for the first timings at this scale.
    Settling,
    /// Following the smoothed GPU time in milliseconds.
    Tracking { gpu_ms: f64 },
    /// The fixed passes alone take the target or more: the scale holds.
    FixedBound { fixed_ms: f64 },
}

/// The controller's state.
#[derive(Debug, Clone, Copy)]
pub struct DynamicResolution {
    target_ms: f64,
    has_timings: bool,
    smoothed: Option<FrameGpuTime>,
    frames: u32,
}

impl DynamicResolution {
    /// A controller for `target_ms`; `has_timings` is false when the adapter has no timestamp
    /// queries, so the state says so instead of settling for ever.
    pub fn new(target_ms: f64, has_timings: bool) -> Self {
        Self {
            target_ms,
            has_timings,
            smoothed: None,
            frames: 0,
        }
    }

    pub fn target_ms(&self) -> f64 {
        self.target_ms
    }

    /// What the controller acts on.
    pub fn state(&self) -> ResolutionState {
        match self.smoothed {
            _ if !self.has_timings => ResolutionState::NoGpuTimings,
            None => ResolutionState::Settling,
            Some(t) if t.fixed_ms >= self.target_ms => ResolutionState::FixedBound {
                fixed_ms: t.fixed_ms,
            },
            Some(t) => ResolutionState::Tracking {
                gpu_ms: t.scaled_ms + t.fixed_ms,
            },
        }
    }

    /// Takes one frame's GPU time (`None` when the frame was not timed) at the render scale
    /// `scale` and returns a new scale when it should change.
    pub fn update(&mut self, gpu: Option<FrameGpuTime>, scale: f64) -> Option<f64> {
        let valid = |ms: f64| ms.is_finite() && ms >= 0.0;
        if let Some(t) = gpu
            .filter(|t| valid(t.scaled_ms) && valid(t.fixed_ms) && t.scaled_ms + t.fixed_ms > 0.0)
        {
            let mix = |s: f64, ms: f64| s + (ms - s) * SMOOTHING;
            self.smoothed = Some(match self.smoothed {
                Some(s) => FrameGpuTime {
                    scaled_ms: mix(s.scaled_ms, t.scaled_ms),
                    fixed_ms: mix(s.fixed_ms, t.fixed_ms),
                },
                None => t,
            });
        }
        self.frames += 1;
        if self.frames < SETTLE_FRAMES {
            return None;
        }
        let smoothed = self.smoothed?;
        let total = smoothed.scaled_ms + smoothed.fixed_ms;
        let range = DisplayParams::RENDER_SCALE_RANGE;
        let (lo, hi) = (*range.start(), *range.end());
        let steps = (scale * STEPS_PER_UNIT).round();
        let next = if total > self.target_ms {
            let budget = self.target_ms - smoothed.fixed_ms;
            if budget <= 0.0 || smoothed.scaled_ms <= 0.0 {
                return None;
            }
            let wanted = scale * (budget / smoothed.scaled_ms).sqrt();
            floor_to_step(wanted).min((steps - 1.0) / STEPS_PER_UNIT)
        } else if total < self.target_ms * RAISE_BELOW {
            (steps + 1.0) / STEPS_PER_UNIT
        } else {
            return None;
        };
        let next = next.clamp(lo, hi);
        if (next - scale).abs() < 1.0e-9 {
            return None;
        }
        // Timings measured at the old scale no longer apply.
        self.smoothed = None;
        self.frames = 0;
        Some(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A GPU whose scene passes follow the pixel count, `full_ms` at a scale of 1, with
    /// `fixed_ms` of passes that do not.
    fn run_with_fixed(
        controller: &mut DynamicResolution,
        full_ms: f64,
        fixed_ms: f64,
        mut scale: f64,
        frames: u32,
    ) -> f64 {
        for _ in 0..frames {
            let gpu = FrameGpuTime {
                scaled_ms: full_ms * scale * scale,
                fixed_ms,
            };
            if let Some(next) = controller.update(Some(gpu), scale) {
                scale = next;
            }
        }
        scale
    }

    fn run(controller: &mut DynamicResolution, full_ms: f64, scale: f64, frames: u32) -> f64 {
        run_with_fixed(controller, full_ms, 0.0, scale, frames)
    }

    #[test]
    fn a_slow_gpu_settles_under_the_target_and_stays() {
        let mut c = DynamicResolution::new(16.0, true);
        // 30 ms at full scale: the target needs a scale of 0.73.
        let scale = run(&mut c, 30.0, 1.0, 2000);
        assert!((0.6..=0.73).contains(&scale), "{scale}");
        let settled = scale;
        assert_eq!(run(&mut c, 30.0, settled, 2000), settled, "no oscillation");
    }

    #[test]
    fn a_fast_gpu_rises_to_full_scale() {
        let mut c = DynamicResolution::new(16.0, true);
        assert_eq!(run(&mut c, 5.0, 0.5, 5000), 1.0);
    }

    #[test]
    fn the_scale_stays_in_its_range() {
        let mut c = DynamicResolution::new(4.0, true);
        assert_eq!(run(&mut c, 200.0, 1.0, 5000), 0.5);
        let mut c = DynamicResolution::new(50.0, true);
        assert_eq!(run(&mut c, 1.0, 1.0, 5000), 1.0);
    }

    #[test]
    fn untimed_frames_change_nothing() {
        let mut c = DynamicResolution::new(16.0, true);
        for _ in 0..1000 {
            assert_eq!(c.update(None, 0.75), None);
        }
        assert_eq!(c.state(), ResolutionState::Settling);
    }

    #[test]
    fn without_timestamps_the_state_says_so() {
        let mut c = DynamicResolution::new(16.0, false);
        for _ in 0..1000 {
            assert_eq!(c.update(None, 0.75), None);
        }
        assert_eq!(c.state(), ResolutionState::NoGpuTimings);
    }

    #[test]
    fn no_change_before_the_timings_settle() {
        let mut c = DynamicResolution::new(16.0, true);
        let gpu = Some(FrameGpuTime {
            scaled_ms: 40.0,
            fixed_ms: 0.0,
        });
        for _ in 0..SETTLE_FRAMES - 1 {
            assert_eq!(c.update(gpu, 1.0), None);
        }
        assert!(c.update(gpu, 1.0).is_some());
    }

    /// A frame bound by passes that do not scale holds its scale instead of falling to the
    /// minimum; with some room left the scale fits the scene passes into it.
    #[test]
    fn fixed_passes_do_not_collapse_the_scale() {
        let mut c = DynamicResolution::new(16.0, true);
        assert_eq!(run_with_fixed(&mut c, 6.0, 17.0, 1.0, 2000), 1.0);
        assert_eq!(c.state(), ResolutionState::FixedBound { fixed_ms: 17.0 });
        // 12 ms fixed and 8 ms of scene passes at full scale: 4 ms left needs a scale of 0.707.
        let mut c = DynamicResolution::new(16.0, true);
        let scale = run_with_fixed(&mut c, 8.0, 12.0, 1.0, 2000);
        assert!((0.65..=0.7).contains(&scale), "{scale}");
    }

    /// Scales a rounding error under a step stay on it: `0.7 / 0.05` is 13.999... in f64.
    #[test]
    fn a_scale_on_a_step_rounds_to_itself() {
        assert_eq!(floor_to_step(0.7), 0.7);
        assert_eq!(floor_to_step(0.7 - 1.0e-12), 0.7);
        assert_eq!(floor_to_step(0.35), 0.35);
        assert_eq!(floor_to_step(0.74), 0.7);
        for k in 10..=20 {
            let scale = f64::from(k) / STEPS_PER_UNIT;
            assert_eq!(floor_to_step(scale), scale, "{k} steps");
        }
        // A GPU over the target by exactly the pixel ratio of 0.7 drops to 0.7, not 0.65.
        let mut c = DynamicResolution::new(16.0, true);
        let gpu = Some(FrameGpuTime {
            scaled_ms: 16.0 / 0.49,
            fixed_ms: 0.0,
        });
        let mut next = None;
        for _ in 0..SETTLE_FRAMES {
            next = c.update(gpu, 1.0);
        }
        assert_eq!(next, Some(0.7));
    }
}
