//! The sums and maxima gathered over the measured frames of a run, which the report reads.

use glam::DVec3;
use vx_core::Budgets;

use super::river_coverage::RiverCoverageTrack;
use crate::ship::Spent;

/// What the measured frames of a run add up to.
#[derive(Debug, Default, Clone, Copy)]
pub struct BenchPeaks {
    pub cpu_ms_max: f64,
    pub triangles_max: u32,
    pub visible_max: u32,
    pub edits: u64,
    /// Sums and maxima of the GPU pass times read back during the measurement.
    pub gpu_samples: u32,
    pub gpu_total_ms_sum: f64,
    pub gpu_terrain_ms_sum: f64,
    pub gpu_sky_ms_sum: f64,
    pub gpu_river_depth_ms_sum: f64,
    pub gpu_vegetation_cull_ms_sum: f64,
    pub gpu_cull_ms_sum: f64,
    pub gpu_shadow_ms_sum: f64,
    pub gpu_ao_ms_sum: f64,
    pub gpu_post_ms_sum: f64,
    pub gpu_lighting_ms_sum: f64,
    pub gpu_ambient_ms_sum: f64,
    pub gpu_sky_and_post_ms_sum: f64,
    pub gpu_total_ms_max: f64,
    pub gpu_sky_ms_max: f64,
    pub gpu_river_depth_ms_max: f64,
    pub gpu_sky_and_post_ms_max: f64,
    /// Frames over `LONG_FRAME_MS` during the measurement, and where the longest one went.
    pub long_frames: u32,
    pub long_frame_cpu_ms_sum: f64,
    pub long_frame_acquire_ms_sum: f64,
    /// GPU frames over the frame budget during the measurement, with the longest pass of each.
    pub gpu_spikes: u32,
    pub gpu_spike_logs: u32,
    /// `--walk-test`: where the walk started, frames on and off the ground, and how far the
    /// feet ever sank into the field.
    pub walk_start_m: Option<DVec3>,
    pub walk_frames: u32,
    pub walk_grounded_frames: u32,
    pub walk_penetration_m_max: f64,
    /// The render scale summed over the measured frames, and how often dynamic resolution
    /// changed it (M4.7).
    pub render_scale_sum: f64,
    pub render_scale_frames: u32,
    pub render_scale_changes: u32,
    /// River pixels per frame read back from the lighting pass (M4.8 W).
    pub river_coverage: RiverCoverageTrack,
    /// Streaming measures (M4.8 S): frames over `Budgets::FRAME_MS`, the queued jobs and uploads
    /// summed over the measured frames with their peaks, the coverage share summed and its peak,
    /// and the samples taken.
    pub stream: StreamPeaks,
    pub ships: ShipPeaks,
}

/// The measures of the ships (M5).
#[derive(Debug, Default, Clone, Copy)]
pub struct ShipPeaks {
    pub frames: u32,
    /// Main thread time of the ships per frame, against `Budgets::SHIP_MAIN_MS`.
    pub main_ms_sum: f64,
    pub main_ms_max: f64,
    /// The greatest shares of a frame of the physics and of the ground under the ships.
    pub step_ms_max: f64,
    pub ground_ms_max: f64,
    pub plan_ms_max: f64,
    /// Frames over `Budgets::SHIP_MAIN_MS`, and where the time of the longest one went.
    pub over_budget: u32,
    pub worst: Spent,
    /// How long the main thread waited in that frame for a processor that others had, up to the
    /// drawing. It tells a slow ship from a busy machine. `None` where the system does not say.
    pub worst_waited_ms: Option<f64>,
    /// GPU passes, over [`BenchPeaks::gpu_samples`].
    pub shadow_ms_sum: f64,
    pub light_ms_sum: f64,
}

/// How long this thread has waited so far for a processor that others had. Linux only.
pub(crate) fn waited_ms() -> Option<f64> {
    let stat = std::fs::read_to_string("/proc/thread-self/schedstat").ok()?;
    let ns: f64 = stat.split_whitespace().nth(1)?.parse().ok()?;
    Some(ns / 1.0e6)
}

impl ShipPeaks {
    pub(crate) fn add(&mut self, spent: &Spent, waited_ms: Option<f64>) {
        self.frames += 1;
        self.main_ms_sum += spent.main_ms;
        self.main_ms_max = self.main_ms_max.max(spent.main_ms);
        self.step_ms_max = self.step_ms_max.max(spent.step_ms);
        self.ground_ms_max = self.ground_ms_max.max(spent.ground_ms);
        self.plan_ms_max = self.plan_ms_max.max(spent.plan_ms);
        self.over_budget += u32::from(spent.main_ms > Budgets::SHIP_MAIN_MS);
        if spent.main_ms > self.worst.main_ms {
            self.worst = *spent;
            self.worst_waited_ms = waited_ms;
        }
    }
}

/// The streaming measures of a run (M4.8 S).
#[derive(Debug, Default, Clone, Copy)]
pub struct StreamPeaks {
    pub frames_over_target: u32,
    pub samples: u32,
    pub jobs_queued_sum: f64,
    pub jobs_queued_max: usize,
    pub uploads_queued_sum: f64,
    pub uploads_queued_max: usize,
    pub coarse_share_sum: f64,
    pub coarse_share_max: f64,
    pub coarse_leaves_max: usize,
    pub speed_sum: f64,
    /// Main thread milliseconds of the octree's update and of the whole world update, summed.
    pub lod_ms_sum: f64,
    pub world_ms_sum: f64,
    pub fading_max: usize,
    pub ghosts_max: usize,
}
