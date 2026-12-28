//! The sums and maxima gathered over the measured frames of a run, which the report reads.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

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
    /// Jobs that ran in that frame when its draws were listed: with all workers busy they and the
    /// main thread compete for the processors.
    pub worst_jobs_running: usize,
    /// The same frames and the longest without what the main thread waited in the ships' part of
    /// them ([`Spent::waited_ms`]): the ships' own work.
    pub over_budget_own: u32,
    pub own_ms_max: f64,
    /// GPU passes, over [`BenchPeaks::gpu_samples`].
    pub shadow_ms_sum: f64,
    pub light_ms_sum: f64,
}

/// Tells how long the thread that opened it has waited for a processor that others had. It stays
/// open, since it is read several times a frame.
#[derive(Debug)]
pub(crate) struct WaitClock(File);

impl WaitClock {
    /// `None` where the system does not say: on Linux alone it does.
    pub fn open() -> Option<Self> {
        let clock = Self(File::open("/proc/thread-self/schedstat").ok()?);
        clock.waited_ms().map(|_| clock)
    }

    /// Since the thread began.
    pub fn waited_ms(&self) -> Option<f64> {
        let (mut file, mut text) = (&self.0, [0; 96]);
        file.seek(SeekFrom::Start(0)).ok()?;
        let len = file.read(&mut text).ok()?;
        let text = std::str::from_utf8(text.get(..len)?).ok()?;
        let ns: f64 = text.split_whitespace().nth(1)?.parse().ok()?;
        Some(ns / 1.0e6)
    }
}

impl ShipPeaks {
    pub(crate) fn add(&mut self, spent: &Spent, jobs_running: usize) {
        self.frames += 1;
        self.main_ms_sum += spent.main_ms;
        self.main_ms_max = self.main_ms_max.max(spent.main_ms);
        self.step_ms_max = self.step_ms_max.max(spent.step_ms);
        self.ground_ms_max = self.ground_ms_max.max(spent.ground_ms);
        self.plan_ms_max = self.plan_ms_max.max(spent.plan_ms);
        self.over_budget += u32::from(spent.main_ms > Budgets::SHIP_MAIN_MS);
        let own_ms = spent.main_ms - spent.waited_ms.unwrap_or(0.0);
        self.over_budget_own += u32::from(own_ms > Budgets::SHIP_MAIN_MS);
        self.own_ms_max = self.own_ms_max.max(own_ms);
        if spent.main_ms > self.worst.main_ms {
            self.worst = *spent;
            self.worst_jobs_running = jobs_running;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wait_for_a_processor_is_not_the_ships_own_work() {
        let mut peaks = ShipPeaks::default();
        let frame = |main_ms, waited_ms| Spent {
            main_ms,
            waited_ms,
            ..Spent::default()
        };
        peaks.add(&frame(2.4, Some(2.0)), 15);
        peaks.add(&frame(1.2, Some(0.0)), 3);
        // The system does not say.
        peaks.add(&frame(1.1, None), 0);
        assert_eq!((peaks.over_budget, peaks.over_budget_own), (3, 2));
        assert_eq!(peaks.own_ms_max, 1.2);
        assert_eq!(
            (peaks.worst.waited_ms, peaks.worst_jobs_running),
            (Some(2.0), 15)
        );
    }

    /// A clock that is kept open says at any time what a new one says. A quiet machine may make
    /// the thread wait for nothing, so that it goes on is not asked for.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_clock_kept_open_tells_the_waits_of_now() {
        let anew = || WaitClock::open().unwrap().waited_ms().unwrap();
        let clock = WaitClock::open().unwrap();
        for _ in 0..50 {
            let before = anew();
            let kept = clock.waited_ms().unwrap();
            assert!((before..=anew()).contains(&kept));
            std::thread::sleep(std::time::Duration::from_micros(100));
        }
    }
}
