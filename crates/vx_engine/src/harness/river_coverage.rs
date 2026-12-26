//! River coverage over a measured run (M4.8 W): the renderer's counts of river pixels per frame
//! (`Renderer::take_river_coverage`) turned into `river_missing_frames` for the BENCH line.
//!
//! The renderer samples the frames that find an idle readback buffer, usually every frame, and
//! each sample carries its frame number. A sampled frame is missing its river when its count
//! falls under [`DROP_SHARE`] of the previous frame's while that one showed at least
//! [`SHOWN_SHARE`] of the counted grid: river water does not leave a smoothly moving view in one
//! frame, so such a drop is water going out of view. The comparison needs the previous frame's
//! sample; across a gap of unsampled frames it is skipped, since the water may have left over
//! several frames. Along `--river-walk` the walker looks along a river, so every sampled frame
//! without river pixels counts as missing too. `river_missing_frames` counts sampled frames;
//! `river_coverage_samples` is how many were sampled.

use vx_render::RiverCoverageSample;

/// Share of the previous sample's river pixels under which a sample counts as a drop.
const DROP_SHARE: f64 = 0.25;
/// Share of the counted grid a sample must show for a drop after it to count.
const SHOWN_SHARE: f64 = 0.0005;
/// Frames between two samples a drop is counted across: consecutive frames only.
const DROP_GAP_FRAMES: u64 = 1;

/// Coverage statistics of one measured run.
#[derive(Debug, Default, Clone, Copy)]
pub struct RiverCoverageTrack {
    last: Option<RiverCoverageSample>,
    /// Samples read back.
    pub samples: u32,
    /// Samples with any river pixel.
    pub samples_with_river: u32,
    /// Sampled frames counted as missing their river.
    pub missing: u32,
    /// Sum of the river shares of the counted grid, for the mean.
    share_sum: f64,
}

impl RiverCoverageTrack {
    /// Adds the samples, oldest first; `always_expected` makes a sample without river pixels
    /// count as missing.
    pub fn add(&mut self, samples: &[RiverCoverageSample], always_expected: bool) {
        for s in samples {
            if self.last.is_some_and(|l| l.frame >= s.frame) {
                continue;
            }
            let grid = f64::from(s.grid_samples.max(1));
            let count = f64::from(s.river_samples);
            let dropped = self.last.is_some_and(|l| {
                let previous = f64::from(l.river_samples);
                s.frame - l.frame <= DROP_GAP_FRAMES
                    && previous >= SHOWN_SHARE * grid
                    && count < DROP_SHARE * previous
            });
            if dropped || (always_expected && s.river_samples == 0) {
                self.missing += 1;
            }
            self.samples += 1;
            self.samples_with_river += u32::from(s.river_samples > 0);
            self.share_sum += count / grid;
            self.last = Some(*s);
        }
    }

    /// Mean share of the counted grid showing river water, in percent.
    pub fn mean_pct(&self) -> f64 {
        100.0 * self.share_sum / f64::from(self.samples.max(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(frame: u64, river_samples: u32) -> RiverCoverageSample {
        RiverCoverageSample {
            frame,
            river_samples,
            grid_samples: 100_000,
        }
    }

    #[test]
    fn a_steady_river_misses_nothing_and_a_drop_counts_once() {
        let mut t = RiverCoverageTrack::default();
        t.add(&[sample(1, 900), sample(2, 880), sample(3, 860)], false);
        assert_eq!(t.missing, 0);
        t.add(&[sample(4, 10), sample(5, 12)], false);
        assert_eq!(
            t.missing, 1,
            "the drop to 10 counts, the 12 after it does not"
        );
        t.add(&[sample(5, 0)], false);
        assert_eq!(t.samples, 5, "a repeated frame is skipped");
    }

    #[test]
    fn a_river_too_small_to_matter_or_leaving_slowly_misses_nothing() {
        let mut t = RiverCoverageTrack::default();
        t.add(&[sample(1, 20), sample(2, 0)], false);
        assert_eq!(t.missing, 0, "20 of 100,000 is under the shown share");
        let mut slow = RiverCoverageTrack::default();
        let fading: Vec<_> = (0..40).map(|i| sample(i, 1000 - 25 * i as u32)).collect();
        slow.add(&fading, false);
        assert_eq!(slow.missing, 0);
    }

    #[test]
    fn a_drop_across_unsampled_frames_is_not_counted() {
        let mut t = RiverCoverageTrack::default();
        t.add(&[sample(1, 900), sample(4, 10)], false);
        assert_eq!(t.missing, 0, "frames 2 and 3 were not sampled");
        t.add(&[sample(5, 900), sample(6, 10)], false);
        assert_eq!(t.missing, 1, "frames 5 and 6 are consecutive");
        assert_eq!(t.samples, 4);
    }

    #[test]
    fn along_a_river_walk_every_frame_without_river_is_missing() {
        let mut t = RiverCoverageTrack::default();
        t.add(&[sample(1, 0), sample(2, 0), sample(3, 500)], true);
        assert_eq!(t.missing, 2);
        assert_eq!(t.samples_with_river, 1);
    }
}
