//! The measuring harness: frame statistics, scripted runs, captures, the profiler and the
//! BENCH line. [`Automation`] is the course of a run that measures or captures and then exits.

pub mod bench_line;
pub mod capture;
pub mod flight;
pub mod peaks;
pub mod profiler;
pub mod report;
pub mod river_coverage;
pub mod river_walk;
pub mod scripted;
pub mod stats;

use std::time::Instant;

use crate::scene::exposure;

/// Seconds of rendering after the world settles before measurements or captures start.
const WARMUP_S: f64 = 2.0;
/// Longest wait for the initial streaming to settle, from the world's creation, before an
/// automated run proceeds anyway.
const SETTLE_TIMEOUT_S: f64 = 60.0;
/// Longest wait for the startup thread (config, material textures, atlas, river tiles) to hand
/// over the world; on a loaded machine the textures alone take tens of seconds.
const STARTUP_TIMEOUT_S: f64 = 600.0;
/// Longest wait for a screenshot's frame; an occluded window (a sleeping display) presents no
/// frame, and the run must still print its BENCH line and exit.
pub const CAPTURE_TIMEOUT_S: f64 = 15.0;

/// Where a run of `--bench-seconds`, `--flight-km`, `--screenshot` and the like stands.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Automation {
    WaitingForWorld,
    WarmingUp { since: Instant },
    Measuring { since: Instant },
    Capturing { since: Instant },
    Writing { since: Instant },
    Done,
}

/// What [`Automation::advance`] asks its caller to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutomationAction {
    None,
    /// Clear the samples and the peaks: the measurement begins with the next frame.
    StartMeasuring,
    /// Print the report.
    Report,
    /// Request the screenshot.
    Capture,
    /// Leave with this exit code.
    Exit(i32),
}

/// What a step of [`Automation`] depends on.
#[derive(Debug, Clone, Copy)]
pub struct AutomationInputs {
    /// When the run started.
    pub started: Instant,
    /// When the world was created or, later, its river corridors arrived.
    pub world_since: Option<Instant>,
    pub has_world: bool,
    pub world_failed: bool,
    /// Everything in range has streamed in; read only while waiting for the world.
    pub settled: bool,
    /// The startup thread still builds the river corridors.
    pub rivers_pending: bool,
    pub exposure_settled: bool,
    pub bench_seconds: Option<f64>,
    pub has_flight: bool,
    pub flight_done: bool,
    pub has_screenshot: bool,
    /// The game runs its own script ([`Game::scripted`](crate::Game::scripted)).
    pub scripted: bool,
    /// The script asked to end the run and no capture is outstanding. Read in a scripted run
    /// only.
    pub finished: bool,
}

impl AutomationInputs {
    /// True once the wait for the world, or for it to settle, has lasted too long.
    pub fn settle_timed_out(&self, now: Instant) -> bool {
        // The corridors follow the world on the startup thread (over a minute under load), so the
        // settle timeout counts once they are in.
        match self.world_since {
            Some(since) if !self.rivers_pending => (now - since).as_secs_f64() > SETTLE_TIMEOUT_S,
            _ => (now - self.started).as_secs_f64() > STARTUP_TIMEOUT_S,
        }
    }
}

impl Automation {
    /// One step at `now`: the next state and what the caller has to do for it.
    pub fn advance(self, now: Instant, s: &AutomationInputs) -> (Self, AutomationAction) {
        let stay = (self, AutomationAction::None);
        match self {
            // An automated run without a world would wait out the settle timeout and then
            // measure or capture an empty planet: fail at once instead.
            Self::WaitingForWorld if !s.has_world && s.world_failed => {
                (self, AutomationAction::Exit(1))
            }
            Self::WaitingForWorld => {
                if s.settled || s.settle_timed_out(now) {
                    (Self::WarmingUp { since: now }, AutomationAction::None)
                } else {
                    stay
                }
            }
            Self::WarmingUp { since } => {
                // An automatic exposure (`--auto-exposure`) also waits for its adaptation.
                let waited_s = (now - since).as_secs_f64();
                let exposed =
                    s.exposure_settled || waited_s >= WARMUP_S + exposure::SETTLE_TIMEOUT_S;
                if waited_s < WARMUP_S || !exposed {
                    stay
                } else if s.bench_seconds.is_some() || s.has_flight || s.scripted {
                    (
                        Self::Measuring { since: now },
                        AutomationAction::StartMeasuring,
                    )
                } else {
                    (Self::Capturing { since: now }, AutomationAction::None)
                }
            }
            Self::Measuring { since } => {
                let elapsed_s = (now - since).as_secs_f64();
                let finished = s.scripted && s.finished;
                if s.bench_seconds.is_some_and(|b| elapsed_s >= b) || s.flight_done || finished {
                    (Self::Capturing { since: now }, AutomationAction::Report)
                } else {
                    stay
                }
            }
            Self::Capturing { since } if s.has_screenshot => {
                (Self::Writing { since }, AutomationAction::Capture)
            }
            Self::Capturing { .. } => (Self::Done, AutomationAction::Exit(0)),
            Self::Writing { since } => {
                if (now - since).as_secs_f64() > CAPTURE_TIMEOUT_S {
                    (Self::Done, AutomationAction::Exit(1))
                } else {
                    stay
                }
            }
            Self::Done => (self, AutomationAction::Exit(0)),
        }
    }

    /// The state after a screenshot was written or has failed.
    pub fn capture_written(self) -> Self {
        match self {
            Self::Writing { .. } => Self::Done,
            other => other,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    /// A run whose world arrived at its start and has not settled, nothing asked for.
    fn inputs(started: Instant) -> AutomationInputs {
        AutomationInputs {
            started,
            world_since: Some(started),
            has_world: true,
            world_failed: false,
            settled: false,
            rivers_pending: false,
            exposure_settled: true,
            bench_seconds: None,
            has_flight: false,
            flight_done: false,
            has_screenshot: false,
            scripted: false,
            finished: false,
        }
    }

    fn after(start: Instant, s: f64) -> Instant {
        start + Duration::from_secs_f64(s)
    }

    #[test]
    fn a_failed_start_exits_with_1_unless_an_older_world_stands() {
        let t = Instant::now();
        let failed = AutomationInputs {
            has_world: false,
            world_failed: true,
            world_since: None,
            ..inputs(t)
        };
        let waiting = Automation::WaitingForWorld;
        assert_eq!(
            waiting.advance(t, &failed),
            (waiting, AutomationAction::Exit(1))
        );
        let kept = AutomationInputs {
            has_world: true,
            ..failed
        };
        assert_eq!(waiting.advance(t, &kept), (waiting, AutomationAction::None));
    }

    #[test]
    fn an_unsettled_world_warms_up_after_the_settle_timeout() {
        let t = Instant::now();
        let s = inputs(t);
        let waiting = Automation::WaitingForWorld;
        let none = AutomationAction::None;
        let at = |sec: f64, s: &AutomationInputs| waiting.advance(after(t, sec), s);
        assert_eq!(at(59.9, &s), (waiting, none));
        assert!(!s.settle_timed_out(after(t, 59.9)) && s.settle_timed_out(after(t, 60.1)));
        let since = after(t, 60.1);
        assert_eq!(at(60.1, &s), (Automation::WarmingUp { since }, none));
        // A settled world does not wait.
        let settled = AutomationInputs { settled: true, ..s };
        assert_eq!(
            at(0.0, &settled),
            (Automation::WarmingUp { since: t }, none)
        );
        // Without a world, or while its rivers are built, the longer startup timeout holds.
        for s in [
            AutomationInputs {
                rivers_pending: true,
                ..s
            },
            AutomationInputs {
                has_world: false,
                world_since: None,
                ..s
            },
        ] {
            assert_eq!(at(599.9, &s), (waiting, none));
            let since = after(t, 600.1);
            assert_eq!(at(600.1, &s), (Automation::WarmingUp { since }, none));
        }
    }

    #[test]
    fn the_warm_up_ends_in_a_measurement_or_a_capture() {
        let t = Instant::now();
        let s = inputs(t);
        let warming = Automation::WarmingUp { since: t };
        let at = |sec: f64, s: &AutomationInputs| warming.advance(after(t, sec), s);
        let since = after(t, 2.0);
        assert_eq!(at(1.9, &s), (warming, AutomationAction::None));
        assert_eq!(
            at(2.0, &s),
            (Automation::Capturing { since }, AutomationAction::None)
        );
        let bench = AutomationInputs {
            bench_seconds: Some(5.0),
            ..s
        };
        let flight = AutomationInputs {
            has_flight: true,
            ..s
        };
        for s in [bench, flight] {
            assert_eq!(
                at(2.0, &s),
                (
                    Automation::Measuring { since },
                    AutomationAction::StartMeasuring
                )
            );
        }
        // An exposure still adapting holds the warm up for its own timeout at most.
        let adapting = AutomationInputs {
            exposure_settled: false,
            ..s
        };
        assert_eq!(at(31.9, &adapting), (warming, AutomationAction::None));
        let since = after(t, 32.1);
        assert_eq!(
            at(32.1, &adapting),
            (Automation::Capturing { since }, AutomationAction::None)
        );
    }

    #[test]
    fn a_scripted_run_measures_until_the_game_finishes_it() {
        let t = Instant::now();
        let script = AutomationInputs {
            scripted: true,
            ..inputs(t)
        };
        let warming = Automation::WarmingUp { since: t };
        let since = after(t, 2.0);
        let (measuring, action) = warming.advance(since, &script);
        assert_eq!(
            (measuring, action),
            (
                Automation::Measuring { since },
                AutomationAction::StartMeasuring
            )
        );
        // No capture and no exit however long it runs, without a bench time or a screenshot.
        for sec in [1.0, 60.0, 3600.0] {
            assert_eq!(
                measuring.advance(after(t, sec), &script),
                (measuring, AutomationAction::None)
            );
        }
        let finished = AutomationInputs {
            finished: true,
            ..script
        };
        let now = after(t, 90.0);
        assert_eq!(
            measuring.advance(now, &finished),
            (
                Automation::Capturing { since: now },
                AutomationAction::Report
            )
        );
        // Only a game with a script of its own can end a measurement.
        let unscripted = AutomationInputs {
            scripted: false,
            ..finished
        };
        assert_eq!(
            measuring.advance(now, &unscripted),
            (measuring, AutomationAction::None)
        );
        let (capturing, _) = measuring.advance(now, &finished);
        assert_eq!(
            capturing.advance(now, &finished),
            (Automation::Done, AutomationAction::Exit(0))
        );
    }

    #[test]
    fn a_measurement_reports_at_its_end_and_at_the_flights() {
        let t = Instant::now();
        let bench = AutomationInputs {
            bench_seconds: Some(5.0),
            has_flight: true,
            ..inputs(t)
        };
        let measuring = Automation::Measuring { since: t };
        assert_eq!(
            measuring.advance(after(t, 4.9), &bench),
            (measuring, AutomationAction::None)
        );
        let reported = |sec| {
            let since = after(t, sec);
            (Automation::Capturing { since }, AutomationAction::Report)
        };
        assert_eq!(measuring.advance(after(t, 5.0), &bench), reported(5.0));
        let landed = AutomationInputs {
            flight_done: true,
            ..bench
        };
        assert_eq!(measuring.advance(after(t, 1.0), &landed), reported(1.0));
    }

    #[test]
    fn a_capture_waits_for_its_file_and_gives_up_without_a_frame() {
        let t = Instant::now();
        let capturing = Automation::Capturing { since: t };
        let writing = Automation::Writing { since: t };
        assert_eq!(
            capturing.advance(t, &inputs(t)),
            (Automation::Done, AutomationAction::Exit(0))
        );
        let s = AutomationInputs {
            has_screenshot: true,
            ..inputs(t)
        };
        assert_eq!(
            capturing.advance(t, &s),
            (writing, AutomationAction::Capture)
        );
        assert_eq!(
            writing.advance(after(t, 14.9), &s),
            (writing, AutomationAction::None)
        );
        assert_eq!(
            writing.advance(after(t, 15.1), &s),
            (Automation::Done, AutomationAction::Exit(1))
        );
        let done = writing.capture_written();
        assert_eq!(done, Automation::Done);
        assert_eq!(done.advance(t, &s), (done, AutomationAction::Exit(0)));
        // A screenshot of F12 that finishes in another state changes nothing.
        assert_eq!(capturing.capture_written(), capturing);
    }
}
