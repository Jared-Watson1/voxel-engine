//! The exposure control (D41): the histogram auto exposure with the `-` and `=` keys as a bias in
//! stops, or a fixed exposure from `--exposure`. Automated runs (benchmarks, flights, the
//! descent, the walk test, screenshots) are fixed at [`DEFAULT_EXPOSURE_EV`] unless
//! `--auto-exposure` is given, so their BENCH lines and screenshots stay reproducible.

use vx_core::LightingParams;
use vx_render::{ExposureControl, ExposureReadout};

use crate::args::{Args, DEFAULT_EXPOSURE_EV};

/// Furthest the keys move the bias or the fixed exposure, in stops either way of 0; the renderer
/// accepts up to 24.
const KEY_LIMIT_EV: f32 = 20.0;
/// An automatic exposure within this many stops of its metered target counts as settled for a
/// capture.
const SETTLED_EV: f32 = 0.1;
/// Longest an automated run with `--auto-exposure` waits for the exposure to settle after the
/// warm up, in seconds: a 3 s darkening time constant needs about 15 s from 0 EV to within
/// 0.1 EV of a night at the top of the range (14 EV).
pub const SETTLE_TIMEOUT_S: f64 = 30.0;

/// The mode and the stops the player or the command line chose, and whether bloom is drawn.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Exposure {
    control: ExposureControl,
    bloom: bool,
}

impl Exposure {
    /// Automatic in interactive runs and with `--auto-exposure` (then `--exposure` is the
    /// starting bias), otherwise fixed at `--exposure` or [`DEFAULT_EXPOSURE_EV`].
    pub fn from_args(args: &Args) -> Self {
        let auto = args.auto_exposure || (args.exposure_ev.is_none() && !args.automated());
        let control = if auto {
            ExposureControl::Auto {
                bias_ev: args.exposure_ev.unwrap_or(0.0),
            }
        } else {
            ExposureControl::Fixed {
                ev: args.exposure_ev.unwrap_or(DEFAULT_EXPOSURE_EV),
            }
        };
        Self {
            control,
            bloom: !args.no_bloom,
        }
    }

    pub fn control(&self) -> ExposureControl {
        self.control
    }

    /// The `-` and `=` keys: the bias of the automatic exposure, or the fixed exposure.
    pub fn step(&mut self, stops: f32) {
        let step = |v: &mut f32| *v = (*v + stops).clamp(-KEY_LIMIT_EV, KEY_LIMIT_EV);
        match &mut self.control {
            ExposureControl::Auto { bias_ev } => step(bias_ev),
            ExposureControl::Fixed { ev } => step(ev),
        }
    }

    /// The lighting parameters for the renderer's post chain: the configured ones, with no bloom
    /// under `--no-bloom`.
    pub fn post_params(&self, lighting: &LightingParams) -> LightingParams {
        LightingParams {
            bloom_intensity: if self.bloom {
                lighting.bloom_intensity
            } else {
                0.0
            },
            ..*lighting
        }
    }

    /// Whether a capture may start: at once for a fixed exposure, for the automatic one when a
    /// readback shows it within [`SETTLED_EV`] of its target.
    pub fn settled(&self, readout: Option<ExposureReadout>) -> bool {
        match self.control {
            ExposureControl::Fixed { .. } => true,
            ExposureControl::Auto { .. } => {
                readout.is_some_and(|r| (r.adapted_ev - r.target_ev).abs() < SETTLED_EV)
            }
        }
    }

    /// The overlay's line: the mode and the stops applied.
    pub fn label(&self, readout: Option<ExposureReadout>) -> String {
        match (self.control, readout) {
            (ExposureControl::Fixed { ev }, _) => format!("exposure fixed {ev:+.1} EV"),
            (ExposureControl::Auto { bias_ev }, Some(r)) => format!(
                "exposure auto {:+.1} EV (metered {:+.1}, bias {bias_ev:+.1})",
                r.applied_ev, r.target_ev
            ),
            (ExposureControl::Auto { bias_ev }, None) => {
                format!("exposure auto, bias {bias_ev:+.1} EV")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(s: &str) -> Args {
        Args::parse(s.split_whitespace().map(String::from))
            .unwrap()
            .unwrap()
    }

    fn readout(adapted_ev: f32, target_ev: f32) -> Option<ExposureReadout> {
        Some(ExposureReadout {
            applied_ev: adapted_ev,
            adapted_ev,
            target_ev,
            frames_old: 1,
        })
    }

    #[test]
    fn interactive_runs_adapt_and_automated_runs_stay_fixed() {
        assert_eq!(
            Exposure::from_args(&parse("")).control(),
            ExposureControl::Auto { bias_ev: 0.0 }
        );
        assert_eq!(
            Exposure::from_args(&parse("--exposure 1.5")).control(),
            ExposureControl::Fixed { ev: 1.5 }
        );
        for automated in [
            "--bench-seconds 5",
            "--flight-km 2",
            "--descent",
            "--walk-test",
            "--screenshot a.png",
        ] {
            assert_eq!(
                Exposure::from_args(&parse(automated)).control(),
                ExposureControl::Fixed {
                    ev: DEFAULT_EXPOSURE_EV
                },
                "{automated}"
            );
            let auto = format!("{automated} --auto-exposure --exposure -0.5");
            assert_eq!(
                Exposure::from_args(&parse(&auto)).control(),
                ExposureControl::Auto { bias_ev: -0.5 },
                "{auto}"
            );
        }
    }

    #[test]
    fn the_keys_move_the_bias_or_the_fixed_exposure() {
        let mut auto = Exposure::from_args(&parse(""));
        auto.step(0.5);
        auto.step(0.5);
        auto.step(-0.5);
        assert_eq!(auto.control(), ExposureControl::Auto { bias_ev: 0.5 });
        let mut fixed = Exposure::from_args(&parse("--exposure 2"));
        fixed.step(-0.5);
        assert_eq!(fixed.control(), ExposureControl::Fixed { ev: 1.5 });
        for _ in 0..100 {
            fixed.step(0.5);
        }
        assert_eq!(fixed.control(), ExposureControl::Fixed { ev: KEY_LIMIT_EV });
    }

    #[test]
    fn captures_wait_for_an_automatic_exposure_to_settle() {
        let fixed = Exposure::from_args(&parse("--screenshot a.png"));
        assert!(fixed.settled(None));
        let auto = Exposure::from_args(&parse("--screenshot a.png --auto-exposure"));
        assert!(!auto.settled(None));
        assert!(!auto.settled(readout(2.0, 4.0)));
        assert!(auto.settled(readout(3.96, 4.0)));
        assert!(auto.label(readout(3.96, 4.0)).contains("auto +4.0 EV"));
        assert_eq!(fixed.label(None), "exposure fixed +0.5 EV");
    }

    #[test]
    fn no_bloom_keeps_the_exposure_fields() {
        let lighting = LightingParams::default();
        let with = Exposure::from_args(&parse("")).post_params(&lighting);
        assert_eq!(with, lighting);
        let without = Exposure::from_args(&parse("--no-bloom")).post_params(&lighting);
        assert_eq!(without.bloom_intensity, 0.0);
        assert_eq!(without.exposure_range_ev, lighting.exposure_range_ev);
        assert_eq!(without.adaptation_s, lighting.adaptation_s);
    }
}
