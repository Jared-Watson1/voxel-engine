use std::path::PathBuf;

use anyhow::{Context, bail};
use vx_core::{AdapterKind, QualityPreset, Weather};

use crate::game::SceneDesc;
use crate::scene::edits::{BRUSH_RADIUS_MAX_VOXELS, BRUSH_RADIUS_MIN_VOXELS, BRUSH_RADIUS_VOXELS};
use crate::scene::exposure::Exposure;

/// The command line options any game on the engine has. Every scale value still comes from the
/// config files; the overrides below replace single fields for one run and are validated against
/// the same ranges.
#[derive(Debug, Clone)]
pub struct EngineArgs {
    pub assets_dir: PathBuf,
    pub voxel_size_m: Option<f64>,
    pub lod_radius_chunks: Option<f64>,
    pub lod_levels: Option<u32>,
    /// `--lod-lead` and `--lod-fade`: `lod_lead_s` and `lod_fade_s` for this run (M4.8 S).
    pub lod_lead_s: Option<f64>,
    pub lod_fade_s: Option<f64>,
    /// Planet radius override for this run (the 50 km parameter run of D11).
    pub radius_km: Option<f64>,
    /// Planet preset from `assets/config/planets/<name>.ron` that replaces the planet block of
    /// `system.ron` for this run (D69); `--radius-km` applies on top of it.
    pub planet: Option<String>,
    pub seed: Option<u64>,
    pub workers: Option<usize>,
    pub vsync: bool,
    /// Window size in physical pixels.
    pub width: u32,
    pub height: u32,
    /// Measure frame times for this many seconds after warm up, print a summary and exit. With a
    /// flight the measurement lasts the whole flight unless this is shorter.
    pub bench_seconds: Option<f64>,
    /// Fly a square loop of this side length during the measurement.
    pub flight_km: Option<f64>,
    pub flight_speed_m_s: f64,
    /// Fly the M2 descent: stand on the surface, climb to `descent_top_km`, come back down.
    pub descent: bool,
    pub descent_top_km: f64,
    /// Seconds for each of the climb and the way down.
    pub descent_climb_s: f64,
    /// Fly the fast low flight of M4.8 S: a straight great circle along the start heading at
    /// `fast_speed_m_s` and `fast_height_m` above the terrain for `fast_seconds`.
    pub flight_fast: bool,
    pub fast_speed_m_s: f64,
    pub fast_height_m: f64,
    pub fast_seconds: f64,
    /// Local solar time at the start position as a fraction of a day (0.25 sunrise, 0.5 noon).
    pub time_of_day: Option<f64>,
    /// Simulation seconds per real second at startup.
    pub warp: Option<f64>,
    /// `--exposure`: a fixed exposure in stops, or with `--auto-exposure` the starting bias of
    /// the automatic one (D41, `crate::scene::exposure`).
    pub exposure_ev: Option<f32>,
    /// Run the automatic exposure in an automated run too.
    pub auto_exposure: bool,
    /// `--weather`: hold this state of the local air whatever the climate and the hour (D60).
    pub weather: Option<Weather>,
    /// Start this high above the terrain, looking down at the planet, instead of standing.
    pub altitude_km: Option<f64>,
    /// Start position in degrees (longitude east positive from the prime meridian).
    pub latitude_deg: Option<f64>,
    pub longitude_deg: Option<f64>,
    /// Start pitch in degrees, negative looking down.
    pub pitch_deg: Option<f64>,
    /// Start heading in degrees clockwise from north; the default faces the sun.
    pub heading_deg: Option<f64>,
    /// Start standing in walk mode even in an automated run.
    pub walk: bool,
    /// Walk, sprint and jump along the view during the measurement (M2.5 exit check).
    pub walk_test: bool,
    /// The walk test along the bank of the nearest river, downstream (M4.6); implies
    /// `walk_test`.
    pub river_walk: bool,
    /// Apply a scripted dig or place every few frames during the measurement.
    pub edit_test: bool,
    /// Brush radius in voxels at startup.
    pub brush_radius_voxels: Option<f64>,
    /// Hide the debug overlay.
    pub no_overlay: bool,
    /// Save a screenshot here after warm up (after the benchmark when both are given) and exit.
    pub screenshot: Option<PathBuf>,
    /// Directory of the planet atlas cache (default `$VX_ATLAS_DIR` or
    /// `~/.cache/voxel-engine/atlas`).
    pub atlas_dir: Option<PathBuf>,
    /// Build the atlas without reading or writing the cache.
    pub no_atlas_cache: bool,
    /// Draw without the shadow cascades (the sun's by day, the moon's at night), to attribute
    /// their cost (M4, D37, D43): no cascade is fitted or rendered and the lighting reads a
    /// visibility of 1.
    pub no_shadows: bool,
    /// Draw without ambient occlusion (M4, D40): the AO passes are skipped and the lighting
    /// reads a visibility of 1.
    pub no_ao: bool,
    /// Shade the lighting's low frequency terms per pixel instead of at half resolution (M4.6),
    /// the A/B of `LightingParams::half_res_ambient`.
    pub full_res_lighting: bool,
    /// Draw without bloom (M4, D41): the bloom intensity is 0 and only the first bloom level
    /// runs, for the exposure histogram.
    pub no_bloom: bool,
    /// Draw without the ocean, lakes and rivers: every water term of the lighting pass and the
    /// river depth pass are skipped, the A/B of the water share (D42).
    pub no_water: bool,
    /// Draw without the vegetation (D59): its cull and its draws in the G-buffer and the
    /// cascades are skipped (the scatter still runs), the A/B of `Budgets::VEGETATION_MS`.
    pub no_vegetation: bool,
    /// Leave the ships out of the picture (D77), the A/B of `Budgets::SHIP_GPU_MS`. They are built
    /// and can be walked in all the same.
    pub no_ships: bool,
    /// Draw without the planet surface map (M4.8 A): it is neither loaded nor baked and the far
    /// terrain keeps the per vertex materials, the A/B of its cost and look.
    pub no_surface_map: bool,
    /// Draw the trees as models to the vegetation range, without impostors or the far canopy
    /// relief (the M4.6 look, the A/B of M4.8 V).
    pub no_impostors: bool,
    /// `--quality`: the preset for this run, over the one in `world.ron` and the automatic
    /// choice (M4.7).
    pub quality: Option<QualityPreset>,
    /// `--render-scale`: `display.render_scale` for this run (M4.7).
    pub render_scale: Option<f64>,
    /// `--dynamic-resolution`: turn on `display.dynamic_resolution` for this run, optionally with
    /// `--frame-time-target`.
    pub dynamic_resolution: bool,
    pub frame_time_target_ms: Option<f64>,
    /// The game runs a script of its own ([`Game::scripted`](crate::Game::scripted)); set by the
    /// app, never by a flag.
    pub(crate) scripted: bool,
}

/// Fixed exposure of automated runs in stops: half a stop over the physical sun keeps the bright
/// skies and greens of the art direction.
const DEFAULT_EXPOSURE_EV: f32 = 0.5;

/// Length of a `--walk-test` measurement when `--bench-seconds` is not given.
const WALK_TEST_SECONDS: f64 = 20.0;
/// Length of a `--river-walk` measurement when `--bench-seconds` is not given.
const RIVER_WALK_SECONDS: f64 = 30.0;

impl EngineArgs {
    /// A benchmark, flight, capture or scripted run, which exits by itself and ignores input.
    pub(crate) fn automated(&self) -> bool {
        self.bench_seconds.is_some()
            || self.screenshot.is_some()
            || self.flight_km.is_some()
            || self.descent
            || self.flight_fast
            || self.walk_test
            || self.scripted
    }

    /// The preset used when neither `--quality` nor `world.ron` names one (M4.7), with the
    /// reason for the log: `High` for an automated run, whose figures the budgets and the gates
    /// refer to (D46), else the adapter's [`QualityPreset::for_adapter`].
    pub(crate) fn fallback_quality(&self, adapter: AdapterKind) -> (QualityPreset, &'static str) {
        if self.automated() {
            (
                QualityPreset::High,
                "automated runs measure at the preset of the budgets",
            )
        } else {
            (
                QualityPreset::for_adapter(adapter),
                "the automatic choice for the adapter",
            )
        }
    }

    /// Fills in the planet the game asks for; a flag of the command line wins over it. The config
    /// parsers put these fields over the files, on every reload too.
    pub(crate) fn with_scene(mut self, desc: SceneDesc) -> Self {
        self.seed = self.seed.or(desc.seed);
        self.radius_km = self.radius_km.or(desc.radius_km);
        self.lod_levels = self.lod_levels.or(desc.lod_levels);
        self
    }

    /// Automatic in interactive runs and with `--auto-exposure` (then `--exposure` is the
    /// starting bias), otherwise fixed at `--exposure` or [`DEFAULT_EXPOSURE_EV`]; no bloom under
    /// `--no-bloom`.
    pub(crate) fn exposure(&self) -> Exposure {
        let automatic = self.auto_exposure || (self.exposure_ev.is_none() && !self.automated());
        let ev = self
            .exposure_ev
            .or((!automatic).then_some(DEFAULT_EXPOSURE_EV));
        Exposure::new(ev, automatic, !self.no_bloom)
    }

    /// The brush radius of `--brush-radius` or the default, within the range the keys allow.
    pub fn start_brush_radius_voxels(&self) -> f64 {
        self.brush_radius_voxels
            .unwrap_or(BRUSH_RADIUS_VOXELS)
            .clamp(BRUSH_RADIUS_MIN_VOXELS, BRUSH_RADIUS_MAX_VOXELS)
    }

    /// Parses a command line; `None` for `--help`, whose text is the caller's to print. `game`
    /// sees each flag the engine does not know, with the iterator to take its value from;
    /// `Ok(false)` rejects the flag with `usage`.
    pub(crate) fn parse_with(
        mut it: impl Iterator<Item = String>,
        usage: &str,
        game: &mut dyn FnMut(&str, &mut dyn Iterator<Item = String>) -> anyhow::Result<bool>,
    ) -> anyhow::Result<Option<Self>> {
        let mut args = Self {
            assets_dir: std::env::var_os("VX_ASSETS").map_or_else(
                || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets"),
                PathBuf::from,
            ),
            voxel_size_m: None,
            lod_radius_chunks: None,
            lod_levels: None,
            lod_lead_s: None,
            lod_fade_s: None,
            radius_km: None,
            planet: None,
            seed: None,
            workers: None,
            vsync: true,
            width: 1920,
            height: 1080,
            bench_seconds: None,
            flight_km: None,
            flight_speed_m_s: 100.0,
            descent: false,
            descent_top_km: 100.0,
            descent_climb_s: 30.0,
            flight_fast: false,
            fast_speed_m_s: 300.0,
            fast_height_m: 300.0,
            fast_seconds: 30.0,
            time_of_day: None,
            warp: None,
            exposure_ev: None,
            auto_exposure: false,
            weather: None,
            altitude_km: None,
            latitude_deg: None,
            longitude_deg: None,
            pitch_deg: None,
            heading_deg: None,
            walk: false,
            walk_test: false,
            river_walk: false,
            edit_test: false,
            brush_radius_voxels: None,
            no_overlay: false,
            screenshot: None,
            atlas_dir: None,
            no_atlas_cache: false,
            no_shadows: false,
            no_ao: false,
            full_res_lighting: false,
            no_bloom: false,
            no_water: false,
            no_vegetation: false,
            no_ships: false,
            no_surface_map: false,
            no_impostors: false,
            quality: None,
            render_scale: None,
            dynamic_resolution: false,
            frame_time_target_ms: None,
            scripted: false,
        };
        while let Some(flag) = it.next() {
            let mut value = || it.next().with_context(|| format!("{flag} needs a value"));
            match flag.as_str() {
                "-h" | "--help" => return Ok(None),
                "--assets" => args.assets_dir = PathBuf::from(value()?),
                "--voxel-size" => args.voxel_size_m = Some(value()?.parse()?),
                "--lod-radius" => args.lod_radius_chunks = Some(value()?.parse()?),
                "--lod-levels" => args.lod_levels = Some(value()?.parse()?),
                "--lod-lead" => args.lod_lead_s = Some(value()?.parse()?),
                "--lod-fade" => args.lod_fade_s = Some(value()?.parse()?),
                "--radius-km" => args.radius_km = Some(value()?.parse()?),
                "--planet" => args.planet = Some(value()?),
                "--descent" => args.descent = true,
                "--descent-top" => args.descent_top_km = value()?.parse()?,
                "--descent-climb" => args.descent_climb_s = value()?.parse()?,
                "--flight-fast" => args.flight_fast = true,
                "--fast-speed" => args.fast_speed_m_s = value()?.parse()?,
                "--fast-height" => args.fast_height_m = value()?.parse()?,
                "--fast-seconds" => args.fast_seconds = value()?.parse()?,
                "--time-of-day" => args.time_of_day = Some(value()?.parse()?),
                "--warp" => args.warp = Some(value()?.parse()?),
                "--exposure" => args.exposure_ev = Some(value()?.parse()?),
                "--auto-exposure" => args.auto_exposure = true,
                "--weather" => {
                    let v = value()?;
                    args.weather = Some(Weather::from_name(&v).with_context(|| {
                        format!("--weather expects clear, haze, fog or overcast, not {v}")
                    })?);
                }
                "--altitude" => args.altitude_km = Some(value()?.parse()?),
                "--latitude" => args.latitude_deg = Some(value()?.parse()?),
                "--longitude" => args.longitude_deg = Some(value()?.parse()?),
                "--pitch" => args.pitch_deg = Some(value()?.parse()?),
                "--heading" => args.heading_deg = Some(value()?.parse()?),
                "--walk" => args.walk = true,
                "--walk-test" => args.walk_test = true,
                "--river-walk" => {
                    args.river_walk = true;
                    args.walk_test = true;
                }
                "--seed" => args.seed = Some(value()?.parse()?),
                "--workers" => args.workers = Some(value()?.parse()?),
                "--no-vsync" => args.vsync = false,
                "--size" => {
                    let v = value()?;
                    let (w, h) = v.split_once('x').context("--size expects WxH")?;
                    args.width = w.parse()?;
                    args.height = h.parse()?;
                }
                "--bench-seconds" => args.bench_seconds = Some(value()?.parse()?),
                "--flight-km" => args.flight_km = Some(value()?.parse()?),
                "--flight-speed" => args.flight_speed_m_s = value()?.parse()?,
                "--edit-test" => args.edit_test = true,
                "--brush-radius" => args.brush_radius_voxels = Some(value()?.parse()?),
                "--no-overlay" => args.no_overlay = true,
                "--screenshot" => args.screenshot = Some(PathBuf::from(value()?)),
                "--atlas-dir" => args.atlas_dir = Some(PathBuf::from(value()?)),
                "--no-atlas-cache" => args.no_atlas_cache = true,
                "--no-shadows" => args.no_shadows = true,
                "--no-ao" => args.no_ao = true,
                "--full-res-lighting" => args.full_res_lighting = true,
                "--no-bloom" => args.no_bloom = true,
                "--no-water" => args.no_water = true,
                "--no-vegetation" => args.no_vegetation = true,
                "--no-ships" => args.no_ships = true,
                "--no-surface-map" => args.no_surface_map = true,
                "--no-impostors" => args.no_impostors = true,
                "--quality" => {
                    let v = value()?;
                    args.quality = Some(QualityPreset::from_name(&v).with_context(|| {
                        format!("--quality expects low, medium, high or ultra, not {v}")
                    })?);
                }
                "--render-scale" => args.render_scale = Some(value()?.parse()?),
                "--dynamic-resolution" => args.dynamic_resolution = true,
                "--frame-time-target" => args.frame_time_target_ms = Some(value()?.parse()?),
                other => {
                    if !game(other, &mut it)? {
                        bail!("unknown option {other}\n\n{usage}");
                    }
                }
            }
        }
        if args.flight_speed_m_s <= 0.0 || args.flight_km.is_some_and(|k| k <= 0.0) {
            bail!("flight distance and speed must be positive");
        }
        if args.descent_top_km <= 0.0 || args.descent_climb_s <= 0.0 {
            bail!("descent top and climb time must be positive");
        }
        if args.fast_speed_m_s <= 0.0 || args.fast_height_m <= 0.0 || args.fast_seconds <= 0.0 {
            bail!("fast flight speed, height and length must be positive");
        }
        if args.warp.is_some_and(|w| !(w >= 0.0 && w.is_finite())) {
            bail!("warp must be zero or positive");
        }
        if args.river_walk && args.bench_seconds.is_none() {
            args.bench_seconds = Some(RIVER_WALK_SECONDS);
        }
        if args.walk_test && args.bench_seconds.is_none() {
            args.bench_seconds = Some(WALK_TEST_SECONDS);
        }
        Ok(Some(args))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vx_core::LightingParams;
    use vx_render::ExposureControl;

    fn parse(s: &str) -> anyhow::Result<Option<EngineArgs>> {
        EngineArgs::parse_with(
            s.split_whitespace().map(String::from),
            "the usage text",
            &mut |_, _| Ok(false),
        )
    }

    #[test]
    fn a_game_flag_takes_its_value_and_its_error_comes_through() {
        let mut lives = 0_u32;
        let mut parse = |s: &str| {
            let mut game = |flag: &str, it: &mut dyn Iterator<Item = String>| {
                if flag != "--lives" {
                    return Ok(false);
                }
                lives = it.next().context("--lives needs a value")?.parse()?;
                Ok(true)
            };
            EngineArgs::parse_with(s.split_whitespace().map(String::from), "usage", &mut game)
        };
        let args = parse("--lives 3 --seed 7").unwrap().unwrap();
        assert_eq!(args.seed, Some(7));
        let missing = parse("--seed 7 --lives").unwrap_err().to_string();
        assert_eq!(missing, "--lives needs a value");
        let unknown = parse("--live 3").unwrap_err().to_string();
        assert_eq!(unknown, "unknown option --live\n\nusage");
        assert_eq!(lives, 3);
    }

    #[test]
    fn the_brush_radius_stays_in_the_range_of_the_keys() {
        let radius = |s: &str| parse(s).unwrap().unwrap().start_brush_radius_voxels();
        assert_eq!(radius(""), BRUSH_RADIUS_VOXELS);
        assert_eq!(radius("--brush-radius 6"), 6.0);
        assert_eq!(radius("--brush-radius 0"), BRUSH_RADIUS_MIN_VOXELS);
        assert_eq!(radius("--brush-radius 99"), BRUSH_RADIUS_MAX_VOXELS);
    }

    #[test]
    fn parses_measurement_flags() {
        let a = parse(
            "--voxel-size 0.5 --no-vsync --size 1280x720 --bench-seconds 10 --screenshot a.png \
             --flight-km 2 --flight-speed 50 --edit-test --lod-radius 6 --seed 7 --workers 3 \
             --brush-radius 6 --no-overlay --radius-km 50 --lod-levels 10 --descent \
             --descent-top 80 --descent-climb 20 --time-of-day 0.25 --warp 60 --exposure -1 \
             --pitch -30 --heading 45 --walk --atlas-dir /tmp/atlas --no-atlas-cache \
             --planet light-dry-old",
        )
        .unwrap()
        .unwrap();
        assert_eq!(a.atlas_dir, Some(PathBuf::from("/tmp/atlas")));
        assert!(a.no_atlas_cache);
        assert_eq!(a.voxel_size_m, Some(0.5));
        assert!(!a.vsync);
        assert_eq!((a.width, a.height), (1280, 720));
        assert_eq!(a.bench_seconds, Some(10.0));
        assert_eq!(a.screenshot, Some(PathBuf::from("a.png")));
        assert_eq!(a.flight_km, Some(2.0));
        assert_eq!(a.flight_speed_m_s, 50.0);
        assert!(a.edit_test);
        assert_eq!(a.lod_radius_chunks, Some(6.0));
        assert_eq!(a.lod_levels, Some(10));
        assert_eq!(a.radius_km, Some(50.0));
        assert_eq!(a.planet.as_deref(), Some("light-dry-old"));
        assert!(a.descent);
        assert_eq!((a.descent_top_km, a.descent_climb_s), (80.0, 20.0));
        assert_eq!(a.time_of_day, Some(0.25));
        assert_eq!(a.warp, Some(60.0));
        assert_eq!(a.exposure_ev, Some(-1.0));
        assert!(!a.auto_exposure);
        let auto = parse("--screenshot a.png --auto-exposure")
            .unwrap()
            .unwrap();
        assert!(auto.auto_exposure && auto.exposure_ev.is_none());
        assert_eq!(a.pitch_deg, Some(-30.0));
        assert_eq!(a.heading_deg, Some(45.0));
        assert!(a.walk && !a.walk_test);
        assert_eq!(a.seed, Some(7));
        assert_eq!(a.workers, Some(3));
        assert_eq!(a.brush_radius_voxels, Some(6.0));
        assert!(a.no_overlay);
        assert!(a.automated());
    }

    #[test]
    fn parses_the_m4_attribution_flags() {
        let none = parse("").unwrap().unwrap();
        assert!(!(none.no_shadows || none.no_ao || none.no_bloom || none.no_water));
        let all =
            parse("--no-shadows --no-ao --no-bloom --no-water --no-vegetation --no-surface-map")
                .unwrap()
                .unwrap();
        assert!(all.no_shadows && all.no_ao && all.no_bloom && all.no_water && all.no_vegetation);
        assert!(all.no_surface_map && !none.no_surface_map);
        assert!(!none.no_vegetation && !none.no_impostors);
        assert!(parse("--no-impostors").unwrap().unwrap().no_impostors);
        assert!(!all.automated());
    }

    #[test]
    fn a_scripted_game_is_an_automated_run_at_the_high_preset() {
        let mut args = parse("").unwrap().unwrap();
        assert!(!args.automated());
        args.scripted = true;
        assert!(args.automated());
        let (preset, _) = args.fallback_quality(AdapterKind::Integrated);
        assert_eq!(preset, QualityPreset::High);
    }

    #[test]
    fn parses_the_scaling_flags() {
        let none = parse("").unwrap().unwrap();
        assert!(none.quality.is_none() && none.render_scale.is_none());
        assert!(!none.dynamic_resolution && none.frame_time_target_ms.is_none());
        let a = parse(
            "--quality Medium --render-scale 0.6 --dynamic-resolution --frame-time-target 8.3",
        )
        .unwrap()
        .unwrap();
        assert_eq!(a.quality, Some(QualityPreset::Medium));
        assert_eq!(a.render_scale, Some(0.6));
        assert!(a.dynamic_resolution);
        assert_eq!(a.frame_time_target_ms, Some(8.3));
        assert!(parse("--quality epic").is_err());
        assert!(a.weather.is_none());
        let fog = parse("--weather Fog").unwrap().unwrap();
        assert_eq!(fog.weather, Some(Weather::Fog));
        assert!(parse("--weather rain").is_err() && parse("--weather").is_err());
        // The last --size wins (the bench script passes one before the run's own).
        let size = parse("--size 1920x1080 --size 2880x1920").unwrap().unwrap();
        assert_eq!((size.width, size.height), (2880, 1920));
    }

    /// Automated runs measure at High unless a preset is named (M4.7, D46); interactive runs keep
    /// the adapter's choice.
    #[test]
    fn automated_runs_fall_back_to_high_and_interactive_runs_to_the_adapter() {
        for flags in [
            "--descent",
            "--walk-test",
            "--flight-km 2",
            "--bench-seconds 30 --edit-test",
            "--bench-seconds 10",
            "--screenshot a.png",
            "--river-walk",
            "--flight-fast",
        ] {
            let a = parse(flags).unwrap().unwrap();
            for kind in [
                AdapterKind::Integrated,
                AdapterKind::Software,
                AdapterKind::Discrete,
            ] {
                assert_eq!(a.fallback_quality(kind).0, QualityPreset::High, "{flags}");
            }
        }
        let interactive = parse("").unwrap().unwrap();
        for kind in [
            AdapterKind::Integrated,
            AdapterKind::Software,
            AdapterKind::Discrete,
        ] {
            assert_eq!(
                interactive.fallback_quality(kind).0,
                QualityPreset::for_adapter(kind)
            );
        }
        // A named preset, on the command line or in the file, wins over the fallback.
        let descent = parse("--descent --quality low").unwrap().unwrap();
        let fallback = descent.fallback_quality(AdapterKind::Integrated).0;
        let config =
            vx_core::WorldConfig::from_ron_str_with_quality("(quality: Medium)", None, fallback)
                .unwrap();
        assert_eq!(config.quality, Some(QualityPreset::Medium));
        let config =
            vx_core::WorldConfig::from_ron_str_with_quality("()", descent.quality, fallback)
                .unwrap();
        assert_eq!(config.quality, Some(QualityPreset::Low));
        let config = vx_core::WorldConfig::from_ron_str_with_quality("()", None, fallback).unwrap();
        assert_eq!(config.quality, Some(QualityPreset::High));
    }

    #[test]
    fn rejects_unknown_and_incomplete_flags() {
        assert!(parse("--fast").is_err());
        assert!(parse("--voxel-size").is_err());
        assert!(parse("--size 100").is_err());
        assert!(parse("--flight-km 0").is_err());
        assert!(parse("--flight-fast --fast-speed 0").is_err());
        let fast = parse("--flight-fast --fast-speed 500 --fast-height 150 --fast-seconds 12")
            .unwrap()
            .unwrap();
        assert!(fast.flight_fast && fast.automated());
        let lod = parse("--lod-lead 0 --lod-fade 0.5").unwrap().unwrap();
        assert_eq!((lod.lod_lead_s, lod.lod_fade_s), (Some(0.0), Some(0.5)));
        assert_eq!(
            (fast.fast_speed_m_s, fast.fast_height_m, fast.fast_seconds),
            (500.0, 150.0, 12.0)
        );
        assert!(parse("--help").unwrap().is_none());
        assert!(!parse("").unwrap().unwrap().automated());
        let walk = parse("--walk-test").unwrap().unwrap();
        assert!(walk.automated() && walk.bench_seconds == Some(WALK_TEST_SECONDS));
        let river = parse("--river-walk").unwrap().unwrap();
        assert!(river.automated() && river.walk_test && river.river_walk);
        assert_eq!(river.bench_seconds, Some(RIVER_WALK_SECONDS));
    }

    #[test]
    fn interactive_runs_adapt_and_automated_runs_stay_fixed() {
        let control = |s: &str| parse(s).unwrap().unwrap().exposure().control();
        assert_eq!(control(""), ExposureControl::Auto { bias_ev: 0.0 });
        assert_eq!(
            control("--exposure 1.5"),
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
                control(automated),
                ExposureControl::Fixed {
                    ev: DEFAULT_EXPOSURE_EV
                },
                "{automated}"
            );
            let auto = format!("{automated} --auto-exposure --exposure -0.5");
            assert_eq!(
                control(&auto),
                ExposureControl::Auto { bias_ev: -0.5 },
                "{auto}"
            );
            // Each flag alone: the stops fix the exposure, the automatic one starts unbiased.
            let fixed = format!("{automated} --exposure 1.5");
            assert_eq!(
                control(&fixed),
                ExposureControl::Fixed { ev: 1.5 },
                "{fixed}"
            );
            let auto = format!("{automated} --auto-exposure");
            assert_eq!(
                control(&auto),
                ExposureControl::Auto { bias_ev: 0.0 },
                "{auto}"
            );
        }
    }

    #[test]
    fn no_bloom_reaches_the_exposure() {
        let lighting = LightingParams::default();
        let bloom = |s: &str| {
            let exposure = parse(s).unwrap().unwrap().exposure();
            exposure.post_params(&lighting).bloom_intensity
        };
        assert_eq!(bloom(""), lighting.bloom_intensity);
        assert_eq!(bloom("--no-bloom"), 0.0);
    }
}
