use std::path::PathBuf;

use anyhow::Context as _;

use crate::aboard;
use crate::script::Stage;

/// The command line options that belong to this game rather than to the engine.
#[derive(Debug, Clone, Default)]
pub struct GameArgs {
    /// Hide the HUD (with `--no-overlay`, screenshots of the terrain alone).
    pub no_hud: bool,
    /// Open the list of sighted and found landmarks at the start (D70; L toggles it).
    pub landmark_list: bool,
    /// Hold the map up from the start (M toggles it).
    pub map: bool,
    pub ship: aboard::Options,
    /// Run the script of the first flight and report (`crate::script`).
    pub flight_test: bool,
    /// Run the script of the trip to orbit instead, and which part of it.
    pub orbit_test: bool,
    pub orbit_stage: Option<Stage>,
    /// Pictures of its stages go into this folder.
    pub flight_shots: Option<PathBuf>,
    /// Its path goes into this file.
    pub flight_log: Option<PathBuf>,
}

/// Every option of the engine and of the game, in one text.
pub const USAGE: &str = "\
vx_game: Voxel Engine M4

USAGE: vx_game [OPTIONS]

OPTIONS:
    --assets <dir>          asset directory (default: $VX_ASSETS or the repo's assets/)
    --voxel-size <m>        override voxel_size_m from assets/config/world.ron for this run
    --lod-radius <chunks>   override lod_radius_chunks for this run
    --lod-levels <n>        override lod_levels for this run
    --lod-lead <s>          override lod_lead_s, the octree's look ahead (0 refines around the
                            camera only)
    --lod-fade <s>          override lod_fade_s, the level change crossfade (0 swaps at once)
    --radius-km <km>        override the planet radius from assets/config/system.ron (the river
                            area threshold scales with the surface, the relief, ocean depth and
                            shape noise with the square root of the radius)
    --planet <name>         a planet preset from assets/config/planets/ (default, light-dry-old,
                            heavy-wet-young) in place of the planet block of system.ron
    --seed <n>             override the world seed for this run
    --workers <n>           worker threads for the job system (default: cores minus one)
    --no-vsync              present without waiting for vertical blank (uncapped frame rate)
    --size <WxH>            window size in physical pixels (default 1920x1080)
    --bench-seconds <s>     measure frame times after warm up, print a BENCH line, exit
    --flight-km <km>        fly a square loop of this side during the measurement
    --flight-speed <m/s>    flight speed (default 100)
    --descent               stand on the surface, climb to orbit and come back (the M2 exit run)
    --descent-top <km>      altitude of the descent's top (default 100)
    --descent-climb <s>     seconds for the climb and for the way down (default 30)
    --flight-fast           fly a straight line low and fast along the start heading (the
                            streaming stress run, M4.8 S)
    --fast-speed <m/s>      speed of --flight-fast (default 300)
    --fast-height <m>       height of --flight-fast above the terrain (default 300)
    --fast-seconds <s>      length of --flight-fast (default 30)
    --time-of-day <f>       local solar time at the start, fraction of a day (0.25 sunrise)
    --warp <x>              simulation seconds per real second at startup (default 1)
    --exposure <ev>         a fixed exposure in stops (default: automatic, but fixed at 0.5 in
                            automated runs); with --auto-exposure, the bias of the automatic one
    --auto-exposure         the automatic exposure in an automated run too (automated runs are
                            fixed so BENCH lines and screenshots are reproducible)
    --weather <state>       hold the local air at clear, haze, fog or overcast (default: from the
                            climate, the ground and the hour at the camera)
    --altitude <km>         start this high above the terrain looking down at the planet
    --latitude <deg>        start latitude (default 25)
    --longitude <deg>       start longitude, east positive (default 0)
    --pitch <deg>           start pitch, negative looks down (default about -2)
    --heading <deg>         start heading clockwise from north (default: facing the sun)
    --walk                  start standing in walk mode even in an automated run
    --walk-test             walk, sprint and jump along the view during the measurement
                            (20 s unless --bench-seconds says otherwise), report in the BENCH line
    --river-walk            the walk test along the bank of the river nearest the start,
                            downstream (30 s unless --bench-seconds says otherwise)
    --flight-test           by script on foot into the hauler, over the valley, down on a slope and on
                            water, with a walk aboard and outside; report in the BENCH-FLIGHT line
    --orbit-test            by script and the keys 1 to 3 from the valley to orbit, to the main ship and
                            through its rooms, and back to the valley, with a walk aboard on each
                            way; report in the BENCH-TRIP line (about 11 minutes)
    --orbit-stage <part>    of --orbit-test all (default), or another trip: hand, to orbit and back by
                            the pilot's keys alone (about 12 minutes), courses, the same by the
                            keys 1 and 3 (about 6 minutes), direct, by the keys 2 and 3 to the
                            main ship without a stop in orbit and back (about 9 minutes), or view,
                            over the valley steered by the view (about 5 minutes)
    --flight-shots <dir>    save a picture at each stage of --flight-test or --orbit-test; with
                            --no-overlay --auto-exposure, or they are covered and dark indoors
    --flight-log <file>     write the path of either, ten lines a second, as a table
    --edit-test             apply scripted brushes during the measurement
    --landmark-list         open the list of sighted and found landmarks (L toggles it)
    --map                   hold up the map, a small planet with the places on it (M toggles it)
    --brush-radius <voxels> brush radius at startup (default 3)
    --no-overlay            hide the debug overlay (shown by default in automated runs, F3 otherwise)
    --no-hud                hide the HUD (with --no-overlay, the terrain alone)
    --screenshot <path>     save a PNG after warm up (and after any benchmark), exit
    --atlas-dir <dir>       planet atlas cache directory (default $VX_ATLAS_DIR or
                            ~/.cache/voxel-engine/atlas)
    --no-atlas-cache        build the planet atlas without reading or writing the cache
    --no-shadows            draw without the shadow cascades (the sun's by day, the moon's at
                            night)
    --no-ao                 draw without ambient occlusion (the AO passes are skipped)
    --full-res-lighting     shade the sky ambient and the aerial perspective per pixel instead of
                            at half resolution (the A/B of lighting.half_res_ambient)
    --no-bloom              draw without bloom (the first level still feeds the exposure)
    --no-water              draw without the ocean, lakes and rivers (the A/B that measures the
                            water's share of the lighting pass)
    --no-vegetation         draw without the plants and rocks (the A/B that measures their
                            share of the G-buffer and shadow passes)
    --no-ships              play without the ships (the A/B that measures their share)
    --aboard <room>         start in a room of the hauler: cockpit, crew, passage, hold or engine;
                            outside looks at it from before it
    --sit                   start in the pilot seat
    --chase                 with --sit or --at-main-ship: start with the view from behind the ship;
                            with --flight-test or --orbit-test: see it so whenever in the seat
    --at-main-ship          start docked at the main ship over the equator, in the pilot seat; with
                            --aboard also in its rooms corridor, cabin or hatch, or outside of it
    --ship-lamps <on|off>   the lamps in the hauler's rooms at the start (default on)
    --no-surface-map        draw the far terrain without the planet surface map (neither loaded
                            nor baked; the A/B of its cost and look)
    --no-impostors          draw the trees as models to the vegetation range, without impostors
                            or the far canopy relief (the M4.6 look)
    --quality <preset>      low, medium, high or ultra (default: quality in world.ron, else
                            medium on an integrated GPU and high otherwise); fields written in
                            world.ron still override the preset
    --render-scale <f>      render the scene at this share of the window, 0.5 to 1.0, and
                            upscale it (default: the preset's)
    --dynamic-resolution    adjust the render scale to hold the GPU frame time target
    --frame-time-target <ms> the GPU time per frame dynamic resolution holds (default 16)
    -h, --help              print this help

CONTROLS: a left click captures the mouse (Esc releases it; Esc quits when it is free), or
hold the right mouse button to look. V switches walk and fly. Walk: WASD, Space jumps, Shift
sprints, E uses what is looked at (the door, the seat, the lamps). In the pilot's seat: the
ship comes round to where the mouse looks, Alt held looks around, V changes to the view from
behind the ship and back, R starts and stops the engines, W and S ahead and back, A and D turn
the ship without the mouse, Space and C up and down
(to orbit: hold Space up to 25 km, then W until in orbit; C comes down), Left and Right
drift, Shift faster, G legs, B ball turret, L lamps, X flight computer off and on, 1, 2 and 3
fly the ship by itself to orbit, to the main ship and to the river valley (the same key
again, or a flight key, takes it back), Space held at a dock leaves it, E stands up. Fly: WASD, Space or E up, Q or C down
(up is away from the planet, speed follows altitude), scroll to scale the speed. Left mouse
button applies the brush, B switches dig and place, [ and ] change the brush radius. N drops a waypoint at the aimed point, Tab
cycles the active one, Backspace removes it. Landmarks within sight show as faint marks with
their name; arriving at one finds it (a named waypoint); L lists the sighted and found ones.
M holds up the map, everywhere, and puts it away. H toggles the HUD, F3 the debug overlay. , and . slow or speed up time (the slowest step
pauses), - and = change the exposure, F12 screenshot.";

impl GameArgs {
    /// Sets the option of a flag, with its value from `rest`; `Ok(false)` for one that is not the
    /// game's.
    pub fn take_flag(
        &mut self,
        flag: &str,
        rest: &mut dyn Iterator<Item = String>,
    ) -> anyhow::Result<bool> {
        match flag {
            "--no-hud" => self.no_hud = true,
            "--landmark-list" => self.landmark_list = true,
            "--map" => self.map = true,
            "--flight-test" => self.flight_test = true,
            "--orbit-test" => self.orbit_test = true,
            "--orbit-stage" => {
                let stage = rest.next().context("--orbit-stage needs a part")?;
                self.orbit_stage = Some(match stage.as_str() {
                    "all" => Stage::All,
                    "hand" => Stage::Hand,
                    "courses" => Stage::Courses,
                    "direct" => Stage::Direct,
                    "view" => Stage::View,
                    _ => {
                        anyhow::bail!(
                            "--orbit-stage is all, hand, courses, direct or view, not {stage}"
                        )
                    }
                });
            }
            "--flight-shots" => {
                let dir = rest.next().context("--flight-shots needs a folder")?;
                self.flight_shots = Some(PathBuf::from(dir));
            }
            "--flight-log" => {
                let file = rest.next().context("--flight-log needs a file")?;
                self.flight_log = Some(PathBuf::from(file));
            }
            _ => return self.ship.take_flag(flag, rest),
        }
        Ok(true)
    }

    /// What is said of the flags that do nothing without another one, or against it.
    pub fn idle_flags(&self, no_ships: bool) -> Vec<&'static str> {
        [
            (
                self.orbit_stage.is_some() && !self.orbit_test,
                "--orbit-stage does nothing without --orbit-test",
            ),
            (
                self.ship.at_main_ship && no_ships,
                "--at-main-ship does nothing with --no-ships",
            ),
            (
                self.ship.chase && !(self.ship.sits() || self.flight_test || self.orbit_test),
                "--chase does nothing without --sit, --at-main-ship alone or a flight script",
            ),
        ]
        .into_iter()
        .filter_map(|(is_idle, told)| is_idle.then_some(told))
        .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::VoxelGame;
    use vx_engine::{EngineArgs, Game as _, parse_args};

    fn parse(s: &str) -> anyhow::Result<Option<(EngineArgs, GameArgs)>> {
        parse_args::<VoxelGame>(s.split_whitespace().map(String::from))
    }

    /// The first word of every usage line that starts with a flag.
    fn usage_flags() -> Vec<String> {
        USAGE
            .lines()
            .filter_map(|l| l.split_whitespace().next())
            .filter(|w| w.starts_with("--"))
            .map(String::from)
            .collect()
    }

    #[test]
    fn engine_and_game_flags_mix_in_any_order() {
        let (e, g) = parse("--no-hud --seed 12 --map --landmark-list --walk-test")
            .unwrap()
            .unwrap();
        assert!(g.no_hud && g.landmark_list && g.map && e.walk_test);
        assert_eq!(e.seed, Some(12));
    }

    #[test]
    fn the_trip_to_orbit_has_its_stages() {
        let (_, game) = parse("--orbit-test --orbit-stage hand").unwrap().unwrap();
        assert!(VoxelGame::scripted(&game) && game.orbit_test && !game.flight_test);
        assert_eq!(game.orbit_stage, Some(Stage::Hand));
        let (_, game) = parse("--orbit-stage courses").unwrap().unwrap();
        assert_eq!(game.orbit_stage, Some(Stage::Courses));
        let (_, game) = parse("--orbit-stage direct").unwrap().unwrap();
        assert_eq!(game.orbit_stage, Some(Stage::Direct));
        let (_, game) = parse("--orbit-test").unwrap().unwrap();
        assert_eq!(game.orbit_stage.unwrap_or_default(), Stage::All);
        assert!(parse("--orbit-stage moon").is_err());
        assert!(parse("--orbit-stage").is_err());
    }

    #[test]
    fn a_flag_that_does_nothing_says_so() {
        for (flags, told) in [
            ("--orbit-stage hand", Some("--orbit-test")),
            ("--orbit-test --orbit-stage hand", None),
            ("--at-main-ship --no-ships", Some("--no-ships")),
            ("--at-main-ship", None),
            ("--no-ships", None),
        ] {
            let (engine, game) = parse(flags).unwrap().unwrap();
            let idle = game.idle_flags(engine.no_ships);
            assert_eq!(idle.len(), usize::from(told.is_some()), "{flags}");
            assert!(told.is_none_or(|told| idle[0].contains(told)), "{flags}");
        }
    }

    #[test]
    fn the_flag_chase_needs_a_seat() {
        for (flags, is_idle) in [
            ("--chase", true),
            ("--aboard crew --chase", true),
            ("--at-main-ship --aboard cabin --chase", true),
            ("--sit --chase", false),
            ("--flight-test --chase", false),
            ("--at-main-ship --chase", false),
        ] {
            let (_, game) = parse(flags).unwrap().unwrap();
            assert_eq!(!game.idle_flags(false).is_empty(), is_idle, "{flags}");
        }
    }

    #[test]
    fn every_flag_in_the_usage_text_is_known() {
        assert!(usage_flags().len() > 50);
        for flag in usage_flags() {
            let err = parse(&flag)
                .err()
                .map(|e| e.to_string())
                .unwrap_or_default();
            assert!(!err.contains("unknown option"), "{flag}: {err}");
        }
    }

    #[test]
    fn an_unknown_flag_names_itself_and_prints_the_usage() {
        let err = parse("--warpp 3").unwrap_err().to_string();
        assert!(err.contains("unknown option --warpp") && err.contains("--walk-test"));
    }
}
