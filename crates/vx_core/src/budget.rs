//! Performance budgets as named constants (engineering rule 4). The values come from the design
//! document's budgets table and change only with measurements recorded in the roadmap.

use std::collections::HashMap;
use std::time::{Duration, Instant};

/// Budgets for the Apple M1 baseline at the design defaults (D11).
pub struct Budgets;

impl Budgets {
    /// Whole frame at 60 fps: one 60 Hz period (16.667 ms) rounded up, so a vsync locked frame
    /// is within budget rather than reported at 100.4 percent.
    pub const FRAME_MS: f64 = 16.7;
    /// Main thread work per frame: scheduling, streaming bookkeeping, uploads and egui.
    pub const MAIN_THREAD_MS: f64 = 3.0;
    /// GPU time for the terrain pass.
    pub const TERRAIN_DRAW_MS: f64 = 6.0;
    /// GPU time of the cull and compaction of the main view at 1080p and 600 km (D46): 0.7 ms at
    /// 10 km in M2, about 1.7 ms derived from the M3 stand at 600 km; measured directly from M4.
    pub const CULL_MS: f64 = 1.75;
    /// GPU time of the sun's shadow cascades per frame, mean and p95, including their per view
    /// culls and the far shadow pass (D37, D38, D46; estimated 1.0 ms, peak 1.2 ms).
    pub const SHADOW_MS: f64 = 1.5;
    /// GPU time of the half resolution ambient occlusion with its prefilter and denoise (D40,
    /// D46; estimated 0.55 ms).
    pub const AO_MS: f64 = 0.7;
    /// GPU time of the atmosphere LUTs, the sky SH projection and the lighting pass without the
    /// water share (D46; supersedes the 1.5 ms of D25 and the design document, since the
    /// lighting pass gains the shadow lookup, GGX, the directional ambient, AO, the moon and the
    /// stars).
    pub const SKY_AND_LIGHTING_MS: f64 = 1.9;
    /// GPU time of the bloom pyramid, the exposure histogram and the tonemap (D41, D46; estimated
    /// 0.45, 0.05 and 0.25 ms).
    pub const POST_MS: f64 = 0.75;
    /// GPU time of sky and post together, the roadmap's M4 exit: [`Budgets::SKY_AND_LIGHTING_MS`]
    /// plus [`Budgets::POST_MS`] (2.65 ms) under this in every run (D46). The exit counts the
    /// lighting pass without the water share, which only the `--no-water` A/B separates, so a
    /// measured sky and post time with water on is an upper bound of the exit's figure.
    pub const SKY_AND_POST_MS: f64 = 3.0;
    /// GPU time of the water at 1080p (D33, D36): since D42 its share of the lighting pass, which
    /// shades the ocean, the lakes and the rivers over the terrain, measured as the difference of
    /// an A/B with `--no-water`; no pass times it alone. Measured 2026-10-28 on the M1 as a pass
    /// of its own: 0.45 ms at a shore, 0.5 ms from orbit, 1.0 to 1.2 ms when water fills the
    /// screen from a few hundred metres, so the 0.75 ms first guess was revised to the measured
    /// full screen cost; the worst share inside the lighting pass measured 0.94 ms (workstream L).
    pub const WATER_MS: f64 = 1.25;
    /// GPU time of the river depth pass, the river strips drawn depth only for the water (D33,
    /// D46; estimated 0.05 ms).
    pub const RIVER_DEPTH_MS: f64 = 0.1;
    /// GPU time of the vegetation at 1080p (D59): the instances draw after the terrain inside
    /// the G-buffer pass and inside the near shadow cascades' depth passes (a pass of their own
    /// would reload and store the G-buffer, about 2 ms on the M1), so their share is measured as
    /// the difference of an A/B with `--no-vegetation`, plus the instance cull, which is timed as
    /// its own compute pass. Proposed by the M4.6 work order for the G-buffer and shadow share.
    /// Measured 2026-12-24 on the Radeon 860M at High, 1080p, walking in grassland (seed 12,
    /// 300 km): 0.25 ms by that A/B with the ground plants of D74 (one run each). The plants the
    /// terrain pass draws beyond them stay on in the A/B and count to the terrain.
    pub const VEGETATION_MS: f64 = 1.0;
    /// GPU bytes of the vegetation (D59): the model pool, the instance pool and its batch table,
    /// the visible lists of the main view and the near cascades and the draw arguments, and
    /// since M4.8 V the impostor lists and the impostor atlas (at most
    /// [`Budgets::GPU_IMPOSTOR_BYTES`]). Proposed by the M4.6 work order at 48 MB, raised by the
    /// atlas's budget in M4.8 V.
    pub const GPU_VEGETATION_BYTES: usize = 88_000_000;
    /// GPU bytes of the tree impostor atlas (M4.8 V): albedo and normal arrays with their mips,
    /// one layer per tree model; the view size shrinks to stay within it when a world has many
    /// tree variants (34 MB for the 12 models of the design default at 64 texels per view).
    pub const GPU_IMPOSTOR_BYTES: usize = 36_000_000;
    /// Generate plus mesh of one 32^3 chunk on one worker.
    pub const CHUNK_GENERATE_MESH_MS: f64 = 4.0;
    /// Compressed voxel data resident in RAM, apron included: 1.5 GB (decimal, as in the design
    /// document and the overlay).
    pub const RESIDENT_VOXEL_BYTES: usize = 1_500_000_000;
    /// Terrain vertex and index pools plus material textures in VRAM: 1.5 GB.
    pub const GPU_TERRAIN_BYTES: usize = 1_500_000_000;
    /// Water system resources in VRAM (D33, D52, D57): the river vertex and index pools (32
    /// MiB), the river placement buffer, the river depth and attribute targets, the river look
    /// palette, the water level map and the 3D wave pattern texture. Nominal sizes from the
    /// formats at the design defaults and a 1920x1080 drawable: 33.6 MB of pools (the corridor's
    /// 16 byte vertex; the resident set of the seed 1 planet peaks at 11.6 MB of them), 0.8 MB of
    /// placements for 16,384 river tiles, 8.3 MB of river depth, 8.3 MB of river attributes
    /// (`R32Uint`), 12 KB of palette, 12.6 MB of level map at 512 atlas cells per face
    /// (`AtlasParams::cells_per_face`, 6 faces of (cells + 1)^2 nodes of 8 bytes, growing with
    /// the square of the cell count up to 201.5 MB at the 2048 cell limit) and 1.0 MB of wave
    /// pattern, 64.6 MB in all (72.6 MB with the 48 MiB pools of the strips before M4.6). The
    /// two river targets scale with the drawable (77.5 MB in all at 2560x1440); the other parts
    /// do not.
    pub const GPU_WATER_BYTES: usize = 80_000_000;
    /// Screen sized frame targets in VRAM for a 1920x1080 drawable: the G-buffer albedo
    /// (`Rgba8UnormSrgb`, 4 bytes per pixel) and normal (`Rgba16Float`, 8), the `Depth32Float`
    /// depth (4) and the HDR target (`Rgba16Float`, 8), 24 bytes per pixel since the water fold
    /// removed the second HDR target (D42), 49.8 MB. The river depth target is counted in
    /// [`Budgets::GPU_WATER_BYTES`]. A larger drawable exceeds this by design (a 2560x1440 one
    /// needs 88.5 MB), which the overlay and the debug check then report.
    pub const GPU_FRAME_TARGET_BYTES: usize = 56_000_000;
    /// Every frame resource in VRAM besides the terrain pools and textures (D46), summed by the
    /// renderer's `GpuMemory`: the frame targets (49.8 MB at 1080p), the water system with its
    /// river pools and targets (64.6 MB, [`Budgets::GPU_WATER_BYTES`]), the shadow array (33.6
    /// MB at 2048 texels and three cascades), the AO depth mips and targets (6.4 MB), the bloom
    /// chains and the exposure buffers (6.9 MB), the star buckets (0.7 MB), the atmosphere LUTs
    /// (1.0 MB), the cull's chunk table, visible lists and counters (6.8 MB with a full table)
    /// and the half resolution lighting layers (12.4 MB, M4.6), 182.2 MB at 1080p and the
    /// defaults (177.7 MB at the M4 close; D46 estimated 177.6 MB with the far shadow and
    /// elevation maps of the D38 stretch, not built, and 3.8 MB of AO). A 2560x1440 drawable
    /// needs 253.8 MB, still inside. Terrain pools and textures stay under
    /// [`Budgets::GPU_TERRAIN_BYTES`].
    pub const GPU_FRAME_RESOURCES_BYTES: usize = 256_000_000;
    /// The planet surface map the far terrain samples (M4.8 A): 16.8 MB at the default 2048
    /// texels per face as BC1 with mips, 33.6 MB as the RGBA8 fallback one level down; a 4096
    /// texel BC1 map (67.1 MB) does not fit.
    pub const GPU_SURFACE_MAP_BYTES: usize = 64 * 1024 * 1024;
    /// Mesh bytes copied to the GPU per frame; the upload stage stops for the frame once reached.
    /// The budget of a camera at rest; it rises with the speed towards
    /// [`Budgets::UPLOAD_BYTES_PER_FRAME_FAST`] (M4.8 S).
    pub const UPLOAD_BYTES_PER_FRAME: usize = 4_000_000;
    /// The upload budget of a camera at [`Budgets::STREAMING_FAST_SPEED_M_S`] or faster (M4.8
    /// S): fast flight needs the chunks it outruns uploaded sooner, and an upload costs about
    /// 1 ms of main thread per 4 MB on the Radeon 860M, inside [`Budgets::MAIN_THREAD_MS`].
    pub const UPLOAD_BYTES_PER_FRAME_FAST: usize = 8_000_000;
    /// Octree split starts per update for a camera at rest (`vx_voxel::lod`, D20).
    pub const SPLIT_STARTS_PER_UPDATE: usize = 64;
    /// Octree split starts per update at [`Budgets::STREAMING_FAST_SPEED_M_S`] or faster (M4.8
    /// S); each start requests up to eight keys, ranked by when the camera needs them.
    pub const SPLIT_STARTS_PER_UPDATE_FAST: usize = 192;
    /// Camera speed at which the streaming budgets reach their fast values, rising linearly from
    /// rest (M4.8 S): the fast low flight of the M4.8 exit.
    pub const STREAMING_FAST_SPEED_M_S: f64 = 300.0;
    /// Queued jobs above which the split starts stay at their value at rest whatever the speed
    /// (M4.8 S): more starts would only lengthen a queue the workers are not draining, and the
    /// octree's update walks every pending key.
    pub const STREAMING_QUEUED_JOBS_MAX: usize = 16_000;
    /// Frames between re-rankings of the queued jobs' heap (M4.8 S); the priority cells change at
    /// once, the heap is rebuilt by a worker this often.
    pub const STREAMING_RERANK_FRAMES: u64 = 4;
    /// GPU time of the ships at 1080p with their shadows (D77, proposed): the ship shadow and ship
    /// light passes have timers; the share in the G-buffer pass and the shadow lookup is the
    /// difference of an A/B with `--no-ships`.
    pub const SHIP_GPU_MS: f64 = 1.0;
    /// GPU bytes of the ships (D77, proposed): meshes, light maps, instrument texture and shadow
    /// maps.
    pub const GPU_SHIP_BYTES: usize = 64_000_000;
    /// Main thread time per frame of the ship physics and the ships' bookkeeping, inside
    /// [`Budgets::MAIN_THREAD_MS`] (ships design, proposed).
    pub const SHIP_MAIN_MS: f64 = 1.0;
    /// Bytes of a finished ship mesh copied to the GPU per frame, beside
    /// [`Budgets::UPLOAD_BYTES_PER_FRAME`]: about a quarter of a millisecond of
    /// [`Budgets::SHIP_MAIN_MS`]. The ship is drawn once it is whole.
    pub const SHIP_UPLOAD_BYTES_PER_FRAME: usize = 1_000_000;
    /// GPU time of the planet in the player's hand at 1080p while it is held (D104, proposed).
    pub const HOLOGRAM_GPU_MS: f64 = 0.3;
    /// GPU bytes of the hologram (D104, proposed): the planet's picture, 1.6 MB at 256 texels per
    /// edge of a face, with the marks and lines.
    pub const GPU_HOLOGRAM_BYTES: usize = 2_500_000;
    /// Terrain triangles on screen after culling.
    pub const TERRAIN_TRIANGLES_ON_SCREEN: u64 = 3_000_000;
}

// The D46 table: sky and post fit the roadmap's exit, and the GPU passes fit a 60 Hz frame.
const _: () = assert!(Budgets::SKY_AND_LIGHTING_MS + Budgets::POST_MS <= Budgets::SKY_AND_POST_MS);
const _: () = assert!(
    Budgets::CULL_MS
        + Budgets::SHADOW_MS
        + Budgets::TERRAIN_DRAW_MS
        + Budgets::RIVER_DEPTH_MS
        + Budgets::AO_MS
        + Budgets::SKY_AND_LIGHTING_MS
        + Budgets::WATER_MS
        + Budgets::POST_MS
        <= Budgets::FRAME_MS
);
const _: () = assert!(Budgets::GPU_FRAME_TARGET_BYTES <= Budgets::GPU_FRAME_RESOURCES_BYTES);

/// One measured value against its budget, for the overlay and the debug checks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BudgetUse {
    /// Name shown in the overlay. The monitor rate limits its warnings per name, so each budget needs its own.
    pub name: &'static str,
    /// Measured value in the unit of `unit`.
    pub used: f64,
    /// Limit in the unit of `unit`.
    pub budget: f64,
    /// Unit shown after the numbers, for example "ms" or "MB".
    pub unit: &'static str,
}

impl BudgetUse {
    /// A time in milliseconds against a budget in milliseconds.
    pub fn ms(name: &'static str, used_ms: f64, budget_ms: f64) -> Self {
        Self {
            name,
            used: used_ms,
            budget: budget_ms,
            unit: "ms",
        }
    }

    /// Bytes are displayed in megabytes (10^6).
    pub fn bytes(name: &'static str, used: usize, budget: usize) -> Self {
        Self {
            name,
            used: used as f64 / 1.0e6,
            budget: budget as f64 / 1.0e6,
            unit: "MB",
        }
    }

    /// A count (triangles, uploads) against a budget count, without a unit.
    pub fn count(name: &'static str, used: u64, budget: u64) -> Self {
        Self {
            name,
            used: used as f64,
            budget: budget as f64,
            unit: "",
        }
    }

    /// `used / budget`, or 0 for a budget of zero.
    pub fn fraction(&self) -> f64 {
        if self.budget > 0.0 {
            self.used / self.budget
        } else {
            0.0
        }
    }

    /// Whether `used` is over the budget. A value exactly at the budget is within it.
    pub fn exceeded(&self) -> bool {
        self.used > self.budget
    }
}

/// Minimum time between two warnings about the same budget, so a sustained overrun logs once
/// instead of once per frame.
const LOG_INTERVAL: Duration = Duration::from_secs(5);

/// Runtime budget check for debug builds: logs each exceeded budget, rate limited per budget, and
/// does nothing in release builds (the overlay still shows the values there).
#[derive(Debug, Default)]
pub struct BudgetMonitor {
    last_logged: HashMap<&'static str, Instant>,
}

impl BudgetMonitor {
    /// A monitor that has logged nothing yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the names of the budgets exceeded in `uses`; in debug builds also logs them.
    pub fn check(&mut self, uses: &[BudgetUse]) -> Vec<&'static str> {
        self.check_at(Instant::now(), uses)
    }

    fn check_at(&mut self, now: Instant, uses: &[BudgetUse]) -> Vec<&'static str> {
        let mut exceeded = Vec::new();
        for over in uses.iter().filter(|budget_use| budget_use.exceeded()) {
            exceeded.push(over.name);
            if cfg!(debug_assertions) {
                self.log_rate_limited(now, over);
            }
        }
        exceeded
    }

    fn log_rate_limited(&mut self, now: Instant, over: &BudgetUse) {
        let recently_logged = self
            .last_logged
            .get(over.name)
            .is_some_and(|last| now.duration_since(*last) < LOG_INTERVAL);
        if recently_logged {
            return;
        }
        self.last_logged.insert(over.name, now);
        tracing::warn!(
            budget = over.name,
            used = over.used,
            limit = over.budget,
            unit = over.unit,
            "budget exceeded: {} used {:.2}{} of {:.2}{} ({:.0}%)",
            over.name,
            over.used,
            over.unit,
            over.budget,
            over.unit,
            over.fraction() * 100.0,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_returns_exactly_the_exceeded_names() {
        let mut monitor = BudgetMonitor::new();
        let uses = [
            BudgetUse::ms("frame", 20.0, Budgets::FRAME_MS),
            BudgetUse::ms("main_thread", 1.0, Budgets::MAIN_THREAD_MS),
            BudgetUse::bytes("resident_voxels", 2048 << 20, Budgets::RESIDENT_VOXEL_BYTES),
            BudgetUse::count("triangles", 100, Budgets::TERRAIN_TRIANGLES_ON_SCREEN),
            BudgetUse::count("uploads", 5, 4),
        ];
        assert_eq!(
            monitor.check(&uses),
            ["frame", "resident_voxels", "uploads"]
        );
        assert_eq!(
            monitor.check(&uses),
            ["frame", "resident_voxels", "uploads"]
        );
    }

    #[test]
    fn under_budget_returns_empty() {
        let mut monitor = BudgetMonitor::new();
        let uses = [
            BudgetUse::ms("frame", 16.6, Budgets::FRAME_MS),
            BudgetUse::ms("terrain_draw", 0.0, Budgets::TERRAIN_DRAW_MS),
            BudgetUse::bytes("gpu_terrain", 0, Budgets::GPU_TERRAIN_BYTES),
            BudgetUse::count("triangles", 0, Budgets::TERRAIN_TRIANGLES_ON_SCREEN),
        ];
        assert!(monitor.check(&uses).is_empty());
        assert!(monitor.check(&[]).is_empty());
    }

    #[test]
    fn exactly_at_budget_is_not_exceeded() {
        let at_limit = BudgetUse::ms("frame", Budgets::FRAME_MS, Budgets::FRAME_MS);
        assert!(!at_limit.exceeded());
        assert_eq!(at_limit.fraction(), 1.0);
        assert_eq!(BudgetUse::count("zero", 1, 0).fraction(), 0.0);
    }

    #[test]
    fn bytes_display_in_megabytes() {
        let use_bytes = BudgetUse::bytes("upload", 4_000_000, Budgets::UPLOAD_BYTES_PER_FRAME);
        assert_eq!(use_bytes.used, 4.0);
        assert_eq!(use_bytes.unit, "MB");
        assert!(!use_bytes.exceeded());
        assert!(BudgetUse::bytes("upload", (4 << 20) + 1, 4 << 20).exceeded());
    }

    #[test]
    fn logging_is_rate_limited_per_budget_in_debug_builds() {
        let mut monitor = BudgetMonitor::new();
        let over = [
            BudgetUse::ms("frame", 20.0, Budgets::FRAME_MS),
            BudgetUse::ms("main_thread", 4.0, Budgets::MAIN_THREAD_MS),
        ];
        let start = Instant::now();
        assert_eq!(monitor.check_at(start, &over), ["frame", "main_thread"]);
        let within = start + Duration::from_secs(4);
        assert_eq!(monitor.check_at(within, &over), ["frame", "main_thread"]);
        let after = start + LOG_INTERVAL;
        assert_eq!(monitor.check_at(after, &over[..1]), ["frame"]);

        if cfg!(debug_assertions) {
            assert_eq!(monitor.last_logged.get("frame"), Some(&after));
            assert_eq!(monitor.last_logged.get("main_thread"), Some(&start));
        } else {
            assert!(monitor.last_logged.is_empty());
        }
    }
}
