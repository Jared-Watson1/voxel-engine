use glam::DVec3;
use vx_core::{BudgetUse, Budgets};
use vx_render::{CullStats, GpuMemory, GpuTimings, PoolStats};

use crate::harness::stats::FrameSections;
use crate::scene::world::WorldStats;

/// Values shown in the debug overlay, gathered once per frame.
pub struct OverlayData {
    pub frame_ms: f64,
    pub cpu_ms: f64,
    pub cpu_ms_max: f64,
    pub sections: FrameSections,
    pub camera_m: DVec3,
    pub speed_m_s: f64,
    pub altitude_m: f64,
    pub voxel_size_m: Option<f64>,
    pub lod: Option<(u32, f64)>,
    pub planet_radius_km: Option<f64>,
    /// The planet preset and its physical character (D69), once the world is loaded.
    pub planet: Option<String>,
    pub seed: Option<u64>,
    /// Local solar time, warp and simulation time.
    pub time: String,
    /// The exposure mode and stops (`crate::scene::exposure::Exposure::label`).
    pub exposure: String,
    /// The local air (`crate::scene::local_air::LocalAir::label`), once the world is loaded.
    pub air: Option<String>,
    pub gpu_timings: Option<GpuTimings>,
    pub workers: usize,
    pub world: Option<WorldStats>,
    pub pool: Option<PoolStats>,
    /// GPU bytes by budgeted group: the terrain and every frame resource (D46).
    pub gpu_memory: Option<GpuMemory>,
    pub cull: Option<CullStats>,
    pub budgets: Vec<BudgetUse>,
    /// The ships and where aboard the player is, empty without ships.
    pub ship_rows: Vec<(&'static str, String)>,
    /// The game's rows and its line of key help (`Game::overlay_rows`, `Game::CONTROLS`).
    pub game_rows: Vec<(&'static str, String)>,
    pub controls: &'static str,
    pub flight_progress: Option<f64>,
    pub adapter: String,
    pub present_mode: String,
    pub resolution: (u32, u32),
    /// The quality preset, the render scale and the scene size, and dynamic resolution's state
    /// (M4.7).
    pub scene: String,
    /// The planet atlas: cells, how it was obtained and its cost, continents, rivers.
    pub atlas: Option<String>,
    /// River tiles resident and drawn, the water pass time.
    pub rivers: Option<String>,
    /// Vegetation instances resident and drawn, the scatter's cost (D59).
    pub vegetation: Option<String>,
    pub shader_error: Option<String>,
    pub world_error: Option<String>,
    pub last_capture: Option<String>,
    pub profiler: Option<String>,
}

pub fn draw(ctx: &egui::Context, d: &OverlayData) {
    egui::Window::new("Voxel Engine M4")
        .default_pos([12.0, 12.0])
        .resizable(false)
        .show(ctx, |ui| {
            egui::Grid::new("frame").num_columns(2).show(ui, |ui| {
                let fps = if d.frame_ms > 0.0 {
                    1.0e3 / d.frame_ms
                } else {
                    0.0
                };
                row(ui, "frame", format!("{:.2} ms  ({fps:.0} fps)", d.frame_ms));
                row(
                    ui,
                    "cpu work",
                    format!("{:.2} ms mean, {:.2} ms max", d.cpu_ms, d.cpu_ms_max),
                );
                row(
                    ui,
                    "sections",
                    format!(
                        "polls {:.2}, update {:.2}, game {:.2}, egui {:.2}, draw list {:.2}, render {:.2} ms",
                        d.sections.polls_ms,
                        d.sections.update_ms,
                        d.sections.game_ms,
                        d.sections.egui_ms,
                        d.sections.draw_list_ms,
                        d.sections.render_ms
                    ),
                );
                row(
                    ui,
                    "camera",
                    format!(
                        "{:.1}, {:.1}, {:.1} m",
                        d.camera_m.x, d.camera_m.y, d.camera_m.z
                    ),
                );
                row(
                    ui,
                    "altitude",
                    format!("{:.1} m, speed {:.1} m/s", d.altitude_m, d.speed_m_s),
                );
                row(
                    ui,
                    "world",
                    match (d.planet_radius_km, d.voxel_size_m, d.lod, d.seed) {
                        (Some(r), Some(v), Some((levels, radius)), Some(s)) => format!(
                            "planet {r} km, voxel {v} m, {levels} levels, lod radius {radius}, seed {s}"
                        ),
                        _ => "loading".into(),
                    },
                );
                if let Some(planet) = &d.planet {
                    row(ui, "planet", planet.clone());
                }
                row(
                    ui,
                    "time",
                    format!("{}, {}", d.time, d.exposure),
                );
                if let Some(air) = &d.air {
                    row(ui, "air", air.clone());
                }
                for (label, text) in d.ship_rows.iter().chain(&d.game_rows) {
                    row(ui, label, text.clone());
                }
                if let Some(p) = d.flight_progress {
                    row(ui, "flight", format!("{:.0} %", p * 100.0));
                }
                row(ui, "gpu", d.adapter.clone());
                row(
                    ui,
                    "surface",
                    format!("{}x{} {}", d.resolution.0, d.resolution.1, d.present_mode),
                );
                row(ui, "scene", d.scene.clone());
                if let Some(p) = &d.profiler {
                    row(ui, "profiler", p.clone());
                }
                if let Some(c) = &d.last_capture {
                    row(ui, "screenshot", c.clone());
                }
            });

            ui.separator();
            egui::CollapsingHeader::new("pipeline, memory, gpu and budgets")
                .default_open(false)
                .show(ui, |ui| {
                    if let Some(w) = &d.world {
                        ui.separator();
                        ui.strong(format!("pipeline, {} workers", d.workers));
                        egui::Grid::new("pipeline")
                            .num_columns(6)
                            .striped(true)
                            .show(ui, |ui| {
                                for h in ["stage", "queued", "running", "done", "last", "mean / max"] {
                                    ui.weak(h);
                                }
                                ui.end_row();
                                for s in &w.stages {
                                    ui.label(s.name);
                                    ui.monospace(s.queued.to_string());
                                    ui.monospace(s.running.to_string());
                                    ui.monospace(format!("{} ({} cancelled)", s.completed, s.cancelled));
                                    ui.monospace(format!("{:.2} ms", s.last_ms));
                                    ui.monospace(format!("{:.2} / {:.2} ms", s.mean_ms, s.max_ms));
                                    ui.end_row();
                                }
                                ui.label("upload");
                                ui.monospace(w.upload_queued.to_string());
                                ui.monospace("main");
                                ui.monospace(format!(
                                    "{} ({} failed)",
                                    w.uploaded_total, w.upload_failures
                                ));
                                ui.monospace(format!("{:.2} ms", w.upload_ms_frame));
                                ui.monospace(format!(
                                    "{:.2} MB/frame, peak {:.2}",
                                    w.upload_bytes_frame as f64 / 1.0e6,
                                    w.upload_bytes_peak as f64 / 1.0e6
                                ));
                                ui.end_row();
                            });
                        egui::Grid::new("streaming").num_columns(2).show(ui, |ui| {
                            row(
                                ui,
                                "chunks",
                                format!(
                                    "{} resident, {} meshed, {} pending",
                                    w.nodes, w.meshed, w.pending
                                ),
                            );
                            let drawn: Vec<String> = w
                                .lod
                                .drawn_per_level
                                .iter()
                                .enumerate()
                                .filter(|(_, n)| **n > 0)
                                .map(|(l, n)| format!("L{l} {n}"))
                                .collect();
                            row(ui, "drawn", drawn.join(", "));
                            row(
                                ui,
                                "octree",
                                format!(
                                    "{} nodes, {} pending, {} splits, {} merges, {:.2} ms, max {:.2} ms",
                                    w.lod.nodes,
                                    w.lod.pending,
                                    w.lod.splits_total,
                                    w.lod.merges_total,
                                    w.lod.update_ms,
                                    w.lod_ms_max
                                ),
                            );
                            row(
                                ui,
                                "streaming",
                                format!(
                                    "{:.0} m/s, coarse {:.1} % ({} leaves), {} level changes in view, {} pops, \
                                     {} fading ({} ghosts), budgets {} splits / {:.1} MB uploads, {} re-ranked",
                                    w.speed_m_s,
                                    100.0 * w.coverage.coarse_area_share,
                                    w.coverage.coarse_leaves,
                                    w.view_commits,
                                    w.pops,
                                    w.fading,
                                    w.ghosts,
                                    w.split_starts_budget,
                                    w.upload_bytes_budget as f64 / 1.0e6,
                                    w.reranked_total
                                ),
                            );
                            row(
                                ui,
                                "voxel memory",
                                format!(
                                    "{:.1} MB, peak {:.1} MB",
                                    w.voxel_bytes as f64 / 1.0e6,
                                    w.voxel_bytes_peak as f64 / 1.0e6
                                ),
                            );
                            row(
                                ui,
                                "world update",
                                format!("{:.2} ms, max {:.2} ms", w.update_ms, w.update_ms_max),
                            );
                            row(
                                ui,
                                "render origin",
                                format!("{} rebases, max {:.2} ms", w.rebases, w.rebase_ms_max),
                            );
                            row(
                                ui,
                                "edits",
                                format!(
                                    "{} strokes, {} log entries, {} held, {} rejected",
                                    w.edits, w.edit_log_entries, w.edit_held, w.edits_rejected
                                ),
                            );
                        });
                    }

                    if let Some(p) = &d.pool {
                        ui.separator();
                        egui::Grid::new("gpu").num_columns(2).show(ui, |ui| {
                            row(
                                ui,
                                "vertex pool",
                                format!(
                                    "{:.1} / {:.0} MB, largest free {:.1} MB",
                                    p.vertex_bytes_used as f64 / 1.0e6,
                                    p.vertex_bytes_capacity as f64 / 1.0e6,
                                    p.largest_free_vertex_bytes as f64 / 1.0e6
                                ),
                            );
                            row(
                                ui,
                                "index pool",
                                format!(
                                    "{:.1} / {:.0} MB, largest free {:.1} MB",
                                    p.index_bytes_used as f64 / 1.0e6,
                                    p.index_bytes_capacity as f64 / 1.0e6,
                                    p.largest_free_index_bytes as f64 / 1.0e6
                                ),
                            );
                            row(
                                ui,
                                "gpu meshes",
                                format!(
                                    "{}, textures {:.1} MB",
                                    p.meshes,
                                    p.texture_bytes as f64 / 1.0e6
                                ),
                            );
                            if let Some(m) = &d.gpu_memory {
                                let water = &m.water;
                                row(
                                    ui,
                                    "terrain memory",
                                    format!(
                                        "{:.1} / {:.0} MB",
                                        m.terrain_bytes as f64 / 1.0e6,
                                        Budgets::GPU_TERRAIN_BYTES as f64 / 1.0e6
                                    ),
                                );
                                row(
                                    ui,
                                    "water memory",
                                    format!(
                                        "{:.1} / {:.0} MB: river pools {:.1}, river depth {:.1}, \
                                         level map {:.1}, waves {:.1}, placements {:.1}",
                                        water.total() as f64 / 1.0e6,
                                        Budgets::GPU_WATER_BYTES as f64 / 1.0e6,
                                        water.river_pool_bytes as f64 / 1.0e6,
                                        water.river_depth_bytes as f64 / 1.0e6,
                                        water.level_map_bytes as f64 / 1.0e6,
                                        water.wave_pattern_bytes as f64 / 1.0e6,
                                        water.river_placement_bytes as f64 / 1.0e6
                                    ),
                                );
                                row(
                                    ui,
                                    "frame targets",
                                    format!(
                                        "{:.1} / {:.0} MB",
                                        m.frame_target_bytes as f64 / 1.0e6,
                                        Budgets::GPU_FRAME_TARGET_BYTES as f64 / 1.0e6
                                    ),
                                );
                                row(
                                    ui,
                                    "frame resources",
                                    format!(
                                        "{:.1} / {:.0} MB: targets {:.1}, water {:.1}, shadows \
                                         {:.1}, AO {:.1}, ambient {:.1}, bloom {:.1}, stars {:.2}, LUTs {:.2}, \
                                         cull {:.2}",
                                        m.frame_resources_bytes() as f64 / 1.0e6,
                                        Budgets::GPU_FRAME_RESOURCES_BYTES as f64 / 1.0e6,
                                        m.frame_target_bytes as f64 / 1.0e6,
                                        water.total() as f64 / 1.0e6,
                                        m.shadow_bytes as f64 / 1.0e6,
                                        m.ao_bytes as f64 / 1.0e6,
                                        m.ambient_bytes as f64 / 1.0e6,
                                        m.post_bytes as f64 / 1.0e6,
                                        m.star_bytes as f64 / 1.0e6,
                                        m.lut_bytes as f64 / 1.0e6,
                                        m.cull_bytes as f64 / 1.0e6
                                    ),
                                );
                            }
                            match d.cull {
                                Some(c) => row(
                                    ui,
                                    "culling",
                                    format!(
                                        "{} chunks, {} triangles, {} fading ({} frames old)",
                                        c.visible_chunks, c.triangles, c.fading_triangles, c.frames_old
                                    ),
                                ),
                                None => row(ui, "culling", "pending".into()),
                            }
                            if let Some(t) = &d.gpu_timings {
                                let passes: Vec<String> = t
                                    .passes
                                    .iter()
                                    .map(|(name, ms)| format!("{name} {ms:.2}"))
                                    .collect();
                                row(
                                    ui,
                                    "gpu time",
                                    format!("{:.2} ms: {}", t.total_ms(), passes.join(", ")),
                                );
                            }
                        });
                    }

                    if !d.budgets.is_empty() {
                        ui.separator();
                        ui.strong("budgets");
                        egui::Grid::new("budgets").num_columns(3).show(ui, |ui| {
                            for b in &d.budgets {
                                ui.label(b.name);
                                let text = format!("{:.2} / {:.1} {}", b.used, b.budget, b.unit);
                                let colour = if b.exceeded() {
                                    egui::Color32::LIGHT_RED
                                } else if b.fraction() > 0.8 {
                                    egui::Color32::YELLOW
                                } else {
                                    egui::Color32::LIGHT_GREEN
                                };
                                ui.colored_label(colour, text);
                                ui.monospace(format!("{:.0} %", b.fraction() * 100.0));
                                ui.end_row();
                            }
                        });
                    }
                });
            for line in [&d.atlas, &d.rivers, &d.vegetation].into_iter().flatten() {
                ui.monospace(line);
            }
            for error in [&d.shader_error, &d.world_error].into_iter().flatten() {
                ui.colored_label(egui::Color32::LIGHT_RED, error);
            }
            if !d.controls.is_empty() {
                ui.weak(d.controls);
            }
        });
}

fn row(ui: &mut egui::Ui, label: &str, value: String) {
    ui.label(label);
    ui.monospace(value);
    ui.end_row();
}
