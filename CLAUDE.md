# Voxel Engine

Guidance for Claude Code and any other agent working in this repository.

## What this is

Voxel Engine is a from scratch voxel game engine for procedurally generated planetary systems. Planets are made of editable smooth voxels (a signed distance field with materials) generated from plate tectonics, erosion, drainage and climate; the player walks on the surface, boards a spaceship, flies through the atmosphere into orbit and across a solar system of orbiting planets and moons with no loading screens; physics is believable; everything is reproducible from a seed. It is a solo passion project built piecewise in milestones, with performance on mid range hardware (Apple M1 as the baseline) treated as a feature.

## Where the thinking lives

Design, research, decisions and the roadmap live in the Obsidian vault at `~/Documents/projects/Voxel Engine/` (on the Linux laptop `~/Projects/project_notes/Voxel Engine/`), not in this repo. Before planning any non trivial work read, in order: `Voxel Engine/CLAUDE.md`, `Voxel Engine/Voxel Engine — Project Hub.md` (open threads), then the notes the task needs, usually the design document (`Product/Voxel Engine Design Document — Vision, Scope and Architecture.md`), the roadmap (`Product/Voxel Engine Roadmap — Milestones and Vertical Slices.md`) and the decision log (`Product/Voxel Engine Decision Log — Stack, Voxels, Frames and Generation.md`). Work orders for this repo are in `Voxel Engine/Plans/`. When a milestone step is done, tick it in the roadmap and update the relevant note's `status:` line the same day. Never open `Credentials.md` or any key file in the vault.

Decisions are numbered (D1, D2, ...). Code comments and commit messages that depend on one cite the number. A change that contradicts a decision does not happen until the decision log has a superseding entry.

## Art direction

The look is based on the indie voxel game Lay of the Land (Jared, 2026-10-27). The references show small cubic voxels for terrain, rocks, trees and buildings; lush saturated greens with blocky canopies and dense blocky grass; pale stone outcrops; warm soft sunlight with a strong blue sky ambient, soft shadows and ambient occlusion; strong aerial haze on distant ridges under cumulus clouds; crisp detailed textures on each block face. Reference captures and the full notes are in the vault: `Voxel Engine/Assets/art-reference-lay-of-the-land-vista.png`, `Voxel Engine/Assets/art-reference-lay-of-the-land-ground.png` and the Art direction section of the design document. Amended 2026-11-09 (D63): land form, water, light, air and palette follow four photoreal references Jared gave that day (gullied snowy peaks over a plain, a misty conifer forest, golden marsh under a range at low sun, alpine lakes), with natural colours from climate and moisture; vegetation and loose rocks are procedurally generated fine voxel models (roughly 0.1 to 0.25 m voxels, natural proportions), never authored meshes; the chunky block scale and the single saturated palette of Lay of the Land no longer bind. The terrain stays smooth (D2, accepted by Jared 2026-10-27, because a cubic grid on a planet stair steps against the radial up); the look comes from lighting, sky ambient, haze, colours and block face materials, and a cubic layer for trees, grass, crops, rocks and structures on top of the smooth ground (the block building layer).

## Status

On `main`: M0 to M4.8 (a planet from a cached atlas, landmarks, corridor rivers, vegetation, atmosphere and shadows, quality presets) and the M4.6 close: local air (D60), lakes and ice (D56, D62), the 300 km default world (D73), ground plants that reach further (D74). Open in M4.8: the High walk exit (8 % off M4.7), landmark ranking and near viewpoints, a measurement on the M1, Jared's walk through. M5 phase 0, the engine split (D65), is on `main` too. So are M5 steps 1 and 2, the walkable hauler and its first flight (D81 to D91), with assets built from the designer's drawings (D83). Built after them (D92 to D100): fast flight, orbit, courses that fly themselves on the keys 1 to 3, the main ship over the equator with one hatch, and the low panel cockpit. Then, also on `main` (D101 to D108): courses in about half the time, their progress on the panel, a holographic map on M, three more ships at the main ship. On the branch `m5-flying-by-hand`, waiting for Jared's flight (D109 to D112): the ship follows the view, the nose stays on the course, an easy speed, a chase camera. Next in M5: entry, the rest of the main ship, the ball turret; tributaries (D55) and braided threads wait. Every milestone as built, with its numbers, is in the vault: `Product/Voxel Engine State Log — Milestones as Built.md`. Keep this section under ten lines; history goes there.

## Stack (D1, accepted 2026-10-26)

- Rust, stable toolchain pinned in `rust-toolchain.toml` (1.96; 1.100 adds clippy lints the code does not yet meet, so upgrade at a milestone boundary), edition 2024, cargo workspace. No nightly features.
- wgpu for graphics and compute (30.0.1 as of 2026-10-26; breaking majors ship about quarterly, upgrade only at milestone boundaries), WGSL shaders. Metal on macOS, Vulkan or DX12 on Windows, Vulkan on Linux. The renderer uses only features available on all three: compute, storage buffers, single indirect draws with vertex pulling, binding arrays for textures, subgroups, timestamp queries. No dependency on mesh shaders, ray tracing, multi draw indirect with count buffers (Metal emulates multi draw as a CPU loop) or f64 in shaders (Metal has none).
- winit 0.30.x for windowing and input (0.31 is beta; egui-wgpu 0.37 pins 0.30), egui 0.37 (egui-wgpu, egui-winit) for debug UI and tools, glam 0.34 for math (f64 types for world positions, f32 SIMD types for rendering), rayon or a custom work stealing pool for jobs, a frame profiler from the first commit (puffin through the `profiling` crate, chosen in M0 because tracy-client compiles C++; wgpu-profiler for GPU scopes later, Apple GPUs give no timestamps inside passes), tracing for logs, serde for data files.
- Physics: `rapier3d-f64` (pure Rust), used by `vx_physics` alone, whose public types are all its own (D7, D81, D82). Orbital mechanics are hand written in `vx_universe`, never in the physics library (D6).
- Noise and generation are pure Rust and CPU authoritative (the world must be bit identical on every machine). The `fastnoise2` bindings are optional and need CMake or a prebuilt library. GPU noise in WGSL only for far field preview geometry outside the blend band.
- No game engine crates (Bevy, Fyrox) and no Godot or Unity. Those are the thing being built.
- Record every dependency's version and the reason it was added in the "Dependencies" section below when it lands.

## Dependencies

Versions are the latest stable on crates.io when added (2026-10-26). All pure Rust on macOS: `cargo tree -i cc` is empty.

| Crate | Version | License | Used by | Why | Added |
|---|---|---|---|---|---|
| wgpu | 30.0.1 | MIT OR Apache-2.0 | vx_render | graphics and compute on Metal, Vulkan, DX12 (D1) | M0 |
| winit | 0.30.13 | Apache-2.0 | vx_render, vx_engine, vx_game | window and input; 0.30 because egui-winit 0.37 pins it (D1) | M0 |
| egui, egui-wgpu, egui-winit | 0.37.0 | MIT OR Apache-2.0 | vx_render (egui, egui-wgpu), vx_engine (egui, egui-winit), vx_game (egui) | debug overlay and HUD; egui with `default_fonts` (D1) | M0 |
| glam | 0.34.1 | MIT OR Apache-2.0 | every crate | f64 world math and f32 render math (D1, D4) | M0 |
| bytemuck | 1.25.2 | Zlib OR Apache-2.0 OR MIT | vx_core, vx_render, vx_worldgen | `Pod` uniform and vertex structs (engineering rule 9); the atlas cache file's raw channel arrays (M3) | M0 |
| pollster | 1.0.1 | Apache-2.0 OR MIT | vx_render | resolves adapter, device and error scope futures on native | M0 |
| anyhow | 1.0.104 | MIT OR Apache-2.0 | vx_engine, vx_game | errors in the engine's app and in games | M0 |
| thiserror | 2.0.21 | MIT OR Apache-2.0 | vx_core, vx_voxel, vx_universe, vx_render, vx_engine (ships) | errors in library crates | M0 |
| tracing, tracing-subscriber | 0.1.44, 0.3.23 | MIT | vx_core, vx_worldgen, vx_render, vx_engine, vx_game (tracing), vx_engine (tracing-subscriber) | logs; the atlas cache's write failures (M3) | M0 |
| profiling | 1.0.18 | MIT OR Apache-2.0 | vx_voxel, vx_worldgen, vx_render, vx_engine | profiler scopes, zero cost without the `profile` feature | M0 |
| puffin, puffin_http | 0.20.0, 0.17.0 | MIT OR Apache-2.0 | vx_engine (`profile` feature, which the feature of vx_game turns on) | profiler backend and server; tracy-client was not used because it compiles C++ | M0 |
| notify | 8.2.1 | CC0-1.0 | vx_core | file watching for shader and config hot reload (9.0 is a release candidate) | M0 |
| serde, ron | 1.0.229, 0.12.2 | MIT OR Apache-2.0 | vx_core, vx_universe, vx_engine (ron: ship sheets, D83) | `WorldConfig` and star system config files (D11) | M0 |
| transvoxel-data | 0.2.1 | MIT | vx_voxel | Lengyel's Transvoxel cell tables for the vendored extraction in `vx_voxel::transvoxel` (D22, D26); the `transvoxel` 2.0.0 crate itself was removed in M2 (its extraction is vendored with attribution, MIT OR Apache-2.0); the vault still lists the license of Lengyel's original tables as unverified | M2 |
| png | 0.18.1 | MIT OR Apache-2.0 | vx_engine, vx_tools | screenshot encoding on a worker thread; the atlas viewer's channel images (M3) | M0 |
| rapier3d-f64 | =0.36.1 | Apache-2.0 | vx_physics | hull contacts and integration of the ships (D7, D82); default features off, `dim3`, `f64`, `std`, `enhanced-determinism`; pinned because every minor version changes its API; no `cc` or `cmake` in its tree; brings its own `glam` 0.33, converted inside `vx_physics` | M5 |
| fastnoise-lite | 1.1.1 | MIT | vx_worldgen (dev dependency) | the reference the vendored four lane OpenSimplex2S and OpenSimplex2 kernels in `vx_worldgen::simplex` are tested against bit for bit (D13, D29); the kernels themselves are vendored from this crate, MIT, attributed in the module; pulls only `num-traits` | M1, vendored at the M2 gate |

## Crate layout

```
Cargo.toml                workspace
crates/vx_core         f64/f32 math and frames, ids, time, job system and pipelines, allocators, config
crates/vx_voxel        chunk storage and compression, SDF ops and brushes, octree clipmap and LOD, Transvoxel meshing, edit deltas, serialization
crates/vx_worldgen     planet parameters, planet atlas (plates, uplift, erosion, drainage, climate, biomes), noise stack, SDF sampler, materials
crates/vx_universe     star system model, Keplerian propagation, spheres of influence, frames and rebasing, simulation time and warp
crates/vx_render       wgpu device, frame graph, GPU driven terrain pass, far surface patches, atmosphere, ocean, shadows, post, debug draw, egui
crates/vx_physics      rigid body integration, SDF terrain colliders, character controller, ship flight model, buoyancy
crates/vx_engine       the library a game builds on: window, loop, startup thread, planet scene, view and walker, overlay, measuring harness, the `Game` trait
crates/vx_engine/examples/digger.rs   a second, small game on the engine
crates/vx_game         this game: key bindings, brush, waypoints, landmarks, HUD, its flags and usage text
crates/vx_tools        planet atlas viewer, chunk inspector, asset check, headless benchmarks
assets/                   shaders (WGSL), config (RON), CC0 textures, data tables, voxel models from drawings (models/, D83); no hand authored meshes
```

M2 state: `vx_core` (frames, `camera_relative`, reverse-Z `Projection`, `FixedStep`, `WorldConfig` with the LOD and render origin fields, `PlanetParams` with `TerrainParams` and `AtmosphereParams`, `FileWatcher`, the `JobSystem`, `Budgets` and `BudgetMonitor`, the 16 byte `PackedVertex` with the transition flag and `secondary_position_voxels`), `vx_voxel` (`ChunkKey` with levels, `Face`, the dense `Chunk`, `SampleBlock` and `transition_slab`, `ChunkStore`, `Brush`, the `LodTree`, `mesh_chunk_lod` through the vendored `transvoxel` module), `vx_worldgen` (`PlanetSampler` with its cube sphere height grid and tile cache, `material_textures`), `vx_universe` (`SimClock`, Kepler orbits, `RotationState`, `StarSystem` and `SystemConfig`), `vx_render` (device, persistent chunk table, compute culling with the horizon test and transition ranges, G-buffer terrain, Hillaire LUTs, deferred lighting, tonemap, GPU pass timings, egui, hot reload of every shader, frame capture), `vx_engine` (the planet `World` driven by the octree, render origin, brushes and picking, the indexed edit log and edit batches in `edits`, the radial `FlyCamera`, the kinematic `Player` on the signed distance field, the `Sky` clock, `geometry` for compass and bearings, scripted surface loop, descent and walk test, overlay, automation flags), `vx_game` (the waypoints, the `hud`) and `vx_tools` (`bench-chunk` on the planet) have code. `vx_physics` was an empty stub until M5: now `Physics` with bodies, spring legs, thrusters, air, floats, ground patches and the flight computer (D82, D88). `vx_render` depends on `vx_core` only; `vx_worldgen` depends on `vx_voxel`; `vx_universe` on `vx_core`.

M5 additions: `vx_core` (`Pose`, the ship mesh types, `Budgets::SHIP_GPU_MS`, `SHIP_MAIN_MS` and `GPU_SHIP_BYTES`), `vx_render` (`ship`: hull and pane passes, lamp light map, screens, a shadow map per near ship), `vx_engine` (`ship`: the asset files, `ShipModel`, mesh, light and distance field builders, `Ships`, doors, seats, the walker aboard, ground patches, the search for a place; the example `viewer`), `vx_game` (`aboard`, `pilot`, `ships::instruments`, `script` for `--flight-test`), `tools/asset`.

M5 orbit and courses (D92 to D100): `vx_physics` (`fast` the law above 1.2 km with the orbit, `phase`, `agility`, `course`, `guide` and `plan` for courses, `lookout` for the ground ahead), `vx_engine::ship` (`around` the turning planet, `course`, `dock`, `delivery` for uploads in pieces, turned panels in `art`), `vx_game` (`courses` the list and its keys, `mothership` its place, `script::trips` for `--orbit-test`), the asset `mothership`.

M5 faster trips and the map (D101 to D108): `vx_render` (`hologram` with its pass and shader, `ship::reach` for shadows that fade in), `vx_physics` (the share done and the way ahead of a course, the `by_hand` limits of a sheet), `vx_engine` (`hologram`: the planet's picture from the atlas, holding, turning, squeezed heights; `ship::light::glow`; tiles of ground made ahead), `vx_game` (`map`, `company`, `ships::instruments::chart`, the progress on the panel), the assets `shuttle`, `escort` and `explorer` without a sheet.

M5 flying by hand (D109 to D112): `vx_physics` (`aim`: `Controls::aim` steers both laws, `ShipState::steers_from`, the easy limits of a sheet), `vx_engine` (`control::pilot_view`: the direction apart from the hull, free look, the chase camera), `vx_game` (`hud` marks and strip, `script::trips::by_the_view`).

M4.6 additions: `vx_core` (`FloraParams`, `PackedInstance`, the canopy bits of `PackedVertex`, `Budgets::VEGETATION_MS` and `GPU_VEGETATION_BYTES`), `vx_worldgen` (`hydro`, `ground`, `erosion_filter`, `flora` with the species, the scatter and `Flora::describe`, `planet_flora`, `RiverCorridors`, `PlanetSampler::river_at` and `ridge_at`), `vx_render` (`vegetation` with its cull, the corridor water with per body looks, the half resolution ambient), `vx_engine` (`vegetation`, `water_looks`, `river_walk`, `RiverSet` building tiles on the `rivers` job stage), `vx_tools scenic --flora`.

M3 additions: `vx_core` (`AtlasParams`, the reworked `TerrainParams`, `Budgets::WATER_MS`), `vx_voxel` (`Material` ids 6 to 12, `LodTree::with_shell_test`), `vx_worldgen` (`atlas` with `PlanetAtlas`, its channels on face grids with ghost rings, mips, the surface range pyramid, the placeholder and the cache file; `rivers::river_tiles`; the sampler reading the atlas), `vx_render` (`WaterLevelMap`, `WaterView`, the river mesh API, the river depth and water passes, `water.wgsl` and `river.wgsl`), `vx_engine` (the atlas on the startup thread with its progress for the HUD, the river tile set, the root count guard, the spawn on land), `vx_tools` (`atlas` viewer, `bench-chunk --atlas-cells --placeholder`). M3 close additions: `Budgets::GPU_WATER_BYTES` and `GPU_FRAME_TARGET_BYTES` with `Renderer::gpu_memory()`, `vx_render::TERRAIN_MATERIAL_IDS` (13) and `frustum_planes`, `vx_engine::scene::rivers::RiverCull`, the determinism scan's allow list in `vx_worldgen`.

`vx` is short for Voxel Engine. Dependencies point downward only: `vx_core` depends on nothing in the workspace. `vx_render` never depends on `vx_worldgen` or `vx_physics`; it receives meshes and parameters. `vx_engine` depends on `vx_core`, `vx_voxel`, `vx_worldgen`, `vx_universe`, `vx_physics` (D81) and `vx_render`, and only games and `vx_tools` (the asset check) depend on `vx_engine`.

### Where new work goes (D65)

- `vx_physics`: forces and control laws, that is rigid bodies, thrusters, landing gear, lift and drag, and the flight computer, all from a plain description of a ship. It knows nothing of rendering, input or a particular ship. A game reaches it through `Game::fixed_update`.
- `vx_engine`: what any game could use, for example ship frames, boarding and docking as mechanisms, ship parts to meshes, room light, doors and stations, the third person camera.
- `vx_game`: the content and the rules of this game, for example its ships as data, their instruments, the prompts, the key bindings, the opening.

A new game is a type that implements `vx_engine::Game` and a `main` that calls `vx_engine::run::<G>()`; `crates/vx_engine/examples/digger.rs` is the model.
The engine calls the hooks (`init`, `scene_ready`, `input`, `fixed_update`, `update`, `ui`) on the main thread with a `Ctx`: the scene, the view, the renderer, the jobs, the flags and the shell.
Heavy work goes to jobs (`Ctx::jobs`, a game's under `vx_engine::STAGE_GAME`) or, inside the engine, to the startup thread, never into a hook (D9).

## Engineering rules

These follow from the pillars in the design document. The pillar order (performance first, seamless scale, the world is data, believable not photoreal, piecewise and demoable) settles conflicts.

1. **Positions are f64 in an explicit frame; the GPU sees camera relative f32 (D4).** No raw world position ever reaches a shader. Every frame conversion goes through `vx_core` frames. Reverse-Z with a float depth buffer and an infinite far plane; depth clears to 0 and the compare is Greater.
2. **Generation is a pure function of (position, seed, planet atlas) (D5).** The same seed gives the same world on every machine and run. No randomness outside seeded generators; no reliance on iteration order of hash maps for anything that affects the world.
3. **The main thread never blocks (D9).** No file I/O, generation, meshing or compression on the main thread. Every heavy task is a job with a measured duration; every pipeline stage reports its queue length to the debug UI.
4. **Budgets are code.** Frame time, resident voxel memory, GPU pool size and per frame upload bytes are constants with names, checked at runtime in debug builds and shown in the egui overlay. The targets are in the design document and are revised only with measurements.
5. **Measure before optimising, and keep the measurement.** Profiler spans on every stage. A headless benchmark (`cargo bench` or a `vx_tools` subcommand) for chunk generate and mesh; regressions are numbers, not feelings.
6. **Seams are bugs.** Cracks between LOD levels, visible transitions between the voxel shell and the far surface, pops at frame switches and jitter at distance are fixed before new features land.
7. **Data oriented layout.** Chunks, meshes and entities live in flat arrays and pools indexed by handles; no `Rc<RefCell<>>` graphs for hot data. `unsafe` only in `vx_core` allocators and GPU upload paths, with a comment stating the invariant.
8. **Determinism in simulation.** Fixed time step for physics and orbital integration; rendering interpolates. Time warp multiplies the step count, never the step size, except for bodies on rails which are analytic.
9. **Shaders are code.** WGSL files live in `assets/shaders/`, hot reload in debug builds, compile errors log and keep the previous pipeline. Units in shaders are metres; every uniform struct has a matching `#[repr(C)]` Rust struct validated with `bytemuck`.
10. **No art pipeline.** Materials are procedural or CC0 textures (Poly Haven, ambientCG) with their license noted in `assets/LICENSES.md`. No hand authored meshes.
11. **Scale is a parameter with a design default (D11).** Voxel size, planet radius, LOD radii, atmosphere depth and every other world scale value is a named field in `WorldConfig` or `PlanetParams` with its default documented beside it (1 m voxels, a 10 km planet for M2, 600 km for generated worlds) and a supported range. `CHUNK_SIZE` (32) is the one compile time constant. Tests run at the defaults and at both ends of each range; performance numbers always state the parameter values they were measured at.

## Coding conventions

- `tools/dev check` clean before every commit, `tools/dev gate` or green CI before `main` moves.
- Comments only where they add information the code cannot: an invariant, a non obvious reason, a reference (paper, decision number, URL). No comments that restate the code. No pronouns in comments or docs (no "we", "I", "you"); describe the thing.
- No emojis anywhere, including commit messages and UI strings. Avoid dashes inside sentences in docs and comments; use a period, comma, colon or parentheses.
- Names: `snake_case` for modules and functions, types in `CamelCase`, SI units in names where the unit is not obvious (`radius_m`, `dt_s`, `altitude_km`). Frames in type names where it matters (`BodyFixedPos`, `SystemPos`).
- Errors: `thiserror` in library crates, `anyhow` in `vx_engine` and in games. No `unwrap()` outside tests and the first lines of `main` except on invariants that are documented as such.
- Public API of every crate is small and documented with `///`; internal modules are `pub(crate)`.
- Tests next to the code (`#[cfg(test)]`), integration tests in `tests/` for cross crate behaviour (frames, pipeline), property style tests for SDF and meshing invariants (closed meshes, outward normals, no NaN).
- Commit messages: a short imperative subject naming the milestone or system (`M0: reverse-Z projection and camera relative frame`), a body that says why, and the decision numbers touched.

## Commands

Flags for the game come after a lone `--`; what stands before it belongs to cargo. Agents put `tools/dev` in front (`tools/dev cargo run ...`).

```
cargo run --release -p vx_game                                  run the engine (standing on the planet at a morning sun)
cargo run --release -p vx_game --features profile               with the puffin server on 127.0.0.1:8585 (view with puffin_viewer)
cargo run --release -p vx_game -- --descent                     stand, climb to 100 km, come back (the M2 exit run), print a BENCH line, exit
cargo run --release -p vx_game -- --descent --radius-km 10 --lod-levels 8                      the M3 parameter run (the M2 planet)
cargo run --release -p vx_game -- --descent --radius-km 50 --voxel-size 0.5 --lod-levels 10   the M2 parameter run
cargo run --release -p vx_game -- --flight-km 2                 fly a 2 km square loop over the surface, print a BENCH line, exit
cargo run --release -p vx_game -- --bench-seconds 30 --edit-test  measure standing still with scripted dig and place brushes
cargo run --release -p vx_game -- --walk-test                   walk, sprint and jump along the view for 20 s, walk_m and walk_grounded_pct in the BENCH line
cargo run --release -p vx_game -- --river-walk   the walk test along the bank of the nearest river, downstream, for 30 s (river_walk_* in the BENCH line)
cargo run --release -p vx_game -- --walk --pitch -20 --no-overlay --screenshot out.png   a screenshot standing on the ground with the HUD (also --no-hud)
cargo run --release -p vx_game -- --time-of-day 0.27 --altitude 8   start at a local solar time, optionally high above the terrain (also --latitude, --longitude)
cargo run --release -p vx_game -- --weather fog                  hold the local air: --weather clear, --weather haze, --weather fog or --weather overcast (default: from the climate and the hour, D60)
cargo run --release -p vx_game -- --no-vsync --warp 60 --exposure 1  uncapped, time warp, exposure (also --seed, --workers, --lod-radius)
cargo run --release -p vx_game -- --screenshot out.png          save a PNG after the world settles and exit (add --no-overlay)
cargo run --release -p vx_game -- --altitude 1500 --screenshot orbit.png   the planet from orbit (continents, ice caps)
cargo run --release -p vx_game -- --no-atlas-cache              build the planet atlas without the cache (also --atlas-dir <dir>, $VX_ATLAS_DIR)
cargo run --release -p vx_game -- --quality medium               a quality preset (low, medium, high, ultra); default: quality in world.ron, else high in automated runs, else medium on an integrated GPU, low on a software rasteriser, high otherwise
cargo run --release -p vx_game -- --render-scale 0.75           render the scene at 0.75 of the window and upscale it (0.5 to 1.0; the HUD and overlay stay at full resolution)
cargo run --release -p vx_game -- --dynamic-resolution --frame-time-target 8.3   adjust the render scale to hold a GPU time per frame
cargo run --release -p vx_engine --example digger -- --hole-m 4   the second game on the engine (its own flags with --help); --fly-test flies its box and prints BENCH-DIGGER
cargo run --release -p vx_game -- --flight-test                 M5: by script on foot into the hauler, a loop over the valley, a walk aboard in the air, down on a slope and on water, then a BENCH-FLIGHT line (about 6 minutes)
cargo run --release -p vx_game -- --flight-test --flight-shots <dir> --flight-log path.csv   with a picture of every stage and the path ten times a second
cargo run --release -p vx_game -- --orbit-test                  by script and the keys 1 to 3 from the valley to orbit, to the main ship, through the hatch and home, then BENCH-TRIP; fails with an error code, also when a course is slower than its goal (D101; about 10 minutes)
cargo run --release -p vx_game -- --orbit-test --orbit-stage hand  another trip: hand (to orbit and back by the flight keys), courses (to orbit and back by the keys 1 and 3), direct (from the valley straight to the main ship and home) or view (steered by the view, with a course taken back); --chase shows any scripted flight from behind
cargo run --release -p vx_game -- --at-main-ship                start docked at the main ship, in the pilot's seat (with --aboard also corridor, cabin, hatch or outside)
cargo run --release -p vx_game -- --map --no-overlay --screenshot map.png   start with the map in the hand (also with --aboard and --at-main-ship)
cargo run --release -p vx_game -- --aboard crew --no-overlay --no-hud --auto-exposure --screenshot crew.png   a room of the hauler (also cockpit, passage, hold, engine and outside; --sit for the pilot's view, with --chase from behind the ship; --ship-lamps off; --no-ships leaves the hauler out)
tools/asset show hauler --watch                                 walk round an asset in the engine; it changes when the drawing is saved (the viewer's --open opens every door)
cargo run --release -p vx_tools -- atlas --radius-km 300 --seed 12 --out /tmp/atlas   build or load the atlas, write channel PNGs, print a BENCH-ATLAS line
cargo run --release -p vx_tools -- scenic --radius-km 300 --seed 12   river valley viewpoints of the shipped world (D73) as --latitude --longitude --heading flags (also --shore, --lakes, and --flora for forests, the tree line, grassland and dry land)
cargo run --release -p vx_game -- --no-vegetation --walk-test   without plants and rocks, the A/B of VEGETATION_MS
cargo run --release -p vx_game -- --walk --no-overlay --latitude -36.7498 --longitude 15.8557 --heading 68 --screenshot valley.png   a chosen viewpoint (--pitch applies with --altitude too)
cargo run --release -p vx_game -- --altitude 0.12 --pitch -15 --no-overlay --no-hud --latitude 34.1277 --longitude 84.7024 --heading 180 --screenshot valley-air.png   the meandering river from the air (M4.5); --altitude 3 --pitch -18 for the range behind it
cargo run --release -p vx_tools -- bench-chunk --level 3        generate, transition slabs and mesh per surface chunk, cold and warm cache (also --atlas-cells, --placeholder, --radius-km 10)
tools/asset new <name> --files a.js,b.js --make "<expression>"   a designer's drawing becomes an asset in assets/models (D83); also build, check, show --watch, parts, list
tools/dev cargo run --profile fast --bin vx_tools -- model hauler   what tools/asset check runs: faces, memory, light, rooms and warnings of an asset
tools/dev check                                                 lint and quick tests of what changed (iterating)
tools/dev gate                                                  every check, remembered for the exact files
tools/dev slot claim <branch>                                   a warm worktree for an agent (also slot release, slot list)
tools/dev bench walk -- --walk-test                             a GPU measurement on a quiet machine at 1080p
tools/dev times                                                 rewrite the list of slow tests that check leaves out
python3 -m unittest tools/test_dev.py                           the tests of tools/dev
python3 -m unittest tools/test_asset.py                         the tests of tools/asset (needs node)
```

Controls: a left click captures the mouse (Esc releases it; Esc quits when it is free), or hold the right mouse button to look. V switches walk and fly. Walk: WASD, Space jumps, Shift sprints. Fly: WASD, Space or E up and Q or C down (away from and towards the planet), Shift boost (x4), Control precision (/4), scroll to scale the cruise speed, which follows the altitude sublinearly (D47). Left click digs or places, B switches, [ and ] change the brush radius. M holds the map in the hand or puts it away, on foot, aboard and in the seat. E uses what the player looks at (a door, a seat, a switch) or stands up from a seat; it never jumps. N drops a waypoint at the aimed point, Tab cycles the active one, Backspace removes it. H toggles the HUD, F3 the debug overlay (off by default in interactive runs). , and . slow or speed up time (the slowest step pauses), - and = change the exposure, F12 screenshot. In the pilot's seat (D79, D109 to D112): the ship comes round to where the mouse looks, Alt held looks around, V changes to the view from behind the ship and back; R starts and stops the engines, W and S ahead and back, A and D steer without the mouse, Space and C up and down, Left and Right drift, Shift faster, G legs, B ball turret, L lamps, X flight computer off and on (then W and S pitch, Left and Right roll), E stands up. 1 flies to orbit, 2 to the main ship, 3 to the river valley, by itself (D95): the same key or any flight key takes the ship back, and the player may walk about meanwhile. By hand to orbit: hold Space to climb, then W until the panel says ORBIT. Docked, Space held for a second leaves (D99). The speed holds when the keys are let go; S brakes. The door opens only on land with the engines stopped.

Automated runs (`--bench-seconds`, `--flight-km`, `--descent`, `--walk-test`, `--screenshot`) ignore keyboard and mouse input, show the debug overlay unless `--no-overlay` and the HUD unless `--no-hud`, and hold the simulation clock unless `--warp` is given; they wait for the atlas and the octree to settle, warm up for two seconds, then measure. The planet appears only once its atlas is loaded or built (seconds when built; the HUD shows the stage); the start position moves to the nearest land. Performance numbers state the planet radius, voxel size, LOD levels and radius, resolution and present mode they were measured at; automated runs use the High preset unless `--quality` or `world.ron` names one, so their figures match the budgets (D46); the BENCH line includes all of them, plus the quality preset, the render scale and the scene resolution (`quality`, `render_scale`, `scene_resolution`), plus GPU pass means where the adapter has timestamps. Measure on a quiet machine. The headless benchmark is the `vx_tools` subcommand above; it prints a BENCH-CHUNK line.

## Several agents on one machine (D72)

All heavy work goes through `tools/dev`, which queues it: two jobs at once, each under a memory cap, and a benchmark alone. Never run a bare `cargo build`, `test`, `clippy` or `run`; use `tools/dev cargo ...` for anything the commands below do not cover, with `--profile fast` (and `--workspace` instead of `-p`, which selects other features and rebuilds the dependencies).

- **Iterate** with `tools/dev check`: lint and the quick tests of the changed crates and their dependents. Run a slow test of the area by name when it matters (`tools/dev cargo test --profile fast --workspace <name>`).
- **`tools/dev gate`** runs everything and remembers a pass for the exact files. The lead runs it once on the integrated branch before `main` moves. Workstream agents do not run it: they push and CI runs the full checks (`gh run list --branch <branch>`).
- **Worktrees:** an agent that builds works in one of three permanent slots, `tools/dev slot claim <branch>` and `slot release` when done. Never create other worktrees for building (no `isolation: "worktree"`). More than three agents: the others research or review without building.
- **Not covered** by the gate or CI: `debug_assert` (the `fast` profile checks overflow, not debug assertions). After a change near one, run its crate's tests in the dev profile, `tools/dev cargo test --workspace <name>`.
- **Commit work in progress often.** An agent can be killed at any time.
- **Before a fan out** the lead commits the shared types, parameters and module stubs to the base branch, and names the files each agent owns. A change to a file another agent owns goes through the lead.
- **Only the lead** changes `ATLAS_VERSION` and the pinned checksums, once, after merging. An agent reports the pins it expects to move.
- **Merge together:** finished branches go into one integration branch, then one gate. If it fails, fix it there.
- **GPU numbers** come only from `tools/dev bench <name> -- <game args>`; compare builds with `--bin <path>`. Its log says the load it started at.
- **Pushing:** agents push their own work branches, which are public. `main` is pushed only when Jared says so. Nobody force pushes a branch that is not theirs.

## Working here

- Work in milestones from the roadmap. Do not start a later milestone's feature to unblock a current one; write the thread into the hub's open threads instead.
- Each session that changes code ends with: `tools/dev check` green and the branch pushed, the roadmap checkboxes updated, the vault note's `status:` updated, the state log and this file's short Status section updated if the state changed.
- Prefer the vault for anything a future session needs to know and the code for anything the compiler can check. Do not duplicate the design document here; link to it.
- Ask before adding a dependency over roughly 50k lines or any dependency that pulls a C or C++ build (except the physics library chosen in D7); record it in the Dependencies section with its license.
