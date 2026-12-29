# Voxel Engine

A from scratch voxel game engine in Rust and wgpu for procedurally generated planetary systems: editable smooth voxel planets (a signed distance field with materials) generated from plate tectonics, erosion, drainage and climate, a spaceship, and a seamless flight from the surface through the atmosphere into orbit and across a solar system of orbiting planets and moons with no loading screens. Performance on mid range hardware (Apple M1 as the baseline) is the first design pillar, and every world is reproducible from its seed.

Milestone M2.5 (the playable surface slice: walking and jumping on the terrain under radial gravity, a HUD with a compass and waypoints, digging that finds soil and rock) sits on top of M2 (small planet, surface to orbit, under a real sky), M1 and M0: a 10 km planet of seeded noise terrain as one voxel octree from 1 m voxels at the feet to the whole planet from orbit, Transvoxel transition cells between levels, a render origin that keeps everything exact in f32, a simulation clock with Keplerian rails for the star, the planet and a moon, the Hillaire atmosphere with deferred lighting and HDR, dig and place brushes at every level, named performance budgets in the overlay, and a headless chunk benchmark.

The engine is the library crate `vx_engine`, and the game in `vx_game` is built on top of it.

Engineering rules, the stack, the crate layout and the conventions are in [CLAUDE.md](CLAUDE.md). Design, research, decisions and the roadmap live outside the repo in the project's notes vault.

## Run

```
cargo run --release -p vx_game
```

The game starts standing on the surface at sunrise. A left click captures the mouse (Esc releases it, and quits when it is free), or hold the right mouse button to look. WASD walks, Space jumps, Shift sprints; V switches to the fly camera (Space or E up, Q or C down, Shift boost, Control precision, scroll to scale the cruise speed, which follows the altitude sublinearly) and back. In the pilot's seat the ship comes round to where the mouse looks; Alt held looks around, V changes to the view from behind the ship and back, A and D steer without the mouse. Left click digs (B switches to placing rock, `[` and `]` change the brush radius). N drops a waypoint where the crosshair points, Tab cycles the active one, Backspace removes it; the compass at the top shows the heading and every waypoint's bearing. H hides the HUD, F3 shows the debug overlay, `,` and `.` slow or speed up time, `-` and `=` change the exposure, F12 saves a screenshot. `cargo run --release -p vx_game -- --help` lists the start options (`--time-of-day`, `--altitude`, `--latitude`, `--longitude`, `--pitch`, `--warp`, `--seed`) and the measurement flags (`--descent`, `--flight-km`, `--walk-test`, `--edit-test`, `--bench-seconds`, `--screenshot`, `--no-vsync`, `--voxel-size`, `--radius-km`, `--lod-levels`, `--workers`). Automated runs ignore input.

World scale parameters are in `assets/config/world.ron` (voxel size with a design default of 1.0 m, the seed, the octree levels and radius) and the star system, the planet, its terrain and its atmosphere in `assets/config/system.ron` (planet radius with a design default of 10 km). The shaders in `assets/shaders/` reload while the engine runs.

## Develop

```
cargo test --workspace
cargo clippy --all-targets -- -D warnings
cargo run --release -p vx_game --features profile   # puffin server on 127.0.0.1:8585
cargo run --release -p vx_tools -- bench-chunk      # generate and mesh timings per surface chunk, one thread
```

## License

MIT, see [LICENSE](LICENSE). Third party code and data keep their own notices where they are vendored.
