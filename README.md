# Voxel Engine

A from scratch voxel game engine in Rust and wgpu for procedurally generated planetary systems: editable smooth voxel planets (a signed distance field with materials) generated from plate tectonics, erosion, drainage and climate, a spaceship, and a seamless flight from the surface through the atmosphere into orbit and across a solar system of orbiting planets and moons with no loading screens. Performance on mid range hardware (Apple M1 as the baseline) is the first design pillar, and every world is reproducible from its seed.

Milestone M2 (small planet, surface to orbit, under a real sky) is in place on top of M1 and M0: a 10 km planet of seeded noise terrain as one voxel octree from 1 m voxels at the feet to the whole planet from orbit, Transvoxel transition cells between levels, a render origin that keeps everything exact in f32, a simulation clock with Keplerian rails for the star, the planet and a moon, the Hillaire atmosphere with deferred lighting and HDR, dig and place brushes at every level, named performance budgets in the overlay, and a headless chunk benchmark.

Engineering rules, the stack, the crate layout and the conventions are in [CLAUDE.md](CLAUDE.md). Design, research, decisions and the roadmap live outside the repo in the project's notes vault.

## Run

```
cargo run --release -p vx_game
```

Hold the right mouse button to look, WASD to move, Space or E up and Shift or Q down (up is away from the planet; the speed follows the altitude), scroll to scale the speed, left mouse button to dig (B switches to place, `[` and `]` change the brush radius), `,` and `.` to slow or speed up time, `-` and `=` for the exposure, F12 for a screenshot, Esc to quit. `cargo run --release -p vx_game -- --help` lists the start options (`--time-of-day`, `--altitude`, `--latitude`, `--longitude`, `--warp`, `--seed`) and the measurement flags (`--descent`, `--flight-km`, `--edit-test`, `--bench-seconds`, `--screenshot`, `--no-vsync`, `--voxel-size`, `--radius-km`, `--lod-levels`, `--workers`). Automated runs ignore input.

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
