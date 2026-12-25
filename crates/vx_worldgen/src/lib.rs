//! Terrain generation (D5, D13): a pure function of (position, seed, parameters), CPU
//! authoritative and bit identical on every machine (engineering rule 2).
//!
//! M2 sampled a planet (D21): seeded fBm of the unit direction on a per level cube sphere grid,
//! plus 3D detail noise, with materials by altitude, depth and slope against the radial up. M3
//! adds the planet atlas (D31) as the base of the node function (D32), rivers (D33) and the biome
//! materials (D34); M4 the biome border blend at mesh time (D45, [`mesh_surface_chunk`]) and the
//! material roughness table (D39).

pub mod atlas;
mod blend;
mod cache;
mod cubemap;
pub mod discovery;
mod erosion_filter;
pub mod flora;
pub mod geology;
mod ground;
mod height;
pub mod hydro;
pub mod landmark;
mod planet;
mod river_curve;
pub mod rivers;
mod rock;
mod seed;
mod simplex;
pub mod surface_map;
mod textures;

pub use atlas::{
    ATLAS_VERSION, AtlasChannel, AtlasKey, AtlasProgress, AtlasReport, AtlasSample, AtlasStage,
    AtlasStats, Biome, HydroSample, HydroStats, PlanetAtlas, River, RiverPoint, RiverSegment,
};
pub use blend::mesh_surface_chunk;
pub use cache::HeightCacheStats;
pub use discovery::{Discovery, DiscoveryEntry, Remarkability};
pub use flora::{
    Flora, FloraModel, FloraSite, Layer, ModelMesh, ScatterStats, Species, flower_drift_seed,
};
pub use geology::{Geology, Province, ProvinceKind};
pub use ground::GroundMemo;
pub use hydro::{LakeRecord, LakeType, ReachClass, RiverSample, WaterMix, WaterOptics};
pub use landmark::{Landmark, LandmarkKind, LandmarkTable, Recipe, RecipeStage};
pub use planet::{ChunkClass, PlanetSampler};
pub use rivers::{
    CorridorTile, RiverCorridors, RiverTile, RiverVertex, river_tiles, valley_levels_over_channel,
};
pub use rock::{MAX_ROCK_BANDS, RockBand, RockColumn, RockFamily};
pub use surface_map::{
    SURFACE_MAP_SIZE, SURFACE_MAP_SIZE_RANGE, SURFACE_MAP_VERSION, SurfaceMapImage,
    SurfaceMapInputs, SurfaceMapTimes, bake_surface_map, material_layer_means, surface_map_key,
};
pub use textures::{MaterialTextureSet, material_roughness, material_textures};

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    /// Every `.rs` file under `src`, in path order so a failure names the same file on every run.
    fn source_files() -> Vec<PathBuf> {
        fn visit(dir: &Path, out: &mut Vec<PathBuf>) {
            for entry in std::fs::read_dir(dir).expect("the crate's source directory is readable") {
                let path = entry.expect("a directory entry is readable").path();
                if path.is_dir() {
                    visit(&path, out);
                } else if path.extension().is_some_and(|ext| ext == "rs") {
                    out.push(path);
                }
            }
        }
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        visit(&src, &mut files);
        files.sort();
        assert!(
            files.len() >= 4,
            "expected the crate's source files in {src:?}"
        );
        files
    }

    #[test]
    fn no_hash_maps_in_the_crate() {
        // Assembled from pieces so this file does not itself contain the forbidden text.
        let forbidden: Vec<String> = [["Hash", "Map"], ["Hash", "Set"]]
            .iter()
            .map(|parts| parts.concat())
            .collect();
        for path in source_files() {
            let text = std::fs::read_to_string(&path).expect("a source file is readable");
            for (line_number, line) in text.lines().enumerate() {
                for word in &forbidden {
                    assert!(
                        !line.contains(word.as_str()),
                        "{}:{}: contains {word}",
                        path.display(),
                        line_number + 1
                    );
                }
            }
        }
    }

    /// Float functions whose results may differ between platforms or libm versions (the
    /// transcendentals, and `powi`, `hypot` and `mul_add`, which compilers and targets may expand
    /// or fuse differently) plus the conversions and glam rotation constructors that call them.
    /// Generation is bit identical on every machine (D5), so the crate computes with arithmetic,
    /// `sqrt`, `floor`, `abs` and `clamp` only; the few transcendentals it needs are vendored
    /// kernels or short series of plain arithmetic.
    const PLATFORM_DEPENDENT_FLOAT_CALLS: &[&str] = &[
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "exp",
        "exp2",
        "exp_m1",
        "ln",
        "ln_1p",
        "log",
        "log2",
        "log10",
        "powf",
        "powi",
        "cbrt",
        "hypot",
        "mul_add",
        "sin_cos",
        "to_radians",
        "to_degrees",
        "angle_between",
        "from_axis_angle",
        "from_rotation_x",
        "from_rotation_y",
        "from_rotation_z",
        "from_euler",
        "slerp",
    ];

    /// A place where a listed call is allowed: `count` calls named `call` in `file` (relative to
    /// `src`), all after the first line containing `after`, so only test code is covered.
    struct Allowed {
        file: &'static str,
        call: &'static str,
        count: usize,
        after: &'static str,
        reason: &'static str,
    }

    const ALLOWED: &[Allowed] = &[
        // Reference values for the arc length from the rim of a polar cap. The test computes the
        // expectation in the test only; the generation path never calls them.
        Allowed {
            file: "landmark/glacial.rs",
            call: "sin",
            count: 1,
            after: "fn the_bar_closes_the_tarn_down_valley",
            reason: "test only ring of probe points",
        },
        Allowed {
            file: "landmark/glacial.rs",
            call: "cos",
            count: 1,
            after: "fn the_bar_closes_the_tarn_down_valley",
            reason: "test only ring of probe points",
        },
        Allowed {
            file: "atlas/climate.rs",
            call: "asin",
            count: 1,
            after: "fn coast_distance_grows_inland_at_the_arc_length",
            reason: "test only latitude of the cap rim",
        },
        Allowed {
            file: "atlas/climate.rs",
            call: "to_radians",
            count: 1,
            after: "fn coast_distance_grows_inland_at_the_arc_length",
            reason: "test only latitude conversion",
        },
        Allowed {
            file: "atlas/climate.rs",
            call: "cos",
            count: 1,
            after: "fn coast_distance_grows_inland_at_the_arc_length",
            reason: "test only direction of the probe",
        },
        Allowed {
            file: "atlas/climate.rs",
            call: "sin",
            count: 1,
            after: "fn coast_distance_grows_inland_at_the_arc_length",
            reason: "test only direction of the probe",
        },
        Allowed {
            file: "atlas/hydrology.rs",
            call: "ln",
            count: 1,
            after: "fn ln_and_pow_agree_with_the_exact_values",
            reason: "test only reference values of the deterministic kernels",
        },
        Allowed {
            file: "atlas/hydrology.rs",
            call: "log10",
            count: 1,
            after: "fn ln_and_pow_agree_with_the_exact_values",
            reason: "test only reference values of the deterministic kernels",
        },
        Allowed {
            file: "atlas/hydrology.rs",
            call: "powf",
            count: 2,
            after: "fn ln_and_pow_agree_with_the_exact_values",
            reason: "test only reference values of the deterministic kernels",
        },
    ];

    /// The listed calls on `line`, in the forms `.name(` and `path::name(`, comments excluded.
    fn float_calls_on(line: &str) -> Vec<&'static str> {
        let code = line.split("//").next().unwrap_or("");
        PLATFORM_DEPENDENT_FLOAT_CALLS
            .iter()
            .copied()
            .filter(|name| {
                code.contains(&format!(".{name}(")) || code.contains(&format!("::{name}("))
            })
            .collect()
    }

    #[test]
    fn the_float_call_scan_recognises_every_form() {
        // Assembled from pieces so this file does not itself contain the forbidden text.
        let method = ["let a = x", ".sin", "();"].concat();
        let path_f64 = ["let a = f64", "::asin", "(x);"].concat();
        let path_f32 = ["let a = f32", "::cos", "(x);"].concat();
        let degrees = ["x", ".to_radians", "()"].concat();
        let fused = ["a", ".mul_add", "(b, c)"].concat();
        let rotation = ["Mat3", "::from_rotation_x", "(a)"].concat();
        for line in [method, path_f64, path_f32, degrees, fused, rotation] {
            assert_eq!(float_calls_on(&line).len(), 1, "{line}");
        }
        for line in [
            "let a = x.sqrt().floor().abs().clamp(0.0, 1.0);",
            "/// exp(-x) for x >= 0 from a short series",
            "let a = x; // the value of f64::sin(x) is not used",
            "fn sin_table() {}",
            "let n = i32::pow(2, 3);",
        ] {
            assert!(float_calls_on(line).is_empty(), "{line}");
        }
    }

    #[test]
    fn no_platform_dependent_float_calls_in_the_crate() {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut used = vec![0usize; ALLOWED.len()];
        for path in source_files() {
            let relative = path
                .strip_prefix(&src)
                .expect("source files are under src")
                .to_string_lossy()
                .replace('\\', "/");
            let text = std::fs::read_to_string(&path).expect("a source file is readable");
            for entry in ALLOWED {
                if entry.file == relative {
                    assert!(
                        text.contains(entry.after),
                        "{relative}: the allow list marker {:?} is gone",
                        entry.after
                    );
                }
            }
            let mut seen_markers: Vec<bool> = vec![false; ALLOWED.len()];
            for (line_number, line) in text.lines().enumerate() {
                for (index, entry) in ALLOWED.iter().enumerate() {
                    if entry.file == relative && line.contains(entry.after) {
                        seen_markers[index] = true;
                    }
                }
                for call in float_calls_on(line) {
                    let allowed = ALLOWED.iter().enumerate().find(|(index, entry)| {
                        entry.file == relative
                            && entry.call == call
                            && seen_markers[*index]
                            && used[*index] < entry.count
                    });
                    match allowed {
                        Some((index, _)) => used[index] += 1,
                        None => panic!(
                            "{relative}:{}: platform dependent float call {call}: {}",
                            line_number + 1,
                            line.trim()
                        ),
                    }
                }
            }
        }
        for (entry, used) in ALLOWED.iter().zip(used) {
            assert_eq!(
                used, entry.count,
                "{} {}: the allow list ({}) is stale",
                entry.file, entry.call, entry.reason
            );
        }
    }
}
