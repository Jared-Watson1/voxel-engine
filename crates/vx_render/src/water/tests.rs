use super::*;
use crate::atmosphere::tests::wgsl_struct_layout;

pub(crate) mod frames;

fn water_source() -> String {
    crate::lighting::lighting_source()
}

#[test]
fn uniform_layout_matches_the_wgsl() {
    let (size, offsets) = wgsl_struct_layout(&water_source(), "Water");
    assert_eq!(size as usize, size_of::<WaterUniform>());
    assert_eq!(
        offsets,
        [
            std::mem::offset_of!(WaterUniform, params),
            std::mem::offset_of!(WaterUniform, camera),
            std::mem::offset_of!(WaterUniform, view),
            std::mem::offset_of!(WaterUniform, forward),
            std::mem::offset_of!(WaterUniform, sky_up),
            std::mem::offset_of!(WaterUniform, sky_sun),
            std::mem::offset_of!(WaterUniform, air),
            std::mem::offset_of!(WaterUniform, wave_origin),
            std::mem::offset_of!(WaterUniform, absorption_shallow),
            std::mem::offset_of!(WaterUniform, absorption_deep),
            std::mem::offset_of!(WaterUniform, scattering),
            std::mem::offset_of!(WaterUniform, foam),
            std::mem::offset_of!(WaterUniform, waves),
            std::mem::offset_of!(WaterUniform, wave_layers),
            std::mem::offset_of!(WaterUniform, wave_drift),
            std::mem::offset_of!(WaterUniform, river_absorption_shallow),
            std::mem::offset_of!(WaterUniform, river_absorption_deep),
            std::mem::offset_of!(WaterUniform, river_scattering),
            std::mem::offset_of!(WaterUniform, lake_absorption_shallow),
            std::mem::offset_of!(WaterUniform, lake_absorption_deep),
            std::mem::offset_of!(WaterUniform, lake_scattering),
            std::mem::offset_of!(WaterUniform, camera_east),
            std::mem::offset_of!(WaterUniform, camera_north),
        ]
        .map(|o| o as u32)
    );
    let (size, offsets) = wgsl_struct_layout(&water_source(), "PaletteEntry");
    assert_eq!(size as usize, size_of::<PaletteEntry>());
    assert_eq!(
        offsets,
        [
            std::mem::offset_of!(PaletteEntry, absorption_shallow),
            std::mem::offset_of!(PaletteEntry, absorption_deep),
            std::mem::offset_of!(PaletteEntry, scattering),
        ]
        .map(|o| o as u32)
    );
    for (name, value) in [
        ("WATER_TIME_PERIOD_S", WATER_TIME_PERIOD_S as f32),
        ("RIVER_SPEED_RANGE_M_S", crate::RIVER_SPEED_RANGE_M_S),
    ] {
        let line = format!("const {name}: f32 = {value:?};");
        assert!(WATER_WGSL.contains(&line), "{line} mirrored in water.wgsl");
    }
    let range = format!(
        "const SPEED_RANGE_M_S: f32 = {:?};",
        crate::RIVER_SPEED_RANGE_M_S
    );
    assert!(
        crate::river::RIVER_WGSL.contains(&range),
        "{range} mirrored in river.wgsl"
    );
    assert!(
        WATER_WGSL.contains(&format!("array<PaletteEntry, {WATER_PALETTE_SIZE}>")),
        "the palette size mirrored in water.wgsl"
    );
    let size = format!("const WAVE_PATTERN_SIZE: u32 = {WAVE_PATTERN_SIZE}u;");
    assert!(
        WATER_WGSL.contains(&size),
        "WAVE_PATTERN_SIZE mirrored in water.wgsl"
    );
    let lengths = format!(
        "mix({}, {}",
        2.0 * PATTERN_MEAN_CYCLES - PATTERN_MAX_CYCLES,
        PATTERN_MAX_CYCLES
    );
    assert!(
        WATER_WGSL.contains(&lengths),
        "pattern lengths mirrored in water.wgsl: {lengths}"
    );
}

/// River water is clearer than the sea at every path length that matters for a river's bed, and
/// the look reaches the shader through the uniform's river terms.
#[test]
fn river_water_is_clearer_than_the_sea() {
    let (sea, river) = (WaterLook::default(), BodyLook::river());
    assert!(
        river
            .absorption_deep_per_m
            .cmple(sea.absorption_deep_per_m)
            .all()
    );
    assert!(
        river
            .absorption_shallow_per_m
            .cmple(sea.absorption_shallow_per_m)
            .all()
    );
    // A 6.7 m path (a mid depth river at a glance): the sea's own colour reaches 63 % in green.
    let own = |k: f32| 1.0 - (-k * 6.7).exp();
    assert!(own(sea.absorption_deep_per_m.y) > 0.6);
    assert!(
        own(river.absorption_deep_per_m.y) < 0.4,
        "{}",
        own(river.absorption_deep_per_m.y)
    );
    // A bed 3 m down keeps most of its green and blue.
    let kept = |k: f32| (-k * 3.0).exp();
    assert!(kept(river.absorption_shallow_per_m.y) > 0.8);
    assert!(kept(river.absorption_shallow_per_m.z) > 0.85);
    for v in [
        river.absorption_shallow_per_m,
        river.absorption_deep_per_m,
        river.scattering,
    ] {
        assert!(v.min_element() >= 0.0 && v.is_finite());
    }
}

/// CPU mirror of `level_texel` in water.wgsl: the face, the gnomonic coordinates, the grid
/// coordinate `a` and the node coordinate `(a + 1) / 2 * cells` of a direction.
fn level_texel(p: [f32; 3], cells: f32) -> (u32, [f32; 2], [f32; 2], [f32; 2]) {
    let a = p.map(f32::abs);
    let (face, major, minor) = if a[0] >= a[1] && a[0] >= a[2] {
        (u32::from(p[0] < 0.0), a[0], [p[1], p[2]])
    } else if a[1] >= a[2] {
        (2 + u32::from(p[1] < 0.0), a[1], [p[2], p[0]])
    } else {
        (4 + u32::from(p[2] < 0.0), a[2], [p[0], p[1]])
    };
    let x = minor.map(|m| m / major.max(1.0e-30));
    let grid = x.map(|x| 5.0 * x / (4.0 + x.abs()));
    let node = grid.map(|g| (g + 1.0) * (0.5 * cells));
    (face, x, grid, node)
}

#[test]
fn the_cube_sphere_mirror_matches_hand_computed_faces_and_coordinates() {
    let close = |a: f32, b: f32| (a - b).abs() < 1.0e-6;
    // The work order's example: face 0 (+X) with gnomonic (0.3, -0.2).
    let (face, x, grid, node) = level_texel([1.0, 0.3, -0.2], 512.0);
    assert_eq!(face, 0);
    assert!(close(x[0], 0.3) && close(x[1], -0.2), "{x:?}");
    assert!(
        close(grid[0], 1.5 / 4.3) && close(grid[1], -1.0 / 4.2),
        "{grid:?}"
    );
    let uv = grid.map(|g| (g + 1.0) / 2.0);
    assert!(
        close(uv[0], 0.674_418_6) && close(uv[1], 0.380_952_4),
        "{uv:?}"
    );
    assert!(close(node[0], uv[0] * 512.0) && close(node[1], uv[1] * 512.0));

    // A -Y direction: axes (z, x) over |y|.
    let (face, x, _, _) = level_texel([-0.2, -1.0, 0.5], 8.0);
    assert_eq!(face, 3);
    assert!(close(x[0], 0.5) && close(x[1], -0.2), "{x:?}");
    // A +Z direction: axes (x, y) over |z|; -Z likewise.
    let (face, x, _, _) = level_texel([0.4, -0.6, 2.0], 8.0);
    assert_eq!(face, 4);
    assert!(close(x[0], 0.2) && close(x[1], -0.3), "{x:?}");
    assert_eq!(level_texel([0.0, 0.0, -1.0], 8.0).0, 5);
    // Ties go to x, then y, as `face_of` in cubemap.rs.
    assert_eq!(level_texel([1.0, 1.0, 0.5], 8.0).0, 0);
    assert_eq!(level_texel([-1.0, 0.2, -1.0], 8.0).0, 1);
    assert_eq!(level_texel([0.3, 0.9, -0.9], 8.0).0, 2);
    // The face centre is node cells / 2 and the face edges are nodes 0 and cells, which are the
    // nodes the neighbouring face shares.
    let (_, _, _, node) = level_texel([0.0, 1.0, 0.0], 8.0);
    assert!(close(node[0], 4.0) && close(node[1], 4.0));
    let (face, _, grid, node) = level_texel([1.0, 1.0, -1.0], 8.0);
    assert_eq!(face, 0);
    assert!(close(grid[0], 1.0) && close(grid[1], -1.0));
    assert!(close(node[0], 8.0) && close(node[1], 0.0));
    // The direction's length does not matter.
    let (f, _, _, a) = level_texel([3.0e5, 0.9e5, -0.6e5], 512.0);
    let (g, _, _, b) = level_texel([1.0, 0.3, -0.2], 512.0);
    assert_eq!(f, g);
    assert!((a[0] - b[0]).abs() < 1.0e-3 && (a[1] - b[1]).abs() < 1.0e-3);
}

#[test]
fn the_mirror_is_the_mapping_in_water_wgsl() {
    // The WGSL function the mirror copies, checked by its key expressions.
    for line in [
        "if a.x >= a.y && a.x >= a.z {",
        "} else if a.y >= a.z {",
        "minor = vec2<f32>(p.z, p.x);",
        "minor = vec2<f32>(p.x, p.y);",
        "var minor = vec2<f32>(p.y, p.z);",
        "let grid = 5.0 * x / (4.0 + abs(x));",
        "return vec3<f32>((grid + 1.0) * (0.5 * cells), face);",
    ] {
        assert!(WATER_WGSL.contains(line), "water.wgsl lost `{line}`");
    }
}

/// Every layer is a whole number of pattern periods over the wave period and drifts a whole
/// number of periods over the time period, so the waves neither move with a rebase of the render
/// origin nor jump when the caller wraps the time; the slopes add up to the amplitude.
#[test]
fn wave_layers_tile_the_wave_and_time_periods() {
    for look in [
        WaterLook::default(),
        WaterLook {
            wave_scale_m: 0.5,
            wave_speed: 2.0,
            ..WaterLook::default()
        },
        WaterLook {
            wave_scale_m: 120.0,
            wave_amplitude: 0.3,
            ..WaterLook::default()
        },
    ] {
        let (layers, drifts) = wave_layers(&look);
        let mut slope_sq = 0.0;
        for (i, (layer, drift)) in layers.iter().zip(&drifts).enumerate() {
            let periods = f64::from(layer[0]) * WAVE_PERIOD_M;
            assert!(
                periods >= 1.0 - 1.0e-6 && (periods - periods.round()).abs() < 1.0e-4,
                "layer {i}: {periods} periods over the wave period"
            );
            for c in drift {
                assert_eq!(*c, c.round(), "layer {i}: whole periods of drift");
            }
            assert!(
                layer[2] > layer[0],
                "the highest frequency is above the period's"
            );
            slope_sq += layer[1] * layer[1];
        }
        assert!((slope_sq.sqrt() - look.wave_amplitude).abs() < 1.0e-5);
        // The largest layer's mean wavelength is the scale, to the rounding of its period.
        let mean = 1.0 / (layers[0][0] * PATTERN_MEAN_CYCLES as f32);
        if look.wave_scale_m * PATTERN_MEAN_CYCLES as f32 <= WAVE_PERIOD_M as f32 {
            assert!(
                (mean - look.wave_scale_m).abs() < 0.25 * look.wave_scale_m,
                "{mean} m for a {} m scale",
                look.wave_scale_m
            );
        }
    }
}

/// The CPU water over the camera matches the cases of `the_level_map_blends_the_nodes_around_a_
/// direction` (frames.rs), which the GPU draws: node (4, 4) of face 2 at the +Y pole, three
/// quarters of it and a quarter of node (5, 4) a quarter cell towards +z, nothing on a dry face;
/// the depth allowance is the plain blend of the four nodes.
#[test]
fn the_camera_water_is_the_blend_the_pass_draws() {
    let cells = 8u32;
    let edge = (cells + 1) as usize;
    let mut nodes = vec![[f32::MIN, 0.0]; 6 * edge * edge];
    for j in 0..edge {
        for i in 0..edge {
            nodes[2 * edge * edge + j * edge + i] = match (i, j) {
                (4, 4) => [10.0, 40.0],
                (5, 4) => [30.0, 80.0],
                _ => [-100.0, 0.0],
            };
        }
    }
    let close = |a: Option<(f64, f64)>, l: f64, d: f64| {
        a.is_some_and(|(al, ad)| (al - l).abs() < 1.0e-9 && (ad - d).abs() < 1.0e-9)
    };
    assert!(close(water_at(&nodes, cells, DVec3::Y * 6.0e5), 10.0, 40.0));
    let a = 0.0625_f64;
    let towards_z = DVec3::new(0.0, 1.0, 4.0 * a / (5.0 - a)).normalize();
    assert!(close(water_at(&nodes, cells, towards_z), 15.0, 50.0));
    assert_eq!(water_at(&nodes, cells, DVec3::X), None);
    assert_eq!(water_at(&nodes, 0, DVec3::Y), None);
}
