use super::*;
use crate::atmosphere::tests::wgsl_struct_layout;

fn water_source() -> String {
    format!("{ATMOSPHERE_WGSL}\n{LIGHTING_WGSL}\n{WATER_WGSL}")
}

#[test]
fn uniform_layout_matches_the_wgsl() {
    let (size, offsets) = wgsl_struct_layout(&water_source(), "Water");
    assert_eq!(size as usize, size_of::<WaterUniform>());
    assert_eq!(
        offsets,
        [
            std::mem::offset_of!(WaterUniform, params),
            std::mem::offset_of!(WaterUniform, wave_origin),
            std::mem::offset_of!(WaterUniform, absorption_shallow),
            std::mem::offset_of!(WaterUniform, absorption_deep),
            std::mem::offset_of!(WaterUniform, scattering),
            std::mem::offset_of!(WaterUniform, foam),
            std::mem::offset_of!(WaterUniform, waves),
            std::mem::offset_of!(WaterUniform, wave_k),
            std::mem::offset_of!(WaterUniform, wave_s),
        ]
        .map(|o| o as u32)
    );
    let count = format!("const WAVE_COUNT: u32 = {WAVE_COUNT}u;");
    assert!(
        WATER_WGSL.contains(&count),
        "WAVE_COUNT mirrored in water.wgsl"
    );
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

#[test]
fn wave_vectors_are_whole_cycles_over_the_periods() {
    for look in [
        WaterLook::default(),
        WaterLook {
            wave_scale_m: 0.5,
            wave_speed: 2.0,
            ..WaterLook::default()
        },
        WaterLook {
            wave_scale_m: 120.0,
            ..WaterLook::default()
        },
    ] {
        let (k, s) = wave_set(&look);
        for i in 0..WAVE_COUNT {
            for c in 0..3 {
                let cycles = f64::from(k[i][c]) * WAVE_PERIOD_M;
                assert!(
                    (cycles - cycles.round()).abs() < 1.0e-3,
                    "wave {i} axis {c}: {cycles} cycles over the period"
                );
            }
            assert_eq!(k[i][3], k[i][3].round(), "whole cycles in time");
            let k_len = Vec3::from_slice(&k[i][..3]).length();
            assert!(k_len > 0.0);
            let dir = Vec3::from_slice(&s[i][..3]).normalize();
            assert!(
                dir.dot(Vec3::from_slice(&k[i][..3]) / k_len) > 0.9999,
                "slope along the wave vector"
            );
        }
        // The largest waves are near the scale.
        let longest = (0..WAVE_COUNT)
            .map(|i| 1.0 / Vec3::from_slice(&k[i][..3]).length())
            .fold(0.0f32, f32::max);
        assert!(
            (longest - 1.17 * look.wave_scale_m).abs() < 0.25 * look.wave_scale_m,
            "{longest} m for a {} m scale",
            look.wave_scale_m
        );
    }
}
