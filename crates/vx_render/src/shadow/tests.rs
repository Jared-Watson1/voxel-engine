use super::*;
use crate::atmosphere::tests::wgsl_struct_layout;
use crate::lighting::lighting_source;
use crate::terrain::TERRAIN_WGSL;

fn shared_section(source: &str) -> &str {
    vertex_section(source).expect("the BEGIN and END markers")
}

#[test]
fn shadow_uniform_layout_matches_the_wgsl() {
    let (size, offsets) = wgsl_struct_layout(&lighting_source(), "Shadow");
    assert_eq!(size as usize, size_of::<ShadowUniform>());
    assert_eq!(
        offsets,
        [
            std::mem::offset_of!(ShadowUniform, view_proj),
            std::mem::offset_of!(ShadowUniform, cascades),
            std::mem::offset_of!(ShadowUniform, light_direction),
            std::mem::offset_of!(ShadowUniform, light_illuminance),
            std::mem::offset_of!(ShadowUniform, count),
            std::mem::offset_of!(ShadowUniform, fade),
            std::mem::offset_of!(ShadowUniform, layers),
            std::mem::offset_of!(ShadowUniform, padding),
        ]
        .map(|o| o as u32)
    );
}

/// The depth pass places casters with the terrain's own vertex code (D22, D23), and its copies
/// of the terrain structs keep their layouts.
#[test]
fn the_depth_shader_shares_the_terrain_vertex_section_and_structs() {
    assert_eq!(
        shared_section(SHADOW_WGSL),
        shared_section(TERRAIN_WGSL),
        "the BEGIN to END section of shadow.wgsl is a copy of terrain.wgsl's"
    );
    for name in ["Frame", "PackedVertex", "ChunkEntry"] {
        assert_eq!(
            wgsl_struct_layout(SHADOW_WGSL, name),
            wgsl_struct_layout(TERRAIN_WGSL, name),
            "{name}"
        );
    }
    let (size, offsets) = wgsl_struct_layout(SHADOW_WGSL, "PassView");
    assert_eq!(size as usize, size_of::<PassView>());
    assert_eq!(offsets, [0]);
    assert!(PASS_VIEW_STRIDE as usize >= size_of::<PassView>());
}

#[test]
fn no_shadow_view_means_no_cascades() {
    assert_eq!(ShadowUniform::new(None, 0, Mat4::IDENTITY).count, 0);
    let view = ShadowView {
        light: ShadowLight {
            direction: Vec3::Y,
            illuminance: Vec3::ONE,
        },
        cascades: [ShadowCascade {
            texel_m: 0.02,
            split_far_m: 20.0,
            ..ShadowCascade::default()
        }; 4],
        count: 7,
        fade: 1.0,
    };
    let u = ShadowUniform::new(Some(&view), 0x3210, Mat4::IDENTITY);
    assert_eq!(u.count, 4, "clamped to the array");
    assert_eq!(u.cascades[0][..2], [0.02, 20.0]);
    assert_eq!(u.layers, 0x3210);
}

#[test]
fn the_array_holds_a_back_layer_for_the_far_cascade() {
    let shape = |cascades| ShadowMaps {
        size: 2048,
        cascades,
        caster_reach_m: 4000.0,
    };
    assert_eq!(shape(0).layers(), 0);
    assert_eq!(shape(1).layers(), 1);
    assert_eq!(shape(2).layers(), 3);
    assert_eq!(shape(3).layers(), 4);
    assert_eq!(shape(4).layers(), 5);
    assert_eq!(shape(3).bytes(), 33_554_432, "D37's 33.6 MB");
}

/// A shape without cascades allocates the 1 x 1 stub, which the budget counts as nothing (D46),
/// rather than a full sized layer it does not count.
#[test]
fn an_array_without_cascades_is_the_stub() {
    let Some((device, _queue)) = scene::device() else {
        eprintln!("no GPU adapter available, skipping the empty shadow array test");
        return;
    };
    let mut pass = ShadowPass::new(&device);
    let shape = |cascades| ShadowMaps {
        size: 2048,
        cascades,
        caster_reach_m: 4000.0,
    };
    pass.configure(&device, shape(0));
    let size = pass.maps().texture().size();
    assert_eq!(
        (size.width, size.height, size.depth_or_array_layers),
        (1, 1, 1)
    );
    assert_eq!(pass.bytes(), 0);
    pass.configure(&device, shape(3));
    let size = pass.maps().texture().size();
    assert_eq!(
        (size.width, size.height, size.depth_or_array_layers),
        (2048, 2048, 4)
    );
    assert_eq!(pass.bytes(), shape(3).bytes());
}

#[test]
fn the_pancake_remap_puts_the_near_plane_a_margin_in_front() {
    let remap = pancake_remap();
    let depth = |z: f32| {
        let c = remap * Vec4::new(0.0, 0.0, z, 1.0);
        c.z / c.w
    };
    assert!((depth(-PANCAKE_MARGIN) - 0.0).abs() < 1.0e-6);
    assert!((depth(1.0) - 1.0).abs() < 1.0e-6);
    let flip = reverse_z_flip();
    let c = flip * Vec4::new(0.0, 0.0, 0.25, 1.0);
    assert!(
        (c.z / c.w - 0.75).abs() < 1.0e-6,
        "reverse-Z near becomes 0"
    );
}

mod scene;

use glam::DVec3;
use scene::{Fit, Pose, Receiver, Terrain, VisibilityKernel};
use vx_core::LightingParams;

/// Eye height of the stability and preview views: high enough to see over the near knolls,
/// low enough that the splits stay the walker's (1.5 times it is under 20 m).
const STAND_EYE_M: f64 = 6.0;
/// A crest of the synthetic hills (`7 sin(x / 13) cos(z / 17)`), so the stand views look over
/// the valley beyond instead of into the next slope.
const CREST_X_M: f64 = 13.0 * std::f64::consts::FRAC_PI_2;

/// The default day of 3,600 s at 60 frames per second: the sun's turn per frame (D24).
const SUN_RATE_RAD_PER_FRAME: f64 = std::f64::consts::TAU / (3600.0 * 60.0);

/// The fraction of lit receivers whose shadow factor changes by more than 0.25 between
/// consecutive frames, per frame pair (the M4 exit criterion).
fn flicker(frames: &[Vec<f32>], lit: &[bool]) -> Vec<f64> {
    let lit_count = lit.iter().filter(|&&l| l).count().max(1);
    frames
        .windows(2)
        .map(|w| {
            let changed = w[0]
                .iter()
                .zip(&w[1])
                .zip(lit)
                .filter(|((a, b), l)| **l && (*a - *b).abs() > 0.25)
                .count();
            changed as f64 / lit_count as f64
        })
        .collect()
}

/// A static camera under the default sun rate and a walking camera each change the shadow
/// factor by more than 0.25 on under 0.5 % of lit pixels between consecutive frames (M4 exit
/// criteria), over a synthetic G-buffer of fixed world points of the drawn terrain. A sun
/// turning 300 times faster is the control: the metric must see its shadows move.
#[test]
fn shadows_are_stable_under_the_turning_sun_and_a_walk() {
    let Some((device, queue)) = scene::device() else {
        eprintln!("no GPU adapter available, skipping the shadow stability test");
        return;
    };
    let start = Pose::above(CREST_X_M, 0.0, STAND_EYE_M, DVec3::new(1.0, -0.3, 0.35));
    let terrain = Terrain::around(start.camera);
    let params = LightingParams::default();
    let mut fit = Fit::new(params);
    let mut passes = scene::passes(&device, &queue, &terrain, (64, 36), fit.maps());
    let kernel = VisibilityKernel::new(&device);
    let receivers = scene::receivers(&terrain, &start, 256, 144);
    let axis = DVec3::new(0.0, 1.0, 1.0).normalize();
    let sun0 = scene::sun(10.0, 100.0);
    let sun_at = |frame: u64, rate: f64| {
        glam::DQuat::from_axis_angle(axis, SUN_RATE_RAD_PER_FRAME * rate * frame as f64) * sun0
    };
    let lit: Vec<bool> = receivers.iter().map(|r| r.normal.dot(sun0) > 0.0).collect();
    let lit_count = lit.iter().filter(|&&l| l).count();
    let mut report = Vec::new();
    for (name, walk_m_s, rate) in [
        ("static camera", 0.0, 1.0),
        ("walking camera", 4.0, 1.0),
        ("control, sun 300 times faster", 0.0, 300.0),
    ] {
        let mut frames = Vec::new();
        let mut shadowed = 0usize;
        let anchor_start = fit.states[0].front.anchor_m;
        let horizontal = (start.forward * DVec3::new(1.0, 0.0, 1.0)).normalize();
        for frame in 0..120u64 {
            let step = horizontal * (walk_m_s * frame as f64 / 60.0);
            let (x, z) = (start.camera.x + step.x, start.camera.z + step.z);
            let pose = Pose::above(x, z, STAND_EYE_M, start.forward);
            let light = sun_at(frame, rate);
            let view = fit.next(&pose, light);
            let input = scene::frame_input(&pose, light, view);
            let v = scene::shadow_frame(
                &device,
                &queue,
                &mut passes,
                &kernel,
                &input,
                &receivers,
                pose.camera,
            );
            // The first frames fill the far cascade's back layer; measure from settled ones.
            if frame >= 16 {
                shadowed += v.iter().zip(&lit).filter(|(v, l)| **l && **v < 0.5).count();
                frames.push(v);
            }
        }
        if walk_m_s > 0.0 {
            assert_ne!(
                fit.states[0].front.anchor_m, anchor_start,
                "the walk moves cascade 0's anchor"
            );
        }
        let f = flicker(&frames, &lit);
        let max = f.iter().copied().fold(0.0, f64::max);
        let mean = f.iter().sum::<f64>() / f.len() as f64;
        let shadowed = shadowed as f64 / (frames.len() * lit_count.max(1)) as f64;
        eprintln!(
            "{name}: {} receivers, {lit_count} lit, {:.1} % of the lit ones in shadow; changed \
             by over 0.25 between frames: mean {:.4} %, max {:.4} %",
            receivers.len(),
            100.0 * shadowed,
            100.0 * mean,
            100.0 * max
        );
        report.push((name, rate, max, shadowed));
    }
    for (name, rate, max, shadowed) in report {
        assert!(
            shadowed > 0.02,
            "{name}: the scene casts shadows ({shadowed})"
        );
        if rate > 1.0 {
            assert!(
                max > 0.005,
                "{name}: the metric sees moving shadows ({max})"
            );
        } else {
            assert!(
                max < 0.005,
                "{name}: {:.3} % of lit pixels flicker",
                100.0 * max
            );
        }
    }
}

/// A closed box in chunk local voxels, outward winding, flat face normals.
fn box_mesh(min: Vec3, max: Vec3) -> (Vec<vx_core::PackedVertex>, Vec<u32>) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for axis in 0..3 {
        for high in [false, true] {
            let mut normal = Vec3::ZERO;
            normal[axis] = if high { 1.0 } else { -1.0 };
            let (a1, a2) = ((axis + 1) % 3, (axis + 2) % 3);
            let corner = |s: bool, t: bool| {
                let mut p = Vec3::ZERO;
                p[axis] = if high { max[axis] } else { min[axis] };
                p[a1] = if s { max[a1] } else { min[a1] };
                p[a2] = if t { max[a2] } else { min[a2] };
                p
            };
            let quad = [
                corner(false, false),
                corner(true, false),
                corner(true, true),
                corner(false, true),
            ];
            let base = vertices.len() as u32;
            for p in quad {
                vertices.push(vx_core::PackedVertex::pack(&vx_core::VertexAttributes {
                    position_voxels: p,
                    normal,
                    materials: [(3, 15), (0, 0), (0, 0), (0, 0)],
                }));
            }
            let outward = (quad[1] - quad[0]).cross(quad[2] - quad[0]).dot(normal) > 0.0;
            let order = if outward {
                [0, 1, 2, 0, 2, 3]
            } else {
                [0, 2, 1, 0, 3, 2]
            };
            indices.extend(order.iter().map(|i| base + i));
        }
    }
    (vertices, indices)
}

/// A caster far beyond cascade 0's sphere on the light's side still shadows the receivers in
/// it, through unclipped depth where the adapter has it and through pancaking in any case; a
/// receiver beside the caster's shadow stays lit. The caster's faces towards the light are
/// culled, so the shadow also proves the light space winding.
#[test]
fn a_caster_beyond_the_near_plane_still_shadows() {
    let Some((device, queue)) = scene::device() else {
        eprintln!("no GPU adapter available, skipping the near plane caster test");
        return;
    };
    let unclipped = device
        .features()
        .contains(wgpu::Features::DEPTH_CLIP_CONTROL);
    let light = scene::sun(30.0, 0.0);
    // A 10 by 60 by 20 m box about 100 m towards the light, in two metre voxels.
    let (vertices, indices) = box_mesh(Vec3::ZERO, Vec3::new(5.0, 30.0, 10.0));
    let pose = Pose {
        camera: DVec3::new(0.0, scene::EYE_M, 0.0),
        forward: DVec3::Z,
    };
    let receivers = [
        DVec3::new(2.0, 0.0, 4.0),
        DVec3::new(2.0, 0.0, 8.0),
        DVec3::new(2.0, 0.0, 15.0),
    ]
    .map(|point| Receiver {
        point,
        normal: DVec3::Y,
    });
    let expected = [0.0, 0.0, 1.0];
    for pancake in [false, true] {
        if !pancake && !unclipped {
            eprintln!("no DEPTH_CLIP_CONTROL on this adapter, testing the pancaking path only");
            continue;
        }
        let mut fit = Fit::new(LightingParams::default());
        let mut passes = crate::FramePasses::new(
            &device,
            &queue,
            (64, 36),
            scene::POOLS,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );
        if pancake {
            passes.shadow = ShadowPass::with_depth_clip(&device, false);
        }
        passes.shadow.configure(&device, fit.maps());
        passes
            .terrain
            .upload_mesh(
                &queue,
                &crate::MeshUpload {
                    vertices: &vertices,
                    indices: &indices,
                    regular_index_count: indices.len() as u32,
                    transition_index_counts: [0; 6],
                },
                crate::ChunkPlacement {
                    offset_m: Vec3::new(95.0, 0.0, -10.0),
                    texture_phase_m: Vec3::ZERO,
                    variation_phase_m: Vec3::ZERO,
                    voxel_size_m: 2.0,
                    transition_mask: 0,
                    visible: true,
                },
            )
            .expect("upload");
        let kernel = VisibilityKernel::new(&device);
        let view = fit.next(&pose, light).expect("a shadow view");
        let radius = view.cascades[0].texel_m * 2048.0 * 0.5;
        assert!(
            radius < 30.0,
            "the box lies far outside cascade 0 ({radius} m)"
        );
        let input = scene::frame_input(&pose, light, Some(view));
        let v = scene::shadow_frame(
            &device,
            &queue,
            &mut passes,
            &kernel,
            &input,
            &receivers,
            pose.camera,
        );
        for (i, (&got, &want)) in v.iter().zip(&expected).enumerate() {
            assert!(
                (got - want).abs() < 0.05,
                "pancake {pancake}: receiver {i} visibility {got}, expected {want}"
            );
        }
    }
}

/// The cascade pipelines build on the first frame; a broken `shadow.wgsl` is refused and the
/// previous pipelines keep drawing (engineering rule 9).
#[test]
fn a_broken_depth_shader_keeps_the_previous_pipelines() {
    let Some((device, queue)) = scene::device() else {
        eprintln!("no GPU adapter available, skipping the depth shader reload test");
        return;
    };
    let module = wgpu::naga::front::wgsl::parse_str(SHADOW_WGSL).expect("shadow.wgsl parses");
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .expect("shadow.wgsl validates under naga");
    let pose = Pose::above(CREST_X_M, 0.0, STAND_EYE_M, DVec3::new(1.0, -0.3, 0.35));
    let terrain = Terrain::around(pose.camera);
    let mut fit = Fit::new(LightingParams::default());
    let mut passes = scene::passes(&device, &queue, &terrain, (64, 36), fit.maps());
    let kernel = VisibilityKernel::new(&device);
    let light = scene::sun(10.0, 100.0);
    let receivers = scene::receivers(&terrain, &pose, 64, 36);
    let run = |passes: &mut crate::FramePasses, fit: &mut Fit| {
        let view = fit.next(&pose, light);
        let input = scene::frame_input(&pose, light, view);
        scene::shadow_frame(
            &device,
            &queue,
            passes,
            &kernel,
            &input,
            &receivers,
            pose.camera,
        )
    };
    let before = run(&mut passes, &mut fit);
    assert!(
        passes.shadow.pipelines.is_some(),
        "built on the first frame"
    );
    assert!(passes.shadow.reload(&device, "fn broken(").is_err());
    assert!(
        passes
            .shadow
            .reload(&device, &SHADOW_WGSL.replace("fn vs_main", "fn other"))
            .is_err(),
        "a source without the entry point is refused"
    );
    let after = run(&mut passes, &mut fit);
    assert_eq!(
        before, after,
        "the previous pipelines still draw the same shadows"
    );
    passes
        .shadow
        .reload(&device, SHADOW_WGSL)
        .expect("the shipped source reloads");
    assert!(before.iter().any(|&v| v < 0.5), "something is in shadow");
}

/// A hot reload of `terrain.wgsl` rebuilds the cascade pipelines with its vertex section, the
/// copy `shadow.wgsl` places casters with (rule 9, D22): positions decoded at half their scale
/// move the casters and change the shadow the receivers see, the shipped source brings it back,
/// and a section only the terrain module compiles is refused for both passes, the shadows kept.
#[test]
fn a_terrain_reload_rebuilds_the_cascade_pipelines() {
    let Some((device, queue)) = scene::device() else {
        eprintln!("no GPU adapter available, skipping the terrain reload test");
        return;
    };
    let pose = Pose::above(CREST_X_M, 0.0, STAND_EYE_M, DVec3::new(1.0, -0.3, 0.35));
    let terrain = Terrain::around(pose.camera);
    let mut fit = Fit::new(LightingParams::default());
    let mut passes = scene::passes(&device, &queue, &terrain, (64, 36), fit.maps());
    let kernel = VisibilityKernel::new(&device);
    let light = scene::sun(10.0, 100.0);
    let receivers = scene::receivers(&terrain, &pose, 64, 36);
    // Enough frames for the far cascade's eight parts and its swap.
    let run = |passes: &mut crate::FramePasses, fit: &mut Fit| {
        let mut visibility = Vec::new();
        for _ in 0..17 {
            let view = fit.next(&pose, light);
            let input = scene::frame_input(&pose, light, view);
            visibility = scene::shadow_frame(
                &device,
                &queue,
                passes,
                &kernel,
                &input,
                &receivers,
                pose.camera,
            );
        }
        visibility
    };
    let before = run(&mut passes, &mut fit);
    assert!(passes.shadow.pipelines.is_some(), "built by the frames");
    assert!(before.iter().any(|&v| v < 0.5), "something is in shadow");

    let units = "const POSITION_UNITS_PER_VOXEL: f32 = 1024.0;";
    assert!(TERRAIN_WGSL.contains(units));
    let halved = TERRAIN_WGSL.replace(units, "const POSITION_UNITS_PER_VOXEL: f32 = 2048.0;");
    passes
        .reload_shader(&device, "terrain.wgsl", &halved)
        .expect("the edited terrain reloads");
    assert_eq!(
        shared_section(&passes.shadow.source),
        shared_section(&halved),
        "the cascades took the terrain's new vertex section"
    );
    let moved = run(&mut passes, &mut fit);
    assert_ne!(
        moved, before,
        "the casters moved with the terrain's vertex code"
    );

    passes
        .reload_shader(&device, "terrain.wgsl", TERRAIN_WGSL)
        .expect("the shipped terrain reloads");
    assert_eq!(passes.shadow.source, SHADOW_WGSL);
    assert_eq!(run(&mut passes, &mut fit), before, "the shadows are back");

    let terrain_only = format!(
        "{}\nfn terrain_only_helper() -> f32 {{ return 1.0; }}\n",
        TERRAIN_WGSL.replace(
            VERTEX_SECTION_END,
            &format!(
                "fn uses_terrain_only() -> f32 {{ return terrain_only_helper(); }}\n{VERTEX_SECTION_END}"
            ),
        )
    );
    assert!(crate::check_shader(&device, "terrain.wgsl", &terrain_only).is_ok());
    assert!(
        passes
            .reload_shader(&device, "terrain.wgsl", &terrain_only)
            .is_err(),
        "a section the depth pass cannot compile is refused"
    );
    assert_eq!(
        passes.shadow.source, SHADOW_WGSL,
        "the cascades kept their source"
    );
    assert_eq!(run(&mut passes, &mut fit), before, "and their shadows");
    let no_markers = TERRAIN_WGSL.replace(VERTEX_SECTION_BEGIN, "// vertex decoding");
    assert!(
        passes
            .reload_shader(&device, "terrain.wgsl", &no_markers)
            .is_err(),
        "a terrain source without the markers is refused"
    );
}

/// The ends of `shadow_map_size` on the GPU (rule 11, D37): at 512 and 4096 the array is
/// allocated at the size (four layers of two bytes a texel), the cascades render, and the
/// lookup shadows what the default size shadows: receivers in shadow exist and at least 90 % are
/// classified alike (lit or shadowed) at the default 2048; the coarse texels of 512 soften edges.
#[test]
fn the_cascades_work_at_both_ends_of_the_map_size_range() {
    let Some((device, queue)) = scene::device() else {
        eprintln!("no GPU adapter available, skipping the map size range test");
        return;
    };
    let pose = Pose::above(CREST_X_M, 0.0, STAND_EYE_M, DVec3::new(1.0, -0.3, 0.35));
    let terrain = Terrain::around(pose.camera);
    let kernel = VisibilityKernel::new(&device);
    let light = scene::sun(10.0, 100.0);
    let receivers = scene::receivers(&terrain, &pose, 96, 54);
    let visibility = |size: u32| {
        let mut fit = Fit::new(LightingParams {
            shadow_map_size: size,
            ..LightingParams::default()
        });
        let maps = fit.maps();
        let mut passes = scene::passes(&device, &queue, &terrain, (96, 54), maps);
        assert_eq!(
            passes.shadow.bytes(),
            4 * (size * size) as usize * 2,
            "{size}"
        );
        let mut v = Vec::new();
        for _ in 0..17 {
            let view = fit.next(&pose, light);
            let input = scene::frame_input(&pose, light, view);
            v = scene::shadow_frame(
                &device,
                &queue,
                &mut passes,
                &kernel,
                &input,
                &receivers,
                pose.camera,
            );
        }
        v
    };
    let reference = visibility(2048);
    for size in [
        *LightingParams::SHADOW_MAP_SIZE_RANGE.start(),
        *LightingParams::SHADOW_MAP_SIZE_RANGE.end(),
    ] {
        let v = visibility(size);
        let shadowed = v.iter().filter(|&&x| x < 0.5).count();
        let alike = v
            .iter()
            .zip(&reference)
            .filter(|(a, b)| (**a < 0.5) == (**b < 0.5))
            .count();
        eprintln!(
            "shadow maps of {size}: {shadowed} of {} receivers in shadow, {alike} classified as at \
             2048",
            v.len()
        );
        assert!(shadowed > v.len() / 50, "{size}: {shadowed}");
        assert!(alike * 10 >= v.len() * 9, "{size}: {alike} of {}", v.len());
    }
}

/// Means and p95 of a series of milliseconds.
fn mean_p95(values: &[f64]) -> (f64, f64) {
    if values.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    (mean, v[((v.len() - 1) as f64 * 0.95).round() as usize])
}

/// The real frame over the synthetic stand at 1920x1080 with the shadows on and off: the
/// cascade passes' GPU time (cull, compaction and depth together, per cascade and per frame)
/// against `Budgets::SHADOW_MS`, the lighting pass with and without the PCF lookup, and the
/// triangles each cascade's cull keeps. Reports, and fails only without timings.
#[test]
fn shadow_pass_times_at_1080p() {
    let Some((device, queue)) = scene::device() else {
        eprintln!("no GPU adapter available, skipping shadow_pass_times_at_1080p");
        return;
    };
    let (width, height) = (1920, 1080);
    let pose = Pose::standing(CREST_X_M, 0.0, DVec3::new(1.0, -0.08, 0.3));
    let terrain = Terrain::around(pose.camera);
    let params = LightingParams::default();
    let mut fit = Fit::new(params);
    let mut passes = scene::passes(&device, &queue, &terrain, (width, height), fit.maps());
    if !passes.timer.supported() {
        eprintln!("no timestamp queries, skipping shadow_pass_times_at_1080p");
        return;
    }
    let display = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("display"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let display = display.create_view(&Default::default());
    let light = scene::sun(35.0, 120.0);
    let main = crate::cull::frustum_planes(scene::frame_input(&pose, light, None).view_proj);
    eprintln!(
        "synthetic stand: {} chunks, {} triangles resident, {} in the main view",
        terrain.leaves.len(),
        terrain.triangles(),
        terrain.triangles_inside(&main, pose.camera)
    );
    let mut cascade_triangles = [0usize; MAX_CASCADES];
    let mut run = |passes: &mut crate::FramePasses, fit: &mut Fit, shadows: bool, frames: u32| {
        let mut samples: Vec<crate::GpuTimings> = Vec::new();
        let mut last: Option<Vec<(&'static str, f64)>> = None;
        for frame in 0..frames {
            let view = fit.next(&pose, light).filter(|_| shadows);
            if let Some(view) = &view {
                for (i, c) in view.cascades.iter().enumerate().take(view.count as usize) {
                    if let Some(render) = c.render {
                        let reach = params.shadow_caster_reach_m as f32
                            * render.view_proj.row(2).truncate().length();
                        let planes = crate::cull::light_planes(render.view_proj, reach);
                        let parts = match render.part {
                            RenderPart::All => 1,
                            RenderPart::Slots { of, .. } => of as usize,
                        };
                        cascade_triangles[i] = cascade_triangles[i]
                            .max(terrain.triangles_inside(&planes, pose.camera) / parts);
                    }
                }
            }
            let input = scene::frame_input(&pose, light, view);
            passes.timer.begin_frame(&device);
            let mut encoder = device.create_command_encoder(&Default::default());
            passes.encode(&device, &queue, &mut encoder, &input, &display);
            passes.timer.end_frame(&mut encoder);
            queue.submit([encoder.finish()]);
            passes.terrain.after_submit();
            passes.timer.after_submit();
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");
            passes.timer.poll(&device);
            if frame >= 16
                && let Some(t) = passes.timer.timings()
                && last.as_ref() != Some(&t.passes)
            {
                last = Some(t.passes.clone());
                samples.push(t);
            }
        }
        samples
    };
    let on = run(&mut passes, &mut fit, true, 112);
    let off = run(&mut passes, &mut fit, false, 64);
    assert!(!on.is_empty() && !off.is_empty(), "timings were read back");
    let series = |samples: &[crate::GpuTimings], f: &dyn Fn(&crate::GpuTimings) -> f64| {
        mean_p95(&samples.iter().map(f).collect::<Vec<_>>())
    };
    let (shadow_mean, shadow_p95) = series(&on, &|t| t.shadow_ms());
    eprintln!(
        "shadow passes per frame at {width}x{height}: mean {shadow_mean:.3} ms, p95 \
         {shadow_p95:.3} ms against the {} ms budget{}",
        vx_core::Budgets::SHADOW_MS,
        if shadow_mean > vx_core::Budgets::SHADOW_MS {
            " (OVER)"
        } else {
            ""
        }
    );
    for (i, name) in PASS_NAMES
        .iter()
        .enumerate()
        .take(params.shadow_cascades as usize)
    {
        let rendered: Vec<f64> = on.iter().filter_map(|t| t.pass_ms(name)).collect();
        let (mean, p95) = mean_p95(&rendered);
        eprintln!(
            "  {name}: {mean:.3} ms mean, {p95:.3} p95 when drawn ({} of {} frames), up to {} \
             triangles a pass",
            rendered.len(),
            on.len(),
            cascade_triangles[i]
        );
    }
    for name in ["cull", "terrain", "lighting"] {
        let (on_mean, _) = series(&on, &|t| t.pass_ms(name).unwrap_or(f64::NAN));
        let (off_mean, _) = series(&off, &|t| t.pass_ms(name).unwrap_or(f64::NAN));
        eprintln!("  {name}: {on_mean:.3} ms with shadows, {off_mean:.3} ms without");
    }
    let (on_total, _) = series(&on, &|t| t.total_ms());
    let (off_total, _) = series(&off, &|t| t.total_ms());
    eprintln!("  GPU sum: {on_total:.3} ms with shadows, {off_total:.3} ms without");
}

/// Writes the synthetic stand's shadow factor and lit frame (binary PPM) to `VX_PREVIEW_DIR`,
/// for judging acne, peter panning and the split blend by eye.
/// `cargo test -p vx_render shadow_preview -- --ignored`.
#[test]
#[ignore]
fn shadow_preview_images() {
    let Ok(dir) = std::env::var("VX_PREVIEW_DIR") else {
        eprintln!("set VX_PREVIEW_DIR to write shadow preview images");
        return;
    };
    let Some((device, queue)) = scene::device() else {
        return;
    };
    let (width, height) = (384, 216);
    for (name, forward, elevation, azimuth) in [
        ("shadow-noon", DVec3::new(1.0, -0.3, 0.3), 60.0, 110.0),
        ("shadow-afternoon", DVec3::new(1.0, -0.25, 0.3), 25.0, 110.0),
        ("shadow-low-sun", DVec3::new(1.0, -0.2, 0.3), 8.0, 100.0),
    ] {
        let pose = Pose::above(CREST_X_M, 0.0, STAND_EYE_M, forward);
        let terrain = Terrain::around(pose.camera);
        let mut fit = Fit::new(LightingParams::default());
        let mut passes = scene::passes(&device, &queue, &terrain, (width, height), fit.maps());
        let kernel = VisibilityKernel::new(&device);
        let light = scene::sun(elevation, azimuth);
        let receivers = scene::receivers(&terrain, &pose, width, height);
        let mut visibility = Vec::new();
        for _ in 0..10 {
            let view = fit.next(&pose, light);
            let input = scene::frame_input(&pose, light, view);
            visibility = scene::shadow_frame(
                &device,
                &queue,
                &mut passes,
                &kernel,
                &input,
                &receivers,
                pose.camera,
            );
        }
        // The receivers come in pixel order with the sky left out; march again to place them.
        let image = scene::receiver_pixels(&terrain, &pose, width, height);
        let mut ppm = format!("P6\n{width} {height}\n255\n").into_bytes();
        let mut k = 0;
        for hit in image {
            let c = if hit {
                let v = visibility[k];
                let lit = receivers[k].normal.dot(light) > 0.0;
                k += 1;
                if lit {
                    [
                        (40.0 + 215.0 * v) as u8,
                        (40.0 + 215.0 * v) as u8,
                        (60.0 + 195.0 * v) as u8,
                    ]
                } else {
                    [20, 20, 40]
                }
            } else {
                [120, 160, 220]
            };
            ppm.extend_from_slice(&c);
        }
        let path = std::path::Path::new(&dir).join(format!("{name}.ppm"));
        std::fs::write(&path, ppm).expect("write preview");
        eprintln!("wrote {}", path.display());
    }
}

/// Every variant of the measurement gate builds, with unclipped depth and with pancaking, so a
/// release run with `VX_SHADOW_GATE` set never fails on a pipeline.
#[test]
fn the_gate_variants_build() {
    let Some((device, queue)) = scene::device() else {
        eprintln!("no GPU adapter available, skipping the gate pipeline test");
        return;
    };
    let passes = crate::FramePasses::new(
        &device,
        &queue,
        (64, 36),
        scene::POOLS,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    );
    let unclipped = device
        .features()
        .contains(wgpu::Features::DEPTH_CLIP_CONTROL);
    for gate in [Gate::Back, Gate::Front, Gate::VertexOnly] {
        for clip in [false, unclipped] {
            Pipelines::new(
                &device,
                passes.terrain.frame_layout(),
                &passes.shadow.pass_layout,
                SHADOW_WGSL,
                clip,
                Some(gate),
            )
            .unwrap_or_else(|e| panic!("{gate:?} with unclipped {clip}: {e}"));
        }
    }
}

/// A camera looking along -z from the origin with the turn `yaw` about y, and a cascade's light
/// box: 600 m across and deep about `centre`, lit from `towards_light`.
fn receiver_setup(yaw: f32, towards_light: Vec3, centre: Vec3) -> (Mat4, Mat4) {
    let projection = vx_core::Projection::reverse_z_infinite(1.0, 16.0 / 9.0, 0.1);
    let view = Mat4::from_rotation_y(-yaw);
    let l = towards_light.normalize();
    let side = if l.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let x = side.cross(l).normalize();
    let y = l.cross(x);
    // Rows: x and y across the box over its half width, depth 0 on the light's side to 1.
    let row = |axis: Vec3, scale: f32, offset: f32| {
        (axis * scale).extend(offset - axis.dot(centre) * scale)
    };
    let light = Mat4::from_cols(
        row(x, 1.0 / 300.0, 0.0),
        row(y, 1.0 / 300.0, 0.0),
        row(-l, 1.0 / 600.0, 0.5),
        Vec4::W,
    )
    .transpose();
    (projection * view, light)
}

fn inside(planes: &[[f32; 4]], p: Vec3) -> bool {
    planes
        .iter()
        .all(|q| Vec3::new(q[0], q[1], q[2]).dot(p) + q[3] >= -1.0e-3)
}

/// Every receiver the cascade serves, and every point towards the light from one, passes the
/// receiver planes (M4.7): no caster that can shadow a receiver of the cascade is culled. Points
/// whose shadow falls behind the camera fail them.
#[test]
fn receiver_planes_keep_every_caster_of_the_served_receivers() {
    let split = 150.0;
    for (yaw, light) in [
        (0.0, Vec3::new(0.0, 0.3, -1.0)),
        (0.0, Vec3::new(0.0, 0.3, 1.0)),
        (1.2, Vec3::new(1.0, 0.5, 0.2)),
        (-2.5, Vec3::new(-0.4, 1.0, 0.3)),
    ] {
        let (view_proj, light_view_proj) = receiver_setup(yaw, light, Vec3::new(0.0, 0.0, -80.0));
        let planes = receiver_planes(view_proj, light_view_proj, split, 2048);
        assert!(
            (3..=6).contains(&planes.len()),
            "{} planes at yaw {yaw}",
            planes.len()
        );
        let forward = Vec3::new(-yaw.sin(), 0.0, -yaw.cos());
        let right = forward.cross(Vec3::Y);
        let l = light.normalize();
        for i in 0..=10 {
            for j in -5..=5 {
                for k in -3..=3 {
                    let d = split * i as f32 / 10.0;
                    let p =
                        forward * d + right * (d * j as f32 / 6.0) + Vec3::Y * (d * k as f32 / 8.0);
                    if p.length() > split {
                        continue;
                    }
                    for t in [0.0, 10.0, 100.0, 1000.0] {
                        let q = p + l * t;
                        assert!(inside(&planes, q), "yaw {yaw}: {p} + {t} towards the light");
                    }
                }
            }
        }
        // The shadow of a point well behind the camera and away from the light falls behind it.
        let away = -forward * 250.0 - l * 50.0;
        if (-l).dot(forward) < -0.2 {
            assert!(!inside(&planes, away), "yaw {yaw}: {away} kept");
        }
    }
}

/// A middle cascade rendered on one frame serves the next (D37): the camera may have moved
/// forward by up to [`RECEIVER_TRAVEL_MARGIN_M`] meanwhile, so a receiver at the split plus
/// that travel ahead of the rendering camera, and the points towards the light from it, keep
/// their casters.
#[test]
fn receiver_planes_cover_the_travel_until_the_layer_is_read() {
    let split = 150.0;
    let reach = split + RECEIVER_TRAVEL_MARGIN_M * 0.99;
    // A light straight behind the camera is the tight case: the receivers' light depth grows
    // with their distance ahead, so the prism's deepest plane is the pyramid's far cap.
    for (yaw, tilt) in [
        (0.0f32, 0.0),
        (0.0, 0.02),
        (0.7, 0.0),
        (-1.9, 0.01),
        (2.8, 0.05),
    ] {
        let forward = Vec3::new(-yaw.sin(), 0.0, -yaw.cos());
        let light = -forward + Vec3::Y * tilt;
        let (view_proj, light_view_proj) = receiver_setup(yaw, light, Vec3::new(0.0, 0.0, -80.0));
        let planes = receiver_planes(view_proj, light_view_proj, split, 2048);
        let right = forward.cross(Vec3::Y);
        let l = light.normalize();
        for j in -2..=2 {
            let p = forward * reach + right * (j as f32 * 10.0);
            for t in [0.0, 10.0, 100.0] {
                let q = p + l * t;
                assert!(inside(&planes, q), "yaw {yaw}: {p} + {t} towards the light");
            }
        }
    }
}

#[test]
fn the_receiver_margin_covers_a_frame_at_the_stated_speed() {
    // 3,000 km/h over one frame at 30 frames per second, twice the 13.9 m of a 60 fps frame.
    let margin = RECEIVER_TRAVEL_MARGIN_M;
    assert!((margin - 27.78).abs() < 0.01, "{margin}");
    assert!(margin >= 3_000.0 / 3.6 / 60.0);
}

#[test]
fn the_hull_is_counter_clockwise_without_inner_points() {
    let points = [
        glam::Vec2::new(0.0, 0.0),
        glam::Vec2::new(2.0, 0.0),
        glam::Vec2::new(1.0, 0.5),
        glam::Vec2::new(2.0, 2.0),
        glam::Vec2::new(0.0, 2.0),
    ];
    let hull = convex_hull(&points);
    assert_eq!(hull.len(), 4);
    for k in 0..4 {
        let (a, b, c) = (hull[k], hull[(k + 1) % 4], hull[(k + 2) % 4]);
        assert!((b - a).perp_dot(c - b) > 0.0);
    }
}
