use super::*;
use glam::Vec3;

fn layer() -> LayerState {
    let w = DVec3::new(0.3, 0.8, 0.5).normalize();
    let u = w.any_orthonormal_vector();
    let v = w.cross(u);
    LayerState {
        anchor_m: DVec3::new(1.0e3, 6.0e5, -2.0e3),
        basis: [u, v, w],
        radius_m: 22.0,
        texel_m: 44.0 / 2048.0,
        rendered_frame: Some(7),
    }
}

/// A camera 1.7 m above the 600 km planet's north pole looking along `forward`.
fn inputs(camera_m: DVec3, forward: DVec3, frame: u64) -> CascadeInputs {
    CascadeInputs {
        camera_m,
        forward: forward.normalize(),
        tan_half_fov_y: (30.0f64).to_radians().tan(),
        aspect: 16.0 / 9.0,
        light_direction: DVec3::new(0.3, 0.8, 0.5).normalize(),
        height_above_ground_m: 1.7,
        frame,
    }
}

const POLE: DVec3 = DVec3::new(0.0, 600_001.7, 0.0);

#[test]
fn the_light_matrix_maps_the_sphere_to_the_unit_box() {
    let layer = layer();
    let [u, v, w] = layer.basis;
    assert!((u.cross(v) - w).length() < 1.0e-12, "right handed basis");
    let camera = layer.anchor_m + DVec3::new(5.0, -3.0, 2.0);
    let m = cascade_view_proj(&layer, camera);
    let project = |p_m: DVec3| {
        let clip = m * (p_m - camera).as_vec3().extend(1.0);
        clip.truncate() / clip.w
    };
    let close = |a: Vec3, b: Vec3| (a - b).length() < 1.0e-4;
    let r = layer.radius_m;
    assert!(close(project(layer.anchor_m), Vec3::new(0.0, 0.0, 0.5)));
    assert!(close(
        project(layer.anchor_m + w * r),
        Vec3::new(0.0, 0.0, 0.0)
    ));
    assert!(close(
        project(layer.anchor_m - w * r),
        Vec3::new(0.0, 0.0, 1.0)
    ));
    assert!(close(
        project(layer.anchor_m + u * r),
        Vec3::new(1.0, 0.0, 0.5)
    ));
    assert!(close(
        project(layer.anchor_m - v * r),
        Vec3::new(0.0, -1.0, 0.5)
    ));
}

#[test]
fn the_fit_keeps_its_radius_under_camera_rotation() {
    let params = LightingParams::default();
    let mut states = [CascadeState::default(); 3];
    let mut radii = Vec::new();
    for frame in 0..60u64 {
        let angle = frame as f64 * 0.05;
        let inputs = inputs(POLE, DVec3::new(angle.cos(), -0.1, angle.sin()), frame);
        let plan = fit_cascades(&inputs, &params, &mut states);
        assert_eq!(plan.count, 3);
        radii.push(states.map(|s| s.front.radius_m));
    }
    assert!(radii.windows(2).all(|w| w[0] == w[1]), "{radii:?}");
    // The sphere of the distance sector: 0.76 of the split at this view, on the ladder above
    // 1.1 times that.
    let r0 = radii[0][0];
    assert!(
        r0 > 20.0 * 0.76 * 1.1 && r0 < 20.0 * 0.77 * 1.1 * RADIUS_STEP,
        "{r0}"
    );
    let r2 = radii[0][2];
    assert!(r2 > 1000.0 * 1.1 && r2 < 1000.0 * 1.1 * RADIUS_STEP, "{r2}");
}

/// Every layer's anchor moves by whole texels in u and v (and whole depth steps along w) as
/// the camera walks, and every rendered layer holds the view up to its split.
#[test]
fn the_fit_moves_anchors_by_whole_texels_under_translation() {
    walk_by_whole_texels(&LightingParams::default());
}

/// The same walk at both ends of `shadow_map_size` (rule 11): the texels are `2 r / size` and
/// the anchors still move by whole ones, the layers still hold the view.
#[test]
fn the_fit_holds_at_both_ends_of_the_map_size_range() {
    for size in [
        *LightingParams::SHADOW_MAP_SIZE_RANGE.start(),
        *LightingParams::SHADOW_MAP_SIZE_RANGE.end(),
    ] {
        let params = LightingParams {
            shadow_map_size: size,
            ..LightingParams::default()
        };
        let states = walk_by_whole_texels(&params);
        for state in states {
            let layer = state.front;
            assert!(
                (layer.texel_m * f64::from(size) - 2.0 * layer.radius_m).abs() < 1.0e-9,
                "{size}: {layer:?}"
            );
        }
    }
}

/// A camera walking 3,000 frames at 4 m/s across the light under `params`: asserts the anchors
/// move by whole texels and the layers hold the view; returns the final states.
fn walk_by_whole_texels(params: &LightingParams) -> [CascadeState; 3] {
    let params = *params;
    let mut states = [CascadeState::default(); 3];
    let forward = DVec3::new(0.8, -0.2, 0.3).normalize();
    let mut previous: [Option<LayerState>; 3] = [None; 3];
    let mut moves = [0; 3];
    for frame in 0..3000u64 {
        // 4 m/s at 60 frames per second along a line across the light.
        let camera = POLE + DVec3::new(0.0667, 0.0, 0.031) * frame as f64;
        let inputs = inputs(camera, forward, frame);
        let plan = fit_cascades(&inputs, &params, &mut states);
        for i in 0..3 {
            let rendered = plan.cascades[i].render;
            let layer = match rendered.map(|r| r.layer) {
                Some(CascadeLayer::Front) => states[i].front,
                Some(CascadeLayer::Back) => states[i].back.expect("a back layer"),
                None => continue,
            };
            if let Some(old) = previous[i]
                && old.radius_m == layer.radius_m
                && old.anchor_m != layer.anchor_m
            {
                moves[i] += 1;
                let [u, v, w] = layer.basis;
                let d = layer.anchor_m - old.anchor_m;
                for (axis, step) in [
                    (u, layer.texel_m),
                    (v, layer.texel_m),
                    (w, 2.0 * layer.radius_m / 65_535.0),
                ] {
                    let steps = d.dot(axis) / step;
                    assert!(
                        (steps - steps.round()).abs() < 1.0e-6,
                        "cascade {i} frame {frame}: {steps} steps"
                    );
                }
            }
            previous[i] = Some(layer);
            // The view up to the split lies in the sphere: sample the frustum's corner rays.
            let split = plan.cascades[i].split_far_m;
            let up = DVec3::Y;
            let right = forward.cross(up).normalize();
            let cam_up = right.cross(forward);
            let ty = inputs.tan_half_fov_y;
            let tx = ty * inputs.aspect;
            for (sx, sy) in [
                (-1.0, -1.0),
                (1.0, -1.0),
                (-1.0, 1.0),
                (1.0, 1.0),
                (0.0, 0.0),
            ] {
                let ray = (forward + right * (sx * tx) + cam_up * (sy * ty)).normalize();
                for t in [0.0, 0.5, 1.0] {
                    let p = camera + ray * (split * t);
                    let d = (p - layer.anchor_m).length();
                    assert!(
                        d <= layer.radius_m * (1.0 + 1.0e-9),
                        "cascade {i} frame {frame}: {d} > {}",
                        layer.radius_m
                    );
                }
            }
        }
    }
    assert!(
        moves.iter().all(|&m| m > 0),
        "every anchor moved: {moves:?}"
    );
    states
}

#[test]
fn the_schedule_renders_cascade_0_every_frame_1_every_second_and_2_in_eight_parts() {
    let params = LightingParams::default();
    let mut states = [CascadeState::default(); 3];
    let mut renders: Vec<[Option<PlannedRender>; 3]> = Vec::new();
    let mut fronts = Vec::new();
    for frame in 0..33u64 {
        let plan = fit_cascades(&inputs(POLE, DVec3::X, frame), &params, &mut states);
        renders.push([0, 1, 2].map(|i| plan.cascades[i].render));
        fronts.push(states[2].front.rendered_frame);
    }
    let all_front = Some(PlannedRender {
        layer: CascadeLayer::Front,
        part: SlotPart::All,
    });
    assert_eq!(
        renders[0], [all_front; 3],
        "the first frame renders every layer whole"
    );
    for (frame, r) in renders.iter().enumerate().skip(1) {
        assert_eq!(r[0], all_front);
        let every_second = if frame % 2 == 0 { all_front } else { None };
        assert_eq!(r[1], every_second, "frame {frame}");
        assert_eq!(
            r[2],
            Some(PlannedRender {
                layer: CascadeLayer::Back,
                part: SlotPart::Slots {
                    of: FAR_PARTS,
                    index: (frame as u32 - 1) % FAR_PARTS,
                },
            }),
            "frame {frame}"
        );
    }
    // The far front is replaced when the eighth part is in, at frames 8, 16, 24 and 32.
    assert_eq!(fronts[7], Some(0));
    assert_eq!(fronts[8], Some(8));
    assert_eq!(fronts[15], Some(8));
    assert_eq!(fronts[16], Some(16));
}

#[test]
fn splits_rise_with_the_height_and_the_cap_drops_cascades() {
    let params = LightingParams::default();
    let (splits, count) = cascade_splits(&params, 1.7);
    assert_eq!((count, &splits[..3]), (3, &[20.0, 150.0, 1000.0][..]));
    let (splits, count) = cascade_splits(&params, 100.0);
    assert_eq!((count, &splits[..3]), (3, &[150.0, 800.0, 4000.0][..]));
    let (splits, count) = cascade_splits(&params, 3000.0);
    assert_eq!((count, &splits[..2]), (2, &[4500.0, 8000.0][..]));
    let four = LightingParams {
        shadow_cascades: 4,
        ..params
    };
    let (splits, count) = cascade_splits(&four, 1.7);
    assert_eq!(count, 4);
    assert_eq!(splits[3], 8000.0);
    assert_eq!(far_cascade(&params), Some(2));
    assert_eq!(
        far_cascade(&LightingParams {
            shadow_cascades: 1,
            ..params
        }),
        None
    );
}

#[test]
fn shadows_fade_out_between_the_fade_heights() {
    let params = LightingParams::default();
    assert_eq!(shadow_fade(&params, 0.0), 1.0);
    assert_eq!(shadow_fade(&params, 3000.0), 1.0);
    assert!((shadow_fade(&params, 4500.0) - 0.5).abs() < 1.0e-12);
    assert_eq!(shadow_fade(&params, 6000.0), 0.0);
    let mut states = [CascadeState::default(); 3];
    let mut high = inputs(POLE, DVec3::X, 0);
    high.height_above_ground_m = 7000.0;
    assert_eq!(fit_cascades(&high, &params, &mut states), CascadePlan::NONE);
    assert_eq!(states, [CascadeState::default(); 3], "states untouched");
    let none = LightingParams {
        shadow_cascades: 0,
        ..params
    };
    assert_eq!(
        fit_cascades(&inputs(POLE, DVec3::X, 0), &none, &mut states).count,
        0
    );
}

/// The light basis turns with the light, never flipping, and the anchor stays put for a still
/// camera, so the turn pivots at the cascade.
#[test]
fn the_light_basis_turns_smoothly_about_a_still_anchor() {
    let params = LightingParams::default();
    let mut states = [CascadeState::default(); 3];
    let mut last_u: Option<DVec3> = None;
    let mut anchor = None;
    // A full day in 3,600 frames, ten times the default rate, through the zenith.
    for frame in 0..3600u64 {
        let angle = frame as f64 / 3600.0 * std::f64::consts::TAU;
        let mut inputs = inputs(POLE, DVec3::X, frame);
        inputs.light_direction = DVec3::new(angle.cos(), angle.sin(), 0.2).normalize();
        fit_cascades(&inputs, &params, &mut states);
        let [u, v, w] = states[0].front.basis;
        assert!((u.cross(v) - w).length() < 1.0e-9);
        if let Some(last) = last_u {
            assert!(u.dot(last) > 0.999, "frame {frame}: u jumped");
        }
        last_u = Some(u);
        if let Some(a) = anchor {
            assert_eq!(
                states[0].front.anchor_m, a,
                "a still camera keeps its anchor"
            );
        }
        anchor = Some(states[0].front.anchor_m);
    }
}

/// A cascade dropped by the cap (a climb to 2 km merges the last two splits) is forgotten and
/// renders whole into its front the first frame it is back, never read from its old anchor.
#[test]
fn a_cascade_back_in_use_renders_whole_first() {
    let params = LightingParams::default();
    let mut states = [CascadeState::default(); 3];
    let mut frame = 0;
    let mut step = |height_m: f64, states: &mut [CascadeState; 3]| {
        let mut inputs = inputs(POLE, DVec3::X, frame);
        inputs.height_above_ground_m = height_m;
        frame += 1;
        fit_cascades(&inputs, &params, states)
    };
    for _ in 0..20 {
        step(1.7, &mut states);
    }
    assert!(states[2].front.rendered_frame.is_some());
    for _ in 0..5 {
        assert_eq!(step(2000.0, &mut states).count, 2);
    }
    assert_eq!(
        states[2],
        CascadeState::default(),
        "forgotten while out of use"
    );
    let back = step(1.7, &mut states);
    assert_eq!(
        back.cascades[2].render,
        Some(PlannedRender {
            layer: CascadeLayer::Front,
            part: SlotPart::All,
        })
    );
}

/// A switch of the shadow light from the sun to the moon with no frame between them, as heavy
/// time warp can carry it past the frames without a shadow light, forgets every cascade: each
/// renders whole into its front that frame in the moon's basis, and the far cascade's back fill
/// restarts. A light turning a degree a frame never leaves a front or back layer more than
/// `MAX_LIGHT_TURN_RAD` from it, so the far cascade's lag is bounded; at the default sun rate no
/// layer is ever forgotten.
#[test]
fn a_light_switch_or_a_fast_turn_forgets_the_layers_of_the_old_light() {
    let params = LightingParams::default();
    let min_cos = MAX_LIGHT_TURN_RAD.cos();
    let mut states = [CascadeState::default(); 3];
    let sun = DVec3::new(0.3, 0.8, 0.5).normalize();
    let mut frame = 0;
    let mut fit = |light: DVec3, states: &mut [CascadeState; 3]| {
        let mut inputs = inputs(POLE, DVec3::X, frame);
        inputs.light_direction = light;
        frame += 1;
        fit_cascades(&inputs, &params, states)
    };
    for _ in 0..20 {
        fit(sun, &mut states);
    }
    assert!(
        states[2].back.is_some(),
        "the far cascade is filling its back layer"
    );
    let moon = DVec3::new(-0.6, 0.5, 0.6).normalize();
    let plan = fit(moon, &mut states);
    for (i, state) in states.iter().enumerate() {
        assert_eq!(
            plan.cascades[i].render,
            Some(PlannedRender {
                layer: CascadeLayer::Front,
                part: SlotPart::All,
            }),
            "cascade {i} renders whole"
        );
        assert!(
            (state.front.basis[2] - moon).length() < 1.0e-12,
            "cascade {i}"
        );
        assert!(state.back.is_none(), "cascade {i}");
    }

    // A degree a frame: every layer stays within the bound, and the far cascade renders whole
    // whenever its front falls behind.
    let mut whole_far = 0;
    for k in 0..360 {
        let angle = f64::from(k).to_radians();
        let light = DVec3::new(angle.cos(), 0.6, angle.sin()).normalize();
        let plan = fit(light, &mut states);
        whole_far += usize::from(
            plan.cascades[2]
                .render
                .is_some_and(|r| r.part == SlotPart::All),
        );
        for (i, state) in states.iter().enumerate() {
            assert!(
                state.front.basis[2].dot(light) >= min_cos - 1.0e-12,
                "frame {k} cascade {i}"
            );
            if let Some(back) = state.back {
                assert!(
                    back.basis[2].dot(light) >= min_cos - 1.0e-12,
                    "frame {k} back {i}"
                );
            }
        }
    }
    assert!(
        whole_far > 100,
        "the far cascade re-renders whole: {whole_far}"
    );

    // At ten times the default sun rate no layer is forgotten: the far cascade fills in parts.
    let mut states = [CascadeState::default(); 3];
    let mut parts = 0;
    for k in 0..600u64 {
        let angle = k as f64 * std::f64::consts::TAU / (360.0 * 60.0);
        let light = DVec3::new(angle.cos(), angle.sin(), 0.2).normalize();
        let plan = fit(light, &mut states);
        if k > 0 {
            parts += usize::from(
                plan.cascades[2]
                    .render
                    .is_some_and(|r| r.layer == CascadeLayer::Back),
            );
        }
    }
    assert_eq!(parts, 599, "the far cascade keeps filling its back layer");
}
