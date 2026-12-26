use glam::Vec3;
use vx_core::flora::{MODEL_ORIGIN_XZ, MODEL_ORIGIN_Y};
use vx_core::{Budgets, InstanceFields, ModelVertex, PackedInstance};

use super::*;
use crate::atmosphere::tests::{frame_input, headless_device};
use crate::terrain::tests::{cut, run_kernel};
use crate::{FramePasses, TerrainPoolConfig};

/// A box of `w` by `h` by `w` model voxels on the base centre, wound as the flora mesher winds
/// its faces (counter clockwise seen from outside), in one colour.
fn box_lod(w: u32, h: u32, rgb: [u8; 3]) -> VegetationLod {
    let lo = [
        MODEL_ORIGIN_XZ - w / 2,
        MODEL_ORIGIN_Y,
        MODEL_ORIGIN_XZ - w / 2,
    ];
    let hi = [lo[0] + w, lo[1] + h, lo[2] + w];
    let mut lod = VegetationLod::default();
    for axis in 0..3usize {
        let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
        for positive in [true, false] {
            let face = (2 * axis + usize::from(!positive)) as u8;
            let corner = |db: bool, dc: bool| {
                let mut p = [0u32; 3];
                p[axis] = if positive { hi[axis] } else { lo[axis] };
                p[b] = if db { hi[b] } else { lo[b] };
                p[c] = if dc { hi[c] } else { lo[c] };
                ModelVertex::new(p, face, rgb, 1)
            };
            let quad = if positive {
                [
                    corner(false, false),
                    corner(true, false),
                    corner(true, true),
                    corner(false, true),
                ]
            } else {
                [
                    corner(false, false),
                    corner(false, true),
                    corner(true, true),
                    corner(true, false),
                ]
            };
            let first = lod.vertices.len() as u32;
            lod.vertices.extend_from_slice(&quad);
            lod.indices.extend_from_slice(&[
                first,
                first + 1,
                first + 2,
                first,
                first + 2,
                first + 3,
            ]);
        }
    }
    lod
}

fn read_rgba8(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture) -> Vec<u8> {
    let (w, h) = (texture.width(), texture.height());
    let bytes_per_row =
        (w * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("albedo readback"),
        size: u64::from(bytes_per_row * h),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(h),
            },
        },
        texture.size(),
    );
    queue.submit([encoder.finish()]);
    buffer.map_async(wgpu::MapMode::Read, .., |r| r.expect("map"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    let data = buffer.get_mapped_range(..).expect("mapped");
    data.chunks_exact(bytes_per_row as usize)
        .flat_map(|row| row[..(w * 4) as usize].to_vec())
        .collect()
}

/// Pixels of the G-buffer albedo the red box wrote.
fn red_pixels(passes: &mut FramePasses, device: &wgpu::Device, queue: &wgpu::Queue) -> usize {
    red_pixels_with(passes, device, queue, &[])
}

/// [`red_pixels`] in a frame with `ships`.
fn red_pixels_with(
    passes: &mut FramePasses,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    ships: &[crate::ShipDraw],
) -> usize {
    let (width, height) = (320, 180);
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
    let view = display.create_view(&Default::default());
    let frame = crate::FrameInput {
        ships,
        panel: None,
        egui: None,
        ..frame_input(
            10_000.0,
            30.0,
            Vec3::new(0.3, 0.8, 0.5),
            Vec3::new(0.0, 0.0, -1.0),
            width,
            height,
        )
    };
    for _ in 0..2 {
        passes.timer.begin_frame(device);
        let mut encoder = device.create_command_encoder(&Default::default());
        passes.encode(device, queue, &mut encoder, &frame, &view);
        passes.timer.end_frame(&mut encoder);
        queue.submit([encoder.finish()]);
        passes.vegetation.after_submit();
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
    }
    let albedo = read_rgba8(device, queue, passes.targets.albedo.texture());
    albedo
        .chunks_exact(4)
        .filter(|p| p[0] > 150 && p[1] < 60 && p[2] < 60)
        .count()
}

#[test]
fn an_instance_writes_the_gbuffer_and_a_hidden_or_disabled_one_does_not() {
    let Some((device, queue)) = headless_device(wgpu::Features::empty()) else {
        eprintln!("no GPU adapter available, skipping the vegetation G-buffer test");
        return;
    };
    let pools = TerrainPoolConfig {
        vertex_bytes: 1 << 16,
        index_bytes: 1 << 16,
    };
    let mut passes = FramePasses::new(
        &device,
        &queue,
        (320, 180),
        pools,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    );
    // A 2 m wide, 4 m tall red box (half metre voxels) and a coarser level of it.
    let model = VegetationModel {
        lods: vec![box_lod(4, 8, [230, 20, 20]), box_lod(4, 8, [230, 20, 20])],
        voxel_m: 0.5,
        height_m: 4.0,
        radius_m: 1.0,
        layer: 0,
        lod_scale: 1.0,
    };
    let prepared = PreparedVegetationModels::new(&[model]).expect("models");
    passes.vegetation.set_models(&device, &queue, &prepared);
    let instance = PackedInstance::new(InstanceFields {
        position: [0, 0, 0],
        model: 0,
        yaw: 0,
        scale: 64,
        ..Default::default()
    });
    let placement = InstancePlacement {
        offset_m: Vec3::new(0.0, -8.0, -40.0),
        unit_m: 1.0 / 2048.0,
        visible: true,
    };
    let handle = passes
        .vegetation
        .upload(&queue, &[instance], placement)
        .expect("upload");
    let drawn = red_pixels(&mut passes, &device, &queue);
    assert!(drawn > 20, "the instance wrote {drawn} albedo pixels");

    passes.vegetation.set_placement(
        handle,
        InstancePlacement {
            visible: false,
            ..placement
        },
    );
    assert_eq!(
        red_pixels(&mut passes, &device, &queue),
        0,
        "a hidden batch drew"
    );

    passes.vegetation.set_placement(handle, placement);

    // A ship's box (D91), turned with it, clears the plant whose foot is inside and no other. The
    // decision is shared by every view of the cull, so the shadow lists follow it.
    let foot = placement.offset_m;
    let turn = glam::Quat::from_rotation_y(0.6);
    let ship = |centre: Vec3, half: Vec3| crate::ShipDraw {
        mesh: crate::ShipHandle(0),
        offset_m: foot - turn * Vec3::new(5.0, 0.0, 2.0),
        rotation: turn,
        pieces: Vec::new(),
        rooms: 0,
        lamps: 0.0,
        lamp_scale: 0.0,
        clear_of_plants: [(Vec3::ZERO, Vec3::ZERO), (centre, half)],
    };
    let at_foot = Vec3::new(5.0, 0.0, 2.0);
    let half = Vec3::new(3.0, 1.0, 0.5);
    let mut with = |centre, half| {
        red_pixels_with(&mut passes, &device, &queue, &[ship(centre, half)])
    };
    assert_eq!(with(at_foot, half), 0, "a plant stands in the ship");
    assert_eq!(with(at_foot + Vec3::X * 2.9, half), 0);
    assert_eq!(with(at_foot + Vec3::X * 3.1, half), drawn);
    assert_eq!(with(at_foot + Vec3::Z * 0.6, half), drawn);
    assert_eq!(with(at_foot + Vec3::Y * 1.1, half), drawn);
    assert_eq!(with(at_foot, Vec3::ZERO), drawn, "a box without a size");

    // A level change crossfade (M4.8 S): a layer both levels scatter draws whole from the
    // incoming batch alone; one only this level scatters grows in and shrinks away.
    let at = |passes: &mut FramePasses, fade, layers, tick| {
        passes.vegetation.set_fade(handle, fade, layers);
        passes.terrain.set_fade_clock(tick);
        red_pixels(passes, &device, &queue)
    };
    use crate::ChunkFade::{In, None as Whole, Out};
    assert_eq!(at(&mut passes, In(10), 0, 10), drawn);
    assert_eq!(at(&mut passes, Out(10), 0, 10), 0);
    let trees = 1 << 0;
    assert_eq!(at(&mut passes, In(10), trees, 10), 0);
    let half = at(&mut passes, In(10), trees, 74);
    assert!(half > 0 && half < drawn, "{half} of {drawn} half way in");
    assert_eq!(at(&mut passes, Out(10), trees, 74), half);
    assert_eq!(at(&mut passes, In(10), trees, 138), drawn);
    assert_eq!(at(&mut passes, Out(10), trees, 10), drawn);
    assert_eq!(at(&mut passes, Out(10), trees, 138), 0);
    // A placement change (a rebase) keeps the crossfade.
    passes.vegetation.set_placement(
        handle,
        InstancePlacement {
            visible: false,
            ..placement
        },
    );
    passes.vegetation.set_placement(handle, placement);
    passes.terrain.set_fade_clock(10);
    assert_eq!(red_pixels(&mut passes, &device, &queue), drawn);
    assert_eq!(at(&mut passes, Whole, 0, 138), drawn);

    passes.vegetation.set_enabled(false);
    assert_eq!(
        red_pixels(&mut passes, &device, &queue),
        0,
        "disabled vegetation drew"
    );
    passes.vegetation.set_enabled(true);
    // Beyond the tree range the instance is culled.
    passes.vegetation.set_params(&VegetationParams {
        range_m: [30.0, 15.0, 4.5, 1.2],
        ..VegetationParams::default()
    });
    assert_eq!(
        red_pixels(&mut passes, &device, &queue),
        0,
        "an instance beyond the range drew"
    );
    passes.vegetation.set_params(&VegetationParams::default());
    passes.vegetation.free(handle);
    assert_eq!(
        red_pixels(&mut passes, &device, &queue),
        0,
        "a freed batch drew"
    );

    let memory = passes.gpu_memory();
    assert!(memory.vegetation_bytes > 0);
    // The bound the budget test holds to counts the buffers the pass made.
    assert_eq!(
        memory.vegetation_bytes,
        fixed_bytes(INITIAL_BATCHES) + prepared.uploaded_bytes() + prepared.atlas_bytes()
    );
    assert!(memory.vegetation_bytes <= vegetation_bytes_at_most(&prepared));
    assert!(
        memory.vegetation_bytes <= Budgets::GPU_VEGETATION_BYTES,
        "{} bytes over the vegetation budget",
        memory.vegetation_bytes
    );
}

#[test]
fn the_pool_refuses_a_batch_it_cannot_hold_without_side_effects() {
    let Some((device, queue)) = headless_device(wgpu::Features::empty()) else {
        return;
    };
    let mut pass = VegetationPass::new(&device, true);
    let placement = InstancePlacement {
        offset_m: Vec3::ZERO,
        unit_m: 1.0 / 2048.0,
        visible: true,
    };
    assert!(matches!(
        pass.upload(&queue, &[], placement),
        Err(PoolError::EmptyMesh)
    ));
    let too_many = vec![PackedInstance::default(); INSTANCE_POOL_INSTANCES + 1];
    assert!(matches!(
        pass.upload(&queue, &too_many, placement),
        Err(PoolError::InstancePoolFull { .. })
    ));
    assert_eq!(pass.stats().instances, 0);
    let h = pass
        .upload(&queue, &[PackedInstance::default(); 3], placement)
        .expect("upload");
    assert_eq!((pass.stats().batches, pass.stats().instances), (1, 3));
    pass.free(h);
    assert_eq!((pass.stats().batches, pass.stats().instances), (0, 0));
}

#[test]
fn the_models_pack_their_levels_as_draws() {
    let a = VegetationModel {
        lods: vec![box_lod(2, 2, [1, 2, 3]); 3],
        voxel_m: 0.25,
        height_m: 0.5,
        radius_m: 0.25,
        layer: 3,
        lod_scale: 0.5,
    };
    let p = PreparedVegetationModels::new(&[a.clone(), a]).expect("models");
    assert_eq!(p.draws.len(), 6);
    assert_eq!(p.models[1].first_draw, 3);
    assert_eq!(p.draws[4].base_vertex, 4 * 24);
    assert_eq!(p.draws[4].first_index, 4 * 36);
    assert!(p.draw_layers.iter().all(|&l| l == GROUND_LAYER));
    assert!(
        PreparedVegetationModels::new(&[VegetationModel {
            lods: Vec::new(),
            voxel_m: 1.0,
            height_m: 1.0,
            radius_m: 1.0,
            layer: 0,
            lod_scale: 1.0,
        }])
        .is_err()
    );
}

#[test]
fn the_built_in_shaders_build_every_pipeline() {
    let Some((device, _queue)) = headless_device(wgpu::Features::DEPTH_CLIP_CONTROL) else {
        return;
    };
    let shadow = crate::shadow::ShadowPass::new(&device);
    let pass = VegetationPass::new(&device, shadow.unclipped());
    build_cull(&device, &pass.cull_layout, VEGETATION_CULL_WGSL).expect("the cull pipelines");
    build_draw(
        &device,
        &pass.draw_layout,
        &pass.draw_view_layout,
        shadow.pass_layout(),
        VEGETATION_WGSL,
        shadow.unclipped(),
    )
    .expect("the draw pipelines");
    impostor::build_draw(
        &device,
        &pass.impostors.draw_layout,
        &pass.impostors.view_layout,
        shadow.pass_layout(),
        IMPOSTOR_WGSL,
        shadow.unclipped(),
    )
    .expect("the impostor pipelines");
}

/// A tree model (layer 0) of a red box, for the impostor tests.
fn red_tree() -> VegetationModel {
    VegetationModel {
        lods: vec![box_lod(4, 8, [230, 20, 20]), box_lod(4, 8, [230, 20, 20])],
        voxel_m: 0.5,
        height_m: 4.0,
        radius_m: 1.0,
        layer: 0,
        lod_scale: 1.0,
    }
}

/// A model about to change its level shares its pixels with the next level: none is left out, and
/// the share grows across the band, so no plant changes its shape in one frame.
#[test]
fn a_model_changes_its_level_through_a_dithered_band() {
    let Some((device, queue)) = headless_device(wgpu::Features::empty()) else {
        eprintln!("no GPU adapter available, skipping the level band test");
        return;
    };
    let pools = TerrainPoolConfig {
        vertex_bytes: 1 << 16,
        index_bytes: 1 << 16,
    };
    let mut passes = FramePasses::new(
        &device,
        &queue,
        (320, 180),
        pools,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    );
    let offset_m = Vec3::new(0.0, -8.0, -40.0);
    let instance = PackedInstance::new(InstanceFields {
        position: [0, 0, 0],
        model: 0,
        yaw: 0,
        scale: 64,
        ..Default::default()
    });
    let (red, green) = ([230, 20, 20], [20, 230, 20]);
    // Red pixels with the change `steps` levels ahead of the plant.
    let mut drawn = |lods: [VegetationLod; 2], steps: f32| {
        let model = VegetationModel {
            lods: lods.to_vec(),
            ..red_tree()
        };
        let prepared = PreparedVegetationModels::new(&[model]).expect("models");
        passes.vegetation.set_models(&device, &queue, &prepared);
        passes.vegetation.set_params(&VegetationParams {
            lod_m: offset_m.length() * steps.exp2(),
            sway: 0.0,
            ..VegetationParams::default()
        });
        let placement = InstancePlacement {
            offset_m,
            unit_m: 1.0 / 2048.0,
            visible: true,
        };
        let handle = passes
            .vegetation
            .upload(&queue, &[instance], placement)
            .expect("upload");
        let pixels = red_pixels(&mut passes, &device, &queue);
        passes.vegetation.free(handle);
        pixels
    };
    let to = |next| [box_lod(4, 8, red), box_lod(4, 8, next)];
    let whole = drawn(to(red), 1.0);
    assert!(whole > 20, "the model wrote {whole} pixels");
    let shares = [0.9, 0.7, 0.5, 0.3, 0.1].map(|s| {
        let steps = s * LOD_BAND;
        assert_eq!(
            drawn(to(red), steps),
            whole,
            "a hole {steps} before the change"
        );
        drawn(to(green), steps)
    });
    assert_eq!(drawn(to(green), 1.1 * LOD_BAND), whole);
    assert_eq!(drawn(to(green), -0.01), 0);
    assert!(
        shares[0] < whole && shares[4] > 0 && shares.windows(2).all(|w| w[1] < w[0]),
        "{shares:?} of {whole}"
    );
    // The next level draws its own share alone: a larger one hides none of the pixels left to
    // the level before it.
    let mut larger = |steps| drawn([box_lod(4, 8, green), box_lod(8, 12, red)], steps);
    let all = larger(-0.01);
    let half = larger(0.5 * LOD_BAND);
    assert!(
        half > all / 4 && half < 3 * all / 4,
        "{half} of {all} half way through the band"
    );
}

#[test]
fn a_far_tree_draws_as_its_baked_impostor_and_a_near_one_as_its_model() {
    let Some((device, queue)) = headless_device(wgpu::Features::empty()) else {
        eprintln!("no GPU adapter available, skipping the impostor test");
        return;
    };
    let pools = TerrainPoolConfig {
        vertex_bytes: 1 << 16,
        index_bytes: 1 << 16,
    };
    let mut passes = FramePasses::new(
        &device,
        &queue,
        (320, 180),
        pools,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    );
    let prepared = PreparedVegetationModels::new(&[red_tree()]).expect("models");
    assert_eq!(prepared.impostor_models(), 1);
    passes.vegetation.set_models(&device, &queue, &prepared);
    let models = passes.vegetation.models.as_ref().expect("uploaded models");
    let source = impostor::BakeSource {
        vertices: &models.vertices,
        indices: &models.indices,
        models: &models.models,
        layers: &prepared.impostor_layers,
    };
    let baked = impostor::bake(&device, &queue, IMPOSTOR_BAKE_WGSL, &source).expect("the bake");
    assert!(baked.is_some(), "the bake made no atlas");
    assert!(passes.vegetation.impostors.atlas.is_some());
    passes.vegetation.set_params(&VegetationParams {
        impostors: true,
        impostor_from_m: 10.0,
        impostor_to_m: 14.0,
        ..VegetationParams::default()
    });
    let instance = PackedInstance::new(InstanceFields {
        position: [0, 0, 0],
        model: 0,
        yaw: 0,
        scale: 64,
        ..Default::default()
    });
    // 40 m away: past the crossfade band, so only the impostor can draw it.
    let placement = InstancePlacement {
        offset_m: Vec3::new(0.0, -8.0, -40.0),
        unit_m: 1.0 / 2048.0,
        visible: true,
    };
    let handle = passes
        .vegetation
        .upload(&queue, &[instance], placement)
        .expect("upload");
    let far = red_pixels(&mut passes, &device, &queue);
    assert!(far > 20, "the impostor wrote {far} albedo pixels");
    // With the band beyond it, the model draws it; both cover about the same pixels.
    passes.vegetation.set_params(&VegetationParams {
        impostors: true,
        impostor_from_m: 100.0,
        impostor_to_m: 140.0,
        ..VegetationParams::default()
    });
    let near = red_pixels(&mut passes, &device, &queue);
    assert!(near > 20, "the model wrote {near} albedo pixels");
    let ratio = far as f64 / near as f64;
    assert!(
        (0.6..1.5).contains(&ratio),
        "impostor {far} and model {near} pixels differ"
    );
    passes.vegetation.free(handle);
    let memory = passes.gpu_memory();
    assert!(memory.vegetation_bytes <= vegetation_bytes_at_most(&prepared));
}

/// The shadow caster of an impostor stands behind its crown as the light sees it, yet no corner of
/// it under the tree's foot, where the ground would cut the tree's shadow short.
#[test]
fn an_impostors_shadow_caster_stays_over_the_ground() {
    let Some((device, queue)) = headless_device(wgpu::Features::empty()) else {
        eprintln!("no GPU adapter available, skipping the shadow caster test");
        return;
    };
    let kernel = r#"
@group(0) @binding(0) var<storage, read> cases: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> results: array<vec2<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < arrayLength(&cases) {
        let c = cases[id.x];
        results[id.x] = vec2<f32>(caster_push(c.x, c.y, c.z), 0.0);
    }
}
"#;
    let source = [
        cut(IMPOSTOR_WGSL, "fn caster_push", "// The quad corner"),
        kernel,
    ]
    .join("\n");
    let cases: Vec<[f32; 4]> = (0..400u16)
        .map(|i| {
            let (h, s) = (f32::from(i % 20), f32::from(i / 20));
            [0.5 * h, 4.0, 0.05 + 0.95 * s / 19.0, 0.0]
        })
        .collect();
    for (c, got) in cases
        .iter()
        .zip(run_kernel(&device, &queue, &source, &cases))
    {
        let [height, behind, sin_up, _] = *c;
        let push = got[0];
        assert!((0.0..=behind).contains(&push), "{c:?}: {push}");
        assert!(height - push * sin_up >= -1.0e-3, "{c:?}: {push} is sunk");
        // A corner goes as far behind the crown as the ground lets it.
        assert!(
            push == behind || height - push * sin_up < 1.0e-3,
            "{c:?}: {push} falls short"
        );
    }
}
