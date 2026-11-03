//! The sky SH pass (D39) and the twilight LUT pair (D43) on the GPU: the projection of a known
//! sky, and the lookups of the lighting module against the expressions they replace.

use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use vx_core::AtmosphereParams;

use super::tests::{frame_input, headless_device, read_lut, run_luts};
use super::*;
use crate::MoonLight;

/// The nine real SH basis functions at unit `d`, as `sh_basis` in atmosphere.wgsl.
fn sh_basis(d: Vec3) -> [f32; 9] {
    [
        0.282095,
        0.488603 * d.y,
        0.488603 * d.z,
        0.488603 * d.x,
        1.092548 * d.x * d.y,
        1.092548 * d.y * d.z,
        0.315392 * (3.0 * d.z * d.z - 1.0),
        1.092548 * d.x * d.z,
        0.546274 * (d.x * d.x - d.y * d.y),
    ]
}

/// The irradiance on a surface facing `n` from SH coefficients, as `sh_irradiance`.
fn sh_irradiance(c: &SkySh, n: Vec3) -> Vec3 {
    let y = sh_basis(n);
    (0..9).fold(Vec3::ZERO, |e, k| {
        e + Vec3::from_slice(&c.coefficients[k][..3]) * y[k]
    })
}

/// Directions spread over the sphere (a Fibonacci lattice).
fn sphere_directions(count: usize) -> Vec<Vec3> {
    let golden = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
    (0..count)
        .map(|i| {
            let z = 1.0 - 2.0 * (i as f32 + 0.5) / count as f32;
            let r = (1.0 - z * z).sqrt();
            let phi = golden * i as f32;
            Vec3::new(r * phi.cos(), r * phi.sin(), z)
        })
        .collect()
}

fn read_buffer<T: Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    source: &wgpu::Buffer,
) -> Vec<T> {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: source.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(source, 0, &buffer, 0, source.size());
    queue.submit([encoder.finish()]);
    buffer.map_async(wgpu::MapMode::Read, .., |r| r.expect("map"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    bytemuck::pod_collect_to_vec(&buffer.get_mapped_range(..).expect("mapped"))
}

fn read_sky_sh(device: &wgpu::Device, queue: &wgpu::Queue, pass: &AtmospherePass) -> SkySh {
    read_buffer::<SkySh>(device, queue, &pass.sky_sh)[0]
}

/// Fills the sun's sky view LUT with one radiance (exact in f16) and projects it again.
fn project_constant_sky(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pass: &mut AtmospherePass,
    frame: &FrameInput,
    rgb_f16: [u16; 3],
) {
    let [w, h] = SKY_VIEW_SIZE;
    let texel: [u16; 4] = [rgb_f16[0], rgb_f16[1], rgb_f16[2], 0x3c00];
    let texels: Vec<[u16; 4]> = vec![texel; (w * h) as usize];
    queue.write_texture(
        pass.luts.sky_view.view.texture().as_image_copy(),
        bytemuck::cast_slice(&texels),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w * 8),
            rows_per_image: Some(h),
        },
        pass.luts.sky_view.view.texture().size(),
    );
    pass.prepare_frame(queue, frame, 64, 64);
    let mut timer = GpuTimer::new(device, queue);
    let mut encoder = device.create_command_encoder(&Default::default());
    pass.encode_sky_sh(&mut encoder, &mut timer);
    queue.submit([encoder.finish()]);
}

/// The test of the work order: a constant sky projects to an irradiance the same for every
/// normal (`sh(n) / sh(up)` is 1 within 1 %), pi times its radiance, from a camera on the ground
/// (all nine coefficients in play) and under a low sun (a frame tilted away from the axes).
#[test]
fn the_sky_sh_of_a_constant_sky_is_flat() {
    let Some((device, queue)) = headless_device(wgpu::Features::empty()) else {
        eprintln!("no GPU adapter available, skipping the_sky_sh_of_a_constant_sky_is_flat");
        return;
    };
    let radius_m = 600_000.0_f32;
    let mut pass = AtmospherePass::new(&device, &queue);
    pass.set_params(&AtmosphereParams::default(), f64::from(radius_m));
    let directions = sphere_directions(400);
    for sun in [Vec3::new(0.4, 0.9, 0.2), Vec3::new(0.7, 0.05, -0.7)] {
        let frame = frame_input(radius_m, 2.0, sun, Vec3::X, 64, 64);
        run_luts(&device, &queue, &mut pass, &frame);
        // Radiance (1, 0.5, 0.25) in f16.
        project_constant_sky(&device, &queue, &mut pass, &frame, [0x3c00, 0x3800, 0x3400]);
        let sh = read_sky_sh(&device, &queue, &pass);
        let up = (-frame.planet.centre_m).normalize();
        let e_up = sh_irradiance(&sh, up);
        let expected = Vec3::new(1.0, 0.5, 0.25) * std::f32::consts::PI;
        assert!(
            ((e_up / expected) - Vec3::ONE).abs().max_element() < 0.01,
            "pi times the radiance: {e_up} vs {expected}"
        );
        let worst = directions
            .iter()
            .map(|n| {
                ((sh_irradiance(&sh, *n) / e_up) - Vec3::ONE)
                    .abs()
                    .max_element()
            })
            .fold(0.0_f32, f32::max);
        eprintln!("constant sky, sun {sun}: E(up) {e_up}, worst |sh(n) / sh(up) - 1| {worst:.5}");
        assert!(worst < 0.01, "sh(n) / sh(up) is 1 within 1 %: {worst}");
    }
}

/// A real daytime sky: more irradiance from above than from below, about the sky irradiance
/// LUT's value on a horizontal surface (the two integrate the same sky differently), and from
/// orbit only the band 0 term, so the shape is flat.
#[test]
fn the_sky_sh_of_a_day_sky_is_brighter_from_above() {
    let Some((device, queue)) = headless_device(wgpu::Features::empty()) else {
        eprintln!(
            "no GPU adapter available, skipping the_sky_sh_of_a_day_sky_is_brighter_from_above"
        );
        return;
    };
    let radius_m = 600_000.0_f32;
    let mut pass = AtmospherePass::new(&device, &queue);
    pass.set_params(&AtmosphereParams::default(), f64::from(radius_m));
    let sun = Vec3::new(0.0, 1.0, 0.0);
    let frame = frame_input(radius_m, 2.0, sun, Vec3::X, 64, 64);
    run_luts(&device, &queue, &mut pass, &frame);
    let sh = read_sky_sh(&device, &queue, &pass);
    let up = Vec3::Y;
    let (e_up, e_side, e_down) = (
        sh_irradiance(&sh, up),
        sh_irradiance(&sh, Vec3::X),
        sh_irradiance(&sh, -up),
    );
    // The irradiance LUT at the ground with the sun at the zenith: its last column, first row.
    let irradiance = read_lut(&device, &queue, &pass.luts.irradiance.view);
    let lut = Vec3::from_slice(&irradiance[MULTI_SCATTERING_SIZE as usize - 1][..3]);
    eprintln!("noon sky SH: up {e_up}, side {e_side}, down {e_down}; irradiance LUT {lut}");
    assert!(e_up.z > e_side.z && e_side.z > e_down.z && e_down.z >= 0.0);
    assert!(e_up.z > e_up.x, "the sky is blue");
    // The two integrate the same sky differently and disagree in scale: the irradiance LUT is
    // the single scattering with an isotropic phase times the multiple scattering series, the
    // sky view LUT keeps the Rayleigh and Mie phases and the multiple scattering of the ground
    // lit air. At noon on the default sky the SH reads about 1.9 times the LUT (1.6 without
    // aerosols, so the Mie aureole adds the rest). The lighting reads only the SH's shape.
    let ratio = e_up / lut;
    assert!(
        ratio.min_element() > 1.4 && ratio.max_element() < 2.3,
        "{ratio}"
    );
    pass.set_params(
        &AtmosphereParams {
            mie_scattering_optical_depth: 0.0,
            mie_absorption_optical_depth: 0.0,
            ..AtmosphereParams::default()
        },
        f64::from(radius_m),
    );
    run_luts(&device, &queue, &mut pass, &frame);
    let clear = sh_irradiance(&read_sky_sh(&device, &queue, &pass), up);
    let irradiance = read_lut(&device, &queue, &pass.luts.irradiance.view);
    let lut = Vec3::from_slice(&irradiance[MULTI_SCATTERING_SIZE as usize - 1][..3]);
    let clear_ratio = clear / lut;
    eprintln!("without aerosols: SH up {clear}, irradiance LUT {lut}, ratio {clear_ratio}");
    assert!(
        clear_ratio.min_element() > 1.3 && clear_ratio.max_element() < ratio.min_element(),
        "{clear_ratio}"
    );
    pass.set_params(&AtmosphereParams::default(), f64::from(radius_m));

    let orbit = frame_input(radius_m, 1.5e6, sun, Vec3::NEG_Y, 64, 64);
    run_luts(&device, &queue, &mut pass, &orbit);
    let sh = read_sky_sh(&device, &queue, &pass);
    assert!(sh.coefficients[0][2] > 0.0);
    for c in &sh.coefficients[1..] {
        assert_eq!(c[..3], [0.0; 3], "only band 0 from orbit");
    }
}

/// Inputs of the lookup kernel, one per sample.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct LookupOut {
    old_sky: [f32; 4],
    new_sky: [f32; 4],
    old_froxel: [f32; 4],
    new_froxel: [f32; 4],
    /// rgb: the march's luminance with the illuminance. w: the march's share.
    old_march: [f32; 4],
    new_march: [f32; 4],
}

const LOOKUP_SAMPLES: u32 = 256;

/// Computes, per sample, the sky, froxel and march lookups both as lighting.wgsl wrote them
/// at the M4 interface commit (copied below) and through the functions of atmosphere.wgsl.
const LOOKUP_KERNEL: &str = r"
@group(2) @binding(0) var test_sky_view: texture_2d<f32>;
@group(2) @binding(1) var test_aerial: texture_3d<f32>;
@group(2) @binding(2) var<storage, read_write> test_out: array<vec4<f32>>;

fn old_sky_view_radiance(camera: vec3<f32>, dir: vec3<f32>, hits_ground: bool) -> vec3<f32> {
    let view_height = length(camera);
    let up = camera / view_height;
    let sun = frame.sun_direction.xyz;
    let view_zenith_cos = dot(dir, up);
    let sun_zenith_cos = dot(sun, up);
    let side_sun = sun - up * sun_zenith_cos;
    let side_view = dir - up * view_zenith_cos;
    let ls = length(side_sun);
    let lv = length(side_view);
    var light_view_cos = 1.0;
    if ls > 1.0e-5 && lv > 1.0e-5 {
        light_view_cos = dot(side_sun, side_view) / (ls * lv);
    }
    let uv = sky_view_uv(hits_ground, view_zenith_cos, light_view_cos, view_height);
    return textureSampleLevel(test_sky_view, lut_sampler, uv, 0.0).rgb;
}

@compute @workgroup_size(64, 1, 1)
fn lookup_test(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= 256u {
        return;
    }
    let uv = vec2<f32>((f32(i % 16u) + 0.5) / 16.0, (f32(i / 16u) + 0.5) / 16.0);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let dir = normalize(unproject(ndc, 1.0));
    let camera = lift_above_view_ground(frame.camera.xyz);
    let lut_camera = lift_above_ground(frame.camera.xyz);
    let distance = 20.0 + f32(i) * f32(i) * 9.0;
    let e_sun = frame.sun_illuminance.rgb;

    let old_sky = old_sky_view_radiance(lut_camera, dir, false) * e_sun;
    let new_sky = sky_view_lights(test_sky_view, lut_camera, dir, false);

    // The froxel lookup of fs_main from inside the atmosphere, lut_weight 1.
    let range = atmosphere.radii.w;
    let entry = max(distance_to_atmosphere(camera, dir), 0.0);
    let along = distance - entry;
    var froxel_weight = 1.0;
    froxel_weight *= 1.0 - smoothstep(0.9 * range, range, along);
    let march_weight = 1.0 - froxel_weight;
    var froxel = vec4<f32>(0.0);
    if froxel_weight > 0.0 {
        let w = sqrt(max(along, 0.0) / range);
        let slice = w * AERIAL_SIZE;
        var fade = 1.0;
        var w_lookup = w;
        if slice < 0.5 {
            fade = clamp(slice * 2.0, 0.0, 1.0);
            w_lookup = 0.5 / AERIAL_SIZE;
        }
        froxel = textureSampleLevel(test_aerial, lut_sampler, vec3<f32>(uv, w_lookup), 0.0) * fade;
    }
    let new_froxel = aerial_froxel(test_aerial, uv, dir, distance, 1.0);

    let old_march = integrate_scattering(camera, dir, frame.sun_direction.xyz, distance, 24.0, true, false, true, false, view_ground_radius());
    let new_march = integrate_scattering_lights(camera, dir, distance, 24.0, true, view_ground_radius());

    let o = i * 6u;
    test_out[o] = vec4<f32>(old_sky, 0.0);
    test_out[o + 1u] = vec4<f32>(new_sky, 0.0);
    test_out[o + 2u] = vec4<f32>(froxel.rgb * e_sun, froxel.a);
    test_out[o + 3u] = new_froxel.value;
    test_out[o + 4u] = vec4<f32>(old_march.luminance * e_sun, march_weight);
    test_out[o + 5u] = vec4<f32>(new_march.luminance, new_froxel.march_weight);
}
";

/// Runs the lookup kernel over the pass's current LUTs.
fn run_lookups(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pass: &AtmospherePass,
) -> Vec<LookupOut> {
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("lookup test"),
        entries: &[
            sampled_entry(0, wgpu::TextureViewDimension::D2),
            sampled_entry(1, wgpu::TextureViewDimension::D3),
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("lookup test out"),
        size: u64::from(LOOKUP_SAMPLES) * size_of::<LookupOut>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("lookup test"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&pass.luts.sky_view.view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&pass.luts.aerial.view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: out.as_entire_binding(),
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("lookup test"),
        bind_group_layouts: &[Some(&pass.layouts.shared), None, Some(&layout)],
        immediate_size: 0,
    });
    let source = format!("{ATMOSPHERE_WGSL}\n{LOOKUP_KERNEL}");
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("lookup test"),
        source: wgpu::ShaderSource::Wgsl(Cow::Owned(source)),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("lookup test"),
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some("lookup_test"),
        compilation_options: Default::default(),
        cache: None,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut cpass = encoder.begin_compute_pass(&Default::default());
        cpass.set_pipeline(&pipeline);
        cpass.set_bind_group(0, &pass.shared.full[0], &[]);
        cpass.set_bind_group(2, &group, &[]);
        cpass.dispatch_workgroups(LOOKUP_SAMPLES / 64, 1, 1);
    }
    queue.submit([encoder.finish()]);
    read_buffer(device, queue, &out)
}

/// The moon of the lookup tests, at `direction` from the planet with `illuminance` and the given
/// share of the LUTs.
fn moon(frame: &FrameInput, direction: Vec3, illuminance: Vec3, light_blend: f32) -> MoonLight {
    MoonLight {
        centre_m: frame.planet.centre_m + direction.normalize() * 3.8e8,
        radius_m: 1.7e6,
        albedo: 0.12,
        illuminance,
        phase_angle_rad: 0.0,
        light_blend,
    }
}

/// The twilight pair (D43): with the second light's weight at 0 the radiance of the sky, froxel
/// and march lookups of atmosphere.wgsl is bit identical to the expressions lighting.wgsl used
/// at the interface commit (the froxels' share too, the march's share within 1e-6); with the
/// second light equal to the sun at half weight they equal the sun's alone (within rounding);
/// with a dim second light elsewhere at weight 1 they follow it.
#[test]
fn the_light_pair_crossfade_is_the_sun_alone_at_weight_0() {
    let Some((device, queue)) = headless_device(wgpu::Features::empty()) else {
        eprintln!(
            "no GPU adapter available, skipping the_light_pair_crossfade_is_the_sun_alone_at_weight_0"
        );
        return;
    };
    let radius_m = 600_000.0_f32;
    let mut pass = AtmospherePass::new(&device, &queue);
    pass.set_params(&AtmosphereParams::default(), f64::from(radius_m));
    let sun = Vec3::new(0.6, 0.3, 0.2).normalize();
    let mut frame = frame_input(radius_m, 30.0, sun, Vec3::new(1.0, -0.1, 0.3), 64, 64);
    frame.sun.illuminance = Vec3::new(1.0, 0.9, 0.8);
    run_luts(&device, &queue, &mut pass, &frame);
    let alone = run_lookups(&device, &queue, &pass);
    let bits = |v: [f32; 4]| v.map(f32::to_bits);
    for (i, s) in alone.iter().enumerate() {
        assert_eq!(bits(s.old_sky), bits(s.new_sky), "sky {i}");
        assert_eq!(bits(s.old_froxel), bits(s.new_froxel), "froxel {i}");
        // The march's radiance is bit identical; its share comes from a smoothstep that the
        // Metal compiler (fast math) may reassociate differently at the two call sites.
        assert_eq!(bits(s.old_march)[..3], bits(s.new_march)[..3], "march {i}");
        assert!(
            (s.old_march[3] - s.new_march[3]).abs() < 1.0e-6,
            "march share {i}"
        );
    }
    assert!(
        alone
            .iter()
            .any(|s| s.old_froxel[3] > 0.0 && s.old_march[3] == 0.0)
    );
    assert!(alone.iter().all(|s| s.old_sky[2] > 0.0));

    // The second light at the sun, half weight: the pair's passes run and agree with the sun's
    // within an f16 step of the LUTs (the two sets round the same values independently).
    frame.moon = Some(moon(&frame, sun, frame.sun.illuminance, 0.5));
    run_luts(&device, &queue, &mut pass, &frame);
    let same = run_lookups(&device, &queue, &pass);
    let close = |a: [f32; 4], b: [f32; 4]| {
        a.iter()
            .zip(b)
            .all(|(x, y)| (x - y).abs() <= 1.0e-6 + 2.0e-3 * x.abs().max(y.abs()))
    };
    for (i, (s, a)) in same.iter().zip(&alone).enumerate() {
        assert!(
            close(s.new_sky, a.new_sky),
            "sky {i}: {:?} {:?}",
            s.new_sky,
            a.new_sky
        );
        assert!(close(s.new_froxel, a.new_froxel), "froxel {i}");
        assert!(close(s.new_march, a.new_march), "march {i}");
    }

    // A dim second light elsewhere at full weight: the lookups follow it, not the sun.
    let dim = Vec3::splat(1.0e-3);
    frame.moon = Some(moon(&frame, Vec3::new(-0.2, 0.8, -0.5), dim, 1.0));
    run_luts(&device, &queue, &mut pass, &frame);
    let second = run_lookups(&device, &queue, &pass);
    let sky_ratio = second
        .iter()
        .map(|s| s.new_sky[2] / s.old_sky[2])
        .fold(0.0, f32::max);
    assert!(sky_ratio < 0.05, "the dim second light's sky: {sky_ratio}");
    assert!(
        second
            .iter()
            .all(|s| s.new_sky[2] > 0.0 && s.new_march[2] >= 0.0)
    );
}
