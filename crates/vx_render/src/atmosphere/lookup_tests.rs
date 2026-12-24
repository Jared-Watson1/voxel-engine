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

pub(crate) fn read_buffer<T: Pod>(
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
/// LUT's value on a horizontal surface (the two integrate the same sky differently), and finite
/// coefficients from orbit.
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

    // From orbit the coefficients are the camera's sky (the lighting uses the hemisphere
    // weighting there instead, `the_sky_shape_stays_bounded_at_every_altitude`).
    let orbit = frame_input(radius_m, 1.5e6, sun, Vec3::NEG_Y, 64, 64);
    run_luts(&device, &queue, &mut pass, &orbit);
    let sh = read_sky_sh(&device, &queue, &pass);
    assert!(sh.coefficients[0][2] > 0.0);
    assert!(
        sh.coefficients
            .iter()
            .all(|c| c.iter().all(|v| v.is_finite()))
    );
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

/// Whether `full` and `half` (the lookups with a second light at weight 1 and 0.5) add to
/// `alone` (the sun's alone) in proportion to the weight, per colour channel, and never take
/// from it (D43 as amended: the second light is added, not crossfaded).
fn adds_in_proportion(alone: [f32; 4], half: [f32; 4], full: [f32; 4]) -> bool {
    (0..3).all(|c| {
        let (a, h, f) = (alone[c], half[c], full[c]);
        f >= a && h >= a && ((f - a) - 2.0 * (h - a)).abs() <= 1.0e-9 + 1.0e-5 * f.abs()
    })
}

/// The twilight pair (D43): with the second light's weight at 0 the radiance of the sky, froxel
/// and march lookups of atmosphere.wgsl is bit identical to the expressions lighting.wgsl used
/// at the interface commit (the froxels' share too, the march's share within 1e-6); with the
/// second light equal to the sun at half weight they are 1.5 times the sun's alone (within
/// rounding); with a second light elsewhere it adds to the sun's in proportion to its weight.
/// Each lookup is one the lighting pass renders with: `sky_view_lights` is the sharp sky
/// reflection's and, through `sky_view_lookup`, `sky_view_radiance`'s; `aerial_froxel` is
/// `air_path`'s; `integrate_scattering_lights` is `air_with_march`'s (`march_view_lights`). The
/// compositions around them are `the_twilight_sky_is_the_sun_alone_at_weight_0`'s.
#[test]
fn the_light_pair_is_the_sun_alone_at_weight_0_and_adds_the_second_light() {
    let Some((device, queue)) = headless_device(wgpu::Features::empty()) else {
        eprintln!(
            "no GPU adapter available, skipping the_light_pair_is_the_sun_alone_at_weight_0_and_adds_the_second_light"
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

    // The second light at the sun, half weight: the pair's passes run and add half of the sun's
    // own radiance again, within an f16 step of the LUTs (the two sets round the same values
    // independently).
    frame.moon = Some(moon(&frame, sun, frame.sun.illuminance, 0.5));
    run_luts(&device, &queue, &mut pass, &frame);
    let same = run_lookups(&device, &queue, &pass);
    let close = |a: [f32; 4], b: [f32; 4]| {
        a[..3]
            .iter()
            .zip(&b[..3])
            .all(|(x, y)| (x - y).abs() <= 1.0e-6 + 2.0e-3 * x.abs().max(y.abs()))
    };
    let and_a_half = |v: [f32; 4]| [1.5 * v[0], 1.5 * v[1], 1.5 * v[2], v[3]];
    for (i, (s, a)) in same.iter().zip(&alone).enumerate() {
        assert!(
            close(s.new_sky, and_a_half(a.new_sky)),
            "sky {i}: {:?} {:?}",
            s.new_sky,
            a.new_sky
        );
        assert!(close(s.new_froxel, and_a_half(a.new_froxel)), "froxel {i}");
        assert!(close(s.new_march, and_a_half(a.new_march)), "march {i}");
    }

    // A second light elsewhere at half and full weight: it adds to the sun's in proportion.
    let other = Vec3::new(-0.2, 0.8, -0.5);
    frame.moon = Some(moon(&frame, other, Vec3::splat(0.3), 0.5));
    run_luts(&device, &queue, &mut pass, &frame);
    let half = run_lookups(&device, &queue, &pass);
    frame.moon = Some(moon(&frame, other, Vec3::splat(0.3), 1.0));
    run_luts(&device, &queue, &mut pass, &frame);
    let full = run_lookups(&device, &queue, &pass);
    for (i, ((a, h), f)) in alone.iter().zip(&half).zip(&full).enumerate() {
        assert!(
            adds_in_proportion(a.new_sky, h.new_sky, f.new_sky),
            "sky {i}: {:?} {:?} {:?}",
            a.new_sky,
            h.new_sky,
            f.new_sky
        );
        assert!(
            adds_in_proportion(a.new_froxel, h.new_froxel, f.new_froxel),
            "froxel {i}"
        );
        assert!(
            adds_in_proportion(a.new_march, h.new_march, f.new_march),
            "march {i}"
        );
    }
    let added: f32 = full
        .iter()
        .zip(&alone)
        .map(|(f, a)| f.new_sky[2] - a.new_sky[2])
        .sum();
    assert!(added > 0.0, "the second light lights the sky");
}

/// One sample of the sky blend kernel: the sky and air path composition of lighting.wgsl as it
/// was before the twilight blend (copied into the kernel) and through `sky_air` and
/// `air_with_march`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SkyBlendOut {
    /// rgb: the sky's in-scattering. w: the march's share of the sky (1 - lut_weight).
    old_sky: [f32; 4],
    /// rgb: the same through `sky_air`. w: whether the ray meets the atmosphere (1 or 0).
    new_sky: [f32; 4],
    old_sky_transmittance: [f32; 4],
    new_sky_transmittance: [f32; 4],
    /// rgb: the air path's in-scattering to the surface. w: the march's share of the air path, -1
    /// without a surface.
    old_air: [f32; 4],
    new_air: [f32; 4],
    old_air_transmittance: [f32; 4],
    new_air_transmittance: [f32; 4],
}

const SKY_BLEND_SAMPLES: u32 = 256;

/// The sky branch and the air path's march of lighting.wgsl before the twilight blend (D43), as
/// they read at the M4 merge (75f36b5), beside the functions that replaced them.
const SKY_BLEND_KERNEL: &str = r"
@group(1) @binding(7) var<storage, read_write> blend_out: array<vec4<f32>>;

fn old_march_view(camera: vec3<f32>, dir: vec3<f32>, t_limit: f32) -> ScatteringResult {
    let entry = distance_to_atmosphere(camera, dir);
    if entry < 0.0 || entry >= t_limit {
        var none: ScatteringResult;
        none.luminance = vec3<f32>(0.0);
        none.transmittance = vec3<f32>(1.0);
        none.multi_scat_as_1 = vec3<f32>(0.0);
        return none;
    }
    let origin = camera + entry * dir;
    return integrate_scattering(origin, dir, frame.sun_direction.xyz, t_limit - entry, VIEW_STEPS, entry == 0.0, false, true, false, view_ground_radius());
}

@compute @workgroup_size(64, 1, 1)
fn sky_blend_test(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= 256u {
        return;
    }
    let uv = vec2<f32>((f32(i % 16u) + 0.5) / 16.0, (f32(i / 16u) + 0.5) / 16.0);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let ray = normalize(unproject(ndc, 1.0));
    let camera = lift_above_view_ground(frame.camera.xyz);
    let lut_camera = lift_above_ground(frame.camera.xyz);
    let camera_r = length(camera);
    let inside = camera_r < top_radius();
    var lut_weight = 1.0;
    if !inside {
        lut_weight = smoothstep(MARCH_BELOW_RAD, LUTS_ABOVE_RAD, asin(min(top_radius() / camera_r, 1.0)));
    }

    let e_sun = frame.sun_illuminance.rgb;
    let entry_or_miss = distance_to_atmosphere(camera, ray);
    let march_weight = 1.0 - lut_weight;
    var lut_luminance = vec3<f32>(0.0);
    var lut_transmittance = vec3<f32>(1.0);
    if lut_weight > 0.0 && entry_or_miss >= 0.0 {
        lut_luminance = sky_view_radiance(lut_camera, ray, false);
        let origin = lut_camera + max(distance_to_atmosphere(lut_camera, ray), 0.0) * ray;
        let origin_r = length(origin);
        lut_transmittance = transmittance_to_top(origin_r, dot(ray, origin / origin_r));
    }
    var march: ScatteringResult;
    march.luminance = vec3<f32>(0.0);
    march.transmittance = vec3<f32>(1.0);
    if march_weight > 0.0 {
        march = old_march_view(camera, ray, 1.0e30);
    }
    let old_sky = mix(lut_luminance, march.luminance, march_weight) * e_sun;
    let old_sky_transmittance = mix(lut_transmittance, march.transmittance, march_weight);
    let new_sky = sky_air(ray, camera, lut_camera, lut_weight);

    // A surface along the ray: inside the atmosphere at distances growing past the froxel range,
    // from outside the mean radius sphere where the ray meets it.
    var distance = 20.0 + f32(i) * f32(i) * 9.0;
    if !inside {
        distance = ray_sphere_nearest(camera, ray, bottom_radius());
    }
    var share = -1.0;
    var old_air = vec3<f32>(0.0);
    var old_air_transmittance = vec3<f32>(1.0);
    var new_air: AirPath;
    new_air.luminance = vec3<f32>(0.0);
    new_air.transmittance = vec3<f32>(1.0);
    if distance > 0.0 {
        // One froxel lookup for both, so the march's share is the same value.
        let aerial = aerial_froxel(aerial_lut, uv, ray, distance, lut_weight);
        share = aerial.march_weight;
        old_air_transmittance = aerial.transmittance;
        old_air = aerial.value.rgb;
        if aerial.march_weight > 0.0 {
            let m = old_march_view(camera, ray, distance);
            old_air_transmittance = mix(old_air_transmittance, m.transmittance, aerial.march_weight);
            old_air = mix(old_air, m.luminance * frame.sun_illuminance.rgb, aerial.march_weight);
        }
        new_air = air_with_march(aerial, ray, distance, camera);
    }

    let o = i * 8u;
    blend_out[o] = vec4<f32>(old_sky, march_weight);
    blend_out[o + 1u] = vec4<f32>(new_sky.luminance, select(0.0, 1.0, entry_or_miss >= 0.0));
    blend_out[o + 2u] = vec4<f32>(old_sky_transmittance, 0.0);
    blend_out[o + 3u] = vec4<f32>(new_sky.transmittance, 0.0);
    blend_out[o + 4u] = vec4<f32>(old_air, share);
    blend_out[o + 5u] = vec4<f32>(new_air.luminance, 0.0);
    blend_out[o + 6u] = vec4<f32>(old_air_transmittance, 0.0);
    blend_out[o + 7u] = vec4<f32>(new_air.transmittance, 0.0);
}
";

/// Runs the sky blend kernel, appended to the whole lighting module, over the pass's LUTs.
fn run_sky_blend(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pass: &AtmospherePass,
) -> Vec<SkyBlendOut> {
    let storage = wgpu::BindGroupLayoutEntry {
        binding: 7,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let out_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("sky blend out"),
        entries: &[storage],
    });
    // The lighting's group 2 bindings the kernel reads: the sun's sky view and aerial LUTs.
    let lut_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("sky blend luts"),
        entries: &[
            sampled_entry(1, wgpu::TextureViewDimension::D2),
            sampled_entry(2, wgpu::TextureViewDimension::D3),
        ],
    });
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sky blend out"),
        size: u64::from(SKY_BLEND_SAMPLES) * size_of::<SkyBlendOut>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let out_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sky blend out"),
        layout: &out_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 7,
            resource: out.as_entire_binding(),
        }],
    });
    let lut_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sky blend luts"),
        layout: &lut_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&pass.luts.sky_view.view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&pass.luts.aerial.view),
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("sky blend"),
        bind_group_layouts: &[
            Some(&pass.layouts.shared),
            Some(&out_layout),
            Some(&lut_layout),
        ],
        immediate_size: 0,
    });
    let source = format!("{}\n{SKY_BLEND_KERNEL}", crate::lighting::lighting_source());
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("sky blend"),
        source: wgpu::ShaderSource::Wgsl(Cow::Owned(source)),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("sky blend"),
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some("sky_blend_test"),
        compilation_options: Default::default(),
        cache: None,
    });
    if let Some(error) = pollster::block_on(scope.pop()) {
        panic!("the sky blend kernel compiles: {error}");
    }
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut cpass = encoder.begin_compute_pass(&Default::default());
        cpass.set_pipeline(&pipeline);
        cpass.set_bind_group(0, &pass.shared.full[0], &[]);
        cpass.set_bind_group(1, &out_group, &[]);
        cpass.set_bind_group(2, &lut_group, &[]);
        cpass.dispatch_workgroups(SKY_BLEND_SAMPLES / 64, 1, 1);
    }
    queue.submit([encoder.finish()]);
    read_buffer(device, queue, &out)
}

/// The twilight sky (D43): with the second light's weight at 0 the sky branch and the air path's
/// march of lighting.wgsl (`sky_air` and `air_with_march`, the functions `fs_main` calls) are
/// bit identical to the expressions they replaced, on the ground (the
/// march past the froxel range), at 1,500 km (the march at the silhouette band) and at 4,000 km
/// (the sky's own march blended with the LUT); with the second light at the sun and half weight
/// they are 1.5 times the sun's alone within the LUTs' rounding; with a second light elsewhere
/// it adds to the sun's in proportion to its weight and takes nothing from it (D43 as amended).
#[test]
fn the_twilight_sky_is_the_sun_alone_at_weight_0() {
    let Some((device, queue)) = headless_device(wgpu::Features::empty()) else {
        eprintln!(
            "no GPU adapter available, skipping the_twilight_sky_is_the_sun_alone_at_weight_0"
        );
        return;
    };
    let radius_m = 600_000.0_f32;
    let mut pass = AtmospherePass::new(&device, &queue);
    pass.set_params(&AtmosphereParams::default(), f64::from(radius_m));
    let sun = Vec3::new(0.6, 0.3, 0.2).normalize();
    let scenes = [
        ("ground", 30.0, Vec3::new(1.0, -0.1, 0.3)),
        ("1,500 km", 1.5e6, Vec3::new(0.45, -1.0, 0.0)),
        ("4,000 km", 4.0e6, Vec3::new(0.1, -1.0, 0.05)),
    ];
    let bits = |v: [f32; 4]| v.map(f32::to_bits);
    let mut sky_march_partial = 0;
    let mut air_march = 0;
    for (name, altitude, forward) in scenes {
        let mut frame = frame_input(radius_m, altitude, sun, forward, 64, 64);
        frame.sun.illuminance = Vec3::new(1.0, 0.9, 0.8);
        run_luts(&device, &queue, &mut pass, &frame);
        let alone = run_sky_blend(&device, &queue, &pass);
        for (i, s) in alone.iter().enumerate() {
            assert_eq!(bits(s.old_sky)[..3], bits(s.new_sky)[..3], "{name} sky {i}");
            assert_eq!(
                bits(s.old_sky_transmittance),
                bits(s.new_sky_transmittance),
                "{name} sky transmittance {i}"
            );
            assert_eq!(bits(s.old_air)[..3], bits(s.new_air)[..3], "{name} air {i}");
            assert_eq!(
                bits(s.old_air_transmittance),
                bits(s.new_air_transmittance),
                "{name} air transmittance {i}"
            );
            if s.old_sky[3] > 0.0 && s.old_sky[3] < 1.0 && s.new_sky[3] > 0.0 {
                sky_march_partial += 1;
            }
            if s.old_air[3] > 0.0 {
                air_march += 1;
            }
        }

        // The second light at the sun, half weight: the moon's LUT pair and march add half of
        // the sun's own radiance again, within an f16 step of the LUTs.
        frame.moon = Some(moon(&frame, sun, frame.sun.illuminance, 0.5));
        run_luts(&device, &queue, &mut pass, &frame);
        let same = run_sky_blend(&device, &queue, &pass);
        let close = |a: [f32; 4], b: [f32; 4]| {
            a[..3]
                .iter()
                .zip(&b[..3])
                .all(|(x, y)| (x - y).abs() <= 1.0e-6 + 2.0e-3 * x.abs().max(y.abs()))
        };
        let and_a_half = |v: [f32; 4]| [1.5 * v[0], 1.5 * v[1], 1.5 * v[2], v[3]];
        for (i, (s, a)) in same.iter().zip(&alone).enumerate() {
            assert!(
                close(s.new_sky, and_a_half(a.new_sky)),
                "{name} sky {i}: {:?} {:?}",
                s.new_sky,
                a.new_sky
            );
            assert!(close(s.new_air, and_a_half(a.new_air)), "{name} air {i}");
            assert_eq!(
                bits(s.new_sky_transmittance),
                bits(a.new_sky_transmittance),
                "{name} the transmittance is the medium's"
            );
        }

        // A second light elsewhere at half and full weight: it adds to the sun's in proportion
        // and takes nothing from it, so from orbit the sunlit limb stays.
        let other = Vec3::new(-0.2, 0.8, -0.5);
        frame.moon = Some(moon(&frame, other, Vec3::splat(0.3), 0.5));
        run_luts(&device, &queue, &mut pass, &frame);
        let half = run_sky_blend(&device, &queue, &pass);
        frame.moon = Some(moon(&frame, other, Vec3::splat(0.3), 1.0));
        run_luts(&device, &queue, &mut pass, &frame);
        let full = run_sky_blend(&device, &queue, &pass);
        for (i, ((a, h), f)) in alone.iter().zip(&half).zip(&full).enumerate() {
            assert!(
                adds_in_proportion(a.new_sky, h.new_sky, f.new_sky),
                "{name} sky {i}: {:?} {:?} {:?}",
                a.new_sky,
                h.new_sky,
                f.new_sky
            );
            assert!(
                adds_in_proportion(a.new_air, h.new_air, f.new_air),
                "{name} air {i}: {:?} {:?} {:?}",
                a.new_air,
                h.new_air,
                f.new_air
            );
        }
        let added: f32 = full
            .iter()
            .zip(&alone)
            .map(|(f, a)| f.new_sky[2] - a.new_sky[2])
            .sum();
        assert!(added > 0.0, "{name}: the second light lights the sky");
        assert!(
            full.iter().all(|s| s.new_sky[..3]
                .iter()
                .chain(&s.new_air[..3])
                .all(|c| c.is_finite() && *c >= 0.0)),
            "{name}: finite and non negative"
        );
    }
    assert!(
        sky_march_partial > 0,
        "the far view blends the sky's march with the LUT"
    );
    assert!(air_march > 0, "some air paths take the march");
}

/// The sky SH adds the second light's sky to the sun's by its weight (D43 as amended): with the
/// second light at the sun and half weight every coefficient is 1.5 times the sun's alone,
/// within an f16 step of the LUTs.
#[test]
fn the_sky_sh_adds_the_second_light() {
    let Some((device, queue)) = headless_device(wgpu::Features::empty()) else {
        eprintln!("no GPU adapter available, skipping the_sky_sh_adds_the_second_light");
        return;
    };
    let radius_m = 600_000.0_f32;
    let mut pass = AtmospherePass::new(&device, &queue);
    pass.set_params(&AtmosphereParams::default(), f64::from(radius_m));
    let sun = Vec3::new(0.6, 0.3, 0.2).normalize();
    let mut frame = frame_input(radius_m, 30.0, sun, Vec3::new(1.0, -0.1, 0.3), 64, 64);
    run_luts(&device, &queue, &mut pass, &frame);
    let alone = read_sky_sh(&device, &queue, &pass);
    frame.moon = Some(moon(&frame, sun, frame.sun.illuminance, 0.5));
    run_luts(&device, &queue, &mut pass, &frame);
    let both = read_sky_sh(&device, &queue, &pass);
    let scale = alone.coefficients[0][..3]
        .iter()
        .fold(0.0_f32, |m, c| m.max(c.abs()));
    assert!(scale > 0.0);
    for (k, (b, a)) in both
        .coefficients
        .iter()
        .zip(&alone.coefficients)
        .enumerate()
    {
        for c in 0..3 {
            assert!(
                (b[c] - 1.5 * a[c]).abs() <= 2.0e-3 * scale,
                "coefficient {k} channel {c}: {} against 1.5 x {}",
                b[c],
                a[c]
            );
        }
    }
}

/// The cost of the moon's LUT pair and second marches at night (D43 as amended, additive):
/// `cargo test -p vx_render night_pair_cost -- --ignored --nocapture`. At 1080p over the 600 km
/// planet at midnight, on the ground, at 300 km looking at the limb and at 1,500 km, frames
/// alternate between the moon's weight at 0 and 1 so a load on the shared GPU shifts both; per
/// scene and repeat the medians of the lighting pass at each weight, of the per pair difference,
/// and of the pair's two LUT passes.
#[test]
#[ignore]
fn night_pair_cost_at_1080p() {
    use super::tests::{Harness, Surface};
    let Some(mut h) = Harness::new(1920, 1080) else {
        eprintln!("no GPU adapter available, skipping night_pair_cost_at_1080p");
        return;
    };
    if !h.timer.supported() {
        eprintln!("no timestamp queries, skipping night_pair_cost_at_1080p");
        return;
    }
    let radius_m = 600_000.0_f32;
    h.atmosphere
        .set_params(&AtmosphereParams::default(), f64::from(radius_m));
    let (w, hh) = (h.width, h.height);
    let sun = Vec3::new(0.3, -0.9, 0.2).normalize();
    let moon_dir = Vec3::new(1.0, 0.7, 0.2).normalize();
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
    };
    for (name, altitude, forward) in [
        ("ground", 2.0, Vec3::new(1.0, 0.05, 0.2)),
        ("300 km at the limb", 3.0e5, Vec3::new(1.0, -0.6, 0.0)),
        ("1,500 km", 1.5e6, Vec3::new(0.45, -1.0, 0.0)),
    ] {
        let frame_at = |blend: f32| {
            let mut frame = frame_input(radius_m, altitude, sun, forward, w, hh);
            frame.moon = Some(moon(&frame, moon_dir, Vec3::splat(2.2e-5), blend));
            frame
        };
        let (off, on) = (frame_at(0.0), frame_at(1.0));
        for repeat in 1..=2 {
            let (mut a, mut b, mut delta, mut pair) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for i in 0..43 {
                let lighting = |t: &crate::GpuTimings| t.pass_ms("lighting");
                let t_off = h.render(&off, Surface::Sphere);
                let t_on = h.render(&on, Surface::Sphere);
                if i < 3 {
                    continue;
                }
                if let (Some(t_off), Some(t_on)) = (t_off, t_on)
                    && let (Some(x), Some(y)) = (lighting(&t_off), lighting(&t_on))
                {
                    a.push(x);
                    b.push(y);
                    delta.push(y - x);
                    pair.push(
                        t_on.pass_ms("sky view lut (second light)").unwrap_or(0.0)
                            + t_on
                                .pass_ms("aerial perspective lut (second light)")
                                .unwrap_or(0.0),
                    );
                }
            }
            let pairs = delta.len();
            eprintln!(
                "{name} at {w}x{hh}: lighting at weight 0 {:.3} ms, at 1 {:.3} ms, median \
                 difference {:+.3} ms, the pair's LUT passes {:.3} ms ({} pairs, repeat {repeat})",
                median(a),
                median(b),
                median(delta),
                median(pair),
                pairs
            );
        }
    }
}
