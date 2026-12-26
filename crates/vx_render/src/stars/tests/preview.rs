//! Night preview images (D43): `VX_PREVIEW_DIR=<dir> cargo test -p vx_render night_preview --
//! --ignored --nocapture` writes binary PPMs of a moonlit night on the 600 km planet, the moon low
//! over the sea of the water tests' beach, its night side from orbit and the moon's phases close
//! up, and prints the bands the night look is judged by: the terrain turned from the moon (lit
//! only by the sky fill, the bounce and the night floor) against the terrain facing it, and the
//! sea under the moon (its glint path) against the sea beside it. The night views take the moon
//! as the dominant light (`MoonLight::light_blend` 1, as the engine sets it once the sun is 18
//! degrees down), so the sky, the froxels, the marches and the sky irradiance add the moon's to
//! the sun's (D43, additive); the `sunluts` views repeat three of them with the sun's LUTs alone
//! (a blend of 0) for comparison.
//!
//! The harness runs no exposure pass, so its HDR target holds radiance at a pre-exposure of 1,
//! where a moonlit night (about 2e-6) sits in f16 subnormals. The views at a stated EV therefore
//! scale every light (sun, moon, stars and the night floor, `AtmosphereParams::night_radiance`)
//! by `2^LIGHT_STOPS` and lower the fixed exposure by as much, so each image is the night at that
//! EV. The `auto` views render the moonlit shore and the same shore without a moon at their real
//! scale through the renderer's own passes with the automatic exposure (D41), which pre-exposes
//! the lighting, and print the metered and adapted exposure.

use super::*;
use crate::ExposureControl;
use crate::water::tests::frames::{Scene, beach, sea_frame};

/// Stops added to every light and taken off the exposure, enough to lift a moonlit night out of
/// the f16 subnormals (the ratio of the M3 night floor, 2.0e-3 in green, to the default
/// `night_radiance`, 1.33e-6).
const LIGHT_STOPS: f32 = 10.5;

/// The default atmosphere with its night floor scaled by `2^LIGHT_STOPS`, as the lights are.
fn scaled_atmosphere() -> vx_core::AtmosphereParams {
    let defaults = vx_core::AtmosphereParams::default();
    vx_core::AtmosphereParams {
        night_radiance: defaults
            .night_radiance
            .map(|l| l * f64::from(LIGHT_STOPS.exp2())),
        ..defaults
    }
}

fn scaled(mut frame: FrameInput<'static>, ev: f32) -> FrameInput<'static> {
    let gain = LIGHT_STOPS.exp2();
    frame.sun.illuminance *= gain;
    if let Some(moon) = frame.moon.as_mut() {
        moon.illuminance *= gain;
    }
    frame.exposure = ExposureControl::Fixed {
        ev: ev - LIGHT_STOPS,
    };
    frame
}

/// Mean sRGB and count of the display pixels by the cosine of their G-buffer normal with unit
/// `moon`: at most 0 (turned from the moon, its shadow on the terrain: no direct moonlight), up
/// to 0.3 (grazing), above 0.3 (facing it); sky pixels (a zero normal) are left out.
fn moon_bands(rgba: &[u8], normals: &[[f32; 4]], moon: Vec3) -> [([f32; 3], usize); 3] {
    let mut sums = [([0.0f32; 3], 0usize); 3];
    for (px, n) in rgba.chunks_exact(4).zip(normals) {
        let n = Vec3::new(n[0], n[1], n[2]);
        if n.length_squared() < 0.25 {
            continue;
        }
        let facing = n.normalize().dot(moon);
        let band = if facing <= 0.0 {
            0
        } else if facing <= 0.3 {
            1
        } else {
            2
        };
        for (sum, &value) in sums[band].0.iter_mut().zip(px) {
            *sum += f32::from(value);
        }
        sums[band].1 += 1;
    }
    sums.map(|(sum, count)| (sum.map(|c| c / count.max(1) as f32), count))
}

/// Mean sRGB of `rgb` over the pixels `x0..x1` by `y0..y1` of a `width` wide image.
fn box_mean(rgb: &[[u8; 3]], width: u32, (x0, x1): (u32, u32), (y0, y1): (u32, u32)) -> [f32; 3] {
    let mut sum = [0.0f32; 3];
    for y in y0..y1 {
        for x in x0..x1 {
            for (total, &value) in sum.iter_mut().zip(&rgb[(y * width + x) as usize]) {
                *total += f32::from(value);
            }
        }
    }
    let n = ((x1 - x0) * (y1 - y0)) as f32;
    sum.map(|c| c / n)
}

fn write_ppm(dir: &str, name: &str, (w, h): (u32, u32), rgba: &[u8]) {
    let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
    for px in rgba.chunks_exact(4) {
        ppm.extend_from_slice(&px[..3]);
    }
    let path = std::path::Path::new(dir).join(format!("{name}.ppm"));
    std::fs::write(&path, ppm).expect("write preview");
    eprintln!("wrote {}", path.display());
}

#[test]
#[ignore]
fn night_preview() {
    let Ok(dir) = std::env::var("VX_PREVIEW_DIR") else {
        eprintln!("set VX_PREVIEW_DIR to write preview images");
        return;
    };
    let Some(mut h) = Harness::new(1280, 720) else {
        return;
    };
    let size = (h.width, h.height);
    let radius_m = 600_000.0_f32;
    h.atmosphere
        .set_params(&scaled_atmosphere(), f64::from(radius_m));
    let gain = LIGHT_STOPS.exp2();
    let stars: Vec<StarRecord> = test_catalogue(6000, 11)
        .into_iter()
        .map(|s| StarRecord {
            illuminance: s.illuminance * gain,
            ..s
        })
        .collect();
    h.stars.set_catalogue(&h.device, &h.queue, &stars);

    // Local midnight at the north pole: the moon 34 degrees up, gibbous (phase angle 50
    // degrees), the sun on the far side of the planet.
    let altitude = 30.0;
    let camera = Vec3::new(0.0, radius_m + altitude, 0.0);
    let moon_dir = Vec3::new(1.0, 0.7, 0.2).normalize();
    let down = (Vec3::NEG_Y - moon_dir * moon_dir.dot(Vec3::NEG_Y)).normalize();
    let phase = 50.0_f32.to_radians();
    let sun = (moon_dir * (std::f32::consts::PI - phase).cos()
        + down * (std::f32::consts::PI - phase).sin())
    .normalize();
    let lambert =
        (phase.sin() + (std::f32::consts::PI - phase) * phase.cos()) / std::f32::consts::PI;
    let moon = |camera: Vec3, light_blend: f32| crate::MoonLight {
        illuminance: Vec3::splat(2.2e-5 * lambert),
        phase_angle_rad: phase,
        light_blend,
        ..moon::moon_at(moon_dir * 6.0e6 - camera, 1.0e5, 0.0)
    };
    let mut views: Vec<(String, FrameInput<'static>, Surface)> = Vec::new();
    for (name, ev, light_blend) in [
        ("night-ground-ev12", 12.0, 1.0),
        ("night-ground-ev14", 14.0, 1.0),
        ("night-ground-sunluts-ev14", 14.0, 0.0),
    ] {
        let mut ground = frame_input(
            radius_m,
            altitude,
            sun,
            Vec3::new(1.0, 0.22, 0.2),
            size.0,
            size.1,
        );
        ground.moon = Some(moon(camera, light_blend));
        views.push((name.into(), scaled(ground, ev), Surface::Sphere));
    }
    // The planet's night side from 1,500 km, the stars above the limb.
    let high = Vec3::new(0.0, radius_m + 1.5e6, 0.0);
    for (name, light_blend) in [("night-orbit-ev13", 1.0), ("night-orbit-sunluts-ev13", 0.0)] {
        let mut orbit = frame_input(
            radius_m,
            1.5e6,
            Vec3::new(-0.3, -1.0, 0.1),
            Vec3::new(0.45, -1.0, 0.0),
            size.0,
            size.1,
        );
        orbit.moon = Some(moon(high, light_blend));
        views.push((name.into(), scaled(orbit, 13.0), Surface::Sphere));
    }
    // The moon close up at three phases from 600 km off its centre, beyond the planet's
    // atmosphere: the disc spans about a fifth of the frame. The sun stays above the frame
    // (`up` is the camera's vertical), so its bloom does not cover the crescent.
    let towards = Vec3::new(0.2, 1.0, 0.1).normalize();
    let up = towards.cross(Vec3::Y).cross(towards).normalize();
    let tilt = 40.0_f32.to_radians();
    let crescent = (up * tilt.sin() + towards * tilt.cos()).normalize();
    for (name, sun, ev) in [
        ("moon-full-ev2", -towards, 2.0),
        ("moon-quarter-ev2", up, 2.0),
        ("moon-crescent-ev6", crescent, 6.0),
    ] {
        let mut frame = frame_input(radius_m, 2.0e6, sun, towards, size.0, size.1);
        frame.moon = Some(moon::moon_at(towards * 6.0e5, 1.0e5, 0.0));
        frame.exposure = ExposureControl::Fixed { ev };
        views.push((name.into(), frame, Surface::Sky));
    }
    for (name, frame, surface) in &views {
        // Two frames, so the static LUTs after the parameter change are both done.
        h.render(frame, *surface);
        h.render(frame, *surface);
        let rgba = h.read_display();
        if name.starts_with("night-ground") {
            let [(away, n_away), (grazing, n_grazing), (facing, n_facing)] =
                moon_bands(&rgba, &h.read_normals(), moon_dir);
            eprintln!(
                "{name}: terrain sRGB turned from the moon {away:.1?} ({n_away} px), grazing \
                 {grazing:.1?} ({n_grazing} px), facing it {facing:.1?} ({n_facing} px)"
            );
        }
        write_ppm(&dir, name, size, &rgba);
    }
    night_shore(&dir, size);
}

/// The moon low over the sea of the water tests' beach (`water::tests::frames`) through the
/// renderer's own passes, its glint path on the waves: at the scaled lights of the module
/// documentation with the moon's LUTs and with the sun's alone (a blend of 0), then at the real
/// scale under the automatic exposure (D41) with the moon and without it.
fn night_shore(dir: &str, (width, height): (u32, u32)) {
    let Some(mut s) = Scene::new(width, height) else {
        return;
    };
    beach(&mut s);
    s.set_level_map(64, |_, _, _| 0.0);
    let moon_dir = Vec3::new(0.1, 0.15, -1.0).normalize();
    let phase = 30.0_f32.to_radians();
    let down = (Vec3::NEG_Y - moon_dir * moon_dir.dot(Vec3::NEG_Y)).normalize();
    let sun = (moon_dir * (std::f32::consts::PI - phase).cos()
        + down * (std::f32::consts::PI - phase).sin())
    .normalize();
    let lambert =
        (phase.sin() + (std::f32::consts::PI - phase) * phase.cos()) / std::f32::consts::PI;
    let camera = Vec3::new(0.0, 25.0, 20.0);
    let radius_m = f64::from(
        sea_frame(camera, sun, Vec3::NEG_Z, width, height)
            .planet
            .radius_m,
    );
    // (name, the moon's LUT weight or no moon, the automatic exposure at the real scale)
    let views = [
        ("night-shore-ev13", Some(1.0), false),
        ("night-shore-sunluts-ev13", Some(0.0), false),
        ("night-shore-auto", Some(1.0), true),
        ("night-shore-moonless-auto", None, true),
    ];
    for (name, light_blend, auto) in views {
        let mut frame = sea_frame(camera, sun, Vec3::new(0.0, -0.15, -1.0), width, height);
        frame.moon = light_blend.map(|light_blend| crate::MoonLight {
            illuminance: Vec3::splat(2.2e-5 * lambert),
            phase_angle_rad: phase,
            light_blend,
            ..moon::moon_at(moon_dir * 6.0e6 - camera, 1.0e5, 0.0)
        });
        if auto {
            frame.exposure = ExposureControl::Auto { bias_ev: 0.0 };
            s.passes
                .atmosphere
                .set_params(&vx_core::AtmosphereParams::default(), radius_m);
            // A second of adaptation per frame: 40 frames are 13 darkening time constants.
            s.passes.post.set_adaptation_step(Some(1.0));
            s.render(&frame, 40);
            s.passes.post.set_adaptation_step(None);
        } else {
            frame = scaled(frame, 13.0);
            s.passes
                .atmosphere
                .set_params(&scaled_atmosphere(), radius_m);
            s.render(&frame, 3);
        }
        let rgb = s.read_display();
        // The sea 1 to 4 degrees below the horizon under the moon (its glint path) and 25
        // degrees to its left, and the sky 18 to 22 degrees up there, located by projecting
        // those directions.
        let pixel = |d: Vec3| {
            let clip = frame.view_proj * d.extend(0.0);
            let ndc = clip.truncate().truncate() / clip.w;
            (
                ((ndc.x * 0.5 + 0.5) * width as f32) as u32,
                ((0.5 - ndc.y * 0.5) * height as f32) as u32,
            )
        };
        let at = |azimuth_deg: f32, elevation_deg: f32| {
            let (a, e) = (azimuth_deg.to_radians(), elevation_deg.to_radians());
            let flat = Vec3::new(moon_dir.x, 0.0, moon_dir.z).normalize();
            let side = Vec3::Y.cross(flat);
            pixel((flat * a.cos() + side * a.sin()) * e.cos() + Vec3::Y * e.sin())
        };
        let band = |azimuth_deg: f32, from_deg: f32, to_deg: f32| {
            let (x, y0) = at(azimuth_deg, from_deg);
            let (_, y1) = at(azimuth_deg, to_deg);
            box_mean(&rgb, width, (x - width / 80, x + width / 80), (y0, y1))
        };
        let (under, beside) = (band(0.0, -1.0, -4.0), band(25.0, -1.0, -4.0));
        let sky = band(25.0, 22.0, 18.0);
        let exposure = if auto {
            let r = s.passes.post.readout().expect("the exposure read back");
            format!(
                ", metered {:+.2} EV, adapted {:+.2} EV",
                r.target_ev, r.adapted_ev
            )
        } else {
            String::new()
        };
        eprintln!(
            "{name}: the sea under the moon sRGB {under:.1?}, 25 degrees beside it {beside:.1?}, \
             the sky there {sky:.1?}{exposure}"
        );
        let mut ppm = format!("P6\n{width} {height}\n255\n").into_bytes();
        for px in rgb {
            ppm.extend_from_slice(&px);
        }
        let path = std::path::Path::new(dir).join(format!("{name}.ppm"));
        std::fs::write(&path, ppm).expect("write preview");
        eprintln!("wrote {}", path.display());
    }
}
