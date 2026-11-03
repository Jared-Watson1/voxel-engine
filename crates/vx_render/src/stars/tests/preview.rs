//! Night preview images (D43): `VX_PREVIEW_DIR=<dir> cargo test -p vx_render night_preview --
//! --ignored` writes binary PPMs of a moonlit night on the 600 km planet, its night side from
//! orbit and the moon's phases close up. The night views take the moon as the dominant light
//! (`MoonLight::light_blend` 1, as the game sets it once the sun is 18 degrees down), so the
//! sky, the froxels and the marches add the moon's LUT pair to the sun's (D43, additive); the
//! `sunluts` views repeat two of them with the sun's LUTs alone (a blend of 0) for comparison.
//!
//! The harness runs no exposure pass, so the HDR target holds radiance at a pre-exposure of 1,
//! where a moonlit night (about 2e-6) sits in f16 subnormals, and the lighting still adds the M3
//! night floor (about 2e-3) that `AtmosphereParams::night_radiance` (about 1.3e-6) replaces. The
//! views therefore scale every light (sun, moon, stars) by `2^LIGHT_STOPS` and lower the fixed
//! exposure by as much: the image of the lights is the one at the stated EV, and the floor is
//! `2^-LIGHT_STOPS` as strong, near `night_radiance`.

use super::*;
use crate::ExposureControl;

/// Stops added to every light and taken off the exposure: the M3 floor's green (2.0e-3) over
/// the default `night_radiance` green (1.33e-6) is about 2^10.5.
const LIGHT_STOPS: f32 = 10.5;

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
        .set_params(&vx_core::AtmosphereParams::default(), f64::from(radius_m));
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
        write_ppm(&dir, name, size, &h.read_display());
    }
}
