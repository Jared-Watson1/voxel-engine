//! The moon's disc and its light on the terrain (D43), headless.

use super::*;

/// A moon at camera relative `centre_m` of `radius_m` with the default Bond albedo 0.12 and a
/// moonlight of `illuminance` (the one place a test builds a [`crate::MoonLight`]).
pub(super) fn moon_at(centre_m: Vec3, radius_m: f32, illuminance: f32) -> crate::MoonLight {
    crate::MoonLight {
        centre_m,
        radius_m,
        albedo: 0.12,
        illuminance: Vec3::splat(illuminance),
        phase_angle_rad: 0.0,
        light_blend: 0.0,
    }
}

/// Luminance times solid angle over the moon's disc and a margin, split in two halves by the
/// plane through the moon's centre normal to `side`: the half towards `side` first.
fn disc_energy(
    hdr: &[[f32; 4]],
    frame: &FrameInput,
    (width, height): (u32, u32),
    centre: Vec3,
    side: Vec3,
) -> (f32, f32) {
    let forward = pixel_ray(frame, width, height, width / 2, height / 2);
    let focal = 0.5 * height as f32 / 30.0_f32.to_radians().tan();
    let towards = centre.normalize();
    let (mut lit, mut dark) = (0.0, 0.0);
    for y in 0..height {
        for x in 0..width {
            let ray = pixel_ray(frame, width, height, x, y);
            if ray.dot(towards) < 0.99 {
                continue;
            }
            let cos = ray.dot(forward);
            let e = luminance(hdr[(y * width + x) as usize]) * cos * cos * cos / (focal * focal);
            if (ray - towards).dot(side) >= 0.0 {
                lit += e;
            } else {
                dark += e;
            }
        }
    }
    (lit, dark)
}

#[test]
fn the_moon_disc_reflects_its_geometric_albedo_and_shows_its_phase() {
    let Some(mut h) = Harness::new(1280, 720) else {
        eprintln!("no GPU adapter available, skipping the moon disc test");
        return;
    };
    let size = (h.width, h.height);
    let forward = Vec3::new(0.3, 1.0, 0.2).normalize();
    let (distance_m, radius_m) = (1.0e6_f32, 1.0e5_f32);
    let centre = forward * distance_m;
    let p = 2.0 / 3.0 * 0.12;
    let full_expected = p * (radius_m / distance_m) * (radius_m / distance_m);
    let side = forward.cross(Vec3::Z).normalize();
    let mut energies = Vec::new();
    for (name, sun) in [
        ("full", -forward),
        ("quarter", side),
        ("crescent", (side + 1.5 * forward).normalize()),
        ("new", forward),
    ] {
        let mut frame = frame_input(10_000.0, 50_000.0, sun, forward, size.0, size.1);
        frame.moon = Some(moon_at(centre, radius_m, 0.0));
        h.render(&frame, Surface::Sky);
        let hdr = h.read_hdr();
        let (lit, dark) = disc_energy(&hdr, &frame, size, centre, side);
        let total = lit + dark;
        eprintln!(
            "{name} moon: {:.4} of the full moon's p (R/d)^2, sunward half {lit:.3e}, \
             other half {dark:.3e}",
            total / full_expected
        );
        energies.push(total);
        assert!(
            hdr.iter()
                .all(|c| c.iter().all(|v| v.is_finite() && *v >= 0.0))
        );
        if name == "quarter" {
            assert!(
                lit > 50.0 * dark,
                "the lit half faces the sun: {lit} {dark}"
            );
        }
    }
    let full = energies[0];
    assert!(
        (full / full_expected - 1.0).abs() < 0.1,
        "full moon {full} against p (R/d)^2 = {full_expected}"
    );
    // Lommel-Seeliger against the Lambert phase law of the CPU moonlight (1/pi at quarter).
    let quarter = energies[1] / full;
    eprintln!(
        "quarter over full: Lommel-Seeliger disc {quarter:.3}, the CPU's Lambert law {:.3}",
        1.0 / std::f32::consts::PI
    );
    assert!((0.25..0.45).contains(&quarter), "{quarter}");
    assert!(energies[2] < energies[1] && energies[3] < 0.01 * full);
}

#[test]
fn the_moon_disc_shows_planetshine_on_its_night_side() {
    let Some(mut h) = Harness::new(640, 360) else {
        eprintln!("no GPU adapter available, skipping the planetshine test");
        return;
    };
    let size = (h.width, h.height);
    // From 50 km over the 10 km planet a moon 120 km away with the sun behind it: a new moon over
    // the planet's day side.
    let forward = Vec3::new(0.0, 1.0, 0.15).normalize();
    let centre = forward * 120_000.0;
    let mut frame = frame_input(10_000.0, 50_000.0, forward, forward, size.0, size.1);
    frame.moon = Some(moon_at(centre, 5_000.0, 0.0));
    h.render(&frame, Surface::Sky);
    let hdr = h.read_hdr();
    let side = forward.cross(Vec3::X).normalize();
    let (a, b) = disc_energy(&hdr, &frame, size, centre, side);
    // The planet (10 km, ground albedo 0.3) seen from the moon about 170 km out: near
    // 0.2 (10 / 170)^2 = 7e-4 of the sunlight falls on the moon's dark side.
    let p = 2.0 / 3.0 * 0.12;
    let sun_lit_full = p * (5.0_f32 / 120.0).powi(2);
    let ratio = (a + b) / sun_lit_full;
    eprintln!("planetshine on a new moon: {ratio:.2e} of a full moon's light");
    assert!((1.0e-4..1.0e-2).contains(&ratio), "{ratio}");
}

#[test]
fn moonlight_lights_the_terrain_through_the_atmosphere() {
    let Some(mut h) = Harness::new(320, 180) else {
        eprintln!("no GPU adapter available, skipping the moonlight test");
        return;
    };
    let (w, hh) = (h.width, h.height);
    let night_sun = Vec3::new(0.3, -0.9, 0.1);
    let forward = Vec3::new(1.0, -0.4, 0.0);
    let ground_px = ((hh - 4) * w + w / 2) as usize;
    let mut render = |moon: Option<crate::MoonLight>| {
        let mut frame = frame_input(10_000.0, 30.0, night_sun, forward, w, hh);
        frame.moon = moon;
        h.render(&frame, Surface::PlainSphere);
        h.read_hdr()
    };
    let dark = render(None);
    let e = 1.0e-2;
    // Overhead: the plain sphere's normal is the local up.
    let overhead = render(Some(moon_at(Vec3::Y * 6.0e6, 1.0e5, e)));
    let doubled = render(Some(moon_at(Vec3::Y * 6.0e6, 1.0e5, 2.0 * e)));
    let set = render(Some(moon_at(Vec3::new(1.0, -0.3, 0.0) * 6.0e6, 1.0e5, e)));
    let delta = overhead[ground_px][1] - dark[ground_px][1];
    // Grass green 0.25 as Lambert under the moon through the zenith transmittance (about 0.9).
    let expected = 0.25 / std::f32::consts::PI * e * 0.9;
    eprintln!("moonlit grass green radiance {delta:.3e} against a Lambert estimate {expected:.3e}");
    assert!(
        (delta / expected - 1.0).abs() < 0.3,
        "{delta} against {expected}"
    );
    let delta2 = doubled[ground_px][1] - dark[ground_px][1];
    assert!(
        (delta2 / delta - 2.0).abs() < 0.02,
        "linear in the moonlight: {delta2} {delta}"
    );
    // Below the horizon the moon lights nothing.
    assert_eq!(set[ground_px], dark[ground_px]);
}
