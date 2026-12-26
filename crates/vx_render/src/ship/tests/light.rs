//! Where the sun, the lamps and the sea reach.

use glam::Vec3;
use vx_core::LightingParams;
use vx_core::shadow::{CascadeInputs, CascadeState, fit_cascades};

use super::model::{ROOM, WALL, hull_shades, sun_in_room};
use super::*;
use crate::{ShadowMaps as CascadeMaps, ShadowView, WaterView};

/// No light of the day reaches a closed room, and with the lamps on its walls take on what the
/// map holds: `albedo / pi * lamps * lamp_scale`. The hull outside does not change.
#[test]
fn only_the_lamps_light_a_closed_room() {
    let Some(mut t) = Test::new(&model::ship(false)) else {
        return;
    };
    t.ground(OUTSIDE);
    let frame = t.frame(OUTSIDE, morning());
    let mut draw = t.draw(OUTSIDE);
    let outside_dark = t.shoot("outside-lamps-off", &frame, std::slice::from_ref(&draw));
    draw.lamps = 1.0;
    let outside_lit = t.shoot("outside-lamps-on", &frame, std::slice::from_ref(&draw));
    assert!(
        outside_dark.hdr == outside_lit.hdr,
        "lamps show through a closed hull"
    );
    let sunlit = outside_lit.brightest();

    let Some(mut t) = Test::new(&model::ship(false)) else {
        return;
    };
    t.ground(IN_ROOM);
    let frame = t.frame(IN_ROOM, morning());
    let mut draw = t.draw(IN_ROOM);
    let dark = t.shoot("closed-room-dark", &frame, std::slice::from_ref(&draw));
    assert!(
        dark.brightest() < 1.0e-4 * sunlit,
        "{} in a closed room, {sunlit} on the hull",
        dark.brightest()
    );
    draw.lamps = 1.0;
    let lit = t.shoot("closed-room-lamps", &frame, std::slice::from_ref(&draw));
    let wall = t
        .pixel(frame.view_proj, IN_ROOM, Vec3::new(1.0, 1.2, -2.0))
        .expect("the wall is in view");
    let c = lit.hdr[(wall.1 * lit.width + wall.0) as usize];
    let albedo = ((230.0_f32 / 255.0 + 0.055) / 1.055).powf(2.4);
    for (channel, map) in [1.0, 0.8, 0.6].into_iter().enumerate() {
        let expected = albedo / std::f32::consts::PI * map * LUX_300;
        let ratio = c[channel] / expected;
        // The shade per voxel moves it by 4 percent, Rgba16Float and Rgb9e5 by under one.
        assert!((0.94..1.06).contains(&ratio), "channel {channel}: {ratio}");
    }
}

/// Checks the floor and the walls of the room at `sun` against the cast ray.
fn check_window(t: &Test, frame: &FrameInput, shot: &Shot, sun: Vec3) {
    let (mut lit, mut dark) = (Vec::new(), Vec::new());
    let (lo, hi) = ROOM;
    for (axis, plane) in [(1, lo.y), (2, lo.z), (0, hi.x)] {
        for i in 0..60 {
            for j in 0..60 {
                let mut at = lo;
                let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
                at[axis] = plane;
                at[b] = lo[b] + (hi[b] - lo[b]) * (i as f32 + 0.5) / 60.0;
                at[c] = lo[c] + (hi[c] - lo[c]) * (j as f32 + 0.5) / 60.0;
                let ([y0, z0], [y1, z1]) = model::WINDOW;
                if axis == 0
                    && (y0 - 0.1..y1 + 0.1).contains(&at.y)
                    && (z0 - 0.1..z1 + 0.1).contains(&at.z)
                {
                    continue;
                }
                let Some(pixel) = t.pixel(frame.view_proj, IN_ROOM, at) else {
                    continue;
                };
                let mut n = Vec3::ZERO;
                n[axis] = if axis == 0 { -1.0 } else { 1.0 };
                let faces = n.dot(sun) > 0.0;
                match sun_in_room(at, sun, 0.06) {
                    Some(true) if faces => lit.push((shot.at(pixel) / n.dot(sun), at)),
                    Some(false) => dark.push((shot.at(pixel), at)),
                    _ if !faces => dark.push((shot.at(pixel), at)),
                    _ => {}
                }
            }
        }
    }
    assert!(
        lit.len() > 20 && dark.len() > 500,
        "{} {}",
        lit.len(),
        dark.len()
    );
    let least = lit.iter().min_by(|a, b| a.0.total_cmp(&b.0)).expect("lit");
    let most = dark
        .iter()
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .expect("dark");
    assert!(
        least.0 > 50.0 * most.0,
        "sunlit {least:?}, in the shade {most:?} ({} and {} points)",
        lit.len(),
        dark.len()
    );
}

#[test]
fn the_sun_through_the_window_lights_its_patch_and_nothing_beside_it() {
    let Some(mut t) = Test::new(&model::ship(true)) else {
        return;
    };
    t.ground(IN_ROOM);
    let draw = t.draw(IN_ROOM);
    // On the floor, across the floor onto the wall, and low.
    for (name, sun) in [
        ("floor", morning()),
        ("wall", Vec3::new(0.7, 0.25, 0.55).normalize()),
        ("low", Vec3::new(0.9, 0.12, 0.5).normalize()),
    ] {
        let frame = t.frame(IN_ROOM, sun);
        let shot = t.shoot(
            &format!("window-{name}"),
            &frame,
            std::slice::from_ref(&draw),
        );
        check_window(&t, &frame, &shot, sun);
    }
}

/// The ground beside the ship at a sun 10 degrees high: the shadow reaches 17 m, far past the
/// sphere the map spans. With the cascades off and on, whose terrain throws no shadow here.
#[test]
fn the_hull_shades_the_ground_with_and_without_cascades() {
    let Some(mut t) = Test::new(&model::ship(false)) else {
        return;
    };
    let eye = Eye {
        at: Vec3::new(-8.0, 12.0, 14.0),
        towards: Vec3::new(0.0, -0.8, -1.0),
    };
    t.ground(eye);
    let (sin, cos) = 10.0_f32.to_radians().sin_cos();
    let sun = Vec3::new(cos, sin, 0.0);
    let draw = t.draw(eye);
    let params = LightingParams::default();
    t.scene.passes.shadow.configure(
        &t.scene.device,
        CascadeMaps {
            size: params.shadow_map_size,
            cascades: params.shadow_cascades,
            caster_reach_m: params.shadow_caster_reach_m as f32,
        },
    );
    for cascades in [false, true] {
        let mut frame = t.frame(eye, sun);
        if cascades {
            let camera_m = -frame.planet.centre_m.as_dvec3();
            let direction = (turned() * sun).as_dvec3();
            let inputs = CascadeInputs {
                camera_m,
                forward: (turned() * eye.towards).as_dvec3().normalize(),
                tan_half_fov_y: 30.0_f64.to_radians().tan(),
                aspect: 16.0 / 9.0,
                light_direction: direction,
                height_above_ground_m: f64::from(eye.at.y + WALL),
                frame: 0,
            };
            let mut states = [CascadeState::default(); 4];
            let plan = fit_cascades(&inputs, &params, &mut states);
            frame.shadow = ShadowView::from_fit(
                ShadowLight {
                    direction: direction.as_vec3(),
                    illuminance: Vec3::ONE,
                },
                &plan,
                &states,
                camera_m,
            );
            assert!(frame.shadow.is_some());
        }
        let name = format!("ground-cascades-{cascades}");
        let shot = t.shoot(&name, &frame, std::slice::from_ref(&draw));
        let open = t.shoot(&format!("{name}-no-ship"), &frame, &[]);
        let (mut shaded, mut lit) = (0, 0);
        for i in 0..120 {
            for j in 0..80 {
                let at = Vec3::new(-24.0 + 0.25 * i as f32, -WALL, -10.0 + 0.25 * j as f32);
                // The hull itself hides some of the ground from the camera.
                if hull_shades(at, (eye.at - at).normalize(), 0.1) != Some(false) {
                    continue;
                }
                let (Some(pixel), Some(shade)) = (
                    t.pixel(frame.view_proj, eye, at),
                    hull_shades(at, sun, 0.15),
                ) else {
                    continue;
                };
                let ratio = shot.at(pixel) / open.at(pixel);
                if shade {
                    // What is left is the sky's light.
                    assert!(
                        ratio < 0.75,
                        "{at}: {ratio} of the sun's light in the shadow"
                    );
                    shaded += 1;
                } else {
                    // The ambient occlusion next to the hull takes a little.
                    assert!(ratio > 0.85, "{at}: {ratio} of the light beside the shadow");
                    lit += 1;
                }
            }
        }
        assert!(shaded > 300 && lit > 300, "{shaded} shaded, {lit} lit");
    }
}

/// A room 10 m under the sea looks as it does without the sea.
#[test]
fn a_room_below_the_sea_shows_no_water() {
    let Some(mut t) = Test::new(&model::ship(false)) else {
        return;
    };
    t.scene.set_level_map(8, |_, _, _| 10.0);
    let mut draw = t.draw(IN_ROOM);
    draw.lamps = 1.0;
    let dry = t.frame(IN_ROOM, morning());
    let wet = FrameInput {
        water: WaterView {
            enabled: true,
            ..Default::default()
        },
        ..t.frame(IN_ROOM, morning())
    };
    let without = t.shoot("room-no-sea", &dry, std::slice::from_ref(&draw));
    let with = t.shoot("room-under-the-sea", &wet, std::slice::from_ref(&draw));
    assert!(without.hdr == with.hdr, "the sea changes a room");
    let sea = t.shoot("no-ship-under-the-sea", &wet, &[]);
    assert!(sea.hdr != with.hdr, "the camera is not in the sea");
}

/// At night under the exposure the game picks, a lit room seen from outside and from within is far
/// brighter than the hull about its window. For the eye: `VX_PREVIEW_DIR`.
#[test]
fn an_open_ship_at_night_shows_a_lit_room() {
    let Some(mut t) = Test::new(&model::ship(true)) else {
        return;
    };
    let near = Eye {
        at: Vec3::new(5.0, 1.8, 2.0),
        towards: Vec3::new(-1.0, -0.1, -0.4),
    };
    t.ground(near);
    let night = Vec3::new(0.3, -0.9, 0.2);
    let mut frame = t.frame(near, night);
    frame.exposure = crate::ExposureControl::Fixed { ev: 8.0 };
    let mut draw = t.draw(near);
    draw.lamps = 1.0;
    let shot = t.shoot("night-outside", &frame, std::slice::from_ref(&draw));
    let at = |p: Vec3| shot.at(t.pixel(frame.view_proj, near, p).expect("in view"));
    let room = at(Vec3::new(-0.8, 1.2, ROOM.0.z));
    let hull = at(Vec3::new(ROOM.1.x + WALL, 0.5, 1.0));
    assert!(room > 20.0 * hull, "room {room}, hull {hull}");
    let mut frame = t.frame(IN_ROOM, night);
    frame.exposure = crate::ExposureControl::Fixed { ev: 8.0 };
    let mut draw = t.draw(IN_ROOM);
    draw.lamps = 1.0;
    let shot = t.shoot("night-inside", &frame, &[draw]);
    assert!(shot.display.iter().filter(|c| c[0] > 100).count() > shot.display.len() / 2);
}
