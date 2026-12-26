//! Headless frames of a ship built here ([`model`]) through the renderer's own passes. What the
//! light must do is taken from the geometry, by casting the sun's ray through the window or past
//! the hull. `VX_PREVIEW_DIR` names a directory for the images of every test, a failed one's too.

mod model;

use glam::{DVec3, Mat4, Quat, Vec3};
use vx_core::shadow::{CascadeInputs, CascadeState, fit_cascades};
use vx_core::{LightingParams, ShipMesh};

use super::*;
use crate::atmosphere::tests::{frame_input, read_lut, wgsl_struct_layout};
use crate::water::tests::frames::Scene;
use crate::{ShadowMaps as CascadeMaps, ShadowView, WaterView};
use model::{CUBE, PANE, ROOM, SCREEN, WALL, hull_shades, sun_in_room};

const PLANET_M: f32 = 600_000.0;
const BROWN: u8 = 2;
/// Illuminance of a lit living room, as `ShipDraw::lamp_scale` says.
const LUX_300: f32 = 0.0023;

/// A frame read back, before the tonemap.
struct Shot {
    name: String,
    width: u32,
    height: u32,
    hdr: Vec<[f32; 4]>,
    display: Vec<[u8; 3]>,
}

impl Drop for Shot {
    fn drop(&mut self) {
        let Ok(dir) = std::env::var("VX_PREVIEW_DIR") else {
            return;
        };
        let mut ppm = format!("P6\n{} {}\n255\n", self.width, self.height).into_bytes();
        ppm.extend(self.display.iter().flatten());
        let path = std::path::Path::new(&dir).join(format!("ship-{}.ppm", self.name));
        if let Err(error) = std::fs::write(&path, ppm) {
            eprintln!("{}: {error}", path.display());
        }
    }
}

impl Shot {
    /// Sum of the channels of a pixel.
    fn at(&self, (x, y): (u32, u32)) -> f32 {
        let c = self.hdr[(y * self.width + x) as usize];
        c[0] + c[1] + c[2]
    }

    fn brightest(&self) -> f32 {
        let pixels = self.hdr.iter().map(|c| c[0] + c[1] + c[2]);
        pixels.fold(0.0, f32::max)
    }
}

/// A camera in a ship's space, turned with the ship, which stands on the ground.
#[derive(Clone, Copy)]
struct Eye {
    at: Vec3,
    towards: Vec3,
}

/// The ship is turned, so that nothing holds only along the axes.
fn turned() -> Quat {
    Quat::from_rotation_y(0.4)
}

struct Test {
    scene: Scene,
    ship: ShipHandle,
}

impl Test {
    fn new(mesh: &ShipMesh) -> Option<Self> {
        Self::sized(mesh, 480, 270)
    }

    fn sized(mesh: &ShipMesh, width: u32, height: u32) -> Option<Self> {
        let Some(mut scene) = Scene::new(width, height) else {
            eprintln!("no GPU adapter available, skipping a ship test");
            return None;
        };
        let ship = scene
            .passes
            .ship
            .upload(&scene.device, &scene.queue, mesh)
            .expect("upload");
        Some(Self { scene, ship })
    }

    /// The ship as `eye` sees it, without the cube on its roof.
    fn draw(&self, eye: Eye) -> ShipDraw {
        ShipDraw {
            mesh: self.ship,
            offset_m: -(turned() * eye.at),
            rotation: turned(),
            pieces: vec![
                PieceDraw::default(),
                PieceDraw {
                    visible: false,
                    ..Default::default()
                },
            ],
            rooms: 1,
            lamps: 0.0,
            lamp_scale: LUX_300,
            clear_of_plants: Default::default(),
        }
    }

    /// The frame of `eye` under a sun along `sun` in ship space.
    fn frame(&self, eye: Eye, sun: Vec3) -> FrameInput<'static> {
        let sun = turned() * sun;
        let mut frame = frame_input(
            PLANET_M,
            eye.at.y + WALL,
            sun,
            turned() * eye.towards,
            self.scene.width,
            self.scene.height,
        );
        frame.ship_light = Some(ShadowLight {
            direction: sun.normalize(),
            illuminance: Vec3::ONE,
        });
        frame
    }

    /// Flat brown ground under the ship as `eye` sees it.
    fn ground(&mut self, eye: Eye) {
        let below = turned() * Vec3::new(0.0, -WALL, 0.0) - turned() * eye.at;
        self.scene
            .flat(below - Vec3::new(64.0, 0.0, 64.0), 128.0, BROWN);
    }

    fn shoot(&mut self, name: &str, frame: &FrameInput, ships: &[ShipDraw]) -> Shot {
        let frame = FrameInput {
            ships,
            panel: None,
            egui: None,
            ..*frame
        };
        self.scene.render(&frame, 4);
        let s = &self.scene;
        Shot {
            name: name.into(),
            width: s.width,
            height: s.height,
            hdr: read_lut(&s.device, &s.queue, &s.passes.targets.hdr),
            display: s.read_display(),
        }
    }

    /// The pixel that shows `at` in ship space, if the frame holds it.
    fn pixel(&self, view_proj: Mat4, eye: Eye, at: Vec3) -> Option<(u32, u32)> {
        let clip = view_proj * (turned() * (at - eye.at)).extend(1.0);
        let ndc = clip.truncate() / clip.w;
        let (w, h) = (self.scene.width as f32, self.scene.height as f32);
        let (x, y) = ((ndc.x * 0.5 + 0.5) * w, (0.5 - ndc.y * 0.5) * h);
        let seen = clip.w > 0.0 && x >= 1.0 && y >= 1.0 && x < w - 1.0 && y < h - 1.0;
        seen.then_some((x as u32, y as u32))
    }
}

/// From a corner of the room to the floor and the walls about the window.
const IN_ROOM: Eye = Eye {
    at: Vec3::new(-1.7, 1.9, 1.7),
    towards: Vec3::new(1.0, -0.5, -0.8),
};
/// From outside, on the side of the window.
const OUTSIDE: Eye = Eye {
    at: Vec3::new(9.0, 3.0, 6.0),
    towards: Vec3::new(-1.0, -0.2, -0.7),
};

/// A sun high on the side of the window.
fn morning() -> Vec3 {
    Vec3::new(0.7, 0.62, 0.25).normalize()
}

#[test]
fn the_layouts_match_the_wgsl() {
    assert_eq!(
        wgsl_struct_layout(SHIP_WGSL, "Part"),
        (size_of::<PartEntry>() as u32, vec![0, 16, 32, 48, 64])
    );
    assert_eq!(
        wgsl_struct_layout(SHIP_WGSL, "ShadowView").0 as usize,
        size_of::<ShadowViewEntry>()
    );
    assert_eq!(
        wgsl_struct_layout(SHIP_WGSL, "ShipVertex"),
        (size_of::<ShipVertex>() as u32, vec![0, 4, 8, 12, 16, 20])
    );
    assert_eq!(
        wgsl_struct_layout(crate::shadow::SHADOW_SAMPLE_WGSL, "ShipShadow"),
        (
            size_of::<ShipShadowUniform>() as u32,
            vec![
                0,
                std::mem::offset_of!(ShipShadowUniform, light) as u32,
                std::mem::offset_of!(ShipShadowUniform, texel_m) as u32
            ]
        )
    );
}

#[test]
fn a_mesh_that_contradicts_itself_is_refused() {
    let good = model::ship(true);
    assert_eq!(check(&good), Ok(()));
    let broken: [fn(&mut ShipMesh); 6] = [
        |m| m.indices.clear(),
        |m| m.indices[3] = m.vertices.len() as u32,
        |m| m.ranges[0].index_count = u32::MAX / 4 * 3,
        |m| m.ranges[1].piece = m.pieces,
        |m| m.light.size = (0, 4),
        |m| m.light.openness.truncate(31),
    ];
    for (i, change) in broken.iter().enumerate() {
        let mut mesh = good.clone();
        change(&mut mesh);
        assert!(check(&mesh).is_err(), "change {i} went through");
    }
}

/// The shadow map holds the whole sphere at every sun, near side at depth 0.
#[test]
fn the_shadow_map_spans_the_sphere() {
    let (centre, radius) = (Vec3::new(3.0, -20.0, 7.0), 30.0);
    for direction in [Vec3::Y, Vec3::X, Vec3::Z, Vec3::new(0.3, 0.1, -0.9)] {
        let light = ShadowLight {
            direction: direction.normalize(),
            illuminance: Vec3::ONE,
        };
        let (m, texel_m) = ship_shadow(&light, turned(), centre, radius);
        let near = m.transform_point3(centre + light.direction * radius);
        let far = m.transform_point3(centre - light.direction * radius);
        assert!(near.z >= 0.0 && near.z < 0.01, "{near}");
        assert!(far.z <= 1.0 && far.z > 0.99, "{far}");
        let side = light.direction.any_orthonormal_vector() * radius;
        let at = m.transform_point3(centre + side).truncate().length();
        assert!((0.99..1.0).contains(&at), "{at}");
        assert!((texel_m * 1024.0 / radius - 1.0).abs() < 0.01);
    }
}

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
    let most = dark.iter().max_by(|a, b| a.0.total_cmp(&b.0)).expect("dark");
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
                let at = Vec3::new(
                    -24.0 + 0.25 * i as f32,
                    -WALL,
                    -10.0 + 0.25 * j as f32,
                );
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
                    assert!(ratio < 0.75, "{at}: {ratio} of the sun's light in the shadow");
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

/// The pipelines with the code of the ships give a frame without ships the same bytes, and a
/// frame that held one leaves nothing behind.
#[test]
fn without_ships_the_image_is_the_same_to_the_byte() {
    let Some(mut t) = Test::new(&model::ship(true)) else {
        return;
    };
    crate::water::tests::frames::beach(&mut t.scene);
    t.scene.set_level_map(64, |_, _, _| 0.0);
    let frame = crate::water::tests::frames::sea_frame(
        Vec3::new(0.0, 6.0, 5.0),
        Vec3::new(0.4, 0.6, -0.7),
        Vec3::new(0.0, -0.3, -1.0),
        t.scene.width,
        t.scene.height,
    );
    let mut plain = Vec::new();
    for split in [true, false] {
        t.scene.passes.lighting.set_half_res(split);
        t.scene.passes.lighting.with_ships = Some(false);
        let without = t.shoot(&format!("beach-{split}"), &frame, &[]);
        t.scene.passes.lighting.with_ships = Some(true);
        let with = t.shoot(&format!("beach-ship-code-{split}"), &frame, &[]);
        assert!(without.hdr == with.hdr, "half resolution terms {split}");
        plain.push(without);
    }
    t.scene.passes.lighting.with_ships = None;
    for (split, plain) in [true, false].into_iter().zip(&plain) {
        t.scene.passes.lighting.set_half_res(split);
        let mut draw = t.draw(OUTSIDE);
        draw.offset_m = Vec3::new(0.0, -2.0, -14.0);
        let near = FrameInput {
            ship_light: Some(ShadowLight {
                direction: Vec3::new(0.4, 0.6, -0.7).normalize(),
                illuminance: Vec3::ONE,
            }),
            ships: &[],
            panel: None,
            egui: None,
            ..frame
        };
        let ship = t.shoot(&format!("beach-ship-{split}"), &near, &[draw]);
        assert!(ship.hdr != plain.hdr);
        let after = t.shoot(&format!("beach-after-{split}"), &frame, &[]);
        assert!(plain.hdr == after.hdr, "a ship left something behind");
    }
}

#[test]
fn equal_frames_give_equal_images() {
    let Some(mut t) = Test::new(&model::ship(true)) else {
        return;
    };
    t.ground(OUTSIDE);
    let mut draw = t.draw(OUTSIDE);
    draw.lamps = 0.5;
    let frame = t.frame(OUTSIDE, morning());
    let a = t.shoot("equal-a", &frame, std::slice::from_ref(&draw));
    let b = t.shoot("equal-b", &frame, std::slice::from_ref(&draw));
    assert!(a.hdr == b.hdr);
}

/// Rooms, pieces and whole ships leave the frame by themselves, and a piece draws where its
/// placement puts it.
#[test]
fn rooms_pieces_and_ships_hide_on_their_own() {
    let Some(mut t) = Test::new(&model::ship(true)) else {
        return;
    };
    let frame = t.frame(OUTSIDE, morning());
    let mut draw = t.draw(OUTSIDE);
    let hidden = t.shoot("cube-hidden", &frame, std::slice::from_ref(&draw));
    // Hull, room and pane.
    let stats = t.scene.passes.ship.stats();
    assert_eq!((stats.drawn, stats.culled, stats.ranges), (1, 0, 3));
    draw.rooms = 0;
    t.shoot("room-hidden", &frame, std::slice::from_ref(&draw));
    assert_eq!(t.scene.passes.ship.stats().ranges, 2);

    // The cube turned a quarter about its own middle and moved up: the middle of its front.
    draw.rooms = 1;
    let middle = 0.5 * (CUBE.0 + CUBE.1);
    let rotation = Quat::from_rotation_y(0.7);
    let up = Vec3::new(0.0, 0.5, 0.0);
    draw.pieces[1] = PieceDraw {
        rotation,
        offset_m: middle + up - rotation * middle,
        ..Default::default()
    };
    let shown = t.shoot("cube-shown", &frame, std::slice::from_ref(&draw));
    let top = |at: Vec3| t.pixel(frame.view_proj, OUTSIDE, at).expect("in view");
    let at = top(middle + up + rotation * Vec3::new(0.2, 0.45, 0.2));
    assert_ne!(shown.at(at), hidden.at(at), "the moved cube is not there");
    let above = top(middle + up + Vec3::new(0.0, 1.2, 0.0));
    assert_eq!(shown.at(above), hidden.at(above));

    // Behind the camera, beside a handle that is gone.
    draw.offset_m = turned() * (-OUTSIDE.towards * 40.0);
    let gone = ShipDraw {
        mesh: ShipHandle(99),
        ..draw.clone()
    };
    t.shoot("behind", &frame, &[draw.clone(), gone]);
    let stats = t.scene.passes.ship.stats();
    assert_eq!((stats.drawn, stats.culled, stats.ranges), (0, 1, 0));
    let bytes = t.scene.passes.ship.bytes();
    t.scene.passes.ship.free(t.ship);
    assert!(t.scene.passes.ship.bytes() < bytes);
    t.shoot("freed", &frame, &[draw]);
    assert_eq!(t.scene.passes.ship.stats(), ShipStats::default());
}

/// A pane darkens what lies behind it by its opacity: the lit wall across the room.
#[test]
fn a_pane_covers_what_lies_behind_by_its_opacity() {
    let mut open = model::ship(true);
    let Some(pane) = open.ranges.pop() else {
        panic!("no pane");
    };
    assert!(pane.glass);
    let eye = Eye {
        at: Vec3::new(5.0, 1.5, 0.0),
        towards: Vec3::new(-1.0, 0.0, 0.0),
    };
    // At night, so that the pane has no sky to show.
    let night = Vec3::new(0.3, -0.9, 0.2);
    let mut through = [0.0; 2];
    for (i, mesh) in [open, model::ship(true)].iter().enumerate() {
        let Some(mut t) = Test::new(mesh) else {
            return;
        };
        let mut frame = t.frame(eye, night);
        frame.exposure = crate::ExposureControl::Fixed { ev: 4.0 };
        let mut draw = t.draw(eye);
        draw.lamps = 1.0;
        let shot = t.shoot(&format!("pane-{i}"), &frame, &[draw]);
        let at = Vec3::new(ROOM.0.x, 1.9, -0.6);
        through[i] = shot.at(t.pixel(frame.view_proj, eye, at).expect("in view"));
    }
    // The reflection of a pane seen head on takes another 4 percent.
    let share = through[1] / through[0];
    let expected = (1.0 - PANE) * (1.0 - 0.04);
    assert!((share / expected - 1.0).abs() < 0.03, "{share} {expected}");
}

/// The instruments land on the screen the right way round in their own colours: red at the top
/// left, green at the bottom right.
#[test]
fn the_screen_shows_the_instruments() {
    use egui::epaint::{ImageDelta, Primitive, Vertex};
    let Some(mut t) = Test::new(&model::ship(false)) else {
        return;
    };
    let eye = Eye {
        at: Vec3::new(0.6, 1.4, 0.0),
        towards: Vec3::X * -1.0,
    };
    let whole = egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1024.0, 512.0));
    let mut mesh = egui::Mesh::default();
    for (rect, color) in [
        (
            egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(512.0, 256.0)),
            egui::Color32::from_rgb(188, 0, 0),
        ),
        (
            egui::Rect::from_min_size(egui::pos2(512.0, 256.0), egui::vec2(512.0, 256.0)),
            egui::Color32::from_rgb(0, 188, 0),
        ),
    ] {
        let first = mesh.vertices.len() as u32;
        for pos in [
            rect.left_top(),
            rect.right_top(),
            rect.right_bottom(),
            rect.left_bottom(),
        ] {
            mesh.vertices.push(Vertex {
                pos,
                uv: egui::pos2(0.5, 0.5),
                color,
            });
        }
        mesh.indices.extend([0, 1, 2, 0, 2, 3].map(|i| first + i));
    }
    let primitives = [egui::ClippedPrimitive {
        clip_rect: whole,
        primitive: Primitive::Mesh(mesh),
    }];
    let mut textures_delta = egui::TexturesDelta::default();
    let white = egui::ColorImage::filled([1, 1], egui::Color32::WHITE);
    textures_delta.set.entry(egui::TextureId::default()).or_default().push(
        ImageDelta::full(white, egui::TextureOptions::LINEAR),
    );
    let mut ui = EguiFrame {
        primitives: &primitives,
        textures_delta,
        pixels_per_point: 2.0,
    };
    let base = t.frame(eye, morning());
    let draw = t.draw(eye);
    let s = &mut t.scene;
    s.passes
        .ship
        .update_panel_textures(&s.device, &s.queue, &mut ui);
    let frame = FrameInput {
        ships: std::slice::from_ref(&draw),
        panel: Some(ui),
        ..base
    };
    s.render(&frame, 1);
    let callbacks = std::mem::take(&mut s.passes.panel_commands);
    assert!(callbacks.is_empty(), "no callback was drawn");
    // Later frames without new instruments keep the last ones.
    let base = t.frame(eye, morning());
    let shot = t.shoot("screen", &base, std::slice::from_ref(&draw));
    let (corner, width, height) = SCREEN;
    let colour = |right: f32, down: f32| {
        let at = corner + Vec3::new(0.0, height * (1.0 - down), -width * right);
        let (x, y) = t.pixel(base.view_proj, eye, at).expect("in view");
        shot.hdr[(y * shot.width + x) as usize]
    };
    // sRGB 188 is half the light of 255: the radiance is that over pi.
    let half = 0.5 * LUX_300 / std::f32::consts::PI;
    let near = |a: f32, b: f32| (a - b).abs() < 0.03 * half;
    let (red, green) = (colour(0.25, 0.25), colour(0.75, 0.75));
    assert!(near(red[0], half) && near(red[1], 0.0), "{red:?} {half}");
    assert!(near(green[1], half) && near(green[0], 0.0), "{green:?}");
    assert!(near(colour(0.75, 0.25)[0], 0.0) && near(colour(0.25, 0.75)[1], 0.0));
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

/// Two ships of equal meshes shade the ground each, and a third nearest one takes the place of
/// the farthest. Everything stays in the ships' budget.
#[test]
fn the_nearest_ships_hold_the_shadow_maps() {
    let Some(mut t) = Test::new(&model::ship(true)) else {
        return;
    };
    let frame = t.frame(OUTSIDE, morning());
    let at = |x: f32| ShipDraw {
        offset_m: Vec3::new(x, -4.0, 0.0),
        ..t.draw(OUTSIDE)
    };
    let draws = [at(60.0), at(20.0), at(-30.0)];
    t.shoot("three", &frame, &draws);
    let ship = &t.scene.passes.ship;
    assert_eq!(ship.casters.len(), MAX_SHIP_SHADOWS);
    assert!(ship.active());
    assert!(ship.bytes() <= vx_core::Budgets::GPU_SHIP_BYTES);
    // A range that casts has its entry even where the ship is out of view.
    assert!(ship.casters.iter().all(|c| c.len() == 2));
}

/// The haze takes from a ship's lamps what `exp(-density * distance)` says, and the fog of a
/// valley only on its part of the way.
#[test]
fn the_air_takes_its_share_of_the_lamps() {
    let up = DVec3::Y;
    let planet = (-up * 600_000.0).as_vec3();
    let air = AirView {
        haze_per_m: 1.0e-4,
        fog_per_m: 0.0,
        camera_above_fog_m: 0.0,
        fog_height_m: 50.0,
        ..AirView::default()
    };
    let level = through_air(&air, planet, Vec3::new(1000.0, 0.0, 0.0), 1000.0);
    assert!((level - (-0.1_f32).exp()).abs() < 1.0e-5);
    let fog = AirView {
        haze_per_m: 0.0,
        fog_per_m: 1.0e-2,
        ..air
    };
    let at_base = through_air(&fog, planet, Vec3::new(300.0, 0.0, 0.0), 300.0);
    assert!((at_base - (-3.0_f32).exp()).abs() < 1.0e-5);
    let above = AirView {
        camera_above_fog_m: 500.0,
        ..fog
    };
    let over = through_air(&above, planet, Vec3::new(300.0, 0.0, 0.0), 300.0);
    assert!(over > 0.999, "{over}");
}

/// Prints what a ship costs at 1920x1080 beside the ground without one: each pass that ships
/// touch, the median of 40 frames. Not asserted, as the machine may be shared; the budget is
/// `Budgets::SHIP_GPU_MS`.
#[test]
fn ship_pass_times_at_1080p() {
    let Some(mut t) = Test::sized(&model::ship(true), 1920, 1080) else {
        return;
    };
    if !t.scene.passes.timer.supported() {
        eprintln!("no timestamp queries on this adapter, skipping ship_pass_times_at_1080p");
        return;
    }
    let near = Eye {
        at: Vec3::new(5.0, 1.8, 2.0),
        towards: Vec3::new(-1.0, -0.1, -0.4),
    };
    t.ground(near);
    let mut draw = t.draw(near);
    draw.lamps = 1.0;
    for (name, ships) in [("no ship", &[][..]), ("a ship", std::slice::from_ref(&draw))] {
        let frame = FrameInput {
            ships,
            ..t.frame(near, morning())
        };
        t.scene.render(&frame, 6);
        let runs: Vec<_> = (0..40).filter_map(|_| t.scene.render(&frame, 1)).collect();
        for pass in [
            "terrain",
            "ship shadow 0",
            "lighting ambient",
            "lighting",
            "ship light",
        ] {
            let mut ms: Vec<f64> = runs.iter().filter_map(|r| r.pass_ms(pass)).collect();
            ms.sort_by(f64::total_cmp);
            if let Some(median) = ms.get(ms.len() / 2) {
                eprintln!("{name}: {pass} {median:.3} ms");
            }
        }
    }
}
