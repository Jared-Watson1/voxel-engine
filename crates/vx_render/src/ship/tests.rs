//! Headless frames of a ship built here ([`model`]) through the renderer's own passes. What the
//! light must do is taken from the geometry, by casting the sun's ray through the window or past
//! the hull. `VX_PREVIEW_DIR` names a directory for the images of every test, a failed one's too.

mod light;
mod model;
mod sight;

use glam::{DVec3, Mat4, Quat, Vec3};
use vx_core::{ShipLightMap, ShipMesh, ShipVertex};

use super::mesh::check;
use super::shadow::ship_shadow;
use super::*;
use crate::ShadowLight;
use crate::atmosphere::tests::{frame_input, read_lut, wgsl_struct_layout};
use crate::water::tests::frames::Scene;
use model::{CUBE, PANE, ROOM, SCREEN, WALL};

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
        let checked = CheckedShip::new(mesh.clone()).expect("a mesh to draw");
        let pass = &mut scene.passes.ship;
        let ship = pass.begin_upload(&scene.device, &checked);
        assert!(pass.fill(&scene.queue, ship, &checked, usize::MAX));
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
            hologram: None,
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
        (
            size_of::<PartEntry>() as u32,
            vec![0, 16, 32, 48, 64, 80, 96]
        )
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
                std::mem::offset_of!(ShipShadowUniform, texel_m) as u32,
                std::mem::offset_of!(ShipShadowUniform, strength) as u32,
                std::mem::offset_of!(ShipShadowUniform, rooms) as u32,
                std::mem::offset_of!(ShipShadowUniform, aboard) as u32
            ]
        )
    );
    assert!(
        crate::shadow::SHADOW_SAMPLE_WGSL.contains(&format!("array<RoomsBox, {MAX_SHIPS}>")),
        "the shader's number of ships"
    );
}

#[test]
fn a_mesh_that_contradicts_itself_is_refused() {
    let good = model::ship(true);
    assert!(check(&good).is_ok());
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
        let direction = direction.normalize();
        let (m, texel_m) = ship_shadow(direction, turned(), centre, radius);
        let near = m.transform_point3(centre + direction * radius);
        let far = m.transform_point3(centre - direction * radius);
        assert!(near.z >= 0.0 && near.z < 0.01, "{near}");
        assert!(far.z <= 1.0 && far.z > 0.99, "{far}");
        let side = direction.any_orthonormal_vector() * radius;
        let at = m.transform_point3(centre + side).truncate().length();
        assert!((0.99..1.0).contains(&at), "{at}");
        assert!((texel_m * 1024.0 / radius - 1.0).abs() < 0.01);
    }
}

/// The pipelines with the code of the ships give a frame without ships the same bytes but for the
/// alpha, which holds what reaches the camera, and a frame that held one leaves nothing behind.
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
        let colour = |shot: &Shot| {
            shot.hdr
                .iter()
                .map(|c| [c[0], c[1], c[2]])
                .collect::<Vec<_>>()
        };
        assert!(
            colour(&without) == colour(&with),
            "half resolution terms {split}"
        );
        assert!(without.hdr.iter().all(|c| c[3] == 1.0));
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
            hologram: None,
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

/// A mesh is not drawn until its last part is there, and then it is the mesh copied at once.
#[test]
fn a_mesh_copied_in_parts_is_drawn_once_it_is_whole() {
    let mesh = model::ship(true);
    let Some(mut t) = Test::new(&mesh) else {
        return;
    };
    t.ground(OUTSIDE);
    let frame = t.frame(OUTSIDE, morning());
    let at_once = t.draw(OUTSIDE);
    let whole = t.shoot("at-once", &frame, std::slice::from_ref(&at_once));
    let mesh = CheckedShip::new(mesh).unwrap();
    let s = &mut t.scene;
    let parts = s.passes.ship.begin_upload(&s.device, &mesh);
    let draw = ShipDraw {
        mesh: parts,
        ..at_once
    };
    let mut calls = 0;
    loop {
        t.shoot("in-parts", &frame, std::slice::from_ref(&draw));
        assert_eq!(t.scene.passes.ship.stats().drawn, 0);
        calls += 1;
        let s = &mut t.scene;
        // An odd number of bytes, which the copies round down to whole words and rows.
        if s.passes.ship.fill(&s.queue, parts, &mesh, 501) {
            break;
        }
    }
    let in_parts = t.shoot("in-parts", &frame, std::slice::from_ref(&draw));
    assert!(calls > 3 && whole.hdr == in_parts.hdr, "{calls}");
}

/// Prints what the frames of an upload cost this thread, for a mesh of the hauler's size and the
/// largest there can be. Not asserted, as the machine may be shared.
#[test]
fn what_an_upload_costs() {
    let small = model::ship(true);
    let Some(mut scene) = Scene::new(480, 270) else {
        return;
    };
    for (name, faces, size) in [
        ("hauler", 30_000, (1024, 256)),
        ("largest", 40_000, (2048, 1024)),
    ] {
        let mut mesh = small.clone();
        let corners = small.vertices.len();
        for copy in 1..faces * 4 / corners {
            mesh.vertices.extend(&small.vertices);
            let first = (copy * corners) as u32;
            (mesh.indices).extend(small.indices.iter().map(|i| first + i));
        }
        // As few ranges as a ship has, the last one with all that was added.
        let last = mesh.ranges.last_mut().unwrap();
        last.index_count = mesh.indices.len() as u32 - last.first_index;
        let texels = (size.0 * size.1) as usize;
        mesh.light = ShipLightMap {
            size,
            lamps: vec![7; texels],
            low: vec![7; texels],
            openness: vec![7; texels],
        };
        let ms_of = |begin: std::time::Instant| begin.elapsed().as_secs_f64() * 1.0e3;
        let begin = std::time::Instant::now();
        let mesh = CheckedShip::new(mesh).unwrap();
        eprintln!("{name}: checked in {:.2} ms, in the job", ms_of(begin));
        for most_bytes in [usize::MAX, vx_core::Budgets::SHIP_UPLOAD_BYTES_PER_FRAME] {
            let begin = std::time::Instant::now();
            let pass = &mut scene.passes.ship;
            let ship = pass.begin_upload(&scene.device, &mesh);
            let begin_ms = ms_of(begin);
            let mut fills = Vec::new();
            loop {
                let begin = std::time::Instant::now();
                let whole = pass.fill(&scene.queue, ship, &mesh, most_bytes);
                fills.push(ms_of(begin));
                scene.queue.submit([]);
                scene
                    .device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .unwrap();
                if whole {
                    break;
                }
            }
            pass.free(ship);
            fills.sort_by(f64::total_cmp);
            eprintln!(
                "{name}, {:.1} MB: place {begin_ms:.2} ms, {} parts, median {:.2}, max {:.2} ms",
                mesh.mesh().bytes() as f64 / 1.0e6,
                fills.len(),
                fills[fills.len() / 2],
                fills[fills.len() - 1]
            );
        }
        let begin = std::time::Instant::now();
        drop(mesh);
        eprintln!("{name}: dropped in {:.2} ms", ms_of(begin));
    }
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
    // Hull, room and the two sides of the pane.
    let stats = t.scene.passes.ship.stats();
    assert_eq!((stats.drawn, stats.culled, stats.ranges), (1, 0, 4));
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
    let mesh = model::ship(true);
    assert_eq!(bytes, ship_gpu_bytes(mesh.bytes(), mesh.ranges.len()));
    t.scene.passes.ship.free(t.ship);
    assert!(t.scene.passes.ship.bytes() < bytes);
    t.shoot("freed", &frame, &[draw]);
    assert_eq!(t.scene.passes.ship.stats(), ShipStats::default());
}

/// A pane darkens what lies behind it by its opacity: the lit wall across the room.
#[test]
fn a_pane_covers_what_lies_behind_by_its_opacity() {
    let mut open = model::ship(true);
    open.ranges.retain(|r| !r.glass);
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

/// Instruments that are white all over, drawn in one frame of `eye`.
fn show_white(t: &mut Test, eye: Eye) {
    let whole = egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1024.0, 512.0));
    let mut mesh = egui::Mesh::default();
    mesh.add_colored_rect(whole, egui::Color32::WHITE);
    let primitives = [egui::ClippedPrimitive {
        clip_rect: whole,
        primitive: egui::epaint::Primitive::Mesh(mesh),
    }];
    let mut textures_delta = egui::TexturesDelta::default();
    let white = egui::ColorImage::filled([1, 1], egui::Color32::WHITE);
    textures_delta
        .set
        .entry(egui::TextureId::default())
        .or_default()
        .push(egui::epaint::ImageDelta::full(
            white,
            egui::TextureOptions::LINEAR,
        ));
    let ui = EguiFrame {
        primitives: &primitives,
        textures_delta,
        pixels_per_point: 2.0,
    };
    show(t, eye, ui);
}

/// One frame of `eye` that draws `ui` on the ship's screens.
fn show(t: &mut Test, eye: Eye, mut ui: EguiFrame) {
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
    textures_delta
        .set
        .entry(egui::TextureId::default())
        .or_default()
        .push(ImageDelta::full(white, egui::TextureOptions::LINEAR));
    let ui = EguiFrame {
        primitives: &primitives,
        textures_delta,
        pixels_per_point: 2.0,
    };
    show(&mut t, eye, ui);
    let draw = t.draw(eye);
    // Later frames without new instruments keep the last ones.
    let base = t.frame(eye, morning());
    let shot = t.shoot("screen", &base, std::slice::from_ref(&draw));
    let (corner, width, height) = SCREEN;
    let colour = |right: f32, down: f32| {
        let at = corner + Vec3::new(0.0, height * (1.0 - down), -width * right);
        let (x, y) = t.pixel(base.view_proj, eye, at).expect("in view");
        shot.hdr[(y * shot.width + x) as usize]
    };
    // sRGB 188 is half the light of 255: the radiance is that over pi, and three times as much
    // at this low exposure.
    let half = 3.0 * 0.5 * LUX_300 / std::f32::consts::PI;
    let near = |a: f32, b: f32| (a - b).abs() < 0.03 * half;
    let (red, green) = (colour(0.25, 0.25), colour(0.75, 0.75));
    assert!(near(red[0], half) && near(red[1], 0.0), "{red:?} {half}");
    assert!(near(green[1], half) && near(green[0], 0.0), "{green:?}");
    assert!(near(colour(0.75, 0.25)[0], 0.0) && near(colour(0.25, 0.75)[1], 0.0));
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
        offset_m: turned() * (30.0 * OUTSIDE.towards + Vec3::Z * x),
        ..t.draw(OUTSIDE)
    };
    let draws = [at(12.0), at(0.0), at(-12.0)];
    t.shoot("three", &frame, &draws);
    let ship = &t.scene.passes.ship;
    assert_eq!(ship.casters.len(), MAX_SHIP_SHADOWS);
    assert!(ship.active());
    assert!(ship.bytes() <= vx_core::Budgets::GPU_SHIP_BYTES);
    // A range that casts has its entry even where the ship is out of view.
    assert!(ship.casters.iter().all(|c| c.draws.len() == 2));
}

/// A shadow map is drawn anew only when the ship lies otherwise in the light or a piece moved, and
/// the picture with an old map is the one with a new map.
#[test]
fn a_shadow_map_stays_while_nothing_moves_in_the_light() {
    let mesh = model::ship(true);
    let (Some(mut t), Some(mut anew)) = (Test::new(&mesh), Test::new(&mesh)) else {
        return;
    };
    let mut cube = [true, false].map(|visible| {
        let mut draw = t.draw(OUTSIDE);
        draw.pieces[1].visible = visible;
        draw
    });
    let sun = morning();
    let side = sun.any_orthonormal_vector();
    let drawn = |t: &mut Test, eye: Eye, sun: Vec3, draw: &ShipDraw| {
        let frame = FrameInput {
            ships: std::slice::from_ref(draw),
            ..t.frame(eye, sun)
        };
        t.scene.render(&frame, 1);
        let stats = t.scene.passes.ship.stats();
        assert_eq!(stats.shadows, 1);
        stats.shadows_drawn
    };
    assert_eq!(drawn(&mut t, OUTSIDE, sun, &cube[0]), 1);
    assert_eq!(drawn(&mut t, OUTSIDE, sun, &cube[0]), 0);
    assert_eq!(drawn(&mut t, OUTSIDE, sun, &cube[1]), 1);
    // Small turns add up to one that counts.
    let turned_by = |rad: f32| (sun + side * rad).normalize();
    let turns: u32 = (0..=6)
        .map(|i| drawn(&mut t, OUTSIDE, turned_by(0.5e-4 * i as f32), &cube[1]))
        .sum();
    assert_eq!(turns, 2);
    assert_eq!(drawn(&mut t, OUTSIDE, sun, &cube[1]), 1);
    // A piece that trembles changes nothing, one that moves does.
    for (shift_m, count) in [(1.0e-4, 0), (0.1, 1), (0.0, 1)] {
        let mut draw = cube[1].clone();
        draw.pieces[0].offset_m.y = shift_m;
        assert_eq!(drawn(&mut t, OUTSIDE, sun, &draw), count, "{shift_m} m");
    }

    // From another place, at first with the map of this one.
    let eye = Eye {
        at: OUTSIDE.at + Vec3::new(1.0, 0.5, -2.0),
        ..OUTSIDE
    };
    cube[1].offset_m = -(turned() * eye.at);
    for t in [&mut t, &mut anew] {
        t.ground(eye);
    }
    let frame = t.frame(eye, sun);
    let old = t.shoot("old-map", &frame, &cube[1..]);
    assert_eq!(t.scene.passes.ship.stats().shadows_drawn, 0);
    let new = anew.shoot("new-map", &frame, &cube[1..]);
    let off = |(a, b): (&[f32; 4], &[f32; 4])| (0..3).any(|c| (a[c] - b[c]).abs() > 0.02 * b[c]);
    let differ = old.hdr.iter().zip(&new.hdr).filter(|p| off(*p)).count();
    assert!(differ < old.hdr.len() / 10_000, "{differ} pixels differ");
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

/// Prints what a ship costs at 1920x1080 beside the ground without one, and from in its room with
/// the lamps on: each pass that ships touch, the median of 40 frames. The sun moves, so every frame
/// draws the shadow map. Not asserted, as the machine may be shared; the budget is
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
    let mut inside = t.draw(IN_ROOM);
    inside.lamps = 1.0;
    for (name, eye, ships) in [
        ("no ship", near, &[][..]),
        ("a ship", near, std::slice::from_ref(&draw)),
        ("in the room", IN_ROOM, std::slice::from_ref(&inside)),
    ] {
        let mut runs = Vec::new();
        for i in 0..46 {
            let frame = FrameInput {
                ships,
                ..t.frame(eye, morning() + Vec3::X * 1.0e-3 * i as f32)
            };
            runs.extend(t.scene.render(&frame, 1).filter(|_| i >= 6));
        }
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
