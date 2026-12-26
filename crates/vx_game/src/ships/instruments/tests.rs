use egui::{Color32, Context, LayerId, Pos2, RawInput, Rect, TextureId, vec2};
use glam::{DQuat, DVec3};
use std::collections::HashMap;
use std::sync::Arc;
use vx_core::Pose;
use vx_engine::ship::physics::{Controls, FlightMode, LegState, ShipState, ThrusterState};

use super::*;
use crate::ships::cockpit_shell::SHEET;

fn state() -> ShipState {
    ShipState {
        pose: Pose::body_fixed(DVec3::ZERO, DQuat::IDENTITY),
        velocity_m_s: DVec3::ZERO,
        spin_rad_s: DVec3::ZERO,
        felt_m_s2: DVec3::ZERO,
        thrusters: vec![
            ThrusterState {
                thrust: 0.5,
                swing_rad: 0.0
            };
            4
        ],
        legs: vec![
            LegState {
                out: 1.0,
                pressed_m: 0.0,
                on_ground: true
            };
            4
        ],
        fuel_kg: 3400.0,
        cargo_kg: 0.0,
        mass_kg: 38_400.0,
        centre_of_mass_m: DVec3::ZERO,
        mode: FlightMode::Hover,
        hull_on_ground: false,
        afloat: 0.0,
        height_m: 0.0,
        asleep: false,
        waits_for_ground: false,
        touchdown_m_s: 0.0,
        touchdowns: 0,
        too_steep: false,
        course: None,
        course_end: None,
    }
}

fn aux() -> Aux {
    Aux {
        fuel_capacity_kg: 5000.0,
        turret_out: 0.0,
        door_open: false,
        heat: 0.2,
    }
}

fn read(s: &ShipState, c: &Controls, h: f64, a: &Aux) -> Readings {
    Readings::from(
        s,
        c,
        DVec3::Y,
        DVec3::NEG_Z,
        h,
        a,
        &mut HeadingHold::default(),
    )
}

#[test]
fn level_ship_reads_zero_attitude_and_north() {
    let r = read(&state(), &Controls::default(), 3.0, &aux());
    assert!(r.pitch_rad.abs() < 1e-9 && r.roll_rad.abs() < 1e-9 && r.heading_rad.abs() < 1e-9);
}

#[test]
fn pitch_roll_and_heading_have_the_signs_of_flight() {
    let deg = f64::to_radians;
    let mut s = state();
    s.pose.orientation = DQuat::from_rotation_x(deg(10.0));
    let r = read(&s, &Controls::default(), 3.0, &aux());
    assert!(
        (r.pitch_rad - deg(10.0)).abs() < 1e-9,
        "nose up is positive"
    );
    assert!(r.roll_rad.abs() < 1e-9);
    // Starboard wing down: the right axis points below the horizon.
    s.pose.orientation = DQuat::from_rotation_z(deg(-20.0));
    let r = read(&s, &Controls::default(), 3.0, &aux());
    assert!(
        (r.roll_rad - deg(20.0)).abs() < 1e-9,
        "wing down is positive"
    );
    assert!(r.pitch_rad.abs() < 1e-9);
    // Turned to starboard from north: east.
    s.pose.orientation = DQuat::from_rotation_y(deg(-90.0));
    let r = read(&s, &Controls::default(), 3.0, &aux());
    assert!((r.heading_rad - deg(90.0)).abs() < 1e-9);
    // Upside down: roll about 180 degrees, not folded back.
    s.pose.orientation = DQuat::from_rotation_z(deg(180.0));
    let r = read(&s, &Controls::default(), 3.0, &aux());
    assert!((r.roll_rad.abs() - deg(180.0)).abs() < 1e-9);
}

#[test]
fn numbers_hold_in_whole_steps() {
    let mut s = state();
    s.velocity_m_s = DVec3::new(3.0, 0.3, 4.0);
    let r = read(&s, &Controls::default(), 3.4, &aux());
    assert_eq!(r.speed_m_s, 5.0, "ground speed leaves the climb out");
    assert_eq!(r.climb_m_s, 0.0, "inside the dead band");
    assert_eq!(r.height_m, 3.0);
    assert_eq!(
        read(&s, &Controls::default(), 101.9, &aux()).height_m,
        100.0
    );
    assert_eq!(
        read(&s, &Controls::default(), 103.0, &aux()).height_m,
        105.0
    );
    s.velocity_m_s = DVec3::new(0.0, -2.6, 0.0);
    assert_eq!(read(&s, &Controls::default(), 3.0, &aux()).climb_m_s, -3.0);
}

#[test]
fn heat_follows_thrust_over_twenty_seconds() {
    let mut h = HeatEase::default();
    for _ in 0..(20 * 60) {
        h.step(1.0, 1.0 / 60.0);
    }
    assert!((h.value - (1.0 - (-1.0f64).exp())).abs() < 1e-6);
    for _ in 0..(300 * 60) {
        h.step(1.0, 1.0 / 60.0);
    }
    assert!(h.value > 0.999);
    assert!((mean_thrust(&state()) - 0.5).abs() < 1e-12);
}

#[test]
fn lights_come_from_the_state() {
    let mut s = state();
    let c = Controls {
        engines: true,
        ..Controls::default()
    };
    let on = |r: &Readings| r.lights().map(|l| l.1);
    // ENGINES, FLIGHT COMPUTER, GEAR DOWN, BALL OUT, LOW FUEL, ENGINE HOT, HEAVY LOAD, DOOR OPEN
    assert_eq!(
        on(&read(&s, &c, 3.0, &aux())),
        [true, true, true, false, false, false, false, false]
    );
    s.fuel_kg = 500.0;
    s.cargo_kg = 12_000.0;
    s.legs.iter_mut().for_each(|l| l.out = 0.0);
    let a = Aux {
        turret_out: 1.0,
        door_open: true,
        heat: 0.9,
        ..aux()
    };
    assert_eq!(
        on(&read(&s, &Controls::default(), 3.0, &a)),
        [false, true, false, true, true, true, true, true]
    );
}

#[test]
fn heading_is_held_near_the_vertical() {
    let mut hold = HeadingHold::default();
    let mut s = state();
    let c = Controls::default();
    let go = |s: &ShipState, hold: &mut HeadingHold| {
        Readings::from(s, &c, DVec3::Y, DVec3::NEG_Z, 3.0, &aux(), hold)
    };
    s.pose.orientation = DQuat::from_rotation_y(-1.0) * DQuat::from_rotation_x(0.5);
    let before = go(&s, &mut hold).heading_rad;
    assert!((before - 1.0).abs() < 1e-3);
    // Nose 87 degrees up, turned elsewhere: the heading stays.
    s.pose.orientation = DQuat::from_rotation_y(-2.0) * DQuat::from_rotation_x(87f64.to_radians());
    assert_eq!(go(&s, &mut hold).heading_rad, before);
    s.pose.orientation = DQuat::from_rotation_y(-2.0) * DQuat::from_rotation_x(80f64.to_radians());
    assert!((go(&s, &mut hold).heading_rad - 2.0).abs() < 1e-3);
}

#[test]
fn angles_come_in_tenths_of_a_degree() {
    let mut s = state();
    s.pose.orientation = DQuat::from_rotation_x(0.1000);
    let a = read(&s, &Controls::default(), 3.0, &aux());
    s.pose.orientation = DQuat::from_rotation_x(0.1001);
    assert_eq!(a, read(&s, &Controls::default(), 3.0, &aux()));
}

#[test]
fn speed_dial_reaches_the_boost_speed() {
    let mut s = state();
    s.velocity_m_s = DVec3::new(0.0, 0.0, -180.0);
    let r = read(&s, &Controls::default(), 3.0, &aux());
    assert_eq!(r.speed_m_s, 180.0);
    assert!(
        r.speed_m_s / SPEED_MAX_M_S < 1.0,
        "the needle is not pegged"
    );
}

/// Cost of one frame of drawing and tessellating, for the number in the report:
/// `tools/dev cargo test --profile fast -p vx_game sheet_cost -- --ignored --nocapture`.
#[test]
#[ignore = "prints a measurement"]
fn sheet_cost() {
    let states = three_states();
    let ctx = Context::default();
    let frame = |r: &Readings| {
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(2048.0, 1024.0))),
            ..RawInput::default()
        };
        let out = ctx.run_pass(input, |ctx| {
            draw(&ctx.layer_painter(LayerId::background()), r)
        });
        let n = ctx.tessellate(out.shapes, 1.0).len();
        out.textures_delta.free.len() + n
    };
    for r in &states {
        frame(r);
    }
    for (k, r) in states.iter().enumerate() {
        let t = std::time::Instant::now();
        for _ in 0..200 {
            frame(r);
        }
        println!(
            "sheet {k}: {:.3} ms per frame",
            t.elapsed().as_secs_f64() * 5.0
        );
    }
}

fn run_sheet(r: &Readings) -> (egui::FullOutput, Context) {
    let ctx = Context::default();
    let input = RawInput {
        screen_rect: Some(Rect::from_min_size(
            Pos2::ZERO,
            vec2(SHEET[0] as f32, SHEET[1] as f32),
        )),
        ..RawInput::default()
    };
    let out = ctx.run_pass(input, |ctx| {
        let p = ctx.layer_painter(LayerId::background());
        draw(&p, r);
    });
    (out, ctx)
}

fn three_states() -> Vec<Readings> {
    let mut s = state();
    let parked = read(&s, &Controls::default(), 0.0, &aux());
    s.pose.orientation =
        DQuat::from_rotation_y(-1.2) * DQuat::from_rotation_x(0.2) * DQuat::from_rotation_z(-0.35);
    s.velocity_m_s = DVec3::new(18.0, 4.0, -22.0);
    s.cargo_kg = 12_000.0;
    s.mass_kg = 50_400.0;
    s.fuel_kg = 3400.0;
    s.legs.iter_mut().for_each(|l| l.out = 0.0);
    let c = Controls {
        engines: true,
        ..Controls::default()
    };
    let flying = read(
        &s,
        &c,
        142.0,
        &Aux {
            turret_out: 1.0,
            heat: 0.55,
            ..aux()
        },
    );
    s.pose.orientation = DQuat::from_rotation_x(-1.0) * DQuat::from_rotation_z(2.6);
    s.velocity_m_s = DVec3::new(0.0, -9.0, 50.0);
    s.fuel_kg = 400.0;
    let c = Controls {
        engines: true,
        computer: false,
        ..Controls::default()
    };
    let wild = read(
        &s,
        &c,
        4321.0,
        &Aux {
            heat: 0.95,
            door_open: true,
            ..aux()
        },
    );
    vec![parked, flying, wild]
}

#[test]
fn every_shape_stays_in_its_own_rectangle() {
    for r in three_states() {
        let (out, _ctx) = run_sheet(&r);
        let rects: Vec<Rect> = SCREENS
            .iter()
            .map(|(_, [l, t, w, h])| {
                Rect::from_min_size(Pos2::new(*l as f32, *t as f32), vec2(*w as f32, *h as f32))
            })
            .collect();
        assert!(out.shapes.len() > 500);
        for cs in &out.shapes {
            assert!(
                rects.contains(&cs.clip_rect),
                "clip {:?} is no screen",
                cs.clip_rect
            );
            let b = cs.shape.visual_bounding_rect();
            assert!(
                !b.is_finite() || cs.clip_rect.expand(0.5).contains_rect(b),
                "{b:?} leaves {:?}",
                cs.clip_rect
            );
        }
        out.drop_without_applying_deltas();
    }
}

/// Software rasteriser of egui's triangles, enough to look at the sheet.
fn rasterise(ctx: &Context, out: egui::FullOutput) -> Vec<u8> {
    let mut tex: HashMap<TextureId, Arc<egui::ColorImage>> = HashMap::new();
    for (id, deltas) in &out.textures_delta.set {
        for d in deltas {
            let egui::ImageData::Color(img) = &d.image;
            assert!(d.pos.is_none(), "the first frame sets whole textures");
            tex.insert(*id, img.clone());
        }
    }
    let (w, h) = (SHEET[0] as usize, SHEET[1] as usize);
    let mut px = vec![[0.04f32, 0.035, 0.03, 1.0]; w * h];
    for prim in ctx.tessellate(out.shapes, 1.0) {
        let egui::epaint::Primitive::Mesh(m) = prim.primitive else {
            continue;
        };
        let img = &tex[&m.texture_id];
        let clip = prim.clip_rect;
        for t in m.indices.chunks(3) {
            let v = [
                m.vertices[t[0] as usize],
                m.vertices[t[1] as usize],
                m.vertices[t[2] as usize],
            ];
            let (min, max) = (
                v.iter()
                    .fold(Pos2::new(f32::MAX, f32::MAX), |a, v| a.min(v.pos)),
                v.iter()
                    .fold(Pos2::new(f32::MIN, f32::MIN), |a, v| a.max(v.pos)),
            );
            let (x0, x1) = (
                min.x.max(clip.min.x).floor().max(0.0) as usize,
                (max.x.min(clip.max.x).ceil() as usize).min(w),
            );
            let (y0, y1) = (
                min.y.max(clip.min.y).floor().max(0.0) as usize,
                (max.y.min(clip.max.y).ceil() as usize).min(h),
            );
            let area = (v[1].pos - v[0].pos).x * (v[2].pos - v[0].pos).y
                - (v[2].pos - v[0].pos).x * (v[1].pos - v[0].pos).y;
            if area.abs() < 1e-9 {
                continue;
            }
            for y in y0..y1 {
                for x in x0..x1 {
                    let q = Pos2::new(x as f32 + 0.5, y as f32 + 0.5);
                    let e =
                        |a: Pos2, b: Pos2| (b.x - a.x) * (q.y - a.y) - (b.y - a.y) * (q.x - a.x);
                    let l = [
                        e(v[1].pos, v[2].pos) / area,
                        e(v[2].pos, v[0].pos) / area,
                        e(v[0].pos, v[1].pos) / area,
                    ];
                    if l.iter().any(|&l| l < -1e-4) {
                        continue;
                    }
                    let uv = v[0].uv.to_vec2() * l[0]
                        + v[1].uv.to_vec2() * l[1]
                        + v[2].uv.to_vec2() * l[2];
                    let tx = ((uv.x * img.size[0] as f32) as usize).min(img.size[0] - 1);
                    let ty = ((uv.y * img.size[1] as f32) as usize).min(img.size[1] - 1);
                    let tc: Color32 = img.pixels[ty * img.size[0] + tx];
                    let mut c = [0.0f32; 4];
                    for (k, ch) in c.iter_mut().enumerate() {
                        let vc: f32 = (0..3).map(|n| l[n] * v[n].color.to_array()[k] as f32).sum();
                        *ch = tc.to_array()[k] as f32 / 255.0 * vc / 255.0;
                    }
                    let d = &mut px[y * w + x];
                    for k in 0..4 {
                        d[k] = c[k] + d[k] * (1.0 - c[3]);
                    }
                }
            }
        }
    }
    let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
    for p in px {
        ppm.extend(
            p[..3]
                .iter()
                .map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8),
        );
    }
    ppm
}

/// Writes `sheet-0.ppm` to 2 into the folder named by `VX_COCKPIT_PICTURES`, for looking at.
#[test]
fn sheet_pictures() {
    let Ok(dir) = std::env::var("VX_COCKPIT_PICTURES") else {
        return;
    };
    for (n, r) in three_states().iter().enumerate() {
        let (out, ctx) = run_sheet(r);
        std::fs::write(format!("{dir}/sheet-{n}.ppm"), rasterise(&ctx, out)).unwrap();
    }
}
