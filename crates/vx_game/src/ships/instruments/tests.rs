use egui::{Color32, Context, LayerId, Pos2, RawInput, Rect, TextureId, vec2};
use glam::{DQuat, DVec3};
use std::collections::HashMap;
use std::sync::Arc;
use vx_core::Pose;
use vx_engine::ship::physics::{Course, LegState, Phase, ThrusterState};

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
        thrust: 0.5,
        orbit: None,
        lowest_point_m: None,
        course: None,
    }
}

fn read(s: &ShipState, c: &Controls, h: f64, a: &Aux) -> Readings {
    Readings::from(s, c, DVec3::Y, DVec3::NEG_Z, h, a, &mut Held::default())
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
}

#[test]
fn lights_come_from_the_state() {
    let mut s = state();
    let c = Controls {
        engines: true,
        ..Controls::default()
    };
    let on = |r: &Readings| r.lights().map(|l| l.1);
    // ENGINES, COMPUTER, GEAR DOWN, BALL OUT, LOW FUEL, ENGINE HOT, HEAVY LOAD, DOOR OPEN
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
    let mut hold = Held::default();
    let mut s = state();
    let c = Controls::default();
    let go = |s: &ShipState, hold: &mut Held| {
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

/// The ship at a speed over the ground and a height, read by instruments that keep their ranges.
fn at_speed(held: &mut Held, speed_m_s: f64, climb_m_s: f64, height_m: f64) -> Readings {
    let mut s = state();
    s.velocity_m_s = DVec3::new(0.0, climb_m_s, -speed_m_s);
    let c = Controls::default();
    Readings::from(&s, &c, DVec3::Y, DVec3::NEG_Z, height_m, &aux(), held)
}

#[test]
fn a_dial_steps_its_range_once_and_does_not_flicker() {
    for (ranges, unit) in [
        (SPEED_RANGES_M_S, 0),
        (HEIGHT_RANGES_M, 1),
        (CLIMB_RANGES_M_S, 2),
    ] {
        let mut held = Held::default();
        let mut show = |value: f64| {
            let of = |n: usize| if n == unit { value } else { 0.0 };
            let r = at_speed(&mut held, of(0), of(2), of(1)).ranges;
            [r.speed, r.height, r.climb][unit]
        };
        // Up through the first change, then to and fro across it.
        let (up, down) = (0.95 * ranges[0], 0.8 * ranges[0]);
        assert_eq!(show(0.93 * ranges[0]), 0);
        assert_eq!(show(up), 1);
        for _ in 0..5 {
            assert_eq!(show(up * 0.95), 1);
            assert_eq!(show(up * 1.05), 1);
        }
        assert_eq!(show(down), 1);
        assert_eq!(show(0.7 * ranges[0]), 0);
        assert_eq!(show(up * 0.95), 0);
        // A jump goes the whole way at once.
        assert_eq!(show(ranges[2] * 0.99), 2);
        assert_eq!(show(0.8 * ranges[1]), 2);
        assert_eq!(show(0.7 * ranges[1]), 1);
        assert_eq!(show(0.0), 0);
    }
}

#[test]
fn the_dials_name_their_range_and_count_in_it() {
    let mut held = Held::default();
    let mut show = |speed, climb, height| {
        let r = at_speed(&mut held, speed, climb, height);
        let of = |d: Dial| (d.range, d.num);
        [speed_dial(&r), climb_dial(&r), height_dial(&r)].map(of)
    };
    let text = |d: [(&str, &str); 3]| d.map(|(a, b)| (a.to_owned(), b.to_owned()));
    assert_eq!(
        show(90.0, -3.0, 142.0),
        text([
            ("0-200 M/S", "090"),
            ("\u{b1}10 M/S", "-03"),
            ("0-400 M", "140")
        ])
    );
    assert_eq!(
        show(1612.0, 64.0, 5234.0),
        text([
            ("0-2000 M/S", "1610"),
            ("\u{b1}100 M/S", "+64"),
            ("0-40 KM", "05.23")
        ])
    );
    assert_eq!(
        show(3790.0, 402.0, 361_840.0),
        text([
            ("0-6000 M/S", "3790"),
            ("\u{b1}1000 M/S", "+400"),
            ("0-400 KM", "361.8")
        ])
    );
}

#[test]
fn thrust_is_that_of_the_main_engines() {
    let assets = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets");
    let model = vx_engine::ship::load(&crate::ships::hauler_path(&assets)).unwrap();
    let mut s = state();
    s.thrusters = vec![ThrusterState::default(); model.physics.thrusters.len()];
    for (t, engine) in s.thrusters.iter_mut().zip(&model.physics.thrusters) {
        t.thrust = if engine.main { 1.0 } else { 0.0 };
    }
    assert_eq!(mean_thrust(&model.physics.thrusters, &s), 1.0);
}

/// Full by hand is all that the keys may use, and full on a course all there is.
#[test]
fn the_thrust_bar_is_full_at_what_the_ship_may_use() {
    let assets = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets");
    let model = vx_engine::ship::load(&crate::ships::hauler_path(&assets)).unwrap();
    let share = model.physics.handling.by_hand.thrust_share;
    assert!(share < 1.0);
    let mut s = state();
    let at = |thrust| ThrusterState {
        thrust,
        ..ThrusterState::default()
    };
    s.thrusters = vec![at(share); model.physics.thrusters.len()];
    assert!((thrust_shown(&model.physics, &s) - 1.0).abs() < 1e-9);
    let lights = |desc: &ShipDesc, s: &ShipState| {
        let mut heat = HeatEase::default();
        for _ in 0..(120 * 60) {
            heat.step(thrust_shown(desc, s), 1.0 / 60.0);
        }
        let aux = Aux {
            heat: heat.value,
            ..aux()
        };
        read(s, &Controls::default(), 3.0, &aux).lights()[5]
    };
    assert_eq!(lights(&model.physics, &s).0, "ENGINE HOT");
    assert!(lights(&model.physics, &s).1);
    // Taken back from a course the engines come down from more.
    s.thrusters.fill(at(1.0));
    assert_eq!(thrust_shown(&model.physics, &s), 1.0);
    s.course = Some(Progress {
        course: Course::Orbit { height_m: 40_000.0 },
        phase: Phase::Go,
        left_s: 1.0,
        left_m: 1.0,
        done: 0.0,
    });
    s.thrusters.fill(at(share));
    assert!((thrust_shown(&model.physics, &s) - share).abs() < 1e-9);
    assert!(!lights(&model.physics, &s).1);
}

#[test]
fn the_green_screen_tells_the_course() {
    let on_course = |left| Aux {
        course: Some(CourseReading {
            name: "MAIN SHIP",
            phase: "TURN ROUND",
            left,
        }),
        ..aux()
    };
    let read_left = |left_m, left_s| {
        let left = Left::from(&Progress {
            course: Course::Orbit { height_m: 40_000.0 },
            phase: Phase::Go,
            left_s,
            left_m,
            done: 0.0,
        });
        read(&state(), &Controls::default(), 3.0, &on_course(Some(left)))
    };
    let r = read_left(412_300.0, 731.0);
    let text = screens::course_text(&r);
    assert_eq!(
        (text.by, text.name.as_str(), text.phase),
        ("AUTO", "MAIN SHIP", "TURN ROUND")
    );
    assert_eq!(r.lights()[1].0, "AUTOPILOT");
    for (left_m, left_s, way, time) in [
        (412_300.0, 731.0, "412 KM", "12 MIN"),
        (8_430.0, 7260.0, "8.4 KM", "2 H 01"),
        (38.0, 22.0, "40 M", "20 S"),
    ] {
        let text = screens::course_text(&read_left(left_m, left_s));
        assert_eq!(text.rows, [("WAY", way.into()), ("TIME", time.into())]);
    }
    let waits = read(&state(), &Controls::default(), 3.0, &on_course(None));
    let text = screens::course_text(&waits);
    assert!(text.rows.is_empty() && text.done_percent == Some(0));
    // On arrival the ship is the pilot's again while the screen still names the place.
    let there = on_course(Some(Left::NOTHING));
    let there = read(&state(), &Controls::default(), 3.0, &there);
    let text = screens::course_text(&there);
    assert_eq!((text.by, text.name.as_str()), ("BY HAND", "MAIN SHIP"));
    assert_eq!(there.lights()[1].0, "COMPUTER");
}

#[test]
fn the_panel_says_orbit_and_docked_and_no_course() {
    let c = Controls::default();
    let mut s = state();
    s.mode = FlightMode::Orbit;
    let a = Aux {
        orbit: Some(OrbitReading {
            height_m: 60_240.0,
            period_s: 1931.0,
        }),
        ..aux()
    };
    let r = read(&s, &c, 60_240.0, &a);
    assert_eq!((r.lights()[1].0, r.lights()[1].1), ("ORBIT", true));
    let text = screens::course_text(&r);
    assert_eq!(text.name, "ORBIT");
    assert_eq!(
        text.rows,
        [("HEIGHT", "60 KM".into()), ("PERIOD", "32 MIN".into())]
    );
    // Without numbers it still says so.
    let text = screens::course_text(&read(&s, &c, 60_240.0, &aux()));
    assert_eq!((text.name.as_str(), text.rows.len()), ("ORBIT", 0));

    s.mode = FlightMode::Docked;
    let r = read(&s, &c, 0.0, &aux());
    assert_eq!(
        (r.lights()[1].0, screens::course_text(&r).name.as_str()),
        ("DOCKED", "DOCKED")
    );

    s.mode = FlightMode::Fast;
    let low = |lowest_m| Aux {
        lowest_point_m: Some(lowest_m),
        ..aux()
    };
    let text = screens::course_text(&read(&s, &c, 3.0, &low(52_100.0)));
    assert_eq!((text.name.as_str(), text.by), ("NO COURSE", "BY HAND"));
    assert_eq!(text.rows, [("LOWEST", "52 KM".into())]);
    let text = screens::course_text(&read(&s, &c, 3.0, &low(-9.0e5)));
    assert_eq!(text.rows, [("LOWEST", "GROUND".into())]);
}

/// The ship on a course of which this share is done.
fn on_the_way(done: f64) -> Readings {
    let left = Left::from(&Progress {
        course: Course::Orbit { height_m: 40_000.0 },
        phase: Phase::Go,
        left_s: 7260.0,
        left_m: 412_300.0,
        done,
    });
    let a = Aux {
        course: Some(CourseReading {
            name: "MAIN SHIP",
            phase: "ON THE WAY",
            left: Some(left),
        }),
        ..aux()
    };
    read(&state(), &Controls::default(), 3.0, &a)
}

/// The width of what is filled of the bar on the green screen, in points of the sheet.
fn bar_width(r: &Readings) -> f32 {
    let (_, [l, t, w, h]) = SCREENS.into_iter().find(|s| s.0 == "map").unwrap();
    let screen = Rect::from_min_size(Pos2::new(l as f32, t as f32), vec2(w as f32, h as f32));
    let (out, _ctx) = run_sheet(r);
    let shapes = out.shapes.iter().filter(|s| s.clip_rect == screen);
    let filled = shapes.filter_map(|s| match &s.shape {
        egui::Shape::Rect(rect) if rect.fill == GREEN => Some(rect.rect.width()),
        _ => None,
    });
    let width = filled.sum();
    out.drop_without_applying_deltas();
    width
}

#[test]
fn the_bar_goes_from_nothing_to_all() {
    let steps = [
        (0.0, 0),
        (0.0099, 0),
        (0.095, 9),
        (0.425, 42),
        (0.9999, 99),
        (1.0, 100),
    ];
    let full = bar_width(&on_the_way(1.0));
    assert!(full > 50.0);
    for (done, percent) in steps {
        let r = on_the_way(done);
        assert_eq!(screens::course_text(&r).done_percent, Some(percent));
        let share = bar_width(&r) / full;
        assert!((share - f32::from(percent) / 100.0).abs() < 1.0e-3);
    }
    let no_course = read(&state(), &Controls::default(), 3.0, &aux());
    assert_eq!(screens::course_text(&no_course).done_percent, None);
    assert_eq!(bar_width(&no_course), 0.0);
}

/// A screen of the sheet without a drawing would show the bare texture.
#[test]
fn every_screen_of_the_sheet_has_a_drawing() {
    let (out, _ctx) = run_sheet(&some_states()[0]);
    for (name, [l, t, w, h]) in SCREENS {
        let rect = Rect::from_min_size(Pos2::new(l as f32, t as f32), vec2(w as f32, h as f32));
        let shapes = out.shapes.iter().filter(|s| s.clip_rect == rect);
        assert!(shapes.count() >= 2, "{name}");
    }
    out.drop_without_applying_deltas();
}

/// Cost of one frame of drawing and tessellating, for the number in the report:
/// `tools/dev cargo test --profile fast -p vx_game sheet_cost -- --ignored --nocapture`.
#[test]
#[ignore = "prints a measurement"]
fn sheet_cost() {
    let states = some_states();
    let ctx = Context::default();
    let frame = |r: &Readings| {
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(2048.0, 1024.0))),
            ..RawInput::default()
        };
        let out = ctx.run_pass(input, |ctx| {
            draw(
                &ctx.layer_painter(LayerId::background()),
                r,
                &Chart::default(),
            )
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
    run_sheet_with(r, |_| Chart::default())
}

/// The sheet with a chart that is made in the same frame.
fn run_sheet_with(r: &Readings, chart: impl Fn(&Context) -> Chart) -> (egui::FullOutput, Context) {
    let ctx = Context::default();
    let input = RawInput {
        screen_rect: Some(Rect::from_min_size(
            Pos2::ZERO,
            vec2(SHEET[0] as f32, SHEET[1] as f32),
        )),
        ..RawInput::default()
    };
    // It keeps its texture until the picture is drawn.
    let mut kept = Chart::default();
    let out = ctx.run_pass(input, |ctx| {
        kept = chart(ctx);
        let p = ctx.layer_painter(LayerId::background());
        draw(&p, r, &kept);
    });
    (out, ctx)
}

fn some_states() -> Vec<Readings> {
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
    let mut held = Held::default();
    let mut orbit = at_speed(&mut held, 3795.0, -120.0, 61_200.0);
    orbit.mode = FlightMode::Orbit;
    orbit.orbit = Some(OrbitReading {
        height_m: 61_000.0,
        period_s: 1920.0,
    });
    let mut trip = at_speed(&mut held, 1610.0, 320.0, 361_800.0);
    trip.course = Some(CourseReading {
        name: "DOCK",
        phase: "TURN ROUND",
        left: Some(Left {
            way_m: 218_000.0,
            time_s: 720.0,
            done_percent: 42,
        }),
    });
    vec![parked, flying, wild, orbit, trip]
}

/// Every kind of mark, as far out as they come, with a way and an orbit.
fn chart(ctx: &Context) -> Chart {
    use crate::map::{Place, Places};
    use vx_engine::hologram::HologramMap;
    const R: f64 = 3.0e5;
    let place = |x: f64, y: f64, r: f64| Place {
        at_m: DVec3::new(x, y, 1.0).normalize() * r * R,
        height_m: (r - 1.0) * R,
    };
    let round = |a: f64| DVec3::new(a.cos(), a.sin(), 0.2).normalize() * 1.2 * R;
    let places = Places {
        player: place(0.3, 0.4, 1.0),
        hauler: Some(place(-0.9, 0.2, 1.1)),
        valley_m: Some(place(0.5, -0.5, 1.0).at_m),
        main_ship: Some(place(3.0, 0.0, 100.0)),
        way_m: vec![place(0.3, 0.4, 1.0).at_m, place(3.0, 0.0, 100.0).at_m],
        orbit_m: (0..=96).map(|n| round(f64::from(n) / 15.28)).collect(),
    };
    let texel = |n: usize| match (n / 9 + n / 700) % 3 {
        0 => [10, 20, 60, 0],
        k => [90, 70 + 60 * k as u8, 60, 255],
    };
    let picture = HologramMap {
        size: 32,
        texels: (0..6 * 32 * 32).map(texel).collect(),
    };
    let mut chart = Chart::default();
    assert!(chart.update(ctx, &picture, &places.contents(), R));
    chart
}

#[test]
fn every_shape_stays_in_its_own_rectangle() {
    let shares = [0.0, 0.09, 0.42, 1.0].map(on_the_way);
    let with_chart = |r: Readings| [run_sheet(&r), run_sheet_with(&r, chart)];
    for (out, _ctx) in (some_states().into_iter().chain(shares)).flat_map(with_chart) {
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

/// Writes `sheet-0.ppm` and on into the folder named by `VX_COCKPIT_PICTURES`, for looking at.
#[test]
fn sheet_pictures() {
    let Ok(dir) = std::env::var("VX_COCKPIT_PICTURES") else {
        return;
    };
    for (n, r) in some_states().iter().enumerate() {
        let (out, ctx) = run_sheet(r);
        std::fs::write(format!("{dir}/sheet-{n}.ppm"), rasterise(&ctx, out)).unwrap();
    }
    let trip = some_states().pop().unwrap();
    let (out, ctx) = run_sheet_with(&trip, chart);
    std::fs::write(format!("{dir}/sheet-chart.ppm"), rasterise(&ctx, out)).unwrap();
}
