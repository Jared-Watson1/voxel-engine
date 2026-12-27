//! Ships far beyond the speeds of a low flight: the ground they wait for and what they cost the
//! main thread.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use glam::DVec3;
use vx_core::{CancelToken, PlanetParams, Priority, WorldConfig};
use vx_physics::Course;
use vx_universe::SystemConfig;
use vx_worldgen::{AtlasProgress, PlanetAtlas};

use super::tests::Rig;
use crate::app::motion::run_steps;
use crate::control::geometry::radial_up;
use crate::control::player::STEP_S;
use crate::scene::PlanetScene;
use crate::scene::tests::scene_of;
use crate::scene::world::STAGE_SHIP_GROUND;
use crate::ship::testship::flying_ship;
use crate::ship::{level_pose, load};

/// A smooth planet of 300 km with nothing resident.
pub(in crate::ship) fn wide_scene() -> PlanetScene {
    let mut params = PlanetParams {
        radius_km: 300.0,
        ..PlanetParams::default()
    };
    params.atlas.cells_per_face = 64;
    let config = WorldConfig::default();
    scene_of(
        config,
        params,
        PlanetAtlas::placeholder(config.seed, &params),
        2,
    )
}

/// Turns the ship's velocity, its pose as it is.
fn send(rig: &mut Rig, velocity_m_s: DVec3) {
    let pose = rig.state().pose;
    let flown = rig.ships.get(rig.id).unwrap().flown.unwrap();
    rig.ships.physics.place(flown, pose, velocity_m_s);
}

/// The jobs get no time at all here.
#[test]
fn a_fast_ship_is_not_held_for_ground_it_cannot_touch() {
    let mut rig = Rig::over(wide_scene(), flying_ship, 5_000.0);
    let start = rig.state().pose.position_m;
    let way = start.normalize().any_orthonormal_vector();
    for frame in 0..90 {
        let up = radial_up(rig.state().pose.position_m);
        send(&mut rig, (way - up * way.dot(up)).normalize() * 1_500.0);
        for step in 0..8 {
            rig.steps(1);
            assert!(!rig.state().waits_for_ground, "frame {frame}, step {step}");
        }
    }
    let flown_m = rig.state().pose.position_m.distance(start);
    assert!(flown_m > 8_900.0, "{flown_m}");
}

/// The greatest sink rate of D93 at a height over the ground, for 20 m/s near the ground and
/// 20 m/s² high up, and slower for the last metres.
fn most_sink_m_s(height_m: f64) -> f64 {
    if height_m > 1_000.0 {
        (120.0_f64.powi(2) + 20.0 * (height_m - 1_000.0)).sqrt()
    } else {
        let high = ((height_m - 200.0) / 800.0).max(0.0);
        (20.0 + 100.0 * high).min(1.0 + 0.5 * height_m)
    }
}

/// Down from 5 km as fast as the flight computer may. From where a ship first asks for ground on,
/// the jobs get half the time that they have in a game.
#[test]
fn ground_is_there_on_arrival() {
    let mut rig = Rig::over(wide_scene(), flying_ship, 5_000.0);
    let way = rig.up.any_orthonormal_vector();
    let mut paced: Option<(Instant, u32)> = None;
    let (mut held, mut on_surface, mut steps) = (0, 0, 0_u32);
    while rig.height_m() > 6.0 {
        let height_m = rig.height_m();
        let up = radial_up(rig.state().pose.position_m);
        let level = (way - up * way.dot(up)).normalize();
        let speed = if height_m > 200.0 {
            (height_m / 5.0).max(120.0)
        } else {
            25.0
        };
        send(&mut rig, level * speed - up * most_sink_m_s(height_m));
        if height_m < 2_500.0 {
            let (begin, first) = *paced.get_or_insert((Instant::now(), steps));
            let due = Duration::from_secs_f64(0.5 * f64::from(steps - first) * STEP_S);
            std::thread::sleep(due.saturating_sub(begin.elapsed()));
        }
        for _ in 0..8 {
            rig.steps(1);
            steps += 1;
            if rig.state().waits_for_ground {
                held += 1;
                println!("held {:.0} m up", rig.height_m());
            }
            let place = rig.ships.get(rig.id).unwrap().place(DVec3::ZERO).unwrap();
            let terrain = rig.scene.as_ref().unwrap().terrain();
            on_surface += u32::from(rig.ships.ground.reaches_surface(&place, &terrain));
        }
        assert!(steps < 20_000, "{height_m} m up");
    }
    println!("down in {steps} steps, {held} held, {on_surface} in chunks of the surface");
    assert_eq!(held, 0);
    assert!(on_surface > 0);
}

#[test]
fn a_ship_that_comes_down_is_held_while_the_jobs_are_blocked() {
    let mut rig = Rig::over(wide_scene(), flying_ship, 80.0);
    rig.lift_off();
    let blocked = Arc::new(AtomicBool::new(true));
    {
        let terrain = rig.scene.as_ref().unwrap().terrain();
        for _ in 0..terrain.jobs.worker_count() {
            let blocked = Arc::clone(&blocked);
            let wait = move |_: &CancelToken| {
                while blocked.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(1));
                }
            };
            let first = Priority::EDIT;
            (terrain.jobs).spawn(STAGE_SHIP_GROUND, first, CancelToken::new(), wait);
        }
        // The patches on the way were asked for before.
        std::thread::sleep(Duration::from_millis(200));
    }
    let down = -rig.up * 100.0;
    send(&mut rig, down);
    let mut steps = 0;
    while !rig.state().waits_for_ground {
        rig.steps(1);
        steps += 1;
        assert!(steps < 1_200 && rig.height_m() > 0.0, "fell through");
    }
    let (pose, velocity) = (rig.state().pose, rig.state().velocity_m_s);
    println!(
        "held {:.1} m up at {:.0} m/s",
        rig.height_m(),
        velocity.length()
    );
    rig.steps(500);
    assert_eq!(rig.state().pose, pose);
    blocked.store(false, Ordering::Release);
    rig.until("on its way", |r| !r.state().waits_for_ground);
    assert!(rig.state().velocity_m_s.distance(velocity) < 1.0);
    rig.until("on the ground", |r| r.state().touchdowns > 0);
    assert!(rig.height_m() > -1.0, "{}", rig.height_m());
}

fn assets() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets"))
}

/// The shipped world, its atlas from the cache or built.
fn shipped_scene() -> PlanetScene {
    let read = |name: &str| std::fs::read_to_string(assets().join("config").join(name)).unwrap();
    let config = WorldConfig::from_ron_str(&read("world.ron")).unwrap();
    let system = SystemConfig::from_ron_str(&read("system.ron")).unwrap();
    let params = system.planet.params;
    let dir = PlanetAtlas::default_cache_dir();
    let progress = AtlasProgress::default();
    let (atlas, _) = PlanetAtlas::load_or_build(dir.as_deref(), config.seed, &params, 8, &progress);
    scene_of(config, params, atlas, 6)
}

/// How often this thread was put off its processor by others (Linux; 0 elsewhere).
fn times_put_off() -> u64 {
    let status = std::fs::read_to_string("/proc/thread-self/status").unwrap_or_default();
    let count = (status.lines()).find_map(|l| l.strip_prefix("nonvoluntary_ctxt_switches:"));
    count.and_then(|n| n.trim().parse().ok()).unwrap_or(0)
}

/// Frames of 1/60 s of the hauler in the air over a river valley where nothing was generated yet,
/// two seconds each, in real time. Frames in which another program took the processor are counted
/// apart.
#[test]
#[ignore = "a measurement, on the shipped world and a quiet machine"]
fn what_a_fast_ship_costs_a_frame() {
    let hauler = || load(&assets().join("models/hauler")).unwrap();
    let mut rig = Rig::over(shipped_scene(), hauler, 250.0);
    rig.lift_off();
    for (speed_m_s, turn) in [90.0, 180.0, 1_000.0]
        .into_iter()
        .flat_map(|v| [(v, 0.0), (v, 1.0)])
    {
        let up = rig.up;
        let sampler = Arc::clone(rig.scene.as_ref().unwrap().sampler());
        sampler.clear_height_cache();
        let ground_m = sampler.radius_m() + sampler.height_m(up);
        let pose = level_pose(up * (ground_m + 250.0), up.any_orthonormal_vector());
        rig.launch(pose, pose.dir_out(DVec3::NEG_Z) * speed_m_s);
        let controls = rig.ships.controls_mut(rig.id).unwrap();
        (controls.engines, controls.gear_down, controls.boost) = (true, false, true);
        (controls.ahead, controls.turn) = (1.0, turn);
        rig.lift_off();
        // What came before is no part of the first frame.
        rig.ships.draws(DVec3::ZERO);
        let (mut frames, mut put_off) = (Vec::new(), Vec::new());
        let begin = Instant::now();
        for frame in 1..=240_u32 {
            let before = times_put_off();
            run_steps(&mut rig, 2.0 * STEP_S);
            rig.ships.draws(DVec3::ZERO);
            let to = if times_put_off() == before {
                &mut frames
            } else {
                &mut put_off
            };
            to.push(rig.ships.stats().spent);
            let due = Duration::from_secs_f64(f64::from(frame) / 60.0);
            std::thread::sleep(due.saturating_sub(begin.elapsed()));
        }
        let show = |what: &str, of: &dyn Fn(&crate::ship::Spent) -> f64| {
            let mut ms: Vec<f64> = frames.iter().map(of).collect();
            ms.sort_by(f64::total_cmp);
            let at = |share: f64| ms[(share * (ms.len() - 1) as f64) as usize];
            let (half, most) = (at(0.5), at(0.99));
            println!(
                "  {what}: median {half:.3}, 99 of 100 {most:.3}, max {:.3} ms",
                at(1.0)
            );
        };
        let over = frames.iter().filter(|f| f.main_ms > 1.0).count();
        println!(
            "{speed_m_s} m/s, turn {turn}: {} frames, {over} over 1 ms, {} put off",
            frames.len(),
            put_off.len()
        );
        show("all", &|f| f.main_ms);
        show("physics", &|f| f.step_ms);
        show("ground", &|f| f.ground_ms);
    }
}

/// The hauler by courses from a river valley into an orbit and home, in frames of 1/60 s as fast as
/// they come: what the plans cost, and the frames that cost most.
#[test]
#[ignore = "a measurement, on the shipped world and a quiet machine"]
fn what_a_course_costs_a_frame() {
    let hauler = || load(&assets().join("models/hauler")).unwrap();
    let mut rig = Rig::over(shipped_scene(), hauler, 3.0);
    println!(
        "taken in, without the copies: {:.3} ms in the longest frame",
        rig.ships.stats().upload_ms_max
    );
    rig.ships.watch_waits(true);
    rig.until("asleep", |r| r.state().asleep);
    let home = rig.state().pose;
    let bow = home.dir_out(DVec3::NEG_Z);
    let to_orbit = Course::Orbit { height_m: 48_000.0 };
    let to_home = Course::Land {
        at_m: home.position_m,
        ahead: bow,
    };
    for (name, course, steps) in [
        ("to orbit", to_orbit, 2),
        ("home", to_home, 2),
        ("to orbit, 8 steps", to_orbit, 8),
        ("home, 8 steps", to_home, 8),
    ] {
        (rig.scene.as_ref().unwrap().sampler()).clear_height_cache();
        rig.ships.draws(DVec3::ZERO);
        rig.ships.set_course(rig.id, course).unwrap();
        rig.ships.draws(DVec3::ZERO);
        println!("{name}: set in {:.3} ms", rig.ships.stats().spent.plan_ms);
        let (mut frames, mut put_off) = (Vec::new(), Vec::new());
        while rig.ships.course(rig.id).is_some() {
            let before = times_put_off();
            run_steps(&mut rig, f64::from(steps) * STEP_S);
            rig.ships.draws(DVec3::ZERO);
            if times_put_off() == before {
                frames.push((rig.height_m(), rig.ships.stats().spent));
            } else {
                let spent = rig.ships.stats().spent;
                put_off.push((
                    spent.main_ms,
                    spent.main_ms - spent.waited_ms.unwrap_or(0.0),
                ));
            }
            if rig.state().waits_for_ground {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let over = frames.iter().filter(|(_, f)| f.main_ms > 1.0).count();
        println!(
            "  {:?}, {} frames, {over} over 1 ms, {} put off",
            rig.ships.course_over(rig.id),
            frames.len(),
            put_off.len()
        );
        put_off.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (ms, own_ms) in put_off.iter().take(4) {
            println!("  put off: {ms:.3} ms, without the wait {own_ms:.3}");
        }
        frames.sort_by(|a, b| b.1.main_ms.total_cmp(&a.1.main_ms));
        println!("  median {:.3} ms", frames[frames.len() / 2].1.main_ms);
        for (height_m, f) in &frames[..6] {
            println!(
                "  {height_m:.0} m up: {:.3} ms, steps {:.3}, ground {:.3}, plan {:.3}, rest {:.3}",
                f.main_ms,
                f.step_ms,
                f.ground_ms,
                f.plan_ms,
                f.rest_ms()
            );
        }
    }
}

/// What a press on the key of a course costs: the plan alone, with the heights of the way made
/// anew and with those there are. A ship plans once more when it leaves.
#[test]
#[ignore = "a measurement, on the shipped world and a quiet machine"]
fn what_a_plan_costs() {
    for top_m_s in [None, Some(100.0), Some(60.0)] {
        let hauler = move || {
            let mut model = load(&assets().join("models/hauler")).unwrap();
            if let (Some(top_m_s), Some(fast)) = (top_m_s, &mut model.physics.handling.fast) {
                fast.top_m_s = top_m_s;
            }
            model
        };
        let mut rig = Rig::over(shipped_scene(), hauler, 3.0);
        rig.until("asleep", |r| r.state().asleep);
        let home = rig.state().pose;
        let globe = rig.scene.as_ref().unwrap().terrain().globe();
        let spin = globe.spin_rad_s;
        let still_m = (globe.mu_m3_s2 / spin.length_squared()).cbrt();
        let out = (home.position_m * DVec3::new(1.0, 0.0, 1.0)).normalize();
        let east = spin.cross(out).normalize();
        let berth = level_pose(out * still_m, east);
        let to_berth = Course::Meet {
            pose: berth,
            from_m: DVec3::Y * 100.0,
        };
        let low = level_pose(out * (globe.radius_m + 48_000.0), east);
        let r = low.position_m.length();
        let round = east * (globe.mu_m3_s2 / r).sqrt() - spin.cross(low.position_m);
        let to_orbit = Course::Orbit { height_m: 48_000.0 };
        let to_home = Course::Land {
            at_m: home.position_m,
            ahead: home.dir_out(DVec3::NEG_Z),
        };
        println!("top speed {top_m_s:?}");
        for (name, from, velocity, course) in [
            ("ground to orbit", home, DVec3::ZERO, to_orbit),
            ("ground to berth", home, DVec3::ZERO, to_berth),
            ("orbit to berth", low, round, to_berth),
            ("berth to valley", berth, DVec3::ZERO, to_home),
        ] {
            rig.launch(from, velocity);
            let mut press = |clears: bool| {
                if clears {
                    (rig.scene.as_ref().unwrap().sampler()).clear_height_cache();
                }
                let begin = Instant::now();
                let answer = rig.ships.set_course(rig.id, course);
                let ms = begin.elapsed().as_secs_f64() * 1000.0;
                rig.ships.end_course(rig.id);
                (ms, answer)
            };
            let (first_ms, answer) = press(true);
            let half = |clears: bool, press: &mut dyn FnMut(bool) -> f64| {
                let mut ms: Vec<f64> = (0..21).map(|_| press(clears)).collect();
                ms.sort_by(f64::total_cmp);
                (ms[10], ms[20])
            };
            let mut timed = |clears: bool| press(clears).0;
            let (anew, most) = half(true, &mut timed);
            let (warm, _) = half(false, &mut timed);
            println!(
                "  {name}: first {first_ms:.3}, anew {anew:.3} (max {most:.3}), warm {warm:.3} ms, \
                 {answer:?}"
            );
        }
    }
}
