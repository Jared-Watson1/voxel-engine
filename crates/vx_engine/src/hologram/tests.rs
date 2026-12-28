use std::f64::consts::PI;

use vx_core::PlanetParams;
use vx_worldgen::surface_map::surface_map_texel_direction;
use vx_worldgen::{AtlasProgress, PlanetAtlas};

use super::*;
use crate::scene::world::STAGE_NAMES;

const DT_S: f64 = 1.0 / 60.0;
const WIDE: f32 = 16.0 / 9.0;
/// Of the cone under the globe in `hologram.wgsl`, in radii.
const CONE_FOOT: f32 = 2.15;

fn planet(seed: u64) -> Arc<PlanetSampler> {
    let mut params = PlanetParams::default().with_radius_km(300.0);
    params.atlas.cells_per_face = 64;
    let atlas = PlanetAtlas::placeholder(seed, &params);
    Arc::new(PlanetSampler::new(seed, &params, 1.0, Arc::new(atlas)))
}

/// Spread evenly over the sphere.
fn directions(count: u32) -> impl Iterator<Item = DVec3> {
    (0..count).map(move |n| {
        let y = 1.0 - 2.0 * (f64::from(n) + 0.5) / f64::from(count);
        let (sin, cos) = (f64::from(n) * PI * (3.0 - 5.0_f64.sqrt())).sin_cos();
        let level = (1.0 - y * y).sqrt();
        DVec3::new(level * cos, y, level * sin)
    })
}

/// Of the same picture, by the way the renderer reads it.
fn texel_at(picture: &HologramMap, dir: DVec3) -> ([u8; 4], DVec3) {
    let (face, u, v) = vx_worldgen::surface_map::surface_map_texel_of(dir, picture.size);
    let last = picture.size - 1;
    let (i, j) = ((u as u32).min(last), (v as u32).min(last));
    let index = (u32::from(face) * picture.size + j) * picture.size + i;
    let centre = surface_map_texel_direction(face, picture.size, i as i32, j as i32);
    (picture.texels[index as usize], centre)
}

/// Held open over a planet, with its picture there.
fn open() -> Hologram {
    let mut hologram = Hologram {
        radius_m: 3.0e5,
        picture: Some(HologramMap {
            size: 1,
            texels: vec![[0; 4]; 6],
        }),
        ..Hologram::default()
    };
    hologram.hold(true);
    for _ in 0..30 {
        hologram.update(DQuat::IDENTITY, None, WIDE, DT_S);
    }
    hologram
}

#[test]
fn the_picture_has_land_and_sea_where_the_planet_has_them() {
    let planet = planet(1);
    let picture = picture::make(&planet, 256, &CancelToken::new()).unwrap();
    assert_eq!(picture.texels.len(), 6 * 256 * 256);
    let mut land = 0;
    for dir in directions(200) {
        let (texel, dir) = texel_at(&picture, dir);
        let atlas = planet.atlas();
        let is_land = atlas.elevation_m(dir) > atlas.water_level_m(dir);
        assert_eq!(texel[3], if is_land { 255 } else { 0 }, "{dir}");
        land += u32::from(is_land);
    }
    assert!((20..180).contains(&land), "{land}");
}

#[test]
fn heights_are_squeezed() {
    let radius_m = 3.0e5;
    let at = |height_m: f64| squeezed(radius_m + height_m, radius_m);
    assert_eq!(at(0.0), 1.0);
    assert!((at(40.0e3) - 1.125).abs() < 0.01);
    assert!((at(362.0e3) - 1.375).abs() < 0.01);
    let heights = (0..2000).map(|n| at(f64::from(n) * 500.0));
    assert!(heights.is_sorted_by(|a, b| a < b));
    // On the floor of the sea, and before there is a planet.
    assert_eq!(at(-3000.0), 1.0);
    assert!(squeezed(1.0, 0.0).is_finite() && squeezed(0.0, 0.0) == 1.0);
}

#[test]
fn a_place_is_on_the_screen_where_the_picture_has_its_mark() {
    let mut hologram = open();
    let places = [DVec3::X * 3.0e5, DVec3::NEG_X * 3.4e5, DVec3::Y * 6.6e5];
    let marks = places.map(|at_m| Mark {
        at_m,
        color: [1.0; 3],
        size: 0.05,
        shape: MarkShape::Dot,
    });
    hologram.show(marks.to_vec(), Vec::new(), DVec3::X);
    hologram.update(DQuat::from_rotation_y(0.02), None, WIDE, DT_S);
    let view = hologram.view(&[]).unwrap();
    for (mark, at_m) in view.marks.iter().zip(places) {
        assert_eq!(hologram.on_screen(at_m), Some(view.project(mark.at, WIDE)));
    }
    let hidden = places.map(|at_m| hologram.on_screen(at_m).unwrap().1);
    assert_eq!(hidden, [false, true, false]);
}

#[test]
fn it_opens_and_closes_and_away_it_hands_nothing_over() {
    let mut hologram = open();
    let line = Line {
        points_m: vec![DVec3::X * 3.0e5, DVec3::Y * 3.0e5],
        color: [1.0; 3],
        dashed: false,
    };
    hologram.show(Vec::new(), vec![line], DVec3::X);
    let lines = hologram.lines();
    let view = hologram.view(&lines).unwrap();
    assert_eq!((view.opacity, view.radius), (1.0, RADIUS));
    assert_eq!(view.lines.len(), 1);
    hologram.hold(false);
    let mut before = 1.0;
    for _ in 0..14 {
        hologram.update(DQuat::IDENTITY, None, WIDE, DT_S);
        let opacity = hologram.view(&[]).unwrap().opacity;
        assert!(opacity < before);
        before = opacity;
    }
    for _ in 0..2 {
        hologram.update(DQuat::IDENTITY, None, WIDE, DT_S);
    }
    assert!(hologram.view(&[]).is_none() && hologram.lines().is_empty());
    assert_eq!(hologram.on_screen(DVec3::X * 3.0e5), None);
}

#[test]
fn a_window_without_a_size_shows_nothing() {
    let mut hologram = open();
    for (w, h) in [(0, 0), (1920, 0), (0, 1080)] {
        let aspect = w as f32 / h as f32;
        hologram.update(DQuat::IDENTITY, None, aspect, DT_S);
        assert!(hologram.view(&[]).is_none(), "{w} x {h}");
        assert_eq!(hologram.on_screen(DVec3::X * 3.0e5), None);
    }
    hologram.update(DQuat::IDENTITY, None, WIDE, DT_S);
    assert!(hologram.view(&[]).is_some());
}

#[test]
fn a_globe_drawn_elsewhere_lies_as_the_one_in_the_hand() {
    let mut hologram = open();
    for faces in [DVec3::X, DVec3::new(-0.3, 0.8, 0.4), DVec3::Y] {
        hologram.show(Vec::new(), Vec::new(), faces);
        for _ in 0..600 {
            hologram.update(DQuat::IDENTITY, None, WIDE, DT_S);
        }
        let view = hologram.view(&[]).unwrap();
        // Over a pole the longitude of before stays.
        if faces != DVec3::Y {
            assert!(view.rotation.angle_between(turned_to(faces)) < 1.0e-2);
        }
    }
}

#[test]
fn without_a_world_nothing_shows_and_nothing_fails() {
    let mut hologram = Hologram::default();
    hologram.hold(true);
    let mark = Mark {
        at_m: DVec3::ZERO,
        color: [1.0; 3],
        size: 0.1,
        shape: MarkShape::Ring,
    };
    hologram.show(vec![mark], Vec::new(), DVec3::ZERO);
    for aspect in [WIDE, 0.0] {
        hologram.update(DQuat::IDENTITY, None, aspect, DT_S);
        assert!(hologram.is_held() && hologram.view(&[]).is_none());
    }
    assert!(hologram.picture().is_none() && hologram.take_new_picture().is_none());
    assert_eq!(hologram.on_screen(DVec3::X), None);
}

#[test]
fn a_new_world_brings_its_own_picture() {
    let jobs = JobSystem::new(1, &STAGE_NAMES);
    let mut hologram = Hologram::default();
    let (first, second) = (planet(1), planet(2));
    hologram.change_worlds(&first, &jobs);
    // The first one may be made already, or be on its way.
    hologram.change_worlds(&second, &jobs);
    let begin = Instant::now();
    while hologram.take_new_picture().is_none() {
        assert!(begin.elapsed().as_secs() < 60);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let of = |planet| picture::make(planet, picture::SIZE, &CancelToken::new());
    assert!(hologram.picture() == of(&second).as_ref());
    assert!(hologram.picture() != of(&first).as_ref());
    let bytes = size_of_val(hologram.picture().unwrap().texels.as_slice());
    assert!(bytes <= vx_core::Budgets::GPU_HOLOGRAM_BYTES);
    // It is handed over once.
    assert!(hologram.take_new_picture().is_none());
}

/// A job that ends without a picture, as one that panics does.
#[test]
fn a_picture_that_fails_is_given_up() {
    let mut hologram = Hologram::default();
    let (tx, rx) = channel();
    hologram.making = Some(Making {
        picture: rx,
        cancel: CancelToken::new(),
    });
    assert!(hologram.take_new_picture().is_none() && !hologram.has_failed());
    drop(tx);
    assert!(hologram.take_new_picture().is_none() && hologram.has_failed());
    // The second frame has nothing more to log.
    assert!(hologram.making.is_none());
}

#[test]
fn it_lags_a_view_that_turns_and_stays_in_the_picture() {
    let mut hologram = open();
    for aspect in [WIDE, 1.0, 0.5] {
        let mut turned = 0.0;
        for _ in 0..60 {
            // To the left: the globe stays behind on the right.
            turned += 0.1;
            hologram.update(DQuat::from_rotation_y(turned), None, aspect, DT_S);
            let view = hologram.view(&[]).unwrap();
            let reach = REACH * view.radius;
            assert!(view.centre[0] > 0.5 || aspect < 1.0);
            assert!(view.centre[0] + reach / aspect <= 1.0 + 1.0e-6);
            assert!(view.centre[1] + CONE_FOOT * view.radius <= 1.0);
        }
        for _ in 0..60 {
            hologram.update(DQuat::from_rotation_y(turned), None, aspect, DT_S);
        }
        assert!((hologram.view(&[]).unwrap().centre[0] - 0.5).abs() < 1.0e-3);
    }
    // Up as fast as can be: the globe goes down in the picture.
    let mut lowest = 0.0_f32;
    for n in 0..20 {
        let up = DQuat::from_rotation_x(0.1 * f64::from(n));
        hologram.update(up, None, WIDE, DT_S);
        let view = hologram.view(&[]).unwrap();
        lowest = lowest.max(view.centre[1] + CONE_FOOT * view.radius);
    }
    assert!((0.98..=1.0).contains(&lowest), "{lowest}");
    for _ in 0..60 {
        hologram.update(DQuat::IDENTITY, None, WIDE, DT_S);
    }
    // A ship that turns takes the hand with it.
    let ship = |angle| Some((ShipId(1), DQuat::from_rotation_y(angle)));
    for n in 0..20 {
        let angle = 0.05 * f64::from(n);
        hologram.update(DQuat::from_rotation_y(angle), ship(angle), WIDE, DT_S);
        assert!(hologram.lag.off.length() < 1.0e-4);
    }
}

#[test]
fn whatever_it_faces_is_in_view_with_north_up() {
    for faces in directions(100).chain([DVec3::Y, DVec3::NEG_Y]) {
        let mut turn = Turn::default();
        turn.face(faces);
        turn.jump();
        let rotation = turn.rotation();
        assert!((rotation * faces.as_vec3()).z > 0.5, "{faces}");
        let north = rotation * Vec3::Y;
        assert!(north.y > 0.6 && north.x.abs() < 1.0e-6);
        let east = rotation * DVec3::Y.cross(faces).as_vec3();
        assert!(east.x > -1.0e-6, "{faces}");
    }
}

#[test]
fn it_turns_in_about_a_second_and_does_not_jump_over_a_pole() {
    let mut turn = Turn::default();
    turn.face(DVec3::X);
    turn.jump();
    turn.face(DVec3::NEG_Z);
    let mut before = turn.rotation();
    for _ in 0..72 {
        turn.update(DT_S);
        let now = turn.rotation();
        assert!(now.angle_between(before) < 0.1);
        before = now;
    }
    let mut there = Turn::default();
    there.face(DVec3::NEG_Z);
    there.jump();
    assert!(before.angle_between(there.rotation()) < 0.05);
    // Along a meridian over the pole and down on the other side, in two seconds.
    turn.jump();
    before = turn.rotation();
    for n in 0..240 {
        let (sin, cos) = (PI * f64::from(n.min(120)) / 120.0).sin_cos();
        turn.face(DVec3::new(0.02 * sin, sin, -cos));
        turn.update(DT_S);
        let now = turn.rotation();
        assert!(now.angle_between(before) < 0.12, "{n}");
        before = now;
    }
}

/// Writes the picture's faces and the globe as it stands in the hand into the folder named by
/// `VX_HOLOGRAM_PICTURES`, for looking at.
#[test]
#[ignore = "needs the atlas of the shipped world"]
fn pictures_of_the_shipped_world() {
    let params = PlanetParams::default().with_radius_km(300.0);
    let cache = PlanetAtlas::default_cache_dir();
    let progress = AtlasProgress::default();
    let (atlas, _) = PlanetAtlas::load_or_build(cache.as_deref(), 12, &params, 4, &progress);
    let planet = PlanetSampler::new(12, &params, 1.0, Arc::new(atlas));
    let begin = Instant::now();
    let picture = picture::make(&planet, picture::SIZE, &CancelToken::new()).unwrap();
    println!("made in {:.0} ms", begin.elapsed().as_secs_f64() * 1.0e3);
    let Ok(dir) = std::env::var("VX_HOLOGRAM_PICTURES") else {
        return;
    };
    let size = picture.size as usize;
    let save = |name: &str, width: usize, height: usize, pixels: &[u8]| {
        let file = std::fs::File::create(format!("{dir}/{name}.png")).unwrap();
        let mut encoder = png::Encoder::new(file, width as u32, height as u32);
        encoder.set_color(png::ColorType::Rgb);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(pixels).unwrap();
    };
    let mut faces = Vec::new();
    for y in 0..2 * size {
        for x in 0..3 * size {
            let face = y / size * 3 + x / size;
            let texel = picture.texels[(face * size + y % size) * size + x % size];
            faces.extend(&texel[..3]);
        }
    }
    save("faces", 3 * size, 2 * size, &faces);
    let side = 600;
    for (name, faces) in [
        ("valley", (34.1277, 84.7024)),
        ("other-side", (0.0, -95.0)),
        ("north", (80.0, 0.0)),
    ] {
        let (latitude, longitude) = (f64::to_radians(faces.0), f64::to_radians(faces.1));
        let (sin, cos) = longitude.sin_cos();
        let mut turn = Turn::default();
        turn.face(DVec3::new(
            latitude.cos() * cos,
            latitude.sin(),
            -latitude.cos() * sin,
        ));
        turn.jump();
        let back = turn.rotation().inverse();
        let mut globe = Vec::new();
        for y in 0..side {
            for x in 0..side {
                let at = |n: usize| (n as f32 + 0.5) / side as f32 * 2.2 - 1.1;
                let (x, y) = (at(x), -at(y));
                let z = 1.0 - x * x - y * y;
                let pixel = if z < 0.0 {
                    [8, 10, 14]
                } else {
                    let dir = back * Vec3::new(x, y, z.sqrt());
                    let [r, g, b, _] = texel_at(&picture, dir.as_dvec3()).0;
                    [r, g, b]
                };
                globe.extend(pixel);
            }
        }
        save(name, side, side, &globe);
    }
}
