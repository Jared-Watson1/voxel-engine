//! What stands between the camera and a ship: the air, the water, the planet, or nothing, since
//! the ship is out of view.

use vx_core::FaceKind;
use vx_core::ship_mesh::STRENGTH_ONE;

use super::*;
use crate::WaterView;

/// Through the window onto the floor and the wall across.
const AT_WINDOW: Eye = Eye {
    at: Vec3::new(7.0, 1.6, 0.0),
    towards: Vec3::new(-1.0, -0.05, 0.0),
};
/// On the wall across from the window, above the screen.
const ACROSS: Vec3 = Vec3::new(ROOM.0.x, 1.95, -0.3);
/// On the outside beside the window.
const HULL: Vec3 = Vec3::new(ROOM.1.x + WALL, 1.6, 0.9);

fn night() -> Vec3 {
    Vec3::new(0.3, -0.9, 0.2)
}

fn sea() -> WaterView {
    WaterView {
        enabled: true,
        ..Default::default()
    }
}

/// Fog of a visibility of a few metres, everywhere.
fn thick_fog() -> AirView {
    AirView {
        fog_per_m: 2.0,
        camera_above_fog_m: 0.0,
        fog_height_m: 200.0,
        ..AirView::default()
    }
}

/// The fog hides a room seen from outside as it hides the hull, and is not in the room the camera
/// stands in.
#[test]
fn the_fog_stays_out_of_the_room_of_the_camera() {
    let Some(mut t) = Test::new(&model::ship(true)) else {
        return;
    };
    t.ground(AT_WINDOW);
    let draw = t.draw(AT_WINDOW);
    let frame = t.frame(AT_WINDOW, morning());
    let pixel = |p| t.pixel(frame.view_proj, AT_WINDOW, p).expect("in view");
    let (across, hull) = (pixel(ACROSS), pixel(HULL));
    let clear = t.shoot("fog-none", &frame, std::slice::from_ref(&draw));
    assert!(clear.at(across) < 0.05 * clear.at(hull));
    t.scene.passes.set_air(&thick_fog());
    let fog = t.shoot("fog-outside", &frame, std::slice::from_ref(&draw));
    let ratio = fog.at(across) / fog.at(hull);
    // The pane in front takes a quarter.
    assert!(
        (0.6..1.2).contains(&ratio),
        "{ratio} of the fog on the hull"
    );

    let Some(mut t) = Test::new(&model::ship(false)) else {
        return;
    };
    let frame = t.frame(IN_ROOM, morning());
    let mut draw = t.draw(IN_ROOM);
    draw.lamps = 1.0;
    let clear = t.shoot("fog-none-inside", &frame, std::slice::from_ref(&draw));
    t.scene.passes.set_air(&thick_fog());
    let fog = t.shoot("fog-inside", &frame, std::slice::from_ref(&draw));
    for (a, b) in clear.hdr.iter().zip(&fog.hdr) {
        for c in 0..3 {
            assert!(
                (a[c] - b[c]).abs() <= 2.0e-3 * a[c].max(1.0e-6),
                "{a:?} {b:?}"
            );
        }
    }
}

/// The lamps of a room below the sea, seen from the water outside, lose what
/// `exp(-absorption * way)` says up to the window, and nothing from there to the wall.
#[test]
fn the_water_outside_takes_its_share_of_the_lamps() {
    let Some(mut t) = Test::new(&model::ship(true)) else {
        return;
    };
    t.scene.set_level_map(8, |_, _, _| 10.0);
    let mut draw = t.draw(AT_WINDOW);
    draw.lamps = 1.0;
    let mut frame = t.frame(AT_WINDOW, night());
    frame.exposure = crate::ExposureControl::Fixed { ev: 8.0 };
    let pixel = t
        .pixel(frame.view_proj, AT_WINDOW, ACROSS)
        .expect("in view");
    let dry = t.shoot("lamps-dry", &frame, std::slice::from_ref(&draw));
    frame.water = sea();
    let wet = t.shoot("lamps-in-the-sea", &frame, std::slice::from_ref(&draw));
    let ray = ACROSS - AT_WINDOW.at;
    let way = ray.length() * (AT_WINDOW.at.x - ROOM.1.x) / -ray.x;
    let absorption = crate::WaterLook::default().absorption_shallow_per_m;
    let through = (-absorption * way).to_array().map(f32::exp);
    let mean = through.iter().sum::<f32>() / 3.0;
    // The pane hides less of the room where the water hides the pane.
    let pane = 1.0 - (1.0 - PANE) * (1.0 - 0.04);
    let expected = mean * (1.0 - pane * mean) / (1.0 - pane);
    let share = wet.at(pixel) / dry.at(pixel);
    assert!((share / expected - 1.0).abs() < 0.1, "{share} {expected}");
}

/// A ship that stands in shallow water: the floor lies under the level, and no water shows on it
/// through the window, which lies over the level.
#[test]
fn a_room_in_shallow_water_is_dry_from_outside() {
    let Some(mut t) = Test::new(&model::ship(true)) else {
        return;
    };
    let eye = Eye {
        at: Vec3::new(4.0, 2.6, 0.0),
        towards: Vec3::new(-1.0, -0.65, 0.0),
    };
    t.ground(eye);
    let level_m = 0.7;
    t.scene.set_level_map(8, move |_, _, _| level_m + WALL);
    let mut draw = t.draw(eye);
    draw.lamps = 1.0;
    let mut frame = t.frame(eye, night());
    frame.exposure = crate::ExposureControl::Fixed { ev: 8.0 };
    let floor = Vec3::new(0.5, 0.0, 0.2);
    let pixel = t.pixel(frame.view_proj, eye, floor).expect("in view");
    let dry = t.shoot("shallow-dry", &frame, std::slice::from_ref(&draw));
    frame.water = sea();
    let wet = t.shoot("shallow-wet", &frame, std::slice::from_ref(&draw));
    let ratio = wet.at(pixel) / dry.at(pixel);
    assert!((0.97..1.03).contains(&ratio), "{ratio}");
    assert!(wet.hdr != dry.hdr, "the ship stands in no water");
}

/// The screens keep their brightness in the picture, from a bright view by day to a dark cabin:
/// at +5.6 EV they show their light, by day at most three times and by night at least a fiftieth
/// of it.
#[test]
fn the_instruments_are_dimmed_as_the_eye_adapts() {
    let Some(mut t) = Test::new(&model::ship(false)) else {
        return;
    };
    let eye = Eye {
        at: Vec3::new(0.6, 1.4, 0.0),
        towards: Vec3::X * -1.0,
    };
    show_white(&mut t, eye);
    let draw = t.draw(eye);
    let mut frame = t.frame(eye, night());
    let (corner, width, height) = SCREEN;
    let middle = corner + Vec3::new(0.0, 0.5 * height, -0.5 * width);
    let pixel = t.pixel(frame.view_proj, eye, middle).expect("in view");
    for ev in [0.0_f32, 3.0, 4.5, 5.6, 7.0, 9.0, 11.0, 13.0] {
        frame.exposure = crate::ExposureControl::Fixed { ev };
        let shot = t.shoot(&format!("dimmed-{ev}"), &frame, std::slice::from_ref(&draw));
        let share = (5.6 - ev).exp2().clamp(0.02, 3.0);
        let expected = 3.0 * LUX_300 / std::f32::consts::PI * share * ev.exp2();
        let ratio = shot.at(pixel) / expected;
        assert!((ratio - 1.0).abs() < 0.02, "{ev}: {ratio}");
    }
}

/// A stepped pane darkens the view out by its opacity once, also where the sight passes the end of
/// one step and then the next one.
#[test]
fn a_stepped_pane_darkens_the_view_once() {
    // Over the step, looking down past it.
    let eye = Eye {
        at: Vec3::new(0.6, 1.95, 0.0),
        towards: Vec3::new(1.0, -0.25, 0.0),
    };
    let mut shots = Vec::new();
    for (i, mesh) in model::stepped().iter().enumerate() {
        let Some(mut t) = Test::new(mesh) else {
            return;
        };
        t.ground(eye);
        let mut frame = t.frame(eye, morning());
        frame.exposure = crate::ExposureControl::Fixed { ev: 0.0 };
        let shot = t.shoot(&format!("stepped-{i}"), &frame, &[t.draw(eye)]);
        shots.push((shot, frame.view_proj, t));
    }
    let ((open, view_proj, t), (pane, ..)) = (&shots[0], &shots[1]);
    let mut twice = 0;
    for down in 0..=90 {
        for along in [-0.4, 0.0, 0.4] {
            let far = model::WINDOW.1[0] - 0.05 - 0.01 * down as f32;
            let at = Vec3::new(ROOM.1.x + WALL, far, along);
            let pixel = t.pixel(*view_proj, eye, at).expect("in view");
            let share = pane.at(pixel) / open.at(pixel);
            assert!((share - (1.0 - PANE)).abs() < 0.01, "{at}: {share}");
            // The heights at which the sight passes the two faces of the pane.
            let height = |x: f32| eye.at.y + (far - eye.at.y) * (x - eye.at.x) / (at.x - eye.at.x);
            let (near, behind) = (ROOM.1.x + 0.03, ROOM.1.x + 0.03 + 0.5 * WALL);
            twice += u32::from(height(near) > model::STEP_Y && height(behind) < model::STEP_Y);
        }
    }
    assert!(twice >= 6, "{twice}");
}

/// The sun through the window on a screen that shows nothing leaves it black.
#[test]
fn a_screen_in_the_sun_stays_black() {
    let Some(mut t) = Test::new(&model::ship(true)) else {
        return;
    };
    let eye = Eye {
        at: Vec3::new(0.6, 1.6, 1.2),
        towards: Vec3::new(-1.0, -0.05, -0.5),
    };
    let sun = Vec3::new(1.0, 0.02, 0.02).normalize();
    let mut frame = t.frame(eye, sun);
    frame.exposure = crate::ExposureControl::Fixed { ev: 5.6 };
    let draw = t.draw(eye);
    let shot = t.shoot("screen-in-the-sun", &frame, std::slice::from_ref(&draw));
    let at = |p| shot.at(t.pixel(frame.view_proj, eye, p).expect("in view"));
    let (screen, wall) = (
        Vec3::new(SCREEN.0.x, 1.6, 0.0),
        Vec3::new(ROOM.0.x, 1.86, 0.0),
    );
    for p in [screen, wall] {
        assert_eq!(model::sun_in_room(p, sun, 0.03), Some(true));
    }
    assert!(at(screen) < 0.01 * at(wall), "{} {}", at(screen), at(wall));
}

/// The parts the camera is in, by the boxes the upload finds.
#[test]
fn the_rooms_know_the_camera() {
    let Some(t) = Test::new(&model::ship(false)) else {
        return;
    };
    let ship = &t.scene.passes.ship;
    assert!(
        ship.panel.generation() > 0,
        "the instruments wait for a frame"
    );
    let mesh = &ship.meshes[0];
    let middle = 0.5 * (ROOM.0 + ROOM.1);
    assert_eq!(mesh.aboard(middle), 1.0);
    assert_eq!(mesh.aboard(ROOM.1 - 0.01), 1.0);
    assert_eq!(mesh.aboard(middle + Vec3::X * 3.0), 0.0);
    let in_wall = mesh.aboard(Vec3::new(ROOM.1.x + 0.5 * WALL, 1.0, 0.0));
    assert!((in_wall - 0.5).abs() < 0.01, "{in_wall}");
    let draw = t.draw(IN_ROOM);
    let [x, y, z] = mesh.rooms_view(&draw).map(glam::Vec4::from);
    let corner = (draw.offset_m + draw.rotation * ROOM.1).extend(1.0);
    for row in [x, y, z] {
        assert!((row.dot(corner) - 1.0).abs() < 1.0e-4);
    }
}

/// Ships that cannot show, and whose shadow cannot, leave the frame no shadow pass and no lighting
/// variant.
#[test]
fn a_ship_out_of_sight_costs_no_pass() {
    let Some(mut t) = Test::new(&model::ship(true)) else {
        return;
    };
    let ahead = (turned() * OUTSIDE.towards).with_y(0.0).normalize();
    let level = Eye {
        at: Vec3::new(0.0, 3.0, 0.0),
        towards: turned().inverse() * ahead,
    };
    let back = turned().inverse() * -ahead;
    let from_behind = (back + 0.15 * Vec3::Y).normalize();
    let from_ahead = (-back + 0.4 * Vec3::Y).normalize();
    // The ground falls away by the square of the way over twice the radius.
    let ground = |way: f32| ahead * way - Vec3::Y * (3.0 + way * way / (2.0 * PLANET_M));
    let cases = [
        ("near", ground(30.0), from_ahead, (1, 1)),
        ("behind the camera", ground(-40.0), from_ahead, (0, 0)),
        ("its shadow falls ahead", ground(-20.0), from_behind, (0, 1)),
        (
            "too far for its shadow",
            ground(-3000.0),
            from_behind,
            (0, 0),
        ),
        ("under the horizon", ground(8000.0), from_ahead, (0, 0)),
        (
            "a speck in the sky",
            ahead * 30_000.0 + Vec3::Y * 5000.0,
            from_ahead,
            (0, 0),
        ),
    ];
    for (name, offset_m, sun, expected) in cases {
        let mut frame = t.frame(level, sun);
        frame.planet.occluder_radius_m = PLANET_M;
        let draw = ShipDraw {
            offset_m,
            ..t.draw(level)
        };
        t.shoot("sight", &frame, &[draw]);
        let ship = &t.scene.passes.ship;
        assert_eq!((ship.stats.drawn, ship.stats.shadows), expected, "{name}");
        assert_eq!(ship.active(), expected != (0, 0), "{name}");
        // A range that casts has its entry even where the ship itself is out of view.
        assert_eq!(ship.solid.is_empty(), expected.0 == 0, "{name}");
        let casts = ship.casters.first().is_some_and(|c| !c.draws.is_empty());
        assert_eq!(casts, expected.1 == 1, "{name}");
    }
}

/// The ship's own light and its panes come up over a way, not in the frame that stops drawing it
/// plain.
#[test]
fn the_light_of_a_ship_comes_in_from_nothing() {
    let radius_m = 30.0;
    let detail = |width_rad: f32| Sight::detail(2.0 * radius_m / width_rad, radius_m);
    assert_eq!((detail(15.9e-3), detail(32.1e-3)), (0.0, 1.0));
    assert_eq!(Sight::detail(0.0, radius_m), 1.0);
    assert!((detail(24.0e-3) - 0.5).abs() < 1.0e-3);
    let mut before = 0.0;
    for i in 0..=100 {
        let now = detail((16.0 + 0.16 * i as f32) * 1.0e-3);
        assert!(now >= before && now - before < 0.02, "{before} {now}");
        before = now;
    }

    // In the picture, a hull that is all lamp, at night. Its window would be less than a pixel.
    let mut mesh = model::ship(false);
    for v in &mut mesh.vertices {
        (v.kind, v.strength) = (FaceKind::Lamp as u8, 3 * STRENGTH_ONE);
    }
    let Some(mut t) = Test::sized(&mesh, 1920, 1080) else {
        return;
    };
    let radius_m = t.scene.passes.ship.meshes[0].radius_m;
    let mut light_at = |width_rad: f32| {
        let distance = 2.0 * radius_m / width_rad + radius_m;
        let eye = Eye {
            at: Vec3::new(distance, 1.5, 0.0),
            towards: Vec3::NEG_X,
        };
        let mut frame = t.frame(eye, night());
        frame.exposure = crate::ExposureControl::Fixed { ev: 4.0 };
        let mut draw = t.draw(eye);
        let mut sum = |lamps: f32| {
            draw.lamps = lamps;
            let shot = t.shoot("detail", &frame, std::slice::from_ref(&draw));
            shot.hdr.iter().map(|c| c[0] + c[1] + c[2]).sum::<f32>()
        };
        // For the same part of the picture.
        (sum(1.0) - sum(0.0)) * distance * distance
    };
    let [plain, first, middle, full] = [15.0e-3, 17.0e-3, 24.0e-3, 33.0e-3].map(&mut light_at);
    let shares = [plain, first, middle].map(|light| light / full);
    assert!(full > 0.0 && plain == 0.0, "{plain} {full}");
    assert!(shares[1] < 0.03, "{shares:?}");
    assert!((shares[2] - 0.5).abs() < 0.1, "{shares:?}");
}

/// The shadow of a ship comes up over a way too, high in space and landed, and that of one too small
/// for detail as its end gets to the sphere under all ground, which is kilometres down as in the
/// game.
#[test]
fn the_shadow_of_a_ship_comes_in_from_nothing() {
    // The sea floor of a world of 300 km goes 5 km down.
    const DOWN_M: f32 = 6000.0;
    let shadow = |radius_m: f32, centre: Vec3, height_m: f32, light: Vec3| {
        let up = Vec3::Y;
        let planes = [[0.0, 0.0, 0.0, 1.0e9]; 6];
        let planet = crate::PlanetView {
            centre_m: centre - up * (PLANET_M + height_m),
            radius_m: PLANET_M,
            occluder_radius_m: PLANET_M - DOWN_M,
        };
        Sight { planes, planet }.shadow(centre, radius_m, light)
    };
    let rises = |shares: &mut dyn Iterator<Item = f32>| {
        let shares: Vec<f32> = shares.collect();
        assert_eq!((shares[0], shares[shares.len() - 1]), (0.0, 1.0));
        for (a, b) in shares.iter().zip(&shares[1..]) {
            assert!(b >= a && b - a < 0.05, "{a} {b}");
        }
    };
    // Up, 13 to 5 km away, the light from the side.
    let far = |d: f32| Vec3::X * d;
    let large = |centre, height_m, light| shadow(97.0, centre, height_m, light);
    rises(&mut (0..=100).map(|i| large(far(13.0e3 - 80.0 * i as f32), 360.0e3, Vec3::Z)));
    // Down from 16 to 12 km, 40 km away, the light from above.
    rises(&mut (0..=100).map(|i| large(far(40.0e3), 16.0e3 - 40.0 * i as f32, Vec3::Y)));
    // A landed ship of the hauler's size, 1.4 km to 400 m away: the ground is no nearer to that
    // sphere than its shadow is long.
    let landed = |d: f32| shadow(10.0, far(d), 5.0, Vec3::Y);
    rises(&mut (0..=100).map(|i| landed(1400.0 - 10.0 * i as f32)));
    assert_eq!((landed(1300.0), landed(620.0)), (0.0, 1.0));
}

/// A ship of a few pixels is its solid outside alone: no light of its own, no panes, no shadow map
/// and no lighting variant. Its shadow on the ground stays.
#[test]
fn a_small_ship_is_drawn_plain() {
    let Some(mut t) = Test::new(&model::ship(true)) else {
        return;
    };
    let level = Eye {
        at: Vec3::new(0.0, 3.0, 0.0),
        towards: turned().inverse() * (turned() * OUTSIDE.towards).with_y(0.0).normalize(),
    };
    let ahead = (turned() * level.towards).normalize();
    let from_behind = (-level.towards + 0.4 * Vec3::Y).normalize();
    // The bar of its shadow goes up and away, and ends in space.
    let from_below = (-level.towards - 0.1 * Vec3::Y).normalize();
    let radius_m = t.scene.passes.ship.meshes[0].radius_m;
    let mut shoot = |widths: f32, sun: Vec3| {
        let mut frame = t.frame(level, sun);
        frame.planet.occluder_radius_m = PLANET_M;
        let mut draw = t.draw(level);
        draw.offset_m = ahead * (2.0 * radius_m * widths) + Vec3::Y * 20.0;
        draw.lamps = 1.0;
        let with = t.shoot("plain", &frame, std::slice::from_ref(&draw));
        let (ship, stats) = (&t.scene.passes.ship, t.scene.passes.ship.stats);
        let passes = (ship.active(), !ship.lit.is_empty(), !ship.glass.is_empty());
        let without = t.shoot("plain-none", &frame, &[]);
        let changed = (with.hdr.iter().zip(&without.hdr)).filter(|(a, b)| a != b);
        (stats, passes, changed.count())
    };
    let (stats, passes, _) = shoot(20.0, from_below);
    assert_eq!((stats.drawn, stats.plain, stats.shadows), (1, 0, 1));
    assert_eq!(passes, (true, true, true));
    let (stats, passes, pixels) = shoot(80.0, from_below);
    assert_eq!((stats.drawn, stats.plain, stats.shadows), (1, 1, 0));
    assert_eq!(stats.ranges, 1, "the outside alone");
    assert_eq!(passes, (false, false, false));
    assert!(pixels > 0, "nothing of it shows");
    let (stats, passes, _) = shoot(80.0, from_behind);
    assert_eq!((stats.plain, stats.shadows), (1, 1));
    assert_eq!(passes, (true, false, false));
}

/// In a closed deck the camera sees the walls of its room as in clear air, and nothing of a ship
/// it stands beside.
#[test]
fn a_closed_deck_stays_out_of_the_room_of_the_camera() {
    let Some(mut t) = Test::new(&model::ship(false)) else {
        return;
    };
    let deck = |eye: Eye| AirView {
        overcast: 1.0,
        cloud_cover: 1.0,
        cloud_opacity: 1.0,
        cloud_layer: true,
        cloud_altitude_m: f64::from(eye.at.y + WALL),
        ..AirView::default()
    };
    let frame = t.frame(IN_ROOM, morning());
    let mut draw = t.draw(IN_ROOM);
    draw.lamps = 1.0;
    let clear = t.shoot("deck-none", &frame, std::slice::from_ref(&draw));
    t.scene.passes.set_air(&deck(IN_ROOM));
    let shot = t.shoot("deck-inside", &frame, std::slice::from_ref(&draw));
    for (a, b) in clear.hdr.iter().zip(&shot.hdr) {
        for c in 0..3 {
            assert!(
                (a[c] - b[c]).abs() <= 2.0e-3 * a[c].max(1.0e-6),
                "{a:?} {b:?}"
            );
        }
    }
    let frame = t.frame(OUTSIDE, morning());
    let draw = t.draw(OUTSIDE);
    t.scene.passes.set_air(&deck(OUTSIDE));
    let shot = t.shoot("deck-outside", &frame, std::slice::from_ref(&draw));
    let hull = t.pixel(
        frame.view_proj,
        OUTSIDE,
        Vec3::new(ROOM.1.x + WALL, 1.6, 0.9),
    );
    let (hull, sky) = (shot.at(hull.expect("in view")), shot.at((2, 2)));
    assert!((hull / sky - 1.0).abs() < 0.02, "{hull} {sky}");
}

/// The exposure of a lit room does not depend on what its screen shows, and settles.
#[test]
fn the_exposure_does_not_see_the_screens() {
    let Some(mut t) = Test::new(&model::ship(false)) else {
        return;
    };
    // Close to the screen, with the wall about it.
    let eye = Eye {
        at: Vec3::new(-0.7, 1.4, 0.0),
        towards: Vec3::X * -1.0,
    };
    let mut draw = t.draw(eye);
    draw.lamps = 1.0;
    let mut frame = t.frame(eye, night());
    frame.exposure = crate::ExposureControl::Auto { bias_ev: 0.0 };
    t.scene.passes.post.set_adaptation_step(Some(1.0));
    let settled = |t: &mut Test, name: &str| {
        for _ in 0..15 {
            t.shoot(name, &frame, std::slice::from_ref(&draw));
        }
        let readout = t.scene.passes.post.readout().expect("read back");
        assert!((readout.applied_ev - readout.target_ev).abs() < 0.01);
        readout.applied_ev
    };
    let black = settled(&mut t, "metered-black");
    show_white(&mut t, eye);
    let white = settled(&mut t, "metered-white");
    assert!((black - white).abs() < 0.001, "{black} {white}");
    // It metered the lit wall, not the end of its range.
    assert!((5.0..14.0).contains(&black), "{black}");
}

/// Where the camera steps out of a room under the sea, the water comes up without a jump, and so
/// does the outside of a pane, which its room does not see.
#[test]
fn the_water_rises_smoothly_at_the_edge_of_a_room() {
    let [open, _] = model::stepped();
    for (name, mesh) in [("open", open), ("pane", model::ship(true))] {
        let Some(mut t) = Test::new(&mesh) else {
            return;
        };
        t.scene.set_level_map(8, |_, _, _| 10.0);
        // In front of the window, whose opening ends at the outside of the hull.
        let mut seen = Vec::new();
        for step in 0..=40 {
            let x = ROOM.1.x + WALL + 0.01 * step as f32;
            let eye = Eye {
                at: Vec3::new(x, 1.5, 0.0),
                towards: Vec3::X * -1.0,
            };
            let mut frame = t.frame(eye, morning());
            frame.water = sea();
            frame.exposure = crate::ExposureControl::Fixed { ev: 5.0 };
            let mut draw = t.draw(eye);
            draw.lamps = 1.0;
            let shot = t.shoot(&format!("rising-{name}"), &frame, &[draw]);
            let pixel = t.pixel(frame.view_proj, eye, ACROSS).expect("in view");
            seen.push(shot.at(pixel));
        }
        // An even rise over the way out, 0.25 m, takes a step of 4 percent of it all.
        let rise = seen[40] - seen[0];
        for (step, pair) in seen.windows(2).enumerate() {
            let change = pair[1] - pair[0];
            let even = change.abs() < (0.05 * pair[0]).max(0.06 * rise.abs());
            assert!(even, "{name} {step}: {} to {}", pair[0], pair[1]);
        }
    }
}

/// A lake takes from the lamps what its own look says, not the sea's.
#[test]
fn a_lake_dims_the_lamps_by_its_own_look() {
    let Some(mut t) = Test::new(&model::ship(true)) else {
        return;
    };
    let mut frame = t.frame(AT_WINDOW, night());
    frame.exposure = crate::ExposureControl::Fixed { ev: 8.0 };
    let mut draw = t.draw(AT_WINDOW);
    draw.lamps = 1.0;
    let pixel = t
        .pixel(frame.view_proj, AT_WINDOW, ACROSS)
        .expect("in view");
    let dry = t.shoot("lake-none", &frame, std::slice::from_ref(&draw));
    let look = crate::WaterLook {
        absorption_shallow_per_m: Vec3::splat(0.3),
        ..Default::default()
    };
    t.scene
        .passes
        .water
        .set_lake_look(&crate::BodyLook::of(&look));
    t.scene.set_level_map(8, |_, _, _| 10.0);
    frame.water = sea();
    let wet = t.shoot("lake", &frame, std::slice::from_ref(&draw));
    let ray = ACROSS - AT_WINDOW.at;
    let way = ray.length() * (AT_WINDOW.at.x - ROOM.1.x) / -ray.x;
    let through = (-0.3 * way).exp();
    let pane = 1.0 - (1.0 - PANE) * (1.0 - 0.04);
    let expected = through * (1.0 - pane * through) / (1.0 - pane);
    let share = wet.at(pixel) / dry.at(pixel);
    assert!((share / expected - 1.0).abs() < 0.1, "{share} {expected}");
}

/// Of a screen and a lit wall in the same place the first one drawn shows, alone and as bright as
/// without the other.
#[test]
fn faces_that_coincide_light_a_pixel_once() {
    let eye = Eye {
        at: Vec3::new(0.6, 1.4, 0.0),
        towards: Vec3::X * -1.0,
    };
    let plain = model::ship(false);
    let screen = |v: &ShipVertex| v.kind == vx_core::FaceKind::Screen as u8;
    // The room's first faces are its walls, lit by the lamps.
    let wall = plain.vertices[plain.indices[plain.ranges[1].first_index as usize] as usize];
    let as_wall = |v: &ShipVertex| ShipVertex {
        position_m: v.position_m,
        face: v.face,
        ..wall
    };
    // The wall instead of the screen, and the wall in the place of the screen in a range of its
    // own.
    let mut only_wall = plain.clone();
    for v in only_wall.vertices.iter_mut().filter(|v| screen(v)) {
        *v = as_wall(v);
    }
    let first = plain.vertices.iter().position(screen).expect("a screen") as u32;
    let mut both = plain.clone();
    let copy = both.vertices.len() as u32;
    for i in first..first + 4 {
        both.vertices.push(as_wall(&plain.vertices[i as usize]));
    }
    let index = both.indices.len() as u32;
    both.indices.extend([0, 1, 2, 0, 2, 3].map(|i| copy + i));
    both.ranges.push(vx_core::ShipRange {
        first_index: index,
        index_count: 6,
        ..plain.ranges[1]
    });
    let mut wall_first = both.clone();
    wall_first.ranges.rotate_right(1);
    let mut images = Vec::new();
    for (name, mesh) in [
        ("screen", &plain),
        ("screen-then-wall", &both),
        ("wall", &only_wall),
        ("wall-then-screen", &wall_first),
    ] {
        let Some(mut t) = Test::new(mesh) else {
            return;
        };
        show_white(&mut t, eye);
        let mut frame = t.frame(eye, night());
        frame.exposure = crate::ExposureControl::Fixed { ev: 8.0 };
        let mut draw = t.draw(eye);
        draw.lamps = 1.0;
        let shot = t.shoot(&format!("coincide-{name}"), &frame, &[draw]);
        let (corner, width, height) = SCREEN;
        let middle = corner + Vec3::new(0.0, 0.5 * height, -0.5 * width);
        let (x, y) = t.pixel(frame.view_proj, eye, middle).expect("in view");
        let c = shot.hdr[(y * shot.width + x) as usize];
        images.push([c[0], c[1], c[2]]);
        // Every pixel of a screen is marked, also where a wall won it, and no other.
        let marked = shot.hdr.iter().filter(|c| c[3] < 0.0).count();
        assert_eq!(marked > 0, name != "wall", "{name}: {marked} marked");
        assert!(c[0] > 0.0);
    }
    assert_ne!(images[0], images[2]);
    let near = |a: [f32; 3], b: [f32; 3]| {
        // The shade per voxel differs with the grid of a range by up to 4 percent.
        (0..3).all(|c| (a[c] / b[c] - 1.0).abs() < 0.04)
    };
    assert!(near(images[1], images[0]), "{images:?}");
    assert!(near(images[3], images[2]), "{images:?}");
}
