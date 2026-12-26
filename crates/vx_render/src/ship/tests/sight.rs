//! What stands between the camera and a ship: the air, the water, the planet, or nothing, since
//! the ship is out of view.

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

/// The screens keep their brightness in the picture from the exposure of a cabin by day on, never
/// glow brighter than their light and never less than a twentieth of it.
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
    for ev in [0.0_f32, 4.0, 5.6, 7.0, 9.0, 12.0] {
        frame.exposure = crate::ExposureControl::Fixed { ev };
        let shot = t.shoot(&format!("dimmed-{ev}"), &frame, std::slice::from_ref(&draw));
        let share = (5.6 - ev).exp2().clamp(0.05, 1.0);
        let expected = 3.0 * LUX_300 / std::f32::consts::PI * share * ev.exp2();
        let ratio = shot.at(pixel) / expected;
        assert!((ratio - 1.0).abs() < 0.02, "{ev}: {ratio}");
    }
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
    }
}
