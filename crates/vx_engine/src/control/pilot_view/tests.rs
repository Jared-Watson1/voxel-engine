use std::f64::consts::FRAC_PI_2;

use vx_core::Pose;

use super::*;
use crate::control::camera::MoveInput;
use crate::control::player::{BODY_RADIUS_M, STEP_S};
use crate::ship::trial::{G, R, Trial, sphere, standing};
use vx_core::WorldPos;

const FRAME_S: f64 = 1.0 / 60.0;

fn angle(a: DVec3, b: DVec3) -> f64 {
    a.cross(b).length().atan2(a.dot(b))
}

/// In the seat of a ship that hovers 200 m over the ground, with the glide of sitting down over.
fn seated() -> Trial {
    let low = standing(0.9, 0.0);
    let up = low.position_m.normalize();
    let mut t = Trial::new(Pose::body_fixed(
        low.position_m + up * 200.0,
        low.orientation,
    ));
    t.view.sit(&t.ships, t.id, 0);
    frames(&mut t, 60);
    t
}

fn frames(t: &mut Trial, count: u32) {
    for _ in 0..count {
        t.frame(MoveInput::default(), FRAME_S);
    }
}

/// The ship goes on as `path` of the time from now on.
fn fly(t: &mut Trial, path: impl Fn(f64, Pose) -> Pose + 'static) {
    let from = t.pose();
    t.path = Some(Box::new(move |s| path(s, from)));
}

fn turned(pose: Pose, axis: DVec3, angle: f64) -> Pose {
    let turn = DQuat::from_axis_angle(axis, angle);
    Pose::body_fixed(pose.position_m, turn * pose.orientation)
}

fn up(t: &Trial) -> DVec3 {
    t.view.camera.position.m.normalize()
}

fn high(v: DVec3, up: DVec3) -> f64 {
    v.dot(up).asin()
}

fn nose(t: &Trial) -> DVec3 {
    t.pose().dir_out(DVec3::NEG_Z)
}

/// The greatest turn of the view between two pictures in the next `count`.
fn worst_turn(t: &mut Trial, count: u32) -> f64 {
    let mut worst = 0.0_f64;
    for _ in 0..count {
        let before = t.view.camera.orientation();
        frames(t, 1);
        let turn = before.inverse() * t.view.camera.orientation();
        worst = worst.max(2.0 * turn.xyz().length().atan2(turn.w.abs()));
    }
    worst
}

#[test]
fn the_aim_stays_when_the_ship_turns_under_it() {
    let mut t = seated();
    t.view.steer_by_view(true, None);
    t.view.look(-100.0, 40.0);
    frames(&mut t, 30);
    let aim = t.view.aim_dir().unwrap();
    let axis = t.pose().position_m.normalize();
    fly(&mut t, move |s, from| {
        let lean = from.dir_out(DVec3::NEG_Z);
        let leaned = turned(from, lean, 0.8 * s.min(1.0));
        turned(leaned, axis, 40.0_f64.to_radians() * s.min(1.0))
    });
    for _ in 0..90 {
        frames(&mut t, 1);
        // The seat itself moves a little round the planet.
        assert!(angle(t.view.aim_dir().unwrap(), aim) < 1.0e-3);
        assert!(angle(t.view.camera.forward(), aim) < 1.0e-3);
        // The horizon lies level, however the ship leans.
        let right = t.view.camera.orientation() * DVec3::X;
        assert!(right.dot(up(&t)).abs() < 1.0e-9);
    }
    assert!(angle(nose(&t), aim) > 0.4);
}

#[test]
fn the_aim_stays_level_round_the_planet() {
    let mut t = seated();
    t.view.steer_by_view(true, None);
    t.view.look(30.0, 120.0);
    frames(&mut t, 30);
    let pitch = high(t.view.aim_dir().unwrap(), up(&t));
    assert!(pitch < -0.2);
    let axis = nose(&t);
    fly(&mut t, move |s, from| {
        let turn = DQuat::from_axis_angle(axis, (0.2 * s).min(FRAC_PI_2));
        Pose::body_fixed(turn * from.position_m, turn * from.orientation)
    });
    let start = up(&t);
    frames(&mut t, 600);
    assert!(angle(start, up(&t)) > 1.5);
    let feet_up = t.view.player.feet().m.normalize();
    let now = high(t.view.aim_dir().unwrap(), feet_up);
    assert!((now - pitch).abs() < 1.0e-6, "{now} for {pitch}");
}

#[test]
fn the_mouse_moves_the_aim_and_freely_only_the_view() {
    let mut t = seated();
    t.view.look(50.0, 0.0);
    assert_eq!(t.view.aim_dir(), None, "without steering there is none");
    t.view.steer_by_view(true, None);
    frames(&mut t, 30);
    let before = t.view.aim_dir().unwrap();
    t.view.look(-100.0, -40.0);
    frames(&mut t, 1);
    let aim = t.view.aim_dir().unwrap();
    // To port, and up.
    assert!(aim.dot(up(&t).cross(before)) > 0.2 && high(aim, up(&t)) > 0.09);
    assert!(angle(aim, t.view.camera.forward()) < 1.0e-6);
    t.view.look_freely(true);
    assert!(t.view.is_looking_freely());
    t.view.look(200.0, 150.0);
    frames(&mut t, 10);
    assert!(angle(t.view.aim_dir().unwrap(), aim) < 1.0e-6);
    assert!(angle(aim, t.view.camera.forward()) > 0.4);
    // The pitch ends before it loses its heading.
    t.view.look_freely(false);
    t.view.look(0.0, -1.0e5);
    assert!((high(t.view.aim_dir().unwrap(), up(&t)) - 1.3).abs() < 1.0e-3);
}

#[test]
fn free_look_ends_where_the_aim_is() {
    for px in [600.0, 1250.0, -1000.0] {
        let mut t = seated();
        t.view.steer_by_view(true, None);
        frames(&mut t, 30);
        t.view.look_freely(true);
        t.view.look(px, 100.0);
        frames(&mut t, 5);
        t.view.look_freely(false);
        let worst = worst_turn(&mut t, 25);
        assert!(worst < 0.3 && worst > 0.05, "{px}: {worst}");
        let aim = t.view.aim_dir().unwrap();
        assert!(angle(aim, t.view.camera.forward()) < 1.0e-6);
        assert!(angle(aim, nose(&t)) < 0.02);
    }
    // So does it when the keys are let go, as with the focus of the window.
    let mut t = seated();
    t.view.steer_by_view(true, None);
    t.view.look_freely(true);
    t.view.release_keys();
    assert!(!t.view.is_looking_freely());
}

#[test]
fn steering_starts_at_the_nose_from_a_look_at_the_panel() {
    let mut t = seated();
    let axis = nose(&t);
    fly(&mut t, move |s, from| turned(from, axis, 0.6 * s.min(1.0)));
    frames(&mut t, 90);
    t.view.look(250.0, 300.0);
    frames(&mut t, 2);
    assert!(angle(t.view.camera.forward(), nose(&t)) > 0.7);
    t.view.steer_by_view(true, None);
    let aim = t.view.aim_dir().unwrap();
    assert!(high(aim, up(&t)).abs() < 1.0e-6);
    assert!(angle(aim, nose(&t)) < 0.02);
    let worst = worst_turn(&mut t, 25);
    assert!(worst < 0.3, "{worst}");
    assert!(angle(t.view.camera.forward(), aim) < 1.0e-6);
    // Said again it changes nothing, and the end of it does not cut either.
    t.view.look(100.0, 0.0);
    let aim = t.view.aim_dir();
    t.view.steer_by_view(true, None);
    assert_eq!(t.view.aim_dir(), aim);
    frames(&mut t, 30);
    t.view.steer_by_view(false, None);
    assert_eq!(t.view.aim_dir(), None);
    let worst = worst_turn(&mut t, 25);
    assert!(worst < 0.3, "{worst}");
}

#[test]
fn keys_turn_the_aim_no_further_than_the_nose_follows() {
    let mut t = seated();
    t.view.steer_by_view(true, None);
    let from = t.view.aim_dir().unwrap();
    for _ in 0..120 {
        t.view.turn_aim(1.0, STEP_S);
    }
    let after = t.view.aim_dir().unwrap();
    assert!((angle(from, after) - 0.8).abs() < 1.0e-3);
    let starboard = nose(&t).cross(up(&t));
    assert!(after.dot(starboard) > 0.5);
    for _ in 0..600 {
        t.view.turn_aim(1.0, STEP_S);
    }
    assert!((angle(from, t.view.aim_dir().unwrap()) - 1.0).abs() < 1.0e-3);
    // Back is always open, and what the mouse did stays.
    t.view.look(800.0, 0.0);
    let far = t.view.aim_dir().unwrap();
    t.view.turn_aim(1.0, STEP_S);
    assert!(angle(far, t.view.aim_dir().unwrap()) < 1.0e-6);
    t.view.turn_aim(-1.0, STEP_S);
    assert!(angle(far, t.view.aim_dir().unwrap()) > 0.006);
}

#[test]
fn standing_up_ends_chase_and_free_look() {
    type Leave = fn(&mut Trial);
    let ways: [Leave; 3] = [
        |t| t.view.stand_up(&t.ships),
        |t| {
            let feet = t.pose().position_m.normalize() * (R + BODY_RADIUS_M);
            t.view.place(WorldPos::body_fixed(feet), DVec3::X);
        },
        |t| t.ships.remove(t.id),
    ];
    for (i, leave) in ways.into_iter().enumerate() {
        let mut t = seated();
        t.view.steer_by_view(true, None);
        t.view.toggle_chase();
        t.view.look_freely(true);
        frames(&mut t, 2);
        assert!(t.view.is_chasing() && t.view.is_looking_freely());
        leave(&mut t);
        if i == 2 {
            // The trial measures its ship, which is gone.
            let gravity = (STEP_S, G);
            let input = MoveInput::default();
            (t.view).step_walker(input, gravity.0, gravity.1, &t.ships, &sphere);
            t.view.follow_ships(&t.ships, 1.0);
            t.view.end_picture(&t.ships, Some(&*t.ground), FRAME_S);
        } else {
            frames(&mut t, 90);
        }
        assert_eq!(t.view.seat(), None);
        assert!(!t.view.is_chasing() && !t.view.is_looking_freely());
        assert_eq!(t.view.aim_dir(), None);
        assert_eq!(t.view.camera.position.m, t.view.player.drawn_eye().0);
        t.view.toggle_chase();
        t.view.steer_by_view(true, None);
        assert!(!t.view.is_chasing() && t.view.aim_dir().is_none());
    }
}

/// The chase camera against the middle of the ship: along the view, up, and its distance in radii.
fn behind(t: &Trial) -> (f64, f64, f64) {
    let (centre, radius) = t.ships.sphere(t.id).unwrap();
    let from = t.view.camera.position.m - centre;
    let up = centre.normalize();
    let pivot = from - up * (OVER_RADII * radius);
    (
        from.dot(t.view.camera.forward()) / radius,
        from.dot(up) / radius,
        pivot.length() / radius,
    )
}

#[test]
fn the_chase_camera_is_behind_and_over_the_ship() {
    let mut t = seated();
    t.view.steer_by_view(true, None);
    t.view.look(-300.0, 0.0);
    frames(&mut t, 30);
    let aim = t.view.aim_dir().unwrap();
    t.view.toggle_chase();
    frames(&mut t, 1);
    assert!(angle(t.view.camera.forward(), aim) < 1.0e-3);
    let right = t.view.camera.orientation() * DVec3::X;
    // Level at the seat, some metres round the small planet.
    assert!(right.dot(up(&t)).abs() < 5.0e-3);
    let (along, over, far) = behind(&t);
    assert!(along < -2.3 && over > 0.2, "{along} {over}");
    assert!((far - 2.4).abs() < 1.0e-6, "{far}");
    // The seat keeps the player, and gives its view back.
    assert_eq!(t.view.seat(), Some((t.id, 0)));
    let along = nose(&t);
    fly(&mut t, move |s, from| {
        Pose::body_fixed(from.position_m + along * (250.0 * s), from.orientation)
    });
    frames(&mut t, 240);
    let (_, _, far) = behind(&t);
    assert!((far - 2.4 * 1.15).abs() < 0.02, "{far}");
    t.view.toggle_chase();
    frames(&mut t, 1);
    assert_eq!(t.view.camera.position.m, t.view.player.drawn_eye().0);
    assert!(angle(t.view.camera.forward(), t.view.aim_dir().unwrap()) < 1.0e-3);
}

/// The sphere, and a thin wall across everything along a plane.
struct Walled {
    from: DVec3,
    towards_ship: DVec3,
}

impl Ground for Walled {
    fn distance_m(&self, p: DVec3) -> f64 {
        sphere(p).min((p - self.from).dot(self.towards_ship).abs() - 0.15)
    }

    fn gravity_m_s2(&self) -> f64 {
        G
    }

    fn terrain(&self) -> Option<crate::ship::around::Terrain<'_>> {
        None
    }
}

#[test]
fn the_chase_camera_keeps_clear_of_the_ground() {
    // Standing on the ground it is looked at from every side, also from below.
    let mut t = Trial::new(standing(0.9, 0.0));
    t.view.sit(&t.ships, t.id, 0);
    frames(&mut t, 60);
    t.view.toggle_chase();
    let away = |t: &Trial| {
        let (centre, radius) = t.ships.sphere(t.id).unwrap();
        (t.view.camera.position.m.distance(centre), radius)
    };
    let radius = away(&t).1;
    let (from, towards_ship) = {
        let (centre, _) = t.ships.sphere(t.id).unwrap();
        let ahead = nose(&t);
        (centre - ahead * (1.8 * radius), ahead)
    };
    for walled in [false, true] {
        if walled {
            t.ground = Box::new(Walled { from, towards_ship });
        }
        for i in 0..400 {
            t.view.look(31.0, 60.0 * (f64::from(i) * 0.05).sin());
            frames(&mut t, 1);
            let clear = t.ground.distance_m(t.view.camera.position.m);
            assert!(clear >= 1.499, "{clear} m clear at {i}, {walled}");
            let (far, _) = away(&t);
            assert!(far > radius - 1.0e-6, "in the hull: {far} of {radius}");
            assert!(far < 3.0 * radius);
        }
    }
    // Before the wall the camera comes nearer and still has the ship straight ahead.
    t.view.toggle_chase();
    t.view.toggle_chase();
    frames(&mut t, 60);
    let (along, _, far) = behind(&t);
    assert!(along > -2.0, "{along}");
    let (centre, _) = t.ships.sphere(t.id).unwrap();
    let pivot = centre + centre.normalize() * (OVER_RADII * radius);
    let to_ship = pivot - t.view.camera.position.m;
    assert!(angle(to_ship, t.view.camera.forward()) < 0.01, "{far}");
}

#[test]
fn the_chase_camera_does_not_shake_at_speed() {
    let mut t = seated();
    t.view.steer_by_view(true, None);
    t.view.toggle_chase();
    let along = nose(&t);
    fly(&mut t, move |s, from| {
        let place = from.position_m + along * (1600.0 * s);
        // As high as before, and level.
        let turn = DQuat::from_rotation_arc(from.position_m.normalize(), place.normalize());
        Pose::body_fixed(turn * from.position_m, turn * from.orientation)
    });
    frames(&mut t, 240);
    let mut before: Option<DVec3> = None;
    let mut worst = 0.0_f64;
    for i in 0..600 {
        let dt_s = 0.005 + 0.03 * (f64::from(i) * 0.7).sin().powi(2);
        t.frame(MoveInput::default(), dt_s);
        let at = (t.ships.pose(t.id).unwrap()).point_in(t.view.camera.position.m);
        worst = worst.max(before.map_or(0.0, |b| b.distance(at)));
        before = Some(at);
    }
    assert!(worst < 0.01, "{worst} m");
}

#[test]
fn chase_works_on_the_ground_and_on_a_course() {
    let mut t = seated();
    t.view.toggle_chase();
    frames(&mut t, 1);
    assert_eq!(t.view.aim_dir(), None);
    let from = t.view.camera.forward();
    t.view.look(200.0, 40.0);
    frames(&mut t, 1);
    let looks = t.view.camera.forward();
    assert!(angle(from, looks) > 0.4);
    // The ship turns and leans, the view does not.
    let axis = nose(&t);
    fly(&mut t, move |s, from| turned(from, axis, s.min(1.0)));
    frames(&mut t, 90);
    assert!(angle(looks, t.view.camera.forward()) < 1.0e-3);
    let right = t.view.camera.orientation() * DVec3::X;
    // Level at the seat, some metres round the small planet.
    assert!(right.dot(up(&t)).abs() < 5.0e-3);
    assert!((behind(&t).2 - 2.4).abs() < 0.01);
    // Back in the seat the view is that of the seat.
    t.view.toggle_chase();
    frames(&mut t, 1);
    assert!(angle(nose(&t), t.view.camera.forward()) < 1.0e-6);
}

#[test]
fn nothing_is_used_from_the_chase_camera() {
    let mut t = seated();
    t.view.toggle_chase();
    frames(&mut t, 1);
    assert_eq!(t.ships.aim(&t.view), None);
    assert_eq!(t.ships.use_aimed(&mut t.view, |_| true), None);
    assert_eq!((t.view.seat(), t.view.is_chasing()), (None, false));
}

/// A course that brakes flies with the nose behind (D93).
#[test]
fn the_aim_starts_along_the_way_of_a_fast_ship() {
    let mut t = seated();
    let way = -nose(&t) + up(&t) * 0.4;
    t.view.steer_by_view(true, Some(way));
    let aim = t.view.aim_dir().unwrap();
    // The seat has another up than the middle of the ship on so small a planet.
    assert!(angle(aim, -nose(&t)) < 5.0e-3);
    // It steers already: a later way changes nothing.
    t.view.steer_by_view(true, Some(nose(&t)));
    assert!(angle(t.view.aim_dir().unwrap(), aim) < 1.0e-6);
    // A half turn of the view, and no jump.
    assert!(worst_turn(&mut t, 90) < 0.1);
    assert!(angle(t.view.camera.forward(), aim) < 1.0e-2);
}

#[test]
fn a_way_straight_up_leaves_the_aim_at_the_nose() {
    for way in [DVec3::ZERO, DVec3::NAN] {
        let mut t = seated();
        t.view.steer_by_view(true, Some(way));
        assert!(angle(t.view.aim_dir().unwrap(), nose(&t)) < 1.0e-3);
    }
    let mut t = seated();
    let way = up(&t) * 300.0;
    t.view.steer_by_view(true, Some(way));
    assert!(angle(t.view.aim_dir().unwrap(), nose(&t)) < 1.0e-3);
}
