use super::*;
use crate::control::player::STEP_S;
use crate::ship::trial::{R, SILL_M, Trial, sphere, standing};
use vx_core::Pose;

/// Height of the feet over the ship's floor at rest.
const FEET_Y: f64 = SILL_M + BODY_RADIUS_M;

fn walk() -> MoveInput {
    MoveInput {
        forward: true,
        ..Default::default()
    }
}

/// The way from the ground to the far room.
const WAY_IN: [(f64, f64); 5] = [
    (5.0, 2.125),
    (0.9, 2.125),
    (0.3, 0.7),
    (-0.375, 0.1),
    (-0.375, -1.4),
];

fn go_in(t: &mut Trial) {
    for (x, z) in WAY_IN {
        assert!(t.walk_to(x, z, false), "stuck at {} for {x} {z}", t.feet());
    }
    assert_eq!(t.view.aboard(), Some(t.id));
}

fn go_out(t: &mut Trial) {
    for (x, z) in WAY_IN.into_iter().rev() {
        assert!(t.walk_to(x, z, false), "stuck at {} for {x} {z}", t.feet());
    }
}

fn assert_smooth(t: &Trial, what: &str) {
    println!("{what}: {:?}", t.worst);
    assert!(t.worst.up_turn_rad <= 0.7501_f64.to_radians(), "{what}");
    assert!(t.worst.crossings > 0, "{what}");
    assert!(t.worst.crossing_m < 1.0e-6, "{what}");
    assert!(t.worst.crossing_rad < 1.0e-9, "{what}");
}

#[test]
fn a_walk_from_the_ground_to_the_far_room_and_back() {
    for roll in [0.0_f64, 20.0, -15.0] {
        let mut t = Trial::new(standing(0.9, roll.to_radians()));
        t.open();
        assert!(t.on_ground());
        go_in(&mut t);
        let room = t.ships.room_name(t.id, t.view.player.eye_m());
        assert_eq!(room, Some("front"));
        assert!((t.feet().y - FEET_Y).abs() < 1.0e-3, "{}", t.feet());
        assert!(t.view.player.up().distance(t.pose().dir_out(DVec3::Y)) < 1.0e-9);
        go_out(&mut t);
        assert!(t.on_ground(), "{roll}: {}", t.feet());
        assert!((sphere(t.view.player.feet().m) - BODY_RADIUS_M).abs() < 0.01);
        // To the way of one step over the planet.
        assert!(
            t.view
                .player
                .up()
                .distance(t.view.player.feet().m.normalize())
                < 1.0e-5
        );
        assert_smooth(&t, &format!("roll {roll}"));
    }
}

#[test]
fn nobody_slides_on_a_ramp_or_a_leaning_floor() {
    for roll in [0.0_f64, 20.0, -15.0] {
        let mut t = Trial::new(standing(0.9, roll.to_radians()));
        t.open();
        for (x, z) in [(2.6, 2.125), (0.9, 2.125)] {
            assert!(t.walk_to(x, z, false));
            t.steps(120, MoveInput::default());
            let feet = t.view.player.local_feet_m();
            t.steps(1200, MoveInput::default());
            assert_eq!(t.view.player.local_feet_m(), feet, "roll {roll}, x {x}");
            assert!(t.view.player.grounded);
        }
    }
}

/// The picture of a flying ship as its passenger sees it.
#[test]
fn standing_aboard_a_ship_in_flight_nothing_moves() {
    let mut worst = (0.0_f64, 0.0_f64);
    for speed_m_s in [0.0, 180.0, 1600.0] {
        let start = standing(0.9, 0.0);
        let mut t = Trial::new(start);
        t.open();
        go_in(&mut t);
        let feet = t.view.player.local_feet_m();
        let clear_m = t.ships.distance_aboard_m(t.id, feet).unwrap();
        assert!((clear_m - BODY_RADIUS_M).abs() < 0.01, "{clear_m}");
        let eye_in_ship = t.view.player.local_eye_m();
        let view_in_ship = t.view.camera.local_forward();
        let along = start.dir_out(DVec3::NEG_Z);
        let up = start.position_m.normalize();
        t.path = Some(Box::new(move |s: f64| {
            let turn = DQuat::from_axis_angle(up, 0.5 * s)
                * DQuat::from_axis_angle(along, 0.6 * (0.9 * s).sin());
            let place = start.position_m + along * (speed_m_s * s) + up * s;
            Pose::body_fixed(place, turn * start.orientation)
        }));
        let (mut time_s, mut frame) = (0.0, 0_u32);
        while time_s < 60.0 {
            // From 5 to 45 ms, with a hitch now and then that drops steps.
            let dt_s = match frame % 97 {
                96 => 0.2,
                k => 0.005 + 0.04 * (f64::from(k) * 0.7).sin().powi(2),
            };
            frame += 1;
            time_s += dt_s;
            t.frame(MoveInput::default(), dt_s);
            let camera = &t.view.camera;
            let camera_m = camera.position.m;
            let drawn = &t.ships.draws(camera_m)[0];
            // The camera is the origin of what is drawn.
            let off = drawn.offset_m + drawn.rotation * eye_in_ship.as_vec3();
            worst.0 = worst.0.max(f64::from(off.length()));
            let view = drawn.rotation.as_dquat() * view_in_ship;
            worst.1 = worst.1.max(view.cross(camera.forward()).length());
            assert_eq!(t.view.player.local_feet_m(), feet);
            assert!(t.view.player.grounded);
            // At speed the picture shows the ship metres from where the last step left it.
            let feet_shown = t.ships.pose(t.id).unwrap().point_in(t.view.player.feet().m);
            let off_m = t.ships.distance_aboard_m(t.id, feet_shown).unwrap() - clear_m;
            assert!(off_m.abs() < 1.0e-6, "{off_m}");
        }
        assert_eq!(t.view.aboard(), Some(t.id));
    }
    println!(
        "in flight: eye off by {} m, view by {} rad",
        worst.0, worst.1
    );
    assert!(worst.0 < 1.0e-4 && worst.1 < 1.0e-5, "{worst:?}");
}

#[test]
fn a_step_off_the_side_of_the_ramp_falls_to_the_ground() {
    let mut t = Trial::new(standing(1.2, 20_f64.to_radians()));
    t.open();
    assert!(t.walk_to(5.0, 2.125, false));
    assert!(t.walk_to(2.1, 2.125, false), "{}", t.feet());
    assert_eq!(t.view.aboard(), Some(t.id));
    t.face(DVec3::Z);
    t.steps(180, walk());
    t.steps(120, MoveInput::default());
    assert!(t.on_ground(), "{}", t.feet());
    assert!((sphere(t.view.player.feet().m) - BODY_RADIUS_M).abs() < 0.01);
    assert_smooth(&t, "off the side");
}

#[test]
fn boarding_moves_neither_eye_nor_view_and_takes_on_the_ships_motion() {
    let pose = standing(0.9, 0.3);
    let feet = pose.point_out(DVec3::new(2.5, 0.8, 2.1));
    let mut player = Player::new(PlayerMode::Walk, vx_core::WorldPos::body_fixed(feet));
    let (eye, up) = (player.eye_m(), player.up());
    let ship_m_s = DVec3::new(100.0, -40.0, 3.0);
    player.board(ShipId(0), pose, pose, ship_m_s);
    assert!(player.eye_m().distance(eye) < 1.0e-8);
    assert!(player.up().distance(up) < 1.0e-12);
    assert!((player.speed_m_s() - ship_m_s.length()).abs() < 1.0e-9);
    player.leave(pose, ship_m_s);
    assert!(player.eye_m().distance(eye) < 1.0e-8);
    assert!(player.speed_m_s() < 1.0e-9);
}

#[test]
fn a_shut_door_holds_a_sprinter_and_never_shuts_on_a_body() {
    let mut t = Trial::new(standing(0.45, 0.0));
    assert!(!t.walk_to(0.9, 2.125, true));
    assert!(t.on_ground() && t.feet().x > 1.75, "{}", t.feet());

    // From inside, too.
    t.open();
    assert!(t.walk_to(5.0, 2.125, false) && t.walk_to(0.5, 2.125, false));
    t.ships.set_door(t.id, 0, false);
    t.steps(130, MoveInput::default());
    assert_eq!(t.ships.door(t.id, 0), 0.0);
    assert!(!t.walk_to(3.0, 2.125, true));
    assert!(t.feet().x < 1.5, "{}", t.feet());

    // In the doorway and on the ramp the door opens again.
    t.open();
    for x in [1.6, 2.6] {
        assert!(t.walk_to(x, 2.125, false), "{}", t.feet());
        t.ships.set_door(t.id, 0, false);
        t.steps(240, MoveInput::default());
        assert_eq!(t.ships.door(t.id, 0), 1.0, "at {x}");
    }
}

/// Holds W against walls and corners: the body neither climbs nor shakes, and slides along.
#[test]
fn walls_and_corners_hold_without_a_shake() {
    let mut t = Trial::new(standing(0.9, 0.0));
    t.open();
    go_in(&mut t);
    for way in [
        DVec3::NEG_X,
        DVec3::new(-1.0, 0.0, 0.3),
        DVec3::new(-1.0, 0.0, -1.0),
        DVec3::new(0.2, 0.0, 1.0),
        DVec3::new(-1.0, 0.0, 1.0),
    ] {
        t.face(way);
        t.steps(900, walk());
        t.worst = Default::default();
        t.steps(240, walk());
        assert!(
            t.worst.eye_jerk_m < 5.0e-4,
            "{way}: {:?} at {}",
            t.worst,
            t.feet()
        );
        assert!((t.feet().y - FEET_Y).abs() < 2.0e-3, "{way}: {}", t.feet());
    }
}

#[test]
fn a_doorway_lets_a_slanted_walk_through() {
    let mut t = Trial::new(standing(0.9, 0.0));
    t.open();
    go_in(&mut t);
    // Out of the far room again, aiming past either post by less than the body is wide.
    for (x, z) in [(-0.95, 0.4), (-0.375, -1.4), (0.2, 0.4)] {
        t.worst = Default::default();
        assert!(t.walk_to(x, z, true), "stuck at {}", t.feet());
        assert!((t.feet().y - FEET_Y).abs() < 2.0e-3);
    }
}

#[test]
fn a_seat_takes_the_eye_and_gives_the_feet_back() {
    let mut t = Trial::new(standing(0.9, 0.1));
    t.open();
    go_in(&mut t);
    t.view.set_key(winit::keyboard::KeyCode::KeyW, true);
    let before = t.view.camera.position.m;
    t.view.sit(&t.ships, t.id, 0);
    assert_eq!(t.view.seat(), Some((t.id, 0)));
    assert_eq!(t.view.input, MoveInput::default());
    assert!(t.view.camera.position.m.distance(before) < 1.0e-6);
    // Glides, never cuts.
    let mut last = before;
    for _ in 0..80 {
        t.steps(1, walk());
        let now = t.view.camera.position.m;
        assert!(now.distance(last) < 0.05, "{}", now.distance(last));
        last = now;
    }
    let model = crate::ship::testship::test_ship();
    let seat = &model.seats[0];
    let eye = t.pose().point_in(t.view.camera.position.m);
    assert!(eye.distance(seat.eye_m) < 1.0e-6, "{eye}");
    let ahead = t.pose().dir_in(t.view.camera.forward());
    assert!(ahead.distance(seat.facing) < 1.0e-6, "{ahead}");

    // V does nothing in a seat nor aboard.
    t.view.toggle_mode();
    assert_eq!(t.view.seat(), Some((t.id, 0)));
    t.view.stand_up(&t.ships);
    assert_eq!((t.view.seat(), t.view.aboard()), (None, Some(t.id)));
    t.view.toggle_mode();
    assert_eq!(t.view.player.mode, PlayerMode::Walk);
    t.steps(120, MoveInput::default());
    let stand = seat.stand_m + DVec3::Y * BODY_RADIUS_M;
    assert!(t.feet().distance(stand) < 1.0e-3, "{}", t.feet());
}

#[test]
fn a_seat_has_its_own_field_of_view() {
    let mut t = Trial::new(standing(0.9, 0.0));
    t.open();
    go_in(&mut t);
    let deg = |t: &Trial| t.view.camera.projection().fov_y_rad.to_degrees();
    let on_foot = t.view.camera.projection().fov_y_rad;
    // Eased, never a jump, and there after 0.3 s.
    let ease = |t: &mut Trial, to: f32| {
        let mut last = deg(t);
        let all = (to - last).abs();
        for _ in 0..40 {
            t.step(MoveInput::default());
            assert!((deg(t) - last).abs() < 0.1 * all, "{last} to {}", deg(t));
            last = deg(t);
        }
        assert!((last - to).abs() < 1.0e-4, "{last}");
    };
    t.view.sit(&t.ships, t.id, 0);
    ease(&mut t, 66.0);
    t.view.stand_up(&t.ships);
    ease(&mut t, on_foot.to_degrees());
    assert_eq!(t.view.camera.projection().fov_y_rad, on_foot);

    // For a picture at once, and back when the player is put elsewhere.
    t.view.sit(&t.ships, t.id, 0);
    t.view.end_lens_ease(&t.ships);
    assert!((deg(&t) - 66.0).abs() < 1.0e-4);
    let feet = t.pose().point_out(DVec3::X * 20.0).normalize() * (R + BODY_RADIUS_M);
    t.view.place(
        vx_core::WorldPos::body_fixed(feet),
        t.pose().dir_out(DVec3::Z),
    );
    ease(&mut t, on_foot.to_degrees());
}

#[test]
fn placed_outside_the_player_is_on_the_planet() {
    let mut t = Trial::new(standing(0.9, 0.0));
    t.open();
    go_in(&mut t);
    t.view.sit(&t.ships, t.id, 0);
    let feet = t.pose().point_out(DVec3::X * 20.0).normalize() * (R + BODY_RADIUS_M);
    let heading = t.pose().dir_out(DVec3::Z);
    t.view.set_key(winit::keyboard::KeyCode::KeyW, true);
    t.view.place(vx_core::WorldPos::body_fixed(feet), heading);
    assert_eq!(t.view.input, MoveInput::default());
    assert!(t.on_ground() && t.view.aboard().is_none());
    assert!(t.view.camera.forward().dot(heading) > 0.999);
    t.steps(60, MoveInput::default());
    assert!(t.view.player.feet().m.distance(feet) < 0.01);
}

#[test]
fn a_ship_taken_away_leaves_its_passenger_in_the_air() {
    let mut t = Trial::new(standing(0.9, 0.0));
    t.open();
    go_in(&mut t);
    let feet = t.view.player.feet().m;
    t.ships.remove(t.id);
    // Without the trial, which looks for its ship.
    t.view
        .step_walker(MoveInput::default(), STEP_S, 9.81, &t.ships, &sphere);
    assert!(t.on_ground());
    assert!(t.view.player.feet().m.distance(feet) < 0.01);
}

#[test]
fn the_view_finds_the_door_but_not_through_a_wall() {
    let mut t = Trial::new(standing(0.45, 0.0));
    assert!(t.ships.aim(&t.view).is_none(), "out of reach");
    assert!(t.walk_to(3.3, 2.125, false), "{}", t.feet());
    t.face(DVec3::NEG_X);
    let aim = t.ships.aim(&t.view).unwrap();
    assert_eq!((aim.ship, aim.spot), (t.id, 0));
    assert!(
        (aim.distance_m - (t.feet().x - 1.75)).abs() < 1.0e-3,
        "{aim:?}"
    );
    t.face(DVec3::X);
    assert!(t.ships.aim(&t.view).is_none());
}

#[test]
fn a_wall_hides_a_spot_in_reach() {
    let far = || {
        let mut model = crate::ship::testship::test_ship();
        model.spots[0].reach_m = 5.0;
        model
    };
    let mut t = Trial::of(far, standing(0.45, 0.0));
    t.open();
    go_in(&mut t);
    let look = |t: &mut Trial| {
        let eye = t.pose().point_in(t.view.camera.position.m);
        t.face(DVec3::new(1.5, 1.25, 1.7) - eye);
        t.ships.aim(&t.view)
    };
    // Through the passage, then with the partition between.
    assert!(t.walk_to(-0.7, -1.2, false));
    assert!(look(&mut t).is_some(), "{}", t.feet());
    assert!(t.walk_to(0.05, -1.2, false));
    t.steps(1, MoveInput::default());
    assert!(t.feet().x > 0.1, "{}", t.feet());
    assert!(look(&mut t).is_none(), "{}", t.feet());
}

/// A ramp that comes out where somebody stands shoves and lifts, but throws nobody.
#[test]
fn a_ramp_moves_whoever_stands_before_it_gently() {
    for x in [2.3, 3.0, 3.6] {
        let mut t = Trial::new(standing(0.45, 0.0));
        assert!(t.walk_to(x + 0.25, 2.125, false), "{}", t.feet());
        t.worst = Default::default();
        t.open();
        assert!(t.worst.eye_jerk_m < 0.06, "{x}: {:?}", t.worst);
    }
}

/// On the ramp of a leaning ship the walker's up is between two; the seat straightens it slowly.
#[test]
fn sitting_down_turns_the_up_no_faster_than_walking() {
    let mut t = Trial::new(standing(0.9, 20_f64.to_radians()));
    t.open();
    assert!(t.walk_to(5.0, 2.125, false) && t.walk_to(3.0, 2.125, false));
    assert_eq!(t.view.aboard(), Some(t.id));
    let lean = t.view.player.local_up().cross(DVec3::Y).length();
    assert!(lean > 0.1, "{lean}");
    let (eye, up) = (t.view.camera.position.m, t.view.camera.up());
    t.view.sit(&t.ships, t.id, 0);
    assert!(t.view.camera.position.m.distance(eye) < 1.0e-6);
    assert!(t.view.camera.up().distance(up) < 1.0e-9);
    t.worst = Default::default();
    t.steps(120, MoveInput::default());
    assert!(t.worst.up_turn_rad <= UP_TURN_RAD_S * STEP_S * 1.0001);
    assert_eq!(t.view.player.local_up(), DVec3::Y);
}

/// A reload may take the seat away from under the pilot.
#[test]
fn a_seat_that_is_gone_lets_the_player_up() {
    let mut t = Trial::new(standing(0.9, 0.0));
    t.open();
    go_in(&mut t);
    t.view.sit(&t.ships, t.id, 0);
    t.steps(90, MoveInput::default());
    t.ships.edit_model(t.id, |m| m.seats.clear());
    t.view.stand_up(&t.ships);
    assert_eq!((t.view.seat(), t.view.aboard()), (None, Some(t.id)));
    // On the cushion, which is still there, and down from it.
    t.steps(120, MoveInput::default());
    assert!(
        t.view.player.grounded && t.feet().y > FEET_Y,
        "{}",
        t.feet()
    );
    assert!(t.walk_to(-0.7, -1.7, false), "{}", t.feet());
    assert!((t.feet().y - FEET_Y).abs() < 2.0e-3, "{}", t.feet());
}

/// The planet of the scene's own tests, whose ground is no sphere: past the border where the walk
/// beside a ship begins, up, down and across a slope.
#[test]
fn the_way_past_a_ship_on_a_slope_is_smooth() {
    let scene = crate::scene::tests::scene();
    let radius = scene.planet().radius_m();
    let height = |dir: DVec3| scene.sampler().height_m(dir);
    // The first dry place that falls by 15 to 22 degrees.
    let (up, down, slope) = (0..4000)
        .find_map(|i| {
            let a = f64::from(i) * 0.01;
            let up = DVec3::new(a.cos(), 0.3 * (0.7 * a).sin(), a.sin()).normalize();
            let (east, north) = up.any_orthonormal_pair();
            let rise =
                |d: DVec3| (height((up * radius + d * 10.0).normalize()) - height(up)) / 10.0;
            let fall = -(east * rise(east) + north * rise(north));
            let slope = fall.length().atan().to_degrees();
            (height(up) > 5.0 && (15.0..22.0).contains(&slope))
                .then(|| (up, fall.normalize(), slope))
        })
        .expect("a slope on the planet");
    let origin = up * (radius + height(up) + 1.5);
    let mut t = Trial::new(crate::ship::level_pose(origin, down.cross(up)));
    t.ground = Box::new(scene);
    let border = t.ships.radius_m(t.id) + 1.5;
    let side = down.cross(up);
    let past = up.cross(down);
    for (way, past) in [(down, past), (-down, past), (side, -down), (-side, -down)] {
        // Past the hull, not into it.
        let from = up * radius - way * (border + 4.0) + past * 4.4;
        let dir = from.normalize();
        let start = dir * (radius + height_of(&t, dir) + 1.0);
        t.view.place(vx_core::WorldPos::body_fixed(start), way);
        t.steps(240, MoveInput::default());
        let mut worst = [0.0_f64; 3];
        let mut near = false;
        let mut seen = [0; 3];
        for _ in 0..3000 {
            if t.view.player.feet().m.dot(way) > border + 4.0 {
                break;
            }
            t.view.camera.face(way);
            t.worst = Default::default();
            t.step(walk());
            assert!(t.view.player.grounded && t.on_ground(), "{}", t.feet());
            let now = t.ships.beside(t.view.player.feet().m).is_some();
            // On the open ground, beside the ship, and over the border between the two.
            let place = if now != near { 2 } else { usize::from(now) };
            near = now;
            worst[place] = worst[place].max(t.worst.eye_jerk_m);
            seen[place] += 1;
        }
        println!(
            "slope {slope:.0}: jerk open {:.4}, beside {:.4}, border {:.4}, steps {seen:?}",
            worst[0], worst[1], worst[2]
        );
        assert!(seen[0] > 100 && seen[1] > 100 && seen[2] == 2, "{seen:?}");
        // The walk beside the ship and the change to it are no rougher than the open ground.
        assert!(worst[1] <= worst[0] && worst[2] <= worst[0], "{worst:?}");
    }
}

fn height_of(t: &Trial, dir: DVec3) -> f64 {
    -t.ground.distance_m(dir * R)
}

#[test]
fn the_walk_aboard_counts_as_the_ships_time() {
    let mut t = Trial::new(standing(0.9, 0.0));
    t.steps(1, walk());
    let eye = t.view.camera.position.m;
    t.ships.draws(eye);
    t.steps(200, walk());
    t.ships.draws(eye);
    let near = t.ships.stats().spent.main_ms;
    // The same steps far away from the ship.
    let far = t.pose().point_out(DVec3::X * 200.0).normalize() * (R + BODY_RADIUS_M);
    t.view.place(vx_core::WorldPos::body_fixed(far), DVec3::X);
    t.steps(200, walk());
    t.ships.draws(eye);
    let away = t.ships.stats().spent.main_ms;
    println!("200 steps: {near:.3} ms beside the ship, {away:.3} ms away");
    assert!(near > away, "{near} {away}");
}
