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
    assert!(t.worst.crossing_m < 1.0e-3, "{what}");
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
        let eye_in_ship = t.view.player.local_eye_m();
        let view_in_ship = t.view.camera.local_forward();
        let along = start.dir_out(DVec3::NEG_Z);
        let up = start.position_m.normalize();
        let mut clock = vx_core::FixedStep::new(STEP_S, 8);
        let (mut time_s, mut flown_s, mut frame) = (0.0, 0.0, 0_u32);
        while time_s < 60.0 {
            // From 5 to 45 ms, with a hitch now and then that drops steps.
            let dt_s = match frame % 97 {
                96 => 0.2,
                k => 0.005 + 0.04 * (f64::from(k) * 0.7).sin().powi(2),
            };
            frame += 1;
            time_s += dt_s;
            for _ in 0..clock.advance(dt_s) {
                flown_s += STEP_S;
                let turn = DQuat::from_axis_angle(up, 0.5 * flown_s)
                    * DQuat::from_axis_angle(along, 0.6 * (0.9 * flown_s).sin());
                let place = start.position_m + along * (speed_m_s * flown_s) + up * flown_s;
                let pose = Pose::body_fixed(place, turn * start.orientation);
                t.ships.step(STEP_S, &t.view.player, Some(&sphere));
                t.ships.fly_to(t.id, pose);
                t.view
                    .step_walker(MoveInput::default(), STEP_S, 9.81, &t.ships, &sphere);
            }
            t.show(clock.alpha());
            let camera = &t.view.camera;
            let camera_m = camera.position.m;
            let drawn = &t.ships.draws(camera_m)[0];
            // The camera is the origin of what is drawn.
            let off = drawn.offset_m + drawn.rotation * eye_in_ship.as_vec3();
            worst.0 = worst.0.max(f64::from(off.length()));
            let view = drawn.rotation.as_dquat() * view_in_ship;
            worst.1 = worst.1.max(view.cross(camera.forward()).length());
            assert_eq!(t.view.player.local_feet_m(), feet);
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
    player.board(ShipId(0), pose, ship_m_s);
    assert!(player.eye_m().distance(eye) < 1.0e-8);
    assert!(player.up().distance(up) < 1.0e-12);
    assert!((player.speed_m_s() - ship_m_s.length()).abs() < 1.0e-9);
    player.leave(ship_m_s);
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
fn placed_outside_the_player_is_on_the_planet() {
    let mut t = Trial::new(standing(0.9, 0.0));
    t.open();
    go_in(&mut t);
    t.view.sit(&t.ships, t.id, 0);
    let feet = t.pose().point_out(DVec3::X * 20.0).normalize() * (R + BODY_RADIUS_M);
    let heading = t.pose().dir_out(DVec3::Z);
    t.view.place(vx_core::WorldPos::body_fixed(feet), heading);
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
    t.ships.step(STEP_S, &t.view.player, Some(&sphere));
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
