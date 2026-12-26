use super::*;

const R: f64 = 10_000.0;
const G: f64 = 9.81;

/// A smooth planet of radius `R`.
fn sphere(p: DVec3) -> f64 {
    p.length() - R
}

/// Metres along the surface north of the start column (+X), so the walk coordinate does
/// not turn with the body.
fn along_m(p: DVec3) -> f64 {
    let (north, _) = tangent_axes(DVec3::X);
    R * p.dot(north).atan2(p.dot(DVec3::X))
}

/// The planet with a 0.3 m ledge north of the start column and a 40 m wall 50 m further, as
/// the union of signed distance fields.
fn stepped(p: DVec3) -> f64 {
    let along = along_m(p);
    let r = p.length();
    let ground = r - R;
    let ledge = (-along).max(r - (R + 0.3));
    let wall = (50.0 - along).max(r - (R + 40.0));
    ground.min(ledge).min(wall)
}

fn at_surface(along_north_m: f64, height_m: f64) -> Player {
    let up = DVec3::X;
    let (north, _) = tangent_axes(up);
    let feet = up * (R + BODY_RADIUS_M + height_m) + north * along_north_m;
    Player::new(PlayerMode::Walk, WorldPos::body_fixed(feet))
}

/// A frame at 60 fps on the planet: two fixed steps.
fn frame(player: &mut Player, input: MoveInput, heading: DVec3, field: &impl Fn(DVec3) -> f64) {
    for _ in 0..2 {
        player.step(input, heading, STEP_S, G, Gait::GROUND, &radial_up, field);
    }
}

fn run(player: &mut Player, input: MoveInput, seconds: f64, field: &impl Fn(DVec3) -> f64) {
    let heading = tangent_axes(player.up()).0;
    let frames = (seconds / (1.0 / 60.0)).round() as u32;
    for _ in 0..frames {
        frame(player, input, heading, field);
    }
}

#[test]
fn lands_from_a_drop_and_rests_on_the_surface() {
    let mut p = at_surface(0.0, 5.0);
    run(&mut p, MoveInput::default(), 3.0, &sphere);
    assert!(p.grounded);
    assert!((p.at_m.length() - (R + BODY_RADIUS_M)).abs() < 0.01);
    assert!(p.speed_m_s() < 1.0e-6);
}

#[test]
fn walks_along_the_surface_without_leaving_it() {
    let mut p = at_surface(0.0, 0.0);
    run(&mut p, MoveInput::default(), 0.5, &sphere);
    let start = p.at_m;
    let input = MoveInput {
        forward: true,
        ..Default::default()
    };
    run(&mut p, input, 25.0, &sphere);
    let walked = R * start.angle_between(p.at_m);
    assert!((walked - 100.0).abs() < 2.0, "walked {walked} m");
    assert!((p.at_m.length() - (R + BODY_RADIUS_M)).abs() < 0.01);
    assert!(p.grounded);
}

#[test]
fn jumps_and_comes_back_down() {
    let mut p = at_surface(0.0, 0.0);
    run(&mut p, MoveInput::default(), 0.5, &sphere);
    let input = MoveInput {
        up: true,
        ..Default::default()
    };
    let mut highest = 0.0f64;
    let mut left_ground = false;
    let heading = tangent_axes(p.up()).0;
    for i in 0..180 {
        let input = if i == 0 { input } else { MoveInput::default() };
        frame(&mut p, input, heading, &sphere);
        highest = highest.max(p.at_m.length() - (R + BODY_RADIUS_M));
        left_ground |= !p.grounded;
    }
    assert!(left_ground);
    assert!(highest > 1.0 && highest < 1.6, "jump height {highest} m");
    assert!(p.grounded);
}

#[test]
fn a_fall_from_a_kilometre_never_ends_inside_the_surface() {
    let mut p = at_surface(0.0, 1000.0);
    let heading = tangent_axes(p.up()).0;
    for _ in 0..60 * 40 {
        frame(&mut p, MoveInput::default(), heading, &sphere);
        assert!(sphere(p.at_m) >= BODY_RADIUS_M - 1.0e-6);
        assert!(p.velocity_m_s.length() <= TERMINAL_SPEED_M_S + 1.0e-9);
    }
    assert!(p.grounded);
}

#[test]
fn climbs_a_step_but_not_a_wall() {
    let mut p = at_surface(-2.0, 0.0);
    run(&mut p, MoveInput::default(), 0.5, &stepped);
    let input = MoveInput {
        forward: true,
        ..Default::default()
    };
    run(&mut p, input, 3.0, &stepped);
    let along = along_m(p.at_m);
    assert!(along > 5.0, "stopped at the step, {along} m");
    assert!((p.at_m.length() - (R + 0.3 + BODY_RADIUS_M)).abs() < 0.05);
    run(&mut p, input, 30.0, &stepped);
    let along = along_m(p.at_m);
    assert!(along < 52.0, "walked through the wall, {along} m");
}

/// Flat ground meeting a plane rising at `angle_deg` 10 m north of the start column.
fn sloped(angle_deg: f64) -> impl Fn(DVec3) -> f64 {
    move |p: DVec3| {
        let along = along_m(p) - 10.0;
        let height = p.length() - R;
        let (sin, cos) = angle_deg.to_radians().sin_cos();
        let plane = height * cos - along * sin;
        height.min((-along).max(plane))
    }
}

#[test]
fn walking_into_a_wall_stays_on_the_ground() {
    let mut p = at_surface(45.0, 0.0);
    run(&mut p, MoveInput::default(), 0.5, &stepped);
    let input = MoveInput {
        forward: true,
        ..Default::default()
    };
    let heading = tangent_axes(p.up()).0;
    let rest = p.at_m.length();
    let mut airborne = 0;
    let mut highest: f64 = 0.0;
    for _ in 0..60 * 6 {
        frame(&mut p, input, heading, &stepped);
        airborne += u32::from(!p.grounded);
        highest = highest.max(p.at_m.length() - rest);
    }
    assert_eq!(airborne, 0, "left the ground at the wall");
    // The gradient blends the floor and the wall within a gradient step of the corner, so
    // the body may ride up that far and no further.
    assert!(highest < BODY_RADIUS_M, "hopped {highest} m at the wall");
    assert!(along_m(p.at_m) < 50.0);
}

#[test]
fn a_steep_slope_is_not_climbed_and_a_gentle_one_is() {
    for (angle_deg, climbs) in [(60.0, false), (40.0, true)] {
        let field = sloped(angle_deg);
        let mut p = at_surface(5.0, 0.0);
        run(&mut p, MoveInput::default(), 0.5, &field);
        let input = MoveInput {
            forward: true,
            ..Default::default()
        };
        let heading = tangent_axes(p.up()).0;
        let mut highest: f64 = 0.0;
        for _ in 0..60 * 6 {
            frame(&mut p, input, heading, &field);
            highest = highest.max(p.at_m.length() - (R + BODY_RADIUS_M));
        }
        let along = along_m(p.at_m) - 10.0;
        if climbs {
            assert!(
                along > 4.0 && highest > 3.0,
                "{angle_deg} deg: {along} m, {highest} m"
            );
        } else {
            assert!(
                highest < 0.6,
                "climbed {highest} m up a {angle_deg} degree slope"
            );
            assert!(along < 1.0, "{angle_deg} deg: {along} m along");
        }
    }
}

/// The up of a flat deck, as inside a ship: it has nothing to do with the planet's centre.
fn deck_up(_: DVec3) -> DVec3 {
    DVec3::Y
}

/// Where a walker rests on the deck `y = 0`. The radial up there is +X, along the deck.
const DECK_START: DVec3 = DVec3::new(5_000.0, BODY_RADIUS_M, 0.0);

fn on_deck() -> Player {
    Player::new(PlayerMode::Walk, WorldPos::body_fixed(DECK_START))
}

#[test]
fn walks_a_flat_deck_far_from_any_centre() {
    let field = |p: DVec3| p.y;
    let mut player = on_deck();
    let input = MoveInput {
        forward: true,
        ..Default::default()
    };
    for _ in 0..120 {
        player.step(input, DVec3::X, STEP_S, G, Gait::GROUND, &deck_up, &field);
    }
    let moved = player.at_m - DECK_START;
    assert!(
        player.grounded && moved.y.abs() < 1.0e-6 && moved.x > 3.0,
        "{moved}"
    );
    assert_eq!(player.up(), DVec3::Y);
    assert_eq!(player.eye_m(), player.at_m + DVec3::Y * EYE_ABOVE_FEET_M);
}

/// The head sphere is above the feet along the deck's up (`push_out`): a jump ends with the
/// head at the ceiling, not with the feet.
#[test]
fn the_head_meets_a_low_ceiling_over_a_flat_deck() {
    const CEILING_M: f64 = 2.2;
    let field = |p: DVec3| p.y.min(CEILING_M - p.y);
    let mut player = on_deck();
    let mut highest = 0.0f64;
    for i in 0..120 {
        let input = MoveInput {
            up: i == 10,
            ..Default::default()
        };
        player.step(input, DVec3::X, STEP_S, G, Gait::GROUND, &deck_up, &field);
        highest = highest.max(player.at_m.y);
    }
    let head_room = CEILING_M - BODY_RADIUS_M - HEAD_ABOVE_FEET_M;
    assert!(
        (highest - head_room).abs() < 0.02,
        "feet rose to {highest} m, the ceiling allows {head_room} m"
    );
    assert!(player.grounded);
}

/// A wall is steep against the deck's up (`sweep`), whichever way it faces: a 0.3 m ledge is
/// stepped up and a tall wall 8 m behind it is not.
#[test]
fn climbs_a_ledge_but_not_a_wall_on_a_flat_deck() {
    for side in [1.0, -1.0] {
        let along_m = |p: DVec3| (p.x - DECK_START.x) * side;
        let field = |p: DVec3| {
            let ledge = (2.0 - along_m(p)).max(p.y - 0.3);
            let wall = (10.0 - along_m(p)).max(p.y - 40.0);
            p.y.min(ledge).min(wall)
        };
        let mut player = on_deck();
        let input = MoveInput {
            forward: true,
            ..Default::default()
        };
        let mut walk = |seconds: f64| {
            for _ in 0..(seconds / STEP_S).round() as u32 {
                player.step(
                    input,
                    DVec3::X * side,
                    STEP_S,
                    G,
                    Gait::GROUND,
                    &deck_up,
                    &field,
                );
            }
            (along_m(player.at_m), player.at_m.y - BODY_RADIUS_M)
        };
        let (along, height) = walk(1.5);
        assert!(
            along > 4.0 && (height - 0.3).abs() < 0.05,
            "side {side}: {along} m along, {height} m up after the ledge"
        );
        // The body touches the wall with its own radius, and rides up no further than the
        // gradient blends the floor and the wall.
        let (along, height) = walk(4.0);
        assert!(
            (along - (10.0 - BODY_RADIUS_M)).abs() < 0.05 && height < 0.3 + BODY_RADIUS_M,
            "side {side}: {along} m along, {height} m up at the wall"
        );
    }
}

#[test]
fn keep_clear_lifts_a_point_out_of_the_ground() {
    let inside = DVec3::X * (R - 1.0);
    let out = keep_clear(inside, FLY_CLEARANCE_M, &sphere);
    assert!((out.length() - (R + FLY_CLEARANCE_M)).abs() < 1.0e-6);
    let high = DVec3::X * (R + 100.0);
    assert_eq!(keep_clear(high, FLY_CLEARANCE_M, &sphere), high);
}
