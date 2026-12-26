//! The player on the surface (M2.5): a kinematic character on the signed distance field under
//! gravity along the up its caller gives (radial on the planet) in walk mode, or the M2 fly camera
//! in fly mode. M5 may replace the walker with the physics library's character controller (D7);
//! the field query and the inputs stay the same.

use glam::DVec3;
use vx_core::WorldPos;

use crate::control::camera::MoveInput;
use crate::control::geometry::{radial_up, tangent_axes};

/// Fixed simulation step of the character and of the game, so the motion is the same at any frame
/// rate (rule 8).
pub const STEP_S: f64 = 1.0 / 120.0;
/// Steps run in one frame at most; time beyond them is dropped (`FixedStep`).
pub const MAX_STEPS_PER_FRAME: u32 = 8;
/// Radius of the sphere at the feet and of the sphere at the head.
pub const BODY_RADIUS_M: f64 = 0.4;
/// Height of the head sphere's centre above the feet sphere's centre: the body is 1.7 m tall.
const HEAD_ABOVE_FEET_M: f64 = 0.9;
/// Height of the eye above the feet sphere's centre.
pub const EYE_ABOVE_FEET_M: f64 = 1.3;
pub const WALK_SPEED_M_S: f64 = 4.0;
pub const SPRINT_SPEED_M_S: f64 = 8.0;
/// Time constant of the ground speed easing, so a start or a stop takes about 0.3 s (D47).
const GROUND_ACCEL_TAU_S: f64 = 0.1;
/// Upward speed of a jump: about 1.3 m high at 9.81 m/s^2.
pub const JUMP_SPEED_M_S: f64 = 5.0;
/// Cosine of the steepest ground that counts as standing, 50 degrees from the horizontal;
/// steeper ground is slid down under gravity.
const GROUND_SLOPE_LIMIT_COS: f64 = 0.642_787_61;
/// The fall speed is capped here: a real body has drag, and a voxel one must not tunnel.
const TERMINAL_SPEED_M_S: f64 = 60.0;
/// Acceleration from the movement keys in the air, as a fraction of the walk speed per second;
/// small, so a body pressed against a slope past the limit slides down it instead of up.
const AIR_CONTROL_PER_S: f64 = 0.5;
/// The feet snap down to ground this close below them, so walking over a bump or down a step
/// does not launch the body; at least the step height plus a margin.
const GROUND_SNAP_M: f64 = 0.45;
/// A body in the air lands once the floor is this close under the feet, so a landing never snaps.
const LANDING_RANGE_M: f64 = 0.08;
/// After a step up the body stays lifted this long while it walks over the ledge; a sphere can
/// only rest on a ledge once its centre is past the edge, which takes several fixed steps.
const STEP_HOLD_S: f64 = 0.5;
/// Height of a ledge the walker steps up without jumping; under the body radius so the lifted
/// retry of a blocked move starts clear of the ledge.
const STEP_HEIGHT_M: f64 = 0.35;
/// Push out passes per move; one contact needs one.
const PUSH_OUT_PASSES: u32 = 4;
/// Finite difference step of the field gradient.
const GRADIENT_STEP_M: f64 = 0.25;
/// Each move is cut into pieces no longer than this, so the push out never skips the surface.
const MAX_MOVE_M: f64 = 0.5 * BODY_RADIUS_M;
/// Clearance the fly camera keeps from the terrain.
pub const FLY_CLEARANCE_M: f64 = 2.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlayerMode {
    Fly,
    Walk,
}

impl PlayerMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::Fly => "fly",
            Self::Walk => "walk",
        }
    }
}

/// The character in walk mode. In walk mode `MoveInput::up` is the jump and `MoveInput::boost`
/// the sprint.
#[derive(Debug, Clone)]
pub struct Player {
    pub mode: PlayerMode,
    /// See [`Player::feet`].
    pub(crate) feet: WorldPos,
    /// See [`Player::up`].
    up: DVec3,
    pub(crate) velocity_m_s: DVec3,
    /// Level velocity the legs drive, eased towards the keys' target. Kept apart from
    /// `velocity_m_s` so a contact that redirects the velocity does not drain the ease.
    drive_m_s: DVec3,
    pub grounded: bool,
    ground_normal: DVec3,
    jump_held: bool,
    /// Time left of a step up's hold (see `STEP_HOLD_S`).
    step_hold_s: f64,
}

impl Player {
    /// A character at rest whose up is the radial one until it is placed or steps.
    pub(crate) fn new(mode: PlayerMode, feet: WorldPos) -> Self {
        Self {
            mode,
            feet,
            up: radial_up(feet.m),
            velocity_m_s: DVec3::ZERO,
            drive_m_s: DVec3::ZERO,
            grounded: false,
            ground_normal: radial_up(feet.m),
            jump_held: false,
            step_hold_s: 0.0,
        }
    }

    /// Centre of the feet sphere, body fixed.
    pub fn feet(&self) -> WorldPos {
        self.feet
    }

    /// The up at the feet since the last step or placement.
    pub(crate) fn up(&self) -> DVec3 {
        self.up
    }

    pub(crate) fn eye_m(&self) -> DVec3 {
        self.feet.m + self.up() * EYE_ABOVE_FEET_M
    }

    /// Puts the feet under an eye position, at rest. `up_at` is the unit up at a point.
    pub(crate) fn stand_under_eye(&mut self, eye_m: DVec3, up_at: &impl Fn(DVec3) -> DVec3) {
        self.feet.m = eye_m - up_at(eye_m) * EYE_ABOVE_FEET_M;
        self.up = up_at(self.feet.m);
        self.velocity_m_s = DVec3::ZERO;
        self.drive_m_s = DVec3::ZERO;
        self.grounded = false;
    }

    pub(crate) fn speed_m_s(&self) -> f64 {
        self.velocity_m_s.length()
    }

    /// Runs one fixed step of `dt_s`. `heading` is the camera's forward, `g_m_s2` the gravity
    /// against the up, `up_at` the unit up at a point and `field` the signed distance in metres
    /// (negative inside).
    pub(crate) fn step(
        &mut self,
        input: MoveInput,
        heading: DVec3,
        dt_s: f64,
        g_m_s2: f64,
        up_at: &impl Fn(DVec3) -> DVec3,
        field: &impl Fn(DVec3) -> f64,
    ) {
        let up = up_at(self.feet.m);
        let forward = heading - up * heading.dot(up);
        let forward = forward.normalize_or(tangent_axes(up).0);
        let right = forward.cross(up);
        let axis = |pos: bool, neg: bool| f64::from(u8::from(pos)) - f64::from(u8::from(neg));
        let wish = (forward * axis(input.forward, input.back)
            + right * axis(input.right, input.left))
        .normalize_or_zero();
        let speed = if input.boost {
            SPRINT_SPEED_M_S
        } else {
            WALK_SPEED_M_S
        };
        let jump = input.up && !self.jump_held;
        self.jump_held = input.up;

        if self.grounded {
            // Walk level with the horizon: the push out carries the body up walkable slopes and
            // the ground snap down them. A velocity along the probed ground plane would gain a
            // radial part at the foot of a wall, where the gradient blends the floor and the
            // wall, and launch the body.
            let along = (wish - up * wish.dot(up)).normalize_or_zero();
            let blend = 1.0 - (-dt_s / GROUND_ACCEL_TAU_S).exp();
            let level = self.drive_m_s - up * self.drive_m_s.dot(up);
            self.drive_m_s = level + (along * speed - level) * blend;
            self.velocity_m_s = self.drive_m_s;
            if jump {
                self.velocity_m_s += up * JUMP_SPEED_M_S;
                self.grounded = false;
            }
        } else {
            let mut v = self.velocity_m_s - up * (g_m_s2 * dt_s);
            // Air control accelerates along the keys but never past the ground speed.
            let v_up = v.dot(up);
            let mut tangent = v - up * v_up + wish * (speed * AIR_CONTROL_PER_S * dt_s);
            let tangent_speed = tangent.length();
            if tangent_speed > speed {
                tangent *= speed / tangent_speed;
            }
            v = tangent + up * v_up.max(-TERMINAL_SPEED_M_S);
            self.drive_m_s = tangent;
            self.velocity_m_s = v;
        }

        let delta = self.velocity_m_s * dt_s;
        let start = self.feet.m;
        let mut moved = sweep(start, delta, self.velocity_m_s, up_at, field);
        // A wall at the feet while walking: retry the move from a step height up. Only a ledge
        // passes: the lifted move touches no wall and the ground under the front of the lifted
        // body is within the slope limit, so a tall wall and a steep slope (whose ground ahead
        // is the slope itself) both fail.
        if moved.wall.is_some() && self.grounded {
            let lifted = start + up * STEP_HEIGHT_M;
            let clear = |p: DVec3| field(p) >= BODY_RADIUS_M;
            if clear(lifted) && clear(lifted + up * HEAD_ABOVE_FEET_M) {
                let retry = sweep(lifted, delta, self.velocity_m_s, up_at, field);
                let front = retry.pos + delta.normalize_or_zero() * BODY_RADIUS_M;
                let range_m = STEP_HEIGHT_M + GROUND_SNAP_M;
                if retry.wall.is_none() && ground_probe(front, range_m, up_at, field).is_some() {
                    moved = retry;
                    self.step_hold_s = STEP_HOLD_S;
                }
            }
        }
        if self.grounded && moved.wall.is_some() {
            // The legs cannot push the body up a wall or a slope past the limit: the velocity
            // redirected along the contact keeps only its level part.
            let v_up = moved.velocity.dot(up);
            if v_up > 0.0 {
                moved.velocity -= up * v_up;
            }
        }
        let mut pos = moved.pos;
        self.velocity_m_s = moved.velocity;
        self.step_hold_s = (self.step_hold_s - dt_s).max(0.0);

        // Ground probe at the feet: resting on ground within the slope limit zeroes the speed
        // into it. A gap below closes so bumps do not launch the body, unless something holds
        // the body up: a slope contact carries it uphill, a step up keeps it over a ledge.
        let up = up_at(pos);
        let rising = self.velocity_m_s.dot(up) > 0.0 && !self.grounded;
        let range_m = if self.grounded {
            GROUND_SNAP_M
        } else {
            LANDING_RANGE_M
        };
        match (rising, ground_probe(pos, range_m, up_at, field)) {
            (false, Some((gap_m, n))) => {
                let held = moved.touched || (self.step_hold_s > 0.0 && gap_m > LANDING_RANGE_M);
                if gap_m > 0.0 && !held {
                    pos -= up * gap_m;
                    self.step_hold_s = 0.0;
                }
                let into = self.velocity_m_s.dot(n);
                if into < 0.0 {
                    self.velocity_m_s -= n * into;
                }
                let v_up = self.velocity_m_s.dot(up);
                if v_up > 0.0 {
                    self.velocity_m_s -= up * v_up;
                }
                self.grounded = true;
                self.ground_normal = n;
            }
            _ => self.grounded = false,
        }
        self.feet.m = pos;
        self.up = up_at(pos);
    }
}

/// Ground under the feet at `pos`: the gap between the bottom of the feet sphere and the field
/// straight below it (negative when the sphere rests on a slope), and the surface normal there,
/// when the ground is within `range_m` and the slope limit. The gap and the normal are read at
/// the bottom of the sphere rather than at its centre, where a touching wall holds the distance
/// at the body radius and the gradient blends the floor with the wall.
fn ground_probe(
    pos: DVec3,
    range_m: f64,
    up_at: &impl Fn(DVec3) -> DVec3,
    field: &impl Fn(DVec3) -> f64,
) -> Option<(f64, DVec3)> {
    let up = up_at(pos);
    let (gap_m, n) = distance_and_normal(pos - up * BODY_RADIUS_M, up_at, field);
    (gap_m < range_m && n.dot(up) >= GROUND_SLOPE_LIMIT_COS).then_some((gap_m, n))
}

/// The outcome of a swept move.
struct Moved {
    pos: DVec3,
    velocity: DVec3,
    /// The normal of the last contact steeper than the slope limit (a wall), if any.
    wall: Option<DVec3>,
    /// Whether any contact pushed the body during the move.
    touched: bool,
}

/// Moves from `start` by `delta` in pieces no longer than `MAX_MOVE_M`, pushing the body out of
/// the field after each and taking the speed into every contact, so the body slides along walls
/// instead of pressing harder every step.
fn sweep(
    start: DVec3,
    delta: DVec3,
    mut velocity: DVec3,
    up_at: &impl Fn(DVec3) -> DVec3,
    field: &impl Fn(DVec3) -> f64,
) -> Moved {
    let pieces = (delta.length() / MAX_MOVE_M).ceil().max(1.0);
    let mut pos = start;
    let mut wall = None;
    let mut touched = false;
    for _ in 0..pieces as u32 {
        pos += delta / pieces;
        let contact;
        (pos, contact) = push_out(pos, up_at, field);
        if let Some(n) = contact {
            touched = true;
            let into = velocity.dot(n);
            if into < 0.0 {
                velocity -= n * into;
            }
            if n.dot(up_at(pos)) < GROUND_SLOPE_LIMIT_COS {
                wall = Some(n);
            }
        }
    }
    Moved {
        pos,
        velocity,
        wall,
        touched,
    }
}

/// Moves a point out of the field until both body spheres are clear of it, and returns the
/// normal of the last contact.
fn push_out(
    mut pos: DVec3,
    up_at: &impl Fn(DVec3) -> DVec3,
    field: &impl Fn(DVec3) -> f64,
) -> (DVec3, Option<DVec3>) {
    let mut contact = None;
    for _ in 0..PUSH_OUT_PASSES {
        let up = up_at(pos);
        let mut moved = false;
        for offset in [0.0, HEAD_ABOVE_FEET_M] {
            let (d, n) = distance_and_normal(pos + up * offset, up_at, field);
            if d < BODY_RADIUS_M {
                pos += n * (BODY_RADIUS_M - d);
                contact = Some(n);
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }
    (pos, contact)
}

/// Signed distance at `p` and the outward unit normal of the field there, by central
/// differences; the up stands in where the gradient vanishes.
fn distance_and_normal(
    p: DVec3,
    up_at: &impl Fn(DVec3) -> DVec3,
    field: &impl Fn(DVec3) -> f64,
) -> (f64, DVec3) {
    let h = GRADIENT_STEP_M;
    let d = field(p);
    let g = DVec3::new(
        field(p + DVec3::X * h) - field(p - DVec3::X * h),
        field(p + DVec3::Y * h) - field(p - DVec3::Y * h),
        field(p + DVec3::Z * h) - field(p - DVec3::Z * h),
    );
    (d, g.normalize_or(up_at(p)))
}

/// Keeps a free flying position at least `clearance_m` outside the planet's field.
pub fn keep_clear(pos: DVec3, clearance_m: f64, field: &impl Fn(DVec3) -> f64) -> DVec3 {
    let (d, n) = distance_and_normal(pos, &radial_up, field);
    if d < clearance_m {
        pos + n * (clearance_m - d)
    } else {
        pos
    }
}

#[cfg(test)]
mod tests {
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
            player.step(input, heading, STEP_S, G, &radial_up, field);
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
        assert!((p.feet.m.length() - (R + BODY_RADIUS_M)).abs() < 0.01);
        assert!(p.speed_m_s() < 1.0e-6);
    }

    #[test]
    fn walks_along_the_surface_without_leaving_it() {
        let mut p = at_surface(0.0, 0.0);
        run(&mut p, MoveInput::default(), 0.5, &sphere);
        let start = p.feet.m;
        let input = MoveInput {
            forward: true,
            ..Default::default()
        };
        run(&mut p, input, 25.0, &sphere);
        let walked = R * start.angle_between(p.feet.m);
        assert!((walked - 100.0).abs() < 2.0, "walked {walked} m");
        assert!((p.feet.m.length() - (R + BODY_RADIUS_M)).abs() < 0.01);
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
            highest = highest.max(p.feet.m.length() - (R + BODY_RADIUS_M));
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
            assert!(sphere(p.feet.m) >= BODY_RADIUS_M - 1.0e-6);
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
        let along = along_m(p.feet.m);
        assert!(along > 5.0, "stopped at the step, {along} m");
        assert!((p.feet.m.length() - (R + 0.3 + BODY_RADIUS_M)).abs() < 0.05);
        run(&mut p, input, 30.0, &stepped);
        let along = along_m(p.feet.m);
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
        let rest = p.feet.m.length();
        let mut airborne = 0;
        let mut highest: f64 = 0.0;
        for _ in 0..60 * 6 {
            frame(&mut p, input, heading, &stepped);
            airborne += u32::from(!p.grounded);
            highest = highest.max(p.feet.m.length() - rest);
        }
        assert_eq!(airborne, 0, "left the ground at the wall");
        // The gradient blends the floor and the wall within a gradient step of the corner, so
        // the body may ride up that far and no further.
        assert!(highest < BODY_RADIUS_M, "hopped {highest} m at the wall");
        assert!(along_m(p.feet.m) < 50.0);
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
                highest = highest.max(p.feet.m.length() - (R + BODY_RADIUS_M));
            }
            let along = along_m(p.feet.m) - 10.0;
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
            player.step(input, DVec3::X, STEP_S, G, &deck_up, &field);
        }
        let moved = player.feet.m - DECK_START;
        assert!(
            player.grounded && moved.y.abs() < 1.0e-6 && moved.x > 3.0,
            "{moved}"
        );
        assert_eq!(player.up(), DVec3::Y);
        assert_eq!(player.eye_m(), player.feet.m + DVec3::Y * EYE_ABOVE_FEET_M);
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
            player.step(input, DVec3::X, STEP_S, G, &deck_up, &field);
            highest = highest.max(player.feet.m.y);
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
                    player.step(input, DVec3::X * side, STEP_S, G, &deck_up, &field);
                }
                (along_m(player.feet.m), player.feet.m.y - BODY_RADIUS_M)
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
}
