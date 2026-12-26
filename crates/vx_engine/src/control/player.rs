//! The player on the surface (M2.5): a kinematic character on the signed distance field under
//! gravity along the up its caller gives (radial on the planet) in walk mode, or the M2 fly camera
//! in fly mode. Aboard a ship the same walker steps in ship space (D86).

mod close;
#[cfg(test)]
mod tests;

use glam::{DQuat, DVec3};
use vx_core::{Pose, WorldPos};
use vx_physics::ShipId;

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
pub(crate) const HEAD_ABOVE_FEET_M: f64 = 0.9;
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
pub(crate) const GROUND_SLOPE_LIMIT_COS: f64 = 0.642_787_61;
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

/// What the walker is on, and with it the frame its feet, velocity and up are kept in (D86).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Footing {
    /// The planet, or the air over it: the body fixed frame.
    Ground,
    /// A ship's rooms or its ramp: ship space. `pose` is the ship's, as the engine last wrote it.
    Aboard { ship: ShipId, pose: Pose },
    /// A seat, in ship space too.
    Seated {
        ship: ShipId,
        seat: usize,
        pose: Pose,
    },
}

impl Footing {
    fn pose(&self) -> Option<&Pose> {
        match self {
            Self::Ground => None,
            Self::Aboard { pose, .. } | Self::Seated { pose, .. } => Some(pose),
        }
    }
}

/// How the walker moves where it is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Gait {
    pub walk_m_s: f64,
    pub sprint_m_s: f64,
    /// Cosine of the steepest ground that counts as standing. Read in close quarters.
    pub steepest_cos: f64,
    /// Aboard or beside a ship: walls and floors are met apart, see [`close`].
    pub close: bool,
}

impl Gait {
    pub const GROUND: Self = Self {
        walk_m_s: WALK_SPEED_M_S,
        sprint_m_s: SPRINT_SPEED_M_S,
        steepest_cos: GROUND_SLOPE_LIMIT_COS,
        close: false,
    };
    /// In a ship's rooms and on its ramp.
    pub const ABOARD: Self = Self {
        walk_m_s: 2.6,
        sprint_m_s: 4.5,
        close: true,
        ..Self::GROUND
    };
}

/// Seconds the eye takes to a seat and back, so that sitting down is no cut.
const GLIDE_S: f64 = 0.6;

/// The way of the eye to or from a seat.
#[derive(Debug, Clone, Copy)]
struct Glide {
    /// From where the eye belongs to where it started.
    offset_m: DVec3,
    left_s: f64,
}

/// The character in walk mode. In walk mode `MoveInput::up` is the jump and `MoveInput::boost`
/// the sprint.
#[derive(Debug, Clone)]
pub struct Player {
    pub mode: PlayerMode,
    footing: Footing,
    /// Centre of the feet sphere, like every vector here in the frame of the footing.
    at_m: DVec3,
    up: DVec3,
    velocity_m_s: DVec3,
    /// Level velocity the legs drive, eased towards the keys' target. Kept apart from
    /// `velocity_m_s` so a contact that redirects the velocity does not drain the ease.
    drive_m_s: DVec3,
    pub grounded: bool,
    ground_normal: DVec3,
    jump_held: bool,
    /// Time left of a step up's hold (see `STEP_HOLD_S`).
    step_hold_s: f64,
    /// Level velocity of the ship last stepped off, kept while in the air. The keys work against
    /// it.
    carried_m_s: DVec3,
    glide: Option<Glide>,
    /// The eye and the up before the last step, `None` after a jump to another place.
    last: Option<(DVec3, DVec3)>,
    /// How far between the last two steps the picture is.
    shown: f64,
}

impl Player {
    /// A character at rest whose up is the radial one until it is placed or steps.
    pub(crate) fn new(mode: PlayerMode, feet: WorldPos) -> Self {
        Self {
            mode,
            footing: Footing::Ground,
            at_m: feet.m,
            up: radial_up(feet.m),
            velocity_m_s: DVec3::ZERO,
            drive_m_s: DVec3::ZERO,
            grounded: false,
            ground_normal: radial_up(feet.m),
            jump_held: false,
            step_hold_s: 0.0,
            carried_m_s: DVec3::ZERO,
            glide: None,
            last: None,
            shown: 1.0,
        }
    }

    pub fn footing(&self) -> Footing {
        self.footing
    }

    /// Centre of the feet sphere, body fixed.
    pub fn feet(&self) -> WorldPos {
        WorldPos::body_fixed(self.out(self.at_m))
    }

    /// The up at the feet since the last step or placement, body fixed.
    pub(crate) fn up(&self) -> DVec3 {
        self.base() * self.up
    }

    /// The eye in the body fixed frame.
    #[cfg(test)]
    pub(crate) fn eye_m(&self) -> DVec3 {
        self.out(self.local_eye_m())
    }

    /// [`Player::feet`] in the frame of the footing.
    pub(crate) fn local_feet_m(&self) -> DVec3 {
        self.at_m
    }

    /// [`Player::up`] in the frame of the footing.
    pub(crate) fn local_up(&self) -> DVec3 {
        self.up
    }

    pub(crate) fn local_eye_m(&self) -> DVec3 {
        let eye = self.at_m + self.up * EYE_ABOVE_FEET_M;
        self.glide
            .map_or(eye, |g| eye + g.offset_m * smooth(g.left_s / GLIDE_S))
    }

    /// Keeps the eye as it is, for the pictures between it and the next step.
    pub(crate) fn mark(&mut self) {
        self.last = Some((self.local_eye_m(), self.up));
    }

    /// Sets how far between the last two steps the picture is.
    pub(crate) fn show(&mut self, alpha: f64) {
        self.shown = alpha;
    }

    /// The eye, body fixed, and the up, in the frame of the footing, of this frame's picture.
    pub(crate) fn drawn_eye(&self) -> (DVec3, DVec3) {
        let (eye, up) = (self.local_eye_m(), self.up);
        let (eye, up) = self.last.map_or((eye, up), |(last_eye, last_up)| {
            let between = |a: DVec3, b: DVec3| a + (b - a) * self.shown;
            let turned = if last_up == up {
                up
            } else {
                between(last_up, up).normalize_or(up)
            };
            (between(last_eye, eye), turned)
        });
        (self.out(eye), up)
    }

    /// Turns the frame of the footing into the body fixed one.
    pub(crate) fn base(&self) -> DQuat {
        self.footing
            .pose()
            .map_or(DQuat::IDENTITY, |p| p.orientation)
    }

    fn out(&self, local_m: DVec3) -> DVec3 {
        self.footing
            .pose()
            .map_or(local_m, |p| p.point_out(local_m))
    }

    /// Takes the pose of the ship the walker is in: after the ships' step, and as drawn before the
    /// camera.
    pub(crate) fn carry(&mut self, now: Pose) {
        if let Footing::Aboard { pose, .. } | Footing::Seated { pose, .. } = &mut self.footing {
            *pose = now;
        }
    }

    /// Goes over to the frame of a ship, without moving. `ship_m_s` is the ship's own velocity at
    /// the feet, `before` its pose at the start of the step.
    pub(crate) fn board(&mut self, ship: ShipId, before: Pose, pose: Pose, ship_m_s: DVec3) {
        self.velocity_m_s -= ship_m_s;
        self.drive_m_s -= ship_m_s;
        self.carried_m_s = DVec3::ZERO;
        self.last = (self.last).map(|(eye, up)| (before.point_in(eye), before.dir_in(up)));
        self.at_m = pose.point_in(self.at_m);
        self.turn_vectors(pose.orientation.inverse());
        self.footing = Footing::Aboard { ship, pose };
    }

    /// Goes over to the body fixed frame, without moving; the way back from [`Player::board`].
    pub(crate) fn leave(&mut self, before: Pose, ship_m_s: DVec3) {
        let Some(pose) = self.footing.pose().copied() else {
            return;
        };
        self.at_m = pose.point_out(self.at_m);
        self.turn_vectors(pose.orientation);
        self.velocity_m_s += ship_m_s;
        self.drive_m_s += ship_m_s;
        self.carried_m_s = ship_m_s;
        self.last = (self.last).map(|(eye, up)| (before.point_out(eye), before.dir_out(up)));
        self.footing = Footing::Ground;
    }

    /// Goes over from one ship to another that lies at rest against it, without moving. `into` is the
    /// old ship's space as it lies in the new one's.
    pub(crate) fn cross(&mut self, ship: ShipId, pose: Pose, into: &Pose) {
        self.at_m = into.point_out(self.at_m);
        self.turn_vectors(into.orientation);
        self.last = (self.last).map(|(eye, up)| (into.point_out(eye), into.dir_out(up)));
        self.footing = Footing::Aboard { ship, pose };
    }

    /// Stands still where it is.
    pub(crate) fn halt(&mut self) {
        self.rest(true);
    }

    fn turn_vectors(&mut self, turn: DQuat) {
        for v in [
            &mut self.up,
            &mut self.velocity_m_s,
            &mut self.drive_m_s,
            &mut self.ground_normal,
        ] {
            *v = turn * *v;
        }
        if let Some(glide) = &mut self.glide {
            glide.offset_m = turn * glide.offset_m;
        }
    }

    /// Puts the feet of whoever is in a ship to a place in it, at rest, and lets the eye glide
    /// there. The up stays; the steps turn it.
    pub(crate) fn settle(&mut self, footing: Footing, feet_m: DVec3) {
        let eye = self.local_eye_m();
        self.footing = footing;
        self.at_m = feet_m;
        self.rest(true);
        self.glide = None;
        self.glide = Some(Glide {
            offset_m: eye - self.local_eye_m(),
            left_s: GLIDE_S,
        });
    }

    /// Moves the eye along its glide.
    pub(crate) fn glide(&mut self, dt_s: f64) {
        if let Some(glide) = &mut self.glide {
            glide.left_s -= dt_s;
            if glide.left_s <= 0.0 {
                self.glide = None;
            }
        }
    }

    /// Share of the glide still to go, 0 without one.
    pub(crate) fn glide_left(&self) -> f64 {
        self.glide.map_or(0.0, |g| smooth(g.left_s / GLIDE_S))
    }

    /// Puts the feet under an eye position on the planet, at rest. `up_at` is the unit up at a
    /// point.
    pub(crate) fn stand_under_eye(&mut self, eye_m: DVec3, up_at: &impl Fn(DVec3) -> DVec3) {
        self.stand_at(eye_m - up_at(eye_m) * EYE_ABOVE_FEET_M, up_at);
    }

    /// Puts the feet to a point on the planet, at rest.
    pub(crate) fn stand_at(&mut self, feet_m: DVec3, up_at: &impl Fn(DVec3) -> DVec3) {
        self.footing = Footing::Ground;
        self.glide = None;
        self.last = None;
        self.at_m = feet_m;
        self.up = up_at(feet_m);
        self.rest(false);
    }

    fn rest(&mut self, grounded: bool) {
        self.velocity_m_s = DVec3::ZERO;
        self.drive_m_s = DVec3::ZERO;
        self.carried_m_s = DVec3::ZERO;
        self.step_hold_s = 0.0;
        self.grounded = grounded;
        self.ground_normal = self.up;
    }

    /// Sets the up a step starts with.
    pub(crate) fn turn_up(&mut self, up: DVec3) {
        self.up = up;
    }

    pub(crate) fn speed_m_s(&self) -> f64 {
        self.velocity_m_s.length()
    }

    /// Runs one fixed step of `dt_s` in the frame of the footing. `heading` is the camera's
    /// forward, `g_m_s2` the gravity against the up, `up_at` the unit up at a point and `field` the
    /// signed distance in metres (negative inside).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step(
        &mut self,
        input: MoveInput,
        heading: DVec3,
        dt_s: f64,
        g_m_s2: f64,
        gait: Gait,
        up_at: &impl Fn(DVec3) -> DVec3,
        field: &impl Fn(DVec3) -> f64,
    ) {
        let up = up_at(self.at_m);
        let forward = heading - up * heading.dot(up);
        let forward = forward.normalize_or(tangent_axes(up).0);
        let right = forward.cross(up);
        let axis = |pos: bool, neg: bool| f64::from(u8::from(pos)) - f64::from(u8::from(neg));
        let wish = (forward * axis(input.forward, input.back)
            + right * axis(input.right, input.left))
        .normalize_or_zero();
        let speed = if input.boost {
            gait.sprint_m_s
        } else {
            gait.walk_m_s
        };
        let jump = input.up && !self.jump_held;
        self.jump_held = input.up;

        let carried = self.carried_m_s - up * self.carried_m_s.dot(up);
        if self.grounded {
            // Walk level with the horizon: the push out carries the body up walkable slopes and
            // the ground snap down them. A velocity along the probed ground plane would gain a
            // radial part at the foot of a wall, where the gradient blends the floor and the
            // wall, and launch the body.
            let along = (wish - up * wish.dot(up)).normalize_or_zero();
            let blend = 1.0 - (-dt_s / GROUND_ACCEL_TAU_S).exp();
            let level = self.drive_m_s - up * self.drive_m_s.dot(up) - carried;
            self.drive_m_s = carried + level + (along * speed - level) * blend;
            self.velocity_m_s = self.drive_m_s;
            if jump {
                self.velocity_m_s += up * JUMP_SPEED_M_S;
                self.grounded = false;
            }
        } else {
            let mut v = self.velocity_m_s - up * (g_m_s2 * dt_s);
            // Air control accelerates along the keys but never past the ground speed.
            let v_up = v.dot(up);
            let mut tangent = v - up * v_up - carried + wish * (speed * AIR_CONTROL_PER_S * dt_s);
            let tangent_speed = tangent.length();
            if tangent_speed > speed {
                tangent *= speed / tangent_speed;
            }
            tangent += carried;
            v = tangent + up * v_up.max(-TERMINAL_SPEED_M_S);
            self.drive_m_s = tangent;
            self.velocity_m_s = v;
        }

        if gait.close {
            self.move_close(up, gait.steepest_cos, dt_s, field);
        } else {
            self.move_open(up, dt_s, up_at, field);
        }
        if self.grounded {
            self.carried_m_s = DVec3::ZERO;
        }
    }

    /// The step's move over open ground.
    fn move_open(
        &mut self,
        up: DVec3,
        dt_s: f64,
        up_at: &impl Fn(DVec3) -> DVec3,
        field: &impl Fn(DVec3) -> f64,
    ) {
        let delta = self.velocity_m_s * dt_s;
        let start = self.at_m;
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
        self.at_m = pos;
        self.up = up_at(pos);
    }
}

/// From 0 to 1 with a soft start and end.
pub(crate) fn smooth(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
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
    let d = field(p);
    (
        d,
        gradient(p, GRADIENT_STEP_M, field).normalize_or(up_at(p)),
    )
}

/// Central differences over `h` to either side, unscaled.
fn gradient(p: DVec3, h: f64, field: &impl Fn(DVec3) -> f64) -> DVec3 {
    DVec3::new(
        field(p + DVec3::X * h) - field(p - DVec3::X * h),
        field(p + DVec3::Y * h) - field(p - DVec3::Y * h),
        field(p + DVec3::Z * h) - field(p - DVec3::Z * h),
    )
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
