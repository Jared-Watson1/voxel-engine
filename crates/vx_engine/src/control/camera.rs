use glam::{DMat3, DQuat, DVec3, Mat4};
use vx_core::{Projection, WorldPos};

/// Slowest and fastest speed factors; scrolling moves between them logarithmically.
pub const MIN_SPEED_SCALE: f64 = 0.01;
pub const MAX_SPEED_SCALE: f64 = 100.0;
/// Speed factor per scroll line.
const SCROLL_SPEED_FACTOR: f64 = 1.25;
/// Mouse look sensitivity in radians per pixel of mouse motion.
pub(crate) const LOOK_RAD_PER_PIXEL: f64 = 0.0025;
/// Pitch stops this far short of straight up or down so the heading stays defined.
const PITCH_LIMIT_RAD: f64 = 0.01;
/// Cruise speed at and below `FLY_FLOOR_ALTITUDE_M` at a speed scale of 1 (D47).
pub const FLY_BASE_M_S: f64 = 12.0;
/// Altitudes below this fly as if at this altitude, so the camera never stalls on the ground.
pub const FLY_FLOOR_ALTITUDE_M: f64 = 20.0;
/// Exponent of the cruise speed over the altitude ratio: sublinear, so a climb raises the speed
/// gently (about 152 m/s at 1 km, 3.0 km/s at 100 km).
pub const FLY_ALTITUDE_EXPONENT: f64 = 0.65;
/// Speed multiplier while the boost key is held; the precision key divides by the same factor.
pub const BOOST_FACTOR: f64 = 4.0;
/// Time constant of the velocity easing while the target speed is higher than the current one.
const ACCEL_TAU_S: f64 = 0.3;
/// Time constant of the velocity easing otherwise, so the camera glides to rest after release.
const BRAKE_TAU_S: f64 = 0.2;

/// Cruise speed in metres per second at `altitude_m` above the terrain for a speed scale of 1.
pub fn cruise_speed_m_s(altitude_m: f64) -> f64 {
    FLY_BASE_M_S
        * (altitude_m.max(FLY_FLOOR_ALTITUDE_M) / FLY_FLOOR_ALTITUDE_M).powf(FLY_ALTITUDE_EXPONENT)
}

/// Movement keys held this frame, in camera local axes; up and down follow the local vertical.
/// `boost` (Shift) multiplies the fly speed and sprints on foot, `slow` (Control) divides the
/// fly speed (D47).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MoveInput {
    pub forward: bool,
    pub back: bool,
    pub left: bool,
    pub right: bool,
    pub up: bool,
    pub down: bool,
    pub boost: bool,
    pub slow: bool,
    /// The left and right arrow keys, which move neither the camera nor the walker: a game's own,
    /// for example to drift a ship sideways.
    pub arrow_left: bool,
    pub arrow_right: bool,
}

/// What the movement keys come to as pairs: each is -1, 0 or 1, and both keys of a pair cancel.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct MoveAxes {
    /// W against S.
    pub ahead: f64,
    /// D against A.
    pub starboard: f64,
    /// Up against down.
    pub up: f64,
    /// The right arrow against the left one.
    pub drift: f64,
}

impl MoveInput {
    /// The keys as axes.
    pub fn axes(&self) -> MoveAxes {
        let axis = |plus: bool, minus: bool| f64::from(i8::from(plus) - i8::from(minus));
        MoveAxes {
            ahead: axis(self.forward, self.back),
            starboard: axis(self.right, self.left),
            up: axis(self.up, self.down),
            drift: axis(self.arrow_right, self.arrow_left),
        }
    }
}

/// Free fly camera with an f64 position in the planet's body fixed frame (D4) whose horizon stays
/// level: up is the radial direction from the planet centre, so the camera can fly around the
/// whole planet and out to orbit without a pole singularity or accumulated roll.
///
/// On foot the walker gives the up, and aboard a ship the view is kept in ship space (D86): it
/// turns with the ship to the last bit, and only `base` changes.
///
/// View space is right handed with the camera looking down -Z and +Y up.
#[derive(Debug, Clone)]
pub struct FlyCamera {
    pub position: WorldPos,
    /// Turns the frame the view is kept in into the body fixed one: the ship's orientation as
    /// drawn, or nothing.
    base: DQuat,
    /// The view in that frame.
    local: DQuat,
    /// What the picture is still off the view while that glides, in the camera's own space.
    pub(crate) ease: DQuat,
    /// The walker's up in that frame; `None` for the radial one of the free camera.
    walker_up: Option<DVec3>,
    /// Multiplies the cruise speed; scrolling changes it.
    pub speed_scale: f64,
    /// Velocity in the body fixed frame, eased towards the held keys' target (D47).
    pub(crate) velocity_m_s: DVec3,
    /// Speed of the last update in metres per second, for the overlay.
    pub speed_m_s: f64,
    pub(crate) projection: Projection,
}

impl FlyCamera {
    /// The lens: the field of view and the shape of the picture.
    pub fn projection(&self) -> Projection {
        self.projection
    }

    pub(crate) fn looking_at(position: WorldPos, target: DVec3, projection: Projection) -> Self {
        let mut camera = Self {
            position,
            base: DQuat::IDENTITY,
            local: DQuat::IDENTITY,
            ease: DQuat::IDENTITY,
            walker_up: None,
            speed_scale: 1.0,
            velocity_m_s: DVec3::ZERO,
            speed_m_s: 0.0,
            projection,
        };
        camera.face(target - position.m);
        camera
    }

    /// The up the view is level with: the walker's, or the radial one at the camera (+Y at the
    /// planet centre itself).
    pub fn up(&self) -> DVec3 {
        self.base * self.local_up()
    }

    fn local_up(&self) -> DVec3 {
        self.walker_up
            .unwrap_or_else(|| self.base.inverse() * self.position.m.normalize_or(DVec3::Y))
    }

    pub(crate) fn orientation(&self) -> DQuat {
        let view = self.base * self.local;
        if self.ease == DQuat::IDENTITY {
            view
        } else {
            (view * self.ease).normalize()
        }
    }

    pub fn forward(&self) -> DVec3 {
        if self.ease == DQuat::IDENTITY {
            self.base * self.local_forward()
        } else {
            self.orientation() * DVec3::NEG_Z
        }
    }

    /// The view direction in the frame of the walker's footing.
    pub(crate) fn local_forward(&self) -> DVec3 {
        self.local * DVec3::NEG_Z
    }

    /// Turns the camera to look along `direction`, level with the local horizon.
    pub(crate) fn face(&mut self, direction: DVec3) {
        self.face_local(self.base.inverse() * direction);
    }

    /// Has another up in the frame of the walker's footing, without carrying the view with it.
    pub(crate) fn stand_in(&mut self, up: DVec3) {
        self.walker_up = Some(up);
    }

    /// [`FlyCamera::face`] with a direction in the frame of the walker's footing.
    pub(crate) fn face_local(&mut self, direction: DVec3) {
        let up = self.local_up();
        let forward = direction.normalize_or(-up);
        self.local = level_orientation(forward, up, self.local_forward());
    }

    pub(crate) fn look(&mut self, dx_px: f64, dy_px: f64) {
        let up = self.local_up();
        let yaw = DQuat::from_axis_angle(up, -dx_px * LOOK_RAD_PER_PIXEL);
        let right = self.local * DVec3::X;
        let pitch = DQuat::from_axis_angle(right, -dy_px * LOOK_RAD_PER_PIXEL);
        let forward = yaw * pitch * self.local_forward();
        self.local = level_orientation(forward, up, self.local_forward());
    }

    /// Takes over how the frame of the view now lies; the view turns with it.
    pub(crate) fn turn_base(&mut self, base: DQuat) {
        self.base = base;
    }

    /// Keeps the view in another frame from here on, without turning it.
    pub(crate) fn change_base(&mut self, base: DQuat) {
        if base == self.base {
            return;
        }
        let change = base.inverse() * self.base;
        self.local = (change * self.local).normalize();
        self.walker_up = self.walker_up.map(|up| change * up);
        self.base = base;
    }

    /// Puts the camera to the walker's eye. `up` is the walker's in the frame of its footing and
    /// `base` turns that frame into the body fixed one. The view turns with the up, so its pitch
    /// against the horizon stays.
    pub(crate) fn follow(&mut self, eye_m: DVec3, up: DVec3, base: DQuat) {
        let before = self.local_up();
        self.base = base;
        self.position.m = eye_m;
        self.walker_up = Some(up);
        if up != before {
            let forward = DQuat::from_rotation_arc(before, up) * self.local_forward();
            self.local = level_orientation(forward, up, forward);
        }
        self.velocity_m_s = DVec3::ZERO;
    }

    /// Scales the speed factor per scroll line, clamped to the range.
    pub(crate) fn scroll(&mut self, lines: f64) {
        self.speed_scale = (self.speed_scale * SCROLL_SPEED_FACTOR.powf(lines))
            .clamp(MIN_SPEED_SCALE, MAX_SPEED_SCALE);
    }

    /// Removes the velocity component along `direction` when it points the opposite way, so a
    /// clearance push does not leave the camera driving into the ground.
    pub(crate) fn cancel_velocity_against(&mut self, direction: DVec3) {
        let into = self.velocity_m_s.dot(direction);
        if into < 0.0 {
            self.velocity_m_s -= direction * into;
            self.speed_m_s = self.velocity_m_s.length();
        }
    }

    /// Eases the velocity towards the held keys at the cruise speed for `altitude_m` (time
    /// constants 0.3 s accelerating, 0.2 s braking), advances the position, then keeps the
    /// horizon level against the new radial up.
    pub(crate) fn update(&mut self, input: MoveInput, dt_s: f64, altitude_m: f64) {
        // Free flight knows only the planet's frame and its radial up.
        self.change_base(DQuat::IDENTITY);
        self.walker_up = None;
        let axis = |pos: bool, neg: bool| f64::from(u8::from(pos)) - f64::from(u8::from(neg));
        let local = DVec3::new(
            axis(input.right, input.left),
            0.0,
            axis(input.back, input.forward),
        );
        let up = self.up();
        let direction = (self.local * local + up * axis(input.up, input.down)).normalize_or_zero();
        let modifier = if input.boost {
            BOOST_FACTOR
        } else if input.slow {
            1.0 / BOOST_FACTOR
        } else {
            1.0
        };
        let cruise = modifier * self.speed_scale * cruise_speed_m_s(altitude_m);
        let target = direction * cruise;
        let tau_s = if target.length() > self.velocity_m_s.length() {
            ACCEL_TAU_S
        } else {
            BRAKE_TAU_S
        };
        self.velocity_m_s += (target - self.velocity_m_s) * (1.0 - (-dt_s / tau_s).exp());
        self.speed_m_s = self.velocity_m_s.length();
        self.position.m += self.velocity_m_s * dt_s;
        // Carry the view with the turn of the local vertical, so flying around the planet keeps
        // the pitch relative to the horizon instead of a fixed direction in space.
        let transport = DQuat::from_rotation_arc(up, self.up());
        let forward = transport * self.forward();
        self.local = level_orientation(forward, self.up(), forward);
    }

    /// Rotation only view matrix: the camera sits at the origin of the render frame (D4).
    pub(crate) fn view_rotation(&self) -> Mat4 {
        Mat4::from_quat(self.orientation().inverse().as_quat())
    }

    pub fn view_proj(&self) -> Mat4 {
        self.projection.matrix() * self.view_rotation()
    }
}

/// The orientation looking along `forward` with no roll against `up`, the pitch limited short of
/// straight up or down. When `forward` is too close to vertical, the heading of `previous` is
/// kept so the limit does not spin the camera.
fn level_orientation(forward: DVec3, up: DVec3, previous: DVec3) -> DQuat {
    let max_sin = (std::f64::consts::FRAC_PI_2 - PITCH_LIMIT_RAD).sin();
    let mut horizontal = forward - up * forward.dot(up);
    if horizontal.length_squared() < 1.0e-12 {
        horizontal = previous - up * previous.dot(up);
    }
    let horizontal = horizontal.normalize_or(up.any_orthonormal_vector());
    let sin_pitch = forward.dot(up).clamp(-max_sin, max_sin);
    let cos_pitch = (1.0 - sin_pitch * sin_pitch).sqrt();
    let f = horizontal * cos_pitch + up * sin_pitch;
    let right = f.cross(up).normalize();
    let cam_up = right.cross(f);
    DQuat::from_mat3(&DMat3::from_cols(right, cam_up, -f))
}

#[cfg(test)]
mod tests {
    #[test]
    fn keys_make_axes_and_opposite_keys_cancel() {
        let input = super::MoveInput {
            forward: true,
            back: true,
            right: true,
            down: true,
            arrow_left: true,
            ..Default::default()
        };
        let axes = input.axes();
        assert_eq!(
            (axes.ahead, axes.starboard, axes.up, axes.drift),
            (0.0, 1.0, -1.0, -1.0)
        );
    }

    use super::*;
    use glam::Vec3;
    use vx_core::camera_relative;

    fn projection() -> Projection {
        Projection {
            fov_y_rad: 1.0,
            aspect: 1.5,
            near_m: 0.05,
        }
    }

    #[test]
    fn looking_at_centres_the_target() {
        let eye = WorldPos::body_fixed(DVec3::new(1.0e9, 20.0, 35.0));
        let target = DVec3::new(1.0e9 + 3.0, 0.0, 0.0);
        let camera = FlyCamera::looking_at(eye, target, projection());
        let rel = camera_relative(WorldPos::body_fixed(target), eye);
        let clip = camera.view_proj() * rel.extend(1.0);
        let ndc = clip.truncate() / clip.w;
        assert!(ndc.x.abs() < 1.0e-4 && ndc.y.abs() < 1.0e-4, "{ndc}");
        assert!(ndc.z > 0.0 && ndc.z < 1.0);
    }

    #[test]
    fn horizon_stays_level_everywhere_on_the_planet() {
        for p in [
            DVec3::new(0.0, 10_000.0, 0.0),
            DVec3::new(10_000.0, 0.0, 0.0),
            DVec3::new(-3000.0, -7000.0, 6000.0),
            DVec3::new(0.0, -10_000.0, 1.0e-3),
        ] {
            let mut camera = FlyCamera::looking_at(
                WorldPos::body_fixed(p),
                p + p.any_orthonormal_vector() * 100.0,
                projection(),
            );
            for i in 0..200 {
                camera.look(
                    13.0 * f64::from(i % 7) - 30.0,
                    5.0 * f64::from(i % 5) - 10.0,
                );
                let right = camera.orientation() * DVec3::X;
                assert!(right.dot(camera.up()).abs() < 1.0e-9, "no roll at {p}");
            }
        }
    }

    #[test]
    fn flying_around_the_planet_keeps_the_view_level() {
        let start = DVec3::new(0.0, 10_100.0, 0.0);
        let mut camera =
            FlyCamera::looking_at(WorldPos::body_fixed(start), start + DVec3::X, projection());
        let input = MoveInput {
            forward: true,
            ..Default::default()
        };
        for _ in 0..2000 {
            camera.update(input, 0.1, 100.0);
            let up = camera.up();
            assert!(
                camera.forward().dot(up).abs() < 0.05,
                "forward stays near the horizon"
            );
            assert!((camera.orientation() * DVec3::X).dot(up).abs() < 1.0e-9);
        }
        assert!(
            camera.position.m.y < 10_000.0,
            "the camera passed over the pole"
        );
    }

    #[test]
    fn pitch_is_limited_short_of_the_vertical() {
        let p = DVec3::new(10_000.0, 0.0, 0.0);
        let mut camera = FlyCamera::looking_at(WorldPos::body_fixed(p), p + DVec3::Z, projection());
        for _ in 0..1000 {
            camera.look(0.0, -50.0);
        }
        let f = camera.forward().dot(camera.up());
        assert!(f < 1.0 && f > 0.99, "{f}");
        for _ in 0..1000 {
            camera.look(37.0, 50.0);
        }
        let f = camera.forward().dot(camera.up());
        assert!(f > -1.0 && f < -0.99, "{f}");
    }

    fn camera_at_rest() -> FlyCamera {
        let p = DVec3::new(0.0, 10_000.0, 0.0);
        FlyCamera::looking_at(WorldPos::body_fixed(p), p + DVec3::X, projection())
    }

    fn forward_input() -> MoveInput {
        MoveInput {
            forward: true,
            ..Default::default()
        }
    }

    #[test]
    fn cruise_speed_follows_the_sublinear_curve() {
        assert_eq!(cruise_speed_m_s(20.0), 12.0);
        assert_eq!(cruise_speed_m_s(0.5), 12.0);
        let at_1km = 12.0 * 50.0_f64.powf(0.65);
        assert!((cruise_speed_m_s(1000.0) - at_1km).abs() < 1.0e-9);
        assert!((at_1km - 152.0).abs() < 2.0, "{at_1km}");
        let at_100km = 12.0 * 5000.0_f64.powf(0.65);
        assert!((cruise_speed_m_s(100_000.0) - at_100km).abs() < 1.0e-6);
        assert!((at_100km - 3000.0).abs() < 60.0, "{at_100km}");
    }

    #[test]
    fn velocity_eases_in_and_glides_to_rest() {
        let mut camera = camera_at_rest();
        let cruise = cruise_speed_m_s(20.0);
        let dt = 1.0 / 120.0;
        for _ in 0..(3.0 * ACCEL_TAU_S / dt).ceil() as usize + 1 {
            camera.update(forward_input(), dt, 20.0);
        }
        assert!(camera.speed_m_s > 0.95 * cruise, "{}", camera.speed_m_s);
        assert!(camera.speed_m_s < cruise);
        for _ in 0..(5.0 * BRAKE_TAU_S / dt).ceil() as usize + 1 {
            camera.update(MoveInput::default(), dt, 20.0);
        }
        assert!(camera.speed_m_s < 0.01 * cruise, "{}", camera.speed_m_s);
        assert!(
            camera.speed_m_s > 0.0,
            "the camera glides instead of stopping dead"
        );
    }

    #[test]
    fn boost_multiplies_and_slow_divides_the_cruise_speed() {
        let settle = |input: MoveInput| {
            let mut camera = camera_at_rest();
            for _ in 0..2400 {
                camera.update(input, 1.0 / 120.0, 20.0);
            }
            camera.speed_m_s
        };
        let base = settle(forward_input());
        let boosted = settle(MoveInput {
            boost: true,
            ..forward_input()
        });
        let slowed = settle(MoveInput {
            slow: true,
            ..forward_input()
        });
        assert!((base - 12.0).abs() < 0.05, "{base}");
        assert!((boosted / base - 4.0).abs() < 1.0e-2, "{boosted}");
        assert!((base / slowed - 4.0).abs() < 1.0e-2, "{slowed}");
    }

    #[test]
    fn clearance_cancels_only_the_inward_velocity() {
        let mut camera = camera_at_rest();
        camera.velocity_m_s = DVec3::new(3.0, -5.0, 0.0);
        camera.cancel_velocity_against(DVec3::Y);
        assert_eq!(camera.velocity_m_s, DVec3::new(3.0, 0.0, 0.0));
        camera.velocity_m_s = DVec3::new(3.0, 5.0, 0.0);
        camera.cancel_velocity_against(DVec3::Y);
        assert_eq!(camera.velocity_m_s.y, 5.0);
    }

    #[test]
    fn scroll_clamps_and_scales_the_cruise_speed() {
        let mut camera = camera_at_rest();
        camera.scroll(1000.0);
        assert_eq!(camera.speed_scale, MAX_SPEED_SCALE);
        camera.scroll(-1000.0);
        assert_eq!(camera.speed_scale, MIN_SPEED_SCALE);
        camera.speed_scale = 2.0;
        for _ in 0..2400 {
            camera.update(forward_input(), 1.0 / 120.0, 20.0);
        }
        assert!(
            (camera.speed_m_s - 24.0).abs() < 0.1,
            "{}",
            camera.speed_m_s
        );
    }

    #[test]
    fn view_rotation_has_no_translation() {
        let camera = FlyCamera::looking_at(
            WorldPos::body_fixed(DVec3::splat(5.0e8)),
            DVec3::splat(5.0e8) + DVec3::X,
            projection(),
        );
        assert_eq!(camera.view_rotation().w_axis.truncate(), Vec3::ZERO);
    }
}
