//! The view and the walker: the cameras, the kinematic player and the geometry on the planet.

pub mod camera;
pub mod geometry;
pub mod player;

use glam::DVec3;
use vx_core::WorldPos;
use winit::keyboard::KeyCode;

use crate::harness::flight::Flight;
use camera::{FlyCamera, MoveInput};
use geometry::radial_up;
use player::{Player, PlayerMode};

/// The player's view: the camera, the walker under it and the movement keys that drive both.
pub struct ViewController {
    pub camera: FlyCamera,
    pub player: Player,
    /// The movement keys held.
    pub input: MoveInput,
    /// The scripted flight that moves the camera instead of the keys.
    pub(crate) flight: Option<Flight>,
    /// Whether the fly camera keeps clear of the terrain.
    pub(crate) fly_clearance: bool,
}

impl ViewController {
    pub(crate) fn new(camera: FlyCamera, player: Player, fly_clearance: bool) -> Self {
        Self {
            camera,
            player,
            input: MoveInput::default(),
            flight: None,
            fly_clearance,
        }
    }

    /// The eye and the direction it looks in, for a pick ray.
    pub fn aim(&self) -> (WorldPos, DVec3) {
        (self.camera.position, self.camera.forward())
    }

    /// Switches between the fly camera and the walker, not during a scripted flight. Leaving
    /// flight drops the character from the eye position; leaving the ground keeps the eye where
    /// it is.
    pub fn toggle_mode(&mut self) {
        if self.flight.is_some() {
            return;
        }
        self.player.mode = match self.player.mode {
            PlayerMode::Fly => {
                self.player
                    .stand_under_eye(self.camera.position.m, &radial_up);
                PlayerMode::Walk
            }
            PlayerMode::Walk => PlayerMode::Fly,
        };
    }

    /// Holds or releases a movement key; other keys do nothing.
    pub fn set_key(&mut self, code: KeyCode, pressed: bool) {
        let input = &mut self.input;
        match code {
            KeyCode::KeyW => input.forward = pressed,
            KeyCode::KeyS => input.back = pressed,
            KeyCode::KeyA => input.left = pressed,
            KeyCode::KeyD => input.right = pressed,
            KeyCode::Space | KeyCode::KeyE => input.up = pressed,
            KeyCode::KeyQ | KeyCode::KeyC => input.down = pressed,
            KeyCode::ShiftLeft | KeyCode::ShiftRight => input.boost = pressed,
            KeyCode::ControlLeft | KeyCode::ControlRight => input.slow = pressed,
            _ => {}
        }
    }

    /// Holds or releases a movement key for a script: an automated run takes no input, so the key
    /// stays as set until the script changes it or [`ViewController::release_keys`] runs.
    pub fn hold_key(&mut self, code: KeyCode, pressed: bool) {
        self.set_key(code, pressed);
    }

    /// Turns the view, on foot and flying, to look along `direction` in the body fixed frame,
    /// level with the local horizon; a direction closer to vertical than the pitch limit allows
    /// is clamped to it, and a vertical one keeps the heading.
    pub fn face(&mut self, direction: DVec3) {
        self.camera.face(direction);
    }

    pub fn release_keys(&mut self) {
        self.input = MoveInput::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::flight::FastFlight;
    use vx_core::Projection;

    /// A walker and a camera on a 10 km planet.
    fn view() -> ViewController {
        let eye = DVec3::Y * 10_000.0;
        let projection = Projection {
            fov_y_rad: 1.0,
            aspect: 1.5,
            near_m: 0.05,
        };
        let position = WorldPos::body_fixed(eye);
        let mut player = Player::new(PlayerMode::Walk, position);
        player.stand_under_eye(eye, &radial_up);
        let camera = FlyCamera::looking_at(position, eye + DVec3::X, projection);
        ViewController::new(camera, player, true)
    }

    #[test]
    fn release_keys_leaves_nothing_held() {
        let mut view = view();
        for code in [KeyCode::KeyW, KeyCode::Space, KeyCode::ShiftLeft] {
            view.set_key(code, true);
        }
        assert!(view.input.forward && view.input.up && view.input.boost);
        view.set_key(KeyCode::Space, false);
        assert!(view.input.forward && !view.input.up);
        view.release_keys();
        assert_eq!(view.input, MoveInput::default());
    }

    #[test]
    fn a_script_holds_keys_until_it_lets_go() {
        let mut view = view();
        view.hold_key(KeyCode::KeyW, true);
        view.hold_key(KeyCode::ShiftLeft, true);
        assert!(view.input.forward && view.input.boost);
        view.hold_key(KeyCode::KeyW, false);
        assert!(!view.input.forward && view.input.boost);
    }

    #[test]
    fn face_points_the_view_along_a_direction_at_the_poles_and_elsewhere() {
        let projection = Projection {
            fov_y_rad: 1.0,
            aspect: 1.5,
            near_m: 0.05,
        };
        let radius_m = 10_000.0;
        let places = [
            DVec3::Y,
            -DVec3::Y,
            DVec3::new(0.3, 0.8, -0.5).normalize(),
            DVec3::X,
            DVec3::new(1.0, 1.0e-9, 0.0).normalize(),
        ];
        for up in places {
            for mode in [PlayerMode::Fly, PlayerMode::Walk] {
                let position = WorldPos::body_fixed(up * radius_m);
                let camera = FlyCamera::looking_at(
                    position,
                    up * radius_m + up.any_orthonormal_vector(),
                    projection,
                );
                let mut player = Player::new(mode, position);
                player.stand_under_eye(position.m, &radial_up);
                let mut view = ViewController::new(camera, player, true);
                // Directions on the horizon and tilted up and down by less than the pitch limit.
                let east = up.any_orthonormal_vector();
                let north = up.cross(east);
                for turn in 0..12 {
                    let a = f64::from(turn) * std::f64::consts::TAU / 12.0;
                    let level = east * a.cos() + north * a.sin();
                    for tilt in [0.0_f64, 0.4, -0.4] {
                        let want = level * tilt.cos() + up * tilt.sin();
                        view.face(want);
                        let got = view.camera.forward();
                        assert!(
                            (got - want).length() < 1.0e-6,
                            "{up:?} {mode:?} {a} {tilt}: {got:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_mode_toggles_except_on_a_scripted_flight() {
        let mut view = view();
        view.toggle_mode();
        assert_eq!(view.player.mode, PlayerMode::Fly);
        view.camera.position.m *= 1.5;
        view.toggle_mode();
        assert_eq!(view.player.mode, PlayerMode::Walk);
        let below = view.camera.position.m.length() - view.player.feet.m.length();
        assert!((below - player::EYE_ABOVE_FEET_M).abs() < 1.0e-6, "{below}");
        let (up, ahead) = (view.camera.up(), view.camera.forward());
        view.flight = Some(Flight::Fast(FastFlight::new(
            10_000.0, up, ahead, 300.0, 300.0, 30.0,
        )));
        view.toggle_mode();
        assert_eq!(view.player.mode, PlayerMode::Walk);
    }
}
