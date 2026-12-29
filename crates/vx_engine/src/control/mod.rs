//! The view and the walker: the cameras, the kinematic player and the geometry on the planet.

pub mod camera;
pub mod geometry;
pub(crate) mod pilot_view;
pub mod player;

use glam::DVec3;
use vx_core::WorldPos;
use vx_physics::ShipId;
use winit::keyboard::KeyCode;

use crate::harness::flight::Flight;
use camera::{FlyCamera, MoveInput};
use geometry::radial_up;
use pilot_view::PilotView;
use player::{Player, PlayerMode};

/// For the field of view to go over to that of a seat, or back.
const LENS_S: f64 = 0.3;

/// The field of view on its way between that on foot and that of a seat.
#[derive(Debug, Clone, Copy)]
struct Lens {
    on_foot_rad: f32,
    from_rad: f32,
    to_rad: f32,
    left_s: f64,
}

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
    /// While the eye glides to a seat: the directions the view turns from and to, in ship space.
    pub(crate) turning: Option<(DVec3, DVec3)>,
    /// The last place of the feet that a docked ship had, in its space.
    pub(crate) kept: Option<(ShipId, DVec3)>,
    /// How a pilot sees and steers.
    pub(crate) pilot: PilotView,
    lens: Lens,
}

impl ViewController {
    pub(crate) fn new(camera: FlyCamera, player: Player, fly_clearance: bool) -> Self {
        let on_foot_rad = camera.projection.fov_y_rad;
        Self {
            camera,
            player,
            input: MoveInput::default(),
            flight: None,
            fly_clearance,
            turning: None,
            kept: None,
            pilot: PilotView::default(),
            lens: Lens {
                on_foot_rad,
                from_rad: on_foot_rad,
                to_rad: on_foot_rad,
                left_s: 0.0,
            },
        }
    }

    /// Eases the camera's field of view over `dt_s` towards `wanted_rad`, or that on foot.
    pub(crate) fn ease_lens(&mut self, wanted_rad: Option<f64>, dt_s: f64) {
        let lens = &mut self.lens;
        let now_rad = &mut self.camera.projection.fov_y_rad;
        let to_rad = wanted_rad.map_or(lens.on_foot_rad, |rad| rad as f32);
        if to_rad != lens.to_rad {
            (lens.from_rad, lens.to_rad, lens.left_s) = (*now_rad, to_rad, LENS_S);
        }
        lens.left_s = (lens.left_s - dt_s).max(0.0);
        let left = player::smooth(lens.left_s / LENS_S) as f32;
        *now_rad = to_rad + (lens.from_rad - to_rad) * left;
    }

    /// The eye and the direction it looks in, for a pick ray.
    pub fn aim(&self) -> (WorldPos, DVec3) {
        (self.camera.position, self.camera.forward())
    }

    /// Switches between the fly camera and the walker, not during a scripted flight, aboard a ship
    /// or in a seat. Leaving flight drops the character from the eye position; leaving the ground
    /// keeps the eye where it is.
    pub fn toggle_mode(&mut self) {
        if self.flight.is_some() || self.aboard().is_some() {
            return;
        }
        self.player.mode = match self.player.mode {
            PlayerMode::Fly => {
                self.player
                    .stand_under_eye(self.camera.position.m, &radial_up);
                // Held to climb or sink, these would start the walk with a jump.
                self.input.up = false;
                self.input.down = false;
                PlayerMode::Walk
            }
            PlayerMode::Walk => PlayerMode::Fly,
        };
    }

    /// Holds or releases a movement key; other keys do nothing. E climbs in fly mode only: on foot
    /// it is the game's, to use things with, but its release always counts.
    pub fn set_key(&mut self, code: KeyCode, pressed: bool) {
        if code == KeyCode::KeyE && pressed && self.player.mode == PlayerMode::Walk {
            return;
        }
        let input = &mut self.input;
        match code {
            KeyCode::KeyW => input.forward = pressed,
            KeyCode::KeyS => input.back = pressed,
            KeyCode::KeyA => input.left = pressed,
            KeyCode::KeyD => input.right = pressed,
            KeyCode::Space | KeyCode::KeyE => input.up = pressed,
            KeyCode::KeyQ | KeyCode::KeyC => input.down = pressed,
            KeyCode::ShiftLeft | KeyCode::ShiftRight => input.boost = pressed,
            KeyCode::ArrowLeft => input.arrow_left = pressed,
            KeyCode::ArrowRight => input.arrow_right = pressed,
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

    /// Lets go of every key, also of the one that looks freely.
    pub fn release_keys(&mut self) {
        self.input = MoveInput::default();
        self.look_freely(false);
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
    fn e_climbs_in_flight_and_never_jumps() {
        let mut view = view();
        view.set_key(KeyCode::KeyE, true);
        assert_eq!(view.input, MoveInput::default());
        view.toggle_mode();
        view.set_key(KeyCode::KeyE, true);
        assert!(view.input.up);
        // Held while the walk begins: neither a jump at once nor an axis that stays.
        view.toggle_mode();
        assert_eq!(view.input, MoveInput::default());
        view.set_key(KeyCode::KeyE, false);
        view.toggle_mode();
        view.set_key(KeyCode::KeyE, true);
        view.player.mode = PlayerMode::Walk;
        view.set_key(KeyCode::KeyE, false);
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
        let below = view.camera.position.m.length() - view.player.feet().m.length();
        assert!((below - player::EYE_ABOVE_FEET_M).abs() < 1.0e-6, "{below}");
        let (up, ahead) = (view.camera.up(), view.camera.forward());
        view.flight = Some(Flight::Fast(FastFlight::new(
            10_000.0, up, ahead, 300.0, 300.0, 30.0,
        )));
        view.toggle_mode();
        assert_eq!(view.player.mode, PlayerMode::Walk);
    }
}
