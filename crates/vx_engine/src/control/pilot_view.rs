//! The view of whoever sits in a seat and flies (D109, D112): a direction to steer for that stays
//! where it is while the hull turns under it, a free look that comes back to it, and a camera behind
//! the ship.
//!
//! The direction is a level heading and a pitch over the horizon in the body fixed frame. While it
//! steers, the view is that direction. Whoever chases sees the ship from behind along the view; the
//! player stays in the seat meanwhile. The place of that camera is worked out anew in every picture
//! from the ship as drawn, and only its distance is eased, so that speed does not shake it.

use glam::{DQuat, DVec3};

use super::ViewController;
use super::camera::LOOK_RAD_PER_PIXEL;
use super::geometry::radial_up;
use super::player::{self, keep_clear};
use crate::app::motion::Ground;
use crate::ship::Ships;

/// Pitch of the direction at most, up and down.
const MOST_PITCH_RAD: f64 = 1.3;
/// Turn by the keys, and how far ahead of the nose they take the direction.
const KEYS_RAD_S: f64 = 0.8;
const KEYS_AHEAD_RAD: f64 = 1.0;
/// For the view to go over to the direction or away from it.
const EASE_S: f64 = 0.3;
/// The same for a direction that starts far off the nose.
const EASE_ROUND_S: f64 = 0.9;

/// Distance of the chase camera and its height over the middle of the ship, in radii of the sphere
/// around that.
const BEHIND_RADII: f64 = 2.4;
const OVER_RADII: f64 = 0.35;
/// It never comes nearer than this.
const LEAST_RADII: f64 = 1.15;
/// So much further off at speed, and the speed from which it is all of that.
const FAST_SHARE: f64 = 0.15;
const FAST_M_S: f64 = 250.0;
/// How fast it goes back to its distance.
const BACK_TAU_S: f64 = 0.4;
/// Clearance of that camera from the ground and the water, and passes that lift it there.
const CLEAR_M: f64 = 1.5;
const LIFTS: u32 = 6;
/// Ground further below the ship than this is not looked at: at speed every look would make new
/// tiles of the world.
const GROUND_BELOW_M: f64 = 400.0;

/// The direction to steer for.
#[derive(Debug, Clone, Copy)]
struct Aim {
    /// Unit vector, level where it was last carried to.
    ahead: DVec3,
    pitch_rad: f64,
}

impl Aim {
    fn carry(&mut self, up: DVec3) {
        let flat = self.ahead - up * self.ahead.dot(up);
        self.ahead = flat.normalize_or(up.any_orthonormal_vector());
    }

    fn turn(&mut self, up: DVec3, to_starboard_rad: f64) {
        self.carry(up);
        self.ahead = DQuat::from_axis_angle(up, -to_starboard_rad) * self.ahead;
    }

    fn dir(mut self, up: DVec3) -> DVec3 {
        self.carry(up);
        self.ahead * self.pitch_rad.cos() + up * self.pitch_rad.sin()
    }
}

/// See the module.
#[derive(Debug, Clone, Default)]
pub(crate) struct PilotView {
    aim: Option<Aim>,
    /// The view turns apart from the direction.
    freely: bool,
    /// Distance of the chase camera, `None` until its first picture.
    chase: Option<Option<f64>>,
    /// How the last picture lay before the view changed what it follows, and the time to go over.
    left_at: Option<(DQuat, f64)>,
    /// What the picture was off the view, the time until it is there, and the whole of that.
    ease: Option<(DQuat, f64, f64)>,
}

impl ViewController {
    /// Whether the view steers from here on, for whoever sits in a seat: a game says so in every
    /// fixed step. The direction starts level along `way`, or at the nose without one, and the view
    /// glides there.
    pub fn steer_by_view(&mut self, on: bool, way: Option<DVec3>) {
        let on = on && self.seat().is_some() && self.flight.is_none();
        if on == self.pilot.aim.is_some() {
            return;
        }
        let (up, nose) = (self.pilot_up(), self.nose());
        self.pilot.freely = false;
        self.pilot.aim = on.then(|| {
            // None of a way that leads straight up or down.
            let level = |v: DVec3| {
                let flat = v.normalize_or_zero().reject_from_normalized(up);
                flat.try_normalize().filter(|_| flat.length() > 1.0e-3)
            };
            let mut aim = Aim {
                ahead: way.and_then(level).unwrap_or(nose),
                pitch_rad: 0.0,
            };
            aim.carry(up);
            aim
        });
        let far = (self.pilot.aim).is_some_and(|aim| aim.ahead.dot(nose) < 0.5);
        let ease_s = if far { EASE_ROUND_S } else { EASE_S };
        self.pilot.left_at = Some((self.camera.orientation(), ease_s));
        if on {
            self.turning = None;
        }
    }

    /// Has the mouse turn the view apart from the direction to steer for; after that the view glides
    /// back to it. Means nothing while the view does not steer.
    pub fn look_freely(&mut self, on: bool) {
        let on = on && self.pilot.aim.is_some();
        if self.pilot.freely && !on {
            self.pilot.left_at = Some((self.camera.orientation(), EASE_S));
        }
        self.pilot.freely = on;
    }

    /// Whether the view turns apart from the direction to steer for.
    pub fn is_looking_freely(&self) -> bool {
        self.pilot.freely
    }

    /// Turns the direction to steer for by keys, `starboard` from -1 to 1, and never far ahead of the
    /// nose.
    pub fn turn_aim(&mut self, starboard: f64, dt_s: f64) {
        let (up, nose) = (self.pilot_up(), self.nose());
        let Some(aim) = &mut self.pilot.aim else {
            return;
        };
        aim.carry(up);
        let side = nose.cross(up);
        let ahead_rad = aim.ahead.dot(side).atan2(aim.ahead.dot(nose)) * starboard.signum();
        let turn = (starboard.abs() * KEYS_RAD_S * dt_s).min(KEYS_AHEAD_RAD - ahead_rad);
        if turn > 0.0 {
            aim.turn(up, turn * starboard.signum());
        }
    }

    /// The direction to steer for, a body fixed unit vector, while the view steers.
    pub fn aim_dir(&self) -> Option<DVec3> {
        self.seat()?;
        self.pilot.aim.map(|aim| aim.dir(self.pilot_up()))
    }

    /// Goes behind the ship whose seat the player is in, or back into the seat.
    pub fn toggle_chase(&mut self) {
        if self.is_chasing() {
            self.pilot.chase = None;
            self.camera.change_base(self.player.base());
            if self.pilot.aim.is_none() {
                self.camera.stand_in(self.player.local_up());
                self.camera.face_local(DVec3::NEG_Z);
            }
        } else if self.seat().is_some() && self.flight.is_none() {
            self.pilot.chase = Some(None);
            self.turning = None;
            // The view is no longer one in ship space.
            self.camera.change_base(DQuat::IDENTITY);
        }
        (self.pilot.ease, self.pilot.left_at) = (None, None);
    }

    /// Whether the camera is behind the ship instead of in the seat.
    pub fn is_chasing(&self) -> bool {
        self.pilot.chase.is_some()
    }

    /// Turns the view by a motion of the mouse in pixels, and with it the direction to steer for.
    pub fn look(&mut self, dx_px: f64, dy_px: f64) {
        let up = self.pilot_up();
        match &mut self.pilot.aim {
            Some(aim) if !self.pilot.freely => {
                aim.turn(up, dx_px * LOOK_RAD_PER_PIXEL);
                aim.pitch_rad = (aim.pitch_rad - dy_px * LOOK_RAD_PER_PIXEL)
                    .clamp(-MOST_PITCH_RAD, MOST_PITCH_RAD);
            }
            _ => self.camera.look(dx_px, dy_px),
        }
    }

    /// Nothing of a pilot's view stays when the seat is left. Has to run while the player still has
    /// the footing that the view was kept in.
    pub(crate) fn end_pilot_view(&mut self) {
        if self.is_chasing() {
            self.camera.change_base(self.player.base());
        }
        self.pilot = PilotView::default();
        self.camera.ease = DQuat::IDENTITY;
    }

    /// The up and the frame that the view of a seat is kept in, if it is not that of the ship.
    pub(crate) fn pilot_frame(&self, eye_m: DVec3) -> Option<(DVec3, DQuat)> {
        if self.is_chasing() {
            Some((radial_up(eye_m), DQuat::IDENTITY))
        } else {
            let base = self.player.base();
            (self.pilot.aim).map(|_| (base.inverse() * radial_up(eye_m), base))
        }
    }

    /// Has the view look along the direction to steer for.
    pub(crate) fn follow_aim(&mut self, eye_m: DVec3) {
        let up = radial_up(eye_m);
        let Some(aim) = &mut self.pilot.aim else {
            return;
        };
        aim.carry(up);
        if !self.pilot.freely {
            let dir = aim.dir(up);
            self.camera.face(dir);
        }
    }

    /// Last in a picture of `dt_s`: eases the view and puts the chase camera to its place.
    pub(crate) fn end_picture(&mut self, ships: &Ships, ground: Option<&dyn Ground>, dt_s: f64) {
        let pilot = &mut self.pilot;
        self.camera.ease = DQuat::IDENTITY;
        if let Some((before, all_s)) = pilot.left_at.take() {
            let off = self.camera.orientation().inverse() * before;
            // The short way round, whichever sign the turn has.
            let off = if off.w < 0.0 { -off } else { off };
            pilot.ease = Some((off, all_s, all_s));
        }
        if let Some((off, left_s, all_s)) = &mut pilot.ease {
            *left_s -= dt_s;
            if *left_s > 0.0 {
                let left = player::smooth(*left_s / *all_s);
                self.camera.ease = DQuat::IDENTITY.slerp(*off, left);
            } else {
                pilot.ease = None;
            }
        }
        self.chase_ship(ships, ground, dt_s);
    }

    fn chase_ship(&mut self, ships: &Ships, ground: Option<&dyn Ground>, dt_s: f64) {
        let (Some(before), Some((ship, _))) = (self.pilot.chase, self.seat()) else {
            return;
        };
        let (Some((centre, radius_m)), Some(state)) = (ships.sphere(ship), ships.state(ship))
        else {
            return;
        };
        let up = radial_up(centre);
        let fast = player::smooth((state.velocity_m_s.length() / FAST_M_S).min(1.0));
        let wanted_m = BEHIND_RADII * radius_m * (1.0 + FAST_SHARE * fast);
        let out_m = before.map_or(wanted_m, |m| {
            m + (wanted_m - m) * (1.0 - (-dt_s / BACK_TAU_S).exp())
        });
        let (over, back) = (
            centre + up * (OVER_RADII * radius_m),
            -self.camera.forward(),
        );
        let least_m = LEAST_RADII * radius_m;

        let terrain = ground.and_then(Ground::terrain);
        let is_low = (terrain.as_ref()).is_none_or(|t| {
            let near_m = GROUND_BELOW_M + BEHIND_RADII * radius_m;
            t.roughly_above_ground_m(centre) < near_m
        });
        let water_m = (terrain.as_ref().filter(|_| is_low)).and_then(|t| t.water_radius_m(centre));
        let field = |p: DVec3| {
            let ground = ground.filter(|_| is_low);
            let ground_m = ground.map_or(f64::INFINITY, |g| g.distance_m(p));
            let water_m = water_m.map_or(f64::INFINITY, |r| p.length() - r);
            ground_m.min(water_m).min(ships.away_m(p, ship))
        };
        // Back from the ship as far as nothing stands in the way.
        let mut free_m = least_m;
        while free_m < out_m {
            let clear_m = field(over + back * free_m) - CLEAR_M;
            if clear_m < 0.01 {
                break;
            }
            free_m += clear_m;
        }
        let out_m = out_m.min(free_m);
        self.pilot.chase = Some(Some(out_m));
        let mut place = over + back * out_m;
        for _ in 0..LIFTS {
            let clear = keep_clear(place, CLEAR_M, &field);
            if clear == place {
                break;
            }
            place = clear;
        }
        // What lifts it may push it towards the ship: over that, then.
        let away = place - centre;
        if away.length() < radius_m {
            let level = away - up * away.dot(up);
            let high_m = (radius_m * radius_m - level.length_squared())
                .max(0.0)
                .sqrt();
            place = centre + level + up * high_m;
        }
        self.camera.position.m = place;
    }

    /// The up at the seat.
    fn pilot_up(&self) -> DVec3 {
        radial_up(self.player.feet().m)
    }

    /// Level heading of the ship's nose.
    fn nose(&self) -> DVec3 {
        let up = self.pilot_up();
        let nose = self.player.base() * DVec3::NEG_Z;
        // A nose straight up has its heading on its back.
        let flat = |v: DVec3| (v - up * v.dot(up)).normalize_or_zero();
        let level = flat(nose);
        if nose.dot(up).abs() < 0.999 && level != DVec3::ZERO {
            level
        } else {
            let back = flat(self.player.base() * DVec3::NEG_Y) * nose.dot(up).signum();
            back.normalize_or(up.any_orthonormal_vector())
        }
    }
}

#[cfg(test)]
mod tests;
