//! The walker in close quarters: aboard a ship and beside one (D86).
//!
//! [`Player::step`](super::Player::step) reads one normal from a sphere at the feet that touches
//! the floor and the wall at once. On open ground that is good enough; in a room the normal holds
//! a part of both, so the body climbs 0.3 m up any wall it walks into and shakes along it, and on
//! a ramp of 25 degrees it slides 0.3 m a second. Here the walls are met by spheres that hang
//! clear of the floor, and the floor is what lies straight below the middle of the body.

use glam::DVec3;

use super::{
    BODY_RADIUS_M, GROUND_SNAP_M, HEAD_ABOVE_FEET_M, MAX_MOVE_M, PUSH_OUT_PASSES, Player, gradient,
};

/// Height of the lower wall sphere over the feet sphere: what is lower than this over the floor
/// is stepped on, and up to about 0.44 m where the sphere rolls over an edge.
const KNEE_ABOVE_FEET_M: f64 = 0.3;
/// Finite difference step of the normals: under a hull voxel, and half the thickness of a ramp.
const NORMAL_STEP_M: f64 = 0.1;
/// Radius of the sphere that finds the floor: smaller than the body, so a wall beside it is no
/// floor.
const FOOT_RADIUS_M: f64 = 0.2;
/// Speed at which something that moves shoves the body aside, on top of what its own way asks.
const SHOVE_M_S: f64 = 3.0;
/// Speed at which the body rises onto a ledge or sinks from one, on top of what the slope asks.
const LIFT_M_S: f64 = 2.0;
/// A body in the air this close over the floor has landed.
const LANDED_M: f64 = 0.01;
/// A floor this close to where it belongs is left alone, so that a body at rest stays at rest to
/// the last bit.
const STILL_M: f64 = 1.0e-4;

/// Slower than this without a key held the body stands. The brake is exponential, so it would
/// creep for seconds.
const STANDS_M_S: f64 = 0.005;

/// The surroundings of one step.
struct Near<'a, F> {
    up: DVec3,
    steepest_cos: f64,
    field: &'a F,
}

impl Player {
    /// Moves the body by its velocity, off the walls and onto the floor.
    pub(super) fn move_close(
        &mut self,
        up: DVec3,
        steepest_cos: f64,
        dt_s: f64,
        field: &impl Fn(DVec3) -> f64,
    ) {
        let near = Near {
            up,
            steepest_cos,
            field,
        };
        if self.grounded && self.velocity_m_s.length() < STANDS_M_S {
            self.velocity_m_s = DVec3::ZERO;
            self.drive_m_s = DVec3::ZERO;
        }
        let delta = self.velocity_m_s * dt_s;
        let pieces = (delta.length() / MAX_MOVE_M).ceil().max(1.0);
        let own = self.at_m + delta;
        let mut pos = self.at_m;
        for _ in 0..pieces as u32 {
            pos += delta / pieces;
            near.push_off_walls(&mut pos, &mut self.velocity_m_s, self.grounded);
        }

        pos = own + (pos - own).clamp_length_max(2.0 * delta.length() + SHOVE_M_S * dt_s);

        let rising = !self.grounded && self.velocity_m_s.dot(up) > 0.0;
        let fallen = (-delta.dot(up)).max(0.0);
        let range_m = if self.grounded {
            GROUND_SNAP_M
        } else {
            LANDED_M + fallen
        };
        match near.floor(pos, range_m) {
            Some((gap_m, n)) if !rising => {
                let slope = n.dot(up);
                let rise = delta.length() * (1.0 - slope * slope).max(0.0).sqrt() / slope;
                // A fall ends at the floor however fast it was, but a ramp that comes out under
                // the feet lifts them no faster than a ledge.
                let most = LIFT_M_S * dt_s + rise + fallen;
                if gap_m.abs() > STILL_M {
                    pos -= up * gap_m.clamp(-most, most);
                }
                self.velocity_m_s -= up * self.velocity_m_s.dot(up);
                self.grounded = true;
                self.ground_normal = n;
            }
            _ => self.grounded = false,
        }
        self.step_hold_s = 0.0;
        self.at_m = pos;
        self.up = up;
    }
}

impl<F: Fn(DVec3) -> f64> Near<'_, F> {
    /// Pushes the body off everything too steep to stand on: level while it stands, so that a
    /// leaning wall does not lift it, else straight off the surface.
    fn push_off_walls(&self, pos: &mut DVec3, velocity: &mut DVec3, grounded: bool) {
        let spheres = [KNEE_ABOVE_FEET_M, HEAD_ABOVE_FEET_M, 0.0];
        let spheres = &spheres[..if grounded { 2 } else { 3 }];
        for _ in 0..PUSH_OUT_PASSES {
            let mut moved = false;
            for offset in spheres {
                let centre = *pos + self.up * offset;
                let depth = BODY_RADIUS_M - (self.field)(centre);
                if depth <= 0.0 {
                    continue;
                }
                let n = gradient(centre, NORMAL_STEP_M, self.field).normalize_or_zero();
                let slope = n.dot(self.up);
                if slope >= self.steepest_cos || n == DVec3::ZERO {
                    continue;
                }
                let (off, way) = if grounded {
                    let level = n - self.up * slope;
                    let share = level.length();
                    // A ceiling straight above pushes nowhere.
                    if share < 0.1 {
                        continue;
                    }
                    (level / share, depth / share.max(0.5))
                } else {
                    (n, depth)
                };
                *pos += off * way;
                let into = velocity.dot(off);
                if into < 0.0 {
                    *velocity -= off * into;
                }
                moved = true;
            }
            if !moved {
                break;
            }
        }
    }

    /// The floor straight below the middle of the body: how far the body is over its place on it,
    /// negative when it is too deep, and the normal there. `None` when the floor is further than
    /// `range_m` or too steep. The place is where a small sphere under the feet comes to rest, so
    /// the height follows an edge or the foot of a ramp without a jump.
    fn floor(&self, pos: DVec3, range_m: f64) -> Option<(f64, DVec3)> {
        let top = pos + self.up * KNEE_ABOVE_FEET_M;
        // From the knee to the middle of the small sphere where it touches a level floor.
        let level = KNEE_ABOVE_FEET_M + BODY_RADIUS_M - FOOT_RADIUS_M;
        let mut below = 0.0;
        let mut d = f64::INFINITY;
        // Each round is a sphere of free space; on a slope of 65 degrees it closes 42 % of the way.
        for _ in 0..40 {
            d = (self.field)(top - self.up * below) - FOOT_RADIUS_M;
            below += d;
            if !(0.0..=level + range_m).contains(&below) {
                return None;
            }
            if d.abs() < 1.0e-6 {
                break;
            }
        }
        if d.abs() > 1.0e-3 {
            return None;
        }
        let centre = top - self.up * below;
        let n = gradient(centre, NORMAL_STEP_M, self.field).normalize_or(self.up);
        (n.dot(self.up) >= self.steepest_cos).then_some((below - level, n))
    }
}
