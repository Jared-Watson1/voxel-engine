//! Where a flight stands: on the ground, on the way up or down, in the air. The other half of the
//! flight computer, which decides what the motion is for; `computer` decides the motion.

use glam::{DVec2, DVec3};

use crate::computer::{Command, Flight, axis};
use crate::lookout::{Senses, View, heading};
use crate::{Controls, FlightMode};

/// Height that a lift off goes to.
const LIFT_OFF_M: f64 = 5.0;
/// Seconds over which the thrust comes on for a lift off and goes after a landing.
const POWER_S: f64 = 1.0;
/// Contact longer than this without a wish to move is a landing.
const SETTLE_AFTER_S: f64 = 1.0;
/// After this long on fewer than three legs the thrust goes all the same.
const SETTLE_AT_MOST_S: f64 = 4.0;
/// A lift off that has not left the ground after this long is given up when the key is let go.
const LIFT_AT_MOST_S: f64 = 4.0;
/// A ship that slides at this speed for this long where it wants to stand is on too steep a
/// slope, and goes back up to this height.
/// Measured with a friction of 0.9: the freighter of the tests stands up to 20 degrees across a
/// slope and 38 along it, the box of 2 t up to 14.
const SLIDES_M_S: f64 = 0.3;
const SLIDES_S: f64 = 2.0;
const FAST_SLIDE_M_S: f64 = 1.0;
const OFF_THE_SLOPE_M: f64 = 3.0;
/// Only ground steeper than this, by the cosine of 8 degrees, is too steep, and only a slide that
/// loses less speed than this is one that does not end: a ship set down fast skids to a stop.
const FLAT_COS: f64 = 0.990;
const SKID_BRAKE_M_S2: f64 = 0.5;
const SKID_LAG_M_S: f64 = 0.3;
/// On ground that rises more than this from one leg to another, by 45 degrees, nothing stands: a
/// ship that comes down slowly over it goes up again from this height, before its hull meets it.
const NEVER_STANDS_RISE: f64 = 1.0;
const NEVER_STANDS_BELOW_M: f64 = 8.0;
const COMES_DOWN_M_S: f64 = 2.0;
/// Nor does a ship come down where its hull would touch this much before its feet: it stops this
/// high over the edge.
const HULL_FIRST_M: f64 = 0.3;
const OVER_THE_EDGE_M: f64 = 3.0;
/// Sinks faster than this look under the hull also without the key.
const SINKS_M_S: f64 = 0.3;
/// A hull that touches something and lies this still is on the ground, whatever its height says.
const LIES_M_S: f64 = 0.5;
const LIES_S: f64 = 1.0;

impl Flight {
    /// Counts a hull that lies still as contact, also on its roof or its belly on a slope. One
    /// that only brushes a wall in flight is not.
    pub fn feel_hull(&mut self, senses: &Senses, view: &mut View) {
        let state = senses.state;
        if state.hull_on_ground && state.velocity_m_s.length() < LIES_M_S {
            self.lies_s += senses.dt_s;
        } else {
            self.lies_s = 0.0;
        }
        if self.lies_s > LIES_S {
            view.contact = true;
            view.firm = true;
        }
    }

    /// Measures what is under the edges of the hull while the ship sinks.
    pub fn look_under(&mut self, asked: &Controls, senses: &Senses, view: &mut View) {
        if view.contact || (axis(asked.up) >= 0.0 && view.climb > -SINKS_M_S) {
            self.underside.rest();
            return;
        }
        // The lookout asks the surroundings once a step for a ship under way, this for one that
        // sinks on the spot.
        let still =
            view.pace.length() < 0.3 && axis(asked.ahead) == 0.0 && axis(asked.starboard) == 0.0;
        let under = self.underside.height_m(senses, view, still);
        view.clear_m = view.height_m.min(under).max(0.0);
    }

    /// Flies from the motion the ship has, up by `rise_m` if given.
    pub fn take_over(&mut self, senses: &Senses, view: &View, rise_m: Option<f64>) {
        self.mode = FlightMode::Hover;
        self.bow = heading(&senses.state.pose, view.up);
        self.turn_rad_s = 0.0;
        self.take_lean(&senses.state.pose, view.up);
        self.pace = Command {
            speed: view.pace,
            accel: DVec2::ZERO,
        };
        self.climb = Command {
            speed: DVec2::new(view.climb, 0.0),
            accel: DVec2::ZERO,
        };
        self.hold_m = None;
        self.rise_m = rise_m;
        self.ending = false;
        self.contact_s = 0.0;
        self.slides_s = 0.0;
        self.skid_m_s = 0.0;
    }

    /// Watches for a slope on which the ship cannot stand and takes it up from there. The key
    /// down then waits until it is given anew.
    pub fn leave_steep_ground(&mut self, asked: &Controls, senses: &Senses, view: &View) {
        let up = axis(asked.up);
        let dry = senses.is_falling_dry(view.gravity);
        let upright = senses.state.pose.dir_out(DVec3::Y).dot(view.up) > 0.6;
        let stands = view.contact && senses.state.afloat <= 0.0 && upright;
        let speed = view.pace.length();
        let slides = speed > SLIDES_M_S;
        self.skid_m_s = speed.max(self.skid_m_s - SKID_BRAKE_M_S2 * senses.dt_s);
        let skids = view.normal.dot(view.up) > FLAT_COS || speed < self.skid_m_s - SKID_LAG_M_S;
        if up > 0.0
            || self.rises()
            || !upright
            || (view.contact && (!slides || skids))
            || view.height_m > 2.0
        {
            self.slides_s = 0.0;
        } else if self.slides_s > 0.0 || (stands && slides && !skids) {
            // Goes on in the short hops of a light ship, and faster the faster the slide.
            self.slides_s += senses.dt_s * (speed / FAST_SLIDE_M_S).max(1.0);
        }
        let hopeless = up < 0.0
            && !view.contact
            && upright
            && !self.too_steep
            && speed < COMES_DOWN_M_S
            && (view.height_m < NEVER_STANDS_BELOW_M && view.steepest > NEVER_STANDS_RISE
                || view.on_legs
                    && view.clear_m < OVER_THE_EDGE_M
                    && view.clear_m < view.height_m - HULL_FIRST_M);
        if (self.slides_s > SLIDES_S || hopeless) && !dry {
            self.take_over(senses, view, Some(OFF_THE_SLOPE_M));
            self.power = self.power.max(0.5);
            self.too_steep = true;
            self.let_go = false;
        }
        let level_key = axis(asked.ahead) != 0.0 || axis(asked.starboard) != 0.0;
        self.let_go |= up >= 0.0;
        if self.let_go && (up != 0.0 || (level_key && !view.contact)) {
            self.too_steep = false;
        }
        self.up = if self.too_steep || dry {
            up.max(0.0)
        } else {
            up
        };
        if dry {
            self.up = 0.0;
            self.rise_m = None;
        }
    }

    /// On the way up to a height.
    pub fn rises(&self) -> bool {
        self.rise_m.unwrap_or(0.0) >= 0.3
    }

    pub fn choose_mode(&mut self, controls: &Controls, senses: &Senses, view: &View) {
        let dt_s = senses.dt_s;
        if view.contact {
            self.contact_s += dt_s;
            self.clear_s = 0.0;
        } else {
            self.contact_s = 0.0;
            self.clear_s += dt_s;
        }
        self.leave_steep_ground(controls, senses, view);
        let up = self.up;
        let handling = &senses.desc.handling;
        if self.mode == FlightMode::Landed {
            let falls = self.clear_s > 0.3;
            if !falls && up <= 0.0 {
                return;
            }
            self.take_over(senses, view, (!falls).then_some(LIFT_OFF_M));
            if falls {
                self.power = 1.0;
            }
        }
        let still = senses.state.velocity_m_s.length() < LIES_M_S;
        if up <= 0.0 && self.contact_s > LIFT_AT_MOST_S && still {
            // Too heavy, or held down.
            self.rise_m = None;
        }
        if up < 0.0 {
            self.rise_m = None;
        }
        let idle = up == 0.0
            && axis(controls.ahead) == 0.0
            && axis(controls.starboard) == 0.0
            && self.contact_s > SETTLE_AFTER_S;
        let dry = senses.is_falling_dry(view.gravity);
        let slow = view.pace.length() < 2.0;
        if up > 0.0 || self.clear_s > 0.3 {
            self.ending = false;
        } else if self.is_settling(view)
            && (up < 0.0 || idle || dry)
            && slow
            && (view.firm || self.contact_s > SETTLE_AT_MOST_S)
        {
            self.ending = true;
        }
        let goal = if self.ending { 0.0 } else { 1.0 };
        self.power += (goal - self.power).clamp(-dt_s / POWER_S, dt_s / POWER_S);
        if self.ending && self.power <= 0.0 {
            self.mode = FlightMode::Landed;
            return;
        }
        // A little apart, so that the mode does not flicker over rough ground.
        if self.mode == FlightMode::Hover && view.height_m > 1.05 * handling.hover_below_m {
            self.mode = FlightMode::Cruise;
            self.cruise_m_s = self.pace.speed.y;
        } else if self.mode == FlightMode::Cruise && view.height_m < 0.95 * handling.hover_below_m {
            self.mode = FlightMode::Hover;
        }
    }

    /// Touches the ground and is not on the way up.
    pub fn is_settling(&self, view: &View) -> bool {
        view.contact && !self.rises()
    }
}
