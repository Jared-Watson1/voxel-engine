//! Courses (D95): a ship that flies somewhere by itself shuts its doors, leaves its dock, starts
//! its engines and then follows the course of the physics, whoever sits in the seat.
//!
//! From [`Ships::set_course`] on until the course ends the engines, the flight computer and the
//! legs are the course's: whatever a game writes to them is overwritten in every step. Afterwards
//! they stay as the course left them, for a game to read from [`Ships::controls`].

use std::time::Instant;

use glam::DVec3;
use vx_core::Pose;
use vx_physics::{Controls, Course, CourseEnd, Phase, Progress, Refusal, ShipId};

use super::around::Around;
use super::dock::{CAPTURE_M, Docking};
use super::fleet::{Ship, Ships, ms_since};

/// How long somebody may stand in the way of a door, all in all, before the course is given up.
const WAITS_S: f64 = 10.0;
/// Height of the soles over the ground above which the legs go in.
const LEGS_IN_ABOVE_M: f64 = 20.0;
/// On the way down to a landing the legs come out below the first and go in above the second.
const LANDING_LEGS_M: [f64; 2] = [200.0, 250.0];

/// What a ship on a course does, see [`Ships::course`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CourseState {
    Waiting {
        why: Waits,
    },
    /// Between the dock and the place where the flight begins, or first drawn in to the dock.
    Undocking,
    Flying(Progress),
}

/// What a ship waits for before it leaves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Waits {
    /// A door is shutting.
    Door,
    /// Somebody stands in a doorway, on a ramp or in a collar.
    SomeoneInTheWay,
}

/// How a course came to its end, see [`Ships::course_over`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CourseOver {
    Arrived,
    /// The pilot took the ship, something moved it, or the world was replaced.
    TakenBack,
    /// The place does not take the ship, which hovers over it.
    CannotLand,
    /// The ship came no nearer for a long time and holds where it is.
    NoProgress,
    /// Somebody stood in the way for too long, and the ship stayed.
    SomeoneInTheWay,
    /// The course was found impossible only when the ship was ready to leave.
    Refused(Refusal),
}

impl From<CourseEnd> for CourseOver {
    fn from(end: CourseEnd) -> Self {
        match end {
            CourseEnd::Arrived => Self::Arrived,
            CourseEnd::TakenBack => Self::TakenBack,
            CourseEnd::CannotLand => Self::CannotLand,
            CourseEnd::NoProgress => Self::NoProgress,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Stage {
    Waiting(Waits),
    Undocking,
    /// The physics has the course.
    Flying,
}

/// A course and how far the ship is with it.
#[derive(Debug, Clone, Copy)]
pub(super) struct Trip {
    course: Course,
    stage: Stage,
    /// For how long somebody has stood in the way.
    blocked_s: f64,
    engines: bool,
    computer: bool,
    gear_down: bool,
    /// The axes as they were held when the course was set. Such a one counts for nothing until it
    /// is let go or turned round, and is 0 here from then on.
    held: [f64; 6],
}

impl Trip {
    /// Whether the ship may be drawn in at `docked`: on its way it passes other docks.
    pub(super) fn may_dock_at(&self, docked: &Pose) -> bool {
        self.stage != Stage::Flying || leads_to(&self.course, docked)
    }

    /// The physics has a new body for the ship, which knows of no course.
    pub(super) fn begin_again(&mut self) {
        if self.stage == Stage::Flying {
            self.stage = Stage::Waiting(Waits::Door);
        }
    }

    /// Writes what the course decides into the controls of the ship.
    fn overrule(&self, controls: &mut Controls) {
        controls.engines = self.engines;
        controls.computer = self.computer;
        controls.gear_down = self.gear_down;
    }

    /// Whether an axis takes the ship back.
    fn is_steered(&mut self, axes: [f64; 6]) -> bool {
        let mut steered = false;
        for (held, axis) in self.held.iter_mut().zip(axes) {
            if *held * axis <= 0.0 {
                *held = 0.0;
                steered |= axis != 0.0;
            }
        }
        steered
    }

    fn move_legs(&mut self, phase: Phase, height_m: f64) {
        let [out_below_m, in_above_m] = LANDING_LEGS_M;
        let lands = matches!(self.course, Course::Land { .. }) && phase >= Phase::Brake;
        if lands && height_m < out_below_m {
            self.gear_down = true;
        } else if height_m > if lands { in_above_m } else { LEGS_IN_ABOVE_M } {
            self.gear_down = false;
        }
    }
}

fn leads_to(course: &Course, docked: &Pose) -> bool {
    matches!(course, Course::Meet { pose, .. }
        if pose.position_m.distance(docked.position_m) < CAPTURE_M)
}

fn axes_of(c: &Controls) -> [f64; 6] {
    [c.ahead, c.starboard, c.up, c.turn, c.pitch, c.roll]
}

impl Ships {
    /// Sends a ship on a course, in place of the one it may be on. Refused at once for what can be
    /// known before the ship leaves, and then nothing changes.
    ///
    /// First all doors shut, then a docked ship leaves its dock; one that is just being drawn in
    /// is let go as soon as it is there. A course to the dock the ship is at has arrived. An axis
    /// of the controls that moves ends the course at any time, and so does a new world.
    pub fn set_course(&mut self, id: ShipId, course: Course) -> Result<(), Refusal> {
        let is_there = (self.goal_of_dock(id)).is_some_and(|docked| leads_to(&course, &docked));
        if is_there {
            self.stop_course(id, CourseOver::Arrived);
            return Ok(());
        }
        // Set from the game's part of a frame, outside every step.
        let span = self.begin_span();
        let checked = self.check_course(id, course);
        self.spent.plan_ms += ms_since(span.begin);
        self.spend(span);
        checked?;
        let Some(ship) = self.get_mut(id) else {
            return Err(Refusal::NoShip);
        };
        if let Some(trip) = &ship.trip {
            trip.overrule(&mut ship.controls);
        }
        let controls = &ship.controls;
        ship.trip = Some(Trip {
            course,
            stage: Stage::Waiting(Waits::Door),
            blocked_s: 0.0,
            engines: controls.engines,
            computer: controls.computer,
            gear_down: controls.gear_down,
            held: axes_of(controls),
        });
        ship.course_over = None;
        for door in 0..ship.doors.len() {
            let is_at_dock = self
                .get(id)
                .is_some_and(|s| s.is_door_at_dock(&self.links, door));
            // The doors of a dock shut once nobody is between the ships.
            if !is_at_dock {
                self.set_door(id, door, false);
            }
        }
        Ok(())
    }

    /// What speaks against a course before the ship leaves. The one it may be on goes on then.
    fn check_course(&self, id: ShipId, course: Course) -> Result<(), Refusal> {
        let ship = self.get(id).ok_or(Refusal::NoShip)?;
        let flown = ship.flown.ok_or(Refusal::NoShip)?;
        let sky = self.sky.as_ref().ok_or(Refusal::NoPlanet)?;
        let waters = self.waters();
        let around = Around::new(sky, &waters);
        self.physics.course_needs(flown, course, &around)?;
        Ok(())
    }

    /// Gives the ship back to its controls. It goes on as it flies, and stays at its dock if it
    /// has not left it yet.
    pub fn end_course(&mut self, id: ShipId) {
        if self.get(id).is_some_and(|ship| ship.trip.is_some()) {
            self.stop_course(id, CourseOver::TakenBack);
        }
    }

    /// `None` for a ship without a course.
    pub fn course(&self, id: ShipId) -> Option<CourseState> {
        let ship = self.get(id)?;
        match ship.trip.as_ref()?.stage {
            Stage::Waiting(why) => Some(CourseState::Waiting { why }),
            Stage::Undocking => Some(CourseState::Undocking),
            Stage::Flying => {
                let progress = self.physics.ship(ship.flown?)?.course?;
                Some(CourseState::Flying(progress))
            }
        }
    }

    /// The way that the ship still has before it, body fixed, from where it is to the goal. Empty
    /// for a ship that does not fly by itself.
    pub fn way_ahead(&self, id: ShipId) -> Vec<DVec3> {
        let flown = self.get(id).and_then(|ship| ship.flown);
        flown.map_or_else(Vec::new, |flown| self.physics.way_ahead(flown))
    }

    /// How the last course ended, until the next one is set. The state of the ship tells only of
    /// courses that were flown, this also of those that never began.
    pub fn course_over(&self, id: ShipId) -> Option<CourseOver> {
        self.get(id)?.course_over
    }

    /// Ends every course: their planet is gone.
    pub(super) fn end_courses(&mut self) {
        let ids: Vec<ShipId> = self.ships.iter().map(|s| s.id).collect();
        for id in ids {
            self.end_course(id);
        }
    }

    pub(super) fn stop_course(&mut self, id: ShipId, over: CourseOver) {
        self.stay_docked(id);
        let Some(ship) = self.ships.iter_mut().find(|s| s.id == id) else {
            return;
        };
        if let Some(trip) = ship.trip.take() {
            // The game may have written its own since the last step.
            trip.overrule(&mut ship.controls);
        }
        ship.course_over = Some(over);
        if let Some(flown) = ship.flown {
            self.physics.end_course(flown);
        }
    }

    /// Before the flight: takes every ship on a course one step further on its way out, and sets
    /// what the course decides of its controls.
    pub(super) fn lead_courses(&mut self, dt_s: f64) {
        let on_course = self.ships.iter().filter(|s| s.trip.is_some());
        let ids: Vec<ShipId> = on_course.map(|s| s.id).collect();
        for id in ids {
            self.lead(id, dt_s);
            if let Some(ship) = self.get_mut(id)
                && let Some(trip) = &ship.trip
            {
                trip.overrule(&mut ship.controls);
            }
        }
    }

    fn lead(&mut self, id: ShipId, dt_s: f64) {
        let Some(ship) = self.get_mut(id) else { return };
        let axes = axes_of(&ship.controls);
        let Some(trip) = &mut ship.trip else { return };
        if trip.is_steered(axes) {
            return self.stop_course(id, CourseOver::TakenBack);
        }
        if trip.stage == Stage::Flying {
            let height_m = ship.state.height_m;
            if let Some(progress) = &ship.state.course {
                trip.move_legs(progress.phase, height_m);
            }
            return;
        }
        match self.get_clear(id) {
            Some(stage) => {
                let Some(trip) = self.get_mut(id).and_then(|s| s.trip.as_mut()) else {
                    return;
                };
                trip.stage = stage;
                match stage {
                    Stage::Waiting(Waits::SomeoneInTheWay) => {
                        trip.blocked_s += dt_s;
                        if trip.blocked_s >= WAITS_S {
                            self.stop_course(id, CourseOver::SomeoneInTheWay);
                        }
                    }
                    // Running by the time the ship is let go: it would fall without them.
                    Stage::Undocking => (trip.engines, trip.computer) = (true, true),
                    _ => {}
                }
            }
            None => self.take_off_on_course(id),
        }
    }

    /// Shuts the doors and leaves the dock. `None` once nothing is left to do.
    fn get_clear(&mut self, id: ShipId) -> Option<Stage> {
        let waits = |is_blocked: bool| {
            Some(Stage::Waiting(if is_blocked {
                Waits::SomeoneInTheWay
            } else {
                Waits::Door
            }))
        };
        let ship = self.get(id)?;
        let doors = ship.doors.iter().enumerate();
        let open: Vec<bool> = doors
            .filter(|(i, d)| d.share > 0.0 && !ship.is_door_at_dock(&self.links, *i))
            .map(|(_, d)| d.held_open)
            .collect();
        if !open.is_empty() {
            return waits(open.contains(&true));
        }
        match self.docking(id)? {
            Docking::Docked | Docking::Closing => waits(self.undock(id).is_err()),
            Docking::Arriving => {
                // Refused only while it is held.
                let _ = self.undock(id);
                Some(Stage::Undocking)
            }
            Docking::Leaving => Some(Stage::Undocking),
        }
    }

    fn take_off_on_course(&mut self, id: ShipId) {
        let waters = self.waters();
        let Some(sky) = &self.sky else { return };
        let Some(ship) = self.ships.iter_mut().find(|s| s.id == id) else {
            return;
        };
        let (Some(flown), Some(trip)) = (ship.flown, &mut ship.trip) else {
            return;
        };
        let around = Around::new(sky, &waters);
        let begin = Instant::now();
        let set = self.physics.set_course(flown, trip.course, &around);
        self.spent.plan_ms += ms_since(begin);
        match set {
            Ok(_) => {
                trip.stage = Stage::Flying;
                (trip.engines, trip.computer) = (true, true);
                // Awake for its ground, should that go missing in this very step.
                ship.disturbed = true;
            }
            Err(why) => self.stop_course(id, CourseOver::Refused(why)),
        }
    }

    /// After the flight and the docks: ends the courses that are over.
    pub(super) fn finish_courses(&mut self) {
        let over: Vec<(ShipId, CourseOver)> = (self.ships.iter())
            .filter(|s| (s.trip.as_ref()).is_some_and(|t| t.stage == Stage::Flying))
            .filter_map(|ship| {
                // The state of a ship that still waits for its ground is an old one.
                let state = self.physics.ship(ship.flown?)?;
                let end = state.course_end.unwrap_or(CourseEnd::TakenBack);
                (state.course.is_none()).then(|| (ship.id, end.into()))
            })
            .collect();
        for (id, over) in over {
            self.stop_course(id, over);
        }
    }
}

impl Ship {
    /// The controls as the physics gets them: on a course without the axes, which are those still
    /// held from before it, and without the boost.
    pub(super) fn orders(&self) -> Controls {
        if self.trip.is_none() {
            return self.controls;
        }
        Controls {
            engines: self.controls.engines,
            computer: self.controls.computer,
            gear_down: self.controls.gear_down,
            ..Controls::default()
        }
    }
}

#[cfg(test)]
mod tests;
