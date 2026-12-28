//! Docks (D99): a ship that comes to rest close to its place at a thing that only stands is drawn
//! in and held there, the walker goes from the one deck to the other, and the ship is pushed off
//! again.
//!
//! The way in and out is kept in the space of the ship that stands, so it holds wherever that is.
//! No sine or cosine is in it (rule 8): small turns are vector parts of quaternions.

use glam::{DMat3, DQuat, DVec3};
use vx_core::Pose;
use vx_physics::{FlightMode, ShipBox, ShipId};

use super::aboard::{AT_THE_DOOR_M, Deck};
use super::fleet::{Ship, Ships};
use super::model::{Dock, ShipModel};
use crate::control::player::{BODY_RADIUS_M, HEAD_ABOVE_FEET_M, Player, PlayerMode, smooth};

/// A ship this near its docked place, this slow against it and turned from it by less than two
/// degrees is drawn in.
pub(super) const CAPTURE_M: f64 = 0.5;
const CAPTURE_M_S: f64 = 0.2;
/// Sine of half of two degrees.
const CAPTURE_HALF_SIN: f64 = 0.017_452_406;
/// Half of the fastest spin, two degrees a second, at which it is drawn in.
const CAPTURE_HALF_SPIN_RAD_S: f64 = std::f64::consts::PI / 180.0;
/// For a ship to be drawn in.
const DRAWN_IN_S: f64 = 2.0;
/// Speed at which a ship is pushed off, after a second of push, and how far until it is given back.
const PUSH_OFF_M_S: f64 = 1.0;
/// The same for a ship on a course, which goes on that way.
const PUSH_OFF_ON_COURSE_M_S: f64 = 3.0;
const PUSH_OFF_M_S2: f64 = 1.0;
const GIVEN_BACK_M: f64 = 10.0;
/// 10 m out there are only 4 m between the hauler and the rooms beside hatch 1 of the main ship,
/// too few for one that turns on its way.
const GIVEN_BACK_ON_COURSE_M: f64 = 15.0;
/// The walker changes ship this far past the plane between the docks, so that nobody who stands on
/// it goes back and forth.
const PAST_THE_PLANE_M: f64 = 0.01;
/// How far to the sides of an opening, and beyond the plane, a place counts as in the passage.
const PASSAGE_M: f64 = 1.0;
/// Reach to either side and thickness of the sill between two docked ships. Neither hull has a
/// floor in the gap between them, and the edges of both are rounded in their fields.
const SILL_M: f64 = 0.3;
const SILL_THICKNESS_M: f64 = 0.2;
/// A ship is off the ground after this long without touching it: one that rocks on its hull or is
/// put onto the ground of a new world keeps its door open.
const OFF_THE_GROUND_S: f64 = 0.5;
/// Between a shut door and somebody it has moved inwards.
const CLEAR_OF_THE_DOOR_M: f64 = 0.05;
/// How far inwards from a dock its collar is looked for, and in what steps and at what height.
const COLLAR_WITHIN_M: f64 = 6.0;
const COLLAR_STEP_M: f64 = 0.1;
const COLLAR_LOOK_M: f64 = 1.0;

/// How far a ship is with its dock, see [`Ships::docking`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Docking {
    /// Drawn in over two seconds.
    Arriving,
    /// Held. The doors at the dock open now.
    Docked,
    /// Held while both doors shut, after [`Ships::undock`].
    Closing,
    /// Pushed off, up to 10 m out, on a course 15 m.
    Leaving,
}

/// Why a ship does not undock.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("somebody stands in the hatch or the collar")]
pub struct InTheWay;

/// Where a ship was against its docked place when it was caught, and how it moved, in the space of
/// the ship that stands.
#[derive(Debug, Clone, Copy)]
struct Caught {
    /// From the one dock's centre to the other's.
    off_m: DVec3,
    velocity_m_s: DVec3,
    /// Vector part of the turn, and its change per second.
    turn: DVec3,
    turning: DVec3,
}

impl Caught {
    fn is_near(&self) -> bool {
        self.off_m.length() < CAPTURE_M
            && self.velocity_m_s.length() < CAPTURE_M_S
            && self.turn.length() < CAPTURE_HALF_SIN
            && self.turning.length() < CAPTURE_HALF_SPIN_RAD_S
    }

    /// What is left of the way after `for_s`: it starts with the motion the ship had and ends at
    /// rest.
    fn left(&self, for_s: f64) -> (DVec3, DVec3) {
        let t = (for_s / DRAWN_IN_S).clamp(0.0, 1.0);
        let left = 1.0 - smooth(t);
        let run_s = DRAWN_IN_S * t * (1.0 - t) * (1.0 - t);
        (
            self.off_m * left + self.velocity_m_s * run_s,
            self.turn * left + self.turning * run_s,
        )
    }
}

#[derive(Debug, Clone, Copy)]
enum Way {
    In { caught: Caught, for_s: f64 },
    Held,
    Out { gone_m: f64, speed_m_s: f64 },
}

/// A ship at a dock of another one that only stands.
#[derive(Debug, Clone)]
pub(super) struct Link {
    ship: ShipId,
    /// Index into its model's docks.
    dock: usize,
    other: ShipId,
    other_dock: usize,
    way: Way,
    /// It is to leave.
    leaves: bool,
    /// Somebody stood in the hatch or the collar in the last step.
    in_the_way: bool,
    /// The ship's pose in the space of the other one.
    at: Pose,
}

impl Link {
    fn is_held(&self) -> bool {
        matches!(self.way, Way::Held)
    }

    /// It has been pushed off.
    fn is_out(&self) -> bool {
        matches!(self.way, Way::Out { .. })
    }

    /// Whether it takes up this dock of either ship.
    fn takes(&self, ship: ShipId, dock: usize) -> bool {
        (self.ship, self.dock) == (ship, dock) || (self.other, self.other_dock) == (ship, dock)
    }
}

/// What the docks have to say about a door.
#[derive(Debug, Clone, Copy)]
pub(super) struct DoorUse {
    pub may_open: bool,
    /// A ship is at the dock before it, or on its way.
    pub docked: bool,
}

/// The dock's axes in ship space: out, up and aside.
fn axes(dock: &Dock) -> DQuat {
    let aside = dock.outward.cross(dock.up);
    DQuat::from_mat3(&DMat3::from_cols(dock.outward, dock.up, aside)).normalize()
}

/// The pose in the space of a ship with the dock `other` of one that is docked there with `its`.
pub(super) fn docked_at(its: &Dock, other: &Dock) -> Pose {
    // Half a turn about the up: the docks face each other.
    let facing = DQuat::from_xyzw(0.0, 1.0, 0.0, 0.0);
    let turn = (axes(other) * facing * axes(its).inverse()).normalize();
    Pose::body_fixed(other.centre_m - turn * its.centre_m, turn)
}

/// `inner`, a pose in the space of `outer`, in the frame that `outer` is in.
fn compose(outer: &Pose, inner: &Pose) -> Pose {
    let turn = (outer.orientation * inner.orientation).normalize();
    Pose::body_fixed(outer.point_out(inner.position_m), turn)
}

fn inverse(pose: &Pose) -> Pose {
    Pose::body_fixed(pose.point_in(DVec3::ZERO), pose.orientation.inverse())
}

/// The room that a dock opens into, its collar if it has one.
fn collar(deck: &Deck, dock: &Dock) -> Option<u8> {
    let looks = (COLLAR_WITHIN_M / COLLAR_STEP_M) as u32;
    let from = dock.centre_m + dock.up * COLLAR_LOOK_M;
    (1..=looks).find_map(|i| deck.room_at(from - dock.outward * (COLLAR_STEP_M * f64::from(i))))
}

/// The passage from one docked ship, in whose space it is, to the other.
pub(super) struct Joint<'a> {
    pub to: ShipId,
    /// The other ship's pose after the last step, and before it.
    pub pose: Pose,
    pub before: Pose,
    /// This ship's space as it lies in the other's.
    pub into: Pose,
    deck: &'a Deck,
    centre_m: DVec3,
    axes: DQuat,
    /// Of the narrower opening.
    half_width_m: f64,
}

impl Joint<'_> {
    /// `p` out of this ship, over the floor and aside, from the dock's centre.
    fn local(&self, p: DVec3) -> DVec3 {
        self.axes.inverse() * (p - self.centre_m)
    }

    /// Whether feet at `p` have gone over to the other ship.
    pub fn is_crossed(&self, p: DVec3) -> bool {
        let q = self.local(p);
        (PAST_THE_PLANE_M..PASSAGE_M).contains(&q.x)
            && (-PASSAGE_M..3.0 * PASSAGE_M).contains(&q.y)
            && q.z.abs() < self.half_width_m + PASSAGE_M
    }

    /// Whether `p` is in the passage between the two openings, where the ground outside does not
    /// reach.
    pub fn holds(&self, p: DVec3) -> bool {
        let q = self.local(p);
        q.x.abs() < PASSAGE_M
            && (0.0..3.0 * PASSAGE_M).contains(&q.y)
            && q.z.abs() < self.half_width_m
    }

    /// Signed distance to the other ship and to the sill between the two.
    pub fn distance_m(&self, p: DVec3) -> f64 {
        let sill = ShipBox {
            centre_m: DVec3::NEG_Y * (0.5 * SILL_THICKNESS_M),
            half_m: DVec3::new(SILL_M, 0.5 * SILL_THICKNESS_M, self.half_width_m),
        };
        let other = self.deck.distance_m(self.into.point_out(p));
        other.min(sill.distance_m(self.local(p)))
    }

    /// Whether the other ship has feet at `p`.
    pub fn keeps(&self, p: DVec3) -> bool {
        self.deck.keeps(self.into.point_out(p))
    }
}

/// Half the width of the opening at a dock.
fn half_width_m(model: &ShipModel, dock: &Dock) -> Option<f64> {
    let aside = dock.outward.cross(dock.up);
    Some(model.doors.get(dock.door)?.way.half_m.dot(aside.abs()))
}

impl Ships {
    /// The pose of `ship` with its dock `its_dock` at the dock `other_dock` of `other`: the two
    /// centres in one place, the docks facing each other and both ships with the same up. `None`
    /// until both ships are ready, or without such a dock.
    pub fn docking_pose(
        &self,
        ship: ShipId,
        its_dock: usize,
        other: ShipId,
        other_dock: usize,
    ) -> Option<Pose> {
        let its = self.dock_of(ship, its_dock)?;
        let at = docked_at(&its, &self.dock_of(other, other_dock)?);
        Some(compose(&self.state(other)?.pose, &at))
    }

    /// The ship that `ship` is held at, from the moment it is drawn in until it is pushed off.
    /// `None` for the ship that stands, whatever is docked to it.
    pub fn docked(&self, ship: ShipId) -> Option<ShipId> {
        let link = self.links.iter().find(|l| l.ship == ship && l.is_held())?;
        Some(link.other)
    }

    /// How far a ship is with its dock. `None` while it flies freely, and so again once it is 10 m
    /// out after [`Ships::undock`]: from then on it obeys its controls.
    pub fn docking(&self, ship: ShipId) -> Option<Docking> {
        let link = self.links.iter().find(|l| l.ship == ship)?;
        Some(match link.way {
            Way::In { .. } => Docking::Arriving,
            Way::Held if link.leaves => Docking::Closing,
            Way::Held => Docking::Docked,
            Way::Out { .. } => Docking::Leaving,
        })
    }

    /// Lets a docked ship go: both doors shut, then it is pushed off at 1 m/s along the other
    /// ship's dock and given back to its controls 10 m out, when [`Ships::docking`] is `None`
    /// again (on a course at 3 m/s and 15 m out). A ship that is still being drawn in leaves as soon
    /// as it is there; one that is not at a dock stays as it is.
    ///
    /// Refused while somebody stands in the hatch or the collar. Whoever steps in there before the
    /// doors are shut calls it off: the doors open again and the ship is
    /// [`Docked`](Docking::Docked) as before.
    pub fn undock(&mut self, ship: ShipId) -> Result<(), InTheWay> {
        let Some(link) = self.links.iter_mut().find(|l| l.ship == ship) else {
            return Ok(());
        };
        if link.is_held() && link.in_the_way {
            return Err(InTheWay);
        }
        link.leaves = true;
        Ok(())
    }

    /// Whether a door obeys [`Ships::set_door`]. One that belongs to a dock opens only on the
    /// ground, on water or docked; it shuts by itself elsewhere. On a course all doors stay shut.
    pub fn door_may_open(&self, id: ShipId, door: usize) -> bool {
        self.get(id)
            .is_some_and(|ship| ship.door_use(&self.links, door).may_open)
    }

    /// Where the dock holds a ship that is at one or drawn in, unless it leaves already.
    pub(super) fn goal_of_dock(&self, ship: ShipId) -> Option<Pose> {
        let link = (self.links.iter()).find(|l| l.ship == ship && !l.is_out())?;
        self.docking_pose(ship, link.dock, link.other, link.other_dock)
    }

    /// Calls off an undocking while the ship is still held or drawn in.
    pub fn stay_docked(&mut self, ship: ShipId) {
        for link in &mut self.links {
            link.leaves &= link.ship != ship || link.is_out();
        }
    }

    fn dock_of(&self, id: ShipId, dock: usize) -> Option<Dock> {
        self.model(id)?.docks.get(dock).copied()
    }

    /// Whether a ship is held at a dock, or another one is at one of its docks.
    pub(super) fn is_docked(&self, id: ShipId) -> bool {
        (self.links.iter()).any(|l| l.is_held() && (l.ship == id || l.other == id))
    }

    /// The passages from a ship to those it is docked with.
    pub(super) fn joints(&self, id: ShipId) -> Vec<Joint<'_>> {
        let joint = |link: &Link| {
            let (dock, to, to_dock, into) = if link.ship == id {
                (link.dock, link.other, link.other_dock, link.at)
            } else {
                (link.other_dock, link.ship, link.dock, inverse(&link.at))
            };
            let its = self.dock_of(id, dock)?;
            let width_m = half_width_m(self.model(id)?, &its)?;
            let other_width_m = half_width_m(self.model(to)?, &self.dock_of(to, to_dock)?)?;
            Some(Joint {
                to,
                pose: self.state(to)?.pose,
                before: self.pose_before(to)?,
                into,
                deck: self.deck(to)?,
                centre_m: its.centre_m,
                axes: axes(&its),
                half_width_m: width_m.min(other_width_m),
            })
        };
        let held = (self.links.iter()).filter(|l| l.is_held() && (l.ship == id || l.other == id));
        held.filter_map(joint).collect()
    }

    /// Where feet at `feet_m` aboard go when the door of an empty dock was shut on them or before
    /// them: inwards, clear of it. No door does so but one whose dock is suddenly empty.
    pub(super) fn inwards(&self, id: ShipId, feet_m: DVec3) -> Option<DVec3> {
        let ship = self.get(id)?;
        let body = ship.body.as_ref()?;
        body.model.docks.iter().enumerate().find_map(|(i, dock)| {
            let door = body.model.doors.get(dock.door)?;
            let is_shut = self.door(id, dock.door) == 0.0;
            if !is_shut || self.links.iter().any(|l| l.takes(id, i)) {
                return None;
            }
            let q = axes(dock).inverse() * (feet_m - dock.centre_m);
            let middle = (door.way.centre_m - dock.centre_m).dot(dock.outward);
            let inner = middle - door.way.half_m.dot(dock.outward.abs());
            let reached = inner - BODY_RADIUS_M + AT_THE_DOOR_M;
            let is_in = (reached..PASSAGE_M).contains(&q.x)
                && (-PASSAGE_M..3.0 * PASSAGE_M).contains(&q.y)
                && q.z.abs() < half_width_m(&body.model, dock)? + BODY_RADIUS_M;
            let to = inner - BODY_RADIUS_M - CLEAR_OF_THE_DOOR_M;
            is_in.then(|| feet_m + dock.outward * (to - q.x))
        })
    }

    /// Moves the ships at docks on by `dt_s`, after the flight, and catches those that have come
    /// close enough.
    pub(super) fn step_docks(&mut self, dt_s: f64, player: &Player) {
        for mut link in std::mem::take(&mut self.links) {
            match self.step_link(&mut link, dt_s, player) {
                Some(true) => self.links.push(link),
                Some(false) => {}
                None => self.let_go(&link),
            }
        }
        let caught = (self.ships.iter()).filter_map(|ship| self.catch(ship));
        let caught: Vec<Link> = caught.collect();
        self.links.extend(caught);
    }

    /// False once the ship has left, `None` when one of the two or its dock is gone.
    fn step_link(&mut self, link: &mut Link, dt_s: f64, player: &Player) -> Option<bool> {
        let its = self.dock_of(link.ship, link.dock)?;
        let other = self.dock_of(link.other, link.other_dock)?;
        let outer = self.state(link.other)?.pose;
        let docked = docked_at(&its, &other);
        link.in_the_way = self.somebody_between(link, player);
        let shares = [
            self.door(link.ship, its.door),
            self.door(link.other, other.door),
        ];
        if link.is_held() && link.leaves {
            if link.in_the_way {
                link.leaves = false;
                let doors = [(link.ship, its.door), (link.other, other.door)];
                for ((id, door), share) in doors.into_iter().zip(shares) {
                    self.set_door(id, door, share > 0.0);
                }
            } else if shares == [0.0; 2] {
                link.way = Way::Out {
                    gone_m: 0.0,
                    speed_m_s: 0.0,
                };
            }
        }
        let on_course = self.get(link.ship).is_some_and(|ship| ship.trip.is_some());
        let (push_off_m_s, given_back_m) = if on_course {
            (PUSH_OFF_ON_COURSE_M_S, GIVEN_BACK_ON_COURSE_M)
        } else {
            (PUSH_OFF_M_S, GIVEN_BACK_M)
        };
        let mut velocity_m_s = DVec3::ZERO;
        link.at = docked;
        match &mut link.way {
            Way::In { caught, for_s } => {
                *for_s += dt_s;
                if *for_s >= DRAWN_IN_S {
                    link.way = Way::Held;
                } else {
                    let (off_m, turn) = caught.left(*for_s);
                    let w = (1.0 - turn.length_squared()).max(0.0).sqrt();
                    let turn = DQuat::from_xyzw(turn.x, turn.y, turn.z, w) * docked.orientation;
                    let centre_m = other.centre_m + off_m;
                    link.at = Pose::body_fixed(centre_m - turn * its.centre_m, turn);
                    let before_m = self.state(link.ship)?.pose.position_m;
                    velocity_m_s = (outer.point_out(link.at.position_m) - before_m) / dt_s;
                }
            }
            Way::Held => {}
            Way::Out { gone_m, speed_m_s } => {
                // Down as gently as up for a pilot who takes the ship back meanwhile.
                let step = PUSH_OFF_M_S2 * dt_s;
                *speed_m_s += (push_off_m_s - *speed_m_s).clamp(-step, step);
                *gone_m += *speed_m_s * dt_s;
                link.at.position_m += other.outward * *gone_m;
                velocity_m_s = outer.dir_out(other.outward) * *speed_m_s;
            }
        }
        self.hold_at(link.ship, compose(&outer, &link.at), velocity_m_s);
        let left = matches!(link.way, Way::Out { gone_m, .. } if gone_m >= given_back_m);
        if left {
            self.release(link.ship, velocity_m_s);
        }
        Some(!left)
    }

    /// Whether somebody on foot is in one of the doorways or in the collar.
    fn somebody_between(&self, link: &Link, player: &Player) -> bool {
        let sides = [(link.ship, link.dock), (link.other, link.other_dock)];
        player.mode == PlayerMode::Walk
            && sides.into_iter().any(|(id, dock)| {
                let (Some(ship), Some(dock)) = (self.get(id), self.dock_of(id, dock)) else {
                    return false;
                };
                let Some(body) = &ship.body else { return false };
                let (feet, up) = ship.walker_here(player);
                let doorway = (body
                    .model
                    .doors
                    .get(dock.door)
                    .zip(ship.doors.get(dock.door)))
                .is_some_and(|(door, state)| Deck::in_the_way(door, state, feet, up));
                // The collar belongs to the ship that stands.
                let in_collar = || {
                    let room = collar(&body.deck, &dock);
                    let at = [0.0, HEAD_ABOVE_FEET_M].map(|h| body.deck.room_at(feet + up * h));
                    room.is_some() && at.contains(&room)
                };
                doorway || (id == link.other && in_collar())
            })
    }

    /// The link of a ship that has come close enough to a free dock.
    fn catch(&self, ship: &Ship) -> Option<Link> {
        let state = &ship.state;
        let is_free = ship.flown.is_some()
            && !(ship.only_stands() || state.asleep || state.waits_for_ground)
            && self.links.iter().all(|l| l.ship != ship.id);
        let model = &ship.body.as_ref().filter(|_| is_free)?.model;
        let standing = || self.ships.iter().filter(|s| s.only_stands());
        model.docks.iter().enumerate().find_map(|(dock, its)| {
            standing().find_map(|other| {
                let docks = &other.body.as_ref()?.model.docks;
                docks
                    .iter()
                    .enumerate()
                    .find_map(|(other_dock, its_other)| {
                        if self.links.iter().any(|l| l.takes(other.id, other_dock)) {
                            return None;
                        }
                        let caught = self.caught(ship, its, other, its_other);
                        let is_wanted = || {
                            let docked = compose(&other.state.pose, &docked_at(its, its_other));
                            ship.trip.is_none_or(|trip| trip.may_dock_at(&docked))
                        };
                        (caught.is_near() && is_wanted()).then(|| Link {
                            ship: ship.id,
                            dock,
                            other: other.id,
                            other_dock,
                            way: Way::In { caught, for_s: 0.0 },
                            leaves: false,
                            in_the_way: false,
                            at: compose(&inverse(&other.state.pose), &state.pose),
                        })
                    })
            })
        })
    }

    fn caught(&self, ship: &Ship, its: &Dock, other: &Ship, other_dock: &Dock) -> Caught {
        let (pose, outer) = (&ship.state.pose, &other.state.pose);
        let centre_m = pose.point_out(its.centre_m);
        let turn = outer.orientation.inverse()
            * pose.orientation
            * docked_at(its, other_dock).orientation.inverse();
        // Of the two quaternions of a turn the one of the short way.
        let turn = if turn.w < 0.0 { -turn } else { turn };
        Caught {
            off_m: outer.point_in(centre_m) - other_dock.centre_m,
            velocity_m_s: outer.dir_in(self.velocity_at(ship.id, centre_m)),
            turn: turn.xyz(),
            turning: 0.5 * outer.dir_in(ship.state.spin_rad_s),
        }
    }

    /// Has the physics hold a ship at `pose`; its state says that it moves with `velocity_m_s`.
    fn hold_at(&mut self, id: ShipId, pose: Pose, velocity_m_s: DVec3) {
        let Some(ship) = self.ships.iter_mut().find(|s| s.id == id) else {
            return;
        };
        let Some(flown) = ship.flown else { return };
        let there = |s: &vx_physics::ShipState| s.mode == FlightMode::Docked && s.pose == pose;
        if !self.physics.ship(flown).is_some_and(there) {
            self.physics.dock(flown, pose);
        }
        ship.unpark();
        ship.take_state(&self.physics);
        ship.state.velocity_m_s = velocity_m_s;
    }

    fn release(&mut self, id: ShipId, velocity_m_s: DVec3) {
        if let Some(ship) = self.ships.iter_mut().find(|s| s.id == id)
            && let Some(flown) = ship.flown
        {
            self.physics.undock(flown, velocity_m_s);
            ship.take_state(&self.physics);
        }
    }

    /// Ends a link whose other half is not there any more. The doors at it are shut at once: there
    /// is nothing behind them. Whoever is in one is moved by [`Ships::inwards`].
    fn let_go(&mut self, link: &Link) {
        self.release(link.ship, DVec3::ZERO);
        for (id, dock) in [(link.ship, link.dock), (link.other, link.other_dock)] {
            let door = self.dock_of(id, dock).map(|d| d.door);
            if let Some(ship) = self.get_mut(id)
                && let Some(state) = door.and_then(|door| ship.doors.get_mut(door))
            {
                (state.open, state.share) = (false, 0.0);
                ship.moved = true;
            }
        }
    }

    /// Frees a ship that is put somewhere else.
    pub(super) fn leave_dock(&mut self, id: ShipId) {
        if let Some(i) = self.links.iter().position(|l| l.ship == id) {
            let link = self.links.swap_remove(i);
            self.let_go(&link);
        }
    }

    /// Puts the ships at the docks of one that was put somewhere else to where they belong.
    pub(super) fn take_docked_along(&mut self, id: ShipId) {
        let Some(outer) = self.state(id).map(|s| s.pose) else {
            return;
        };
        let there = self.links.iter().filter(|l| l.other == id);
        let poses: Vec<_> = there.map(|l| (l.ship, compose(&outer, &l.at))).collect();
        for (docked, pose) in poses {
            self.hold_at(docked, pose, DVec3::ZERO);
            if let Some(ship) = self.get_mut(docked) {
                ship.before = pose;
            }
        }
    }
}

impl Ship {
    pub(super) fn door_use(&self, links: &[Link], door: usize) -> DoorUse {
        let docks = self.body.iter().flat_map(|b| b.model.docks.iter());
        let mut of_door = docks.enumerate().filter(|(_, d)| d.door == door).peekable();
        if of_door.peek().is_none() {
            return DoorUse {
                may_open: self.trip.is_none(),
                docked: false,
            };
        }
        let link = of_door.find_map(|(i, _)| links.iter().find(|l| l.takes(self.id, i)));
        DoorUse {
            may_open: link.map_or(self.trip.is_none() && self.is_down(door), |l| {
                l.is_held() && !l.leaves
            }),
            docked: link.is_some(),
        }
    }

    /// Whether a ship is at the dock before a door, or on its way in or out.
    pub(super) fn is_door_at_dock(&self, links: &[Link], door: usize) -> bool {
        self.door_use(links, door).docked
    }

    /// Whether a door that no ship is docked to may be open: on the ground. One that is open stays
    /// so over a short loss of it.
    fn is_down(&self, door: usize) -> bool {
        let is_open = self.doors.get(door).is_some_and(|d| d.share > 0.0);
        self.clear_s == 0.0 || (is_open && self.clear_s < OFF_THE_GROUND_S)
    }
}

#[cfg(test)]
pub(crate) mod tests;
