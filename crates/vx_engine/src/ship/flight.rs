//! The ships' part of a fixed step (D81): flight over the ground there is, doors and ramps, and
//! what a walker meets of them.

use std::sync::Arc;
use std::time::Instant;

use glam::DVec3;
use vx_core::{CancelToken, Pose};
use vx_physics::{FlightMode, Physics, ShipId};

use super::aboard::Deck;
use super::around::{Around, Sky, Terrain, make_ground};
use super::dock::{DoorUse, Link};
use super::fleet::{Ship, Ships, ms_since};
use super::ground::{Place, TILES_PRIORITY};
use crate::app::motion::Ground;
use crate::control::player::{Footing, Player, PlayerMode};
use crate::scene::world::STAGE_SHIP_GROUND;

/// A sleeping ship keeps its ground while the player is this near.
const GROUND_KEPT_M: f64 = 2_000.0;
/// After a change of the world a ship may be this far off the new ground before it is moved.
const OFF_THE_GROUND_M: f64 = 1.0;
/// How far around a ship the walker meets it.
const BESIDE_M: f64 = 1.5;
/// The flight computer measures the ground at a few points of the way in every step, and most of
/// the time goes into tiles of ground that nothing has touched yet. A job makes those this many
/// steps ahead. What it does not finish in time the step makes itself, so that a flight never
/// depends on when a job is done (rule 8).
const GROUND_MADE_AHEAD_STEPS: u32 = 8;
/// Steps between two such jobs.
const GROUND_MADE_EVERY_STEPS: u32 = 4;

impl Ships {
    /// One fixed step of `dt_s`: the ships' flight, then their doors, ramps and what they block.
    /// `eye_m` is where the player looks from; `ground` is `None` before there is a planet, and all
    /// ships wait then.
    pub(crate) fn step(
        &mut self,
        dt_s: f64,
        player: &Player,
        eye_m: DVec3,
        ground: Option<&dyn Ground>,
    ) {
        profiling::scope!("ships step");
        let span = self.begin_span();
        for ship in &mut self.ships {
            ship.before = ship.state.pose;
        }
        match ground.and_then(Ground::terrain) {
            Some(terrain) => {
                self.lead_courses(dt_s);
                self.fly(dt_s, eye_m, &terrain);
            }
            None => self.wait(),
        }
        self.step_docks(dt_s, player);
        self.finish_courses();
        let field = ground.map(|ground| |p: DVec3| ground.distance_m(p));
        let field = field.as_ref().map(|f| f as &dyn Fn(DVec3) -> f64);
        for ship in &mut self.ships {
            #[cfg(test)]
            if let Some(pose) = ship.next.take() {
                ship.state.velocity_m_s = (pose.position_m - ship.state.pose.position_m) / dt_s;
                ship.state.pose = pose;
            }
            ship.time_off_the_ground(dt_s, field);
            ship.step_doors(dt_s, player, field, &self.links);
            ship.arrange();
        }
        self.spent.steps += 1;
        self.spend(span);
    }

    /// Holds every ship where it is.
    fn wait(&mut self) {
        self.sky = None;
        for ship in self.ships.iter_mut().filter(|s| !s.only_stands()) {
            if let Some(flown) = ship.flown {
                self.physics.hold(flown, true);
                ship.state.waits_for_ground = true;
            }
        }
    }

    /// The step of the physics over the ground there is so far (D81, D87).
    fn fly(&mut self, dt_s: f64, eye_m: DVec3, terrain: &Terrain) {
        for ship in &mut self.ships {
            if std::mem::take(&mut ship.moved_worlds) {
                ship.come_up(terrain, &mut self.physics);
            }
        }
        let places: Vec<Option<Place>> = self.ships.iter().map(|s| s.place(eye_m)).collect();
        let begin = Instant::now();
        let edited = self.ground.update(terrain, &places, &mut self.physics);
        for (i, ship) in self.ships.iter_mut().enumerate() {
            let Some(flown) = ship.flown else { continue };
            let Some(place) = places[i] else {
                // A thing that only stands is there for others to run into.
                self.physics.hold(flown, true);
                ship.state.asleep = true;
                continue;
            };
            let covered = self.ground.covers(&place, terrain);
            if !covered && place.asleep {
                ship.parked.get_or_insert(ship.controls);
            }
            // Remembered until the ground is there: a dig may come before it.
            ship.disturbed |= ship.parked.is_some_and(|parked| {
                parked != ship.controls
                    || edited.iter().any(|key| place.touches(*key, terrain))
                    || places.iter().enumerate().any(|(k, other)| {
                        k != i && other.is_some_and(|other| other.may_reach(&place))
                    })
            });
            if covered && ship.disturbed {
                ship.unpark();
            }
            self.physics.hold(flown, !covered || ship.parked.is_some());
            if let Some(controls) = self.physics.controls_mut(flown) {
                *controls = ship.orders();
            }
            let centre = ship.state.pose.position_m;
            if ship.water.is_none_or(|(at, _)| at != centre) {
                ship.water = Some((centre, terrain.water_radius_m(centre)));
            }
        }
        let waters = self.waters();
        let sky = Sky::new(terrain);
        self.spent.ground_ms += ms_since(begin);
        let begin = Instant::now();
        {
            profiling::scope!("ships physics");
            let around = Around::new(&sky, &waters);
            self.physics.step(dt_s, &around);
        }
        self.sky = Some(sky);
        self.make_ground_ahead(dt_s, terrain);
        self.spent.step_ms += ms_since(begin);
        for ship in &mut self.ships {
            if ship.parked.is_none() && !ship.only_stands() {
                ship.take_state(&self.physics);
            }
        }
    }

    /// Starts the job that makes the ground which the flight computers will ask for.
    fn make_ground_ahead(&mut self, dt_s: f64, terrain: &Terrain) {
        self.steps_flown = self.steps_flown.wrapping_add(1);
        if !self.steps_flown.is_multiple_of(GROUND_MADE_EVERY_STEPS) {
            return;
        }
        // So that late jobs never pile up: what one has not made is left to the steps.
        self.tiles_job.cancel();
        let from = GROUND_MADE_AHEAD_STEPS + 1;
        let steps = from..from + GROUND_MADE_EVERY_STEPS;
        let flying = self.ships.iter().filter(|s| s.parked.is_none());
        let points: Vec<(DVec3, f64)> = (flying.filter_map(|s| s.flown))
            .flat_map(|id| self.physics.looks_ahead(id, steps.clone(), dt_s))
            .collect();
        if points.is_empty() {
            return;
        }
        let sampler = Arc::clone(terrain.sampler);
        let job = move |token: &CancelToken| make_ground(&sampler, &points, token);
        self.tiles_job = CancelToken::new();
        let token = self.tiles_job.clone();
        (terrain.jobs).spawn(STAGE_SHIP_GROUND, TILES_PRIORITY, token, job);
    }

    /// The water at every ship, for [`Around`].
    pub(super) fn waters(&self) -> Vec<(DVec3, Option<f64>)> {
        self.ships.iter().filter_map(|s| s.water).collect()
    }

    /// The world has been replaced: every ship stays where it is, with everybody in it, until its
    /// new ground is there. Courses end.
    pub(crate) fn change_worlds(&mut self) {
        self.end_courses();
        self.tiles_job.cancel();
        self.ground.clear(&mut self.physics);
        for ship in &mut self.ships {
            ship.water = None;
            ship.unpark();
            ship.moved_worlds = true;
        }
        self.wait();
    }

    /// The nearest ship that a walker at `feet_m` meets, after the last step.
    pub(crate) fn beside(&self, feet_m: DVec3) -> Option<(&Deck, Pose)> {
        let near = self.ships.iter().filter_map(|ship| {
            let over_m = ship.sphere_distance_m(feet_m)?;
            let deck = &ship.body.as_ref()?.deck;
            (over_m < BESIDE_M).then_some((over_m, deck, ship.state.pose))
        });
        near.min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, deck, pose)| (deck, pose))
    }

    /// Signed distance to the nearest ship at a body fixed point after the last step, a lower
    /// bound of it from afar; infinite without ships.
    pub fn distance_m(&self, p_m: DVec3) -> f64 {
        let each = self.ships.iter().filter_map(|ship| {
            let over_m = ship.sphere_distance_m(p_m)?;
            // Never a small number away from a surface, which would read as one.
            if over_m > 1.0 {
                return Some(over_m);
            }
            let deck = &ship.body.as_ref()?.deck;
            Some(deck.distance_m(ship.state.pose.point_in(p_m)))
        });
        each.fold(f64::INFINITY, f64::min)
    }

    /// Signed distance to everything solid of a ship at a point of its own space, wherever it flies:
    /// between two steps the pose of the picture is not that of the last step.
    pub fn distance_aboard_m(&self, id: ShipId, p_m: DVec3) -> Option<f64> {
        Some(self.deck(id)?.distance_m(p_m))
    }

    /// The ship that takes in a walker whose feet are at `feet_m`.
    pub(super) fn taking_in(&self, feet_m: DVec3) -> Option<(ShipId, Pose)> {
        self.ships.iter().find_map(|ship| {
            let deck = &ship.body.as_ref()?.deck;
            let pose = ship.state.pose;
            let near = ship.sphere_distance_m(feet_m)? < 0.0;
            (near && deck.takes_in(pose.point_in(feet_m))).then_some((ship.id, pose))
        })
    }

    /// The pose before the last step.
    pub(super) fn pose_before(&self, id: ShipId) -> Option<Pose> {
        Some(self.get(id)?.before)
    }

    /// Velocity of the ship at the body fixed point `p_m`. One that waits does not move, whatever
    /// velocity it goes on with.
    pub(super) fn velocity_at(&self, id: ShipId, p_m: DVec3) -> DVec3 {
        let state = self.state(id).filter(|s| !s.waits_for_ground);
        state.map_or(DVec3::ZERO, |s| {
            let arm = p_m - s.pose.point_out(s.centre_of_mass_m);
            s.velocity_m_s + s.spin_rad_s.cross(arm)
        })
    }

    /// Has a ship move to `pose` in its next step, as the physics will.
    #[cfg(test)]
    pub(crate) fn fly_to(&mut self, id: ShipId, pose: Pose) {
        if let Some(ship) = self.get_mut(id) {
            ship.next = Some(pose);
        }
    }
}

impl Ship {
    /// Where the ship needs ground; `None` for a thing that only stands.
    fn place(&self, eye_m: DVec3) -> Option<Place> {
        let body = self.body.as_ref().filter(|_| !self.only_stands())?;
        let state = &self.state;
        let centre_m = state.pose.point_out(body.centre_m);
        let asleep = state.asleep;
        Some(Place {
            centre_m,
            radius_m: body.radius_m,
            velocity_m_s: state.velocity_m_s,
            asleep,
            wanted: !asleep || self.disturbed || centre_m.distance(eye_m) < GROUND_KEPT_M,
        })
    }

    /// Lifts a ship out of the ground of a new world, and puts one that stood back onto it.
    fn come_up(&mut self, terrain: &Terrain, physics: &mut Physics) {
        let fixed = self.only_stands() || self.state.mode == FlightMode::Docked;
        let (Some(body), Some(flown), false) = (&self.body, self.flown, fixed) else {
            return;
        };
        let desc = &body.model.physics;
        let pose = self.state.pose;
        let soles = desc.legs.iter().map(|l| l.hip_m - DVec3::Y * l.length_m);
        let corners = desc.hull.iter().flat_map(|b| {
            [-1.0, 1.0].into_iter().flat_map(move |x| {
                [-1.0, 1.0].map(|z| b.centre_m + b.half_m * DVec3::new(x, -1.0, z))
            })
        });
        let over = |p: DVec3| terrain.above_ground_m(pose.point_out(p));
        let mut height_m = soles.chain(corners).map(over).fold(f64::INFINITY, f64::min);
        if let (true, Some(water_m)) = (self.state.asleep, terrain.water_radius_m(pose.position_m))
        {
            height_m = height_m.min(pose.position_m.length() - water_m);
        }
        let stood_off = self.state.asleep && height_m > OFF_THE_GROUND_M;
        if height_m.is_finite() && (height_m < -OFF_THE_GROUND_M || stood_off) {
            let mut pose = pose;
            pose.position_m -= pose.position_m.normalize_or_zero() * height_m;
            physics.place(flown, pose, DVec3::ZERO);
        } else if self.state.asleep {
            // Awake, so that it settles on what is there now.
            physics.place(flown, pose, DVec3::ZERO);
        }
        self.take_state(physics);
    }

    /// Counts how long a ship with docks has been off the ground, for its doors. A thing that only
    /// stands is on it when the ground is within its sphere.
    fn time_off_the_ground(&mut self, dt_s: f64, ground: Option<&dyn Fn(DVec3) -> f64>) {
        let Some(body) = self.body.as_ref().filter(|b| !b.model.docks.is_empty()) else {
            return;
        };
        let state = &self.state;
        let is_down = if self.only_stands() {
            let centre_m = state.pose.point_out(body.centre_m);
            ground.is_none_or(|ground| ground(centre_m) < body.radius_m)
        } else {
            state.waits_for_ground
                || state.hull_on_ground
                || state.afloat > 0.0
                || state.legs.iter().any(|leg| leg.on_ground)
        };
        self.clear_s = if is_down { 0.0 } else { self.clear_s + dt_s };
    }

    /// The walker's feet and up in ship space. Whoever is aboard stands there, wherever the ship has
    /// gone since their step.
    pub(super) fn walker_here(&self, player: &Player) -> (DVec3, DVec3) {
        let pose = &self.state.pose;
        match player.footing() {
            Footing::Aboard { ship, .. } | Footing::Seated { ship, .. } if ship == self.id => {
                (player.local_feet_m(), player.local_up())
            }
            _ => (pose.point_in(player.feet().m), pose.dir_in(player.up())),
        }
    }

    fn step_doors(
        &mut self,
        dt_s: f64,
        player: &Player,
        ground: Option<&dyn Fn(DVec3) -> f64>,
        links: &[Link],
    ) {
        let Some(body) = &self.body else { return };
        let pose = self.state.pose;
        let here = self.walker_here(player);
        let uses: Vec<DoorUse> = (0..body.model.doors.len())
            .map(|door| self.door_use(links, door))
            .collect();
        let ground = ground.map(|g| move |p: DVec3| g(pose.point_out(p)));
        let ground = ground.as_ref().map(|g| g as &dyn Fn(DVec3) -> f64);
        for ((door, state), used) in body.model.doors.iter().zip(&mut self.doors).zip(uses) {
            state.open &= used.may_open;
            // A ramp that stayed in does not come out under a door that is still open.
            let ramp_in = used.docked || (state.ramp_in && state.share > 0.0);
            self.moved |= std::mem::replace(&mut state.ramp_in, ramp_in) != ramp_in;
            let shutting = *state;
            let in_the_way = || {
                player.mode == PlayerMode::Walk && {
                    let (feet, up) = here;
                    Deck::in_the_way(door, &shutting, feet, up)
                }
            };
            self.moved |= state.step(door, dt_s, in_the_way, ground);
        }
    }
}

#[cfg(test)]
mod by_hand;
#[cfg(test)]
pub(super) mod speed;
#[cfg(test)]
pub(crate) mod tests;
