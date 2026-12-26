//! Heights ahead of the ships, worked out by jobs before the flight asks for them (D9). The
//! sampler keeps what a height is made of, and a height is the same whether it was kept or not: a
//! job that comes late costs the main thread time and changes nothing of a flight (rule 8).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use glam::DVec3;
use vx_core::{CancelToken, Priority};
use vx_physics::ShipState;

use super::around::{Terrain, seen_above_ground_m};
use super::ground::LOOK_EVERY_STEPS;
use crate::control::player::STEP_S;
use crate::scene::world::STAGE_SHIP_GROUND;

/// A slower ship meets new ground so seldom that it can work it out itself.
const LEAST_SPEED_M_S: f64 = 20.0;
/// The ground under the ship is worked out this far ahead of it, a point every few metres.
const UNDER_FROM_S: f64 = 0.03;
const UNDER_TO_S: f64 = 0.2;
const UNDER_EVERY_M: f64 = 3.0;
/// The flight computer looks along the ways between straight on and the turn. The points lie this
/// share of their distance apart, as the voxels that are read there grow with it.
const WAYS: u32 = 5;
const FIRST_M: f64 = 40.0;
const LAST_M: f64 = 2_500.0;
const NEXT: f64 = 1.0 + 1.0 / 16.0;
/// Most of a full turn that is looked at, in radians.
const MOST_TURN_RAD: f64 = 4.4;

#[derive(Default)]
pub(super) struct Scout {
    steps: u64,
    /// Set while a job is under way. There is one at a time: a queue would only bring heights
    /// that are behind the ships by then.
    busy: Arc<AtomicBool>,
}

/// A ship on its way when its job was started.
#[derive(Clone, Copy)]
struct Way {
    from_m: DVec3,
    velocity_m_s: DVec3,
    /// Turn to the left about up.
    turn_rad_s: f64,
}

impl Scout {
    /// One step with the ships that fly in it.
    pub fn look<'a>(&mut self, terrain: &Terrain, flying: impl Iterator<Item = &'a ShipState>) {
        self.steps += 1;
        if !self.steps.is_multiple_of(LOOK_EVERY_STEPS) || self.busy.load(Ordering::Acquire) {
            return;
        }
        let ways: Vec<Way> = flying
            .filter(|s| !s.waits_for_ground && s.velocity_m_s.length() > LEAST_SPEED_M_S)
            .map(|s| Way {
                from_m: s.pose.position_m,
                velocity_m_s: s.velocity_m_s,
                turn_rad_s: s.spin_rad_s.dot(s.pose.position_m.normalize_or_zero()),
            })
            .collect();
        if ways.is_empty() {
            return;
        }
        self.busy.store(true, Ordering::Release);
        let (sampler, busy) = (Arc::clone(terrain.sampler), Arc::clone(&self.busy));
        let work = move |_: &CancelToken| {
            for p in ways.iter().flat_map(Way::points) {
                // For what the sampler keeps of it.
                let _ = seen_above_ground_m(&sampler, p.0, p.1);
            }
            busy.store(false, Ordering::Release);
        };
        (terrain.jobs).spawn(
            STAGE_SHIP_GROUND,
            Priority::streaming(0),
            CancelToken::new(),
            work,
        );
    }
}

impl Way {
    /// Points whose ground the flight is about to ask for, with their distance from the ship.
    fn points(&self) -> impl Iterator<Item = (DVec3, f64)> + '_ {
        let speed = self.velocity_m_s.length();
        let under = ((UNDER_TO_S - UNDER_FROM_S) * speed / UNDER_EVERY_M).ceil() as u32;
        let under = (0..=under).map(move |i| {
            let share = f64::from(i) / f64::from(under.max(1));
            let s = UNDER_FROM_S + (UNDER_TO_S - UNDER_FROM_S) * share;
            (self.from_m + self.velocity_m_s * s, 0.0)
        });
        let up = self.from_m.normalize_or_zero();
        let level = self.velocity_m_s - up * self.velocity_m_s.dot(up);
        // Where the ships are once the job is done.
        let from_m = self.from_m + self.velocity_m_s * (LOOK_EVERY_STEPS as f64 * STEP_S);
        let ahead = level.normalize_or_zero();
        let left = up.cross(ahead);
        let ways = if self.turn_rad_s.abs() < 0.02 {
            1
        } else {
            WAYS
        };
        let along = move |way: u32| {
            let share = f64::from(way) / f64::from(WAYS - 1);
            let per_m = share * self.turn_rad_s / level.length().max(1.0);
            let distances = std::iter::successors(Some(FIRST_M), |m| Some(m * NEXT))
                .take_while(move |m| *m < LAST_M && m * per_m.abs() < MOST_TURN_RAD);
            distances.map(move |m| {
                // The circle by its chord, which has half the turn.
                let half = 0.5 * m * per_m;
                let chord_m = if half.abs() < 1.0e-6 {
                    m
                } else {
                    m * half.sin() / half
                };
                let to = (ahead * half.cos() + left * half.sin()) * chord_m;
                (from_m + to, chord_m)
            })
        };
        under.chain((0..ways).flat_map(along))
    }
}
