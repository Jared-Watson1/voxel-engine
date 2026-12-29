//! What the player looks at and can use.

use glam::DVec3;
use vx_physics::{ShipBox, ShipId};

use super::aboard::Deck;
use super::fleet::Ships;
use super::model::SpotKind;
use crate::control::ViewController;

/// A spot in reach along the view.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aim {
    pub ship: ShipId,
    /// Index into the ship's `spots`.
    pub spot: usize,
    pub what: SpotKind,
    /// From the eye to the spot's box.
    pub distance_m: f64,
}

impl Ships {
    /// Uses what the view points at: a door opens or shuts, a seat is sat in, and with nothing in
    /// sight the player gets up from a seat. `allow` may refuse the spot first. Returns the spot
    /// aimed at, also when refused or when it is the game's own (`SpotKind::Game`), which the
    /// game then serves; `None` when there was none.
    pub fn use_aimed(
        &mut self,
        view: &mut ViewController,
        allow: impl FnOnce(&Aim) -> bool,
    ) -> Option<Aim> {
        let Some(aim) = self.aim(view) else {
            view.stand_up(self);
            return None;
        };
        if allow(&aim) {
            match aim.what {
                SpotKind::Door(door) => {
                    let open = self.door(aim.ship, door) < 0.5;
                    self.set_door(aim.ship, door, open);
                }
                SpotKind::Seat(seat) => view.sit(self, aim.ship, seat),
                SpotKind::Game(_) => {}
            }
        }
        Some(aim)
    }
}

/// A wall this close before a spot is what the spot is fixed to.
const AT_THE_SPOT_M: f64 = 0.1;
/// Depth inside something solid that hides what is behind it; the field rounds edges by less.
const HIDDEN_M: f64 = 0.02;

impl Ships {
    /// The spot whose box the view meets first within its reach, with no wall before it. The seat
    /// the player sits in does not count, and from behind the ship nothing is in reach.
    pub fn aim(&self, view: &ViewController) -> Option<Aim> {
        if view.is_chasing() {
            return None;
        }
        let (eye, direction) = view.aim();
        let seat = view.seat();
        let mut nearest: Option<Aim> = None;
        let near: Vec<_> = self.decks_near(eye.m).collect();
        // A wall of any ship hides a spot, such as the hatch of one that another is docked to.
        let in_sight = |distance_m: f64| {
            near.iter().all(|(_, _, deck, pose)| {
                let (from, along) = (pose.point_in(eye.m), pose.dir_in(direction));
                in_sight(deck, from, along, distance_m)
            })
        };
        for &(id, model, _, pose) in &near {
            let (from, along) = (pose.point_in(eye.m), pose.dir_in(direction));
            for (spot, s) in model.spots.iter().enumerate() {
                if matches!((s.what, seat), (SpotKind::Seat(i), Some(own)) if own == (id, i)) {
                    continue;
                }
                let Some(distance_m) = meets(&s.target, from, along) else {
                    continue;
                };
                if distance_m <= s.reach_m
                    && nearest.is_none_or(|n| distance_m < n.distance_m)
                    && in_sight(distance_m)
                {
                    nearest = Some(Aim {
                        ship: id,
                        spot,
                        what: s.what,
                        distance_m,
                    });
                }
            }
        }
        nearest
    }
}

/// Distance along the ray to the box, 0 from inside it.
fn meets(target: &ShipBox, from: DVec3, along: DVec3) -> Option<f64> {
    let (mut enter, mut exit) = (0.0_f64, f64::INFINITY);
    for k in 0..3 {
        let (start, step) = (from[k] - target.centre_m[k], along[k]);
        let half = target.half_m[k];
        if step.abs() < 1.0e-12 {
            if start.abs() > half {
                return None;
            }
            continue;
        }
        let (a, b) = ((-half - start) / step, (half - start) / step);
        enter = enter.max(a.min(b));
        exit = exit.min(a.max(b));
    }
    (enter <= exit).then_some(enter)
}

fn in_sight(deck: &Deck, from: DVec3, along: DVec3, distance_m: f64) -> bool {
    let end = distance_m - AT_THE_SPOT_M;
    let mut t = 0.0;
    while t < end {
        let d = deck.distance_m(from + along * t);
        if d < -HIDDEN_M {
            return false;
        }
        t += d.max(HIDDEN_M);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ray_meets_the_near_side_of_a_box() {
        let target = ShipBox {
            centre_m: DVec3::new(3.0, 0.0, 0.0),
            half_m: DVec3::splat(1.0),
        };
        assert_eq!(meets(&target, DVec3::ZERO, DVec3::X), Some(2.0));
        assert_eq!(meets(&target, DVec3::ZERO, DVec3::NEG_X), None);
        assert_eq!(meets(&target, DVec3::Y * 1.5, DVec3::X), None);
        assert_eq!(meets(&target, DVec3::X * 3.0, DVec3::Y), Some(0.0));
        let slanted = DVec3::new(2.0, 1.0, 0.0).normalize();
        let d = meets(&target, DVec3::ZERO, slanted).unwrap();
        assert!((slanted * d - DVec3::new(2.0, 1.0, 0.0)).length() < 1.0e-12);
    }
}
