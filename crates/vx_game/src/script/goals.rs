//! Where the scripted flight goes: a loop over the valley, a slope to land on and open water.

use glam::DVec3;
use vx_engine::geometry;
use vx_worldgen::PlanetSampler;

/// Side of the square that the loop flies.
const LOOP_SIDE_M: f64 = 500.0;
/// The slope to land on.
const SLOPE_DEG: std::ops::Range<f64> = 6.0..11.0;
/// How uneven it may be under the ship.
const ROUGH_M: f64 = 0.35;
/// Half of the ground that a place has to have.
const HALF_M: f64 = 9.0;
/// The steepest ground that counts as level.
const FLAT_DEG: f64 = 5.0;
const DEEP_M: f64 = 2.5;
/// Rings of places around the start, this far apart, out to the last.
const RING_M: f64 = 40.0;
const RINGS: u32 = 75;
/// Places looked at in a frame: each is up to nine heights of the terrain.
const LOOKS_A_FRAME: u32 = 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Goal {
    /// A corner of the loop, 1 to 4; the last is the start again.
    Corner(u8),
    Slope,
    Water,
    /// The start itself, from far away.
    Home,
    /// Level dry ground, the start if it is.
    Flat,
}

/// A search that goes on from frame to frame.
#[derive(Debug, Default)]
pub struct Search {
    ring: u32,
    step: u32,
}

/// What a search came to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Found {
    NotYet,
    Nothing,
    At(DVec3),
}

fn moved(from: DVec3, east_m: f64, north_m: f64) -> DVec3 {
    let (east, north) = geometry::tangent_axes(geometry::radial_up(from));
    (from + east * east_m + north * north_m).normalize() * from.length()
}

fn corner(home: DVec3, n: u8) -> DVec3 {
    let (east, north) = match n {
        1 => (1.0, 0.0),
        2 => (1.0, 1.0),
        3 => (0.0, 1.0),
        _ => (0.0, 0.0),
    };
    moved(home, east * LOOP_SIDE_M, north * LOOP_SIDE_M)
}

impl Search {
    /// Goes on looking for `goal` around `home`.
    pub fn look(&mut self, goal: Goal, home: DVec3, land: &PlanetSampler) -> Found {
        if let Goal::Corner(n) = goal {
            return Found::At(corner(home, n));
        }
        let first = (self.ring, self.step) == (0, 0);
        if goal == Goal::Home || (goal == Goal::Flat && first && is_flat(land, home)) {
            return Found::At(home);
        }
        for _ in 0..LOOKS_A_FRAME {
            let around = 6 * (self.ring + 1);
            if self.step >= around {
                self.step = 0;
                self.ring += 1;
            }
            if self.ring >= RINGS {
                return Found::Nothing;
            }
            let turn = std::f64::consts::TAU * f64::from(self.step) / f64::from(around);
            let far = RING_M * f64::from(self.ring + 3);
            let place = moved(home, far * turn.cos(), far * turn.sin());
            self.step += 1;
            let good = match goal {
                Goal::Slope => is_slope(land, place),
                Goal::Flat => is_flat(land, place),
                _ => is_water(land, place),
            };
            if good {
                return Found::At(place);
            }
        }
        Found::NotYet
    }
}

const SIDES: [(f64, f64); 4] = [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)];

fn dry(land: &PlanetSampler, p: DVec3) -> bool {
    let river = land.river_at(p).is_some_and(|r| r.depth_m > -1.0);
    let lake = land.water_level_m(p).is_some_and(|w| w > land.height_m(p));
    !river && !lake
}

fn is_slope(land: &PlanetSampler, p: DVec3) -> bool {
    let (slope_deg, bump_m) = lie(land, p);
    SLOPE_DEG.contains(&slope_deg) && bump_m < ROUGH_M && dry(land, p)
}

fn is_flat(land: &PlanetSampler, p: DVec3) -> bool {
    let (slope_deg, bump_m) = lie(land, p);
    slope_deg < FLAT_DEG && bump_m < ROUGH_M && dry(land, p)
}

/// The slope of the ground under a ship in degrees, and how far its middle is off it.
fn lie(land: &PlanetSampler, p: DVec3) -> (f64, f64) {
    let middle = land.height_m(p);
    let [e, w, n, s] = SIDES.map(|(x, y)| land.height_m(moved(p, x * HALF_M, y * HALF_M)));
    let rise = ((e - w) / (2.0 * HALF_M)).hypot((n - s) / (2.0 * HALF_M));
    let bump = (0.5 * (e + w) - middle)
        .abs()
        .max((0.5 * (n + s) - middle).abs());
    (rise.atan().to_degrees(), bump)
}

fn is_water(land: &PlanetSampler, p: DVec3) -> bool {
    let deep = |p: DVec3| {
        let river = land.river_at(p).is_some_and(|r| r.depth_m > DEEP_M);
        river
            || land
                .water_level_m(p)
                .is_some_and(|w| w - land.height_m(p) > DEEP_M)
    };
    deep(p)
        && SIDES
            .iter()
            .all(|(x, y)| deep(moved(p, x * HALF_M, y * HALF_M)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_loop_is_two_kilometres_and_ends_where_it_began() {
        let home = DVec3::new(1.0, 2.0, 0.5).normalize() * 3.0e5;
        let mut at = home;
        let mut length = 0.0;
        for n in 1..=4 {
            let next = corner(home, n);
            length += at.distance(next);
            at = next;
        }
        assert!(at.distance(home) < 1.0e-6);
        assert!((length - 2000.0).abs() < 5.0, "{length}");
    }
}
