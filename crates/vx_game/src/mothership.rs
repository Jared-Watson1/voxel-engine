//! The main ship (D98): where it hangs, the way to its hatch, and what it does for the hauler that
//! is docked there.

use glam::DVec3;
use vx_core::Pose;
use vx_engine::Ctx;
use vx_engine::ship::physics::{Course, Globe, ShipId};
use vx_engine::ship::{Docking, Ships, level_pose};

use crate::ships::mothership_path;

/// The highest orbit that it takes, in radii of the planet.
const HIGHEST_RADII: f64 = 20.0;
/// How far out before the hatch the hauler lines up.
pub const LINES_UP_M: f64 = 40.0;
/// Into the tank of a docked ship.
const FILLS_KG_S: f64 = 200.0;
/// The first dock of either ship, and the door of the hauler that belongs to it.
const DOCK: usize = 0;
const HAULERS_DOOR: usize = 0;

pub const NOT_YET: &str = "the main ship is not here yet";
pub const NONE_HERE: &str = "no main ship: nothing can stand still over this planet";
const NOT_BUILT: &str = "the main ship could not be built";

/// The place over the equator where a ship stands still in the frame that turns with the planet, on
/// the longitude of the valley, with its floor to the planet and hatch 1, to starboard, on the
/// valley's side. `None` where that is in the air, or higher than anybody would fly.
pub fn berth(globe: &Globe, valley_m: DVec3) -> Option<Pose> {
    let spin = globe.spin_rad_s;
    let cube = globe.mu_m3_s2 / spin.length_squared();
    let least_m = globe.radius_m + globe.free_m;
    let most_m = HIGHEST_RADII * globe.radius_m;
    if !(least_m.powi(3)..=most_m.powi(3)).contains(&cube) {
        return None;
    }
    let axis = spin.normalize();
    let north_m = valley_m.dot(axis);
    let up = (valley_m - axis * north_m).normalize_or(axis.any_orthonormal_vector());
    let starboard = if north_m < 0.0 { -axis } else { axis };
    Some(level_pose(
        up * cube_root(cube, most_m),
        up.cross(starboard),
    ))
}

/// By Newton's steps from above: the one of the standard library may differ in its last bits
/// between machines, and a flight must not (rule 8).
fn cube_root(cube: f64, above: f64) -> f64 {
    let mut root = above;
    for _ in 0..100 {
        let next = root - (root - cube / (root * root)) / 3.0;
        if next >= root {
            break;
        }
        root = next;
    }
    root
}

/// The main ship, once there is a planet for it.
#[derive(Debug, Default)]
pub struct MainShip {
    id: Option<ShipId>,
    berth: Option<Pose>,
    /// The planet has been looked at.
    is_known: bool,
    /// The hauler was at rest in the dock in the last frame.
    was_held: bool,
}

impl MainShip {
    /// Keeps the ship at its place, also over a planet that has been changed, and opens both doors
    /// once the hauler is held. `valley_m` is where the hauler stood first, `seat` its pilot's.
    pub fn update(&mut self, ctx: &mut Ctx, hauler: ShipId, seat: usize, valley_m: DVec3) {
        let Some(globe) = ctx.ships.globe() else {
            return;
        };
        let berth = berth(&globe, valley_m);
        if berth != self.berth || !self.is_known {
            if berth.is_none() && self.id.is_some() && ctx.view.aboard() == self.id {
                // Nobody is left in space when the ship is taken away.
                ctx.view.sit(ctx.ships, hauler, seat);
            }
            self.move_to(ctx, berth, globe.radius_m);
        }
        self.is_known = true;
        let is_held = self.holds(ctx.ships, hauler) && ctx.ships.course(hauler).is_none();
        if is_held && !self.was_held {
            ctx.ships.set_door(hauler, HAULERS_DOOR, true);
            if let (Some(id), Some(door)) = (self.id, self.hatch(ctx.ships)) {
                ctx.ships.set_door(id, door, true);
            }
        }
        self.was_held = is_held;
    }

    /// Whether the hauler is in the dock, and not about to leave it.
    fn holds(&self, ships: &Ships, hauler: ShipId) -> bool {
        ships.docking(hauler) == Some(Docking::Docked) && ships.docked(hauler) == self.id
    }

    fn move_to(&mut self, ctx: &mut Ctx, berth: Option<Pose>, radius_m: f64) {
        self.berth = berth;
        match (self.id, berth) {
            (Some(id), Some(pose)) => ctx.ships.place(id, pose),
            (Some(id), None) => {
                ctx.ships.remove(id);
                self.id = None;
            }
            (None, Some(pose)) => {
                let height_km = (pose.position_m.length() - radius_m) * 1.0e-3;
                tracing::info!("the main ship hangs {height_km:.1} km over the equator");
                let dir = mothership_path(&ctx.args.assets_dir);
                self.id = Some(ctx.ships.spawn_asset(ctx.jobs, &dir, pose));
            }
            (None, None) => tracing::info!("{NONE_HERE}"),
        }
    }

    /// Whether there is one on this planet, `None` before that is known.
    pub fn is_here(&self, ships: &Ships) -> Option<bool> {
        // One whose files could not be built again is there as it was.
        let is_there = |id: &ShipId| ships.error(*id).is_none() || ships.ready(*id);
        let id = self.id.filter(is_there);
        self.is_known.then_some(id.is_some())
    }

    pub fn id(&self) -> Option<ShipId> {
        self.id
    }

    fn hatch(&self, ships: &Ships) -> Option<usize> {
        Some(ships.model(self.id?)?.docks.get(DOCK)?.door)
    }

    /// The way of the hauler to the hatch, or why there is none.
    pub fn course(&self, ships: &Ships, hauler: ShipId) -> Result<Course, &'static str> {
        match self.is_here(ships) {
            None => return Err(NOT_YET),
            Some(false) if self.id.is_some() => return Err(NOT_BUILT),
            Some(false) => return Err(NONE_HERE),
            Some(true) => {}
        }
        let way_in = || {
            let id = self.id?;
            let outward = ships.model(id)?.docks.get(DOCK)?.outward;
            Some(Course::Meet {
                pose: self.docked_pose(ships, hauler)?,
                from_m: ships.state(id)?.pose.dir_out(outward) * LINES_UP_M,
            })
        };
        way_in().ok_or(NOT_YET)
    }

    /// Where the hauler is when it is docked, once both ships are ready.
    pub fn docked_pose(&self, ships: &Ships, hauler: ShipId) -> Option<Pose> {
        ships.docking_pose(hauler, DOCK, self.id?, DOCK)
    }

    /// A fixed step of `dt_s`: fills the tank of the hauler while it is held.
    pub fn fill(&self, ships: &mut Ships, hauler: ShipId, dt_s: f64) {
        if !self.holds(ships, hauler) {
            return;
        }
        let capacity_kg = ships.model(hauler).map(|m| m.physics.tank.capacity_kg);
        let fuel_kg = ships.state(hauler).map(|s| s.fuel_kg);
        if fuel_kg < capacity_kg {
            ships.add_fuel(hauler, FILLS_KG_S * dt_s);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::TAU;

    use super::*;

    fn globe(radius_m: f64, period_s: f64) -> Globe {
        Globe {
            radius_m,
            mu_m3_s2: 9.81 * radius_m * radius_m,
            spin_rad_s: DVec3::Y * (TAU / period_s),
            clear_m: 0.0,
            free_m: 25_000.0_f64.min(0.1 * radius_m),
        }
    }

    #[test]
    fn it_stands_still_over_the_longitude_of_the_valley() {
        let globe = globe(3.0e5, 3600.0);
        for north in [0.56, -0.3, 0.0] {
            let valley = DVec3::new(0.09, north, -0.82).normalize() * 3.0e5;
            let pose = berth(&globe, valley).unwrap();
            let p = pose.position_m;
            let height_km = (p.length() - 3.0e5) * 1.0e-3;
            assert!((height_km - 361.8).abs() < 0.1, "{height_km}");
            // What pulls it down is what the turning takes.
            let pull = globe.mu_m3_s2 / p.length_squared();
            let turning = globe.spin_rad_s.length_squared() * p.length();
            assert!((pull / turning - 1.0).abs() < 1.0e-12);
            assert!(p.y.abs() < 1.0e-6);
            let along = valley.with_y(0.0).normalize();
            assert!(p.normalize().distance(along) < 1.0e-12);
            // The floor to the planet, and the hatch on the valley's side.
            assert!(pose.dir_out(DVec3::Y).distance(p.normalize()) < 1.0e-12);
            let hatch = pose.dir_out(DVec3::X);
            assert!((hatch.y.abs() - 1.0).abs() < 1.0e-12 && hatch.y * north >= 0.0);
        }
        let valley = DVec3::new(0.09, 0.56, -0.82) * 3.0e5;
        let way_km = berth(&globe, valley).unwrap().position_m.distance(valley) * 1.0e-3;
        assert!((440.0..452.0).contains(&way_km), "{way_km}");
    }

    #[test]
    fn a_planet_may_have_no_place_for_it() {
        let valley = DVec3::new(0.3, 0.4, 0.5);
        assert!(berth(&globe(1.0e4, 3600.0), valley).is_some());
        // It hardly turns, does not turn, or turns so fast that the place lies in the air.
        assert_eq!(berth(&globe(3.0e5, 1.0e6), valley), None);
        assert_eq!(berth(&globe(3.0e5, f64::INFINITY), valley), None);
        assert_eq!(berth(&globe(3.0e5, 1100.0), valley), None);
        // Either way round, and from a valley at the pole.
        assert!(berth(&globe(3.0e5, -3600.0), valley).is_some());
        assert!(berth(&globe(3.0e5, 3600.0), DVec3::Y).is_some_and(|p| p.orientation.is_finite()));
    }
}
