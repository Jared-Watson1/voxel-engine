//! The other ships at the main ship (D107, D108), which hang there for the look: nobody boards
//! them, and what flies into one meets a coarse box.

use glam::{DMat3, DQuat, DVec3};
use vx_core::Pose;
use vx_engine::Ctx;
use vx_engine::ship::physics::ShipId;

/// A ship's folder below `models`, its origin (the nose, under the floor) and the way its bow
/// looks, level, both in the main ship's axes: x starboard, y up, z to the stern.
struct Place {
    name: &'static str,
    at_m: DVec3,
    ahead: DVec3,
}

/// To the left of the docked pilot, who looks to the main ship's stern, beside every way to the
/// hatch from below (D107).
const PLACES: [Place; 3] = [
    Place {
        name: "shuttle",
        at_m: DVec3::new(59.0, 0.5, 74.0),
        ahead: DVec3::new(0.5, 0.0, -1.0),
    },
    Place {
        name: "explorer",
        at_m: DVec3::new(76.0, 11.0, 103.0),
        ahead: DVec3::new(-1.0, 0.0, -0.35),
    },
    Place {
        name: "escort",
        at_m: DVec3::new(57.0, 14.0, 110.0),
        ahead: DVec3::new(1.0, 0.0, 0.3),
    },
];

/// Where they hang about the main ship at `main`, by their names.
pub fn places(main: &Pose) -> [(&'static str, Pose); PLACES.len()] {
    PLACES.each_ref().map(|place| {
        // Without sine and cosine, whose last bits differ between machines: a ship can meet them.
        let aft = -place.ahead.normalize();
        let axes = DMat3::from_cols(DVec3::Y.cross(aft), DVec3::Y, aft);
        let turn = (main.orientation * DQuat::from_mat3(&axes)).normalize();
        (
            place.name,
            Pose::body_fixed(main.point_out(place.at_m), turn),
        )
    })
}

/// The ships that hang about the main ship.
#[derive(Debug, Default)]
pub struct Company {
    main: Option<Pose>,
    /// Those that are there or on their way, in the order of [`places`].
    ids: Vec<ShipId>,
}

impl Company {
    /// Keeps the ships about the main ship at `main`, and takes them away without one.
    pub fn update(&mut self, ctx: &mut Ctx, main: Option<Pose>) {
        let Some(at) = main else {
            for id in self.ids.drain(..) {
                ctx.ships.remove(id);
            }
            self.main = None;
            return;
        };
        let places = places(&at);
        if self.main != main {
            self.main = main;
            for (id, (_, pose)) in self.ids.iter().zip(&places) {
                ctx.ships.place(*id, *pose);
            }
        }
        // One after the other, so that no two are built or copied to the GPU at once.
        let is_over = |id: &ShipId| ctx.ships.ready(*id) || ctx.ships.error(*id).is_some();
        if self.ids.last().is_none_or(is_over)
            && let Some((name, pose)) = places.get(self.ids.len())
        {
            let dir = ctx.args.assets_dir.join("models").join(name);
            self.ids.push(ctx.ships.spawn_asset(ctx.jobs, &dir, *pose));
        }
    }
}

#[cfg(test)]
mod tests;
