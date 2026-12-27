//! The other ships at the main ship (D107, D108), which hang there for the look: nobody boards
//! them, and what flies into one meets a coarse box.

use glam::{DMat3, DQuat, DVec3};
use vx_core::Pose;
use vx_engine::Ctx;
use vx_engine::ship::Ships;
use vx_engine::ship::physics::ShipId;

/// A ship's folder below `models`, its origin (the nose, under the floor) and the way its bow
/// looks, level, both in the main ship's axes: x starboard, y up, z to the stern.
struct Place {
    name: &'static str,
    at_m: DVec3,
    ahead: DVec3,
}

/// To the left of the docked pilot, who looks to the main ship's stern, beside every way to the
/// hatch from below (D107): the shuttle near, the others small behind it.
const PLACES: [Place; 3] = [
    Place {
        name: "shuttle",
        at_m: DVec3::new(35.5, 6.5, 60.0),
        ahead: DVec3::new(-1.0, 0.0, 0.25),
    },
    Place {
        name: "explorer",
        at_m: DVec3::new(67.0, 0.0, 104.0),
        ahead: DVec3::new(1.0, 0.0, -0.3),
    },
    Place {
        name: "escort",
        at_m: DVec3::new(53.0, 14.0, 107.0),
        ahead: DVec3::new(0.6, 0.0, -0.8),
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

/// What a frame does with them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    /// All go.
    Leave,
    /// Those that are there move to their places about the main ship's new pose, and the next one
    /// comes.
    Stay { moves: bool, next: Option<usize> },
}

/// The step of a frame with the main ship at `main`, whose places `count` ships took for a main
/// ship at `before`. They come one after the other, so that no two are built or copied to the GPU
/// at once: the next one when the last is there or has failed, `is_last_over`.
fn step(main: Option<&Pose>, before: Option<&Pose>, count: usize, is_last_over: bool) -> Step {
    if main.is_none() {
        return Step::Leave;
    }
    Step::Stay {
        moves: main != before,
        next: (count < PLACES.len() && (count == 0 || is_last_over)).then_some(count),
    }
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
        let is_last_over = self.is_last_over(ctx.ships);
        let step = step(
            main.as_ref(),
            self.main.as_ref(),
            self.ids.len(),
            is_last_over,
        );
        self.main = main;
        let places = main.map(|main| places(&main));
        let (Step::Stay { moves, next }, Some(places)) = (step, places) else {
            for id in self.ids.drain(..) {
                ctx.ships.remove(id);
            }
            return;
        };
        if moves {
            for (id, (_, pose)) in self.ids.iter().zip(&places) {
                ctx.ships.place(*id, *pose);
            }
        }
        if let Some((name, pose)) = next.map(|i| places[i]) {
            let dir = ctx.args.assets_dir.join("models").join(name);
            self.ids.push(ctx.ships.spawn_asset(ctx.jobs, &dir, pose));
        }
    }

    /// Whether some of them are still to come to the main ship that is there.
    pub fn is_awaited(&self, ships: &Ships) -> bool {
        self.main.is_some() && (self.ids.len() < PLACES.len() || !self.is_last_over(ships))
    }

    fn is_last_over(&self, ships: &Ships) -> bool {
        let last = self.ids.last();
        last.is_some_and(|id| ships.ready(*id) || ships.error(*id).is_some())
    }
}

#[cfg(test)]
mod tests;
