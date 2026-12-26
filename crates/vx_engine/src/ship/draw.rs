//! The ships in a frame's picture: the poses between two steps (D81), and what the renderer draws.

use std::time::Instant;

use glam::{DVec3, Vec3};
use vx_physics::ShipBox;
use vx_render::{PieceDraw, ShipDraw};

use super::fleet::{Ship, Ships};
use super::model::ShipModel;

/// What a light map value of 1 stands for, see `ShipDraw::lamp_scale`: about 1,500 lux, five times
/// a lit living room. With honest 300 lux a room seen from the sunlit ground is black and the
/// open door burns out from within, because one exposure has to hold both and does not do what an
/// eye does. The look wins here; at night the automatic exposure takes the factor out again.
const LAMP_SCALE: f32 = 0.012;
/// Within this distance the rooms are drawn, seen through the door and the windows.
const ROOMS_SEEN_M: f64 = 60.0;
/// Within this distance plants stand clear of it: no single one shows further away.
const PLANTS_SEEN_M: f64 = 20_000.0;
/// How far under a hull no plant grows, for the legs and the ground between them.
const CLEAR_BELOW_M: f64 = 3.0;

impl Ships {
    /// Sets the poses of this frame's picture, a share `alpha` of a step after the step before the
    /// last. Everything in the picture reads them from [`Ships::pose`].
    pub(crate) fn begin_frame(&mut self, alpha: f64) {
        let begin = Instant::now();
        for ship in &mut self.ships {
            let now = &ship.state.pose;
            ship.drawn = if ship.before == *now {
                *now
            } else {
                ship.before.between(now, alpha)
            };
            ship.arrange();
        }
        self.spend(begin);
    }

    /// The ships of this frame's picture, seen from `camera_m`.
    pub(crate) fn draws(&mut self, camera_m: DVec3) -> &[ShipDraw] {
        let begin = Instant::now();
        self.draws.clear();
        if self.draw {
            let draws = self.ships.iter().filter_map(|s| s.draw(camera_m));
            self.draws.extend(draws);
        }
        self.spend(begin);
        self.last_frame = std::mem::take(&mut self.spent);
        &self.draws
    }

    /// Whether a ship with screens is within `range_m` of the eye.
    pub(crate) fn screens_near(&self, eye_m: DVec3, range_m: f64) -> bool {
        self.ships.iter().any(|ship| {
            ship.body.as_ref().is_some_and(|b| {
                let p = ship.drawn.point_in(eye_m);
                !b.model.screens.is_empty()
                    && p.distance(b.centre_m) < b.radius_m + range_m
                    && b.deck.hull_distance_m(p) < range_m
            })
        })
    }
}

impl Ship {
    fn draw(&self, camera_m: DVec3) -> Option<ShipDraw> {
        let body = self.body.as_ref()?;
        let eye = self.drawn.point_in(camera_m);
        let pieces = body.pieces.iter().enumerate().map(|(i, piece)| PieceDraw {
            rotation: piece.rotation.as_quat(),
            offset_m: piece.offset_m.as_vec3(),
            visible: piece.visible,
            glow: self.glows.get(i).copied().unwrap_or(1.0),
        });
        let near = eye.distance(body.centre_m) < body.radius_m + ROOMS_SEEN_M;
        let clear = |b: ShipBox| (b.centre_m.as_vec3(), b.half_m.as_vec3());
        let none = (Vec3::ZERO, Vec3::ZERO);
        let is_far = eye.distance(body.centre_m) > body.radius_m + PLANTS_SEEN_M;
        Some(ShipDraw {
            mesh: body.mesh,
            offset_m: (self.drawn.position_m - camera_m).as_vec3(),
            rotation: self.drawn.orientation.as_quat(),
            pieces: pieces.collect(),
            rooms: if near { u64::MAX } else { 0 },
            lamps: f32::from(u8::from(self.lamps)),
            lamp_scale: LAMP_SCALE,
            clear_of_plants: if is_far {
                [none; 2]
            } else {
                let ramp = body.deck.ramp_bounds();
                [
                    clear(with_ground(hull_bounds(&body.model))),
                    ramp.map_or(none, |b| clear(with_ground(b))),
                ]
            },
        })
    }
}

fn hull_bounds(model: &ShipModel) -> ShipBox {
    let half_m = 0.5 * model.hull.grid.size.as_dvec3() * model.hull.voxel_m;
    ShipBox {
        centre_m: model.hull.at_m + half_m,
        half_m,
    }
}

/// The box and the ground under it.
fn with_ground(b: ShipBox) -> ShipBox {
    let down = DVec3::Y * 0.5 * CLEAR_BELOW_M;
    ShipBox {
        centre_m: b.centre_m - down,
        half_m: b.half_m + down,
    }
}
