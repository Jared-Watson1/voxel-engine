//! What moves on a ship: doors with their ramps, and the pieces their drives push (D83, D86).

use glam::{DQuat, DVec3};
use vx_physics::{ShipBox, ShipState};

use super::model::{Door, Drive, Motion, Ramp, ShipModel};

/// The ramp's range below the ship's level.
const RAMP_MIN_RAD: f64 = 10.0 * std::f64::consts::PI / 180.0;
const RAMP_MAX_RAD: f64 = 45.0 * std::f64::consts::PI / 180.0;
/// Speed at which a ramp that is out follows its ground, after a dig or as the ground streams in.
const RAMP_TURN_RAD_S: f64 = 1.0;
/// Steps between two looks at the ground under a ramp's foot.
const GROUND_EVERY_STEPS: u32 = 30;
/// Thickness of a ramp for the walker.
const RAMP_THICKNESS_M: f64 = 0.2;
/// Head room over a ramp that belongs to it.
const RAMP_ROOM_M: f64 = 2.2;

/// A door between shut and open.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct DoorState {
    /// 0 shut, 1 open.
    pub share: f64,
    pub open: bool,
    /// Somebody held it open in the last step, though it was to shut.
    pub held_open: bool,
    /// The ramp stays in, whatever the door does: a ship is docked there (D99).
    pub ramp_in: bool,
    /// How far below the ship's level the ramp points when it is all the way out.
    ramp_rad: f64,
    ground_rad: f64,
    /// Steps until the next look at the ground; 0 looks now.
    look_in: u32,
}

impl DoorState {
    /// One step of `dt_s`. `in_the_way` tells whether somebody stands in the doorway or on the
    /// ramp, asked only while the door shuts; it then opens again. `ground` is the signed distance
    /// to the ground at a point in ship space. True when anything moved.
    pub fn step(
        &mut self,
        door: &Door,
        dt_s: f64,
        in_the_way: impl FnOnce() -> bool,
        ground: Option<&dyn Fn(DVec3) -> f64>,
    ) -> bool {
        let before = (self.share, self.ramp_rad);
        self.held_open = !self.open && self.share > 0.0 && in_the_way();
        self.open |= self.held_open;
        if self.open && self.share == 0.0 {
            self.look_in = 0;
        }
        let by = dt_s / door.open_s.max(dt_s);
        let target = f64::from(u8::from(self.open));
        self.share += (target - self.share).clamp(-by, by);
        if let (Some(ramp), Some(ground), true) = (&door.ramp, ground, self.ramp_is_out()) {
            self.look_in = self.look_in.saturating_sub(1);
            if self.look_in == 0 {
                self.ground_rad = meet_ground(ramp, door.out, ground);
                self.look_in = GROUND_EVERY_STEPS;
            }
            if before.0 == 0.0 {
                self.ramp_rad = self.ground_rad;
            }
            let most = RAMP_TURN_RAD_S * dt_s;
            self.ramp_rad += (self.ground_rad - self.ramp_rad).clamp(-most, most);
        }
        before != (self.share, self.ramp_rad)
    }

    fn ramp_is_out(&self) -> bool {
        self.share > 0.0 && !self.ramp_in
    }
}

/// A ramp's level direction out of the ship, its angle below that at rest and its length.
fn at_rest(ramp: &Ramp, out: DVec3) -> (DVec3, f64, f64) {
    let way = ramp.foot_m - ramp.top_m;
    let level = DVec3::new(way.x, 0.0, way.z);
    let direction = level.normalize_or(out);
    (direction, (-way.y).atan2(level.length()), way.length())
}

fn pointing(level: DVec3, down_rad: f64) -> DVec3 {
    level * down_rad.cos() - DVec3::Y * down_rad.sin()
}

/// The least angle at which the ramp's foot is on the ground, within the ramp's range.
fn meet_ground(ramp: &Ramp, out: DVec3, ground: &dyn Fn(DVec3) -> f64) -> f64 {
    let (level, _, length_m) = at_rest(ramp, out);
    let over = |rad: f64| ground(ramp.top_m + pointing(level, rad) * length_m);
    if over(RAMP_MIN_RAD) <= 0.0 {
        return RAMP_MIN_RAD;
    }
    if over(RAMP_MAX_RAD) >= 0.0 {
        return RAMP_MAX_RAD;
    }
    let (mut above, mut below) = (RAMP_MIN_RAD, RAMP_MAX_RAD);
    for _ in 0..16 {
        let middle = 0.5 * (above + below);
        if over(middle) > 0.0 {
            above = middle;
        } else {
            below = middle;
        }
    }
    below
}

/// A ramp as it stands now: a slab whose upper face starts at the sill.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Slab {
    top_m: DVec3,
    /// Unit directions: down the ramp, off its upper face, across.
    down: DVec3,
    normal: DVec3,
    side: DVec3,
    length_m: f64,
    half_width_m: f64,
}

impl Slab {
    /// `None` while the ramp is in.
    pub fn new(door: &Door, state: &DoorState) -> Option<Self> {
        let ramp = door.ramp.as_ref().filter(|_| state.ramp_is_out())?;
        let (level, rest_rad, length_m) = at_rest(ramp, door.out);
        let rad = rest_rad + (state.ramp_rad - rest_rad) * state.share;
        let down = pointing(level, rad);
        let normal = level * rad.sin() + DVec3::Y * rad.cos();
        Some(Self {
            top_m: ramp.top_m,
            down,
            normal,
            side: down.cross(normal),
            length_m: length_m * state.share,
            half_width_m: 0.5 * ramp.width_m,
        })
    }

    /// `p` down the ramp, over it and across it, from the middle of the sill.
    fn local(&self, p: DVec3) -> DVec3 {
        let q = p - self.top_m;
        DVec3::new(q.dot(self.down), q.dot(self.normal), q.dot(self.side))
    }

    fn block(&self, low_m: f64, high_m: f64) -> ShipBox {
        ShipBox {
            centre_m: DVec3::new(0.5 * self.length_m, 0.5 * (low_m + high_m), 0.0),
            half_m: DVec3::new(
                0.5 * self.length_m,
                0.5 * (high_m - low_m),
                self.half_width_m,
            ),
        }
    }

    /// Signed distance to the ramp itself.
    pub fn distance_m(&self, p: DVec3) -> f64 {
        self.block(-RAMP_THICKNESS_M, 0.0).distance_m(self.local(p))
    }

    /// Signed distance to the space over the ramp that belongs to the ship.
    pub fn room_distance_m(&self, p: DVec3) -> f64 {
        self.block(0.0, RAMP_ROOM_M).distance_m(self.local(p))
    }

    /// How far up the ramp `p` is, 0 at the foot, 1 at the sill.
    pub fn climbed(&self, p: DVec3) -> f64 {
        (1.0 - self.local(p).x / self.length_m).clamp(0.0, 1.0)
    }

    /// The box along the ship's axes around the ramp.
    pub fn bounds(&self) -> ShipBox {
        let end = self.down * self.length_m;
        let half_m = 0.5 * end.abs() + self.side.abs() * self.half_width_m;
        ShipBox {
            centre_m: self.top_m + 0.5 * end,
            half_m,
        }
    }
}

/// Where a piece is against its place at rest.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Placed {
    pub rotation: DQuat,
    pub offset_m: DVec3,
    pub visible: bool,
}

impl Placed {
    const REST: Self = Self {
        rotation: DQuat::IDENTITY,
        offset_m: DVec3::ZERO,
        visible: true,
    };

    /// Turns what is already moved about `pivot_m`.
    fn turn(&mut self, pivot_m: DVec3, turn: DQuat) {
        self.rotation = turn * self.rotation;
        self.offset_m = pivot_m + turn * (self.offset_m - pivot_m);
    }

    /// The place at rest of what is now at `p`.
    pub fn point_back(&self, p: DVec3) -> DVec3 {
        self.rotation.inverse() * (p - self.offset_m)
    }
}

/// The value of a drive, 0 to 1: what is `held`, else what the ship's state says.
fn drive_share(
    drive: Drive,
    model: &ShipModel,
    doors: &[DoorState],
    state: &ShipState,
    held: &[(Drive, f64)],
) -> f64 {
    if let Some((_, share)) = held.iter().find(|(d, _)| *d == drive) {
        return share.clamp(0.0, 1.0);
    }
    let share = match drive {
        Drive::Door(i) => doors.get(i).map(|d| d.share),
        Drive::LegStowed(i) => state.legs.get(i).map(|l| 1.0 - l.out),
        Drive::LegPressed(i) => state
            .legs
            .get(i)
            .zip(model.physics.legs.get(i))
            .map(|(now, leg)| now.pressed_m / leg.travel_m.max(1.0e-6)),
        Drive::Swing(i) => state
            .thrusters
            .get(i)
            .zip(model.physics.thrusters.get(i).and_then(|t| t.swing))
            .map(|(now, s)| (now.swing_rad - s.min_rad) / (s.full_rad() - s.min_rad).max(1.0e-6)),
        Drive::Game(_) => None,
    };
    share.unwrap_or(0.0).clamp(0.0, 1.0)
}

/// Every piece of the model where its drives have moved it; the ramps' pieces also turn about
/// their sills to meet the ground.
pub(crate) fn place_pieces(
    model: &ShipModel,
    doors: &[DoorState],
    state: &ShipState,
    held: &[(Drive, f64)],
) -> Vec<Placed> {
    let mut pieces: Vec<Placed> = model
        .pieces
        .iter()
        .enumerate()
        .map(|(i, piece)| {
            let mut placed = Placed::REST;
            // The piece of a ramp that stays in lies as if its door were shut.
            let ramp_in = |drive: Drive| {
                let Drive::Door(k) = drive else { return false };
                let of_ramp = (model.doors.get(k).and_then(|d| d.ramp))
                    .is_some_and(|r| usize::from(r.piece) == i);
                of_ramp && doors.get(k).is_some_and(|d| d.ramp_in)
            };
            for &(drive, motion) in &piece.motions {
                let share = if ramp_in(drive) {
                    0.0
                } else {
                    drive_share(drive, model, doors, state, held)
                };
                match motion {
                    Motion::Slide { by_m } => placed.offset_m += by_m * share,
                    Motion::Turn {
                        pivot_m,
                        axis,
                        from_rad,
                        to_rad,
                    } => {
                        let angle = from_rad + (to_rad - from_rad) * share;
                        let axis = axis.normalize_or(DVec3::Y);
                        placed.turn(pivot_m, DQuat::from_axis_angle(axis, angle));
                    }
                    Motion::Show { above } => placed.visible &= share > above,
                }
            }
            if piece.rest.is_turned() {
                placed.rotation = piece.rest.turn * placed.rotation;
                placed.offset_m = piece.rest.point_out(placed.offset_m);
            }
            placed
        })
        .collect();
    for (door, state) in model.doors.iter().zip(doors) {
        let Some(ramp) = door.ramp.as_ref().filter(|_| !state.ramp_in) else {
            continue;
        };
        if let Some(piece) = pieces.get_mut(usize::from(ramp.piece)) {
            let (level, rest_rad, _) = at_rest(ramp, door.out);
            let axis = level.cross(DVec3::NEG_Y).normalize_or(DVec3::X);
            let angle = (state.ramp_rad - rest_rad) * state.share;
            piece.turn(ramp.top_m, DQuat::from_axis_angle(axis, angle));
        }
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ship::fleet::resting_state;
    use crate::ship::testship::test_ship;
    use vx_core::Pose;

    const DT_S: f64 = 1.0 / 120.0;

    #[test]
    fn a_motion_runs_along_the_axes_of_a_turned_piece() {
        let mut model = test_ship();
        let turn = DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2);
        model.pieces.push(crate::ship::model::Piece {
            name: "lever".into(),
            rest: crate::ship::model::Rest {
                turn,
                shift_m: DVec3::X,
            },
            motions: vec![(Drive::Game(0), Motion::Slide { by_m: DVec3::Y })],
            ..Default::default()
        });
        let state = resting_state(Pose::body_fixed(DVec3::ZERO, DQuat::IDENTITY), None);
        let shut = DoorState::default();
        let placed = place_pieces(&model, &[shut], &state, &[(Drive::Game(0), 1.0)])[3];
        // Its own up looks astern, and it stands one metre to starboard.
        assert!(placed.offset_m.distance(DVec3::new(1.0, 0.0, 1.0)) < 1e-12);
        assert_eq!(placed.rotation, turn);
    }

    /// The ship's sill is 0.25 m over its origin and the ramp 2 m long.
    fn open_over(ground_y: f64) -> (ShipModel, DoorState) {
        let model = test_ship();
        let mut door = DoorState {
            open: true,
            ..Default::default()
        };
        let ground = move |p: DVec3| p.y - ground_y;
        for _ in 0..121 {
            door.step(&model.doors[0], DT_S, || false, Some(&ground));
        }
        (model, door)
    }

    #[test]
    fn the_ramp_meets_the_ground_within_its_range() {
        for (ground_y, foot_y) in [
            (-0.75, -0.75),
            (-0.3, -0.3),
            // Too near and too deep for its range.
            (0.2, 0.25 - 2.0 * RAMP_MIN_RAD.sin()),
            (-9.0, 0.25 - 2.0 * RAMP_MAX_RAD.sin()),
        ] {
            let (model, door) = open_over(ground_y);
            assert_eq!(door.share, 1.0);
            let slab = Slab::new(&model.doors[0], &door).unwrap();
            let foot = slab.top_m + slab.down * slab.length_m;
            assert!((foot.y - foot_y).abs() < 1.0e-3, "{ground_y}: {foot}");
            assert!(slab.distance_m(foot).abs() < 1.0e-9);
            assert!(slab.climbed(foot) < 1.0e-9 && slab.climbed(slab.top_m) == 1.0);
            // The piece that is drawn lies on the same slope.
            let state = resting_state(Pose::body_fixed(DVec3::ZERO, DQuat::IDENTITY), None);
            let pieces = place_pieces(&model, &[door], &state, &[]);
            let piece = pieces[2];
            let drawn = piece.rotation * model.doors[0].ramp.unwrap().foot_m + piece.offset_m;
            assert!((drawn - foot).length() < 1.0e-9, "{drawn} {foot}");
            assert!(piece.visible);
        }
    }

    #[test]
    fn a_ramp_that_is_in_is_neither_drawn_nor_walked_on() {
        let model = test_ship();
        let shut = DoorState::default();
        assert!(Slab::new(&model.doors[0], &shut).is_none());
        let state = resting_state(Pose::body_fixed(DVec3::ZERO, DQuat::IDENTITY), None);
        assert!(!place_pieces(&model, &[shut], &state, &[])[2].visible);
    }

    #[test]
    fn a_door_takes_its_time_and_opens_again_for_whoever_is_in_the_way() {
        let (model, mut door) = open_over(-0.5);
        let ground = |p: DVec3| p.y + 0.5;
        door.open = false;
        for _ in 0..60 {
            door.step(&model.doors[0], DT_S, || false, Some(&ground));
        }
        assert!((door.share - 0.5).abs() < 1.0e-9, "{}", door.share);
        door.step(&model.doors[0], DT_S, || true, Some(&ground));
        assert!(door.open && door.share > 0.5);
        for _ in 0..60 {
            door.step(&model.doors[0], DT_S, || true, Some(&ground));
        }
        assert_eq!(door.share, 1.0);
        assert!(!door.step(&model.doors[0], DT_S, || true, Some(&ground)));
    }

    #[test]
    fn a_ramp_that_is_out_follows_a_dig_under_its_foot() {
        let (model, mut door) = open_over(-0.3);
        let before = door.ramp_rad;
        for _ in 0..240 {
            door.step(&model.doors[0], DT_S, || false, Some(&|p: DVec3| p.y + 0.9));
        }
        assert!(door.ramp_rad > before + 0.2);
        let slab = Slab::new(&model.doors[0], &door).unwrap();
        let foot = slab.top_m + slab.down * slab.length_m;
        assert!((foot.y + 0.9).abs() < 1.0e-3, "{foot}");
    }
}
