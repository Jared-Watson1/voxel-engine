//! Who is aboard (D86): what the walker meets in a ship and beside it, where the ship begins, and
//! the walker's step across that border. Whoever is aboard is kept in ship space, so a ship that
//! turns or flies moves nobody in it; the poses come in only on the way in and out.

use std::sync::Arc;

use glam::{DQuat, DVec3};
use vx_core::WorldPos;
use vx_physics::{ShipBox, ShipId};

use super::door::{DoorState, Placed, Slab, place_pieces};
use super::field::HullField;
use super::fleet::Ships;
use super::model::{Door, Drive, ShipModel};
use crate::control::ViewController;
use crate::control::camera::MoveInput;
use crate::control::geometry::radial_up;
use crate::control::player::{
    BODY_RADIUS_M, Footing, GROUND_SLOPE_LIMIT_COS, Gait, HEAD_ABOVE_FEET_M, Player, PlayerMode,
};

/// Fastest turn of the walker's own up, so stepping off a ramp's side does not throw the eye.
pub(crate) const UP_TURN_RAD_S: f64 = std::f64::consts::FRAC_PI_2;
/// How far beyond the ship's space somebody aboard stays aboard.
const LEAVE_M: f64 = 0.3;
/// Somebody pressed against a shut door is not in its way, whatever the rounding.
pub(super) const AT_THE_DOOR_M: f64 = 0.02;
/// Whoever steps out of a docked ship this near the ground stands on the ground from there on.
/// Further up there is nothing to stand on.
const GROUND_NEAR_M: f64 = 1.5;
/// Within this distance of a ramp the walker stands on slopes up to 65 degrees.
const RAMP_NEAR_M: f64 = 0.5;
/// Cosine of 65 degrees.
const RAMP_SLOPE_LIMIT_COS: f64 = 0.422_618_26;

/// What the walker meets in and beside one ship, in ship space, with everything where it is now.
#[derive(Debug, Clone)]
pub(crate) struct Deck {
    field: Arc<HullField>,
    /// Shut doors and the blocks of the pieces, each at rest with where its piece is.
    blocks: Vec<(ShipBox, Option<Placed>)>,
    ramps: Vec<Slab>,
    /// The doorways that are open.
    ways: Vec<ShipBox>,
}

impl Deck {
    pub fn new(
        model: &ShipModel,
        field: &Arc<HullField>,
        doors: &[DoorState],
        pieces: &[Placed],
    ) -> Self {
        let mut deck = Self {
            field: Arc::clone(field),
            blocks: Vec::new(),
            ramps: Vec::new(),
            ways: Vec::new(),
        };
        for (door, state) in model.doors.iter().zip(doors) {
            if state.share < 1.0 {
                deck.blocks.push((door.way, None));
            } else {
                deck.ways.push(door.way);
            }
            deck.ramps.extend(Slab::new(door, state));
        }
        for (piece, placed) in model.pieces.iter().zip(pieces) {
            if placed.visible {
                let blocks = piece.blocks.iter().map(|b| (*b, Some(*placed)));
                deck.blocks.extend(blocks);
            }
        }
        deck
    }

    /// Signed distance to everything solid.
    pub fn distance_m(&self, p: DVec3) -> f64 {
        let hull = self.field.distance_m(p);
        let blocks = self.blocks.iter().map(|(block, placed)| {
            block.distance_m(placed.as_ref().map_or(p, |placed| placed.point_back(p)))
        });
        let ramps = self.ramps.iter().map(|r| r.distance_m(p));
        blocks.chain(ramps).fold(hull, f64::min)
    }

    /// The floor straight below `p`, at most 3 m down.
    fn floor_below(&self, p: DVec3) -> Option<DVec3> {
        let mut below = 0.0;
        while below < 3.0 {
            let d = self.distance_m(p - DVec3::Y * below);
            if d < 1.0e-3 {
                return Some(p - DVec3::Y * below);
            }
            below += d;
        }
        None
    }

    /// Whether `p` is in a room or a doorway, where the ground outside does not reach.
    fn indoors(&self, p: DVec3) -> bool {
        self.field.room_at(p).is_some() || self.ways.iter().any(|w| w.holds(p))
    }

    /// Whether feet at `p` come aboard: the rooms, the open doorways and the space over a ramp.
    pub fn takes_in(&self, p: DVec3) -> bool {
        self.indoors(p) || self.ramps.iter().any(|r| r.room_distance_m(p) <= 0.0)
    }

    /// Whether feet at `p` that are aboard stay so, a little beyond where they came in.
    pub fn keeps(&self, p: DVec3) -> bool {
        self.takes_in(p)
            || self.ramps.iter().any(|r| r.room_distance_m(p) <= LEAVE_M)
            || self.ways.iter().any(|w| w.distance_m(p) <= LEAVE_M)
            || DVec3::AXES.into_iter().any(|a| {
                [a, -a]
                    .iter()
                    .any(|a| self.field.room_at(p + *a * LEAVE_M).is_some())
            })
    }

    /// The up a walker aboard wants at `p`: the ship's, and on a ramp a share of the planet's.
    fn wanted_up(&self, p: DVec3, planet_up: DVec3) -> DVec3 {
        if self.indoors(p) {
            return DVec3::Y;
        }
        let ramp = self
            .ramps
            .iter()
            .map(|r| (r.room_distance_m(p), r))
            .min_by(|a, b| a.0.total_cmp(&b.0));
        match ramp {
            Some((d, ramp)) if d <= LEAVE_M => toward(planet_up, DVec3::Y, ramp.climbed(p)),
            _ => DVec3::Y,
        }
    }

    /// Cosine of the steepest floor the walker stands on at `p`: a ramp at 45 degrees on a ship
    /// that leans by 20 still counts.
    fn steepest_cos(&self, p: DVec3) -> f64 {
        if self
            .ramps
            .iter()
            .any(|r| r.room_distance_m(p) <= RAMP_NEAR_M)
        {
            RAMP_SLOPE_LIMIT_COS
        } else {
            GROUND_SLOPE_LIMIT_COS
        }
    }

    /// Whether a body with its feet at `feet_m` is in the doorway of `door` or on its ramp.
    pub fn in_the_way(door: &Door, state: &DoorState, feet_m: DVec3, up: DVec3) -> bool {
        let body = [0.0, 0.5, 1.0].map(|t| feet_m + up * (t * HEAD_ABOVE_FEET_M));
        body.iter()
            .any(|p| door.way.distance_m(*p) < BODY_RADIUS_M - AT_THE_DOOR_M)
            || Slab::new(door, state).is_some_and(|r| r.room_distance_m(feet_m) <= 0.0)
    }

    /// The box around the ramp, for the plants under it.
    pub fn ramp_bounds(&self) -> Option<ShipBox> {
        self.ramps.first().map(Slab::bounds)
    }

    pub fn room_at(&self, p: DVec3) -> Option<u8> {
        self.field.room_at(p)
    }

    /// Distance to the ship at rest, for what only asks how near it is.
    pub fn hull_distance_m(&self, p: DVec3) -> f64 {
        self.field.distance_m(p)
    }
}

/// The ship's pieces and its deck after something moved.
pub(crate) fn arrange(
    model: &ShipModel,
    field: &Arc<HullField>,
    doors: &[DoorState],
    state: &vx_physics::ShipState,
    held: &[(Drive, f64)],
) -> (Vec<Placed>, Deck) {
    let pieces = place_pieces(model, doors, state, held);
    let deck = Deck::new(model, field, doors, &pieces);
    (pieces, deck)
}

/// The unit vector a share `s` of the turn from `from` to `to`; the ends come out exact.
fn toward(from: DVec3, to: DVec3, s: f64) -> DVec3 {
    if s >= 1.0 {
        to
    } else if s <= 0.0 {
        from
    } else {
        DQuat::IDENTITY.slerp(DQuat::from_rotation_arc(from, to), s) * from
    }
}

/// The angle between two unit vectors, precise where it is small.
fn angle_between(a: DVec3, b: DVec3) -> f64 {
    a.cross(b).length().atan2(a.dot(b))
}

/// `from` turned towards `to` by at most `most_rad`.
fn turned(from: DVec3, to: DVec3, most_rad: f64) -> DVec3 {
    let angle = angle_between(from, to);
    if from == to || angle <= most_rad {
        return to;
    }
    toward(from, to, most_rad / angle).normalize()
}

impl ViewController {
    /// The ship whose rooms, ramp or seat the player is in.
    pub fn aboard(&self) -> Option<ShipId> {
        match self.player.footing() {
            _ if self.player.mode != PlayerMode::Walk => None,
            Footing::Ground => None,
            Footing::Aboard { ship, .. } | Footing::Seated { ship, .. } => Some(ship),
        }
    }

    /// The seat the player is in, as an index into the ship's `seats`.
    pub fn seat(&self) -> Option<(ShipId, usize)> {
        match self.player.footing() {
            Footing::Seated { ship, seat, .. } => Some((ship, seat)),
            _ => None,
        }
    }

    /// Whether the player sits in a seat of `ship`.
    pub fn seated_in(&self, ship: ShipId) -> bool {
        self.seat().is_some_and(|(seated, _)| seated == ship)
    }

    /// Sits down: the eye glides to the seat and turns the way it faces. Movement keys held until
    /// now are let go. Nothing happens without the ship or the seat, or on a scripted flight.
    pub fn sit(&mut self, ships: &Ships, ship: ShipId, seat: usize) {
        let place = ships.model(ship).and_then(|m| m.seats.get(seat));
        let (Some(place), Some(pose), None) = (place, ships.pose(ship), &self.flight) else {
            return;
        };
        self.end_pilot_view();
        self.enter_frame(ships, ship);
        self.turning = Some((self.camera.local_forward(), place.facing));
        let feet = place.eye_m - DVec3::Y * crate::control::player::EYE_ABOVE_FEET_M;
        self.player
            .settle(Footing::Seated { ship, seat, pose }, feet);
        self.release_keys();
        self.follow();
    }

    /// The field of view that the seat asks for; `None` on foot and in flight.
    fn seat_view_rad(&self, ships: &Ships) -> Option<f64> {
        let aboard = self.aboard().is_some() && !self.is_chasing();
        let (ship, seat) = self.seat().filter(|_| aboard)?;
        ships.model(ship)?.seats.get(seat)?.view_rad
    }

    /// Follows the seat's field of view for the `dt_s` of a frame.
    pub(crate) fn follow_lens(&mut self, ships: &Ships, dt_s: f64) {
        self.ease_lens(self.seat_view_rad(ships), dt_s);
    }

    /// Has the field of view of the seat at once, for a picture.
    pub fn end_lens_ease(&mut self, ships: &Ships) {
        self.follow_lens(ships, f64::INFINITY);
    }

    /// Gets up to where the seat lets the player stand. Movement keys held until now are let go.
    pub fn stand_up(&mut self, ships: &Ships) {
        let Some((ship, seat)) = self.seat() else {
            return;
        };
        let Some(pose) = ships.pose(ship) else {
            return;
        };
        self.end_pilot_view();
        self.turning = None;
        // An asset built again may have lost the seat: up from where it was, then.
        let place = ships.model(ship).and_then(|m| m.seats.get(seat));
        let below = || ships.deck(ship)?.floor_below(self.player.local_eye_m());
        let floor = place.map(|place| place.stand_m).or_else(below);
        let feet = floor.map_or(self.player.local_feet_m(), |p| p + DVec3::Y * BODY_RADIUS_M);
        self.player.settle(Footing::Aboard { ship, pose }, feet);
        self.release_keys();
        self.follow();
    }

    /// Puts the player on foot with the centre of the feet sphere at `feet`, outside, looking
    /// along `heading` in the body fixed frame. Movement keys held until now are let go.
    pub fn place(&mut self, feet: WorldPos, heading: DVec3) {
        self.end_pilot_view();
        self.turning = None;
        self.player.mode = PlayerMode::Walk;
        self.player.stand_at(feet.m, &radial_up);
        self.camera.change_base(DQuat::IDENTITY);
        self.release_keys();
        self.follow();
        self.camera.face(heading);
    }

    /// Keeps the player and the view in the ship's frame from here on, wherever they were.
    fn enter_frame(&mut self, ships: &Ships, ship: ShipId) {
        let Some(pose) = ships.pose(ship) else { return };
        if self.player.mode == PlayerMode::Fly {
            self.player
                .stand_under_eye(self.camera.position.m, &radial_up);
            self.player.mode = PlayerMode::Walk;
        }
        if self.aboard() != Some(ship) {
            if let Footing::Aboard { pose, .. } | Footing::Seated { pose, .. } =
                self.player.footing()
            {
                self.player.leave(pose, DVec3::ZERO);
            }
            self.player.board(ship, pose, pose, DVec3::ZERO);
        }
        self.camera.change_base(pose.orientation);
    }

    /// Hands the walker the ships' poses after their step.
    pub(crate) fn carry(&mut self, ships: &Ships) {
        if let Some(state) = self.aboard().and_then(|ship| ships.state(ship)) {
            self.player.carry(state.pose);
        }
    }

    /// Hands the walker the ships' poses of this frame's picture and moves the camera to its eye.
    /// `alpha` is how far the picture is between the last two steps.
    pub(crate) fn follow_ships(&mut self, ships: &Ships, alpha: f64) {
        self.player.show(alpha);
        if let Some(pose) = self.aboard().and_then(|ship| ships.pose(ship)) {
            self.player.carry(pose);
        }
        self.follow();
    }

    /// Puts the camera to the walker's eye.
    fn follow(&mut self) {
        let player = &self.player;
        let (eye_m, up) = player.drawn_eye();
        let (up, base) = self.pilot_frame(eye_m).unwrap_or((up, player.base()));
        self.camera.follow(eye_m, up, base);
        self.follow_aim(eye_m);
        let player = &self.player;
        if let Some((from, to)) = self.turning {
            let left = player.glide_left();
            let angle = angle_between(from, to);
            // Straight behind there is no shortest way: over the shoulder, not over the head.
            let direction = if angle > std::f64::consts::PI - 1.0e-3 {
                DQuat::from_axis_angle(DVec3::Y, (1.0 - left) * angle) * from
            } else {
                toward(from, to, 1.0 - left)
            };
            self.camera.face_local(direction);
            if left == 0.0 {
                self.turning = None;
            }
        }
        self.camera.speed_m_s = self.player.speed_m_s();
    }

    /// One fixed step of the walker of `dt_s` under the gravity `g_m_s2`, after the ships have
    /// taken theirs. `ground` is the signed distance to the planet in the body fixed frame.
    pub(crate) fn step_walker(
        &mut self,
        input: MoveInput,
        dt_s: f64,
        g_m_s2: f64,
        ships: &Ships,
        ground: &dyn Fn(DVec3) -> f64,
    ) {
        profiling::scope!("player");
        self.carry(ships);
        self.player.glide(dt_s);
        let heading = self.camera.local_forward();
        let walker = &mut self.player;
        if let Footing::Aboard { ship, .. } = walker.footing()
            && let Some(feet) = ships.inwards(ship, walker.local_feet_m())
        {
            walker.settle(walker.footing(), feet);
        }
        let start = walker.clone();
        walk(walker, input, heading, (dt_s, g_m_s2), ships, ground);
        let out_of = match walker.footing() {
            Footing::Ground => {
                if let Some((ship, pose)) = ships.taking_in(walker.local_feet_m()) {
                    let ship_m_s = ships.velocity_at(ship, walker.local_feet_m());
                    let before = ships.pose_before(ship).unwrap_or(pose);
                    walker.board(ship, before, pose, ship_m_s);
                    self.camera.change_base(before.orientation);
                }
                None
            }
            Footing::Aboard { ship, pose } if ships.is_docked(ship) => {
                let feet = walker.local_feet_m();
                let joints = ships.joints(ship);
                if let Some(joint) = joints.iter().find(|j| j.is_crossed(feet)) {
                    walker.cross(joint.to, joint.pose, &joint.into);
                    self.camera.change_base(joint.before.orientation);
                    self.kept = Some((joint.to, walker.local_feet_m()));
                    None
                } else if ships.deck(ship).is_some_and(|deck| deck.keeps(feet))
                    || joints.iter().any(|j| j.keeps(feet))
                {
                    self.kept = Some((ship, feet));
                    None
                } else if ground(walker.feet().m) < GROUND_NEAR_M {
                    Some((ship, pose))
                } else {
                    // Neither ship has them, and out here there is nothing to stand on: back to the
                    // last place that one had, mostly that of the step before.
                    *walker = start;
                    walker.halt();
                    if let Some((of, last)) = self.kept
                        && of == ship
                        && last != walker.local_feet_m()
                    {
                        walker.settle(walker.footing(), last);
                    }
                    None
                }
            }
            Footing::Aboard { ship, pose } | Footing::Seated { ship, pose, .. } => {
                let seated = matches!(walker.footing(), Footing::Seated { .. });
                // A ship that is taken away leaves whoever was in it where they were.
                let left = |deck: &Deck| !seated && !deck.keeps(walker.local_feet_m());
                ships.deck(ship).is_none_or(left).then_some((ship, pose))
            }
        };
        if let Some((ship, pose)) = out_of {
            let ship_m_s = ships.velocity_at(ship, walker.feet().m);
            // The picture goes on from where the ship was at the start of the step.
            let before = ships.pose_before(ship).unwrap_or(pose);
            self.end_pilot_view();
            self.player.leave(before, ship_m_s);
            self.camera.turn_base(before.orientation);
            self.camera.change_base(DQuat::IDENTITY);
        }
    }
}

/// The walker's step in the frame it is in, up to the border between ship and ground.
pub(super) fn walk(
    walker: &mut Player,
    input: MoveInput,
    heading: DVec3,
    (dt_s, g_m_s2): (f64, f64),
    ships: &Ships,
    ground: &dyn Fn(DVec3) -> f64,
) {
    let (ship, pose, seated) = match walker.footing() {
        Footing::Ground => {
            step_outside(walker, input, heading, (dt_s, g_m_s2), ships, ground);
            return;
        }
        Footing::Aboard { ship, pose } => (ship, pose, false),
        Footing::Seated { ship, pose, .. } => (ship, pose, true),
    };
    let Some(deck) = ships.deck(ship) else { return };
    let feet = walker.local_feet_m();
    let wanted = if seated {
        DVec3::Y
    } else {
        deck.wanted_up(feet, pose.dir_in(radial_up(pose.point_out(feet))))
    };
    let up = turned(walker.local_up(), wanted, UP_TURN_RAD_S * dt_s);
    walker.turn_up(up);
    if seated {
        return;
    }
    let gait = Gait {
        steepest_cos: deck.steepest_cos(feet),
        ..Gait::ABOARD
    };
    let up_at = |_| up;
    let joints = ships.joints(ship);
    // Docked ships are one floor to the walker.
    let floors = |p| {
        let others = joints.iter().map(|j| j.distance_m(p));
        others.fold(deck.distance_m(p), f64::min)
    };
    if deck.indoors(feet) || joints.iter().any(|j| j.holds(feet)) {
        walker.step(input, heading, dt_s, g_m_s2, gait, &up_at, &floors);
    } else {
        let field = |p| floors(p).min(ground(pose.point_out(p)));
        walker.step(input, heading, dt_s, g_m_s2, gait, &up_at, &field);
    }
}

/// The walker's step on the planet. Beside a ship it meets the ship too.
fn step_outside(
    walker: &mut Player,
    input: MoveInput,
    heading: DVec3,
    (dt_s, g_m_s2): (f64, f64),
    ships: &Ships,
    ground: &dyn Fn(DVec3) -> f64,
) {
    let feet = walker.local_feet_m();
    let wanted = radial_up(feet);
    let up = turned(walker.local_up(), wanted, UP_TURN_RAD_S * dt_s);
    walker.turn_up(up);
    let beside = ships.beside(feet);
    if beside.is_none() && up == wanted {
        let field = |p| ground(p);
        walker.step(
            input,
            heading,
            dt_s,
            g_m_s2,
            Gait::GROUND,
            &radial_up,
            &field,
        );
        return;
    }
    let steepest_cos = beside.map_or(GROUND_SLOPE_LIMIT_COS, |(deck, pose)| {
        deck.steepest_cos(pose.point_in(feet))
    });
    let gait = Gait {
        steepest_cos,
        close: beside.is_some(),
        ..Gait::GROUND
    };
    let field = |p| ground(p).min(ships.distance_m(p));
    walker.step(input, heading, dt_s, g_m_s2, gait, &|_| up, &field);
}

#[cfg(test)]
mod tests;
