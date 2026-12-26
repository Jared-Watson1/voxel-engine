//! `--flight-test`: a player made of script, who does with the same keys what a player does, and
//! writes down what came of it (D81).

mod route;

use std::path::PathBuf;

use glam::DVec3;
use vx_engine::ship::model::{Spot, SpotKind};
use vx_engine::ship::physics::ShipId;
use vx_engine::{BenchLine, Ctx, geometry};
use winit::keyboard::KeyCode;

use crate::aboard::Hauler;

/// Seconds a step may take before the run gives up.
const PATIENCE_S: f64 = 40.0;
/// How near a point of a way counts as reached.
const NEAR_M: f64 = 0.3;
/// How far ahead on its way the walker looks.
const AHEAD_M: f64 = 0.7;

/// One thing the player does.
#[derive(Debug, Clone, PartialEq)]
enum Step {
    /// Straight to a point of ship space, over open ground, the ramp or through the door.
    Straight(DVec3),
    /// To the middle of a room, by its name.
    Room(&'static str),
    /// To where a spot is in reach.
    Near(SpotKind),
    /// Looks at a spot until it is the one in view, then presses E.
    Use(SpotKind),
    StandUp,
    Wait(f64),
    /// Until the door is open or shut.
    Door(bool),
    /// A picture under this name.
    Shot(&'static str),
}

/// The walk from the ground through every room into the seat and out again.
fn walk() -> Vec<Step> {
    // In voxels of an eighth of a metre, as the sheet has them: before the ramp, on its foot, on
    // the sill and inside.
    let at = |x: f64, y: f64, z: f64| Step::Straight(DVec3::new(x, y, z) / 8.0);
    let door = SpotKind::Door(0);
    let mut steps = vec![at(63.0, -4.0, 42.0), Step::Shot("ramp"), Step::Use(door)];
    steps.extend([Step::Door(true), Step::Shot("open")]);
    steps.extend([
        at(50.0, -4.0, 42.0),
        at(20.0, 14.0, 42.0),
        at(11.0, 14.0, 42.0),
    ]);
    for room in [
        "crew", "passage", "hold", "engine", "hold", "passage", "crew", "cockpit",
    ] {
        steps.extend([Step::Room(room), Step::Shot(room)]);
    }
    let seat = SpotKind::Seat(0);
    steps.extend([Step::Near(seat), Step::Use(seat), Step::Wait(1.5)]);
    steps.extend([Step::Shot("seat"), Step::StandUp, Step::Wait(0.5)]);
    steps.extend([
        Step::Room("crew"),
        at(11.0, 14.0, 42.0),
        at(20.0, 14.0, 42.0),
    ]);
    steps.extend([
        at(50.0, -4.0, 42.0),
        at(90.0, -4.0, 42.0),
        Step::Shot("out"),
    ]);
    steps
}

/// What came of it.
#[derive(Debug, Clone, Default, PartialEq)]
struct Results {
    boarded: bool,
    seated: bool,
    walked_out: bool,
    rooms: Vec<String>,
    seconds: f64,
    failed: Option<String>,
}

pub struct Script {
    steps: Vec<Step>,
    now: usize,
    /// Seconds in the step.
    spent_s: f64,
    way: Option<Vec<DVec3>>,
    shots: Option<PathBuf>,
    results: Results,
    done: bool,
}

/// Whether the step is over.
type Done = Result<bool, String>;

impl Script {
    /// `shots` is the folder for the pictures of the stages.
    pub fn new(shots: Option<PathBuf>) -> Self {
        Self {
            steps: walk(),
            now: 0,
            spent_s: 0.0,
            way: None,
            shots,
            results: Results::default(),
            done: false,
        }
    }

    /// One frame of the run, once the world has settled.
    pub fn update(&mut self, ctx: &mut Ctx, hauler: &mut Hauler, dt_s: f64) {
        if self.done {
            return;
        }
        let Some(step) = self.steps.get(self.now).cloned() else {
            self.end(ctx);
            return;
        };
        self.results.seconds += dt_s;
        self.spent_s += dt_s;
        let done = match hauler.ship() {
            Some(ship) => self.take(ctx, hauler, ship, &step),
            None => Err("there is no hauler".into()),
        };
        self.look_around(ctx);
        let done = match done {
            Ok(false) if self.spent_s > PATIENCE_S => Err("it takes too long".into()),
            done => done,
        };
        match done {
            Ok(true) => {
                self.now += 1;
                self.spent_s = 0.0;
                self.way = None;
            }
            Ok(false) => {}
            Err(why) => {
                let why = format!("{step:?}: {why}");
                tracing::error!(
                    "the script failed at step {} of {}: {why}",
                    self.now,
                    self.steps.len()
                );
                self.results.failed = Some(why);
                self.end(ctx);
            }
        }
    }

    fn end(&mut self, ctx: &mut Ctx) {
        ctx.view.release_keys();
        self.results.walked_out =
            self.results.boarded && self.results.failed.is_none() && ctx.view.aboard().is_none();
        self.done = true;
        ctx.shell.finished = true;
    }

    fn look_around(&mut self, ctx: &Ctx) {
        self.results.boarded |= ctx.view.aboard().is_some();
        self.results.seated |= ctx.view.seat().is_some();
    }

    fn take(&mut self, ctx: &mut Ctx, hauler: &mut Hauler, ship: ShipId, step: &Step) -> Done {
        match *step {
            Step::Straight(to) => Ok(walk_to(ctx, ship, to, NEAR_M)),
            Step::Room(name) => {
                let model = ctx.ships.model(ship).ok_or("the ship is not ready")?;
                let room = model.rooms.iter().find(|r| r.name == name);
                let room = room.ok_or("no such room")?;
                let middle = 0.5 * (room.min_m + room.max_m);
                let half = 0.5 * (room.max_m - room.min_m).with_y(0.0).length();
                let there = self.follow(ctx, ship, middle, half.min(2.0))?;
                if there {
                    self.results.rooms.push(name.into());
                }
                Ok(there)
            }
            Step::Near(what) => {
                let target = spot(ctx, ship, what)?;
                self.follow(ctx, ship, target, 1.3)
            }
            Step::Use(what) => {
                let target = spot(ctx, ship, what)?;
                let pose = ctx.ships.pose(ship).ok_or("the ship is gone")?;
                ctx.view
                    .face(pose.point_out(target) - ctx.view.camera.position.m);
                if ctx.ships.aim(ctx.view).is_some_and(|aim| aim.what == what) {
                    hauler.use_aimed(ctx);
                    return Ok(true);
                }
                Ok(false)
            }
            Step::StandUp => {
                hauler.use_aimed(ctx);
                Ok(ctx.view.seat().is_none())
            }
            Step::Wait(seconds) => Ok(self.spent_s >= seconds),
            Step::Door(open) => Ok(ctx.ships.door(ship, 0) == f64::from(u8::from(open))),
            Step::Shot(name) => {
                if let Some(dir) = &self.shots {
                    ctx.shell.capture_to = Some(dir.join(format!("{:02}-{name}.png", self.now)));
                }
                Ok(true)
            }
        }
    }

    /// Goes to within `near_m` of a point in the ship by a way that is found once.
    fn follow(&mut self, ctx: &mut Ctx, ship: ShipId, to: DVec3, near_m: f64) -> Done {
        let pose = ctx.ships.pose(ship).ok_or("the ship is gone")?;
        let feet = pose.point_in(ctx.view.player.feet().m) - DVec3::Y * FEET_M;
        let way = match &mut self.way {
            Some(way) => way,
            none => {
                let air = |p: DVec3| ctx.ships.distance_m(pose.point_out(p));
                let way = route::find(feet, to, near_m, feet.y, air).ok_or("there is no way")?;
                none.insert(way)
            }
        };
        let left = way
            .iter()
            .position(|p| p.with_y(feet.y).distance(feet) > AHEAD_M);
        // The points come off in order: the next one that is not near yet.
        way.drain(..left.unwrap_or(way.len() - 1).min(way.len() - 1));
        let last = way.len() == 1;
        let next = way[0];
        Ok(walk_to(ctx, ship, next, NEAR_M) && last)
    }
}

/// The centre of the feet over the floor.
const FEET_M: f64 = 0.4;

fn spot(ctx: &Ctx, ship: ShipId, what: SpotKind) -> Result<DVec3, String> {
    let model = ctx.ships.model(ship).ok_or("the ship is not ready")?;
    // Of several, the one furthest within its reach.
    let pose = ctx.ships.pose(ship).ok_or("the ship is gone")?;
    let eye = pose.point_in(ctx.view.camera.position.m);
    let spots = model.spots.iter().filter(|s| s.what == what);
    let nearest = spots
        .min_by(|a, b| {
            let beyond = |s: &Spot| s.target.centre_m.distance(eye) - s.reach_m;
            beyond(a).total_cmp(&beyond(b))
        })
        .map(|s| s.target.centre_m);
    nearest.ok_or_else(|| "the ship has no such spot".into())
}

/// Holds W towards a point of ship space; `true`, with the key let go, once it is near.
fn walk_to(ctx: &mut Ctx, ship: ShipId, to: DVec3, near_m: f64) -> bool {
    let Some(pose) = ctx.ships.pose(ship) else {
        return false;
    };
    let feet = ctx.view.player.feet().m;
    let up = geometry::radial_up(feet);
    let way = pose.point_out(to) - feet;
    let level = way - up * way.dot(up);
    let there = level.length() <= near_m;
    ctx.view.hold_key(KeyCode::KeyW, !there);
    if !there {
        ctx.view.face(level);
    }
    there
}

impl Script {
    pub fn bench_line(&self) -> BenchLine {
        let r = &self.results;
        let yes = |b: bool| u8::from(b);
        let mut line = BenchLine::new("BENCH-FLIGHT");
        line.push("boarded", yes(r.boarded))
            .push("rooms", r.rooms.len())
            .push("seated", yes(r.seated))
            .push("walked_out", yes(r.walked_out))
            .push("seconds", vx_engine::fixed(r.seconds, 1))
            .push(
                "failed",
                format!("\"{}\"", r.failed.as_deref().unwrap_or("")),
            );
        line
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_walk_goes_through_every_room_of_the_hauler_and_out() {
        let assets = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets");
        let model = vx_engine::ship::load(&crate::ships::hauler_path(&assets)).unwrap();
        let steps = walk();
        for room in &model.rooms {
            let goes = |s: &Step| matches!(s, Step::Room(name) if *name == room.name);
            assert!(steps.iter().any(goes), "{}", room.name);
        }
        for step in &steps {
            if let Step::Use(what) | Step::Near(what) = step {
                assert!(model.spots.iter().any(|s| s.what == *what));
            }
        }
        assert!(matches!(steps.last(), Some(Step::Shot("out"))));
    }
}
