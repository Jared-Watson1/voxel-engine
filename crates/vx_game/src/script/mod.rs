//! `--flight-test`: a player made of script, who does with the same keys what a player does, and
//! writes down what came of it (D81).

mod goals;
mod measure;
mod route;

use std::path::PathBuf;

use glam::DVec3;
use vx_engine::ship::model::SpotKind;
use vx_engine::ship::physics::{FlightMode, ShipId};
use vx_engine::{BenchLine, Ctx, geometry};
use winit::keyboard::KeyCode;

use crate::aboard::Hauler;
use crate::pilot::Seen;
use goals::{Found, Goal, Search};
use measure::{Log, RESTS_M_S, Results, Still};

/// How hard the script brakes before a stop, well under what the hauler can.
const BRAKE_M_S2: f64 = 2.0;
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
    /// A key of the pilot's.
    Press(KeyCode),
    /// Until the engines run and the ship knows where it is.
    Running,
    /// Until the engines have run down.
    RunDown,
    /// Up to this height of the soles.
    Climb(f64),
    /// Past a place, or to a stop over it.
    Fly(Goal, bool),
    /// Holds C down to the ground or the water, and waits until the ship lies still.
    Land,
    /// Stands still and measures what moves all the same.
    Still(f64),
    /// The ship stands, engines off, and must not creep.
    Creep(f64),
    /// The door was asked to open and has to be shut still.
    Refused,
}

const DOOR: SpotKind = SpotKind::Door(0);
const SEAT: SpotKind = SpotKind::Seat(0);

/// In voxels of an eighth of a metre, as the sheet has them.
fn at(x: f64, y: f64, z: f64) -> Step {
    Step::Straight(DVec3::new(x, y, z) / 8.0)
}

/// From before the ramp over its foot and the sill to inside, or the way back.
fn go_in() -> [Step; 3] {
    [
        at(50.0, -4.0, 42.0),
        at(20.0, 14.0, 42.0),
        at(11.0, 14.0, 42.0),
    ]
}

fn sit() -> [Step; 3] {
    [Step::Near(SEAT), Step::Use(SEAT), Step::Wait(1.5)]
}

fn go_out(to_x: f64) -> [Step; 7] {
    let [foot, sill, inside] = go_in();
    let (near, open) = (Step::Near(DOOR), Step::Use(DOOR));
    [
        near,
        open,
        Step::Door(true),
        inside,
        sill,
        foot,
        at(to_x, -4.0, 42.0),
    ]
}

/// The whole flight: aboard and through the rooms, a loop, a walk aboard in the air, a landing on
/// a slope with a walk outside, and one on the water.
fn flight() -> Vec<Step> {
    use Step::{Climb, Creep, Door, Fly, Land, Press, Refused, Room, RunDown, Running};
    use Step::{Shot, StandUp, Still, Use, Wait};
    let mut steps = vec![at(63.0, -4.0, 42.0), Shot("ramp"), Use(DOOR)];
    steps.extend([Door(true), Shot("open")]);
    steps.extend(go_in());
    for room in ["crew", "passage", "hold", "engine", "crew", "cockpit"] {
        steps.extend([Room(room), Shot(room)]);
    }
    steps.extend(sit());
    steps.extend([Shot("seat"), Press(KeyCode::KeyR), Running, Shot("running")]);
    steps.extend([Climb(30.0), Shot("up"), Climb(230.0), Shot("high")]);
    steps.extend([1, 2, 3, 4].map(|n| Fly(Goal::Corner(n), false)));
    // Up from the seat at full speed: the ship brakes under the standing pilot.
    steps.extend([Shot("cruise"), StandUp, Still(8.0), Shot("standing")]);
    steps.extend([Room("engine"), Still(3.0), Shot("engine-in-flight")]);
    steps.extend(sit());
    steps.extend([Fly(Goal::Slope, true), Land, Shot("slope")]);
    steps.extend([
        Press(KeyCode::KeyR),
        RunDown,
        Creep(8.0),
        StandUp,
        Wait(0.5),
    ]);
    // 20 m from the foot of the ramp and back.
    steps.extend(go_out(210.0));
    steps.push(Shot("outside"));
    steps.extend(go_in());
    steps.extend(sit());
    steps.extend([Press(KeyCode::KeyR), Running, Climb(60.0)]);
    steps.extend([Fly(Goal::Water, true), Land, Shot("water")]);
    steps.extend([Press(KeyCode::KeyR), RunDown, StandUp, Wait(0.5)]);
    steps.extend([
        Step::Near(DOOR),
        Use(DOOR),
        Wait(1.5),
        Refused,
        Shot("afloat"),
    ]);
    steps
}

pub struct Script {
    steps: Vec<Step>,
    now: usize,
    /// Seconds in the step, and in a state that has to last.
    spent_s: f64,
    lasted_s: f64,
    way: Option<Vec<DVec3>>,
    /// Where the hauler stood first.
    home: Option<DVec3>,
    search: Search,
    goal: Option<DVec3>,
    still: Option<Still>,
    /// Where the ship stood at the start of the step.
    stood: Option<DVec3>,
    shots: Option<PathBuf>,
    log: Option<Log>,
    results: Results,
    done: bool,
}

/// Whether the step is over.
type Done = Result<bool, String>;

/// Seconds that a step may take before the run gives up.
fn patience_s(step: &Step) -> f64 {
    match step {
        Step::Fly(..) => 240.0,
        Step::Land => 120.0,
        _ => 40.0,
    }
}

impl Script {
    /// `shots` is the folder for the pictures of the stages, `log` the file for the path.
    pub fn new(shots: Option<PathBuf>, log: Option<PathBuf>) -> Self {
        Self {
            steps: flight(),
            now: 0,
            spent_s: 0.0,
            lasted_s: 0.0,
            way: None,
            home: None,
            search: Search::default(),
            goal: None,
            still: None,
            stood: None,
            shots,
            log: log.map(Log::new),
            results: Results::default(),
            done: false,
        }
    }

    pub fn bench_line(&self) -> BenchLine {
        self.results.bench_line()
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
        let done = match (hauler.ship(), hauler.seen()) {
            (Some(ship), Some(seen)) => {
                self.look(ctx, ship, &seen, &step, dt_s);
                self.take(ctx, hauler, ship, &seen, &step, dt_s)
            }
            _ => Err("there is no hauler".into()),
        };
        let done = match done {
            Ok(false) if self.spent_s > patience_s(&step) => Err("it takes too long".into()),
            done => done,
        };
        match done {
            Ok(true) => {
                tracing::info!("script: {step:?} after {:.1} s", self.spent_s);
                self.now += 1;
                self.spent_s = 0.0;
                self.lasted_s = 0.0;
                self.way = None;
                self.goal = None;
                self.search = Search::default();
                self.still = None;
                self.stood = None;
            }
            Ok(false) => {}
            Err(why) => {
                let why = format!("{step:?}: {why}");
                let of = self.steps.len();
                tracing::error!("the script failed at step {} of {of}: {why}", self.now);
                ctx.shell.failed = true;
                self.results.failed = Some(why.replace('"', "'"));
                if let Some(dir) = &self.shots {
                    ctx.shell.capture_to = Some(dir.join("failed.png"));
                }
                self.end(ctx);
            }
        }
    }

    fn end(&mut self, ctx: &mut Ctx) {
        ctx.view.release_keys();
        self.done = true;
        ctx.shell.finished = true;
    }

    /// Writes down what this frame shows.
    fn look(&mut self, ctx: &Ctx, ship: ShipId, seen: &Seen, step: &Step, dt_s: f64) {
        let (Some(state), Some(model)) = (ctx.ships.state(ship), ctx.ships.model(ship)) else {
            return;
        };
        self.home.get_or_insert(state.pose.position_m);
        let hard_m_s = model.physics.handling.hard_landing_m_s;
        self.results.look(ctx, state, seen, hard_m_s);
        let indoors = matches!(step, Step::Room(_) | Step::Near(_) | Step::Still(_));
        if indoors && ctx.view.aboard().is_some() && !ctx.view.player.grounded {
            self.results.floor_misses += 1;
        }
        if let Some(log) = &mut self.log {
            log.look(
                self.results.seconds,
                dt_s,
                state,
                seen,
                &format!("{step:?}"),
            );
        }
    }

    /// Whether `now` has held for `for_s` without a break.
    fn lasts(&mut self, now: bool, for_s: f64, dt_s: f64) -> bool {
        self.lasted_s = if now { self.lasted_s + dt_s } else { 0.0 };
        self.lasted_s >= for_s
    }

    fn take(
        &mut self,
        ctx: &mut Ctx,
        hauler: &mut Hauler,
        ship: ShipId,
        seen: &Seen,
        step: &Step,
        dt_s: f64,
    ) -> Done {
        match *step {
            Step::Straight(to) => {
                let there = walk_to(ctx, ship, to, NEAR_M);
                self.results.walked_out |= there && ctx.view.aboard().is_none() && to.x > 25.0;
                Ok(there)
            }
            Step::Room(name) => {
                let model = ctx.ships.model(ship).ok_or("the ship is not ready")?;
                let room = model.rooms.iter().find(|r| r.name == name);
                let room = room.ok_or("no such room")?;
                let middle = 0.5 * (room.min_m + room.max_m);
                let half = 0.5 * (room.max_m - room.min_m).with_y(0.0).length();
                let there = self.follow(ctx, ship, middle, half.min(2.0))?;
                self.results.rooms += u32::from(there);
                Ok(there)
            }
            Step::Near(what) => {
                let target = spot(ctx, ship, what)?;
                self.follow(ctx, ship, target, 1.3)
            }
            Step::Use(what) => {
                let model = ctx.ships.model(ship).ok_or("the ship is not ready")?;
                let pose = ctx.ships.pose(ship).ok_or("the ship is gone")?;
                let spots = model.spots.iter().filter(|s| s.what == what);
                // A door has several, of which one is in reach and sight.
                for target in spots.map(|s| s.target.centre_m) {
                    ctx.view
                        .face(pose.point_out(target) - ctx.view.camera.position.m);
                    if ctx.ships.aim(ctx.view).is_some_and(|aim| aim.what == what) {
                        hauler.use_aimed(ctx);
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Step::StandUp => {
                if ctx.view.seat().is_some() {
                    // Away from the switches, which E would use.
                    ctx.view.stand_up(ctx.ships);
                }
                Ok(true)
            }
            Step::Wait(seconds) => Ok(self.spent_s >= seconds),
            Step::Door(open) => Ok(ctx.ships.door(ship, 0) == f64::from(u8::from(open))),
            Step::Shot(name) => {
                if let Some(dir) = &self.shots {
                    ctx.shell.capture_to = Some(dir.join(format!("{:02}-{name}.png", self.now)));
                }
                Ok(true)
            }
            Step::Press(key) => match hauler.press(ctx, key) {
                true => Ok(true),
                false => Err("the key does nothing".into()),
            },
            Step::Running => Ok(seen.mode != FlightMode::Off && self.spent_s > 1.0),
            Step::RunDown => Ok(seen.mode == FlightMode::Off && seen.thrust < 0.01),
            Step::Climb(height_m) => {
                let there = seen.height_m >= height_m;
                ctx.view.hold_key(KeyCode::Space, !there);
                Ok(there)
            }
            Step::Fly(goal, stop) => self.fly(ctx, ship, seen, goal, stop, dt_s),
            Step::Land => {
                let down = seen.on_ground || seen.afloat;
                ctx.view.hold_key(KeyCode::KeyC, !down);
                let rests = down && seen.speed_m_s < RESTS_M_S;
                let there = self.lasts(rests, 1.0, dt_s);
                if there {
                    self.results.rests += 1;
                    self.results.afloat |= seen.afloat;
                    if !seen.afloat {
                        self.results.slope_deg = seen.tilt_rad.to_degrees();
                    }
                }
                Ok(there)
            }
            Step::Still(seconds) => {
                // The eye glides up from the seat for 0.6 s.
                if self.spent_s < 1.0 {
                    return Ok(false);
                }
                match &mut self.still {
                    Some(still) => still.look(ctx, ship, &mut self.results),
                    none => *none = Still::begin(ctx, ship),
                }
                Ok(self.spent_s >= seconds)
            }
            Step::Creep(seconds) => {
                let state = ctx.ships.state(ship).ok_or("the ship is gone")?;
                let place = state.pose.position_m;
                let crept = self.stood.get_or_insert(place).distance(place);
                self.results.creep_m = self.results.creep_m.max(crept);
                Ok(self.spent_s >= seconds)
            }
            Step::Refused => {
                self.results.door_refused = ctx.ships.door(ship, 0) == 0.0;
                match self.results.door_refused {
                    true => Ok(true),
                    false => Err("the door opened on the water".into()),
                }
            }
        }
    }

    /// Turns to the goal with A and D and flies there with W, to a stop over it or past it.
    fn fly(
        &mut self,
        ctx: &mut Ctx,
        ship: ShipId,
        seen: &Seen,
        goal: Goal,
        stop: bool,
        dt_s: f64,
    ) -> Done {
        let Some(to) = self.goal else {
            let scene = ctx.scene.as_deref().ok_or("there is no world")?;
            let home = self.home.ok_or("the start is not known")?;
            match self.search.look(goal, home, scene.sampler()) {
                Found::NotYet => {}
                Found::Nothing => return Err("no such place around".into()),
                Found::At(place) => self.goal = Some(place),
            }
            return Ok(false);
        };
        let state = ctx.ships.state(ship).ok_or("the ship is gone")?;
        let from = state.pose.point_out(state.centre_of_mass_m);
        let up = geometry::radial_up(from);
        let away = to - from;
        let away_m = (away - up * away.dot(up)).length();
        let nose = geometry::heading_deg(from, state.pose.dir_out(DVec3::NEG_Z));
        let turn = geometry::turn_deg(nose, geometry::bearing_deg(from, to));
        let over = away_m < if stop { 10.0 } else { 100.0 };
        let steer = !over;
        ctx.view.hold_key(KeyCode::KeyA, steer && turn < -4.0);
        ctx.view.hold_key(KeyCode::KeyD, steer && turn > 4.0);
        // The computer holds the speed when both keys are let go, so S brakes: before a stop as
        // hard as the way left asks for, and in a turn because slower it is tighter.
        let nose = state.pose.dir_out(DVec3::NEG_Z);
        let speed = state.velocity_m_s.dot(nose);
        // Near the place it stops, turns and goes on: a curve would lead round it for ever.
        let turns_first = away_m < 200.0 && turn.abs() > 15.0;
        let mut wanted = if stop && (over || turns_first) {
            0.0
        } else if turn.abs() > 40.0 {
            20.0
        } else {
            f64::INFINITY
        };
        if stop {
            wanted = wanted.min((2.0 * BRAKE_M_S2 * away_m).sqrt());
        }
        ctx.view.hold_key(KeyCode::KeyW, speed < wanted - 1.0);
        ctx.view.hold_key(KeyCode::KeyS, speed > wanted + 0.5);
        let there = if stop {
            self.lasts(over && seen.speed_m_s < 0.5, 1.0, dt_s)
        } else {
            over
        };
        Ok(there)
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
    // Of several, the one next to the player.
    let pose = ctx.ships.pose(ship).ok_or("the ship is gone")?;
    let eye = pose.point_in(ctx.view.camera.position.m);
    let spots = model.spots.iter().filter(|s| s.what == what);
    let nearest = spots
        .map(|s| s.target.centre_m)
        .min_by(|a, b| a.distance(eye).total_cmp(&b.distance(eye)));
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_flight_goes_through_every_room_of_the_hauler() {
        let assets = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets");
        let model = vx_engine::ship::load(&crate::ships::hauler_path(&assets)).unwrap();
        let steps = flight();
        for room in &model.rooms {
            let goes = |s: &Step| matches!(s, Step::Room(name) if *name == room.name);
            assert!(steps.iter().any(goes), "{}", room.name);
        }
        for step in &steps {
            if let Step::Use(what) | Step::Near(what) = step {
                assert!(model.spots.iter().any(|s| s.what == *what));
            }
        }
        assert!(matches!(steps.last(), Some(Step::Shot(_))));
    }
}
