//! `--flight-test` and `--orbit-test`: a player made of script, who does with the same keys what a
//! player does, and writes down what came of it (D81).

mod goals;
mod helm;
mod measure;
mod route;
#[cfg(test)]
mod tests;
mod trips;

use std::path::PathBuf;

use glam::{DVec2, DVec3};
use vx_core::Pose;
use vx_engine::ship::CourseOver;
use vx_engine::ship::model::{Room, SpotKind};
use vx_engine::ship::physics::{FlightMode, ShipId};
use vx_engine::{BenchLine, Ctx, geometry};
use winit::keyboard::KeyCode;

use crate::aboard::Hauler;
use crate::courses::Destination;
use crate::pilot::Seen;
use goals::{Found, Goal, Search};
use helm::Helm;
use measure::{Log, Results, Still};

/// The most that somebody who stands still may move in ship space.
const DRIFT_M: f64 = 1.0e-3;
/// The most that the ship may lean after a trip to orbit.
const LEAN_DEG: f64 = 10.0;
/// How near a point of a way counts as reached.
const NEAR_M: f64 = 0.3;
/// The same through the doors between two docked ships.
const NEAR_THE_HATCH_M: f64 = 0.15;
/// For how long a way is looked for before a step fails.
const LOOKS_S: f64 = 5.0;
/// For how long the map is looked at before its picture.
const MAP_S: f64 = 1.0;
/// How far ahead on its way the walker looks.
const AHEAD_M: f64 = 0.7;

/// Which script runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trip {
    /// A loop over the valley with two landings.
    Valley,
    Orbit(Stage),
}

/// A part of the trip to orbit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Stage {
    /// All of it, by the keys of the courses: to orbit, to the main ship and home.
    #[default]
    All,
    /// To orbit and back by the pilot's keys alone.
    Hand,
    /// The same by the keys of the courses.
    Courses,
    /// By those keys from the valley to the main ship without a stop in orbit, and home.
    Direct,
    /// A flight that steers by the view, and home by the key 3 (D109).
    View,
}

impl Stage {
    fn name(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Hand => "hand",
            Self::Courses => "courses",
            Self::Direct => "direct",
            Self::View => "view",
        }
    }

    /// How far from the start the trip may land.
    fn home_within_m(self) -> f64 {
        match self {
            Self::Hand => 5000.0,
            Self::All | Self::Courses | Self::Direct | Self::View => 10.0,
        }
    }

    /// How far the bow may point from where it did at the start.
    fn nose_within_deg(self) -> f64 {
        match self {
            Self::Hand => 180.0,
            Self::All | Self::Courses | Self::Direct | Self::View => 5.0,
        }
    }

    /// The courses that have to arrive, in their order.
    fn courses(self) -> &'static [Destination] {
        match self {
            Self::Hand => &[],
            Self::View => &[Destination::Valley],
            Self::All => &Destination::ALL,
            Self::Courses => &[Destination::Orbit, Destination::Valley],
            Self::Direct => &[Destination::MainShip, Destination::Valley],
        }
    }
}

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
    /// Holds up the map, until it shows, or puts it away.
    Map(bool),
    /// A key of the pilot's.
    Press(KeyCode),
    /// Takes the ship back from the course that it is on.
    TakeBack(KeyCode),
    /// Until the engines run and the ship knows where it is.
    Running,
    /// Until the engines have run down.
    RunDown,
    /// Up to this height of the soles.
    Climb(f64),
    /// Holds Space until an orbit is possible.
    Rise,
    /// Holds W until the ship is in orbit.
    Orbit,
    /// On the way to the main ship: until it is this near, metres.
    Close(f64),
    /// Until this share of the course that the ship is on is done.
    Share(f64),
    /// On foot to a point of the main ship's space, on either side of its hatch.
    Over(DVec3),
    /// Turns the view along a direction in the main ship's space.
    Look(DVec3),
    /// Until the ship has arrived by itself.
    Arrive(Destination),
    /// The ship is still in its orbit.
    InOrbit,
    /// Holds C down to this height of the soles.
    Sink(f64),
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
    /// From here on the view steers, as for a player.
    Steer,
    /// Moves the mouse by pixels to the right and down, evenly over seconds.
    Mouse(DVec2, f64),
    /// Holds these keys, and no others, from here on.
    Keys(&'static [KeyCode]),
    /// Until the heading of the bow is within so many degrees of that of the view.
    Faces(f64),
}

pub struct Script {
    trip: Trip,
    steps: Vec<Step>,
    now: usize,
    /// Seconds in the step.
    spent_s: f64,
    helm: Helm,
    way: Option<Vec<DVec3>>,
    /// Where the hauler stood first.
    home: Option<Pose>,
    search: Search,
    goal: Option<DVec3>,
    still: Option<Still>,
    /// Where the ship stood at the start of the step.
    stood: Option<DVec3>,
    shots: Option<PathBuf>,
    log: Option<Log>,
    /// `--chase`: in the seat the ship is seen from behind.
    from_behind: bool,
    results: Results,
    done: bool,
}

/// Whether the step is over.
type Done = Result<bool, String>;

/// Seconds that a step may take before the run gives up.
fn patience_s(step: &Step) -> f64 {
    match step {
        Step::Fly(Goal::Home, _) | Step::Arrive(_) | Step::Close(_) | Step::Share(_) => 600.0,
        Step::Fly(..) | Step::Orbit | Step::Sink(_) => 240.0,
        Step::Land | Step::Rise => 120.0,
        Step::Climb(height_m) if *height_m > 1000.0 => 120.0,
        _ => 40.0,
    }
}

/// Whether the ship has to stay in its orbit all through the step `now`: after it got there, up to
/// and with `InOrbit`.
fn in_orbit_at(steps: &[Step], now: usize) -> bool {
    let (before, rest) = steps.split_at(now.min(steps.len()));
    let got_there = [Step::Orbit, Step::Arrive(Destination::Orbit)];
    before.iter().any(|s| got_there.contains(s)) && rest.contains(&Step::InOrbit)
}

impl Script {
    /// `shots` is the folder for the pictures of the stages, `log` the file for the path.
    pub fn new(trip: Trip, shots: Option<PathBuf>, log: Option<PathBuf>) -> Self {
        Self {
            trip,
            steps: match trip {
                Trip::Valley => trips::flight(),
                Trip::Orbit(Stage::All) => trips::whole_trip(),
                Trip::Orbit(Stage::Hand) => trips::orbit_by_hand(),
                Trip::Orbit(Stage::Courses) => trips::orbit_by_courses(),
                Trip::Orbit(Stage::Direct) => trips::straight_to_the_main_ship(),
                Trip::Orbit(Stage::View) => trips::by_the_view(),
            },
            now: 0,
            spent_s: 0.0,
            helm: Helm::default(),
            way: None,
            home: None,
            search: Search::default(),
            goal: None,
            still: None,
            stood: None,
            shots,
            log: log.map(Log::new),
            from_behind: false,
            results: Results::default(),
            done: false,
        }
    }

    /// Sees the ship from behind whenever the player is in its seat.
    pub fn seen_from_behind(mut self, on: bool) -> Self {
        self.from_behind = on;
        self
    }

    pub fn bench_line(&self) -> BenchLine {
        match self.trip {
            Trip::Valley => self.results.bench_line(),
            Trip::Orbit(stage) => self.results.trip_line(stage.name()),
        }
    }

    /// One frame of the run, once the world has settled.
    pub fn update(&mut self, ctx: &mut Ctx, hauler: &mut Hauler, dt_s: f64) {
        if self.done {
            return;
        }
        let Some(step) = self.steps.get(self.now).cloned() else {
            if let Some(missed) = self.missed() {
                tracing::error!("the script missed its goal: {missed}");
                ctx.shell.failed = true;
                self.results.failed = Some(missed);
            }
            self.end(ctx);
            return;
        };
        if self.from_behind && ctx.view.seat().is_some() && !ctx.view.is_chasing() {
            ctx.view.toggle_chase();
        }
        self.results.seconds += dt_s;
        self.results.frame_max_s = self.results.frame_max_s.max(dt_s);
        self.spent_s += dt_s;
        let done = match (hauler.ship(), hauler.seen()) {
            (Some(ship), Some(seen)) => {
                self.look(ctx, ship, &seen, &step, dt_s);
                match self.look_at_course(ctx, hauler, ship, dt_s) {
                    Ok(()) => self.take(ctx, hauler, ship, &seen, &step, dt_s),
                    Err(why) => Err(why),
                }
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
                self.helm = Helm::default();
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

    /// A fixed step, after that of the ships.
    pub fn fixed_update(&mut self, ctx: &Ctx, hauler: &Hauler) {
        // Not before the run has begun.
        if self.done || self.home.is_none() {
            return;
        }
        if let Some(state) = hauler.ship().and_then(|ship| ctx.ships.state(ship)) {
            self.results.touch(state);
        }
    }

    /// What a trip to orbit that went through to its end did not do well enough.
    fn missed(&self) -> Option<String> {
        let r = &self.results;
        let Trip::Orbit(stage) = self.trip else {
            return None;
        };
        let checks = [
            (r.hard_landings > 0, "a hard landing".into()),
            (r.hull_on_ground, "the hull on the ground".into()),
            (r.afloat, "down on the water".into()),
            (
                r.slope_deg > LEAN_DEG,
                format!("a lean of {:.1} degrees", r.slope_deg),
            ),
            (
                r.landed_off_m > stage.home_within_m(),
                format!("landed {:.0} m off", r.landed_off_m),
            ),
            (
                r.nose_off_deg > stage.nose_within_deg(),
                format!("the bow {:.1} degrees off", r.nose_off_deg),
            ),
            (
                r.orbit_misses > 0,
                format!("{} frames out of the orbit", r.orbit_misses),
            ),
            (
                r.floor_misses > 0,
                format!("{} frames without a floor", r.floor_misses),
            ),
            (
                r.drift_max_m > DRIFT_M,
                format!("a drift of {:.3} mm", r.drift_max_m * 1.0e3),
            ),
            (
                r.progress_falls > 0,
                format!("the share done fell {} times", r.progress_falls),
            ),
        ];
        let checks = checks.into_iter();
        let by_orbit = stage.courses().contains(&Destination::Orbit);
        let missed: Vec<String> = checks
            .filter_map(|(is_missed, what)| is_missed.then_some(what))
            .chain(r.missed_courses(stage.courses()))
            .chain(r.late_courses())
            .chain(by_orbit.then(|| r.late_to_orbit()).flatten())
            .chain(
                (stage == Stage::All)
                    .then(|| r.missed_visit())
                    .into_iter()
                    .flatten(),
            )
            .collect();
        (!missed.is_empty()).then(|| missed.join(", "))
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
        self.home.get_or_insert(state.pose);
        let hard_m_s = model.physics.handling.hard_landing_m_s;
        self.results.look(ctx, state, seen, hard_m_s);
        // Whether the ship leans more once its engines run down.
        let settles = matches!(step, Step::RunDown | Step::Creep(_));
        if settles && !seen.afloat && self.trip != Trip::Valley {
            let lean_deg = seen.tilt_rad.to_degrees();
            self.results.slope_deg = self.results.slope_deg.max(lean_deg);
        }
        if in_orbit_at(&self.steps, self.now) && seen.mode != FlightMode::Orbit {
            self.results.orbit_misses += 1;
        }
        let indoors = matches!(
            step,
            Step::Room(_) | Step::Near(_) | Step::Still(_) | Step::Over(_)
        );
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

    /// Writes down the course that the ship is on; an error once one ends without having arrived.
    fn look_at_course(
        &mut self,
        ctx: &Ctx,
        hauler: &Hauler,
        ship: ShipId,
        dt_s: f64,
    ) -> Result<(), String> {
        let Some(state) = ctx.ships.state(ship) else {
            return Ok(());
        };
        let globe = ctx.ships.globe();
        (self.results).look_at_course(hauler.heading_for(), hauler.ended(), state, globe, dt_s)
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
            Step::Map(held) => {
                ctx.hologram.hold(held);
                // It opens and turns to its places.
                Ok(!held || (ctx.hologram.picture().is_some() && self.spent_s >= MAP_S))
            }
            Step::Press(key) => {
                if key == KeyCode::Digit3 && seen.mode == FlightMode::Docked {
                    let model = ctx.ships.model(ship).ok_or("the ship is not ready")?;
                    let short_kg = model.physics.tank.capacity_kg - seen.fuel_kg;
                    self.results.short_kg = Some(short_kg);
                }
                match hauler.press(ctx, key) {
                    true if Destination::of(key)
                        .is_some_and(|to| hauler.heading_for() != Some(to)) =>
                    {
                        Err(format!("no course: {}", hauler.note().unwrap_or("")))
                    }
                    true => Ok(true),
                    false => Err("the key does nothing".into()),
                }
            }
            Step::TakeBack(key) => {
                if hauler.heading_for().is_none() {
                    return Err("no course to take the ship from".into());
                }
                self.results.gives_back = true;
                hauler.press(ctx, key);
                Ok(true)
            }
            Step::Close(near_m) => {
                if hauler.heading_for() != Some(Destination::MainShip) {
                    return Err("the ship is not on its way to the main ship".into());
                }
                let to = hauler.main_ship_ahead_m(ctx).ok_or("no main ship")?;
                Ok(to.distance(ctx.view.camera.position.m) < near_m)
            }
            Step::Share(share) => {
                let state = ctx.ships.state(ship).ok_or("the ship is not ready")?;
                let progress = state.course.ok_or("the ship is on no course")?;
                Ok(progress.done >= share)
            }
            Step::Over(to) => {
                let main = hauler.main_ship().ok_or("no main ship")?;
                let there = walk_to(ctx, main, to, NEAR_THE_HATCH_M);
                if there {
                    self.results.at_the_hatch(ctx.view.aboard(), ship, main);
                }
                Ok(there)
            }
            Step::Look(way) => {
                let main = hauler.main_ship().and_then(|id| ctx.ships.pose(id));
                ctx.view.face(main.ok_or("no main ship")?.dir_out(way));
                Ok(true)
            }
            Step::Arrive(to) => match (hauler.heading_for(), hauler.ended()) {
                (Some(on_way), _) if on_way == to => Ok(false),
                (None, Some((ended, CourseOver::Arrived))) if ended == to => {
                    if to == Destination::Valley {
                        self.landed(ctx, ship, seen);
                    }
                    Ok(true)
                }
                other => Err(format!("the ship is not on its way there: {other:?}")),
            },
            Step::Running => Ok(seen.mode != FlightMode::Off && self.spent_s > 1.0),
            Step::RunDown => Ok(seen.mode == FlightMode::Off && seen.thrust < 0.01),
            Step::Climb(_) | Step::Rise | Step::Orbit | Step::Sink(_) | Step::Land => {
                let there = self.steer(ctx, ship, seen, step, None, dt_s)?;
                if there && *step == Step::Land {
                    self.landed(ctx, ship, seen);
                }
                Ok(there)
            }
            Step::InOrbit => match seen.mode {
                FlightMode::Orbit => Ok(true),
                _ => Err("the ship has left its orbit".into()),
            },
            Step::Fly(goal, _) => {
                let to = match self.goal {
                    Some(to) => to,
                    None => return self.look_for(ctx, goal),
                };
                self.steer(ctx, ship, seen, step, Some(to), dt_s)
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
            Step::Steer => {
                hauler.view_steers_a_script();
                Ok(true)
            }
            Step::Mouse(px, seconds) => {
                let share = (dt_s.min(seconds - (self.spent_s - dt_s)) / seconds).max(0.0);
                ctx.view.look(px.x * share, px.y * share);
                Ok(self.spent_s >= seconds)
            }
            Step::Keys(keys) => {
                ctx.view.release_keys();
                for key in keys {
                    ctx.view.hold_key(*key, true);
                }
                Ok(true)
            }
            Step::Faces(within_deg) => {
                let aim = ctx.view.aim_dir().ok_or("the view does not steer")?;
                let pose = ctx.ships.pose(ship).ok_or("the ship is gone")?;
                // Its pitch goes with the speed.
                let up = geometry::radial_up(pose.position_m);
                let level = |v: DVec3| v - up * v.dot(up);
                let off = level(pose.dir_out(DVec3::NEG_Z)).angle_between(level(aim));
                Ok(off.to_degrees() < within_deg)
            }
            Step::Refused => {
                self.results.door_refused = ctx.ships.door(ship, 0) == 0.0;
                match self.results.door_refused {
                    true => Ok(true),
                    false => Err("the door opened".into()),
                }
            }
        }
    }

    /// Finds the place of a goal, over several frames.
    fn look_for(&mut self, ctx: &Ctx, goal: Goal) -> Done {
        let scene = ctx.scene.as_deref().ok_or("there is no world")?;
        let home = self.home.ok_or("the start is not known")?;
        match self.search.look(goal, home.position_m, scene.sampler()) {
            Found::NotYet => {}
            Found::Nothing => return Err("no such place around".into()),
            Found::At(place) => self.goal = Some(place),
        }
        Ok(false)
    }

    /// Holds the pilot's keys for a step.
    fn steer(
        &mut self,
        ctx: &mut Ctx,
        ship: ShipId,
        seen: &Seen,
        step: &Step,
        to: Option<DVec3>,
        dt_s: f64,
    ) -> Done {
        let state = ctx.ships.state(ship).ok_or("the ship is gone")?;
        let stick = self.helm.take(step, state, seen, to, dt_s);
        for (key, held) in stick.keys {
            ctx.view.hold_key(key, held);
        }
        Ok(stick.there)
    }

    /// Writes down a landing.
    fn landed(&mut self, ctx: &Ctx, ship: ShipId, seen: &Seen) {
        self.results.rests += 1;
        self.results.afloat |= seen.afloat;
        if !seen.afloat {
            self.results.slope_deg = seen.tilt_rad.to_degrees();
        }
        if let (Some(home), Some(state)) = (self.home, ctx.ships.state(ship)) {
            self.results.landed_off_m = home.position_m.distance(state.pose.position_m);
            self.results.nose_off_deg = nose_off_deg(&home, &state.pose);
        }
    }

    /// Goes to within `near_m` of a point in the ship by a way that is found once.
    fn follow(&mut self, ctx: &mut Ctx, ship: ShipId, to: DVec3, near_m: f64) -> Done {
        let pose = ctx.ships.pose(ship).ok_or("the ship is gone")?;
        let feet = pose.point_in(ctx.view.player.feet().m) - DVec3::Y * FEET_M;
        let way = match &mut self.way {
            Some(way) => way,
            none => {
                let grounded = ctx.view.player.grounded;
                // In ship space: the picture shows a fast ship metres from where it is.
                let air = |p| ctx.ships.distance_aboard_m(ship, p).unwrap_or(0.0);
                let find = || route::find(feet, to, near_m, feet.y, air);
                match grounded.then(find).flatten() {
                    Some(way) => none.insert(way),
                    None if self.spent_s < LOOKS_S => return Ok(false),
                    None => {
                        let rooms = ctx.ships.model(ship).map_or(&[][..], |m| &m.rooms);
                        return Err(no_way(feet, grounded, rooms));
                    }
                }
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

/// The turn between two bows along the ground.
fn nose_off_deg(home: &Pose, now: &Pose) -> f64 {
    let heading = |pose: &Pose| geometry::heading_deg(now.position_m, pose.dir_out(DVec3::NEG_Z));
    geometry::turn_deg(heading(home), heading(now)).abs()
}

/// Why the walker does not get on: `feet_m` is where it stands in ship space.
fn no_way(feet_m: DVec3, grounded: bool, rooms: &[Room]) -> String {
    let inside = |r: &&Room| feet_m.cmpge(r.min_m).all() && feet_m.cmple(r.max_m).all();
    let room = rooms.iter().find(inside).map_or("no room", |r| &r.name);
    let stands = if grounded { "on" } else { "off" };
    format!("there is no way from {feet_m:.3} in ship space, {stands} the ground, in {room}")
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

/// The way along the floor: on a deck the one of its ship, which may stand on its head in the air.
fn level_way(feet: DVec3, to: DVec3, deck: Option<Pose>) -> DVec3 {
    let up = deck.map_or_else(|| geometry::radial_up(feet), |ship| ship.dir_out(DVec3::Y));
    let way = to - feet;
    way - up * way.dot(up)
}

/// Holds W towards a point of ship space; `true`, with the key let go, once it is near.
fn walk_to(ctx: &mut Ctx, ship: ShipId, to: DVec3, near_m: f64) -> bool {
    let Some(pose) = ctx.ships.pose(ship) else {
        return false;
    };
    let feet = ctx.view.player.feet().m;
    let deck = ctx.view.aboard().and_then(|id| ctx.ships.pose(id));
    let level = level_way(feet, pose.point_out(to), deck);
    let there = level.length() <= near_m;
    ctx.view.hold_key(KeyCode::KeyW, !there);
    if !there {
        ctx.view.face(level);
    }
    there
}
