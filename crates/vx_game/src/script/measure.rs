//! What the scripted flight writes down: the numbers of `BENCH-FLIGHT` and the path.

use std::io::Write as _;
use std::path::PathBuf;
use std::sync::mpsc::{Sender, channel};

use glam::DVec3;
use vx_engine::ship::CourseOver;
use vx_engine::ship::physics::{FlightMode, Globe, ShipId, ShipState};
use vx_engine::{BenchLine, Ctx, fixed, geometry};

use crate::courses::{Destination, ORBIT_M};
use crate::pilot::{Seen, mode_name};
use crate::ships::instruments::Left;
use crate::ships::path;

const LOG_EVERY_S: f64 = 0.1;
/// The most speed against the goal at the end of a course, and how far off its height an orbit may
/// be, as a share.
const ARRIVES_M_S: f64 = 1.0;
const HEIGHT_SHARE: f64 = 0.1;
/// The most seconds from lift off into orbit.
const TO_ORBIT_S: f64 = 90.0;
/// Below this height a course began on the ground.
const ON_GROUND_M: f64 = 50.0;
/// The most speed at which the dock may catch the ship: 0.2 m/s in the hundredths that the line
/// shows. The dock measures at its own centre, here it is the centre of mass.
const DOCKS_M_S: f64 = 0.205;
/// How much the tank may lack when the ship leaves the main ship.
const FULL_WITHIN_KG: f64 = 1.0;
/// Below this speed a ship rests.
pub const RESTS_M_S: f64 = 0.02;

/// A course that the ship was sent on.
#[derive(Debug, Clone, PartialEq)]
pub struct CourseRun {
    pub to: Destination,
    pub over: Option<CourseOver>,
    pub from_ground: bool,
    /// From the press of its key.
    pub seconds: f64,
    /// Of the way, as the panel shows it.
    pub done_percent: u8,
    /// The most in the tank on the way, and what was gone of it at the end.
    pub full_kg: f64,
    pub fuel_kg: f64,
    /// The largest drift of somebody who stood still aboard, once it was measured.
    pub drift_m: Option<f64>,
    /// Speed against the goal at the end: that into the ground, or what the orbit lacks.
    pub arrival_m_s: f64,
    /// Of the orbit at the end over the planet's radius.
    pub orbit_m: Option<f64>,
    pub frame_max_s: f64,
}

impl CourseRun {
    /// The most seconds that it may take (D101).
    fn limit_s(&self) -> f64 {
        match self.to {
            Destination::Orbit => 90.0,
            Destination::MainShip if self.from_ground => 240.0,
            Destination::MainShip => 180.0,
            Destination::Valley => 300.0,
        }
    }
}

/// What came of it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Results {
    pub boarded: bool,
    /// Rooms walked through.
    pub rooms: u32,
    pub drift_max_m: f64,
    pub eye_jump_max_m: f64,
    /// Frames on foot aboard without floor under the feet.
    pub floor_misses: u32,
    pub speed_max_m_s: f64,
    pub height_max_m: f64,
    pub hard_landings: u32,
    pub touchdown_max_m_s: f64,
    /// Every landing came to rest.
    pub rests: u32,
    pub slope_deg: f64,
    pub creep_m: f64,
    pub afloat: bool,
    pub door_refused: bool,
    pub walked_out: bool,
    pub seconds: f64,
    pub failed: Option<String>,
    /// From the start of the trip to the last landing.
    pub landed_off_m: f64,
    /// Between the bow at the start and at the last landing.
    pub nose_off_deg: f64,
    pub frame_max_s: f64,
    /// The hull has touched the ground.
    pub hull_on_ground: bool,
    /// Frames out of the orbit that the ship was to keep.
    pub orbit_misses: u32,
    pub courses: Vec<CourseRun>,
    /// The script takes the ship back from the course it is on, which then does not count.
    pub gives_back: bool,
    /// Frames in which the panel showed less of a course done than before.
    pub progress_falls: u32,
    /// The walker has been in the main ship, and in the hauler again after that.
    pub crossed: bool,
    pub came_back: bool,
    /// Taken on at the dock.
    pub filled_kg: f64,
    /// What the tank lacked when the ship was sent home from the dock.
    pub short_kg: Option<f64>,
    /// Speed of the ship when it was last free, and its fuel in the last step at a dock.
    free_m_s: f64,
    docked_fuel_kg: Option<f64>,
    /// When the ship first left the ground, and when it was first in orbit.
    lifted_s: Option<f64>,
    orbit_s: Option<f64>,
    orbit_height_m: f64,
    /// In the tank at the start, and the least since.
    fuel_kg: Option<f64>,
    least_fuel_kg: f64,
    touchdowns: u32,
}

impl Results {
    /// Looks at the ship once a frame.
    pub fn look(&mut self, ctx: &Ctx, state: &ShipState, seen: &Seen, hard_m_s: f64) {
        self.boarded |= ctx.view.aboard().is_some();
        self.speed_max_m_s = self.speed_max_m_s.max(seen.speed_m_s);
        self.height_max_m = self.height_max_m.max(seen.height_m);
        if !seen.on_ground && !seen.afloat {
            self.lifted_s.get_or_insert(self.seconds);
        }
        if seen.mode == FlightMode::Orbit && self.orbit_s.is_none() {
            self.orbit_s = Some(self.seconds);
            self.orbit_height_m = seen.height_m;
        }
        let full_kg = *self.fuel_kg.get_or_insert(seen.fuel_kg);
        let least_kg = self.least_fuel_kg.min(seen.fuel_kg);
        self.least_fuel_kg = if self.lifted_s.is_some() {
            least_kg
        } else {
            full_kg
        };
        if state.touchdowns > self.touchdowns {
            self.touchdowns = state.touchdowns;
            self.touchdown_max_m_s = self.touchdown_max_m_s.max(state.touchdown_m_s);
            self.hard_landings += u32::from(state.touchdown_m_s > hard_m_s);
        }
    }

    /// Looks at the ship once a fixed step, for what may last no longer.
    pub fn touch(&mut self, state: &ShipState) {
        self.hull_on_ground |= state.hull_on_ground;
        if state.mode == FlightMode::Docked {
            let before_kg = self.docked_fuel_kg.replace(state.fuel_kg);
            self.filled_kg += state.fuel_kg - before_kg.unwrap_or(state.fuel_kg);
        } else {
            self.docked_fuel_kg = None;
            self.free_m_s = state.velocity_m_s.length();
        }
    }

    /// The walker is at a point about the hatch, `aboard` of one of the two ships or of none.
    pub fn at_the_hatch(&mut self, aboard: Option<ShipId>, hauler: ShipId, main_ship: ShipId) {
        self.came_back = self.crossed && aboard == Some(hauler);
        self.crossed |= aboard == Some(main_ship);
    }

    /// Looks once a frame at where the ship flies by itself, and at how the last course `ended`.
    /// An error once one has ended in any other way than there.
    pub fn look_at_course(
        &mut self,
        heading_for: Option<Destination>,
        ended: Option<(Destination, CourseOver)>,
        state: &ShipState,
        globe: Option<Globe>,
        dt_s: f64,
    ) -> Result<(), String> {
        let is_open = self.courses.last().is_some_and(|run| run.over.is_none());
        if let (Some(to), false) = (heading_for, is_open) {
            self.courses.push(CourseRun {
                to,
                over: None,
                from_ground: state.height_m < ON_GROUND_M,
                seconds: 0.0,
                done_percent: 0,
                full_kg: state.fuel_kg,
                fuel_kg: 0.0,
                drift_m: None,
                arrival_m_s: 0.0,
                orbit_m: None,
                frame_max_s: 0.0,
            });
        }
        let Some(run) = self.courses.last_mut().filter(|run| run.over.is_none()) else {
            return Ok(());
        };
        run.seconds += dt_s;
        run.frame_max_s = run.frame_max_s.max(dt_s);
        run.full_kg = run.full_kg.max(state.fuel_kg);
        run.fuel_kg = run.full_kg - state.fuel_kg;
        if heading_for == Some(run.to) {
            if let Some(progress) = &state.course {
                let done_percent = Left::from(progress).done_percent;
                self.progress_falls += u32::from(done_percent < run.done_percent);
                run.done_percent = done_percent;
            }
            return Ok(());
        }
        let over = ended.filter(|(to, _)| *to == run.to).map(|(_, over)| over);
        let over = over.unwrap_or(CourseOver::TakenBack);
        if over == CourseOver::TakenBack && std::mem::take(&mut self.gives_back) {
            self.courses.pop();
            return Ok(());
        }
        run.over = Some(over);
        run.arrival_m_s = match run.to {
            Destination::Orbit => globe.map_or(f64::INFINITY, |globe| {
                let centre_m = state.pose.point_out(state.centre_of_mass_m);
                run.orbit_m = Some(centre_m.length() - globe.radius_m);
                path::off_round_m_s(&globe, centre_m, state.velocity_m_s)
            }),
            Destination::Valley => state.touchdown_m_s,
            // The dock has the ship by now and moves it.
            Destination::MainShip => self.free_m_s,
        };
        match over {
            CourseOver::Arrived => Ok(()),
            over => Err(format!("the course to {} ended: {over:?}", run.to.name())),
        }
    }

    /// The largest drift of a look at somebody who stands still.
    fn drifted(&mut self, drift_m: f64) {
        self.drift_max_m = self.drift_max_m.max(drift_m);
        if let Some(run) = self.courses.last_mut().filter(|run| run.over.is_none()) {
            run.drift_m = Some(run.drift_m.unwrap_or(0.0).max(drift_m));
        }
    }

    /// What was not done of the courses that a trip is made of.
    pub fn missed_courses(&self, wanted: &[Destination]) -> Vec<String> {
        let mut missed = Vec::new();
        let went: Vec<Destination> = self.courses.iter().map(|run| run.to).collect();
        if went != wanted {
            missed.push(format!("courses to {went:?}"));
        }
        for run in &self.courses {
            let name = run.to.name();
            if run.over != Some(CourseOver::Arrived) {
                missed.push(format!("no arrival at {name}"));
            }
            if run.arrival_m_s > ARRIVES_M_S {
                missed.push(format!("{:.2} m/s at {name}", run.arrival_m_s));
            }
            if run.to == Destination::MainShip && run.arrival_m_s > DOCKS_M_S {
                missed.push(format!("{:.2} m/s at the dock", run.arrival_m_s));
            }
            if let Some(m) = run.orbit_m
                && (m - ORBIT_M).abs() > HEIGHT_SHARE * ORBIT_M
            {
                missed.push(format!("an orbit {:.1} km up", m * 1.0e-3));
            }
            if run.drift_m.is_none() {
                missed.push(format!("no drift measured on the way to {name}"));
            }
        }
        missed
    }

    #[cfg(test)]
    pub fn in_orbit_after(&mut self, seconds: f64) {
        (self.lifted_s, self.orbit_s) = (Some(0.0), Some(seconds));
    }

    /// Seconds from lift off into orbit.
    fn to_orbit_s(&self) -> Option<f64> {
        Some(self.orbit_s? - self.lifted_s?)
    }

    /// The courses that took too long.
    pub fn late_courses(&self) -> Vec<String> {
        let late = self
            .courses
            .iter()
            .filter(|run| run.seconds > run.limit_s());
        late.map(|run| format!("{:.0} s to {}", run.seconds, run.to.name()))
            .collect()
    }

    /// What is missed of the way up by a course, in every trip that has one.
    pub fn late_to_orbit(&self) -> Option<String> {
        match self.to_orbit_s() {
            Some(s) if s <= TO_ORBIT_S => None,
            Some(s) => Some(format!("{s:.0} s from lift off into orbit")),
            None => Some("never in orbit".into()),
        }
    }

    /// What was not done at the main ship by a trip with a walk through its rooms.
    pub fn missed_visit(&self) -> Vec<String> {
        let mut missed = Vec::new();
        for (is_done, what) in [
            (self.crossed, "never in the main ship"),
            (self.came_back, "never back from the main ship"),
        ] {
            if !is_done {
                missed.push(what.into());
            }
        }
        // The stay at the dock is several times as long as the tank takes to fill.
        match self.short_kg {
            Some(kg) if kg <= FULL_WITHIN_KG => {}
            Some(kg) => missed.push(format!("{kg:.0} kg short of a full tank")),
            None => missed.push("never sent home from the dock".into()),
        }
        missed
    }

    pub fn bench_line(&self) -> BenchLine {
        let yes = |b: bool| u8::from(b);
        let mm = |m: f64| fixed(m * 1.0e3, 3);
        let mut line = BenchLine::new("BENCH-FLIGHT");
        line.push("boarded", yes(self.boarded))
            .push("rooms", self.rooms)
            .push("aboard_drift_max_mm", mm(self.drift_max_m))
            .push("eye_jump_max_mm", mm(self.eye_jump_max_m))
            .push("floor_misses", self.floor_misses)
            .push("speed_max_m_s", fixed(self.speed_max_m_s, 1))
            .push("height_max_m", fixed(self.height_max_m, 0))
            .push("landings", self.touchdowns)
            .push("hard_landings", self.hard_landings)
            .push("touchdown_max_m_s", fixed(self.touchdown_max_m_s, 2))
            .push("rest", self.rests)
            .push("slope_deg", fixed(self.slope_deg, 1))
            .push("creep_mm", mm(self.creep_m))
            .push("afloat", yes(self.afloat))
            .push("door_refused", yes(self.door_refused))
            .push("walked_out", yes(self.walked_out))
            .push("seconds", fixed(self.seconds, 1))
            .push(
                "failed",
                format!("\"{}\"", self.failed.as_deref().unwrap_or("")),
            );
        line
    }

    /// The line of a trip to orbit.
    pub fn trip_line(&self, stage: &str) -> BenchLine {
        let mm = |m: f64| fixed(m * 1.0e3, 3);
        let to_orbit_s = self.to_orbit_s().unwrap_or(0.0);
        let mut line = BenchLine::new("BENCH-TRIP");
        line.push("stage", stage)
            .push("seconds", fixed(self.seconds, 1))
            .push("to_orbit_s", fixed(to_orbit_s, 1))
            .push("orbit_height_km", fixed(self.orbit_height_m * 1.0e-3, 1))
            .push("height_max_km", fixed(self.height_max_m * 1.0e-3, 1))
            .push("speed_max_m_s", fixed(self.speed_max_m_s, 1))
            .push(
                "fuel_kg",
                fixed(self.fuel_kg.unwrap_or(0.0) - self.least_fuel_kg, 0),
            )
            .push("aboard_drift_max_mm", mm(self.drift_max_m))
            .push("eye_jump_max_mm", mm(self.eye_jump_max_m))
            .push("floor_misses", self.floor_misses)
            .push("door_refused", u8::from(self.door_refused))
            .push("landed_off_m", fixed(self.landed_off_m, 0))
            .push("touchdown_max_m_s", fixed(self.touchdown_max_m_s, 2))
            .push("hard_landings", self.hard_landings)
            .push("slope_deg", fixed(self.slope_deg, 1))
            .push("frame_max_ms", fixed(self.frame_max_s * 1.0e3, 1))
            .push(
                "failed",
                format!("\"{}\"", self.failed.as_deref().unwrap_or("")),
            )
            .push("afloat", u8::from(self.afloat))
            .push("hull_on_ground", u8::from(self.hull_on_ground))
            .push("orbit_misses", self.orbit_misses);
        for (to, keys) in [
            (
                Destination::Orbit,
                [
                    "orbit_course_s",
                    "orbit_course_fuel_kg",
                    "orbit_course_drift_mm",
                    "orbit_course_arrival_m_s",
                ],
            ),
            (
                Destination::Valley,
                [
                    "valley_course_s",
                    "valley_course_fuel_kg",
                    "valley_course_drift_mm",
                    "valley_course_arrival_m_s",
                ],
            ),
            (
                Destination::MainShip,
                [
                    "main_course_s",
                    "main_course_fuel_kg",
                    "main_course_drift_mm",
                    "main_course_arrival_m_s",
                ],
            ),
        ] {
            let run = self.courses.iter().find(|run| run.to == to);
            // -1 for what was not flown or measured.
            let or_none = |value: Option<f64>, places| fixed(value.unwrap_or(-1.0), places);
            let drift_mm = run.and_then(|r| r.drift_m).map(|m| m * 1.0e3);
            let [seconds, fuel, drift, arrival] = keys;
            line.push(seconds, or_none(run.map(|r| r.seconds), 1))
                .push(fuel, or_none(run.map(|r| r.fuel_kg), 0))
                .push(drift, or_none(drift_mm, 3))
                .push(arrival, or_none(run.map(|r| r.arrival_m_s), 2));
        }
        for (to, key) in [
            (Destination::Orbit, "orbit_course_frame_max_ms"),
            (Destination::MainShip, "main_course_frame_max_ms"),
            (Destination::Valley, "valley_course_frame_max_ms"),
        ] {
            let run = self.courses.iter().find(|run| run.to == to);
            line.push(key, fixed(run.map_or(-1.0, |r| r.frame_max_s * 1.0e3), 1));
        }
        line.push("crossed", u8::from(self.crossed))
            .push("came_back", u8::from(self.came_back))
            .push("filled_kg", fixed(self.filled_kg, 0))
            .push("short_kg", fixed(self.short_kg.unwrap_or(-1.0), 1));
        let direct =
            (self.courses.iter()).find(|run| run.to == Destination::MainShip && run.from_ground);
        line.push(
            "direct_course_s",
            fixed(direct.map_or(-1.0, |r| r.seconds), 1),
        )
        .push("progress_falls", self.progress_falls);
        line
    }
}

/// Where somebody who stands still was, in ship space.
#[derive(Debug, Clone, Copy)]
pub struct Still {
    first_m: DVec3,
    eye_m: DVec3,
}

impl Still {
    pub fn begin(ctx: &Ctx, ship: ShipId) -> Option<Self> {
        let pose = ctx.ships.pose(ship)?;
        let eye_m = pose.point_in(ctx.view.camera.position.m);
        Some(Self {
            first_m: eye_m,
            eye_m,
        })
    }

    pub fn look(&mut self, ctx: &Ctx, ship: ShipId, results: &mut Results) {
        let Some(now) = Self::begin(ctx, ship) else {
            return;
        };
        let (drift_m, jump_m) = (
            now.eye_m.distance(self.first_m),
            now.eye_m.distance(self.eye_m),
        );
        if jump_m > 1.0e-3 {
            let moved = now.eye_m - self.eye_m;
            tracing::warn!("the eye of somebody who stands still moved by {moved:.4} m");
        }
        results.drifted(drift_m);
        results.eye_jump_max_m = results.eye_jump_max_m.max(jump_m);
        self.eye_m = now.eye_m;
    }
}

/// `--flight-log`: the path as a table, written by a thread of its own (D9).
pub struct Log {
    lines: Sender<String>,
    since_s: f64,
}

impl Log {
    pub fn new(path: PathBuf) -> Self {
        let (lines, rx) = channel::<String>();
        std::thread::spawn(move || {
            let write = || -> std::io::Result<()> {
                let mut file = std::io::BufWriter::new(std::fs::File::create(&path)?);
                writeln!(
                    file,
                    "time_s,mode,latitude_deg,longitude_deg,height_m,speed_m_s,climb_m_s,tilt_deg,\
                     heading_deg,felt_g,thrust,on_ground,afloat,step"
                )?;
                for line in rx {
                    writeln!(file, "{line}")?;
                    file.flush()?;
                }
                Ok(())
            };
            if let Err(e) = write() {
                tracing::error!("the flight log {}: {e}", path.display());
            }
        });
        Self {
            lines,
            since_s: LOG_EVERY_S,
        }
    }

    pub fn look(&mut self, time_s: f64, dt_s: f64, state: &ShipState, seen: &Seen, step: &str) {
        self.since_s += dt_s;
        if self.since_s < LOG_EVERY_S {
            return;
        }
        self.since_s = 0.0;
        let p = state.pose.position_m;
        let up = geometry::radial_up(p);
        let line = format!(
            "{time_s:.2},{},{:.6},{:.6},{:.2},{:.2},{:.2},{:.2},{:.1},{:.3},{:.3},{},{:.2},\"{step}\"",
            mode_name(seen.mode),
            up.y.asin().to_degrees(),
            (-p.z).atan2(p.x).to_degrees(),
            seen.height_m,
            seen.speed_m_s,
            state.velocity_m_s.dot(up),
            seen.tilt_rad.to_degrees(),
            geometry::heading_deg(p, state.pose.dir_out(DVec3::NEG_Z)),
            state.felt_m_s2.length() / 9.81,
            seen.thrust,
            u8::from(seen.on_ground),
            state.afloat,
        );
        // Without its reader the log has failed and said so.
        let _ = self.lines.send(line);
    }
}
