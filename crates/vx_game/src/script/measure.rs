//! What the scripted flight writes down: the numbers of `BENCH-FLIGHT` and the path.

use std::io::Write as _;
use std::path::PathBuf;
use std::sync::mpsc::{Sender, channel};

use glam::DVec3;
use vx_engine::ship::physics::{FlightMode, ShipId, ShipState};
use vx_engine::{BenchLine, Ctx, fixed, geometry};

use crate::pilot::{Seen, mode_name};

const LOG_EVERY_S: f64 = 0.1;
/// Below this speed a ship rests.
pub const RESTS_M_S: f64 = 0.02;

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
    pub frame_max_s: f64,
    /// The hull has touched the ground.
    pub hull_on_ground: bool,
    /// Frames out of the orbit that the ship was to keep.
    pub orbit_misses: u32,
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
        self.hull_on_ground |= state.hull_on_ground;
        if state.touchdowns > self.touchdowns {
            self.touchdowns = state.touchdowns;
            self.touchdown_max_m_s = self.touchdown_max_m_s.max(state.touchdown_m_s);
            self.hard_landings += u32::from(state.touchdown_m_s > hard_m_s);
        }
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
        let to_orbit_s = self.orbit_s.zip(self.lifted_s).map_or(0.0, |(o, l)| o - l);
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
        results.drift_max_m = results.drift_max_m.max(drift_m);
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
