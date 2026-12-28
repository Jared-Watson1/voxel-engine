//! The hauler's instruments (D90): drawn by the game with an egui painter on the 2048 x 1024 point
//! sheet, one rectangle per screen of [`SCREENS`]. The drawings follow the designer's canvas code.
//! Round instruments fill their rectangle with a dark bezel and draw their own rim.

mod ball;
mod chart;
mod screens;
#[cfg(test)]
mod tests;

use egui::{Align2, Color32, CornerRadius, FontId, Painter, Pos2, Rect, Stroke, vec2};
use glam::DVec3;
use vx_engine::ship::physics::{Controls, FlightMode, Progress, ShipDesc, ShipState, Thruster};

use super::cockpit_shell::SCREENS;
pub use chart::Chart;

const AMBER: Color32 = Color32::from_rgb(255, 179, 71);
const GREEN: Color32 = Color32::from_rgb(141, 255, 176);
const CREAM: Color32 = Color32::from_rgb(239, 226, 196);
const ORANGE: Color32 = Color32::from_rgb(255, 122, 47);
const BEZEL: Color32 = Color32::from_rgb(12, 10, 8);

/// Fuel below this share lights LOW FUEL.
pub const LOW_FUEL: f64 = 0.15;
/// Engine heat from this share on lights ENGINE HOT.
pub const HOT: f64 = 0.8;
/// Cargo from this mass on lights HEAVY LOAD.
pub const HEAVY_CARGO_KG: f64 = 5000.0;
/// Time constant of the engine heat.
pub const HEAT_TIME_S: f64 = 20.0;
/// Full scales of the speed dial, which changes them by itself: low flight, the climb, an orbit.
pub const SPEED_RANGES_M_S: [f64; 3] = [200.0, 2000.0, 6000.0];
pub const HEIGHT_RANGES_M: [f64; 3] = [400.0, 40_000.0, 400_000.0];
/// The climb dial reads from minus to plus these.
pub const CLIMB_RANGES_M_S: [f64; 3] = [10.0, 100.0, 1000.0];
/// Shares of a range from which the next one is shown, and below which it is left again.
const RANGE_UP: f64 = 0.95;
const RANGE_DOWN: f64 = 0.8;
/// The heading is held while the nose is within this angle of straight up or down.
const VERTICAL_HOLD_RAD: f64 = 5.0 * std::f64::consts::PI / 180.0;
/// What the counters can show.
const HEIGHT_COUNTER_MAX_M: f64 = 999_900.0;
const SPEED_COUNTER_MAX_M_S: f64 = 9995.0;
const CLIMB_COUNTER_MAX_M_S: f64 = 995.0;

/// What the game knows about the ship besides its state and controls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aux {
    pub fuel_capacity_kg: f64,
    /// The ball turret, 0 drawn in, 1 out (`drive::TURRET`).
    pub turret_out: f64,
    pub door_open: bool,
    /// Engine heat, 0 to 1, from [`HeatEase`].
    pub heat: f64,
    /// Mean share of the thrust of the main engines.
    pub thrust: f64,
    pub orbit: Option<OrbitReading>,
    /// The lowest point of the path that a ship above the air would fall along, over the planet's
    /// radius; negative where the path meets it.
    pub lowest_point_m: Option<f64>,
    pub course: Option<CourseReading>,
}

/// The course that the ship flies by itself, as the green screen names it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CourseReading {
    pub name: &'static str,
    pub phase: &'static str,
    /// `None` before the ship is on its way.
    pub left: Option<Left>,
}

impl CourseReading {
    /// The ship is there and nobody flies it any more.
    fn has_arrived(&self) -> bool {
        self.left.is_some_and(|left| left.done_percent == 100)
    }
}

/// What is left of a course, in the steps in which it is read.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Left {
    pub way_m: f64,
    pub time_s: f64,
    /// Of the whole course, rounded down: 100 only on arrival (D103).
    pub done_percent: u8,
}

impl Left {
    pub const NOTHING: Self = Self {
        way_m: 0.0,
        time_s: 0.0,
        done_percent: 100,
    };
}

impl From<&Progress> for Left {
    fn from(progress: &Progress) -> Self {
        Self {
            way_m: way_step(progress.left_m),
            time_s: time_step(progress.left_s),
            done_percent: (progress.done.clamp(0.0, 1.0) * 100.0) as u8,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitReading {
    /// Over the planet's radius, in the mean of the way round.
    pub height_m: f64,
    pub period_s: f64,
}

/// Engine heat: the thrust as [`thrust_shown`] eased over [`HEAT_TIME_S`]. Only the panel reads it.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HeatEase {
    pub value: f64,
}

impl HeatEase {
    pub fn step(&mut self, thrust: f64, dt_s: f64) {
        let k = 1.0 - (-dt_s / HEAT_TIME_S).exp();
        self.value += (thrust.clamp(0.0, 1.0) - self.value) * k;
    }
}

/// What the instruments keep from one reading to the next.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Held {
    /// The last heading that was read with the nose clear of the vertical.
    pub heading_rad: f64,
    pub ranges: DialRanges,
}

/// Which of its ranges each dial shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DialRanges {
    pub speed: usize,
    pub height: usize,
    pub climb: usize,
}

/// The range for a value on a dial that shows the range `now`.
fn step_range(mut now: usize, value: f64, ranges: &[f64]) -> usize {
    while now + 1 < ranges.len() && value >= RANGE_UP * ranges[now] {
        now += 1;
    }
    while now > 0 && value < RANGE_DOWN * ranges[now - 1] {
        now -= 1;
    }
    now
}

/// Mean share of the greatest thrust over the main engines.
fn mean_thrust(thrusters: &[Thruster], state: &ShipState) -> f64 {
    let mains = thrusters.iter().zip(&state.thrusters).filter(|t| t.0.main);
    let (sum, count) = mains.fold((0.0, 0), |(sum, n), t| (sum + t.1.thrust, n + 1));
    sum / f64::from(count.max(1))
}

/// The same for the thrust bar and the engine heat: of all there is on a course, and by hand of the
/// part of it that the keys may use (D102).
pub fn thrust_shown(desc: &ShipDesc, state: &ShipState) -> f64 {
    let may = if state.course.is_some() {
        1.0
    } else {
        desc.handling.by_hand.thrust_share
    };
    (mean_thrust(&desc.thrusters, state) / may.max(1.0e-6)).min(1.0)
}

/// Everything the sheet shows, rounded the way it is read: numbers change in whole steps so the
/// counters do not flicker.
#[derive(Debug, Clone, PartialEq)]
pub struct Readings {
    pub mode: FlightMode,
    /// Speed over the ground: whole metres per second, steps of 5 from 1,000.
    pub speed_m_s: f64,
    /// Height over the ground: whole metres, steps of 5 m from 100 m, 10 m from 1 km and 100 m
    /// from 10 km.
    pub height_m: f64,
    /// Whole metres per second, 0 inside a dead band of half a metre per second, steps of 5
    /// from 100.
    pub climb_m_s: f64,
    pub ranges: DialRanges,
    pub course: Option<CourseReading>,
    pub orbit: Option<OrbitReading>,
    pub lowest_point_m: Option<f64>,
    /// Engine heat in whole percent, as a share.
    pub heat: f64,
    /// Nose up is positive.
    pub pitch_rad: f64,
    /// Starboard wing down is positive.
    pub roll_rad: f64,
    /// Of the nose, clockwise from north.
    pub heading_rad: f64,
    /// Fuel in whole percent, as a share.
    pub fuel: f64,
    /// In steps of 10 kg.
    pub fuel_kg: f64,
    /// Mean thrust of the main engines in tenths.
    pub thrust: f64,
    pub mass_t: f64,
    pub cargo_t: f64,
    pub engines: bool,
    pub computer: bool,
    pub gear_down: bool,
    pub ball_out: bool,
    pub door_open: bool,
    pub heavy_load: bool,
}

impl Readings {
    /// `up` and `north` are in the frame of the ship's pose; `north` need not be horizontal.
    pub fn from(
        state: &ShipState,
        controls: &Controls,
        up: DVec3,
        north: DVec3,
        height_m: f64,
        aux: &Aux,
        held: &mut Held,
    ) -> Self {
        let up = up.normalize_or(DVec3::Y);
        let v = state.velocity_m_s;
        let climb = v.dot(up);
        let ground_speed = (v - up * climb).length();
        let up_s = state.pose.dir_in(up);
        let pitch = (-up_s.z).clamp(-1.0, 1.0).asin();
        let roll = (-up_s.x).atan2(up_s.y);
        let nose = state.pose.dir_out(DVec3::NEG_Z);
        let north_h = north - up * north.dot(up);
        let nose_h = nose - up * nose.dot(up);
        if north_h.length_squared() > 1e-12 && nose_h.length() > VERTICAL_HOLD_RAD.sin() {
            let north_h = north_h.normalize();
            let east = north_h.cross(up);
            held.heading_rad = nose.dot(east).atan2(nose.dot(north_h));
        }
        let heading = held.heading_rad;
        let gear_down = if state.legs.is_empty() {
            controls.gear_down
        } else {
            state.legs.iter().all(|l| l.out >= 0.95)
        };
        let fuel = if aux.fuel_capacity_kg > 0.0 {
            (state.fuel_kg / aux.fuel_capacity_kg).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let speed_m_s = in_steps(ground_speed, &[(1000.0, 1.0)], 5.0).min(SPEED_COUNTER_MAX_M_S);
        let height_m = height_step(height_m.clamp(0.0, HEIGHT_COUNTER_MAX_M));
        let climb_m_s = if climb.abs() < 0.5 {
            0.0
        } else {
            in_steps(climb, &[(100.0, 1.0)], 5.0)
                .clamp(-CLIMB_COUNTER_MAX_M_S, CLIMB_COUNTER_MAX_M_S)
        };
        let ranges = &mut held.ranges;
        ranges.speed = step_range(ranges.speed, speed_m_s, &SPEED_RANGES_M_S);
        ranges.height = step_range(ranges.height, height_m, &HEIGHT_RANGES_M);
        ranges.climb = step_range(ranges.climb, climb_m_s.abs(), &CLIMB_RANGES_M_S);
        Self {
            mode: state.mode,
            speed_m_s,
            height_m,
            climb_m_s,
            ranges: *ranges,
            course: aux.course,
            orbit: aux.orbit.map(|o| OrbitReading {
                height_m: way_step(o.height_m),
                period_s: time_step(o.period_s),
            }),
            lowest_point_m: aux.lowest_point_m.map(way_step),
            heat: (aux.heat.clamp(0.0, 1.0) * 100.0).round() / 100.0,
            pitch_rad: tenth_degree(pitch),
            roll_rad: tenth_degree(roll),
            heading_rad: tenth_degree(heading),
            fuel: (fuel * 100.0).round() / 100.0,
            fuel_kg: (state.fuel_kg / 10.0).round() * 10.0,
            thrust: (aux.thrust * 10.0).round() / 10.0,
            mass_t: (state.mass_kg / 100.0).round() / 10.0,
            cargo_t: (state.cargo_kg / 100.0).round() / 10.0,
            engines: controls.engines,
            computer: controls.computer,
            gear_down,
            ball_out: aux.turret_out > 0.5,
            door_open: aux.door_open,
            heavy_load: state.cargo_kg >= HEAVY_CARGO_KG,
        }
    }

    /// Who flies, for the second light: its name, and whether it is lit.
    fn pilot_light(&self) -> (&'static str, bool) {
        match self.mode {
            FlightMode::Orbit => ("ORBIT", true),
            FlightMode::Docked => ("DOCKED", true),
            _ if self.course.is_some_and(|c| !c.has_arrived()) => ("AUTOPILOT", true),
            _ => ("COMPUTER", self.computer),
        }
    }

    /// The eight warning lights, in the order of the strip: name, on, colour.
    pub fn lights(&self) -> [(&'static str, bool, Color32); 8] {
        let ok = Color32::from_rgb(88, 214, 141);
        let warn = Color32::from_rgb(255, 192, 77);
        let bad = Color32::from_rgb(255, 90, 58);
        let (pilot, flies) = self.pilot_light();
        [
            ("ENGINES", self.engines, ok),
            (pilot, flies, ok),
            ("GEAR DOWN", self.gear_down, warn),
            ("BALL OUT", self.ball_out, warn),
            ("LOW FUEL", self.fuel < LOW_FUEL, bad),
            ("ENGINE HOT", self.heat >= HOT, bad),
            ("HEAVY LOAD", self.heavy_load, warn),
            ("DOOR OPEN", self.door_open, bad),
        ]
    }
}

/// Angles change in steps of 0.1 degree, so equal readings can skip a redraw.
fn tenth_degree(a: f64) -> f64 {
    (a.to_degrees() * 10.0).round() / 10.0 * std::f64::consts::PI / 180.0
}

/// `v` in the step of the first limit that its size is below, else in steps of `beyond`.
fn in_steps(v: f64, limits: &[(f64, f64)], beyond: f64) -> f64 {
    let step = limits.iter().find(|(limit, _)| v.abs() < *limit);
    let step = step.map_or(beyond, |s| s.1);
    (v / step).round() * step
}

fn height_step(h_m: f64) -> f64 {
    in_steps(h_m, &[(100.0, 1.0), (1000.0, 5.0), (10_000.0, 10.0)], 100.0)
}

/// A long way, as [`way`] writes it.
fn way_step(m: f64) -> f64 {
    in_steps(m, &[(1000.0, 10.0), (10_000.0, 100.0)], 1000.0)
}

/// A time left, as [`time`] writes it.
fn time_step(s: f64) -> f64 {
    in_steps(s, &[(120.0, 5.0)], 60.0)
}

pub fn way(m: f64) -> String {
    if m.abs() < 1000.0 {
        format!("{m:.0} M")
    } else if m.abs() < 10_000.0 {
        format!("{:.1} KM", m / 1000.0)
    } else {
        format!("{:.0} KM", m / 1000.0)
    }
}

pub fn time(s: f64) -> String {
    let minutes = (s / 60.0).round() as u32;
    if s < 120.0 {
        format!("{s:.0} S")
    } else if minutes < 100 {
        format!("{minutes} MIN")
    } else {
        format!("{} H {:02}", minutes / 60, minutes % 60)
    }
}

/// Draws the whole sheet. `painter` is in sheet points, origin at the top left of the texture.
pub fn draw(painter: &Painter, i: &Readings, chart: &Chart) {
    for (name, [l, t, w, h]) in SCREENS {
        let rect = Rect::from_min_size(Pos2::new(l as f32, t as f32), vec2(w as f32, h as f32));
        let p = painter.with_clip_rect(rect);
        match name {
            "ship" => screens::ship(&p, rect, i),
            "map" => screens::map(&p, rect, i, chart),
            "fuel" => screens::fuel(&p, rect, i),
            "ball" => ball::draw(&p, rect, i),
            "speed" => dial(&p, rect, &speed_dial(i)),
            "height" => dial(&p, rect, &height_dial(i)),
            "climb" => dial(&p, rect, &climb_dial(i)),
            "heat" => dial(&p, rect, &heat_dial(i)),
            "ann" => annunciators(&p, rect, i),
            "auto" => plate(&p, rect, "AUTO"),
            "gear" => plate(&p, rect, "GEAR"),
            "ball switch" => plate(&p, rect, "BALL"),
            "page" => plate(&p, rect, "SCREEN"),
            "pump" => plate(&p, rect, "PUMP"),
            "cool" => plate(&p, rect, "COOLING"),
            "lamps" => plate(&p, rect, "LAMPS"),
            _ => {}
        }
    }
}

/// Drawing in the units of the original canvas: `k` scales them to sheet points.
pub(super) struct Pen<'a> {
    pub p: &'a Painter,
    pub o: Pos2,
    pub k: f32,
    pub glow: bool,
}

impl<'a> Pen<'a> {
    pub fn new(p: &'a Painter, rect: Rect, canvas_w: f32) -> Self {
        Self {
            p,
            o: rect.min,
            k: rect.width() / canvas_w,
            glow: false,
        }
    }

    pub fn pt(&self, x: f32, y: f32) -> Pos2 {
        self.o + vec2(x, y) * self.k
    }

    pub fn fill(&self, x: f32, y: f32, w: f32, h: f32, col: Color32) {
        let r = Rect::from_min_size(self.pt(x, y), vec2(w, h) * self.k);
        self.p.rect_filled(r, CornerRadius::ZERO, col);
    }

    pub fn round_fill(&self, x: f32, y: f32, w: f32, h: f32, radius: f32, col: Color32) {
        let r = Rect::from_min_size(self.pt(x, y), vec2(w, h) * self.k);
        self.p
            .rect_filled(r, CornerRadius::same((radius * self.k) as u8), col);
    }

    pub fn path(&self, pts: &[(f32, f32)], col: Color32, width: f32, closed: bool) {
        let mut v: Vec<Pos2> = pts.iter().map(|&(x, y)| self.pt(x, y)).collect();
        if closed && let Some(&f) = v.first() {
            v.push(f);
        }
        self.stroke(v, col, width);
    }

    pub fn stroke(&self, pts: Vec<Pos2>, col: Color32, width: f32) {
        if self.glow {
            let g = Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 40);
            self.p.add(egui::Shape::line(
                pts.clone(),
                Stroke::new(width * self.k * 3.5, g),
            ));
        }
        self.p
            .add(egui::Shape::line(pts, Stroke::new(width * self.k, col)));
    }

    pub fn ellipse(&self, cx: f32, cy: f32, rx: f32, ry: f32, col: Color32, width: f32) {
        let pts: Vec<(f32, f32)> = (0..=48)
            .map(|n| {
                let a = n as f32 / 48.0 * std::f32::consts::TAU;
                (cx + a.cos() * rx, cy + a.sin() * ry)
            })
            .collect();
        self.path(&pts, col, width, false);
    }

    pub fn disc(&self, cx: f32, cy: f32, r: f32, col: Color32) {
        self.p.circle_filled(self.pt(cx, cy), r * self.k, col);
    }

    pub fn text(&self, s: &str, x: f32, y: f32, size: f32, col: Color32, align: Align2) {
        self.p.text(
            self.pt(x, y),
            align,
            s,
            FontId::monospace(size * self.k),
            col,
        );
    }
}

/// A rolling mechanical counter: one dark window per character.
pub(super) fn counter(pen: &Pen, x: f32, y: f32, s: &str, z: f32) {
    let cw = z * 0.86;
    for (n, ch) in s.chars().enumerate() {
        let a = x + n as f32 * cw;
        if ch == '.' || ch == ',' {
            pen.text(
                ".",
                a + cw * 0.3,
                y + z * 0.1,
                z,
                CREAM,
                Align2::CENTER_CENTER,
            );
            continue;
        }
        pen.fill(
            a,
            y - z * 0.72,
            cw - 2.0,
            z * 1.44,
            Color32::from_rgb(10, 9, 8),
        );
        pen.fill(
            a,
            y - z * 0.3,
            cw - 2.0,
            z * 0.6,
            Color32::from_rgb(44, 40, 34),
        );
        pen.text(
            &ch.to_string(),
            a + cw / 2.0 - 1.0,
            y + 1.0,
            z,
            CREAM,
            Align2::CENTER_CENTER,
        );
    }
}

struct Dial {
    label: &'static str,
    /// The range with its unit, as it stands on the dial.
    range: String,
    /// Scale ends, the value from which the ticks are red, and the needle's value (clamped).
    min: f64,
    max: f64,
    red_from: f64,
    value: f64,
    num: String,
}

fn speed_dial(i: &Readings) -> Dial {
    let max = SPEED_RANGES_M_S[i.ranges.speed];
    Dial {
        label: "SPEED",
        range: format!("0-{max} M/S"),
        min: 0.0,
        max,
        red_from: 0.9 * max,
        value: i.speed_m_s,
        num: format!("{:03}", i.speed_m_s),
    }
}

/// In metres near the ground, else in kilometres.
fn height_dial(i: &Readings) -> Dial {
    let max_m = HEIGHT_RANGES_M[i.ranges.height];
    let km = i.height_m / 1000.0;
    let (max, unit, value, num) = if i.ranges.height == 0 {
        (max_m, "M", i.height_m, format!("{:03}", i.height_m))
    } else if km < 10.0 {
        (max_m / 1000.0, "KM", km, format!("{km:05.2}"))
    } else {
        (max_m / 1000.0, "KM", km, format!("{km:05.1}"))
    };
    Dial {
        label: "HEIGHT",
        range: format!("0-{max} {unit}"),
        min: 0.0,
        max,
        red_from: f64::INFINITY,
        value,
        num,
    }
}

fn climb_dial(i: &Readings) -> Dial {
    let max = CLIMB_RANGES_M_S[i.ranges.climb];
    let sign = if i.climb_m_s < 0.0 { '-' } else { '+' };
    Dial {
        label: "CLIMB",
        range: format!("\u{b1}{max} M/S"),
        min: -max,
        max,
        red_from: f64::INFINITY,
        value: i.climb_m_s,
        num: format!("{sign}{:02}", i.climb_m_s.abs()),
    }
}

fn heat_dial(i: &Readings) -> Dial {
    let percent = (i.heat * 100.0).round();
    Dial {
        label: "ENGINE",
        range: "HEAT %".into(),
        min: 0.0,
        max: 100.0,
        red_from: 100.0 * HOT,
        value: percent,
        num: format!("{percent:03}"),
    }
}

fn dial(p: &Painter, rect: Rect, d: &Dial) {
    const R: f32 = 95.0;
    let pen = Pen::new(p, rect, 2.0 * R);
    pen.fill(0.0, 0.0, 2.0 * R, 2.0 * R, BEZEL);
    pen.disc(R, R, R - 1.0, Color32::from_rgb(24, 21, 18));
    pen.disc(R, R * 0.9, R - 12.0, Color32::from_rgb(32, 28, 24));
    pen.ellipse(R, R, R - 1.0, R - 1.0, Color32::from_rgb(90, 82, 70), 2.0);
    let ang = |v: f32| (-0.75 + v * 1.5) * std::f32::consts::PI - std::f32::consts::FRAC_PI_2;
    for n in 0..=40 {
        let a = ang(n as f32 / 40.0);
        let big = n % 8 == 0;
        let len = if big { 22.0 } else { 15.0 };
        let at = d.min + (d.max - d.min) * n as f64 / 40.0;
        let col = if at >= d.red_from { ORANGE } else { CREAM };
        pen.path(
            &[
                (R + a.cos() * (R - 7.0), R + a.sin() * (R - 7.0)),
                (R + a.cos() * (R - len), R + a.sin() * (R - len)),
            ],
            col,
            if big { 4.0 } else { 1.6 },
            false,
        );
    }
    for n in 1..4 {
        let a = ang(n as f32 / 4.0);
        let s = format!("{:.0}", d.min + (d.max - d.min) * n as f64 / 4.0);
        pen.text(
            &s,
            R + a.cos() * (R - 46.0),
            R + a.sin() * (R - 38.0),
            20.0,
            CREAM,
            Align2::CENTER_CENTER,
        );
    }
    pen.text(
        &d.range,
        R,
        R * 1.76,
        16.0,
        Color32::from_rgb(184, 169, 136),
        Align2::CENTER_CENTER,
    );
    let z = if d.num.len() > 4 { 23.0 } else { 26.0 };
    let w = d.num.chars().count() as f32 * z * 0.86;
    counter(&pen, R - w / 2.0, R * 1.46, &d.num, z);
    let a = ang(((d.value - d.min) / (d.max - d.min)).clamp(0.0, 1.0) as f32);
    pen.path(
        &[
            (R - a.cos() * 14.0, R - a.sin() * 14.0),
            (R + a.cos() * (R - 26.0), R + a.sin() * (R - 26.0)),
        ],
        ORANGE,
        6.0,
        false,
    );
    pen.disc(R, R, 9.0, Color32::from_rgb(140, 132, 120));
    // Under the hub and over the needle, where it hides the word only at the ends of the sweep.
    pen.text(d.label, R, R * 1.18, 17.0, CREAM, Align2::CENTER_CENTER);
}

fn annunciators(p: &Painter, rect: Rect, i: &Readings) {
    let pen = Pen::new(p, rect, 1040.0);
    let h = rect.height() / pen.k;
    pen.fill(0.0, 0.0, 1040.0, h, Color32::from_rgb(13, 11, 9));
    let w = 1040.0 / 8.0;
    for (n, (name, on, col)) in i.lights().into_iter().enumerate() {
        let x = n as f32 * w;
        pen.fill(
            x + 3.0,
            4.0,
            w - 6.0,
            h - 8.0,
            if on {
                col
            } else {
                Color32::from_rgb(42, 37, 30)
            },
        );
        let ink = if on {
            Color32::from_rgb(21, 16, 10)
        } else {
            Color32::from_rgb(139, 127, 105)
        };
        pen.text(name, x + w / 2.0, h / 2.0, 19.0, ink, Align2::CENTER_CENTER);
    }
}

fn plate(p: &Painter, rect: Rect, label: &str) {
    p.rect_filled(rect, CornerRadius::ZERO, Color32::from_rgb(27, 24, 20));
    p.text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        FontId::monospace(38.0),
        CREAM,
    );
}
