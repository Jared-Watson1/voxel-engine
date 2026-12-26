//! The hauler's instruments (D90): drawn by the game with an egui painter on the 2048 x 1024 point
//! sheet, one rectangle per screen of [`SCREENS`]. The drawings follow the designer's canvas code.
//! Round instruments fill their rectangle with a dark bezel and draw their own rim.

mod ball;
mod screens;
#[cfg(test)]
mod tests;

use egui::{Align2, Color32, CornerRadius, FontId, Painter, Pos2, Rect, Stroke, vec2};
use glam::DVec3;
use vx_engine::ship::physics::{Controls, ShipState};

use super::cockpit_shell::SCREENS;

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
/// Full scale of the speed dial; red from [`SPEED_RED_M_S`] (the hauler cruises at 90, boosts to 180).
pub const SPEED_MAX_M_S: f64 = 200.0;
pub const SPEED_RED_M_S: f64 = 180.0;
/// Full scale of the height dial's needle; the counter shows more.
pub const HEIGHT_MAX_M: f64 = 400.0;
/// The climb dial reads from minus to plus this.
pub const CLIMB_MAX_M_S: f64 = 10.0;
/// The heading is held while the nose is within this angle of straight up or down.
const VERTICAL_HOLD_RAD: f64 = 5.0 * std::f64::consts::PI / 180.0;
/// What the counters can show.
const HEIGHT_COUNTER_MAX_M: f64 = 99_999.0;

/// What the game knows about the ship besides its state and controls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aux {
    pub fuel_capacity_kg: f64,
    /// The ball turret, 0 drawn in, 1 out (`drive::TURRET`).
    pub turret_out: f64,
    pub door_open: bool,
    /// Engine heat, 0 to 1, from [`HeatEase`].
    pub heat: f64,
}

/// Engine heat: the mean thrust eased over [`HEAT_TIME_S`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HeatEase {
    pub value: f64,
}

impl HeatEase {
    pub fn step(&mut self, mean_thrust: f64, dt_s: f64) {
        let k = 1.0 - (-dt_s / HEAT_TIME_S).exp();
        self.value += (mean_thrust.clamp(0.0, 1.0) - self.value) * k;
    }
}

/// The last heading that was read with the nose clear of the vertical.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HeadingHold {
    pub last_rad: f64,
}

/// Mean share of the greatest thrust over all thrusters.
pub fn mean_thrust(state: &ShipState) -> f64 {
    if state.thrusters.is_empty() {
        return 0.0;
    }
    state.thrusters.iter().map(|t| t.thrust).sum::<f64>() / state.thrusters.len() as f64
}

/// Everything the sheet shows, rounded the way it is read: numbers change in whole steps so the
/// counters do not flicker.
#[derive(Debug, Clone, PartialEq)]
pub struct Readings {
    /// Speed over the ground, whole metres per second.
    pub speed_m_s: f64,
    /// Height over the ground: whole metres, steps of 5 m from 100 m.
    pub height_m: f64,
    /// Whole metres per second, 0 inside a dead band of half a metre per second.
    pub climb_m_s: f64,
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
    /// Mean thrust, as a share.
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
        hold: &mut HeadingHold,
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
            hold.last_rad = nose.dot(east).atan2(nose.dot(north_h));
        }
        let heading = hold.last_rad;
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
        Self {
            speed_m_s: ground_speed.round().min(999.0),
            height_m: hold_height(height_m),
            climb_m_s: if climb.abs() < 0.5 {
                0.0
            } else {
                climb.round().clamp(-99.0, 99.0)
            },
            heat: (aux.heat.clamp(0.0, 1.0) * 100.0).round() / 100.0,
            pitch_rad: tenth_degree(pitch),
            roll_rad: tenth_degree(roll),
            heading_rad: tenth_degree(heading),
            fuel: (fuel * 100.0).round() / 100.0,
            thrust: mean_thrust(state),
            mass_t: state.mass_kg / 1000.0,
            cargo_t: state.cargo_kg / 1000.0,
            engines: controls.engines,
            computer: controls.computer,
            gear_down,
            ball_out: aux.turret_out > 0.5,
            door_open: aux.door_open,
            heavy_load: state.cargo_kg >= HEAVY_CARGO_KG,
        }
    }

    /// The eight warning lights, in the order of the strip: name, on, colour.
    pub fn lights(&self) -> [(&'static str, bool, Color32); 8] {
        let ok = Color32::from_rgb(88, 214, 141);
        let warn = Color32::from_rgb(255, 192, 77);
        let bad = Color32::from_rgb(255, 90, 58);
        [
            ("ENGINES", self.engines, ok),
            ("FLIGHT COMPUTER", self.computer, ok),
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

fn hold_height(h_m: f64) -> f64 {
    let h = h_m.clamp(0.0, HEIGHT_COUNTER_MAX_M);
    if h < 100.0 {
        h.round()
    } else {
        (h / 5.0).round() * 5.0
    }
}

/// Draws the whole sheet. `painter` is in sheet points, origin at the top left of the texture.
pub fn draw(painter: &Painter, i: &Readings) {
    for (name, [l, t, w, h]) in SCREENS {
        let rect = Rect::from_min_size(Pos2::new(l as f32, t as f32), vec2(w as f32, h as f32));
        let p = painter.with_clip_rect(rect);
        match name {
            "ship" => screens::ship(&p, rect, i),
            "map" => screens::map(&p, rect, i),
            "fuel" => screens::fuel(&p, rect, i),
            "ball" => ball::draw(&p, rect, i),
            "speed" => dial(
                &p,
                rect,
                &Dial {
                    label: "SPEED",
                    unit: "METRES / SEC",
                    min: 0.0,
                    max: SPEED_MAX_M_S,
                    red_from: SPEED_RED_M_S,
                    value: i.speed_m_s,
                    num: format!("{:03}", i.speed_m_s as u32),
                },
            ),
            "height" => dial(
                &p,
                rect,
                &Dial {
                    label: "HEIGHT",
                    unit: "METRES",
                    min: 0.0,
                    max: HEIGHT_MAX_M,
                    red_from: 0.85 * HEIGHT_MAX_M,
                    value: i.height_m,
                    num: format!("{:05}", i.height_m as u32),
                },
            ),
            "climb" => dial(
                &p,
                rect,
                &Dial {
                    label: "CLIMB",
                    unit: "METRES / SEC",
                    min: -CLIMB_MAX_M_S,
                    max: CLIMB_MAX_M_S,
                    red_from: 0.7 * CLIMB_MAX_M_S,
                    value: i.climb_m_s,
                    num: format!(
                        "{}{:02}",
                        if i.climb_m_s < 0.0 { '-' } else { '+' },
                        i.climb_m_s.abs() as u32
                    ),
                },
            ),
            "heat" => dial(
                &p,
                rect,
                &Dial {
                    label: "ENGINE",
                    unit: "HEAT %",
                    min: 0.0,
                    max: 100.0,
                    red_from: 85.0,
                    value: i.heat * 100.0,
                    num: format!("{:03}", (i.heat * 100.0).round()),
                },
            ),
            "ann" => annunciators(&p, rect, i),
            "jettison" => plate(
                &p,
                rect,
                "JETTISON CARGO",
                Color32::from_rgb(194, 58, 36),
                30.0,
            ),
            "note" => note(&p, rect),
            "auto" => plate(&p, rect, "AUTO", PLATE, 30.0),
            "gear" => plate(&p, rect, "GEAR", PLATE, 30.0),
            "ball switch" => plate(&p, rect, "BALL", PLATE, 30.0),
            "page" => plate(&p, rect, "SCREEN", PLATE, 30.0),
            "pump" => plate(&p, rect, "PUMP", PLATE, 30.0),
            "cool" => plate(&p, rect, "COOLING", PLATE, 30.0),
            "lamps" => plate(&p, rect, "LAMPS", PLATE, 30.0),
            _ => {}
        }
    }
}

const PLATE: Color32 = Color32::from_rgb(27, 24, 20);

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
    unit: &'static str,
    /// Scale ends, the value from which the ticks are red, and the needle's value (clamped).
    min: f64,
    max: f64,
    red_from: f64,
    value: f64,
    num: String,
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
            R + a.cos() * (R - 38.0),
            R + a.sin() * (R - 38.0),
            17.0,
            CREAM,
            Align2::CENTER_CENTER,
        );
    }
    pen.text(
        d.unit,
        R,
        R * 1.78,
        12.0,
        Color32::from_rgb(184, 169, 136),
        Align2::CENTER_CENTER,
    );
    let z = 24.0;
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
    pen.fill(0.0, 0.0, 1040.0, 40.0, Color32::from_rgb(13, 11, 9));
    let w = 1040.0 / 8.0;
    for (n, (name, on, col)) in i.lights().into_iter().enumerate() {
        let x = n as f32 * w;
        pen.fill(
            x + 3.0,
            4.0,
            w - 6.0,
            32.0,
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
        pen.text(name, x + w / 2.0, 21.0, 12.0, ink, Align2::CENTER_CENTER);
    }
}

fn plate(p: &Painter, rect: Rect, label: &str, bg: Color32, size: f32) {
    p.rect_filled(rect, CornerRadius::ZERO, bg);
    let col = if bg == PLATE {
        CREAM
    } else {
        Color32::from_rgb(255, 243, 223)
    };
    p.text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        FontId::monospace(size),
        col,
    );
}

fn note(p: &Painter, rect: Rect) {
    p.rect_filled(rect, CornerRadius::ZERO, Color32::from_rgb(234, 217, 143));
    let ink = Color32::from_rgb(58, 51, 38);
    for (n, s) in ["LEFT PUMP", "STICKS. HIT IT."].into_iter().enumerate() {
        p.text(
            rect.center() + vec2(0.0, (n as f32 - 0.5) * 54.0),
            Align2::CENTER_CENTER,
            s,
            FontId::monospace(30.0),
            ink,
        );
    }
}
