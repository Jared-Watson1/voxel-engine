//! The three tube and gauge screens: the amber ship screen, the green course screen and the fuel
//! column. Coordinates are those of the original canvases, scaled by [`Pen`].

use egui::{Align2, Color32, Painter, Rect};

use vx_engine::ship::physics::FlightMode;

use super::{
    AMBER, BEZEL, CREAM, Chart, GREEN, LOW_FUEL, ORANGE, Pen, Readings, counter, time, way,
};

/// What is there but does not count now.
pub(super) const DIM: Color32 = Color32::from_rgb(52, 120, 78);

/// Dark glass with a glow in the colour of the tube and fine scan lines.
fn tube(pen: &mut Pen, w: f32, h: f32, glass: Color32) {
    pen.fill(0.0, 0.0, w, h, BEZEL);
    pen.round_fill(0.0, 0.0, w, h, 26.0, Color32::from_rgb(6, 5, 4));
    pen.round_fill(10.0, 10.0, w - 20.0, h - 20.0, 20.0, glass);
    pen.round_fill(40.0, 34.0, w - 80.0, h - 68.0, 24.0, glass);
    pen.glow = true;
    let mut y = 14.0;
    while y < h - 14.0 {
        pen.fill(10.0, y, w - 20.0, 1.6, Color32::from_black_alpha(66));
        y += 4.0;
    }
}

pub(super) fn ship(p: &Painter, rect: Rect, i: &Readings) {
    let mut pen = Pen::new(p, rect, 285.0);
    tube(&mut pen, 285.0, 241.0, Color32::from_rgb(34, 21, 9));
    pen.text("SHIP", 18.0, 26.0, 20.0, AMBER, Align2::LEFT_CENTER);
    pen.text("HULL OK", 267.0, 26.0, 20.0, AMBER, Align2::RIGHT_CENTER);
    let hull = [
        (26.0, 104.0),
        (44.0, 72.0),
        (80.0, 62.0),
        (238.0, 62.0),
        (262.0, 78.0),
        (262.0, 118.0),
        (238.0, 130.0),
        (60.0, 130.0),
    ];
    pen.path(&hull, AMBER, 2.5, true);
    for x in [84.0, 130.0, 154.0, 226.0] {
        pen.path(&[(x, 62.0), (x, 130.0)], AMBER, 2.5, false);
    }
    if i.cargo_t > 0.05 {
        for (x, y) in [
            (160.0, 108.0),
            (182.0, 108.0),
            (204.0, 108.0),
            (160.0, 86.0),
            (182.0, 86.0),
        ] {
            pen.fill(x, y, 18.0, 18.0, AMBER);
        }
    }
    if i.ball_out {
        pen.ellipse(142.0, 140.0, 10.0, 10.0, AMBER, 2.5);
        pen.path(&[(134.0, 146.0), (108.0, 152.0)], AMBER, 2.5, false);
    }
    if i.gear_down {
        for x in [66.0, 214.0] {
            pen.path(&[(x, 130.0), (x, 152.0)], AMBER, 2.5, false);
            pen.path(&[(x - 10.0, 152.0), (x + 10.0, 152.0)], AMBER, 2.5, false);
        }
    }
    pen.text("MASS", 18.0, 178.0, 21.0, AMBER, Align2::LEFT_CENTER);
    pen.text(
        &format!("{:.1} T", i.mass_t),
        267.0,
        178.0,
        28.0,
        AMBER,
        Align2::RIGHT_CENTER,
    );
    pen.text("CARGO", 18.0, 212.0, 21.0, AMBER, Align2::LEFT_CENTER);
    let cargo = if i.cargo_t > 0.05 {
        format!("{:.1} T", i.cargo_t)
    } else {
        "EMPTY".to_owned()
    };
    pen.text(&cargo, 267.0, 212.0, 28.0, AMBER, Align2::RIGHT_CENTER);
}

/// The course that the ship flies, else its orbit, else that there is none. Beside it the
/// planet with the marks of the map, or a sign for it until its picture is made.
pub(super) fn map(p: &Painter, rect: Rect, i: &Readings, chart: &Chart) {
    let mut pen = Pen::new(p, rect, 320.0);
    tube(&mut pen, 320.0, 271.0, Color32::from_rgb(8, 26, 17));
    let text = course_text(i);
    pen.text("COURSE", 18.0, 28.0, 22.0, GREEN, Align2::LEFT_CENTER);
    pen.text(text.by, 302.0, 28.0, 22.0, GREEN, Align2::RIGHT_CENTER);

    let round = i.mode == FlightMode::Orbit || i.course.is_some();
    let (x, y) = (74.0, 106.0);
    if !chart.draw(&pen, x, y) {
        sign(&pen, x, y, round);
    }
    let name = if text.name.len() > 5 { 24.0 } else { 40.0 };
    let col = if round { GREEN } else { DIM };
    pen.text(&text.name, 302.0, 86.0, name, col, Align2::RIGHT_CENTER);
    pen.text(text.phase, 302.0, 126.0, 24.0, GREEN, Align2::RIGHT_CENTER);
    if let Some(percent) = text.done_percent {
        bar(&pen, percent, DIM);
    }
    for (n, (label, value)) in text.rows.iter().enumerate() {
        let y = 186.0 + 40.0 * n as f32;
        pen.text(label, 18.0, y, 22.0, GREEN, Align2::LEFT_CENTER);
        pen.text(value, 302.0, y, 30.0, GREEN, Align2::RIGHT_CENTER);
    }
}

/// A planet of wires and a ring for its orbits.
fn sign(pen: &Pen, x: f32, y: f32, round: bool) {
    for s in [1.0, 0.62, 0.2] {
        pen.ellipse(x, y, 36.0 * s, 36.0, DIM, 2.5);
    }
    for dy in [-19.0, 0.0, 19.0_f32] {
        let r = (36.0 * 36.0 - dy * dy).sqrt();
        pen.ellipse(x, y + dy, r, r * 0.18, DIM, 2.5);
    }
    let col = if round { GREEN } else { DIM };
    pen.ellipse(x, y, 52.0, 52.0, col, 2.5);
    if round {
        pen.disc(x + 45.0, y - 26.0, 6.0, GREEN);
    }
}

/// How much of a course is done, under its name and beside the planet.
fn bar(pen: &Pen, percent: u8, frame: Color32) {
    let (x, y, w, h) = (140.0, 146.0, 90.0, 14.0);
    let corners = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)];
    pen.path(&corners, frame, 2.0, true);
    if percent > 0 {
        let done = (w - 6.0) * f32::from(percent) / 100.0;
        pen.fill(x + 3.0, y + 3.0, done, h - 6.0, GREEN);
    }
    let text = format!("{percent} %");
    pen.text(&text, 302.0, y + 0.5 * h, 20.0, GREEN, Align2::RIGHT_CENTER);
}

/// What the green screen says.
#[derive(Debug, Clone, PartialEq, Default)]
pub(super) struct CourseText {
    /// Who flies.
    pub by: &'static str,
    pub name: String,
    pub phase: &'static str,
    /// `None` without a bar.
    pub done_percent: Option<u8>,
    pub rows: Vec<(&'static str, String)>,
}

pub(super) fn course_text(i: &Readings) -> CourseText {
    let (by, name) = match i.mode {
        FlightMode::Orbit => ("BY ITSELF", "ORBIT"),
        FlightMode::Docked => ("HELD", "DOCKED"),
        _ => ("BY HAND", "NO COURSE"),
    };
    if let Some(course) = &i.course {
        return CourseText {
            by: if course.has_arrived() { by } else { "AUTO" },
            name: course.name.into(),
            phase: course.phase,
            done_percent: Some(course.left.map_or(0, |left| left.done_percent)),
            rows: course.left.map_or_else(Vec::new, |left| {
                vec![("WAY", way(left.way_m)), ("TIME", time(left.time_s))]
            }),
        };
    }
    let mut rows = Vec::new();
    if let Some(orbit) = i.orbit.filter(|_| i.mode == FlightMode::Orbit) {
        rows.push(("HEIGHT", way(orbit.height_m)));
        rows.push(("PERIOD", time(orbit.period_s)));
    } else if let Some(lowest_m) = i.lowest_point_m {
        let lowest = if lowest_m > 0.0 {
            way(lowest_m)
        } else {
            "GROUND".into()
        };
        rows.push(("LOWEST", lowest));
    }
    CourseText {
        by,
        name: name.into(),
        phase: "",
        done_percent: None,
        rows,
    }
}

pub(super) fn fuel(p: &Painter, rect: Rect, i: &Readings) {
    let pen = Pen::new(p, rect, 208.0);
    pen.fill(0.0, 0.0, 208.0, 268.0, Color32::from_rgb(27, 24, 20));
    pen.text("FUEL", 36.0, 20.0, 17.0, CREAM, Align2::CENTER_CENTER);
    pen.fill(18.0, 36.0, 36.0, 176.0, Color32::from_rgb(12, 10, 8));
    for n in 0..=10 {
        let col = if n > 8 { ORANGE } else { CREAM };
        pen.fill(
            58.0,
            38.0 + n as f32 * 17.0,
            if n % 5 != 0 { 9.0 } else { 18.0 },
            3.0,
            col,
        );
    }
    pen.text("F", 88.0, 40.0, 16.0, CREAM, Align2::CENTER_CENTER);
    pen.text("E", 88.0, 208.0, 16.0, ORANGE, Align2::CENTER_CENTER);
    let y = 36.0 + 176.0 * (1.0 - i.fuel as f32);
    pen.fill(18.0, y, 36.0, 212.0 - y, Color32::from_rgb(255, 169, 77));
    pen.fill(18.0, y, 8.0, 212.0 - y, Color32::from_rgb(122, 61, 16));
    pen.fill(14.0, y - 3.0, 44.0, 5.0, CREAM);
    pen.text("KG", 152.0, 48.0, 17.0, CREAM, Align2::CENTER_CENTER);
    let kg = format!("{:05}", i.fuel_kg);
    counter(&pen, 152.0 - 5.0 * 22.0 * 0.86 / 2.0, 78.0, &kg, 22.0);
    let (word, col) = if i.fuel_kg <= 0.0 {
        ("DRY", Color32::from_rgb(255, 90, 58))
    } else if i.fuel < LOW_FUEL {
        ("LOW", Color32::from_rgb(255, 192, 77))
    } else {
        ("OK", Color32::from_rgb(63, 166, 107))
    };
    pen.fill(108.0, 112.0, 88.0, 38.0, col);
    let ink = Color32::from_rgb(12, 20, 14);
    pen.text(word, 152.0, 131.0, 24.0, ink, Align2::CENTER_CENTER);
    pen.text("THRUST", 152.0, 188.0, 17.0, CREAM, Align2::CENTER_CENTER);
    let lit = (i.thrust * 10.0).round() as usize;
    for n in 0..10 {
        let col = if n < lit {
            AMBER
        } else {
            Color32::from_rgb(58, 48, 36)
        };
        pen.fill(104.0 + n as f32 * 10.0, 206.0, 7.0, 24.0, col);
    }
    pen.text(
        &format!("{:.0} %", i.fuel * 100.0),
        40.0,
        240.0,
        26.0,
        CREAM,
        Align2::CENTER_CENTER,
    );
}
