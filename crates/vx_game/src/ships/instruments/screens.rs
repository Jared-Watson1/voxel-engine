//! The three tube and gauge screens: the amber ship screen, the green course screen and the fuel
//! column. Coordinates are those of the original canvases, scaled by [`Pen`].

use egui::{Align2, Color32, Painter, Rect};

use super::{AMBER, BEZEL, CREAM, GREEN, ORANGE, Pen, Readings, counter};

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
    tube(&mut pen, 285.0, 240.0, Color32::from_rgb(34, 21, 9));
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
    pen.text("MASS", 18.0, 184.0, 18.0, AMBER, Align2::LEFT_CENTER);
    pen.text(
        &format!("{:.1} T", i.mass_t),
        267.0,
        184.0,
        24.0,
        AMBER,
        Align2::RIGHT_CENTER,
    );
    pen.text("CARGO", 18.0, 218.0, 18.0, AMBER, Align2::LEFT_CENTER);
    let cargo = if i.cargo_t > 0.05 {
        format!("{:.1} T", i.cargo_t)
    } else {
        "EMPTY".to_owned()
    };
    pen.text(&cargo, 267.0, 218.0, 24.0, AMBER, Align2::RIGHT_CENTER);
}

/// No orbit exists yet, so the course screen shows the planet and says so, dimly.
pub(super) fn map(p: &Painter, rect: Rect, i: &Readings) {
    let mut pen = Pen::new(p, rect, 320.0);
    tube(&mut pen, 320.0, 258.0, Color32::from_rgb(8, 26, 17));
    let dim = Color32::from_rgb(52, 120, 78);
    pen.text("COURSE", 18.0, 26.0, 20.0, GREEN, Align2::LEFT_CENTER);
    let mode = if i.computer { "AUTO" } else { "BY HAND" };
    pen.text(mode, 302.0, 26.0, 20.0, GREEN, Align2::RIGHT_CENTER);
    let (x, y) = (100.0, 142.0);
    for s in [1.0, 0.62, 0.2] {
        pen.ellipse(x, y, 46.0 * s, 46.0, dim, 2.5);
    }
    for dy in [-24.0, 0.0, 24.0_f32] {
        let r = (46.0 * 46.0 - dy * dy).sqrt();
        pen.ellipse(x, y + dy, r, r * 0.18, dim, 2.5);
    }
    pen.ellipse(x, y, 68.0, 68.0, dim, 2.5);
    pen.text("NO ORBIT", 242.0, 142.0, 24.0, dim, Align2::CENTER_CENTER);
}

pub(super) fn fuel(p: &Painter, rect: Rect, i: &Readings) {
    let pen = Pen::new(p, rect, 208.0);
    pen.fill(0.0, 0.0, 208.0, 245.0, Color32::from_rgb(27, 24, 20));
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
    pen.text("REACH KM", 152.0, 48.0, 15.0, CREAM, Align2::CENTER_CENTER);
    counter(&pen, 152.0 - 4.0 * 26.0 * 0.86 / 2.0, 78.0, "----", 26.0);
    pen.text("MOON", 152.0, 116.0, 15.0, CREAM, Align2::CENTER_CENTER);
    pen.fill(108.0, 128.0, 88.0, 32.0, Color32::from_rgb(58, 48, 36));
    pen.text(
        "--",
        152.0,
        145.0,
        20.0,
        Color32::from_rgb(139, 127, 105),
        Align2::CENTER_CENTER,
    );
    pen.text("THRUST", 152.0, 184.0, 15.0, CREAM, Align2::CENTER_CENTER);
    let lit = (i.thrust * 10.0).round() as usize;
    for n in 0..10 {
        let col = if n < lit {
            AMBER
        } else {
            Color32::from_rgb(58, 48, 36)
        };
        pen.fill(104.0 + n as f32 * 10.0, 196.0, 7.0, 18.0, col);
    }
    pen.text(
        &format!("{:.0} %", i.fuel * 100.0),
        36.0,
        232.0,
        21.0,
        CREAM,
        Align2::CENTER_CENTER,
    );
}
