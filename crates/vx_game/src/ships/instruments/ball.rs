//! The attitude ball: a sky and ground sphere that turns against the ship's fixed symbol, with
//! the pitch ladder, the compass meridians and a mark for north. It shows true pitch and roll.

use std::f32::consts::{PI, TAU};

use egui::{Align2, Color32, FontId, Mesh, Painter, Pos2, Rect, Shape, Stroke, vec2};

use super::{BEZEL, CREAM, GREEN, ORANGE, Readings};

const SKY: Color32 = Color32::from_rgb(226, 214, 186);
const GROUND: Color32 = Color32::from_rgb(46, 40, 35);
const STEPS: usize = 64;
/// Radius of the ball the sizes of marks were drawn for.
const REF_R: f32 = 166.0;

/// A direction as (right, up, ahead) of the ship.
type V = [f32; 3];

fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn comb(a: f32, u: V, b: f32, v: V) -> V {
    [
        a * u[0] + b * v[0],
        a * u[1] + b * v[1],
        a * u[2] + b * v[2],
    ]
}

/// The world seen from the ship: its up and the horizontal directions of the nose and of the
/// starboard side.
struct Sphere {
    up: V,
    nose: V,
    side: V,
    heading: f32,
    c: Pos2,
    r: f32,
}

impl Sphere {
    /// The direction at compass azimuth `az` and elevation `el`, both in radians.
    fn at(&self, az: f32, el: f32) -> V {
        let a = az - self.heading;
        let h = comb(a.cos(), self.nose, a.sin(), self.side);
        comb(el.cos(), h, el.sin(), self.up)
    }

    fn screen(&self, v: V) -> Pos2 {
        self.c + vec2(v[0], -v[1]) * self.r
    }

    /// Strokes the parts of a path on the near half of the ball.
    fn stroke(&self, p: &Painter, path: &[V], st: Stroke) {
        let mut run: Vec<Pos2> = Vec::new();
        for &v in path {
            if v[2] > 0.0 {
                run.push(self.screen(v));
            } else if !run.is_empty() {
                p.add(Shape::line(std::mem::take(&mut run), st));
            }
        }
        if run.len() > 1 {
            p.add(Shape::line(run, st));
        }
    }

    fn arc(&self, az0: f32, az1: f32, el: f32, steps: u32) -> Vec<V> {
        (0..=steps)
            .map(|n| self.at(az0 + (az1 - az0) * n as f32 / steps as f32, el))
            .collect()
    }
}

pub(super) fn draw(p: &Painter, rect: Rect, i: &Readings) {
    let c = rect.center();
    let rim = rect.width() / 2.0;
    let r = rim - 14.0;
    p.rect_filled(rect, egui::CornerRadius::ZERO, BEZEL);
    p.circle_filled(c, rim - 1.0, Color32::from_rgb(24, 21, 18));
    p.circle_filled(c, r, SKY);

    let (pitch, roll) = (i.pitch_rad as f32, i.roll_rad as f32);
    let up = [
        -roll.sin() * pitch.cos(),
        roll.cos() * pitch.cos(),
        pitch.sin(),
    ];
    let (ux, uy, uf) = (up[0], up[1], up[2]);
    let n = ux.hypot(uy);
    // Horizontal nose: the forward axis without its share along up.
    let nose = if n > 1e-4 {
        [-uf * ux / n, -uf * uy / n, (1.0 - uf * uf) / n]
    } else {
        [0.0, 1.0, 0.0]
    };
    let s = Sphere {
        up,
        nose,
        side: cross(up, nose),
        heading: i.heading_rad as f32,
        c,
        r,
    };

    ground(p, &s, n);

    // Compass meridians and the pitch ladder.
    let faint = Color32::from_rgba_unmultiplied(120, 110, 95, 90);
    for m in 0..12 {
        let az = m as f32 * PI / 6.0;
        let path: Vec<V> = (-8..=8)
            .map(|e| s.at(az, e as f32 * 10.0_f32.to_radians()))
            .collect();
        s.stroke(p, &path, Stroke::new(1.5, faint));
    }
    for k in (-8..=8).filter(|&k| k != 0) {
        let half = (if k % 2 != 0 { 8.0_f32 } else { 15.0 }).to_radians();
        let el = (k * 10) as f32 * PI / 180.0;
        let ink = if k > 0 { GROUND } else { SKY };
        let h = s.heading;
        s.stroke(p, &s.arc(h - half, h + half, el, 6), Stroke::new(3.0, ink));
    }
    s.stroke(p, &s.arc(0.0, TAU, 0.0, 120), Stroke::new(6.0, ORANGE));

    // Light on the glass: a vignette and a glint.
    for q in 0..6 {
        let a = 12 + 8 * q;
        p.circle_stroke(
            c,
            r - 2.0 - q as f32 * 3.0,
            Stroke::new(3.0, Color32::from_black_alpha(a as u8)),
        );
    }
    p.add(Shape::convex_polygon(
        (0..24)
            .map(|n| {
                let a = n as f32 / 24.0 * TAU;
                c + vec2(-0.35 * r + a.cos() * 0.5 * r, -0.5 * r + a.sin() * 0.22 * r)
            })
            .collect(),
        Color32::from_white_alpha(18),
        Stroke::NONE,
    ));
    p.circle_stroke(c, rim - 7.0, Stroke::new(14.0, BEZEL));

    north_mark(p, &s);
    ship_symbol(p, c, r);
    heading_box(p, c, r, i.heading_rad);
}

/// Fills the ground side of the disc: the strip between the rim and the horizon.
fn ground(p: &Painter, s: &Sphere, n: f32) {
    let uf = s.up[2];
    if n < 1e-3 {
        if uf < 0.0 {
            p.circle_filled(s.c, s.r, GROUND);
        }
        return;
    }
    let d = [-s.up[1] / n, s.up[0] / n];
    let m = [s.up[0] / n, s.up[1] / n];
    let mut mesh = Mesh::default();
    for k in 0..=STEPS {
        let t = k as f32 / STEPS as f32 * PI;
        let (ct, st) = (t.cos(), t.sin());
        let rim = [ct * d[0] - st * m[0], ct * d[1] - st * m[1]];
        let hor = [ct * d[0] - st * uf * d[1], ct * d[1] + st * uf * d[0]];
        for q in [rim, hor] {
            mesh.colored_vertex(s.c + vec2(q[0], -q[1]) * s.r, GROUND);
        }
        if k > 0 {
            let b = (2 * k) as u32;
            mesh.add_triangle(b - 2, b - 1, b);
            mesh.add_triangle(b - 1, b + 1, b);
        }
    }
    p.add(Shape::mesh(mesh));
}

/// A ring with three ticks on the horizon where north lies; at the rim, dimmer, when behind.
fn north_mark(p: &Painter, s: &Sphere) {
    let v = s.at(0.0, 0.0);
    let (pos, col) = if v[2] > 0.05 {
        (s.screen(v), Color32::from_rgb(47, 174, 98))
    } else {
        let dir = vec2(v[0], -v[1]).normalized();
        (
            s.c + dir * (s.r - 22.0 * s.r / REF_R),
            Color32::from_rgb(30, 90, 55),
        )
    };
    let st = Stroke::new(5.0, col);
    p.circle_stroke(pos, 14.0, st);
    for (a, b) in [
        (vec2(0.0, -14.0), vec2(0.0, -27.0)),
        (vec2(-14.0, 0.0), vec2(-27.0, 0.0)),
        (vec2(14.0, 0.0), vec2(27.0, 0.0)),
    ] {
        p.line_segment([pos + a, pos + b], st);
    }
    p.text(
        pos,
        Align2::CENTER_CENTER,
        "N",
        FontId::monospace(18.0),
        GREEN,
    );
}

fn ship_symbol(p: &Painter, c: Pos2, r: f32) {
    let k = r / 111.0;
    let st = Stroke::new(7.0 * k, ORANGE);
    for sgn in [-1.0_f32, 1.0] {
        p.add(Shape::line(
            vec![
                c + vec2(sgn * 96.0, 0.0) * k,
                c + vec2(sgn * 39.0, 0.0) * k,
                c + vec2(sgn * 39.0, 21.0) * k,
            ],
            st,
        ));
    }
    p.rect_filled(
        Rect::from_center_size(c, vec2(12.0, 12.0) * k),
        egui::CornerRadius::ZERO,
        ORANGE,
    );
}

fn heading_box(p: &Painter, c: Pos2, r: f32, heading_rad: f64) {
    let deg = (heading_rad.to_degrees().rem_euclid(360.0).round() as u32) % 360;
    let k = r / REF_R;
    let r = Rect::from_center_size(c + vec2(0.0, r * 0.6), vec2(150.0, 40.0) * k);
    p.rect_filled(
        r,
        egui::CornerRadius::same(6),
        Color32::from_black_alpha(200),
    );
    p.text(
        r.center(),
        Align2::CENTER_CENTER,
        format!("HDG {deg:03}"),
        FontId::monospace(30.0 * k),
        CREAM,
    );
}
