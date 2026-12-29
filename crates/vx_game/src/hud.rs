//! The game HUD (M2.5): a compass strip with waypoint bearings, the active waypoint, altitude,
//! speed, local solar time and warp, mode and brush, a crosshair, and waypoint markers on screen
//! or at the edge, sighted landmarks as faint marks with their name and distance, the notice of
//! a sighting or a find and the list of landmarks behind L (D70). Drawn with an egui painter on the background layer from values gathered once
//! per frame; the debug overlay is a separate window behind F3.

mod flight;

use egui::{Align, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Shape, Stroke, Vec2};

pub use flight::{FlightHud, Flying};

use crate::pilot::Prompt;
use vx_engine::distance_text;
use vx_engine::geometry::{self, Marker};

/// Degrees of heading the compass strip shows either side of the centre.
const COMPASS_HALF_SPAN_DEG: f64 = 90.0;
const COMPASS_WIDTH_PT: f32 = 480.0;
const COMPASS_HEIGHT_PT: f32 = 34.0;
const TICK_EVERY_DEG: i32 = 15;
const MARGIN_PT: f32 = 16.0;
const CROSSHAIR_PT: f32 = 6.0;
/// Half size of a waypoint marker.
const MARKER_SIZE_PT: f32 = 7.0;
/// Radius of a sighted landmark's ring.
const LANDMARK_RING_PT: f32 = 5.0;

/// Middle of the first prompt under the crosshair, and in the seat over it: under it is the panel.
const PROMPTS_PT: f32 = 46.0;
const PROMPTS_SEATED_PT: f32 = -174.0;
const PROMPT_EVERY_PT: f32 = 32.0;
/// How far the map reaches over the crosshair, in shares of the window's height.
const MAP_TOP: f32 = 0.05;

/// The keys of the pilot's seat.
const PILOT_HELP: &str = "Mouse or A D steer   Alt look around   V view from behind   W S ahead and back   Space C up and down   arrows drift   Shift fast\nR engines   G legs   B ball turret   L lamps   X flight computer   1 2 3 courses   M map   E stand up";

pub struct HudWaypoint {
    pub name: String,
    pub marker: Marker,
    pub bearing_deg: f64,
    pub distance_m: f64,
    pub active: bool,
}

/// A sighted landmark not yet found (D70).
pub struct HudLandmark {
    pub name: String,
    pub marker: Marker,
    pub bearing_deg: f64,
    pub distance_m: f64,
}

/// The newest discovery notice: `fade` runs from 1 when it appears to 0 when it goes.
pub struct HudNotice {
    pub text: String,
    pub found: bool,
    pub fade: f32,
}

/// Values shown in the HUD, gathered once per frame.
pub struct HudData {
    pub mode: &'static str,
    pub grounded: bool,
    pub heading_deg: f64,
    pub speed_m_s: f64,
    /// Fly cruise speed factor from scrolling; shown when it is not 1.
    pub speed_scale: f64,
    /// Height above the terrain.
    pub altitude_m: f64,
    /// Height above the planet's mean radius.
    pub elevation_m: f64,
    pub time_text: String,
    pub warp: f64,
    pub brush: String,
    pub waypoints: Vec<HudWaypoint>,
    /// Sighted landmarks, drawn fainter than the waypoints.
    pub landmarks: Vec<HudLandmark>,
    pub notice: Option<HudNotice>,
    /// The list of sighted and found landmarks, a heading line first, while it is open.
    pub landmark_list: Option<Vec<String>>,
    /// What the keys do now, the next step first.
    pub prompts: Vec<Prompt>,
    /// In a ship: the brush and the help of the keys for walking stay away.
    pub aboard: bool,
    /// The ship stands or swims: time to read the pilot's keys.
    pub on_ground: bool,
    /// In the pilot's seat, whose panel shows the speed and the height.
    pub seated: bool,
    /// The ship is seen from behind.
    pub chasing: bool,
    /// The marks and the strip of a pilot in the air.
    pub flight: Option<FlightHud>,
    /// Where the ship flies by itself, and how far it still is, away from the seat.
    pub course: Option<String>,
    /// The map is held under the crosshair, where the prompts of a walker are otherwise.
    pub map_held: bool,
    pub cursor_captured: bool,
    /// Pixels per egui point, to place markers computed in physical pixels.
    pub pixels_per_point: f32,
    /// A line shown in the middle of the screen while the world is not ready (the planet atlas
    /// building, D31).
    pub status: Option<String>,
}

pub fn draw(ctx: &egui::Context, d: &HudData) {
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Background,
        egui::Id::unique("hud"),
    ));
    let screen = ctx.content_rect();
    let text = Color32::from_rgb(235, 235, 225);
    let dim = Color32::from_rgba_unmultiplied(235, 235, 225, 150);
    let accent = Color32::from_rgb(255, 196, 64);
    let back = Color32::from_black_alpha(96);
    let faint = Color32::from_rgba_unmultiplied(190, 225, 255, 170);
    let font = FontId::proportional(14.0);
    let small = FontId::proportional(12.0);
    let mono = FontId::monospace(14.0);

    // Crosshair.
    let c = screen.center();
    let stroke = Stroke::new(1.5, dim);
    painter.line_segment(
        [c - Vec2::X * CROSSHAIR_PT, c + Vec2::X * CROSSHAIR_PT],
        stroke,
    );
    painter.line_segment(
        [c - Vec2::Y * CROSSHAIR_PT, c + Vec2::Y * CROSSHAIR_PT],
        stroke,
    );

    // Sighted landmarks: a small ring with the name and distance when on screen; off screen
    // only the compass shows them.
    for l in &d.landmarks {
        if let Marker::OnScreen { x_px, y_px } = l.marker {
            let p = Pos2::new(x_px / d.pixels_per_point, y_px / d.pixels_per_point);
            painter.circle_stroke(p, LANDMARK_RING_PT, Stroke::new(1.0, faint));
            painter.text(
                p - Vec2::Y * (LANDMARK_RING_PT + 3.0),
                Align2::CENTER_BOTTOM,
                format!("{} {}", l.name, distance_text(l.distance_m)),
                small.clone(),
                faint,
            );
        }
    }

    // Waypoint markers: a diamond with the name and distance on screen, an arrow at the edge.
    for w in &d.waypoints {
        let colour = if w.active { accent } else { dim };
        let label = format!("{} {}", w.name, distance_text(w.distance_m));
        match w.marker {
            Marker::OnScreen { x_px, y_px } => {
                let p = Pos2::new(x_px / d.pixels_per_point, y_px / d.pixels_per_point);
                let s = MARKER_SIZE_PT;
                painter.add(Shape::convex_polygon(
                    vec![
                        p - Vec2::Y * s,
                        p + Vec2::X * s,
                        p + Vec2::Y * s,
                        p - Vec2::X * s,
                    ],
                    Color32::TRANSPARENT,
                    Stroke::new(1.5, colour),
                ));
                painter.text(
                    p + Vec2::Y * (s + 4.0),
                    Align2::CENTER_TOP,
                    label,
                    small.clone(),
                    colour,
                );
            }
            Marker::OffScreen {
                x_px,
                y_px,
                angle_rad,
            } => {
                let p = Pos2::new(x_px / d.pixels_per_point, y_px / d.pixels_per_point);
                // `angle_rad` is already in the screen's y down frame.
                let dir = Vec2::new(angle_rad.cos(), angle_rad.sin());
                let side = Vec2::new(-dir.y, dir.x);
                let s = MARKER_SIZE_PT;
                painter.add(Shape::convex_polygon(
                    vec![p + dir * s, p - dir * s + side * s, p - dir * s - side * s],
                    colour,
                    Stroke::NONE,
                ));
                if w.active {
                    // The label grows from the arrow's base towards the centre, so it never
                    // covers the arrow or leaves the screen.
                    let align = |d: f32| {
                        if d < -0.3 {
                            Align::Min
                        } else if d > 0.3 {
                            Align::Max
                        } else {
                            Align::Center
                        }
                    };
                    painter.text(
                        p - dir * (s + 4.0),
                        Align2([align(dir.x), align(dir.y)]),
                        label,
                        small.clone(),
                        colour,
                    );
                }
            }
        }
    }

    if let Some(flight) = &d.flight {
        flight.draw(&painter, screen, d.pixels_per_point);
    }

    // Compass strip at the top centre.
    let strip = Rect::from_center_size(
        Pos2::new(c.x, screen.top() + MARGIN_PT + 0.5 * COMPASS_HEIGHT_PT),
        Vec2::new(COMPASS_WIDTH_PT, COMPASS_HEIGHT_PT),
    );
    painter.rect_filled(strip, CornerRadius::same(4), back);
    let px_per_deg = COMPASS_WIDTH_PT / (2.0 * COMPASS_HALF_SPAN_DEG as f32);
    let first = ((d.heading_deg - COMPASS_HALF_SPAN_DEG) / f64::from(TICK_EVERY_DEG)).ceil() as i32;
    let last = ((d.heading_deg + COMPASS_HALF_SPAN_DEG) / f64::from(TICK_EVERY_DEG)).floor() as i32;
    for k in first..=last {
        let deg = k * TICK_EVERY_DEG;
        let x = strip.center().x + ((f64::from(deg) - d.heading_deg) as f32) * px_per_deg;
        let cardinal = match deg.rem_euclid(360) {
            0 => Some("N"),
            90 => Some("E"),
            180 => Some("S"),
            270 => Some("W"),
            _ => None,
        };
        let (height, colour) = if cardinal.is_some() {
            (10.0, text)
        } else if deg.rem_euclid(45) == 0 {
            (7.0, text)
        } else {
            (4.0, dim)
        };
        painter.line_segment(
            [
                Pos2::new(x, strip.top() + 2.0),
                Pos2::new(x, strip.top() + 2.0 + height),
            ],
            Stroke::new(1.0, colour),
        );
        if let Some(name) = cardinal {
            painter.text(
                Pos2::new(x, strip.bottom() - 3.0),
                Align2::CENTER_BOTTOM,
                name,
                font.clone(),
                colour,
            );
        } else if deg.rem_euclid(45) == 0 {
            painter.text(
                Pos2::new(x, strip.bottom() - 3.0),
                Align2::CENTER_BOTTOM,
                deg.rem_euclid(360).to_string(),
                small.clone(),
                dim,
            );
        }
    }
    for l in &d.landmarks {
        let turn = geometry::turn_deg(d.heading_deg, l.bearing_deg);
        let clamped = turn.clamp(-COMPASS_HALF_SPAN_DEG, COMPASS_HALF_SPAN_DEG);
        let x = strip.center().x + clamped as f32 * px_per_deg;
        painter.circle_stroke(
            Pos2::new(x, strip.bottom() - 4.0),
            3.0,
            Stroke::new(1.0, faint),
        );
    }
    for w in &d.waypoints {
        let turn = geometry::turn_deg(d.heading_deg, w.bearing_deg);
        let clamped = turn.clamp(-COMPASS_HALF_SPAN_DEG, COMPASS_HALF_SPAN_DEG);
        let x = strip.center().x + clamped as f32 * px_per_deg;
        let colour = if w.active { accent } else { dim };
        let top = Pos2::new(x, strip.top() + 1.0);
        painter.add(Shape::convex_polygon(
            vec![
                top + Vec2::Y * 6.0,
                top + Vec2::new(-4.0, 0.0),
                top + Vec2::new(4.0, 0.0),
            ],
            colour,
            Stroke::NONE,
        ));
    }
    // The needle and the heading number.
    painter.line_segment(
        [
            Pos2::new(strip.center().x, strip.top()),
            Pos2::new(strip.center().x, strip.bottom()),
        ],
        Stroke::new(1.5, accent),
    );
    painter.text(
        Pos2::new(strip.center().x, strip.bottom() + 4.0),
        Align2::CENTER_TOP,
        format!("{:03.0}", d.heading_deg.rem_euclid(360.0)),
        mono.clone(),
        text,
    );

    // A text on a dark backing, around `p`.
    let backed = |p: Pos2, line: &str, size: f32, colour: Color32| {
        let galley = painter.layout(
            line.to_owned(),
            FontId::proportional(size),
            colour,
            f32::INFINITY,
        );
        let rect = galley.rect.translate(p - galley.rect.center());
        painter.rect_filled(rect.expand2(Vec2::new(12.0, 6.0)), 4.0, back);
        painter.galley(rect.min, galley, colour);
    };

    if let Some(course) = &d.course {
        backed(strip.center_bottom() + Vec2::Y * 40.0, course, 18.0, text);
    }

    if let Some(n) = &d.notice {
        let alpha = (n.fade * 4.0).min(1.0);
        let colour = if n.found { accent } else { faint };
        let colour = colour.gamma_multiply(alpha);
        let size = if n.found { 22.0 } else { 16.0 };
        let under_course = if d.course.is_some() { 8.0 } else { 0.0 };
        let p = Pos2::new(c.x, strip.bottom() + 52.0 + under_course);
        let galley = painter.layout_no_wrap(n.text.clone(), FontId::proportional(size), colour);
        let rect = galley
            .rect
            .translate(p - galley.rect.center_top())
            .expand(6.0);
        painter.rect_filled(rect, 4.0, back.gamma_multiply(alpha));
        painter.galley(rect.min + Vec2::splat(6.0), galley, colour);
    }

    if let Some(lines) = &d.landmark_list {
        let top_right = Pos2::new(screen.right() - MARGIN_PT, screen.top() + MARGIN_PT);
        let width = lines
            .iter()
            .map(|l| {
                painter
                    .layout_no_wrap(l.clone(), small.clone(), text)
                    .rect
                    .width()
            })
            .fold(0.0, f32::max);
        let line_h = 16.0;
        let rect = Rect::from_min_size(
            top_right - Vec2::new(width + 12.0, 0.0),
            Vec2::new(width + 12.0, lines.len() as f32 * line_h + 8.0),
        );
        painter.rect_filled(rect, CornerRadius::same(4), back);
        for (i, line) in lines.iter().enumerate() {
            let colour = if i == 0 {
                text
            } else if line.starts_with("found") {
                accent
            } else {
                faint
            };
            painter.text(
                rect.min + Vec2::new(6.0, 4.0 + i as f32 * line_h),
                Align2::LEFT_TOP,
                line,
                small.clone(),
                colour,
            );
        }
    }

    if let Some(status) = &d.status {
        let p = screen.center() + Vec2::Y * 40.0;
        let galley = painter.layout_no_wrap(status.clone(), font.clone(), text);
        let rect = galley.rect.translate(p - galley.rect.center()).expand(6.0);
        painter.rect_filled(rect, 4.0, back);
        painter.galley(rect.min + Vec2::splat(6.0), galley, text);
    }

    for (i, prompt) in d.prompts.iter().enumerate() {
        let mut p = c + Vec2::Y * prompt_pt(d.seated || d.map_held, i);
        if d.map_held {
            p.y -= clear_of_map_pt(screen.height());
        }
        let line = match prompt.key {
            Some(key) => format!("{key}   {}", prompt.text),
            None => prompt.text.clone(),
        };
        backed(p, &line, 18.0, text);
    }

    // Bottom left: mode, speed, altitude. Bottom right: time and warp, brush.
    let line_h = 18.0;
    let left = Pos2::new(screen.left() + MARGIN_PT, screen.bottom() - MARGIN_PT);
    let mode = if d.mode == "walk" && !d.grounded {
        "walk (airborne)".to_string()
    } else {
        d.mode.to_string()
    };
    let lines_left = if d.seated {
        Vec::new()
    } else {
        vec![
            mode,
            speed_line(d.speed_m_s, d.speed_scale),
            format!(
                "alt {}  elev {}",
                distance_text(d.altitude_m),
                distance_text(d.elevation_m)
            ),
        ]
    };
    for (i, line) in lines_left.iter().rev().enumerate() {
        painter.text(
            left - Vec2::Y * (i as f32 * line_h),
            Align2::LEFT_BOTTOM,
            line,
            mono.clone(),
            text,
        );
    }
    let right = Pos2::new(screen.right() - MARGIN_PT, screen.bottom() - MARGIN_PT);
    let warp = if d.warp == 0.0 {
        "paused".to_string()
    } else {
        format!("{}x", d.warp)
    };
    let mut lines_right = vec![format!("{} local, {warp}", d.time_text)];
    if !d.aboard {
        lines_right.push(format!("brush {}", d.brush));
    }
    for (i, line) in lines_right.iter().rev().enumerate() {
        painter.text(
            right - Vec2::Y * (i as f32 * line_h),
            Align2::RIGHT_BOTTOM,
            line,
            mono.clone(),
            text,
        );
    }

    // Active waypoint under the compass, and the key help.
    if let Some(w) = d.waypoints.iter().find(|w| w.active) {
        painter.text(
            Pos2::new(strip.center().x, strip.bottom() + 24.0),
            Align2::CENTER_TOP,
            format!(
                "{}  {}  bearing {:03.0}",
                w.name,
                distance_text(w.distance_m),
                w.bearing_deg
            ),
            small.clone(),
            accent,
        );
    }
    if d.seated {
        // Between the crosshair and the panel, which it would cover further down. From behind the
        // ship is there.
        if d.on_ground && !d.map_held && !d.chasing {
            backed(c + Vec2::Y * 30.0, PILOT_HELP, 12.0, dim);
        }
    } else if !d.aboard {
        let help = if d.cursor_captured {
            "Esc releases the mouse. V fly/walk, M map, N waypoint, Tab next, Backspace remove, L landmarks, H hud, F3 overlay"
        } else {
            "Click to capture the mouse. V fly/walk, M map, N waypoint, Tab next, Backspace remove, L landmarks, H hud, F3 overlay"
        };
        painter.text(
            Pos2::new(c.x, screen.bottom() - MARGIN_PT),
            Align2::CENTER_BOTTOM,
            help,
            small,
            dim,
        );
    }
}

/// The middle of the prompt `i`, down from the crosshair. In the seat the prompts lie `over` the
/// crosshair, since the panel is under it.
fn prompt_pt(over: bool, i: usize) -> f32 {
    let first = if over { PROMPTS_SEATED_PT } else { PROMPTS_PT };
    first + PROMPT_EVERY_PT * i as f32
}

/// How much higher the prompts begin over the map in a high window, where it reaches further up.
fn clear_of_map_pt(height_pt: f32) -> f32 {
    let last_pt = prompt_pt(true, crate::pilot::MOST_PROMPTS - 1) + 0.5 * PROMPT_EVERY_PT;
    (MAP_TOP * height_pt + last_pt).max(0.0)
}

fn speed_line(m_s: f64, scale: f64) -> String {
    let text = speed_text(m_s);
    if (scale - 1.0).abs() > 0.01 {
        format!("{text} x{scale:.2}")
    } else {
        text
    }
}

fn speed_text(m_s: f64) -> String {
    if m_s >= 1000.0 {
        format!("{:.1} km/s", m_s / 1000.0)
    } else {
        format!("{m_s:.1} m/s")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_prompt_reaches_the_crosshair() {
        let last = prompt_pt(true, crate::pilot::MOST_PROMPTS - 1);
        assert!(last + 0.5 * PROMPT_EVERY_PT < -2.0 * CROSSHAIR_PT);
        assert!(prompt_pt(false, 0) - 0.5 * PROMPT_EVERY_PT > 2.0 * CROSSHAIR_PT);
    }

    #[test]
    fn no_prompt_reaches_the_map() {
        for height_pt in [360.0, 540.0, 1080.0, 1440.0] {
            let last = prompt_pt(true, crate::pilot::MOST_PROMPTS - 1) + 0.5 * PROMPT_EVERY_PT;
            assert!(last - clear_of_map_pt(height_pt) <= -MAP_TOP * height_pt);
        }
        assert_eq!(clear_of_map_pt(540.0), 0.0);
    }

    #[test]
    fn speeds_pick_their_unit() {
        assert_eq!(speed_text(4.0), "4.0 m/s");
        assert_eq!(speed_text(2500.0), "2.5 km/s");
        assert_eq!(speed_line(4.0, 1.005), "4.0 m/s");
        assert_eq!(speed_line(4.0, 1.25), "4.0 m/s x1.25");
    }
}
