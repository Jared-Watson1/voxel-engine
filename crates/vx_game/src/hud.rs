//! The game HUD (M2.5): a compass strip with waypoint bearings, the active waypoint, altitude,
//! speed, local solar time and warp, mode and brush, a crosshair, and waypoint markers on screen
//! or at the edge. Drawn with an egui painter on the background layer from values gathered once
//! per frame; the debug overlay is a separate window behind F3.

use egui::{Align, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Shape, Stroke, Vec2};

use crate::nav::Marker;

/// Degrees of heading the compass strip shows either side of the centre.
const COMPASS_HALF_SPAN_DEG: f64 = 90.0;
const COMPASS_WIDTH_PT: f32 = 480.0;
const COMPASS_HEIGHT_PT: f32 = 34.0;
const TICK_EVERY_DEG: i32 = 15;
const MARGIN_PT: f32 = 16.0;
const CROSSHAIR_PT: f32 = 6.0;
/// Half size of a waypoint marker.
const MARKER_SIZE_PT: f32 = 7.0;

pub struct HudWaypoint {
    pub name: String,
    pub marker: Marker,
    pub bearing_deg: f64,
    pub distance_m: f64,
    pub active: bool,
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
    for w in &d.waypoints {
        let turn = crate::nav::turn_deg(d.heading_deg, w.bearing_deg);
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

    if let Some(status) = &d.status {
        let p = screen.center() + Vec2::Y * 40.0;
        let galley = painter.layout_no_wrap(status.clone(), font.clone(), text);
        let rect = galley.rect.translate(p - galley.rect.center()).expand(6.0);
        painter.rect_filled(rect, 4.0, back);
        painter.galley(rect.min + Vec2::splat(6.0), galley, text);
    }

    // Bottom left: mode, speed, altitude. Bottom right: time and warp, brush.
    let line_h = 18.0;
    let left = Pos2::new(screen.left() + MARGIN_PT, screen.bottom() - MARGIN_PT);
    let mode = if d.mode == "walk" && !d.grounded {
        "walk (airborne)".to_string()
    } else {
        d.mode.to_string()
    };
    let lines_left = [
        mode,
        speed_line(d.speed_m_s, d.speed_scale),
        format!(
            "alt {}  elev {}",
            distance_text(d.altitude_m),
            distance_text(d.elevation_m)
        ),
    ];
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
    let lines_right = [
        format!("{} local, {warp}", d.time_text),
        format!("brush {}", d.brush),
    ];
    for (i, line) in lines_right.iter().rev().enumerate() {
        painter.text(
            right - Vec2::Y * (i as f32 * line_h),
            Align2::RIGHT_BOTTOM,
            line,
            mono.clone(),
            text,
        );
    }

    // Active waypoint under the compass, and the key help at the bottom centre.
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
    let help = if d.cursor_captured {
        "Esc releases the mouse. V fly/walk, N waypoint, Tab next, Backspace remove, H hud, F3 overlay"
    } else {
        "Click to capture the mouse. V fly/walk, N waypoint, Tab next, Backspace remove, H hud, F3 overlay"
    };
    painter.text(
        Pos2::new(c.x, screen.bottom() - MARGIN_PT),
        Align2::CENTER_BOTTOM,
        help,
        small,
        dim,
    );
}

pub fn distance_text(m: f64) -> String {
    if m.abs() >= 10_000.0 {
        format!("{:.1} km", m / 1000.0)
    } else if m.abs() >= 1000.0 {
        format!("{:.2} km", m / 1000.0)
    } else {
        format!("{m:.0} m")
    }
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
    fn distances_pick_their_unit() {
        assert_eq!(distance_text(12.4), "12 m");
        assert_eq!(distance_text(1234.0), "1.23 km");
        assert_eq!(distance_text(123_456.0), "123.5 km");
        assert_eq!(speed_text(4.0), "4.0 m/s");
        assert_eq!(speed_text(2500.0), "2.5 km/s");
        assert_eq!(speed_line(4.0, 1.005), "4.0 m/s");
        assert_eq!(speed_line(4.0, 1.25), "4.0 m/s x1.25");
    }
}
