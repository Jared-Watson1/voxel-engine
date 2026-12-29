//! What a pilot sees of the flight over the view (D112): where the nose points, where the ship
//! goes, and from behind the ship, where no panel is, a strip with the speed, the height and the
//! fuel.

use egui::{Align2, Color32, CornerRadius, FontId, Painter, Pos2, Rect, Stroke, Vec2};
use glam::DVec3;
use vx_engine::distance_text;
use vx_engine::geometry::Marker;

use super::{MARGIN_PT, speed_text};

/// Slower than this a ship goes nowhere in particular.
const MOVES_M_S: f64 = 3.0;
const NOSE_PT: f32 = 8.0;
const RING_PT: f32 = 7.0;
const TICK_PT: f32 = 6.0;
const STRIP_PT: Vec2 = Vec2::new(360.0, 34.0);

const NOSE: Color32 = Color32::from_rgb(235, 235, 225);
const WAY: Color32 = Color32::from_rgb(141, 255, 176);

/// The ship as it flies, in the body fixed frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Flying {
    pub nose: DVec3,
    pub velocity_m_s: DVec3,
    pub height_m: f64,
    /// Share of the tank that is full.
    pub fuel: f64,
}

pub struct FlightHud {
    pub nose: Marker,
    pub motion: Option<Marker>,
    pub strip: Option<Strip>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Strip {
    pub speed_m_s: f64,
    pub height_m: f64,
    pub fuel: f64,
}

impl FlightHud {
    /// `project` places a direction on the screen.
    pub fn new(ship: &Flying, is_chasing: bool, project: impl Fn(DVec3) -> Marker) -> Self {
        let speed_m_s = ship.velocity_m_s.length();
        Self {
            nose: project(ship.nose),
            motion: (speed_m_s >= MOVES_M_S).then(|| project(ship.velocity_m_s / speed_m_s)),
            strip: is_chasing.then_some(Strip {
                speed_m_s,
                height_m: ship.height_m,
                fuel: ship.fuel,
            }),
        }
    }

    pub fn draw(&self, painter: &Painter, screen: Rect, pixels_per_point: f32) {
        if let Some(p) = place(self.nose, pixels_per_point) {
            let foot = p + Vec2::Y * NOSE_PT;
            let side = Vec2::X * NOSE_PT;
            painter.line(vec![foot - side, p, foot + side], Stroke::new(2.0, NOSE));
        }
        if let Some(p) = self.motion.and_then(|m| place(m, pixels_per_point)) {
            let stroke = Stroke::new(1.5, WAY);
            painter.circle_stroke(p, RING_PT, stroke);
            for way in [-Vec2::X, Vec2::X, -Vec2::Y] {
                let ends = [p + way * RING_PT, p + way * (RING_PT + TICK_PT)];
                painter.line_segment(ends, stroke);
            }
        }
        if let Some(strip) = &self.strip {
            strip.draw(painter, screen);
        }
    }
}

impl Strip {
    fn texts(&self) -> [String; 3] {
        [
            speed_text(self.speed_m_s),
            distance_text(self.height_m),
            format!("fuel {:.0} %", (self.fuel * 100.0).floor()),
        ]
    }

    fn draw(&self, painter: &Painter, screen: Rect) {
        let rect = strip_rect(screen);
        painter.rect_filled(rect, CornerRadius::same(4), Color32::from_black_alpha(96));
        let texts = self.texts();
        let wide = rect.width() / texts.len() as f32;
        for (i, text) in texts.into_iter().enumerate() {
            let middle = Pos2::new(rect.left() + (i as f32 + 0.5) * wide, rect.center().y);
            let font = FontId::monospace(16.0);
            painter.text(middle, Align2::CENTER_CENTER, text, font, NOSE);
        }
    }
}

/// Where a mark is drawn, in points: one off the screen is not.
fn place(marker: Marker, pixels_per_point: f32) -> Option<Pos2> {
    match marker {
        Marker::OnScreen { x_px, y_px } => {
            Some(Pos2::new(x_px / pixels_per_point, y_px / pixels_per_point))
        }
        Marker::OffScreen { .. } => None,
    }
}

/// At the bottom, under the ship.
fn strip_rect(screen: Rect) -> Rect {
    let middle = Pos2::new(
        screen.center().x,
        screen.bottom() - MARGIN_PT - 0.5 * STRIP_PT.y,
    );
    Rect::from_center_size(middle, STRIP_PT)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hud::{PROMPT_EVERY_PT, clear_of_map_pt, prompt_pt};
    use crate::pilot::MOST_PROMPTS;

    const SHIP: Flying = Flying {
        nose: DVec3::X,
        velocity_m_s: DVec3::new(0.0, 0.0, 120.0),
        height_m: 340.0,
        fuel: 0.876,
    };

    /// Tells the directions it is asked for by their place.
    fn seen(dir: DVec3) -> Marker {
        Marker::OnScreen {
            x_px: dir.x as f32,
            y_px: dir.z as f32,
        }
    }

    #[test]
    fn the_motion_mark_needs_a_motion() {
        let hud = FlightHud::new(&SHIP, false, seen);
        assert_eq!(hud.nose, seen(DVec3::X));
        assert_eq!(hud.motion, Some(seen(DVec3::Z)));
        for (m_s, is_shown) in [(0.0, false), (2.9, false), (3.1, true)] {
            let ship = Flying {
                velocity_m_s: DVec3::Z * m_s,
                ..SHIP
            };
            let hud = FlightHud::new(&ship, false, seen);
            assert_eq!(hud.motion.is_some(), is_shown, "{m_s} m/s");
        }
    }

    #[test]
    fn marks_off_the_screen_are_not_drawn() {
        let on = Marker::OnScreen {
            x_px: 300.0,
            y_px: 100.0,
        };
        assert_eq!(place(on, 2.0), Some(Pos2::new(150.0, 50.0)));
        let off = Marker::OffScreen {
            x_px: 300.0,
            y_px: 100.0,
            angle_rad: 0.0,
        };
        assert_eq!(place(off, 2.0), None);
    }

    #[test]
    fn the_strip_shows_only_from_behind() {
        assert_eq!(FlightHud::new(&SHIP, false, seen).strip, None);
        let strip = FlightHud::new(&SHIP, true, seen).strip.unwrap();
        assert_eq!(strip.texts(), ["120.0 m/s", "340 m", "fuel 87 %"]);
    }

    #[test]
    fn the_strip_and_the_prompts_do_not_meet() {
        for height_pt in [360.0, 540.0, 1080.0, 1440.0] {
            let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1.6 * height_pt, height_pt));
            let strip = strip_rect(screen);
            assert!(screen.contains_rect(strip));
            for clear_pt in [0.0, clear_of_map_pt(height_pt)] {
                let last = screen.center().y + prompt_pt(true, MOST_PROMPTS - 1) - clear_pt;
                assert!(last + 0.5 * PROMPT_EVERY_PT < strip.top());
            }
        }
    }
}
