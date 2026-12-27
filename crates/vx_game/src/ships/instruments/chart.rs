//! The planet on the green screen with the marks of the map (D104): the same places, in the light
//! of the tube.

use egui::{Color32, ColorImage, Context, Rect, Shape, Stroke, TextureHandle, TextureOptions};
use glam::{DQuat, DVec3, Quat, Vec3};
use vx_engine::hologram::{HologramMap, MarkShape, squeezed, turned_to};
use vx_worldgen::surface_map::surface_map_texel_of;

use super::screens::DIM;
use super::{GREEN, Pen};
use crate::map::Contents;

/// Of the planet, in points of the screen's canvas.
const RADIUS: f32 = 36.0;
/// Across the planet's picture.
const TEXELS: usize = 72;
/// A texel in radii of the planet: what moves by less does not show.
const TEXEL: f32 = 2.0 / TEXELS as f32;
/// Of the player, before the green of all the others.
const YOU: Color32 = Color32::from_rgb(235, 255, 240);

/// In radii of the planet from its middle: x right, y up and z to the eye.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Spot {
    at: Vec3,
    shape: MarkShape,
    is_you: bool,
}

#[derive(Debug, Clone, PartialEq)]
struct Way {
    points: Vec<Vec3>,
    dashed: bool,
}

/// What the screen shows of the map, kept until something on it has moved by a texel.
#[derive(Default)]
pub struct Chart {
    planet: Option<TextureHandle>,
    turned: Quat,
    spots: Vec<Spot>,
    ways: Vec<Way>,
}

impl Chart {
    /// Follows the map; `true` when the screen has to be drawn again.
    pub fn update(
        &mut self,
        egui: &Context,
        picture: &HologramMap,
        contents: &Contents,
        radius_m: f64,
    ) -> bool {
        let turned = turned_to(contents.faces);
        let place = |at_m: DVec3| {
            let r_m = at_m.length();
            let shown = at_m.normalize_or_zero() * squeezed(r_m, radius_m);
            turned * shown.as_vec3()
        };
        let spots = contents.marks.iter().map(|named| Spot {
            at: place(named.mark.at_m),
            shape: named.mark.shape,
            is_you: named.name == "YOU",
        });
        let spots: Vec<Spot> = spots.collect();
        let ways = contents.lines.iter().map(|line| Way {
            points: line.points_m.iter().map(|p| place(*p)).collect(),
            dashed: line.dashed,
        });
        let ways: Vec<Way> = ways.collect();
        let has_turned = self.planet.is_none() || self.turned.angle_between(turned) > TEXEL;
        if !has_turned && !self.has_moved(&spots, &ways) {
            return false;
        }
        if self.planet.is_none() || self.turned != turned {
            let image = paint(picture, turned);
            let options = TextureOptions::LINEAR;
            match &mut self.planet {
                Some(planet) => planet.set(image, options),
                none => *none = Some(egui.load_texture("chart", image, options)),
            }
        }
        (self.turned, self.spots, self.ways) = (turned, spots, ways);
        true
    }

    fn has_moved(&self, spots: &[Spot], ways: &[Way]) -> bool {
        let is_off = |a: Vec3, b: Vec3| a.truncate().distance(b.truncate()) > TEXEL;
        let spot_moved = |(a, b): (&Spot, &Spot)| {
            is_off(a.at, b.at) || (a.shape, a.is_you) != (b.shape, b.is_you)
        };
        // The ends of a way are at marks; its middle moves when it is planned anew.
        let middle = |way: &Way| way.points.get(way.points.len() / 2).copied();
        let way_moved = |(a, b): (&Way, &Way)| {
            let is_same = a.dashed == b.dashed && a.points.len() == b.points.len();
            !is_same || (middle(a).zip(middle(b))).is_some_and(|(a, b)| is_off(a, b))
        };
        self.spots.len() != spots.len()
            || self.ways.len() != ways.len()
            || self.spots.iter().zip(spots).any(spot_moved)
            || self.ways.iter().zip(ways).any(way_moved)
    }

    /// Draws it round a point of the canvas; `false` before there is a picture.
    pub(super) fn draw(&self, pen: &Pen, x: f32, y: f32) -> bool {
        let Some(planet) = &self.planet else {
            return false;
        };
        let rect = Rect::from_center_size(pen.pt(x, y), egui::Vec2::splat(2.0 * RADIUS * pen.k));
        let all = Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
        pen.p.image(planet.id(), rect, all, Color32::WHITE);
        pen.ellipse(x, y, RADIUS, RADIUS, DIM, 2.0);
        let on = |at: Vec3| (x + at.x * RADIUS, y - at.y * RADIUS);
        let is_hidden = |at: Vec3| at.z < 0.0 && at.truncate().length_squared() < 1.0;
        for way in &self.ways {
            // Every other piece of a dashed line.
            let step = if way.dashed { 2 } else { 1 };
            for ends in way.points.windows(2).step_by(step) {
                let col = if way.dashed || is_hidden(ends[1]) {
                    DIM
                } else {
                    GREEN
                };
                pen.path(&[on(ends[0]), on(ends[1])], col, 2.5, false);
            }
        }
        for spot in &self.spots {
            let (cx, cy) = on(spot.at);
            let col = match spot {
                _ if is_hidden(spot.at) => DIM,
                spot if spot.is_you => YOU,
                _ => GREEN,
            };
            let shape = |half: f32| {
                let off = |dx: f32, dy: f32| pen.pt(cx + dx * half, cy + dy * half);
                match spot.shape {
                    MarkShape::Diamond => {
                        vec![off(0.0, -1.0), off(1.0, 0.0), off(0.0, 1.0), off(-1.0, 0.0)]
                    }
                    _ => vec![
                        off(-1.0, -1.0),
                        off(1.0, -1.0),
                        off(1.0, 1.0),
                        off(-1.0, 1.0),
                    ],
                }
            };
            let ink = Color32::from_rgb(4, 14, 9);
            match spot.shape {
                MarkShape::Ring => pen.ellipse(cx, cy, 7.0, 7.0, col, 2.0),
                MarkShape::Dot => {
                    let half = if spot.is_you { 4.5 } else { 3.5 };
                    pen.disc(cx, cy, half + 1.5, ink);
                    pen.disc(cx, cy, half, col);
                }
                MarkShape::Diamond | MarkShape::Square => {
                    let half = if spot.shape == MarkShape::Diamond {
                        6.5
                    } else {
                        4.0
                    };
                    let edge = Stroke::new(1.5 * pen.k, ink);
                    pen.p.add(Shape::convex_polygon(shape(half), col, edge));
                }
            }
        }
        true
    }
}

/// The planet turned like this, in greens: the sea dark, the land by how bright it is.
fn paint(picture: &HologramMap, turned: Quat) -> ColorImage {
    let back = turned.inverse();
    let back = DQuat::from_xyzw(back.x.into(), back.y.into(), back.z.into(), back.w.into());
    let light = Vec3::new(-0.46, 0.55, 0.697);
    let mut pixels = Vec::with_capacity(TEXELS * TEXELS);
    for j in 0..TEXELS {
        for i in 0..TEXELS {
            let x = (i as f32 + 0.5) * TEXEL - 1.0;
            let y = 1.0 - (j as f32 + 0.5) * TEXEL;
            let r = x.hypot(y);
            let cover = ((1.0 - r) / TEXEL + 0.5).clamp(0.0, 1.0);
            if cover == 0.0 {
                pixels.push(Color32::TRANSPARENT);
                continue;
            }
            let at = Vec3::new(x, y, 0.0) / r.max(1.0);
            let at = at.with_z((1.0 - at.length_squared()).max(0.0).sqrt());
            let [red, green, blue, land] = texel(picture, back * at.as_dvec3());
            let grey =
                (0.21 * f32::from(red) + 0.72 * f32::from(green) + 0.07 * f32::from(blue)) / 255.0;
            let ground = f32::from(land) / 255.0 * (0.3 + 0.7 * grey);
            let lit = (0.07 + ground) * (0.6 + 0.4 * at.dot(light).max(0.0));
            let of = |c: u8| (f32::from(c) * lit.min(1.0)) as u8;
            let col = Color32::from_rgb(of(GREEN.r()), of(GREEN.g()), of(GREEN.b()));
            pixels.push(col.gamma_multiply(cover));
        }
    }
    ColorImage::new([TEXELS, TEXELS], pixels)
}

/// The texel of the picture in a direction from the planet's middle.
fn texel(picture: &HologramMap, dir: DVec3) -> [u8; 4] {
    let size = picture.size as usize;
    let (face, u, v) = surface_map_texel_of(dir, picture.size);
    let on_face = |a: f64| (a.max(0.0) as usize).min(size.saturating_sub(1));
    let index = (usize::from(face) * size + on_face(v)) * size + on_face(u);
    picture.texels.get(index).copied().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::{Named, Place, Places};

    const R: f64 = 3.0e5;

    fn picture(size: u32) -> HologramMap {
        let texels = (0..6 * size * size).map(|n| match n / size % size * 64 / size {
            0..32 => [90, 120, 60, 255],
            _ => [10, 20, 60, 0],
        });
        HologramMap {
            size,
            texels: texels.collect(),
        }
    }

    fn contents(angle_rad: f64) -> Contents {
        let at_m = DVec3::new(angle_rad.cos(), 0.0, angle_rad.sin()) * R;
        let ship = Place {
            at_m: DVec3::Z * 2.0 * R,
            height_m: R,
        };
        Places {
            player: Place {
                at_m,
                height_m: 0.0,
            },
            hauler: None,
            valley_m: None,
            main_ship: Some(ship),
            way_m: Vec::new(),
            orbit_m: Vec::new(),
        }
        .contents()
    }

    /// Updates of a chart in the frames of one egui.
    fn updates(chart: &mut Chart, all: &[Contents]) -> Vec<bool> {
        let ctx = Context::default();
        let picture = picture(64);
        let mut new = Vec::new();
        for contents in all {
            let out = ctx.run_pass(egui::RawInput::default(), |ctx| {
                new.push(chart.update(ctx, &picture, contents, R));
            });
            out.drop_without_applying_deltas();
        }
        new
    }

    #[test]
    fn it_is_drawn_again_once_something_moved_by_a_texel() {
        let mut chart = Chart::default();
        let texel = f64::from(TEXEL);
        let all = [0.0, 0.0, 0.5 * texel, 0.9 * texel, 1.2 * texel, 1.3 * texel];
        let all = all.map(contents);
        let new = updates(&mut chart, &all);
        assert_eq!(new, [true, false, false, false, true, false]);
        // One mark more.
        let mut more = contents(1.3 * texel);
        more.marks.insert(
            0,
            Named {
                name: "RIVER VALLEY",
                ..more.marks[0].clone()
            },
        );
        assert_eq!(updates(&mut chart, &[more]), [true]);
    }

    #[test]
    fn the_planet_is_round_with_land_and_sea() {
        let image = paint(&picture(64), turned_to(DVec3::X));
        let at = |i: usize, j: usize| image.pixels[j * TEXELS + i];
        assert_eq!(at(0, 0), Color32::TRANSPARENT);
        assert_eq!(at(TEXELS / 2, TEXELS / 2).a(), 255);
        let greens: Vec<u8> = (0..TEXELS).map(|j| at(TEXELS / 2, j).g()).collect();
        assert!(greens.iter().any(|g| *g > 80) && greens.iter().any(|g| (1..40).contains(g)));
    }

    /// `tools/dev cargo test --profile fast --workspace chart_cost -- --ignored --nocapture`.
    #[test]
    #[ignore = "prints a measurement"]
    fn chart_cost() {
        // As the engine makes it, of a planet that turns in every frame, and of one at rest.
        let picture = picture(256);
        let (mut chart, ctx) = (Chart::default(), Context::default());
        for (what, step) in [("turned", 0.05), ("at rest", 0.0)] {
            let mut ms: Vec<f64> = (0..500)
                .map(|n| {
                    let contents = contents(f64::from(n) * step);
                    let mut ms = 0.0;
                    let out = ctx.run_pass(egui::RawInput::default(), |ctx| {
                        let begin = std::time::Instant::now();
                        let is_new = chart.update(ctx, &picture, &contents, R);
                        ms = begin.elapsed().as_secs_f64() * 1.0e3;
                        assert!(is_new == (step > 0.0) || n == 0);
                    });
                    out.drop_without_applying_deltas();
                    ms
                })
                .collect();
            ms.sort_by(f64::total_cmp);
            println!(
                "chart, {what}: median {:.3}, 99 of 100 {:.3} ms",
                ms[250], ms[494]
            );
        }
    }
}
