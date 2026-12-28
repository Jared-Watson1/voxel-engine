//! The map (D104 to D106): what the planet in the hand shows of this game, and the names beside its
//! marks. It only shows: walking and flying go on while it is held.

use egui::{Align2, Color32, FontId, Pos2, Rect, Stroke, Vec2, pos2, vec2};
use glam::DVec3;
use vx_engine::Ctx;
use vx_engine::hologram::{Line, Mark, MarkShape};
use vx_engine::ship::physics::FlightMode;

use crate::aboard::Hauler;
use crate::ships::path;

/// Nearer than this to the player, or to a ship, a place has no mark of its own: they would be one
/// spot on the map.
const ONE_PLACE_M: f64 = 1000.0;
/// Lower than this counts as on the ground, which needs no height.
const LOW_M: f64 = 100.0;

const WHITE: [f32; 3] = [1.0, 1.0, 1.0];
const AMBER: [f32; 3] = [1.0, 0.68, 0.2];
const GREEN: [f32; 3] = [0.45, 1.0, 0.45];
const CYAN: [f32; 3] = [0.3, 0.95, 1.0];
/// Of no ground, sea or mark: a pale yellow was lost on the grassland.
const WAY: [f32; 3] = [1.0, 0.25, 0.75];
const ORBIT: [f32; 3] = [0.45, 0.62, 0.7];

/// Half the width of the ring round a goal. The band takes a third of it, and the mark of the main
/// ship fits inside.
const RING: f32 = 0.125;

const FONT_PT: f32 = 14.0;
const PAD_PT: Vec2 = vec2(7.0, 3.0);
/// Between two names, and between a mark and its name.
const GAP_PT: f32 = 4.0;
/// Of the steps in which a name looks for a free place.
const STEP_PT: f32 = 3.0;
/// Of a name behind the planet.
const BEHIND: f32 = 0.5;

/// A place, body fixed, and how high it is over the ground or the water.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Place {
    pub at_m: DVec3,
    pub height_m: f64,
}

/// Where everything is.
#[derive(Debug, Clone, PartialEq)]
pub struct Places {
    pub player: Place,
    pub hauler: Option<Place>,
    pub valley_m: Option<DVec3>,
    pub main_ship: Option<Place>,
    /// Before a ship that flies by itself, from where it is to its goal.
    pub way_m: Vec<DVec3>,
    /// Once round, for a ship in an orbit without a goal.
    pub orbit_m: Vec<DVec3>,
}

/// A mark with its name.
#[derive(Debug, Clone, PartialEq)]
pub struct Named {
    /// Empty for the ring round a goal.
    pub name: &'static str,
    /// Told for what is above the ground.
    pub height_m: Option<f64>,
    pub mark: Mark,
}

/// What the map shows, the most important mark last, so that it lies on top.
#[derive(Debug, Clone, PartialEq)]
pub struct Contents {
    pub marks: Vec<Named>,
    pub lines: Vec<Line>,
    pub faces: DVec3,
}

impl Places {
    /// All heights 0: they take two samples of the generated ground each, see
    /// [`Places::with_heights`]. `None` before there is a world.
    pub fn of(ctx: &Ctx, hauler: &Hauler) -> Option<Self> {
        ctx.scene.as_deref()?;
        let place = |at_m| Place {
            at_m,
            height_m: 0.0,
        };
        let ships = &ctx.ships;
        let flown = hauler.ship().and_then(|id| Some((id, ships.state(id)?)));
        let goes = flown.filter(|(id, _)| ships.course(*id).is_some());
        let orbits = flown.filter(|(_, s)| goes.is_none() && s.mode == FlightMode::Orbit);
        Some(Self {
            player: place(ctx.view.camera.position.m),
            hauler: hauler.middle_m(ctx).map(place),
            valley_m: hauler.valley_m(),
            main_ship: hauler.main_ship_m(ctx).map(place),
            way_m: goes.map_or_else(Vec::new, |(id, _)| ships.way_ahead(id)),
            orbit_m: (orbits.zip(ships.globe())).map_or_else(Vec::new, |((_, state), globe)| {
                let centre_m = state.pose.point_out(state.centre_of_mass_m);
                path::once_round(&globe, centre_m, state.velocity_m_s)
            }),
        })
    }

    pub fn with_heights(mut self, height_m: impl Fn(DVec3) -> f64) -> Self {
        let others = self.hauler.iter_mut().chain(&mut self.main_ship);
        for place in others.chain([&mut self.player]) {
            place.height_m = height_m(place.at_m);
        }
        self
    }

    pub fn contents(self) -> Contents {
        let mut marks = Vec::new();
        let mut add = |name, place: Place, color, size, shape| {
            marks.push(Named {
                name,
                height_m: (place.height_m >= LOW_M).then_some(place.height_m),
                mark: Mark {
                    at_m: place.at_m,
                    color,
                    size,
                    shape,
                },
            });
        };
        let ground = |at_m| Place {
            at_m,
            height_m: 0.0,
        };
        let you = self.player.at_m;
        let hauler = (self.hauler).filter(|h| h.at_m.distance(you) > ONE_PLACE_M);
        let goal_m = self.way_m.last().copied();
        if let Some(goal_m) = goal_m {
            add("", ground(goal_m), WAY, RING, MarkShape::Ring);
        }
        if let Some(valley_m) = self.valley_m {
            let is_apart = |at_m: DVec3| at_m.distance(valley_m) > ONE_PLACE_M;
            if is_apart(you) && hauler.is_none_or(|h| is_apart(h.at_m)) {
                let place = ground(valley_m);
                add("RIVER VALLEY", place, GREEN, 0.04, MarkShape::Dot);
            }
        }
        if let Some(ship) = self.main_ship {
            add("MAIN SHIP", ship, CYAN, 0.08, MarkShape::Diamond);
        }
        if let Some(hauler) = hauler {
            add("HAULER", hauler, AMBER, 0.036, MarkShape::Square);
        }
        add("YOU", self.player, WHITE, 0.042, MarkShape::Dot);

        let line = |points_m: Vec<DVec3>, color, dashed| {
            (points_m.len() > 1).then_some(Line {
                points_m,
                color,
                dashed,
            })
        };
        let orbit = line(self.orbit_m, ORBIT, true);
        let way = line(self.way_m, WAY, false);
        let you = you.normalize_or(DVec3::Y);
        let goal = goal_m.map_or(you, |g| g.normalize_or(you));
        Contents {
            marks,
            lines: orbit.into_iter().chain(way).collect(),
            // One right over the other side leaves the player.
            faces: (you + goal).try_normalize().unwrap_or(you),
        }
    }
}

/// `0.2 km`, `9.6 km`, `287 km`.
fn height_text(m: f64) -> String {
    let km = m / 1000.0;
    if km < 9.95 {
        format!("{km:.1} km")
    } else {
        format!("{km:.0} km")
    }
}

/// The names that show with the map.
#[derive(Debug, Default)]
pub struct Map {
    named: Vec<Named>,
}

impl Map {
    /// Tells the hologram what to show, in every frame in which it is held: a change of worlds
    /// clears it.
    pub fn update(&mut self, ctx: &mut Ctx, hauler: &Hauler) {
        self.named.clear();
        if !ctx.hologram.is_held() {
            return;
        }
        let (Some(places), Some(scene)) = (Places::of(ctx, hauler), ctx.scene.as_deref()) else {
            return;
        };
        let places = places.with_heights(|at_m| {
            // Over the sea its water counts.
            let depth_m = scene.sampler().water_level_m(at_m);
            let depth_m = depth_m.map_or(0.0, |w| w - scene.sampler().height_m(at_m));
            scene.altitude_m(at_m) - depth_m.max(0.0)
        });
        let Contents {
            marks,
            lines,
            faces,
        } = places.contents();
        let shown = marks.iter().map(|named| named.mark).collect();
        ctx.hologram.show(shown, lines, faces);
        self.named = marks;
    }

    /// The names beside the marks, also with the HUD off.
    pub fn draw(&self, ctx: &Ctx, egui: &egui::Context) {
        if !ctx.hologram.is_held() {
            return;
        }
        let screen = egui.content_rect();
        let id = egui::Id::unique("map");
        let painter = egui.layer_painter(egui::LayerId::new(egui::Order::Background, id));
        // Without a picture there is no globe, and nothing to wait for.
        if ctx.hologram.has_failed() {
            return;
        }
        if ctx.hologram.picture().is_none() {
            let at = screen.lerp_inside(vec2(0.5, 0.62));
            let font = FontId::proportional(FONT_PT);
            let text = "the map is loading".into();
            let galley = painter.layout_no_wrap(text, font, Color32::WHITE);
            let rect = Align2::CENTER_CENTER.anchor_size(at, galley.size());
            painter.rect_filled(rect.expand2(PAD_PT), 4.0, Color32::from_black_alpha(160));
            painter.galley(rect.min, galley, Color32::WHITE);
            return;
        }
        // The middle of the planet, which lies where it is drawn, and its radius.
        let Some((middle, _)) = ctx.hologram.on_screen(DVec3::ZERO) else {
            return;
        };
        let radius_pt = ctx.hologram.radius_on_screen() * screen.height();
        let place = |share: [f32; 2]| screen.lerp_inside(Vec2::from(share));

        let mut names = Vec::new();
        let mut marks = Vec::new();
        // The one on top chooses its place first.
        for named in self.named.iter().rev() {
            let Some((share, hidden)) = ctx.hologram.on_screen(named.mark.at_m) else {
                continue;
            };
            let at = place(share);
            let half_pt = named.mark.size * radius_pt;
            marks.push(Rect::from_center_size(at, Vec2::splat(2.0 * half_pt)));
            if named.name.is_empty() {
                continue;
            }
            let strength = if hidden { BEHIND } else { 1.0 };
            let [r, g, b] = named.mark.color.map(|c| (c * 255.0) as u8);
            let color = Color32::from_rgb(r, g, b).gamma_multiply(strength);
            let pale = Color32::from_gray(215).gamma_multiply(strength);
            let font = FontId::proportional(FONT_PT);
            let name = painter.layout_no_wrap(named.name.into(), font.clone(), color);
            let height = named.height_m.map(height_text);
            let height = height.map(|text| painter.layout_no_wrap(text, font, pale));
            names.push((at, name, height, color, strength, half_pt));
        }
        let wide = |name: &egui::Galley, height: &Option<_>| {
            let height: Option<&std::sync::Arc<egui::Galley>> = height.as_ref();
            name.size() + vec2(height.map_or(0.0, |h| h.size().x + 2.0 * GAP_PT), 0.0)
        };
        let sizes: Vec<(Pos2, Vec2)> = names
            .iter()
            .map(|(at, name, height, ..)| (*at, wide(name, height) + 2.0 * PAD_PT))
            .collect();
        let rects = places_of_names(&sizes, &marks, place(middle).x, screen);
        for (rect, (at, name, height, color, strength, half_pt)) in rects.into_iter().zip(names) {
            // A name that had to move aside keeps a thread to its mark.
            if (rect.center().y - at.y).abs() > 0.5 * rect.height() {
                let side = if rect.center().x < at.x {
                    rect.right_center()
                } else {
                    rect.left_center()
                };
                let thread = Stroke::new(1.0, color.gamma_multiply(0.6));
                let edge = at + (side - at).normalized() * half_pt;
                painter.line_segment([edge, side], thread);
            }
            let back = Color32::from_rgba_unmultiplied(3, 10, 16, (190.0 * strength) as u8);
            painter.rect_filled(rect, 4.0, back);
            let from = rect.min + PAD_PT;
            let after = from + vec2(name.size().x + 2.0 * GAP_PT, 0.0);
            painter.galley(from, name, color);
            if let Some(height) = height {
                painter.galley(after, height, color);
            }
        }
    }
}

/// Where names go that belong to these points: beside them, on the side away from `middle_x`, and
/// up or down from there as far as it takes to lie free of each other and of the marks. The first
/// ones choose first, so that names keep their order while marks lie on one spot.
fn places_of_names(
    names: &[(Pos2, Vec2)],
    marks: &[Rect],
    middle_x: f32,
    screen: Rect,
) -> Vec<Rect> {
    let widest = (marks.iter()).fold(0.0, |half: f32, mark| half.max(0.5 * mark.width()));
    let mut taken: Vec<Rect> = Vec::with_capacity(names.len());
    for (at, size) in names {
        let off = widest + GAP_PT;
        let left = if at.x < middle_x {
            at.x - off - size.x
        } else {
            at.x + off
        };
        let left = left.min(screen.right() - size.x).max(screen.left());
        let beside = |y: f32| Rect::from_min_size(pos2(left, at.y + y - 0.5 * size.y), *size);
        let is_free = |rect: &Rect| {
            let apart = |other: &Rect| !other.expand(0.5 * GAP_PT).intersects(*rect);
            taken.iter().all(apart) && marks.iter().all(|mark| !mark.intersects(*rect))
        };
        // Down, up, further down and so on. Beyond all the others there is always room.
        let steps = (0..1000).map(|n: i32| (n + 1) / 2 * if n % 2 == 1 { 1 } else { -1 });
        let mut tried = steps.map(|n| beside(n as f32 * STEP_PT));
        taken.push(tried.find(is_free).unwrap_or_else(|| beside(0.0)));
    }
    taken
}

#[cfg(test)]
mod tests {
    use vx_engine::hologram::{squeezed, turned_to};

    use super::*;

    const R: f64 = 3.0e5;

    fn at(x: f64, z: f64, height_m: f64) -> Place {
        Place {
            at_m: DVec3::new(x, 0.0, z).normalize() * (R + height_m),
            height_m,
        }
    }

    /// On foot beside the hauler in the valley, with the main ship far up.
    fn at_the_start() -> Places {
        let here = at(1.0, 0.0, 2.0);
        Places {
            player: here,
            hauler: Some(at(1.0, 1.0e-4, 1.0)),
            valley_m: Some(at(1.0, 1.0e-4, 0.0).at_m),
            main_ship: Some(at(1.0, 0.2, 2.8e5)),
            way_m: Vec::new(),
            orbit_m: Vec::new(),
        }
    }

    fn names(places: Places) -> Vec<&'static str> {
        let marks = places.contents().marks.into_iter();
        marks.map(|m| m.name).collect()
    }

    #[test]
    fn one_place_has_one_mark() {
        assert_eq!(names(at_the_start()), ["MAIN SHIP", "YOU"]);
        // Away on foot from a hauler that still stands there.
        let walked = Places {
            player: at(1.0, 0.01, 2.0),
            ..at_the_start()
        };
        assert_eq!(names(walked), ["MAIN SHIP", "HAULER", "YOU"]);
        // Aboard, far from the valley.
        let flown = Places {
            player: at(1.0, 0.5, 4.0e4),
            hauler: Some(at(1.0, 0.5, 4.0e4)),
            ..at_the_start()
        };
        assert_eq!(names(flown), ["RIVER VALLEY", "MAIN SHIP", "YOU"]);
    }

    #[test]
    fn a_planet_without_a_main_ship_or_ships_has_the_marks_that_are_left() {
        let alone = Places {
            main_ship: None,
            ..at_the_start()
        };
        assert_eq!(names(alone.clone()), ["YOU"]);
        let without_ships = Places {
            hauler: None,
            valley_m: None,
            ..alone
        };
        let contents = without_ships.contents();
        assert!(contents.marks.len() == 1 && contents.lines.is_empty());
        assert!((contents.faces - DVec3::X).length() < 1.0e-9);
    }

    #[test]
    fn only_what_is_above_the_ground_tells_its_height() {
        let marks = at_the_start().contents().marks;
        let heights: Vec<_> = marks.iter().map(|m| m.height_m).collect();
        assert_eq!(heights, [Some(2.8e5), None]);
        for (m, text) in [
            (230.0, "0.2 km"),
            (9_640.0, "9.6 km"),
            (9_960.0, "10 km"),
            (287_300.0, "287 km"),
        ] {
            assert_eq!(height_text(m), text);
        }
    }

    #[test]
    fn heights_change_what_is_told_and_nothing_else() {
        let flat = at_the_start().with_heights(|_| 0.0);
        let high = flat.clone().with_heights(|p| p.length() - R);
        let (flat, high) = (flat.contents(), high.contents());
        assert!(flat.marks.iter().all(|m| m.height_m.is_none()));
        assert!(
            high.marks[0]
                .height_m
                .is_some_and(|h| (h - 2.8e5).abs() < 1.0)
        );
        let marks = |c: &Contents| c.marks.iter().map(|m| m.mark).collect::<Vec<_>>();
        assert_eq!(marks(&flat), marks(&high));
        assert_eq!((flat.lines, flat.faces), (high.lines, high.faces));
    }

    #[test]
    fn a_way_ends_in_a_ring_and_the_globe_faces_its_middle() {
        let goal = at(0.0, 1.0, 2.8e5).at_m;
        let places = Places {
            way_m: vec![at(1.0, 0.0, 0.0).at_m, at(1.0, 1.0, 1.0e5).at_m, goal],
            ..at_the_start()
        };
        let contents = places.contents();
        let ring = &contents.marks[0];
        assert!(ring.name.is_empty() && ring.mark.shape == MarkShape::Ring);
        assert_eq!(ring.mark.at_m, goal);
        assert!(contents.lines.len() == 1 && !contents.lines[0].dashed);
        let middle = DVec3::new(1.0, 0.0, 1.0).normalize();
        assert!((contents.faces - middle).length() < 1.0e-6);
        // On the far side there is no middle.
        let across = Places {
            way_m: vec![at(1.0, 0.0, 0.0).at_m, at(-1.0, 0.0, 0.0).at_m],
            ..at_the_start()
        };
        assert!((across.contents().faces - DVec3::X).length() < 1.0e-6);
    }

    /// As the globe lies in a window of 1920 by 1080: pixels, and whether the globe hides it.
    fn drawn(contents: &Contents, at_m: DVec3) -> (Pos2, bool) {
        let rotation = turned_to(contents.faces).as_dquat();
        let p = rotation * at_m.normalize() * squeezed(at_m.length(), R);
        let hidden = p.z < 0.0 && p.truncate().length() < 1.0;
        let at = MIDDLE + vec2(p.x as f32, -p.y as f32) * RADIUS_PX;
        (at, hidden)
    }

    const MIDDLE: Pos2 = pos2(960.0, 670.0);
    const RADIUS_PX: f32 = 173.0;

    /// The whole way to the main ship, up to both marks on one spot.
    #[test]
    fn the_way_ahead_is_drawn_from_the_player_to_a_ring_with_the_names_apart() {
        let main_ship = at(1.0, 0.9, 2.8e5);
        let place = |share: f64| at(1.0, 0.9 * share, 2.0 + 2.8e5 * share);
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(1920.0, 1080.0));
        for done in [0.0, 0.1, 0.4, 0.7, 0.9, 0.97, 0.99, 0.999, 1.0] {
            let way = (0..=64).map(|n| place(done + (1.0 - done) * f64::from(n) / 64.0));
            let contents = Places {
                player: place(done),
                hauler: Some(place(done)),
                main_ship: Some(main_ship),
                way_m: way.map(|p| p.at_m).collect(),
                ..at_the_start()
            }
            .contents();
            let mark = |name| contents.marks.iter().find(|m| m.name == name).unwrap();
            let shown = |name| drawn(&contents, mark(name).mark.at_m).0;
            let line = &contents.lines[0].points_m;
            let ends = [line[0], line[64]].map(|p| drawn(&contents, p).0);
            assert!(ends[0].distance(shown("YOU")) < 1.0, "{done}");
            assert!(ends[1].distance(shown("")) < 1.0, "{done}");
            assert!(ends[1].distance(shown("MAIN SHIP")) < 1.0, "{done}");
            // The mark of the ship fits into the ring, whose band `hologram.wgsl` draws 0.34 wide.
            assert!(mark("").mark.size * (1.0 - 0.34) > mark("MAIN SHIP").mark.size);
            let seen = line.iter().filter(|p| !drawn(&contents, **p).1).count();
            assert_eq!(seen, line.len(), "{done}");

            let marks = contents.marks.iter().rev();
            let points: Vec<(Pos2, Vec2)> = (marks.clone())
                .filter(|m| !m.name.is_empty())
                .map(|m| (shown(m.name), vec2(9.0 * m.name.len() as f32 + 70.0, 23.0)))
                .collect();
            let marks: Vec<Rect> = marks
                .map(|m| {
                    let size = Vec2::splat(2.0 * m.mark.size * RADIUS_PX);
                    Rect::from_center_size(drawn(&contents, m.mark.at_m).0, size)
                })
                .collect();
            let names = places_of_names(&points, &marks, MIDDLE.x, screen);
            for (n, name) in names.iter().enumerate() {
                assert!(
                    names[..n].iter().all(|other| !other.intersects(*name)),
                    "{done}"
                );
                assert!(marks.iter().all(|mark| !mark.intersects(*name)), "{done}");
            }
        }
    }

    #[test]
    fn an_orbit_is_dashed() {
        let places = Places {
            orbit_m: vec![at(1.0, 0.0, 4.0e4).at_m, at(0.0, 1.0, 4.0e4).at_m],
            ..at_the_start()
        };
        let contents = places.contents();
        assert!(contents.lines.len() == 1 && contents.lines[0].dashed);
    }

    #[test]
    fn names_of_marks_at_one_place_lie_apart() {
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 720.0));
        let size = vec2(90.0, 22.0);
        let near = [
            vec2(0.0, 0.0),
            vec2(0.0, 0.0),
            vec2(1.0, -2.0),
            vec2(9.0, 5.0),
        ];
        for spot in [pos2(600.0, 400.0), pos2(1270.0, 5.0), pos2(3.0, 719.0)] {
            for count in 1..=near.len() {
                let points: Vec<Pos2> = near[..count].iter().map(|off| spot + *off).collect();
                let marks: Vec<Rect> = (points.iter())
                    .map(|p| Rect::from_center_size(*p, Vec2::splat(16.0)))
                    .collect();
                let names: Vec<_> = points.iter().map(|p| (*p, size)).collect();
                let rects = places_of_names(&names, &marks, 640.0, screen);
                assert_eq!(rects.len(), count);
                for (n, rect) in rects.iter().enumerate() {
                    assert!(rects[..n].iter().all(|r| !r.intersects(*rect)), "{rects:?}");
                    assert!(marks.iter().all(|m| !m.intersects(*rect)), "{rects:?}");
                    assert!(rect.left() >= 0.0 && rect.right() <= 1280.0);
                }
            }
        }
    }

    #[test]
    fn a_name_alone_stands_beside_its_mark_away_from_the_middle() {
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 720.0));
        let marks = [Rect::from_center_size(
            pos2(700.0, 300.0),
            Vec2::splat(10.0),
        )];
        let of = |middle_x| {
            let names = [(pos2(700.0, 300.0), vec2(90.0, 22.0))];
            places_of_names(&names, &marks, middle_x, screen)[0]
        };
        assert!(of(640.0).left() > 705.0 && of(760.0).right() < 695.0);
        assert!((of(640.0).center().y - 300.0).abs() < 1.0e-3);
    }
}
